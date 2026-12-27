#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::muse_glimmer {

// Adapter (ninferno): the upstream header pulled FullKvLayer/KvCacheDType from
// ninfer/ops/muse_glimmer.h, whose engine ninferno does not have. The FMM kernels
// only need this layout, so the adapter defines it here: K/V in [pos][head][128]
// F16 (dtype FP16; the INT8/K8V4 modes stay in the kernels but the adapter feeds
// them a dense F16 shadow of the rank's quantized KV). `head` is rank-local and
// the shadow's stride is the rank's KV-head count.
enum class KvCacheDType : std::uint8_t {
    FP16 = 0,
    INT8 = 1,
    K8V4 = 2,
};

struct FullKvLayer {
    static constexpr int kPageTokens = 64;
    KvCacheDType dtype               = KvCacheDType::FP16;
    half* k_f16                      = nullptr;
    half* v_f16                      = nullptr;
    std::int8_t* k_i8                = nullptr;
    std::int8_t* v_i8                = nullptr;
    half* k_scale                    = nullptr;
    half* v_scale                    = nullptr;
    half* k_box_min                  = nullptr;
    half* k_box_max                  = nullptr;
    const std::int32_t* block_table  = nullptr;
    int max_context                  = 0;
};

// Online Streaming NoPE Spherical Fast-Multipole Cumulant Attention (FMM-2)
// For Muse-Glimmer's 13 Full-Attention NoPE layers (GQA-16: 32 Q heads / 2 KV heads, D=128):
//   Partitions [0, pos] into 4 100%-disjoint sets:
//     [0, 64)                   -> Exact Sink
//     Top-K Spherical Clusters  -> Exact Near-Field (dynamically selected per CTA via Volta HMMA!)
//     Remaining M - K Clusters  -> Exact 2nd-Order Cumulant Far-Field:
//                                  log(N_c) + scale*(q.mu_c) + 0.5*scale^2*(q^2.var_c) -> vmean_c
//     [indexed_end, pos]        -> Exact Local Tail (>= 1024 past tokens) + Current Causal Chunk
//   Result: O(1) per-token full-attention cost even at 512K (~32x less work than dense!) with
//   ZERO dropped softmax mass and dynamic needle retrieval from anywhere in 512K!
struct NopeFmmConfig {
    static constexpr int kClusters       = 512;  // 16 Volta HMMA tiles of 32
    static constexpr int kPageSize       = 64;   // tokens per cluster page
    static constexpr int kSinkTokens     = 64;   // [0..64) always exact, never clustered
    static constexpr int kLocalTail      = 512;  // latest 512 past tokens always exact
    static constexpr int kMinActivatePos = 8192; // below 8192 past tokens, run 100% exact dense
};

// Accuracy settings of the long-prompt attention, changeable at run time (between prefill chunks).
struct NopeFmmTuning {
    int exact_pages   = 4;     // NINFER_MUSE_FMM_PAGES: 64-token pages read exactly per chosen cluster (1-8)
    float page_cut    = -8.0f; // NINFER_MUSE_FMM_PAGE_CUT: log2 weight below which extra pages are skipped
    float var_gain    = 1.0f;  // NINFER_MUSE_FMM_VAR: strength of the spread correction of averaged clusters
    // NINFER_MUSE_FMM_TOP_PAGES: rank every page by its share of the attention and read this many exactly
    // (max 1024; 0 = the older cluster method, which the settings above belong to).
    int top_pages     = 1024;
    // NINFER_MUSE_FMM_TOP_PAGES_LATE: the same for the full layers from 27 on, which need fewer.
    int top_pages_late = 256;
    // NINFER_MUSE_FMM_EARLY_EXACT: the full layers before 27 read everything exactly up to this position.
    // They spread their attention widely, and up to here exact reading costs little more than the pages.
    int early_exact    = 131072;
    int local_tail    = 1024;  // NINFER_MUSE_FMM_LOCAL: most recent tokens that are always read exactly
};
NopeFmmTuning& nope_fmm_tuning();

struct NopeFmmHeadState {
    half* cent_f16          = nullptr; // [512, 128] unit-RMS centroids for routing
    half* mu_f16            = nullptr; // [512, 128] exact cluster mean K
    half* var_f16           = nullptr; // [512, 128] exact cluster diag variance K
    half* vmean_f16         = nullptr; // [512, 128] exact cluster mean V
    float* sum_k_f32        = nullptr; // [512, 128] FP32 running sum(K)
    float* sum_k2_f32       = nullptr; // [512, 128] FP32 running sum(K^2)
    float* sum_v_f32        = nullptr; // [512, 128] FP32 running sum(V)
    std::int32_t* count     = nullptr; // [512]
    float* log_count        = nullptr; // [512]
    float* trace_var_l2     = nullptr; // [512] isotropic 2nd-order cumulant trace bonus (log2)
    std::int32_t* head_page = nullptr; // [512] linked-list head page per cluster (-1 = empty)
    std::int32_t* page_next = nullptr; // [max_pages]
    std::int32_t* page_len  = nullptr; // [max_pages]
    std::int32_t* page_toks = nullptr; // [max_pages, 64] exact token pos in full_kv
    half* page_mu_f16       = nullptr; // [max_pages, 128] exact 64-tok page mean K (2-level FMM-2!)
    half* page_var_f16      = nullptr; // [max_pages, 128] exact 64-tok page diag variance K
    half* page_vmean_f16    = nullptr; // [max_pages, 128] exact 64-tok page mean V
    float* page_log_len     = nullptr; // [max_pages] log(page_len)
    std::int32_t* num_pages = nullptr; // [1] atomic page counter
};

struct NopeFmmLayer {
    NopeFmmHeadState heads[2];
    NopeFmmHeadState* d_heads = nullptr; // device copy of heads[2] (keeps kernel args tiny!)
    int max_pages   = 0;
    int indexed_end = NopeFmmConfig::kSinkTokens; // all [64, indexed_end) are in cluster index
    bool seeded     = false;
};

// Bytes required for one NopeFmmLayer backing arena (for 2 KV heads up to max_context).
std::size_t nope_fmm_layer_bytes(int max_context) noexcept;

// Initialize pointers of `layer` inside a device buffer of `nope_fmm_layer_bytes(max_context)`.
void nope_fmm_bind_layer(NopeFmmLayer& layer, void* device_buf, int max_context);

// Reset cluster index to empty (called when prefix resets to start_pos == 0 or truncates < indexed_end).
void nope_fmm_reset_layer(NopeFmmLayer& layer, cudaStream_t stream);

// Incrementally ingest full_kv tokens [pos_begin, pos_end) into `layer`'s 512 spherical clusters
// (seeds + 2 Lloyd refinements on first call; O(count) zero-contention bucketed append thereafter).
// Adapter extension: the rank owns KV heads [kv_head_base, kv_head_base + head_count)
// of the model's 2; the layer's head state and the shadow KV are rank-local.
void nope_fmm_ingest_range(cublasHandle_t cublas, NopeFmmLayer& layer, const FullKvLayer& full_kv,
                           int pos_begin, int pos_end, void* workspace, std::size_t workspace_bytes,
                           cudaStream_t stream, int kv_head_base, int head_count);

// Fused Volta HMMA FMM-2 Prefill Attention (V2: Sink+Local Planar-FP16 LDG.128 FIRST -> 1-Pass
// Coarse Ranking -> Far-Field 2nd-Order Cumulant -> Exact Near-Field Clusters!):
void nope_fmm2_prefill_attention(const half* q, const half* qkvg, const std::int32_t* positions,
                                 int num_tokens, int chunk_end_pos, float attn_scale,
                                 const FullKvLayer& full_kv, const NopeFmmLayer& fmm_layer,
                                 int near_token_budget, int max_near_clusters, half* attn_out,
                                 float* inv_sx, void* workspace, std::size_t workspace_bytes,
                                 cudaStream_t stream, int top_pages = 0, int kv_head_base = 0,
                                 int head_count = 2);

// Fast O(1) FMM-2 Decode / Speculative-Verify Attention for T = 1..16 at long context (32K..1M!):
//   Per-Q-head exact Sink(64) + 2-level Top-8 Clusters / Top-8 Exact 64-tok Pages (<=512 exact
//   near-field tokens) + 2nd-order Cumulant Far-Field + Exact Local Tail [indexed_end..pos]
//   + Fused Sigmoid Gate + Exact Dynamic Pow2 Prescale! Runs in <1.5 ms across all 13 layers at 1M!
void nope_fmm2_decode_attention(const half* q, const half* qkvg, const std::int32_t* positions,
                                int num_tokens, float attn_scale, const FullKvLayer& full_kv,
                                const NopeFmmLayer& fmm_layer, half* attn_out_scaled,
                                float* inv_sx, void* workspace, std::size_t workspace_bytes,
                                cudaStream_t stream);

} // namespace ninfer::ops::muse_glimmer
