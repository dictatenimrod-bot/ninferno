#pragma once

// Muse Glimmer's own kernels. Activations are token-major: the FP32 residual h[t][i], BF16
// projection inputs x[t][k] (a [K, T] Tensor), the projections' FP32 rows y[t][n].

#include "models/muse_glimmer/kv_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::kernels {

// The rows kernels below take a width of whole 512-value steps up to 16384 (a thread holds four
// float4s of a row).

// An NVFP4 matrix as stored: E2M1 codes [rows][k / 2] (the even value in the low nibble), E4M3
// scales of 16 values in the K16M128x4 tiles (ops/linear/nvfp4/nvfp4_layout.h), value =
// e2m1 * e4m3 * inverse_divisor. A fractional Q4 table holds its scale and offset in each
// 132-byte block instead and rounds to BF16 before the embedding norm; a BF16 table (a GGUF's)
// holds its values.
struct TokenRows {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    int rows = 0, k = 0;
    float inverse_divisor = 1.0f;
    bool fractional = false;
    bool bf16       = false;
};

// Token rows of a stored table: for ids[t] (< table.rows), its decoded row e. With h,
// h[t] = e * rsqrt(mean(e^2) + eps) (the weightless norm of the release's embedding); with raw,
// raw[t] = bf16(e) (the rows a DFlash2 drafter reads).
void embed(const TokenRows& table, const std::int32_t* ids, int tokens, float eps, float* h,
           __nv_bfloat16* raw, cudaStream_t stream);

// y[t] = x[t] * rsqrt(mean(x[t]^2) + eps) * w (w null: no gain), as BF16 rows (out) and FP32 rows
// (f32), each when given.
void rms_norm(const float* x, const float* w, int hidden, int tokens, float eps,
              __nv_bfloat16* out, float* f32, cudaStream_t stream);

// The rows src[i] ([count][hidden] FP32) into h at rows rows[i]: image and video features take
// their placeholders' places after the embedding's norm.
void scatter_rows(const float* src, const std::int32_t* rows, int count, int hidden, float* h,
                  cudaStream_t stream);

// The attention input of one block after its [Q; K; V; gate] product (FP32 rows of
// 2 Hq D + 2 Hkv D): per head, Q and K normed without a gain, Q times q_scale; with inv_freq both
// rotated by NeoX pairs (i, i + D/2) at angle position * inv_freq[i]; Q to FP32 [T][Hq][D], K and V
// to the F16 cache slots of their positions. Width 128.
struct QkvArgs {
    const float* qkvg = nullptr;
    int tokens = 0, query_heads = 0, kv_heads = 0;
    float eps = 1e-5f, q_scale = 1.0f;
    const std::int32_t* positions = nullptr; // [T]
    const float* inv_freq         = nullptr; // [D/2]; null: no rotation
    float* q_out                  = nullptr; // [T][Hq][D]
    // Cache element (d, slot, head, sequence) at base + sequence * seq_stride + head * head_stride
    // + slot * D + d; slot = position, or position % ring for a ring.
    __half* k_cache = nullptr;
    __half* v_cache = nullptr;
    std::int64_t seq_stride = 0, head_stride = 0;
    const std::int32_t* sequences = nullptr; // [T]; null: every token is `sequence`'s
    int sequence = 0;
    int ring     = 0;
    // [T]; the position whose slot token t's K and V take, when it is not the token's own.
    const std::int32_t* slots = nullptr;
};
void qkv_post(const QkvArgs& args, cudaStream_t stream);

// A quantized full block's decode: qkv_post's query heads (with the rotated-query Hadamard when
// the key plane is rotated) and its KV heads encoded straight into the block's K and V planes.
// The K and V rows round through F16 as they did through the staging rows.
struct QkvQuantizedArgs {
    QkvArgs qkv;
    KvPlaneView k_plane, v_plane;
    const std::int32_t* sequences = nullptr; // [tokens]
};
void qkv_post_quantized(const QkvQuantizedArgs& args, cudaStream_t stream);

// The gated attention output, the o-projection's input: out[t][j] = bf16(attn[t][j] *
// sigmoid(qkvg[t][gate + j])) for j < width, the attention rows FP32 [T][width] or BF16 (in place
// when out == attn_bf16).
struct GateArgs {
    const float* attn               = nullptr;
    const __nv_bfloat16* attn_bf16  = nullptr;
    const float* qkvg               = nullptr;
    int qkvg_stride = 0, gate = 0, width = 0, tokens = 0;
    __nv_bfloat16* out = nullptr;
};
void gate(const GateArgs& args, cudaStream_t stream);

// The prompt attention mask, F16 [tokens][slots] (models/flint/kernels.h's convention): 0 where
// the query at position first + t sees slot s, -inf elsewhere; ring 0 a linear cache, else a ring
// of `ring` slots with a window of `window` positions; `starts` and `shared` lay out branches.
void build_mask(__half* mask, int tokens, int slots, int first, int ring, int window,
                cudaStream_t stream, const std::int32_t* starts = nullptr, int shared = 0);

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);

// dst[i] = src[i] for n values (a capturable copy across peer ranks).
void copy_floats(const float* src, float* dst, std::int64_t n, cudaStream_t stream);

// Copies the K and V rows of positions [begin, end) of one sequence from one ring to another.
struct RingCopyArgs {
    const __half* src_k = nullptr;
    const __half* src_v = nullptr;
    __half* dst_k       = nullptr;
    __half* dst_v       = nullptr;
    std::int64_t src_head_stride = 0, dst_head_stride = 0;
    int src_ring = 0, dst_ring = 0, kv_heads = 0, head_dim = 0, begin = 0, end = 0;
};
void ring_copy(const RingCopyArgs& args, cudaStream_t stream);

// One token per row b of `batch` at positions[b] of sequence sequences[b]: attention over its
// sequence's F16 cache (linear: positions 0..p; ring: the window ending at p) or quantized planes
// (a linear cache only), split over `splits` key ranges and merged, then gated:
// out[b][j] = bf16(o[b][j] * sigmoid(gate[b * gate_stride + j])). Width 128, sixteen query heads
// per KV head.
struct TreeCommit {
    struct Layer {
        __half *keys, *values;
        std::int64_t stride;
        int ring;
    } layers[52];
    int path[16];
    int base, count, heads, blocks;
};

void compact_tree(const TreeCommit& args, cudaStream_t stream);

struct DecodeAttentionArgs {
    // For one verification tree, the ancestor rows (including self) at each depth.
    const std::int32_t* paths = nullptr;
    const float* q         = nullptr; // [B][Hq][D]
    const __half* k_cache  = nullptr;
    const __half* v_cache  = nullptr;
    KvPlaneView k_plane, v_plane;
    std::int64_t seq_stride = 0, head_stride = 0;
    const std::int32_t* sequences = nullptr; // [B]
    const std::int32_t* positions = nullptr; // [B]
    int batch = 0, query_heads = 0, kv_heads = 0;
    int ring = 0, window = 0;
    int splits  = 1;
    float scale = 1.0f;
    const float* gate = nullptr;
    int gate_stride   = 0;
    float* partial = nullptr;     // workspace: decode_attention_workspace_floats
    bool pair_rows = false;       // share identical INT8 splits across adjacent verification rows
    __nv_bfloat16* out = nullptr; // [B][Hq * D]
    // Decode page-screening (NINFER_MUSE_DECODE_SCREEN_PAGES; 0 = dense, the default). When set
    // and eligible (linear cache, single rows, no verification tree), decode_attention first
    // ranks the 64-token pages of each row's KV head by an upper bound of its attention score
    // (q . centroid + ||q||_1 * (max |K| + ||centroid||_inf), the centroid and per-page max |K|
    // accumulated by update_page_stats_* as rows are written) and attends over the sink page,
    // the last page and the top-(budget - 2) distant pages only. Null pointers disable it.
    const float* screen_sum = nullptr;    // [sequences][kv_heads][pages][D]: K sums per page
    const float* screen_max = nullptr;    // [sequences][kv_heads][pages]: max |K_d| per page
    int screen_budget       = 0;          // pages kept per (row, kv head); < 2: dense
    int screen_max_pages    = 0;          // ceil(slots / 64), the scores' row length
    float* screen_scores    = nullptr;    // workspace: [B][kv_heads][screen_max_pages]
    std::int32_t* screen_pages = nullptr; // workspace: [B][kv_heads][screen_budget] logical pages
    std::int32_t* screen_count = nullptr; // workspace: [B][kv_heads], 0 = dense for that row
};
// The 64-token pages decode page-screening ranks.
constexpr int kScreenPageTokens = 64;
[[nodiscard]] std::size_t decode_attention_workspace_floats(int batch, int query_heads,
                                                            int splits);
void decode_attention(const DecodeAttentionArgs& args, cudaStream_t stream);
// The configured decode page-screening budget from NINFER_MUSE_DECODE_SCREEN_PAGES
// (0, the default, is dense attention).
[[nodiscard]] int decode_screen_budget();

// Accumulates newly written F16 K rows into a page's sum and max |K|: one call per KV write
// (prefill pieces and decode appends). `sum` and `max_abs` are laid out [sequences][heads]
// [pages][D] and [sequences][heads][pages], a page holding kScreenPageTokens slots from
// `slot`. The slot of row t is slots[t] when given, else positions[t] (the qkv_post rule);
// `pages` is ceil(slots / kScreenPageTokens) for the cache the rows land in. The FMM-2
// foundation outputs (NINFER_MUSE_FMM_STATS, default off) are laid out [sequences][heads]
// [pages][D]: `sum2` accumulates K^2 (variance = sum2/n - mean^2), and `box_min`/`box_max`
// hold the per-dimension interval of the page's keys. Every output is independent: null ones
// are skipped, so a caller builds only what its flags ask for. `box_min`/`box_max` must start
// at +inf/-inf (the accumulations take the extremum, never reset).
struct PageStatsF16Args {
    const __half* k_cache = nullptr;
    std::int64_t seq_stride = 0, head_stride = 0;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    const std::int32_t* slots     = nullptr;
    int sequence = 0, tokens = 0, heads = 0, pages = 0;
    float* sum     = nullptr;
    float* max_abs = nullptr;
    float* sum2    = nullptr;
    float* box_min = nullptr;
    float* box_max = nullptr;
    float* fmm_sum = nullptr; // FMM-2's own K sums (same layout as `sum`): the page means
};
void update_page_stats_f16(const PageStatsF16Args& args, cudaStream_t stream);
// The same, reading the rows just encoded into a K plane (decode appends and prefill pieces
// whose staging went through kv_store): the statistics then live in the plane's stored
// (possibly Hadamard-rotated) key space, which is the space the decode queries use too.
struct PageStatsPlaneArgs {
    KvPlaneView k_plane;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence = 0, tokens = 0, heads = 0, pages = 0;
    float* sum     = nullptr;
    float* max_abs = nullptr;
    float* sum2    = nullptr;
    float* box_min = nullptr;
    float* box_max = nullptr;
    float* fmm_sum = nullptr; // FMM-2's own K sums (same layout as `sum`): the page means
};
void update_page_stats_plane(const PageStatsPlaneArgs& args, cudaStream_t stream);
// Whether the FMM-2 page-statistics foundation (sum2 and k_box min/max per page, built by
// update_page_stats_* alongside the screen statistics) is enabled via NINFER_MUSE_FMM_STATS
// (default off).
[[nodiscard]] bool fmm_stats_enabled();

// The V half of the FMM-2 page statistics: sums of V rows per page, [sequences][heads]
// [pages][D] (mean V = vmean / rows in the page), built by update_page_vmean_* at the same
// KV writes as the K statistics. The far-field cumulant term of an FMM-2 prefill weighs a
// page's mean V by the page's approximate softmax mass, so the prefill needs the V sums in
// the same (possibly rotated) key space as the K statistics.
struct PageStatsV16Args {
    const __half* v_cache = nullptr;
    std::int64_t seq_stride = 0, head_stride = 0;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    const std::int32_t* slots     = nullptr;
    int sequence = 0, tokens = 0, heads = 0, pages = 0;
    float* vmean = nullptr;
};
void update_page_vmean_f16(const PageStatsV16Args& args, cudaStream_t stream);
struct PageStatsVPlaneArgs {
    KvPlaneView v_plane;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence = 0, tokens = 0, heads = 0, pages = 0;
    float* vmean = nullptr;
};
void update_page_vmean_plane(const PageStatsVPlaneArgs& args, cudaStream_t stream);

// FMM-2 prefill (fmm_prefill.cu, NINFER_MUSE_FMM_PREFILL, default off): a prefill piece's
// queries attend over the pages below `indexed_end` (a multiple of 64) by their second-order
// cumulant (page mean and diagonal variance from fmm_sum/fmm_sum2, mean V from fmm_vmean) and
// over the local tail [indexed_end, first + tokens) exactly, dequantized into the planar
// F16 workspace `local_k`/`local_v` ([local_len][kv_heads][D]). Writes the normalized
// pre-gate attention to `out` [tokens][query_heads][D], like gguf::flash_attention.
struct FmmPrefillArgs {
    const float* q = nullptr;                 // [tokens][query_heads][D]
    const std::int32_t* positions = nullptr;  // [tokens]
    int tokens = 0, query_heads = 0, kv_heads = 0, sequence = 0;
    int first = 0;                            // piece start position
    int indexed_end = 0;                      // indexed pages are [0, indexed_end)
    float scale = 1.0f, var_gain = 1.0f;
    const __half* k_cache = nullptr, *v_cache = nullptr; // F16 source (quantized = false)
    std::int64_t seq_stride = 0, head_stride = 0;
    KvPlaneView k_plane, v_plane;             // plane source (quantized = true)
    bool quantized = false;
    const float* page_sum = nullptr;          // [sequence][kv_heads][pages][D]
    const float* page_sum2 = nullptr;
    const float* page_vmean = nullptr;
    int pages = 0;
    float* out = nullptr;
    __half* local_k = nullptr, *local_v = nullptr; // workspace, local_len rows each
};
void fmm_prefill(const FmmPrefillArgs& args, cudaStream_t stream);
[[nodiscard]] bool fmm_prefill_enabled();
[[nodiscard]] int fmm_prefill_local_tail();
[[nodiscard]] int fmm_prefill_min_pos();
[[nodiscard]] float fmm_prefill_var_gain();

// Encodes F16 rows into a quantized plane (models/flint/kernels.h's kv_store).
struct KvStoreArgs {
    const __half* src             = nullptr;
    std::int64_t src_head_stride  = 0;
    int src_first                 = 0;
    const std::int32_t* dst_slots = nullptr;
    int dst_first                 = 0;
    const std::int32_t* sequences = nullptr;
    int sequence = 0, rows = 0, heads = 0;
    KvPlaneView dst;
};
void kv_store(const KvStoreArgs& args, cudaStream_t stream);

// Decodes slots [begin, end) of one sequence's quantized plane into F16 rows.
struct KvLoadArgs {
    KvPlaneView src;
    int sequence = 0, begin = 0, end = 0, heads = 0;
    __half* dst                  = nullptr;
    std::int64_t dst_head_stride = 0;
};
void kv_load(const KvLoadArgs& args, cudaStream_t stream);

// A sublayer's output y (FP32 [T][H], its projection's rows) into the residual, and the input of
// what follows:
//   y        -= strength * direction * (direction . y)      (with a direction: the ablation)
//   h        += rms_norm(y, post_eps) * post_norm
//   next_out  = bf16(rms_norm(h, next_eps) * next_norm)     (and/or next_f32, FP32)
struct TailDirections {
    const float* vectors          = nullptr; // [count, hidden]
    const std::uint32_t* owners   = nullptr;
    const float* scales           = nullptr; // [sequence, adapters], includes alpha
    const std::int32_t* sequences = nullptr;
    int count = 0, adapters = 0;
};

struct TailArgs {
    TailDirections lora{};
    float* h       = nullptr;
    const float* y = nullptr;
    int hidden = 0, tokens = 0;
    const float* direction = nullptr;
    float strength         = 0.0f;
    const float* post_norm = nullptr;
    float post_eps         = 1e-8f;
    const float* next_norm = nullptr;
    float next_eps         = 1e-5f;
    __nv_bfloat16* next_out = nullptr;
    float* next_f32         = nullptr;
    // Multiplies y before the ablation/norm/residual: tensor-parallel ranks that replicate an
    // attention share (more ranks than KV heads) pass 1/replicas so the summed output is exact.
    float y_scale = 1.0f;
    // A drafter tap: row t's updated residual h as BF16 at tap + t * tap_stride.
    __nv_bfloat16* tap = nullptr;
    int tap_stride     = 0;
};
void tail(const TailArgs& args, cudaStream_t stream);

// out[t][r] = bf16(silu(x[t][r]) * x[t][width + r]) for rows of [2 * width] FP32 values and
// [stride] outputs.
void swiglu(const float* x, int tokens, int width, __nv_bfloat16* out, int stride,
            cudaStream_t stream);

// The capped logits of `columns` head planes (FP32 [columns][stride]):
// out[c][i] = bf16(cap * tanh(plane[c][i] * multiplier / cap)) for i < vocab, a column every
// `out_stride` values of out.
void softcap(const float* plane, int stride, int vocab, int columns, float multiplier, float cap,
             __nv_bfloat16* out, int out_stride, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::kernels
