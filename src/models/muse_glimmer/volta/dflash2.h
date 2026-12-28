#pragma once

// Native Volta (sm_70) DFlash2 kernels for Muse Glimmer, ported from the Apache-2.0
// reference `dflash2_volta.cu` (vr-dense `ninfer::ops::muse_glimmer`).
//
// Geometry is fixed by the reference DFlash2 artifact (hidden 6656, 32 Q heads / 8 KV heads,
// head_dim 128, sliding window 2048, conv groups of 16, selector rank 256, top-16): the kernels
// bake these in, as the reference did. A divided-rank (Share) drafter with different head counts
// needs its own geometry; this header serves the whole-drafter path.
//
// What the reference pulled from outside and how it is adapted here:
//  - `DFlash2Config` constants -> `Geometry` below.
//  - `ninfer::ops::muse_glimmer::Nvfp4Matrix` / `Nvfp4EmbeddingMatrix` -> minimal compatible
//    structs below (same fields/layouts). The two host wrappers that used `nvfp4_linear` /
//    `nvfp4_linear_sliced_prefill` (which ninferno does not provide) take them as callbacks
//    (`Nvfp4LinearFn` / `Nvfp4LinearSlicedFn`); the kernels themselves are untouched.
//  - `DFlash2KvLayer` -> `KvLayer`; `DFlash2SampleControl` -> `SampleControl`.
//  - `ops/common/volta_mma.cuh` -> the repo's `models/muse_glimmer/fmm/volta_mma.cuh`
//    (same `ninfer::ops::volta_*` primitives). HMMA kernels are sm_70-only, as in the reference.
//  - The selector walk keeps the reference's fixed valid-vocab limit 202048 for codebook rows.
//  - No CUTLASS / cuBLAS appears in the reference file, so there was no fallback to drop.
//
// The generic `models/dflash2` drafter (SIMT Ops path) is not touched by this header; these are
// the tensor-core replacements for its attention / conv / selector / top-k stages.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

struct Geometry {
    static constexpr int kLayers       = 5;
    static constexpr int kHidden       = 6656;
    static constexpr int kFeatureDim   = 5 * kHidden; // 33280
    static constexpr int kIntermediate = 19968;
    static constexpr int kQueryHeads   = 32;
    static constexpr int kKvHeads      = 8;
    static constexpr int kHeadDim      = 128;
    static constexpr int kQuerySize    = kQueryHeads * kHeadDim; // 4096
    static constexpr int kKvSize       = kKvHeads * kHeadDim;    // 1024
    static constexpr int kQkvSize      = kQuerySize + 2 * kKvSize; // 6144
    static constexpr int kConvGroupSize = 16;
    static constexpr int kConvGroups   = kHidden / kConvGroupSize; // 416
    static constexpr int kConvDeltaRows = 4 * kConvGroups;         // 1664
    static constexpr int kSelectorRank = 256;
    static constexpr int kSelectorTopK = 16;
    static constexpr int kSlidingWindow = 2048;
    static constexpr int kMaxDrafts    = 15;
    static constexpr int kMaxBlockWidth = kMaxDrafts + 1; // 16
    static constexpr int kTaps         = 5;
    static constexpr std::int32_t kMaskToken = 201818;
    static constexpr float kRmsEps     = 1.0e-5f;
    static constexpr float kRopeTheta  = 500000.0f;
    static constexpr float kAttnScale  = 0.08838834764831845f; // 1 / sqrt(128)
};

// NVFP4 matrix as the reference `Nvfp4Matrix`: QPN prepacked codes [N/32][K/16][32] x 8B and
// scales [N/32][K/16][32] x 1B. Only the fields the host wrappers read are carried here; the
// linear itself is supplied by the caller through `Nvfp4LinearFn`.
struct Nvfp4Matrix {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    float inv_weight_divisor  = 1.0f; // 1.0f / weight_divisor
    int n = 0;
    int k = 0;
    bool prepacked = false;
};

// Native artifact block_scale_k16_m128x4_v1 embedding matrix (kept native for O(1) row lookup).
struct Nvfp4EmbeddingMatrix {
    const std::uint8_t* codes  = nullptr; // [vocab_rows, hidden / 2]
    const std::uint8_t* scales = nullptr; // BlockScaleK16M128x4 swizzled
    float inv_weight_divisor   = 1.0f;
    int vocab_rows             = 0;
    int hidden                 = 0; // must be Geometry::kHidden
};

// Sliding-window FP16 KV ring for one DFlash2 layer ([2048, 8, 128] per pointer).
struct KvLayer {
    half* k_ring = nullptr;
    half* v_ring = nullptr;
    int capacity = Geometry::kSlidingWindow;
};

// Device-resident control block for CUDA-Graph-safe greedy vs stochastic proposal.
struct SampleControl {
    float temperature  = 0.0f; // <= 0 => exact greedy argmax; > 0 => stochastic Top-16 q(x)
    float top_p        = 1.0f;
    std::uint64_t seed = 0;
};

// Caller's NVFP4 linear: out_f16[num_tokens, weight.n] = x_scaled @ weight^T, unscaling by
// inv_sx per token. Signature mirrors the reference `nvfp4_linear`.
using Nvfp4LinearFn = void (*)(const half* x_scaled, const float* inv_sx,
                               const Nvfp4Matrix& weight, half* out_f16, int num_tokens,
                               void* workspace, std::size_t workspace_bytes, cudaStream_t stream);
// Row-sliced variant for wide K (reference `nvfp4_linear_sliced_prefill`): writes
// [num_tokens, n_count] into out_f16 at column n_begin, stride out_ld, at most
// `max_slice_rows` rows per slice.
using Nvfp4LinearSlicedFn = void (*)(const half* x_f16, const Nvfp4Matrix& weight,
                                     int max_slice_rows, half* out_f16, int num_tokens,
                                     void* workspace, std::size_t workspace_bytes,
                                     cudaStream_t stream);

// One-time load conversions: BF16 -> FP16 / FP32.
void dflash2_convert_bf16_to_fp16(const __nv_bfloat16* src, half* dst, std::size_t count,
                                  cudaStream_t stream);
void dflash2_convert_bf16_to_fp32(const __nv_bfloat16* src, float* dst, std::size_t count,
                                  cudaStream_t stream);

// Capture one target layer's FP32 residual [num_tokens, 6656] into FP16 tap buffer
// [num_tokens, 5, 6656] at slice `tap_idx` (0..4).
void dflash2_capture_target_tap(const float* residual_f32, int num_tokens, int tap_idx,
                                half* taps_f16, cudaStream_t stream);

// Pow2 FP16 prescale on a row-major FP16 matrix [num_tokens, cols] (in-place or out-of-place).
void dflash2_prescale_fp16_rows(const half* src, int num_tokens, int cols, bool enable_prescale,
                                half* dst_scaled, float* inv_sx, cudaStream_t stream);

// RMSNorm (FP32 weight) on FP16 [num_tokens, hidden] -> FP16 + optional pow2 prescale.
void dflash2_rmsnorm_f16_prescale(const half* x_f16, const float* w_f32, float eps, int hidden,
                                  int num_tokens, bool enable_prescale, half* out_scaled,
                                  float* inv_sx, cudaStream_t stream);

// RMSNorm (FP32 weight) on FP32 residual [width, hidden] for tail tokens [1..width-1]
// -> writes BOTH unscaled FP16 (for hidden_projection) AND pow2-prescaled FP16 + inv_sx (LM head).
void dflash2_final_norm_pack_tail(const float* residual_f32, const float* w_f32, float eps,
                                  int hidden, int width, half* out_unscaled_f16,
                                  half* out_scaled_f16, float* inv_sx, cudaStream_t stream);

// Batched version for B slots of stride `slot_width` (packs B * (slot_width - 1) draft tails).
void dflash2_final_norm_pack_tail_batched(const float* residual_f32, const float* w_f32, float eps,
                                          int hidden, int batch_size, int slot_width,
                                          half* out_unscaled_f16, half* out_scaled_f16,
                                          float* inv_sx, cudaStream_t stream);

// NVFP4 token embedding lookup for the draft block [width] -> FP32 residual [width, 6656].
// If apply_weightless_rmsnorm, applies the weightless RMSNorm (eps=rms_eps).
void dflash2_embed_tokens_f32(const std::int32_t* token_ids, int width,
                              const Nvfp4EmbeddingMatrix& embed, bool apply_weightless_rmsnorm,
                              float rms_eps, float* residual_f32, cudaStream_t stream);

// Native Volta FP16 Tensor-Core HMMA small-T projection: out[T, N] = x[T, K] @ W[N, K]^T.
void dflash2_fp16_linear_small_t(const half* x_f16, const half* w_f16, int n, int k,
                                 int num_tokens, half* out_f16, cudaStream_t stream);

// Dynamic Grouped Conv Prepare: n = rmsnorm(residual, norm_w) -> n_f16; delta = n @ kernel_proj^T
// (Volta FP16 HMMA) -> [width, 1664]; side-0 2-tap conv on n_f16 -> pow2-prescaled prepared + inv_sx.
// When slot_width > 0, the 2-tap conv resets at every slot boundary.
void dflash2_dynamic_conv_prepare(const float* residual_f32, const float* norm_w_f32,
                                  const half* base_kernel_f16, const half* kernel_proj_f16,
                                  float eps, int width, half* n_scratch_f16,
                                  half* delta_scratch_f16, half* prepared_scaled_f16, float* inv_sx,
                                  cudaStream_t stream, int slot_width = 0);

// Dynamic Grouped Conv Finish + Residual Add: residual_f32 += side-1 2-tap conv(projected, delta).
void dflash2_dynamic_conv_finish_add(const half* projected_f16, const half* delta_f16,
                                     const half* base_kernel_f16, int width, float* residual_f32,
                                     cudaStream_t stream, int slot_width = 0);

// Context KV materialization: k_in, v_in [num_tokens, 1024] FP16. K RMSNorm + NeoX RoPE,
// appended to the 2048 ring.
void dflash2_ctx_kv_norm_rope_append(const half* k_in, const half* v_in, const float* key_norm_w,
                                     float eps, float rope_theta, const std::int32_t* positions,
                                     int num_tokens, const KvLayer& ring, cudaStream_t stream);

// Batched multi-slot context KV: scatters num_tokens (skipping valid_mask[t]==0) into slot
// slot_ids[t]'s ring (k_ring_slot0 + slot * slot_half_stride) in one launch.
void dflash2_ctx_kv_batched_norm_rope_append(const half* k_in, const half* v_in,
                                             const float* key_norm_w, float eps, float rope_theta,
                                             const std::int32_t* positions,
                                             const std::int32_t* slot_ids,
                                             const std::int32_t* valid_mask, int num_tokens,
                                             half* k_ring_slot0, half* v_ring_slot0,
                                             std::int64_t slot_half_stride, cudaStream_t stream);

// Draft Block QK-Norm + NeoX RoPE (in-place or out-of-place on q [width, 32, 128], k [width, 8, 128]).
void dflash2_block_qknorm_rope(const half* q_in, const half* k_in, const float* q_norm_w,
                               const float* k_norm_w, float eps, float rope_theta,
                               const std::int32_t* positions, int width, half* q_out, half* k_out,
                               cudaStream_t stream);

// Volta HMMA GQA-4 (32 Q / 8 KV) non-causal block + 2048 sliding-context attention.
// Reads ctx_end from device memory (d_ctx_end) with fixed num_splits (CUDA-Graph-safe).
void dflash2_gqa4_sliding_attention_prescale(const half* q, const half* block_k,
                                             const half* block_v, int width,
                                             const std::int32_t* positions,
                                             const std::int32_t* d_ctx_end, int num_splits,
                                             float attn_scale, const KvLayer& ring,
                                             half* out_scaled, float* inv_sx, void* workspace,
                                             std::size_t workspace_bytes, cudaStream_t stream);

// Batched multi-slot variant: B slots of width `slot_width <= 8` (B * slot_width <= 16),
// each attending to its own ring at k_ring_slot0 + d_slot_ids[b] * slot_half_stride.
void dflash2_gqa4_batched_sliding_attention_prescale(
    const half* q, const half* block_k, const half* block_v, int batch_size, int slot_width,
    const std::int32_t* positions, const std::int32_t* d_slot_ids, int num_splits, float attn_scale,
    const half* k_ring_slot0, const half* v_ring_slot0, std::int64_t slot_half_stride,
    half* out_scaled, float* inv_sx, void* workspace, std::size_t workspace_bytes,
    cudaStream_t stream);

// Workspace bytes for the split-K attention above (split_m / split_l / split_o layout).
std::size_t dflash2_gqa4_attention_workspace_bytes(int width, int num_splits);
std::size_t dflash2_gqa4_batched_attention_workspace_bytes(int batch_size, int slot_width,
                                                           int num_splits);

// Top-16 extraction from raw FP16 LM-head logits [num_drafts, padded_vocab] (no linear inside).
// Uses the two-stage slices+merge path when the workspace holds the partials, else the
// single-pass kernel; both give identical ids/order/scores.
void dflash2_lm_head_topk16_f16(const half* raw_logits, int padded_vocab, int valid_vocab,
                                float output_multiplier, int num_drafts, std::int32_t* top_ids,
                                float* top_scores, void* workspace, std::size_t workspace_bytes,
                                cudaStream_t stream);

// LM head (NVFP4, via `linear`) + Top-16 for K draft positions (K <= 15).
void dflash2_lm_head_topk16(const half* x_scaled, const float* inv_sx, const Nvfp4Matrix& head,
                            int valid_vocab, float output_multiplier, int num_drafts,
                            std::int32_t* top_ids, float* top_scores, void* workspace,
                            std::size_t workspace_bytes, cudaStream_t stream, Nvfp4LinearFn linear);

// Workspace bytes for dflash2_lm_head_topk16 (raw logits + two-stage partials).
std::size_t dflash2_lm_head_topk16_workspace_bytes(int num_drafts, int head_n);

// 16-warp coherent-path candidate selector walk (native FP16 HBM2 codebooks).
// Reads anchor_token & sample_ctrl from device memory (CUDA-Graph-safe).
// If q_probs_out != nullptr and sample_ctrl->temperature > 0, writes the exact 16-element
// proposal distribution q[i, 0..15] used to sample draft_tokens_out[i].
void dflash2_candidate_selector_walk(const std::int32_t* cand_ids, const float* unary_scores,
                                     const half* projected_hidden_f16,
                                     const std::int32_t* d_anchor_token, const half* pred_cb_f16,
                                     const half* succ_cb_f16, int num_drafts,
                                     std::int32_t* draft_tokens_out, float* confidence_out,
                                     cudaStream_t stream,
                                     const SampleControl* d_sample_ctrl = nullptr,
                                     float* q_probs_out = nullptr);

// Batched selector walk across B concurrent slots in ONE kernel launch (grid = B).
void dflash2_candidate_selector_walk_batched(const std::int32_t* cand_ids, const float* unary_scores,
                                             const half* projected_hidden_f16,
                                             const std::int32_t* d_anchor_tokens,
                                             const half* pred_cb_f16, const half* succ_cb_f16,
                                             int batch_size, int eff_k,
                                             std::int32_t* draft_tokens_out, float* confidence_out,
                                             cudaStream_t stream,
                                             const SampleControl* d_sample_ctrls = nullptr,
                                             float* q_probs_out = nullptr);

// Feature projection (NVFP4, via `linear` / `sliced_linear`): taps_scaled [num_tokens, 33280]
// -> out_f16 [num_tokens, 6656]. T <= 16 uses `linear`; larger T uses `sliced_linear` in
// 3328-row slices (reference behaviour).
void dflash2_feature_projection_linear(const half* taps_scaled, const float* inv_sx,
                                       const Nvfp4Matrix& feat_proj, half* out_f16, int num_tokens,
                                       void* workspace, std::size_t workspace_bytes,
                                       cudaStream_t stream, Nvfp4LinearFn linear,
                                       Nvfp4LinearSlicedFn sliced_linear);

} // namespace ninfer::models::muse_glimmer::volta
