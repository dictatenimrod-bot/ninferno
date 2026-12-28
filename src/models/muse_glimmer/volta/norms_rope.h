#pragma once

// Fused normalization + RoPE kernels for Muse Glimmer, ported from the Apache-2.0 reference
// `norms_and_rope.cu` (vr-dense). The kernels, their index arithmetic and their FP math are the
// reference's own, kept byte-identical; only the host wrappers are adapted: the reference's
// `Nvfp4EmbeddingMatrix` / `SlidingKvLayer` / `FullKvLayer` / `SlidingKvPool` structs and the
// `KvCacheDType` enum are flattened into raw pointers + sizes, and `KvCacheDType` becomes the
// plain `full_kv_mode` int the kernel already takes (0 = FP16, 1 = INT8, 2 = K8V4).
//
//  - `fused_nvfp4_embed_and_prenorm`: token embedding lookup over native BlockScaleK16M128x4
//    NVFP4 codes/scales -> weightless RMSNorm -> FP32 residual AND layer-0 pre-norm -> FP16
//    power-of-2 pre-scaled x + inv_sx. 1 CTA of 256 threads per token; hidden must be 6656.
//  - `fused_sandwich_norm_prescale`: r += rms_norm(sublayer_out, post_norm_w, post_eps), then
//    x = rms_norm(r, next_pre_norm_w, pre_eps) written as pre-scaled FP16 + inv_sx. Optional
//    directional ablation (unit `ablate_dir` [hidden], `ablate_strength`) replaces the sublayer
//    output by o - s * v * (v . o) in FP32 before its post norm. hidden must be 6656.
//  - `fused_qknorm_rope_kv_append`: weightless FP32 QK-norm (eps = rms_eps) + NeoX RoPE on the
//    half-split pairs (i, i+64) at angle pos * theta^(-2*idx/128) (`rope_theta` in the reference
//    sense; the host folds log(theta)/128 into what the kernel receives as its `rope_theta`
//    argument, same as the reference) + KV cache append to a sliding ring or a full FP16/INT8/K8V4
//    cache. `qkvg` is [num_tokens, 8704] row-major: Q [0,4096), K [4096,4352), V [4352,4608),
//    G [4608,8704). `q_out` is [num_tokens, 32, 128] FP16.
//  - `fused_qknorm_rope_batched_paged_kv_append`: the same fused step for a batch of tokens
//    spread over independent pool slots (`slot_ids[t]` indexes `block_tables`).
//  - `update_full_kv_boxes`: recomputes the exact FP16 [k_min, k_max] box of every 64-token
//    physical KV page touched by `positions[0 .. num_tokens)`. The append wrappers call it
//    themselves when the box pointers are non-null.
//
// All launches are asynchronous on `stream` and return before the work runs; errors are checked
// with CUDA_CHECK on the launch itself.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

// Fused NVFP4 embedding lookup -> weightless RMSNorm -> FP32 residual + layer-0 pre-norm ->
// power-of-2 pre-scaled FP16 output. `codes` is [vocab_rows, hidden/2] uint8, `scales` the
// BlockScaleK16M128x4-swizzled scale plane; `inv_weight_divisor` = 1.0 / weight_scale_divisor.
// `residual_f32`, `x_scaled_f16` and `inv_sx` hold num_tokens entries of hidden/hidden/1 floats,
// halves and floats respectively. Prescale is enabled only for num_tokens <= 16 (the reference's
// decode fast path); with it off, inv_sx is still written (1.0f). hidden must be 6656.
void fused_nvfp4_embed_and_prenorm(const std::int32_t* token_ids, const std::uint8_t* codes,
                                   const std::uint8_t* scales, float inv_weight_divisor,
                                   int vocab_rows, int hidden,
                                   const float* layer0_input_norm, float rms_eps, int num_tokens,
                                   float* residual_f32, half* x_scaled_f16, float* inv_sx,
                                   cudaStream_t stream);

// Fused sandwich norm + residual add + next pre-norm + power-of-2 FP16 pre-scale. `residual_f32`
// is updated in place. `force_prescale` overrides the num_tokens <= 16 heuristic; without a
// prescale `inv_sx[t]` is 1.0f. `ablate_dir`/`ablate_strength` are optional (nullptr / any).
// hidden must be 6656.
void fused_sandwich_norm_prescale(const half* sublayer_out_f16, float* residual_f32,
                                  const float* post_norm_w, float post_eps,
                                  const float* next_pre_norm_w, float pre_eps,
                                  half* x_scaled_f16, float* inv_sx, int hidden, int num_tokens,
                                  cudaStream_t stream, bool force_prescale = false,
                                  const float* ablate_dir = nullptr, float ablate_strength = 0.0f);

// Fused QK-norm + NeoX RoPE + KV append, single slot. Sliding-layer KV goes through
// `s_k_ring`/`s_v_ring` ([capacity, 2, 128] halves each, slot 0); full-cache KV through the
// `f_*` pointers with `full_kv_mode` (0 FP16, 1 INT8, 2 K8V4); pass nullptr for a mode not in
// use. `f_block_table`/`f_pool_pages` are optional (nullptr/0 = contiguous full cache, slot 0);
// `f_max_ctx` bounds the positions that get appended. When `k_box_min`/`k_box_max` are given the
// touched pages' exact boxes are refreshed in the same call.
void fused_qknorm_rope_kv_append(
    const half* qkvg, const std::int32_t* positions, bool apply_rope, float rope_theta,
    float rms_eps, half* q_out, int num_tokens,
    half* s_k_ring, half* s_v_ring, int s_cap,
    int full_kv_mode, half* f_k_f16, half* f_v_f16, std::int8_t* f_k_i8, std::int8_t* f_v_i8,
    half* f_k_scale, half* f_v_scale, const std::int32_t* f_block_table, int f_pool_pages,
    int f_max_ctx, half* k_box_min, half* k_box_max,
    cudaStream_t stream);

// Batched paged variant: `slot_ids[t]` selects pool slot `s` (K/V ring rows and block-table rows
// indexed by it, ring stride s_slot_stride = capacity * 256 halves), `block_tables` is
// [num_slots, pool_pages] of logical->physical page ids. Same KV-mode flattening as above; boxes
// are refreshed through the batched kernel when `k_box_min`/`k_box_max` are given.
void fused_qknorm_rope_batched_paged_kv_append(
    const half* qkvg, const std::int32_t* positions, const std::int32_t* slot_ids, bool apply_rope,
    float rope_theta, float rms_eps, half* q_out, int num_tokens,
    half* s_k_rings, half* s_v_rings, int s_capacity, std::int64_t s_slot_stride,
    int full_kv_mode, half* f_k_f16, half* f_v_f16, std::int8_t* f_k_i8, std::int8_t* f_v_i8,
    half* f_k_scale, half* f_v_scale, const std::int32_t* block_tables, int pool_pages,
    int f_max_ctx, half* k_box_min, half* k_box_max,
    cudaStream_t stream);

// Recompute exact FP16 [k_min, k_max] for every 64-token block touched by positions[0..num_tokens)
// (boxes indexed by PHYSICAL page: [num_phys_pages, 2, 128]). Exact even when speculative drafts
// overwrite partial blocks or KV is paged.
void update_full_kv_boxes(int full_kv_mode, const half* k_f16, const std::int8_t* k_i8,
                          const half* k_scale, const std::int32_t* block_table, int max_ctx,
                          const std::int32_t* positions, int num_tokens, half* k_box_min,
                          half* k_box_max, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::volta