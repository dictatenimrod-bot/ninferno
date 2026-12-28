#pragma once

// Volta (sm_70) GQA-16 tensor-core attention for Muse Glimmer (32 Q heads / 2 KV heads,
// head_dim = 128), ported from the Apache-2.0 reference `gqa16_attention.cu` (vr-dense,
// namespace `ninfer::ops::muse_glimmer`). Pure CUDA throughout: no CUTLASS, no cuBLAS, so
// nothing is cut -- every kernel and device helper of the reference survives byte-identically
// in `gqa16_attention.cu`; only the host wrappers below are adapted (raw pointers + sizes +
// `cudaStream_t`, namespace `ninfer::models::muse_glimmer::volta`).
//
// The reference's KV-cache structs (taken verbatim, field order and layout comments included)
// are redeclared here instead of pulling in the upstream `ninfer/ops/muse_glimmer.h`, which
// also declared unrelated NVFP4 / CUTLASS entry points. `update_full_kv_boxes` is NOT part of
// this port: it lives in the reference's `norms_and_rope.cu`, not in `gqa16_attention.cu`.
//
// Attention paths (all with fused sigmoid output gate `out = attn * sigmoid(G)` and dynamic
// power-of-two pre-scale for the output projection):
//  - `gqa16_attention_gated_prescale`: decode (T <= 16) via the split-K HMMA unified launcher,
//    prefill (T > 16) via the HMMA V2/V3 / exact-skip prefill kernels.
//  - `gqa16_attention_batched_paged_gated_prescale`: batched multi-slot paged decode/verify
//    (T = 1..16 across independent slots, shared KV reads within a slot group).
//
// Layouts (as in the reference):
//  - `q` is [num_tokens, 32, 128] FP16; `qkvg` is [num_tokens, 8704] row-major per token
//    (Q[4096], K[256], V[256], G[4096]) and the gate G starts at offset 4608 per token.
//  - Sliding KV rings are cyclic [capacity, kv_heads, head_dim] (stride 256 halves);
//    `SlidingKvPool` slots occupy `capacity * 256` halves each in the shared rings.
//  - Full KV is contiguous or 64-token paged (see `FullKvLayer`); `dtype` selects FP16,
//    per-head-token INT8, or K8V4 (INT8 K + group-64 symmetric INT4 V).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

enum class KvCacheDType : std::uint8_t {
    FP16 = 0,
    INT8 = 1, // Per-head-token symmetric INT8 K & V (6.76 KiB/tok across 13 full layers)
    K8V4 = 2, // INT8 K + group-64 symmetric INT4 V (5.03 KiB/tok across 13 full layers)
};

// Sliding-window cyclic ring buffer for one layer (FP16, capacity W_cap >= 2048 + max_drafts).
// Layout: k_ring / v_ring [cap, kv_heads, head_dim] (stride = kv_heads * head_dim = 256 halves).
struct SlidingKvLayer {
    half* k_ring = nullptr;
    half* v_ring = nullptr;
    int capacity = 0;
};

// Full-attention KV cache for one layer (supports contiguous OR 64-tok paged pool; FP16/INT8/K8V4).
// Also stores exact per-64-token FP16 [k_min, k_max] interval boxes for NoPE exact block pruning!
// Box layout: k_box_min / k_box_max [num_phys_pages, kv_heads, head_dim], indexed by PHYSICAL page.
// When `block_table != nullptr`, logical token `pos` maps to physical token:
//   phys_pos = (block_table[pos >> 6] << 6) | (pos & 63).
struct FullKvLayer {
    static constexpr int kPageTokens = 64;
    KvCacheDType dtype               = KvCacheDType::INT8;
    half* k_f16                      = nullptr;
    half* v_f16                      = nullptr;
    std::int8_t* k_i8                = nullptr;
    std::int8_t* v_i8                = nullptr; // INT8: [N, 2, 128]; K8V4: packed 2xINT4 [N, 2, 64]
    half* k_scale                    = nullptr; // [N, 2]
    half* v_scale                    = nullptr; // INT8: [N, 2]; K8V4: [N, 2, 2] (2 groups of 64 dims)
    half* k_box_min                  = nullptr; // [num_phys_pages, 2, 128]
    half* k_box_max                  = nullptr; // [num_phys_pages, 2, 128]
    const std::int32_t* block_table  = nullptr; // optional [max_logical_pages] -> physical page ID
    int max_context                  = 0;
};

// Multi-slot contiguous sliding-window KV pool for batched multi-agent decode (B = 1..8).
// Slot `s` occupies [s * capacity * 256 .. (s+1) * capacity * 256) in k_rings and v_rings.
struct SlidingKvPool {
    half* k_rings = nullptr;
    half* v_rings = nullptr;
    int capacity  = 0;
    int max_slots = 1;
};

// GQA-16 attention with fused sigmoid gate + power-of-two prescale. Writes pre-scaled
// `attn_out_scaled` [num_tokens, 4096] (FP16) and `inv_sx` [num_tokens] (FP32); `workspace`
// backs the split-K partials (decode) and the planar FP16 dequant (prefill) and must be at
// least the caller's sizing. `enable_exact_prune` enables NoPE interval-box block pruning
// when exact [k_min, k_max] boxes are present. Asynchronous on `stream`.
void gqa16_attention_gated_prescale(const half* q, const half* qkvg, int num_tokens,
                                    const std::int32_t* positions, int max_kv_len,
                                    int sliding_window, float attn_scale,
                                    const SlidingKvLayer* sliding_kv, const FullKvLayer* full_kv,
                                    half* attn_out_scaled, float* inv_sx, void* workspace,
                                    std::size_t workspace_bytes, cudaStream_t stream,
                                    bool enable_exact_prune = true);

// Batched multi-slot paged GQA-16 decode/verify attention + fused sigmoid gate + pow2 prescale
// (T = 1..16 tokens across independent slots `slot_ids[t]` at positions `positions[t]`).
// When `tokens_per_slot > 1` (e.g. Batched DFlash2 W=2..8), every group of `tokens_per_slot`
// consecutive tokens sharing the same `slot_id` shares ONE KV read! Asynchronous on `stream`.
void gqa16_attention_batched_paged_gated_prescale(
    const half* q, const half* qkvg, int num_tokens, const std::int32_t* positions,
    const std::int32_t* slot_ids, int max_kv_len, int sliding_window, float attn_scale,
    const SlidingKvPool* sliding_pool, const FullKvLayer* full_kv,
    const std::int32_t* block_tables, int pool_pages, half* attn_out_scaled, float* inv_sx,
    void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
    bool enable_exact_prune = true, int tokens_per_slot = 1);

// Decode/verify page-screening budget (pages of 64 tokens; 0 = dense attention,
// -1 = automatic context-dependent budget, the default). `set_decode_exact_page_budget`
// overrides it at runtime; callers must drop captured decode graphs afterwards.
int decode_exact_page_budget() noexcept;
void set_decode_exact_page_budget(int pages) noexcept;
void set_exact_skip(float bits) noexcept;
void exact_skip_stats(unsigned long long out[6]);
void set_decode_screen_radius(float w) noexcept;

} // namespace ninfer::models::muse_glimmer::volta
