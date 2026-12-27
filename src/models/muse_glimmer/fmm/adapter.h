#pragma once

// Adapter glue between ninferno's Muse Glimmer executor and the volta-revival
// FMM-2 kernels (fmm/nope_fmm_volta.cu, Apache-2.0, ddominet/volta-revival-dense).
// The kernels themselves are theirs and run unmodified apart from rank-head
// parameters; this file only bridges data layouts:
//   * the executor's per-rank quantized KV -> a dense FP16 shadow KV in the
//     kernels' [pos][head][128] layout (written from the F16 staging rows
//     qkv_post already produces),
//   * the rank's FP32 q / [Q;K;V;gate] rows -> the kernels' full-width (32 Q
//     heads, 8704-row) FP16 buffers, only the rank's heads and the gate filled,
//   * the kernels' FP16 gated output -> the executor's BF16 `gated` rows.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::fmm_adapter {

inline constexpr int kQHeads       = 32;
inline constexpr int kHeadDim      = 128;
inline constexpr int kQkvgRows     = 8704; // [Q(4096); K(256); V(256); gate(4096)]
inline constexpr int kGateOffset   = 4608;
inline constexpr int kMinActivatePos = 8192;
inline constexpr int kIngestStep   = 16384;

// NINFER_MUSE_FMM_PREFILL (default off): route full-attention prefill pieces
// through the volta-revival FMM-2 HMMA kernels.
[[nodiscard]] bool fmm_prefill_enabled();

// Copy `tokens` F16 rows from a cache laid out [head][slot][128] (slot = position,
// `head_stride` elements per head) into a shadow laid out [pos][head][128].
void shadow_write(const __half* src_k, const __half* src_v, std::int64_t head_stride, int first,
                  int tokens, int kv_heads, __half* shadow_k, __half* shadow_v,
                  cudaStream_t stream);

// FP32 q [tokens][query_heads][128] -> FP16 q_full [tokens][32][128], the rank's
// heads at query_head_base. Other heads are left untouched (never read).
void build_full_q(const float* q, int tokens, int query_heads, int query_head_base,
                  __half* q_full, cudaStream_t stream);

// FP32 qkvg rows (gate at `gate_offset`, `query_heads` wide) -> FP16 qkvg_full
// [tokens][8704], only the gate rows at kGateOffset + (base + head) * 128 filled.
void build_full_gate(const float* qkvg, int tokens, int qkvg_rows, int gate_offset,
                     int query_heads, int query_head_base, __half* qkvg_full, cudaStream_t stream);

// FP16 attn_out [tokens][32][128] -> BF16 gated [tokens][query_heads][128].
void copy_gated(const __half* attn_out, int tokens, int query_heads, int query_head_base,
                __nv_bfloat16* gated, cudaStream_t stream);

// Workspace for nope_fmm_ingest_range (count = kIngestStep) and one prefill piece
// (planar rows = local_tail + prefill_chunk + 64, plus page-mass scratch).
[[nodiscard]] std::size_t fmm_workspace_bytes(int prefill_chunk);

} // namespace ninfer::models::muse_glimmer::fmm_adapter
