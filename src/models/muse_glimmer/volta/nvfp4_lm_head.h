#pragma once

// Native Volta (sm_70) LM-head, small-T HMMA and fused SwiGLU-prescale kernels for Muse
// Glimmer, ported from the Apache-2.0 reference `nvfp4_volta_linear.cu` (vr-dense,
// namespace `ninfer::ops::muse_glimmer`). No CUTLASS, no cuBLAS: every host below only
// launches the reference's own CUDA kernels.
//
//  - `nvfp4_lm_head_softcap` / `nvfp4_lm_head_softcap_topk32`: the T=1 QPN-K64 softcap
//    kernel (argmax or FP32 logits), the small-T HMMA raw-logit path, `final_argmax` /
//    `softcap_and_argmax_f16_rows`, and the two-stage exact top-32 extractor.
//  - `nvfp4_linear` (T <= 16 only): the T=1 CTA GEMV, the T<=8 HMMA and the T=9..16 HMMA.
//    The reference's T > 16 CUTLASS dequant+GEMM path is not ported; it throws.
//  - `nvfp4_fused_swiglu_prescale` / `nvfp4_fused_swiglu_prescale_split` (T <= 16 only):
//    the T=1 dual-row CTA kernel and the dual gate+up HMMA kernels feeding a
//    power-of-two prescale. The stacked variant's T > 16 CUTLASS interleaved-SwiGLU path
//    is not ported; it throws.
//  - The `interleaved_swiglu_f16_vec8_kernel` and `swiglu_f16_prescale_batch_kernel`
//    device kernels are kept byte-identical (their only reference caller was a CUTLASS
//    host wrapper, so they ship without a host entry point here).
//
// `VoltaNvfp4Matrix` is the QPN-K64 packed weight from `nvfp4_prefill.h` (included
// below, not redefined). The HMMA kernels are sm_70-only (guarded by
// `__CUDA_ARCH__ == 700`, as in the reference); the GEMV / LM-head / top-k kernels are
// portable CUDA. Host wrappers launch on the given stream and return before the work
// runs. `workspace` / `workspace_bytes` are caller-owned device scratch, sized per the
// upstream layout (see the .cu); passing too little throws before any launch.

#include "models/muse_glimmer/volta/nvfp4_prefill.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

// Fused LM Head (202112 x 6656 NVFP4) + output_multiplier + tanh softcap + optional
// greedy argmax. Only evaluates valid_vocab (202048) rows. If logits_f32 != nullptr,
// writes softcapped FP32 logits [num_tokens, valid_vocab]; if argmax_out != nullptr,
// writes greedy argmax token_id [num_tokens]. Any num_tokens is handled by chunking
// into <= 16-token launches. For num_tokens == 1, `workspace` needs at least
// 2 * ceil(valid_vocab / 32) * 4 bytes when argmax_out != nullptr; for 2..16 tokens it
// needs num_tokens * head.n * 2 bytes (raw FP16 logits).
void nvfp4_lm_head_softcap(const half* x_scaled, const float* inv_sx, const VoltaNvfp4Matrix& head,
                           int valid_vocab, float output_multiplier, float softcap, int num_tokens,
                           float* logits_f32, std::int32_t* argmax_out, void* workspace,
                           std::size_t workspace_bytes, cudaStream_t stream);

// Exact GPU Top-32 Softcapped LM Head (T=1..16, CUDA-graph-safe). Optionally subtracts
// per-vocab penalty_f32[valid_vocab] after softcap (nullptr = no penalties). When
// slot_ids != nullptr, penalty_f32 is indexed per slot as
// `penalty_f32[slot_ids[t] * valid_vocab + v]`. Outputs sorted descending
// top32_ids[num_tokens, 32] and top32_vals[num_tokens, 32].
void nvfp4_lm_head_softcap_topk32(const half* x_scaled, const float* inv_sx,
                                  const VoltaNvfp4Matrix& head, int valid_vocab,
                                  float output_multiplier, float softcap,
                                  const float* penalty_f32, int num_tokens,
                                  std::int32_t* top32_ids, float* top32_vals, void* workspace,
                                  std::size_t workspace_bytes, cudaStream_t stream,
                                  const std::int32_t* slot_ids = nullptr);

// Volta NVFP4 Linear Projections for T <= 16 (input x_scaled is FP16 pre-scaled by
// 1/inv_sx[t]); output out_f16 [num_tokens, N] unscaled, exact. num_tokens > 16 throws
// (the reference's wide-prefill CUTLASS path is not ported). `workspace` is unused for
// T <= 16. Requires a QPN-prepacked weight.
void nvfp4_linear(const half* x_scaled, const float* inv_sx, const VoltaNvfp4Matrix& weight,
                  half* out_f16, int num_tokens, void* workspace, std::size_t workspace_bytes,
                  cudaStream_t stream);

// Fused NVFP4 Gate+Up SwiGLU + dynamic power-of-two pre-scale for the down projection,
// T <= 16 only. `gate_up_weight` is stacked [2 * inter, hidden] (gate = [0, inter),
// up = [inter, 2 * inter)); writes pre-scaled silu(gate) * up -> h_scaled
// [num_tokens, inter] (FP16) and inv_sh [num_tokens]. `workspace` must hold
// num_tokens * inter floats (the FP32 h_f32 scratch). num_tokens > 16 throws.
void nvfp4_fused_swiglu_prescale(const half* x_scaled, const float* inv_sx,
                                 const VoltaNvfp4Matrix& gate_up_weight, half* h_scaled,
                                 float* inv_sh, int num_tokens, void* workspace,
                                 std::size_t workspace_bytes, cudaStream_t stream);

// Fused NVFP4 Gate+Up SwiGLU for SEPARATE gate & up NVFP4 matrices (with distinct
// weight_divisors, e.g. DFlash2 layers), T = 1..16. `workspace` must hold
// num_tokens * inter floats (the FP32 h_f32 scratch).
void nvfp4_fused_swiglu_prescale_split(const half* x_scaled, const float* inv_sx,
                                       const VoltaNvfp4Matrix& gate_weight,
                                       const VoltaNvfp4Matrix& up_weight, half* h_scaled,
                                       float* inv_sh, int num_tokens, void* workspace,
                                       std::size_t workspace_bytes, cudaStream_t stream);

// Workspace sizing helper (covers CUTLASS FP16 dequant + FlashDecoding split-K scratch
// in the reference; kept byte-identical as a pure size calculation).
[[nodiscard]] std::size_t muse_glimmer_workspace_bytes(int max_prefill_chunk, int max_context);

} // namespace ninfer::models::muse_glimmer::volta
