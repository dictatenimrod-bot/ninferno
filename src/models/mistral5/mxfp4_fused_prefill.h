#pragma once

// Fused MXFP4 prefill of Mistral 5 Nano's gateless routed experts on sm_70 (env-gated, OFF by
// default). See mxfp4_fused_prefill.cu: one launch replaces the up MXFP4 matrix product, the
// squared-ReLU rounding and the down activation quantizer, keeping the 4096-wide hidden row tiles
// in shared memory and writing only the FP16 plane the column-tiled down kernel consumes. No FP32
// hidden passes through HBM.

#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ninfer::models::mistral5::kernels {

// True when NINFER_MISTRAL5_MXFP4_FUSED=1 and this device runs sm_70 code.
bool mxfp4_fused_prefill_enabled();

// Computes up = MXFP4(w1) * (plane_up * factors_up), expert_relu2, and the q8_1-grid FP16 down
// activation plane [pairs][k_down] plus one power-of-two factor per pair. `plane_up` is the stock
// quantize_moe_matrix_activation(MXFP4, latent) result in routing order [pairs][k_up_padded], with
// `factors_up` after it. The same routing tiles as moe_matrix_sm70_launch(J) are consumed, so the
// caller's column-tiled down kernel reads `plane_down` and `factors_down` unchanged.
bool mxfp4_fused_prefill_up(const void* const* experts, int rows, int k, int k_up_padded,
                            int k_down, int pairs, int routes, int slots,
                            const ops::gguf::MoeRouting& routing,
                            const __half* plane_up, const float* factors_up,
                            void* plane_down, float* factors_down, cudaStream_t stream);

} // namespace ninfer::models::mistral5::kernels
