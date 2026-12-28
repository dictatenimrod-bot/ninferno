#pragma once

// Adapter glue for the executor's Volta NVFP4 prefill branch (NINFER_MUSE_VOLTA_PREFILL; not a
// portable kernel). The QPN-K64 GEMM of volta/nvfp4_prefill.h reads FP16 [t][k] token rows and
// writes its FP16 product [t][n] row-major (nvfp4_prefill.cu's epilogue stores out[row * n + col]),
// and the executor's product is FP32 [t][n] token-major as well: out[tok * N + n_idx], which
// sm70_epilogue.cuh writes (token * leading, leading = N) and swiglu and softcap read. Both
// planes therefore carry the same layout, and each conversion is element-wise: no transpose.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

// dst[i] = half(x[i]) for the `count` BF16 elements of [t][k] row-major x.
void volta_prefill_bf16_to_fp16(const __nv_bfloat16* x, half* dst, std::int64_t count,
                                cudaStream_t stream);

// dst[i] = float(src[i]) for the `count` FP16 elements of [t][n] row-major src.
void volta_prefill_f16_to_f32(const half* src, float* dst, std::int64_t count, cudaStream_t stream);

// out[t * width + j] = bf16(gate * sigmoid(gate) * up) for the `tokens` rows of the plain
// GEMM's stacked [gate; up] product gu[t][2 * width] (gate row j at gu[t * 2 * width + j],
// the up row at gu[t * 2 * width + width + j], as volta_nvfp4_prefill_gemm stores them and
// volta_nvfp4_prefill_swiglu's epilogue reads). The product reads as FP16 and the SwiGLU
// runs in FP32 per element, landing straight in the BF16 [t][width] plane the fused path's
// FP32 plane + f32_to_bf16 chain would have produced.
void volta_prefill_swiglu_f16(const half* gu, __nv_bfloat16* out, std::int64_t tokens, int width,
                              cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::volta