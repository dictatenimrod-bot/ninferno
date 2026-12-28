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

} // namespace ninfer::models::muse_glimmer::volta