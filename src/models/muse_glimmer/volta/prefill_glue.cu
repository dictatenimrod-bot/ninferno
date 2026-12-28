// The executor's Volta NVFP4 prefill branch's conversions and SwiGLU epilogue (see
// prefill_glue.h): element-wise BF16 -> FP16 for the GEMM's operand, FP16 -> FP32 for its
// product, and the plain GEMM's FP16 [gate; up] product into the BF16 [t][width] plane. All
// planes are [rows][columns] row-major, so each kernel is one read and one write per element.

#include "models/muse_glimmer/volta/prefill_glue.h"

#include "core/device_launch.h"

#include <cstddef>

namespace ninfer::models::muse_glimmer::volta {
namespace {

constexpr std::int64_t kBlock = 256;

__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ x, half* __restrict__ dst,
                                    std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { dst[i] = __float2half(__bfloat162float(x[i])); }
}

__global__ void f16_to_f32_kernel(const half* __restrict__ src, float* __restrict__ dst,
                                  std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { dst[i] = __half2float(src[i]); }
}

// The plain GEMM's element-wise SwiGLU epilogue (see prefill_glue.h): gate and up rows of the
// [t][2 * width] product read as FP16, the product in FP32, one thread per output element.
// CUDA has no device sigmoidf; 1 / (1 + e^-g) is it, matching the fused kernel's
// __fdividef(g, 1 + __expf(-g)) to rounding.
__global__ void swiglu_f16_kernel(const half* __restrict__ gu, __nv_bfloat16* __restrict__ out,
                                  std::int64_t tokens, int width) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= tokens * std::int64_t(width)) { return; }
    const std::int64_t row = i / width;
    const int          j   = static_cast<int>(i % width);
    const std::int64_t at  = row * (2 * std::int64_t(width));
    const float gate       = __half2float(gu[at + j]);
    const float up         = __half2float(gu[at + width + j]);
    const float sig        = 1.0f / (1.0f + __expf(-gate));
    out[i] = __float2bfloat16(gate * sig * up);
}

} // namespace

void volta_prefill_bf16_to_fp16(const __nv_bfloat16* x, half* dst, std::int64_t count,
                                cudaStream_t stream) {
    if (count <= 0) { return; }
    const auto blocks = static_cast<int>((count + kBlock - 1) / kBlock);
    bf16_to_fp16_kernel<<<blocks, static_cast<int>(kBlock), 0, stream>>>(x, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void volta_prefill_f16_to_f32(const half* src, float* dst, std::int64_t count,
                              cudaStream_t stream) {
    if (count <= 0) { return; }
    const auto blocks = static_cast<int>((count + kBlock - 1) / kBlock);
    f16_to_f32_kernel<<<blocks, static_cast<int>(kBlock), 0, stream>>>(src, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void volta_prefill_swiglu_f16(const half* gu, __nv_bfloat16* out, std::int64_t tokens, int width,
                              cudaStream_t stream) {
    if (tokens <= 0 || width <= 0) { return; }
    const std::int64_t count  = tokens * std::int64_t(width);
    const auto         blocks = static_cast<int>((count + kBlock - 1) / kBlock);
    swiglu_f16_kernel<<<blocks, static_cast<int>(kBlock), 0, stream>>>(gu, out, tokens, width);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::muse_glimmer::volta