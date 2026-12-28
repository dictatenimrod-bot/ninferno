// The executor's Volta NVFP4 prefill branch's conversions (see prefill_glue.h): element-wise
// BF16 -> FP16 for the GEMM's operand and FP16 -> FP32 for its product. Both planes are
// [rows][columns] row-major, so each kernel is one coalesced read and one write per element.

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

} // namespace ninfer::models::muse_glimmer::volta