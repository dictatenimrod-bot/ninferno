#include "ops/linear/fp16/fp16_dispatch.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/linear/bf16/bf16_dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

__global__ void fp16_to_bf16_kernel(const __half* __restrict__ source,
                                    __nv_bfloat16* __restrict__ target, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    target[i] = __float2bfloat16_rn(__half2float(source[i]));
}

} // namespace

std::size_t fp16_conversion_bytes(std::int32_t output_rows, std::int32_t input_rows) {
    if (output_rows <= 0 || input_rows <= 0) {
        throw std::invalid_argument("linear: FP16 conversion needs positive dimensions");
    }
    const std::int64_t elements = static_cast<std::int64_t>(output_rows) *
                                  static_cast<std::int64_t>(input_rows);
    if (elements > std::numeric_limits<std::int64_t>::max() /
                       static_cast<std::int64_t>(sizeof(__nv_bfloat16))) {
        throw std::overflow_error("linear: FP16 conversion size overflows int64");
    }
    return static_cast<std::size_t>(elements * static_cast<std::int64_t>(sizeof(__nv_bfloat16)));
}

void fp16_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& workspace, cudaStream_t stream) {
    if (w.qtype != QType::FP16 || w.layout != QuantLayout::Contiguous || w.qdata == nullptr) {
        throw std::invalid_argument("linear: FP16 weight must be contiguous and non-null");
    }
    const std::int64_t elements = static_cast<std::int64_t>(w.n) * static_cast<std::int64_t>(w.k);
    DeviceSpan converted = workspace.alloc_bytes(fp16_conversion_bytes(w.n, w.k), 256);
    fp16_to_bf16_kernel<<<static_cast<unsigned>((elements + 255) / 256), 256, 0, stream>>>(
        static_cast<const __half*>(w.qdata), static_cast<__nv_bfloat16*>(converted.data), elements);
    CUDA_CHECK(cudaGetLastError());
    Weight bf16 = w;
    bf16.qtype  = QType::BF16;
    bf16.qdata  = converted.data;
    bf16_dispatch(x, bf16, out, policy, stream);
}

} // namespace ninfer::ops::detail
