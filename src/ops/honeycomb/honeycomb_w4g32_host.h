#pragma once

// Host API of honeycomb_w4g32_mma_sm70.cu (compiled into ninfer_ops on sm_70).
// All routes are OFF unless NINFER_HONEYCOMB_W4G32=1.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::honeycomb_w4g32 {

[[nodiscard]] bool enabled() noexcept;

[[nodiscard]] std::size_t prepacked_bytes(int N_orig, int K) noexcept;

// Prepack a dense FP16 weight [N_orig, K] into [N_pad/32][K/32][576].
void prepack_fp16_w4(const __half* W, std::uint8_t* out, int N_orig, int K, int gated,
                     cudaStream_t stream);

// EPI 0: Y[M, out_stride] = X[M, K] @ W4^T [N, K].
void linear_plain(const std::uint8_t* W, const __half* X, __half* Y,
                  int M, int N, int K, int out_stride, cudaStream_t stream);

// EPI 1: Y[M, out_stride] = X @ W4^T + Bias[M, N].
void linear_bias(const std::uint8_t* W, const __half* X, const __half* Bias, __half* Y,
                 int M, int N, int K, int out_stride, cudaStream_t stream);

// EPI 2: paired 16-gate/16-up W, Y[M, out_stride] = silu(gate) * up [M, N/2].
void linear_gated_silu(const std::uint8_t* W, const __half* X, __half* Y,
                       int M, int N, int K, int out_stride, cudaStream_t stream);

void linear_gated_silu_bf16(const std::uint8_t* W, const __half* X, __nv_bfloat16* Y,
                            int M, int N, int K, int out_stride, cudaStream_t stream);

} // namespace ninfer::ops::honeycomb_w4g32
