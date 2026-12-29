#pragma once

// Basalt/Lapilli in-place dequant -> shared -> HMMA.884 (mma.sync.m8n8k4) projection
// as an opt-in alternative to sm70's FP16 32 MiB weight slab + cuBLAS route.
// Env NINFER_BASALT_V70=1|ON enables it; OFF by default (no existing path changes).
// Ported headers live in ops/linear/sm70/basalt_v70/ (from
// /tmp/opencode/backend-port/lapilli/); see matmul-v100.md for the design.

#include "ops/linear/sm70/sm70_project.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops::detail::sm70::basalt_v70 {

// True when NINFER_BASALT_V70 is enabled and the current device runs sm_70 code.
[[nodiscard]] bool enabled() noexcept;

// The dense formats whose weights are read in place with no FP16 slab materialization:
//   Q4_G64_FP16 / Q8_G32_FP16 (RowSplit, RowSplitPanel) and GGUF_Q8_0 (GgufBlocks).
[[nodiscard]] bool supports(const Weight& w, std::int32_t tokens) noexcept;

// Drop-in body for sm70::project().  Returns true when it handled the call;
// false means the caller keeps its existing dequantize()+cublasGemmEx()+epilogue route.
// Includes FP32 add-back for BF16 activations beyond +-65504 (saturated_part),
// matching sm70_gemm.cuh's wide products without materializing FP16 weights.
bool project(const Activation& x, const Weight& w,
             std::span<const Destination> destinations, cudaStream_t stream);

} // namespace ninfer::ops::detail::sm70::basalt_v70
