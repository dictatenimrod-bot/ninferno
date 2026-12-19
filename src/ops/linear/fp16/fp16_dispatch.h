#pragma once

// FP16 direct weights outside the sm_70 wide/small routes (community GGUF MTP heads keep their
// F16 matrices). The product runs the BF16 Linear route on a workspace copy rounded to BF16.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear_policy.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t fp16_conversion_bytes(std::int32_t output_rows,
                                                std::int32_t input_rows);

void fp16_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
