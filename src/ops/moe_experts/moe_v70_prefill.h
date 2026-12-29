#pragma once

// Basalt/Lapilli moe_v70 prefill experts on Volta tensor cores (sm_70), adapted to ninfer's
// GGUF MoE banks.  See moe_v70_prefill.cu for the exact arithmetic and constraints.
//
// Source: /tmp/opencode/lapilli-v100-src/src/prefill/moe_v70.cu,
//         /tmp/opencode/lapilli-v100-src/src/prefill/moe_v70_rows.cuh,
//         /tmp/opencode/lapilli-v100-src/include/basalt/prefill/moe_v70.hpp.

#include "ops/linear/gguf/ggml_bridge_args.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::moe_v70_prefill {

// NINFER_MOE_V70_PREFILL=1 (OFF by default), sm_70 only.
[[nodiscard]] bool enabled() noexcept;

// Whether a wide routed call can take the two fused launches (gate+up -> SiLU -> FP16 hidden,
// then down -> FP32 [hidden, pairs]) over its GGUF blocks with no FP16 weight slab in HBM.
[[nodiscard]] bool supported(const GgufExpertTable& gate, const GgufExpertTable& up,
                             const GgufExpertTable& down, int hidden, int width,
                             int tokens, int pairs, bool device_resident,
                             const float* expert_scales, const float* input_signs,
                             const float* middle_signs);

// Replaces the three gguf::moe_matrix_product calls plus SiLU/GLU quantization of a wide call.
// `routing` comes from gguf::moe_sort_routes over the same pairs; `x_plane` is the FP16 activation
// plane (plus factors[pairs]) from gguf::quantize_moe_matrix_activation; `h` is scratch
// [pairs, width] fp16; `down_p` receives the unweighted down products FP32 [hidden, pairs] in
// original pair order, ready for detail::launch_expert_sum. `tile0_device` is scratch
// [experts + 1] ints receiving each expert's first 128-row tile.
void run(const gguf::MoeRouting& routing, int experts, int pairs, int hidden, int width,
         const GgufExpertTable& gate, const GgufExpertTable& up, const GgufExpertTable& down,
         const void* x_plane, __half* h, float* down_p,
                       std::int32_t* tile0_device, cudaStream_t stream);

} // namespace ninfer::ops::moe_v70_prefill
