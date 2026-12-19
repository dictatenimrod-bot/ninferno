#pragma once

// Volta (sm_70) GDN chunked recurrence ported from volta-revival (INNOVATIONS.md item 20):
// 64-token chunks on native FP16 WMMA tensor cores with helper warps, a register-held block
// inverse and prefetched loads. On by default on sm_70; NINFER_GDN_VOLTA20=0 disables it.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net::chunked::volta20 {

struct Arguments {
    const __nv_bfloat16 *q, *k, *v;
    const float *g, *beta, *state_in;
    float* state_out;
    __nv_bfloat16* out;
    int qk_heads, value_heads, tokens;
    float scale;
};

// True unless NINFER_GDN_VOLTA20 is set to "0"; requires the current device to be sm_70.
// Cached per process.
bool enabled() noexcept;

// Workspace bytes for a launch of `(tokens / 64) * 64` tokens; 0 when tokens < 64.
std::size_t workspace_bytes(std::int32_t qk_heads, std::int32_t value_heads, std::int32_t tokens);

// Runs qk-prepare, wy/wu-prepare, state passing and chunk output on tokens rounded down to a
// multiple of 64 (caller handles the remaining tail with the recurrent kernel).
void launch(const Arguments& args, bool normalize_qk, void* workspace, std::size_t workspace_size,
            cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_net::chunked::volta20
