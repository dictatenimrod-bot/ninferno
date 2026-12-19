#pragma once

// Opt-in sm_70 flash-attention prompt route. Off unless NINFER_SM70_FLASH_PROMPT is set to a
// non-empty value other than "0"; the staged FP16 K/V are fed to the existing llama.cpp
// flash_attn_ext_f16 bridge (ops/linear/gguf/ggml_fattn.h), the same kernel the
// gqa_attention_volta_flash.cu route of the volta-revival fork drives.

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "ninfer/kv_cache_storage.h"

namespace ninfer {
struct Tensor;
struct PagedKVBatchLayerView;
} // namespace ninfer

namespace ninfer::ops::detail {

inline constexpr std::int32_t kFlashPromptQBlockTokens = 1024;
inline constexpr std::int32_t kFlashPromptMinimumWidth = 17;
inline constexpr std::int32_t kFlashPromptMaskRowPad   = 64;
inline constexpr std::int32_t kFlashPromptKeyPad       = 256;

// The env gate and the sm_70 device check; both must hold for the route to be taken.
[[nodiscard]] bool sm70_flash_prompt_enabled();

// The shapes/codings the staged route covers. Everything else keeps its current route.
[[nodiscard]] bool sm70_flash_prompt_applies(std::int32_t q_heads, std::int32_t kv_heads,
                                             std::int32_t width, std::int32_t batch,
                                             KvCacheStorage storage);

// Stream-k partial metadata bytes the bridge needs for the widest Q block of this route.
[[nodiscard]] std::size_t sm70_flash_prompt_stream_k_bytes(std::int32_t q_heads,
                                                           std::int32_t kv_heads);

// `max_visible_keys` is the envelope's key count; the caller has already appended this call's
// rows (the launch appends them itself when k is non-null). All scratch tensors come from the
// caller's workspace arena.
void sm70_flash_prompt_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale,
                              PagedKVBatchLayerView cache, std::int32_t kv_heads,
                              std::uint32_t max_visible_keys,
                              Tensor& k_gathered, Tensor& v_gathered, Tensor& mask,
                              Tensor& q_f32, Tensor& out_f32, Tensor& stream_k, Tensor& out,
                              cudaStream_t stream);

} // namespace ninfer::ops::detail
