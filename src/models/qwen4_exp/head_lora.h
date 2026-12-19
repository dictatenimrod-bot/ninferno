#pragma once

// llama.cpp-style GGUF LoRA adapters on Qwen4Exp artifacts (Qwen3.8-Flash-Next, dense Qwen4 and
// Qwen4-35B-A3B): adapters that target `output.weight` only, which scale the output head's logits
// per request, as Qwen3.5's residual adapters scale its residual.
//
// An adapter is a rank-r pair of GGUF tensors, `output.weight.lora_a` [hidden, rank] and
// `output.weight.lora_b` [rank, vocab] (the GGML dims reversed from the PyTorch layout), in F16,
// F32 or BF16, with `adapter.lora.alpha`. For a column's hidden state x the head's logits gain
// scale * (alpha / rank) * B (A x), accumulated in FP32 and added to the BF16 logits. A request
// picks its scales through PromptOptions::lora; the frontend's Steering carries each adapter's
// path, default scale and file digest, so its scale resolution and cache identity run unchanged.

#include "core/device.h"
#include "ninfer/engine_options.h"
#include "ninfer/request.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace ninfer::models::qwen4_exp {

// The most output-head adapters one Engine loads (kMaximumLoraAdapters), and the widest rank the
// device kernel serves (its shared memory is sized for that many rows an adapter).
inline constexpr std::size_t kMaxHeadLoraRank = 64;

// One loaded adapter's GGUF tensors, read into FP32 host memory.
struct HeadLoraAdapter {
    std::filesystem::path path;
    float default_scale = 1.0F;
    // adapter.lora.alpha (1 where the file lacks it), and the adapter's rank.
    float alpha        = 1.0F;
    std::uint32_t rank = 0;
    // A is [rank][hidden_size] and B is [vocab_size][rank], row-major FP32.
    std::vector<float> a;
    std::vector<float> b;
    // SHA-256 of the file: the adapter's part of a request's cache identity.
    std::array<std::uint8_t, 32> digest{};
};

// Reads and validates every adapter against the model's geometry: the qwen4exp architecture, the
// LoRA adapter type, only `output.weight.lora_a`/`.lora_b` pairs, shapes against hidden_size and
// vocab_size, a rank in [1, kMaxHeadLoraRank], and finite alpha and values. Throws
// std::invalid_argument naming the file and the first inconsistency found.
[[nodiscard]] std::vector<HeadLoraAdapter> load_head_lora_adapters(
    const std::vector<ninfer::LoraAdapterSource>& sources, std::uint32_t hidden_size,
    std::uint32_t vocab_size);

// The adapters on one device's memory (the head rank's). Empty without adapters.
class HeadLora {
public:
    HeadLora();
    HeadLora(std::vector<HeadLoraAdapter> adapters, DeviceContext& device, std::size_t rank,
             std::uint32_t max_columns);
    ~HeadLora();
    HeadLora(HeadLora&&) noexcept;
    HeadLora& operator=(HeadLora&&) noexcept;
    HeadLora(const HeadLora&)            = delete;
    HeadLora& operator=(const HeadLora&) = delete;

    [[nodiscard]] bool empty() const noexcept { return impl_ == nullptr; }
    [[nodiscard]] std::size_t size() const noexcept;

    // Adds each adapter's scaled contribution to the head's BF16 logits columns: `x` is the
    // head's BF16 [hidden, columns] read, `logits` the BF16 [vocab, columns] the head wrote on
    // this device, and `scales` FP32 [columns][adapters], the request's per-column per-adapter
    // scale (each adapter's alpha/rank applied here). Enqueued on `stream`; columns > 0.
    void apply(const void* x, void* logits, const float* scales, std::int32_t columns,
               cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen4_exp