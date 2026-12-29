#pragma once

#include "core/basalt_capture_or_direct.h"

#include <cuda_runtime.h>

#include <functional>

namespace ninfer {

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    // Insert this captured work in an IF node of the stream's current capture.
    void append_if(cudaStream_t stream,
                   const std::function<void(cudaGraphConditionalHandle)>& set_condition) const;
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t graph_ = nullptr;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    // Captures and instantiates `body` as a graph, or runs `body()` eagerly once when
    // NINFER_GRAPH_OOM_FALLBACK=1 and capture/instantiate hits cudaErrorMemoryAllocation
    // (Basalt capture_or_direct.hpp:16-99). Captured: exec_ is ready for launch();
    // Direct: `body` already ran, so the caller must NOT launch or replay the graph.
    // With the env flag unset this is exactly capture() + instantiate().
    [[nodiscard]] basalt_port::CaptureRun capture_or_direct(cudaStream_t stream,
                                                            const std::function<void()>& body);
    void update(const DecodeGraphDefinition& definition);
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    cudaGraphExec_t exec_ = nullptr;
    basalt_port::GraphPause pause_{256};
};

} // namespace ninfer
