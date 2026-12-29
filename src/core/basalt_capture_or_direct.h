// basalt_capture_or_direct.h — drop-in CUDA Graph OOM fallback for ninfer on V100.
//
// Source (verified by source inspection):
//   /tmp/opencode/lapilli-v100-src/include/basalt/core/capture_or_direct.hpp:1-99
//   usage: /tmp/opencode/lapilli-v100-src/src/models/gemma4/session_forward.cpp:68-77
//          /tmp/opencode/lapilli-v100-src/src/models/deepseek41/session_internal.hpp:348-360
//          /tmp/opencode/lapilli-v100-src/src/dense/internal.hpp:323
//   test:  /tmp/opencode/lapilli-v100-src/tests/core/capture_or_direct_test.cpp:1-133
//
// Why V100 needs it:
//   A graph takes a few MiB of device memory per window. On a 16 GiB V100 filled to its
//   reserve, cudaStreamBeginCapture / cudaStreamEndCapture / cudaGraphInstantiate can fail
//   with cudaErrorMemoryAllocation while *none* of the captured work has executed. Basalt
//   then runs the same launches eagerly once, clears the sticky CUDA error, and pauses
//   further capture attempts (GraphPause) so retries do not spam capture on a full card.
//
// ninfer insertion points (absolute paths):
//   /tmp/opencode/ninferno-kport/src/core/decode_graph.cpp:138-157  (DecodeGraphExecutable::instantiate)
//   /tmp/opencode/ninferno-kport/src/core/decode_graph.cpp:159-181  (update -> instantiate)
//   /tmp/opencode/ninferno-kport/src/models/muse_glimmer/executor.cpp:4173-4200 (run_graph / run_team_graph)
//   /tmp/opencode/ninferno-kport/src/models/qwen4_exp/executor.cpp:10894-10921 (decode/verify graph selection)
//   /tmp/opencode/ninferno-kport/src/models/gemma4/executor.cpp:5540 (conditional tails)
//
// Why a fresh raw-CUDA implementation instead of calling ninfer's DecodeGraphDefinition::capture:
//   DecodeGraphDefinition::capture uses CUDA_CHECK (src/core/device_launch.h:18), which
//   terminates on cudaErrorMemoryAllocation; a recoverable OOM therefore must be detected
//   around raw CUDA calls here. On success the caller may hand the resulting cudaGraphExec_t
//   to its existing cache, or simply use the helper as a "capture once / run direct on OOM"
//   wrapper around its body.
//
// CUDA 12.4 / AC922: uses only cudaStreamBeginCapture/EndCapture/cudaGraphInstantiate
// (CUDA 10+), works on sm_70 and CUDA 12.4; no sm_80+ or CUDA 13 API. No x86 intrinsics.
// OFF by default: wrap the caller's graph path with NINFER_GRAPH_OOM_FALLBACK=1.
#pragma once

#include <cuda_runtime.h>

#include "core/device_buffer.h"

#include <cstdlib>
#include <stdexcept>
#include <functional>
#include <string>
#include <utility>

namespace ninfer::basalt_port {

inline bool graph_oom_fallback_enabled() noexcept {
    const char* v = std::getenv("NINFER_GRAPH_OOM_FALLBACK");
    return v != nullptr && v[0] == '1';
}

enum class CaptureRun { Captured, Direct, Failed };

// How many eager launches to make without trying a capture after an OOM.
// Basalt uses 256..4096 per model (gemma4/session_internal.hpp:282, dense/internal.hpp:323).
class GraphPause {
public:
    explicit GraphPause(int launches) : launches_(launches) {}
    bool take() { return left_ > 0 && left_-- > 0; }
    // True the first time: lets the owner emit one warning per pause episode.
    bool start() {
        left_ = launches_;
        const bool first = !told_;
        told_ = true;
        return first;
    }
    void reset() { left_ = 0; }
    int launches() const noexcept { return launches_; }

private:
    int launches_ = 256;
    int left_     = 0;
    bool told_    = false;
};

// Captures `body` into a graph executable, or runs `body` directly if the card has no
// memory for the graph. `body` is called EXACTLY ONCE: capture does not execute launches,
// and an OOM on instantiate happens after capture has discarded nothing that ran.
// `recover(err)` is the owner's cleanup hook (e.g. destroy partial state, emit one warning,
// call GraphPause::start()); returning false converts an OOM into CaptureRun::Failed.
// On Direct the thread's sticky CUDA error is cleared BEFORE `body()` runs
// (Basalt capture_or_direct.hpp:19-20, comment "the error is still the thread's last one").
template <class Body, class Recover>
CaptureRun capture_or_direct(cudaStream_t stream, Body&& body, Recover&& recover,
                             std::string& err, cudaGraphExec_t* out_exec = nullptr) {
    if (out_exec != nullptr) { *out_exec = nullptr; }

    cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (e == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        err.clear();
        if (!recover(err)) { return CaptureRun::Failed; }
        body();
        return CaptureRun::Direct;
    }
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        err = std::string("cudaStreamBeginCapture: ") + cudaGetErrorString(e);
        return CaptureRun::Failed;
    }

    // Capture-only: launches are recorded, not executed.
    body();

    e = cudaGetLastError(); // a silent launch failure must not produce a broken graph
    if (e != cudaSuccess) {
        cudaGraph_t discard = nullptr;
        (void)cudaStreamEndCapture(stream, &discard);
        if (discard != nullptr) { (void)cudaGraphDestroy(discard); }
        err = std::string("capture body: ") + cudaGetErrorString(e);
        return CaptureRun::Failed;
    }

    cudaGraph_t graph = nullptr;
    e = cudaStreamEndCapture(stream, &graph);
    if (e == cudaErrorMemoryAllocation) {
        if (graph != nullptr) { (void)cudaGraphDestroy(graph); }
        (void)cudaGetLastError();
        err.clear();
        if (!recover(err)) { return CaptureRun::Failed; }
        body();
        return CaptureRun::Direct;
    }
    if (e != cudaSuccess) {
        if (graph != nullptr) { (void)cudaGraphDestroy(graph); }
        (void)cudaGetLastError();
        err = std::string("cudaStreamEndCapture: ") + cudaGetErrorString(e);
        return CaptureRun::Failed;
    }

    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(graph);
    if (e == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        err.clear();
        if (!recover(err)) { return CaptureRun::Failed; }
        body();
        return CaptureRun::Direct;
    }
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        err = std::string("cudaGraphInstantiate: ") + cudaGetErrorString(e);
        return CaptureRun::Failed;
    }
    if (out_exec != nullptr) { *out_exec = exec; }
    else { (void)cudaGraphExecDestroy(exec); } // caller only wanted capture viability / direct fallback
    return CaptureRun::Captured;
}

// Variant for ninfer callers that already hold a DecodeGraphDefinition + DecodeGraphExecutable.
// Catch only DeviceMemoryExhausted (src/core/device_buffer.h:17) raised by
// DecodeGraphExecutable::instantiate on cudaErrorMemoryAllocation
// (src/core/decode_graph.cpp:149-153), clear the sticky error, and run `body` eagerly.
// `definition` must already have been captured (body was recorded, not run).
template <class Body, class Recover>
CaptureRun instantiate_or_direct(const std::function<void()>& instantiate_throwing,
                                 Body&& body, Recover&& recover, std::string& err) {
    try {
        instantiate_throwing();
    } catch (const DeviceMemoryExhausted&) {
        (void)cudaGetLastError();
        err.clear();
        if (!recover(err)) { return CaptureRun::Failed; }
        body();
        return CaptureRun::Direct;
    }
    return CaptureRun::Captured;
}

} // namespace ninfer::basalt_port
