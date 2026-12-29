#include "ops/volta_fused_dequant_g64.cuh"

#include "ops/honeycomb/honeycomb_q4g64_prepack.cuh"
#include "ops/honeycomb/honeycomb_w4g32_mma_sm70.cuh"
#include "ops/honeycomb/honeycomb_w4g32_host.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ninfer::ops::detail {
namespace {

// BF16 [k][t] (the artifact activation plane, k contiguous per token) -> FP16 [t][k] (k
// contiguous), so the kernel's A fragment is a coalesced 8-byte load per lane. Saturating at
// +-65504 mirrors sm70_gemm.cuh's bf16x2_to_f16x2; the FP32 saturation-excess correction the wide
// cuBLAS route adds back is NOT in this prototype (see the risks in the report).
__global__ void volta_g64_prep_act(const __nv_bfloat16* __restrict__ x, __half* __restrict__ act,
                                   int k, int tokens) {
    const std::size_t total = static_cast<std::size_t>(k) * tokens;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += std::size_t(blockDim.x) * gridDim.x) {
        const std::size_t token = i / static_cast<std::size_t>(k);
        const std::size_t kidx  = i - token * k;
        const float v           = __bfloat162float(x[i]);
        act[token * static_cast<std::size_t>(k) + kidx] =
            __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
    }
}

constexpr int kThreads = 128;
constexpr int kGroupK  = 64;

// Lazy, process-lifetime cache of the Q4_G64_FP16 -> W4-g32 packed plane.
// Prepacking a dense FFN on every decode token would cost more than the GEMM;
// weights are static in inference, so the packed copy is built once on first use
// (during warmup/CUDA-graph capture) and its device pointer stays stable for replay.
struct PackedKey {
    const void* qdata;
    const void* scales;
    int rows;
    int k;
    bool operator==(const PackedKey& o) const noexcept {
        return qdata == o.qdata && scales == o.scales && rows == o.rows && k == o.k;
    }
};
struct PackedKeyHash {
    std::size_t operator()(const PackedKey& key) const noexcept {
        const auto h1 = std::hash<const void*>{}(key.qdata);
        const auto h2 = std::hash<const void*>{}(key.scales);
        return h1 ^ (h2 * 0x9E3779B97F4A7C15ull) ^
               (std::hash<int>{}(key.rows) * 0x85EBCA6Bu) ^ std::hash<int>{}(key.k);
    }
};
std::mutex g_hcomb_w4_mutex;
std::unordered_map<PackedKey, std::uint8_t*, PackedKeyHash> g_hcomb_w4_cache;

std::uint8_t* cached_honeycomb_w4_packed(const Weight& gate_up, cudaStream_t stream) {
    const PackedKey key{gate_up.qdata, gate_up.scales, gate_up.n, gate_up.k};
    std::lock_guard<std::mutex> lock(g_hcomb_w4_mutex);
    const auto it = g_hcomb_w4_cache.find(key);
    if (it != g_hcomb_w4_cache.end()) { return it->second; }
    const std::size_t bytes = honeycomb_w4g32::prepacked_bytes(gate_up.n, gate_up.k);
    if (bytes == 0) { throw std::invalid_argument("honeycomb_w4g32: invalid weight geometry"); }
    std::uint8_t* packed = nullptr;
    const cudaError_t alloc = cudaMalloc(&packed, bytes);
    if (alloc != cudaSuccess) {
        throw std::runtime_error(std::string("honeycomb_w4g32 cudaMalloc: ") +
                                 cudaGetErrorString(alloc));
    }
    honeycomb_w4g32::prepack_q4g64_to_w4_launch(
        static_cast<const std::uint8_t*>(gate_up.qdata),
        static_cast<const std::uint16_t*>(gate_up.scales), packed, gate_up.n, gate_up.k,
        1, stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(packed);
        throw std::runtime_error(std::string("honeycomb_w4g32 prepack: ") +
                                 cudaGetErrorString(err));
    }
    g_hcomb_w4_cache.emplace(key, packed);
    return packed;
}

} // namespace

bool volta_fused_dequant_g64_enabled() noexcept {
    const char* flag = std::getenv("NINFER_STRATA_FUSED_GEMM");
    return flag != nullptr && flag[0] == '1';
}

std::size_t volta_fused_dequant_g64_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                     std::int32_t tokens) noexcept {
    if (rows <= 0 || k <= 0 || tokens <= 0) { return 0; }
    const std::size_t act = static_cast<std::size_t>(tokens) * k * 2u; // transposed FP16 x
    return (act + 255u) / 256u * 256u;
}

bool volta_fused_dequant_g64_supported(const Weight& gate_up, std::int32_t tokens) noexcept {
    return gate_up.qtype == QType::Q4_G64_FP16 &&
           (gate_up.layout == QuantLayout::RowSplit || gate_up.layout == QuantLayout::RowSplitPanel) &&
           gate_up.scale_dtype == DType::FP16 && gate_up.group == kGroupK &&
           gate_up.group_size == kGroupK && gate_up.qdata != nullptr && gate_up.scales != nullptr &&
           gate_up.n > 0 && gate_up.n % 64 == 0 && gate_up.k > 0 && gate_up.k % kGroupK == 0 &&
           tokens > 0;
}

void volta_fused_dequant_g64_swiglu_launch(const Tensor& x, const Weight& gate_up, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream) {
    // Opt-in Honeycomb W4-g32 HMMA.884 route for the native Q4_G64_FP16 RowSplit
    // dense gate/up SwiGLU plane. Default OFF; original route untouched when off.
    if (honeycomb_w4g32::enabled() && gate_up.layout == QuantLayout::RowSplit &&
        x.dtype == DType::BF16 && out.dtype == DType::BF16 && x.is_contiguous() &&
        out.is_contiguous() && x.ne[0] == gate_up.k && out.ne[0] == gate_up.n / 2 &&
        out.ne[1] == x.ne[1] && volta_fused_dequant_g64_supported(gate_up, x.ne[1])) {
        const std::int32_t tokens = x.ne[1];
        const std::int32_t rows   = gate_up.n;
        const std::int32_t k      = gate_up.k;
        std::uint8_t* packed = cached_honeycomb_w4_packed(gate_up, stream);
        auto scope = ws.scope();
        Tensor act = ws.alloc(DType::FP16, {tokens, k});
        const std::size_t act_elems = static_cast<std::size_t>(tokens) * k;
        volta_g64_prep_act<<<static_cast<int>((act_elems + 255u) / 256u), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data), reinterpret_cast<__half*>(act.data),
            k, tokens);
        honeycomb_w4g32::linear_gated_silu_bf16(
            packed, reinterpret_cast<const __half*>(act.data),
            reinterpret_cast<__nv_bfloat16*>(out.data), tokens, rows, k, rows / 2, stream);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("honeycomb_w4g32 swiglu: ") +
                                     cudaGetErrorString(err));
        }
        return;
    }
    if (!volta_fused_dequant_g64_supported(gate_up, x.ne[1])) {
        throw std::invalid_argument("volta_fused_dequant_g64: unsupported weight or shape");
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || x.ne[0] != gate_up.k ||
        out.ne[0] != gate_up.n / 2 || out.ne[1] != x.ne[1] || !x.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("volta_fused_dequant_g64: invalid tensor shape/dtype");
    }
    const std::int32_t tokens  = x.ne[1];
    const std::int32_t rows    = gate_up.n;
    const std::int32_t k       = gate_up.k;
    const std::int32_t out_rows = rows / 2;
    auto scope                 = ws.scope();

    Tensor act = ws.alloc(DType::FP16, {tokens, k});
    const std::size_t act_elems = static_cast<std::size_t>(tokens) * k;
    volta_g64_prep_act<<<static_cast<int>((act_elems + 255u) / 256u), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data), reinterpret_cast<__half*>(act.data), k,
        tokens);

    dim3 grid((tokens + 31) / 32, (out_rows + 31) / 32);
    volta_fused_dequant_g64_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(act.data),
        static_cast<const std::uint8_t*>(gate_up.qdata),
        static_cast<const std::uint8_t*>(gate_up.scales),
        reinterpret_cast<__nv_bfloat16*>(out.data), rows, k, tokens);
}

// GGUF_Q6_K two-parent dense FFN. Prefill only: 128 tokens per warp tile, so short batches would
// pay for unused token tiles; the established gguf_swiglu route keeps those widths. Narrow gating
// also keeps byte-for-byte default behaviour when NINFER_STRATA_FUSED_GEMM is unset.
bool volta_fused_q6k_supported(const Weight& gate, const Weight& up, std::int32_t tokens) noexcept {
    return gate.qtype == QType::GGUF_Q6_K && up.qtype == QType::GGUF_Q6_K &&
           gate.layout == QuantLayout::GgufBlocks && up.layout == QuantLayout::GgufBlocks &&
           gate.qdata != nullptr && up.qdata != nullptr &&
           gate.input_columns == nullptr && up.input_columns == nullptr &&
           gate.n == up.n && gate.k == up.k && gate.n > 0 && gate.n % 32 == 0 &&
           gate.k > 0 && gate.k % 256 == 0 && tokens >= 128;
}

void volta_fused_q6k_swiglu_launch(const Tensor& x, const Weight& gate, const Weight& up,
                                   Tensor& out, WorkspaceArena& ws, cudaStream_t stream,
                                   int activation) {
    if (!volta_fused_q6k_supported(gate, up, x.ne[1])) {
        throw std::invalid_argument("volta_fused_q6k: unsupported weight or shape");
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || x.ne[0] != gate.k ||
        out.ne[0] != gate.n || out.ne[1] != x.ne[1] || !x.is_contiguous() ||
        !out.is_contiguous() || (activation != 0 && activation != 1)) {
        throw std::invalid_argument("volta_fused_q6k: invalid tensor shape/dtype/activation");
    }
    const std::int32_t tokens = x.ne[1];
    const std::int32_t rows   = gate.n;
    const std::int32_t k      = gate.k;
    auto scope = ws.scope();

    Tensor act = ws.alloc(DType::FP16, {tokens, k});
    const std::size_t act_elems = static_cast<std::size_t>(tokens) * k;
    volta_g64_prep_act<<<static_cast<int>((act_elems + 255u) / 256u), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data), reinterpret_cast<__half*>(act.data), k,
        tokens);

    dim3 grid((tokens + 127) / 128, (rows + 31) / 32);
    if (activation == 1) {
        volta_fused_q6k_kernel<1><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(act.data),
            static_cast<const std::uint8_t*>(gate.qdata),
            static_cast<const std::uint8_t*>(up.qdata),
            reinterpret_cast<__nv_bfloat16*>(out.data), rows, k, tokens);
    } else {
        volta_fused_q6k_kernel<0><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(act.data),
            static_cast<const std::uint8_t*>(gate.qdata),
            static_cast<const std::uint8_t*>(up.qdata),
            reinterpret_cast<__nv_bfloat16*>(out.data), rows, k, tokens);
    }
}

} // namespace ninfer::ops::detail
