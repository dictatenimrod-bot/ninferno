#include "ops/volta_fused_dequant_g64.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdlib>
#include <stdexcept>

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
