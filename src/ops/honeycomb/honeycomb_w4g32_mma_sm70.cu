// honeycomb_w4g32_mma_sm70.cu — host-обёртка для honeycomb_w4g32_mma_sm70.cuh.
//
// Точки вставки в ninfer (/tmp/opencode/ninferno-kport, ветка kernel-port):
//   1) DFly2/DFlash draft-проекции: `src/models/muse_glimmer/volta/dflash2.cu`
//      (`dflash2_feature_projection_linear`, строка 2154; `dflash2_fp16_linear_small_t`, 1941)
//      и `src/models/qwen4_exp/dflash2.cpp` (`project`, строка 40) — при наличии
//      W4-g32 prepack-весов вместо FP16/NVFP4 linear.
//   2) W4-g32 dense FFN/SwiGLU: `src/ops/volta_fused_dequant_g64.cu:55-83`
//      (рядом с `volta_fused_dequant_g64_swiglu_launch`, env NINFER_STRATA_FUSED_GEMM).
//   3) Препак весов: вызывать `honeycomb_prepack_fp16_w4` один раз при загрузке весов
//      (аналог `q4s_dfly2_w4.cu:165-180`), хранить [N_pad/32][K/32][576] uint8.
//
// Новый путь ВЫКЛЮЧЕН по умолчанию: `NINFER_HONEYCOMB_W4G32=1`.
// CUDA 12.4 (AC922/POWER9): все используемые API доступны с CUDA 9.0;
// CUDART_VERSION gate оставлен для будущих изменений API. Нет API >= 12.4.

#include "honeycomb_w4g32_mma_sm70.cuh"
#include "honeycomb_w4g32_host.h"

#include <cstdlib>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ninfer::ops::honeycomb_w4g32 {

bool enabled() noexcept {
    const char* flag = std::getenv("NINFER_HONEYCOMB_W4G32");
    return flag != nullptr && flag[0] == '1';
}

void prepack_fp16_w4(const __half* W, std::uint8_t* out, int N_orig, int K, int gated,
                     cudaStream_t stream) {
    if (W == nullptr || out == nullptr || N_orig <= 0 || K <= 0 || (K % 32) != 0 ||
        (gated != 0 && (N_orig % 64) != 0)) {
        throw std::invalid_argument("honeycomb_w4g32: invalid prepack arguments");
    }
    const int N_pad = (N_orig + 63) & ~63;
    const long long total = static_cast<long long>(N_pad / 32) * (K / 32) * 32;
    k_prepack_fp16_w4<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        W, out, N_orig, N_pad, K, gated ? 1 : 0);
#if CUDART_VERSION >= 9000
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("honeycomb_w4g32 prepack: ") + cudaGetErrorString(err));
    }
#endif
}

std::size_t prepacked_bytes(int N_orig, int K) noexcept {
    if (N_orig <= 0 || K <= 0 || (K % 32) != 0) { return 0; }
    const int N_pad = (N_orig + 63) & ~63;
    return static_cast<std::size_t>(N_pad / 32) * (K / 32) * CHUNK;
}

// EPI 0: Y[M, out_stride] = X[M, K] @ W4^T [N, K].
void linear_plain(const std::uint8_t* W, const __half* X, __half* Y,
                  int M, int N, int K, int out_stride, cudaStream_t stream) {
    honeycomb_w4g32_dispatch<0>(W, X, nullptr, Y, M, N, K, out_stride, stream);
}

// EPI 1: Y[M, out_stride] = X @ W4^T + Bias[M, N].
void linear_bias(const std::uint8_t* W, const __half* X, const __half* Bias, __half* Y,
                 int M, int N, int K, int out_stride, cudaStream_t stream) {
    honeycomb_w4g32_dispatch<1>(W, X, Bias, Y, M, N, K, out_stride, stream);
}

// EPI 2: W packed with 16 gate / 16 up row pairs; Y[M, out_stride] = silu(gate)*up [M, N/2].
void linear_gated_silu(const std::uint8_t* W, const __half* X, __half* Y,
                       int M, int N, int K, int out_stride, cudaStream_t stream) {
    if (N % 64 != 0) {
        throw std::invalid_argument("honeycomb_w4g32 gated: N must be a multiple of 64");
    }
    honeycomb_w4g32_dispatch<2>(W, X, nullptr, Y, M, N, K, out_stride, stream);
}

void linear_gated_silu_bf16(const std::uint8_t* W, const __half* X, __nv_bfloat16* Y,
                            int M, int N, int K, int out_stride, cudaStream_t stream) {
    if (N % 64 != 0) {
        throw std::invalid_argument("honeycomb_w4g32 gated: N must be a multiple of 64");
    }
    honeycomb_w4g32_dispatch<2, __nv_bfloat16>(W, X, nullptr, Y, M, N, K, out_stride, stream);
}

} // namespace ninfer::ops::honeycomb_w4g32
