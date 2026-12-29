// Fused MXFP4 up mma + expert_relu2 + down-activation quantizer for Mistral 5 Nano on sm_70.
//
// Nano's routed experts are gateless: w1 is 4096 rows of 24 MXFP4 blocks over the 768-wide latent,
// the hidden activation is expert_relu2 (activation.h:48) rounded to BF16, and w2 is 768 rows of
// 4096 hidden columns stored in column tiles. The stock Volta path runs quantize(input) -> mma884 up
// into an FP32 [pairs][4096] sum -> round/relu2 into BF16 -> quantize(hidden) -> column-tiled mma884
// down. The FP32 sums are 1.34 GiB for an 8192-token chunk, plus three extra launches and passes.
//
// This kernel fuses the up mma, relu2/round and down quantizer into one launch. A CTA owns 128 rows
// of w1 and J routed pairs (J = 32 or 64, the same tile list as
// ops::gguf::detail::sm70::moe_matrix_sm70_launch). It stages the prequantized FP16 input plane in
// shared, decodes the MXFP4 blocks straight into mma884 A fragments (the same FP16 values as
// moe_matrix_kernel), applies expert_relu2 to the FP32 sum and rounds to BF16 in shared [J][128],
// then quantizes each 32-row block on ggml's q8_1 grid and writes the FP16 plane the unchanged
// volta_tiled_kernel reads. Its power-of-two column factor is always 2^0: expert_relu2 is
// (16 tanh(x/16))^2 < 256, below the 32768 threshold of moe_sm70_activation_column.
//
// Off unless NINFER_MISTRAL5_MXFP4_FUSED=1.

#include "models/mistral5/mxfp4_fused_prefill.h"

#include "models/mistral5/activation.h"
#include "models/mistral5/device_math.cuh"
#include "ops/common/device_tier.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kLatent = 768, kWidth = 4096, kRows = 128, kWarps = 4;
constexpr int kHiddenStride = 136; // halfwords: 17 words, 16-byte aligned, conflict-free across columns
constexpr int kStep = 128;
constexpr int kStride = kStep + 8;
constexpr int kStageSteps = kLatent / kStep;

__device__ __forceinline__ void mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                       unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]),
                   "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ unsigned half2_word(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&pair);
}

__device__ __forceinline__ float block_scale(unsigned exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 0x1p-127f;
}

// Four E2M1 codes, one a byte of `codes` from bit `shift`, as BF16 pairs (experts.cu:33).
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    const unsigned low  = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | (codes & 0x08080808u) << 4;
    a                   = __byte_perm(low, high, 0x5140);
    b                   = __byte_perm(low, high, 0x7362);
}

// Decode a 17-byte MXFP4 block's 32 values into eight FP16 pairs for mma884 (K = 8*e .. 8*e+7).
// The aligned five-word load and funnelshift are vec::Decoder<GGML_TYPE_MXFP4>::decode; the E2M1
// codes are exact in BF16 and the E8M0 scale is a power of two, so scaling in FP32 and rounding
// once to FP16 gives the same FP16 fragments as ops::gguf::detail::sm70::moe_matrix_kernel.
__device__ __forceinline__ void mxfp4_slice_f16(const std::uint8_t* w, unsigned (&a)[8][2]) {
    const float scale = block_scale(w[0]);
    const auto at = reinterpret_cast<std::uintptr_t>(w + 1);
    const auto* words = reinterpret_cast<const std::uint32_t*>(at & ~std::uintptr_t(3));
    const unsigned skew = unsigned(at & 3) * 8;
    std::uint32_t word[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) { word[i] = words[i]; }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const unsigned codes = __funnelshift_r(word[e], word[e + 1], skew);
        unsigned lo0, lo1, hi0, hi1;
        codes_bf16(codes, 0, lo0, lo1); // low nibbles: columns 4 e .. 4 e + 3
        codes_bf16(codes, 4, hi0, hi1); // high nibbles: columns 4 e + 16 .. 4 e + 19
        const float2 l0 = pair_of(lo0), l1 = pair_of(lo1);
        const float2 h0 = pair_of(hi0), h1 = pair_of(hi1);
        a[e][0]     = half2_word(l0.x * scale, l0.y * scale);
        a[e][1]     = half2_word(l1.x * scale, l1.y * scale);
        a[e + 4][0] = half2_word(h0.x * scale, h0.y * scale);
        a[e + 4][1] = half2_word(h1.x * scale, h1.y * scale);
    }
}

template <int J>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_up_relu2_quant_kernel(const void* const* __restrict__ experts, std::int64_t row_bytes,
                                const std::int32_t* __restrict__ sorted,
                                const std::int32_t* __restrict__ bounds,
                                const std::int32_t* __restrict__ tiles,
                                const std::int32_t* __restrict__ tile_count, int pairs,
                                int k_up_padded, const __half* __restrict__ plane_up,
                                const float* __restrict__ factors_up,
                                __half* __restrict__ plane_down, float* __restrict__ factors_down) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ __align__(16) __half stage[J * kStride];
    __shared__ __align__(16) B hidden[J * kHiddenStride];
    __shared__ float factor_of[J];

    if (int(blockIdx.y) >= *tile_count) { return; }
    const int tile     = tiles[blockIdx.y];
    const int expert   = tile & 0xFFFF;
    const int first    = bounds[expert] + (tile >> 16) * J;
    const int columns  = min(J, bounds[expert + 1] - first);
    const int tid      = int(threadIdx.x);
    const int lane     = tid & 31, h = lane >> 4;
    const int column   = (lane & 3) + 4 * h;
    for (int c = tid; c < J; c += kWarps * 32) {
        factor_of[c] = c < columns ? factors_up[first + c] : 0.0f;
    }
    if (tid < J && first + tid < pairs) { factors_down[first + tid] = 1.0f; }
    __syncthreads();

    const int base = int(blockIdx.x) * kRows + (tid >> 5) * 32 + ((lane >> 2) & 3) * 8;
    const auto* weights = static_cast<const std::uint8_t*>(experts[expert]);
    const std::uint8_t* weight =
        weights + std::int64_t(base + (lane & 3) + 4 * h) * row_bytes;
    float acc[J / 8][8];
#pragma unroll
    for (int g = 0; g < J / 8; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[g][i] = 0.0f; }
    }
    for (int step = 0; step < kStageSteps; ++step) {
        __syncthreads();
        for (int i = tid; i < J * (kStep / 8); i += kWarps * 32) {
            const int c = i / (kStep / 8), q = i % (kStep / 8);
            uint4 v     = make_uint4(0u, 0u, 0u, 0u);
            if (c < columns) {
                v = *reinterpret_cast<const uint4*>(plane_up +
                    std::int64_t(first + c) * k_up_padded + step * kStep + q * 8);
            }
            *reinterpret_cast<uint4*>(stage + c * kStride + q * 8) = v;
        }
        __syncthreads();
        for (int s = step * 4; s < (step + 1) * 4; ++s) {
            unsigned a[8][2];
            mxfp4_slice_f16(weight + 17 * s, a);
            const __half* b = stage + column * kStride + (s - step * 4) * 32;
#pragma unroll
            for (int g = 0; g < J / 8; ++g) {
                if (g * 8 >= columns) { break; }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint2 v = *reinterpret_cast<const uint2*>(b + g * 8 * kStride + 4 * e);
                    mma884(acc[g], a[e][0], a[e][1], v.x, v.y);
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < J / 8; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = g * 8 + (i & 4) + (lane & 2) + (i & 1);
            if (c < columns) {
                const int r = (tid >> 5) * 32 + ((lane >> 2) & 3) * 8 +
                              (lane & 1) + (i & 2) + 4 * h; // 0..127 within the CTA's rows
                const float sum = acc[g][i] * factor_of[c];
                hidden[c * kHiddenStride + r] = __float2bfloat16_rn(expert_relu2(sum));
            }
        }
    }
    __syncthreads();

    // Quantize the 128 hidden rows in four 32-value q8_1 blocks to the down kernel's FP16 plane.
    // column_group = 1 for down, so routing column first + c reads its own hidden column; its
    // power-of-two factor is 2^0.
    const int blocks = (kRows / 32) * columns;
    for (int work = tid; work < blocks; work += kWarps * 32) {
        const int b = work / columns, c = work % columns;
        {
            float v[32];
            float amax = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 w = *reinterpret_cast<const uint4*>(
                    &hidden[c * kHiddenStride + 32 * b + 8 * q]);
                const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
                const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
                const float2 e = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
                v[8 * q + 0] = a.x; v[8 * q + 1] = a.y;
                v[8 * q + 2] = d.x; v[8 * q + 3] = d.y;
                v[8 * q + 4] = e.x; v[8 * q + 5] = e.y;
                v[8 * q + 6] = f.x; v[8 * q + 7] = f.y;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
            const float d_inv = 127.0f / amax, d = 1.0f / d_inv;
            __half* out = plane_down + std::int64_t(first + c) * kWidth +
                          blockIdx.x * kRows + 32 * b;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2 p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x = amax > 0.0f ? roundf(v[8 * q + 2 * j] * d_inv) * d : v[8 * q + 2 * j];
                    const float y = amax > 0.0f ? roundf(v[8 * q + 2 * j + 1] * d_inv) * d : v[8 * q + 2 * j + 1];
                    p[j] = __floats2half2_rn(x, y);
                }
                *reinterpret_cast<uint4*>(out + 8 * q) = *reinterpret_cast<const uint4*>(p);
            }
        }
    }
#else
    (void)experts; (void)row_bytes; (void)sorted; (void)bounds; (void)tiles; (void)tile_count;
    (void)pairs; (void)k_up_padded; (void)plane_up; (void)factors_up;
    (void)plane_down; (void)factors_down;
#endif
}

} // namespace

bool mxfp4_fused_prefill_enabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("NINFER_MISTRAL5_MXFP4_FUSED");
        return e && e[0] == '1' && ops::current_device_volta();
    }();
    return enabled;
}

bool mxfp4_fused_prefill_up(const void* const* experts, int rows, int k, int k_up_padded,
                            int k_down, int pairs, int routes, int slots,
                            const ops::gguf::MoeRouting& routing,
                            const __half* plane_up, const float* factors_up,
                            void* plane_down, float* factors_down, cudaStream_t stream) {
    (void)routes;
    if (!mxfp4_fused_prefill_enabled() || rows != kWidth || k != kLatent || k_down != kWidth ||
        k_up_padded < kLatent || k_up_padded % kStep != 0 || rows % kRows != 0 ||
        !routing.sorted || !plane_up || !factors_up || slots <= 0 || pairs <= 0) {
        return false;
    }
    const auto launch = [&]<int J>() {
        constexpr int width = J == 32 ? 1 : 2;
        const int listed = (pairs + J - 1) / J + slots;
        if (listed > routing.tile_capacity || listed > 65535) { return false; }
        const dim3 grid(rows / kRows, listed, 1);
        mxfp4_up_relu2_quant_kernel<J><<<grid, kWarps * 32, 0, stream>>>(
            experts, std::int64_t(k / 32 * 17), routing.sorted, routing.bounds,
            routing.tiles + std::int64_t(width) * routing.tile_capacity,
            routing.tile_count + width, pairs, k_up_padded, plane_up, factors_up,
            static_cast<__half*>(plane_down), factors_down);
        return cudaGetLastError() == cudaSuccess;
    };
    const int average = (pairs + slots - 1) / slots;
    if (average <= 48) { return launch.template operator()<32>(); }
    return launch.template operator()<64>();
}

} // namespace ninfer::models::mistral5::kernels
