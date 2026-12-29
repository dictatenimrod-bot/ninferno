// Basalt/Lapilli moe_v70 -> ninfer prefill GGUF MoE experts (sm_70, opt-in).
//
// Two launches for the whole routed group (Basalt moe_v70.cu:89-337):
//   1. gate+up -> SiLU -> FP16 hidden [pairs, width], 128 weight rows (64 gate + 64 up) and
//      128 routed rows per CTA, KS=32, 2-stage double-buffered shared memory; the gate/up
//      accumulators and their SiLU result pass through shared memory, never through FP32 HBM.
//   2. down -> FP32 [hidden, pairs], 128 down weight rows and 128 routed rows per CTA.
// Both decoders read GGUF blocks in place straight into shared memory (Row<>, 64x weight
// scale kept above fp16's subnormal range); no FP16 weight slab, no separate gate/up/SiLU/
// quantize passes.  Hidden carries Basalt's 1/64 factor so down needs no extra scaling.
//
// Differences from Basalt:
//   * Expert pointers and pair->expert grouping come from ninfer's device MoeRouting
//     (bounds/sorted), with a per-CTA binary search on bounds; no host->device row tables.
//   * The gate+up activation is ninfer's sm_70 FP16 plane with a per-pair power-of-two factor
//     (quantize_moe_matrix_activation), so the SiLU inputs are multiplied by factors[sorted[row]].
//   * The SiLU middle is rounded to BF16 (ninfer's swiglu_kernel) before the 1/64 carry.
//   * Down writes unweighted products in original pair order [hidden, pairs] for
//     detail::launch_expert_sum's 2^-32 fixed-point accumulation.
//
// Why down is a second launch (and not literally one CTA for gate+up AND down): down's K is the
// full width=512 and its output is hidden=2048 rows. Fusing both products in one CTA would either
// need 128x512 fp16 hidden in shared (128 KiB > sm_70's 96 KiB) or repeat gate+up for every
// 128-row slice of down (16x redundant compute).  Basalt's moe_v70.cu itself has the same two
// launches; what stays fused in one block is gate+up -> SiLU -> shared (no separate gate/up
// matmuls, no FP32 gate/up planes, no quantize pass for the middle).

#include "moe_v70_prefill.h"

#include "core/qtype.h"
#include "ops/common/silu.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

#if defined(NINFER_TIER_VOLTA)
#include "moe_v70_prefill_rows.cuh"
#include "ops/linear/sm70/basalt_v70/v70_mma884.cuh"
#endif

namespace ninfer::ops::moe_v70_prefill {
namespace {

using moe_v70::rows::Row;
using moe_v70::rows::ANY_TYPE;
using namespace ninfer::port::v70;

constexpr int TILE = 128, KS = 32;
constexpr int STAGE = 2 * TILE * KS * 2;   // weight rows, then activation rows, per stage
constexpr int SMEM = 2 * STAGE;            // 32768 B; reused for down's [64, 128] fp32 epilogue
constexpr float HIDDEN = 0.015625f;        // 1/64, Basalt moe_v70.cu:31

struct Args {
    const uint8_t* const* gate = nullptr;
    const uint8_t* const* up   = nullptr;
    const uint8_t* const* down = nullptr;
    const __half* x            = nullptr;   // gate+up: FP16 plane [pairs, k_padded]; down: h [pairs, width]
    const float* factors       = nullptr;   // [pairs], gate+up only
    const int32_t* sorted      = nullptr;   // [pairs], expert-grouped pair order
    const int32_t* bounds      = nullptr;   // [experts + 1]
    const int32_t* tile0       = nullptr;   // [experts + 1]: first 128-row tile of each expert
    void* out                  = nullptr;   // gate+up: h fp16 [pairs, width]; down: fp32 [hidden, pairs]
    int64_t gb = 0, ub = 0, db = 0;         // row bytes of gate, up, down
    int experts = 0, pairs = 0, cols = 0, out_cols = 0, wtiles = 0, ttiles = 0, k_padded = 0;
    int gate_type = 0, up_type = 0, down_type = 0;
};

__device__ __forceinline__ int at(int r, int c) { return r * 64 + ((c ^ (((r >> 1) & 1) | ((r >> 2) & 2))) << 4); }

template <int NC>
__device__ __forceinline__ void products(float (&acc)[4][4][8], const unsigned char* st,
                                         int w, int p, int ab) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 A[4], B[NC];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            A[i] = *reinterpret_cast<const uint4*>(st + at(8 * (p + 4 * i) + ab, c));
#pragma unroll
        for (int j = 0; j < NC; ++j)
            B[j] = *reinterpret_cast<const uint4*>(st + STAGE / 2 + at(8 * (w + 4 * j) + ab, c));
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NC; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    mma884(acc[i][j], h ? A[i].z : A[i].x, h ? A[i].w : A[i].y,
                           h ? B[j].z : B[j].x, h ? B[j].w : B[j].y);
    }
}

// TY is a ggml type id, or ANY_TYPE (-1) when gate and up have different formats.
template <int TY, bool DOWN>
__global__ void __launch_bounds__(TILE, 2) moe_v70_prefill_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    extern __shared__ __align__(16) unsigned char sm[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const int wt = blockIdx.x % a.wtiles, t = blockIdx.x / a.wtiles;
    // Expert-aligned tiles (Basalt moe_v70.cu:93-97): tile0[q] is expert q's first tile,
    // so a tile never straddles two experts even when bounds[q] is not a multiple of 128.
    int q = 0, step = 1;
    while (step < a.experts) { step <<= 1; }
    if (step > a.experts) { step >>= 1; }
    for (; step > 0; step >>= 1)
        if (q + step < a.experts && t >= a.tile0[q + step]) q += step;
    const int r0 = a.bounds[q] + (t - a.tile0[q]) * TILE;
    const int n = min(TILE, a.bounds[q + 1] - r0);
    if (n <= 0 || t >= a.ttiles) { return; }
    const int nc = min(4, max(0, ((n + 7) / 8 - w + 3) / 4));
    const int wl = row_of(lane);

    Row<TY> wr;
    const uint8_t* base;
    if constexpr (DOWN) {
        base = a.down[q] + static_cast<int64_t>(TILE * wt + 32 * w + wl) * a.db;
    } else {
        const int half = w >> 1;
        base = (half ? a.up[q] : a.gate[q]) +
               static_cast<int64_t>(64 * wt + 32 * (w & 1) + wl) * (half ? a.ub : a.gb);
        if constexpr (TY == ANY_TYPE) { wr.type = half ? a.up_type : a.gate_type; }
    }
    wr.p = base;

    __shared__ float sf[TILE];
    if constexpr (!DOWN) {
        if (threadIdx.x < TILE) {
            const int r = r0 + threadIdx.x;
            sf[threadIdx.x] = r < a.pairs ? a.factors[r] : 0.0f;
        }
        __syncthreads();
    }
    const __half* xp[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = 32 * w + 8 * g + (lane >> 2);
        int64_t row;
        if constexpr (DOWN) {
            row = r0 + r;
            xp[g] = r < n ? a.x + row * a.cols + 8 * (lane & 3) : nullptr;
        } else {
            // ninfer's sm_70 activation plane is in routing order (column c = routed row c).
            xp[g] = r < n ? a.x + static_cast<int64_t>(r0 + r) * a.k_padded + 8 * (lane & 3)
                          : nullptr;
        }
    }
    uint4 xv[4];
    const auto load = [&](int i) {
        wr.load(i);
#pragma unroll
        for (int g = 0; g < 4; ++g)
            xv[g] = xp[g] ? *reinterpret_cast<const uint4*>(xp[g] + KS * i)
                          : make_uint4(0u, 0u, 0u, 0u);
    };
    float acc[4][4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int steps = a.cols / KS;
    load(0);
    for (int i = 0; i < steps; ++i) {
        unsigned char* st = sm + (i & 1) * STAGE;
#pragma unroll
        for (int g = 0; g < 4; ++g)
            *reinterpret_cast<uint4*>(st + STAGE / 2 +
                                      at(32 * w + 8 * g + (lane >> 2), lane & 3)) = xv[g];
        wr.give(i, [&](const uint4 (&o)[4]) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                *reinterpret_cast<uint4*>(st + at(32 * w + wl, c)) = o[c];
        });
        __syncthreads();
        if (i + 1 < steps) { load(i + 1); }
        switch (nc) {
            case 4: products<4>(acc, st, w, p, ab); break;
            case 3: products<3>(acc, st, w, p, ab); break;
            case 2: products<2>(acc, st, w, p, ab); break;
            case 1: products<1>(acc, st, w, p, ab); break;
            default: break;
        }
    }
    __syncthreads();

    const int cr = (lane & 1) + 4 * (lane >> 4), cc = lane & 2;
    if constexpr (!DOWN) {
        __half* s = reinterpret_cast<__half*>(sm);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int token = 8 * (w + 4 * j) + cc + (e & 4) + (e & 1);
                    const float f = sf[token] * kWeightDown;
                    const float g = acc[i][j][e] * f, u = acc[i + 2][j][e] * f;
                    const float middle = __bfloat162float(__float2bfloat16(portable_silu(g) * u));
                    const float v = middle * HIDDEN;
                    s[token * 64 + 8 * (p + 4 * i) + cr + (e & 2)] =
                        __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                }
        __syncthreads();
        __half* out = static_cast<__half*>(a.out) + static_cast<int64_t>(r0) * a.out_cols + 64 * wt;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int r = 32 * w + 4 * g + (lane >> 3), c = lane & 7;
            if (r < n) {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * a.out_cols + 8 * c) =
                    reinterpret_cast<const uint4*>(sm)[r * 8 + c];
            }
        }
    } else {
        float* s = reinterpret_cast<float*>(sm);
        float* out = static_cast<float*>(a.out);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (n > 64 * half) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            s[(8 * (w + 4 * j) + cc + (e & 4) + (e & 1)) * 128 +
                              8 * (p + 4 * i) + cr + (e & 2)] = acc[i][j + 2 * half][e];
                __syncthreads();
#pragma unroll
                for (int g = 0; g < 16; ++g) {
                    const int r = 16 * w + g, token = 64 * half + r;
                    if (token < n) {
                        const int pair = a.sorted[r0 + token];
                        *reinterpret_cast<uint4*>(out + static_cast<int64_t>(pair) * a.out_cols +
                                                  TILE * wt + 4 * lane) =
                            reinterpret_cast<const uint4*>(sm)[r * 32 + lane];
                    }
                }
                __syncthreads();
            }
        }
    }
#endif
}

template <int TY, bool DOWN>
void launch(const Args& a, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>(a.ttiles) * static_cast<unsigned>(a.wtiles);
    moe_v70_prefill_kernel<TY, DOWN><<<blocks, TILE, SMEM, s>>>(a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "NINFER_MOE_V70_PREFILL: launch failed %s\n", cudaGetErrorString(e));
        std::abort();
    }
}

// Device-side prefix sum of expert-aligned tile counts (Basalt's tile0, in moe_v70.cu:93-97).
__global__ void tile0_kernel(const int32_t* __restrict__ bounds, int32_t* __restrict__ tile0,
                             int experts) {
    int tiles = 0;
    for (int q = 0; q < experts; ++q) {
        tile0[q] = tiles;
        tiles += (bounds[q + 1] - bounds[q] + TILE - 1) / TILE;
    }
    tile0[experts] = tiles;
}

template <bool DOWN>
void dispatch(Args& a, int type, cudaStream_t s) {
    if constexpr (!DOWN) {
        if (a.gate_type != a.up_type) {
            a.gate_type = 0; a.up_type = 0;
            launch<ANY_TYPE, false>(a, s);
            return;
        }
    }
    switch (type) {
        case moe_v70::V70_Q4_K:   launch<moe_v70::V70_Q4_K, DOWN>(a, s); break;
        case moe_v70::V70_Q5_K:   launch<moe_v70::V70_Q5_K, DOWN>(a, s); break;
        case moe_v70::V70_Q6_K:   launch<moe_v70::V70_Q6_K, DOWN>(a, s); break;
        case moe_v70::V70_Q8_0:   launch<moe_v70::V70_Q8_0, DOWN>(a, s); break;
        case moe_v70::V70_IQ4_NL: launch<moe_v70::V70_IQ4_NL, DOWN>(a, s); break;
        default:
            std::fprintf(stderr, "NINFER_MOE_V70_PREFILL: unsupported type %d down=%d\n", type, int(DOWN));
            std::abort();
    }
}

inline bool debug_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("NINFER_MOE_V70_PREFILL_DEBUG");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool format_ok(gguf::GgmlType t, int64_t row_bytes, int k) {
    return moe_v70::rows::row_bytes(static_cast<int>(t), k) == row_bytes;
}

} // namespace

bool enabled() noexcept {
#if defined(NINFER_TIER_VOLTA)
    static const bool on = [] {
        const char* e = std::getenv("NINFER_MOE_V70_PREFILL");
        return e != nullptr && e[0] == '1';
    }();
    return on;
#else
    return false;
#endif
}

bool supported(const GgufExpertTable& gate, const GgufExpertTable& up, const GgufExpertTable& down,
               int hidden, int width, int tokens, int pairs, bool device_resident,
               const float* expert_scales, const float* input_signs, const float* middle_signs) {
#if defined(NINFER_TIER_VOLTA)
    if (!enabled() || tokens < 256 || !device_resident || pairs <= 0 ||
        expert_scales != nullptr || input_signs != nullptr || middle_signs != nullptr ||
        hidden <= 0 || hidden % 256 != 0 || width <= 0 || width % 64 != 0 ||
        gate.experts == nullptr || up.experts == nullptr || down.experts == nullptr) {
        return false;
    }
    const auto gt = detail::gguf_type(gate.format), ut = detail::gguf_type(up.format),
               dt = detail::gguf_type(down.format);
    return format_ok(gt, gate.row_bytes, hidden) && format_ok(ut, up.row_bytes, hidden) &&
           format_ok(dt, down.row_bytes, width) && gate.aligned16 && up.aligned16 &&
           down.aligned16;
#else
    (void)gate; (void)up; (void)down; (void)hidden; (void)width; (void)tokens; (void)pairs;
    (void)device_resident; (void)expert_scales; (void)input_signs; (void)middle_signs;
    return false;
#endif
}

void run(const gguf::MoeRouting& routing, int experts, int pairs, int hidden, int width,
         const GgufExpertTable& gate, const GgufExpertTable& up, const GgufExpertTable& down,
         const void* x_plane, __half* h, float* down_p,
         int32_t* tile0_device, cudaStream_t stream) {
#if defined(NINFER_TIER_VOLTA)
    if (debug_enabled()) {
        static std::atomic<unsigned> calls{0};
        if (calls.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "NINFER_MOE_V70_PREFILL: active (gu=%d/%d down=%d, pairs=%d)\n",
                         int(detail::gguf_type(gate.format)), int(detail::gguf_type(up.format)),
                         int(detail::gguf_type(down.format)), pairs);
        }
    }
    Args a{};
    a.gate = reinterpret_cast<const uint8_t* const*>(gate.experts);
    a.up   = reinterpret_cast<const uint8_t* const*>(up.experts);
    a.down = reinterpret_cast<const uint8_t* const*>(down.experts);
    a.gb = gate.row_bytes; a.ub = up.row_bytes; a.db = down.row_bytes;
    a.experts = experts;
    a.sorted = routing.sorted;
    a.bounds = routing.bounds;
    a.tile0 = tile0_device;
    tile0_kernel<<<1, 1, 0, stream>>>(routing.bounds, tile0_device, experts);
    a.pairs = pairs;
    a.ttiles = (pairs + TILE - 1) / TILE + experts; // upper bound; idle tiles return
    a.k_padded = hidden;   // 2048 / 256 is whole
    a.gate_type = static_cast<int>(detail::gguf_type(gate.format));
    a.up_type = static_cast<int>(detail::gguf_type(up.format));
    a.down_type = static_cast<int>(detail::gguf_type(down.format));
    a.cols = hidden;
    a.out_cols = width;
    a.wtiles = width / 64;
    a.x = static_cast<const __half*>(x_plane);
    a.factors = reinterpret_cast<const float*>(a.x + static_cast<int64_t>(pairs) * a.k_padded);
    a.out = h;
    dispatch<false>(a, a.gate_type, stream);
    a.x = h;
    a.factors = nullptr;
    a.out = down_p;
    a.cols = width;
    a.out_cols = hidden;
    a.wtiles = hidden / TILE;
    dispatch<true>(a, a.down_type, stream);
#else
    (void)routing; (void)pairs; (void)hidden; (void)width; (void)gate; (void)up; (void)down;
    (void)x_plane; (void)h; (void)down_p; (void)tile0_device; (void)stream;
#endif
}
} // namespace ninfer::ops::moe_v70_prefill
