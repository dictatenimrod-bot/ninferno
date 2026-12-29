#pragma once
// =====================================================================================
// Basalt moe_v70 -> ninfer drop-in: grouped MoE FFN prefill on sm_70 tensor cores with
// gate+up -> SiLU -> FP16 hidden -> down fused into TWO launches for the whole expert group.
//
// Source: /tmp/opencode/lapilli-v100-src/src/prefill/moe_v70.cu:1-337,
//         include/basalt/prefill/moe_v70.hpp:1-59.
// Key ideas taken:
//   * Weight rows are decoded in place from their stored blocks straight into shared
//     memory (no FP16 weight copy in HBM), unlike ninfer's slab + cuBLAS wide route
//     (src/ops/linear/sm70/sm70_gemm.cuh:48-69) and unlike its 32-token register-only
//     fused prototype (src/ops/volta_fused_dequant_g64.cuh:102-205).
//   * One launch covers ALL experts via a binary search on tile0 (moe_v70.cu:93-97),
//     avoiding one kernel launch per expert.
//   * Single ordered K chain from zero per output row -> row bits independent of batch
//     width / chunk cut / tile placement (Basalt docs/v100.md:52-72).
//   * Bank-conflict-free shared layout via at(r,c) and row_of(lane) (moe_v70.cu:64-66).
//
// Differences from Basalt:
//   * One Row format for gate, up and down (Basalt's ANY_TYPE allowed gate/up to differ);
//     separate code/FP16-scale planes per expert (ninfer QuantLayout::RowSplit/Panel),
//     instead of GGUF's interleaved 34/144/... -byte blocks in one blob.
//   * kMaxExperts = 96 (V100's kernel-argument limit is 4096 bytes; Basalt's 192 with
//     3 arrays of 8-byte pointers exceeds it once ninfer's extra scale planes are added).
//   * Gate+up and down are both launched by group_experts(); hidden scaling reproduces
//     Basalt's kHiddenCarry = 1/64, so down's scale is 1.0f when Row emits 64x weights.
//
// Resources (from code + ptxas 12.4 sm_70 check, no GPU run):
//   TILE=128, KS=32, SMEM=2*(2*128*32*2)=32768 B (32 KiB), __launch_bounds__(128,2),
//   acc[4][4][8] = 128 float registers/thread + double-buffered shared stage;
//   4 warps = 1 per scheduler, 2 CTAs/SM = 8 warps/SM with 16 independent dot chains.
// =====================================================================================

#include "v70_mma884.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::port::v70 {

inline constexpr int kMaxExperts = 96;
inline constexpr int kMoeTile = 128;
inline constexpr int kMoeKS = 32;
inline constexpr int kMoeStage = 2 * kMoeTile * kMoeKS * 2;   // 16384 B
inline constexpr int kMoeSmem = 2 * kMoeStage;                // 32768 B

struct MoeGroup {
    // Expert q's routed rows occupy [row[q], row[q]+rows[q]) of the layer's routed rows,
    // and [hrow[q], hrow[q]+rows[q]) of the hidden scratch.  Up/down matrices sit at
    // up_at / down_at byte offsets in that expert's code plane.
    std::array<const uint8_t*, kMaxExperts> blob{};         // code plane [ff, embd] gate|up; [embd, ff] down
    std::array<const __half*,  kMaxExperts> scales{};       // FP16 scale plane gate|up
    std::array<const __half*,  kMaxExperts> down_scales{};  // FP16 scale plane down
    std::array<int32_t, kMaxExperts> row{}, hrow{}, rows{};
    std::array<uint16_t, kMaxExperts> tile0{};
    int n = 0;
    int embd = 0, ff = 0;
    size_t up_at = 0, down_at = 0;   // byte offsets of the up and down code/scale planes
    int panel_shift = 0;             // 0: RowSplit, 2: RowSplitPanel
    const __half* x = nullptr;       // [tokens, embd] fp16 activations
    const int32_t* src = nullptr;    // [total routed rows] -> token index in x
    __half* h = nullptr;             // [sum(rows), ff] fp16 hidden scratch
    float* out = nullptr;            // [sum(rows), embd] fp32 output

    void add(const uint8_t* code, const __half* sc, const __half* dsc,
             int32_t first, int32_t count) {
        blob[n] = code; scales[n] = sc; down_scales[n] = dsc;
        row[n] = first; rows[n] = count; n++;
    }
};

namespace detail {

struct MoeArgs {
    const uint8_t* blob[kMaxExperts];
    const __half* scales[kMaxExperts];
    const __half* down_scales[kMaxExperts];
    int32_t row[kMaxExperts], hrow[kMaxExperts], rows[kMaxExperts];
    uint16_t tile0[kMaxExperts];
    const __half* x;
    const int32_t* src;
    void* out;
    size_t at[2], sat[2];  // byte offsets in code and FP16-scale planes: gate|up, down
    int n, cols, out_cols, wtiles, panel_shift;
    __device__ __forceinline__ const __half* scale_plane(int q, int which) const {
        return which ? down_scales[q] : scales[q];
    }
};
static_assert(sizeof(MoeArgs) <= 4096, "V100 kernel argument limit");

// Chunk c (8 fp16 = 16 B) of row r in a stage; XOR with row bits 1 and 3 avoids bank
// conflicts for 8 lanes reading rows 0..3 of two quad pairs (moe_v70.cu:61-64).
__device__ __forceinline__ int moe_at(int r, int c) {
    return r * 64 + ((c ^ (((r >> 1) & 1) | ((r >> 2) & 2))) << 4);
}

template <int NC>
__device__ __forceinline__ void moe_products(float (&acc)[4][4][8],
                                             const unsigned char* st, int w, int p, int ab) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 A[4], B[NC];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            A[i] = *reinterpret_cast<const uint4*>(st + moe_at(8 * (p + 4 * i) + ab, c));
#pragma unroll
        for (int j = 0; j < NC; ++j)
            B[j] = *reinterpret_cast<const uint4*>(st + kMoeStage / 2 + moe_at(8 * (w + 4 * j) + ab, c));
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

// TY: Row decoder.  DOWN=false: gate (warps 0,1; 64 weight rows) + up (warps 2,3; 64 rows)
// produce h = silu(gate*fg) * (up*fu) * kHiddenCarry in FP16.
// DOWN=true:  128 weight rows produce out[row] = down h in FP32.
template <class Row, bool DOWN>
__global__ void __launch_bounds__(kMoeTile, 2) moe_grouped_kernel(const MoeArgs a) {
    extern __shared__ __align__(16) unsigned char sm[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const int wt = blockIdx.x % a.wtiles, t = blockIdx.x / a.wtiles;
    int q = 0;
    for (int s = 128; s > 0; s >>= 1)
        if (q + s < a.n && t >= a.tile0[q + s]) q += s;
    const int in = (t - a.tile0[q]) * kMoeTile, n = min(kMoeTile, a.rows[q] - in);
    const int r0 = a.row[q] + in, h0 = a.hrow[q] + in;
    const int nc = min(4, max(0, ((n + 7) / 8 - w + 3) / 4));

    // Weight row of this lane: gate/up use 64+64 rows split across warps; down uses 128.
    const int wl = row_of(lane);
    int wrow;
    Row decoder;
    if constexpr (DOWN) {
        wrow = kMoeTile * wt + 32 * w + wl;
        decoder = Row::make(a.blob[q] + a.at[1], wrow, a.cols, a.panel_shift);
        decoder.set_scales(a.scale_plane(q, 1) + a.sat[1]);
    } else {
        wrow = (kMoeTile / 2) * wt + 32 * (w & 1) + wl;
        decoder = Row::make(a.blob[q] + a.at[w >> 1], wrow, a.cols, a.panel_shift);
        decoder.set_scales(a.scale_plane(q, 0) + (w >> 1 ? a.sat[0] : 0));
    }
    const __half* xp[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = 32 * w + 8 * g + (lane >> 2);
        xp[g] = r >= n ? nullptr : a.x + static_cast<int64_t>(DOWN ? h0 + r : a.src[r0 + r]) * a.cols + 8 * (lane & 3);
    }
    uint4 xv[4];
    const auto load = [&](int i) {
        decoder.template load<false>(i);
#pragma unroll
        for (int g = 0; g < 4; ++g)
            xv[g] = xp[g] ? *reinterpret_cast<const uint4*>(xp[g] + kMoeKS * i) : make_uint4(0u, 0u, 0u, 0u);
    };
    float acc[4][4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int steps = a.cols / kMoeKS;
    load(0);
    for (int i = 0; i < steps; ++i) {
        unsigned char* st = sm + (i & 1) * kMoeStage;
#pragma unroll
        for (int g = 0; g < 4; ++g)
            *reinterpret_cast<uint4*>(st + kMoeStage / 2 + moe_at(32 * w + 8 * g + (lane >> 2), lane & 3)) = xv[g];
        decoder.give(i, 1, [&](int c, const uint4& eight) {
            *reinterpret_cast<uint4*>(st + moe_at(32 * w + wl, c)) = eight;
        });
        __syncthreads();
        if (i + 1 < steps) load(i + 1);
        switch (nc) {
            case 4: moe_products<4>(acc, st, w, p, ab); break;
            case 3: moe_products<3>(acc, st, w, p, ab); break;
            case 2: moe_products<2>(acc, st, w, p, ab); break;
            case 1: moe_products<1>(acc, st, w, p, ab); break;
            default: break;
        }
    }
    __syncthreads();

    const int cr = (lane & 1) + 4 * (lane >> 4), cc = lane & 2;
    if constexpr (!DOWN) {
        // acc[i] for i<2 = gate, i+2 = up; same activation rows and same weight columns.
        __half* s = reinterpret_cast<__half*>(sm);
        const float fg = kWeightDown, fu = kWeightDown;   // decoders carry 64x weights
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float g = acc[i][j][e] * fg, u = acc[i + 2][j][e] * fu;
                    const float v = g / (1.0f + __expf(-g)) * u * kHiddenCarry;
                    s[(8 * (w + 4 * j) + cc + (e & 4) + (e & 1)) * 64 + 8 * (p + 4 * i) + cr + (e & 2)] =
                        __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                }
        __syncthreads();
        uint16_t* out = static_cast<uint16_t*>(a.out) + static_cast<int64_t>(h0) * a.out_cols + 64 * wt;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int r = 32 * w + 4 * g + (lane >> 3), c = lane & 7;
            if (r < n)
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * a.out_cols + 8 * c) =
                    reinterpret_cast<const uint4*>(sm)[r * 8 + c];
        }
    } else {
        // 64 activation rows at a time, 128 fp32 output values each (moe_v70.cu:192-217).
        float* s = reinterpret_cast<float*>(sm);
        float* out = static_cast<float*>(a.out) + static_cast<int64_t>(r0) * a.out_cols + kMoeTile * wt;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (n > 64 * half) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            s[(8 * (w + 4 * j) + cc + (e & 4) + (e & 1)) * 128 + 8 * (p + 4 * i) + cr + (e & 2)] =
                                acc[i][j + 2 * half][e];   // 64x weights x (1/64) hidden == real dot
                __syncthreads();
#pragma unroll
                for (int g = 0; g < 16; ++g) {
                    const int r = 16 * w + g;
                    if (64 * half + r < n)
                        *reinterpret_cast<uint4*>(out + static_cast<int64_t>(64 * half + r) * a.out_cols + 4 * lane) =
                            reinterpret_cast<const uint4*>(sm)[r * 32 + lane];
                }
                __syncthreads();
            }
        }
    }
}

static inline MoeArgs pack(const MoeGroup& g) {
    MoeArgs a{};
    int tiles = 0, rows = 0;
    for (int q = 0; q < g.n; ++q) {
        a.blob[q] = g.blob[q]; a.scales[q] = g.scales[q]; a.down_scales[q] = g.down_scales[q];
        a.hrow[q] = rows; a.rows[q] = g.rows[q]; a.tile0[q] = static_cast<uint16_t>(tiles);
        rows += g.rows[q];
        tiles += (g.rows[q] + kMoeTile - 1) / kMoeTile;
    }
    a.n = g.n; a.x = g.x; a.src = g.src; a.panel_shift = g.panel_shift;
    a.cols = g.embd; a.out_cols = g.ff; a.wtiles = g.ff / (kMoeTile / 2);
    return a;
}

} // namespace detail

// Gate+up -> hidden, then down -> out.  Preconditions:
//   embd % 128 == 0, ff % 64 == 0, all pointers aligned as Row requires, g.n <= kMaxExperts.
//   For ninfer RowSplit planes: at[0] / at[1] are byte offsets in the code plane, and
//   __half offsets at[0]/2, at[1]/2 in the scale plane (up typically starts at ff*row_bytes).
template <class Row>
inline void group_experts(const MoeGroup& g,
                          size_t up_code_offset, size_t up_scale_offset,
                          size_t down_code_offset, size_t down_scale_offset,
                          cudaStream_t stream) {
    if (g.n <= 0 || g.embd <= 0 || g.ff <= 0) return;
    detail::MoeArgs a = detail::pack(g);
    a.at[0] = up_code_offset; a.sat[0] = up_scale_offset;   // gate uses offset 0
    const unsigned gu_blocks = static_cast<unsigned>(a.tile0[g.n - 1] + (g.rows[g.n - 1] > 0 ? 1 : 0));
    detail::moe_grouped_kernel<Row, false><<<gu_blocks * static_cast<unsigned>(a.wtiles),
                                             kMoeTile, kMoeSmem, stream>>>(a);
    a.x = g.h;
    a.src = nullptr;
    a.out = g.out;
    a.at[0] = down_code_offset; a.sat[0] = down_scale_offset;
    a.cols = g.ff;
    a.out_cols = g.embd;
    a.wtiles = g.embd / kMoeTile;
    detail::moe_grouped_kernel<Row, true><<<gu_blocks * static_cast<unsigned>(a.wtiles),
                                            kMoeTile, kMoeSmem, stream>>>(a);
}

} // namespace ninfer::port::v70
