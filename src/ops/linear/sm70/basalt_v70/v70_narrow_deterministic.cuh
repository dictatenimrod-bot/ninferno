#pragma once
// =====================================================================================
// Basalt narrow_product_v70 -> ninfer drop-in: bit-stable products for NARROW matrices
// (N <= 2048) and small token batches (T = 16..64), K <= 4096.
//
// Source: /tmp/opencode/lapilli-v100-src/src/prefill/narrow_product_v70.cu:1-458,
//         include/basalt/prefill/narrow_product_v70.hpp:1-47.
// Why: cuBLAS on V100 has no single algorithm for these shapes and splits K differently
// depending on T, so a row's bits change with batch width.  Here K is ALWAYS split into
// four quarters, one warp each; the quarters are summed in fixed order 0+1+2+3 at the end.
// Each warp stages its own 64x32 X + 64x32 W in shared memory and uses __syncwarp()
// (no CTA barrier in the K loop), so even a 16-token chunk fills all 4 schedulers.
//
// Differences from Basalt:
//   * Single K stream (K <= 4096) with Row<...> decoders instead of Basalt's four
//     format-specific Row readers (BlockRows/HalfRows/CopyRows/BrainRows); the
//     4-stream hyper-connection variant (K > 4096, narrow_streams) is NOT ported
//     here — see matmul-v100.md "Gaps".
//   * Shared layout reuses v70_mma884.cuh's sm_at<32> (one twist for X and W),
//     making the quad-pair product mapping identical to v70_direct_product.cuh.
//
// Resources (static + ptxas 12.4 sm_70, no GPU run):
//   smem = 4 warps * (64*32*2 + 64*32*2) = 32768 B (32 KiB), __launch_bounds__(128,2),
//   acc[2][2][8] = 32 float regs/thread, 0 spills.
// =====================================================================================

#include "v70_mma884.cuh"
#include "v70_direct_product.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::port::v70 {

inline constexpr int kNarrowFB = 64;
inline constexpr int kNarrowKS = 32;
inline constexpr int kNarrowMaxRows = 2048;
inline constexpr int kNarrowMaxK = 4096;

inline bool narrow_takes(int64_t N, int64_t K, int64_t ldy) {
    return N > 0 && N <= kNarrowMaxRows && N % kNarrowFB == 0 &&
           K > 0 && K <= kNarrowMaxK && K % 128 == 0 && ldy >= N && (ldy % 2) == 0;
}

namespace detail {

// X [T,K] fp16 row-major; W [N,K] in Row format; Y [T,ldy] fp32.
// out[t][n] = scale * sum_k X[t][k] * W[n][k] + (add ? Y[t][n] : 0).
// Rows of X per CTA: 16 or 32 while <= 80 CTAs fit the V100 (small chunks finish soonest),
// else 64 (fewest weight re-reads).
template <class Row>
__global__ void __launch_bounds__(128, 2) narrow_kernel(
    const __half* __restrict__ X, const void* W, const void* WS, int panel_shift,
    float* __restrict__ Y, int64_t ldy, int T, int K, int rows_of_x, float scale, int add) {
    extern __shared__ __align__(16) unsigned char sm[];
    constexpr int SIDE = kNarrowFB * kNarrowKS * 2;   // 4096 B per warp per operand
    constexpr int WARP_SM = 2 * SIDE;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const int t0 = blockIdx.y * rows_of_x;
    const int n = min(rows_of_x, T - t0);
    const int quarter = K >> 2, steps = quarter / kNarrowKS, k0 = warp * quarter;

    unsigned char* const st = sm + warp * WARP_SM;
    unsigned char* const ax = st;
    unsigned char* const bx = st + SIDE;
    // X: four lanes cooperate on one row (8 fp16 each), each lane covers eight rows.
    const uint4* const xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(t0 + (lane >> 2)) * K) + (lane & 3);
    // W: two rows per lane, 32 rows apart, written in row_of() order for bank-free stores.
    const int wl = row_of(lane);
    Row r0 = Row::make(W, wl, K, panel_shift);
    Row r1 = Row::make(W, 32 + wl, K, panel_shift);
    r0.set_scales(WS); r1.set_scales(WS);
    const unsigned ta = twist<kNarrowKS>(8 * p + ab);
    const unsigned a_at = (8 * p + ab) * kNarrowKS * 2;

    float acc[4][2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    uint4 xr[8];
    const auto load = [&](int i) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = (lane >> 2) + 8 * g;
            xr[g] = row < n ? __ldg(xp + static_cast<int64_t>(g) * (K / 8) + 4 * (k0 / 32 + i)) : make_uint4(0u, 0u, 0u, 0u);
        }
        r0.template load<false>(k0 / 32 + i);
        r1.template load<false>(k0 / 32 + i);
    };
    const auto put = [&](int i) {
#pragma unroll
        for (int g = 0; g < 8; ++g) *sm_at<kNarrowKS>(ax, (lane >> 2) + 8 * g, lane & 3) = xr[g];
        r0.give(k0 / 32 + i, 1, [&](int c, const uint4& eight) { *sm_at<kNarrowKS>(bx, wl, c) = eight; });
        r1.give(k0 / 32 + i, 1, [&](int c, const uint4& eight) { *sm_at<kNarrowKS>(bx, 32 + wl, c) = eight; });
    };
    load(0);
    for (int i = 0; i < steps; ++i) {
        put(i);
        if (i + 1 < steps) load(i + 1);
        __syncwarp();   // warp-private stage: no CTA barrier in the K loop
        direct_products<2, 2, kNarrowKS>(acc, ax + a_at, bx + a_at, ta, ta);
    }
    __syncthreads();   // all four quarters are done

    // Reduce quarters 0+1+2+3 in order, 16 X rows at a time through 16 KiB of shared
    // memory (reusing `sm`); the reduction order never depends on T or the launch.
    constexpr int PART_ROWS = 16;
    float* part = reinterpret_cast<float*>(sm);   // [4][PART_ROWS][64]
    const int ct = (lane & 1) + 4 * (lane >> 4);
    for (int tile_r = 0; tile_r < rows_of_x / PART_ROWS; ++tile_r) {
        // Quad pair p owns X groups 8*p and 8*p+32; find the (p,i) for each 8-row
        // group inside [16*tile_r, 16*tile_r+16).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int group = 2 * tile_r + half;         // 8-row group index
            const int pp = group & 3, ii = group >> 2;   // group == pp + 4*ii
            if (p == pp) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = 8 * group + ct + (e & 2);
                        const int c = 8 * (p + 4 * j) + (e & 4) + (lane & 2) + (e & 1);
                        part[(warp * PART_ROWS + (r & 15)) * 64 + c] = ii ? acc[1][j][e] : acc[0][j][e];
                    }
            }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int idx = lane + v * 32;
                const int r = tile_r * PART_ROWS + idx / 64, c = idx % 64;
                if (r >= n) continue;
                float sum = part[(0 * PART_ROWS + (r & 15)) * 64 + c];
#pragma unroll
                for (int z = 1; z < 4; ++z) sum += part[(z * PART_ROWS + (r & 15)) * 64 + c];
                sum *= scale;
                float* dst = Y + static_cast<int64_t>(t0 + r) * ldy + c;
                if (add) sum += *dst;
                *dst = sum;
            }
        }
        __syncthreads();
    }
}

} // namespace detail

// Host launcher: `scale` is the product's multiplier; `add == true` accumulates into Y.
// Preconditions: narrow_takes(N, K, ldy), X 16B-aligned, W aligned for Row.
template <class Row>
inline void narrow_product(const __half* X, const void* W, const void* WS, int panel_shift,
                           float* Y, int T, int N, int64_t ldy, int64_t K,
                           float scale, bool add, cudaStream_t stream) {
    if (T <= 0) return;
    const int64_t tiles = N / kNarrowFB;
    int rows_of_x = 64;
    for (const int r : {16, 32})
        if (((T + r - 1) / r) * tiles <= 80) { rows_of_x = r; break; }
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>((T + rows_of_x - 1) / rows_of_x));
    detail::narrow_kernel<Row><<<grid, 128, 32768, stream>>>(
        X, W, WS, panel_shift, Y, ldy, T, static_cast<int>(K), rows_of_x,
        scale, add ? 1 : 0);
}

} // namespace ninfer::port::v70
