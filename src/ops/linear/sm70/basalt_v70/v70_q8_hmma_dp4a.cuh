#pragma once
// =====================================================================================
// Basalt Q8 hmma ≈ dp4a -> ninfer drop-in: INT8 x INT8 GEMM on sm_70 FP16 tensor cores
// with the EXACT bits of an integer dp4a kernel.
//
// Source: /tmp/opencode/lapilli-v100-src/src/prefill/q8_gemm.cu:701-860,1025,
//         include/basalt/prefill/q8_gemm.hpp:71-74,
//         src/prefill/mmq/mmq_hmma_funcs.cuh:1-16.
// Exactness argument (Basalt q8_gemm.cu:702-707):
//   Each 32-value K block's int8 codes (|q| <= 127) are exact fp16 integers; a block's
//   16-deep mma steps produce an exact integer sum (32*127^2 = 516128 < 2^24) in the
//   fp32 accumulator, identical to __dp4a's int32 dot.  One fmaf(dot, a_scale*w_scale, acc)
//   per block in K order then gives the dp4a kernel's bits.  No int8 tensor cores are
//   needed (V100 has none); WMMA 16x16x16 __half lowers to sm_70's HMMA.884 instructions.
//   Basalt measured 2.1..3.3x over dp4a from 512 rows (37 vs 11.5 TFLOPS, docs/v100.md:57).
//
// Differences from ninfer's exact integer path (src/ops/linear/sm70/sm70_integer.cu):
//   * ninfer's group is 64 K values with an x_sum offset correction (:25,:186,:515);
//     here the group is 32 (Basalt's dp4a parity group).  Parity is against a 32-group
//     dp4a reference; to match a 64-group integer path, broadcast the 64-group scales
//     over both 32-value halves of a group (the sum of two exact integer dots is exact).
//   * Activation must be pre-quantized (ninfer integer_quantize_kernel::36 generalized
//     to 32-value blocks), codes biased by 128, scales FP32 [ntok][K/32].
//   * Weight codes [w_rows][K] int8 biased by 128, FP16 scales [w_rows][K/32] and
//     activation scales FP32 [ntok][K/32], both ROW-MAJOR (ninfer Q8_G32_FP16's
//     RowSplit planes; Basalt stores scales transposed [K/32][scale_plane_ld]).
//
// Resources (ptxas 12.4 sm_70, no GPU run): static shared = sizeof(Q8Tiles) = 29184 B
//   (~28.5 KiB); MIN_CTA=1 -> 187 regs, 0 spills; MIN_CTA=2 -> 128 regs, 72 B spills.
//   Env NINFER_V70_Q8_HMMA_CTAS=2 selects the 2-CTA/SM variant for ABBA testing.
// =====================================================================================

#include "v70_mma884.cuh"

#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::port::v70 {

inline constexpr int kQ8Tok = 64, kQ8Rows = 128, kQ8StageK = 64, kQ8Threads = 256;
inline constexpr int kQ8Ld = kQ8StageK + 8;

struct Q8Tiles {
    __half a[kQ8Tok][kQ8Ld];       // 64 x 72 fp16 = 9216 B
    __half b[kQ8Rows][kQ8Ld];      // 128 x 72 fp16 = 18432 B
    float asc[2][kQ8Tok];          // 2 x 64 float = 512 B
    float wsc[2][kQ8Rows];         // 2 x 128 float = 1024 B
};                                 // total 29184 B, __align__(128)

namespace detail {

// Lane's element e of a 16x16 FP32 accumulator on Volta (Basalt q8_gemm.cu:718-719,
// measured against mma.sync.m8n8k4).
__device__ __forceinline__ int q8_row0(int lane) {
    return (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
}
__device__ __forceinline__ int q8_col0(int lane) {
    return 8 * ((lane >> 3) & 1) + (lane & 2);
}
// 16 biased int8 codes -> 16 fp16 integers (code - 128), exact.
__device__ __forceinline__ void q8_put16(__half* dst, uint4 v) {
    const __half2 bias = bias_h2(128);
    // Signed int8 codes -> q+128 via sign-bit flip, then exact subtraction of 1152.
    const uint2 a = decode4_biased(v.x ^ 0x80808080u, bias), b = decode4_biased(v.y ^ 0x80808080u, bias);
    const uint2 c = decode4_biased(v.z ^ 0x80808080u, bias), d = decode4_biased(v.w ^ 0x80808080u, bias);
    *reinterpret_cast<uint4*>(dst) = make_uint4(a.x, a.y, b.x, b.y);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(c.x, c.y, d.x, d.y);
}

template <int MIN_CTA = 1>
__global__ void __launch_bounds__(kQ8Threads, MIN_CTA) q8_hmma_dp4a_kernel(
    const int8_t* __restrict__ w, const __half* __restrict__ w_sc,
    int w_rows, const int8_t* __restrict__ a, const float* __restrict__ a_sc,
    int ntok, int k_cols, float* __restrict__ dst, int64_t ld, int add) {
    const int nb = k_cols / 32;
    using namespace nvcuda;
    __shared__ __align__(128) unsigned char raw[sizeof(Q8Tiles)];
    Q8Tiles& sm = *reinterpret_cast<Q8Tiles*>(raw);
    const int row0 = blockIdx.x * kQ8Rows, tok0 = blockIdx.y * kQ8Tok;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;   // warp's 32 x 32 tile: 2x2 WMMA fragments

    const int lt = tid >> 2, lc = (tid & 3) * 16;
    const bool a_ok = tok0 + lt < ntok, b_ok0 = row0 + lt < w_rows, b_ok1 = row0 + lt + 64 < w_rows;
    const int8_t* a_src = a + static_cast<int64_t>(a_ok ? tok0 + lt : 0) * k_cols + lc;
    const int8_t* b_src0 = w + static_cast<int64_t>(b_ok0 ? row0 + lt : 0) * k_cols + lc;
    const int8_t* b_src1 = w + static_cast<int64_t>(b_ok1 ? row0 + lt + 64 : 0) * k_cols + lc;
    const int st = tid & 63, sn = tid & 127;
    const bool sa_ok = tid < 2 * kQ8Tok && tok0 + st < ntok, sw_ok = row0 + sn < w_rows;
    uint4 ra = make_uint4(0u, 0u, 0u, 0u), rb0 = ra, rb1 = ra;
    float rsa = 0.0f, rsw = 0.0f;

    const auto load = [&](int kb) {   // stage of K blocks kb and kb + 1 (64 values)
        const int k = kb * 32;
        if (a_ok) ra = __ldg(reinterpret_cast<const uint4*>(a_src + k));
        if (b_ok0) rb0 = __ldg(reinterpret_cast<const uint4*>(b_src0 + k));
        if (b_ok1) rb1 = __ldg(reinterpret_cast<const uint4*>(b_src1 + k));
        if (sa_ok) rsa = __ldg(a_sc + static_cast<int64_t>(tok0 + st) * nb + kb + (tid >> 6));
        if (sw_ok) rsw = __half2float(__ldg(w_sc + static_cast<int64_t>(row0 + sn) * nb + kb + (tid >> 7)));
    };
    const auto store = [&]() {
        q8_put16(&sm.a[lt][lc], ra);
        q8_put16(&sm.b[lt][lc], rb0);
        q8_put16(&sm.b[lt + 64][lc], rb1);
        if (tid < 2 * kQ8Tok) sm.asc[tid >> 6][st] = rsa;
        sm.wsc[tid >> 7][sn] = rsw;
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    const int r0 = q8_row0(lane), c0 = q8_col0(lane);

    const int stages = k_cols / kQ8StageK;
    load(0);
    for (int s = 0; s < stages; ++s) {
        __syncthreads();
        store();
        __syncthreads();
        if (s + 1 < stages) load(2 * (s + 1));
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            // Two exact 16-deep mma steps = exact int32 dot of one 32-value block.
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::fill_fragment(dot[i][j], 0.0f);
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    wmma::load_matrix_sync(fa[i], &sm.a[32 * wm + 16 * i][32 * blk + kk], kQ8Ld);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &sm.b[32 * wn + 16 * j][32 * blk + kk], kQ8Ld);
#pragma unroll
                    for (int i = 0; i < 2; ++i) wmma::mma_sync(dot[i][j], fa[i], fb, dot[i][j]);
                }
            }
            // One FP32 FMA per 32-value block, in K order (dp4a kernel's bits).
            float sa[2][2], sw[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sa[i][0] = sm.asc[blk][32 * wm + 16 * i + r0];
                sa[i][1] = sm.asc[blk][32 * wm + 16 * i + r0 + 2];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float* p = &sm.wsc[blk][32 * wn + 16 * j + c0];
                sw[j][0] = p[0]; sw[j][1] = p[1]; sw[j][2] = p[4]; sw[j][3] = p[5];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc[i][j].x[e] = fmaf(dot[i][j].x[e],
                                              sa[i][(e >> 1) & 1] * sw[j][(e & 1) + 2 * (e >> 2)],
                                              acc[i][j].x[e]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tk = tok0 + 32 * wm + 16 * i + r0 + (e & 2);
                const int row = row0 + 32 * wn + 16 * j + c0 + (e & 1) + 4 * (e >> 2);
                if (tk >= ntok || row >= w_rows) continue;
                float* d = dst + static_cast<int64_t>(tk) * ld + row;
                *d = add ? (*d + acc[i][j].x[e]) : acc[i][j].x[e];
            }
}

} // namespace detail

// Opt-in switch (Basalt BASALT_Q8_HMMA / set_v70_kernel, q8_gemm.cu:862-872).
inline bool q8_hmma_dp4a_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NINFER_V70_Q8_HMMA");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// Host launcher.  Preconditions: K % 64 == 0, scales row-major [rows][K/32],
// codes 16B-aligned, dst 8B-aligned.
inline void q8_hmma_dp4a(const int8_t* w_codes, const __half* w_scales,
                         int w_rows, const int8_t* a_codes, const float* a_scales,
                         int ntok, int k_cols, float* dst, int64_t ld, bool add,
                         cudaStream_t stream) {
    if (ntok <= 0 || w_rows <= 0 || k_cols <= 0 || !q8_hmma_dp4a_enabled()) return;
    const dim3 grid((static_cast<unsigned>(w_rows) + kQ8Rows - 1) / kQ8Rows,
                    (static_cast<unsigned>(ntok) + kQ8Tok - 1) / kQ8Tok);
    // ptxas 12.4 sm_70: MIN_CTA=1 -> 187 regs, 0 spills, 8 warps/SM;
    // MIN_CTA=2 -> 128 regs, 72 B spills, 16 warps/SM (Basalt's setting).
    static const int min_cta = [] {
        const char* e = std::getenv("NINFER_V70_Q8_HMMA_CTAS");
        return (e != nullptr && e[0] == '2') ? 2 : 1;
    }();
    if (min_cta == 2)
        detail::q8_hmma_dp4a_kernel<2><<<grid, kQ8Threads, 0, stream>>>(
            w_codes, w_scales, w_rows, a_codes, a_scales,
            ntok, k_cols, dst, ld, add ? 1 : 0);
    else
        detail::q8_hmma_dp4a_kernel<1><<<grid, kQ8Threads, 0, stream>>>(
        w_codes, w_scales, w_rows, a_codes, a_scales,
        ntok, k_cols, dst, ld, add ? 1 : 0);
}

} // namespace ninfer::port::v70
