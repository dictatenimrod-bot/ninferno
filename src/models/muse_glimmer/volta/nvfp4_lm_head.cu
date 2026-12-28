// Native Volta (sm_70) LM-head, small-T HMMA and fused SwiGLU-prescale kernels for Muse
// Glimmer, ported from the Apache-2.0 reference `nvfp4_volta_linear.cu` (vr-dense).
// CUTLASS and cuBLAS are removed: the kernels below are the reference's own CUDA code
// (byte-identical), and the hosts only launch them. The reference's T > 16 CUTLASS /
// cuBLAS paths (`nvfp4_linear` dequant+GEMM, `nvfp4_fused_swiglu_prescale`
// interleaved-SwiGLU prefill) are dropped and throw instead of being stubbed.

#include "models/muse_glimmer/volta/nvfp4_lm_head.h"

#include "core/device_launch.h"
#include "ops/common/volta_mma.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::muse_glimmer::volta {

using ninfer::ops::volta_mma_qp_n;

namespace {

// ---------------------------------------------------------------------------
// Low-level NVFP4 E2M1 & E4M3FN Volta bit-manipulation decoders (exact)
// ---------------------------------------------------------------------------
// Decodes 8 E2M1 nibbles packed in QPN order into 4 half2 values = true_val * 2^-14.
__device__ __forceinline__ void decode_e2m1_quad_raw(std::uint32_t q, half2 (&out)[4]) {
    constexpr std::uint32_t kSign = 0x80008000u;
    constexpr std::uint32_t kExpM = 0x0E000E00u;
    std::uint32_t v0 = ((q << 12) & kSign) | ((q << 9) & kExpM);
    std::uint32_t v1 = ((q << 8) & kSign) | ((q << 5) & kExpM);
    std::uint32_t v2 = ((q << 4) & kSign) | ((q << 1) & kExpM);
    std::uint32_t v3 = (q & kSign) | ((q >> 3) & kExpM);
    out[0]           = *reinterpret_cast<half2*>(&v0);
    out[1]           = *reinterpret_cast<half2*>(&v1);
    out[2]           = *reinterpret_cast<half2*>(&v2);
    out[3]           = *reinterpret_cast<half2*>(&v3);
}

__device__ __forceinline__ half decode_e4m3_shift_h(std::uint8_t b) {
    const std::uint16_t hb =
        static_cast<std::uint16_t>((b & 0x80u) << 8) | static_cast<std::uint16_t>((b & 0x7fu) << 7);
    return __ushort_as_half(hb);
}

__device__ __forceinline__ half2 decode_e4m3_shift_h2(std::uint8_t b) {
    return __half2half2(decode_e4m3_shift_h(b));
}
// Helper: accumulate ONE K16 group (8 bytes = uint2 q, 1 E4M3 scale byte sb) into FP32 acc
// using Factor-Out-Scale dynamic pow2 pre-scaled x_h2[kb..kb+7].
__device__ __forceinline__ float fos_group16(std::uint32_t qx, std::uint32_t qy, std::uint8_t sb,
                                             const half2* __restrict__ x_h2, int kb, float acc) {
    half2 w[8];
    decode_e2m1_quad_raw(qx, *reinterpret_cast<half2(*)[4]>(&w[0]));
    decode_e2m1_quad_raw(qy, *reinterpret_cast<half2(*)[4]>(&w[4]));
    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x_h2 + kb));
    const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x_h2 + kb + 4));
    const auto* x0  = reinterpret_cast<const half2*>(&xv0);
    const auto* x1  = reinterpret_cast<const half2*>(&xv1);

    half2 h0 = __hmul2(w[0], x0[0]);
    half2 h1 = __hmul2(w[1], x0[1]);
    h0       = __hfma2(w[2], x0[2], h0);
    h1       = __hfma2(w[3], x0[3], h1);
    h0       = __hfma2(w[4], x1[0], h0);
    h1       = __hfma2(w[5], x1[1], h1);
    h0       = __hfma2(w[6], x1[2], h0);
    h1       = __hfma2(w[7], x1[3], h1);
    const float2 hf = __half22float2(__hadd2(h0, h1));
    const float sc  = __half2float(decode_e4m3_shift_h(sb));
    return fmaf(sc, hf.x + hf.y, acc);
}
// ---------------------------------------------------------------------------
// BREAKTHROUGH 1: Single-Pass In-CTA Cross-Warp K-Reduction QPN-K64 T=1 GEMV!
//   - Zero global split-K partials, zero second reduce kernel!
//   - 128-byte coalesced ld.global.cs.v4.u32 codes + ld.global.cs.u32 scales!
//   - 2-stage software pipelining across K64 chunks!
// ---------------------------------------------------------------------------
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (kWarps <= 2 ? 12 : (kWarps <= 4 ? 6 : 3)))
nvfp4_gemv_t1_qpn64_cta_kernel(const uint4* __restrict__ codes,
                               const std::uint32_t* __restrict__ scales,
                               const half* __restrict__ x_scaled,
                               const float* __restrict__ inv_sx_ptr, float inv_weight_divisor, int n,
                               int k, half* __restrict__ out) {
    __shared__ float smem[kWarps][32];

    const int tile     = static_cast<int>(blockIdx.x);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int chunks64 = k >> 6;
    const int c0       = (chunks64 * warp) / kWarps;
    const int cend     = (chunks64 * (warp + 1)) / kWarps;

    const std::int64_t tile_c_base = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t tile_s_base = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;
    const auto* x_h2               = reinterpret_cast<const half2*>(x_scaled);

    float acc = 0.0f;

    if (c0 < cend) {
        uint4 q0_cur, q1_cur;
        std::uint32_t s_cur;
        std::int64_t ci = tile_c_base + static_cast<std::int64_t>(c0) * 64;
        std::int64_t si = tile_s_base + static_cast<std::int64_t>(c0) * 32;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q0_cur.x), "=r"(q0_cur.y), "=r"(q0_cur.z), "=r"(q0_cur.w)
                     : "l"(codes + ci));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q1_cur.x), "=r"(q1_cur.y), "=r"(q1_cur.z), "=r"(q1_cur.w)
                     : "l"(codes + ci + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_cur) : "l"(scales + si));

        for (int ch = c0; ch < cend; ++ch) {
            uint4 q0_nxt, q1_nxt;
            std::uint32_t s_nxt;
            if (ch + 1 < cend) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(q0_nxt.x), "=r"(q0_nxt.y), "=r"(q0_nxt.z), "=r"(q0_nxt.w)
                             : "l"(codes + ci + 64));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(q1_nxt.x), "=r"(q1_nxt.y), "=r"(q1_nxt.z), "=r"(q1_nxt.w)
                             : "l"(codes + ci + 96));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_nxt) : "l"(scales + si + 32));
            }

            const int kb = ch * 32;
            acc = fos_group16(q0_cur.x, q0_cur.y, static_cast<std::uint8_t>(s_cur & 0xffu), x_h2,
                              kb + 0, acc);
            acc = fos_group16(q0_cur.z, q0_cur.w, static_cast<std::uint8_t>((s_cur >> 8) & 0xffu),
                              x_h2, kb + 8, acc);
            acc = fos_group16(q1_cur.x, q1_cur.y, static_cast<std::uint8_t>((s_cur >> 16) & 0xffu),
                              x_h2, kb + 16, acc);
            acc = fos_group16(q1_cur.z, q1_cur.w, static_cast<std::uint8_t>((s_cur >> 24) & 0xffu),
                              x_h2, kb + 24, acc);

            q0_cur = q0_nxt;
            q1_cur = q1_nxt;
            s_cur  = s_nxt;
            ci += 64;
            si += 32;
        }
    }

    if constexpr (kWarps == 1) {
        const int row = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
        if (row < n) {
            const float sc = (256.0f * 16384.0f) * inv_weight_divisor * inv_sx_ptr[0];
            out[row]       = __float2half_rn(acc * sc);
        }
    } else {
        smem[warp][lane] = acc;
        __syncthreads();
        if (warp == 0) {
            float sum = smem[0][lane];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) { sum += smem[w][lane]; }
            const int row = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
            if (row < n) {
                const float sc = (256.0f * 16384.0f) * inv_weight_divisor * inv_sx_ptr[0];
                out[row]       = __float2half_rn(sum * sc);
            }
        }
    }
}
// ---------------------------------------------------------------------------
// BREAKTHROUGH 2: Single-Pass In-CTA Dual-Row Gate+Up SwiGLU QPN-K64 T=1!
//   - 2 warps/CTA x 624 CTAs = 1248 warps (15.6 warps/SM)!
//   - Shares x_scaled loads between gate and up in registers!
//   - Computes silu(gate) * up right inside the CTA and writes ONLY h_f32[19968] (80 KB in L2)!
//   - Followed by a tiny 1-block 3-us f32_to_prescaled_f16 kernel -> exact pow2 FP16!
// ---------------------------------------------------------------------------
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 8)
nvfp4_dual_swiglu_t1_qpn64_cta_kernel(const uint4* __restrict__ codes,
                                      const std::uint32_t* __restrict__ scales,
                                      const half* __restrict__ x_scaled,
                                      const float* __restrict__ inv_sx_ptr,
                                      float inv_weight_divisor, int inter, int k,
                                      float* __restrict__ h_f32) {
    __shared__ float smem_g[kWarps][32];
    __shared__ float smem_u[kWarps][32];

    const int tile       = static_cast<int>(blockIdx.x); // 0 .. inter/32 - 1
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int half_tiles = inter >> 5;
    const int chunks64   = k >> 6;
    const int c0         = (chunks64 * warp) / kWarps;
    const int cend       = (chunks64 * (warp + 1)) / kWarps;

    const std::int64_t gc_base = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t gs_base = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;
    const std::int64_t uc_base = static_cast<std::int64_t>(tile + half_tiles) * chunks64 * 64 + lane;
    const std::int64_t us_base = static_cast<std::int64_t>(tile + half_tiles) * chunks64 * 32 + lane;
    const auto* x_h2           = reinterpret_cast<const half2*>(x_scaled);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (c0 < cend) {
        std::int64_t coff = static_cast<std::int64_t>(c0) * 64;
        std::int64_t soff = static_cast<std::int64_t>(c0) * 32;
        uint4 qg0_c, qg1_c, qu0_c, qu1_c;
        std::uint32_t sg_c, su_c;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qg0_c.x), "=r"(qg0_c.y), "=r"(qg0_c.z), "=r"(qg0_c.w)
                     : "l"(codes + gc_base + coff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qg1_c.x), "=r"(qg1_c.y), "=r"(qg1_c.z), "=r"(qg1_c.w)
                     : "l"(codes + gc_base + coff + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(sg_c) : "l"(scales + gs_base + soff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qu0_c.x), "=r"(qu0_c.y), "=r"(qu0_c.z), "=r"(qu0_c.w)
                     : "l"(codes + uc_base + coff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qu1_c.x), "=r"(qu1_c.y), "=r"(qu1_c.z), "=r"(qu1_c.w)
                     : "l"(codes + uc_base + coff + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(su_c) : "l"(scales + us_base + soff));

        for (int ch = c0; ch < cend; ++ch) {
            uint4 qg0_n, qg1_n, qu0_n, qu1_n;
            std::uint32_t sg_n, su_n;
            if (ch + 1 < cend) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(qg0_n.x), "=r"(qg0_n.y), "=r"(qg0_n.z), "=r"(qg0_n.w)
                             : "l"(codes + gc_base + coff + 64));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(qg1_n.x), "=r"(qg1_n.y), "=r"(qg1_n.z), "=r"(qg1_n.w)
                             : "l"(codes + gc_base + coff + 96));
                asm volatile("ld.global.cs.u32 %0, [%1];"
                             : "=r"(sg_n)
                             : "l"(scales + gs_base + soff + 32));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(qu0_n.x), "=r"(qu0_n.y), "=r"(qu0_n.z), "=r"(qu0_n.w)
                             : "l"(codes + uc_base + coff + 64));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(qu1_n.x), "=r"(qu1_n.y), "=r"(qu1_n.z), "=r"(qu1_n.w)
                             : "l"(codes + uc_base + coff + 96));
                asm volatile("ld.global.cs.u32 %0, [%1];"
                             : "=r"(su_n)
                             : "l"(scales + us_base + soff + 32));
            }

            const int kb = ch * 32;
            acc_g = fos_group16(qg0_c.x, qg0_c.y, static_cast<std::uint8_t>(sg_c & 0xffu), x_h2,
                                kb + 0, acc_g);
            acc_u = fos_group16(qu0_c.x, qu0_c.y, static_cast<std::uint8_t>(su_c & 0xffu), x_h2,
                                kb + 0, acc_u);
            acc_g = fos_group16(qg0_c.z, qg0_c.w, static_cast<std::uint8_t>((sg_c >> 8) & 0xffu),
                                x_h2, kb + 8, acc_g);
            acc_u = fos_group16(qu0_c.z, qu0_c.w, static_cast<std::uint8_t>((su_c >> 8) & 0xffu),
                                x_h2, kb + 8, acc_u);
            acc_g = fos_group16(qg1_c.x, qg1_c.y, static_cast<std::uint8_t>((sg_c >> 16) & 0xffu),
                                x_h2, kb + 16, acc_g);
            acc_u = fos_group16(qu1_c.x, qu1_c.y, static_cast<std::uint8_t>((su_c >> 16) & 0xffu),
                                x_h2, kb + 16, acc_u);
            acc_g = fos_group16(qg1_c.z, qg1_c.w, static_cast<std::uint8_t>((sg_c >> 24) & 0xffu),
                                x_h2, kb + 24, acc_g);
            acc_u = fos_group16(qu1_c.z, qu1_c.w, static_cast<std::uint8_t>((su_c >> 24) & 0xffu),
                                x_h2, kb + 24, acc_u);

            qg0_c = qg0_n;
            qg1_c = qg1_n;
            sg_c  = sg_n;
            qu0_c = qu0_n;
            qu1_c = qu1_n;
            su_c  = su_n;
            coff += 64;
            soff += 32;
        }
    }

    smem_g[warp][lane] = acc_g;
    smem_u[warp][lane] = acc_u;
    __syncthreads();
    if (warp == 0) {
        float g = smem_g[0][lane];
        float u = smem_u[0][lane];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            g += smem_g[w][lane];
            u += smem_u[w][lane];
        }
        const int row = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
        if (row < inter) {
            const float sc = (256.0f * 16384.0f) * inv_weight_divisor * inv_sx_ptr[0];
            g *= sc;
            u *= sc;
            h_f32[row] = __fdividef(g, 1.0f + __expf(-g)) * u;
        }
    }
}
// Fast batched (num_tokens CTAs x 256 threads) vectorized float4 -> pow2-prescaled half2!
__global__ void f32_to_prescaled_f16_19968_kernel(const float* __restrict__ h_f32, int inter,
                                                  half* __restrict__ h_scaled,
                                                  float* __restrict__ inv_sh_out) {
    __shared__ float smem[8];
    const int tok    = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int quads  = inter >> 2;                    // 4992
    const auto* src4 = reinterpret_cast<const float4*>(h_f32 + static_cast<std::int64_t>(tok) * inter);

    float amax = 0.0f;
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = src4[qi];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) { smem[warp] = amax; }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) { smem[0] = m; }
    }
    __syncthreads();
    const float max_v = smem[0];

    float sx  = 1.0f;
    float isx = 1.0f;
    if (max_v > 1.0e-12f && isfinite(max_v)) {
        int exp = ilogbf(max_v);
        int p   = 13 - exp;
        if (p < -10) { p = -10; }
        if (p > 14) { p = 14; }
        sx  = ldexpf(1.0f, p);
        isx = ldexpf(1.0f, -p);
    }
    if (tid == 0) { inv_sh_out[tok] = isx; }

    auto* dst2 = reinterpret_cast<uint2*>(h_scaled + static_cast<std::int64_t>(tok) * inter);
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = src4[qi];
        uint2 u;
        auto* h2 = reinterpret_cast<half2*>(&u);
        h2[0]    = __floats2half2_rn(v.x * sx, v.y * sx);
        h2[1]    = __floats2half2_rn(v.z * sx, v.w * sx);
        dst2[qi] = u;
    }
}
// ---------------------------------------------------------------------------
// BREAKTHROUGH 3: QPN-K64 Volta Tensor-Core HMMA (mma.sync.m8n8k4) for T=2..16!
//   - 100% COALESCED 128B warp staging of x_scaled into bank-conflict-free x_smem[w][8][9]
//     (union with smem_reduce -> ZERO extra SMEM, 32x fewer L1/L2 transactions!)
//   - 128-byte coalesced uint4 codes + uint32 scales with 2-stage prefetching!
// ---------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
__device__ __forceinline__ void hmma_group16_smem(std::uint32_t qx, std::uint32_t qy,
                                                  std::uint8_t sb, half2 div_folded,
                                                  const uint4& a0, const uint4& a1,
                                                  float (&d)[8]) {
    const half2 sc = __hmul2(decode_e4m3_shift_h2(sb), div_folded);
    half2 b[8];
    decode_e2m1_quad_raw(qx, *reinterpret_cast<half2(*)[4]>(&b[0]));
    decode_e2m1_quad_raw(qy, *reinterpret_cast<half2(*)[4]>(&b[4]));
#pragma unroll
    for (int j = 0; j < 8; ++j) { b[j] = __hmul2(b[j], sc); }

    const auto* bu = reinterpret_cast<const unsigned*>(b);
    volta_mma_qp_n(d, a0.x, a0.y, bu[0], bu[1]);
    volta_mma_qp_n(d, a0.z, a0.w, bu[2], bu[3]);
    volta_mma_qp_n(d, a1.x, a1.y, bu[4], bu[5]);
    volta_mma_qp_n(d, a1.z, a1.w, bu[6], bu[7]);
}

// Single-weight-decode T=9..16 HMMA helper: decodes NVFP4 b[8] ONCE in registers and multiplies
// BOTH token group 0..7 (d0) and token group 8..15 (d1) -> 2x fewer HBM2 reads & 2x less decode ALU!
__device__ __forceinline__ void hmma_group16_smem_t16(std::uint32_t qx, std::uint32_t qy,
                                                      std::uint8_t sb, half2 div_folded,
                                                      const uint4& a0_0, const uint4& a1_0,
                                                      const uint4& a0_1, const uint4& a1_1,
                                                      float (&d0)[8], float (&d1)[8]) {
    const half2 sc = __hmul2(decode_e4m3_shift_h2(sb), div_folded);
    half2 b[8];
    decode_e2m1_quad_raw(qx, *reinterpret_cast<half2(*)[4]>(&b[0]));
    decode_e2m1_quad_raw(qy, *reinterpret_cast<half2(*)[4]>(&b[4]));
#pragma unroll
    for (int j = 0; j < 8; ++j) { b[j] = __hmul2(b[j], sc); }

    const auto* bu = reinterpret_cast<const unsigned*>(b);
    volta_mma_qp_n(d0, a0_0.x, a0_0.y, bu[0], bu[1]);
    volta_mma_qp_n(d1, a0_1.x, a0_1.y, bu[0], bu[1]);
    volta_mma_qp_n(d0, a0_0.z, a0_0.w, bu[2], bu[3]);
    volta_mma_qp_n(d1, a0_1.z, a0_1.w, bu[2], bu[3]);
    volta_mma_qp_n(d0, a1_0.x, a1_0.y, bu[4], bu[5]);
    volta_mma_qp_n(d1, a1_1.x, a1_1.y, bu[4], bu[5]);
    volta_mma_qp_n(d0, a1_0.z, a1_0.w, bu[6], bu[7]);
    volta_mma_qp_n(d1, a1_1.z, a1_1.w, bu[6], bu[7]);
}

// Single-Weight-Read T=9..16 Volta HMMA kernel (reads 14.6 GiB weights ONCE for up to 16 tokens!).
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (kWarps <= 4 ? 4 : (kWarps <= 6 ? 3 : 2)))
nvfp4_qpn64_hmma_t16_kernel(const uint4* __restrict__ codes,
                            const std::uint32_t* __restrict__ scales,
                            const half* __restrict__ x_scaled,
                            const float* __restrict__ inv_sx, float inv_weight_divisor, int n,
                            int k, int num_tokens, half* __restrict__ out) {
    __shared__ union {
        uint4 x_smem[kWarps][16][9];  // 16 tokens x 64 halves (9.0 KiB for 4w, 13.5 KiB for 6w)
        float reduce[kWarps][16][32]; // 8.0 KiB for 4w, 12.0 KiB for 6w
    } smem;

    const int tile   = static_cast<int>(blockIdx.x);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;

    const int a_row    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int x_r0     = lane >> 3; // 0..3
    const int x_r1     = x_r0 + 4;  // 4..7
    const int x_r2     = x_r0 + 8;  // 8..11
    const int x_r3     = x_r0 + 12; // 12..15
    const int x_c      = lane & 7;  // 0..7
    const int chunks64 = k >> 6;
    const int c0       = (chunks64 * warp) / kWarps;
    const int cend     = (chunks64 * (warp + 1)) / kWarps;

    const half2 div_folded = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));
    float d0[8]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d1[8]            = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::int64_t tile_c_base = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t tile_s_base = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;
    const half* xr0_base = (x_r0 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r0) * k) : nullptr;
    const half* xr1_base = (x_r1 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r1) * k) : nullptr;
    const half* xr2_base = (x_r2 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r2) * k) : nullptr;
    const half* xr3_base = (x_r3 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r3) * k) : nullptr;

    if (c0 < cend) {
        uint4 q0_cur, q1_cur;
        std::uint32_t s_cur;
        std::int64_t ci = tile_c_base + static_cast<std::int64_t>(c0) * 64;
        std::int64_t si = tile_s_base + static_cast<std::int64_t>(c0) * 32;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q0_cur.x), "=r"(q0_cur.y), "=r"(q0_cur.z), "=r"(q0_cur.w)
                     : "l"(codes + ci));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q1_cur.x), "=r"(q1_cur.y), "=r"(q1_cur.z), "=r"(q1_cur.w)
                     : "l"(codes + ci + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_cur) : "l"(scales + si));

        for (int ch = c0; ch < cend; ++ch) {
            const int kb = ch * 64;
            smem.x_smem[warp][x_r0][x_c] =
                xr0_base ? __ldg(reinterpret_cast<const uint4*>(xr0_base + kb) + x_c) : make_uint4(0, 0, 0, 0);
            smem.x_smem[warp][x_r1][x_c] =
                xr1_base ? __ldg(reinterpret_cast<const uint4*>(xr1_base + kb) + x_c) : make_uint4(0, 0, 0, 0);
            smem.x_smem[warp][x_r2][x_c] =
                xr2_base ? __ldg(reinterpret_cast<const uint4*>(xr2_base + kb) + x_c) : make_uint4(0, 0, 0, 0);
            smem.x_smem[warp][x_r3][x_c] =
                xr3_base ? __ldg(reinterpret_cast<const uint4*>(xr3_base + kb) + x_c) : make_uint4(0, 0, 0, 0);

            uint4 q0_nxt, q1_nxt;
            std::uint32_t s_nxt;
            if (ch + 1 < cend) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(q0_nxt.x), "=r"(q0_nxt.y), "=r"(q0_nxt.z), "=r"(q0_nxt.w)
                             : "l"(codes + ci + 64));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(q1_nxt.x), "=r"(q1_nxt.y), "=r"(q1_nxt.z), "=r"(q1_nxt.w)
                             : "l"(codes + ci + 96));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_nxt) : "l"(scales + si + 32));
            }
            __syncwarp();

            hmma_group16_smem_t16(q0_cur.x, q0_cur.y, static_cast<std::uint8_t>(s_cur & 0xffu),
                                  div_folded, smem.x_smem[warp][a_row][0], smem.x_smem[warp][a_row][1],
                                  smem.x_smem[warp][a_row + 8][0], smem.x_smem[warp][a_row + 8][1],
                                  d0, d1);
            hmma_group16_smem_t16(q0_cur.z, q0_cur.w, static_cast<std::uint8_t>((s_cur >> 8) & 0xffu),
                                  div_folded, smem.x_smem[warp][a_row][2], smem.x_smem[warp][a_row][3],
                                  smem.x_smem[warp][a_row + 8][2], smem.x_smem[warp][a_row + 8][3],
                                  d0, d1);
            hmma_group16_smem_t16(q1_cur.x, q1_cur.y, static_cast<std::uint8_t>((s_cur >> 16) & 0xffu),
                                  div_folded, smem.x_smem[warp][a_row][4], smem.x_smem[warp][a_row][5],
                                  smem.x_smem[warp][a_row + 8][4], smem.x_smem[warp][a_row + 8][5],
                                  d0, d1);
            hmma_group16_smem_t16(q1_cur.z, q1_cur.w, static_cast<std::uint8_t>((s_cur >> 24) & 0xffu),
                                  div_folded, smem.x_smem[warp][a_row][6], smem.x_smem[warp][a_row][7],
                                  smem.x_smem[warp][a_row + 8][6], smem.x_smem[warp][a_row + 8][7],
                                  d0, d1);

            q0_cur = q0_nxt;
            q1_cur = q1_nxt;
            s_cur  = s_nxt;
            ci += 64;
            si += 32;
        }
    }

    __syncthreads();
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = qp * 8 + (lane & 2);
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int r                 = row_base + (l & 2);
        const int c                 = col_base + (l & 5);
        smem.reduce[warp][r][c]     = d0[l];
        smem.reduce[warp][r + 8][c] = d1[l];
    }
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < num_tokens * 32; idx += kWarps * 32) {
        const int r   = idx >> 5;
        const int c   = idx & 31;
        const int row = tile * 32 + c;
        if (row < n) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += smem.reduce[w][r][c]; }
            out[static_cast<std::int64_t>(r) * n + row] = __float2half_rn(sum * inv_sx[r]);
        }
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (kWarps <= 4 ? 4 : (kWarps <= 6 ? 3 : 2)))
nvfp4_qpn64_hmma_small_t_kernel(const uint4* __restrict__ codes,
                                const std::uint32_t* __restrict__ scales,
                                const half* __restrict__ x_scaled,
                                const float* __restrict__ inv_sx, float inv_weight_divisor, int n,
                                int k, int num_tokens, half* __restrict__ out) {
    __shared__ union {
        uint4 x_smem[kWarps][8][9];  // 8 tokens x 64 halves (8 uint4 + 1 pad = 0 bank conflicts!)
        float reduce[kWarps][8][32]; // final K-reduction buffer
    } smem;

    const int tile   = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * 8;
    const int t_act  = min(8, num_tokens - t_base);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;

    const int a_row    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int x_r0     = lane >> 3; // 0..3
    const int x_r1     = x_r0 + 4;  // 4..7
    const int x_c      = lane & 7;  // 0..7
    const int chunks64 = k >> 6;
    const int c0       = (chunks64 * warp) / kWarps;
    const int cend     = (chunks64 * (warp + 1)) / kWarps;

    const half2 div_folded = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));
    float d[8]             = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::int64_t tile_c_base = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t tile_s_base = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;
    const half* xr0_base =
        (x_r0 < t_act) ? (x_scaled + static_cast<std::int64_t>(t_base + x_r0) * k) : nullptr;
    const half* xr1_base =
        (x_r1 < t_act) ? (x_scaled + static_cast<std::int64_t>(t_base + x_r1) * k) : nullptr;

    if (c0 < cend) {
        uint4 q0_cur, q1_cur;
        std::uint32_t s_cur;
        std::int64_t ci = tile_c_base + static_cast<std::int64_t>(c0) * 64;
        std::int64_t si = tile_s_base + static_cast<std::int64_t>(c0) * 32;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q0_cur.x), "=r"(q0_cur.y), "=r"(q0_cur.z), "=r"(q0_cur.w)
                     : "l"(codes + ci));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q1_cur.x), "=r"(q1_cur.y), "=r"(q1_cur.z), "=r"(q1_cur.w)
                     : "l"(codes + ci + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_cur) : "l"(scales + si));

        for (int ch = c0; ch < cend; ++ch) {
            const int kb = ch * 64;
            // 100% coalesced 128-byte cache-line loads of x_scaled[0..7, kb..kb+63]
            smem.x_smem[warp][x_r0][x_c] =
                xr0_base ? __ldg(reinterpret_cast<const uint4*>(xr0_base + kb) + x_c)
                         : make_uint4(0, 0, 0, 0);
            smem.x_smem[warp][x_r1][x_c] =
                xr1_base ? __ldg(reinterpret_cast<const uint4*>(xr1_base + kb) + x_c)
                         : make_uint4(0, 0, 0, 0);

            uint4 q0_nxt, q1_nxt;
            std::uint32_t s_nxt;
            if (ch + 1 < cend) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(q0_nxt.x), "=r"(q0_nxt.y), "=r"(q0_nxt.z), "=r"(q0_nxt.w)
                             : "l"(codes + ci + 64));
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(q1_nxt.x), "=r"(q1_nxt.y), "=r"(q1_nxt.z), "=r"(q1_nxt.w)
                             : "l"(codes + ci + 96));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_nxt) : "l"(scales + si + 32));
            }
            __syncwarp();

            hmma_group16_smem(q0_cur.x, q0_cur.y, static_cast<std::uint8_t>(s_cur & 0xffu),
                              div_folded, smem.x_smem[warp][a_row][0], smem.x_smem[warp][a_row][1],
                              d);
            hmma_group16_smem(q0_cur.z, q0_cur.w, static_cast<std::uint8_t>((s_cur >> 8) & 0xffu),
                              div_folded, smem.x_smem[warp][a_row][2], smem.x_smem[warp][a_row][3],
                              d);
            hmma_group16_smem(q1_cur.x, q1_cur.y, static_cast<std::uint8_t>((s_cur >> 16) & 0xffu),
                              div_folded, smem.x_smem[warp][a_row][4], smem.x_smem[warp][a_row][5],
                              d);
            hmma_group16_smem(q1_cur.z, q1_cur.w, static_cast<std::uint8_t>((s_cur >> 24) & 0xffu),
                              div_folded, smem.x_smem[warp][a_row][6], smem.x_smem[warp][a_row][7],
                              d);

            q0_cur = q0_nxt;
            q1_cur = q1_nxt;
            s_cur  = s_nxt;
            ci += 64;
            si += 32;
        }
    }

    __syncthreads(); // Ensure all warps finish reading x_smem before reusing union for reduce!
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = qp * 8 + (lane & 2);
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int r            = row_base + (l & 2);
        const int c            = col_base + (l & 5);
        smem.reduce[warp][r][c] = d[l];
    }
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < t_act * 32; idx += kWarps * 32) {
        const int r   = idx >> 5;
        const int c   = idx & 31;
        const int row = tile * 32 + c;
        if (row < n) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += smem.reduce[w][r][c]; }
            out[static_cast<std::int64_t>(t_base + r) * n + row] =
                __float2half_rn(sum * inv_sx[t_base + r]);
        }
    }
}

// ---------------------------------------------------------------------------
// BREAKTHROUGH 3B: Fused Dual Gate+Up HMMA + SwiGLU for T=2..16!
//   - Loads coalesced x_smem ONCE and reuses it for BOTH gate and up HMMAs!
//   - Eliminates 100% of gate_buf/up_buf global memory traffic and 52 launches!
// ---------------------------------------------------------------------------
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 3)
nvfp4_dual_swiglu_hmma_small_t_kernel(const uint4* __restrict__ g_codes,
                                      const std::uint32_t* __restrict__ g_scales,
                                      float g_inv_weight_divisor,
                                      const uint4* __restrict__ u_codes,
                                      const std::uint32_t* __restrict__ u_scales,
                                      float u_inv_weight_divisor,
                                      const half* __restrict__ x_scaled,
                                      const float* __restrict__ inv_sx, int inter, int k,
                                      int num_tokens, float* __restrict__ h_f32) {
    __shared__ union {
        uint4 x_smem[kWarps][8][9];
        struct {
            float g[kWarps][8][32];
            float u[kWarps][8][32];
        } red;
    } smem;

    const int tile   = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * 8;
    const int t_act  = min(8, num_tokens - t_base);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;

    const int a_row    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int x_r0     = lane >> 3;
    const int x_r1     = x_r0 + 4;
    const int x_c      = lane & 7;
    const int chunks64 = k >> 6;
    const int c0       = (chunks64 * warp) / kWarps;
    const int cend     = (chunks64 * (warp + 1)) / kWarps;

    const half2 g_div_folded = __float2half2_rn(g_inv_weight_divisor * (256.0f * 16384.0f));
    const half2 u_div_folded = __float2half2_rn(u_inv_weight_divisor * (256.0f * 16384.0f));
    float dg[8]              = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float du[8]              = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::int64_t tc_base = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t ts_base = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;
    const half* xr0_base =
        (x_r0 < t_act) ? (x_scaled + static_cast<std::int64_t>(t_base + x_r0) * k) : nullptr;
    const half* xr1_base =
        (x_r1 < t_act) ? (x_scaled + static_cast<std::int64_t>(t_base + x_r1) * k) : nullptr;

    for (int ch = c0; ch < cend; ++ch) {
        const int kb            = ch * 64;
        const std::int64_t coff = static_cast<std::int64_t>(ch) * 64;
        const std::int64_t soff = static_cast<std::int64_t>(ch) * 32;

        smem.x_smem[warp][x_r0][x_c] =
            xr0_base ? __ldg(reinterpret_cast<const uint4*>(xr0_base + kb) + x_c)
                     : make_uint4(0, 0, 0, 0);
        smem.x_smem[warp][x_r1][x_c] =
            xr1_base ? __ldg(reinterpret_cast<const uint4*>(xr1_base + kb) + x_c)
                     : make_uint4(0, 0, 0, 0);

        uint4 qg0, qg1, qu0, qu1;
        std::uint32_t sg, su;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qg0.x), "=r"(qg0.y), "=r"(qg0.z), "=r"(qg0.w)
                     : "l"(g_codes + tc_base + coff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qg1.x), "=r"(qg1.y), "=r"(qg1.z), "=r"(qg1.w)
                     : "l"(g_codes + tc_base + coff + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(sg) : "l"(g_scales + ts_base + soff));

        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qu0.x), "=r"(qu0.y), "=r"(qu0.z), "=r"(qu0.w)
                     : "l"(u_codes + tc_base + coff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qu1.x), "=r"(qu1.y), "=r"(qu1.z), "=r"(qu1.w)
                     : "l"(u_codes + tc_base + coff + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(su) : "l"(u_scales + ts_base + soff));
        __syncwarp();

        const uint4 a0 = smem.x_smem[warp][a_row][0];
        const uint4 a1 = smem.x_smem[warp][a_row][1];
        hmma_group16_smem(qg0.x, qg0.y, static_cast<std::uint8_t>(sg & 0xffu), g_div_folded, a0, a1, dg);
        hmma_group16_smem(qu0.x, qu0.y, static_cast<std::uint8_t>(su & 0xffu), u_div_folded, a0, a1, du);

        const uint4 a2 = smem.x_smem[warp][a_row][2];
        const uint4 a3 = smem.x_smem[warp][a_row][3];
        hmma_group16_smem(qg0.z, qg0.w, static_cast<std::uint8_t>((sg >> 8) & 0xffu), g_div_folded, a2, a3, dg);
        hmma_group16_smem(qu0.z, qu0.w, static_cast<std::uint8_t>((su >> 8) & 0xffu), u_div_folded, a2, a3, du);

        const uint4 a4 = smem.x_smem[warp][a_row][4];
        const uint4 a5 = smem.x_smem[warp][a_row][5];
        hmma_group16_smem(qg1.x, qg1.y, static_cast<std::uint8_t>((sg >> 16) & 0xffu), g_div_folded, a4, a5, dg);
        hmma_group16_smem(qu1.x, qu1.y, static_cast<std::uint8_t>((su >> 16) & 0xffu), u_div_folded, a4, a5, du);

        const uint4 a6 = smem.x_smem[warp][a_row][6];
        const uint4 a7 = smem.x_smem[warp][a_row][7];
        hmma_group16_smem(qg1.z, qg1.w, static_cast<std::uint8_t>((sg >> 24) & 0xffu), g_div_folded, a6, a7, dg);
        hmma_group16_smem(qu1.z, qu1.w, static_cast<std::uint8_t>((su >> 24) & 0xffu), u_div_folded, a6, a7, du);
    }

    __syncthreads();
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = qp * 8 + (lane & 2);
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int r          = row_base + (l & 2);
        const int c          = col_base + (l & 5);
        smem.red.g[warp][r][c] = dg[l];
        smem.red.u[warp][r][c] = du[l];
    }
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < t_act * 32; idx += kWarps * 32) {
        const int r   = idx >> 5;
        const int c   = idx & 31;
        const int row = tile * 32 + c;
        if (row < inter) {
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                g += smem.red.g[w][r][c];
                u += smem.red.u[w][r][c];
            }
            const float isx = inv_sx[t_base + r];
            g *= isx;
            u *= isx;
            h_f32[static_cast<std::int64_t>(t_base + r) * inter + row] =
                __fdividef(g, 1.0f + __expf(-g)) * u;
        }
    }
}

// Single-Weight-Read T=9..16 Dual Gate+Up HMMA + SwiGLU!
// Reads both Gate & Up NVFP4 weights ONCE for all 9..16 tokens -> 2.0x less HBM2 bandwidth!
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 3)
nvfp4_dual_swiglu_hmma_t16_kernel(const uint4* __restrict__ g_codes,
                                  const std::uint32_t* __restrict__ g_scales,
                                  float g_inv_weight_divisor,
                                  const uint4* __restrict__ u_codes,
                                  const std::uint32_t* __restrict__ u_scales,
                                  float u_inv_weight_divisor,
                                  const half* __restrict__ x_scaled,
                                  const float* __restrict__ inv_sx, int inter, int k,
                                  int num_tokens, float* __restrict__ h_f32) {
    __shared__ union {
        uint4 x_smem[kWarps][16][9];
        struct {
            float g[kWarps][16][32];
            float u[kWarps][16][32];
        } red;
    } smem;

    const int tile   = static_cast<int>(blockIdx.x);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;

    const int a_row    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int x_r0     = lane >> 3;
    const int x_r1     = x_r0 + 4;
    const int x_r2     = x_r0 + 8;
    const int x_r3     = x_r0 + 12;
    const int x_c      = lane & 7;
    const int chunks64 = k >> 6;
    const int c0       = (chunks64 * warp) / kWarps;
    const int cend     = (chunks64 * (warp + 1)) / kWarps;

    const half2 g_div_folded = __float2half2_rn(g_inv_weight_divisor * (256.0f * 16384.0f));
    const half2 u_div_folded = __float2half2_rn(u_inv_weight_divisor * (256.0f * 16384.0f));
    float dg0[8]             = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dg1[8]             = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float du0[8]             = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float du1[8]             = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::int64_t tc_base = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t ts_base = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;
    const half* xr0_base = (x_r0 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r0) * k) : nullptr;
    const half* xr1_base = (x_r1 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r1) * k) : nullptr;
    const half* xr2_base = (x_r2 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r2) * k) : nullptr;
    const half* xr3_base = (x_r3 < num_tokens) ? (x_scaled + static_cast<std::int64_t>(x_r3) * k) : nullptr;

    for (int ch = c0; ch < cend; ++ch) {
        const int kb            = ch * 64;
        const std::int64_t coff = static_cast<std::int64_t>(ch) * 64;
        const std::int64_t soff = static_cast<std::int64_t>(ch) * 32;

        smem.x_smem[warp][x_r0][x_c] =
            xr0_base ? __ldg(reinterpret_cast<const uint4*>(xr0_base + kb) + x_c) : make_uint4(0, 0, 0, 0);
        smem.x_smem[warp][x_r1][x_c] =
            xr1_base ? __ldg(reinterpret_cast<const uint4*>(xr1_base + kb) + x_c) : make_uint4(0, 0, 0, 0);
        smem.x_smem[warp][x_r2][x_c] =
            xr2_base ? __ldg(reinterpret_cast<const uint4*>(xr2_base + kb) + x_c) : make_uint4(0, 0, 0, 0);
        smem.x_smem[warp][x_r3][x_c] =
            xr3_base ? __ldg(reinterpret_cast<const uint4*>(xr3_base + kb) + x_c) : make_uint4(0, 0, 0, 0);

        uint4 qg0, qg1, qu0, qu1;
        std::uint32_t sg, su;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qg0.x), "=r"(qg0.y), "=r"(qg0.z), "=r"(qg0.w)
                     : "l"(g_codes + tc_base + coff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qg1.x), "=r"(qg1.y), "=r"(qg1.z), "=r"(qg1.w)
                     : "l"(g_codes + tc_base + coff + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(sg) : "l"(g_scales + ts_base + soff));

        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qu0.x), "=r"(qu0.y), "=r"(qu0.z), "=r"(qu0.w)
                     : "l"(u_codes + tc_base + coff));
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(qu1.x), "=r"(qu1.y), "=r"(qu1.z), "=r"(qu1.w)
                     : "l"(u_codes + tc_base + coff + 32));
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(su) : "l"(u_scales + ts_base + soff));
        __syncwarp();

        {
            const uint4 a0 = smem.x_smem[warp][a_row][0], a1 = smem.x_smem[warp][a_row][1];
            const uint4 b0 = smem.x_smem[warp][a_row + 8][0], b1 = smem.x_smem[warp][a_row + 8][1];
            hmma_group16_smem_t16(qg0.x, qg0.y, static_cast<std::uint8_t>(sg & 0xffu), g_div_folded, a0, a1, b0, b1, dg0, dg1);
            hmma_group16_smem_t16(qu0.x, qu0.y, static_cast<std::uint8_t>(su & 0xffu), u_div_folded, a0, a1, b0, b1, du0, du1);
        }
        {
            const uint4 a2 = smem.x_smem[warp][a_row][2], a3 = smem.x_smem[warp][a_row][3];
            const uint4 b2 = smem.x_smem[warp][a_row + 8][2], b3 = smem.x_smem[warp][a_row + 8][3];
            hmma_group16_smem_t16(qg0.z, qg0.w, static_cast<std::uint8_t>((sg >> 8) & 0xffu), g_div_folded, a2, a3, b2, b3, dg0, dg1);
            hmma_group16_smem_t16(qu0.z, qu0.w, static_cast<std::uint8_t>((su >> 8) & 0xffu), u_div_folded, a2, a3, b2, b3, du0, du1);
        }
        {
            const uint4 a4 = smem.x_smem[warp][a_row][4], a5 = smem.x_smem[warp][a_row][5];
            const uint4 b4 = smem.x_smem[warp][a_row + 8][4], b5 = smem.x_smem[warp][a_row + 8][5];
            hmma_group16_smem_t16(qg1.x, qg1.y, static_cast<std::uint8_t>((sg >> 16) & 0xffu), g_div_folded, a4, a5, b4, b5, dg0, dg1);
            hmma_group16_smem_t16(qu1.x, qu1.y, static_cast<std::uint8_t>((su >> 16) & 0xffu), u_div_folded, a4, a5, b4, b5, du0, du1);
        }
        {
            const uint4 a6 = smem.x_smem[warp][a_row][6], a7 = smem.x_smem[warp][a_row][7];
            const uint4 b6 = smem.x_smem[warp][a_row + 8][6], b7 = smem.x_smem[warp][a_row + 8][7];
            hmma_group16_smem_t16(qg1.z, qg1.w, static_cast<std::uint8_t>((sg >> 24) & 0xffu), g_div_folded, a6, a7, b6, b7, dg0, dg1);
            hmma_group16_smem_t16(qu1.z, qu1.w, static_cast<std::uint8_t>((su >> 24) & 0xffu), u_div_folded, a6, a7, b6, b7, du0, du1);
        }
    }

    __syncthreads();
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = qp * 8 + (lane & 2);
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int r                = row_base + (l & 2);
        const int c                = col_base + (l & 5);
        smem.red.g[warp][r][c]     = dg0[l];
        smem.red.g[warp][r + 8][c] = dg1[l];
        smem.red.u[warp][r][c]     = du0[l];
        smem.red.u[warp][r + 8][c] = du1[l];
    }
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < num_tokens * 32; idx += kWarps * 32) {
        const int r   = idx >> 5;
        const int c   = idx & 31;
        const int row = tile * 32 + c;
        if (row < inter) {
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                g += smem.red.g[w][r][c];
                u += smem.red.u[w][r][c];
            }
            const float isx = inv_sx[r];
            g *= isx;
            u *= isx;
            h_f32[static_cast<std::int64_t>(r) * inter + row] =
                __fdividef(g, 1.0f + __expf(-g)) * u;
        }
    }
}
#endif
// Interleaved gate/up FP16 -> SwiGLU epilogue (device kernel only; its CUTLASS host
// caller is not ported).
__global__ void interleaved_swiglu_f16_vec8_kernel(const uint4* __restrict__ gu_interleaved,
                                                   uint4* __restrict__ h_out,
                                                   std::int64_t total_vec8) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total_vec8) { return; }
    const uint4 a   = gu_interleaved[idx * 2 + 0];
    const uint4 b   = gu_interleaved[idx * 2 + 1];
    const auto* pa  = reinterpret_cast<const half2*>(&a);
    const auto* pb  = reinterpret_cast<const half2*>(&b);
    uint4 out;
    auto* oh = reinterpret_cast<half*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __half22float2(pa[i]);
        oh[i]          = __float2half_rn(__fdividef(p.x, 1.0f + __expf(-p.x)) * p.y);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __half22float2(pb[i]);
        oh[4 + i]      = __float2half_rn(__fdividef(p.x, 1.0f + __expf(-p.x)) * p.y);
    }
    h_out[idx] = out;
}
// Separate gate/up FP16 -> SwiGLU + optional power-of-two prescale (device kernel only;
// its CUTLASS host caller is not ported).
__global__ void swiglu_f16_prescale_batch_kernel(const half* __restrict__ gate,
                                                 const half* __restrict__ up, int inter,
                                                 bool enable_prescale, half* __restrict__ h_out,
                                                 float* __restrict__ inv_sh) {
    __shared__ float smem[16];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const half* g = gate + static_cast<std::int64_t>(tok) * inter;
    const half* u = up + static_cast<std::int64_t>(tok) * inter;
    half* dst     = h_out + static_cast<std::int64_t>(tok) * inter;

    if (!enable_prescale) {
        if (tid == 0) { inv_sh[tok] = 1.0f; }
        for (int i = tid; i < inter; i += 512) {
            const float gv = __half2float(g[i]);
            const float uv = __half2float(u[i]);
            dst[i]         = __float2half_rn((gv / (1.0f + __expf(-gv))) * uv);
        }
        return;
    }

    float local_vals[40];
    float amax = 0.0f;
    int cnt    = 0;
    for (int i = tid; i < inter; i += 512) {
        const float gv    = __half2float(g[i]);
        const float uv    = __half2float(u[i]);
        const float v     = (gv / (1.0f + __expf(-gv))) * uv;
        local_vals[cnt++] = v;
        amax              = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) { smem[warp] = amax; }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 16) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) { smem[0] = m; }
    }
    __syncthreads();
    const float max_v = smem[0];
    float sx          = 1.0f;
    float isx         = 1.0f;
    if (max_v > 1.0e-12f && isfinite(max_v)) {
        int exp = ilogbf(max_v);
        int p   = 13 - exp;
        if (p < -10) { p = -10; }
        if (p > 14) { p = 14; }
        sx  = ldexpf(1.0f, p);
        isx = ldexpf(1.0f, -p);
    }
    if (tid == 0) { inv_sh[tok] = isx; }
    int idx = 0;
    for (int i = tid; i < inter; i += 512) {
        dst[i] = __float2half_rn(local_vals[idx++] * sx);
    }
}
// ---------------------------------------------------------------------------
// 5. BREAKTHROUGH T=1 QPN-K64 Fused LM Head + Softcap + Zero-Logit Argmax!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32, 12)
nvfp4_lm_head_t1_qpn64_softcap_kernel(const uint4* __restrict__ codes,
                                      const std::uint32_t* __restrict__ scales,
                                      const half* __restrict__ x_scaled,
                                      const float* __restrict__ inv_sx_ptr,
                                      float inv_weight_divisor, int valid_vocab, int k,
                                      float output_multiplier, float softcap,
                                      float* __restrict__ logits_f32,
                                      float* __restrict__ tile_max_val,
                                      std::int32_t* __restrict__ tile_max_idx) {
    const int lane     = static_cast<int>(threadIdx.x);
    const int tile     = static_cast<int>(blockIdx.x);
    const int chunks64 = k >> 6;
    const auto* x_h2   = reinterpret_cast<const half2*>(x_scaled);

    std::int64_t ci = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    std::int64_t si = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;

    float acc = 0.0f;
    uint4 q0_cur, q1_cur;
    std::uint32_t s_cur;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(q0_cur.x), "=r"(q0_cur.y), "=r"(q0_cur.z), "=r"(q0_cur.w)
                 : "l"(codes + ci));
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(q1_cur.x), "=r"(q1_cur.y), "=r"(q1_cur.z), "=r"(q1_cur.w)
                 : "l"(codes + ci + 32));
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_cur) : "l"(scales + si));

    for (int ch = 0; ch < chunks64; ++ch) {
        uint4 q0_nxt, q1_nxt;
        std::uint32_t s_nxt;
        if (ch + 1 < chunks64) {
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(q0_nxt.x), "=r"(q0_nxt.y), "=r"(q0_nxt.z), "=r"(q0_nxt.w)
                         : "l"(codes + ci + 64));
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(q1_nxt.x), "=r"(q1_nxt.y), "=r"(q1_nxt.z), "=r"(q1_nxt.w)
                         : "l"(codes + ci + 96));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(s_nxt) : "l"(scales + si + 32));
        }
        const int kb = ch * 32;
        acc = fos_group16(q0_cur.x, q0_cur.y, static_cast<std::uint8_t>(s_cur & 0xffu), x_h2,
                          kb + 0, acc);
        acc = fos_group16(q0_cur.z, q0_cur.w, static_cast<std::uint8_t>((s_cur >> 8) & 0xffu), x_h2,
                          kb + 8, acc);
        acc = fos_group16(q1_cur.x, q1_cur.y, static_cast<std::uint8_t>((s_cur >> 16) & 0xffu),
                          x_h2, kb + 16, acc);
        acc = fos_group16(q1_cur.z, q1_cur.w, static_cast<std::uint8_t>((s_cur >> 24) & 0xffu),
                          x_h2, kb + 24, acc);

        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
        s_cur  = s_nxt;
        ci += 64;
        si += 32;
    }

    const int row  = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const float sc = (256.0f * 16384.0f) * inv_weight_divisor * inv_sx_ptr[0] * output_multiplier;
    float logit    = -1.0e30f;
    if (row < valid_vocab) {
        const float raw = acc * sc;
        logit           = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
        if (logits_f32 != nullptr) { logits_f32[row] = logit; }
    }

    if (tile_max_val != nullptr) {
        float best_v        = logit;
        std::int32_t best_i = row;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xffffffffu, best_v, off);
            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            tile_max_val[tile] = best_v;
            tile_max_idx[tile] = best_i;
        }
    }
}

__global__ void final_argmax_kernel(const float* __restrict__ vals,
                                    const std::int32_t* __restrict__ idxs, int count,
                                    std::int32_t* __restrict__ out_idx) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_idx[8];
    const int tid   = static_cast<int>(threadIdx.x);
    float bv        = -1.0e30f;
    std::int32_t bi = 0;
    for (int i = tid; i < count; i += 256) {
        const float v          = vals[i];
        const std::int32_t idx = idxs[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
        const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? s_val[lane] : -1.0e30f;
        bi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) { out_idx[0] = bi; }
    }
}

__global__ void softcap_and_argmax_f16_rows_kernel(const half* __restrict__ raw_logits,
                                                   int padded_vocab, int valid_vocab,
                                                   float output_multiplier, float softcap,
                                                   float* __restrict__ logits_f32,
                                                   std::int32_t* __restrict__ argmax_out) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_idx[8];
    const int tok   = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const half* src = raw_logits + static_cast<std::int64_t>(tok) * padded_vocab;
    float* dst      = logits_f32 ? (logits_f32 + static_cast<std::int64_t>(tok) * valid_vocab) : nullptr;

    float bv        = -1.0e30f;
    std::int32_t bi = 0;
    for (int i = tid; i < valid_vocab; i += 256) {
        const float raw = __half2float(src[i]) * output_multiplier;
        const float v   = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
        if (dst != nullptr) { dst[i] = v; }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    if (argmax_out != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            s_val[warp] = bv;
            s_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? s_val[lane] : -1.0e30f;
            bi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
                const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) { argmax_out[tok] = bi; }
        }
    }
}

// ---------------------------------------------------------------------------
// 5B. FAST 2-STAGE EXACT GPU TOP-32 SOFTCAPPED LOGITS EXTRACTOR (0.05 ms!)
//     Enables 100% CUDA-graphed exact lossless stochastic speculative sampling!
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool topk_better(float va, std::int32_t ia, float vb,
                                            std::int32_t ib) noexcept {
    return (va > vb) || (va == vb && ia < ib);
}

template <bool kInputIsF32>
__global__ void topk32_stage1_slices_kernel(const void* __restrict__ raw_ptr, int row_stride,
                                            int valid_vocab, float output_multiplier, float softcap,
                                            const float* __restrict__ penalty_f32,
                                            const std::int32_t* __restrict__ slot_ids,
                                            int num_slices, std::int32_t* __restrict__ part_ids,
                                            float* __restrict__ part_vals) {
    constexpr int kPerThread = 4;
    constexpr int kBlockCands = 256 * kPerThread; // 1024
    __shared__ float s_val[kBlockCands];
    __shared__ std::int32_t s_id[kBlockCands];
    __shared__ float w_val[8];
    __shared__ std::int32_t w_id[8];
    __shared__ int w_pos[8];

    const int slice = static_cast<int>(blockIdx.x);
    const int tok   = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const int slice_sz = (valid_vocab + num_slices - 1) / num_slices;
    const int v0       = slice * slice_sz;
    const int v1       = min(valid_vocab, v0 + slice_sz);

    float lv[kPerThread];
    std::int32_t li[kPerThread];
#pragma unroll
    for (int r = 0; r < kPerThread; ++r) {
        lv[r] = -1.0e30f;
        li[r] = 0x7fffffff;
    }

    const float* my_pen =
        (penalty_f32 != nullptr && slot_ids != nullptr)
            ? (penalty_f32 + static_cast<std::int64_t>(slot_ids[tok]) * valid_vocab)
            : penalty_f32;

    for (int i = v0 + tid; i < v1; i += 256) {
        float v;
        if constexpr (kInputIsF32) {
            v = static_cast<const float*>(raw_ptr)[static_cast<std::int64_t>(tok) * row_stride + i];
        } else {
            const float raw =
                __half2float(static_cast<const half*>(raw_ptr)[static_cast<std::int64_t>(tok) *
                                                                   row_stride +
                                                               i]) *
                output_multiplier;
            v = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
        }
        if (my_pen != nullptr) { v -= my_pen[i]; }
        // Insert into sorted descending top-4 in registers
        if (topk_better(v, i, lv[kPerThread - 1], li[kPerThread - 1])) {
            lv[kPerThread - 1] = v;
            li[kPerThread - 1] = i;
#pragma unroll
            for (int r = kPerThread - 2; r >= 0; --r) {
                if (topk_better(lv[r + 1], li[r + 1], lv[r], li[r])) {
                    float tv           = lv[r];
                    std::int32_t ti    = li[r];
                    lv[r]              = lv[r + 1];
                    li[r]              = li[r + 1];
                    lv[r + 1]          = tv;
                    li[r + 1]          = ti;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kPerThread; ++r) {
        s_val[r * 256 + tid] = lv[r];
        s_id[r * 256 + tid]  = li[r];
    }
    __syncthreads();

    const std::int64_t out_base =
        (static_cast<std::int64_t>(tok) * num_slices + slice) * 32;
    for (int k = 0; k < 32; ++k) {
        float bv        = -1.0e30f;
        std::int32_t bi = 0x7fffffff;
        int bp          = -1;
        for (int e = tid; e < kBlockCands; e += 256) {
            const float v       = s_val[e];
            const std::int32_t id = s_id[e];
            if (topk_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
                bp = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int op          = __shfl_xor_sync(0xffffffffu, bp, off);
            if (topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            w_val[warp] = bv;
            w_id[warp]  = bi;
            w_pos[warp] = bp;
        }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? w_val[lane] : -1.0e30f;
            bi = (lane < 8) ? w_id[lane] : 0x7fffffff;
            bp = (lane < 8) ? w_pos[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
                const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int op          = __shfl_xor_sync(0xffffffffu, bp, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bp = op;
                }
            }
            if (lane == 0) {
                part_ids[out_base + k]  = bi;
                part_vals[out_base + k] = bv;
                if (bp >= 0) { s_val[bp] = -1.0e30f; }
            }
        }
        __syncthreads();
    }
}

__global__ void topk32_stage2_merge_kernel(const std::int32_t* __restrict__ part_ids,
                                           const float* __restrict__ part_vals, int num_slices,
                                           std::int32_t* __restrict__ out_ids,
                                           float* __restrict__ out_vals) {
    __shared__ float s_val[512];
    __shared__ std::int32_t s_id[512];
    __shared__ float w_val[8];
    __shared__ std::int32_t w_id[8];
    __shared__ int w_pos[8];

    const int tok   = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int total = num_slices * 32; // <= 512

    const std::int64_t in_base = static_cast<std::int64_t>(tok) * total;
    for (int e = tid; e < total; e += 256) {
        s_val[e] = part_vals[in_base + e];
        s_id[e]  = part_ids[in_base + e];
    }
    __syncthreads();

    const std::int64_t out_base = static_cast<std::int64_t>(tok) * 32;
    for (int k = 0; k < 32; ++k) {
        float bv        = -1.0e30f;
        std::int32_t bi = 0x7fffffff;
        int bp          = -1;
        for (int e = tid; e < total; e += 256) {
            const float v         = s_val[e];
            const std::int32_t id = s_id[e];
            if (topk_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
                bp = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int op          = __shfl_xor_sync(0xffffffffu, bp, off);
            if (topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            w_val[warp] = bv;
            w_id[warp]  = bi;
            w_pos[warp] = bp;
        }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? w_val[lane] : -1.0e30f;
            bi = (lane < 8) ? w_id[lane] : 0x7fffffff;
            bp = (lane < 8) ? w_pos[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov        = __shfl_xor_sync(0xffffffffu, bv, off);
                const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int op          = __shfl_xor_sync(0xffffffffu, bp, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bp = op;
                }
            }
            if (lane == 0) {
                out_ids[out_base + k]  = bi;
                out_vals[out_base + k] = bv;
                if (bp >= 0) { s_val[bp] = -1.0e30f; }
            }
        }
        __syncthreads();
    }
}
} // namespace

void nvfp4_linear(const half* x_scaled, const float* inv_sx, const VoltaNvfp4Matrix& weight,
                  half* out_f16, int num_tokens, void* workspace, std::size_t workspace_bytes,
                  cudaStream_t stream) {
    if (!weight.prepacked) { throw std::logic_error("nvfp4_linear: weight must be QPN-prepacked"); }
    const int tiles  = weight.n / 32;
    const auto* c_u4 = reinterpret_cast<const uint4*>(weight.codes);
    const auto* s_u32 = reinterpret_cast<const std::uint32_t*>(weight.scales);

    if (num_tokens == 1) {
        if ((weight.k >= 16384 && weight.n <= 8192) || weight.n <= 6656) {
            nvfp4_gemv_t1_qpn64_cta_kernel<8><<<tiles, 256, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                out_f16);
        } else if (weight.n <= 24000) {
            nvfp4_gemv_t1_qpn64_cta_kernel<4><<<tiles, 128, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                out_f16);
        } else {
            nvfp4_gemv_t1_qpn64_cta_kernel<1><<<tiles, 32, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                out_f16);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (num_tokens <= 8) {
        if (weight.k >= 16384 && weight.n <= 8192) {
            nvfp4_qpn64_hmma_small_t_kernel<6><<<dim3(tiles, 1), 192, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                num_tokens, out_f16);
        } else {
            nvfp4_qpn64_hmma_small_t_kernel<4><<<dim3(tiles, 1), 128, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                num_tokens, out_f16);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (num_tokens <= 16) {
        if (weight.k >= 16384 && weight.n <= 8192) {
            nvfp4_qpn64_hmma_t16_kernel<6><<<tiles, 192, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                num_tokens, out_f16);
        } else {
            nvfp4_qpn64_hmma_t16_kernel<4><<<tiles, 128, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, weight.inv_weight_divisor, weight.n, weight.k,
                num_tokens, out_f16);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    throw std::runtime_error("nvfp4_linear: num_tokens > 16 is not ported (small-T only)");
}

void nvfp4_fused_swiglu_prescale(const half* x_scaled, const float* inv_sx,
                                 const VoltaNvfp4Matrix& gate_up_weight, half* h_scaled, float* inv_sh,
                                 int num_tokens, void* workspace, std::size_t workspace_bytes,
                                 cudaStream_t stream) {
    const int inter      = gate_up_weight.n / 2;
    const int half_tiles = inter / 32;
    const auto* c_u4     = reinterpret_cast<const uint4*>(gate_up_weight.codes);
    const auto* s_u32    = reinterpret_cast<const std::uint32_t*>(gate_up_weight.scales);

    if (num_tokens == 1) {
        auto* h_f32 = static_cast<float*>(workspace);
        nvfp4_dual_swiglu_t1_qpn64_cta_kernel<2><<<half_tiles, 64, 0, stream>>>(
            c_u4, s_u32, x_scaled, inv_sx, gate_up_weight.inv_weight_divisor, inter,
            gate_up_weight.k, h_f32);
        f32_to_prescaled_f16_19968_kernel<<<1, 256, 0, stream>>>(h_f32, inter, h_scaled, inv_sh);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (num_tokens <= 16) {
        auto* h_f32 = static_cast<float*>(workspace);
        const std::size_t half_c_off =
            static_cast<std::size_t>(half_tiles) * (gate_up_weight.k / 64) * 64;
        const std::size_t half_s_off =
            static_cast<std::size_t>(half_tiles) * (gate_up_weight.k / 64) * 32;
        if (num_tokens <= 8) {
            nvfp4_dual_swiglu_hmma_small_t_kernel<4><<<dim3(half_tiles, 1), 128, 0, stream>>>(
                c_u4, s_u32, gate_up_weight.inv_weight_divisor, c_u4 + half_c_off, s_u32 + half_s_off,
                gate_up_weight.inv_weight_divisor, x_scaled, inv_sx, inter, gate_up_weight.k,
                num_tokens, h_f32);
        } else {
            nvfp4_dual_swiglu_hmma_t16_kernel<4><<<half_tiles, 128, 0, stream>>>(
                c_u4, s_u32, gate_up_weight.inv_weight_divisor, c_u4 + half_c_off, s_u32 + half_s_off,
                gate_up_weight.inv_weight_divisor, x_scaled, inv_sx, inter, gate_up_weight.k,
                num_tokens, h_f32);
        }
        f32_to_prescaled_f16_19968_kernel<<<num_tokens, 256, 0, stream>>>(h_f32, inter, h_scaled,
                                                                          inv_sh);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    throw std::runtime_error("nvfp4_fused_swiglu_prescale: num_tokens > 16 is not ported (small-T only)");
}

void nvfp4_fused_swiglu_prescale_split(const half* x_scaled, const float* inv_sx,
                                       const VoltaNvfp4Matrix& gate_weight, const VoltaNvfp4Matrix& up_weight,
                                       half* h_scaled, float* inv_sh, int num_tokens,
                                       void* workspace, std::size_t workspace_bytes,
                                       cudaStream_t stream) {
    if (!gate_weight.prepacked || !up_weight.prepacked || gate_weight.n != up_weight.n ||
        gate_weight.k != up_weight.k || num_tokens < 1 || num_tokens > 16) {
        throw std::invalid_argument("nvfp4_fused_swiglu_prescale_split: invalid args");
    }
    (void)workspace_bytes;
    const int inter = gate_weight.n;
    const int tiles = inter / 32;
    auto* h_f32     = static_cast<float*>(workspace);
    if (num_tokens <= 8) {
        nvfp4_dual_swiglu_hmma_small_t_kernel<4><<<dim3(tiles, 1), 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate_weight.codes),
            reinterpret_cast<const std::uint32_t*>(gate_weight.scales), gate_weight.inv_weight_divisor,
            reinterpret_cast<const uint4*>(up_weight.codes),
            reinterpret_cast<const std::uint32_t*>(up_weight.scales), up_weight.inv_weight_divisor,
            x_scaled, inv_sx, inter, gate_weight.k, num_tokens, h_f32);
    } else {
        nvfp4_dual_swiglu_hmma_t16_kernel<4><<<tiles, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate_weight.codes),
            reinterpret_cast<const std::uint32_t*>(gate_weight.scales), gate_weight.inv_weight_divisor,
            reinterpret_cast<const uint4*>(up_weight.codes),
            reinterpret_cast<const std::uint32_t*>(up_weight.scales), up_weight.inv_weight_divisor,
            x_scaled, inv_sx, inter, gate_weight.k, num_tokens, h_f32);
    }
    f32_to_prescaled_f16_19968_kernel<<<num_tokens, 256, 0, stream>>>(h_f32, inter, h_scaled,
                                                                      inv_sh);
    CUDA_CHECK(cudaGetLastError());
}
void nvfp4_lm_head_softcap(const half* x_scaled, const float* inv_sx, const VoltaNvfp4Matrix& head,
                           int valid_vocab, float output_multiplier, float softcap, int num_tokens,
                           float* logits_f32, std::int32_t* argmax_out, void* workspace,
                           std::size_t workspace_bytes, cudaStream_t stream) {
    const auto* c_u4  = reinterpret_cast<const uint4*>(head.codes);
    const auto* s_u32 = reinterpret_cast<const std::uint32_t*>(head.scales);

    if (num_tokens == 1) {
        const int valid_tiles = (valid_vocab + 31) / 32;
        auto* tile_val        = argmax_out ? static_cast<float*>(workspace) : nullptr;
        auto* tile_idx =
            argmax_out ? reinterpret_cast<std::int32_t*>(tile_val + valid_tiles) : nullptr;
        nvfp4_lm_head_t1_qpn64_softcap_kernel<<<valid_tiles, 32, 0, stream>>>(
            c_u4, s_u32, x_scaled, inv_sx, head.inv_weight_divisor, valid_vocab, head.k,
            output_multiplier, softcap, logits_f32, tile_val, tile_idx);
        if (argmax_out != nullptr) {
            final_argmax_kernel<<<1, 256, 0, stream>>>(tile_val, tile_idx, valid_tiles, argmax_out);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (num_tokens <= 16) {
        const std::size_t raw_bytes =
            static_cast<std::size_t>(num_tokens) * head.n * sizeof(half);
        if (raw_bytes > workspace_bytes) {
            throw std::runtime_error("nvfp4_lm_head_softcap: workspace too small for small-T head");
        }
        auto* raw_f16   = static_cast<half*>(workspace);
        const int tiles = head.n / 32;
        if (num_tokens <= 8) {
            nvfp4_qpn64_hmma_small_t_kernel<4><<<dim3(tiles, 1), 128, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, head.inv_weight_divisor, head.n, head.k, num_tokens,
                raw_f16);
        } else {
            nvfp4_qpn64_hmma_t16_kernel<4><<<tiles, 128, 0, stream>>>(
                c_u4, s_u32, x_scaled, inv_sx, head.inv_weight_divisor, head.n, head.k, num_tokens,
                raw_f16);
        }
        softcap_and_argmax_f16_rows_kernel<<<num_tokens, 256, 0, stream>>>(
            raw_f16, head.n, valid_vocab, output_multiplier, softcap, logits_f32, argmax_out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    for (int t0 = 0; t0 < num_tokens; t0 += 16) {
        const int act = std::min(16, num_tokens - t0);
        nvfp4_lm_head_softcap(x_scaled + static_cast<std::int64_t>(t0) * head.k, inv_sx + t0, head,
                              valid_vocab, output_multiplier, softcap, act,
                              logits_f32 ? (logits_f32 + static_cast<std::int64_t>(t0) * valid_vocab)
                                         : nullptr,
                              argmax_out ? (argmax_out + t0) : nullptr, workspace, workspace_bytes,
                              stream);
    }
}
void nvfp4_lm_head_softcap_topk32(const half* x_scaled, const float* inv_sx,
                                  const VoltaNvfp4Matrix& head, int valid_vocab, float output_multiplier,
                                  float softcap, const float* penalty_f32, int num_tokens,
                                  std::int32_t* top32_ids, float* top32_vals, void* workspace,
                                  std::size_t workspace_bytes, cudaStream_t stream,
                                  const std::int32_t* slot_ids) {
    if (num_tokens < 1 || num_tokens > 16) {
        throw std::invalid_argument("nvfp4_lm_head_softcap_topk32: expected num_tokens in 1..16");
    }
    const auto* c_u4   = reinterpret_cast<const uint4*>(head.codes);
    const auto* s_u32  = reinterpret_cast<const std::uint32_t*>(head.scales);
    const int kSlices  = (num_tokens == 1) ? 16 : 10;

    if (num_tokens == 1) {
        const std::size_t f32_bytes =
            (static_cast<std::size_t>(valid_vocab) * sizeof(float) + 255) & ~std::size_t(255);
        const std::size_t part_bytes = static_cast<std::size_t>(kSlices) * 32 * sizeof(float);
        if (f32_bytes + 2 * part_bytes + 256 > workspace_bytes) {
            throw std::runtime_error("nvfp4_lm_head_softcap_topk32: workspace too small (T=1)");
        }
        auto* logits_f32 = static_cast<float*>(workspace);
        auto* part_vals  = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + f32_bytes);
        auto* part_ids   = reinterpret_cast<std::int32_t*>(part_vals + kSlices * 32);

        const int valid_tiles = (valid_vocab + 31) / 32;
        nvfp4_lm_head_t1_qpn64_softcap_kernel<<<valid_tiles, 32, 0, stream>>>(
            c_u4, s_u32, x_scaled, inv_sx, head.inv_weight_divisor, valid_vocab, head.k,
            output_multiplier, softcap, logits_f32, nullptr, nullptr);
        topk32_stage1_slices_kernel<true><<<dim3(kSlices, 1), 256, 0, stream>>>(
            logits_f32, valid_vocab, valid_vocab, 1.0f, 0.0f, penalty_f32, slot_ids, kSlices,
            part_ids, part_vals);
        topk32_stage2_merge_kernel<<<1, 256, 0, stream>>>(part_ids, part_vals, kSlices, top32_ids,
                                                          top32_vals);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const std::size_t raw_bytes =
        (static_cast<std::size_t>(num_tokens) * head.n * sizeof(half) + 255) & ~std::size_t(255);
    const std::size_t part_elems =
        static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(kSlices) * 32;
    if (raw_bytes + part_elems * (sizeof(float) + sizeof(std::int32_t)) + 256 > workspace_bytes) {
        throw std::runtime_error("nvfp4_lm_head_softcap_topk32: workspace too small");
    }
    auto* raw_f16   = static_cast<half*>(workspace);
    auto* part_vals = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + raw_bytes);
    auto* part_ids  = reinterpret_cast<std::int32_t*>(part_vals + part_elems);

    const int tiles = head.n / 32;
    if (num_tokens <= 8) {
        nvfp4_qpn64_hmma_small_t_kernel<4><<<dim3(tiles, 1), 128, 0, stream>>>(
            c_u4, s_u32, x_scaled, inv_sx, head.inv_weight_divisor, head.n, head.k, num_tokens, raw_f16);
    } else {
        nvfp4_qpn64_hmma_t16_kernel<4><<<tiles, 128, 0, stream>>>(
            c_u4, s_u32, x_scaled, inv_sx, head.inv_weight_divisor, head.n, head.k, num_tokens, raw_f16);
    }
    topk32_stage1_slices_kernel<false><<<dim3(kSlices, num_tokens), 256, 0, stream>>>(
        raw_f16, head.n, valid_vocab, output_multiplier, softcap, penalty_f32, slot_ids, kSlices,
        part_ids, part_vals);
    topk32_stage2_merge_kernel<<<num_tokens, 256, 0, stream>>>(part_ids, part_vals, kSlices,
                                                               top32_ids, top32_vals);
    CUDA_CHECK(cudaGetLastError());
}
std::size_t muse_glimmer_workspace_bytes(int max_prefill_chunk, int max_context) {
    // Double-buffered FP16 weight staging for async dual-stream prefill:
    //   buf0: 531.6 MiB (interleaved gate_up [39936 x 6656] FP16)
    //   buf1: 265.8 MiB (mlp_down [6656 x 19968] FP16 / attn_in / attn_out)
    const std::size_t buf0 = static_cast<std::size_t>(39936) * 6656 * sizeof(half);
    const std::size_t buf1 = static_cast<std::size_t>(6656) * 19968 * sizeof(half);
    const std::size_t attn_bytes = 128ULL * 16ULL * 32ULL * 132ULL * sizeof(float);
    (void)max_prefill_chunk;
    (void)max_context;
    return std::max<std::size_t>({buf0 + buf1 + 4096, attn_bytes, 64ULL * 1024ULL * 1024ULL});
}

} // namespace ninfer::models::muse_glimmer::volta
