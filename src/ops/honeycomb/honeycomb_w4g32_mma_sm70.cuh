// SPDX-License-Identifier: Apache-2.0
// honeycomb_w4g32_mma_sm70.cuh — адаптация zero-spill Volta (sm_70) W4-g32 HMMA.884
// GEMM/GEMV из Honeycomb/NEUROMANCE (`packages/q4sfuse/q4sfuse/csrc/q4s_w4_g32_gemm.cuh:1-299`,
// `packages/q4sfuse/q4sfuse/csrc/q4s_dfly2_w4.cu:1-161`) под бэкенд ninfer.
//
// Проверено по исходникам (sm_70, CUDA 12.4+):
//   - Один запуск покрывает M = 1..256 через 2D-сетку (N/(32*CB*NCOL), ceil(M/R8)).
//   - Формат веса: prepack FP16 [N,K] -> [N_pad/32][K/32][576] B:
//       512 B кодов (32 lane x 16 B `uint4`, lane l владеет B-столбцом
//       lc = 8*((l>>2)&3) + (l&3) + 4*(l>>4), 32 k-элемента = 4 x uint32)
//       + 64 B масштабов (32 lane x 2 B FP16 на группу 32 k).
//       В коде хранится u = q + 8 in [0..15]; в word jj младшие 16 бит несут
//       чётные k, старшие 16 бит — нечётные k (источник: q4s_w4_g32_gemm.cuh:5-11,114-160).
//   - Magic-FP16 bias trick: ((w>>4P)&0x000F000F)|0x64006400 -> FP16(1024+u),
//       __hsub2 с 0x64086408 (1032.0) даёт точный q in [-8..+7], затем __hmul2 на scale
//       (q4s_w4_g32_gemm.cuh:57-70). Добавлен guard вырожденного/неfinite масштаба
//       по образцу ninfer `src/ops/volta_fused_dequant_g64.cuh:79-82`.
//   - `ld.global.nc.L1::no_allocate` стриминговые загрузки весов (не забивают L1/L2,
//       оставляя L2 для KV/активаций), двойная буферизация A в SMEM, named barriers
//       `bar.sync`, параллельный reduction по K-слайсам через SMEM.
//   - `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` с `+f` скалярными операндами:
//       аккумуляторы остаются в регистрах, не в local memory
//       (ср. ninfer `src/ops/common/volta_mma.cuh:97-114`,
//       `src/ops/volta_fused_dequant_g64.cuh:275-295`).
//
// Отличия от оригинала (адаптация под ninfer):
//   - Убран `#include <torch/extension.h>` / `Tp4DpArgs`; публичный API — чистый C/CUDA,
//     вызывается из любого `.cu` ninfer без Torch-зависимостей.
//   - EPI=3 (Sentinel DirectPush в TP4 NVLink mailbox) не перенесён: в ninfer обмен
//     идёт через cudaMemcpyAsync на rank.stream / CUDA Graphs,
//     см. `notes/backend-port-context.md:21-25`. Точка вставки для P2P — в эпилоге
//     `honeycomb_w4g32_dispatch` (см. `.cu`).
//   - Добавлен `scale_guard_u16` (защита от zero/NaN scale) и arch-guard на PTX-загрузки.
//   - Без `sm_80+` инструкций: нет ldmatrix / cp.async / m16n8k8.
//
// ФАЗА 2: интегрировано в ninfer src/ops/honeycomb/, CUDA 12.4 sm_70 0 spill
// (56–150 regs, dynamic SMEM 4–48 KiB), GPU parity 9/9 (SQNR 46.9–53.4 dB).
// Env NINFER_HONEYCOMB_W4G32=1 (OFF по умолчанию),
// диспетчер: src/ops/volta_fused_dequant_g64.cu:117-140.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace ninfer::ops::honeycomb_w4g32 {

constexpr int CHUNK = 576;  // 512 B codes + 64 B scales per (32-row tile, 32-K chunk)

__device__ __forceinline__ void mma884(float* d, unsigned a0, unsigned a1, unsigned b0,
                                       unsigned b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750)
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
          "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint4 ldg16na(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ unsigned ldg2na(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<unsigned>(v);
#else
    return static_cast<unsigned>(__ldg(reinterpret_cast<const unsigned short*>(p)));
#endif
}

__device__ __forceinline__ uint4 lda16(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void bar_sync_n(int id, int n) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// zero/NaN/Inf FP16 scale -> exact 0 multiplier (ninfer volta_fused_dequant_g64.cuh:79-82).
// `bits` is the low 16 bits of an ldg2na word.
__device__ __forceinline__ unsigned scale_guard_u16(unsigned bits) {
    const unsigned b = bits & 0xFFFFu;
    const bool ok = (b & 0x7FFFu) != 0u && ((b >> 10) & 0x1Fu) != 0x1Fu;
    return ok ? b : 0u;
}

// Fast magic-FP16 INT4 dequant for code pair P in {0,1,2,3} (q4s_w4_g32_gemm.cuh:61-70).
template <int P>
__device__ __forceinline__ unsigned dq_pair(unsigned w, unsigned s2) {
    const unsigned sh  = (P == 0) ? w : (w >> (4 * P));
    const unsigned raw = (sh & 0x000F000Fu) | 0x64006400u;
    constexpr unsigned c1032 = 0x64086408u;
    const __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&raw),
                              *reinterpret_cast<const __half2*>(&c1032));
    const __half2 r = __hmul2(q, *reinterpret_cast<const __half2*>(&s2));
    return *reinterpret_cast<const unsigned*>(&r);
}

// One 32-K chunk: w[cb] = lane's 16 B of 32 codes, sv[cb] = lane's guarded FP16 scale.
template <int RB, int CB, class AGet>
__device__ __forceinline__ void chunk_math(const uint4 (&w)[CB], const unsigned (&sv)[CB],
                                           AGet aget, float (&acc)[RB][CB][8]) {
    unsigned s2[CB];
#pragma unroll
    for (int cb = 0; cb < CB; ++cb) { s2[cb] = sv[cb] | (sv[cb] << 16); }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        uint4 a[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) { a[rb] = aget(jj, rb); }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int cb = 0; cb < CB; ++cb) {
                const unsigned wd = jj == 0 ? w[cb].x
                                  : jj == 1 ? w[cb].y
                                  : jj == 2 ? w[cb].z : w[cb].w;
                const unsigned b0 = h ? dq_pair<2>(wd, s2[cb]) : dq_pair<0>(wd, s2[cb]);
                const unsigned b1 = h ? dq_pair<3>(wd, s2[cb]) : dq_pair<1>(wd, s2[cb]);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    mma884(acc[rb][cb], h ? a[rb].z : a[rb].x,
                           h ? a[rb].w : a[rb].y, b0, b1);
                }
            }
        }
    }
}

template <int RB, int CB, int WK, int NCOL, int NROW>
struct KP {
    static constexpr int NCW  = WK * NCOL * NROW;
    static constexpr int RBT  = RB * NROW;
    static constexpr int R8   = RBT * 8;
    static constexpr int NR   = RB * CB * 8;
    static constexpr int TS   = NROW * NR * 32;
    static constexpr int AB   = RBT * 512;
    static constexpr int REDB = NCOL * TS * 4 * WK;
    static constexpr int RING = WK * 2 * AB;
    static constexpr int SMEM = REDB > RING ? REDB : RING;
    static constexpr int NTH  = 32 * NCW;
};

// Prepack dense FP16 weight [N_orig, K] -> padded W4-g32 [N_pad/32][K/32][576].
// Rows >= N_orig are zero-filled. When gated=1, tile p holds 16 gate rows
// [16p..16p+15] then 16 up rows [N_orig/2 + 16p .. +15] (N_orig % 64 == 0).
__global__ static void k_prepack_fp16_w4(const __half* __restrict__ W, uint8_t* __restrict__ out,
                                  int N_orig, int N_pad, int K, int gated) {
    const int NC = K / 32;
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<long long>(N_pad / 32) * NC * 32) { return; }
    const int l   = static_cast<int>(gid & 31);
    const int c   = static_cast<int>((gid >> 5) % NC);
    const int p   = static_cast<int>((gid >> 5) / NC);
    const int q   = (l >> 2) & 3;
    const int cB  = (l & 3) + 4 * (l >> 4);
    const int lc  = 8 * q + cB;
    const int nrow = gated
        ? (lc < 16 ? 16 * p + lc : (N_orig / 2) + 16 * p + lc - 16)
        : (32 * p + lc);

    uint8_t* o = out + (static_cast<size_t>(p) * NC + c) * CHUNK;
    if (nrow >= N_orig) {
        *reinterpret_cast<uint4*>(o + l * 16) =
            make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        *reinterpret_cast<__half*>(o + 512 + 2 * l) = __float2half_rn(0.f);
        return;
    }

    const __half* rowp = W + static_cast<size_t>(nrow) * K + 32 * c;
    float vals[32];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        vals[i] = __half2float(rowp[i]);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    const __half sc_h = __float2half_rn(fmaxf(amax / 7.0f, 1e-12f));
    const float inv_sc = 1.0f / __half2float(sc_h);

    uint32_t wv[4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        uint32_t w = 0u;
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            int q0 = __float2int_rn(vals[8 * jj + 2 * pp] * inv_sc);
            int q1 = __float2int_rn(vals[8 * jj + 2 * pp + 1] * inv_sc);
            q0 = max(-8, min(7, q0)) + 8;
            q1 = max(-8, min(7, q1)) + 8;
            w |= (static_cast<uint32_t>(q0) << (4 * pp)) |
                 (static_cast<uint32_t>(q1) << (16 + 4 * pp));
        }
        wv[jj] = w;
    }
    *reinterpret_cast<uint4*>(o + l * 16) =
        make_uint4(wv[0], wv[1], wv[2], wv[3]);
    *reinterpret_cast<__half*>(o + 512 + 2 * l) = sc_h;
}

// Unified W4-g32 staged GEMM/GEMV core (q4s_w4_g32_gemm.cuh:165-297).
// `epi_fn(rv, ridx, row0, rows, xr)` writes plain / bias / gated SiLU results.
// `xr` is a deterministic XOR-checksum of loaded words (used by EPI=3 in the original
// for sentinel DirectPush; kept here for parity diagnostics).
template <int RB, int CB, int WK, int NCOL, int NROW, class EpiFn>
__device__ __forceinline__ void w4_tile_core(const uint8_t* __restrict__ W,
                                             const __half* __restrict__ X,
                                             int M, int N_pad, int K, int zero,
                                             uint8_t* sm, EpiFn epi_fn) {
    using P = KP<RB, CB, WK, NCOL, NROW>;
    constexpr int NCW = P::NCW, RBT = P::RBT, R8 = P::R8, NR = P::NR, TS = P::TS, AB = P::AB;
    constexpr int G = NCOL * NROW, NPC = RBT / G;
    static_assert(WK <= 14 && (RB * NROW) % (NCOL * NROW) == 0, "MODE 4 barriers/pieces");

    float* red = reinterpret_cast<float*>(sm);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int NC   = K / 32;
    const int rin  = (lane & 3) + 4 * (lane >> 4);
    const int wk   = warp % WK, gi = (warp / WK) % NCOL, gr = warp / (WK * NCOL);
    const int t    = blockIdx.x * NCOL + gi;
    const int row0 = blockIdx.y * R8;
    const int m_rem = M - row0;
    if (m_rem <= 0) { return; }

    const int s0 = NC * wk / WK, n = NC * (wk + 1) / WK - s0;
    const unsigned zmask = static_cast<unsigned>(zero);
    const uint8_t* wp = W + (static_cast<size_t>(t) * CB * NC + s0) * CHUNK;
    const __half* Xp  = X + static_cast<size_t>(row0) * K;

    float acc[RB][CB][8];
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#pragma unroll
        for (int j = 0; j < CB; ++j) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[i][j][e] = 0.f; }
        }
    }

    unsigned xr = 0;
    auto ldw = [&](uint4 (&w)[CB], unsigned (&sv)[CB], int i, unsigned dep) {
        const uint8_t* pw = wp + static_cast<size_t>(i) * CHUNK + dep;
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            w[cb]  = ldg16na(pw + static_cast<size_t>(cb) * NC * CHUNK + lane * 16);
            sv[cb] = scale_guard_u16(ldg2na(pw + static_cast<size_t>(cb) * NC * CHUNK +
                                            512 + lane * 2));
        }
    };

    const int gidx = gr * NCOL + gi;
    uint8_t* abuf = sm + static_cast<size_t>(wk) * 2 * AB;
    uint4 wA[CB], wB[CB], stg[NPC];
    unsigned sA[CB], sB[CB];
    auto slice_bar = [&]() {
        if (G > 1) { bar_sync_n(1 + wk, G * 32); } else { __syncwarp(); }
    };
    auto ldx = [&](int i, unsigned dep) {
        const int ch = s0 + i;
#pragma unroll
        for (int q = 0; q < NPC; ++q) {
            const int u   = (q * G + gidx) * 32 + lane;
            const int row = min(u >> 2, m_rem - 1), jj = u & 3;
            stg[q] = lda16(reinterpret_cast<const uint8_t*>(
                Xp + static_cast<size_t>(row) * K + ch * 32 + jj * 8) + dep);
        }
    };
    auto stx = [&](int i) {
        uint8_t* pb = abuf + (i & 1) * AB;
#pragma unroll
        for (int q = 0; q < NPC; ++q) {
            const int u = (q * G + gidx) * 32 + lane;
            const int f = (u & 3) * R8 + (u >> 2);
            *reinterpret_cast<uint4*>(pb + f * 16) = stg[q];
        }
    };
    auto touch = [&](const uint4 (&w)[CB], const unsigned (&sv)[CB]) {
        unsigned x = __float_as_uint(acc[RB - 1][CB - 1][7]);
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) { x ^= w[cb].x ^ sv[cb]; }
#pragma unroll
        for (int q = 0; q < NPC; ++q) { x ^= stg[q].x; }
        xr ^= x;
        return x & zmask;
    };
    auto step = [&](const uint4 (&wc)[CB], const unsigned (&sc)[CB],
                    uint4 (&wn)[CB], unsigned (&sn)[CB], int i, unsigned& dep) {
        const int inx = min(i + 1, n - 1);
        ldw(wn, sn, inx, dep);
        ldx(inx, dep);
        const uint8_t* ap = abuf + (i & 1) * AB + (gr * RB * 8 + rin) * 16;
        chunk_math<RB, CB>(wc, sc, [&](int jj, int rb) {
            return *reinterpret_cast<const uint4*>(ap + (jj * R8 + rb * 8) * 16);
        }, acc);
        dep = touch(wn, sn);
        stx(i + 1);
        slice_bar();
    };

    if (n > 0) {
        ldw(wA, sA, 0, 0u);
        ldx(0, 0u);
        unsigned dep = touch(wA, sA);
        stx(0);
        slice_bar();
        int i = 0;
        for (; i + 2 <= n; i += 2) {
            step(wA, sA, wB, sB, i, dep);
            step(wB, sB, wA, sA, i + 1, dep);
        }
        if (i < n) { step(wA, sA, wB, sB, i, dep); }
    }
    bar_sync_n(15, NCW * 32);

    // Parallel reduction across K-slices in shared memory.
    constexpr int SLAB = NCOL * TS;
    float* rt = red + wk * SLAB + (gi * NROW + gr) * NR * 32;
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#pragma unroll
        for (int j = 0; j < CB; ++j) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                rt[((i * CB + j) * 8 + e) * 32 + lane] = acc[i][j][e];
            }
        }
    }
    bar_sync_n(15, NCW * 32);

    auto rv = [&](int idx) {
        float v = red[idx];
#pragma unroll
        for (int w = 1; w < WK; ++w) { v += red[w * SLAB + idx]; }
        return v;
    };
    auto ridx = [&](int c, int row, int col) {
        const int grr  = row / (RB * 8), lrow = row % (RB * 8);
        const int rb   = lrow >> 3, r8 = lrow & 7;
        const int cb   = col >> 5, cc = col & 31, q = cc >> 3, cq = cc & 7;
        const int l    = (r8 & 1) | (cq & 2) | (q << 2) | (((r8 >> 2) & 1) << 4);
        const int e    = (r8 & 2) | (cq & 4) | (cq & 1);
        return (c * NROW + grr) * NR * 32 + ((rb * CB + cb) * 8 + e) * 32 + l;
    };

    epi_fn(rv, ridx, row0, min(m_rem, R8), xr);
}

// Compile-time epilogues EPI=0 (plain), 1 (bias), 2 (gated SiLU) follow
// q4s_dfly2_w4.cu:23-87; NCW is taken from KP<...>::NCW inside the body.

template <class OutT>
__device__ __forceinline__ void store_pair(OutT* p, float a, float b) {
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
    } else {
        *reinterpret_cast<__half2*>(p) = __floats2half2_rn(a, b);
    }
}

template <class OutT, int RB, int CB, int WK, int NCOL, int NROW, int EPI>
__device__ __forceinline__ void w4_gemm_body(const uint8_t* __restrict__ W,
                                             const __half* __restrict__ X,
                                             const __half* __restrict__ Bias,
                                             OutT* __restrict__ Y,
                                             int M, int N, int K, int out_stride, int zero,
                                             uint8_t* sm) {
    using P = KP<RB, CB, WK, NCOL, NROW>;
    constexpr int NCW = P::NCW, TC = 32 * CB;
    w4_tile_core<RB, CB, WK, NCOL, NROW>(
        W, X, M, N, K, zero, sm,
        [&](auto rv, auto ridx, int row0, int rows, unsigned xr) {
            if (xr == 0x9E3779B9u && zero == 1 && Y != nullptr) {
                Y[0] = OutT(0.f);
            }
            if constexpr (EPI == 2) {
                // Paired 16-gate / 16-up tile prepack -> silu(gate) * up [M, N/2].
                constexpr int TCO = TC / 2;
                const int NO = N / 2;
                for (int idx = threadIdx.x; idx < NCOL * rows * (TCO / 2); idx += NCW * 32) {
                    const int c   = idx / (rows * (TCO / 2));
                    const int rr  = idx % (rows * (TCO / 2));
                    const int row = rr / (TCO / 2), ocol = (rr % (TCO / 2)) * 2;
                    const int gcol0 = (ocol >> 4) * 32 + (ocol & 15);
                    const float g0 = rv(ridx(c, row, gcol0));
                    const float u0 = rv(ridx(c, row, gcol0 + 16));
                    const float g1 = rv(ridx(c, row, gcol0 + 1));
                    const float u1 = rv(ridx(c, row, gcol0 + 17));
                    const float y0 = (g0 / (1.f + __expf(-g0))) * u0;
                    const float y1 = (g1 / (1.f + __expf(-g1))) * u1;
                    const int out_col = (blockIdx.x * NCOL + c) * TCO + ocol;
                    if (out_col + 1 < NO) {
                        store_pair<OutT>(
                            Y + static_cast<size_t>(row0 + row) * out_stride + out_col, y0, y1);
                    }
                }
            } else {
                for (int idx = threadIdx.x; idx < NCOL * rows * (TC / 2); idx += NCW * 32) {
                    const int c   = idx / (rows * (TC / 2));
                    const int rr  = idx % (rows * (TC / 2));
                    const int row = rr / (TC / 2), col = (rr % (TC / 2)) * 2;
                    const int gcol = (blockIdx.x * NCOL + c) * TC + col;
                    float v0 = rv(ridx(c, row, col));
                    float v1 = rv(ridx(c, row, col + 1));
                    if constexpr (EPI == 1) {
                        const float2 bf = __half22float2(
                            *reinterpret_cast<const __half2*>(
                                Bias + static_cast<size_t>(row0 + row) * N + gcol));
                        v0 += bf.x;
                        v1 += bf.y;
                    }
                    if (gcol + 1 < N) {
                        store_pair<OutT>(
                            Y + static_cast<size_t>(row0 + row) * out_stride + gcol, v0, v1);
                    }
                }
            }
        });
}

template <class OutT, int RB, int CB, int WK, int NCOL, int NROW, int MB, int EPI,
          bool CutlassSchedule>
__global__ void __launch_bounds__(KP<RB, CB, WK, NCOL, NROW>::NTH, MB)
honeycomb_w4_gemm_kernel(const uint8_t* __restrict__ W, const __half* __restrict__ X,
                         const __half* __restrict__ Bias, OutT* __restrict__ Y,
                         int M, int N, int K, int out_stride, int zero) {
    extern __shared__ __align__(16) uint8_t sm[];
    (void)CutlassSchedule;
    w4_gemm_body<OutT, RB, CB, WK, NCOL, NROW, EPI>(W, X, Bias, Y, M, N, K, out_stride, zero, sm);
}

// Host launcher. `W` is packed in the [N_pad/32][K/32][576] layout, `X` is FP16 [M,K],
// `Y` is FP16 [M,out_stride], `Bias` (EPI==1) is FP16 [M,N].
// `zero` enables deterministic zero-sentinel xr check (0 in the default path).
template <class OutT, int RB, int CB, int WK, int NCOL, int NROW, int MB, int EPI>
void launch_w4_gemm(const uint8_t* W, const __half* X, const __half* Bias, OutT* Y,
                    int M, int N, int K, int out_stride, cudaStream_t stream) {
    using P = KP<RB, CB, WK, NCOL, NROW>;
    static_assert(WK <= 14 && (RB * NROW) % (NCOL * NROW) == 0, "MODE 4 geometry");
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || (N % (32 * CB * NCOL)) != 0) {
        return;
    }
    // ptxas sm_70 HMMA scheduling heuristic from q4s_dfly2_w4.cu:99-121:
    // separate kernel symbol for R8 >= 32 (+2.0%..+2.4% M>16), verified 0 bar_sync_n hangs.
    constexpr bool kCutlass = (P::R8 >= 32);
    auto fn = honeycomb_w4_gemm_kernel<OutT, RB, CB, WK, NCOL, NROW, MB, EPI, kCutlass>;
    static std::once_flag once;
    std::call_once(once, [&]() {
#if CUDART_VERSION >= 9000
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM);
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, P::NTH, P::SMEM) ==
            cudaSuccess) {
            // V100 has 96 KiB SMEM/SM (98304 B); pick the smallest carveout that fits.
            const int pct = std::min(100, static_cast<int>(
                (100LL * std::max(occ, 1) * P::SMEM + 98303) / 98304));
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
        }
#else
        (void)fn;
#endif
    });
    const dim3 grid(N / (32 * CB * NCOL), (M + P::R8 - 1) / P::R8, 1);
    fn<<<grid, P::NTH, P::SMEM, stream>>>(W, X, Bias, Y, M, N, K, out_stride, 0);
}

// Dispatch table ported from q4s_dfly2_w4.cu:137-161 (M=1..256 in one launch).
template <int EPI, class OutT = __half>
void honeycomb_w4g32_dispatch(const uint8_t* W, const __half* X, const __half* Bias, OutT* Y,
                              int M, int N, int K, int out_stride, cudaStream_t stream) {
    if (M <= 8) {
        if (K <= 1536) { launch_w4_gemm<OutT, 1, 1, 4, 1, 1, 4, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream); }
        else           { launch_w4_gemm<OutT, 1, 1, 8, 1, 1, 2, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream); }
    } else if (M <= 16) {
        if (K <= 1536) { launch_w4_gemm<OutT, 2, 1, 4, 2, 1, 2, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream); }
        else           { launch_w4_gemm<OutT, 2, 1, 8, 2, 1, 1, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream); }
    } else if (M <= 32) {
        launch_w4_gemm<OutT, 4, 1, 4, 2, 1, 2, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream);
    } else if (M <= 48) {
        launch_w4_gemm<OutT, 6, 1, 4, 2, 1, 1, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream);
    } else {
        launch_w4_gemm<OutT, 4, 1, 3, 2, 2, 1, EPI>(W, X, Bias, Y, M, N, K, out_stride, stream);
    }
}

} // namespace ninfer::ops::honeycomb_w4g32
