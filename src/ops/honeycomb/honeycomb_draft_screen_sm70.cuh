// SPDX-License-Identifier: Apache-2.0
// honeycomb_draft_screen_sm70.cuh — примитивы 1-битного Hadamard draft-screen
// (DFly2-KV / DFlash2 candidate selector) на Volta sm_70.
//
// Источники (проверено по исходникам):
//   - `packages/q4sfuse/q4sfuse/csrc/q4s_draft_screen.cu:30-305`:
//       * 1-битные sign-коды: 62080 x 2048 / 8 = 15.89 MB/GPU (+ rowf/rowpb 0.50 MB)
//       * rotation q' = blockdiag_8(H_256 D_b) x / 16 (fwht_256, строки 77-138)
//       * B<=2: popcount 4-битных плоскостей (`units_pc`, 220-279, ~18 us)
//       * B>=3: HMMA.884 +-1 FP16 tensor cores (`units_mma`, 153-218, ~24 us @ B=8)
//       * `ord16` сортируемый FP16-порядок (61-67), `pm1` через LOP3 (69-73),
//         `select_top` warp-argmax (282-302)
//   - `engine/csrc/sm70_muse/sm70_draftscreen_h6656.cu:1-14`: вариант для Muse Glimmer
//       (H=6656 = 13 x 512, 42 MB/rank, 8.25x меньше HBM-трафика против VQ8 lm_head).
//
// Точка вставки в ninfer:
//   - `src/models/muse_glimmer/volta/dflash2.cu:2093-2123` (`dflash2_lm_head_topk16`:
//     сейчас полный NVFP4 linear + two-stage topk16) и `dflash2_topk16_*` (1416-1694).
//   - `src/models/qwen4_exp/dflash2.cpp:27` (`kCandidates = 16`) / `dflash2.h:45-51`
//     (`DFlash2Head::select_shards`).
//   - Требует подготовленной таблицы 1-битных sign-кодов lm_head (доп. память:
//     V*HD/8 B/rank; для H=6656, V=62080 -> ~51.7 MB/rank при 1 бит/весу;
//     в Honeycomb для H=2048: 15.89 MB/rank). Без неё экран не даёт точного top-K:
//     нужен точный W4/VQ8 rerank.top-KEEP.
//
// Честно: перенесены вычислительные примитивы (FWHT, MMA/popcount аккумулятор,
// select_top), а не целый multi-kernel запуск + prepack таблицы кодов —
// их интеграция зависит от формата head в ninfer (NVFP4 vs VQ8).
// НЕ компилировалось и НЕ тестировалось на GPU по условию задачи.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::honeycomb_screen {

constexpr unsigned kFullMask = 0xffffffffu;

union U32H2 { std::uint32_t u; __half2 h; };

__device__ __forceinline__ __half2 u32_as_h2(std::uint32_t u) {
    U32H2 x; x.u = u; return x.h;
}
__device__ __forceinline__ std::uint32_t h2_as_u32(__half2 h) {
    U32H2 x; x.h = h; return x.u;
}

// mma.m8n8k4.f16 accumulator (4 regs/thread) for +-1 FP16 screen operands.
__device__ __forceinline__ void mma16(std::uint32_t (&c)[4], std::uint32_t a0,
                                      std::uint32_t a1, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750)
    asm("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3}, "
        "{%4,%5}, {%6,%7}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint2 ld_stream_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ unsigned ldg_u32_na(const std::uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

// Monotone uint16 key for FP16 scores: sign-magnitude -> order-preserving unsigned.
// NaN is mapped to 0 (lowest, never selected), -0 to 0x8000.
__device__ __forceinline__ std::uint32_t ord16(__half h) {
    const std::uint32_t b = __half_as_ushort(h);
    std::uint32_t o = (b & 0x8000u) ? (~b & 0xFFFFu) : (b ^ 0x8000u);
    if ((b & 0x7FFFu) == 0u) { o = 0x8000u; }
    if ((b & 0x7C00u) == 0x7C00u && (b & 0x03FFu)) { o = 0x0000u; }
    return o;
}

// Turn bit m of a 1-bit code word into +-1 in BP16 using LOP3 (q4s_draft_screen.cu:69-73).
// `one` = 0x00010001u (FP16 +1.0 in both halves).
__device__ __forceinline__ std::uint32_t pm1(std::uint32_t t, std::uint32_t one) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, 0x80008000, %2, 0xEA;\n" : "=r"(d) : "r"(t), "r"(one));
    return d;
}

// One warp computes one 256-dim block of one query row (8 elements/lane = uint4),
// rotated by D_b * H_256 / 16 with Rademacher signs from `dbits` (8 words = 256 bits).
// `mn`/`mx` are warp-reduced min/max of the rotated FP16 row (used for 4-bit packing).
// Faithful to q4s_draft_screen.cu:77-138.
__device__ __forceinline__ void fwht_256(const __half* __restrict__ xr,
                                         const std::uint32_t* __restrict__ dbits,
                                         __half* __restrict__ out, int lane,
                                         float& mn, float& mx) {
    const uint4 raw = *reinterpret_cast<const uint4*>(xr + 8 * lane);
    const std::uint32_t d = (dbits[lane >> 2] >> ((lane & 3) * 8)) & 0xFFu;
    float v[8];
    const float2 f0 = __half22float2(u32_as_h2(raw.x));
    const float2 f1 = __half22float2(u32_as_h2(raw.y));
    const float2 f2 = __half22float2(u32_as_h2(raw.z));
    const float2 f3 = __half22float2(u32_as_h2(raw.w));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;

#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = ((d >> i) & 1u) ? -v[i] : v[i]; }
#pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!(i & s)) {
                const float a = v[i], b = v[i | s];
                v[i] = a + b; v[i | s] = a - b;
            }
        }
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = __shfl_xor_sync(kFullMask, v[i], s);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }

    float lo = INFINITY, hi = -INFINITY;
    std::uint32_t ow[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const __half2 h2 = __floats2half2_rn(v[2 * t] * (1.f / 16.f),
                                             v[2 * t + 1] * (1.f / 16.f));
        ow[t] = h2_as_u32(h2);
        const float2 f = __half22float2(h2);
        lo = fminf(lo, fminf(f.x, f.y));
        hi = fmaxf(hi, fmaxf(f.x, f.y));
    }
    *reinterpret_cast<uint4*>(out + 8 * lane) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
#pragma unroll
    for (int ofs = 16; ofs; ofs >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(kFullMask, lo, ofs));
        hi = fmaxf(hi, __shfl_xor_sync(kFullMask, hi, ofs));
    }
    mn = lo;
    mx = hi;
}

// Accumulate one 256-k group of +-1 FP16 screen products into h[4] (q4s_draft_screen.cu:176-184).
// `cur` holds two uint2 words (32 sign bits x 2) for this lane; `bq` is 256 rotated query FP16s.
__device__ __forceinline__ void screen_group_mma(std::uint32_t (&h)[4], uint2 cur,
                                                 const __half* __restrict__ bq,
                                                 std::uint32_t one) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint2 b = *reinterpret_cast<const uint2*>(bq + 16 * i);
        const int m = 2 * (i & 7);
        const std::uint32_t w = (i < 8) ? cur.x : cur.y;
        mma16(h, pm1(w << (15 - m), one), pm1(w << (14 - m), one), b.x, b.y);
    }
}

// Popcount path for small batch (B<=2), adapted from q4s_draft_screen.cu:242-251.
// `cur.x` / `cur.y` each hold 32 sign bits across vocab rows for 32 k-dimensions;
// `p0` / `p1` are the two matching uint4 words of 4-bit-plane packed query codes
// (bit-plane weights 1,2,4,8 across P.{x,y,z,w}).
__device__ __forceinline__ int screen_group_popc(uint2 cur, uint4 p0, uint4 p1) {
    const auto dot = [](std::uint32_t w, uint4 P) {
        return __popc(w & P.x) + (__popc(w & P.y) << 1) +
               (__popc(w & P.z) << 2) + (__popc(w & P.w) << 3);
    };
    return dot(cur.x, p0) + dot(cur.y, p1);
}

// Warp-level top-NC selection from TMAX uint16 keys (q4s_draft_screen.cu:282-302).
// Keys are packed as (ordered_score << 16) | (65535 - vocab_id) so ties pick lower id.
template <int TMAX, int NC>
__device__ __forceinline__ void select_top_warp(const std::uint16_t* __restrict__ s,
                                                int rows, int id0, int v_valid,
                                                std::uint32_t* __restrict__ out, int lane) {
    std::uint32_t kk[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        const int idx = lane + 32 * t;
        const int gid = id0 + idx;
        kk[t] = (idx < rows && gid < v_valid)
            ? ((static_cast<std::uint32_t>(s[idx]) << 16) | (65535u - static_cast<std::uint32_t>(gid)))
            : 0u;
    }
#pragma unroll 1
    for (int j = 0; j < NC; ++j) {
        std::uint32_t m = 0u;
#pragma unroll
        for (int t = 0; t < TMAX; ++t) { m = max(m, kk[t]); }
#pragma unroll
        for (int o = 16; o; o >>= 1) { m = max(m, __shfl_xor_sync(kFullMask, m, o)); }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) { kk[t] = (kk[t] == m) ? 0u : kk[t]; }
        if (lane == 0) { out[j] = m; }
    }
}

} // namespace ninfer::ops::honeycomb_screen
