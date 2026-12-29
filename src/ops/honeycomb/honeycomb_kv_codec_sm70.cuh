// SPDX-License-Identifier: Apache-2.0
// honeycomb_kv_codec_sm70.cuh — адаптация KV-кодеков Honeycomb/NEUROMANCE для ninfer (sm_70).
//
// Источники (проверено по исходникам):
//   - bit-exact NVFP4 E2M1 + UE4M3FN block-16 FP32 декод:
//     `packages/q4sfuse/q4sfuse/csrc/q4s_dfly2_ops.cu:70-115`
//   - zero-SHFL pure-ALU K6 (IEEE-aligned FP6 E2M3) и V4 (FP16x2 degree-5 polynomial)
//     кодеки + in-register H_256 FWHT с Rademacher-знаками:
//     `packages/q27fuse/q27fuse/csrc/attn_k6v4_mq.cu:58-62,135-150,182-277`
//   - формат K6V4: 336 B/tok/KV-head (D=256), 4 выровненных региона:
//     `attn_k6v4_mq.cu:5-22` (K4_hi 128 B, K2_lo 64 B, V4 128 B, KV_meta 16 B).
//
// Аналоги в ninfer (для сравнения и точек вставки):
//   - `src/ops/kv_cache/nvfp4_group16_codec.cuh:82-143` — NVFP4 G16, E2M1 через
//     __byte_perm LUT (`kv_cache_e2m1x2_to_half2`) + E4M3 scale LUT; FP16x2 результат.
//     Здесь предлагается FP32-путь с одним FMA на пару (`nvfp4_byte_to_f2`),
//     бит-точный для E2M1*E4M3*gscale без таблиц.
//   - `src/ops/kv_cache/int8_g64_codec.cuh:161-170` — rk4v4 (Lloyd-Max 4-bit + G64 FP16);
//     ninfer уже имеет H_256 в `src/ops/kv_cache/hadamard_d256.cuh:48-65`,
//     но фиксированный Sylvester без Rademacher-перестановки знаков.
//   - `src/ops/kv_cache/append/k8v4_kernel.cuh` / `nvfp4_kernel.cuh` — точки вставки
//     для K6V4 prepack при расширении формата KV.
//
// Численные свойства (по исходникам Honeycomb, НЕ замерено на GPU в этом раунде):
//   - K6 E2M3: 30.82 dB Gaussian SQNR; декод = точный FP16 bit-shift при 2^-15,
//     0 SHFL, 0 HMUL2 в QK.
//   - V4 degree-5 poly: 20.185 dB (-0.010 dB от точного Lloyd-Max), 0 SHFL, 0 SMEM.
//   - k_rms / v_rms свёрнуты в softmax один раз -> 0 загрузок scale в QK/PV.
//
// ФАЗА 2: standalone TU проверен nvcc 12.4 -arch=sm_70 -Xptxas -v (0 spill, 32 regs);
// не подключён к KvCacheStorage (76 файлов / 175 case + несовместимый inline 336 B/tok layout).

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::honeycomb_kv {

// --- 1. Bit-exact NVFP4 block-16 (E2M1 + UE4M3FN + FP32 gscale) ----------------------------

// E2M1 magnitude is an FP16 with a zero low byte, so (((u&8)<<12)|((u&7)<<9)) is E2M1(u)*2^-14
// exactly. UE4M3FN byte b maps to FP16 bits (b&0x7F)<<7 == E4M3(b)*2^-8 (normals + subnormals).
// 2^14 * 2^8 = 4194304.0f; one multiply recovers E2M1 * E4M3 * gscale in FP32.
__device__ __forceinline__ float nvfp4_block_scale_eff(std::uint8_t sc_byte, float gscale,
                                                       bool gscale_is_inv) {
    const std::uint32_t u  = static_cast<std::uint32_t>(sc_byte & 0x7Fu);
    const std::uint32_t cl = (u == 0x7Fu) ? 0x7Eu : u;  // clamp NaN E4M3
    const std::uint16_t sh = static_cast<std::uint16_t>(cl << 7);
    const float e4m3_x_2m8 = __half2float(__ushort_as_half(sh));
    const float gs = gscale_is_inv ? (gscale > 0.f ? (1.0f / gscale) : 0.f) : gscale;
    return e4m3_x_2m8 * (gs * 4194304.0f);
}

__device__ __forceinline__ float2 nvfp4_byte_to_f2(std::uint32_t byte_val, float sc_eff) {
    const std::uint32_t lo = byte_val & 0x0Fu;
    const std::uint32_t hi = (byte_val >> 4) & 0x0Fu;
    const std::uint32_t h0 = ((lo & 8u) << 12) | ((lo & 7u) << 9);
    const std::uint32_t h1 = ((hi & 8u) << 12) | ((hi & 7u) << 9);
    const std::uint32_t packed = h0 | (h1 << 16);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&packed));
    return make_float2(f.x * sc_eff, f.y * sc_eff);
}

// Inline NVFP4 row layout of q4s_dfly2_ops.cu:93-115: 128 code bytes + 16 scale bytes
// for a 256-element row; blk16 in [0,16). dst16 receives 16 __half values (8 half2).
__device__ __forceinline__ void dequant_nvfp4_block16_to_h2(const std::uint8_t* __restrict__ row_ptr,
                                                            int blk16, float gscale,
                                                            bool gscale_is_inv,
                                                            __half* __restrict__ dst16) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row_ptr + blk16 * 8);
    const std::uint8_t sc_byte = row_ptr[128 + blk16];
    const float sc_eff = nvfp4_block_scale_eff(sc_byte, gscale, gscale_is_inv);
    __half2* out2 = reinterpret_cast<__half2*>(dst16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = nvfp4_byte_to_f2((raw.x >> (8 * i)) & 0xFFu, sc_eff);
        out2[i] = __floats2half2_rn(f0.x, f0.y);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f1 = nvfp4_byte_to_f2((raw.y >> (8 * i)) & 0xFFu, sc_eff);
        out2[4 + i] = __floats2half2_rn(f1.x, f1.y);
    }
}

// Split-plane variant for ninfer `KVCacheNvfp4QuantizedGroup16`
// (`src/ops/kv_cache/nvfp4_group16_codec.cuh:45-49`): 8 packed code bytes
// (codes_lo, codes_hi) + 1 E4M3 scale byte -> 8 FP16x2 words (16 values).
__device__ __forceinline__ void ninfer_nvfp4_group16_to_h2x8(std::uint32_t codes_lo,
                                                             std::uint32_t codes_hi,
                                                             std::uint8_t scale_byte,
                                                             float gscale, bool gscale_is_inv,
                                                             __half2 (&out)[8]) {
    const float sc_eff = nvfp4_block_scale_eff(scale_byte, gscale, gscale_is_inv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = nvfp4_byte_to_f2((codes_lo >> (8 * i)) & 0xFFu, sc_eff);
        out[i] = __floats2half2_rn(f.x, f.y);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = nvfp4_byte_to_f2((codes_hi >> (8 * i)) & 0xFFu, sc_eff);
        out[4 + i] = __floats2half2_rn(f.x, f.y);
    }
}

// --- 2. TurboQuant K6V4 pure-ALU codecs (attn_k6v4_mq.cu:58-62,182-233) -------------------

constexpr float kE2M3Sc        = 0.25744337f;
constexpr float kInvE2M3Sc     = 3.8843496f;
constexpr float kE2M3DeqScale  = 8435.9043f;  // E2M3_SC * 32768.0f
constexpr float kInvSqrt256    = 0.0625f;

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a),
                              *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&r);
}
__device__ __forceinline__ unsigned hadd2u(unsigned a, unsigned b) {
    const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&a),
                              *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&r);
}
__device__ __forceinline__ unsigned hfma2u(unsigned a, unsigned b, unsigned c) {
    const __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&a),
                              *reinterpret_cast<const __half2*>(&b),
                              *reinterpret_cast<const __half2*>(&c));
    return *reinterpret_cast<const unsigned*>(&r);
}

// Zero-SHAL IEEE-aligned FP6 E2M3 decoder, scale 2^-15 exact; multiply by kE2M3DeqScale.
// Byte-paired packing for [c0,c1,c2,c3]:
//   hi16 = hi4[0] | (hi4[2]<<4) | (hi4[1]<<8) | (hi4[3]<<12)
//   lo8  = lo2[0] | (lo2[2]<<2) | (lo2[1]<<4) | (lo2[3]<<6)
__device__ __forceinline__ void k6x4_to_h2(unsigned hi16, unsigned lo8,
                                           unsigned& b0, unsigned& b1) {
    const unsigned hp = __byte_perm(hi16, 0u, 0x4140);
    const unsigned lp = (lo8 & 0xFu) | ((lo8 & 0xF0u) << 12);
    b0 = ((hp & 0x00080008u) << 12) | ((hp & 0x00070007u) << 9) | ((lp & 0x00030003u) << 7);
    b1 = ((hp & 0x00800080u) << 8)  | ((hp & 0x00700070u) << 5) | ((lp & 0x000C000Cu) << 5);
}

// Zero-SHFL FP16x2 odd degree-5 polynomial V4 decoder (20.185 dB vs Lloyd-Max).
// Byte-paired packing for [v0,v1,v2,v3]: v16 = v0 | (v2<<4) | (v1<<8) | (v3<<12).
__device__ __forceinline__ unsigned v4_pair_to_h2(unsigned mag_h2, unsigned sgn_h2) {
    const unsigned u  = hadd2u((mag_h2 << 7) | 0x3C403C40u, 0xBC00BC00u);
    const unsigned u2 = hmul2u(u, u);
    const unsigned p  = hfma2u(u2, hfma2u(u2, 0x3AAC3AACu, 0x31E531E5u), 0x401E401Eu);
    return hmul2u(p, u) ^ sgn_h2;
}

__device__ __forceinline__ void v4x4_to_h2(unsigned v16, unsigned& b0, unsigned& b1) {
    const unsigned vp = __byte_perm(v16, 0u, 0x4140);
    b0 = v4_pair_to_h2(vp & 0x00070007u, (vp & 0x00080008u) << 12);
    b1 = v4_pair_to_h2((vp >> 4) & 0x00070007u, (vp & 0x00800080u) << 8);
}

// Branchless pure-ALU RNE FP32 -> 6-bit E2M3 code (sgn<<5)|(e<<3)|m.
__device__ __forceinline__ unsigned quant_k6_e2m3(float z) {
    const unsigned sgn = (z < 0.0f) ? 32u : 0u;
    const float a = fminf(fabsf(z) * kInvE2M3Sc, 15.0f);
    const unsigned u = __float_as_uint(a);
    const unsigned rounded = u + 0x0007FFFFu + ((u >> 20) & 1u);
    const unsigned mag_raw = (rounded - 0x3F800000u) >> 20;
    const unsigned mag_hi  = (mag_raw > 31u) ? 31u : mag_raw;
    const unsigned mag_lo  = static_cast<unsigned>(__float2int_rn(a * 4.0f));
    const unsigned mag     = (a < 2.0f) ? mag_lo : mag_hi;
    return sgn | mag;
}

// Zero-SHFL register-only 4-bit V4 encoder against Lloyd-Max thresholds C_BND4.
__device__ __forceinline__ unsigned quant_v4_code(float z) {
    const unsigned sgn = (z < 0.0f) ? 8u : 0u;
    const float a = fabsf(z);
    unsigned mag = (a >= 0.2547618f) ? 1u : 0u;
    mag += (a >= 0.5160758f) ? 1u : 0u;
    mag += (a >= 0.7909552f) ? 1u : 0u;
    mag += (a >= 1.0886073f) ? 1u : 0u;
    mag += (a >= 1.4240615f) ? 1u : 0u;
    mag += (a >= 1.8270093f) ? 1u : 0u;
    mag += (a >= 2.3774959f) ? 1u : 0u;
    return sgn | mag;
}

// Deterministic 8-bit Rademacher sign vector per (seed, kv_head, lane).
__device__ __forceinline__ unsigned rademacher8_bits(std::uint32_t seed, int h, int lane) {
    unsigned x = seed ^ (static_cast<unsigned>(h) * 0x9E3779B1u) ^
                 (static_cast<unsigned>(lane) * 0x85EBCA6Bu);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x & 0xFFu;
}

__device__ __forceinline__ void apply_signs8(float f[8], unsigned bits8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((bits8 >> e) & 1u) { f[e] = -f[e]; }
    }
}

// In-register 8-stage full normalized H_256 butterfly across 32 lanes
// (8 floats/lane -> dims lane*8 + 0..7); multiply by 1/sqrt(256) when NORMALIZE.
template <bool NORMALIZE = true>
__device__ __forceinline__ void fwht256_warp(float f[8], int lane) {
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
        const float a = f[e], b = f[e + 1];
        f[e] = a + b; f[e + 1] = a - b;
    }
#pragma unroll
    for (int base = 0; base < 8; base += 4) {
        const float a0 = f[base], b0 = f[base + 2];
        f[base] = a0 + b0; f[base + 2] = a0 - b0;
        const float a1 = f[base + 1], b1 = f[base + 3];
        f[base + 1] = a1 + b1; f[base + 3] = a1 - b1;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float a = f[e], b = f[e + 4];
        f[e] = a + b; f[e + 4] = a - b;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float peer = __shfl_xor_sync(0xffffffffu, f[e], mask);
            f[e] = hi ? (peer - f[e]) : (f[e] + peer);
        }
    }
    if constexpr (NORMALIZE) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { f[e] *= kInvSqrt256; }
    }
}

} // namespace ninfer::ops::honeycomb_kv
