// SPDX-License-Identifier: Apache-2.0
// honeycomb_q4g64_prepack.cuh — точный конвертер ninfer Q4_G64_FP16 (RowSplit)
// в плотный W4-g32 chunk-формат Honeycomb [N_pad/32][K/32][576].
//
// ninfer-источник: src/ops/volta_fused_dequant_g64.cuh:5-10,59-82
//   codes[n][k/2]: two signed two's-complement nibbles per byte; u = (nibble ^ 8) in [0..15];
//   decoded = (u - 8) * FP16 scale; scales[n][k/64]: one FP16 scale per 64 K values.
// Honeycomb-приёмник: honeycomb_w4g32_mma_sm70.cuh:5-11,114-160
//   chunk = 512 B codes (32 lanes x 16 B) + 64 B FP16 scales (32 lanes x 2 B).
//   u = q + 8 in [0..15]; word jj: low16 = even k nibbles, high16 = odd k nibbles.
//
// Каждый 32-K chunk лежит целиком внутри одной 64-K группы масштабов,
// поэтому scale группы k/64 просто дублируется для обоих 32-K полублоков.
// Декодированные значения совпадают бит-в-бит на уровне FP16 произведения
// (int4 * FP16 scale), расхождение возможно только в порядке FP32-суммирования MMA.
//
// Поддерживается ТОЛЬКО QuantLayout::RowSplit (plain row-major planes);
// RowSplitPanel (перестановка 4 строк) намеренно исключён.

#pragma once

#include "honeycomb_w4g32_mma_sm70.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::honeycomb_w4g32 {

// `codes` [N_orig, K/2] uint8, `scales` [N_orig, K/64] uint16 (FP16 bits),
// `out` [N_pad/32, K/32, CHUNK] uint8. `gated` = 1 -> paired 16 gate / 16 up rows.
__global__ static void k_prepack_q4g64_to_w4(const std::uint8_t* __restrict__ codes,
                                      const std::uint16_t* __restrict__ scales,
                                      std::uint8_t* __restrict__ out,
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
    const int out_rows = N_orig / 2;
    const int nrow = gated
        ? (lc < 16 ? 16 * p + lc : (out_rows + 16 * p + lc - 16))
        : (32 * p + lc);

    std::uint8_t* o = out + (static_cast<size_t>(p) * NC + c) * CHUNK;
    if (nrow >= N_orig) {
        *reinterpret_cast<uint4*>(o + l * 16) =
            make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        *reinterpret_cast<std::uint16_t*>(o + 512 + 2 * l) = 0u;
        return;
    }

    const std::uint8_t* row_codes = codes + static_cast<size_t>(nrow) * (K / 2) + 16 * c;
    std::uint32_t wv[4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        std::uint32_t w = 0u;
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            // One byte = two signed nibbles: low = even k, high = odd k (volta_fused_dequant_g64.cuh:8,59-66).
            const std::uint8_t b = row_codes[4 * jj + pp];
            const std::uint32_t u_even = (static_cast<std::uint32_t>(b & 0x0Fu) ^ 8u) & 0xFu;
            const std::uint32_t u_odd  = (static_cast<std::uint32_t>(b >> 4) ^ 8u) & 0xFu;
            w |= (u_even << (4 * pp)) | (u_odd << (16 + 4 * pp));
        }
        wv[jj] = w;
    }
    *reinterpret_cast<uint4*>(o + l * 16) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    *reinterpret_cast<std::uint16_t*>(o + 512 + 2 * l) =
        scales[static_cast<size_t>(nrow) * (K / 64) + (32 * c) / 64];
}

inline void prepack_q4g64_to_w4_launch(const std::uint8_t* codes, const std::uint16_t* scales,
                                       std::uint8_t* out, int N_orig, int K, int gated,
                                       cudaStream_t stream) {
    const int N_pad = (N_orig + 63) & ~63;
    const long long total = static_cast<long long>(N_pad / 32) * (K / 32) * 32;
    k_prepack_q4g64_to_w4<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        codes, scales, out, N_orig, N_pad, K, gated);
}

} // namespace ninfer::ops::honeycomb_w4g32
