// Native Volta (sm_70) fused W4A16 QPN-K64 NVFP4 prefill kernels for Muse Glimmer, ported from
// the Apache-2.0 reference `nvfp4_volta_linear.cu` (vr-dense). CUTLASS and cuBLAS are removed:
// the wide-prefill CUTLASS GEMM / cuBLAS GEMM routes, the interleaved-SwiGLU epilogues and the
// lm_head softcap / top-k extractors that needed them are gone; what remains is the reference's
// native CUDA code for the prefill path declared in `nvfp4_prefill.h` plus the prepack and
// dequant helpers that only depend on CUDA.

#include "models/muse_glimmer/volta/nvfp4_prefill.h"

#include "core/device_launch.h"
#include "ops/common/volta_mma.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer::volta {

using ninfer::ops::volta_mma_qp_n;

namespace {

// ---------------------------------------------------------------------------
// Low-level NVFP4 E2M1 & E4M3FN Volta bit-manipulation decoders (exact)
// ---------------------------------------------------------------------------
__device__ __forceinline__ std::uint8_t native_nibble(const std::uint8_t* row, int k) {
    const std::uint8_t byte = row[k >> 1];
    return (k & 1) == 0 ? (byte & 0x0fu) : (byte >> 4);
}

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

// ---------------------------------------------------------------------------
// BREAKTHROUGH 0: QPN-K64 Vectorized 128-Byte Cache-Line Prepack (ZERO extra VRAM!)
//   Layout: [tile = N/32][chunk64 = K/64][lane = 0..31]
//     codes  : [tile][chunk64][2 halves][lane] x 16 bytes (uint4: 2 consecutive K16 groups!)
//              -> 512 bytes/warp/half = 4 full 128-byte cache lines per ld.global.cs.v4.u32!
//     scales : [tile][chunk64][lane] x 4 bytes (uint32_t: 4 consecutive E4M3 group scales!)
//              -> 128 bytes/warp = 1 EXACT 128-byte cache line per ld.global.cs.u32!
//   Reduces memory instructions per 64 weights from 8 down to 3 (2.67x fewer load ops)!
// ---------------------------------------------------------------------------
template <bool FastLoad>
__global__ void prepack_qpn_k64_kernel(const std::uint8_t* __restrict__ input_codes,
                                       const std::uint8_t* __restrict__ input_scales,
                                       uint4* __restrict__ output_codes,
                                       std::uint32_t* __restrict__ output_scales, int n, int k) {
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int chunks64       = k >> 6; // k / 64
    const std::int64_t count = static_cast<std::int64_t>(n >> 5) * chunks64 * 32;
    if (index >= count) { return; }

    const int lane    = static_cast<int>(index & 31);
    const int chunk64 = static_cast<int>((index >> 5) % chunks64);
    const int tile    = static_cast<int>(index / (static_cast<std::int64_t>(chunks64) * 32));
    const int row     = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);

    const std::uint8_t* source_row = input_codes + static_cast<std::int64_t>(row) * (k >> 1);
    constexpr int order[16]        = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};

    // Pack 4 consecutive K16 groups into 2 uint4s (groups 0,1 -> half 0; groups 2,3 -> half 1)
    std::uint8_t buf[32];
    if constexpr (FastLoad) {
        // NINFER_MUSE_VOLTA_FAST_PREPACK (default off): one 32-byte vector load replaces the
        // 64 scalar byte loads above; the QPN nibble gather stays in registers, so the packed
        // bytes are bit-identical to the scalar path.
        const auto* window = reinterpret_cast<const uint4*>(source_row + chunk64 * 32);
        const uint4 w0     = __ldg(window);
        const uint4 w1     = __ldg(window + 1);
        std::uint8_t in[32];
        *reinterpret_cast<uint4*>(in)      = w0;
        *reinterpret_cast<uint4*>(in + 16) = w1;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int l = order[2 * b];
                const int h = order[2 * b + 1];
                buf[g * 8 + b] = static_cast<std::uint8_t>(
                    ((in[g * 8 + (l >> 1)] >> ((l & 1) * 4)) & 0xfu) |
                    (((in[g * 8 + (h >> 1)] >> ((h & 1) * 4)) & 0xfu) << 4));
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int k_base = (chunk64 * 4 + g) * 16;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int lk     = k_base + order[2 * b];
                const int hk     = k_base + order[2 * b + 1];
                buf[g * 8 + b] = static_cast<std::uint8_t>(native_nibble(source_row, lk) |
                                                           (native_nibble(source_row, hk) << 4));
            }
        }
    }
    const auto* u4_buf = reinterpret_cast<const uint4*>(buf);
    // Store half 0 at ((tile * chunks64 + chunk64) * 2 + 0) * 32 + lane
    // Store half 1 at ((tile * chunks64 + chunk64) * 2 + 1) * 32 + lane
    const std::int64_t c_base = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 64;
    output_codes[c_base + lane]      = u4_buf[0];
    output_codes[c_base + 32 + lane] = u4_buf[1];

    // Pack all 4 E4M3 group scales into ONE 32-bit word!
    // In BlockScaleK16M128x4V1, those exact 4 bytes are ALREADY contiguous at scale_offset!
    const int row_inner       = row & 127;
    const int scales_per_m128 = chunks64;
    const std::int64_t s_off =
        static_cast<std::int64_t>((row >> 7) * scales_per_m128 + chunk64) * 512 +
        (row_inner & 31) * 16 + (row_inner >> 5) * 4;
    output_scales[index] = *reinterpret_cast<const std::uint32_t*>(input_scales + s_off);
}
// ---------------------------------------------------------------------------
// 4. Coalesced QPN-K64 -> FP16 dequant (standalone; the CUTLASS GEMM it used to feed is gone)
//    1 warp (32 threads) per (tile, chunk64) -> 2x uint4 + 1x uint32 loads -> SMEM transpose -> 128B stores!
// ---------------------------------------------------------------------------
// 4-warp/CTA (128-thread, 100% occupancy!) coalesced QPN-K64 -> FP16 dequantizer.
// Each warp processes 1 chunk64 (32 rows x 64 cols); 4 warps/CTA cover 4 consecutive chunks64!
__global__ void __launch_bounds__(128, 5)
dequant_nvfp4_qpn64_4w_to_fp16(const uint4* __restrict__ codes,
                               const std::uint32_t* __restrict__ scales, int tile_begin,
                               int n_slice, int k, float inv_weight_divisor,
                               half* __restrict__ out) {
    __shared__ uint4 smem[4][32][9]; // 4 warps x 32 rows x 9 uint4 = 18 KiB -> 5 CTAs/SM = 20 warps!

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int chunk64    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int chunks64   = k >> 6;
    if (chunk64 >= chunks64) { return; }

    const int local_tile = static_cast<int>(blockIdx.y);
    const int tile       = tile_begin + local_tile;
    const int local_row  = ((lane >> 2) & 3) * 8 + ((lane & 3) | ((lane & 16) ? 4 : 0));

    const std::int64_t c_idx = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 64 + lane;
    const std::int64_t s_idx = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 32 + lane;

    const uint4 q0         = __ldg(codes + c_idx);
    const uint4 q1         = __ldg(codes + c_idx + 32);
    const std::uint32_t sw = __ldg(scales + s_idx);
    const half2 div        = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));

    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::uint8_t sb = static_cast<std::uint8_t>((sw >> (g * 8)) & 0xffu);
        const half2 coeff     = __hmul2(decode_e4m3_shift_h2(sb), div);
        half2 vals[8];
        decode_e2m1_quad_raw(words[g * 2 + 0], *reinterpret_cast<half2(*)[4]>(&vals[0]));
        decode_e2m1_quad_raw(words[g * 2 + 1], *reinterpret_cast<half2(*)[4]>(&vals[4]));
#pragma unroll
        for (int p = 0; p < 8; ++p) { vals[p] = __hmul2(vals[p], coeff); }
        const auto* v4                   = reinterpret_cast<const uint4*>(vals);
        smem[warp][local_row][g * 2 + 0] = v4[0];
        smem[warp][local_row][g * 2 + 1] = v4[1];
    }
    __syncwarp();

    const int vec   = lane & 7;
    const int k_off = chunk64 * 64 + vec * 8;
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int lr      = pass * 4 + (lane >> 3);
        const int dst_row = local_tile * 32 + lr;
        if (dst_row < n_slice) {
            *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(dst_row) * k + k_off) =
                smem[warp][lr][vec];
        }
    }
}

// Single-launch 4-warp/CTA Fused Interleaved Gate+Up QPN-K64 -> FP16 dequantizer!
// Writes consecutive rows (gate row r -> 2r, up row r -> 2r+1) in one pass at 100% HBM2 line rate!
__global__ void __launch_bounds__(128, 5)
dequant_nvfp4_qpn64_4w_interleaved_gu_to_fp16(const uint4* __restrict__ codes,
                                              const std::uint32_t* __restrict__ scales, int inter,
                                              int k, float inv_weight_divisor,
                                              half* __restrict__ out) {
    __shared__ uint4 smem[4][32][9];

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int chunk64    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int chunks64   = k >> 6;
    if (chunk64 >= chunks64) { return; }

    const int local_tile = static_cast<int>(blockIdx.y);
    const int half_tiles = inter >> 5;
    const int local_row  = ((lane >> 2) & 3) * 8 + ((lane & 3) | ((lane & 16) ? 4 : 0));
    const half2 div      = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));
    const int vec        = lane & 7;
    const int k_off      = chunk64 * 64 + vec * 8;

#pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int tile           = local_tile + half_idx * half_tiles;
        const std::int64_t c_idx = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 64 + lane;
        const std::int64_t s_idx = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 32 + lane;
        const uint4 q0           = __ldg(codes + c_idx);
        const uint4 q1           = __ldg(codes + c_idx + 32);
        const std::uint32_t sw   = __ldg(scales + s_idx);
        const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint8_t sb = static_cast<std::uint8_t>((sw >> (g * 8)) & 0xffu);
            const half2 coeff     = __hmul2(decode_e4m3_shift_h2(sb), div);
            half2 vals[8];
            decode_e2m1_quad_raw(words[g * 2 + 0], *reinterpret_cast<half2(*)[4]>(&vals[0]));
            decode_e2m1_quad_raw(words[g * 2 + 1], *reinterpret_cast<half2(*)[4]>(&vals[4]));
#pragma unroll
            for (int p = 0; p < 8; ++p) { vals[p] = __hmul2(vals[p], coeff); }
            const auto* v4                   = reinterpret_cast<const uint4*>(vals);
            smem[warp][local_row][g * 2 + 0] = v4[0];
            smem[warp][local_row][g * 2 + 1] = v4[1];
        }
        __syncwarp();
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int lr         = pass * 4 + (lane >> 3);
            const std::int64_t r = static_cast<std::int64_t>(local_tile * 32 + lr) * 2 + half_idx;
            *reinterpret_cast<uint4*>(out + r * k + k_off) = smem[warp][lr][vec];
        }
        __syncwarp();
    }
}

__global__ void dequant_nvfp4_qpn64_slice_to_fp16(const uint4* __restrict__ codes,
                                                  const std::uint32_t* __restrict__ scales,
                                                  int tile_begin, int n_slice, int k,
                                                  float inv_weight_divisor,
                                                  half* __restrict__ out,
                                                  int row_step = 1, int row_offset = 0) {
    __shared__ uint4 smem[32][9]; // 32 rows x 8 uint4 (64 half = 128B) + pad

    const int lane       = static_cast<int>(threadIdx.x); // 0..31
    const int chunk64    = static_cast<int>(blockIdx.x);
    const int local_tile = static_cast<int>(blockIdx.y);
    const int tile       = tile_begin + local_tile;
    const int chunks64   = k >> 6;
    const int local_row  = ((lane >> 2) & 3) * 8 + ((lane & 3) | ((lane & 16) ? 4 : 0));

    const std::int64_t c_idx = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 64 + lane;
    const std::int64_t s_idx = (static_cast<std::int64_t>(tile) * chunks64 + chunk64) * 32 + lane;

    const uint4 q0         = __ldg(codes + c_idx);
    const uint4 q1         = __ldg(codes + c_idx + 32);
    const std::uint32_t sw = __ldg(scales + s_idx);
    const half2 div        = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));

    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::uint8_t sb = static_cast<std::uint8_t>((sw >> (g * 8)) & 0xffu);
        const half2 coeff     = __hmul2(decode_e4m3_shift_h2(sb), div);
        half2 vals[8];
        decode_e2m1_quad_raw(words[g * 2 + 0], *reinterpret_cast<half2(*)[4]>(&vals[0]));
        decode_e2m1_quad_raw(words[g * 2 + 1], *reinterpret_cast<half2(*)[4]>(&vals[4]));
#pragma unroll
        for (int p = 0; p < 8; ++p) { vals[p] = __hmul2(vals[p], coeff); }
        const auto* v4             = reinterpret_cast<const uint4*>(vals);
        smem[local_row][g * 2 + 0] = v4[0];
        smem[local_row][g * 2 + 1] = v4[1];
    }
    __syncwarp();

    // 32 threads write 32 rows x 8 uint4 (8 passes of 4 rows, 8 lanes = 128B full cache line per row!)
    const int vec   = lane & 7;
    const int k_off = chunk64 * 64 + vec * 8;
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int lr      = pass * 4 + (lane >> 3);
        const int dst_row = local_tile * 32 + lr;
        if (dst_row < n_slice) {
            const std::int64_t out_r = static_cast<std::int64_t>(dst_row) * row_step + row_offset;
            *reinterpret_cast<uint4*>(out + out_r * k + k_off) = smem[lr][vec];
        }
    }
}
// ---------------------------------------------------------------------------
// 4B. BREAKTHROUGH NATIVE FUSED W4A16 QPN-K64 VOLTA SM70 TENSOR-CORE PREFILL!
//     - Decodes NVFP4 QPN-K64 weights directly in registers (ZERO B shared memory!)
//     - Double-buffered bank-conflict-free A_smem[2][128][9] (36 KiB -> 2 CTAs/SM!)
//     - L2-swizzled (8 N-blocks grouped): NVFP4 weights stay L2-resident across M!
//     - 3.56x-60x less HBM2 weight traffic, ZERO external dequant, lower HBM2 power!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void decode_qpn_group16_to_b(std::uint32_t qx, std::uint32_t qy,
                                                        std::uint8_t s_byte, half2 div_folded,
                                                        unsigned (&bu)[8]) {
    const half2 sc = __hmul2(decode_e4m3_shift_h2(s_byte), div_folded);
    half2 b[8];
    decode_e2m1_quad_raw(qx, *reinterpret_cast<half2(*)[4]>(&b[0]));
    decode_e2m1_quad_raw(qy, *reinterpret_cast<half2(*)[4]>(&b[4]));
#pragma unroll
    for (int j = 0; j < 8; ++j) { b[j] = __hmul2(b[j], sc); }
    const auto* src = reinterpret_cast<const unsigned*>(b);
#pragma unroll
    for (int j = 0; j < 8; ++j) { bu[j] = src[j]; }
}
__global__ void __launch_bounds__(256, 2)
volta_w4a16_qpn64_prefill_gemm_kernel(const uint4* __restrict__ codes,
                                      const std::uint32_t* __restrict__ scales,
                                      float inv_weight_divisor, const half* __restrict__ x_f16,
                                      half* __restrict__ out_f16, int m, int n, int k) {
    __shared__ uint4 a_smem[2][128][9]; // 36 KiB -> 2 CTAs/SM (16 warps/SM) on GV100!

    const int m_blocks = (m + 127) >> 7;
    const int n_blocks = n >> 7; // n is multiple of 128
    const int linear   = static_cast<int>(blockIdx.x);

    // L2-swizzle: sweep all M-blocks over groups of 8 N-blocks (1024 cols NVFP4 <= 3.8 MiB L2!)
    const int full_groups = n_blocks >> 3;
    const int full_ctas   = full_groups * 8 * m_blocks;
    int bn, bm;
    if (linear < full_ctas) {
        const int grp = linear / (8 * m_blocks);
        const int rem = linear - grp * (8 * m_blocks);
        bn            = grp * 8 + (rem & 7);
        bm            = rem >> 3;
    } else {
        const int rem_n = n_blocks - full_groups * 8;
        const int rem   = linear - full_ctas;
        bn              = full_groups * 8 + (rem % rem_n);
        bm              = rem / rem_n;
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 2; // 0..1 (each owns 64 tokens = 8 tiles of 8)
    const int warp_n = warp & 3;  // 0..3 (each owns 1 QPN-K64 tile = 32 cols)

    const int tile     = bn * 4 + warp_n;
    const int chunks64 = k >> 6;
    const int k_u4     = k >> 3;
    const int a_row    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int ld_c     = tid & 7;
    const int ld_r0    = tid >> 3; // 0..31

    const auto* x_u4         = reinterpret_cast<const uint4*>(x_f16);
    const half2 div_folded   = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));
    const std::int64_t c_end = static_cast<std::int64_t>(tile) * chunks64 * 64 + lane;
    const std::int64_t s_end = static_cast<std::int64_t>(tile) * chunks64 * 32 + lane;

    float d[8][8];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
#pragma unroll
        for (int l = 0; l < 8; ++l) { d[mt][l] = 0.0f; }
    }

    // Prologue: load chunk 0 of A -> a_smem[0]
    const int tok_base = bm * 128;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r   = ld_r0 + p * 32;
        const int tok = tok_base + r;
        a_smem[0][r][ld_c] =
            (tok < m) ? __ldg(x_u4 + static_cast<std::int64_t>(tok) * k_u4 + ld_c)
                      : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int wm_off = warp_m * 64 + a_row;

    for (int ch = 0; ch < chunks64; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;

        // Directly populate a_smem[nxt] for ch+1 (0 prefetch regs -> STACK:0!) while computing ch!
        if (ch + 1 < chunks64) {
            const int kb_u4 = (ch + 1) * 8 + ld_c;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r   = ld_r0 + p * 32;
                const int tok = tok_base + r;
                a_smem[nxt][r][ld_c] =
                    (tok < m) ? __ldg(x_u4 + static_cast<std::int64_t>(tok) * k_u4 + kb_u4)
                              : make_uint4(0, 0, 0, 0);
            }
        }

        const std::int64_t ci     = c_end + static_cast<std::int64_t>(ch) * 64;
        const std::int64_t si     = s_end + static_cast<std::int64_t>(ch) * 32;
        const uint4 q0_cur        = __ldg(codes + ci);
        const uint4 q1_cur        = __ldg(codes + ci + 32);
        const std::uint32_t s_cur = __ldg(scales + si);

        const std::uint32_t qw[8] = {q0_cur.x, q0_cur.y, q0_cur.z, q0_cur.w,
                                     q1_cur.x, q1_cur.y, q1_cur.z, q1_cur.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned bu[8];
            decode_qpn_group16_to_b(qw[g * 2 + 0], qw[g * 2 + 1],
                                    static_cast<std::uint8_t>((s_cur >> (g * 8)) & 0xffu),
                                    div_folded, bu);
            const int gc0 = g * 2 + 0;
            const int gc1 = g * 2 + 1;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const uint4 a0 = a_smem[cur][wm_off + mt * 8][gc0];
                const uint4 a1 = a_smem[cur][wm_off + mt * 8][gc1];
                volta_mma_qp_n(d[mt], a0.x, a0.y, bu[0], bu[1]);
                volta_mma_qp_n(d[mt], a0.z, a0.w, bu[2], bu[3]);
                volta_mma_qp_n(d[mt], a1.x, a1.y, bu[4], bu[5]);
                volta_mma_qp_n(d[mt], a1.z, a1.w, bu[6], bu[7]);
            }
        }

        if (ch + 1 < chunks64) { __syncthreads(); }
    }

    // Direct half2 global epilogue (zero SMEM staging needed!)
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = tile * 32 + qp * 8 + (lane & 2);
    const int n_h2     = n >> 1;
    const int c0_h2    = col_base >> 1;
    const int c4_h2    = (col_base + 4) >> 1;
    auto* out_h2       = reinterpret_cast<half2*>(out_f16);

#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int r0 = tok_base + warp_m * 64 + mt * 8 + row_base;
        const int r2 = r0 + 2;
        if (r0 < m) {
            out_h2[static_cast<std::int64_t>(r0) * n_h2 + c0_h2] =
                __floats2half2_rn(d[mt][0], d[mt][1]);
            out_h2[static_cast<std::int64_t>(r0) * n_h2 + c4_h2] =
                __floats2half2_rn(d[mt][4], d[mt][5]);
        }
        if (r2 < m) {
            out_h2[static_cast<std::int64_t>(r2) * n_h2 + c0_h2] =
                __floats2half2_rn(d[mt][2], d[mt][3]);
            out_h2[static_cast<std::int64_t>(r2) * n_h2 + c4_h2] =
                __floats2half2_rn(d[mt][6], d[mt][7]);
        }
    }
}
// Fused Dual Gate+Up W4A16 QPN-K64 Volta SM70 SwiGLU Prefill Kernel:
//   - CTA: M=128 x Inter=64 (= 128 total Gate+Up rows!), 8 warps = 4 M-warps (32 tok) x 2 N-warps
//   - Each warp holds cg[4][8] + cu[4][8] (64 FP32 regs), reads A ONCE, computes silu(g)*u in regs!
//   - ZERO gu_tmp, ZERO gate_buf/up_buf, ZERO external dequant!
__global__ void __launch_bounds__(256, 2)
volta_w4a16_qpn64_prefill_swiglu_kernel(const uint4* __restrict__ codes,
                                        const std::uint32_t* __restrict__ scales,
                                        float inv_weight_divisor, const half* __restrict__ x_f16,
                                        half* __restrict__ h_out_f16, int m, int inter, int k) {
    __shared__ uint4 a_smem[2][128][9]; // 36 KiB -> 2 CTAs/SM on GV100!

    const int m_blocks = (m + 127) >> 7;
    const int i_blocks = inter >> 6; // inter is multiple of 64 (19968 = 312 * 64)
    const int linear   = static_cast<int>(blockIdx.x);

    const int full_groups = i_blocks >> 3;
    const int full_ctas   = full_groups * 8 * m_blocks;
    int bi, bm;
    if (linear < full_ctas) {
        const int grp = linear / (8 * m_blocks);
        const int rem = linear - grp * (8 * m_blocks);
        bi            = grp * 8 + (rem & 7);
        bm            = rem >> 3;
    } else {
        const int rem_i = i_blocks - full_groups * 8;
        const int rem   = linear - full_ctas;
        bi              = full_groups * 8 + (rem % rem_i);
        bm              = rem / rem_i;
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 1; // 0..3 (each owns 32 tokens = 4 tiles of 8)
    const int warp_n = warp & 1;  // 0..1 (each owns 1 gate QPN tile + 1 up QPN tile = 32 inter)

    const int g_tile     = bi * 2 + warp_n;
    const int half_tiles = inter >> 5;
    const int chunks64   = k >> 6;
    const int k_u4       = k >> 3;
    const int a_row      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int ld_c       = tid & 7;
    const int ld_r0      = tid >> 3;

    const auto* x_u4         = reinterpret_cast<const uint4*>(x_f16);
    const half2 div_folded   = __float2half2_rn(inv_weight_divisor * (256.0f * 16384.0f));
    const std::int64_t gc0   = static_cast<std::int64_t>(g_tile) * chunks64 * 64 + lane;
    const std::int64_t gs0   = static_cast<std::int64_t>(g_tile) * chunks64 * 32 + lane;
    const std::int64_t u_dc  = static_cast<std::int64_t>(half_tiles) * chunks64 * 64;
    const std::int64_t u_ds  = static_cast<std::int64_t>(half_tiles) * chunks64 * 32;

    float cg[4][8];
    float cu[4][8];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            cg[mt][l] = 0.0f;
            cu[mt][l] = 0.0f;
        }
    }

    const int tok_base = bm * 128;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r   = ld_r0 + p * 32;
        const int tok = tok_base + r;
        a_smem[0][r][ld_c] =
            (tok < m) ? __ldg(x_u4 + static_cast<std::int64_t>(tok) * k_u4 + ld_c)
                      : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int wm_off = warp_m * 32 + a_row;

    for (int ch = 0; ch < chunks64; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;

        if (ch + 1 < chunks64) {
            const int kb_u4 = (ch + 1) * 8 + ld_c;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r   = ld_r0 + p * 32;
                const int tok = tok_base + r;
                a_smem[nxt][r][ld_c] =
                    (tok < m) ? __ldg(x_u4 + static_cast<std::int64_t>(tok) * k_u4 + kb_u4)
                              : make_uint4(0, 0, 0, 0);
            }
        }

        const std::int64_t coff = static_cast<std::int64_t>(ch) * 64;
        const std::int64_t soff = static_cast<std::int64_t>(ch) * 32;
        const uint4 gq0         = __ldg(codes + gc0 + coff);
        const uint4 gq1         = __ldg(codes + gc0 + coff + 32);
        const std::uint32_t gs  = __ldg(scales + gs0 + soff);
        const uint4 uq0         = __ldg(codes + gc0 + u_dc + coff);
        const uint4 uq1         = __ldg(codes + gc0 + u_dc + coff + 32);
        const std::uint32_t us  = __ldg(scales + gs0 + u_ds + soff);

        const std::uint32_t gqw[8] = {gq0.x, gq0.y, gq0.z, gq0.w, gq1.x, gq1.y, gq1.z, gq1.w};
        const std::uint32_t uqw[8] = {uq0.x, uq0.y, uq0.z, uq0.w, uq1.x, uq1.y, uq1.z, uq1.w};

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned bu[8];
            decode_qpn_group16_to_b(gqw[g * 2 + 0], gqw[g * 2 + 1],
                                    static_cast<std::uint8_t>((gs >> (g * 8)) & 0xffu), div_folded,
                                    bu);
            const int c0 = g * 2 + 0;
            const int c1 = g * 2 + 1;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const uint4 a0 = a_smem[cur][wm_off + mt * 8][c0];
                const uint4 a1 = a_smem[cur][wm_off + mt * 8][c1];
                volta_mma_qp_n(cg[mt], a0.x, a0.y, bu[0], bu[1]);
                volta_mma_qp_n(cg[mt], a0.z, a0.w, bu[2], bu[3]);
                volta_mma_qp_n(cg[mt], a1.x, a1.y, bu[4], bu[5]);
                volta_mma_qp_n(cg[mt], a1.z, a1.w, bu[6], bu[7]);
            }
            decode_qpn_group16_to_b(uqw[g * 2 + 0], uqw[g * 2 + 1],
                                    static_cast<std::uint8_t>((us >> (g * 8)) & 0xffu), div_folded,
                                    bu);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const uint4 a0 = a_smem[cur][wm_off + mt * 8][c0];
                const uint4 a1 = a_smem[cur][wm_off + mt * 8][c1];
                volta_mma_qp_n(cu[mt], a0.x, a0.y, bu[0], bu[1]);
                volta_mma_qp_n(cu[mt], a0.z, a0.w, bu[2], bu[3]);
                volta_mma_qp_n(cu[mt], a1.x, a1.y, bu[4], bu[5]);
                volta_mma_qp_n(cu[mt], a1.z, a1.w, bu[6], bu[7]);
            }
        }

        if (ch + 1 < chunks64) { __syncthreads(); }
    }

    // Fused exact FP32 SwiGLU directly from registers -> FP16 global store!
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = g_tile * 32 + qp * 8 + (lane & 2);
    const int i_h2     = inter >> 1;
    const int c0_h2    = col_base >> 1;
    const int c4_h2    = (col_base + 4) >> 1;
    auto* out_h2       = reinterpret_cast<half2*>(h_out_f16);

    auto swiglu_pair = [](float g0, float u0, float g1, float u1) -> half2 {
        const float y0 = __fdividef(g0, 1.0f + __expf(-g0)) * u0;
        const float y1 = __fdividef(g1, 1.0f + __expf(-g1)) * u1;
        return __floats2half2_rn(y0, y1);
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = tok_base + warp_m * 32 + mt * 8 + row_base;
        const int r2 = r0 + 2;
        if (r0 < m) {
            out_h2[static_cast<std::int64_t>(r0) * i_h2 + c0_h2] =
                swiglu_pair(cg[mt][0], cu[mt][0], cg[mt][1], cu[mt][1]);
            out_h2[static_cast<std::int64_t>(r0) * i_h2 + c4_h2] =
                swiglu_pair(cg[mt][4], cu[mt][4], cg[mt][5], cu[mt][5]);
        }
        if (r2 < m) {
            out_h2[static_cast<std::int64_t>(r2) * i_h2 + c0_h2] =
                swiglu_pair(cg[mt][2], cu[mt][2], cg[mt][3], cu[mt][3]);
            out_h2[static_cast<std::int64_t>(r2) * i_h2 + c4_h2] =
                swiglu_pair(cg[mt][6], cu[mt][6], cg[mt][7], cu[mt][7]);
        }
    }
}
__global__ void fill_ones_f32_kernel(float* __restrict__ p, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { p[i] = 1.0f; }
}
} // namespace


// ---------------------------------------------------------------------------
// Header-declared prepack entry point: write the native planes straight into the
// caller's QPN-K64 destination buffers (no scratch, no copy-back, asynchronous).
// ---------------------------------------------------------------------------
std::size_t volta_nvfp4_prepack_scratch_bytes(int n, int k) {
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t kk = static_cast<std::size_t>(k);
    return nn * kk / 2 + nn * kk / 16;
}

void volta_nvfp4_prepack(const void* native_codes, const void* native_scales, void* dst_codes,
                         void* dst_scales, int n, int k, cudaStream_t stream) {
    if (n % 32 != 0 || k % 64 != 0) {
        throw std::invalid_argument("volta_nvfp4_prepack: shape must be N%32==0, K%64==0");
    }
    const std::int64_t tuples = static_cast<std::int64_t>(n / 32) * (k / 64) * 32;
    const auto blocks         = static_cast<int>((tuples + 255) / 256);
    static const bool fast_load = [] {
        const char* text = std::getenv("NINFER_MUSE_VOLTA_FAST_PREPACK");
        return text != nullptr && text[0] != '\0' && std::string(text) != "0" &&
               std::string(text) != "off" && std::string(text) != "false" &&
               std::string(text) != "OFF" && std::string(text) != "FALSE";
    }();
    if (fast_load) {
        prepack_qpn_k64_kernel<true><<<blocks, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(native_codes),
            static_cast<const std::uint8_t*>(native_scales), reinterpret_cast<uint4*>(dst_codes),
            reinterpret_cast<std::uint32_t*>(dst_scales), n, k);
    } else {
        prepack_qpn_k64_kernel<false><<<blocks, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(native_codes),
            static_cast<const std::uint8_t*>(native_scales), reinterpret_cast<uint4*>(dst_codes),
            reinterpret_cast<std::uint32_t*>(dst_scales), n, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void prepack_nvfp4_qpn_inplace(VoltaNvfp4Matrix& mat, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream) {
    if (mat.prepacked) { return; }
    if (mat.n % 32 != 0 || mat.k % 64 != 0) {
        throw std::invalid_argument("prepack_nvfp4_qpn_inplace: shape must be N%32==0, K%64==0");
    }
    const std::size_t code_bytes  = static_cast<std::size_t>(mat.n) * mat.k / 2;
    const std::size_t scale_bytes = static_cast<std::size_t>(mat.n) * mat.k / 16;
    if (scratch_bytes < code_bytes + scale_bytes) {
        throw std::invalid_argument("prepack_nvfp4_qpn_inplace: scratch buffer too small");
    }
    auto* packed_codes        = static_cast<uint4*>(scratch);
    auto* packed_scales       = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch) + code_bytes);
    const std::int64_t tuples = static_cast<std::int64_t>(mat.n / 32) * (mat.k / 64) * 32;
    prepack_qpn_k64_kernel<false><<<static_cast<int>((tuples + 255) / 256), 256, 0, stream>>>(
        mat.codes, mat.scales, packed_codes, packed_scales, mat.n, mat.k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint8_t*>(mat.codes), packed_codes, code_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<std::uint8_t*>(mat.scales), packed_scales, scale_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    mat.prepacked = true;
}
void prepack_nvfp4_qpn_stacked(const VoltaNvfp4Matrix* src_mats, int count, std::uint8_t* dst_codes,
                               std::uint8_t* dst_scales, VoltaNvfp4Matrix& out_mat,
                               cudaStream_t stream) {
    if (count <= 0) { throw std::invalid_argument("prepack_nvfp4_qpn_stacked: empty list"); }
    const int k = src_mats[0].k;
    int total_n = 0;
    std::size_t c_off = 0;
    std::size_t s_off = 0;
    for (int i = 0; i < count; ++i) {
        const auto& m = src_mats[i];
        if (m.k != k || m.n % 32 != 0 || m.k % 64 != 0) {
            throw std::invalid_argument("prepack_nvfp4_qpn_stacked: incompatible shapes");
        }
        auto* pc = reinterpret_cast<uint4*>(dst_codes + c_off);
        auto* ps = reinterpret_cast<std::uint32_t*>(dst_scales + s_off);
        const std::int64_t tuples = static_cast<std::int64_t>(m.n / 32) * (m.k / 64) * 32;
        prepack_qpn_k64_kernel<false><<<static_cast<int>((tuples + 255) / 256), 256, 0, stream>>>(
            m.codes, m.scales, pc, ps, m.n, m.k);
        CUDA_CHECK(cudaGetLastError());
        c_off += static_cast<std::size_t>(m.n) * m.k / 2;
        s_off += static_cast<std::size_t>(m.n) * m.k / 16;
        total_n += m.n;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out_mat.codes              = dst_codes;
    out_mat.scales             = dst_scales;
    out_mat.inv_weight_divisor = src_mats[0].inv_weight_divisor;
    out_mat.n                  = total_n;
    out_mat.k                  = k;
    out_mat.prepacked          = true;
}
void nvfp4_dequant_qpn64_to_fp16(const VoltaNvfp4Matrix& weight, half* w_f16_dst, int row_step,
                                 int tile_begin, int n_rows, cudaStream_t stream) {
    const auto* c_u4   = reinterpret_cast<const uint4*>(weight.codes);
    const auto* s_u32  = reinterpret_cast<const std::uint32_t*>(weight.scales);
    const int chunks64 = weight.k / 64;
    if (row_step == 1) {
        dequant_nvfp4_qpn64_4w_to_fp16<<<dim3((chunks64 + 3) / 4, n_rows / 32), 128, 0, stream>>>(
            c_u4, s_u32, tile_begin, n_rows, weight.k, weight.inv_weight_divisor,
            reinterpret_cast<half*>(w_f16_dst));
    } else {
        dequant_nvfp4_qpn64_slice_to_fp16<<<dim3(chunks64, n_rows / 32), 32, 0, stream>>>(
            c_u4, s_u32, tile_begin, n_rows, weight.k, weight.inv_weight_divisor,
            reinterpret_cast<half*>(w_f16_dst), row_step, 0);
    }
    CUDA_CHECK(cudaGetLastError());
}
void nvfp4_dequant_interleaved_gate_up_to_fp16(const VoltaNvfp4Matrix& gate_up_weight, half* w_f16_dst,
                                               cudaStream_t stream) {
    const int inter      = gate_up_weight.n / 2;
    const int half_tiles = inter / 32;
    const int chunks64   = gate_up_weight.k / 64;
    const auto* c_u4     = reinterpret_cast<const uint4*>(gate_up_weight.codes);
    const auto* s_u32    = reinterpret_cast<const std::uint32_t*>(gate_up_weight.scales);
    auto* dst            = reinterpret_cast<half*>(w_f16_dst);
    dequant_nvfp4_qpn64_4w_interleaved_gu_to_fp16<<<dim3((chunks64 + 3) / 4, half_tiles), 128, 0,
                                                    stream>>>(
        c_u4, s_u32, inter, gate_up_weight.k, gate_up_weight.inv_weight_divisor, dst);
    CUDA_CHECK(cudaGetLastError());
}
void volta_nvfp4_prefill_gemm(const half* x_f16, const VoltaNvfp4Matrix& weight, half* out_f16,
                                    int m, cudaStream_t stream) {
    if (!weight.prepacked || (weight.n % 128) != 0 || (weight.k % 64) != 0) {
        throw std::invalid_argument("volta_nvfp4_prefill_gemm: shape must be N%128==0, K%64==0");
    }
    const int m_blocks = (m + 127) / 128;
    const int n_blocks = weight.n / 128;
    volta_w4a16_qpn64_prefill_gemm_kernel<<<m_blocks * n_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(weight.codes),
        reinterpret_cast<const std::uint32_t*>(weight.scales), weight.inv_weight_divisor, x_f16,
        out_f16, m, weight.n, weight.k);
    CUDA_CHECK(cudaGetLastError());
}

void volta_nvfp4_prefill_swiglu(const half* x_f16, const VoltaNvfp4Matrix& gate_up_weight,
                                      half* h_out_f16, float* inv_sh, int m, cudaStream_t stream) {
    const int inter = gate_up_weight.n / 2;
    if (!gate_up_weight.prepacked || (inter % 64) != 0 || (gate_up_weight.k % 64) != 0) {
        throw std::invalid_argument("volta_nvfp4_prefill_swiglu: invalid shape");
    }
    const int m_blocks = (m + 127) / 128;
    const int i_blocks = inter / 64;
    volta_w4a16_qpn64_prefill_swiglu_kernel<<<m_blocks * i_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate_up_weight.codes),
        reinterpret_cast<const std::uint32_t*>(gate_up_weight.scales),
        gate_up_weight.inv_weight_divisor, x_f16, h_out_f16, m, inter, gate_up_weight.k);
    fill_ones_f32_kernel<<<(m + 255) / 256, 256, 0, stream>>>(inv_sh, m);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::models::muse_glimmer::volta
