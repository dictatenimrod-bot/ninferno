#pragma once

// Fused dequant(q4_g64_fp16) -> FP16 tensor-core GEMM -> SwiGLU prototype for Volta (sm_70).
//
// Weight is the native artifact plane (no repack): code_bytes = elements/2 with two signed
// two's-complement nibbles per byte, scale_bytes = elements/64*2 with one FP16 scale per group of
// 64 K values; both planes are row-major [n][k/2] / [n][k/64] (expert_layout.h:74-77,95-96) and
// the plane origins are 256-byte aligned. A nibble decodes as ((n ^ 8) - 8) * d. Gate rows are
// [0, rows/2) and their up partners are [rows/2, rows) -- the folded layout every q4 SwiGLU route
// uses (q4a8_linear_swiglu.cu:17-20).
//
// The MMA is the sm_70 shape the rest of the fork uses -- mma.sync.aligned.m8n8k4.row.col with
// f32 accumulate -- and the fragment maps are imported from the oracle-checked volta_mma.cuh.
// No ldmatrix / cp.async / m16n8k8, so this compiles for sm_70 alone.
//
// Key constants mirrored from the reference implementation (anyei/llamacpp-v100,
// docs/mmsmt-implementation.md:46-65):
//   - bias trick: __byte_perm(code, 0x64006400, sel) builds {1024+b0, 1024+b1} in FP16;
//     subtracting 1032.0 (0x64086408) yields the signed code exactly (no int->float path).
//   - two accumulator chains per product (kNumAcc=2), round-robin per 8-K MMA step, so
//     consecutive mma.sync instructions do not serialize on one accumulator.
//   - d == 0 guard: a degenerate scale must not let a NaN reach the output. q4_g64 is symmetric
//     (no dmin/d fold), so this guards the scale itself: zero and non-finite scales decode to
//     exact zero. The reference's NaN came from an unguarded dmin/d on all-zero blocks.
//
// Geometry: one warp = 32 tokens (A's M axis) x 8 output rows of the gate half (B's N axis) plus
// their 8 up partners. A CTA is 4 warps / 32 output rows, matching the fork's Volta split
// convention (volta_mma_splits.h:18-19). Each lane decodes up to 8 K values for one gate row and
// its up row, then floods both B fragments to consumer lanes with __shfl_sync; no shared memory.

#include "core/arena.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

struct VoltaFusedG64Cfg {
    static constexpr int kGroupK    = 64; // one FP16 scale per 64 K values
    static constexpr int kCodeBytes = kGroupK / 2; // 32 code bytes per group/row
    static constexpr int kMmaK      = 8;  // one byte = 8 nibbles = 2 MMA slices
    static constexpr int kNumAcc    = 2;  // double accumulator chain
};

// Eight adjacent-K nibbles of one weight row -> four FP16 pairs holding the exact integers
// [-8,7]. Byte_perm selects are copied from the fork's tested Q4MmaDecodeAtom::decode_eight_f16
// (ops/linear/q4/q4_rowsplit_storage.cuh:73-90), the same bias trick as the reference.
__device__ __forceinline__ void volta_g64_decode_eight(std::uint32_t word, half2 (&out)[4]) {
    constexpr std::uint32_t kBias  = 0x64086408u; // fp16 1032.0 in both halves
    constexpr std::uint32_t kMagic = 0x64006400u; // fp16 1024.0 in both halves
    word ^= 0x88888888u;                            // two's complement nibble -> [0,15]
    const std::uint32_t lo   = word & 0x0f0f0f0fu;
    const std::uint32_t hi   = (word >> 4) & 0x0f0f0f0fu;
    const std::uint32_t even = __byte_perm(lo, hi, 0x5140);
    const std::uint32_t odd  = __byte_perm(lo, hi, 0x7362);
    const std::uint32_t biased[4] = {
        __byte_perm(even, kMagic, 0x7150), __byte_perm(even, kMagic, 0x7372),
        __byte_perm(odd, kMagic, 0x7150),  __byte_perm(odd, kMagic, 0x7372)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = __hsub2(*reinterpret_cast<const half2*>(&biased[i]),
                         *reinterpret_cast<const half2*>(&kBias));
    }
}

// d == 0 / non-finite guard. A zero or NaN/Inf FP16 scale collapses the whole group to exact
// zero instead of poisoning the accumulator. Returns a broadcast half2 multiplier.
__device__ __forceinline__ half2 volta_g64_scale_guard(std::uint16_t bits) {
    const bool finite_nonzero = (bits & 0x7fffu) != 0u && ((bits >> 10) & 0x1fu) != 0x1fu;
    return finite_nonzero ? __half2half2(__ushort_as_half(bits)) : __float2half2_rn(0.0f);
}

// act is a pre-transposed FP16 [t][k] plane (k contiguous), produced by the host wrapper. The A
// fragment of m8n8k4.row is tile<32,4,half2,I_MAJOR>: lane owns row `lane` and four half2's
// covering k = k0 .. k0+7 (volta_mma.cuh:29-31,62-69).
__device__ __forceinline__ void volta_g64_load_a(half2 (&a)[4], const __half* __restrict__ act,
                                                  int row, int k0, int k, int t) {
    if (row >= t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { a[i] = __float2half2_rn(0.0f); }
        return;
    }
    const __half* p = act + static_cast<std::size_t>(row) * k + k0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { a[i] = *reinterpret_cast<const half2*>(p + 2 * i); }
}

// out[token][n] = silu(sum_k W_gate[n][k] * act[token][k]) * sum_k W_up[n][k] * act[token][k].
// `out` is BF16 with out.ne[0] = rows/2 and row-major token order, i.e.
// out[token * out_rows + n] -- the same storage silu_mul's gate/up slices use.
__global__ __launch_bounds__(128, 1) void volta_fused_dequant_g64_kernel(
    const __half* __restrict__ act, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    int rows, int k, int tokens) {
    constexpr int kGroupK    = VoltaFusedG64Cfg::kGroupK;
    constexpr int kCodeBytes = VoltaFusedG64Cfg::kCodeBytes;
    constexpr int kMmaK      = VoltaFusedG64Cfg::kMmaK;
    constexpr int kNumAcc    = VoltaFusedG64Cfg::kNumAcc;

    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int out_rows = rows / 2;
    const int t0       = blockIdx.x * 32;                 // tokens of this warp tile
    const int n0       = blockIdx.y * 32 + warp * 8;      // output rows of this warp tile
    const int groups   = k / kGroupK;
    const int code_stride  = k / 2;                       // code bytes per weight row
    const int scale_stride = groups;                      // FP16 scales per weight row

    // acc[0] = gate product, acc[1] = up product; each has two independent chains.
    float acc[2][kNumAcc][8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c = 0; c < kNumAcc; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[h][c][i] = 0.0f; }
        }
    }
    int phase = 0;

    // B fragment (volta_mma.cuh:34-38,71-76): consumer lane L needs weight row
    //   n = (L/16)*4 + (L%4)
    // inside its 8-row tile. Producer lanes 0..7 decode rows n0..n0+7 (gate) and their up
    // partners; every consumer reads the matching producer's four half2 registers. This is the
    // reference's owner-lane gather, in registers (src = (lane&0xC)+(n&3)+((n&4)<<2)).
    const int producer = ((lane >> 4) * 4) + (lane & 3);

    for (int g = 0; g < groups; ++g) {
        for (int k8 = 0; k8 < kGroupK; k8 += kMmaK) {
            half2 bg[4], bu[4];
            if (lane < 8) {
                const int n = n0 + lane;
                const std::uint32_t wg =
                    *reinterpret_cast<const std::uint32_t*>(codes + static_cast<std::size_t>(n) * code_stride
                                                             + static_cast<std::size_t>(g) * kCodeBytes
                                                             + k8 / 2);
                const std::uint32_t wu =
                    *reinterpret_cast<const std::uint32_t*>(codes + static_cast<std::size_t>(n + out_rows) * code_stride
                                                             + static_cast<std::size_t>(g) * kCodeBytes
                                                             + k8 / 2);
                const std::uint16_t sg =
                    *reinterpret_cast<const std::uint16_t*>(scales + (static_cast<std::size_t>(n) * scale_stride + g) * 2);
                const std::uint16_t su =
                    *reinterpret_cast<const std::uint16_t*>(scales + (static_cast<std::size_t>(n + out_rows) * scale_stride + g) * 2);
                volta_g64_decode_eight(wg, bg);
                volta_g64_decode_eight(wu, bu);
                const half2 s2g = volta_g64_scale_guard(sg);
                const half2 s2u = volta_g64_scale_guard(su);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bg[i] = __hmul2(bg[i], s2g);
                    bu[i] = __hmul2(bu[i], s2u);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bg[i] = __float2half2_rn(0.0f);
                    bu[i] = __float2half2_rn(0.0f);
                }
            }
            half2 b_gate[4], b_up[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                b_gate[i] = __shfl_sync(0xffffffffu, bg[i], producer, 32);
                b_up[i]   = __shfl_sync(0xffffffffu, bu[i], producer, 32);
            }

            half2 a[4];
            volta_g64_load_a(a, act, t0 + lane, g * kGroupK + k8, k, tokens);
            // Two independent chains: swap every 8-K step so back-to-back mma.sync writes do not
            // depend on each other. volta_mma_qk issues two mma.sync on one accumulator
            // (k = k0..k0+3 and k0+4..k0+7).
            const int chain = phase & (kNumAcc - 1);
            volta_mma_qk(acc[0][chain], a, b_gate);
            volta_mma_qk(acc[1][chain], a, b_up);
            ++phase;
        }
    }

    // D fragment tile<32,8,float,I_MAJOR> (volta_mma.cuh:40-48, used identically by
    // nvfp4_volta_mma_gemm.cuh:197-209): row_t is the token, n0+col_n the output weight row.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = volta_d_get_i(i);
        const int ncol  = volta_d_get_j(i);
        if (t0 + token < tokens && n0 + ncol < out_rows) {
            const float gate = acc[0][0][i] + acc[0][1][i];
            const float up   = acc[1][0][i] + acc[1][1][i];
            const float silu = gate / (1.0f + expf(-gate));
            out[static_cast<std::size_t>(t0 + token) * out_rows + (n0 + ncol)] =
                __float2bfloat16_rn(silu * up);
        }
    }
}

#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

// Host API (volta_fused_dequant_g64.cu). Signature is a drop-in for the Q4 gate/up prefill GEMM
// call detail::q4_linear_swiglu_dispatch in ops/wrapper/linear_swiglu.cpp; it produces the final
// SwiGLU `out` and consumes the native (unpacked) q4_g64_fp16 planes directly.
// NINFER_STRATA_FUSED_GEMM=1 enables it; default 0 keeps every existing route untouched.
[[nodiscard]] bool volta_fused_dequant_g64_enabled() noexcept;
[[nodiscard]] std::size_t volta_fused_dequant_g64_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                                   std::int32_t tokens) noexcept;
bool volta_fused_dequant_g64_supported(const Weight& gate_up, std::int32_t tokens) noexcept;
void volta_fused_dequant_g64_swiglu_launch(const Tensor& x, const Weight& gate_up, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops::detail
