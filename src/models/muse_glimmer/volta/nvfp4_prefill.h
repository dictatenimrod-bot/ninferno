#pragma once

// Native Volta (sm_70) fused W4A16 QPN-K64 NVFP4 prefill kernels for Muse Glimmer, ported from
// the Apache-2.0 reference `nvfp4_volta_linear.cu` (vr-dense, namespace `ninfer::ops::muse_glimmer`).
// No CUTLASS, no cuBLAS, no SIMT stand-in: the three kernels below are the reference's own.
//
//  - `prepack_qpn_k64_kernel` via `volta_nvfp4_prepack`: native BlockScaleK16M128x4 NVFP4
//    (what this repo stores) -> the QPN-K64 tensor-core layout the prefill kernels read.
//  - `volta_w4a16_qpn64_prefill_gemm_kernel` via `volta_nvfp4_prefill_gemm`: [M, K] x [K, N]
//    FP16 GEMM that decodes the 4-bit weights in registers and runs mma.sync.m8n8k4 (sm_70).
//  - `volta_w4a16_qpn64_prefill_swiglu_kernel` via `volta_nvfp4_prefill_swiglu`: the same GEMM
//    over a stacked [gate | up] matrix with a fused silu(gate) * up epilogue.
//
// QPN-K64 packed layout (the reference's index arithmetic, kept byte-identical):
//  - codes: uint4 (16 B) elements at (tile * chunks64 + chunk) * 64 + half * 32 + lane, with
//    tile = row / 32, chunk = the K/64 column chunk, half the low/high half of the two K16
//    group pairs a chunk holds, and the QPN lane permutation
//    row = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0).
//  - scales: one uint32 (the four E4M3 bytes of four consecutive K16 groups) at
//    tile * chunks64 * 32 + chunk * 32 + lane.
//  Both planes hold the same byte counts as the native ones: n * k / 2 code bytes, n * k / 16
//  scale bytes.
//
// Native input layout (what ninferno stores; see models/muse_glimmer/kernels.h `TokenRows` and
// ops/linear/nvfp4/nvfp4_codec.cuh `nvfp4_scale_byte`): codes are [N, K/2] row-major uint8 with
// the even k in the low nibble and the odd k in the high nibble; scales are K16M128x4 tiles of
// 512 B per (M128 block, K64 chunk), the byte of row r, K16 group g at
// (m_tile * chunks64 + g / 4) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + (g & 3).
//
// `inv_weight_divisor` is 1.0f / Weight.weight_scale_divisor, the alpha the A16 routes use
// (ops/linear/nvfp4/nvfp4_operands.h `nvfp4_a16_operands`). A stacked plane carrying one divisor
// per source (Weight.weight_divisors != nullptr with weight_divisor_rows < n) has no single
// divisor to fold into the kernels: pack and run it only through routes that read per-row
// divisors, or split it into per-source matrices first.
//
// The two mma.sync kernels are sm_70-only (guarded by __CUDA_ARCH__ == 700, as the reference's
// volta_mma.cuh and models/muse_glimmer/volta/dflash2.cu do); `volta_nvfp4_prepack` is portable.
// The host wrappers launch on the given stream and return before the work runs.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

// A QPN-K64 prepacked NVFP4 matrix: `codes`/`scales` hold the packed planes described above,
// `n` output rows, `k` input columns, `prepacked` true once the planes are in the QPN layout.
struct VoltaNvfp4Matrix {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    float inv_weight_divisor   = 1.0f; // 1.0f / Weight.weight_scale_divisor
    int n                      = 0;
    int k                      = 0;
    bool prepacked             = false;
};

// Bytes the packed planes occupy: n * k / 2 (codes) + n * k / 16 (scales), both exact for the
// shapes prepack accepts (N % 32 == 0, K % 64 == 0) and each a multiple of its destination
// element (16 B and 4 B). `volta_nvfp4_prepack` writes straight into the caller's destination
// buffers and needs no scratch of its own; this is the size to allocate for those two buffers
// (or to stage an in-place pack through).
[[nodiscard]] std::size_t volta_nvfp4_prepack_scratch_bytes(int n, int k);

// Pack one native matrix into the QPN-K64 layout. `native_codes` is the Weight's code plane
// (`Weight.qdata`: [N, K/2] uint8, even k in the low nibble), `native_scales` the Weight's scale
// plane (`Weight.scales`, at payload + scale_plane_offset: the K16M128x4 tiles). The destinations
// are written in full; they must not alias the sources (the kernel reads and writes in one pass),
// `dst_codes` must be 16-byte aligned and `dst_scales` 4-byte aligned. Asynchronous on `stream`.
void volta_nvfp4_prepack(const void* native_codes, const void* native_scales, void* dst_codes,
                         void* dst_scales, int n, int k, cudaStream_t stream);

// out_f16 [M, N] = x_f16 [M, K] * W^T for a prepacked matrix with N % 128 == 0 and K % 64 == 0.
// x_f16 and the weight planes must be 16-byte aligned; out_f16 4-byte aligned.
void volta_nvfp4_prefill_gemm(const half* x_f16, const VoltaNvfp4Matrix& w, half* out_f16, int m,
                              cudaStream_t stream);

// h_out_f16 [M, inter] = silu(x @ gate^T) * (x @ up^T) for one prepacked stacked matrix with
// n = 2 * inter, inter % 64 == 0 and K % 64 == 0: rows [0, inter) are the gate, rows
// [inter, 2 * inter) the up (the reference's stacked gate_up order; the executor's release-format
// JointProjection already stores gate first, so its single plane packs as-is). `inv_sh` [M] is
// filled with 1.0f (the fused kernel does not prescale; the down projection's own prescale pass
// does). Same alignment rules as `volta_nvfp4_prefill_gemm`.
void volta_nvfp4_prefill_swiglu(const half* x_f16, const VoltaNvfp4Matrix& gate_up,
                                half* h_out_f16, float* inv_sh, int m, cudaStream_t stream);

// The reference's own prepack/dequant host helpers (pure CUDA, no CUTLASS/cuBLAS), kept because
// the executor still needs them for native-plane weights and for FP16 staging buffers.

// Pack one matrix in place: the QPN planes are written into `scratch`
// (`volta_nvfp4_prepack_scratch_bytes(n, k)` bytes of device memory), then copied back over the
// matrix's own code/scale planes and `prepacked` is set. Synchronous on `stream` (the copy-back
// must finish before the matrix is reused); `mat` must be N%32==0, K%64==0.
void prepack_nvfp4_qpn_inplace(VoltaNvfp4Matrix& mat, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream);

// Pack several same-K matrices into one contiguous QPN-K64 plane (gate+up stacking): each source
// is packed into `dst_codes`/`dst_scales` back to back, `out_mat` describes the concatenated
// result (its `inv_weight_divisor` is the first source's). Synchronous on `stream`.
void prepack_nvfp4_qpn_stacked(const VoltaNvfp4Matrix* src_mats, int count, std::uint8_t* dst_codes,
                               std::uint8_t* dst_scales, VoltaNvfp4Matrix& out_mat,
                               cudaStream_t stream);

// Dequantize a prepacked matrix's QPN-K64 planes into a plain FP16 [n_rows, k] row-major buffer
// covering rows [tile_begin * 32, tile_begin * 32 + n_rows). `row_step` == 1 writes the rows
// densely; any other value uses the strided-write variant (destination row = source row *
// row_step).
void nvfp4_dequant_qpn64_to_fp16(const VoltaNvfp4Matrix& weight, half* w_f16_dst, int row_step,
                                 int tile_begin, int n_rows, cudaStream_t stream);

// Dequantize a prepacked stacked gate+up matrix into an interleaved FP16 [2 * inter, k] buffer
// (gate row r -> 2r, up row r -> 2r+1), the layout the interleaved SwiGLU epilogues expect.
void nvfp4_dequant_interleaved_gate_up_to_fp16(const VoltaNvfp4Matrix& gate_up_weight,
                                               half* w_f16_dst, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::volta