#pragma once

// Online Subspace-Factored MLP (OSF-MLP) sketch / orthogonalization primitives for Volta
// (sm_70), ported from the Apache-2.0 reference `osf_mlp_volta.cu` (vr-dense
// `ninfer::ops::muse_glimmer`). The six kernels are the reference's own, byte-identical;
// no CUTLASS, no cuBLAS, no SIMT stand-in.
//
// What the reference pulled from outside and how it is adapted here:
//  - `gpu_tc_cholesky_qr_pass`, `osf_mlp_gate_up_swiglu` and `osf_mlp_down_proj` are DROPPED:
//    they are cuBLAS (`cublasGemmEx`/`cublasStrsm`/`cublasSsyrk`) and CUTLASS
//    (`cutlass_sm70_fp16_gemm`, `cutlass_sm70_fp16_interleaved_swiglu`) compositions, and
//    neither library exists in ninferno. Only the pure-CUDA kernels survive, exposed below as
//    raw-pointer host wrappers (mirroring the reference launch geometry) plus the workspace
//    sizing / arena binding that only needed `osf_init_omega_kernel`.
//  - `OsfMlpState` keeps the reference's fields, order and layout comments; it is the arena
//    the surviving bind fills. Its `b_f32`/`linv_*` planes serve the (dropped) CholeskyQR
//    passes, so a future native tensor-core replacement can reuse the same layout.
//
// Layouts (as in the reference):
//  - CountSketch input `x` is row-major [m, dim]; output `x_out` is row-major [m_out, dim].
//  - `Y`/`q` planes are [rows, h_dim] RowMajor == [h_dim, rows] ColMajor.
//  - `B`/`eye`/`linv` are ColMajor [r, r] (row-major storage indexed `j * r + i`).
//  - `osf_chol64_panel` factors one lower-triangular panel of at most 64 rows in place,
//    reading/writing `A[j * lda + tid]`; the caller supplies the panel pointer and `lda = r`.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {

struct OsfMlpState {
    void* arena       = nullptr;
    std::size_t bytes = 0;
    int max_m         = 0;
    int max_r         = 0;
    int h_dim         = 6656;

    half* omega_f16   = nullptr; // [max_r, h_dim] RowMajor == [h_dim, max_r] ColMajor
    half* x_sub_f16   = nullptr; // [kSubMax, max(h_dim, inter)] RowMajor (reused for H_sketch)
    half* s_sub_f16   = nullptr; // [kSubMax, max_r] RowMajor
    half* y_f16       = nullptr; // [max_r, h_dim] RowMajor == [h_dim, max_r] ColMajor
    half* q_f16       = nullptr; // [max_r, h_dim] RowMajor == [h_dim, max_r] ColMajor
    float* b_f32      = nullptr; // [max_r, max_r] ColMajor (Gram / Cholesky L)
    float* linv_f32   = nullptr; // [max_r, max_r] ColMajor (L^{-1})
    half* linv_f16    = nullptr; // [max_r, max_r] ColMajor (FP16 L^{-1} for Q = Y @ L^{-T})
    half* z_f16       = nullptr; // [max_m, max_r] RowMajor
};

// Deterministic Rademacher omega: `omega` [total] filled with +/-`scale` (SplitMix64 hash of
// the index). The reference launches 256 threads per block.
void osf_init_omega(half* omega, std::size_t total, float scale, cudaStream_t stream);

// Deterministic CountSketch of ALL `m` rows of `x` [m, dim] into `m_out` rows of `x_out`
// [m_out, dim]: each output row sums ~m/m_out strided input rows with +/-1 signs.
// `dim` must be a multiple of 8 (uint4 loads). One 256-thread block per output row.
void osf_count_sketch_rows(const half* x, half* x_out, int m, int m_out, int dim,
                           cudaStream_t stream);

// Normalize every column `c` of the [r, h_dim] RowMajor `Y` (stored as [h_dim, r] ColMajor)
// to unit L2 in place. `h_dim` must be even (half2 loads). One 256-thread block per column.
void osf_normalize_cols_f16(half* Y, int h_dim, int r, cudaStream_t stream);

// Fill `eye` [r, r] with the identity and add `eps` to the diagonal of `B` [r, r].
void osf_add_ridge_and_eye(float* B, float* eye, int r, float eps, cudaStream_t stream);

// In-place Cholesky factorization of one lower-triangular panel of `n` <= 64 rows of `A`
// (leading dimension `lda`, entry (row, col) at `A[col * lda + row]`). One 64-thread block.
void osf_chol64_panel(float* A, int lda, int n, cudaStream_t stream);

// Convert `src` [n] FP32 to `dst` [n] FP16, scaled by `scale` and clamped to +/-60000.
void osf_f32_to_f16_scaled(const float* src, half* dst, std::size_t n, float scale,
                           cudaStream_t stream);

// Bytes `osf_mlp_bind` needs in `device_buf` for the given caps (256-byte aligned planes).
[[nodiscard]] std::size_t osf_mlp_workspace_bytes(int max_m, int max_r, int h_dim = 6656,
                                                  int inter = 19968) noexcept;

// Carve the `OsfMlpState` planes out of `device_buf` (which must hold at least
// `osf_mlp_workspace_bytes(max_m, max_r, h_dim, inter)` bytes) and initialize `omega_f16`
// with scale `1 / sqrt(h_dim)` on `stream`.
void osf_mlp_bind(OsfMlpState& st, void* device_buf, int max_m, int max_r, int h_dim, int inter,
                  cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::volta
