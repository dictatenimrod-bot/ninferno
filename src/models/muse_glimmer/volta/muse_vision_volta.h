#pragma once

// Muse Glimmer vision-tower Volta (sm_70) primitives, ported from the Apache-2.0 reference
// `muse_vision_volta.cu` (vr-dense `ninfer::ops::muse_glimmer`, declared in `muse_vision.h`).
// The kernels are the reference's own, byte-identical; no CUTLASS, no cuBLAS, no SIMT stand-in.
//
// What the reference pulled from outside and how it is adapted here:
//  - `gemm_fp16_nt_f32acc` / `gemm_fp16_nt_f32out` (cuBLAS `cublasGemmEx`) and
//    `run_muse_vision_tower` (a 50-layer driver built on those GEMMs plus the external
//    `nvfp4_dequant_qpn64_to_fp16`) are DROPPED: neither cuBLAS nor a vision-tower driver
//    exists in ninferno. Only the pure-CUDA kernels survive, exposed below as raw-pointer
//    host wrappers (mirroring the reference launch geometry) plus the host-side
//    `build_vision_window_schedule` (pure CPU, no device dependency).
//  - `MxFp8Weight` / `VisionLayerWeights` / `VisionTowerWeights` / `Nvfp4Matrix` are not
//    carried over: the wrappers take raw pointers and sizes, as in `osf_mlp_volta.h`.
//  - `VIS_CUDA_CHECK` / `VIS_CUBLAS_CHECK` are replaced by `CUDA_CHECK` from
//    `core/device_launch.h` (see `muse_vision_volta.cu`).
//
// Layouts (as in the reference):
//  - Activations are row-major [N, D] (FP16 or FP32), D = 1536 unless noted.
//  - `dequant_mxfp8_to_fp16`: codes uint8 [rows, cols] (E4M3FN), scales uint8 [rows, cols/32]
//    (UE8M0 per group of 32); output FP16 row-major [rows, cols].
//  - `vision_flash_attn_hmma`: Q/K/V/O are [N, 1536] FP16 (16 heads x head_dim 96);
//    `tiles` describe bidirectional segments of the windowed/full token order.
//  - `vision_layernorm_1536_*`: D is fixed at 1536 (256 threads x 6 values/thread).
//  - `vision_pixel_shuffle_2x2`: out [ (grid_h/2)*(grid_w/2), 4*D ] with
//    out[m, d*4 + k] = x[patch_k, d] for the 2x2 block (top-left, +1, +grid_w, +grid_w+1).
//  - `scatter_vision_embeddings_and_prenorm`: `vis_pos_dev[i]` is the residual row for
//    embedding `i`; `hidden` is the text hidden size (6656).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::muse_glimmer::volta {

// One FlashAttention segment for `vision_flash_attn_hmma`: KV rows [seg_start, seg_end) in
// the (windowed or full) token order, Q rows starting at `q_start` in steps of 64.
struct VisionAttnTile {
    int seg_start;
    int seg_end;
    int q_start;
};

// BF16 -> FP16 one-time load conversion.
void convert_bf16_to_fp16(const std::uint16_t* src, half* dst, std::size_t n, cudaStream_t stream);

// BF16 -> FP32 one-time load conversion.
void convert_bf16_to_fp32(const std::uint16_t* src, float* dst, std::size_t n, cudaStream_t stream);

// Coalesced MXFP8 (E4M3FN codes + UE8M0 scales, one scale per group of 32 columns) -> FP16.
void dequant_mxfp8_to_fp16(const std::uint8_t* codes, const std::uint8_t* scales, half* out_fp16,
                           int rows, int cols, cudaStream_t stream);

// In-place bilinear position-table addition onto FP16 `x` [grid_h*grid_w, D] (32x32 table,
// FP32 `pos_table` [1024, D]); reproduces HF's interpolation with heights/widths swapped.
void vision_add_pos_embed(half* x, const float* pos_table, int grid_h, int grid_w, int D,
                          cudaStream_t stream);

// Two-pass FP32 LayerNorm over rows of D = 1536, with FP32 weight/bias, reading FP16 rows
// and writing FP32 rows (reference: `vision_layernorm_1536_kernel<half, float>`).
void vision_layernorm_1536_f16_to_f32(const half* x, const float* w, const float* b, float* out,
                                      int N, float eps, cudaStream_t stream);

// Two-pass FP32 LayerNorm over rows of D = 1536, with FP32 weight/bias, reading FP32 rows
// and writing FP16 rows (reference: `vision_layernorm_1536_kernel<float, half>`).
void vision_layernorm_1536_f32_to_f16(const float* x, const float* w, const float* b, half* out,
                                      int N, float eps, cudaStream_t stream);

// Row permutation: dst[dst_row] = src[indices[dst_row]] for N rows of D elements.
void vision_permute_rows_f32(const float* src, float* dst, const std::int32_t* indices, int N,
                             int D, cudaStream_t stream);
void vision_permute_rows_f16(const half* src, half* dst, const std::int32_t* indices, int N, int D,
                             cudaStream_t stream);

// Fused QKV bias add + split of [N, 4608] into Q, K, V [N, 16, 96] plus exact axial 2D RoPE
// on Q and K. `pos_ids[2*t + 0] = w + 1`, `pos_ids[2*t + 1] = h + 1`.
void vision_qkv_bias_rope_split(const half* qkv, const float* qkv_bias,
                                const std::int32_t* pos_ids, half* Q, half* K, half* V, int N,
                                float rope_theta, cudaStream_t stream);

// Bidirectional FlashAttention-2 on Volta tensor cores (HMMA 16x16x16, Br=64, Bc=32) for
// 16 heads of head_dim 96: Q/K/V/O are [N, 1536] FP16. One 128-thread block per (tile, head).
void vision_flash_attn_hmma(const half* Q, const half* K, const half* V, half* O,
                            const VisionAttnTile* tiles, int num_tiles, int num_heads, float scale,
                            cudaStream_t stream);

// Exact FP32 delta + FP32 bias added in place into `residual` [total_elems] (column = idx % cols);
// each row's delta is multiplied by `row_unscale[row]` when non-null.
void vision_bias_residual_f32(float* residual, const float* delta, const float* bias,
                              const float* row_unscale, int total_elems, int cols,
                              cudaStream_t stream);

// Exact FP32 -> GELU -> per-row power-of-2 scaled FP16 for [N, cols]: adds `bias`, applies the
// exact Gaussian GELU, and writes `row_unscale[row]` (the reciprocal of the applied scale).
void vision_fc1_bias_gelu_pow2_f32_to_f16(const float* in_f32, const float* bias, half* out_f16,
                                          float* row_unscale, int N, int cols, cudaStream_t stream);

// In-place exact Gaussian GELU on FP16 `x` [total_elems] (column = idx % cols), with optional
// FP32 `bias` (nullptr = no bias).
void vision_bias_gelu(half* x, const float* bias, int total_elems, int cols, cudaStream_t stream);

// Exact 2x2 pixel shuffle: `x` [grid_h*grid_w, D] -> `out` [(grid_h/2)*(grid_w/2), 4*D].
void vision_pixel_shuffle_2x2(const half* x, half* out, int grid_h, int grid_w, int D,
                              cudaStream_t stream);

// Scaleless RMSNorm (eps) in place on FP16 `x` [N, D].
void vision_scaleless_rmsnorm(half* x, int N, int D, float eps, cudaStream_t stream);

// Scatter encoded vision embeddings [num_vis, hidden] into `residual_f32` [num_tokens, hidden]
// at `vis_pos_dev[i]` and recompute layer-0 pre-norm `x_scaled_f16` + `inv_sx` for those rows,
// with optional exact pow2 activation pre-scale.
void scatter_vision_embeddings_and_prenorm(const half* vis_embeds_dev,
                                           const std::int32_t* vis_pos_dev, int num_vis,
                                           const float* layer0_input_norm, float rms_eps,
                                           bool enable_prescale, float* residual_f32,
                                           half* x_scaled_f16, float* inv_sx, int hidden,
                                           cudaStream_t stream);

// Host-side schedule builder (pure CPU): window permutation (32x32 windows), reverse index,
// flipped+1 position ids [2*N] and FlashAttention tiles (window and full) for the grid.
void build_vision_window_schedule(int grid_h, int grid_w, std::vector<std::int32_t>& window_index,
                                  std::vector<std::int32_t>& reverse_index,
                                  std::vector<std::int32_t>& pos_ids_windowed,
                                  std::vector<VisionAttnTile>& window_tiles,
                                  std::vector<VisionAttnTile>& full_tiles);

} // namespace ninfer::models::muse_glimmer::volta
