#pragma once

// Ridge fill (after RidgeFill, arXiv 2611.09709): for prompt tokens far from the end, the layers
// from `split` on are not run. Linear maps fitted offline predict the keys and values those
// layers would have cached from the hidden state entering the split layer. The maps go straight
// to K and V (512 values) rather than to the layer's 6,656-wide input: a ridge fit is linear in
// its targets, so both give the same K and V, at 1/13 of the size and work.
//
// Ported from the Apache-2.0 reference `ridge_fill.cu` (vr-dense `ninfer::ops::muse_glimmer`;
// declarations in `ninfer/ops/muse_ridge.h`). The two kernels are the reference's own,
// byte-identical. No CUTLASS, no cuBLAS, no SIMT stand-in.
//
// Data requirement (kept as a caller contract, not in this file): the `scale`/`bias` planes and
// the `pred` matrix fed to `ridge_scatter_kv` come from an offline ridge fit, stored/fitted
// outside ninferno (upstream: `targets/muse_glimmer/muse_ridge_state.h`). These wrappers only
// move/scale the values; nothing here loads, fits, or validates the fitted maps. A caller must
// supply device planes of the fitted shapes and feed predictions in the fitted layout.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ninfer::models::muse_glimmer::volta {

// dst[r][c] = float(src[r * src_stride + src_offset + c]) for c < cols, r < rows.
// One 256-thread block per row; `dst` is dense [rows, cols].
void ridge_half_to_float(const half* src, int src_stride, int src_offset, int cols, int rows,
                         float* dst, cudaStream_t stream);

// qkvg[r * stride + offset + c] = pred[r][c] * scale[c] + bias[c] for c < cols, r < rows.
// `pred` is dense [rows, cols] FP16, `scale`/`bias` are FP32 [cols], `qkvg` is strided FP16.
// One 256-thread block per row.
void ridge_scatter_kv(const half* pred, const float* scale, const float* bias, int cols, int rows,
                      half* qkvg, int stride, int offset, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::volta
