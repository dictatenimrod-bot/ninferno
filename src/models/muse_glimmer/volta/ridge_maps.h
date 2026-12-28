#pragma once

// Ridge-fill map loading and scatter for Muse Glimmer (after RidgeFill,
// arXiv 2611.09709), in ninferno's own KV layout. The map file format is the
// one upstream (vr-dense tools/ridge/pack_maps.py) writes:
//
//   magic int32 0x31474452, count int32, then per split:
//     split int32, w [layers-split][kOut][d] FP16,
//     sb [layers-split][2][kOut] FP32 (scale, then bias).
//
// kOut is the global K+V width (2 * global KV heads * head_dim). A rank owns a
// contiguous range of KV heads, so load_ridge_maps extracts only this rank's
// rows: w becomes [layers-split][rank_kout][d] and sb [layers-split][2][
// rank_kout], in per-local-head order (the head's K rows, then its V rows).
// This is the generic half of the feature: d, kOut, layers, head_dim and the
// head range are parameters, not Muse constants. The kernels (ridge_fill.cu)
// and the GEMM that produces `pred` live with the caller.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <filesystem>
#include <string>

namespace ninfer::models::muse_glimmer::volta {

struct RidgeMaps {
    int split = 0;   // first predicted layer
    int d = 0;       // hidden width the maps read
    int kout = 0;    // global K+V width of the file
    int layers = 0;  // total layers of the model
    int kv_heads = 0;   // this rank's KV heads
    int head_dim = 0;
    __half* w = nullptr;  // [layers - split][rank_kout][d], device
    float* sb = nullptr;  // [layers - split][2][rank_kout], device
    std::size_t w_bytes = 0, sb_bytes = 0;

    [[nodiscard]] int rank_kout() const noexcept { return 2 * kv_heads * head_dim; }
    [[nodiscard]] int predicted() const noexcept { return layers - split; }
    // Layer l's map slab (l >= split).
    [[nodiscard]] const __half* w_layer(int l) const noexcept {
        return w + std::size_t(l - split) * std::size_t(rank_kout()) * std::size_t(d);
    }
    [[nodiscard]] const float* sb_layer(int l) const noexcept {
        return sb + std::size_t(l - split) * 2 * std::size_t(rank_kout());
    }
};

// Loads `split` (0 = the file's first entry) from `path`, sliced to the KV
// heads [kv_head_begin, kv_head_begin + kv_heads). Returns false and sets
// `error` on any format or CUDA problem. Frees any previous contents of `out`.
bool load_ridge_maps(const std::filesystem::path& path, int split, int d, int kout, int layers,
                     int head_dim, int kv_head_begin, int kv_heads, RidgeMaps& out,
                     std::string& error);

void free_ridge_maps(RidgeMaps& m);

// pred [tokens][rank_kout] FP32 (per local head: K rows, then V rows) into
// qkvg [tokens][qkvg_rows] FP32 at the K slot (query_heads + kh) and the V
// slot (query_heads + kv_heads + kh), applying scale/bias from sb. Only the
// K/V slots are written; the caller zeroes qkvg first.
void ridge_scatter_kv_f32(const float* pred, const float* scale, const float* bias, int tokens,
                          int query_heads, int kv_heads, int head_dim, float* qkvg,
                          int qkvg_rows, cudaStream_t stream);

// Capture side: qkvg [tokens][qkvg_rows] FP32 -> y [tokens][2*kv_heads*head_dim]
// FP32 in kind-major order (all K heads, then all V heads), for Gram sums.
void ridge_extract_kv(const float* qkvg, int tokens, int query_heads, int kv_heads, int head_dim,
                      int qkvg_rows, float* y, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::volta
