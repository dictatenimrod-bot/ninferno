// FMM-2 prefill for Muse Glimmer's full-attention NoPE layers (the pages variant of
// ddominet/volta-revival-dense's nope_fmm_volta.cu, SIMT instead of its HMMA kernel).
//
// A prefill piece's queries split [0, first + tokens) into two parts:
//   * pages below `indexed_end` (a multiple of 64): far-field, approximated per page by the
//     second-order cumulant of its keys, log n + scale*(q.mu) + 0.5*scale^2*(q^2.var) -> mean V,
//     using the page statistics built at KV write time (fmm_sum, fmm_sum2, fmm_vmean);
//   * the local tail [indexed_end, first + tokens): exact causal softmax over F16 rows
//     dequantized from the cache or the quantized planes.
// The output is the normalized attention (pre-gate), exactly what gguf::flash_attention
// writes, so the executor's gate_rows runs unchanged after it. Gated by
// NINFER_MUSE_FMM_PREFILL (default off); pieces with first < NINFER_MUSE_FMM_MIN_POS
// (default 8192) stay dense.

#include "models/muse_glimmer/kernels.h"

#include "core/pdl_arch.cuh"
#include "ops/kv_cache/row128_codec.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::models::muse_glimmer::kernels {
namespace {

constexpr int kD = 128;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); }
    return v;
}

__device__ __forceinline__ const std::uint8_t* row_codes(const KvPlaneView& p, int sequence,
                                                         int head, int slot) {
    return p.codes + sequence * p.code_seq + head * p.code_head + std::int64_t(slot) * p.code_row;
}
__device__ __forceinline__ const std::uint8_t* row_scales(const KvPlaneView& p, int sequence,
                                                          int head, int slot) {
    return p.scales + sequence * p.scale_seq + head * p.scale_head +
           std::int64_t(slot) * p.scale_row;
}

// One (row, head) block of 128 threads: a local region's K or V row from the F16 cache or a
// quantized plane into the planar F16 workspace, [local_len][kv_heads][D].
__global__ void fmm_dequant_local_f16_kernel(const __half* src, std::int64_t seq_stride,
                                             std::int64_t head_stride, int sequence, int first,
                                             __half* dst, int kv_heads) {
    ninfer::pdl::arch_enter_glue();
    const int row  = first + blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int planar = blockIdx.x;
    dst[(std::int64_t(planar) * kv_heads + head) * kD + d] =
        src[std::int64_t(sequence) * seq_stride + std::int64_t(head) * head_stride +
            std::int64_t(row) * kD + d];
}

template <KvCoding C>
__global__ void fmm_dequant_local_plane_kernel(const KvPlaneView plane, int sequence, int first,
                                               __half* dst, int kv_heads) {
    ninfer::pdl::arch_enter_glue();
    const int row  = first + blockIdx.x, head = blockIdx.y, chunk = threadIdx.x >> 3, j = threadIdx.x & 7;
    const uint4 word = ops::kv128::chunk_word<C>(row_codes(plane, sequence, head, row),
                                                 row_scales(plane, sequence, head, row), chunk);
    dst[(std::int64_t(blockIdx.x) * kv_heads + head) * kD + 8 * chunk + j] =
        reinterpret_cast<const __half*>(&word)[j];
}

// One (token, kv head) block of 128 threads = 4 warps, each warp owning 4 query heads
// (the group per KV head must be a multiple of 4). A warp reads each local key, value and
// page statistic once for its 4 heads and reduces with shuffles; the local tail [indexed_end,
// first + tokens) is exact causal softmax, the pages below indexed_end are the cumulant
// far-field. `local` rows start at `indexed_end`.
__global__ void fmm_prefill_kernel(const float* q, const std::int32_t* positions, int tokens,
                                   int query_heads, int kv_heads, int first, int indexed_end,
                                   float scale, float var_gain, int sequence, const float* page_sum,
                                   const float* page_sum2, const float* page_vmean, int pages,
                                   const __half* local_k, const __half* local_v, float* out) {
    ninfer::pdl::arch_enter_glue();
    const int token   = blockIdx.x, kv_head = blockIdx.y;
    const int warp    = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group   = query_heads / kv_heads;
    const int per_warp = group >> 2; // query heads per warp
    const int qh0     = kv_head * group + warp * per_warp;
    const int d0      = lane * 4;
    float qv[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qv[h][j] = (h < per_warp) ? q[(std::int64_t(token) * query_heads + qh0 + h) * kD + d0 + j]
                                      : 0.0f;
        }
    }
    float acc[4][4] = {};
    float m[4], l[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) { m[h] = -1.0e30f; l[h] = 0.0f; }
    const auto feed = [&](int h, float score, const float* v) {
        if (score > m[h]) {
            const float r = expf(m[h] - score);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { acc[h][j] *= r; }
            l[h] *= r;
            m[h] = score;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { acc[h][j] += v[j]; }
            l[h] += 1.0f;
        } else {
            const float w = expf(score - m[h]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { acc[h][j] += w * v[j]; }
            l[h] += w;
        }
    };
    // Exact local tail [indexed_end, first + tokens), causal.
    const int max_slot = positions[token];
    const int end      = first + tokens;
    for (int slot = indexed_end; slot < end && slot <= max_slot; ++slot) {
        const __half* k = local_k + (std::int64_t(slot - indexed_end) * kv_heads + kv_head) * kD + d0;
        const __half* v = local_v + (std::int64_t(slot - indexed_end) * kv_heads + kv_head) * kD + d0;
        float kf[4], vf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { kf[j] = __half2float(k[j]); vf[j] = __half2float(v[j]); }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h >= per_warp) { break; }
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { dot += qv[h][j] * kf[j]; }
            feed(h, warp_sum(dot) * scale, vf);
        }
    }
    // Far-field: one cumulant term per indexed 64-token page.
    const int n_pages = indexed_end / 64;
    const std::int64_t stats_head = (std::int64_t(sequence) * kv_heads + kv_head) * pages;
    for (int page = 0; page < n_pages; ++page) {
        const std::int64_t at = (stats_head + page) * kD + d0;
        float mu[4], var[4], vm[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mu[j]  = page_sum[at + j] / 64.0f;
            var[j] = fmaxf(0.0f, page_sum2[at + j] / 64.0f - mu[j] * mu[j]);
            vm[j]  = page_vmean[at + j] / 64.0f;
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h >= per_warp) { break; }
            float qmu = 0.0f, q2v = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                qmu += qv[h][j] * mu[j];
                q2v += qv[h][j] * qv[h][j] * var[j];
            }
            const float score = logf(64.0f) + scale * warp_sum(qmu) +
                                0.5f * scale * scale * var_gain * warp_sum(q2v);
            feed(h, score, vm);
        }
    }
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h >= per_warp) { break; }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[(std::int64_t(token) * query_heads + qh0 + h) * kD + d0 + j] =
                l[h] > 0.0f ? acc[h][j] / l[h] : 0.0f;
        }
    }
}

void check_fmm(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("muse_glimmer fmm_prefill: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

} // namespace

bool fmm_prefill_enabled() {
    if (const char* text = std::getenv("NINFER_MUSE_FMM_PREFILL")) {
        if (text[0] == '\0') { return false; }
        const std::string v(text);
        return v != "0" && v != "off" && v != "false" && v != "OFF" && v != "FALSE";
    }
    return false;
}

int fmm_prefill_local_tail() {
    if (const char* text = std::getenv("NINFER_MUSE_FMM_LOCAL")) {
        char* end = nullptr;
        const long v = std::strtol(text, &end, 10);
        if (end != text && v >= 64 && v % 64 == 0) { return int(v); }
    }
    return 1024;
}

int fmm_prefill_min_pos() {
    if (const char* text = std::getenv("NINFER_MUSE_FMM_MIN_POS")) {
        char* end = nullptr;
        const long v = std::strtol(text, &end, 10);
        if (end != text && v >= 0) { return int(v); }
    }
    return 8192;
}

float fmm_prefill_var_gain() {
    if (const char* text = std::getenv("NINFER_MUSE_FMM_VAR")) {
        char* end = nullptr;
        const float v = std::strtof(text, &end);
        if (end != text && v >= 0.0f) { return v; }
    }
    return 1.0f;
}

void fmm_prefill(const FmmPrefillArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.query_heads <= 0 || args.kv_heads <= 0 || args.q == nullptr ||
        args.positions == nullptr || args.out == nullptr || args.indexed_end <= 0 ||
        args.indexed_end % 64 != 0 || args.local_k == nullptr || args.local_v == nullptr ||
        args.page_sum == nullptr || args.page_sum2 == nullptr || args.page_vmean == nullptr ||
        args.pages <= 0 || args.first + args.tokens <= args.indexed_end) {
        throw std::invalid_argument("muse_glimmer fmm_prefill: invalid args");
    }
    const int local_len = args.first + args.tokens - args.indexed_end;
    const int heads     = args.kv_heads;
    if (!args.quantized) {
        if (args.k_cache == nullptr || args.v_cache == nullptr) {
            throw std::invalid_argument("muse_glimmer fmm_prefill: F16 source missing");
        }
        fmm_dequant_local_f16_kernel<<<dim3(local_len, heads), kD, 0, stream>>>(
            args.k_cache, args.seq_stride, args.head_stride, args.sequence, args.indexed_end,
            args.local_k, heads);
        fmm_dequant_local_f16_kernel<<<dim3(local_len, heads), kD, 0, stream>>>(
            args.v_cache, args.seq_stride, args.head_stride, args.sequence, args.indexed_end,
            args.local_v, heads);
    } else {
        const auto launch = [&](auto kernel) {
            kernel<<<dim3(local_len, heads), kD, 0, stream>>>(
                args.k_plane, args.sequence, args.indexed_end, args.local_k, heads);
            kernel<<<dim3(local_len, heads), kD, 0, stream>>>(
                args.v_plane, args.sequence, args.indexed_end, args.local_v, heads);
        };
        switch (args.k_plane.coding) {
        case KvCoding::Int8G64: launch(fmm_dequant_local_plane_kernel<KvCoding::Int8G64>); break;
        case KvCoding::Int4G32: launch(fmm_dequant_local_plane_kernel<KvCoding::Int4G32>); break;
        case KvCoding::Lloyd4: launch(fmm_dequant_local_plane_kernel<KvCoding::Lloyd4>); break;
        case KvCoding::Mxfp8: launch(fmm_dequant_local_plane_kernel<KvCoding::Mxfp8>); break;
        case KvCoding::Fp8Row: launch(fmm_dequant_local_plane_kernel<KvCoding::Fp8Row>); break;
        case KvCoding::Nvfp4G16: launch(fmm_dequant_local_plane_kernel<KvCoding::Nvfp4G16>); break;
        case KvCoding::Int4E8: launch(fmm_dequant_local_plane_kernel<KvCoding::Int4E8>); break;
        case KvCoding::RootE8: launch(fmm_dequant_local_plane_kernel<KvCoding::RootE8>); break;
        default:
            throw std::invalid_argument("muse_glimmer fmm_prefill: unsupported plane coding");
        }
    }
    check_fmm(cudaGetLastError(), "dequant local");
    if (args.query_heads % (args.kv_heads * 4) != 0) {
        throw std::invalid_argument("muse_glimmer fmm_prefill: query heads per KV head must be "
                                    "a multiple of 4");
    }
    fmm_prefill_kernel<<<dim3(args.tokens, args.kv_heads), 128, 0, stream>>>(
        args.q, args.positions, args.tokens, args.query_heads, args.kv_heads, args.first,
        args.indexed_end, args.scale, args.var_gain, args.sequence, args.page_sum, args.page_sum2,
        args.page_vmean, args.pages, args.local_k, args.local_v, args.out);
    check_fmm(cudaGetLastError(), "prefill");
}

} // namespace ninfer::models::muse_glimmer::kernels
