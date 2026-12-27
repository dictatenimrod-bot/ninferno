#include "models/muse_glimmer/fmm/adapter.h"

#include <algorithm>
#include <cstdlib>

namespace ninfer::models::muse_glimmer::fmm_adapter {
namespace {

__global__ void shadow_write_kernel(const __half* src_k, const __half* src_v,
                                    std::int64_t head_stride, int first, int tokens, int kv_heads,
                                    __half* shadow_k, __half* shadow_v) {
    const int pos  = first + int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int d    = int(threadIdx.x) * 2; // 128 dims, 2 per thread (half2: 4-byte aligned)
    const __half* sk = src_k + std::int64_t(head) * head_stride + std::int64_t(pos) * kHeadDim + d;
    const __half* sv = src_v + std::int64_t(head) * head_stride + std::int64_t(pos) * kHeadDim + d;
    __half* dk      = shadow_k + (std::int64_t(pos) * kv_heads + head) * kHeadDim + d;
    __half* dv      = shadow_v + (std::int64_t(pos) * kv_heads + head) * kHeadDim + d;
    *reinterpret_cast<half2*>(dk) = *reinterpret_cast<const half2*>(sk);
    *reinterpret_cast<half2*>(dv) = *reinterpret_cast<const half2*>(sv);
}

__global__ void build_full_q_kernel(const float* q, int tokens, int query_heads,
                                    int query_head_base, __half* q_full) {
    const int tok  = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int d    = int(threadIdx.x); // one dim per thread
    q_full[(std::int64_t(tok) * kQHeads + query_head_base + head) * kHeadDim + d] =
        __float2half(q[(std::int64_t(tok) * query_heads + head) * kHeadDim + d]);
}

__global__ void build_full_gate_kernel(const float* qkvg, int tokens, int qkvg_rows,
                                       int gate_offset, int query_heads, int query_head_base,
                                       __half* qkvg_full) {
    const int tok  = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int d    = int(threadIdx.x);
    qkvg_full[std::int64_t(tok) * kQkvgRows + kGateOffset +
              (std::int64_t(query_head_base + head) * kHeadDim + d)] =
        __float2half(qkvg[std::int64_t(tok) * qkvg_rows + gate_offset +
                          std::int64_t(head) * kHeadDim + d]);
}

__global__ void copy_gated_kernel(const __half* attn_out, int tokens, int query_heads,
                                  int query_head_base, __nv_bfloat16* gated) {
    const int tok  = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int d    = int(threadIdx.x);
    gated[(std::int64_t(tok) * query_heads + head) * kHeadDim + d] =
        __float2bfloat16(__half2float(attn_out[(std::int64_t(tok) * kQHeads +
                                                query_head_base + head) * kHeadDim + d]));
}

} // namespace

bool fmm_prefill_enabled() { return std::getenv("NINFER_MUSE_FMM_PREFILL") != nullptr; }

void shadow_write(const __half* src_k, const __half* src_v, std::int64_t head_stride, int first,
                  int tokens, int kv_heads, __half* shadow_k, __half* shadow_v,
                  cudaStream_t stream) {
    if (tokens <= 0 || kv_heads <= 0) { return; }
    shadow_write_kernel<<<dim3(std::uint32_t(tokens), std::uint32_t(kv_heads)), 64, 0, stream>>>(
        src_k, src_v, head_stride, first, tokens, kv_heads, shadow_k, shadow_v);
}

void build_full_q(const float* q, int tokens, int query_heads, int query_head_base,
                  __half* q_full, cudaStream_t stream) {
    if (tokens <= 0 || query_heads <= 0) { return; }
    build_full_q_kernel<<<dim3(std::uint32_t(tokens), std::uint32_t(query_heads)), kHeadDim, 0,
                          stream>>>(q, tokens, query_heads, query_head_base, q_full);
}

void build_full_gate(const float* qkvg, int tokens, int qkvg_rows, int gate_offset,
                     int query_heads, int query_head_base, __half* qkvg_full,
                     cudaStream_t stream) {
    if (tokens <= 0 || query_heads <= 0) { return; }
    build_full_gate_kernel<<<dim3(std::uint32_t(tokens), std::uint32_t(query_heads)), kHeadDim, 0,
                             stream>>>(qkvg, tokens, qkvg_rows, gate_offset, query_heads,
                                       query_head_base, qkvg_full);
}

void copy_gated(const __half* attn_out, int tokens, int query_heads, int query_head_base,
                __nv_bfloat16* gated, cudaStream_t stream) {
    if (tokens <= 0 || query_heads <= 0) { return; }
    copy_gated_kernel<<<dim3(std::uint32_t(tokens), std::uint32_t(query_heads)), kHeadDim, 0,
                        stream>>>(attn_out, tokens, query_heads, query_head_base, gated);
}

std::size_t fmm_workspace_bytes(int prefill_chunk) {
    // Ingest carve-out (nope_fmm_ingest_range): k_dense + dots + 2x assign + 3x hist.
    const auto align256 = [](std::size_t v) { return (v + 255) & ~std::size_t(255); };
    const int count = kIngestStep;
    const std::size_t sz_kd  = align256(std::size_t(count) * kHeadDim * sizeof(__half));
    const std::size_t sz_dot = align256(std::size_t(count) * 512 * sizeof(__half));
    const std::size_t sz_asg = align256(std::size_t(count) * sizeof(std::int32_t));
    const std::size_t sz_hst = align256(std::size_t(513) * sizeof(std::int32_t));
    std::size_t need         = sz_kd + sz_dot + 2 * sz_asg + 3 * sz_hst;
    // Prefill: planar K+V for sink + local tail + chunk, plus page-mass scratch.
    const std::size_t planar_rows = 1024 + std::size_t(prefill_chunk) + 64;
    need = std::max(need, 2 * align256(planar_rows * kHeadDim * sizeof(__half)) * 2 +
                              std::size_t(prefill_chunk / 16 + 1) * 2 * 4096 * sizeof(float));
    return need + (1 << 20);
}

} // namespace ninfer::models::muse_glimmer::fmm_adapter
