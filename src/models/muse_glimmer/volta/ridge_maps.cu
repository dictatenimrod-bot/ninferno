#include "models/muse_glimmer/volta/ridge_maps.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

namespace ninfer::models::muse_glimmer::volta {
namespace {

__global__ void scatter_kernel(const float* pred, const float* scale, const float* bias,
                               int tokens, int query_heads, int kv_heads, int head_dim,
                               float* qkvg, int qkvg_rows) {
    // One block per (token, local KV head, K-or-V): head_dim threads.
    const int t = blockIdx.x / (2 * kv_heads);
    const int rest = blockIdx.x % (2 * kv_heads);
    const int kh = rest / 2;
    const int kind = rest % 2; // 0 = K, 1 = V
    const int d = threadIdx.x;
    const int src = (kh * 2 + kind) * head_dim + d;
    const int dst_head = query_heads + (kind == 0 ? kh : kv_heads + kh);
    qkvg[std::int64_t(t) * qkvg_rows + std::int64_t(dst_head) * head_dim + d] =
        pred[std::int64_t(t) * (2 * kv_heads * head_dim) + src] * scale[src] + bias[src];
}

} // namespace

bool load_ridge_maps(const std::filesystem::path& path, int split, int d, int kout, int layers,
                     int head_dim, int kv_head_begin, int kv_heads, RidgeMaps& out,
                     std::string& error) {
    free_ridge_maps(out);
    const auto fail = [&](const std::string& msg) {
        error = "ridge: " + msg + " (" + path.string() + ")";
        return false;
    };
    if (d <= 0 || kout <= 0 || layers <= 0 || head_dim <= 0 || kv_heads <= 0 ||
        kv_head_begin < 0 || kv_head_begin + kv_heads * head_dim > kout / 2) {
        return fail("bad geometry");
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { return fail("cannot open"); }
    std::int32_t hdr[2] = {0, 0};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != 0x31474452) { return fail("bad magic"); }
    const int count = hdr[1];
    if (count <= 0) { return fail("no splits"); }

    RidgeMaps m;
    m.d = d;
    m.kout = kout;
    m.layers = layers;
    m.head_dim = head_dim;
    m.kv_heads = kv_heads;
    for (int i = 0; i < count; ++i) {
        std::int32_t s = 0;
        f.read(reinterpret_cast<char*>(&s), 4);
        if (!f || s <= 0 || s >= layers) { return fail("bad split"); }
        const std::size_t n = std::size_t(layers - s);
        const std::size_t w_bytes = n * std::size_t(kout) * std::size_t(d) * sizeof(__half);
        const std::size_t sb_bytes = n * 2 * std::size_t(kout) * sizeof(float);
        std::vector<char> w(w_bytes), sb(sb_bytes);
        f.read(w.data(), std::streamsize(w_bytes));
        f.read(sb.data(), std::streamsize(sb_bytes));
        if (!f) { return fail("truncated map file"); }
        if (split != 0 && s != split) { continue; }
        if (m.split != 0) { return fail("requested split appears twice"); }
        // Extract this rank's heads. Global kOut order is [K heads][V heads];
        // rank order is per local head: K rows, then V rows.
        const std::size_t rank_kout = std::size_t(2 * kv_heads * head_dim);
        std::vector<char> rw(n * rank_kout * std::size_t(d) * sizeof(__half));
        std::vector<char> rsb(n * 2 * rank_kout * sizeof(float));
        for (std::size_t l = 0; l < n; ++l) {
            for (int kh = 0; kh < kv_heads; ++kh) {
                const int g = kv_head_begin + kh;
                for (int kind = 0; kind < 2; ++kind) {
                    // Global kOut order is [K heads][V heads]; both blocks are
                    // num_heads wide, in head_dim units. A head occupies head_dim
                    // consecutive matrix rows (one per output dimension).
                    const std::size_t num_heads = std::size_t(kout) / (2 * std::size_t(head_dim));
                    const std::size_t src_base =
                        (kind == 0 ? std::size_t(g) : num_heads + std::size_t(g)) * std::size_t(head_dim);
                    const std::size_t dst_base =
                        (std::size_t(kh * 2 + kind)) * std::size_t(head_dim);
                    for (int dd = 0; dd < head_dim; ++dd) {
                        std::memcpy(rw.data() + (l * rank_kout + dst_base + dd) * std::size_t(d) *
                                        sizeof(__half),
                                    w.data() + (l * std::size_t(kout) + src_base + dd) * std::size_t(d) *
                                        sizeof(__half),
                                    std::size_t(d) * sizeof(__half));
                        std::memcpy(rsb.data() + (l * 2 * rank_kout + dst_base + dd) * sizeof(float),
                                    sb.data() + (l * 2 * std::size_t(kout) + src_base + dd) * sizeof(float),
                                    sizeof(float));
                        std::memcpy(rsb.data() +
                                        (l * 2 * rank_kout + rank_kout + dst_base + dd) * sizeof(float),
                                    sb.data() + (l * 2 * std::size_t(kout) + std::size_t(kout) + src_base + dd) *
                                        sizeof(float),
                                    sizeof(float));
                    }
                }
            }
        }
        m.split = s;
        m.w_bytes = rw.size();
        m.sb_bytes = rsb.size();
        if (cudaMalloc(&m.w, m.w_bytes) != cudaSuccess ||
            cudaMalloc(&m.sb, m.sb_bytes) != cudaSuccess) {
            return fail("cudaMalloc");
        }
        if (cudaMemcpy(m.w, rw.data(), m.w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(m.sb, rsb.data(), m.sb_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("cudaMemcpy");
        }
        break;
    }
    if (m.split == 0) { return fail("split not found"); }
    out = m;
    return true;
}

void free_ridge_maps(RidgeMaps& m) {
    if (m.w != nullptr) { cudaFree(m.w); }
    if (m.sb != nullptr) { cudaFree(m.sb); }
    m = RidgeMaps{};
}

void ridge_scatter_kv_f32(const float* pred, const float* scale, const float* bias, int tokens,
                          int query_heads, int kv_heads, int head_dim, float* qkvg,
                          int qkvg_rows, cudaStream_t stream) {
    if (tokens <= 0 || kv_heads <= 0) { return; }
    scatter_kernel<<<std::size_t(tokens) * 2 * std::size_t(kv_heads), std::size_t(head_dim),
                     0, stream>>>(pred, scale, bias, tokens, query_heads, kv_heads, head_dim,
                                  qkvg, qkvg_rows);
}

__global__ void extract_kernel(const float* qkvg, int tokens, int query_heads, int kv_heads,
                               int head_dim, int qkvg_rows, float* y) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const int kh = blockIdx.y / 2;
    const int kind = blockIdx.y % 2; // 0 = K, 1 = V
    const int src_head = query_heads + (kind == 0 ? kh : kv_heads + kh);
    const int dst = (kind == 0 ? kh : kv_heads + kh) * head_dim + d;
    y[std::int64_t(t) * (2 * kv_heads * head_dim) + dst] =
        qkvg[std::int64_t(t) * qkvg_rows + std::int64_t(src_head) * head_dim + d];
}

void ridge_extract_kv(const float* qkvg, int tokens, int query_heads, int kv_heads, int head_dim,
                      int qkvg_rows, float* y, cudaStream_t stream) {
    if (tokens <= 0 || kv_heads <= 0) { return; }
    extract_kernel<<<dim3(std::size_t(tokens), std::size_t(2 * kv_heads)), std::size_t(head_dim),
                     0, stream>>>(qkvg, tokens, query_heads, kv_heads, head_dim, qkvg_rows, y);
}

} // namespace ninfer::models::muse_glimmer::volta
