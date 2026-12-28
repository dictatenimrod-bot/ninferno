// Ridge map loading (rank head slicing), the FP32 scatter, and the cuBLAS
// operand layout ridge_fill_layers uses (pred[t][i] = sum_d x[t][d] * W[i][d]).
#include "models/muse_glimmer/volta/ridge_maps.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr int kD = 8, kKout = 8, kLayers = 4, kHeadDim = 2; // 2 global KV heads

// Writes a one-split (split=1) map file with deterministic values:
// w[l][row][d] = row*100 + l*1000 + d, sb scale = row/10, bias = -row.
void write_map(const std::filesystem::path& path) {
    std::ofstream f(path, std::ios::binary);
    const std::int32_t hdr[2] = {0x31474452, 1};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    const std::int32_t split = 1;
    f.write(reinterpret_cast<const char*>(&split), 4);
    const int n = kLayers - split;
    std::vector<__half> w(std::size_t(n) * kKout * kD);
    for (int l = 0; l < n; ++l) {
        for (int r = 0; r < kKout; ++r) {
            for (int d = 0; d < kD; ++d) {
                w[(std::size_t(l) * kKout + r) * kD + d] =
                    __float2half(float(r * 100 + l * 1000 + d));
            }
        }
    }
    std::vector<float> sb(std::size_t(n) * 2 * kKout);
    for (int l = 0; l < n; ++l) {
        for (int r = 0; r < kKout; ++r) {
            sb[(std::size_t(l) * 2 + 0) * kKout + r] = float(r) / 10.0F;
            sb[(std::size_t(l) * 2 + 1) * kKout + r] = -float(r);
        }
    }
    f.write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size() * sizeof(__half)));
    f.write(reinterpret_cast<const char*>(sb.data()), std::streamsize(sb.size() * sizeof(float)));
}

} // namespace

int main() {
    namespace volta = ninfer::models::muse_glimmer::volta;
    const auto path = std::filesystem::temp_directory_path() / "ninfer_ridge_test.ridge";
    write_map(path);

    // Rank owning only global KV head 1 (kv_head_begin=1, kv_heads=1).
    volta::RidgeMaps m;
    std::string error;
    check(volta::load_ridge_maps(path, 1, kD, kKout, kLayers, kHeadDim, 1, 1, m, error),
          ("load head 1: " + error).c_str());
    check(m.split == 1 && m.rank_kout() == 4, "rank geometry");
    check(m.w_bytes == std::size_t(3) * 4 * kD * sizeof(__half), "rank w bytes");
    check(m.sb_bytes == std::size_t(3) * 2 * 4 * sizeof(float), "rank sb bytes");
    std::vector<__half> w_host(m.w_bytes / sizeof(__half));
    std::vector<float> sb_host(m.sb_bytes / sizeof(float));
    check(cudaMemcpy(w_host.data(), m.w, m.w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy w back");
    check(cudaMemcpy(sb_host.data(), m.sb, m.sb_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy sb back");
    // Layer 1 (l=0 slab), local order: K of head 1 (global rows 2,3), V (rows 6,7).
    bool ok = true;
    for (int r = 0; r < 4; ++r) {
        const int grow = (r < 2) ? (2 + r) : (4 + (r - 2) + 2); // K rows 2,3; V rows 6,7
        for (int d = 0; d < kD; ++d) {
            ok &= __half2float(w_host[(std::size_t(r) * kD + d)]) ==
                  float(grow * 100 + d);
        }
        ok &= sb_host[r] == float(grow) / 10.0F;
        ok &= sb_host[4 + r] == -float(grow);
    }
    check(ok, "rank row extraction (K then V, scale/bias)");
    volta::free_ridge_maps(m);

    // Scatter: pred[t][4] = 1,2,3,4 -> qkvg K slot (query_heads+0), V slot (+kv_heads).
    {
        const int tokens = 3, query_heads = 3, kv_heads = 1;
        const int qkvg_rows = 2 * (query_heads + kv_heads) * kHeadDim;
        std::vector<float> pred(tokens * 4);
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < 4; ++i) { pred[t * 4 + i] = float(i + 1); }
        }
        std::vector<float> scale = {0.5F, 1.0F, 2.0F, 3.0F}, bias = {10, 20, 30, 40};
        float* d_pred = nullptr;
        float* d_scale = nullptr, *d_bias = nullptr, *d_qkvg = nullptr;
        check(cudaMalloc(&d_pred, pred.size() * sizeof(float)) == cudaSuccess, "alloc pred");
        check(cudaMalloc(&d_scale, scale.size() * sizeof(float)) == cudaSuccess, "alloc scale");
        check(cudaMalloc(&d_bias, bias.size() * sizeof(float)) == cudaSuccess, "alloc bias");
        check(cudaMalloc(&d_qkvg, std::size_t(tokens) * qkvg_rows * sizeof(float)) == cudaSuccess,
              "alloc qkvg");
        cudaMemcpy(d_pred, pred.data(), pred.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scale, scale.data(), scale.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_qkvg, 0, std::size_t(tokens) * qkvg_rows * sizeof(float));
        volta::ridge_scatter_kv_f32(d_pred, d_scale, d_bias, tokens, query_heads, kv_heads,
                                    kHeadDim, d_qkvg, qkvg_rows, nullptr);
        std::vector<float> out(std::size_t(tokens) * qkvg_rows, -1);
        cudaMemcpy(out.data(), d_qkvg, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        ok = true;
        for (int t = 0; t < tokens; ++t) {
            // K slot head 3: pred 1,2 -> 1*0.5+10, 2*1+20
            ok &= out[t * qkvg_rows + 3 * kHeadDim + 0] == 10.5F;
            ok &= out[t * qkvg_rows + 3 * kHeadDim + 1] == 22.0F;
            // V slot head 4: pred 3,4 -> 3*2+30, 4*3+40
            ok &= out[t * qkvg_rows + 4 * kHeadDim + 0] == 36.0F;
            ok &= out[t * qkvg_rows + 4 * kHeadDim + 1] == 52.0F;
        }
        check(ok, "scatter K/V slots and scale/bias");
        cudaFree(d_pred);
        cudaFree(d_scale);
        cudaFree(d_bias);
        cudaFree(d_qkvg);
    }

    // GEMM operand layout: pred[t][i] = sum_d x[t][d] * W[i][d] (FP16, FP32 compute).
    {
        const int t = 5, n = 4, k = 6;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1, 1);
        std::vector<__half> x(t * k), w(n * k);
        for (auto& v : x) { v = __float2half(dist(rng)); }
        for (auto& v : w) { v = __float2half(dist(rng)); }
        __half* dx = nullptr, *dw = nullptr;
        float* dc = nullptr;
        cudaMalloc(&dx, x.size() * sizeof(__half));
        cudaMalloc(&dw, w.size() * sizeof(__half));
        cudaMalloc(&dc, std::size_t(t) * n * sizeof(float));
        cudaMemcpy(dx, x.data(), x.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cublasHandle_t blas = nullptr;
        cublasCreate(&blas);
        const float one = 1, zero = 0;
        const auto st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &one, dw, CUDA_R_16F,
                                     k, dx, CUDA_R_16F, k, &zero, dc, CUDA_R_32F, n,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        check(st == CUBLAS_STATUS_SUCCESS, "ridge GEMM status");
        std::vector<float> got(std::size_t(t) * n);
        cudaMemcpy(got.data(), dc, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        ok = true;
        for (int i = 0; i < t; ++i) {
            for (int j = 0; j < n; ++j) {
                float expect = 0;
                for (int d = 0; d < k; ++d) {
                    expect += __half2float(x[i * k + d]) * __half2float(w[j * k + d]);
                }
                ok &= std::fabs(got[i * n + j] - expect) < 0.05F;
            }
        }
        check(ok, "ridge GEMM layout pred[t][i] = x.W^T");
        cublasDestroy(blas);
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dc);
    }

    std::filesystem::remove(path);
    if (failures != 0) {
        std::fprintf(stderr, "%d ridge map test failure(s)\n", failures);
        return 1;
    }
    std::printf("ridge map tests passed\n");
    return 0;
}
