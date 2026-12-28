#include "models/muse_glimmer/volta/osf_mlp_volta.h"

#include "core/device_launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::models::muse_glimmer::volta {
namespace {

constexpr int kSubMax  = 2048;
constexpr int kCholBlk = 64;

std::size_t align256(std::size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

__global__ void osf_init_omega_kernel(half* __restrict__ omega, std::size_t total, float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    std::uint64_t x = (i + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    omega[i] = __float2half((x & 1ULL) ? scale : -scale);
}

// Deterministic CountSketch over ALL `m` tokens into `m_out` rows (each output row sums ~m/m_out
// strided input rows with ±1 Rademacher signs -> EVERY token in a 16K chunk contributes to the
// singular subspace, zero dropped tokens, 100% coalesced LDG.128, zero atomics!).
__global__ void osf_count_sketch_rows_kernel(const half* __restrict__ x, half* __restrict__ x_out,
                                             int m, int m_out, int dim) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m_out) { return; }
    const int vecs  = dim >> 3; // 8 halves per uint4
    auto* dst       = reinterpret_cast<uint4*>(x_out + static_cast<std::int64_t>(row) * dim);
    const int count = (m - row + m_out - 1) / m_out;
    const float sc  = rsqrtf(static_cast<float>(max(1, count)));
    for (int v = static_cast<int>(threadIdx.x); v < vecs; v += static_cast<int>(blockDim.x)) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = row, k = 0; s < m; s += m_out, ++k) {
            std::uint32_t h = static_cast<std::uint32_t>(s) * 2654435761u ^
                              static_cast<std::uint32_t>(row * 131u + k * 17u);
            h ^= h >> 16;
            const float sgn = (h & 1u) ? 1.0f : -1.0f;
            const uint4 raw =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(s) * dim) + v);
            const auto* h2 = reinterpret_cast<const half2*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
                acc[j * 2 + 0] += sgn * f.x;
                acc[j * 2 + 1] += sgn * f.y;
            }
        }
        uint4 out;
        auto* oh = reinterpret_cast<half2*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            oh[j] = __floats2half2_rn(acc[j * 2 + 0] * sc, acc[j * 2 + 1] * sc);
        }
        dst[v] = out;
    }
}

// Normalize every column c of ColMajor matrix Y[h_dim, r] (stored as RowMajor [r, h_dim]) to unit L2!
__global__ void osf_normalize_cols_f16_kernel(half* __restrict__ Y, int h_dim, int r) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= r) { return; }
    half* col = Y + static_cast<std::int64_t>(c) * h_dim;
    const int vecs = h_dim >> 1; // half2
    float sq       = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < vecs; i += static_cast<int>(blockDim.x)) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(col)[i]);
        sq += v.x * v.x + v.y * v.y;
    }
    __shared__ float s_sq[256];
    const int tid = static_cast<int>(threadIdx.x);
    s_sq[tid]     = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    const float inv = (s_sq[0] > 1.0e-12f) ? rsqrtf(s_sq[0]) : 0.0f;
    const half2 ih2 = __float2half2_rn(inv);
    for (int i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
        auto* p = reinterpret_cast<half2*>(col) + i;
        *p      = __hmul2(*p, ih2);
    }
}

__global__ void osf_add_ridge_and_eye_kernel(float* __restrict__ B, float* __restrict__ eye, int r,
                                             float eps) {
    const std::size_t total = static_cast<std::size_t>(r) * r;
    const std::size_t idx   = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int row = static_cast<int>(idx % static_cast<std::size_t>(r));
        const int col = static_cast<int>(idx / static_cast<std::size_t>(r));
        eye[idx]      = (row == col) ? 1.0f : 0.0f;
        if (row == col) { B[idx] += eps; }
    }
}

__global__ void osf_chol64_panel_kernel(float* __restrict__ A, int lda, int n) {
    __shared__ float sm[kCholBlk][kCholBlk + 1];
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    for (int j = 0; j < n; ++j) {
        if (tid >= j && tid < n) {
            sm[tid][j] = A[static_cast<std::size_t>(j) * lda + tid];
        }
    }
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        if (tid == 0) {
            const float diag = sm[k][k];
            sm[k][k]         = (diag > 1.0e-3f) ? sqrtf(diag) : 0.0f;
        }
        __syncthreads();
        const float dk    = sm[k][k];
        const float inv_d = (dk > 0.0f) ? (1.0f / dk) : 0.0f;
        if (tid > k && tid < n) {
            sm[tid][k] = (dk > 0.0f) ? (sm[tid][k] * inv_d) : 0.0f;
        }
        __syncthreads();
        if (tid == 0 && dk == 0.0f) { sm[k][k] = 1.0f; }
        __syncthreads();
        if (tid > k && tid < n && dk > 0.0f) {
            const float lik = sm[tid][k];
            for (int j = k + 1; j <= tid; ++j) {
                sm[tid][j] -= lik * sm[j][k];
            }
        }
        __syncthreads();
    }

    for (int j = 0; j < n; ++j) {
        if (tid >= j && tid < n) {
            A[static_cast<std::size_t>(j) * lda + tid] = sm[tid][j];
        }
    }
}

__global__ void osf_f32_to_f16_scaled_kernel(const float* __restrict__ src, half* __restrict__ dst,
                                             std::size_t n, float scale) {
    const std::size_t i = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2ULL;
    if (i + 1 < n) {
        const float2 v = *reinterpret_cast<const float2*>(src + i);
        const float a  = fmaxf(-60000.0f, fminf(60000.0f, v.x * scale));
        const float b  = fmaxf(-60000.0f, fminf(60000.0f, v.y * scale));
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(a, b);
    } else if (i < n) {
        const float a = fmaxf(-60000.0f, fminf(60000.0f, src[i] * scale));
        dst[i]        = __float2half_rn(a);
    }
}

} // namespace

void osf_init_omega(half* omega, std::size_t total, float scale, cudaStream_t stream) {
    osf_init_omega_kernel<<<static_cast<unsigned>((total + 255ULL) / 256ULL), 256, 0, stream>>>(
        omega, total, scale);
    CUDA_CHECK(cudaGetLastError());
}

void osf_count_sketch_rows(const half* x, half* x_out, int m, int m_out, int dim,
                           cudaStream_t stream) {
    osf_count_sketch_rows_kernel<<<static_cast<unsigned>(m_out), 256, 0, stream>>>(x, x_out, m, m_out,
                                                                                    dim);
    CUDA_CHECK(cudaGetLastError());
}

void osf_normalize_cols_f16(half* Y, int h_dim, int r, cudaStream_t stream) {
    osf_normalize_cols_f16_kernel<<<static_cast<unsigned>(r), 256, 0, stream>>>(Y, h_dim, r);
    CUDA_CHECK(cudaGetLastError());
}

void osf_add_ridge_and_eye(float* B, float* eye, int r, float eps, cudaStream_t stream) {
    const std::size_t rr = static_cast<std::size_t>(r) * r;
    osf_add_ridge_and_eye_kernel<<<static_cast<unsigned>((rr + 255ULL) / 256ULL), 256, 0, stream>>>(
        B, eye, r, eps);
    CUDA_CHECK(cudaGetLastError());
}

void osf_chol64_panel(float* A, int lda, int n, cudaStream_t stream) {
    osf_chol64_panel_kernel<<<1, kCholBlk, 0, stream>>>(A, lda, n);
    CUDA_CHECK(cudaGetLastError());
}

void osf_f32_to_f16_scaled(const float* src, half* dst, std::size_t n, float scale,
                           cudaStream_t stream) {
    osf_f32_to_f16_scaled_kernel<<<static_cast<unsigned>((n + 511ULL) / 512ULL), 256, 0, stream>>>(
        src, dst, n, scale);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t osf_mlp_workspace_bytes(int max_m, int max_r, int h_dim, int inter) noexcept {
    std::size_t tot = 0;
    tot += align256(static_cast<std::size_t>(max_r) * h_dim * sizeof(half));    // omega_f16
    tot += align256(static_cast<std::size_t>(kSubMax) * std::max(h_dim, inter) * sizeof(half)); // x_sub
    tot += align256(static_cast<std::size_t>(kSubMax) * max_r * sizeof(half));  // s_sub_f16
    tot += align256(static_cast<std::size_t>(max_r) * h_dim * sizeof(half));    // y_f16
    tot += align256(static_cast<std::size_t>(max_r) * h_dim * sizeof(half));    // q_f16
    tot += align256(static_cast<std::size_t>(max_r) * max_r * sizeof(float));   // b_f32
    tot += align256(static_cast<std::size_t>(max_r) * max_r * sizeof(float));   // linv_f32
    tot += align256(static_cast<std::size_t>(max_r) * max_r * sizeof(half));    // linv_f16
    tot += align256(static_cast<std::size_t>(max_m) * max_r * sizeof(half));    // z_f16
    return tot;
}

void osf_mlp_bind(OsfMlpState& st, void* device_buf, int max_m, int max_r, int h_dim, int inter,
                  cudaStream_t stream) {
    st.arena = device_buf;
    st.bytes = osf_mlp_workspace_bytes(max_m, max_r, h_dim, inter);
    st.max_m = max_m;
    st.max_r = max_r;
    st.h_dim = h_dim;

    auto* base      = static_cast<std::uint8_t*>(device_buf);
    std::size_t off = 0;
    auto take       = [&](std::size_t nbytes) -> void* {
        void* p = base + off;
        off += align256(nbytes);
        return p;
    };
    st.omega_f16 = static_cast<half*>(take(static_cast<std::size_t>(max_r) * h_dim * sizeof(half)));
    st.x_sub_f16 = static_cast<half*>(
        take(static_cast<std::size_t>(kSubMax) * std::max(h_dim, inter) * sizeof(half)));
    st.s_sub_f16 = static_cast<half*>(take(static_cast<std::size_t>(kSubMax) * max_r * sizeof(half)));
    st.y_f16     = static_cast<half*>(take(static_cast<std::size_t>(max_r) * h_dim * sizeof(half)));
    st.q_f16     = static_cast<half*>(take(static_cast<std::size_t>(max_r) * h_dim * sizeof(half)));
    st.b_f32     = static_cast<float*>(take(static_cast<std::size_t>(max_r) * max_r * sizeof(float)));
    st.linv_f32  = static_cast<float*>(take(static_cast<std::size_t>(max_r) * max_r * sizeof(float)));
    st.linv_f16  = static_cast<half*>(take(static_cast<std::size_t>(max_r) * max_r * sizeof(half)));
    st.z_f16     = static_cast<half*>(take(static_cast<std::size_t>(max_m) * max_r * sizeof(half)));

    const std::size_t omega_n = static_cast<std::size_t>(max_r) * h_dim;
    const float sc            = 1.0f / std::sqrt(static_cast<float>(h_dim));
    osf_init_omega_kernel<<<static_cast<unsigned>((omega_n + 255ULL) / 256ULL), 256, 0, stream>>>(
        st.omega_f16, omega_n, sc);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::muse_glimmer::volta
