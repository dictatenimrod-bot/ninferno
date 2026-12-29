#pragma once
// =====================================================================================
// Basalt direct_product_v70 -> ninfer drop-in: FP16 tensor-core products that decode
// quantized weights IN PLACE on the way into shared memory (no FP16 weight materialization
// in HBM, unlike ninfer's src/ops/linear/sm70/sm70_gemm.cuh:48-69 slab + cublasGemmEx).
//
// Source: /tmp/opencode/lapilli-v100-src/src/prefill/direct_product_v70.cu:1-357,
//         include/basalt/prefill/direct_product_v70.hpp:1-50.
// Differences from Basalt:
//   * The weight decoder is a template parameter (v70_mma884.cuh) supporting ninfer's
//     native RowSplit planes (Q4_G64_FP16, Q8_G32_FP16) as well as GGUF Q8_0 and FP16,
//     instead of Basalt's 20 GGML formats in moe_v70_rows.cuh.
//   * Up to 3 weight matrices of the same format share one X tile in one launch
//     (Basalt's Launch::first[] / place<FB>, direct_product_v70.cu:124-140).
//   * Epilogue 0 = FP32 store/add (Basalt's plain path, :227-242);
//     epilogue 1 = fused ReLU^2 -> FP16 hidden with kRelu2Times scaling
//     (Basalt's MXFP8_H path, :208-226 + relu2_v70.cuh).  SwiGLU gate*up fusion
//     needs both matrices in one CTA: that lives in v70_moe_grouped.cuh.
//   * Optional cache-streaming weight loads (__ldcs), env NINFER_V70_LDCS=1; default off.
//
// Geometry / resources (static, from code; NOT ptxas- or ncu-measured):
//   TT = 128 rows of X; FB weight rows per block (64 or 128); KS = 64/FB*... :
//     tile A: FB=128, KS=32 -> smem = 2*(128+128)*32*2 = 32768 B (32 KiB)
//     tile B: FB=64,  KS=64 -> smem = 2*(128+64)*64*2  = 49152 B (48 KiB)
//   __launch_bounds__(128, 2): 4 warps = 1 per sm_70 scheduler, 2 CTAs/SM
//   (64 KiB / 96 KiB shared), 8 warps/SM, hidden latency behind 16 independent
//   accumulator chains/thread (acc[4][NJ][8] = 64 or 128 floats) + 1-step prefetch.
//   Fixed K reduction order (one chain from zero) => a row's bits do not depend on
//   batch width or tile placement (Basalt docs/v100.md:52-72).
//
// CUDA 12.4 / AC922-safe: sm_70 PTX only, no cp.async / ldmatrix / sm_80 APIs.
// =====================================================================================

#include "v70_mma884.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::port::v70 {

inline constexpr int kDirectMatrices = 3;
inline constexpr int kDirectTT = 128;

enum class DirectEpilogue : int { F32 = 0, Relu2Hidden = 1 };

struct DirectMatrix {
    const void* W = nullptr;        // [N, K], format Row
    const void* W_scales = nullptr; // FP16 scale plane for RowQ8G32 / RowQ4G64
    int panel_shift = 0;            // 0 (RowSplit) or 2 (RowSplitPanel)
    void* Y = nullptr;              // fp32 for F32, fp16 for Relu2Hidden
    int64_t ldy = 0;                // elements per row of Y
    int64_t N = 0;
    float scale = 1.0f;             // applied once after the K chain
    float relu2_cap = 0.0f;         // Relu2Hidden only
};

// Basalt's measured tile selector (direct_product_v70.cu:260-289):
//   FB=64, KS=64 while ceil(T/128)*sum(N/64) <= 160 (small tile keeps all 80 SMs busy
//   with >=2 CTAs each, shortest tail), else FB=128, KS=32 (more products per byte read).
inline int direct_tile(int64_t T, const DirectMatrix* m, int count) {
    int64_t tiles64 = 0;
    bool whole128 = true;
    for (int i = 0; i < count; ++i) {
        tiles64 += m[i].N / 64;
        whole128 = whole128 && (m[i].N % 128 == 0);
    }
    return (!whole128 || ((T + kDirectTT - 1) / kDirectTT) * tiles64 <= 160) ? 1 : 0;
}
inline constexpr int direct_fb(int tile) { return tile == 0 ? 128 : 64; }
inline constexpr int direct_ks(int tile) { return tile == 0 ? 32 : 64; }
inline constexpr size_t direct_smem(int tile) {
    return tile == 0 ? 2 * (kDirectTT + 128) * 32 * 2 : 2 * (kDirectTT + 64) * 64 * 2;
}

namespace detail {

__device__ __forceinline__ __half relu2_f16(float u, float cap) {
    // Basalt relu2_v70.cuh:13-17: below fp16's normal range emit 0 (tensor cores may
    // flush subnormal operands), then the caller divides by kRelu2Times.
    const float c = u > 0.0f ? cap * tanhf(u / cap) : 0.0f;
    const float h = c * c * kRelu2Times;
    return __float2half_rn(h < 6.103515625e-05f ? 0.0f : h);
}

struct Place { int t0, n, m, f0; };

template <int FB>
__device__ __forceinline__ Place direct_place(const int first[kDirectMatrices], int tiles,
                                              int side, int T, int block) {
    const int tt = (T + kDirectTT - 1) / kDirectTT;
    const int set = block / (side * tiles);
    const int wide = min(side, tt - set * side);
    const int in = block - set * side * tiles;
    const int f = in / wide;   // neighbouring token tiles share the same weight rows (L2 reuse)
    Place c;
    c.t0 = (set * side + in - f * wide) * kDirectTT;
    c.n = min(kDirectTT, T - c.t0);
    c.m = f >= first[2] ? 2 : f >= first[1] ? 1 : 0;
    c.f0 = (f - (c.m == 2 ? first[2] : c.m == 1 ? first[1] : 0)) * FB;
    return c;
}

template <int NI, int NJ, int KS>
__device__ __forceinline__ void direct_products(float (&acc)[4][NJ][8],
                                                const unsigned char* a, const unsigned char* b,
                                                unsigned ta, unsigned tb) {
    unsigned c = 0;
#pragma unroll 1   // a real loop: keeps product latency behind one barrier (direct_product_v70.cu:65-67)
    for (; c < KS * 2; c += 16) {
        const uint4* const pa = reinterpret_cast<const uint4*>(a + (c ^ ta));
        const uint4* const pb = reinterpret_cast<const uint4*>(b + (c ^ tb));
        uint4 A[NI], B[NJ];
#pragma unroll
        for (int i = 0; i < NI; ++i) A[i] = pa[i * 32 * (KS / 8)];
#pragma unroll
        for (int j = 0; j < NJ; ++j) B[j] = pb[j * 32 * (KS / 8)];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int i = 0; i < NI; ++i)
                    mma884(acc[i][j], h ? A[i].z : A[i].x, h ? A[i].w : A[i].y,
                           h ? B[j].z : B[j].x, h ? B[j].w : B[j].y);
    }
}

// All launch arguments travel in one by-value struct (Basalt's Args pattern): CUDA array
// kernel parameters can decay to a host pointer in the device stub.
struct DirectArgs {
    const __half* X;
    const void* W[kDirectMatrices];
    const void* WS[kDirectMatrices];
    int panel[kDirectMatrices];
    void* Y[kDirectMatrices];
    int64_t ldy[kDirectMatrices];
    float scale[kDirectMatrices];
    float cap[kDirectMatrices];
    int first[kDirectMatrices];
    int T, K, tiles, side;
};

template <class Row, int FB, int KS, int EPI, bool STREAM>
__global__ void __launch_bounds__(128, 2) v70_direct_kernel(const DirectArgs a) {
    const __half* __restrict__ X = a.X;
    const void* const* W = a.W;
    const void* const* WS = a.WS;
    const int* panel = a.panel;
    void* const* Y = a.Y;
    const int64_t* ldy = a.ldy;
    const float* scale = a.scale;
    const float* cap = a.cap;
    const int* first = a.first;
    const int T = a.T, K = a.K, tiles = a.tiles, side = a.side;
    extern __shared__ __align__(16) unsigned char sm[];
    constexpr int NJ = FB / 32;
    constexpr int SIDE = kDirectTT * KS * 2;
    constexpr int STAGE = SIDE + FB * KS * 2;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const Place f0 = direct_place<FB>(first, tiles, side, T, blockIdx.x);
    const int n = f0.n, ni = (n + 31) / 32;

    // All four warps cooperate on X (PER lanes share one row's KS values); the last
    // NJ warps additionally bring FB weight rows, one row per lane in row_of() order.
    const int PER = KS / 8, SET = 32 / PER;
    const int wb = w - (4 - NJ);
    const int x0 = 32 * w + lane / PER, xc = lane % PER;
    const int wl = 32 * max(wb, 0) + row_of(lane);
    const bool brings = (NJ == 4) || (wb >= 0);
    const uint4* const xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(f0.t0 + x0) * K) + xc;

    Row wrow = Row::make(W[f0.m], f0.f0 + wl, K, panel[f0.m]);
    wrow.set_scales(WS[f0.m]);
    uint4 xr[PER] = {};
    const auto load = [&](int i) {
        if (brings) wrow.template load<STREAM>(i * (KS / 32));
#pragma unroll
        for (int g = 0; g < PER; ++g)
            if (x0 + SET * g < n)
                xr[g] = __ldg(xp + static_cast<int64_t>(g) * (SET * K / 8) + PER * i);
    };
    const auto put = [&](int i, unsigned char* st) {
#pragma unroll
        for (int g = 0; g < PER; ++g) *sm_at<KS>(st, x0 + SET * g, xc) = xr[g];
        if (brings) wrow.give(i, KS / 32, [&](int c, const uint4& eight) {
            *sm_at<KS>(st + SIDE, wl, c) = eight;
        });
    };
    const unsigned ta = twist<KS>(8 * p + ab), tb = twist<KS>(8 * w + ab);
    const unsigned a_at = (8 * p + ab) * KS * 2, b_at = SIDE + (8 * w + ab) * KS * 2;
    float acc[4][NJ][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int steps = K / KS;
    load(0);
#pragma unroll 1
    for (int i = 0; i <= steps; ++i) {
        if (i < steps) put(i, sm + (i & 1) * STAGE);
        if (i + 1 < steps) load(i + 1);
        if (i > 0) {
            const unsigned char* const st = sm + ((i - 1) & 1) * STAGE;
            if (ni == 4) direct_products<4, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else if (ni == 3) direct_products<3, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else if (ni == 2) direct_products<2, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else direct_products<1, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
        }
        __syncthreads();
    }

    // Re-read blockIdx (the compiler otherwise holds pointers through the MMA loop).
    unsigned again;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(again));
    const Place c = direct_place<FB>(first, tiles, side, T, static_cast<int>(again));
    const int ct = (lane & 1) + 4 * (lane >> 4);
    const float f = scale[c.m] * kWeightDown;   // decoders carry SCALE=64 times the weights
    if constexpr (EPI == static_cast<int>(DirectEpilogue::Relu2Hidden)) {
        // Transpose [128 x FB] accumulators through shared memory into [t][f] FP16.
        constexpr int ACROSS = FB / 8;
        __half* s = reinterpret_cast<__half*>(sm);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    s[(8 * (p + 4 * i) + ct + (e & 2)) * FB + 8 * (w + 4 * j) + (e & 4) + (lane & 2) + (e & 1)] =
                        relu2_f16(scale[c.m] * acc[i][j][e], cap[c.m]);
        __syncthreads();
        uint16_t* h = static_cast<uint16_t*>(Y[c.m]) + static_cast<int64_t>(c.t0) * ldy[c.m] + c.f0;
#pragma unroll
        for (int g = 0; g < ACROSS; ++g) {
            const int t = 32 * w + 32 / ACROSS * g + lane / ACROSS, col = lane % ACROSS;
            if (t < c.n)
                *reinterpret_cast<uint4*>(h + static_cast<int64_t>(t) * ldy[c.m] + 8 * col) =
                    reinterpret_cast<const uint4*>(sm)[t * ACROSS + col];
        }
    } else {
        float* const y = static_cast<float*>(Y[c.m]) + static_cast<int64_t>(c.t0) * ldy[c.m] +
                         c.f0 + 8 * w + (lane & 2);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                const int t = 8 * (p + 4 * i) + ct + 2 * d;
                if (t < c.n)
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            *reinterpret_cast<float2*>(y + static_cast<int64_t>(t) * ldy[c.m] + 32 * j + 4 * h) =
                                make_float2(f * acc[i][j][4 * h + 2 * d], f * acc[i][j][4 * h + 2 * d + 1]);
            }
    }
}

} // namespace detail

// Host launcher.  Preconditions (checked here):
//   count in [1, 3]; every matrix has N % FB == 0, K % KS == 0; X 16B-aligned;
//   W 4B-aligned (GGUF Q8_0 row start), WS/Y 8B-aligned; ldy >= N.
//   For Relu2Hidden: every matrix has relu2_cap > 0 and relu2_cap^2*kRelu2Times <= 65504,
//   and Y is __half with ldy % 8 == 0.
template <class Row, int FB, int KS, int EPI = static_cast<int>(DirectEpilogue::F32)>
inline void direct_product(const __half* X, const DirectMatrix* m, int count,
                           int64_t T, int64_t K, cudaStream_t stream) {
    if (T <= 0 || count <= 0 || count > kDirectMatrices) return;
    constexpr int side_max_smem = 2 * (kDirectTT + FB) * KS * 2;
    static_assert(side_max_smem <= 48 * 1024, "two CTAs per SM need <= 96 KiB shared");
    const void* W[kDirectMatrices]{};
    const void* WS[kDirectMatrices]{};
    int panel[kDirectMatrices]{};
    void* Y[kDirectMatrices]{};
    int64_t ldy[kDirectMatrices]{};
    float scale[kDirectMatrices]{};
    float cap[kDirectMatrices]{};
    int first[kDirectMatrices]{};
    int tiles = 0;
    for (int i = 0; i < count; ++i) {
        first[i] = tiles;
        W[i] = m[i].W; WS[i] = m[i].W_scales; panel[i] = m[i].panel_shift;
        Y[i] = m[i].Y; ldy[i] = m[i].ldy; scale[i] = m[i].scale; cap[i] = m[i].relu2_cap;
        tiles += static_cast<int>(m[i].N / FB);
    }
    for (int i = count; i < kDirectMatrices; ++i) first[i] = 0x7fffffff;

    // Keep X's rows in V100's 6 MB L2 while all weight rows pass (direct_product_v70.cu:329-331).
    const int64_t tt = (T + kDirectTT - 1) / kDirectTT;
    const int side = static_cast<int>(std::clamp<int64_t>(2600000 / (kDirectTT * K * 2), 1, tt));
    static const bool stream_weights = [] {
        const char* e = std::getenv("NINFER_V70_LDCS");
        return e != nullptr && e[0] == '1';
    }();
    const unsigned blocks = static_cast<unsigned>(tt * tiles);
    const size_t smem = static_cast<size_t>(side_max_smem);
    const detail::DirectArgs args{X,      {W[0], W[1], W[2]},
                                  {WS[0], WS[1], WS[2]},
                                  {panel[0], panel[1], panel[2]},
                                  {Y[0], Y[1], Y[2]},
                                  {ldy[0], ldy[1], ldy[2]},
                                  {scale[0], scale[1], scale[2]},
                                  {cap[0], cap[1], cap[2]},
                                  {first[0], first[1], first[2]},
                                  static_cast<int>(T), static_cast<int>(K), tiles, side};
    if (stream_weights)
        detail::v70_direct_kernel<Row, FB, KS, EPI, true><<<blocks, 128, smem, stream>>>(args);
    else
        detail::v70_direct_kernel<Row, FB, KS, EPI, false><<<blocks, 128, smem, stream>>>(args);
}

} // namespace ninfer::port::v70
