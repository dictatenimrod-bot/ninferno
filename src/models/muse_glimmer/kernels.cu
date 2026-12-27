#include "models/muse_glimmer/kernels.h"
#include "core/fractional_q4.cuh"

#include "core/pdl_arch.cuh"
#include "ops/common/rope_angle.cuh"
#include "ops/kv_cache/row128_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer::kernels {
namespace {

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

unsigned blocks_for(std::int64_t n, int threads) {
    return static_cast<unsigned>((n + threads - 1) / threads);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); }
    return v;
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total.
__device__ float block_sum(float v) {
    __shared__ float partial[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { partial[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        float s = lane < int(blockDim.x >> 5) ? partial[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) { total = s; }
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 w;
    w.x = *reinterpret_cast<const unsigned*>(&lo);
    w.y = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(p) = w;
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 sub_scaled4(float4 a, float4 b, float s) {
    return make_float4(a.x - s * b.x, a.y - s * b.y, a.z - s * b.z, a.w - s * b.w);
}

// A row kernel's thread holds float4s i, i + T, i + 2T and i + 3T of its row (T threads, hidden
// = 16 T).
constexpr int kRowSteps = 4;

int row_threads(int hidden) {
    if (hidden % 512 != 0 || hidden > 16384) {
        throw std::invalid_argument("muse_glimmer row kernels: the width must be whole 512-value "
                                    "steps, at most 16384");
    }
    return hidden / 16;
}

__device__ __forceinline__ void load_row(const float* row, float4 (&v)[kRowSteps]) {
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        v[s] = reinterpret_cast<const float4*>(row)[threadIdx.x + s * blockDim.x];
    }
}

__device__ __forceinline__ void load_gain(const float* w, float4 (&g)[kRowSteps]) {
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        g[s] = w != nullptr ? reinterpret_cast<const float4*>(w)[threadIdx.x + s * blockDim.x]
                            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
}

__device__ __forceinline__ float sum_squares(const float4 (&v)[kRowSteps]) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kRowSteps; ++k) { s += dot4(v[k], v[k]); }
    return s;
}

// Writes rms_norm(v) * g as BF16 and/or FP32 rows.
__device__ __forceinline__ void store_normed(const float4 (&v)[kRowSteps],
                                             const float4 (&g)[kRowSteps], float inv,
                                             __nv_bfloat16* out, float* f32) {
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        const int i    = threadIdx.x + s * blockDim.x;
        const float4 y = mul4(scale4(v[s], inv), g[s]);
        if (out != nullptr) { store_bf16x4(out + 4 * i, y); }
        if (f32 != nullptr) { reinterpret_cast<float4*>(f32)[i] = y; }
    }
}

// ---- Stored token rows ---------------------------------------------------------------------------

__device__ __forceinline__ float e2m1(unsigned nibble) {
    constexpr float kValues[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kValues[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// E4M3 (fn): subnormals m 2^-9, normals (8 + m) 2^(e - 10); the scales hold no NaN.
__device__ __forceinline__ float e4m3(unsigned byte) {
    const int e = int(byte >> 3) & 15, m = int(byte & 7u);
    const float v = e == 0 ? ldexpf(float(m), -9) : ldexpf(float(8 + m), e - 10);
    return (byte & 0x80u) ? -v : v;
}

// The K16M128x4 byte of row `row`'s scale of 16-value group `group` (nvfp4_codec.cuh).
__device__ __forceinline__ std::int64_t scale_byte(int row, int group, int k) {
    const int tile = row >> 7, r = row & 127;
    return (std::int64_t(tile) * (k / 64) + group / 4) * 512 + (r & 31) * 16 + (r >> 5) * 4 +
           (group & 3);
}

// Group g of a row: its 16 values, decoded.
__device__ __forceinline__ void decode_group(const TokenRows& table, int id, int g,
                                             float (&out)[16]) {
    if (table.bf16) {
        const uint4 words[2] = {
            reinterpret_cast<const uint4*>(table.codes)[(std::int64_t(id) * table.k + 16 * g) / 8],
            reinterpret_cast<const uint4*>(table.codes)[(std::int64_t(id) * table.k + 16 * g) / 8 +
                                                        1]};
        const auto* values = reinterpret_cast<const __nv_bfloat16*>(words);
#pragma unroll
        for (int j = 0; j < 16; ++j) { out[j] = __bfloat162float(values[j]); }
        return;
    }
    if (table.fractional) {
        const auto* blocks = reinterpret_cast<const FractionalQ4Block*>(table.codes);
        const auto& block = blocks[std::int64_t(id) * (table.k / 256) + g / 16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned byte = block.codes[8 * (g % 16) + j];
            out[2 * j] = __bfloat162float(block.value(byte & 15));
            out[2 * j + 1] = __bfloat162float(block.value(byte >> 4));
        }
        return;
    }
    const uint2 word = *reinterpret_cast<const uint2*>(table.codes + std::int64_t(id) * (table.k / 2) +
                                                       8 * g);
    const float sc = e4m3(table.scales[scale_byte(id, g, table.k)]) * table.inverse_divisor;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned byte = ((j < 4 ? word.x : word.y) >> (8 * (j & 3))) & 0xFFu;
        out[2 * j]          = e2m1(byte & 15u) * sc;
        out[2 * j + 1]      = e2m1(byte >> 4) * sc;
    }
}

// Block t: token t's row, thread i its 16-value group i (k / 16 threads), decoded once for the
// norm's sum and the rows written.
__global__ void embed_kernel(TokenRows table, const std::int32_t* __restrict__ ids, float eps,
                             float* __restrict__ h, __nv_bfloat16* __restrict__ raw) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, k = table.k, g = threadIdx.x;
    float v[16];
    decode_group(table, ids[t], g, v);
    float inv = 1.0f;
    if (h != nullptr) {
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { sq += v[j] * v[j]; }
        inv = rsqrtf(block_sum(sq) / float(k) + eps);
    }
    const std::int64_t row = std::int64_t(t) * k;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 x = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
        if (h != nullptr) { reinterpret_cast<float4*>(h + row + 16 * g)[q] = scale4(x, inv); }
        if (raw != nullptr) { store_bf16x4(raw + row + 16 * g + 4 * q, x); }
    }
}

// ---- Rows ---------------------------------------------------------------------------------------

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                int hidden, float eps, __nv_bfloat16* __restrict__ out,
                                float* __restrict__ f32) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t row = std::int64_t(blockIdx.x) * hidden;
    float4 v[kRowSteps], g[kRowSteps];
    load_row(x + row, v);
    // The gain is loaded before the reduction, whose barriers would hold the load behind it.
    load_gain(w, g);
    const float inv = rsqrtf(block_sum(sum_squares(v)) / float(hidden) + eps);
    store_normed(v, g, inv, out != nullptr ? out + row : nullptr,
                 f32 != nullptr ? f32 + row : nullptr);
}

// Block i: row rows[i]; thread j the row's float4s j, j + T, ...
__global__ void scatter_rows_kernel(const float* __restrict__ src,
                                    const std::int32_t* __restrict__ rows, int hidden,
                                    float* __restrict__ h) {
    ninfer::pdl::arch_enter_glue();
    const float4* in = reinterpret_cast<const float4*>(src + std::int64_t(blockIdx.x) * hidden);
    float4* out      = reinterpret_cast<float4*>(h + std::int64_t(rows[blockIdx.x]) * hidden);
    for (int j = threadIdx.x; j < hidden / 4; j += blockDim.x) { out[j] = in[j]; }
}

template <bool Lora>
__global__ void tail_kernel(TailArgs a) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t row = std::int64_t(blockIdx.x) * a.hidden;
    float4 y[kRowSteps], g[kRowSteps];
    load_row(a.y + row, y);
    if (a.y_scale != 1.0f) {
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { y[s] = scale4(y[s], a.y_scale); }
    }
    load_gain(a.post_norm, g);
    if constexpr (Lora) {
        const auto& edit    = a.lora;
        const float* scales = edit.scales + edit.sequences[blockIdx.x] * edit.adapters;
        // Every projection uses the same original output. Adapter edits add.
        float4 original[kRowSteps];
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { original[s] = y[s]; }
        for (int i = 0; i < edit.count; ++i) {
            const float scale = scales[edit.owners[i]];
            if (scale == 0.0f) { continue; }
            float4 d[kRowSteps];
            load_row(edit.vectors + i * a.hidden, d);
            float dy = 0.0f;
#pragma unroll
            for (int s = 0; s < kRowSteps; ++s) { dy += dot4(d[s], original[s]); }
            const float c = scale * block_sum(dy);
#pragma unroll
            for (int s = 0; s < kRowSteps; ++s) { y[s] = sub_scaled4(y[s], d[s], c); }
        }
    } else if (a.direction != nullptr) {
        float4 d[kRowSteps];
        load_row(a.direction, d);
        float dy = 0.0f;
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { dy += dot4(d[s], y[s]); }
        const float c = a.strength * block_sum(dy);
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { y[s] = sub_scaled4(y[s], d[s], c); }
    }
    const float inv = rsqrtf(block_sum(sum_squares(y)) / float(a.hidden) + a.post_eps);
    float4 h[kRowSteps];
    load_row(a.h + row, h);
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        h[s] = add4(h[s], mul4(scale4(y[s], inv), g[s]));
        reinterpret_cast<float4*>(a.h + row)[threadIdx.x + s * blockDim.x] = h[s];
    }
    if (a.tap != nullptr) {
        __nv_bfloat16* tap_row = a.tap + std::int64_t(blockIdx.x) * a.tap_stride;
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) {
            store_bf16x4(tap_row + 4 * (threadIdx.x + s * blockDim.x), h[s]);
        }
    }
    if (a.next_out == nullptr && a.next_f32 == nullptr) { return; }
    load_gain(a.next_norm, g);
    const float next = rsqrtf(block_sum(sum_squares(h)) / float(a.hidden) + a.next_eps);
    store_normed(h, g, next, a.next_out != nullptr ? a.next_out + row : nullptr,
                 a.next_f32 != nullptr ? a.next_f32 + row : nullptr);
}

// Block (t, head): Hq query heads then Hkv key/value heads; 64 threads, thread i the pair
// (i, i + 64).
constexpr int kD = 128;

__global__ void qkv_post_kernel(QkvArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t      = blockIdx.x;
    const int head   = blockIdx.y;
    constexpr int half = kD / 2;
    const int i      = threadIdx.x;
    const int stride = 2 * (a.query_heads + a.kv_heads) * kD;
    const float* row = a.qkvg + std::int64_t(t) * stride;
    float c = 1.0f, s = 0.0f;
    if (a.inv_freq != nullptr) {
        ninfer::ops::rope_sincos(float(a.positions[t]), a.inv_freq[i], &s, &c);
    }
    if (head < a.query_heads) {
        const float* x  = row + head * kD;
        const float x0  = x[i], x1 = x[i + half];
        const float inv = rsqrtf(block_sum(x0 * x0 + x1 * x1) / float(kD) + a.eps) * a.q_scale;
        const float n0 = x0 * inv, n1 = x1 * inv;
        float* q    = a.q_out + (std::int64_t(t) * a.query_heads + head) * kD;
        q[i]        = n0 * c - n1 * s;
        q[i + half] = n1 * c + n0 * s;
        return;
    }
    const int kh     = head - a.query_heads;
    const float* k   = row + (a.query_heads + kh) * kD;
    const float* v   = row + (a.query_heads + a.kv_heads + kh) * kD;
    const float k0   = k[i], k1 = k[i + half];
    const float kinv = rsqrtf(block_sum(k0 * k0 + k1 * k1) / float(kD) + a.eps);
    const float n0 = k0 * kinv, n1 = k1 * kinv;
    const int sequence = a.sequences != nullptr ? a.sequences[t] : a.sequence;
    const int stored   = a.slots != nullptr ? a.slots[t] : a.positions[t];
    const int slot     = a.ring != 0 ? stored % a.ring : stored;
    const std::int64_t at = std::int64_t(sequence) * a.seq_stride +
                            std::int64_t(kh) * a.head_stride + std::int64_t(slot) * kD;
    a.k_cache[at + i]        = __float2half(n0 * c - n1 * s);
    a.k_cache[at + i + half] = __float2half(n1 * c + n0 * s);
    a.v_cache[at + i]        = __float2half(v[i]);
    a.v_cache[at + i + half] = __float2half(v[i + half]);
}

__device__ __forceinline__ const std::uint8_t* row_codes(const KvPlaneView& p, int sequence,
                                                         int head, int slot);
__device__ __forceinline__ const std::uint8_t* row_scales(const KvPlaneView& p, int sequence,
                                                          int head, int slot);

// A quantized full block's decode: 64 threads a (token, head) block, as qkv_post_kernel; a
// query head turns its pair results through the rotated-query Hadamard when the key plane is
// rotated, and a KV head rounds K and V through F16 and encodes both rows into the planes.
template <KvCoding KC, KvCoding VC>
__global__ void qkv_post_quantized_kernel(QkvQuantizedArgs q) {
    ninfer::pdl::arch_enter_glue();
    const QkvArgs& a = q.qkv;
    const int t      = blockIdx.x;
    const int head   = blockIdx.y;
    constexpr int half = kD / 2;
    const int i      = threadIdx.x;
    const int lane   = i & 31;
    const int stride = 2 * (a.query_heads + a.kv_heads) * kD;
    const float* row = a.qkvg + std::int64_t(t) * stride;
    float c = 1.0f, s = 0.0f;
    if (a.inv_freq != nullptr) {
        ninfer::ops::rope_sincos(float(a.positions[t]), a.inv_freq[i], &s, &c);
    }
    __shared__ float smem_k[kD];
    __shared__ float smem_v[kD];
    if (head < a.query_heads) {
        const float* x  = row + head * kD;
        const float x0  = x[i], x1 = x[i + half];
        const float inv = rsqrtf(block_sum(x0 * x0 + x1 * x1) / float(kD) + a.eps) * a.q_scale;
        const float n0 = x0 * inv, n1 = x1 * inv;
        float* dest = a.q_out + (std::int64_t(t) * a.query_heads + head) * kD;
        if (!q.k_plane.rotated) {
            dest[i]        = n0 * c - n1 * s;
            dest[i + half] = n1 * c + n0 * s;
            return;
        }
        smem_k[i]        = n0 * c - n1 * s;
        smem_k[i + half] = n1 * c + n0 * s;
        __syncthreads();
        if (i < 32) {
            float v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) { v[r] = smem_k[lane + 32 * r]; }
            ops::kv128::hadamard128(v, lane);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dest[lane + 32 * r] = __fmul_rn(v[r], ops::kv128::kRotatedQueryScale);
            }
        }
        return;
    }
    const int kh   = head - a.query_heads;
    const float* k = row + (a.query_heads + kh) * kD;
    const float* v = row + (a.query_heads + a.kv_heads + kh) * kD;
    const float k0 = k[i], k1 = k[i + half];
    const float kinv = rsqrtf(block_sum(k0 * k0 + k1 * k1) / float(kD) + a.eps);
    const float n0 = k0 * kinv, n1 = k1 * kinv;
    // The staging rows held F16, so the encoded rows see the F16-rounded K and V.
    smem_k[i]        = __half2float(__float2half(n0 * c - n1 * s));
    smem_k[i + half] = __half2float(__float2half(n1 * c + n0 * s));
    smem_v[i]        = __half2float(__float2half(v[i]));
    smem_v[i + half] = __half2float(__float2half(v[i + half]));
    __syncthreads();
    if (i < 32) {
        const int sequence = q.sequences[t];
        const int slot     = a.positions[t];
        float kx[4], vx[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            kx[r] = smem_k[lane + 32 * r];
            vx[r] = smem_v[lane + 32 * r];
        }
        if (q.k_plane.rotated) {
            ops::kv128::hadamard128(kx, lane);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                kx[r] = __fmul_rn(kx[r], ops::kv128::kRotatedRowScale);
            }
        }
        ops::kv128::encode_row<KC>(
            kx, const_cast<std::uint8_t*>(row_codes(q.k_plane, sequence, kh, slot)),
            const_cast<std::uint8_t*>(row_scales(q.k_plane, sequence, kh, slot)), lane);
        ops::kv128::encode_row<VC>(
            vx, const_cast<std::uint8_t*>(row_codes(q.v_plane, sequence, kh, slot)),
            const_cast<std::uint8_t*>(row_scales(q.v_plane, sequence, kh, slot)), lane);
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void gate_kernel(GateArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.width) { return; }
    const std::int64_t at = std::int64_t(t) * a.width + j;
    const float x = a.attn != nullptr ? a.attn[at] : __bfloat162float(a.attn_bf16[at]);
    const float g = a.qkvg[std::int64_t(t) * a.qkvg_stride + a.gate + j];
    a.out[at]     = __float2bfloat16(x * sigmoid(g));
}

__global__ void build_mask_kernel(__half* mask, int tokens, int slots, int first, int ring,
                                  int window, const std::int32_t* __restrict__ starts, int shared) {
    ninfer::pdl::arch_enter_glue();
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (s >= slots) { return; }
    const int query = first + t;
    bool visible    = false;
    if (starts != nullptr && t >= shared) {
        const int base = first + shared;
        const int own  = first + starts[t];
        const int last = first + tokens - 1;
        const int p    = ring == 0 ? s : s <= last ? s + ((last - s) / ring) * ring : -1;
        if (p >= 0 && p < base) {
            visible = ring == 0 || p > query - (own - base) - window;
        } else if (p >= own && p <= query) {
            visible = ring == 0 || p > query - window;
        }
    } else if (ring == 0) {
        visible = s <= query;
    } else {
        const int last = first + tokens - 1;
        if (s <= last) {
            const int p = s + ((last - s) / ring) * ring; // latest position in slot s
            visible     = p <= query && p > query - window;
        }
    }
    mask[std::int64_t(t) * slots + s] = visible ? __float2half(0.0f) : __float2half(-INFINITY);
}

__global__ void ring_copy_kernel(RingCopyArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int p = a.begin + blockIdx.x, h = blockIdx.y;
    const std::int64_t src = h * a.src_head_stride + std::int64_t(p % a.src_ring) * a.head_dim;
    const std::int64_t dst = h * a.dst_head_stride + std::int64_t(p % a.dst_ring) * a.head_dim;
    for (int w = threadIdx.x; w < a.head_dim / 8; w += blockDim.x) {
        reinterpret_cast<uint4*>(a.dst_k + dst)[w] = reinterpret_cast<const uint4*>(a.src_k + src)[w];
        reinterpret_cast<uint4*>(a.dst_v + dst)[w] = reinterpret_cast<const uint4*>(a.src_v + src)[w];
    }
}

__global__ void f32_to_bf16_kernel(const float* in, __nv_bfloat16* out, std::int64_t n) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

__global__ void copy_floats_kernel(const float* __restrict__ in, float* __restrict__ out,
                                   std::int64_t n) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = in[i]; }
}

__global__ void swiglu_kernel(const float* __restrict__ x, int width,
                              __nv_bfloat16* __restrict__ out, int stride) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= width) { return; }
    const float* row = x + std::int64_t(t) * 2 * width;
    const float g = row[r], u = row[width + r];
    out[std::int64_t(t) * stride + r] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
}

__global__ void softcap_kernel(const float* __restrict__ plane, int stride, int vocab,
                               float multiplier, float cap, __nv_bfloat16* __restrict__ out,
                               int out_stride) {
    ninfer::pdl::arch_enter_glue();
    const int c = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab) { return; }
    const float x = plane[std::int64_t(c) * stride + i] * multiplier;
    out[std::int64_t(c) * out_stride + i] = __float2bfloat16(cap * tanhf(x / cap));
}

// ---- Decode attention ---------------------------------------------------------------------------
// Width 128, Group query heads per KV head (16, 8 or 4): block (row, kv head, split) of Group warps, warp h the
// group's query head h. A tile's 16 keys and values pass through shared memory once for all the
// heads (threads load the 512 key and value words, Group 8 taking two words each); lane l holds
// dimensions [4 l, 4 l + 4), and every warp keeps its own online softmax.
constexpr int kTile = 16;

__device__ __forceinline__ int decode_active_splits(int keys, int splits) {
    return min(splits, max(1, (keys + kTile - 1) / kTile));
}

template <int Width>
__device__ __forceinline__ void key_exchange(float (&v)[16], int lane) {
    const bool upper = (lane & (2 * Width)) != 0;
#pragma unroll
    for (int i = 0; i < Width; ++i) {
        const float send = upper ? v[i] : v[i + Width];
        const float keep = upper ? v[i + Width] : v[i];
        v[i]             = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 2 * Width);
    }
}

// The sums of 16 per-lane values over the warp: lanes 2j and 2j + 1 end with key
// (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) + (lane & 2 ? 1 : 0).
__device__ __forceinline__ float key_reduce16(float (&v)[16], int lane) {
    key_exchange<8>(v, lane);
    key_exchange<4>(v, lane);
    key_exchange<2>(v, lane);
    key_exchange<1>(v, lane);
    return v[0] + __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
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

// The paired grid owns exactly those splits with the same keys in both rows. A second
// grid handles the two causal tails and pairs that straddle a change of split size.
enum class SplitRows { Single, Pair, Remainder };

// Group: the query heads per KV head a rank runs -- 16 whole, or a slice when the ranks
// outnumber the KV heads and divide the group between the KV head's replicas (tensor
// parallelism).
template <KvCoding KC, KvCoding VC, int Group = 16, SplitRows Mode = SplitRows::Single,
          bool Tree = false>
__launch_bounds__(32 * Group) __global__ void decode_attention_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter();
    constexpr int kRows = Mode == SplitRows::Pair ? 2 : 1;
    const int b        = blockIdx.x * kRows;
    const int kv_head  = blockIdx.y;
    const int split    = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int position = a.positions[b];
    const int sequence = a.sequences[b];
    const int lo_all   = a.ring != 0 ? max(0, position - a.window + 1) : 0;
    const int n_all    = position + 1 - lo_all;
    // Page-screened (Single, linear only, host-gated): this split's tiles walk the selected
    // pages of this row's KV head instead of a contiguous range of keys; dense otherwise.
    const std::int64_t screen_idx = std::int64_t(b) * a.kv_heads + kv_head;
    const bool screened = Mode == SplitRows::Single && a.screen_pages != nullptr &&
                          a.screen_count != nullptr && a.ring == 0 &&
                          a.screen_count[screen_idx] > 0;
    int active = 0, chunk = 0, lo = 0, hi = 0;
    int screen_begin = 0, screen_end = 0;
    if (screened) {
        const int kept = a.screen_count[screen_idx];
        active         = min(a.splits, kept);
        if (split >= active) { return; }
        const int per = (kept + active - 1) / active;
        screen_begin  = split * per;
        screen_end    = min(kept, screen_begin + per);
    } else {
        active = decode_active_splits(n_all, a.splits);
        if (split >= active) { return; }
        chunk = ((n_all + active - 1) / active + kTile - 1) / kTile * kTile;
        lo    = lo_all + split * chunk;
        hi    = min(position + 1, lo + chunk);
    }

    if constexpr (Mode != SplitRows::Single) {
        const int peer = b ^ 1;
        bool shared    = false;
        if (peer < a.batch && a.sequences[peer] == sequence) {
            const int keys = a.positions[peer] + 1;
            const int n    = decode_active_splits(keys, a.splits);
            const int span = ((keys + n - 1) / n + kTile - 1) / kTile * kTile;
            shared = split < n && chunk == span && hi == min(keys, lo + span);
        }
        if (shared != (Mode == SplitRows::Pair)) { return; }
    }

    __shared__ __align__(16) __half k_s[kTile][kD];
    __shared__ __align__(16) __half v_s[kTile][kD];

    const int head = kv_head * Group + warp;
    struct Query {
        float q[4], acc[4] = {};
        float m = -INFINITY, l = 0.0f;
    };
    const auto load = [&](int row) {
        Query x;
        const float4 q = *reinterpret_cast<const float4*>(
            a.q + (std::int64_t(row) * a.query_heads + head) * kD + 4 * lane);
        x.q[0] = q.x * a.scale;
        x.q[1] = q.y * a.scale;
        x.q[2] = q.z * a.scale;
        x.q[3] = q.w * a.scale;
        return x;
    };
    Query first = load(b), second;
    if constexpr (kRows == 2) { second = load(b + 1); }

    const std::int64_t base =
        std::int64_t(sequence) * a.seq_stride + std::int64_t(kv_head) * a.head_stride;
    // 16-byte words of a tile: the 256 key words [0, 256) then the 256 value words [256, 512),
    // word w the row w / 16 and chunk w % 16. Group 16 has one word per thread; Group 8 and 4
    // take two and four.
    constexpr int kWords      = kD / 8;
    constexpr int kTileWords  = kTile * kWords;
    constexpr int kThreads    = 32 * Group;
    constexpr int kLoads      = 2 * kTileWords / kThreads;
    static_assert(2 * kTileWords % kThreads == 0, "whole words per thread");
    uint4 next[kLoads];
    const auto fetch = [&](int tile, int count) {
#pragma unroll
        for (int ld = 0; ld < kLoads; ++ld) {
            next[ld] = make_uint4(0, 0, 0, 0);
            const int idx = threadIdx.x + ld * kThreads;
            const int w   = idx % kTileWords;
            const int r   = w / kWords, c = w % kWords;
            if (r >= count) { continue; }
            int p = tile + r;
            if constexpr (Tree) {
                // Keep the chain's logical positions and split boundaries. Only remap
                // the new tokens, whose physical rows need not be consecutive.
                const int start = a.positions[0];
                if (p > start) {
                    unsigned bits = a.paths[b];
                    for (int n = p - start; n > 0; --n) { bits &= bits - 1; }
                    p = start + __ffs(bits) - 1;
                }
            }
            const int slot = a.ring != 0 ? p % a.ring : p;
            if (idx < kTileWords) {
                if constexpr (KC == KvCoding::F16) {
                    next[ld] = *reinterpret_cast<const uint4*>(a.k_cache + base +
                                                               std::int64_t(slot) * kD + c * 8);
                } else {
                    next[ld] = ops::kv128::chunk_bits<KC>(
                        row_codes(a.k_plane, sequence, kv_head, slot),
                        row_scales(a.k_plane, sequence, kv_head, slot), c);
                }
            } else {
                if constexpr (VC == KvCoding::F16) {
                    next[ld] = *reinterpret_cast<const uint4*>(a.v_cache + base +
                                                               std::int64_t(slot) * kD + c * 8);
                } else {
                    next[ld] = ops::kv128::chunk_bits<VC>(
                        row_codes(a.v_plane, sequence, kv_head, slot),
                        row_scales(a.v_plane, sequence, kv_head, slot), c);
                }
            }
        }
    };
    const int lane_key = ((lane & 16) ? 8 : 0) + ((lane & 8) ? 4 : 0) + ((lane & 4) ? 2 : 0) +
                         ((lane & 2) ? 1 : 0);
    constexpr int kTilesPerPage = kScreenPageTokens / kTile;
    const auto tile_pos = [&](int ti) {
        if (!screened) { return lo + ti * kTile; }
        const int page = a.screen_pages[screen_idx * a.screen_budget + screen_begin +
                                        ti / kTilesPerPage];
        return page * kScreenPageTokens + (ti % kTilesPerPage) * kTile;
    };
    const auto tile_count = [&](int ti) {
        const int p = tile_pos(ti);
        return screened ? min(kTile, position + 1 - p) : min(kTile, hi - p);
    };
    const int n_tiles = screened ? (screen_end - screen_begin) * kTilesPerPage
                                 : (hi - lo + kTile - 1) / kTile;
    if (n_tiles > 0 && tile_count(0) > 0) { fetch(tile_pos(0), tile_count(0)); }
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int tile  = tile_pos(ti);
        const int count = tile_count(ti);
        if (count <= 0) { continue; } // a screened page's tiles past the last key
#pragma unroll
        for (int ld = 0; ld < kLoads; ++ld) {
            const int idx = threadIdx.x + ld * kThreads;
            const int w   = idx % kTileWords;
            const int r   = w / kWords, c = w % kWords;
            if (idx < kTileWords) {
                if constexpr (KC == KvCoding::F16) {
                    *reinterpret_cast<uint4*>(&k_s[r][c * 8]) = next[ld];
                } else {
                    *reinterpret_cast<uint4*>(&k_s[r][c * 8]) =
                        ops::kv128::chunk_decode<KC>(next[ld]);
                }
            } else {
                if constexpr (VC == KvCoding::F16) {
                    *reinterpret_cast<uint4*>(&v_s[r][c * 8]) = next[ld];
                } else {
                    *reinterpret_cast<uint4*>(&v_s[r][c * 8]) =
                        ops::kv128::chunk_decode<VC>(next[ld]);
                }
            }
        }
        __syncthreads();
        if (ti + 1 < n_tiles && tile_count(ti + 1) > 0) { fetch(tile_pos(ti + 1), tile_count(ti + 1)); }
        float part[kTile], other[kTile];
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            const uint2 word = *reinterpret_cast<const uint2*>(&k_s[kk][4 * lane]);
            const float2 f0  = __half22float2(*reinterpret_cast<const __half2*>(&word.x));
            const float2 f1  = __half22float2(*reinterpret_cast<const __half2*>(&word.y));
            const auto dot = [&](const Query& x) {
                return x.q[0] * f0.x + x.q[1] * f0.y + x.q[2] * f1.x + x.q[3] * f1.y;
            };
            part[kk] = dot(first);
            if constexpr (kRows == 2) { other[kk] = dot(second); }
        }
        const auto update = [&](Query& x, float (&dots)[kTile]) {
            const float score = key_reduce16(dots, lane);
            const float sc    = lane_key < count ? score : -INFINITY;
            float m_tile      = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, o));
            }
            const float m_new = fmaxf(x.m, m_tile);
            const float scale = expf(x.m - m_new);
            const float p     = lane_key < count ? expf(sc - m_new) : 0.0f;
            x.l = x.l * scale + 0.5f * warp_sum(p); // two lanes per probability
            x.m = m_new;
#pragma unroll
            for (int j = 0; j < 4; ++j) { x.acc[j] *= scale; }
            return p;
        };
        const float p = update(first, part);
        float p2 = 0.0f;
        if constexpr (kRows == 2) { p2 = update(second, other); }
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            const int src = ((kk & 8) ? 16 : 0) | ((kk & 4) ? 8 : 0) | ((kk & 2) ? 4 : 0) |
                            ((kk & 1) ? 2 : 0);
            const float pk = __shfl_sync(0xFFFFFFFFu, p, src);
            float pk2 = 0.0f;
            if constexpr (kRows == 2) { pk2 = __shfl_sync(0xFFFFFFFFu, p2, src); }
            const uint2 word = *reinterpret_cast<const uint2*>(&v_s[kk][4 * lane]);
            const float2 f0  = __half22float2(*reinterpret_cast<const __half2*>(&word.x));
            const float2 f1  = __half22float2(*reinterpret_cast<const __half2*>(&word.y));
            const auto add = [&](Query& x, float weight) {
                x.acc[0] += weight * f0.x;
                x.acc[1] += weight * f0.y;
                x.acc[2] += weight * f1.x;
                x.acc[3] += weight * f1.y;
            };
            add(first, pk);
            if constexpr (kRows == 2) { add(second, pk2); }
        }
        __syncthreads();
    }
    // Partials: [B][Hq][splits] rows of D, then [B][Hq][splits] (m, l) pairs.
    const std::int64_t rows = std::int64_t(a.batch) * a.query_heads * a.splits;
    const auto store = [&](const Query& x, int index) {
        const auto row = (std::int64_t(index) * a.query_heads + head) * a.splits + split;
        *reinterpret_cast<float4*>(a.partial + row * kD + 4 * lane) =
            make_float4(x.acc[0], x.acc[1], x.acc[2], x.acc[3]);
        if (lane == 0) {
            a.partial[rows * kD + 2 * row]     = x.m;
            a.partial[rows * kD + 2 * row + 1] = x.l;
        }
    };
    store(first, b);
    if constexpr (kRows == 2) { store(second, b + 1); }
}

// Block (head, row): merges one query head's splits, thread d the output's dimension d, and gates
// it. M = max_s m_s, l = sum_s l_s exp(m_s - M).
constexpr int kCombineThreads = kD; // at least the largest split count

__global__ void decode_combine_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int head = blockIdx.x, b = blockIdx.y;
    const int d    = threadIdx.x;
    const std::int64_t rows  = std::int64_t(a.batch) * a.query_heads * a.splits;
    const std::int64_t first = (std::int64_t(b) * a.query_heads + head) * a.splits;
    const int position = a.positions[b];
    const int lo_all   = a.ring != 0 ? max(0, position - a.window + 1) : 0;
    // A screened split grid partitions the selected pages, not the keys.
    const int group   = a.query_heads / a.kv_heads;
    const int kept    = a.screen_count != nullptr
                            ? a.screen_count[std::int64_t(b) * a.kv_heads + head / group]
                            : 0;
    const int active  = kept > 0 && a.ring == 0 ? min(a.splits, kept)
                                               : decode_active_splits(position + 1 - lo_all, a.splits);
    __shared__ float weight[kCombineThreads];
    __shared__ float max_s, inv_l;
    const int s0   = threadIdx.x;
    const float ms = s0 < active ? a.partial[rows * kD + 2 * (first + s0)] : -INFINITY;
    float m        = ms;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o)); }
    if ((threadIdx.x & 31) == 0) { weight[threadIdx.x >> 5] = m; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float all = -INFINITY;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) { all = fmaxf(all, weight[w]); }
        max_s = all;
    }
    __syncthreads();
    const float w_s = ms != -INFINITY ? expf(ms - max_s) : 0.0f;
    const float l_s = w_s != 0.0f ? a.partial[rows * kD + 2 * (first + s0) + 1] * w_s : 0.0f;
    const float l   = block_sum(l_s);
    weight[threadIdx.x] = w_s;
    if (threadIdx.x == 0) { inv_l = 1.0f / l; }
    __syncthreads();
    float o = 0.0f;
    for (int s = 0; s < active; ++s) {
        const float w = weight[s];
        if (w != 0.0f) { o += a.partial[(first + s) * kD + d] * w; }
    }
    const int j   = head * kD + d;
    const float g = a.gate[std::int64_t(b) * a.gate_stride + j];
    a.out[std::int64_t(b) * a.query_heads * kD + j] = __float2bfloat16(o * inv_l * sigmoid(g));
}

// ---- Decode page-screening ------------------------------------------------------------------------
// Page statistics: per 64-token page of a KV head, the accumulated K sum and the largest |K_d|
// over the page's rows (built by update_page_stats_* on every KV write). A page's centroid is
// sum / (rows in the page); for a query q (already scaled) the page's scores obey
//   q . k <= q . centroid + ||q||_1 * (max|K| + ||centroid||_inf)   for every row k of the page,
// so the right-hand side ranks pages by an upper bound of their attention score. The FMM-2
// foundation accumulates the same rows' K^2 and per-dimension interval (k_box) so a page's
// mean and diagonal variance, and a bound over its whole key box, follow without a rescan.

// The box buffers start byte-filled with 0x7F/0xFF sentinels (a huge finite value and a NaN
// bit pattern), so a NaN start is treated as +inf/-inf: the first row always wins.
__device__ __forceinline__ float atomic_min_float(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old, wanted;
    do {
        old    = *addr_i;
        wanted = (__isnan(__int_as_float(old)) || val < __int_as_float(old))
                     ? __float_as_int(val)
                     : old;
    } while (atomicCAS(addr_i, old, wanted) != old);
    return __int_as_float(old);
}

__device__ __forceinline__ float atomic_max_float(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old, wanted;
    do {
        old    = *addr_i;
        wanted = (__isnan(__int_as_float(old)) || val > __int_as_float(old))
                     ? __float_as_int(val)
                     : old;
    } while (atomicCAS(addr_i, old, wanted) != old);
    return __int_as_float(old);
}

__global__ void update_page_stats_f16_kernel(PageStatsF16Args a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int slot = a.slots != nullptr ? a.slots[t] : a.positions[t];
    const int seq  = a.sequences != nullptr ? a.sequences[t] : a.sequence;
    const float v  = __half2float(a.k_cache[std::int64_t(seq) * a.seq_stride +
                                           std::int64_t(head) * a.head_stride +
                                           std::int64_t(slot) * kD + d]);
    const std::int64_t at = (std::int64_t(seq) * a.heads + head) * a.pages + (slot >> 6);
    if (a.sum != nullptr) { atomicAdd(&a.sum[at * kD + d], v); }
    if (a.fmm_sum != nullptr) { atomicAdd(&a.fmm_sum[at * kD + d], v); }
    if (a.max_abs != nullptr) {
        // max_abs holds non-negative values, whose float bits order as unsigned integers.
        atomicMax(reinterpret_cast<unsigned int*>(&a.max_abs[at]), __float_as_uint(fabsf(v)));
    }
    if (a.sum2 != nullptr) { atomicAdd(&a.sum2[at * kD + d], v * v); }
    if (a.box_min != nullptr) { atomic_min_float(&a.box_min[at * kD + d], v); }
    if (a.box_max != nullptr) { atomic_max_float(&a.box_max[at * kD + d], v); }
}

template <KvCoding C>
__global__ void update_page_stats_plane_kernel(PageStatsPlaneArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, head = blockIdx.y, chunk = threadIdx.x; // 16 chunks of 8 dims
    const int slot = a.positions[t];
    const int seq  = a.sequences != nullptr ? a.sequences[t] : a.sequence;
    const uint4 word = ops::kv128::chunk_word<C>(row_codes(a.k_plane, seq, head, slot),
                                                 row_scales(a.k_plane, seq, head, slot), chunk);
    const __half* vals = reinterpret_cast<const __half*>(&word);
    const std::int64_t at = (std::int64_t(seq) * a.heads + head) * a.pages + (slot >> 6);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = __half2float(vals[j]);
        if (a.sum != nullptr) { atomicAdd(&a.sum[at * kD + 8 * chunk + j], v); }
        if (a.fmm_sum != nullptr) { atomicAdd(&a.fmm_sum[at * kD + 8 * chunk + j], v); }
        if (a.max_abs != nullptr) {
            atomicMax(reinterpret_cast<unsigned int*>(&a.max_abs[at]), __float_as_uint(fabsf(v)));
        }
        if (a.sum2 != nullptr) { atomicAdd(&a.sum2[at * kD + 8 * chunk + j], v * v); }
        if (a.box_min != nullptr) { atomic_min_float(&a.box_min[at * kD + 8 * chunk + j], v); }
        if (a.box_max != nullptr) { atomic_max_float(&a.box_max[at * kD + 8 * chunk + j], v); }
    }
}

__global__ void update_page_vmean_f16_kernel(PageStatsV16Args a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int slot = a.slots != nullptr ? a.slots[t] : a.positions[t];
    const int seq  = a.sequences != nullptr ? a.sequences[t] : a.sequence;
    const float v  = __half2float(a.v_cache[std::int64_t(seq) * a.seq_stride +
                                           std::int64_t(head) * a.head_stride +
                                           std::int64_t(slot) * kD + d]);
    const std::int64_t at = (std::int64_t(seq) * a.heads + head) * a.pages + (slot >> 6);
    atomicAdd(&a.vmean[at * kD + d], v);
}

template <KvCoding C>
__global__ void update_page_vmean_plane_kernel(PageStatsVPlaneArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, head = blockIdx.y, chunk = threadIdx.x; // 16 chunks of 8 dims
    const int slot = a.positions[t];
    const int seq  = a.sequences != nullptr ? a.sequences[t] : a.sequence;
    const uint4 word = ops::kv128::chunk_word<C>(row_codes(a.v_plane, seq, head, slot),
                                                 row_scales(a.v_plane, seq, head, slot), chunk);
    const __half* vals = reinterpret_cast<const __half*>(&word);
    const std::int64_t at = (std::int64_t(seq) * a.heads + head) * a.pages + (slot >> 6);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        atomicAdd(&a.vmean[at * kD + 8 * chunk + j], __half2float(vals[j]));
    }
}

__device__ float block_max(float v) {
    __shared__ float partial[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o)); }
    __syncthreads();
    if (lane == 0) { partial[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        float s = lane < int(blockDim.x >> 5) ? partial[lane] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) { s = fmaxf(s, __shfl_xor_sync(0xFFFFFFFFu, s, o)); }
        if (lane == 0) { total = s; }
    }
    __syncthreads();
    return total;
}

// One block (128 threads, one dimension each) per (row, kv head): scores every page by the
// bound above, worst over the KV head's query heads. Rows with no more pages than the budget
// keep count 0 and stay dense.
__global__ void decode_screen_score_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int idx = blockIdx.x;
    const int b   = idx / a.kv_heads, h = idx % a.kv_heads;
    const int position = a.positions[b];
    const int seq      = a.sequences[b];
    const int num_pages = (position + 1 + kScreenPageTokens - 1) / kScreenPageTokens;
    a.screen_count[idx] = 0;
    if (num_pages <= a.screen_budget || a.screen_max_pages <= 0) { return; }
    const int group = a.query_heads / a.kv_heads;
    const std::int64_t stats_head = (std::int64_t(seq) * a.kv_heads + h) * a.screen_max_pages;
    float* score_row = a.screen_scores + std::int64_t(idx) * a.screen_max_pages;
    __shared__ float q1[16];
    if (threadIdx.x == 0) {
#pragma unroll
        for (int g = 0; g < 16; ++g) { q1[g] = 0.0f; }
    }
    __syncthreads();
    // q1[g] for every query head of the group (one block reduction per head).
    for (int g = 0; g < group; ++g) {
        const float v = fabsf(a.q[(std::int64_t(b) * a.query_heads + h * group + g) * kD +
                                  threadIdx.x] *
                              a.scale);
        const float total = block_sum(v);
        if (threadIdx.x == 0) { q1[g] = total; }
    }
    __syncthreads();
    for (int page = 0; page < num_pages; ++page) {
        const int count = page + 1 < num_pages ? kScreenPageTokens : position + 1 - page * kScreenPageTokens;
        const float* sum_row = a.screen_sum + (stats_head + page) * kD + threadIdx.x;
        const float centroid = sum_row[0] / float(count);
        const float centroid_inf = block_max(fabsf(centroid));
        const float radius = a.screen_max[stats_head + page] + centroid_inf;
        float bound = -INFINITY;
        for (int g = 0; g < group; ++g) {
            const float dot = block_sum(a.q[(std::int64_t(b) * a.query_heads + h * group + g) * kD +
                                            threadIdx.x] *
                                        a.scale *
                                        centroid);
            bound = fmaxf(bound, dot + q1[g] * radius);
        }
        if (threadIdx.x == 0) { score_row[page] = bound; }
    }
}

// One block per (row, kv head): the sink (page 0) and the last page always, then the
// top-(budget - 2) distant pages by score, in descending score order.
__global__ void decode_screen_select_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int idx = blockIdx.x;
    const int b   = idx / a.kv_heads;
    const int position = a.positions[b];
    const int num_pages = (position + 1 + kScreenPageTokens - 1) / kScreenPageTokens;
    if (num_pages <= a.screen_budget || num_pages <= 2 || a.screen_max_pages > 16384) { return; }
    __shared__ unsigned char selected[16384];
    if (threadIdx.x < num_pages) { selected[threadIdx.x] = 0; }
    __syncthreads();
    std::int32_t* out = a.screen_pages + std::int64_t(idx) * a.screen_budget;
    out[0] = 0;
    out[1] = num_pages - 1;
    if (threadIdx.x == 0) { selected[0] = 1; selected[num_pages - 1] = 1; }
    __syncthreads();
    const float* scores = a.screen_scores + std::int64_t(idx) * a.screen_max_pages;
    int n = 2;
    for (int pick = 0; pick < a.screen_budget - 2; ++pick) {
        // Argmax over the unselected distant pages, by block reduction.
        float best_v = -INFINITY;
        int best_p   = -1;
        for (int p = threadIdx.x + 1; p < num_pages - 1; p += blockDim.x) {
            if (!selected[p] && scores[p] > best_v) { best_v = scores[p]; best_p = p; }
        }
        __shared__ float warp_v[4];
        __shared__ int warp_p[4];
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, o);
            const int op   = __shfl_xor_sync(0xFFFFFFFFu, best_p, o);
            if (ov > best_v || (ov == best_v && op != -1 && (best_p == -1 || op < best_p))) {
                best_v = ov;
                best_p = op;
            }
        }
        if (lane == 0) { warp_v[warp] = best_v; warp_p[warp] = best_p; }
        __syncthreads();
        __shared__ bool done;
        if (threadIdx.x == 0) {
            int p = -1;
            float v = -INFINITY;
            for (int w = 0; w < int(blockDim.x >> 5); ++w) {
                if (warp_v[w] > v || (warp_v[w] == v && warp_p[w] != -1 && (p == -1 || warp_p[w] < p))) {
                    v = warp_v[w];
                    p = warp_p[w];
                }
            }
            done = p < 0;
            if (p >= 0) {
                out[n++] = p;
                selected[p] = 1;
            }
        }
        __syncthreads();
        if (done) { break; }
    }
    if (threadIdx.x == 0) { a.screen_count[idx] = n; }
}

// ---- Quantized KV planes ------------------------------------------------------------------------

constexpr int kStoreWarps = 4; // warps per block, one (row, head) each

template <KvCoding C>
__launch_bounds__(kStoreWarps * 32) __global__ void kv_store_kernel(KvStoreArgs a) {
    ninfer::pdl::arch_enter_glue();
    __shared__ float scratch[kStoreWarps][kD]; // Nvfp4G16's encoder: a warp's row
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int unit = blockIdx.x * kStoreWarps + warp;
    if (unit >= a.rows * a.heads) { return; }
    const int head     = unit % a.heads;
    const int r        = unit / a.heads;
    const int slot     = a.dst_slots != nullptr ? a.dst_slots[r] : a.dst_first + r;
    const int sequence = a.sequences != nullptr ? a.sequences[r] : a.sequence;
    const __half* src  = a.src + head * a.src_head_stride + std::int64_t(a.src_first + r) * kD;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { x[i] = __half2float(src[lane + 32 * i]); }
    if (a.dst.rotated) {
        ops::kv128::hadamard128(x, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) { x[i] = __fmul_rn(x[i], ops::kv128::kRotatedRowScale); }
    }
    ops::kv128::encode_row<C>(x, const_cast<std::uint8_t*>(row_codes(a.dst, sequence, head, slot)),
                              const_cast<std::uint8_t*>(row_scales(a.dst, sequence, head, slot)),
                              lane, scratch[warp]);
}

template <KvCoding C>
__global__ void kv_load_kernel(KvLoadArgs a) {
    ninfer::pdl::arch_enter();
    constexpr int kChunks = kD / 8;
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n = std::int64_t(a.end - a.begin) * a.heads * kChunks;
    if (i >= n) { return; }
    const int c    = int(i % kChunks);
    const int head = int(i / kChunks % a.heads);
    const int slot = a.begin + int(i / kChunks / a.heads);
    *reinterpret_cast<uint4*>(a.dst + head * a.dst_head_stride + std::int64_t(slot) * kD + 8 * c) =
        ops::kv128::chunk_word<C>(row_codes(a.src, a.sequence, head, slot),
                                  row_scales(a.src, a.sequence, head, slot), c);
}

} // namespace

void embed(const TokenRows& table, const std::int32_t* ids, int tokens, float eps, float* h,
           __nv_bfloat16* raw, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    ninfer::pdl::launch_arch(tokens, row_threads(table.k), 0, stream, embed_kernel, table, ids,
                             eps, h, raw);
    check_launch("embed");
}

void rms_norm(const float* x, const float* w, int hidden, int tokens, float eps,
              __nv_bfloat16* out, float* f32, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    ninfer::pdl::launch_arch(tokens, row_threads(hidden), 0, stream, rms_norm_kernel, x, w, hidden,
                             eps, out, f32);
    check_launch("rms_norm");
}

void scatter_rows(const float* src, const std::int32_t* rows, int count, int hidden, float* h,
                  cudaStream_t stream) {
    if (count <= 0) { return; }
    ninfer::pdl::launch_arch(count, 256, 0, stream, scatter_rows_kernel, src, rows, hidden, h);
    check_launch("scatter_rows");
}

void tail(const TailArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    if (args.lora.count) {
        ninfer::pdl::launch_arch(args.tokens, row_threads(args.hidden), 0, stream,
                                 tail_kernel<true>, args);
    } else {
        ninfer::pdl::launch_arch(args.tokens, row_threads(args.hidden), 0, stream,
                                 tail_kernel<false>, args);
    }
    check_launch("tail");
}

void qkv_post(const QkvArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    const dim3 grid(args.tokens, args.query_heads + args.kv_heads, 1);
    ninfer::pdl::launch_arch(grid, kD / 2, 0, stream, qkv_post_kernel, args);
    check_launch("qkv_post");
}

void qkv_post_quantized(const QkvQuantizedArgs& args, cudaStream_t stream) {
    if (args.qkv.tokens <= 0) { return; }
    const dim3 grid(args.qkv.tokens, args.qkv.query_heads + args.qkv.kv_heads, 1);
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, kD / 2, 0, stream, kernel, args);
    };
    const KvCoding kc = args.k_plane.coding, vc = args.v_plane.coding;
    if (kc == KvCoding::Int8G64 && vc == KvCoding::Int8G64) {
        launch(qkv_post_quantized_kernel<KvCoding::Int8G64, KvCoding::Int8G64>);
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int4G32) {
        launch(qkv_post_quantized_kernel<KvCoding::Int8G64, KvCoding::Int4G32>);
    } else if (kc == KvCoding::Lloyd4 && vc == KvCoding::Int4G32) {
        launch(qkv_post_quantized_kernel<KvCoding::Lloyd4, KvCoding::Int4G32>);
    } else {
        throw std::invalid_argument("muse_glimmer qkv_post_quantized: no kernel for these KV "
                                    "codings");
    }
    check_launch("qkv_post_quantized");
}

void gate(const GateArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    const dim3 grid(blocks_for(args.width, 256), args.tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, gate_kernel, args);
    check_launch("gate");
}

void build_mask(__half* mask, int tokens, int slots, int first, int ring, int window,
                cudaStream_t stream, const std::int32_t* starts, int shared) {
    const dim3 grid(blocks_for(slots, 256), tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, build_mask_kernel, mask, tokens, slots, first,
                             ring, window, starts, shared);
    check_launch("build_mask");
}

void ring_copy(const RingCopyArgs& a, cudaStream_t stream) {
    if (a.end <= a.begin) { return; }
    if (a.head_dim % 8 != 0) { throw std::invalid_argument("muse_glimmer ring_copy: head width"); }
    ninfer::pdl::launch_arch(dim3(a.end - a.begin, a.kv_heads, 1), 64, 0, stream, ring_copy_kernel,
                             a);
    check_launch("ring_copy");
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, f32_to_bf16_kernel, in, out, n);
    check_launch("f32_to_bf16");
}

void copy_floats(const float* src, float* dst, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, copy_floats_kernel, src, dst, n);
    check_launch("copy_floats");
}

void swiglu(const float* x, int tokens, int width, __nv_bfloat16* out, int stride,
            cudaStream_t stream) {
    if (tokens <= 0) { return; }
    const dim3 grid(blocks_for(width, 256), tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, swiglu_kernel, x, width, out, stride);
    check_launch("swiglu");
}

void softcap(const float* plane, int stride, int vocab, int columns, float multiplier, float cap,
             __nv_bfloat16* out, int out_stride, cudaStream_t stream) {
    if (columns <= 0 || vocab <= 0) { return; }
    const dim3 grid(blocks_for(vocab, 256), columns, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, softcap_kernel, plane, stride, vocab,
                             multiplier, cap, out, out_stride);
    check_launch("softcap");
}

std::size_t decode_attention_workspace_floats(int batch, int query_heads, int splits) {
    const std::size_t rows = std::size_t(batch) * query_heads * splits;
    return rows * kD + 2 * rows;
}

// A thread owns one vector of one head in a single plane for the entire path.
// The source rows increase strictly, so an earlier write cannot overwrite a later read.
__global__ void compact_tree_kernel(TreeCommit a) {
    ninfer::pdl::arch_enter();
    const auto& layer = a.layers[blockIdx.x];
    const int h = blockIdx.y / 2;
    auto* plane = (blockIdx.y & 1 ? layer.values : layer.keys) + h * layer.stride;
    auto* vectors = reinterpret_cast<uint4*>(plane) + threadIdx.x;
    for (int i = 1; i < a.count; ++i) {
        if (a.path[i] == i) { continue; }
        int dst = a.base + i, src = a.base + a.path[i];
        if (layer.ring) {
            dst %= layer.ring;
            src %= layer.ring;
        }
        vectors[dst * (kD / 8)] = vectors[src * (kD / 8)];
    }
}

void compact_tree(const TreeCommit& args, cudaStream_t stream) {
    ninfer::pdl::launch_arch(dim3(args.blocks, 2 * args.heads), kD / 8, 0, stream,
                             compact_tree_kernel, args);
    check_launch("compact_tree");
}

// The decode attention launches for one query-head group: Group is the query heads per KV head a
// rank runs (a tensor-parallel rank with more ranks than KV heads runs a slice of the group),
// Mode the paired grid's rows and Tree the verification tree's path remap (F16 only).
template <KvCoding KC, KvCoding VC, SplitRows Mode, bool Tree, int Group>
void launch_decode_attention(const DecodeAttentionArgs& args, dim3 grid, cudaStream_t stream) {
    ninfer::pdl::launch_arch(grid, 32 * Group, 0, stream,
                             decode_attention_kernel<KC, VC, Group, Mode, Tree>, args);
}

template <int Group>
void launch_decode(const DecodeAttentionArgs& args, dim3 grid, cudaStream_t stream) {
    const KvCoding kc = args.k_plane.coding, vc = args.v_plane.coding;
    if (args.paths) {
        if (kc != KvCoding::F16 || vc != KvCoding::F16 || args.batch > 32) {
            throw std::invalid_argument("tree attention needs F16 and at most 32 rows");
        }
        launch_decode_attention<KvCoding::F16, KvCoding::F16, SplitRows::Single, true, Group>(
            args, grid, stream);
    } else if (kc == KvCoding::F16 && vc == KvCoding::F16) {
        launch_decode_attention<KvCoding::F16, KvCoding::F16, SplitRows::Single, false, Group>(
            args, grid, stream);
    } else if (args.ring != 0) {
        throw std::invalid_argument("muse_glimmer decode attention: quantized planes are linear "
                                    "caches");
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int8G64) {
        if (args.pair_rows && args.batch >= 2) {
            const dim3 pairs(args.batch / 2, args.kv_heads, args.splits);
            launch_decode_attention<KvCoding::Int8G64, KvCoding::Int8G64, SplitRows::Pair, false,
                                    Group>(args, pairs, stream);
            launch_decode_attention<KvCoding::Int8G64, KvCoding::Int8G64, SplitRows::Remainder,
                                    false, Group>(args, grid, stream);
        } else {
            launch_decode_attention<KvCoding::Int8G64, KvCoding::Int8G64, SplitRows::Single,
                                    false, Group>(args, grid, stream);
        }
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::Int8G64, KvCoding::Int4G32, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else if (kc == KvCoding::Lloyd4 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::Lloyd4, KvCoding::Int4G32, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Fp8Row) {
        launch_decode_attention<KvCoding::Fp8Row, KvCoding::Fp8Row, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else if (kc == KvCoding::Nvfp4G16 && vc == KvCoding::Nvfp4G16) {
        launch_decode_attention<KvCoding::Nvfp4G16, KvCoding::Nvfp4G16, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Nvfp4G16) {
        launch_decode_attention<KvCoding::Fp8Row, KvCoding::Nvfp4G16, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else if (kc == KvCoding::Mxfp8 && vc == KvCoding::Mxfp8) {
        launch_decode_attention<KvCoding::Mxfp8, KvCoding::Mxfp8, SplitRows::Single, false, Group>(
            args, grid, stream);
    } else if (kc == KvCoding::Int4E8 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::Int4E8, KvCoding::Int4G32, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else if (kc == KvCoding::RootE8 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::RootE8, KvCoding::Int4G32, SplitRows::Single, false,
                                Group>(args, grid, stream);
    } else {
        throw std::invalid_argument("muse_glimmer decode attention: no kernel for these KV "
                                    "codings");
    }
}


// The Single-row, non-tree decode launch for one group, by runtime coding (the screening
// pass's shape): every coding launch_decode handles without pairing or a tree.
template <int Group>
void launch_single_decode(const DecodeAttentionArgs& args, dim3 grid, cudaStream_t stream) {
    const KvCoding kc = args.k_plane.coding, vc = args.v_plane.coding;
    if (kc == KvCoding::F16 && vc == KvCoding::F16) {
        launch_decode_attention<KvCoding::F16, KvCoding::F16, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int8G64) {
        launch_decode_attention<KvCoding::Int8G64, KvCoding::Int8G64, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::Int8G64, KvCoding::Int4G32, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Lloyd4 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::Lloyd4, KvCoding::Int4G32, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Fp8Row) {
        launch_decode_attention<KvCoding::Fp8Row, KvCoding::Fp8Row, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Nvfp4G16 && vc == KvCoding::Nvfp4G16) {
        launch_decode_attention<KvCoding::Nvfp4G16, KvCoding::Nvfp4G16, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Nvfp4G16) {
        launch_decode_attention<KvCoding::Fp8Row, KvCoding::Nvfp4G16, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Mxfp8 && vc == KvCoding::Mxfp8) {
        launch_decode_attention<KvCoding::Mxfp8, KvCoding::Mxfp8, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::Int4E8 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::Int4E8, KvCoding::Int4G32, SplitRows::Single, false, Group>(args, grid, stream);
    } else if (kc == KvCoding::RootE8 && vc == KvCoding::Int4G32) {
        launch_decode_attention<KvCoding::RootE8, KvCoding::Int4G32, SplitRows::Single, false, Group>(args, grid, stream);
    } else {
        throw std::invalid_argument("muse_glimmer decode attention: no kernel for these KV "
                                    "codings");
    }
}

void decode_attention(const DecodeAttentionArgs& args, cudaStream_t stream) {
    if (args.kv_heads <= 0 || args.query_heads % args.kv_heads != 0 || args.gate == nullptr ||
        args.splits < 1 || args.splits > kCombineThreads) {
        throw std::invalid_argument("muse_glimmer decode attention: a whole query-head group per "
                                    "KV head, a gate and 1..128 splits");
    }
    const int group = args.query_heads / args.kv_heads;
    if (group != 16 && group != 8 && group != 4) {
        throw std::invalid_argument("muse_glimmer decode attention: unsupported query heads per "
                                    "KV head (" + std::to_string(group) + ")");
    }
    if (args.batch <= 0) { return; }
    const dim3 grid(args.batch, args.kv_heads, args.splits);
    // Page-screening: score and select the pages first, then a Single-row pass over the
    // selected pages only. Anything without the statistics, a ring, a tree or paired rows
    // stays on the dense launch below, bit for bit.
    const bool screening = args.screen_sum != nullptr && args.screen_max != nullptr &&
                           args.screen_scores != nullptr && args.screen_pages != nullptr &&
                           args.screen_count != nullptr && args.screen_budget >= 2 &&
                           args.screen_max_pages > 0 && args.ring == 0 && args.paths == nullptr &&
                           !args.pair_rows;
    if (screening) {
        ninfer::pdl::launch_arch(dim3(std::int64_t(args.batch) * args.kv_heads), kD, 0, stream,
                                 decode_screen_score_kernel, args);
        check_launch("decode_screen_score");
        ninfer::pdl::launch_arch(dim3(std::int64_t(args.batch) * args.kv_heads), kD, 0, stream,
                                 decode_screen_select_kernel, args);
        check_launch("decode_screen_select");
        if (group == 16) {
            launch_single_decode<16>(args, grid, stream);
        } else if (group == 8) {
            launch_single_decode<8>(args, grid, stream);
        } else {
            launch_single_decode<4>(args, grid, stream);
        }
    } else if (group == 16) {
        launch_decode<16>(args, grid, stream);
    } else if (group == 8) {
        launch_decode<8>(args, grid, stream);
    } else {
        launch_decode<4>(args, grid, stream);
    }
    check_launch("decode_attention");
    ninfer::pdl::launch_arch(dim3(args.query_heads, args.batch, 1), kCombineThreads, 0, stream,
                             decode_combine_kernel, args);
    check_launch("decode_combine");
}

int decode_screen_budget() {
    if (const char* text = std::getenv("NINFER_MUSE_DECODE_SCREEN_PAGES")) {
        char* end = nullptr;
        const long v = std::strtol(text, &end, 10);
        if (end != text && v > 0) { return int(v); }
    }
    return 0;
}

bool fmm_stats_enabled() {
    if (const char* text = std::getenv("NINFER_MUSE_FMM_STATS")) {
        if (text[0] == '\0') { return false; }
        const std::string v(text);
        return v != "0" && v != "off" && v != "false" && v != "OFF" && v != "FALSE";
    }
    return false;
}

void update_page_stats_f16(const PageStatsF16Args& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.heads <= 0 || args.pages <= 0 || args.k_cache == nullptr ||
        args.positions == nullptr ||
        (args.sum == nullptr && args.max_abs == nullptr && args.sum2 == nullptr &&
         args.box_min == nullptr && args.box_max == nullptr && args.fmm_sum == nullptr)) {
        return;
    }
    ninfer::pdl::launch_arch(dim3(args.tokens, args.heads), kD, 0, stream,
                             update_page_stats_f16_kernel, args);
    check_launch("update_page_stats_f16");
}

void update_page_stats_plane(const PageStatsPlaneArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.heads <= 0 || args.pages <= 0 || args.positions == nullptr ||
        (args.sum == nullptr && args.max_abs == nullptr && args.sum2 == nullptr &&
         args.box_min == nullptr && args.box_max == nullptr && args.fmm_sum == nullptr)) {
        return;
    }
    const dim3 grid(args.tokens, args.heads);
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, kD / 8, 0, stream, kernel, args);
    };
    switch (args.k_plane.coding) {
    case KvCoding::Int8G64: launch(update_page_stats_plane_kernel<KvCoding::Int8G64>); break;
    case KvCoding::Int4G32: launch(update_page_stats_plane_kernel<KvCoding::Int4G32>); break;
    case KvCoding::Lloyd4: launch(update_page_stats_plane_kernel<KvCoding::Lloyd4>); break;
    case KvCoding::Mxfp8: launch(update_page_stats_plane_kernel<KvCoding::Mxfp8>); break;
    case KvCoding::Fp8Row: launch(update_page_stats_plane_kernel<KvCoding::Fp8Row>); break;
    case KvCoding::Nvfp4G16: launch(update_page_stats_plane_kernel<KvCoding::Nvfp4G16>); break;
    case KvCoding::Int4E8: launch(update_page_stats_plane_kernel<KvCoding::Int4E8>); break;
    case KvCoding::RootE8: launch(update_page_stats_plane_kernel<KvCoding::RootE8>); break;
    default: return; // F16 planes keep their statistics from update_page_stats_f16
    }
    check_launch("update_page_stats_plane");
}

void update_page_vmean_f16(const PageStatsV16Args& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.heads <= 0 || args.pages <= 0 || args.v_cache == nullptr ||
        args.positions == nullptr || args.vmean == nullptr) {
        return;
    }
    ninfer::pdl::launch_arch(dim3(args.tokens, args.heads), kD, 0, stream,
                             update_page_vmean_f16_kernel, args);
    check_launch("update_page_vmean_f16");
}

void update_page_vmean_plane(const PageStatsVPlaneArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.heads <= 0 || args.pages <= 0 || args.positions == nullptr ||
        args.vmean == nullptr) {
        return;
    }
    const dim3 grid(args.tokens, args.heads);
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, kD / 8, 0, stream, kernel, args);
    };
    switch (args.v_plane.coding) {
    case KvCoding::Int8G64: launch(update_page_vmean_plane_kernel<KvCoding::Int8G64>); break;
    case KvCoding::Int4G32: launch(update_page_vmean_plane_kernel<KvCoding::Int4G32>); break;
    case KvCoding::Lloyd4: launch(update_page_vmean_plane_kernel<KvCoding::Lloyd4>); break;
    case KvCoding::Mxfp8: launch(update_page_vmean_plane_kernel<KvCoding::Mxfp8>); break;
    case KvCoding::Fp8Row: launch(update_page_vmean_plane_kernel<KvCoding::Fp8Row>); break;
    case KvCoding::Nvfp4G16: launch(update_page_vmean_plane_kernel<KvCoding::Nvfp4G16>); break;
    case KvCoding::Int4E8: launch(update_page_vmean_plane_kernel<KvCoding::Int4E8>); break;
    case KvCoding::RootE8: launch(update_page_vmean_plane_kernel<KvCoding::RootE8>); break;
    default: return; // F16 planes keep their V sums from update_page_vmean_f16
    }
    check_launch("update_page_vmean_plane");
}

void kv_store(const KvStoreArgs& args, cudaStream_t stream) {
    const int units = args.rows * args.heads;
    if (units <= 0) { return; }
    const dim3 grid((units + kStoreWarps - 1) / kStoreWarps), block(kStoreWarps * 32);
    switch (args.dst.coding) {
    case KvCoding::Int8G64:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Int8G64>, args);
        break;
    case KvCoding::Int4G32:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Int4G32>, args);
        break;
    case KvCoding::Lloyd4:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Lloyd4>, args);
        break;
    case KvCoding::Mxfp8:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Mxfp8>, args);
        break;
    case KvCoding::Fp8Row:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Fp8Row>, args);
        break;
    case KvCoding::Nvfp4G16:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Nvfp4G16>, args);
        break;
    case KvCoding::Int4E8:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Int4E8>, args);
        break;
    case KvCoding::RootE8:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::RootE8>, args);
        break;
    default: throw std::invalid_argument("muse_glimmer kv_store: not a Muse Glimmer plane coding");
    }
    check_launch("kv_store");
}

void kv_load(const KvLoadArgs& args, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(args.end - args.begin) * args.heads * (kD / 8);
    if (n <= 0) { return; }
    const unsigned grid = blocks_for(n, 256);
    switch (args.src.coding) {
    case KvCoding::Int8G64:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Int8G64>, args);
        break;
    case KvCoding::Int4G32:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Int4G32>, args);
        break;
    case KvCoding::Lloyd4:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Lloyd4>, args);
        break;
    case KvCoding::Mxfp8:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Mxfp8>, args);
        break;
    case KvCoding::Fp8Row:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Fp8Row>, args);
        break;
    case KvCoding::Nvfp4G16:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Nvfp4G16>, args);
        break;
    case KvCoding::Int4E8:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Int4E8>, args);
        break;
    case KvCoding::RootE8:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::RootE8>, args);
        break;
    default: throw std::invalid_argument("muse_glimmer kv_load: not a Muse Glimmer plane coding");
    }
    check_launch("kv_load");
}

} // namespace ninfer::models::muse_glimmer::kernels
