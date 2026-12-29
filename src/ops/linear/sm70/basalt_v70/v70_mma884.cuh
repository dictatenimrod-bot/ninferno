#pragma once
// =====================================================================================
// Volta / sm_70 native FP16 tensor-core primitives + on-the-fly GGUF / ninfer decoders.
//
// Ported from Basalt (chris83-dev/lapilli-v100, /tmp/opencode/lapilli-v100-src):
//   include/basalt/kernels/mma884.cuh:1-38        (mma.sync.m8n8k4)
//   src/prefill/direct_product_v70.cu:51-58       (twist<KS> bank-conflict-free smem)
//   src/prefill/moe_v70.cu:61-85                  (at(), row_of(), products())
//   src/prefill/moe_v70_rows.cuh:277-287,631-724  (Q8_0 34-byte row decoder, SCALE=64)
// and aligned to ninfer's native planes:
//   src/ops/volta_fused_dequant_g64.cuh:59-82     (q4_g64_fp16 bias trick + d==0 guard)
//   src/ops/linear/sm70/sm70_small.cuh:255-290    (q8_g32_fp16 bias trick)
//   src/ops/common/volta_mma.cuh:121-129          (volta_mma_qp_n: identical PTX)
//
// sm_70 FACT (correction to "m16n8k8/k16 FP16 on V100"):
//   Volta's FP16 tensor core is HMMA.884 = mma.sync.m8n8k4.row[.col|.row].f32.f16.f16.f32,
//   4 independent 8x8x4 products per warp (one per quad pair).  m16n8k16.f16 requires sm_80,
//   m16n8k8.f16 requires sm_75, m16n8k8.tf32 requires sm_80.  Basalt's volta_compat.cuh:89-236
//   emulates those shapes on sm_70 with shuffles+FFMA (correct, NOT tensor cores), while
//   all its fast V100 kernels call mma884 directly.  ninfer's sm_70 path does the same.
//
// Weight-scale convention (Basalt moe_v70_rows.cuh:279, direct_product_v70.hpp:32):
//   decoders emit fp16 values SCALE=64 times the represented weight, keeping tiny GGUF block
//   scales above fp16's normal range; the epilogue divides by 64 (kWeightDown).
//   Int8 codes and 4-bit nibbles times FP16 scales are exact in fp16 this way.
//
// CUDA 12.4 / AC922-safe: only PTX mma.sync.m8n8k4 (sm_70), __byte_perm, __funnelshift_rc,
// __half2 intrinsics; no ldmatrix / cp.async / sm_80+ API; host code is plain C++17.
// =====================================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::port::v70 {

inline constexpr float kWeightUp   = 64.0f;
inline constexpr float kWeightDown = 1.0f / kWeightUp;
inline constexpr float kHiddenCarry = 0.015625f;  // 1/64, Basalt moe_v70.cu:31
inline constexpr float kRelu2Times  = 128.0f;     // Basalt direct_product_v70.hpp:32

// ------------------------------------------------------------------ mma.sync.m8n8k4
// Fragment layout (quad pair q: lanes 4q..4q+3 and 4q+16..4q+19; h = lane >> 4):
//   A (.row): a0 = (row ab, k 0..1), a1 = (row ab, k 2..3)
//   B (.col): b0 = (col ab, k 0..1), b1 = (col ab, k 2..3), ab = mma884_ab_index(lane)
//   D[i], i=0..7: row (lane&1)+(i&2)+4h, col (i&4)+(lane&2)+(i&1)
__device__ __forceinline__ void mma884(float (&d)[8], unsigned a0, unsigned a1,
                                       unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Transposed B (row.row), used by attention PV and row-major B tiles.
__device__ __forceinline__ void mma884_rr(float (&d)[8], unsigned a0, unsigned a1,
                                          unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int mma884_ab_index(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int mma884_c_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }
__device__ __forceinline__ int mma884_c_col(int lane, int i) { return (i & 4) + (lane & 2) + (i & 1); }

// -------------------------------------------------- bank-conflict-free shared addressing
// Each stage holds KS fp16 values (= 2*KS bytes) per row, as KS/8 chunks of uint4 (16 B).
// 8 lanes of one fragment read 8 rows; XORing the chunk index with bits of the row index
// puts those 8 uint4 reads in 8 distinct shared banks (Basalt direct_product_v70.cu:51).
template <int KS>
__device__ __forceinline__ unsigned twist(int r) {
    return (KS == 32 ? ((r >> 1) & 1) | ((r >> 2) & 2)
                     : (r & 3) | ((r >> 1) & 4)) << 4;
}
template <int KS>
__device__ __forceinline__ uint4* sm_at(unsigned char* side, int r, int c) {
    return reinterpret_cast<uint4*>(side + r * KS * 2 + ((c << 4) ^ twist<KS>(r)));
}
// Bijective lane -> weight row permutation so lanes 0..7 write 8 distinct banks
// (Basalt moe_v70.cu:66): bit set {0,1,4} | {3} | {2}.
__device__ __forceinline__ int row_of(int lane) {
    return (lane & 19) | ((lane & 4) << 1) | ((lane & 8) >> 1);
}

// ----------------------------------------------------------------- fp16 bit helpers
__device__ __forceinline__ unsigned h2_bits(__half2 v) { return *reinterpret_cast<const unsigned*>(&v); }
__device__ __forceinline__ __half2 bits_h2(unsigned v) { return *reinterpret_cast<const __half2*>(&v); }
__device__ __forceinline__ unsigned lo2(unsigned v) { return __byte_perm(v, 0u, 0x1010u); }
__device__ __forceinline__ unsigned hi2(unsigned v) { return __byte_perm(v, 0u, 0x3232u); }
// +(1024 + n) as half2 for __hsub2: __hsub2(0x6400|u, +(1024+n)) == u - n,
// exact for u,n < 1024 (matches ninfer volta_fused_dequant_g64.cuh's kBias 0x64086408).
__device__ __forceinline__ __half2 bias_h2(unsigned n) {
    return bits_h2((0x6400u | n) * 0x00010001u);
}
__device__ __forceinline__ __half2 scale64(__half d) {
    return __hmul2(__half2half2(d), __float2half2_rn(kWeightUp));
}
__device__ __forceinline__ __half2 scale64_bits(unsigned bits) {
    return scale64(__ushort_as_half(static_cast<unsigned short>(bits)));
}
// Four biased bytes -> four fp16 integers (code - bias), exact.
__device__ __forceinline__ uint2 decode4_biased(unsigned v, __half2 bias) {
    const unsigned lo = __byte_perm(v, 0x64646464u, 0x4140u);  // {1024+b0, 1024+b1}
    const unsigned hi = __byte_perm(v, 0x64646464u, 0x4342u);  // {1024+b2, 1024+b3}
    return {h2_bits(__hsub2(bits_h2(lo), bias)), h2_bits(__hsub2(bits_h2(hi), bias))};
}
__device__ __forceinline__ uint4 mul8(uint2 a, uint2 b, __half2 sc) {
    return make_uint4(h2_bits(__hmul2(bits_h2(a.x), sc)), h2_bits(__hmul2(bits_h2(a.y), sc)),
                      h2_bits(__hmul2(bits_h2(b.x), sc)), h2_bits(__hmul2(bits_h2(b.y), sc)));
}

// ---------------------------------------------------- Decoder contract (KS = 32 values)
// load(step32) issues the global loads for one 32-value slice of one weight row;
// emit(step, uint4 (&o)[4]) returns 32 fp16 values in four 16-byte chunks,
// SCALE=64 times the represented weight, in K order.
// The step count is K/32; every decoder needs only its own row's bytes (no shared tables).

// (1) GGUF Q8_0: 34-byte blocks {fp16 d, 32 int8 q}; row stride (K/32)*34.
// Mirrors Basalt Format<GGML_TYPE_Q8_0> (moe_v70_rows.cuh:277-287): 9 aligned 32-bit
// words from p + i*34 - 2*(i&1), funnel-shifted to 4-byte code groups.
// Precondition: row pointer 4-byte aligned (holds when blob base is 16B-aligned and K % 256 == 0).
struct RowQ8_0 {
    static constexpr int VALUES = 32, BLOCK = 34, WORDS = 9;
    const uint8_t* p = nullptr;
    unsigned r[WORDS]{};

    static __device__ __forceinline__ RowQ8_0 make(const void* W, int row, int64_t K, int) {
        // row stride = (K/32)*34; requires 4-byte aligned row start.
        return {static_cast<const uint8_t*>(W) + static_cast<int64_t>(row) * (K / 32) * BLOCK, {}};
    }
    __device__ __forceinline__ void set_scales(const void*) {}
    template <bool STREAM = false>
    __device__ __forceinline__ void load(int i) {
        const uint8_t* q = p + i * BLOCK - 2 * (i & 1);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(q);
#pragma unroll
        for (int k = 0; k < WORDS; ++k) r[k] = STREAM ? __ldcs(w + k) : __ldg(w + k);
    }
    __device__ __forceinline__ void emit(int i, uint4 (&o)[4]) const {
        const unsigned d = (i & 1) ? hi2(r[0]) : lo2(r[0]);
        const __half2 sc = scale64(__ushort_as_half(static_cast<unsigned short>(d)));
        const __half2 bias = bias_h2(128);   // 1024+(q+128)-1152 == q
        const int sh = (i & 1) ? 32 : 16;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned v0 = __funnelshift_rc(r[2 * c], r[2 * c + 1], sh) ^ 0x80808080u;
            const unsigned v1 = __funnelshift_rc(r[2 * c + 1], r[2 * c + 2], sh) ^ 0x80808080u;
            o[c] = mul8(decode4_biased(v0, bias), decode4_biased(v1, bias), sc);
        }
    }
// Emit `sub` 32-value sub-steps (1 for KS=32, 2 for KS=64) into a callback that takes
// (chunk_of_8_values, uint4).  Matches Basalt Row::give (moe_v70_rows.cuh:650-657).
template <class Put>
__device__ __forceinline__ void give(int step, int sub, Put&& put) const {
    uint4 o[4];
#pragma unroll
    for (int h = 0; h < sub; ++h) {
        emit(step * sub + h, o);
#pragma unroll
        for (int c = 0; c < 4; ++c) put(4 * h + c, o[c]);
    }
}

};

// (2) ninfer Q8_G32_FP16 (QuantLayout::RowSplit / RowSplitPanel): int8 codes biased by 128,
// 32 codes contiguous per row, one FP16 scale per 32 K in a separate plane.
// Panel expression: ninfer core/weight.h:18-54 (panel_shift 0 or 2).
struct RowQ8G32 {
    static constexpr int VALUES = 32;
    const uint8_t* code_base = nullptr;
    const __half* scale_plane = nullptr;
    int groups_per_row = 0;      // K/32
    int panel_shift = 0;
    int row = 0;
    uint4 v[2]{};
    unsigned s_bits = 0;

    __device__ __forceinline__ int64_t rec() const {
        const int mask = (1 << panel_shift) - 1;
        return static_cast<int64_t>((row & ~mask) * groups_per_row + (row & mask));
    }
    static __device__ __forceinline__ RowQ8G32 make(const void* codes, int row, int64_t K, int panel_shift) {
        return {static_cast<const uint8_t*>(codes), nullptr, int(K / 32), panel_shift, row, {}, 0};
    }
    __device__ __forceinline__ void set_scales(const void* sc) { scale_plane = static_cast<const __half*>(sc); }
    template <bool STREAM = false>
    __device__ __forceinline__ void load(int i) {
        const int64_t r = rec();
        const uint8_t* cp = code_base + (r + static_cast<int64_t>(i) * (1 << panel_shift)) * 32;
        v[0] = STREAM ? __ldcs(reinterpret_cast<const uint4*>(cp)) : __ldg(reinterpret_cast<const uint4*>(cp));
        v[1] = STREAM ? __ldcs(reinterpret_cast<const uint4*>(cp + 16)) : __ldg(reinterpret_cast<const uint4*>(cp + 16));
        // Scales are always [row][group] (no panel permutation): sm70_small.cuh:111-113.
        const unsigned short* sp = reinterpret_cast<const unsigned short*>(scale_plane) + static_cast<int64_t>(row) * groups_per_row + i;
        s_bits = STREAM ? __ldcs(sp) : __ldg(sp);
    }
    __device__ __forceinline__ void emit(int, uint4 (&o)[4]) const {
        const bool ok = (s_bits & 0x7fffu) != 0u && ((s_bits >> 10) & 0x1fu) != 0x1fu;
        const __half2 sc = ok ? scale64_bits(s_bits) : __float2half2_rn(0.0f);
        const __half2 bias = bias_h2(128);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            // Stored codes are signed int8; XOR 0x80 turns each into q+128 for the bias trick.
            const unsigned w0 = reinterpret_cast<const unsigned*>(v)[2 * c] ^ 0x80808080u;
            const unsigned w1 = reinterpret_cast<const unsigned*>(v)[2 * c + 1] ^ 0x80808080u;
            o[c] = mul8(decode4_biased(w0, bias), decode4_biased(w1, bias), sc);
        }
    }
// Emit `sub` 32-value sub-steps (1 for KS=32, 2 for KS=64) into a callback that takes
// (chunk_of_8_values, uint4).  Matches Basalt Row::give (moe_v70_rows.cuh:650-657).
template <class Put>
__device__ __forceinline__ void give(int step, int sub, Put&& put) const {
    uint4 o[4];
#pragma unroll
    for (int h = 0; h < sub; ++h) {
        emit(step * sub + h, o);
#pragma unroll
        for (int c = 0; c < 4; ++c) put(4 * h + c, o[c]);
    }
}

};

// (3) ninfer Q4_G64_FP16 (QuantLayout::RowSplit / RowSplitPanel): two signed two's-complement
// nibbles per byte, one FP16 scale per 64 K; 16 code bytes = 32 K values per step.
// Bias trick: src/ops/volta_fused_dequant_g64.cuh:59-82 (magic 1024, bias 1032).
// d == 0 / non-finite guard: zero and NaN/Inf scales decode to exact zero (same as ninfer).
struct RowQ4G64 {
    static constexpr int VALUES = 64;
    const uint8_t* code_base = nullptr;   // [rows][K/2] bytes
    const __half* scale_plane = nullptr;  // [rows][K/64] FP16 scales
    int groups_per_row = 0;               // K/64
    int panel_shift = 0;
    int row = 0;
    uint4 v[2]{};   // 16 code bytes = 32 K values of the step's half of the group
    unsigned s_bits = 0;

    __device__ __forceinline__ int64_t rec() const {
        const int mask = (1 << panel_shift) - 1;
        return static_cast<int64_t>((row & ~mask) * groups_per_row + (row & mask));
    }
    static __device__ __forceinline__ RowQ4G64 make(const void* codes, int row, int64_t K, int panel_shift) {
        return {static_cast<const uint8_t*>(codes), nullptr, int(K / 64), panel_shift, row, {}, 0};
    }
    __device__ __forceinline__ void set_scales(const void* sc) { scale_plane = static_cast<const __half*>(sc); }
    template <bool STREAM = false>
    __device__ __forceinline__ void load(int step) {
        const int64_t r = rec() + static_cast<int64_t>(step >> 1) * (1 << panel_shift);
        const uint8_t* cp = code_base + r * 32 + ((step & 1) ? 16 : 0);
        v[0] = STREAM ? __ldcs(reinterpret_cast<const uint4*>(cp)) : __ldg(reinterpret_cast<const uint4*>(cp));
        v[1] = STREAM ? __ldcs(reinterpret_cast<const uint4*>(cp + 16)) : __ldg(reinterpret_cast<const uint4*>(cp + 16));
        // Scales are always [row][group] (no panel permutation): sm70_small.cuh:111-113.
        const unsigned short* sp = reinterpret_cast<const unsigned short*>(scale_plane) +
            static_cast<int64_t>(row) * groups_per_row + (step >> 1);
        s_bits = STREAM ? __ldcs(sp) : __ldg(sp);
    }
    __device__ __forceinline__ void emit(int, uint4 (&o)[4]) const {
        const bool ok = (s_bits & 0x7fffu) != 0u && ((s_bits >> 10) & 0x1fu) != 0x1fu;
        const __half2 sc = ok ? scale64_bits(s_bits) : __float2half2_rn(0.0f);
        const __half2 bias = bias_h2(8);   // -(1024+8) = -1032; (1024+(n^8))-1032 == (n^8)-8
        constexpr unsigned kMagic = 0x64006400u;
        const unsigned words[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            // Eight adjacent K values of one 4-byte word (volta_fused_dequant_g64.cuh:59-75).
            const unsigned word = words[c] ^ 0x88888888u;
            const unsigned lo = word & 0x0f0f0f0fu;
            const unsigned hi = (word >> 4) & 0x0f0f0f0fu;
            const unsigned even = __byte_perm(lo, hi, 0x5140u);
            const unsigned odd  = __byte_perm(lo, hi, 0x7362u);
            const unsigned bp[4] = {
                __byte_perm(even, kMagic, 0x7150u), __byte_perm(even, kMagic, 0x7372u),
                __byte_perm(odd,  kMagic, 0x7150u), __byte_perm(odd,  kMagic, 0x7372u)};
            unsigned pair[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                pair[j] = h2_bits(__hmul2(__hsub2(bits_h2(bp[j]), bias), sc));
            o[c] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
        }
    }

// Emit `sub` 32-value sub-steps (1 for KS=32, 2 for KS=64) into a callback that takes
// (chunk_of_8_values, uint4).  Matches Basalt Row::give (moe_v70_rows.cuh:650-657).
template <class Put>
__device__ __forceinline__ void give(int step, int sub, Put&& put) const {
    uint4 o[4];
#pragma unroll
    for (int h = 0; h < sub; ++h) {
        emit(step * sub + h, o);
#pragma unroll
        for (int c = 0; c < 4; ++c) put(4 * h + c, o[c]);
    }
}

};

// (4) Contiguous FP16 rows (e.g. a dequantized slab) with an optional row scale.
struct RowF16 {
    static constexpr int VALUES = 32;
    const __half* p = nullptr;
    __half scale = __float2half(1.0f);   // caller may carry kWeightUp here
    uint4 v[4]{};
    static __device__ __forceinline__ RowF16 make(const void* W, int row, int64_t K, int) {
        return {static_cast<const __half*>(W) + static_cast<int64_t>(row) * K, __float2half(1.0f), {}};
    }
    __device__ __forceinline__ void set_scales(const void*) {}
    template <bool STREAM = false>
    __device__ __forceinline__ void load(int i) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4* q = reinterpret_cast<const uint4*>(p + i * 32 + 8 * c);
            v[c] = STREAM ? __ldcs(q) : __ldg(q);
        }
    }
    __device__ __forceinline__ void emit(int, uint4 (&o)[4]) const {
        const __half2 sc = __half2half2(scale);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 a = make_uint2(v[c].x, v[c].y), b = make_uint2(v[c].z, v[c].w);
            o[c] = mul8(a, b, sc);
        }
    }
// Emit `sub` 32-value sub-steps (1 for KS=32, 2 for KS=64) into a callback that takes
// (chunk_of_8_values, uint4).  Matches Basalt Row::give (moe_v70_rows.cuh:650-657).
template <class Put>
__device__ __forceinline__ void give(int step, int sub, Put&& put) const {
    uint4 o[4];
#pragma unroll
    for (int h = 0; h < sub; ++h) {
        emit(step * sub + h, o);
#pragma unroll
        for (int c = 0; c < 4; ++c) put(4 * h + c, o[c]);
    }
}

};


// (5) ninfer T2_G128_FP16 (QuantLayout::RowSplit / RowSplitPanel): two-bit ternary codes
// over {-1, 0, +1}, four per byte, one FP16 scale per 128 K (32 code bytes per G128 group).
// Bit field u in {0,1,3} (0b10 unused) represents (u ^ 2) - 2, matching
// ninfer sm70_dequantize.cu's Codes8<T2> and sm70_small.cuh:292-327 (XOR 0xAAAA, bias 1026).
// A 32-value sub-step is one quarter (8 bytes) of a G128 record.
struct RowT2G128 {
    static constexpr int VALUES = 128;
    const uint8_t* code_base = nullptr;
    const __half* scale_plane = nullptr;
    int groups_per_row = 0;      // K/128
    int panel_shift = 0;
    int row = 0;
    uint2 v{};
    unsigned s_bits = 0;

    static __device__ __forceinline__ RowT2G128 make(const void* codes, int row, int64_t K, int panel_shift) {
        return {static_cast<const uint8_t*>(codes), nullptr, int(K / 128), panel_shift, row, {}, 0};
    }
    __device__ __forceinline__ void set_scales(const void* sc) {
        scale_plane = static_cast<const __half*>(sc);
    }
    __device__ __forceinline__ int64_t rec() const {
        const int mask = (1 << panel_shift) - 1;
        return static_cast<int64_t>((row & ~mask) * groups_per_row + (row & mask));
    }
    template <bool STREAM = false>
    __device__ __forceinline__ void load(int step32) {
        const int g = step32 >> 2, quarter = step32 & 3;
        const int64_t r = rec() + static_cast<int64_t>(g) * (1 << panel_shift);
        const uint8_t* cp = code_base + r * 32 + quarter * 8;
        v = STREAM ? __ldcs(reinterpret_cast<const uint2*>(cp)) : __ldg(reinterpret_cast<const uint2*>(cp));
        const unsigned short* sp = reinterpret_cast<const unsigned short*>(scale_plane) +
                                   static_cast<int64_t>(row) * groups_per_row + g;
        s_bits = STREAM ? __ldcs(sp) : __ldg(sp);
    }
    __device__ __forceinline__ void emit(int, uint4 (&o)[4]) const {
        const bool ok = (s_bits & 0x7fffu) != 0u && ((s_bits >> 10) & 0x1fu) != 0x1fu;
        const __half2 sc = ok ? scale64_bits(s_bits) : __float2half2_rn(0.0f);
        const __half2 bias = bits_h2(0x64026402u);   // +1026; (1024+(u^2))-1026 == (u^2)-2
        const unsigned w[2] = {v.x, v.y};
        unsigned bytes[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            bytes[2 * b]     = (w[b >> 1] >> (8 * (2 * (b & 1)))) & 0xffu;
            bytes[2 * b + 1] = (w[b >> 1] >> (8 * (2 * (b & 1)) + 8)) & 0xffu;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned h = bytes[2 * c] | (bytes[2 * c + 1] << 8);
            unsigned pair[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const unsigned u = ((h >> (2 * p)) & 3u) ^ 2u;
                const __half2 code = __hsub2(bits_h2(0x64006400u | (u * 0x00010001u)), bias);
                pair[p] = h2_bits(__hmul2(code, sc));
            }
            o[c] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
        }
    }
    template <class Put>
    __device__ __forceinline__ void give(int step, int sub, Put&& put) const {
        uint4 o[4];
#pragma unroll
        for (int h = 0; h < sub; ++h) {
            emit(step * sub + h, o);
#pragma unroll
            for (int c = 0; c < 4; ++c) put(4 * h + c, o[c]);
        }
    }
};

} // namespace ninfer::port::v70
