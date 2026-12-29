#pragma once
// =====================================================================================
// Basalt moe_v70_rows.cuh -> ninfer GGUF in-place weight decoders for sm_70 prefill.
// Source: /tmp/opencode/lapilli-v100-src/src/prefill/moe_v70_rows.cuh:52-62,115-185,
//         189-239,277-289,361-386,434-452,631-724 (Q4_K, Q5_K, Q8_0, Q6_K, IQ4_NL).
// No ggml headers: the ids below match ninfer::ops::gguf::GgmlType. Each Row emits 32
// fp16 values at SCALE=64 times the represented weight straight from its own GGUF blocks.
// =====================================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define V70_FN __device__ __forceinline__
#define V70_UNROLL _Pragma("unroll")

namespace ninfer::ops::moe_v70 {

enum V70Ggml : int {
    V70_Q8_0   = 8,
    V70_Q4_K   = 12,
    V70_Q5_K   = 13,
    V70_Q6_K   = 14,
    V70_IQ4_NL = 20,
};

namespace rows {
V70_FN __half2 half2_of(unsigned v) { return *reinterpret_cast<const __half2*>(&v); }
V70_FN unsigned bits_of(__half2 v) { return *reinterpret_cast<const unsigned*>(&v); }
/// byte i of the result: byte (nibble i of s) & 7 of {a, b}
V70_FN unsigned perm(unsigned a, unsigned b, unsigned s) { return __byte_perm(a, b, s); }
/// the word n <= 32 bits into {lo, hi}
V70_FN unsigned shift(unsigned lo, unsigned hi, unsigned n) { return __funnelshift_rc(lo, hi, n); }
V70_FN unsigned ones(unsigned v) { return (unsigned) __popc(v); }
V70_FN unsigned add2(unsigned a, unsigned b) { return bits_of(__hadd2(half2_of(a), half2_of(b))); }
V70_FN unsigned mul2(unsigned a, unsigned b) { return bits_of(__hmul2(half2_of(a), half2_of(b))); }
V70_FN unsigned fma2(unsigned a, unsigned b, unsigned c) { return bits_of(__hfma2(half2_of(a), half2_of(b), half2_of(c))); }


// ---------------------------------------------------------------- shared by the formats
V70_FN unsigned lo2(unsigned v) { return perm(v, 0, 0x1010); }   // the first fp16 twice
V70_FN unsigned hi2(unsigned v) { return perm(v, 0, 0x3232); }   // the second one twice
constexpr unsigned X64 = 0x54005400u;        // 64, twice
__host__ __device__ constexpr unsigned less(unsigned n) { return (0xE400u | n) * 0x00010001u; }   // -(1024 + n), twice, for n < 1024
/// the integer n < 1024 as fp16, twice
V70_FN unsigned int2h(unsigned n) { return add2((0x6400u | n) * 0x00010001u, less(0)); }

V70_FN unsigned word(const uint8_t* p) { return *reinterpret_cast<const unsigned*>(p); }
V70_FN unsigned half_word(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
/// N words from a four-byte boundary on
template <int N, int W>
V70_FN void words(const uint8_t* p, unsigned (&r)[W], int at) {
    V70_UNROLL
    for (int k = 0; k < N; ++k) r[at + k] = word(p + 4 * k);
}

/// Four codes below 256, one a byte of v: 0x6400 | code is 1024 + code in fp16, and `k` (less) takes the 1024 and the code's bias
/// off, exactly. Then s code, or s code + m.
V70_FN uint2 times4(unsigned v, unsigned k, unsigned s) {
    return {mul2(add2(perm(v, 0x64646464u, 0x4140), k), s), mul2(add2(perm(v, 0x64646464u, 0x4342), k), s)};
}
V70_FN uint2 scaled4(unsigned v, unsigned s, unsigned m) {
    return {fma2(add2(perm(v, 0x64646464u, 0x4140), less(0)), s, m), fma2(add2(perm(v, 0x64646464u, 0x4342), less(0)), s, m)};
}
V70_FN uint4 join(uint2 a, uint2 b) { return {a.x, a.y, b.x, b.y}; }
V70_FN uint4 times8(unsigned v0, unsigned v1, unsigned k, unsigned s) { return join(times4(v0, k, s), times4(v1, k, s)); }
V70_FN uint4 scaled8(unsigned v0, unsigned v1, unsigned s, unsigned m) { return join(scaled4(v0, s, m), scaled4(v1, s, m)); }

/// the low four bits of b, one a byte
V70_FN unsigned spread4(unsigned b) { return ((b & 15u) * 0x00204081u) & 0x01010101u; }

/// Four fp16 whose low bytes are zero, from their high bytes, times s
V70_FN uint2 high4(unsigned h, unsigned s) { return {mul2(perm(0, h, 0x5040), s), mul2(perm(0, h, 0x7060), s)}; }

/// The entries of a table of 16 bytes (t0 to t3) the eight nibbles of q name: x the low nibbles', y the high ones' (llama.cpp's
/// get_int_from_table_16)
V70_FN uint2 table16(unsigned q, unsigned t0, unsigned t1, unsigned t2, unsigned t3) {
    const unsigned pick = 0x32103210u | ((q & 0x88888888u) >> 1);
    const unsigned a = perm(perm(t0, t1, q), perm(t2, t3, q), pick);
    const unsigned b = perm(perm(t0, t1, q >> 16), perm(t2, t3, q >> 16), pick >> 16);
    return {perm(a, b, 0x6420), perm(a, b, 0x7531)};
}
/// the fp16 high bytes of the FP4 codes' doubled values (0 1 2 3 4 6 8 12, then negative)
V70_FN uint2 fp4_codes(unsigned q) { return table16(q, 0x42403C00u, 0x4A484644u, 0xC2C0BC00u, 0xCAC8C6C4u); }
/// IQ4's values plus 128
V70_FN uint2 nl_codes(unsigned q) { return table16(q, 0x3F2D1801u, 0x766A5D4Fu, 0xA6998D81u, 0xF1D9C5B5u); }

/// Eight values below 256 (x0, x1) with the signs of `sgn` (bit j: value j is negative), times s
V70_FN uint4 signed8(unsigned x0, unsigned x1, unsigned sgn, unsigned s) {
    const auto f = [&](unsigned v, unsigned b) {
        const unsigned m = ((b & 15u) * 0x10204080u) & 0x80808080u;   // a sign bit on top of each byte
        return uint2{mul2(add2(perm(v, 0x64646464u, 0x4140), less(0)), s ^ perm(0, m, 0x5040)),
                     mul2(add2(perm(v, 0x64646464u, 0x4342), less(0)), s ^ perm(0, m, 0x7060))};
    };
    return join(f(x0, sgn), f(x1, sgn >> 4));
}
/// ggml's seven sign bits and the eighth that makes their number even
V70_FN unsigned signs7(unsigned v) { return (v & 127u) | (ones(v & 127u) & 1u) << 7; }

/// a K-quant super-block's scale and min for its 32-value block b, as {64 d sc, -64 dmin mn} (scales[12] in y, z, w)
V70_FN unsigned k_scale(unsigned dm, unsigned y, unsigned z, unsigned w, int b) {
    const int sh = 8 * (b & 3);
    const unsigned sc = b < 4 ? (y >> sh) & 63u : ((w >> sh) & 15u) | ((y >> (sh + 2)) & 0x30u);
    const unsigned mn = b < 4 ? (z >> sh) & 63u : ((w >> (sh + 4)) & 15u) | ((z >> (sh + 2)) & 0x30u);
    return mul2(mul2(dm, 0xD4005400u), add2(0x64006400u | sc | mn << 16, less(0)));
}

// ---------------------------------------------------------------- the formats
template <int TY>
struct Format;

template <>
struct Format<V70_Q4_K> {   // {fp16 d, dmin; 12 bytes of 6-bit scales and mins; 128 bytes of nibbles}
    static constexpr int BLOCK = 144, VALUES = 256, WORDS = 12;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        if (i & 1) return;   // two steps share 32 bytes: the low nibbles, then the high ones
        const uint4* b = reinterpret_cast<const uint4*>(p + (i >> 3) * BLOCK);
        if ((i & 7) == 0) put(r, 0, b[0]);
        put(r, 4, b[1 + (i & 6)]);
        put(r, 8, b[2 + (i & 6)]);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned sm = k_scale(r[0], r[1], r[2], r[3], i & 7), s = lo2(sm), m = hi2(sm);
        const int sh = 4 * (i & 1);
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = scaled8((r[4 + 2 * c] >> sh) & 0x0F0F0F0Fu, (r[5 + 2 * c] >> sh) & 0x0F0F0F0Fu, s, m);
    }
    template <int W>
    static V70_FN void put(unsigned (&r)[W], int at, const uint4& v) {
        r[at] = v.x;
        r[at + 1] = v.y;
        r[at + 2] = v.z;
        r[at + 3] = v.w;
    }
};

template <>

struct Format<V70_Q5_K> {   // Q4_K with 32 bytes before the nibbles: bit b of byte j, the high bit of value j of 32-value block b
    static constexpr int BLOCK = 176, VALUES = 256, WORDS = 20;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        if (i & 1) return;
        using K = Format<V70_Q4_K>;
        const uint4* b = reinterpret_cast<const uint4*>(p + (i >> 3) * BLOCK);
        if ((i & 7) == 0) {
            K::put(r, 0, b[0]);
            K::put(r, 12, b[1]);
            K::put(r, 16, b[2]);
        }
        K::put(r, 4, b[3 + (i & 6)]);
        K::put(r, 8, b[4 + (i & 6)]);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned sm = k_scale(r[0], r[1], r[2], r[3], i & 7), s = lo2(sm), m = hi2(sm);
        const int sh = 4 * (i & 1), b = i & 7;
        const auto f = [&](int k) { return ((r[4 + k] >> sh) & 0x0F0F0F0Fu) | ((r[12 + k] >> b) & 0x01010101u) << 4; };
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = scaled8(f(2 * c), f(2 * c + 1), s, m);
    }
};

template <>

struct Format<V70_Q8_0> {   // {fp16 d; 32 int8}: 34 bytes
    static constexpr int BLOCK = 34, VALUES = 32, WORDS = 9;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) { words<9>(p + i * BLOCK - 2 * (i & 1), r, 0); }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned s = mul2(i & 1 ? hi2(r[0]) : lo2(r[0]), X64);
        const auto f = [&](int k) { return shift(r[k], r[k + 1], i & 1 ? 32 : 16) ^ 0x80808080u; };   // plus 128
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = times8(f(2 * c), f(2 * c + 1), less(128), s);
    }
};

template <>

struct Format<V70_Q6_K> {   // {128 bytes of nibbles; 64 bytes of the high two bits; 16 int8 scales; fp16 d}: 210 bytes
    static constexpr int BLOCK = 210, VALUES = 256, WORDS = 19;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t *b = p + (i >> 3) * BLOCK, *a = b - ((i >> 2) & 2);
        words<9>(a + 16 * (i & 4) + 32 * (i & 1), r, 0);   // steps 0 and 2 of four read the same nibbles' bytes, 1 and 3 the next
        if ((i & 3) == 0) words<9>(a + 128 + 8 * (i & 4), r, 9);
        r[18] = half_word(b + 192 + 2 * (i & 7)) | half_word(b + 208) << 16;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = 2 * ((i >> 3) & 1) * 8, j = i & 3;
        const unsigned d = mul2(hi2(r[18]), X64);
        V70_UNROLL
        for (int h = 0; h < 2; ++h) {
            const unsigned s = mul2(d, add2((0x6400u | (((r[18] >> (8 * h)) & 0xFFu) ^ 0x80u)) * 0x00010001u, less(128)));
            const auto f = [&](int k) {
                return ((shift(r[k], r[k + 1], n) >> (2 * (j & 2))) & 0x0F0F0F0Fu) |
                       ((shift(r[9 + k], r[10 + k], n) >> (2 * j)) & 0x03030303u) << 4;
            };
            o[2 * h] = times8(f(4 * h), f(4 * h + 1), less(32), s);
            o[2 * h + 1] = times8(f(4 * h + 2), f(4 * h + 3), less(32), s);
        }
    }
};

template <>

struct Format<V70_IQ4_NL> {   // {fp16 d; 32 codes of a table of 16, the low nibbles first}: 18 bytes
    static constexpr int BLOCK = 18, VALUES = 32, WORDS = 5;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) { words<5>(p + i * BLOCK - 2 * (i & 1), r, 0); }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned s = mul2(i & 1 ? hi2(r[0]) : lo2(r[0]), X64);
        const int n = i & 1 ? 32 : 16;
        codes(shift(r[0], r[1], n), shift(r[1], r[2], n), shift(r[2], r[3], n), shift(r[3], r[4], n), s, o);
    }
    static V70_FN void codes(unsigned q0, unsigned q1, unsigned q2, unsigned q3, unsigned s, uint4 (&o)[4]) {
        const uint2 a = nl_codes(q0), b = nl_codes(q1), c = nl_codes(q2), d = nl_codes(q3);
        o[0] = times8(a.x, b.x, less(128), s);
        o[1] = times8(c.x, d.x, less(128), s);
        o[2] = times8(a.y, b.y, less(128), s);
        o[3] = times8(c.y, d.y, less(128), s);
    }
};


// ----------------------------------------------------------------- Row<>, dispatch by type
template <int TY>
struct Row {
    static constexpr int BLOCK = Format<TY>::BLOCK;
    const uint8_t* p = nullptr;
    unsigned r[Format<TY>::WORDS]{};
    V70_FN void load(int i) { Format<TY>::load(p, r, i); }
    V70_FN void emit(int i, uint4 (&o)[4]) const { Format<TY>::emit(r, i, o); }
    template <class Put>
    V70_FN void give(int i, Put&& put) const {
        uint4 o[4];
        emit(i, o);
        put(o);
    }
};

constexpr int ANY_TYPE = -1;
constexpr int most_words() {
    int m = 0;
#define V70_MOST(T) m = Format<T>::WORDS > m ? Format<T>::WORDS : m;
    V70_MOST(V70_Q4_K) V70_MOST(V70_Q5_K) V70_MOST(V70_Q6_K)
    V70_MOST(V70_Q8_0) V70_MOST(V70_IQ4_NL)
#undef V70_MOST
    return m;
}
constexpr int kMostWords = most_words();

template <>
struct Row<ANY_TYPE> {
    const uint8_t* p = nullptr;
    int type = 0;
    unsigned r[kMostWords]{};
    template <int W>
    V70_FN unsigned (&part())[W] { return reinterpret_cast<unsigned (&)[W]>(r); }
    V70_FN void load(int i) {
        switch (type) {
#define V70_LOAD(T) case T: Format<T>::load(p, part<Format<T>::WORDS>(), i); break;
            V70_LOAD(V70_Q4_K) V70_LOAD(V70_Q5_K) V70_LOAD(V70_Q6_K)
            V70_LOAD(V70_Q8_0) V70_LOAD(V70_IQ4_NL)
#undef V70_LOAD
            default: break;
        }
    }
    template <class Put>
    V70_FN void give(int i, Put&& put) const {
#define V70_GIVE(T)                                                                          \
    case T: {                                                                                \
        uint4 o[4];                                                                          \
        Format<T>::emit(reinterpret_cast<const unsigned (&)[Format<T>::WORDS]>(r), i, o);     \
        put(o);                                                                              \
        break;                                                                               \
    }
        switch (type) {
            V70_GIVE(V70_Q4_K) V70_GIVE(V70_Q5_K) V70_GIVE(V70_Q6_K)
            V70_GIVE(V70_Q8_0) V70_GIVE(V70_IQ4_NL)
#undef V70_GIVE
            default: break;
        }
    }
};

__host__ __device__ inline int row_bytes(int type, int cols) {
#define V70_BYTES(T)                                                                                 \
    case T: {                                                                                        \
        const int n = cols / Format<T>::VALUES * Format<T>::BLOCK;                                   \
        return cols % Format<T>::VALUES == 0 && cols % 64 == 0 && n % 4 == 0 ? n : 0;                \
    }
    switch (type) {
        V70_BYTES(V70_Q4_K) V70_BYTES(V70_Q5_K) V70_BYTES(V70_Q6_K)
        V70_BYTES(V70_Q8_0) V70_BYTES(V70_IQ4_NL)
#undef V70_BYTES
        default: return 0;
    }
}

} // namespace rows
} // namespace ninfer::ops::moe_v70
