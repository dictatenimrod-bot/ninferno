// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::models::mistral5::kernels {
namespace {

// The columns of a load.
constexpr int kChunk = 256;
// The tokens of a call whose input rows a warp holds in registers beside its weights; a block of a
// wider call stages them in shared memory (project_rows).
constexpr int kHeldTokens = 6;
// The chunks a block stages at once of input rows of more than kStagedBytes, the shared memory a
// block has without an opt-in.
constexpr int kRing                = 4;
constexpr std::size_t kStagedBytes = 48 << 10;
// Two rows a warp, in blocks of four warps with the input in registers, of eight with it staged.
template <int N>
constexpr int block_rows = N <= kHeldTokens ? 8 : 16;

__host__ __device__ constexpr bool stages_whole(int n, int cols) {
    return std::size_t(n) * cols * sizeof(B) <= kStagedBytes;
}

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A row's storage: BF16 words, their 12-bit form (ops/hyper_connection/coded_bf16.cuh), MXFP8,
// or --dense-bits codes with an FP16 scale a 32-value block.
enum class Form { Words, Coded, Mxfp8, Q8, Q6 };

// Eight columns of a warp's rows: words() as BF16 words, values() (MXFP8 or dense-bits) as
// floating-point values.
template <Form F>
struct Row {
    struct Columns {
        uint2 low;
        unsigned codes;
        uint4 tail;
    };

    const unsigned char* at;

    __device__ __forceinline__ Row(const Matrix& w, int row, int cols)
        : at(static_cast<const unsigned char*>(w.data) +
             std::int64_t(row) * (cols / kChunk) * ops::detail::kCodedBytes<kChunk>) {}

    __device__ __forceinline__ Columns load(int c, int lane) const {
        const auto* p = at + c * ops::detail::kCodedBytes<kChunk>;
        return {*reinterpret_cast<const uint2*>(p + 8 * lane),
                *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane),
                *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3)};
    }

    __device__ __forceinline__ static void pairs(const Columns& z, int lane, float2 (&v)[4]) {
        uint4 w =
            ops::detail::coded_words(z.low.x, z.low.y, z.codes, ops::detail::coded_base4(z.tail));
        w    = with_exceptions(w, z.tail, lane);
        v[0] = pair_of(w.x), v[1] = pair_of(w.y), v[2] = pair_of(w.z), v[3] = pair_of(w.w);
    }
};

template <>
struct Row<Form::Words> {
    using Columns = uint4;
    const unsigned char* at;

    __device__ __forceinline__ Row(const Matrix& w, int row, int cols)
        : at(static_cast<const unsigned char*>(w.data) + std::int64_t(row) * cols * 2) {}

    __device__ __forceinline__ Columns load(int c, int lane) const {
        return *reinterpret_cast<const uint4*>(at + 2 * kChunk * c + 16 * lane);
    }

    __device__ __forceinline__ static void pairs(const Columns& w, int, float2 (&v)[4]) {
        v[0] = pair_of(w.x), v[1] = pair_of(w.y), v[2] = pair_of(w.z), v[3] = pair_of(w.w);
    }
};

// A code read as FP16 times 2^-8 (ops' x2m8 expansion) times its group's scale times 2^8 is the
// value exactly, as FP32: the value of the matrix's decoded BF16 word.
template <>
struct Row<Form::Mxfp8> {
    struct Columns {
        uint2 codes;
        unsigned scale;
    };

    const unsigned char *at, *scales;

    __device__ __forceinline__ Row(const Matrix& w, int row, int cols)
        : at(static_cast<const unsigned char*>(w.data) + std::int64_t(row) * cols),
          scales(static_cast<const unsigned char*>(w.scales) + std::int64_t(row) * (cols / 32)) {}

    __device__ __forceinline__ Columns load(int c, int lane) const {
        return {*reinterpret_cast<const uint2*>(at + kChunk * c + 8 * lane),
                scales[kChunk / 32 * c + lane / 4]};
    }

    __device__ __forceinline__ static void pairs(const Columns& z, int, float2 (&v)[4]) {
        const float s = __uint_as_float((z.scale + 8u) << 23); // the exponent times 2^8
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? z.codes.x : z.codes.y;
            const float2 x =
                __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            v[j] = {x.x * s, x.y * s};
        }
    }
};

// Dense-bits scales: a lane's eight values sit in one 32-value block (lane / 4), at values
// (lane % 4) * 8 of it. Each row's `cols / 32` scales are consecutive FP16 words.
template <Form F>
struct BitsColumns {
    float scale[kWarpRows] = {};

    __device__ __forceinline__ void load_scales(const unsigned short* scales, int r, int cols,
                                                int c, int lane) {
        scale[r] = __half2float(
            __ushort_as_half(scales[std::int64_t(r) * (cols / 32) + 8 * c + lane / 4]));
    }
};

template <>
struct Columns<Form::Q8> : BitsColumns<Form::Q8> {
    uint2 code[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short* scales,
                                         int r, int cols, int c, int lane) {
        code[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + 256 * c +
                                                  8 * lane);
        this->load_scales(scales, r, cols, c, lane);
    }

    __device__ __forceinline__ void values(int r, int, float (&out)[8]) const {
        const auto* bytes = reinterpret_cast<const signed char*>(&code[r]);
#pragma unroll
        for (int k = 0; k < 8; ++k) { out[k] = float(bytes[k]) * this->scale[r]; }
    }
};

template <>
struct Columns<Form::Q6> : BitsColumns<Form::Q6> {
    uint2 word[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short* scales,
                                         int r, int cols, int c, int lane) {
        // Eight codes occupy six bytes. The aligned words enclosing them start at byte
        // 0, 4, 12 or 16 within a block. Neither load crosses the end of that block.
        const auto* p = reinterpret_cast<const unsigned*>(at) +
                        std::int64_t(r) * (cols / 32) * 6 + 48 * c + (3 * lane) / 2;
        word[r] = make_uint2(p[0], p[1]);
        this->load_scales(scales, r, cols, c, lane);
    }

    __device__ __forceinline__ void values(int r, int lane, float (&out)[8]) const {
        const unsigned a = word[r].x, b = word[r].y;
        const unsigned lo = __funnelshift_r(a, b, (lane & 1) * 16);
        const unsigned hi = (lane & 1) ? b >> 8 : __funnelshift_r(a, b, 24);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k]     = float(int((lo >> (6 * k)) & 63u) - 31) * this->scale[r];
            out[4 + k] = float(int((hi >> (6 * k)) & 63u) - 31) * this->scale[r];
        }
    }
};

// Warp w of a block holds kWarpRows rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way. With S the block first copies the
// call's input rows to shared memory, where its eight warps read them: they no longer bring every
// token's columns of the next two chunks through L1 into registers, as many bytes as the weights
// they stream or more, and the registers this frees let three blocks of four warps share an SM.
template <int N, Form F, bool S>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols) {
    constexpr bool kHeld = N <= kHeldTokens;
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded    ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Q6     ? std::int64_t(cols / 32) * 24
                                   : F == Form::Mxfp8 || F == Form::Q8 ? std::int64_t(cols)
                                                                        : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* bits_scales =
        part.weights.bits
            ? static_cast<const unsigned short*>(part.weights.scales) +
                  std::int64_t(first) * (cols / 32)
            : nullptr;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    struct Chunk {
        typename Row<F>::Columns w[2];
        uint4 x[kHeld ? N : 1]; // kHeld: each token's eight columns
    };

    const Row<F> rows[2] = {{part.weights, min(first, part.rows - 1), cols},
                            {part.weights, min(first + 1, part.rows - 1), cols}};
    const auto load      = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
        z.w[0] = rows[0].load(c, lane), z.w[1] = rows[1].load(c, lane);
        if constexpr (kHeld) {
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r >= part.rows) { continue; }
            if constexpr (F == Form::Mxfp8) {
                z.w.load(w, static_cast<const unsigned char*>(part.weights.scales), first + r, r,
                         cols, c, lane);
            } else if constexpr (F == Form::Q8 || F == Form::Q6) {
                z.w.load(w, bits_scales, r, cols, c, lane);
            } else {
                z.w.load(w, r, cols, c, lane);
            }
        }
        if constexpr (!S) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
            }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
        if constexpr (S) { // the weights first, then each token's input read once from shared memory
            if constexpr (F == Form::Q8 || F == Form::Q6) {
                float wv[kWarpRows][8];
#pragma unroll
                for (int r = 0; r < kWarpRows; ++r) { z.w.values(r, lane, wv[r]); }
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    if (t >= n) { continue; }
                    const uint4 in = staged[t * (cols / 8) + 32 * c + lane];
                    const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z),
                                 u = pair_of(in.w);
                    const float xv[8] = {p.x, p.y, q.x, q.y, s.x, s.y, u.x, u.y};
#pragma unroll
                    for (int r = 0; r < kWarpRows; ++r) {
                        float f = sum[r][t];
#pragma unroll
                        for (int k = 0; k < 8; ++k) { f = fmaf(wv[r][k], xv[k], f); }
                        sum[r][t] = f;
                    }
                }
            } else {
                float2 wv[kWarpRows][4];
#pragma unroll
                for (int r = 0; r < kWarpRows; ++r) {
                    if constexpr (F == Form::Mxfp8) {
                        z.w.values(r, wv[r]);
                    } else {
                        const uint4 words = z.w.words(r, lane);
                        wv[r][0] = pair_of(words.x), wv[r][1] = pair_of(words.y);
                        wv[r][2] = pair_of(words.z), wv[r][3] = pair_of(words.w);
                    }
                }
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    if (t >= n) { continue; }
                    const uint4 in = staged[t * (cols / 8) + 32 * c + lane];
                    const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z),
                                 u = pair_of(in.w);
#pragma unroll
                    for (int r = 0; r < kWarpRows; ++r) {
                        const float2 a = wv[r][0], b = wv[r][1], d = wv[r][2], e = wv[r][3];
                        float f = sum[r][t];
                        f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                        f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                        f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                        f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                        sum[r][t] = f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) {
                if constexpr (F == Form::Q8 || F == Form::Q6) {
                    float weight[8];
                    z.w.values(r, lane, weight);
#pragma unroll
                    for (int t = 0; t < N; ++t) {
                        const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y),
                                     s = pair_of(z.x[t].z), u = pair_of(z.x[t].w);
                        const float xv[8] = {p.x, p.y, q.x, q.y, s.x, s.y, u.x, u.y};
                        float f           = sum[r][t];
#pragma unroll
                        for (int k = 0; k < 8; ++k) { f = fmaf(weight[k], xv[k], f); }
                        sum[r][t] = f;
                    }
                } else {
                    float2 a, b, d, e;
                    if constexpr (F == Form::Mxfp8) {
                        float2 w[4];
                        z.w.values(r, w);
                        a = w[0], b = w[1], d = w[2], e = w[3];
                    } else {
                        const uint4 words = z.w.words(r, lane);
                        a = pair_of(words.x), b = pair_of(words.y), d = pair_of(words.z),
                        e = pair_of(words.w);
                    }
#pragma unroll
                    for (int t = 0; t < N; ++t) {
                        const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y),
                                     s = pair_of(z.x[t].z), u = pair_of(z.x[t].w);
                        float f        = sum[r][t];
                        f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                        f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                        f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                        f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                        sum[r][t] = f;
                    }
                }
            }
        }
    };
    Chunk even, odd;
    load(even, 0);
    load(odd, 1);
    if constexpr (!kHeld) {
        stage(0, whole ? chunks : 2);
        if (whole) { __syncthreads(); }
    }
    for (int c = 0;; c += 2) {
        if constexpr (!kHeld) {
            if (!whole) { // every warp has read the two chunks that the next two replace
                __syncthreads();
                stage(c + 2, 2);
            }
        }
        const Chunk now = even;
        load(even, c + 2);
        add(now, c);
        if (c + 1 >= chunks) { break; }
        const Chunk next = odd;
        load(odd, c + 3);
        add(next, c + 1);
        if (c + 2 >= chunks) { break; }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// Block b: block_rows rows of one matrix, all of one form, so that its threads meet the same
// barriers.
// All fixed matrices of a Nano step for 1, 4, 6, 8 and 16 tokens, ms, against two rows a warp with
// input rows staged up to 48 KiB and in registers past it, eight tokens a call: RTX 3090 7.4, 8.2,
// 8.9, 10.0 and 17.0 against 7.8, 8.5, 12.9, 13.2 and 26.0; RTX 4090 6.8, 7.0, 7.2, 7.6 and 9.1
// against 6.8, 7.2, 8.2, 8.3 and 15.9; RTX PRO 4000 10.2, 11.0, 11.8, 13.0 and 20.0 against 10.2,
// 11.3, 15.8, 16.5 and 32.2. With the input in registers 16 tokens took 41.9, 23.7 and 49.0 ms.
template <int N>
__global__ void __launch_bounds__(16 * block_rows<N>)
    project_kernel(Parts parts, const B* __restrict__ x, int cols) {
    constexpr int kRows = block_rows<N>;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.bits == 8) {
        project_rows<N, Form::Q8, S>(part, first, x, cols, n);
    } else if (part.weights.bits == 6) {
        project_rows<N, Form::Q6, S>(part, first, x, cols, n);
    } else if (part.weights.coded) {
        project_rows<N, Form::Coded, S>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows<N, Form::Mxfp8, S>(part, first, x, cols, n);
    } else {
        project_rows<N, Form::Words>(part, first, x, cols);
    }
}

template <int N>
void launch_projection(const Parts& parts, const B* x, int cols, cudaStream_t stream) {
    constexpr int kRows = block_rows<N>;
    int blocks          = 0;
    for (int i = 0; i < parts.count; ++i) { blocks += (parts.at[i].rows + kRows - 1) / kRows; }
    const std::size_t staged =
        N <= kHeldTokens ? 0 : sizeof(B) * N * (stages_whole(N, cols) ? cols : kRing * kChunk);
    project_kernel<N><<<blocks, 16 * kRows, staged, stream>>>(parts, x, cols);
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c = reinterpret_cast<const uint2*>(codes)[i];
    const float s = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x = __half22float2(
            ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        w[j] = pack(x.x * s, x.y * s);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

template <int Bits>
__global__ void __launch_bounds__(256)
    rows_decode_kernel(const unsigned char* __restrict__ codes,
                       const unsigned short* __restrict__ scales, int cols,
                       B* __restrict__ out, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int64_t block = i / 32;
    const float scale        = __half2float(__ushort_as_half(scales[block]));
    int code;
    if constexpr (Bits == 8) {
        code = int(static_cast<signed char>(codes[i]));
    } else {
        const auto* words =
            reinterpret_cast<const unsigned long long*>(codes + block * 24);
        const int e = int(i & 31), bit = 6 * e, at = bit >> 6, shift = bit & 63;
        unsigned long long bits = words[at] >> shift;
        if (shift > 58) { bits |= words[at + 1] << (64 - shift); }
        code = int(unsigned(bits) & 63u) - 31;
    }
    out[i] = __float2bfloat16_rn(scale * float(code));
}

__global__ void __launch_bounds__(256)
    quantize_rows_kernel(const B* __restrict__ in, int bits, unsigned char* __restrict__ codes,
                         unsigned short* __restrict__ scales, std::int64_t blocks) {
    const std::int64_t block = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= blocks) { return; }
    const B* source   = in + block * 32;
    const float level = bits == 6 ? 31.0F : 127.0F;
    float amax        = 0.0F;
#pragma unroll
    for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(__bfloat162float(source[j]))); }
    const float scale = amax / level;
    scales[block]     = __half_as_ushort(__float2half(scale));
    int q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = scale > 0.0F ? __bfloat162float(source[j]) / scale : 0.0F;
        q[j]          = min(max(int(lroundf(v)), -int(level)), int(level));
    }
    if (bits == 8) {
        auto* out = reinterpret_cast<signed char*>(codes + block * 32);
#pragma unroll
        for (int j = 0; j < 32; ++j) { out[j] = static_cast<signed char>(q[j]); }
    } else {
        unsigned long long word[3] = {0, 0, 0};
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const auto code = static_cast<unsigned long long>(q[j] + 31);
            const int bit = 6 * j, at = bit >> 6, shift = bit & 63;
            word[at] |= code << shift;
            if (shift > 58) { word[at + 1] |= code >> (64 - shift); }
        }
        auto* out = reinterpret_cast<unsigned long long*>(codes + block * 24);
#pragma unroll
        for (int k = 0; k < 3; ++k) { out[k] = word[k]; }
    }
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    std::copy_n(list, count, parts.at);
    static constexpr auto launches = []<int... N>(std::integer_sequence<int, N...>) {
        return std::array{launch_projection<N + 1>...};
    }(std::make_integer_sequence<int, projection_tokens>{});
    launches[std::size_t(n - 1)](parts, x, cols, stream);
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    if (matrix.bits == 8 || matrix.bits == 6) {
        const auto* codes = static_cast<const unsigned char*>(matrix.data) +
                            rows_code_bytes(matrix.bits, first, cols);
        const auto* scales = static_cast<const unsigned short*>(matrix.scales) +
                             std::int64_t(first) * (cols / 32);
        const std::int64_t count = std::int64_t(rows) * cols;
        const auto grid          = static_cast<unsigned>((count + 255) / 256);
        if (matrix.bits == 8) {
            rows_decode_kernel<8><<<grid, 256, 0, stream>>>(codes, scales, cols, out, count);
        } else {
            rows_decode_kernel<6><<<grid, 256, 0, stream>>>(codes, scales, cols, out, count);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.scales || cols % 32) { throw std::logic_error("Mistral 5: no encoded matrix"); }
    const auto eights = values / 8;
    mxfp8_words<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(
        codes, static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * cols / 32,
        eights, out);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_rows(const B* in, int rows, int cols, int bits, void* packed,
                   cudaStream_t stream) {
    if (cols % 32 || (bits != 6 && bits != 8)) {
        throw std::invalid_argument("Mistral 5 row quantization: bad shape or width");
    }
    auto* codes  = static_cast<unsigned char*>(packed);
    auto* scales = reinterpret_cast<unsigned short*>(codes + rows_scale_offset(bits, rows, cols));
    const std::int64_t blocks = std::int64_t(rows) * (cols / 32);
    quantize_rows_kernel<<<static_cast<unsigned>((blocks + 255) / 256), 256, 0, stream>>>(
        in, bits, codes, scales, blocks);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// ggml's Q8_0 rounding, a warp a 32-value block: the block's largest magnitude over 127 as the
// binary16 scale, each value times the FP32 scale's reciprocal rounded half away from zero.
__global__ void round_q8_0_kernel(const B* x, std::int64_t blocks, unsigned char* out) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x % 32);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    const float d    = most / 127.F;
    const float inv  = d != 0.F ? 1.F / d : 0.F;
    unsigned char* q = out + block * 34;
    if (lane == 0) { *reinterpret_cast<__half*>(q) = __float2half_rn(d); }
    reinterpret_cast<signed char*>(q + 2)[lane] = static_cast<signed char>(roundf(v * inv));
}

} // namespace

void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: Q8_0 rows need whole 32-value blocks");
    }
    round_q8_0_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, blocks, static_cast<unsigned char*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
