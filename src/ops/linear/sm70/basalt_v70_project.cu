#include "ops/linear/sm70/basalt_v70_project.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/common/device_tier.h"
#include "ops/linear/sm70/basalt_v70/v70_direct_product.cuh"
#include "ops/linear/sm70/basalt_v70/v70_mma884.cuh"
#include "ops/linear/sm70/basalt_v70/v70_mma884.cuh"
#include "ops/linear/sm70/sm70_bf16_f16.cuh"
#include "ops/linear/sm70/sm70_dequantize.h"
#include "ops/linear/sm70/sm70_epilogue.cuh"
#include "ops/linear/sm70/sm70_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_set>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace ninfer::ops::detail::sm70::basalt_v70 {
namespace {

using namespace ninfer::port::v70;

#if defined(NINFER_TIER_VOLTA)

// What BF16 saturation took from x, added back in FP32 without materializing the FP16
// weight row: decodes one weight row in place (SCALE=64 times the real weight) and walks
// K in the same e=0,2,4,... order as sm70_bf16_f16.cuh's saturated_part.
template <class Row, bool STREAM>
__device__ __forceinline__ float saturated_add_row(const void* W, const void* WS, int panel,
                                                   int row, const __nv_bfloat16* __restrict__ x,
                                                   int k) {
    Row dec = Row::make(W, row, k, panel);
    dec.set_scales(WS);
    const __half2 down = __float2half2_rn(kWeightDown);
    float sum = 0.0f;
    for (int step = 0; step < k / 32; ++step) {
        dec.template load<STREAM>(step);
        uint4 o[4];
        dec.give(step, 1, [&](int c, const uint4& eight) { o[c] = eight; });
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned words[4] = {o[c].x, o[c].y, o[c].z, o[c].w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int e = step * 32 + 8 * c + 2 * p;
                const unsigned word = *reinterpret_cast<const unsigned*>(x + e);
                if (!bf16x2_beyond_f16(word)) { continue; }
                const float2 w = __half22float2(__hmul2(bits_h2(words[p]), down));
                sum = fmaf(w.x, saturated_excess(__uint_as_float(word << 16)), sum);
                sum = fmaf(w.y, saturated_excess(__uint_as_float(word & 0xffff0000u)), sum);
            }
        }
    }
    return sum;
}

// Basalt direct_product_v70.cu's in-place dequant -> shared -> mma884 path, with ninfer's
// DestinationEpilogue and FP32 saturation add-back fused into the epilogue (no FP16 slab
// in HBM, no extra epilogue launch).  X is the natural-K FP16 plane from prepare()/convert_activation.
template <class Row, int FB, int KS, bool STREAM>
__global__ void __launch_bounds__(128, 2) basalt_direct_project_kernel(
    const __half* __restrict__ X, const void* W, const void* WS, int panel_shift,
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint32_t* __restrict__ beyond,
    DestinationEpilogue epilogue, int T, int K, int first) {
    extern __shared__ __align__(16) unsigned char sm[];
    constexpr int NJ = FB / 32;
    constexpr int SIDE = 128 * KS * 2;
    constexpr int STAGE = SIDE + FB * KS * 2;
    constexpr int PER = KS / 8, SET = 32 / PER;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const int t0 = blockIdx.y * 128, f0 = blockIdx.x * FB;
    const int n = min(128, T - t0), ni = (n + 31) / 32;

    const int wb = w - (4 - NJ);
    const int x0 = 32 * w + lane / PER, xc = lane % PER;
    const int wl = 32 * max(wb, 0) + row_of(lane);
    const bool brings = (NJ == 4) || (wb >= 0);
    const uint4* const xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(t0 + x0) * K) + xc;

    Row wrow = Row::make(W, f0 + wl, K, panel_shift);
    wrow.set_scales(WS);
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
            if (ni == 4) ninfer::port::v70::detail::direct_products<4, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else if (ni == 3) ninfer::port::v70::detail::direct_products<3, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else if (ni == 2) ninfer::port::v70::detail::direct_products<2, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else ninfer::port::v70::detail::direct_products<1, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
        }
        __syncthreads();
    }

    const int ct = (lane & 1) + 4 * (lane >> 4);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            const int t = 8 * (p + 4 * i) + ct + 2 * d;
            if (t >= n) { continue; }
            const bool sat = beyond[t0 + t] != 0u;
            const __nv_bfloat16* xt = x_bf16 + static_cast<int64_t>(first + t0 + t) * K;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = f0 + 8 * w + (lane & 2) + 32 * j + 4 * h;
#pragma unroll
                    for (int z = 0; z < 2; ++z) {
                        const int e = 4 * h + 2 * d + z;
                        const int row = col + z;
                        float value = kWeightDown * acc[i][j][e];
                        if (sat) value += saturated_add_row<Row, STREAM>(
                            W, WS, panel_shift, row, xt, K);
                        epilogue(row, first + t0 + t, value);
                    }
                }
        }
}

template <class Row, int FB, int KS>
void launch(const __half* x16, const __nv_bfloat16* x_bf16, const std::uint32_t* beyond,
            const Weight& w, DestinationEpilogue epilogue, int T, int first,
            bool stream_weights, cudaStream_t stream) {
    const size_t smem = static_cast<size_t>(2 * (128 + FB) * KS * 2);
    const dim3 grid(static_cast<unsigned>(w.n / FB), static_cast<unsigned>((T + 127) / 128));
    if (stream_weights)
        basalt_direct_project_kernel<Row, FB, KS, true><<<grid, 128, smem, stream>>>(
            x16, w.qdata, w.scales, row_split_panel_shift(w.layout), x_bf16, beyond, epilogue,
            T, w.k, first);
    else
        basalt_direct_project_kernel<Row, FB, KS, false><<<grid, 128, smem, stream>>>(
            x16, w.qdata, w.scales, row_split_panel_shift(w.layout), x_bf16, beyond, epilogue,
            T, w.k, first);
    CUDA_CHECK(cudaGetLastError());
}

bool aligned(const void* p, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(p) % bytes) == 0u;
}

#endif // NINFER_TIER_VOLTA

} // namespace


// Diagnostics only active with NINFER_BASALT_V70_DEBUG=1; no overhead when off.
inline bool debug_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("NINFER_BASALT_V70_DEBUG");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
inline void debug_reject(const char* key, const Weight& w, std::int32_t tokens,
                         const char* fmt, ...) {
    static std::mutex mu;
    static std::unordered_set<std::string> seen;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (!seen.insert(key).second) { return; }
    }
    std::fprintf(stderr, "NINFER_BASALT_V70: reject[%s] tokens=%d qtype=%d layout=%d "
                        "group=%d group_size=%u scale_dtype=%d n=%d k=%d qdata=%p scales=%p al16=%d: ",
                 key, tokens, int(w.qtype), int(w.layout), w.group, w.group_size,
                 int(w.scale_dtype), w.n, w.k, w.qdata, w.scales, int(aligned(w.qdata, 16)));
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
}

bool enabled() noexcept {
#if defined(NINFER_TIER_VOLTA)
    static const bool volta = current_device_volta();
    static const char* flag = std::getenv("NINFER_BASALT_V70");
    static const bool on = flag != nullptr &&
                           (flag[0] == '1' || flag[0] == 'O' || flag[0] == 'o' || flag[0] == 'T' || flag[0] == 't');
    if (debug_enabled()) {
        static std::atomic<unsigned> calls{0};
        const unsigned c = calls.fetch_add(1, std::memory_order_relaxed) + 1u;
        if (!volta || !on) {
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) == 0u) {
                std::fprintf(stderr, "NINFER_BASALT_V70: disabled (flag=%s volta=%d enabled_calls=%u)\n",
                             flag ? flag : "<unset>", int(volta), c);
            }
        }
    }
    return volta && on;
#else
    return false;
#endif
}

bool supports(const Weight& w, std::int32_t tokens) noexcept {
#if defined(NINFER_TIER_VOLTA)
    const bool dbg = debug_enabled();
    if (dbg) {
        static std::atomic<unsigned> calls{0};
        if ((calls.fetch_add(1, std::memory_order_relaxed) + 1u) % 1024u == 1u) {
            std::fprintf(stderr, "NINFER_BASALT_V70: supports_calls=%u\n",
                         calls.load(std::memory_order_relaxed) + 1u);
        }
    }
    if (!enabled()) {
        if (dbg) debug_reject("disabled", w, tokens, "flag or device not Volta");
        return false;
    }
    if (tokens < 65) {
        if (dbg) debug_reject("tokens_lt_65", w, tokens, "small-T/cuBLAS min");
        return false;
    }
    if (w.qdata == nullptr || w.k <= 0 || w.n <= 0) {
        if (dbg) debug_reject("bad_plane", w, tokens, "null qdata or empty shape");
        return false;
    }
    const bool row_split = w.layout == QuantLayout::RowSplit || w.layout == QuantLayout::RowSplitPanel;
    if (w.qtype == QType::T2_G128_FP16) {
        if (!row_split) {
            if (dbg) debug_reject("row_split_layout", w, tokens, "T2 needs RowSplit/RowSplitPanel");
            return false;
        }
        if (w.scale_dtype != DType::FP16 || w.scales == nullptr) {
            if (dbg) debug_reject("scale_dtype", w, tokens, "T2 needs FP16 scale plane");
            return false;
        }
        if (w.group != 128 || w.group_size != 128) {
            if (dbg) debug_reject("group_mismatch", w, tokens, "T2 needs group=128");
            return false;
        }
        if (w.k % 128 != 0 || w.n % 64 != 0 || !aligned(w.qdata, 16) || !aligned(w.scales, 2)) {
            if (dbg) debug_reject("t2_alignment", w, tokens, "need k%128==0 n%64==0 16B/2B");
            return false;
        }
        return true;
    }
    if (w.qtype == QType::Q4_G64_FP16 || w.qtype == QType::Q8_G32_FP16) {
        const int group = w.qtype == QType::Q4_G64_FP16 ? 64 : 32;
        if (!row_split) {
            if (dbg) debug_reject("row_split_layout", w, tokens, "need RowSplit/RowSplitPanel");
            return false;
        }
        if (w.scale_dtype != DType::FP16 || w.scales == nullptr) {
            if (dbg) debug_reject("scale_dtype", w, tokens, "need FP16 scale plane");
            return false;
        }
        if (w.group != group || w.group_size != group) {
            if (dbg) debug_reject("group_mismatch", w, tokens, "need group=%d", group);
            return false;
        }
        if (w.k % group != 0 || w.n % 64 != 0) {
            if (dbg) debug_reject("shape_alignment", w, tokens, "need k%%%d==0 and n%%64==0", group);
            return false;
        }
        if (!aligned(w.qdata, 16)) {
            if (dbg) debug_reject("qdata_alignment", w, tokens, "need 16B code alignment");
            return false;
        }
        if (!aligned(w.scales, 2)) {
            if (dbg) debug_reject("scale_alignment", w, tokens, "need 2B scale alignment");
            return false;
        }
        return true;
    }
    if (w.qtype == QType::GGUF_Q8_0) {
        if (w.layout != QuantLayout::GgufBlocks || w.k % 256 != 0 || w.n % 64 != 0 || !aligned(w.qdata, 4)) {
            if (dbg) debug_reject("gguf_q8_0", w, tokens, "need GgufBlocks k%%256==0 n%%64==0 4B");
            return false;
        }
        return true;
    }
    if (dbg) debug_reject("unsupported_qtype", w, tokens, "format not in v70 direct set");
    return false;
#else
    (void)w; (void)tokens;
    return false;
#endif
}

bool project(const Activation& x, const Weight& w,
             std::span<const Destination> destinations, cudaStream_t stream) {
#if defined(NINFER_TIER_VOLTA)
    if (debug_enabled()) {
        static std::atomic<unsigned> entry_calls{0};
        const unsigned c = entry_calls.fetch_add(1, std::memory_order_relaxed) + 1u;
        if (c == 1u || c % 256u == 1u) {
            std::fprintf(stderr, "NINFER_BASALT_V70: project_entry calls=%u tokens=%d qtype=%d layout=%d\n",
                         c, x.tokens, int(w.qtype), int(w.layout));
        }
    }
    if (!supports(w, x.tokens) || x.k != w.k || destinations.empty() ||
        destinations.size() > kMaxDestinations) {
        return false;
    }
    if (debug_enabled()) {
        static std::atomic<unsigned> calls{0}, handled{0};
        const unsigned c = calls.fetch_add(1, std::memory_order_relaxed) + 1u;
        const unsigned h = handled.fetch_add(1, std::memory_order_relaxed) + 1u;
        if (h == 1u) {
            std::fprintf(stderr, "NINFER_BASALT_V70: active (Basalt in-place dequant -> shared -> mma884)\n");
        }
        if (c % 64u == 1u) {
            std::fprintf(stderr, "NINFER_BASALT_V70: project calls=%u handled=%u\n", c, h);
        }
    }
    DestinationEpilogue epilogue;
    for (const Destination& d : destinations) { epilogue.set[epilogue.count++] = d; }
    epilogue.factor = row_factor(w);
    const bool stream_weights = [] {
        const char* e = std::getenv("NINFER_BASALT_V70_LDCS");
        return e != nullptr && e[0] == '1';
    }();
    const auto body = [&](const __half* x16, const __nv_bfloat16* bf16,
                          const std::uint32_t* beyond, std::int32_t first, std::int32_t columns) {
        const bool fb128 = (w.n % 128) == 0;
        if (w.qtype == QType::Q4_G64_FP16) {
            if (fb128) launch<RowQ4G64, 128, 32>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
            else       launch<RowQ4G64, 64, 64>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
        } else if (w.qtype == QType::Q8_G32_FP16) {
            if (fb128) launch<RowQ8G32, 128, 32>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
            else       launch<RowQ8G32, 64, 64>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
        } else if (w.qtype == QType::T2_G128_FP16) {
            if (fb128) launch<RowT2G128, 128, 32>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
            else       launch<RowT2G128, 64, 64>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
        } else {
            if (fb128) launch<RowQ8_0, 128, 32>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
            else       launch<RowQ8_0, 64, 64>(x16, bf16, beyond, w, epilogue, columns, first, stream_weights, stream);
        }
    };
    if (x.data != nullptr) {
        body(x.data, x.bf16, beyond_columns(x.data, x.k, x.tokens), 0, x.tokens);
    } else {
        for (std::int32_t first = 0; first < x.tokens; first += kWideColumns) {
            const std::int32_t columns = std::min(kWideColumns, x.tokens - first);
            const __nv_bfloat16* bf16 = x.bf16 + static_cast<std::size_t>(first) * x.k;
            convert_activation(bf16, x.k, columns, x.pass, stream);
            body(x.pass, x.bf16, beyond_columns(x.pass, x.k, columns), first, columns);
        }
    }
    return true;
#else
    (void)x; (void)w; (void)destinations; (void)stream;
    return false;
#endif
}

} // namespace ninfer::ops::detail::sm70::basalt_v70
