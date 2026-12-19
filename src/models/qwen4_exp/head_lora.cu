#include "models/qwen4_exp/head_lora.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/pinned_memory.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>

namespace ninfer::models::qwen4_exp {
namespace {

// One adapter's place in the concatenated A/B buffer and its rank, in elements.
struct HeadLoraMeta {
    std::int32_t a_off;
    std::int32_t b_off;
    std::int32_t rank;
    std::int32_t pad;
};

// One block's rows of the vocabulary, and the block's threads.
constexpr int kTileRows = 8192;
constexpr int kBlock    = 256;
constexpr int kWarpSum  = kBlock / 32;

// A block-wide sum of `value` (every thread calls it), through `scratch`'s first kWarpSum
// floats.
__device__ float block_sum(float value, float* scratch) {
    const int lane = threadIdx.x & 31U;
    const int warp = threadIdx.x >> 5U;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    value = threadIdx.x < kWarpSum ? scratch[threadIdx.x] : 0.0F;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0) { scratch[0] = value; }
    }
    __syncthreads();
    return scratch[0];
}

// Adds each adapter's scaled contribution to one logits column: y = A x for the column's hidden
// state, then logits[:, column] += scale * B y. The shared memory holds the column's x in FP32,
// every adapter's y, and the block sum's scratch; the rows run in tiles of kTileRows, one block
// per tile. A column's zero scales skip its adapters' rows entirely.
__global__ void head_lora_add_kernel(const __nv_bfloat16* __restrict__ x, int hidden,
                                     __nv_bfloat16* __restrict__ logits, int vocab,
                                     const float* __restrict__ coef, int n_adapters,
                                     const HeadLoraMeta* __restrict__ meta,
                                     const float* __restrict__ ab) {
    const int column = blockIdx.x;
    extern __shared__ float shared[];
    float* xs  = shared;
    float* ys  = shared + hidden;
    float* red = ys + std::size_t(n_adapters) * kMaxHeadLoraRank;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        xs[h] = __bfloat162float(x[std::size_t(column) * hidden + h]);
    }
    __syncthreads();
    for (int i = 0; i < n_adapters; ++i) {
        const int rank = meta[i].rank;
        const float* a = ab + meta[i].a_off;
        for (int k = 0; k < rank; ++k) {
            float acc = 0.0F;
            const float* row = a + std::size_t(k) * hidden;
            for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
                acc += row[h] * xs[h];
            }
            acc = block_sum(acc, red);
            if (threadIdx.x == 0) { ys[std::size_t(i) * kMaxHeadLoraRank + k] = acc; }
        }
        __syncthreads();
    }
    const std::size_t v0 = std::size_t(blockIdx.y) * kTileRows;
    const std::size_t tail = std::size_t(vocab) - v0;
    const std::size_t step = std::size_t(kTileRows);
    const std::size_t v1 = v0 + (tail < step ? tail : step);
    __nv_bfloat16* col    = logits + std::size_t(column) * vocab;
    float scales[kMaximumLoraAdapters];
    for (int i = 0; i < n_adapters; ++i) {
        scales[i] = coef[std::size_t(column) * n_adapters + i];
    }
    for (std::size_t v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
        float acc = 0.0F;
        for (int i = 0; i < n_adapters; ++i) {
            if (scales[i] == 0.0F) { continue; }
            const float* b = ab + meta[i].b_off + v * meta[i].rank;
            const float* y = ys + std::size_t(i) * kMaxHeadLoraRank;
            float sum      = 0.0F;
            for (int k = 0; k < meta[i].rank; ++k) { sum += b[k] * y[k]; }
            acc += scales[i] * sum;
        }
        if (acc != 0.0F) {
            col[v] = __float2bfloat16(__bfloat162float(col[v]) + acc);
        }
    }
}

} // namespace

struct HeadLora::Impl {
    DeviceContext& device;
    std::vector<HeadLoraAdapter> adapters;
    std::size_t rank;
    std::uint32_t hidden;
    std::uint32_t vocab;
    // The adapters' A and B, one after another, in FP32; each one's place and rank.
    DeviceBuffer ab;
    DeviceBuffer meta;
    // The coefficients of one head call's columns, in turn: a pinned source and its device copy,
    // so a slot is rewritten only once its copy has run.
    static constexpr std::size_t kSlots = 4;
    std::array<std::unique_ptr<PinnedHostBuffer>, kSlots> hosts;
    std::array<DeviceBuffer, kSlots> coef;
    std::array<cudaEvent_t, kSlots> events{};
    std::array<bool, kSlots> busy{};
    std::uint32_t next = 0;

    Impl(DeviceContext& device_, std::vector<HeadLoraAdapter> adapters_, std::size_t rank_,
         std::uint32_t max_columns)
        : device(device_), adapters(std::move(adapters_)), rank(rank_) {
        hidden = adapters.front().a.size() / adapters.front().rank;
        vocab  = adapters.front().b.size() / adapters.front().rank;
        for (const HeadLoraAdapter& adapter : adapters) {
            if (adapter.a.size() != std::size_t(adapter.rank) * hidden ||
                adapter.b.size() != std::size_t(vocab) * adapter.rank) {
                throw std::invalid_argument("qwen4_exp: a head LoRA adapter's tensors do not "
                                            "fit the model's geometry");
            }
        }
        std::vector<HeadLoraMeta> metas(adapters.size());
        std::size_t words = 0;
        for (std::size_t i = 0; i < adapters.size(); ++i) {
            metas[i].a_off = static_cast<std::int32_t>(words);
            words += adapters[i].a.size();
            metas[i].b_off = static_cast<std::int32_t>(words);
            words += adapters[i].b.size();
            metas[i].rank  = static_cast<std::int32_t>(adapters[i].rank);
            metas[i].pad   = 0;
        }
        std::vector<float> flat(words);
        std::size_t at = 0;
        for (const HeadLoraAdapter& adapter : adapters) {
            std::memcpy(flat.data() + at, adapter.a.data(), adapter.a.size() * sizeof(float));
            at += adapter.a.size();
            std::memcpy(flat.data() + at, adapter.b.data(), adapter.b.size() * sizeof(float));
            at += adapter.b.size();
        }
        RankBinding bind(device, rank);
        ab   = DeviceBuffer(words * sizeof(float));
        meta = DeviceBuffer(metas.size() * sizeof(HeadLoraMeta));
        ab.copy_from_host(flat.data(), flat.size() * sizeof(float));
        meta.copy_from_host(metas.data(), metas.size() * sizeof(HeadLoraMeta));
        const std::size_t coef_bytes =
            (std::max<std::uint64_t>(max_columns, 1) * adapters.size() + 1) * sizeof(float);
        for (std::size_t s = 0; s < kSlots; ++s) {
            hosts[s] = std::make_unique<PinnedHostBuffer>(coef_bytes);
            coef[s]  = DeviceBuffer(coef_bytes);
            CUDA_CHECK(cudaEventCreateWithFlags(&events[s], cudaEventDisableTiming));
        }
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl() {
        RankBinding bind(device, rank);
        for (std::size_t s = 0; s < kSlots; ++s) {
            if (events[s] != nullptr) { cudaEventDestroy(events[s]); }
        }
    }

    void apply(const void* x, void* logits, const float* scales, std::int32_t columns,
               cudaStream_t stream) {
        const std::size_t na      = adapters.size();
        const std::size_t bytes  = std::size_t(columns) * na * sizeof(float);
        const std::uint32_t slot = next;
        next                    = (next + 1) % kSlots;
        RankBinding bind(device, rank);
        if (busy[slot]) {
            // The slot's last copy has not run: wait for it before rewriting its source.
            CUDA_CHECK(cudaEventSynchronize(events[slot]));
        }
        float* host = static_cast<float*>(hosts[slot]->data());
        for (std::int32_t j = 0; j < columns; ++j) {
            for (std::size_t a = 0; a < na; ++a) {
                const HeadLoraAdapter& adapter = adapters[a];
                host[std::size_t(j) * na + a] =
                    scales[std::size_t(j) * na + a] * adapter.alpha /
                    static_cast<float>(adapter.rank);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(coef[slot].p, host, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(events[slot], stream));
        busy[slot] = true;
        const std::size_t shared =
            (hidden + na * kMaxHeadLoraRank + kWarpSum) * sizeof(float);
        head_lora_add_kernel<<<dim3(std::size_t(columns),
                                    (vocab + kTileRows - 1) / kTileRows),
                               kBlock, shared, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<int>(hidden),
            static_cast<__nv_bfloat16*>(logits), static_cast<int>(vocab),
            static_cast<const float*>(coef[slot].p), static_cast<int>(na),
            static_cast<const HeadLoraMeta*>(meta.p), static_cast<const float*>(ab.p));
    }
};

HeadLora::HeadLora() = default;

HeadLora::HeadLora(std::vector<HeadLoraAdapter> adapters, DeviceContext& device, std::size_t rank,
                   std::uint32_t max_columns)
    : impl_(adapters.empty() ? nullptr : new Impl(device, std::move(adapters), rank, max_columns)) {
}

HeadLora::~HeadLora() = default;
HeadLora::HeadLora(HeadLora&&) noexcept            = default;
HeadLora& HeadLora::operator=(HeadLora&&) noexcept = default;

std::size_t HeadLora::size() const noexcept { return impl_ ? impl_->adapters.size() : 0; }

void HeadLora::apply(const void* x, void* logits, const float* scales, std::int32_t columns,
                     cudaStream_t stream) {
    impl_->apply(x, logits, scales, columns, stream);
}

} // namespace ninfer::models::qwen4_exp