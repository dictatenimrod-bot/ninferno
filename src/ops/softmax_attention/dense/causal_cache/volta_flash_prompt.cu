// Opt-in FP16 tensor-core flash-attention prompt route for sm_70. The arithmetic is llama.cpp's
// flash_attn_ext_f16 (third_party/ggml-quants, fattn-mma-f16.cuh) through the same bridge Gemma 4
// uses (ops/linear/gguf/ggml_fattn.h). This file only stages ninfer's paged K/V into the contiguous
// FP16 layout the kernel reads, converts Q BF16 -> FP32 and the result back, and builds the causal
// mask; no vendored header is included here, so there is no WARP_SIZE collision with ops/common.
//
// Geometry and the staging scheme follow the volta-revival fork's
// src/ops/launcher/gqa_attention_volta_flash.cu (ncols1*ncols2 = 32 columns on Volta, ncols2 = 2
// for 24q/4kv and 8 for 16q/2kv, a 1024-token Q block, a 256-key pad and a FP32 stream-k merge).

#include "ops/softmax_attention/dense/causal_cache/volta_flash_prompt.h"

#include "ops/linear/gguf/ggml_fattn.h"

#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ops/common/device_tier.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/softmax_attention/dense/causal_cache/geometry.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kHeadDim = kCausalHeadDim;

constexpr int round_up_keys(int n) {
    return ((n + kFlashPromptKeyPad - 1) / kFlashPromptKeyPad) * kFlashPromptKeyPad;
}

__device__ __forceinline__ const std::int32_t* select_block_table(
        const std::int32_t* block_tables, const std::int32_t* table_rows, int logical_pages) {
    const std::int32_t row = table_rows != nullptr ? table_rows[0] : 0;
    return block_tables + static_cast<std::int64_t>(row) * logical_pages;
}

template <typename T>
__device__ __forceinline__ half flash_to_half(T value) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __float2half(__bfloat162float(value));
    } else {
        return value;
    }
}

// Paged BF16/FP16 -> contiguous FP16, one launch per layer over the whole padded visible range.
// Padding rows are zero rather than uninitialized: a mask gives them weight zero and 0 * NaN is
// still 0, unlike NaN * NaN.
template <int kKVHeads, typename T>
__global__ void flash_gather_kv_plain_kernel(
        const T* __restrict__ k_pages, const T* __restrict__ v_pages,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out,
        int n_kv, int n_kv_padded) {
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst =
        static_cast<std::int64_t>(d) + kHeadDim * (h + static_cast<std::int64_t>(kKVHeads) * key);
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t src = paged_kv_element_offset<kHeadDim, kKVHeads>(table, h, key, d);
    k_out[dst] = flash_to_half(k_pages[src]);
    v_out[dst] = flash_to_half(v_pages[src]);
}

// Paged int8-G64 -> contiguous FP16, dequantized once so the flash kernel stays the arithmetic
// boundary.
template <int kKVHeads>
__global__ void flash_gather_kv_i8_kernel(
        const std::int8_t* __restrict__ k_pages, const std::int8_t* __restrict__ v_pages,
        const half* __restrict__ k_scales, const half* __restrict__ v_scales,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out,
        int n_kv, int n_kv_padded) {
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst =
        static_cast<std::int64_t>(d) + kHeadDim * (h + static_cast<std::int64_t>(kKVHeads) * key);
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t code = paged_kv_element_offset<kHeadDim, kKVHeads>(table, h, key, d);
    const int group         = d / kKVCacheInt8Group;
    const std::int64_t scale =
        paged_kv_element_offset<kKVCacheInt8Groups, kKVHeads>(table, h, key, group);
    k_out[dst] = __float2half(static_cast<float>(k_pages[code]) * __half2float(k_scales[scale]));
    v_out[dst] = __float2half(static_cast<float>(v_pages[code]) * __half2float(v_scales[scale]));
}

// Paged rk8v4 / rk4v4 -> contiguous FP16. PackedKeys selects the 4-bit Lloyd-Max key plane
// (rk4v4) over the plain rotated int8 one (rk8v4); values are packed signed int4 at G32.
template <int kKVHeads, bool PackedKeys>
__global__ void flash_gather_kv_packed_kernel(
        const std::uint8_t* __restrict__ k_pages, const std::uint8_t* __restrict__ v_pages,
        const half* __restrict__ k_scales, const half* __restrict__ v_scales,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out,
        int n_kv, int n_kv_padded) {
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst =
        static_cast<std::int64_t>(d) + kHeadDim * (h + static_cast<std::int64_t>(kKVHeads) * key);
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t packed =
        paged_kv_element_offset<kHeadDim / 2, kKVHeads>(table, h, key, d / 2);
    int k_code;
    if constexpr (PackedKeys) {
        const unsigned byte = k_pages[packed];
        k_code = kv_cache_lloyd4_code(static_cast<int>((d & 1) != 0 ? byte >> 4 : byte & 0x0fu));
    } else {
        k_code = reinterpret_cast<const std::int8_t*>(
            k_pages)[paged_kv_element_offset<kHeadDim, kKVHeads>(table, h, key, d)];
    }
    const std::int64_t k_scale = paged_kv_element_offset<kKVCacheInt8Groups, kKVHeads>(
        table, h, key, d / kKVCacheInt8Group);
    const std::int64_t v_scale = paged_kv_element_offset<kKVCacheInt4ValueGroups, kKVHeads>(
        table, h, key, d / kKVCacheInt4ValueGroup);
    k_out[dst] = __float2half(static_cast<float>(k_code) * __half2float(k_scales[k_scale]));
    v_out[dst] = __float2half(static_cast<float>(kv_cache_int4_unpack(v_pages[packed], d & 1)) *
                              __half2float(v_scales[v_scale]));
}

// BF16 -> FP32 Q, same element order (the flash kernel and ninfer agree on [t][h][d]).
__global__ void flash_convert_q_kernel(const __nv_bfloat16* __restrict__ q,
                                       float* __restrict__ out, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    out[i] = __bfloat162float(q[i]);
}

// Rotated K needs Q in the same normalized-Hadamard basis. One warp owns a D256 row so K crosses
// the exact boundary before its four independent G64 encoders.
__launch_bounds__(256) __global__ void flash_convert_q_i8_kernel(
        const __nv_bfloat16* __restrict__ q, float* __restrict__ out, int rows) {
    constexpr int kWarps = 8;
    const int row = static_cast<int>(blockIdx.x) * kWarps + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows) { return; }
    float values[8];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int d = lane + 32 * item;
        values[item] = __bfloat162float(q[static_cast<std::int64_t>(row) * kHeadDim + d]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int d = lane + 32 * item;
        out[static_cast<std::int64_t>(row) * kHeadDim + d] = values[item];
    }
}

// FP32 -> BF16 out with the same column masking as every other prompt route.
__global__ void flash_convert_out_kernel(const float* __restrict__ in,
                                         __nv_bfloat16* __restrict__ out, std::int64_t count,
                                         const std::int32_t* __restrict__ valid_columns,
                                         int first_column, int column_elements) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const bool live = valid_columns == nullptr ||
                      first_column + static_cast<int>(i / column_elements) < valid_columns[0];
    out[i] = __float2bfloat16(live ? in[i] : 0.0f);
}

// Causal mask for one Q block, from device-side positions: a non-sequential position layout cannot
// silently produce a wrong mask. Padding rows are fully masked; their outputs are discarded.
__global__ void flash_build_mask_kernel(const std::int32_t* __restrict__ positions,
                                        int token_begin, int rows_valid,
                                        half* __restrict__ mask, int n_kv) {
    const int row = blockIdx.x;
    const std::int32_t last_visible = row < rows_valid ? positions[token_begin + row] : -1;
    half* mask_row = mask + static_cast<std::int64_t>(row) * n_kv;
    for (int key = threadIdx.x; key < n_kv; key += blockDim.x) {
        mask_row[key] = key <= last_visible ? __float2half(0.0f) : __float2half(-INFINITY);
    }
}

} // namespace

bool sm70_flash_prompt_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_FLASH_PROMPT");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled && current_device_volta();
}

bool sm70_flash_prompt_applies(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t width,
                               std::int32_t batch, KvCacheStorage storage) {
    if (!sm70_flash_prompt_enabled() || batch != 1 || width < kFlashPromptMinimumWidth) {
        return false;
    }
    // A tensor-parallel rank takes a contiguous run of its model's query/KV heads: 12/2 or 18/3 of
    // the 24/4 geometry, 8/1 of the 16/2 one. The bridge groups by heads-per-KV, so judge the route
    // by the model geometry the call belongs to, not by the rank's head count.
    if (!causal_attention_geometry_supported(q_heads, kv_heads)) { return false; }
    // Group 4's split-KV small-T profile replaces its old generic prompt route; the flash prompt's
    // staged-KV gather is shaped for the registered geometries only.
    if (causal_attention_group4_geometry(q_heads, kv_heads)) { return false; }
    const std::int32_t model_q_heads = causal_attention_model_query_heads(q_heads);
    if (model_q_heads != CausalD256H24Kv4::ModelQHeads &&
        model_q_heads != CausalD256H16Kv2::ModelQHeads) {
        return false;
    }
    switch (storage) {
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Float16:
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return true;
    default:
        // FP8, NVFP4, K8V4, bf16p and the other rotated codings keep their current route.
        return false;
    }
}

template <int kKVHeads>
void gather_kv_for_launch(PagedKVBatchLayerView cache, const std::int32_t* tables,
                          const std::int32_t* rows, int logical_pages, int n_kv,
                          int visible_keys, Tensor& k_gathered, Tensor& v_gathered,
                          cudaStream_t stream) {
    if (cache.storage == KvCacheStorage::Int8Group64) {
        flash_gather_kv_i8_kernel<kKVHeads><<<dim3(n_kv, kKVHeads), kHeadDim, 0, stream>>>(
            static_cast<const std::int8_t*>(cache.k_pages.data),
            static_cast<const std::int8_t*>(cache.v_pages.data),
            static_cast<const half*>(cache.k_scale_pages.data),
            static_cast<const half*>(cache.v_scale_pages.data), tables, rows, logical_pages,
            static_cast<half*>(k_gathered.data), static_cast<half*>(v_gathered.data),
            visible_keys, n_kv);
    } else if (cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64) {
        flash_gather_kv_packed_kernel<kKVHeads, false>
            <<<dim3(n_kv, kKVHeads), kHeadDim, 0, stream>>>(
                static_cast<const std::uint8_t*>(cache.k_pages.data),
                static_cast<const std::uint8_t*>(cache.v_pages.data),
                static_cast<const half*>(cache.k_scale_pages.data),
                static_cast<const half*>(cache.v_scale_pages.data), tables, rows,
                logical_pages, static_cast<half*>(k_gathered.data),
                static_cast<half*>(v_gathered.data), visible_keys, n_kv);
    } else if (cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value) {
        flash_gather_kv_packed_kernel<kKVHeads, true>
            <<<dim3(n_kv, kKVHeads), kHeadDim, 0, stream>>>(
                static_cast<const std::uint8_t*>(cache.k_pages.data),
                static_cast<const std::uint8_t*>(cache.v_pages.data),
                static_cast<const half*>(cache.k_scale_pages.data),
                static_cast<const half*>(cache.v_scale_pages.data), tables, rows,
                logical_pages, static_cast<half*>(k_gathered.data),
                static_cast<half*>(v_gathered.data), visible_keys, n_kv);
    } else if (cache.storage == KvCacheStorage::BFloat16) {
        flash_gather_kv_plain_kernel<kKVHeads, __nv_bfloat16>
            <<<dim3(n_kv, kKVHeads), kHeadDim, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                static_cast<const __nv_bfloat16*>(cache.v_pages.data), tables, rows,
                logical_pages, static_cast<half*>(k_gathered.data),
                static_cast<half*>(v_gathered.data), visible_keys, n_kv);
    } else {
        flash_gather_kv_plain_kernel<kKVHeads, half><<<dim3(n_kv, kKVHeads), kHeadDim, 0, stream>>>(
            static_cast<const half*>(cache.k_pages.data),
            static_cast<const half*>(cache.v_pages.data), tables, rows, logical_pages,
            static_cast<half*>(k_gathered.data), static_cast<half*>(v_gathered.data),
            visible_keys, n_kv);
    }
}

std::size_t sm70_flash_prompt_stream_k_bytes(std::int32_t q_heads, std::int32_t kv_heads) {
    return gguf::flash_attention_workspace_bytes(kHeadDim, q_heads, kv_heads,
                                                 kFlashPromptQBlockTokens);
}

void sm70_flash_prompt_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale,
                              PagedKVBatchLayerView cache, std::int32_t kv_heads,
                              std::uint32_t max_visible_keys,
                              Tensor& k_gathered, Tensor& v_gathered, Tensor& mask,
                              Tensor& q_f32, Tensor& out_f32, Tensor& stream_k, Tensor& out,
                              cudaStream_t stream) {
    const int q_heads  = q.ne[1];
    const int width    = q.ne[2];
    const int n_kv     = round_up_keys(static_cast<int>(max_visible_keys));
    const int logical_pages = cache.block_tables.ne[0];

    auto* tables     = static_cast<const std::int32_t*>(cache.block_tables.data);
    auto* rows       = static_cast<const std::int32_t*>(table_rows.data);
    auto* position   = static_cast<const std::int32_t*>(positions.data);
    auto* valid      = static_cast<const std::int32_t*>(valid_columns.data);

    // 1. Append this call's rows. A cached call has null K and attends over the cache as-is.
    if (k.data != nullptr) {
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
    }

    // 2. Gather the padded visible range paged -> contiguous FP16, once per layer.
    const int visible_keys = static_cast<int>(max_visible_keys);
    // A TP rank holds a contiguous KV-head run (4/3/2/1 here), so the gather's page stride is its
    // own head count, not the model's.
    if (kv_heads == 4) {
        gather_kv_for_launch<4>(cache, tables, rows, logical_pages, n_kv, visible_keys,
                                k_gathered, v_gathered, stream);
    } else if (kv_heads == 3) {
        gather_kv_for_launch<3>(cache, tables, rows, logical_pages, n_kv, visible_keys,
                                k_gathered, v_gathered, stream);
    } else if (kv_heads == 2) {
        gather_kv_for_launch<2>(cache, tables, rows, logical_pages, n_kv, visible_keys,
                                k_gathered, v_gathered, stream);
    } else {
        gather_kv_for_launch<1>(cache, tables, rows, logical_pages, n_kv, visible_keys,
                                k_gathered, v_gathered, stream);
    }

    // 3. Q blocks through the bridge. Attending over the full gathered range for every block keeps
    //    the workspace independent of the block index; the position mask limits each row.
    const bool rotated_keys = cache.storage != KvCacheStorage::BFloat16 &&
                              cache.storage != KvCacheStorage::Float16;
    constexpr int kConvertThreads = 256;
    const std::size_t stream_k_bytes = sm70_flash_prompt_stream_k_bytes(q_heads, kv_heads);

    for (int begin = 0; begin < width; begin += kFlashPromptQBlockTokens) {
        const int tokens = std::min(kFlashPromptQBlockTokens, width - begin);
        const std::int64_t q_count = static_cast<std::int64_t>(tokens) * q_heads * kHeadDim;
        const int convert_blocks =
            static_cast<int>((q_count + kConvertThreads - 1) / kConvertThreads);
        const auto* q_begin = static_cast<const __nv_bfloat16*>(q.data) +
                              static_cast<std::int64_t>(begin) * q_heads * kHeadDim;

        if (rotated_keys) {
            const int rows = tokens * q_heads;
            flash_convert_q_i8_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(
                q_begin, static_cast<float*>(q_f32.data), rows);
        } else {
            flash_convert_q_kernel<<<convert_blocks, kConvertThreads, 0, stream>>>(
                q_begin, static_cast<float*>(q_f32.data), q_count);
        }

        flash_build_mask_kernel<<<tokens, 256, 0, stream>>>(position, begin, tokens,
                                                            static_cast<half*>(mask.data), n_kv);
        cudaMemsetAsync(out_f32.data, 0, q_count * sizeof(float), stream);

        gguf::FlashAttentionArgs args;
        args.head_dim         = kHeadDim;
        args.query_heads      = q_heads;
        args.kv_heads         = kv_heads;
        args.tokens           = tokens;
        args.q                = static_cast<const float*>(q_f32.data);
        args.q_token_stride   = static_cast<std::int64_t>(q_heads) * kHeadDim;
        args.k                = k_gathered.data;
        args.v                = v_gathered.data;
        args.row_bytes        = static_cast<std::int64_t>(kHeadDim) * kv_heads * sizeof(half);
        args.head_bytes       = static_cast<std::int64_t>(kHeadDim) * sizeof(half);
        args.slots            = n_kv;
        args.mask             = mask.data;
        args.mask_row_halves  = n_kv;
        args.out              = static_cast<float*>(out_f32.data);
        args.scale            = scale;
        gguf::flash_attention(args, stream_k.data, stream_k_bytes, stream);

        flash_convert_out_kernel<<<convert_blocks, kConvertThreads, 0, stream>>>(
            static_cast<const float*>(out_f32.data),
            static_cast<__nv_bfloat16*>(out.data) +
                static_cast<std::int64_t>(begin) * q_heads * kHeadDim,
            q_count, valid, begin, q_heads * kHeadDim);
    }
}

} // namespace ninfer::ops::detail
