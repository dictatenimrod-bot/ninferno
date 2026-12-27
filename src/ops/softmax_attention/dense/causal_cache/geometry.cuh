#pragma once

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

// The head dimension of every causal attention geometry.
inline constexpr int kCausalHeadDim = 256;

// A causal attention geometry fixes the query heads per KV head (GroupSize) and the small-T split
// scale at compile time. How many KV heads a call attends with is a run-time count: the model's,
// or a tensor-parallel rank's run of them, at most ModelKVHeads. Every kernel takes it from its
// launch grid, which spans the call's KV heads (small-T partials, packed-GQA prompts) or query
// heads (reductions, prompts, merges). ModelQHeads names the model geometry whose device-profile
// routes a call takes.
template <int GroupSizeValue, int ModelKVHeadsValue, int SmallTSplitScaleValue>
struct CausalAttentionGeometry {
    static_assert(GroupSizeValue > 0 && ModelKVHeadsValue > 0 && SmallTSplitScaleValue > 0);

    static constexpr int GroupSize           = GroupSizeValue;
    static constexpr int ModelKVHeads        = ModelKVHeadsValue;
    static constexpr int ModelQHeads         = GroupSize * ModelKVHeads;
    static constexpr int SmallTSplitScale    = SmallTSplitScaleValue;
    static constexpr int SmallTMaximumSplits = 85 * SmallTSplitScale;
    // The widest call the small-T kernels take: at most 48 query rows a KV head, and eight columns.
    static constexpr int SmallTWidest = 48 / GroupSize < 8 ? 48 / GroupSize : 8;
};

using CausalD256H24Kv4 = CausalAttentionGeometry<6, 4, 1>;
using CausalD256H16Kv2 = CausalAttentionGeometry<8, 2, 2>;
// Qwen3.5's 9B and 4B (16 over 4) and, as a run of two KV heads, its 2B and 0.8B (8 over 2).
using CausalD256H16Kv4 = CausalAttentionGeometry<4, 4, 1>;

// Dense Qwen3.5 4B/9B: 16 query heads over 4 KV heads (group 4), head dimension 256. Volta's
// split-KV small-T kernels are compiled for it as a third compile-time profile, so decode and
// verification take the same parallel route as the registered 24/4 and 16/2 geometries. The two
// registered profiles keep their own instantiations: a query-head count alone cannot tell 16/4
// from 16/2, so callers that know only the query heads keep using with_causal_query_geometry and
// callers with both head counts use with_causal_geometry.
using CausalD256H16Kv4 = CausalAttentionGeometry<4, 4, 1>;

inline constexpr int kCausalGroup4 = CausalD256H16Kv4::GroupSize;

[[nodiscard]] constexpr bool causal_attention_group4_geometry(std::int32_t query_heads,
                                                              std::int32_t kv_heads) noexcept {
    return kv_heads > 0 && query_heads > 0 && query_heads % kv_heads == 0 &&
           query_heads / kv_heads == kCausalGroup4;
}

// Whether `query_heads` over `kv_heads` is one of those geometries or a run of its KV heads.
[[nodiscard]] constexpr bool causal_attention_geometry_supported(std::int32_t query_heads,
                                                                 std::int32_t kv_heads) {
    if (kv_heads <= 0 || query_heads % kv_heads != 0) { return false; }
    const std::int32_t group = query_heads / kv_heads;
    return (group == CausalD256H24Kv4::GroupSize && kv_heads <= CausalD256H24Kv4::ModelKVHeads) ||
           (group == CausalD256H16Kv2::GroupSize && kv_heads <= CausalD256H16Kv2::ModelKVHeads) ||
           (group == CausalD256H16Kv4::GroupSize && kv_heads <= CausalD256H16Kv4::ModelKVHeads);
}

// Calls `f.template operator()<Geometry>()` with the geometry of `query_heads` over `kv_heads`.
// Throws for any other pair.
template <typename F>
decltype(auto) with_causal_geometry(std::int32_t query_heads, std::int32_t kv_heads, F&& f) {
    if (!causal_attention_geometry_supported(query_heads, kv_heads)) {
        throw std::invalid_argument("causal attention: unsupported head geometry");
    }
    switch (query_heads / kv_heads) {
    case CausalD256H24Kv4::GroupSize:
        return f.template operator()<CausalD256H24Kv4>();
    case CausalD256H16Kv4::GroupSize:
        return f.template operator()<CausalD256H16Kv4>();
    default:
        return f.template operator()<CausalD256H16Kv2>();
    }
}

// The widest small-T call of the geometry of `query_heads` over `kv_heads`: eight columns, or six
// with eight query heads per KV head, whose calls take routes, chunks and tiles of their own.
[[nodiscard]] inline std::int32_t causal_attention_small_t_widest(std::int32_t query_heads,
                                                                  std::int32_t kv_heads) {
    std::int32_t widest = 0;
    with_causal_geometry(query_heads, kv_heads,
                         [&]<typename Geometry>() { widest = Geometry::SmallTWidest; });
    return widest;
}

// The same for a call named by its query heads alone. A call holds whole groups of query heads, and
// the geometries' counts (6, 12, 18 or 24, and 8 or 16) do not overlap. The 16/4 geometry shares its
// query-head count with 16/2, so a group-4 caller must use with_causal_geometry instead.
template <typename F>
decltype(auto) with_causal_query_geometry(std::int32_t query_heads, F&& f) {
    const std::int32_t group = query_heads % CausalD256H24Kv4::GroupSize == 0
                                   ? CausalD256H24Kv4::GroupSize
                                   : CausalD256H16Kv2::GroupSize;
    return with_causal_geometry(query_heads, query_heads / group, static_cast<F&&>(f));
}

// The query heads of the model whose geometry a call with `query_heads` takes: a tensor-parallel
// share takes its model's measured routes, chunks and tiles.
[[nodiscard]] inline std::int32_t causal_attention_model_query_heads(std::int32_t query_heads) {
    return with_causal_query_geometry(query_heads,
                                      []<typename Geometry>() { return Geometry::ModelQHeads; });
}

} // namespace ninfer::ops
