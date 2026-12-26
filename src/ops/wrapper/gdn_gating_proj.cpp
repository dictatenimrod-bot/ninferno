#include "core/qtype.h"
#include "core/weight.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"

#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_bf16_weight(const Weight& w, std::int32_t rows, std::int32_t input_rows,
                         const char* name) {
    const std::uint64_t payload_bytes = static_cast<std::uint64_t>(rows) *
                                        static_cast<std::uint64_t>(input_rows) *
                                        sizeof(std::uint16_t);
    if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous ||
        w.payload_bytes < payload_bytes || w.ndim != 2 || w.n != rows || w.k != input_rows ||
        w.shape[0] != rows || w.shape[1] != input_rows || w.padded_shape[0] != rows ||
        w.padded_shape[1] != input_rows || w.qhigh != nullptr || w.scales != nullptr ||
        w.high_plane_bytes != 0 || w.group != 0 || w.group_size != 0 || !aligned_to(w.qdata, 16)) {
        throw std::invalid_argument(std::string("gdn_gating_proj: invalid ") + name);
    }
}

Weight bf16_row_view(const Weight& parent, std::int32_t row_begin, std::int32_t rows) {
    const std::size_t row_bytes = static_cast<std::size_t>(parent.k) * sizeof(std::uint16_t);
    const auto* data            = static_cast<const std::uint8_t*>(parent.qdata) +
                       static_cast<std::size_t>(row_begin) * row_bytes;
    Weight view          = parent;
    view.payload         = data;
    view.payload_bytes   = static_cast<std::uint64_t>(rows) * row_bytes;
    view.qdata           = data;
    view.shape[0]        = rows;
    view.padded_shape[0] = rows;
    view.n               = rows;
    return view;
}

struct GdnControlGeometry {
    std::int32_t input_rows;
    std::int32_t heads;
};

GdnControlGeometry require_control_geometry(std::int32_t heads, std::int32_t input_rows,
                                            const char* name) {
    if (!detail::bf16_gdn_gating_admits({heads, input_rows, 1})) {
        throw std::invalid_argument(std::string("gdn_gating_proj: unsupported ") + name +
                                    " geometry");
    }
    return {.input_rows = input_rows, .heads = heads};
}

// A and B, each [H,D].
GdnControlGeometry require_bf16_pair(const Weight& a_weight, const Weight& b_weight) {
    const auto geometry = require_control_geometry(a_weight.n, a_weight.k, "a_weight");
    require_bf16_weight(a_weight, geometry.heads, geometry.input_rows, "a_weight");
    require_bf16_weight(b_weight, geometry.heads, geometry.input_rows, "b_weight");
    return geometry;
}

// One parent [2H,D]: A in rows [0,H), B in [H,2H).
GdnControlGeometry require_bf16_parent(const Weight& parent) {
    if (parent.n % 2 != 0) {
        throw std::invalid_argument("gdn_gating_proj: unsupported ab_weight geometry");
    }
    // Other dense Qwen3.5 sizes keep the same A/B layout at their own width and head count.
    if (parent.n > 0 && parent.n % 2 == 0 && parent.k > 0) {
        require_bf16_weight(parent, parent.n, parent.k, "ab_weight");
        return {.input_rows = parent.k, .heads = parent.n / 2};
    }
    throw std::invalid_argument("gdn_gating_proj: unsupported ab_weight geometry");
}

void require_vector_tensor(const Tensor& t, DType dtype, std::int32_t n0, const char* op,
                           const char* name) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous() || !aligned_to(t.data, dtype == DType::FP32 ? 4 : 16)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name);
    }
}

void require_sequence_tensor(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t tokens,
                             const char* op, const char* name) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != tokens || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous() || !aligned_to(t.data, dtype == DType::FP32 ? 4 : 16)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name);
    }
}

void require_execution(DeviceExecutionView execution, const char* op) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument(std::string(op) +
                                    ": execution multiprocessor count must be positive");
    }
}

// Only these two shapes have a fused BF16 gating kernel. A GDN control of any other width is
// still the same two projections and gates; it runs as rmsnorm + two FP32 Linears + gate kernel,
// so a new dense Qwen3.5 size needs no new specialization and registered paths keep theirs.
bool registered_geometry(std::int32_t heads, std::int32_t input_rows) noexcept {
    return (heads == 48 && input_rows == 5120) || (heads == 32 && input_rows == 2048);
}

// Dense Qwen3.5 4B/9B have the same 32-head control as 35B-A3B at their own hidden width. Their
// short-column (decode/speculative verification) route is the fused SIMT norm+two controls kernel;
// its template is instantiated per width below. Wider columns keep the generic FP32 route: the
// split-K MMA control kernels are compiled for the 27B/35B widths only.
using NormGatingLaunch = void (*)(const Tensor&, const Tensor&, float, Tensor&, const Weight&,
                                  const Weight&, const Tensor&, const Tensor&, Tensor&, Tensor&,
                                  const Tensor*, cudaStream_t, void*, bool);

NormGatingLaunch dense_norm_launcher(std::int32_t heads, std::int32_t input_rows) noexcept {
    if (heads == 32 && input_rows == 2560) { return detail::bf16_gdn_norm_gating_proj_4b_launch; }
    if (heads == 32 && input_rows == 4096) { return detail::bf16_gdn_norm_gating_proj_9b_launch; }
    return nullptr;
}

void require_dense_norm_control(const Tensor& x, const Tensor& norm_weight, float eps,
                                const Weight& a_weight, const Weight& b_weight,
                                const Tensor& A_log, const Tensor& dt_bias, Tensor& h, Tensor& g,
                                Tensor& beta, DeviceExecutionView execution, const char* op) {
    const std::int32_t heads      = g.ne[0];
    const std::int32_t input_rows = x.ne[0];
    const std::int32_t tokens     = x.ne[1];
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(std::string(op) + ": eps must be positive and finite");
    }
    require_sequence_tensor(x, DType::BF16, input_rows, tokens, op, "x");
    require_vector_tensor(norm_weight, DType::BF16, input_rows, op, "norm_weight");
    require_sequence_tensor(h, DType::BF16, input_rows, tokens, op, "h");
    require_vector_tensor(A_log, DType::FP32, heads, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, heads, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, heads, tokens, op, "g");
    require_sequence_tensor(beta, DType::FP32, heads, tokens, op, "beta");
    require_bf16_weight(a_weight, heads, input_rows, "a_weight");
    require_bf16_weight(b_weight, heads, input_rows, "b_weight");
    require_execution(execution, op);
}

std::size_t matrix_bytes(std::int32_t rows, std::int32_t tokens) {
    if (rows <= 0 || tokens <= 0) {
        throw std::invalid_argument("gdn_gating_proj: invalid generic geometry");
    }
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(tokens) * sizeof(float);
}

void require_generic_control(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                             const Tensor& A_log, const Tensor& dt_bias, Tensor& g, Tensor& beta,
                             DeviceExecutionView execution, const char* op) {
    const std::int32_t heads      = g.ne[0];
    const std::int32_t input_rows = x.ne[0];
    require_sequence_tensor(x, DType::BF16, input_rows, x.ne[1], op, "x");
    require_vector_tensor(A_log, DType::FP32, heads, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, heads, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, heads, g.ne[1], op, "g");
    require_sequence_tensor(beta, DType::FP32, heads, beta.ne[1], op, "beta");
    require_bf16_weight(a_weight, heads, input_rows, "a_weight");
    require_bf16_weight(b_weight, heads, input_rows, "b_weight");
    require_execution(execution, op);
}

void generic_control_proj(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                          const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws,
                          Tensor& g, Tensor& beta, DeviceExecutionView execution) {
    const std::int32_t heads    = g.ne[0];
    const std::int32_t tokens   = x.ne[1];
    auto scope                  = ws.scope();
    Tensor a                    = ws.alloc(DType::FP32, {heads, tokens});
    Tensor b                    = ws.alloc(DType::FP32, {heads, tokens});
    // FP32 destinations keep the projections' FP32 sums all the way into the gate math, as the
    // fused kernels do; no BF16 round trip is added at a new geometry.
    ops::linear(x, a_weight, a, execution.stream);
    ops::linear(x, b_weight, b, execution.stream);
    detail::bf16_gdn_gating_fp32_control_launch(a, b, A_log, dt_bias, g, beta, execution.stream);
}

void generic_norm_control_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                               const Weight& a_weight, const Weight& b_weight,
                               const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws,
                               Tensor& h, Tensor& g, Tensor& beta,
                               DeviceExecutionView execution, void* vector_input,
                               bool transposed) {
    if (vector_input != nullptr) {
        // The caller only reserves an activation when a q8 route exists for this row width.
        ops::rmsnorm_quantize(x, norm_weight, eps, true, nullptr, h, vector_input, x.ne[0],
                              execution.stream, transposed);
    } else {
        ops::rmsnorm(x, norm_weight, eps, true, h, execution.stream);
    }
    generic_control_proj(h, a_weight, b_weight, A_log, dt_bias, ws, g, beta, execution);
}

} // namespace

std::size_t gdn_gating_proj_workspace_capacity_bytes(std::int32_t heads, std::int32_t input_rows,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("gdn_gating_proj: invalid column interval");
    }
    if (registered_geometry(heads, input_rows)) {
        return detail::bf16_gdn_gating_capacity_workspace_bytes(heads, input_rows, min_tokens,
                                                                max_tokens);
    }
    // Two FP32 [heads,T] projections, each from the arena with 256-byte alignment.
    return 2 * matrix_bytes(heads, max_tokens) + 2 * 256;
}

std::size_t gdn_norm_gating_proj_workspace_capacity_bytes(std::int32_t heads,
                                                          std::int32_t input_rows,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("gdn_norm_gating_proj: invalid column interval");
    }
    if (registered_geometry(heads, input_rows)) {
        return detail::bf16_gdn_norm_gating_capacity_workspace_bytes(heads, input_rows, min_tokens,
                                                                     max_tokens);
    }
    // The fused path writes h into the caller's tensor; only a and b come from this arena.
    return 2 * matrix_bytes(heads, max_tokens) + 2 * 256;
}

void gdn_gating_proj(const Tensor& x, const Weight& a_weight, const Weight& b_weight,
                     const Tensor& A_log, const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g,
                     Tensor& beta, DeviceExecutionView execution) {
    constexpr const char* op  = "gdn_gating_proj";
    const std::int32_t tokens = x.ne[1];
    if (!registered_geometry(g.ne[0], x.ne[0])) {
        require_generic_control(x, a_weight, b_weight, A_log, dt_bias, g, beta, execution, op);
        generic_control_proj(x, a_weight, b_weight, A_log, dt_bias, ws, g, beta, execution);
        return;
    }
    require_sequence_tensor(x, DType::BF16, 5120, tokens, op, "x");
    require_vector_tensor(A_log, DType::FP32, 48, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, 48, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, 48, tokens, op, "g");
    require_sequence_tensor(beta, DType::FP32, 48, tokens, op, "beta");
    require_bf16_weight(a_weight, 48, 5120, "a_weight");
    require_bf16_weight(b_weight, 48, 5120, "b_weight");
    require_execution(execution, op);

    detail::bf16_gdn_gating_dispatch(x, a_weight, b_weight, A_log, dt_bias, ws, g, beta, execution);
}

void gdn_gating_proj(const Tensor& x, const Weight& ab_weight, const Tensor& A_log,
                     const Tensor& dt_bias, WorkspaceArena& ws, Tensor& g, Tensor& beta,
                     DeviceExecutionView execution) {
    constexpr const char* op                = "gdn_gating_proj";
    const std::int32_t tokens               = x.ne[1];
    const GdnControlParentGeometry geometry = require_bf16_parent(ab_weight);
    if (!registered_geometry(geometry.heads, geometry.input_rows)) {
        const Weight a_weight = bf16_row_view(ab_weight, 0, geometry.heads);
        const Weight b_weight = bf16_row_view(ab_weight, geometry.heads, geometry.heads);
        require_generic_control(x, a_weight, b_weight, A_log, dt_bias, g, beta, execution, op);
        generic_control_proj(x, a_weight, b_weight, A_log, dt_bias, ws, g, beta, execution);
        return;
    }
    require_sequence_tensor(x, DType::BF16, geometry.input_rows, tokens, op, "x");
    require_vector_tensor(A_log, DType::FP32, geometry.heads, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, geometry.heads, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, geometry.heads, tokens, op, "g");
    require_sequence_tensor(beta, DType::FP32, geometry.heads, tokens, op, "beta");
    require_execution(execution, op);

    const Weight a_weight = bf16_row_view(ab_weight, 0, geometry.heads);
    const Weight b_weight = bf16_row_view(ab_weight, geometry.heads, geometry.heads);
    detail::bf16_gdn_gating_dispatch(x, a_weight, b_weight, A_log, dt_bias, ws, g, beta, execution);
}

void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& a_weight, const Weight& b_weight, const Tensor& A_log,
                          const Tensor& dt_bias, WorkspaceArena& ws, Tensor& h, Tensor& g,
                          Tensor& beta, DeviceExecutionView execution, void* vector_input,
                          bool transposed) {
    constexpr const char* op  = "gdn_norm_gating_proj";
    const std::int32_t tokens = x.ne[1];
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("gdn_norm_gating_proj: eps must be positive and finite");
    }
    // Qwen3.5 4B/9B decode and DFlash verification columns: one fused kernel instead of
    // rmsnorm + two FP32 Linears + a gate kernel. 35B's column bound is reused; wider columns
    // need the split-K MMA control kernels, which are compiled for 27B/35B widths only.
    if (const NormGatingLaunch fused = dense_norm_launcher(g.ne[0], x.ne[0]);
        fused != nullptr && tokens <= detail::kFusedSimt35Columns) {
        require_dense_norm_control(x, norm_weight, eps, a_weight, b_weight, A_log, dt_bias, h, g,
                                   beta, execution, op);
        fused(x, norm_weight, eps, h, a_weight, b_weight, A_log, dt_bias, g, beta, nullptr,
              execution.stream, vector_input, transposed);
        return;
    }
    if (!registered_geometry(g.ne[0], x.ne[0])) {
        require_generic_control(x, a_weight, b_weight, A_log, dt_bias, g, beta, execution, op);
        require_vector_tensor(norm_weight, DType::BF16, x.ne[0], op, "norm_weight");
        require_sequence_tensor(h, DType::BF16, x.ne[0], tokens, op, "h");
        generic_norm_control_proj(x, norm_weight, eps, a_weight, b_weight, A_log, dt_bias, ws, h,
                                  g, beta, execution, vector_input, transposed);
        return;
    }
    require_sequence_tensor(x, DType::BF16, 5120, tokens, op, "x");
    require_vector_tensor(norm_weight, DType::BF16, 5120, op, "norm_weight");
    require_sequence_tensor(h, DType::BF16, 5120, tokens, op, "h");
    require_vector_tensor(A_log, DType::FP32, 48, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, 48, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, 48, tokens, op, "g");
    require_sequence_tensor(beta, DType::FP32, 48, tokens, op, "beta");
    require_bf16_weight(a_weight, 48, 5120, "a_weight");
    require_bf16_weight(b_weight, 48, 5120, "b_weight");
    require_execution(execution, op);

    detail::bf16_gdn_norm_gating_dispatch(x, norm_weight, eps, h, a_weight, b_weight, A_log,
                                          dt_bias, ws, g, beta, execution, nullptr, vector_input,
                                          transposed);
}

void gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                          const Weight& ab_weight, const Tensor& A_log, const Tensor& dt_bias,
                          WorkspaceArena& ws, Tensor& h, Tensor& g, Tensor& beta,
                          DeviceExecutionView execution, void* vector_input, bool transposed) {
    constexpr const char* op  = "gdn_norm_gating_proj";
    const std::int32_t tokens = x.ne[1];
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("gdn_norm_gating_proj: eps must be positive and finite");
    }
    const GdnControlParentGeometry geometry = require_bf16_parent(ab_weight);
    if (const NormGatingLaunch fused = dense_norm_launcher(geometry.heads, geometry.input_rows);
        fused != nullptr && tokens <= detail::kFusedSimt35Columns) {
        const Weight a_weight = bf16_row_view(ab_weight, 0, geometry.heads);
        const Weight b_weight = bf16_row_view(ab_weight, geometry.heads, geometry.heads);
        require_dense_norm_control(x, norm_weight, eps, a_weight, b_weight, A_log, dt_bias, h, g,
                                   beta, execution, op);
        fused(x, norm_weight, eps, h, a_weight, b_weight, A_log, dt_bias, g, beta, nullptr,
              execution.stream, vector_input, transposed);
        return;
    }
    if (!registered_geometry(geometry.heads, geometry.input_rows)) {
        const Weight a_weight = bf16_row_view(ab_weight, 0, geometry.heads);
        const Weight b_weight = bf16_row_view(ab_weight, geometry.heads, geometry.heads);
        require_generic_control(x, a_weight, b_weight, A_log, dt_bias, g, beta, execution, op);
        require_vector_tensor(norm_weight, DType::BF16, geometry.input_rows, op, "norm_weight");
        require_sequence_tensor(h, DType::BF16, geometry.input_rows, tokens, op, "h");
        generic_norm_control_proj(x, norm_weight, eps, a_weight, b_weight, A_log, dt_bias, ws, h,
                                  g, beta, execution, vector_input, transposed);
        return;
    }
    require_sequence_tensor(x, DType::BF16, geometry.input_rows, tokens, op, "x");
    require_vector_tensor(norm_weight, DType::BF16, geometry.input_rows, op, "norm_weight");
    require_sequence_tensor(h, DType::BF16, geometry.input_rows, tokens, op, "h");
    require_vector_tensor(A_log, DType::FP32, geometry.heads, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, geometry.heads, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, geometry.heads, tokens, op, "g");
    require_sequence_tensor(beta, DType::FP32, geometry.heads, tokens, op, "beta");
    require_execution(execution, op);

    const Weight a_weight = bf16_row_view(ab_weight, 0, geometry.heads);
    const Weight b_weight = bf16_row_view(ab_weight, geometry.heads, geometry.heads);
    detail::bf16_gdn_norm_gating_dispatch(x, norm_weight, eps, h, a_weight, b_weight, A_log,
                                          dt_bias, ws, g, beta, execution, nullptr, vector_input,
                                          transposed);
}

void gdn_norm_gating_proj_rotated(const Tensor& x, const Tensor& norm_weight, float eps,
                                  const Weight& a_weight, const Weight& b_weight,
                                  const Tensor& A_log, const Tensor& dt_bias,
                                  const HadamardSigns& signs, WorkspaceArena& ws, Tensor& h,
                                  Tensor& g, Tensor& beta, DeviceExecutionView execution,
                                  void* vector_input, bool transposed) {
    constexpr const char* op  = "gdn_norm_gating_proj_rotated";
    const std::int32_t tokens = x.ne[1];
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "gdn_norm_gating_proj_rotated: eps must be positive and finite");
    }
    const auto [width, heads] = require_bf16_pair(a_weight, b_weight);
    require_sequence_tensor(x, DType::BF16, width, tokens, op, "x");
    require_vector_tensor(norm_weight, DType::BF16, width, op, "norm_weight");
    require_vector_tensor(signs, DType::BF16, width, op, "signs");
    require_sequence_tensor(h, DType::BF16, width, tokens, op, "h");
    require_vector_tensor(A_log, DType::FP32, heads, op, "A_log");
    require_vector_tensor(dt_bias, DType::FP32, heads, op, "dt_bias");
    require_sequence_tensor(g, DType::FP32, heads, tokens, op, "g");
    require_sequence_tensor(beta, DType::FP32, heads, tokens, op, "beta");
    require_execution(execution, op);
    if ((reinterpret_cast<std::uintptr_t>(signs.data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(h.data) & 15U) != 0) {
        throw std::invalid_argument(
            "gdn_norm_gating_proj_rotated: signs and h must be 16-byte aligned");
    }

    detail::bf16_gdn_norm_gating_dispatch(x, norm_weight, eps, h, a_weight, b_weight, A_log,
                                          dt_bias, ws, g, beta, execution, &signs, vector_input,
                                          transposed);
}

} // namespace ninfer::ops
