#include "models/dspine/proposal_tree.h"
#include "models/muse_glimmer/executor.h"
#include "models/muse_glimmer/lora.h"

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/host_copy.h"
#include "core/image_blocks.h"
#include "core/paged_kv_page.h"
#include "core/pdl_scope.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/dspine/runtime.h"
#include "models/kv_page_pool.h"
#include "models/muse_glimmer/fmm/adapter.h"
#include "models/muse_glimmer/fmm/nope_fmm.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/rank_team.h"
#include "models/muse_glimmer/vision.h"
#include "models/muse_glimmer/vision_kernels.h"
#include "models/muse_glimmer/volta/nvfp4_lm_head.h"
#include "models/muse_glimmer/volta/nvfp4_prefill.h"
#include "models/muse_glimmer/volta/dflash2.h"
#include "models/muse_glimmer/volta/prefill_glue.h"
#include "models/muse_glimmer/volta/ridge_maps.h"
#include "models/sealed_sequences.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/nvfp4_decode.h"
#include "ninfer/ops/weight_input.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/kv_cache/row128_rotate.h"
#include "ops/linear/gguf/ggml_fattn.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/gguf/scaled_hadamard.h"
#include "ops/linear_swiglu/q4cublas/cublas_prefill_gate.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"
#include "runtime/contract/mtp_adaptive.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <string>
#include <deque>
#include <list>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::muse_glimmer {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;

std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

const float* fp32(const Model& model, WeightId id, std::int32_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {count});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

// The projection of `ids`, rows of one stored parent when there are several; `a16` keeps its
// activations BF16 whatever its recipe permits.
ops::SingleProjectionWeight projection(const Model& model, std::initializer_list<WeightId> ids,
                                       bool a16 = false) {
    std::vector<ops::WeightInput> inputs;
    for (const WeightId id : ids) { inputs.push_back(model.input(id)); }
    if (inputs.size() > 1 && !ops::joins(inputs)) {
        throw std::invalid_argument("muse_glimmer: projection parts are not one stored parent");
    }
    ops::SingleProjectionWeight w =
        inputs.size() == 1 ? ops::prepare_linear_weight(inputs.front())
                           : ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs));
    if (a16) { w.policy = ops::LinearPolicy::A16Only; }
    return w;
}

// An NVFP4 projection of whole 128-row tiles and 64-value groups, which the int8 tensor cores take.
bool takes_nvfp4_int8(const ops::SingleProjectionWeight& w) {
    return w.weight.qtype == QType::NVFP4 && w.weight.n % 128 == 0 && w.weight.k % 64 == 0;
}

// --nvfp4-w4a8-int: such a projection runs on the int8 tensor cores at every width.
void route_nvfp4_int8(ops::SingleProjectionWeight& w) {
    if (takes_nvfp4_int8(w)) { w.policy = ops::LinearPolicy::AllowNvfp4Int8; }
}

// Whether some call of first..last rows multiplies projection w by BF16 rows through cuBLAS, as the
// card's profile chooses among the A16 routes.
bool takes_exact_cublas(const ops::SingleProjectionWeight& w, int first, int last) {
    return w.policy == ops::LinearPolicy::A16Only && ops::detail::nvfp4_cublas_supported(w.weight) &&
           ops::detail::nvfp4_cublas_exact_takes(w.weight.n, w.weight.k, first, last);
}

// --int4-w4a8: a packed INT4 projection in the tensor cores' order takes INT8 activations at every
// width.
void route_int4_int8(ops::SingleProjectionWeight& w) {
    if (w.weight.qtype == QType::FRACTIONAL_Q4_G256_MMA) {
        w.policy = ops::LinearPolicy::AllowA8Int;
    }
}

// The rows of several projections of one input, one part after the other: one part where they are
// rows of one stored parent (the release's formats), a part per projection where each is a matrix
// of its own (a GGUF's blocks, whose format differs from matrix to matrix).
struct JointProjection {
    std::vector<ops::SingleProjectionWeight> parts;
    int rows = 0;

    [[nodiscard]] bool nvfp4() const {
        return parts.size() == 1 && parts.front().weight.qtype == QType::NVFP4;
    }
};

JointProjection joint_projection(const Model& model, std::initializer_list<WeightId> ids,
                                 bool a16 = false) {
    JointProjection out;
    const bool blocks = std::all_of(ids.begin(), ids.end(), [&](WeightId id) {
        return is_gguf(contiguous_weight_region(model.weight(id).view).parent->geometry.format);
    });
    if (blocks) {
        for (const WeightId id : ids) { out.parts.push_back(projection(model, {id}, a16)); }
    } else {
        out.parts.push_back(projection(model, ids, a16));
    }
    for (const auto& part : out.parts) { out.rows += part.weight.n; }
    return out;
}

// A context-sized cache plane: rows of `row_bytes`, `rows` of them for each owner (a sequence's
// KV heads), `position_bytes` a position, zeroed. Owned whole, or a growable region whose granules
// come from the shared KV page pool as far as each owner's grant reaches (Impl::back).
struct KvArea {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    int rows = 0;

    KvArea() = default;
    KvArea(std::size_t owners, int rows_per_owner, std::size_t row, std::size_t position,
           const KvPagePool* pool = nullptr)
        : bytes(owners * std::size_t(rows_per_owner) * row), row_bytes(row),
          position_bytes(position), rows(rows_per_owner) {
        if (pool != nullptr) {
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            p = owned.p;
        }
    }
    // Device bytes the area holds whatever its owners reach (none: a pool's).
    [[nodiscard]] std::size_t fixed_bytes() const noexcept { return region ? 0 : bytes; }
};

struct LayerPlan {
    bool full = false;
    JointProjection qkvg, gate_up;
    ops::SingleProjectionWeight output, down;
    const float *input_norm = nullptr, *post_attention_norm = nullptr, *ffn_norm = nullptr,
                *post_ffn_norm = nullptr;
    kernels::TailDirections attention_lora{}, mlp_lora{};
    // The ablation's directions (null: none in this sublayer) and strengths.
    const float *attention_direction = nullptr, *mlp_direction = nullptr;
    float attention_strength = 0.0f, mlp_strength = 0.0f;
    // The F16 K and V caches: [sequences][kv heads][slots][D]. A quantized run's full block
    // (kv_format.h) stores its rows' codes and scales instead, K then V, each [sequences][kv
    // heads][slots][bytes of a row], seen by the kernels through k_plane and v_plane. A sealed
    // run's keeps its pages in k_codes and v_codes, a row a sequence, beside its edge store
    // (models/sealed_sequences.h).
    KvArea k, v;
    KvArea k_codes, k_scales, v_codes, v_scales;
    KvPlaneView k_plane, v_plane;
    DeviceBuffer edges;
    int slots = 0, ring = 0;
    std::int64_t seq_stride = 0, head_stride = 0; // elements of a cache (and of its staging)
    // The checkpoint of every sequence's rings, or of its edge store in a sealed full block
    // (snapshot()), allocated with the cache: K, then V.
    std::vector<DeviceBuffer> checkpoint;
    // Decode page-screening statistics for a full block (null when disabled): the K sums
    // [sequences][kv_heads][pages][D] and page max |K| [sequences][kv_heads][pages], built
    // by kernels::update_page_stats_* as rows are written.
    DeviceBuffer screen_sum, screen_max;
    // FMM-2 page statistics for a full block (null when disabled): the K^2 sums and the
    // per-dimension key interval [box_min, box_max], laid out [sequences][kv_heads][pages][D],
    // built by the same update_page_stats_* calls as the screen statistics; plus `fmm_vmean`,
    // the per-page V sums in the same layout, built by update_page_vmean_*.
    DeviceBuffer fmm_sum, fmm_sum2, fmm_box_min, fmm_box_max, fmm_vmean;
    // FMM-2 prefill's dense F16 shadow of this rank's full KV (NINFER_MUSE_FMM_PREFILL,
    // default off): [pos][kv_heads][D], written from qkv_post's F16 staging rows and read
    // by the volta-revival NopeFmmLayer kernels through the adapter.
    DeviceBuffer fmm_shadow_k, fmm_shadow_v;
};

// Graph keys: a decode step's rows, kVerifyKey + a verification's rows, kSealedVerifyKey + the
// rows of a sealed run's verification of several sequences (each a call of its own).
constexpr std::uint32_t kVerifyKey       = 1000;
constexpr std::uint32_t kSealedVerifyKey = 2000;
// A verification width may occur on both sides of the INT8 pairing threshold.
constexpr std::uint32_t kPairVerifyKey   = 3000;
constexpr std::uint32_t kTreeVerifyKey   = 4000;
// A divided drafter's proposal: this plus its own key (dflash2::Share::replay).
constexpr std::uint32_t kDraftKey = 1U << 24;

// The positions a sequence can take back beyond a round's drafts: its rings hold this many past
// the window (rewind_slack()).
constexpr std::uint32_t kRewindSlack = 64;

// The most sequences a drafter's call takes.
constexpr std::uint32_t kSpineRows = Executor::kMaxDraftedSequences;

// The head columns of one FP32 plane. A divided head takes as many, since a product's route, and so
// its rounding, follows its width.
constexpr int kHeadRows = 64;

struct GraphEntry {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool warmed   = false; // ran once eagerly, so every kernel is loaded before the capture
    bool captured = false; // captured (on every rank of a team; rank 0 holds the executable)
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    const TextConfig& config;
    cudaStream_t stream = nullptr;
    // Tensor parallelism: this Impl's rank of `team` (none: one device), its device, and how many
    // ranks hold KV heads (a prefix of them), whose partials an o-projection sums.
    std::size_t rank      = 0;
    RankTeam* team        = nullptr;
    int device_id         = 0;
    std::size_t attending = 1;
    std::uint64_t page_budget = 0; // this rank's bytes of the KV page pool
    // The drafter's window and whether it taps the final-normed rows, on every rank: a prompt
    // pass's control flow follows them, also where rank 0 alone holds the drafter.
    std::int64_t tap_window = 0;
    bool final_tap          = false;
    // Media reach this rank: rank 0 encodes them, and every rank takes their rows.
    bool receives_media           = false;
    std::size_t media_max_patches = 0;
    [[nodiscard]] bool root() const noexcept { return rank == 0; }

    // The rows of the prompt pass under way (0: none), which say whether a block matrix takes its
    // int8 form for it (int8_matrix). A pass of up to kNarrowPassRows rows exchanges FP32 partial
    // sums between the ranks.
    static constexpr int kNarrowPassRows = 64;
    int prompt_rows                      = 0;
    bool int8_prompts                    = false; // some matrix takes one in some pass of this rank

    // Whether the pass under way takes fast_prefill_int8_cores: not one of up to kNarrowPassRows
    // rows (the span that closes the reasoning, a short turn). The kernel pads its token tile to
    // 128 columns, and an RTX 4090 ran passes of 16 to 64 rows slower on it than on the default
    // route (docs/muse-glimmer.md#fast-prefill).
    [[nodiscard]] bool int8_core_pass() const noexcept {
        return options.fast_prefill_int8_cores && prompt_rows > kNarrowPassRows;
    }
    // How such a pass's partial sums cross between the ranks; FP32 in every other pass.
    TensorParallelPartials partials = TensorParallelPartials::Fp32;
    struct PromptRoutes {
        Impl& impl;
        PromptRoutes(Impl& i, int rows) : impl(i) {
            impl.prompt_rows = rows;
            if (rows > kNarrowPassRows) { impl.partials = impl.options.tensor_prompt_partials; }
        }
        ~PromptRoutes() {
            impl.prompt_rows = 0;
            impl.partials    = TensorParallelPartials::Fp32;
        }
        PromptRoutes(const PromptRoutes&)            = delete;
        PromptRoutes& operator=(const PromptRoutes&) = delete;
    };
    // A wide prompt pass over several ranks runs each exchange in runs of rows: a run's partials
    // cross on the ranks' side streams while their streams compute the next run
    // (RankTeam::exchange_piece). A run attends over the keys up to its own last row, as a shorter
    // chunk would; a pass of several sequences or branches, and one over quantized or sealed
    // keys, attends in one call per piece. A block leaves its MLP's exchange under way; the next
    // step on each run takes it back and adds it to the residual (settle).
    static constexpr int kRunRows = 256; // the narrowest run
    struct RowRun {
        int row  = 0;
        int rows = 0;
    };
    struct RowRuns {
        std::vector<RowRun> runs; // empty: whole exchanges
        std::ptrdiff_t block = -1; // the block whose MLP exchange is under way
        float* y         = nullptr; // [T][H], what the exchanges store
        float* h         = nullptr;
        __nv_bfloat16* x = nullptr;
        float* final_f32 = nullptr;
    };
    RowRuns piped;
    // The rows of each run of a pass of `t` rows: whole 64-row blocks, but for the last.
    [[nodiscard]] int run_rows(int t) const {
        // NINFER_MUSE_VOLTA_PREFILL: the full piece count (runs of ~1k rows) overlaps the
        // exchange reduce behind the next run's GEMMs; fewer runs leave the main stream
        // waiting on take_back (measured: pieces 4 → ~857 tok/s vs 2 → ~760, 1 → ~668 on a
        // 32k prompt). NINFER_MUSE_VOLTA_PIECES overrides (1..kPieces) for experiments.
        int cap = int(TensorParallelExchange::kPieces);
        if (volta_prefill_) {
            if (const char* text = std::getenv("NINFER_MUSE_VOLTA_PIECES")) {
                char* end = nullptr;
                const long v = std::strtol(text, &end, 10);
                if (end != text && v >= 1) {
                    cap = int(std::min<long>(int(TensorParallelExchange::kPieces), v));
                }
            }
        }
        const int count = std::min<int>(cap, t / kRunRows);
        return count < 2 ? t : int(round_up(std::size_t((t + count - 1) / count), 64));
    }
    int hidden = 0, query_heads = 0, kv_heads = 0, head_dim = 0, vocab = 0, padded_vocab = 0,
        ring = 0, global_slots = 0, window = 0, width = 0, qkvg_rows = 0;
    // A prompt chunk's sliding-window attention needs the window before it and the chunk itself:
    // a ring of prefill_ring slots that every sequence's chunks share, one block at a time
    // (staging_k/v), while each sequence keeps only its last `ring` positions (the window, a
    // round's drafts and kRewindSlack).
    int prefill_ring = 0;
    // The most drafts a verification takes per sequence: the drafter's or a context lookup's.
    std::uint32_t verify_drafts = 0;
    // 1/(ranks sharing an attention share), for TP with more ranks than KV heads (replicated
    // heads): each rank's attention output partial is scaled by it before the exchange sum.
    float attn_tail_scale_ = 1.0f;
    // With --nvfp4-w4a8-int and a positive limit, calls no wider than the limit (decode and
    // verification rows) take the NVFP4 int8 route while wider calls (prompt chunks) keep the
    // run's A16 route: NINFER_MUSE_NVFP4_INT8_MAX_TOKENS.
    int nvfp4_int8_max_tokens_ = 0;
    // Volta NVFP4 prefill (NINFER_MUSE_VOLTA_PREFILL, default off): on an sm_70 card the wide
    // passes of eligible NVFP4 projections run the QPN-K64 tensor-core GEMM
    // (volta/nvfp4_prefill.h) over FP16 staging rows instead of the sm70 dequant-to-GMEM + cuBLAS
    // route. Each eligible weight packs its native planes into its own QPN-K64 pair on first
    // use, held in a byte-budgeted LRU (volta_plane_cache, keyed by the code plane) rather than
    // for the whole run: keeping every pack resident would duplicate the whole weight set
    // (~8.7 GiB per TP rank) beside the weights and KV and OOM the 16 GiB cards. Re-packing a
    // matrix is one memory-bound pass over its codes and scales, far cheaper than the
    // dequant+cuBLAS route it replaces. The staging buffers hold a call's BF16->FP16 rows, the
    // GEMM's FP16 product, its FP32 form and the fused SwiGLU's inv_sh ones, grown where a
    // wider call first needs them.
    bool volta_prefill_       = false;
    bool volta_tier_checked_  = false;
    bool volta_tier_ok_       = false;
    // NINFER_MUSE_VOLTA_PLAIN_MLP (default: follows NINFER_MUSE_VOLTA_PREFILL): the
    // mlp_middle volta branch runs the plain QPN-K64 GEMM into the stacked [gate; up] FP16
    // product plus the element-wise SwiGLU epilogue (volta/prefill_glue.h) instead of the
    // fused kernel -- measured faster at the model's shape (6.23 vs 5.44 ms at M=1024,
    // N=19968, K=8192) and +2.3-2.7% prefill end to end.
    bool volta_plain_mlp_     = false;
    // Ridge fill (NINFER_MUSE_RIDGE, default off): prompt chunks ending at or before
    // fill_until_ run layers 0..ridge_split_-1 exactly and predict the K/V of the rest
    // from the split layer's hidden state (volta/ridge_maps.h). fill_until_ is set per
    // prompt by score(); 0 disables the fill for the current prompt.
    bool ridge_enabled_       = false;
    int ridge_split_          = 0;
    int ridge_tail_           = 2304;
    int ridge_min_new_        = 8192;
    int fill_until_           = 0;
    volta::RidgeMaps ridge_maps_;
    cublasHandle_t ridge_blas_ = nullptr;
    // Ridge capture (NINFER_MUSE_RIDGE_CAPTURE=<prefix>, _SPLITS=40): Gram sums for
    // fitting maps, accumulated during score() prompts and dumped as
    // <prefix>.rank<rank> after each score(). Each rank accumulates only its own
    // KV heads' xty/ys; merge_rank_captures.py assembles the global file
    // fit_maps.py reads. xtx/xs are identical on every rank (replicated hidden
    // state); the dump keeps them from rank 0 only.
    bool ridge_capturing_ = false;
    std::string ridge_capture_prefix_;
    std::vector<int> ridge_cap_splits_;
    int ridge_cap_pairs_ = 0;
    std::int64_t ridge_cap_rows_ = 0;
    DeviceBuffer ridge_cap_x, ridge_cap_y, ridge_cap_y2, ridge_cap_ones, ridge_cap_xtx,
        ridge_cap_xs, ridge_cap_xty, ridge_cap_ys;
    // Startup warm_up only loads kernels; its prompt forward must not pack prepacks into
    // the pool ahead of the CUDA graph captures, whose allocations then find the device
    // out of memory on a large-context launch (measured: ctx 500k, conc 1, free 2.68 GiB
    // against the 3072 MiB default pool).
    bool volta_warmup_suppress_ = false;
    std::size_t volta_plane_cache_budget = 0;  // resolved on first volta_matrix call
    std::size_t volta_plane_cache_bytes  = 0;
    struct VoltaPlaneEntry {
        const void* key;
        volta::VoltaNvfp4Matrix mat;
        std::size_t pool;  // index into volta_plane_pool_
    };
    std::list<VoltaPlaneEntry> volta_plane_cache;  // front = least recently used
    // Keyed by the weight's code plane alone: a plane belongs to exactly one matrix in the
    // current formats (NVFP4 is never sliced, weight_view.cpp:414), so qdata identifies
    // (scales, n, k, divisor) too. A second view over one plane with another divisor would
    // collide; do not introduce one without widening this key.
    std::unordered_map<const void*, std::list<VoltaPlaneEntry>::iterator> volta_plane_index;
    // Plane buffers, allocated once and recycled by eviction: a cudaMalloc/cudaFree per
    // repack stalls the host for milliseconds under memory pressure, dwarfing the repack
    // kernel itself. Eviction returns the slot to volta_plane_free_ instead of freeing it.
    std::deque<DeviceBuffer> volta_plane_pool_;
    std::vector<std::size_t> volta_plane_free_;
    DeviceBuffer volta_x_f16, volta_out_f16, volta_out_f32, volta_inv_sh;
    // NINFER_MUSE_TIMING=1 diagnostic: event-timed section totals for one forward() chunk.
    bool timing_enabled_ = false;
    cudaEvent_t timing_start_ = nullptr;
    cudaEvent_t timing_end_   = nullptr;
    cudaEvent_t chunk_start_  = nullptr;
    cudaEvent_t chunk_end_    = nullptr;
    cudaEvent_t loop_start_   = nullptr;
    cudaEvent_t loop_end_     = nullptr;
    std::map<std::string, std::pair<double, long long>> timing_totals_;
    std::chrono::steady_clock::time_point timing_last_mark_{};
    double timing_host_between_us_ = 0.0;
    long long timing_host_between_n_ = 0;
    long long timing_host_big100_ = 0, timing_host_big1000_ = 0, timing_host_big5000_ = 0;
    double timing_host_max_us_ = 0.0;
    // Decode page-screening budget (NINFER_MUSE_DECODE_SCREEN_PAGES, 0 = dense).
    int screen_budget_ = 0;
    // FMM-2 page-statistics foundation (NINFER_MUSE_FMM_STATS, default off): builds sum2 and
    // k_box min/max alongside the screen statistics for every full block.
    bool fmm_stats_ = false;
    // FMM-2 prefill (NINFER_MUSE_FMM_PREFILL, default off): full-attention prefill pieces past
    // the activation position go through the volta-revival NopeFmmLayer HMMA kernels via the
    // fmm/adapter. Single-sequence, quantized, non-sealed runs only; anything else keeps
    // gguf::flash_attention. One NopeFmmLayer and a dense F16 shadow KV per full block.
    bool fmm_prefill_ = false;
    int fmm_kv_base_ = 0, fmm_q_base_ = 0;
    cublasHandle_t fmm_blas_ = nullptr;
    DeviceBuffer fmm_workspace;
    std::vector<ops::muse_glimmer::NopeFmmLayer> fmm_layers_;
    std::vector<DeviceBuffer> fmm_arenas_;
    std::vector<int> full_index_; // li -> full-layer index, or -1
    DeviceBuffer staging_k, staging_v;
    KvArea mask_full; // a prompt chunk's full-attention mask, [rows][full_slots]
    // The full blocks' KV storage. A quantized one's prompt chunk attends over F16 rows: one
    // sequence's full-attention keys and values, [kv heads][global_slots][D], decoded from a
    // block's planes up to the chunk's end (the chunk's own rows after they are stored), the
    // staging that a block after it decodes into again. Decode rows go through the workspace.
    KvFormat kv;
    KvArea full_stage_k, full_stage_v;
    DeviceBuffer d_identity; // 0, 1, ...: a decode call's row r takes staging slot r
    // A sealed run's full blocks (kv.sealed()): their calls, and 0, kv_heads, 2 kv_heads, ...: the
    // slots that lay a call's staged keys and values out row by row.
    models::SealedSequences sealed;
    DeviceBuffer d_row_slots;
    float eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.0f, multiplier = 1.0f, cap = 1.0f;
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes) behind the full blocks'
    // areas, which give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    std::vector<LayerPlan> layers;
    kernels::TokenRows embedding;
    std::optional<Weight>
        gguf_table; // the token table in a GGUF's blocks, read in place of `embedding`
    // The head, or this rank's rows [head_first, head_first + head_rows) of it where the ranks
    // divide it (Model::head_divided()), the first head_valid of them scored rows. Zero rows: rank
    // 0 runs the head alone.
    ops::SingleProjectionWeight head;
    ScaledHadamard table_scales;
    int head_first = 0, head_rows = 0, head_valid = 0;
    const float* final_norm = nullptr;
    DeviceBuffer inv_freq;
    std::vector<std::uint32_t> positions;
    // The position at which each sequence's rings last came from a prompt, a checkpoint or an
    // image: they hold the window before it and what the sequence wrote since (rewind()).
    std::vector<std::uint32_t> ring_floor;
    ImageFloors image_floors;
    // Device staging: tokens, positions, sequences for up to max(prefill_chunk, decode rows). A
    // branch pass's rows: d_slots, the position whose cache slot each takes; d_starts, its
    // branch's first row.
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots, d_starts;
    DeviceBuffer lora_vectors, lora_owners, lora_scales;
    std::vector<std::array<std::uint64_t, 2>> lora_keys;
    std::unique_ptr<PinnedHostBuffer> h_staging;
    // Recorded after the staging copies: the next stage() rewrites the pinned buffer only once
    // the previous copies have read it (a prompt chunk that keeps no logits is not synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;
    DeviceBuffer logits_bf16;
    // Last logit rows' final-normed hidden state (BF16 [rows, hidden]), captured on prompt forward
    // when logit_rows>0 so embeddings/decide can read it without re-running the head.
    DeviceBuffer hidden_bf16;
    std::uint32_t hidden_rows_captured = 0;
    std::unique_ptr<WorkspaceArena> workspace;
    std::size_t workspace_bytes = 0;
    // Whether the workspace holds BF16 rows for cuBLAS (nvfp4_cublas_exact), the one part of it that
    // prompt passes can do without.
    bool cublas_slabs = true;
    std::uint64_t kv_bytes      = 0;
    int decode_splits_full = 1, decode_splits_sliding = 1;
    std::array<bool, 2> paired_rows{}; // 8 and 16 rows
    // Cross-stream exchange (NINFER_MUSE_XCHANGE): two host slots holding the last
    // completed-residual row of a single-token decode pass, one per sequence-slot parity.
    // A pass publishes its own row and mixes the peer slot's row into its residual, so
    // concurrent sequences exchange state without sharing a pass or any text. Per Impl
    // (one per TP rank); every rank runs the same hook over its replicated residual.
    std::array<std::vector<float>, 2> xchange_slots_{};
    std::array<std::uint32_t, 2> xchange_writer_{std::uint32_t(-1), std::uint32_t(-1)};
    std::array<bool, 2> xchange_ready_{};
    std::mutex xchange_mutex_;
    std::atomic<std::uint64_t> xchange_hits_{0};
    std::map<std::uint32_t, GraphEntry> graphs;
    std::vector<std::uint32_t> verify_widths; // rows per sequence of the last verify()
    // The seconds of a round of several sequences by its rows in all, timed at startup.
    std::vector<std::pair<std::uint32_t, double>> shared_round_seconds;
    // The DFlash2 drafter's ring and features (ExecutorOptions::dflash2): every pass stores its
    // taps of the rows it computes; a sequence's kept rows go into its lane. spine_tap_after[li]:
    // the tap block li's output is (the next block's input); spine_final_tap: the final-normed
    // rows' tap; -1 where the drafter reads none.
    std::unique_ptr<dspine::Runtime> spine;
    std::vector<int> spine_tap_after;
    int spine_final_tap = -1;

    // Media (ExecutorOptions::image_cells, frame_cells): the tower shares the text arena.
    // One buffer holds a group's patches, then its rows. rows_owner identifies
    // the group that can still reuse these rows across prompt chunks.
    struct Media {
        std::vector<qwen3_5::VisionItem> items;
        std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
        std::size_t next = 0;
        std::optional<CudaEventTimer> timer;
        bool timed      = false;
        double prior_ms = 0;
    };
    struct RowsOwner {
        std::uint32_t sequence = ~0U;
        std::size_t item = 0, unit = 0;
    };
    std::unique_ptr<VisionTower> tower;
    DeviceBuffer media_io;
    std::size_t media_io_bytes = 0, vision_workspace_bytes = 0;
    std::uint32_t media_rows_capacity = 0;
    int video_pool = 1;
    std::size_t patch_features = 0;
    RowsOwner rows_owner;
    std::vector<Media> media;

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o, std::size_t r = 0,
         RankTeam* t = nullptr)
        : model(m), device(d), options(o), config(m.config()), rank(r), team(t) {
        if (options.sequences == 0 || options.prefill_chunk == 0 || options.max_context == 0) {
            throw std::invalid_argument("muse_glimmer executor: invalid options");
        }
        if (const char* text = std::getenv("NINFER_MUSE_NVFP4_INT8_MAX_TOKENS")) {
            char* end  = nullptr;
            const long v = std::strtol(text, &end, 10);
            if (end != text && v > 0) { nvfp4_int8_max_tokens_ = int(v); }
        }
        // Env booleans, same convention as fmm_stats_enabled(): unset, empty, "0", "off"
        // or "false" (any case) turn the flag off; anything else turns it on.
        const auto env_on = [](const char* name) {
            if (const char* text = std::getenv(name)) {
                if (text[0] == '\0') { return false; }
                const std::string v(text);
                return v != "0" && v != "off" && v != "false" && v != "OFF" && v != "FALSE" &&
                       v != "no" && v != "NO";
            }
            return false;
        };
        volta_prefill_  = env_on("NINFER_MUSE_VOLTA_PREFILL");
        // The plain GEMM + epilogue route measures +2.3-2.7% over the fused kernel at both
        // prompt lengths (4561 and 32161 tokens), so it is the volta route's default;
        // NINFER_MUSE_VOLTA_PLAIN_MLP overrides it explicitly.
        volta_plain_mlp_ = volta_prefill_;
        if (const char* text = std::getenv("NINFER_MUSE_VOLTA_PLAIN_MLP")) {
            volta_plain_mlp_ =
                text[0] != '\0' && std::string(text) != "0" && std::string(text) != "off" &&
                std::string(text) != "false" && std::string(text) != "OFF" &&
                std::string(text) != "FALSE" && std::string(text) != "no" && std::string(text) != "NO";
        }
        timing_enabled_ = env_on("NINFER_MUSE_TIMING");
        screen_budget_ = kernels::decode_screen_budget();
        fmm_stats_     = kernels::fmm_stats_enabled();
        fmm_prefill_   = fmm_adapter::fmm_prefill_enabled();
        {
            const TensorShare& share = model.share(rank);
            fmm_kv_base_ = int(share.kv_head_begin);
            fmm_q_base_  = int(share.query_head_begin);
        }
        if (team == nullptr ? device.size() != 1 || model.ranks() != 1
                            : model.ranks() != device.size() || rank >= device.size()) {
            throw std::invalid_argument("Muse Glimmer runs on one device, or with "
                                        "--tensor-parallel on every device it was loaded over");
        }
        if (options.max_context > config.max_position_embeddings) {
            throw std::invalid_argument("muse_glimmer executor: a context past the model's " +
                                        std::to_string(config.max_position_embeddings) +
                                        " positions");
        }
        static_assert(kMaxLookupDrafts + 1 <= kMaxLogitRows);
        if (options.draft_tokens > kMaxDrafts || options.lookup_tokens > kMaxLookupDrafts) {
            throw std::invalid_argument("muse_glimmer executor: at most " +
                                        std::to_string(kMaxDrafts) + " DFlash2 drafts or " +
                                        std::to_string(kMaxLookupDrafts) + " lookup drafts a round");
        }
        if (options.dflash2 && (!model.dflash2_config() || options.draft_tokens == 0 ||
                                options.draft_tokens + 1 > model.dflash2_config()->block_size)) {
            throw std::invalid_argument("muse_glimmer executor: DFlash2 drafting needs the "
                                        "artifact's drafter and 1 to its block less one drafts a "
                                        "round");
        }
        if (!options.dflash2 && options.draft_tokens != 0) {
            throw std::invalid_argument("muse_glimmer executor: drafts need the DFlash2 drafter");
        }
        if (options.draft_tree > 31) { throw std::invalid_argument("tree exceeds 31 nodes"); }
        verify_drafts = std::max({options.draft_tokens, options.lookup_tokens, options.draft_tree});
        stream    = team != nullptr ? device.rank(rank).stream : device.stream;
        device_id = device.rank(rank).device;
        // This rank's KV heads with their query heads, and its run of the MLP rows: every one of
        // them on one device.
        const TensorShare& share = model.share(rank);
        kv            = kv_format(options.kv_cache);
        // Longer sealed calls publish completed pages before speculative commit.
        if (kv.sealed() && options.lookup_tokens > 63) {
            throw std::invalid_argument("Muse Glimmer with sealed KV accepts at most 63 lookup drafts");
        }
        hidden        = int(config.hidden_size);
        kv_heads      = int(share.kv_head_end - share.kv_head_begin);
        query_heads   = int(share.query_head_end - share.query_head_begin);
        head_dim      = int(config.head_dim);
        vocab         = int(config.vocab_size);
        padded_vocab  = int(config.padded_vocab_size);
        window        = int(config.sliding_window);
        width         = int(share.mlp_end - share.mlp_begin);
        qkvg_rows     = 2 * (query_heads + kv_heads) * head_dim;
        {
            // Ridge fill: NINFER_MUSE_RIDGE=1 loads <artifact>.ridge beside the model,
            // any other non-empty value is a map path. Maps predict K/V for layers
            // >= split from the split layer's hidden state, so a long prompt's early
            // chunks skip those layers (see ridge_fill_layers).
            const char* ridge_env = std::getenv("NINFER_MUSE_RIDGE");
            std::string ridge_file = ridge_env != nullptr ? ridge_env : "";
            if (ridge_file == "1") {
                ridge_file = std::filesystem::path(m.artifact_path())
                                 .replace_extension(".ridge")
                                 .string();
            }
            const auto num_env = [](const char* name, long fallback) {
                if (const char* text = std::getenv(name)) {
                    char* end = nullptr;
                    const long v = std::strtol(text, &end, 10);
                    if (end != text) { return v; }
                }
                return fallback;
            };
            if (!ridge_file.empty() && ridge_file != "0" && kv_heads > 0 && !fmm_prefill_) {
                const int split = int(num_env("NINFER_MUSE_RIDGE_SPLIT", 0));
                ridge_tail_     = std::max(window + 128, int(num_env("NINFER_MUSE_RIDGE_TAIL", 2304)));
                ridge_min_new_  = int(num_env("NINFER_MUSE_RIDGE_MIN_NEW", 8192));
                std::string error;
                if (volta::load_ridge_maps(ridge_file, split, hidden,
                                           2 * int(config.num_key_value_heads) * head_dim,
                                           int(config.num_hidden_layers), head_dim,
                                           int(share.kv_head_begin), kv_heads, ridge_maps_, error)) {
                    ridge_split_   = ridge_maps_.split;
                    ridge_enabled_ = true;
                    fprintf(stderr, "[muse] ridge fill: prompts with >= %d uncached tokens run "
                                    "layers 0-%d only, except their last %d tokens (%s)\n",
                            ridge_min_new_, ridge_split_ - 1, ridge_tail_, ridge_file.c_str());
                } else {
                    fprintf(stderr, "[muse] ridge fill off: %s\n", error.c_str());
                }
            }
        }
        {
            // Ridge capture for fitting maps (offline calibration only).
            if (const char* cap = std::getenv("NINFER_MUSE_RIDGE_CAPTURE")) {
                if (cap[0] != '\0' && kv_heads > 0) {
                    ridge_capture_prefix_ = cap;
                    std::string splits_text = "40";
                    if (const char* s = std::getenv("NINFER_MUSE_RIDGE_SPLITS")) {
                        if (s[0] != '\0') { splits_text = s; }
                    }
                    std::stringstream ss(splits_text);
                    for (std::string tok; std::getline(ss, tok, ','); ) {
                        char* end = nullptr;
                        const long v = std::strtol(tok.c_str(), &end, 10);
                        if (end != tok.c_str() && v > 0 && v < int(config.num_hidden_layers)) {
                            ridge_cap_splits_.push_back(int(v));
                        }
                    }
                    if (!ridge_cap_splits_.empty()) {
                        for (const int s : ridge_cap_splits_) {
                            ridge_cap_pairs_ += int(config.num_hidden_layers) - s;
                        }
                        const std::size_t chunk = std::size_t(options.prefill_chunk);
                        const std::size_t ns = ridge_cap_splits_.size();
                        const std::size_t rank_kout = std::size_t(2 * kv_heads * head_dim);
                        ridge_cap_x = DeviceBuffer(ns * chunk * hidden * sizeof(float));
                        ridge_cap_y = DeviceBuffer(chunk * rank_kout * sizeof(float));
                        ridge_cap_y2 = DeviceBuffer(chunk * rank_kout * sizeof(float));
                        ridge_cap_ones = DeviceBuffer(chunk * sizeof(float));
                        ridge_cap_xtx = DeviceBuffer(ns * hidden * hidden * sizeof(float));
                        ridge_cap_xs = DeviceBuffer(ns * hidden * sizeof(float));
                        ridge_cap_xty =
                            DeviceBuffer(std::size_t(ridge_cap_pairs_) * hidden * rank_kout * sizeof(float));
                        ridge_cap_ys = DeviceBuffer(std::size_t(config.num_hidden_layers) * 2 * rank_kout * sizeof(float));
                        std::vector<float> ones(chunk, 1.0F);
                        CUDA_CHECK(cudaMemcpy(ridge_cap_ones.p, ones.data(),
                                              ones.size() * sizeof(float), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemset(ridge_cap_xtx.p, 0, ridge_cap_xtx.bytes));
                        CUDA_CHECK(cudaMemset(ridge_cap_xs.p, 0, ridge_cap_xs.bytes));
                        CUDA_CHECK(cudaMemset(ridge_cap_xty.p, 0, ridge_cap_xty.bytes));
                        CUDA_CHECK(cudaMemset(ridge_cap_ys.p, 0, ridge_cap_ys.bytes));
                        ridge_capturing_ = true;
                        fprintf(stderr, "[muse] ridge capture: prefix %s, splits %s, rank %zu\n",
                                cap, splits_text.c_str(), std::size_t(rank));
                    }
                }
            }
        }
        // A team divides the pool's budget as it divides the KV heads, so its pages hold the
        // positions one device's would.
        page_budget = options.kv_page_budget_bytes / config.num_key_value_heads * std::uint64_t(kv_heads);
        if (team != nullptr) {
            attending = 0;
            for (std::size_t i = 0; i < model.ranks(); ++i) {
                attending += model.share(i).attends() ? 1 : 0;
            }
        }
        eps           = config.rms_norm_eps;
        post_eps      = config.post_norm_eps;
        q_scale       = config.qk_scale_factor;
        multiplier    = config.output_multiplier;
        cap           = config.final_logit_softcapping;
        options.prefill_chunk = std::min<std::uint32_t>(options.prefill_chunk, 4096);
        // A verification writes a round's drafts past the window before keeping only some: the
        // ring holds them without overwriting a key the window still needs, and kRewindSlack
        // positions more, which rewind() can take back (a banned word, a turn's tail).
        ring         = int(round_up(config.sliding_window + verify_drafts + kRewindSlack, 16));
        prefill_ring = int(round_up(config.sliding_window + options.prefill_chunk, 256));
        global_slots = int(round_up(options.max_context + 1, 256));
        positions.assign(options.sequences, 0);
        lora_keys.resize(options.sequences);
        if (const auto& edit = options.lora) {
            lora_vectors = DeviceBuffer(edit->vectors.size() * sizeof(float));
            lora_owners  = DeviceBuffer(edit->owners.size() * sizeof(std::uint32_t));
            lora_scales  = DeviceBuffer(options.sequences * edit->factors.size() * sizeof(float));
            lora_vectors.copy_from_host(edit->vectors.data(), lora_vectors.bytes);
            lora_owners.copy_from_host(edit->owners.data(), lora_owners.bytes);
            lora_scales.fill();
        }
        ring_floor.assign(options.sequences, 0);
        image_floors.assign(options.sequences);
        const RankWeights& rw = model.rank_weights(rank);
        {
            // Rows gathered, never multiplied: the stored matrix itself, without an input use.
            const Weight table = native_weight(model.weight(rw.token_embedding).view);
            const bool fractional = table.qtype == QType::FRACTIONAL_Q4_G256;
            const bool bf16       = table.qtype == QType::BF16;
            const bool nvfp4 = table.qtype == QType::NVFP4 && table.scales != nullptr &&
                               table.weight_scale_divisor > 0;
            const bool blocks = table.layout == QuantLayout::GgufBlocks;
            if (table.n != padded_vocab || table.k != hidden ||
                !(fractional || bf16 || nvfp4 || blocks)) {
                throw std::invalid_argument("muse_glimmer: expected NVFP4, fractional Q4, BF16 or "
                                            "GGUF table [" +
                                            std::to_string(padded_vocab) + ", " +
                                            std::to_string(hidden) + "]");
            }
            embedding.codes           = static_cast<const std::uint8_t*>(table.qdata);
            embedding.scales          = static_cast<const std::uint8_t*>(table.scales);
            embedding.rows            = table.n;
            embedding.k               = table.k;
            embedding.fractional = fractional;
            embedding.bf16            = bf16;
            if (nvfp4) { embedding.inverse_divisor = 1.0f / table.weight_scale_divisor; }
            if (blocks) {
                gguf_table   = table;
                table_scales = model.scaled_basis(rw.token_embedding, rank);
            }
        }
        final_norm = fp32(model, rw.final_norm, hidden);
        head_first = int(share.head_begin);
        head_rows  = int(share.head_end - share.head_begin);
        head_valid = std::clamp(vocab - head_first, 0, head_rows);
        if (head_rows > 0) {
            head = projection(model, {rw.output_head}, true);
            if (options.int4_int8) { route_int4_int8(head); }
            if (head.weight.n != head_rows || head.weight.k != hidden) {
                throw std::invalid_argument("muse_glimmer: the head must be [" +
                                            std::to_string(head_rows) + ", " +
                                            std::to_string(hidden) + "]");
            }
        }
        {
            // The rotation of the sliding-window blocks, as the reference computes it in FP32.
            std::vector<float> freq(head_dim / 2);
            for (std::size_t i = 0; i < freq.size(); ++i) {
                freq[i] = float(1.0 / std::pow(double(config.rope_theta),
                                               double(2 * i) / double(head_dim)));
            }
            inv_freq = DeviceBuffer(freq.size() * 4);
            inv_freq.copy_from_host(freq.data(), freq.size() * 4);
        }
        const int sequences       = int(options.sequences);
        const std::size_t row_f16 = std::size_t(head_dim) * sizeof(__half);
        if (kv.sealed() && kv_heads > 0) {
            sealed = models::SealedSequences(kv.storage, geometry(), sequences, global_slots);
        }
        {
            // The caches are sized up front for every sequence's whole context: refuse with the
            // numbers rather than fail inside an allocation. Counted here: what grows with the
            // context or the sequences; the reserve covers the rest of the workspace, the CUDA
            // graphs (some captured while serving) and a margin.
            std::size_t needed = 0;
            const std::size_t f16_row = 2 * row_f16, full_row = full_row_bytes();
            // A rank past the KV heads holds no cache.
            const bool pooled         = page_budget != 0 && kv_heads > 0;
            const std::size_t granule = pooled ? vmm::granularity(device_id) : 0;
            if (pooled && granule != 0) {
                needed += page_budget / granule * granule;
            }
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                const std::size_t heads  = std::size_t(kv_heads) * std::size_t(sequences);
                const std::size_t copies = options.checkpoints ? 2 : 1;
                needed += config.full_attention[i]
                              ? (pooled ? 0 : std::size_t(global_slots) * full_row * heads)
                              : copies * std::size_t(ring) * f16_row * heads;
                if (config.full_attention[i] && kv.sealed() && kv_heads > 0) {
                    needed += copies * models::SealedSequences::edge_bytes(geometry()) *
                              std::size_t(sequences);
                }
                if (config.full_attention[i] && !kv.sealed() && kv_heads > 0 && screen_budget_ >= 2) {
                    const std::size_t pages =
                        (std::size_t(global_slots) + kernels::kScreenPageTokens - 1) /
                        kernels::kScreenPageTokens;
                    needed += heads * pages * (std::size_t(head_dim) + 1) * 4;
                }
            }
            needed += std::size_t(prefill_ring) * 2 * kv_heads * row_f16;
            if (!kv.sealed() && kv_heads > 0) {
                needed += std::size_t(options.prefill_chunk) * global_slots * 2;
            }
            if (kv.quantized()) { needed += std::size_t(global_slots) * kv_heads * f16_row; }
            needed += drafter_bytes();
            plan_vision();
            needed += media_io_bytes;
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const std::size_t reserve = std::max(start_reserve(), vision_peak() + launch_reserve());
            if (needed + reserve > free_bytes) {
                throw InsufficientMemory(
                    "Muse Glimmer: the KV cache, checkpoints, prompt buffers and drafter state of " +
                    std::to_string(sequences) + " sequence(s) of " +
                    std::to_string(options.max_context) + " tokens need " +
                    std::to_string(needed >> 20) + " MiB beside " + std::to_string(reserve >> 20) +
                    " MiB for the workspace and CUDA graphs, and " +
                    std::to_string(free_bytes >> 20) +
                    " MiB are free after the weights; lower --max-concurrency, --max-context or "
                    "--kv-page-budget");
            }
            if (pooled) {
                pages = std::make_unique<KvPagePool>(page_budget, device_id,
                                                     options.sequences, 256);
            }
        }
        const auto* ablation        = model.ablation() ? &*model.ablation() : nullptr;
        const auto* ablation_config = model.ablation_config() ? &*model.ablation_config() : nullptr;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const LayerWeights& lw = rw.layers[i];
            LayerPlan p;
            p.full = config.full_attention[i];
            if (kv_heads > 0) {
                p.qkvg   = joint_projection(model, {lw.query, lw.key, lw.value, lw.gate});
                p.output = projection(model, {lw.output});
            }
            p.gate_up = joint_projection(model, {lw.mlp_gate, lw.mlp_up}, !options.nvfp4_a4);
            p.down    = projection(model, {lw.mlp_down}, !options.nvfp4_a4);
            if (options.draft_gemv_order &&
                (!options.dflash2 || options.sequences != 1 || model.ranks() != 1 ||
                 options.nvfp4_int8 || kv.quantized() || kv.sealed() ||
                 head.weight.qtype != QType::NVFP4 || !p.qkvg.nvfp4() ||
                 p.output.weight.qtype != QType::NVFP4 || !p.gate_up.nvfp4() ||
                 p.down.weight.qtype != QType::NVFP4)) {
                throw std::invalid_argument(
                    "--draft-gemv-order requires Muse DFlash2 with NVFP4 target weights, "
                    "one GPU, one slot, unsealed F16 KV and W4A16 decode");
            }
            if (options.nvfp4_int8) {
                if (kv_heads > 0) {
                    for (auto& part : p.qkvg.parts) { route_nvfp4_int8(part); }
                    route_nvfp4_int8(p.output);
                }
                for (auto& part : p.gate_up.parts) { route_nvfp4_int8(part); }
                route_nvfp4_int8(p.down);
            }
            if (options.int4_int8) {
                if (kv_heads > 0) {
                    for (auto& part : p.qkvg.parts) { route_int4_int8(part); }
                    route_int4_int8(p.output);
                }
                for (auto& part : p.gate_up.parts) { route_int4_int8(part); }
                route_int4_int8(p.down);
            }
            if ((kv_heads > 0 && (p.qkvg.rows != qkvg_rows || p.output.weight.n != hidden)) ||
                p.gate_up.rows != 2 * width || p.down.weight.n != hidden) {
                throw std::invalid_argument("muse_glimmer: block " + std::to_string(i) +
                                            "'s projections do not have the config's shapes");
            }
            p.input_norm          = fp32(model, lw.input_norm, hidden);
            p.post_attention_norm = fp32(model, lw.post_attention_norm, hidden);
            p.ffn_norm            = fp32(model, lw.ffn_norm, hidden);
            p.post_ffn_norm       = fp32(model, lw.post_ffn_norm, hidden);
            if (const auto& edit = options.lora) {
                const auto directions = [&](Lora::Site site) {
                    kernels::TailDirections args;
                    args.vectors  = static_cast<const float*>(lora_vectors.p) +
                                    std::size_t(site.first) * hidden;
                    args.owners   = static_cast<const std::uint32_t*>(lora_owners.p) + site.first;
                    args.scales   = static_cast<const float*>(lora_scales.p);
                    args.count    = int(site.count);
                    args.adapters = int(edit->factors.size());
                    return args;
                };
                p.attention_lora = directions(edit->layers[i][0]);
                p.mlp_lora       = directions(edit->layers[i][1]);
            }
            if (ablation != nullptr) {
                p.attention_strength = ablation_config->attention_strength[i];
                p.mlp_strength       = ablation_config->mlp_strength[i];
                if (p.attention_strength != 0.0f) {
                    p.attention_direction = fp32(model, rw.attention_ablation->at(i), hidden);
                }
                if (p.mlp_strength != 0.0f) {
                    p.mlp_direction = fp32(model, rw.mlp_ablation->at(i), hidden);
                }
            }
            p.slots       = p.full ? global_slots : ring;
            p.ring        = p.full ? 0 : ring;
            p.head_stride = std::int64_t(p.slots) * head_dim;
            p.seq_stride  = p.head_stride * kv_heads;
            if (kv_heads == 0) {
                // A rank past the KV heads: no cache, no checkpoint.
            } else if (p.full && kv.quantized()) {
                // A row per (sequence, KV head) in each of the four areas, as the F16 caches.
                const auto plane = [&](KvArea& codes, KvArea& scales, KvCoding coding,
                                       bool rotated) {
                    const std::size_t code = kv_code_bytes(coding), scale = kv_scale_bytes(coding);
                    codes  = KvArea(std::size_t(sequences), kv_heads, std::size_t(p.slots) * code,
                                    code, pages.get());
                    scales = KvArea(std::size_t(sequences), kv_heads,
                                    std::size_t(p.slots) * scale, scale, pages.get());
                    kv_bytes += codes.fixed_bytes() + scales.fixed_bytes();
                    KvPlaneView view;
                    view.codes      = static_cast<std::uint8_t*>(codes.p);
                    view.scales     = static_cast<std::uint8_t*>(scales.p);
                    view.code_row   = std::int64_t(code);
                    view.scale_row  = std::int64_t(scale);
                    view.code_head  = std::int64_t(codes.row_bytes);
                    view.scale_head = std::int64_t(scales.row_bytes);
                    view.code_seq   = view.code_head * kv_heads;
                    view.scale_seq  = view.scale_head * kv_heads;
                    view.coding     = coding;
                    view.rotated    = rotated;
                    return view;
                };
                p.k_plane = plane(p.k_codes, p.k_scales, kv.key, kv.rotated_keys);
                p.v_plane = plane(p.v_codes, p.v_scales, kv.value, false);
            } else if (p.full && kv.sealed()) {
                for (const bool values : {false, true}) {
                    KvArea& area = values ? p.v_codes : p.k_codes;
                    area         = KvArea(std::size_t(sequences), 1, sealed.sequence_bytes(values),
                                          sealed.position_bytes(values), pages.get());
                    kv_bytes += area.fixed_bytes();
                }
                p.edges = DeviceBuffer(sealed.edge_bytes() * std::size_t(sequences));
                p.edges.fill(0);
                kv_bytes += p.edges.bytes;
            } else {
                for (KvArea* area : {&p.k, &p.v}) {
                    *area = KvArea(std::size_t(sequences), kv_heads,
                                   std::size_t(p.head_stride) * sizeof(__half), row_f16,
                                   p.full ? pages.get() : nullptr);
                    kv_bytes += area->fixed_bytes();
                }
            }
            if (p.full && kv_heads > 0 && screen_budget_ >= 2 && !kv.sealed()) {
                const int pages = (p.slots + kernels::kScreenPageTokens - 1) /
                                  kernels::kScreenPageTokens;
                p.screen_sum = DeviceBuffer(std::size_t(sequences) * kv_heads * pages * head_dim * 4);
                p.screen_max = DeviceBuffer(std::size_t(sequences) * kv_heads * pages * 4);
                p.screen_sum.fill(0);
                p.screen_max.fill(0);
                kv_bytes += p.screen_sum.bytes + p.screen_max.bytes;
            }
            if (p.full && kv_heads > 0 && fmm_stats_ && !kv.sealed()) {
                const int pages = (p.slots + kernels::kScreenPageTokens - 1) /
                                  kernels::kScreenPageTokens;
                const std::size_t bytes =
                    std::size_t(sequences) * kv_heads * pages * head_dim * 4;
                p.fmm_sum     = DeviceBuffer(bytes);
                p.fmm_sum2    = DeviceBuffer(bytes);
                p.fmm_box_min = DeviceBuffer(bytes);
                p.fmm_box_max = DeviceBuffer(bytes);
                p.fmm_vmean   = DeviceBuffer(bytes);
                p.fmm_sum.fill(0);
                p.fmm_sum2.fill(0);
                p.fmm_vmean.fill(0);
                p.fmm_box_min.fill(0x7F); // every float +inf: the first row sets the min
                p.fmm_box_max.fill(0xFF); // every float -inf: the first row sets the max
                kv_bytes += 5 * bytes;
            }
            if (options.checkpoints && kv_heads > 0) {
                // Sized up front with the cache, so a configuration that cannot hold them is
                // refused at startup instead of failing a request's first checkpoint.
                for (const auto& rings : ring_buffers(p, 0)) {
                    p.checkpoint.emplace_back(rings.second * std::size_t(sequences));
                    kv_bytes += p.checkpoint.back().bytes;
                }
            }
            layers.push_back(std::move(p));
        }
        if (pages) {
            // Each sequence's rows of every full block's areas, now that they hold their places.
            for (LayerPlan& p : layers) {
                for (const KvArea* a : full_areas(p)) {
                    auto& area = const_cast<KvArea&>(*a);
                    for (std::uint32_t o = 0; o < options.sequences; ++o) {
                        pages->add(o, area.region, std::size_t(o) * area.rows * area.row_bytes,
                                   std::uint32_t(area.rows), area.row_bytes, area.position_bytes,
                                   std::uint32_t(area.row_bytes / area.position_bytes));
                    }
                }
            }
            pages->require_sequence("Muse Glimmer");
            kv_bytes += std::uint64_t(pages->pages()) * pages->page_bytes();
        }
        if (kv_heads > 0) {
            const std::size_t staging = std::size_t(prefill_ring) * kv_heads * row_f16;
            staging_k = DeviceBuffer(staging);
            staging_v = DeviceBuffer(staging);
            staging_k.fill(0);
            staging_v.fill(0);
            kv_bytes += 2 * staging;
            if (!kv.sealed()) {
                mask_full = KvArea(1, 1, std::size_t(options.prefill_chunk) * global_slots * 2,
                                   std::size_t(options.prefill_chunk) * 2);
            }
            if (kv.quantized()) {
                for (KvArea* area : {&full_stage_k, &full_stage_v}) {
                    *area = KvArea(1, kv_heads, std::size_t(global_slots) * row_f16, row_f16);
                }
            }
        }
        {
            std::vector<std::int32_t> identity(decode_rows());
            std::iota(identity.begin(), identity.end(), 0);
            d_identity = DeviceBuffer(identity.size() * 4);
            d_identity.copy_from_host(identity.data(), identity.size() * 4);
            if (kv.sealed()) {
                std::vector<std::int32_t> slots(
                    staging_rows());
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    slots[i] = std::int32_t(i) * kv_heads;
                }
                d_row_slots = DeviceBuffer(slots.size() * 4);
                d_row_slots.copy_from_host(slots.data(), slots.size() * 4);
            }
        }
        // FMM-2 prefill state: one NopeFmmLayer + dense F16 shadow per full block. The shadow
        // costs 2 * max_context * kv_heads * D halves per block; cap the total at 2 GiB/rank,
        // past which the flag stays off and dense flash_attention serves.
        full_index_.assign(layers.size(), -1);
        {
            int fi = 0;
            for (std::size_t li = 0; li < layers.size(); ++li) {
                if (layers[li].full) { full_index_[li] = fi++; }
            }
        }
        if (fmm_prefill_ && (!kv.quantized() || kv.sealed() || options.sequences != 1 ||
                             kv_heads <= 0 || query_heads <= 0)) {
            fmm_prefill_ = false;
        }
        if (fmm_prefill_) {
            const std::size_t shadow = std::size_t(options.max_context) * std::size_t(kv_heads) *
                                       std::size_t(head_dim) * sizeof(__half);
            std::size_t full_count = 0;
            for (const auto& l : layers) {
                if (l.full) { ++full_count; }
            }
            if (2 * shadow * full_count > (2ULL << 30)) { fmm_prefill_ = false; }
        }
        if (fmm_prefill_) {
            const std::size_t shadow = std::size_t(options.max_context) * std::size_t(kv_heads) *
                                       std::size_t(head_dim) * sizeof(__half);
            for (LayerPlan& p : layers) {
                if (!p.full) { continue; }
                p.fmm_shadow_k = DeviceBuffer(shadow);
                p.fmm_shadow_v = DeviceBuffer(shadow);
                kv_bytes += 2 * shadow;
            }
            const std::size_t one_fmm = ops::muse_glimmer::nope_fmm_layer_bytes(int(options.max_context));
            for (const auto& p : layers) {
                if (!p.full) { continue; }
                DeviceBuffer arena(one_fmm);
                ops::muse_glimmer::nope_fmm_bind_layer(fmm_layers_.emplace_back(),
                                                       arena.p, int(options.max_context));
                ops::muse_glimmer::nope_fmm_reset_layer(fmm_layers_.back(), stream);
                fmm_arenas_.push_back(std::move(arena));
            }
            kv_bytes += fmm_arenas_.size() * one_fmm;
            fmm_workspace = DeviceBuffer(fmm_adapter::fmm_workspace_bytes(int(options.prefill_chunk)));
            kv_bytes += fmm_workspace.bytes;
            if (cublasCreate(&fmm_blas_) != CUBLAS_STATUS_SUCCESS) { throw std::runtime_error("muse_glimmer: cublasCreate for FMM-2 prefill failed"); }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        const int sms =
            team != nullptr ? device.rank(rank).multiprocessor_count() : device.multiprocessor_count();
        // Upper bounds: a step uses as many as its keys fill (a tile of 16 each), so the sliding
        // window's 2049 keys take 16 splits of eight tiles and a long full-attention context fills
        // a wave of the kernel.
        decode_splits_full    = std::clamp(2 * sms / std::max(1, kv_heads), 1, 128);
        decode_splits_sliding = 16;
        // Both KV heads on one device: pairs, unless the card's profile keeps single rows.
        if (team == nullptr && kv.key == KvCoding::Int8G64 && kv.value == KvCoding::Int8G64) {
            for (const int rows : {8, 16}) {
                paired_rows[rows / 16] =
                    ops::device_route_schedule("muse_paired_rows/int8", rows) != "single";
            }
        }
        const std::size_t rows = staging_rows();
        d_tokens    = DeviceBuffer(rows * 4);
        d_positions = DeviceBuffer(rows * 4);
        d_sequences = DeviceBuffer(rows * 4);
        if (options.lora) { d_sequences.fill(); }
        d_slots     = DeviceBuffer(rows * 4);
        d_starts    = DeviceBuffer(rows * 4);
        h_staging   = std::make_unique<PinnedHostBuffer>(kStagingRegions * rows * 4);
        staged      = team != nullptr ? std::make_unique<CudaCompletionEvent>(device.rank(rank))
                                      : std::make_unique<CudaCompletionEvent>(device);
        if (root()) { logits_bf16 = DeviceBuffer(std::size_t(vocab) * kMaxLogitRows * 2); }
        // Hidden-state capture for embeddings / logit-scoring (all ranks keep a copy; x is replicated).
        hidden_bf16 = DeviceBuffer(std::size_t(kMaxLogitRows) * hidden * 2);
        int8_prompts    = std::any_of(layers.begin(), layers.end(), [&](const LayerPlan& p) {
            const int t = int(options.prefill_chunk);
            return int8_bytes(p.gate_up, t) != 0 || int8_bytes(p.down, t) != 0 ||
                   (kv_heads > 0 &&
                    (int8_bytes(p.output, t) != 0 ||
                     (options.fast_prefill_attention && int8_bytes(p.qkvg, t) != 0)));
        });
        workspace_bytes = std::max(plan_workspace(), vision_peak());
        {
            // What the workspace leaves room for: the drafter's state and the media rows, allocated
            // after it, and the CUDA graphs and kernels.
            const std::size_t beside =
                drafter_bytes() + (receives_media ? media_io_bytes : 0) + launch_reserve();
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (cublas_slabs && workspace_bytes + beside > free_bytes) {
                cublas_slabs    = false;
                workspace_bytes = std::max(plan_workspace(), vision_peak());
            }
            if (workspace_bytes + beside > free_bytes) {
                throw InsufficientMemory(
                    "Muse Glimmer: the workspace of " + std::to_string(workspace_bytes >> 20) +
                    " MiB and " + std::to_string(beside >> 20) +
                    " MiB for the drafter's state, media rows, CUDA graphs and kernel loading need "
                    "more than the " +
                    std::to_string(free_bytes >> 20) +
                    " MiB free after the caches; lower --max-concurrency, --max-context or "
                    "--prefill-chunk");
            }
        }
        workspace = std::make_unique<WorkspaceArena>(workspace_bytes);
        if (drafter() != nullptr) { make_spine(); }
        if (receives_media) { media_io = DeviceBuffer(media_io_bytes); }
        if (tower) {
            for (Media& m : media) { m.timer.emplace(device, stream); }
        }
    }

    ~Impl() {
        if (fmm_blas_ != nullptr) { cublasDestroy(fmm_blas_); }
        ninfer::wait_for_stream(stream);
    }

    // Decode page-screening is on for a full block when its statistics are allocated.
    [[nodiscard]] static bool screen_stats(const LayerPlan& p) noexcept {
        return p.screen_sum.p != nullptr && p.screen_max.p != nullptr;
    }
    // The FMM-2 page-statistics foundation is on for a full block when its buffers are allocated.
    [[nodiscard]] static bool fmm_stats(const LayerPlan& p) noexcept {
        return p.fmm_sum.p != nullptr && p.fmm_sum2.p != nullptr && p.fmm_box_min.p != nullptr &&
               p.fmm_box_max.p != nullptr && p.fmm_vmean.p != nullptr;
    }
    // Points a stats call at the FMM-2 buffers when the block holds them.
    static void fill_fmm(kernels::PageStatsF16Args& stats, const LayerPlan& p) {
        if (fmm_stats(p)) {
            stats.fmm_sum = static_cast<float*>(p.fmm_sum.p);
            stats.sum2    = static_cast<float*>(p.fmm_sum2.p);
            stats.box_min = static_cast<float*>(p.fmm_box_min.p);
            stats.box_max = static_cast<float*>(p.fmm_box_max.p);
        }
    }
    static void fill_fmm(kernels::PageStatsPlaneArgs& stats, const LayerPlan& p) {
        if (fmm_stats(p)) {
            stats.fmm_sum = static_cast<float*>(p.fmm_sum.p);
            stats.sum2    = static_cast<float*>(p.fmm_sum2.p);
            stats.box_min = static_cast<float*>(p.fmm_box_min.p);
            stats.box_max = static_cast<float*>(p.fmm_box_max.p);
        }
    }
    [[nodiscard]] static int screen_pages(const LayerPlan& p) {
        return (p.slots + kernels::kScreenPageTokens - 1) / kernels::kScreenPageTokens;
    }
    // Zeroes one sequence's page statistics in every full block (a reset reuses its slots).
    void reset_page_stats(std::uint32_t sequence) {
        for (const LayerPlan& p : layers) {
            const std::size_t pages = std::size_t(screen_pages(p));
            if (screen_stats(p)) {
                CUDA_CHECK(cudaMemsetAsync(
                    static_cast<float*>(p.screen_sum.p) +
                        std::size_t(sequence) * kv_heads * pages * head_dim,
                    0, std::size_t(kv_heads) * pages * head_dim * 4, stream));
                CUDA_CHECK(cudaMemsetAsync(
                    static_cast<float*>(p.screen_max.p) + std::size_t(sequence) * kv_heads * pages, 0,
                    std::size_t(kv_heads) * pages * 4, stream));
            }
            if (fmm_stats(p)) {
                const std::size_t base =
                    std::size_t(sequence) * kv_heads * pages * head_dim;
                CUDA_CHECK(cudaMemsetAsync(static_cast<float*>(p.fmm_sum.p) + base, 0,
                                           std::size_t(kv_heads) * pages * head_dim * 4, stream));
                CUDA_CHECK(cudaMemsetAsync(static_cast<float*>(p.fmm_sum2.p) + base, 0,
                                           std::size_t(kv_heads) * pages * head_dim * 4, stream));
                CUDA_CHECK(cudaMemsetAsync(static_cast<float*>(p.fmm_vmean.p) + base, 0,
                                           std::size_t(kv_heads) * pages * head_dim * 4, stream));
                CUDA_CHECK(cudaMemsetAsync(static_cast<float*>(p.fmm_box_min.p) + base, 0x7F,
                                           std::size_t(kv_heads) * pages * head_dim * 4, stream));
                CUDA_CHECK(cudaMemsetAsync(static_cast<float*>(p.fmm_box_max.p) + base, 0xFF,
                                           std::size_t(kv_heads) * pages * head_dim * 4, stream));
            }
        }
    }

    // ---- Media ------------------------------------------------------------------------------------

    // The vision tower and its buffers' sizes, when the model holds it and the options admit media:
    // the patches of the largest image (image_cells rows of 2 x 2 patches) or video group
    // (frame_cells rows of 2 x 2 pooled 2 x 2 patches), and its rows.
    void plan_vision() {
        media.resize(options.sequences);
        if (!model.vision() || (options.image_cells == 0 && options.frame_cells == 0)) { return; }
        const VisionConfig& vc = *model.vision_config();
        video_pool = int(std::lround(std::sqrt(double(vc.video_compression_ratio))));
        if (video_pool < 1 || std::uint32_t(video_pool * video_pool) != vc.video_compression_ratio ||
            vc.text_hidden_size != std::uint32_t(hidden)) {
            throw std::invalid_argument("muse_glimmer: the vision tower's video pooling or width "
                                        "does not match the implemented geometry");
        }
        const std::uint32_t cell = vc.merge_size * vc.merge_size;
        const std::uint32_t patches =
            std::max(options.image_cells * cell,
                     options.frame_cells * cell * std::uint32_t(video_pool * video_pool));
        media_rows_capacity = std::max(options.image_cells, options.frame_cells);
        patch_features = std::size_t(3) * vc.patch_temporal * vc.patch_size * vc.patch_size;
        media_io_bytes =
            round_up(std::size_t(media_rows_capacity) * std::size_t(hidden) * 2, kAlign);
        receives_media    = true;
        media_max_patches = patches;
        // Rank 0 encodes; the other ranks take its rows (unit_rows()).
        if (!root()) { return; }
        tower = std::make_unique<VisionTower>(model, patches, options.nvfp4_a4,
                                              options.nvfp4_int8);
        media_max_patches      = tower->max_patches();
        vision_workspace_bytes = round_up(tower->workspace_bytes(), kAlign);
        media_io_bytes =
            std::max(media_io_bytes, round_up(std::size_t(patches) * patch_features * 2, kAlign));
    }

    // pass() has allocated only its FP32 residual when it places media. encode()
    // releases its scratch before the prompt masks and transformer blocks use the arena.
    [[nodiscard]] std::size_t vision_peak() const {
        if (!tower) { return 0; }
        return round_up(std::size_t(options.prefill_chunk) * hidden * 4, kAlign) +
               vision_workspace_bytes;
    }

    void set_media(std::uint32_t s, const qwen3_5::PreparedPromptData& prompt) {
        Media& m = media.at(s);
        if (!prompt.vision_items.empty() && !receives_media) {
            throw std::invalid_argument("Muse Glimmer: this engine runs without its vision tower; "
                                        "start it with --vision to read images and video");
        }
        if (prompt.media_payloads.size() < prompt.vision_items.size()) {
            throw std::invalid_argument("Muse Glimmer: a media item without its patches");
        }
        m.items    = prompt.vision_items;
        m.payloads = prompt.media_payloads;
        m.next     = 0;
        m.timed    = false;
        m.prior_ms = 0;
        if (rows_owner.sequence == s) { rows_owner = {}; }
    }

    void clear_media(std::uint32_t s) {
        Media& m = media.at(s);
        m.items.clear();
        m.payloads.clear();
        m.next = 0;
        if (rows_owner.sequence == s) { rows_owner = {}; }
    }

    [[nodiscard]] double vision_seconds(std::uint32_t s) const {
        const Media& m = media.at(s);
        if (!m.timed) { return 0.0; }
        return (m.prior_ms + m.timer->elapsed_ms()) / 1000.0;
    }

    // Unit `u` of the sequence's item `index` (an image, or a video's pair of frames u) encoded
    // into media_io: from the cache of encoded media when it holds them, else by the tower, and
    // then kept there. Rank 0 encodes; every other rank takes the rows from it.
    const __nv_bfloat16* unit_rows(std::uint32_t s, std::size_t index, std::size_t u) {
        auto* out = static_cast<__nv_bfloat16*>(media_io.p);
        if (rows_owner.sequence == s && rows_owner.item == index && rows_owner.unit == u) {
            return out;
        }
        const Media& m                               = media[s];
        const qwen3_5::VisionItem& item              = m.items[index];
        const qwen3_5::PreparedMediaPayload& payload = *m.payloads.at(index);
        const bool video  = item.modality == qwen3_5::PromptModality::Video;
        const int gh      = item.grid.height, gw = item.grid.width;
        const int pool    = video ? video_pool : 1;
        const std::size_t units = video ? std::size_t(std::max(item.grid.temporal, 0)) : 1;
        const std::size_t unit_values = std::size_t(std::max(gh, 0)) * std::size_t(std::max(gw, 0)) *
                                        patch_features;
        const auto data = payload.span();
        if (gh <= 0 || gw <= 0 || gh % (2 * pool) != 0 || gw % (2 * pool) != 0 ||
            item.token_spans.size() != units || u >= units ||
            std::size_t(gh) * std::size_t(gw) > media_max_patches ||
            item.token_spans[u].count != VisionTower::rows(gh, gw, pool) ||
            VisionTower::rows(gh, gw, pool) > media_rows_capacity ||
            data.size() != units * unit_values) {
            throw std::invalid_argument("Muse Glimmer: invalid media item");
        }
        const std::uint32_t rows   = VisionTower::rows(gh, gw, pool);
        const std::size_t elements = std::size_t(rows) * std::size_t(hidden);
        rows_owner                 = {};
        if (root()) {
            const auto& cache = options.embeddings;
            const auto key = cache.key(item, payload, u * unit_values, rows, std::uint64_t(hidden));
            const bool keyed = cache.cache != nullptr && key.elements() == elements;
            const auto hit   = keyed ? cache.cache->lookup(key) : decltype(cache.cache->lookup(key)){};
            if (hit && hit.elements == elements) {
                CUDA_CHECK(cudaMemcpyAsync(out, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
                // The lease keeps the cached rows until the copy has read them.
                CUDA_CHECK(ninfer::wait_for_stream(stream));
            } else {
                // A pageable source: the call returns once its bytes are staged.
                CUDA_CHECK(cudaMemcpyAsync(media_io.p, data.data() + u * unit_values,
                                           unit_values * 2, cudaMemcpyHostToDevice, stream));
                tower->encode(out, gh, gw, pool, out, *workspace, stream);
                if (keyed) {
                    (void)cache.cache->capture(key, [&](std::span<std::uint16_t> output) {
                        CUDA_CHECK(cudaMemcpyAsync(output.data(), out, output.size_bytes(),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                    });
                }
            }
        }
        if (team != nullptr) { team->broadcast(rank, out, elements * sizeof(__nv_bfloat16)); }
        rows_owner = {s, index, u};
        return out;
    }

    // The media rows of the sequence's positions [from, from + n) in place of their embeddings in
    // h (FP32 [n][hidden]); items wholly before them are in the sequence's state.
    void inject(std::uint32_t s, std::uint32_t from_position, int n, float* h) {
        Media& m = media[s];
        const std::size_t from = from_position, until = from + std::size_t(n);
        bool started = false;
        while (m.next < m.items.size()) {
            const qwen3_5::VisionItem& item = m.items[m.next];
            if (item.token_spans.empty() || item.token_spans.front().begin >= until) { break; }
            for (std::size_t u = 0; u < item.token_spans.size(); ++u) {
                const qwen3_5::TokenSpan span = item.token_spans[u];
                const std::size_t start = std::max(from, span.begin);
                const std::size_t end   = std::min(until, span.begin + span.count);
                if (start >= end) { continue; }
                if (!started && m.timer) {
                    // One event pair per sequence: read it before it times another stretch.
                    if (m.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        m.prior_ms += m.timer->elapsed_ms();
                    }
                    m.timer->start();
                }
                started = true;
                const __nv_bfloat16* rows = unit_rows(s, m.next, u);
                vision_kernels::overlay(h + (start - from) * std::size_t(hidden),
                                        rows + (start - span.begin) * std::size_t(hidden),
                                        int(end - start), hidden, stream);
            }
            const qwen3_5::TokenSpan last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            m.payloads[m.next].reset();
            if (rows_owner.sequence == s && rows_owner.item == m.next) { rows_owner = {}; }
            ++m.next;
        }
        if (started && m.timer) {
            m.timer->record_stop();
            m.timed = true;
        }
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // ---- Drafter ----------------------------------------------------------------------------------

    // The drafter's state: a lane per sequence and one per checkpoint; a prompt chunk's kept rows
    // (the last window of them; with several sequences, every row of a pass of their pieces) or a
    // decode or verification call's rows of taps; and proposals for up to eight sequences at once,
    // which a decode step of more rows commits eight at a time.
    // What this rank runs of the drafter (none: nothing).
    [[nodiscard]] const RankDrafter* drafter() const {
        return options.dflash2 ? model.drafter(rank) : nullptr;
    }
    [[nodiscard]] dspine::RuntimeOptions spine_options() const {
        const std::uint32_t ring_window = model.dflash2_config()->sliding_window;
        dspine::RuntimeOptions o;
        o.sequences       = options.sequences;
        o.kept_states     = options.checkpoints ? 1 : 0;
        o.max_context     = options.max_context;
        o.draft_tokens    = options.draft_tokens;
        o.tree            = options.draft_tree;
        o.draft_rows      = std::min(options.sequences, kSpineRows);
        o.commit_rows     = std::min(options.sequences, kSpineRows);
        o.feature_columns = std::max<std::uint32_t>(
            options.sequences > 1 ? options.prefill_chunk
                                  : std::min(options.prefill_chunk, ring_window),
            std::uint32_t(decode_rows()));
        const auto columns = static_cast<std::int32_t>(o.draft_tokens * o.draft_rows);
        o.head_bytes       = linear_bytes(head, std::max(columns, 1));
        o.head_rows        = model.head_divided() ? std::uint32_t(head_rows) : 0;
        o.cuda_graphs = options.cuda_graphs;
        return o;
    }

    // The drafter reads the target's token rows as the table holds them (before the embedding's
    // norm, as the release's drafter embeds them) and its head's logits linear in the hidden rows,
    // the head's own products without output_multiplier or the soft cap: the selector adds its
    // path terms to them at that scale. Its vocabulary is the head's scored rows: the padding rows
    // past them are zero, and no token of a sequence reaches them.
    void make_spine() {
        dspine::Target target;
        target.hidden = std::uint32_t(hidden);
        target.vocab  = std::uint32_t(vocab);
        target.layers = config.num_hidden_layers;
        target.domain = static_cast<std::int32_t>(model.resources().public_token_count);
        target.logits = DType::FP32;
        target.embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t on) {
            const auto* tokens = static_cast<const std::int32_t*>(ids.data);
            auto* raw          = static_cast<__nv_bfloat16*>(rows.data);
            if (table_scales.input) {
                ops::detail::scaled_embed(*gguf_table, table_scales, tokens, ids.ne[0], nullptr,
                                          raw, on);
            } else if (gguf_table) {
                ops::detail::table_rows(*gguf_table, tokens, ids.ne[0], raw, hidden, on);
            } else {
                kernels::embed(embedding, tokens, ids.ne[0], eps, nullptr, raw, on);
            }
        };
        target.head = [this](const Tensor& x, Tensor& logits, WorkspaceArena& work,
                             cudaStream_t on) {
            // Select directly from the padded head. The public domain excludes every pad row.
            draft_head(x, logits, work, on);
        };
        const RankDrafter& own = *drafter();
        spine = std::make_unique<dspine::Runtime>(own.config, own.operands, std::move(target),
                                                  spine_options(), drafter_share());
        // Target layer v is block v's input, the output of the block before it; the last one,
        // num_hidden_layers, the final norm's rows.
        spine_tap_after.assign(layers.size(), -1);
        for (std::size_t v = 1; v < layers.size(); ++v) {
            spine_tap_after[v - 1] = spine->tap_of(std::uint32_t(v));
        }
        spine_final_tap = spine->tap_of(std::uint32_t(layers.size()));
        tap_window      = std::int64_t(spine->window());
        final_tap       = spine_final_tap >= 0;
        if (spine->tap_of(0) >= 0) {
            throw std::invalid_argument("muse_glimmer DFlash2: a tap of the token rows");
        }
    }

    // This rank's part of a drafter the ranks divide (none: one rank runs it whole). The branches'
    // partials cross as the blocks' do, and rank 0 chains the drafts from the candidates of every
    // rank's rows of the head.
    [[nodiscard]] dflash2::Share drafter_share() {
        dflash2::Share share;
        if (!model.head_divided()) { return share; }
        share.selects = root();
        share.partial = [this] { return team->partial(rank); };
        share.sum     = [this](Tensor& out, cudaStream_t) {
            team->exchange(rank, static_cast<__nv_bfloat16*>(out.data),
                           std::int64_t(out.ne[0]) * out.ne[1], team->ranks());
        };
        share.replay = [this](std::uint32_t key, const std::function<void()>& work) {
            run_graph(kDraftKey + key, work);
        };
        share.candidates = [this](const Tensor& x, Tensor& ids, Tensor& scores,
                                  WorkspaceArena& work, cudaStream_t on) {
            // The public domain excludes every pad row.
            const auto domain          = std::int32_t(model.resources().public_token_count);
            const std::int32_t columns = x.ne[1];
            const std::size_t bytes    = std::size_t(columns) * 16 * sizeof(std::int64_t);
            const auto ranks           = std::int32_t(team->ranks());
            Tensor lists               = work.alloc(DType::I64, {16, columns, root() ? ranks : 1});
            {
                auto scope    = work.scope();
                Tensor logits = work.alloc(DType::FP32, {head_rows, columns});
                draft_head(x, logits, work, on);
                Tensor own(lists.data, DType::I64, {16, columns});
                ops::candidate_topk_shard(logits, head_first,
                                          std::clamp(domain - head_first, 0, head_rows), own, work,
                                          on);
            }
            std::vector<void*> into(team->ranks());
            for (std::size_t r = 1; root() && r < into.size(); ++r) {
                into[r] = static_cast<std::uint8_t*>(lists.data) + r * bytes;
            }
            team->gather(rank, lists.data, root() ? 0 : bytes, into);
            if (root()) { ops::candidate_topk_merge(lists, ids, scores, on); }
        };
        return share;
    }

    // Tap `tap` of the drafter (none when negative): rows [first, first + n) of FP32 rows [T][H]
    // into feature columns [0, n).
    void store_tap(int tap, const float* rows, int first, int n) {
        if (!spine || tap < 0 || n <= 0) { return; }
        spine->store_tap(std::uint32_t(tap),
                         Tensor(const_cast<float*>(rows) + std::int64_t(first) * hidden,
                                DType::FP32, {hidden, n}),
                         0, stream);
    }

    // ---- Sizes ------------------------------------------------------------------------------------

    // The state that make_spine() allocates.
    [[nodiscard]] std::size_t drafter_bytes() const {
        const RankDrafter* own = drafter();
        return own == nullptr ? 0
                              : dspine::Runtime::planned_bytes(own->config, own->operands,
                                                               DType::FP32, spine_options());
    }

    // The startup check's room for the workspace and the CUDA graphs: 1.5 GiB at the full
    // 2048-token chunk; a narrower chunk keeps 512 MiB and then checks the planned workspace with
    // launch_reserve() beside it.
    static constexpr std::uint32_t kFullChunk   = 2048;
    static constexpr std::size_t kGraphReserve  = std::size_t(320) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;
    [[nodiscard]] std::size_t launch_reserve() const {
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    [[nodiscard]] std::size_t start_reserve() const {
        return options.prefill_chunk >= kFullChunk ? std::size_t(1536) << 20
                                                   : std::size_t(512) << 20;
    }

    // Bytes of one (sequence, KV head)'s position in a full block: K and V.
    [[nodiscard]] std::size_t full_row_bytes() const {
        if (kv.sealed()) {
            return (models::SealedSequences::position_bytes(kv.storage, geometry(), false) +
                    models::SealedSequences::position_bytes(kv.storage, geometry(), true)) /
                   std::size_t(kv_heads);
        }
        if (!kv.quantized()) { return 2 * std::size_t(head_dim) * sizeof(__half); }
        return std::size_t(kv_code_bytes(kv.key) + kv_scale_bytes(kv.key) +
                           kv_code_bytes(kv.value) + kv_scale_bytes(kv.value));
    }

    [[nodiscard]] ops::AttentionHeadGeometry geometry() const {
        return {.head_dim = head_dim, .query_heads = query_heads, .kv_heads = kv_heads};
    }

    // A full block's areas, by position: the F16 caches, the quantized planes or the sealed pages;
    // none for a sliding block.
    [[nodiscard]] std::vector<const KvArea*> full_areas(const LayerPlan& p) const {
        if (!p.full || kv_heads == 0) { return {}; }
        if (kv.sealed()) { return {&p.k_codes, &p.v_codes}; }
        if (!kv.quantized()) { return {&p.k, &p.v}; }
        return {&p.k_codes, &p.k_scales, &p.v_codes, &p.v_scales};
    }

    static constexpr std::size_t kStagingRegions = 5;
    static constexpr int kMlpRows  = 512; // tokens per FP32 [gate; up] plane

    // Rows of a decode or verification call: a decode step of every sequence (up to
    // ops::kMaximumDecodeRows), a verification of one sequence's anchor and drafts, or of several
    // sequences' anchors and the drafts a shared round leaves each.
    [[nodiscard]] int decode_rows() const {
        return std::max<int>({int(options.sequences), int(verify_drafts) + 1,
                              verify_drafts > 0 ? 2 * std::min<int>(int(options.sequences), 3) : 1,
                              int(options.shared_rows)});
    }

    // Rows the staging buffers hold: a prompt chunk's tokens or a decode call's rows.
    [[nodiscard]] std::size_t staging_rows() const {
        return std::max<std::size_t>(options.prefill_chunk, std::size_t(decode_rows()));
    }

    [[nodiscard]] std::size_t linear_bytes(const ops::SingleProjectionWeight& w,
                                           int columns) const {
        if (w.scaled_hadamard.input) {
            return ops::detail::scaled_project_bytes(w.weight, columns);
        }
        // Without its BF16 rows an A16 product of these shapes takes no workspace.
        if (takes_exact_cublas(w, 1, columns) && !exact_rows(w, 1, columns)) { return 0; }
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    w.policy, 1, std::max(columns, 1));
    }

    [[nodiscard]] std::size_t linear_bytes(const JointProjection& w, int columns) const {
        if (w.parts.size() == 1) { return linear_bytes(w.parts.front(), columns); }
        if (w.parts.front().scaled_hadamard.input) {
            std::size_t bytes = 0;
            for (const auto& part : w.parts) {
                bytes = std::max(bytes, linear_bytes(part, columns));
            }
            return bytes;
        }
        std::vector<ops::detail::GgufShape> shapes;
        for (const auto& part : w.parts) {
            shapes.push_back({part.weight.qtype, part.weight.n, part.weight.k});
        }
        return ops::detail::gguf_project_workspace_bytes(shapes, 1, std::max(columns, 1));
    }

    // A block projection's policy in a pass that takes fast_prefill_int8_cores.
    [[nodiscard]] static ops::LinearPolicy int8_core_policy(const ops::SingleProjectionWeight& w) {
        return takes_nvfp4_int8(w) ? ops::LinearPolicy::AllowNvfp4Int8 : w.policy;
    }

    // Its workspace in a pass of `columns` rows on that route.
    [[nodiscard]] static std::size_t int8_core_bytes(const ops::SingleProjectionWeight& w,
                                                     int columns) {
        if (w.scaled_hadamard.input) {
            return ops::detail::scaled_project_bytes(w.weight, columns);
        }
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    int8_core_policy(w), 1, std::max(columns, 1));
    }

    [[nodiscard]] std::size_t int8_core_bytes(const JointProjection& w, int columns) const {
        return w.parts.size() == 1 ? int8_core_bytes(w.parts.front(), columns)
                                   : linear_bytes(w, columns);
    }

    // Whether a prompt pass of some first..last rows multiplies block matrix w in its int8 form.
    [[nodiscard]] bool takes_int8(const ops::SingleProjectionWeight& w, int first, int last) const {
        return options.fast_prefill && ops::detail::nvfp4_cublas_supported(w.weight) &&
               ops::detail::nvfp4_cublas_int8_takes(w.weight.n, w.weight.k, first, last);
    }

    // That form's bytes in a pass of up to t rows.
    [[nodiscard]] std::size_t int8_bytes(const ops::SingleProjectionWeight& w, int t) const {
        return takes_int8(w, 1, t) ? ops::detail::nvfp4_cublas_matrix_bytes(w.weight.n, w.weight.k)
                                   : 0;
    }

    [[nodiscard]] std::size_t int8_bytes(const JointProjection& w, int t) const {
        return w.parts.size() == 1 ? int8_bytes(w.parts.front(), t) : 0;
    }

    std::size_t plan_workspace() const {
        // Every row-proportional buffer at the widest call: a prompt chunk or a decode call.
        const std::size_t t        = std::max<std::size_t>(options.prefill_chunk, decode_rows());
        const std::size_t h        = hidden;
        const std::size_t q_floats = std::size_t(query_heads) * head_dim;
        const std::size_t mlp_rows = std::min<std::size_t>(t, kMlpRows);
        std::size_t bytes          = 0;
        const auto add             = [&](std::size_t n) { bytes += round_up(n, kAlign); };
        add(t * h * 4);                         // residual
        add(t * h * 2);                         // normalized input
        add(t * h * 2);                         // MLP input
        // The drafter is constructed after this plan. Only a tap at the
        // final norm needs an extra FP32 plane. Earlier taps read the residual.
        if (drafter() != nullptr) {
            const auto& taps = model.dflash2_config()->target_layer_ids;
            if (std::find(taps.begin(), taps.end(), layers.size()) != taps.end()) {
                add(t * h * 4);
            }
        }
        add(t * std::size_t(qkvg_rows) * 4);    // [Q; K; V; gate] FP32
        add(t * q_floats * 4);                  // q
        add(t * q_floats * 4);                  // attention out FP32
        add(t * q_floats * 2);                  // gated attention BF16
        // block_rest releases the attention output before mlp. The BF16
        // product survives the gate/up plane, which ends before the down
        // projection. head_logits runs after the last block scope closes.
        const auto product = round_up(t * std::size_t(width) * 2, kAlign);
        const auto gate_up = mlp_rows * 2 * std::size_t(width) * 4;
        auto block         = product + std::max(gate_up, t * h * 4);
        // A pass in runs of rows holds the exchanged rows beside one run's middle rows and plane.
        if (team != nullptr) {
            const auto run = std::size_t(run_rows(int(t)));
            block = std::max(block, round_up(t * h * 4, kAlign) +
                                        round_up(run * std::size_t(width) * 2, kAlign) + gate_up);
        }
        // The head's FP32 plane; of a divided one, beside the capped rows that cross.
        auto logits = round_up(std::size_t(kHeadRows) * head_rows * 4, kAlign);
        if (model.head_divided()) {
            logits += round_up(std::size_t(kHeadRows) * (root() ? vocab : head_valid) * 2, kAlign) +
                      team->ranks() * kAlign;
        }
        add(std::max(block, logits));
        add(t * std::size_t(prefill_ring) * 2); // sliding-window mask
        add(t * 2 * 4);                         // its attention windows
        add(t * 2 * 4);                         // the full-attention mask's windows
        if (kv_heads > 0) {
            add(gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, int(t)));
        }
        std::size_t linear = 0;
        if (head_rows > 0) { linear = linear_bytes(head, kHeadRows); }
        // The blocks of a GGUF differ in their formats. A rank past the KV heads runs no attention
        // projections.
        for (const LayerPlan& p : layers) {
            linear = std::max(
                {linear, linear_bytes(p.gate_up, int(mlp_rows)), linear_bytes(p.down, int(t))});
            if (exact_middle(p.gate_up, 1, int(t))) { // its slab of rows
                linear = std::max(linear, ops::detail::nvfp4_cublas_exact_bytes(
                                              width, p.gate_up.parts.front().weight.k));
            }
            if (kv_heads > 0) {
                linear = std::max({linear, linear_bytes(p.qkvg, int(t)),
                                   linear_bytes(p.output, int(t))});
            }
            if (options.fast_prefill_int8_cores) {
                const int chunk = int(options.prefill_chunk);
                linear = std::max({linear, int8_core_bytes(p.gate_up, std::min(chunk, kMlpRows)),
                                   int8_core_bytes(p.down, chunk)});
                if (kv_heads > 0) {
                    linear = std::max(
                        {linear, int8_core_bytes(p.qkvg, chunk), int8_core_bytes(p.output, chunk)});
                }
            }
            if (options.fast_prefill) {
                // Beside a call's int8 rows; a pass in runs of rows keeps the two matrices of its
                // loop at once.
                const auto forms = [&](std::size_t a, std::size_t b, int cols) {
                    return (team != nullptr ? a + b : std::max(a, b)) +
                           ops::detail::nvfp4_cublas_multiply_bytes(cols, int(t));
                };
                const auto bytes = [&](const auto& w) { return int8_bytes(w, int(t)); };
                linear = std::max(linear,
                                  forms(bytes(p.gate_up), bytes(p.down), std::max(hidden, width)));
                if (kv_heads > 0) {
                    const auto qkvg = options.fast_prefill_attention ? bytes(p.qkvg) : 0;
                    linear          = std::max(
                        linear, forms(qkvg, bytes(p.output), std::max(hidden, int(q_floats))));
                }
            }
        }
        add(linear);
        if (kv.quantized()) { // a decode call's F16 rows of a quantized full block
            add(std::size_t(decode_rows()) * 2 * kv_heads * head_dim * sizeof(__half));
        }
        if (kv.sealed() && kv_heads > 0) { // a pass's staged rows and its attention
            add(t * 2 * kv_heads * head_dim * sizeof(__half));
            add(std::max(sealed.workspace_bytes(1, int(t)),
                         sealed.workspace_bytes(decode_rows(), 1)));
        }
        add(kernels::decode_attention_workspace_floats(
                decode_rows(), query_heads, std::max(decode_splits_full, decode_splits_sliding)) *
            4);
        return bytes + (std::size_t(16) << 20);
    }

    // ---- KV storage -------------------------------------------------------------------------------

    // Stores F16 rows [src_first, src_first + rows) of a block's staging (head stride
    // src_head_stride) into its planes: slot dst_first + r of `sequence`, or with `slots` and
    // `sequences` (a decode call) row r's.
    void store_rows(const LayerPlan& p, const __half* k, const __half* v,
                    std::int64_t src_head_stride, int src_first, int rows, int dst_first,
                    int sequence, const std::int32_t* slots, const std::int32_t* sequences) {
        for (const auto& [src, plane] : {std::pair{k, p.k_plane}, std::pair{v, p.v_plane}}) {
            kernels::KvStoreArgs store;
            store.src             = src;
            store.src_head_stride = src_head_stride;
            store.src_first       = src_first;
            store.dst_slots       = slots;
            store.dst_first       = dst_first;
            store.sequences       = sequences;
            store.sequence        = sequence;
            store.rows            = rows;
            store.heads           = kv_heads;
            store.dst             = plane;
            kernels::kv_store(store, stream);
        }
    }

    [[nodiscard]] static models::SealedSequences::Layer sealed_layer(const LayerPlan& p) {
        return {.keys   = static_cast<std::uint8_t*>(p.k_codes.p),
                .values = static_cast<std::uint8_t*>(p.v_codes.p),
                .edges  = static_cast<std::uint8_t*>(p.edges.p)};
    }

    // Seals the pages that `sequence`'s rows [first, end) completed, once a decode step or a
    // verification's kept rows are the sequence's.
    void seal_rows(std::uint32_t sequence, std::uint32_t first, std::uint32_t end) {
        if (!kv.sealed() || kv_heads == 0 || first / kPagedKVPageSize == end / kPagedKVPageSize) {
            return;
        }
        std::vector<models::SealedSequences::Layer> full;
        for (const LayerPlan& p : layers) {
            if (p.full) { full.push_back(sealed_layer(p)); }
        }
        sealed.seal(full, sequence, first, end, stream);
    }

    // A call of `rows` rows over a sealed full block: queries [rows][query heads][D] in FP32 and
    // the staged keys and values [rows][KV heads][D] in F16.
    [[nodiscard]] models::SealedSequences::Call sealed_call(float* q, __half* k, __half* v,
                                                            int call_width, int batch) const {
        models::SealedSequences::Call call;
        call.queries = Tensor(q, DType::FP32, {head_dim, query_heads, call_width, batch});
        call.keys    = Tensor(k, DType::FP16, {head_dim, kv_heads, call_width, batch});
        call.values  = Tensor(v, DType::FP16, {head_dim, kv_heads, call_width, batch});
        call.width   = call_width;
        call.batch   = batch;
        call.scale   = 1.0f / std::sqrt(float(head_dim));
        return call;
    }

    // ---- Staging and products ---------------------------------------------------------------------

    // Tokens, positions, and when given sequences, a branch pass's slots and branch starts, to the
    // device.
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> g = {},
               std::span<const std::int32_t> k = {}) {
        staged->synchronize();
        auto* host             = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = staging_rows();
        if (a.size() > rows || b.size() > rows || c.size() > rows || g.size() > rows ||
            k.size() > rows) {
            throw std::invalid_argument("muse_glimmer executor: staging overflow");
        }
        std::copy(a.begin(), a.end(), host);
        std::copy(b.begin(), b.end(), host + rows);
        std::copy(c.begin(), c.end(), host + 2 * rows);
        std::copy(g.begin(), g.end(), host + 3 * rows);
        std::copy(k.begin(), k.end(), host + 4 * rows);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens.p, host, a.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_positions.p, host + rows, b.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        if (!c.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_sequences.p, host + 2 * rows, c.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!g.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_slots.p, host + 3 * rows, g.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!k.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_starts.p, host + 4 * rows, k.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        staged->record(stream);
    }

    // The staged tokens' rows, normalized (the embedding's weightless norm), into FP32 h [T][H].
    void embed(int tokens, float* h) {
        const auto* ids = static_cast<const std::int32_t*>(d_tokens.p);
        if (gguf_table) {
            if (table_scales.input) {
                ops::detail::scaled_embed(*gguf_table, table_scales, ids, tokens, h, nullptr,
                                          stream);
            } else {
                ops::detail::table_rows(*gguf_table, ids, tokens, h, hidden, stream);
            }
            kernels::rms_norm(h, nullptr, hidden, tokens, eps, nullptr, h, stream);
        } else {
            kernels::embed(embedding, ids, tokens, eps, h, nullptr, stream);
        }
    }

    void draft_head(const Tensor& x, Tensor& logits, WorkspaceArena& work, cudaStream_t on) {
        if (head.scaled_hadamard.input) {
            ops::detail::scaled_project(head.weight, head.scaled_hadamard,
                                        static_cast<const __nv_bfloat16*>(x.data), x.ne[1],
                                        static_cast<float*>(logits.data), logits.ne[0], work, on);
        } else {
            ops::linear(x, head.weight, logits, head.policy, work, on);
        }
    }

    // The Volta NVFP4 prefill branch (NINFER_MUSE_VOLTA_PREFILL): whether this rank's card runs
    // sm_70, checked once. The branch itself also needs t >= 16, no gemv order, not the head, and
    // a matrix that packs (volta_matrix); anything else keeps the routes below.
    [[nodiscard]] bool volta_route_ok() {
        if (!volta_prefill_) { return false; }
        if (!volta_tier_checked_) {
            volta_tier_checked_ = true;
            volta_tier_ok_      = ops::current_device_volta();
        }
        return volta_tier_ok_;
    }

    // NINFER_MUSE_TIMING helpers: bracket a section with timing_begin() / timing_mark(name).
    // timing_mark syncs the stream to read the elapsed time, so this only runs diagnostically.
    bool timing_suppressed_ = false;  // a timing_begin() inside a graph capture
    void timing_begin() {
        if (!timing_enabled_) { return; }
        cudaStreamCaptureStatus capture{};
        if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
            capture != cudaStreamCaptureStatusNone) {
            timing_suppressed_ = true;
            return;
        }
        timing_suppressed_ = false;
        if (timing_start_ == nullptr) {
            CUDA_CHECK(cudaEventCreate(&timing_start_));
            CUDA_CHECK(cudaEventCreate(&timing_end_));
        }
        CUDA_CHECK(cudaEventRecord(timing_start_, stream));
    }
    void timing_mark(const char* name) {
        if (!timing_enabled_ || timing_suppressed_) { timing_suppressed_ = false; return; }
        const auto mark_t0 = std::chrono::steady_clock::now();
        if (timing_last_mark_ != std::chrono::steady_clock::time_point{}) {
            const double gap_us = std::chrono::duration<double, std::micro>(
                                      mark_t0 - timing_last_mark_).count();
            timing_host_between_us_ += gap_us;
            ++timing_host_between_n_;
            if (gap_us > 100.0) { ++timing_host_big100_; }
            if (gap_us > 1000.0) { ++timing_host_big1000_; }
            if (gap_us > 5000.0) { ++timing_host_big5000_; }
            if (gap_us > timing_host_max_us_) { timing_host_max_us_ = gap_us; }
        }
        CUDA_CHECK(cudaEventRecord(timing_end_, stream));
        CUDA_CHECK(cudaEventSynchronize(timing_end_));
        timing_last_mark_ = std::chrono::steady_clock::now();
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, timing_start_, timing_end_));
        auto& slot = timing_totals_[name];
        slot.first += double(ms) * 1000.0;
        ++slot.second;
        CUDA_CHECK(cudaEventRecord(timing_start_, stream));
    }
    void timing_flush(int t) {
        if (!timing_enabled_ || timing_totals_.empty()) { return; }
        fprintf(stderr, "[muse-timing] chunk t=%d\n", t);
        for (const auto& [name, v] : timing_totals_) {
            fprintf(stderr, "  %-16s %10.1f us  x%lld\n", name.c_str(), v.first, v.second);
        }
        fprintf(stderr, "  %-16s %10.1f us  x%lld\n", "host_between", timing_host_between_us_,
                timing_host_between_n_);
        fprintf(stderr, "  host_between big: >100us x%lld >1ms x%lld >5ms x%lld max %.0f us\n",
                timing_host_big100_, timing_host_big1000_, timing_host_big5000_,
                timing_host_max_us_);
        timing_host_between_us_ = 0.0;
        timing_host_between_n_  = 0;
        timing_host_big100_     = timing_host_big1000_ = timing_host_big5000_ = 0;
        timing_host_max_us_     = 0.0;
        timing_last_mark_       = std::chrono::steady_clock::time_point{};
        timing_totals_.clear();
    }

    // Second independent event pair for bracketing whole regions (nested timing_begin would
    // clobber the first pair). loop_mark prints immediately.
    void loop_begin() {
        if (!timing_enabled_) { return; }
        if (loop_start_ == nullptr) {
            CUDA_CHECK(cudaEventCreate(&loop_start_));
            CUDA_CHECK(cudaEventCreate(&loop_end_));
        }
        CUDA_CHECK(cudaEventRecord(loop_start_, stream));
    }
    void loop_mark(const char* name) {
        if (!timing_enabled_) { return; }
        CUDA_CHECK(cudaEventRecord(loop_end_, stream));
        CUDA_CHECK(cudaEventSynchronize(loop_end_));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, loop_start_, loop_end_));
        fprintf(stderr, "[muse-timing] %s %.1f ms\n", name, double(ms));
    }

    // w's QPN-K64 pack, made on its first call and cached by the weight's code plane in the
    // LRU above; null where the weight cannot take the route, whose own planes the other
    // routes keep reading.
    [[nodiscard]] const volta::VoltaNvfp4Matrix* volta_matrix(const Weight& w) {
        if (volta_warmup_suppress_) { return nullptr; }  // startup warm_up only
        // Never pack (or evict) inside a CUDA graph capture: the cudaMalloc and cudaFree
        // there invalidate the capture. Graphs capture decode steps (t == 1), where the
        // volta routes never fire anyway; prefill chunks run uncaptured.
        cudaStreamCaptureStatus capture{};
        if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
            capture != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        if (const auto it = volta_plane_index.find(w.qdata); it != volta_plane_index.end()) {
            if (it->second != std::prev(volta_plane_cache.end())) {
                volta_plane_cache.splice(volta_plane_cache.end(), volta_plane_cache, it->second);
            }
            return &it->second->mat;
        }
        // weight_divisors is present on every BlockScaleK16M128x4 plane (weight_view.cpp:454);
        // it only blocks the route when it carries more than one divisor (a stack, where
        // weight_scale_divisor is just the first source's word). With weight_divisor_rows == n
        // there is a single divisor for every row, and the GEMM applies its inverse itself.
        if (w.qtype != QType::NVFP4 || w.layout != QuantLayout::BlockScaleK16M128x4 ||
            w.qdata == nullptr || w.scales == nullptr || w.n % 128 != 0 || w.k % 64 != 0 ||
            (w.weight_divisors != nullptr && w.weight_divisor_rows != w.n) ||
            w.input_columns != nullptr || w.output_rows != nullptr ||
            !(w.weight_scale_divisor > 0.0F) || !std::isfinite(w.weight_scale_divisor)) {
            if (std::getenv("NINFER_MUSE_VOLTA_DEBUG") != nullptr) {
                static std::set<const void*> reported;
                if (reported.insert(w.qdata).second) {
                    fprintf(stderr,
                            "[volta-dbg] reject qdata=%p qtype=%d layout=%d n=%d k=%d "
                            "divisors=%p divisor_rows=%d input_cols=%p output_rows=%p "
                            "divisor=%g\n",
                            w.qdata, int(w.qtype), int(w.layout), w.n, w.k, w.weight_divisors,
                            w.weight_divisor_rows, w.input_columns, w.output_rows,
                            double(w.weight_scale_divisor));
                }
            }
            return nullptr;
        }
        // One allocation for both planes: n * k / 2 code bytes then n * k / 16 scale bytes.
        // N % 128 makes the code count a multiple of 64, so the scale plane keeps its 4-byte
        // alignment, and cudaMalloc's 256 bytes cover the code plane's 16.
        const std::size_t needed = volta::volta_nvfp4_prepack_scratch_bytes(w.n, w.k);
        if (volta_plane_cache_budget == 0) {
            volta_plane_cache_budget = 3072U * 1024U * 1024U;
            if (const char* text = std::getenv("NINFER_MUSE_VOLTA_CACHE_MIB")) {
                char* end = nullptr;
                const long v = std::strtol(text, &end, 10);
                if (end != text && v > 0) {
                    volta_plane_cache_budget = std::min<std::size_t>(16384U * 1024U * 1024U,
                        std::max<std::size_t>(256U * 1024U * 1024U,
                                              std::size_t(v) * 1024U * 1024U));
                }
            }
            // Never let the pool grow into memory the rest of the engine still needs:
            // cap it at what is free now, minus a reserve, so a large-context launch
            // keeps room for its workspaces and graphs.
            std::size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes > 0) {
                const std::size_t reserve = 512U * 1024U * 1024U;
                const std::size_t headroom =
                    free_bytes > reserve ? free_bytes - reserve : 256U * 1024U * 1024U;
                volta_plane_cache_budget = std::min(volta_plane_cache_budget, headroom);
            }
        }
        // Best-fitting free pool slot, if any; else a fresh buffer while the budget allows;
        // else evict least-recently-used entries until one fits.
        auto fitting_slot = [&] {
            std::size_t best = volta_plane_free_.size();
            for (std::size_t i = 0; i < volta_plane_free_.size(); ++i) {
                const std::size_t idx = volta_plane_free_[i];
                if (volta_plane_pool_[idx].bytes >= needed &&
                    (best == volta_plane_free_.size() ||
                     volta_plane_pool_[idx].bytes < volta_plane_pool_[volta_plane_free_[best]].bytes)) {
                    best = i;
                }
            }
            return best;
        };
        // `slot` is a position in volta_plane_free_, or volta_plane_free_.size() for none.
        std::size_t slot         = fitting_slot();
        bool fresh               = false;
        if (slot == volta_plane_free_.size() &&
            volta_plane_cache_bytes + needed <= volta_plane_cache_budget) {
            slot  = volta_plane_pool_.size();
            fresh = true;
            volta_plane_pool_.emplace_back(needed);
        }
        while (!fresh && slot == volta_plane_free_.size() && volta_plane_cache.size() > 1) {
            volta_plane_index.erase(volta_plane_cache.front().key);
            volta_plane_cache_bytes -= volta_plane_pool_[volta_plane_cache.front().pool].bytes;
            volta_plane_free_.push_back(volta_plane_cache.front().pool);
            volta_plane_cache.pop_front();
            slot = fitting_slot();
        }
        if (!fresh) {
            if (slot != volta_plane_free_.size()) {
                const std::size_t pos = slot;
                slot                  = volta_plane_free_[pos];
                volta_plane_free_.erase(volta_plane_free_.begin() + std::ptrdiff_t(pos));
            } else {
                // No fitting free slot was ever pooled: allocate (temporarily over budget).
                slot = volta_plane_pool_.size();
                volta_plane_pool_.emplace_back(needed);
            }
        }
        auto* codes              = static_cast<std::uint8_t*>(volta_plane_pool_[slot].p);
        auto* scales             = codes + static_cast<std::size_t>(w.n) * w.k / 2;
        timing_begin();
        volta::volta_nvfp4_prepack(w.qdata, w.scales, codes, scales, w.n, w.k, stream);
        timing_mark("prepack");
        volta::VoltaNvfp4Matrix mat;
        mat.codes              = codes;
        mat.scales             = scales;
        mat.inv_weight_divisor = 1.0F / w.weight_scale_divisor;
        mat.n                  = w.n;
        mat.k                  = w.k;
        mat.prepacked          = true;
        volta_plane_cache_bytes += volta_plane_pool_[slot].bytes;
        auto inserted = volta_plane_cache.insert(volta_plane_cache.end(),
                                                 VoltaPlaneEntry{w.qdata, mat, slot});
        volta_plane_index.emplace(w.qdata, inserted);
        return &inserted->mat;
    }

    // A call's FP16 staging: at least `bytes`, grown (its old readers finished first) where a
    // wider call first needs them.
    void* volta_stage(DeviceBuffer& buf, std::size_t bytes) {
        if (buf.bytes < bytes) {
            ninfer::wait_for_stream(stream);
            buf = DeviceBuffer(round_up(bytes, kAlign));
        }
        return buf.p;
    }

    // out FP32 [T][N] = w x for BF16 rows x [T][K].
    void project(const __nv_bfloat16* x, const ops::SingleProjectionWeight& w, float* out, int t,
                 bool gemv_order = false) {
        if (w.scaled_hadamard.input) {
            return ops::detail::scaled_project(w.weight, w.scaled_hadamard, x, t, out, w.weight.n,
                                               *workspace, stream);
        }
        // NINFER_MUSE_VOLTA_PREFILL: on an sm_70 card a wide pass of an eligible NVFP4 projection
        // runs the QPN-K64 tensor-core GEMM (volta/nvfp4_prefill.h) over FP16 staging rows instead
        // of the sm70 dequant-to-GMEM + cuBLAS route. The GEMM's product is [T][N] row-major like
        // this one's (out[tok * N + n_idx], as sm70_epilogue.cuh writes it and swiglu and softcap
        // read it), so the conversions around it are element-wise. Narrow rows, the head and
        // every other route keep theirs.
        if (volta_route_ok() && t >= 16 && !gemv_order && &w != &head) {
            if (const volta::VoltaNvfp4Matrix* mat = volta_matrix(w.weight)) {
                half* x_f16 = static_cast<half*>(
                    volta_stage(volta_x_f16, std::size_t(t) * w.weight.k * sizeof(half)));
                timing_begin();
                volta::volta_prefill_bf16_to_fp16(x, x_f16, std::int64_t(t) * w.weight.k, stream);
                half* out_f16 = static_cast<half*>(
                    volta_stage(volta_out_f16, std::size_t(t) * w.weight.n * sizeof(half)));
                timing_begin();
                volta::volta_nvfp4_prefill_gemm(x_f16, *mat, out_f16, t, stream);
                timing_mark("gemm_only");
                volta::volta_prefill_f16_to_f32(out_f16, out, std::int64_t(t) * w.weight.n, stream);
                timing_mark("volta_single");
                return;
            }
        }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.weight.k, t});
        Tensor o(out, DType::FP32, {w.weight.n, t});
        if (gemv_order && t > 1) {
            return ops::nvfp4_decode_rows(in, w.weight, o, stream);
        }
        ops::LinearPolicy policy =
            int8_core_pass() && &w != &head ? int8_core_policy(w) : w.policy;
        // NINFER_MUSE_NVFP4_INT8_MAX_TOKENS: with a positive limit, calls wider than it keep the
        // run's own (A16) route instead of the int8 one.
        if (nvfp4_int8_max_tokens_ > 0 && policy == ops::LinearPolicy::AllowNvfp4Int8 &&
            t > nvfp4_int8_max_tokens_) {
            policy = ops::LinearPolicy::A16Only;
        }
        ops::linear(in, w.weight, o, policy, *workspace, stream);
    }

    // The same of a joint projection: its parts' rows one after the other, the activation quantized
    // once for all of a GGUF's.
    void project(const __nv_bfloat16* x, const JointProjection& w, float* out, int t,
                 bool gemv_order = false) {
        if (w.parts.size() == 1) { return project(x, w.parts.front(), out, t, gemv_order); }
        if (w.parts.front().scaled_hadamard.input) {
            // Even Q, K, V and gate use different channel vectors. Each reads the original x.
            for (const auto& part : w.parts) {
                ops::detail::scaled_project(part.weight, part.scaled_hadamard, x, t, out, w.rows,
                                            *workspace, stream);
                out += part.weight.n;
            }
            return;
        }
        // NINFER_MUSE_VOLTA_PREFILL: on an sm_70 card a wide pass whose every part packs runs one
        // QPN-K64 GEMM per part over the shared FP16 staging rows, each part's FP32 product landing
        // at its column `row` of the [t][w.rows] plane. Any part that cannot pack keeps the whole
        // call on the GGUF route below.
        if (volta_route_ok() && t >= 16 && !gemv_order && w.parts.size() > 1) {
            std::vector<const volta::VoltaNvfp4Matrix*> mats(w.parts.size(), nullptr);
            int row_total = 0;
            bool eligible = true;
            for (std::size_t i = 0; i < w.parts.size(); ++i) {
                const auto& part = w.parts[i];
                if (part.scaled_hadamard.input || part.weight.k != w.parts.front().weight.k ||
                    (mats[i] = volta_matrix(part.weight)) == nullptr) {
                    eligible = false;
                    break;
                }
                row_total += part.weight.n;
            }
            if (eligible && row_total == w.rows) {
                const int k = w.parts.front().weight.k;
                half* x_f16 = static_cast<half*>(
                    volta_stage(volta_x_f16, std::size_t(t) * k * sizeof(half)));
                timing_begin();
                volta::volta_prefill_bf16_to_fp16(x, x_f16, std::int64_t(t) * k, stream);
                int row = 0;
                for (std::size_t i = 0; i < w.parts.size(); ++i) {
                    const int n = w.parts[i].weight.n;
                    // Re-fetch at use: packing a later part may have evicted an earlier
                    // part's cache entry (and reused its pool slot), so a pointer held
                    // from the eligibility loop above is not guaranteed live here.
                    const volta::VoltaNvfp4Matrix* mat = volta_matrix(w.parts[i].weight);
                    if (mat == nullptr) { eligible = false; break; }
                    half* out_f16 = static_cast<half*>(
                        volta_stage(volta_out_f16, std::size_t(t) * n * sizeof(half)));
                    volta::volta_nvfp4_prefill_gemm(x_f16, *mat, out_f16, t, stream);
                    float* staged = static_cast<float*>(
                        volta_stage(volta_out_f32, std::size_t(t) * n * sizeof(float)));
                    volta::volta_prefill_f16_to_f32(out_f16, staged, std::int64_t(t) * n, stream);
                    // The GEMM's product is a dense [t][n] plane; this call's `out` is [t][w.rows],
                    // so the part is copied at column `row` of every token row.
                    CUDA_CHECK(cudaMemcpy2DAsync(out + row, std::size_t(w.rows) * sizeof(float),
                                                  staged, std::size_t(n) * sizeof(float),
                                                  std::size_t(n) * sizeof(float), std::size_t(t),
                                                  cudaMemcpyDeviceToDevice, stream));
                    row += n;
                }
                if (eligible) {
                    timing_mark("volta_joint");
                    return;
                }
                // A re-fetch lost a pack (capture only): fall through to the GGUF route,
                // which recomputes the whole call into `out`.
            }
        }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.parts.front().weight.k, t});
        std::vector<ops::detail::GgufProduct> products(w.parts.size());
        std::int32_t row = 0;
        for (std::size_t i = 0; i < products.size(); ++i) {
            products[i].weight   = &w.parts[i].weight;
            products[i].row      = row;
            products[i].f32      = out;
            products[i].f32_rows = w.rows;
            row += w.parts[i].weight.n;
        }
        ops::detail::gguf_project(in, products, *workspace, stream);
    }

    // A block matrix's int8 form for one prompt pass (fast_prefill); empty where the matrix keeps
    // its own route, as in a narrow pass: the form is written once a pass whatever its rows
    // (docs/muse-glimmer.md#fast-prefill).
    using Int8Matrix = std::optional<ops::detail::CublasInt8Matrix>;

    // Room for the form of w, which its first product writes. Another Engine's start may install a
    // profile that this one's plan did not see: without the room the matrix keeps its own route.
    [[nodiscard]] Int8Matrix int8_matrix(const ops::SingleProjectionWeight& w) {
        if (!takes_int8(w, prompt_rows, prompt_rows) ||
            !ops::detail::nvfp4_cublas_int8_fits(*workspace, w.weight.n, w.weight.k, prompt_rows)) {
            return {};
        }
        return ops::detail::nvfp4_cublas_matrix(w.weight, *workspace);
    }

    [[nodiscard]] Int8Matrix int8_matrix(const JointProjection& w) {
        return w.parts.size() == 1 ? int8_matrix(w.parts.front()) : Int8Matrix{};
    }

    // The same product on that form if the pass has it.
    template <class Matrix>
    void project(const __nv_bfloat16* x, const Matrix& w, Int8Matrix& int8, float* out, int t,
                 bool gemv_order = false) {
        if (!int8) { return project(x, w, out, t, gemv_order); }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {int8->source->k, t});
        timing_begin();
        if (!int8->written) { ops::detail::nvfp4_cublas_write(*int8, in, stream); }
        ops::detail::nvfp4_cublas_multiply(*int8, in, out, *workspace, stream);
        timing_mark("int8_project");
    }

    // The attention sublayer's output y (FP32 [T][H]) into the residual: the ablation, the post
    // norm, and the MLP's normalized input. The rows start at row `row` of the pass.
    void attention_tail(const LayerPlan& p, float* h, const float* y, int t,
                        __nv_bfloat16* mlp_x, int row = 0) {
        kernels::TailArgs a;
        a.h         = h;
        a.y         = y;
        a.hidden    = hidden;
        a.tokens    = t;
        a.lora           = p.attention_lora;
        a.lora.sequences = sequences_from(row);
        a.direction = p.attention_direction;
        a.strength  = p.attention_strength;
        a.post_norm = p.post_attention_norm;
        a.post_eps  = post_eps;
        a.next_norm = p.ffn_norm;
        a.next_eps  = eps;
        a.next_out  = mlp_x;
        a.y_scale   = attn_tail_scale_;
        kernels::tail(a, stream);
    }

    // Row `row`'s sequence and those after it (null: none staged).
    [[nodiscard]] const std::int32_t* sequences_from(int row) const {
        const auto* first = static_cast<const std::int32_t*>(d_sequences.p);
        return first == nullptr ? nullptr : first + row;
    }

    // Whether some prompt pass of first..last rows multiplies block projection w by BF16 rows
    // through cuBLAS. Where fast_prefill gives the pass an int8 form of the matrix, that form goes
    // first, and fast_prefill_int8_cores takes such passes to the int8 tensor cores.
    [[nodiscard]] bool exact_rows(const ops::SingleProjectionWeight& w, int first, int last) const {
        return cublas_slabs && !(options.fast_prefill_int8_cores && takes_nvfp4_int8(w)) &&
               takes_exact_cublas(w, first, last);
    }

    // The same for the gate and up matrix, which mlp_middle takes by slabs of rows.
    [[nodiscard]] bool exact_middle(const JointProjection& w, int first, int last) const {
        return w.parts.size() == 1 && width % 128 == 0 && exact_rows(w.parts.front(), first, last);
    }

    // The gate rows a pass of t rows takes at a time there, with as many up rows: whole 128-row
    // tiles in the plane of kMlpRows tokens.
    [[nodiscard]] int exact_slab(int t) const {
        const auto rows = std::int64_t(std::min(t, kMlpRows)) * width / t / 128 * 128;
        return std::clamp(int(rows), 128, width);
    }

    // The MLP's middle rows of rows mlp_x into `mid`, BF16 [T][width] for the down product: its
    // [gate; up] product in planes of kMlpRows tokens and SwiGLU.
    void mlp_middle(const LayerPlan& p, const __nv_bfloat16* mlp_x, int t, Int8Matrix& int8,
                    __nv_bfloat16* mid, bool gemv_order) {
        auto scope     = workspace->scope();
        const int rows = std::min(t, kMlpRows);
        auto* gate_up  = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(rows) * 2 * width * 4).data);
        const Tensor in(const_cast<__nv_bfloat16*>(mlp_x), DType::BF16, {hidden, t});
        const int slab = exact_slab(t);
        // NINFER_MUSE_VOLTA_PREFILL: on an sm_70 card a wide pass of the single stacked [gate; up]
        // matrix runs the fused QPN-K64 SwiGLU (volta/nvfp4_prefill.h) over FP16 staging rows at
        // once, instead of the slab exact route below; the FP16 result reaches `mid` through the
        // same FP32 plane kernels::swiglu's callers read. Narrow rows, a split gate_up and every
        // other route keep theirs.
        if (volta_route_ok() && !int8 && !gemv_order && t >= 16 &&
            p.gate_up.parts.size() == 1 && !p.gate_up.parts.front().scaled_hadamard.input &&
            width % 128 == 0) {
            const Weight& w = p.gate_up.parts.front().weight;
            if (const volta::VoltaNvfp4Matrix* mat = volta_matrix(w);
                mat != nullptr && mat->n == 2 * width && mat->k == hidden) {
                half* x_f16 = static_cast<half*>(
                    volta_stage(volta_x_f16, std::size_t(t) * hidden * sizeof(half)));
                timing_begin();
                volta::volta_prefill_bf16_to_fp16(mlp_x, x_f16, std::int64_t(t) * hidden, stream);
                if (volta_plain_mlp_) {
                    // NINFER_MUSE_VOLTA_PLAIN_MLP: the plain GEMM into the stacked [gate; up]
                    // FP16 product (gate rows first, up rows next), then the element-wise
                    // SwiGLU epilogue (volta/prefill_glue.h) writing `mid`'s BF16 rows
                    // directly -- no FP32 plane, no inv_sh. The fused path below stays the
                    // default; the GEMM segment keeps the fused branch's "mlp_gemm_only" mark
                    // so the two routes compare, the tail carries "volta_mlp_plain".
                    half* gu = static_cast<half*>(
                        volta_stage(volta_out_f16, std::size_t(t) * 2 * width * sizeof(half)));
                    timing_begin();
                    volta::volta_nvfp4_prefill_gemm(x_f16, *mat, gu, t, stream);
                    timing_mark("mlp_gemm_only");
                    volta::volta_prefill_swiglu_f16(gu, mid, std::int64_t(t), width, stream);
                    timing_mark("volta_mlp_plain");
                    return;
                }
                half* h_out = static_cast<half*>(
                    volta_stage(volta_out_f16, std::size_t(t) * width * sizeof(half)));
                float* inv_sh = static_cast<float*>(
                    volta_stage(volta_inv_sh, std::size_t(t) * sizeof(float)));
                timing_begin();
                volta::volta_nvfp4_prefill_swiglu(x_f16, *mat, h_out, inv_sh, t, stream);
                timing_mark("mlp_gemm_only");
                float* staged = static_cast<float*>(
                    volta_stage(volta_out_f32, std::size_t(t) * width * sizeof(float)));
                volta::volta_prefill_f16_to_f32(h_out, staged, std::int64_t(t) * width, stream);
                kernels::f32_to_bf16(staged, mid, std::int64_t(t) * width, stream);
                timing_mark("volta_mlp");
                return;
            }
        }
        if (!int8 && !gemv_order && exact_middle(p.gate_up, t, t) &&
            ops::detail::nvfp4_cublas_exact_fits(*workspace, slab, hidden)) {
            // Every token against a slab of gate rows and the same up rows: a plane of tokens would
            // widen the whole matrix again.
            const Weight& w = p.gate_up.parts.front().weight;
            for (int row = 0; row < width; row += slab) {
                const int n = std::min(slab, width - row);
                ops::detail::nvfp4_cublas_exact(in, w, row, n, gate_up, DType::FP32, 2 * n,
                                                *workspace, stream);
                ops::detail::nvfp4_cublas_exact(in, w, width + row, n, gate_up + n, DType::FP32,
                                                2 * n, *workspace, stream);
                kernels::swiglu(gate_up, t, n, mid + row, width, stream);
            }
            return;
        }
        if (int8 && !int8->written) { // by every row, not by the first plane's
            ops::detail::nvfp4_cublas_write(*int8, in, stream);
        }
        for (int at = 0; at < t; at += kMlpRows) {
            const int n = std::min(kMlpRows, t - at);
            project(mlp_x + std::int64_t(at) * hidden, p.gate_up, int8, gate_up, n, gemv_order);
            kernels::swiglu(gate_up, n, width, mid + std::int64_t(at) * width, width, stream);
        }
    }

    // The MLP's output y of rows [row, row + t) of the pass into their residual h, and block
    // `li + 1`'s normalized input (`next_out`), or after the last block the final-normed rows
    // (into `final_f32` too, when the drafter reads them).
    void mlp_tail(std::size_t li, float* h, const float* y, int t, __nv_bfloat16* next_out,
                  float* final_f32, int row = 0) {
        const LayerPlan& p = layers[li];
        const bool last    = li + 1 == layers.size();
        kernels::TailArgs a;
        a.h         = h;
        a.y         = y;
        a.hidden    = hidden;
        a.tokens    = t;
        a.lora           = p.mlp_lora;
        a.lora.sequences = sequences_from(row);
        a.direction = p.mlp_direction;
        a.strength  = p.mlp_strength;
        a.post_norm = p.post_ffn_norm;
        a.post_eps  = post_eps;
        a.next_norm = last ? final_norm : layers[li + 1].input_norm;
        a.next_eps  = eps;
        a.next_out  = next_out;
        a.next_f32  = last ? final_f32 : nullptr;
        kernels::tail(a, stream);
    }

    // Takes back run `index` of the MLP exchange under way, if any, into its rows' residual and
    // next input.
    void settle_run(std::size_t index) {
        if (piped.block < 0) { return; }
        timing_begin();
        const RowRun& run     = piped.runs[index];
        const std::int64_t at = std::int64_t(run.row) * hidden;
        loop_begin();
        team->take_back(rank, index);
        loop_mark("take_back");
        mlp_tail(std::size_t(piped.block), piped.h + at, piped.y + at, run.rows, piped.x + at,
                 piped.final_f32 == nullptr ? nullptr : piped.final_f32 + at, run.row);
        timing_mark("settle_run");
    }

    // Every run of it.
    void settle() {
        if (piped.block < 0) { return; }
        for (std::size_t i = 0; i < piped.runs.size(); ++i) { settle_run(i); }
        piped.block = -1;
    }

    // Sends run `index` of the partial off on the side streams.
    void cross_run(std::size_t index, std::size_t contributors) {
        const RowRun& run     = piped.runs[index];
        const std::int64_t at = std::int64_t(run.row) * hidden;
        timing_begin();
        team->exchange_piece(rank, {.index = index, .offset = at}, piped.y + at,
                             std::int64_t(run.rows) * hidden, contributors, partials,
                             index + 1 == piped.runs.size());
        timing_mark("exchange_piece");
    }

    // The o-projection of run `index`'s gated attention rows (`gated`: the pass's; null past the KV
    // heads), sent off.
    void cross_attention(const LayerPlan& p, const __nv_bfloat16* gated, std::size_t index,
                         Int8Matrix& int8) {
        const RowRun& run = piped.runs[index];
        if (gated != nullptr) {
            project(gated + std::int64_t(run.row) * query_heads * head_dim, p.output, int8,
                    team->partial(rank) + std::int64_t(run.row) * hidden, run.rows);
        }
        cross_run(index, attending);
    }

    // A block's rest in runs of rows, from the attention's exchange up to the MLP's. The first
    // run's rows write the matrices' int8 forms for the others too.
    void piped_rest(std::size_t li, __nv_bfloat16* mlp_x) {
        const LayerPlan& p = layers[li];
        auto matrices      = workspace->scope();
        auto gate_up       = int8_matrix(p.gate_up);
        auto down          = int8_matrix(p.down);
        for (std::size_t i = 0; i < piped.runs.size(); ++i) {
            const RowRun& run     = piped.runs[i];
            const std::int64_t at = std::int64_t(run.row) * hidden;
            if (timing_enabled_) {
                const auto s0 = std::chrono::steady_clock::now();
                team->take_back(rank, i);
                const auto s1 = std::chrono::steady_clock::now();
                attention_tail(p, piped.h + at, piped.y + at, run.rows, mlp_x + at, run.row);
                const auto s2 = std::chrono::steady_clock::now();
                {
                    auto scope = workspace->scope();
                    auto* mid  = static_cast<__nv_bfloat16*>(
                        workspace->alloc_bytes(std::size_t(run.rows) * width * 2).data);
                    mlp_middle(p, mlp_x + at, run.rows, gate_up, mid, false);
                    const auto s3 = std::chrono::steady_clock::now();
                    project(mid, p.down, down, team->partial(rank) + at, run.rows);
                    const auto s4 = std::chrono::steady_clock::now();
                    if (li % 13 == 0) {
                        auto us = [](auto a, auto b) {
                            return std::chrono::duration<double, std::micro>(
                                b - a).count();
                        };
                        fprintf(stderr,
                                "[muse-timing] piped_rest li=%zu i=%zu rows=%d take_back %.0f us "
                                "tail %.0f us mlp %.0f us down %.0f us\n",
                                li, i, run.rows, us(s0, s1), us(s1, s2), us(s2, s3), us(s3, s4));
                    }
                }
                if (li % 13 == 0) {
                    const auto c0 = std::chrono::steady_clock::now();
                    cross_run(i, team->ranks());
                    fprintf(stderr, "[muse-timing] piped_rest li=%zu i=%zu cross_run %.0f us\n",
                            li, i, std::chrono::duration<double, std::micro>(
                                     std::chrono::steady_clock::now() - c0).count());
                } else {
                    cross_run(i, team->ranks());
                }
            } else {
                team->take_back(rank, i);
                attention_tail(p, piped.h + at, piped.y + at, run.rows, mlp_x + at, run.row);
                {
                    auto scope = workspace->scope();
                    auto* mid  = static_cast<__nv_bfloat16*>(
                        workspace->alloc_bytes(std::size_t(run.rows) * width * 2).data);
                    mlp_middle(p, mlp_x + at, run.rows, gate_up, mid, false);
                    project(mid, p.down, down, team->partial(rank) + at, run.rows);
                }
                cross_run(i, team->ranks());
            }
        }
        piped.block = std::ptrdiff_t(li);
    }

    // The o-projection of the gated attention rows (BF16 [T][Hq D]) and the block's rest: the MLP
    // and the next block's input (x; after the last block the final-normed rows, and into
    // final_f32 when the drafter reads them). A rank past the KV heads has no rows (`gated` null)
    // and adds nothing to the sum of the attending ranks' partials.
    void block_rest(std::size_t li, float* h, const __nv_bfloat16* gated, int t, __nv_bfloat16* x,
                    __nv_bfloat16* mlp_x, float* final_f32, bool gemv_order = false) {
        const LayerPlan& p = layers[li];
        {
            auto scope  = workspace->scope();
            auto output = kv_heads > 0 ? int8_matrix(p.output) : Int8Matrix{};
            auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
            if (team != nullptr) {
                if (kv_heads > 0) { project(gated, p.output, output, team->partial(rank), t); }
                timing_begin();
                team->exchange(rank, y, std::int64_t(t) * hidden, attending, partials);
                timing_mark("exchange");
            } else {
                project(gated, p.output, output, y, t, gemv_order);
            }
            timing_begin();
            attention_tail(p, h, y, t, mlp_x);
            timing_mark("attn_tail");
        }
        auto scope = workspace->scope();
        auto* mid =
            static_cast<__nv_bfloat16*>(workspace->alloc_bytes(std::size_t(t) * width * 2).data);
        {
            auto matrix  = workspace->scope();
            auto gate_up = int8_matrix(p.gate_up);
            mlp_middle(p, mlp_x, t, gate_up, mid, gemv_order);
        }
        auto down = int8_matrix(p.down);
        auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        if (team != nullptr) {
            // Every rank's partial of its run of the middle rows, summed in FP32 into y.
            project(mid, p.down, down, team->partial(rank), t);
            timing_begin();
            team->exchange(rank, y, std::int64_t(t) * hidden, team->ranks(), partials);
            timing_mark("exchange");
        } else {
            project(mid, p.down, down, y, t, gemv_order);
        }
        timing_begin();
        mlp_tail(li, h, y, t, x, final_f32);
        timing_mark("mlp_tail");
    }

    // The head of `rows` final-normed rows x into logits_bf16 columns [first, first + rows), on
    // rank 0: with a divided head every rank calls it and sends rank 0 its rows' capped logits.
    void head_logits(const __nv_bfloat16* rows_x, int rows, int first, bool gemv_order = false) {
        if (head_rows == 0) { return; }
        for (int at = 0; at < rows; at += kHeadRows) {
            const int n = std::min(kHeadRows, rows - at);
            auto scope  = workspace->scope();
            auto* plane =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * head_rows * 4).data);
            const std::size_t bytes = std::size_t(n) * head_valid * sizeof(__nv_bfloat16);
            auto* out               = static_cast<__nv_bfloat16*>(
                root() ? static_cast<void*>(static_cast<__nv_bfloat16*>(logits_bf16.p) +
                                            std::int64_t(first + at) * vocab)
                       : workspace->alloc_bytes(bytes).data);
            // NINFER_MUSE_VOLTA_PREFILL: on an sm_70 card a wide pass over this rank's head
            // shard runs the QPN-K64 LM head (volta/nvfp4_lm_head.h): it
            // folds the weight divisor, the output multiplier and the tanh softcap into its
            // HMMA kernels and writes the capped FP32 [n][head_valid] plane directly, which the
            // BF16 conversion below turns into `out`. The rows carry no prescale (inv_sx = 1),
            // as the BF16->FP16 staging is exact; the host chunks T > 16 into <= 16-token
            // launches itself, so only one chunk's raw FP16 logits are staged. Divided heads,
            // gemv order and every other route keep project + softcap.
            // The kernel works on this rank's shard alone (`valid_vocab` = head_valid, no
            // absolute column offset), so any fully valid shard takes it; the FP32 plane
            // lands densely in a workspace segment and, on a divided root rank, is copied
            // row by row into `out` at the vocab pitch before gather_logits collects peers.
            if (volta_route_ok() && n >= 16 && !gemv_order && cap > 0.0f &&
                head_valid == head_rows && !head.scaled_hadamard.input) {
                if (const volta::VoltaNvfp4Matrix* mat = volta_matrix(head.weight)) {
                    half* x_f16 = static_cast<half*>(
                        volta_stage(volta_x_f16, std::size_t(n) * hidden * sizeof(half)));
                    timing_begin();
                    volta::volta_prefill_bf16_to_fp16(rows_x + std::int64_t(at) * hidden, x_f16,
                                                      std::int64_t(n) * hidden, stream);
                    float* inv_sx = static_cast<float*>(volta_stage(volta_inv_sh, std::size_t(n) * 4));
                    std::array<float, kHeadRows> ones{};
                    std::fill(ones.begin(), ones.begin() + n, 1.0f);
                    CUDA_CHECK(cudaMemcpyAsync(inv_sx, ones.data(), std::size_t(n) * 4,
                                               cudaMemcpyHostToDevice, stream));
                    half* raw = static_cast<half*>(volta_stage(
                        volta_out_f16, std::size_t(16) * head_rows * sizeof(half)));
                    volta::nvfp4_lm_head_softcap(x_f16, inv_sx, *mat, head_valid, multiplier, cap,
                                                 n, plane, nullptr, raw,
                                                 std::size_t(16) * head_rows * sizeof(half), stream);
                    if (root() && model.head_divided()) {
                        auto* seg = static_cast<__nv_bfloat16*>(
                            workspace->alloc_bytes(bytes).data);
                        kernels::f32_to_bf16(plane, seg, std::int64_t(n) * head_valid, stream);
                        CUDA_CHECK(cudaMemcpy2DAsync(
                            out, std::size_t(vocab) * sizeof(__nv_bfloat16), seg,
                            std::size_t(head_valid) * sizeof(__nv_bfloat16),
                            std::size_t(head_valid) * sizeof(__nv_bfloat16), std::size_t(n),
                            cudaMemcpyDeviceToDevice, stream));
                    } else {
                        kernels::f32_to_bf16(plane, out, std::int64_t(n) * head_valid, stream);
                    }
                    timing_mark("volta_head");
                } else {
                    project(rows_x + std::int64_t(at) * hidden, head, plane, n, gemv_order);
                    kernels::softcap(plane, head_rows, head_valid, n, multiplier, cap, out,
                                     root() ? vocab : head_valid, stream);
                }
            } else {
                project(rows_x + std::int64_t(at) * hidden, head, plane, n, gemv_order);
                kernels::softcap(plane, head_rows, head_valid, n, multiplier, cap, out,
                                 root() ? vocab : head_valid, stream);
            }
            if (model.head_divided()) { gather_logits(out, n, root() ? 0 : bytes); }
        }
    }

    // `n` columns of every other rank's capped logits (`bytes` at `out`, column after column)
    // beside rank 0's own rows in the columns at its `out`.
    void gather_logits(__nv_bfloat16* out, int n, std::size_t bytes) {
        // A rank's scored rows; padding rows cross nowhere.
        const auto valid = [&](std::size_t r) {
            const auto end = std::min<std::uint64_t>(model.share(r).head_end, std::uint64_t(vocab));
            return std::size_t(end - std::min<std::uint64_t>(model.share(r).head_begin, end));
        };
        std::vector<void*> into(team->ranks());
        for (std::size_t r = 1; root() && r < into.size(); ++r) {
            into[r] = workspace->alloc_bytes(std::max<std::size_t>(n * valid(r) * 2, 1)).data;
        }
        team->gather(rank, out, bytes, into);
        for (std::size_t r = 1; root() && r < into.size(); ++r) {
            const std::size_t row = valid(r) * sizeof(__nv_bfloat16);
            if (row == 0) { continue; }
            CUDA_CHECK(cudaMemcpy2DAsync(out + model.share(r).head_begin,
                                         std::size_t(vocab) * sizeof(__nv_bfloat16), into[r], row,
                                         row, std::size_t(n), cudaMemcpyDeviceToDevice, stream));
        }
    }

    // ---- Prompt chunks ----------------------------------------------------------------------------

    // One sequence's rows in a prompt pass: its first position, its first row and its rows in the
    // pass, the logit rows its last rows leave, and (set by pass()) its full-attention slots and
    // where its rows of the full-attention mask begin, in halves.
    struct PassPiece {
        std::uint32_t sequence = 0;
        std::uint32_t first    = 0;
        int row                = 0;
        int t                  = 0;
        int logit_rows         = 0;
        int full_slots         = 0;
        std::size_t mask_at    = 0;
        std::uint32_t state_at = 0;
    };

    // With `branches` (forward_branches): the chunk is those branches' tokens one after another,
    // each continuing the sequence at its position, and `logit_rows` is their count. With `shared`
    // (forward_prompt_branches) the chunk's first `shared` tokens continue the sequence ahead of
    // the branches, which continue it from there; the sequence keeps those rows and stops there.
    // With `score` (score()) every row's logits go there, and `logit_rows` is zero.
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const std::uint32_t> branches = {},
                 std::uint32_t shared = 0, std::uint32_t state_at = 0,
                 const ScoreRows* score = nullptr) {
        const int t = int(tokens.size());
        if (sequence >= options.sequences || t <= 0 || std::uint32_t(t) > options.prefill_chunk ||
            logit_rows > std::min<std::uint32_t>(t, kMaxLogitRows) ||
            (logit_rows == 0 && !branches.empty())) {
            throw std::invalid_argument("muse_glimmer forward: invalid call");
        }
        if (!branches.empty() &&
            (logit_rows != branches.size() || shared >= std::uint32_t(t) ||
             std::accumulate(branches.begin(), branches.end(), std::uint64_t{0}) !=
                 std::uint64_t(t) - shared ||
             std::find(branches.begin(), branches.end(), 0U) != branches.end())) {
            throw std::invalid_argument("muse_glimmer forward_branches: invalid branches");
        }
        std::vector<PassPiece> pieces{PassPiece{.sequence   = sequence,
                                                .first      = positions[sequence],
                                                .t          = t,
                                                .logit_rows = int(logit_rows),
                                                .state_at   = state_at}};
        if (timing_enabled_) {
            if (chunk_start_ == nullptr) {
                CUDA_CHECK(cudaEventCreate(&chunk_start_));
                CUDA_CHECK(cudaEventCreate(&chunk_end_));
            }
            CUDA_CHECK(cudaEventRecord(chunk_start_, stream));
        }
        const auto host_t0 = std::chrono::steady_clock::now();
        pass(pieces, tokens, branches, shared, score);
        if (timing_enabled_) {
            fprintf(stderr, "[muse-timing] chunk t=%d host_wall %.1f ms\n", t,
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - host_t0).count());
        }
        if (timing_enabled_) {
            CUDA_CHECK(cudaEventRecord(chunk_end_, stream));
            CUDA_CHECK(cudaEventSynchronize(chunk_end_));
            float ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&ms, chunk_start_, chunk_end_));
            fprintf(stderr, "[muse-timing] chunk t=%d total %.1f ms\n", t, double(ms));
        }
        timing_flush(t);
    }

    void forward_pieces(std::span<const PromptPiece> in) {
        if (in.empty() || in.size() > options.sequences) {
            throw std::invalid_argument("muse_glimmer forward_pieces: invalid call");
        }
        std::vector<PassPiece> pieces;
        std::vector<std::int32_t> tokens;
        std::vector<char> seen(options.sequences, 0);
        for (const PromptPiece& piece : in) {
            if (piece.sequence >= options.sequences || seen[piece.sequence] != 0 ||
                piece.tokens.empty()) {
                throw std::invalid_argument("muse_glimmer forward_pieces: invalid piece");
            }
            seen[piece.sequence] = 1;
            pieces.push_back(PassPiece{.sequence   = piece.sequence,
                                       .first      = positions[piece.sequence],
                                       .row        = int(tokens.size()),
                                       .t          = int(piece.tokens.size()),
                                       .logit_rows = piece.logits ? 1 : 0});
            tokens.insert(tokens.end(), piece.tokens.begin(), piece.tokens.end());
        }
        if (tokens.size() > options.prefill_chunk) {
            throw std::invalid_argument("muse_glimmer forward_pieces: more tokens than a prompt "
                                        "chunk");
        }
        pass(pieces, tokens, {}, 0);
    }

    // Executor::score: a prompt's own chunks, whose width --fast-prefill goes by. A rank past 0
    // runs the same chunks and reads no logits. A chunk before the first row read only extends the
    // context.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take) {
        static const LogitRows none = [](std::size_t, const Tensor&) {};
        const ScoreRows rows{.take = root() ? &take : &none, .first = first_row};
        // Ridge fill: only a long stretch of uncached prompt tokens, and only up to
        // 64 tokens before the tail that runs every layer.
        const int cached = int(positions[sequence]);
        const int end    = cached + int(tokens.size());
        fill_until_      = 0;
        if (ridge_enabled_ && end - cached >= std::max(ridge_min_new_, ridge_tail_ + 1024)) {
            fill_until_ = (end - ridge_tail_) / 64 * 64;
        }
        for (std::size_t at = 0; at < tokens.size(); at += options.prefill_chunk) {
            const auto part = tokens.subspan(
                at, std::min<std::size_t>(options.prefill_chunk, tokens.size() - at));
            const ScoreRows own = rows.from(at);
            forward(sequence, part, 0, {}, 0, 0, own.before(part.size()) ? &own : nullptr);
        }
        fill_until_ = 0;
    }

    // The first `rows` logit rows.
    [[nodiscard]] Tensor row_logits(std::size_t rows) const {
        return Tensor(logits_bf16.p, DType::BF16, {vocab, static_cast<std::int32_t>(rows)});
    }

    // The attention windows of a pass's masks (gguf::flash_attention_windows), each piece's at
    // twice its first row: the sliding ring's and the full-attention prefix's.
    struct Windows {
        int* ring = nullptr;
        int* full = nullptr;
    };

    Windows attention_windows(std::span<const PassPiece> pieces, int t, const __half* mask_ring,
                              const __half* mask_full) {
        Windows w;
        w.ring = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        if (mask_full != nullptr) {
            w.full = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        }
        for (const PassPiece& pc : pieces) {
            gguf::flash_attention_windows(head_dim, mask_ring + std::size_t(pc.row) * prefill_ring,
                                          prefill_ring, pc.t, prefill_ring,
                                          w.ring + 2 * std::size_t(pc.row), stream);
            if (mask_full == nullptr) { continue; }
            gguf::flash_attention_windows(head_dim, mask_full + pc.mask_at, pc.full_slots, pc.t,
                                          pc.full_slots, w.full + 2 * std::size_t(pc.row), stream);
        }
        return w;
    }

    // A prompt piece's rows over its sequence's sealed cache: the rows it keeps in one call, then
    // each branch's in its own, which continues the sequence from them. `out` is null in a pass
    // that stores its rows alone.
    void sealed_piece(const LayerPlan& p, const PassPiece& pc, float* q, __half* k, __half* v,
                      const std::int32_t* d_pos, std::span<const std::uint32_t> branches,
                      std::uint32_t shared, __nv_bfloat16* out) {
        const auto run = [&](int row, int call_width, bool branch) {
            if (call_width == 0) { return; }
            auto call      = sealed_call(q + std::int64_t(row) * query_heads * head_dim,
                                         k + std::int64_t(row) * kv_heads * head_dim,
                                         v + std::int64_t(row) * kv_heads * head_dim, call_width, 1);
            call.positions = d_pos + row;
            call.sequences = static_cast<const std::int32_t*>(d_identity.p) + pc.sequence;
            call.branch    = branch;
            call.out = out == nullptr ? nullptr : out + std::int64_t(row) * query_heads * head_dim;
            const auto layer = sealed_layer(p);
            sealed.attend(layer, call, *workspace, stream);
            if (!branch && call_width <= kPagedKVPageSize) {
                const std::uint32_t first = pc.first + std::uint32_t(row);
                sealed.seal({&layer, 1}, pc.sequence, first, first + std::uint32_t(call_width),
                            stream);
            }
        };
        int row = branches.empty() ? pc.t : int(shared);
        run(0, row, false);
        for (const std::uint32_t branch_width : branches) {
            run(row, int(branch_width), true);
            row += int(branch_width);
        }
    }

    // Block `li` of a prompt pass over the rows of `pieces` (t in all, at h and x), with the masks
    // and positions pass() staged for them: its keys, values and attention piece by piece, then
    // the rest over every row, and the drafter's taps of rows [tap_first, tap_first + tap_rows).
    // False when it was a last full block that only wrote its keys and values (`kv_only`, no
    // logits, and no drafter tap of its output).
    bool run_block(std::size_t li, std::span<const PassPiece> pieces, int t, float* h,
                   __nv_bfloat16* x, __nv_bfloat16* mlp_x, float* final_f32, __half* mask_ring,
                   __half* mask_full, const Windows& windows, int widest,
                   const std::int32_t* d_pos, bool kv_only, bool last_tap,
                   std::span<const std::uint32_t> branches, std::uint32_t shared, int tap_first,
                   int tap_rows) {
        const bool branching            = !branches.empty();
        const int q_floats              = query_heads * head_dim;
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * head_dim;
        const LayerPlan& p = layers[li];
        if (kv_heads == 0) {
            // A rank past the KV heads: the block's rest, where the attending ranks run it.
            if (kv_only && p.full && li + 1 == layers.size() && !last_tap) { return false; }
            if (piped.runs.empty()) {
                block_rest(li, h, nullptr, t, x, mlp_x, final_f32);
            } else {
                Int8Matrix none;
                for (std::size_t i = 0; i < piped.runs.size(); ++i) {
                    settle_run(i);
                    timing_begin();
                    cross_attention(p, nullptr, i, none);
                    timing_mark("cross_attn");
                }
                const auto pr_t0 = std::chrono::steady_clock::now();
            loop_begin();
            piped_rest(li, mlp_x);
            loop_mark("piped_rest_total");
            if (timing_enabled_) {
                fprintf(stderr, "[muse-timing] piped_rest host_wall %.1f ms\n",
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pr_t0).count());
            }
            }
            return true;
        }
        auto layer_scope   = workspace->scope();
        auto* qkvg =
            static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * qkvg_rows * 4).data);
        const auto project_run = [&](std::size_t i, Int8Matrix& int8) {
            const RowRun& run = piped.runs[i];
            settle_run(i);
            project(x + std::int64_t(run.row) * hidden, p.qkvg, int8,
                    qkvg + std::int64_t(run.row) * qkvg_rows, run.rows);
        };
        const auto qkvg_matrix = [&] {
            return options.fast_prefill_attention ? int8_matrix(p.qkvg) : Int8Matrix{};
        };
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
        const bool quantized = p.full && kv.quantized();
        const bool seals     = p.full && kv.sealed();
        const bool attends   = !(kv_only && p.full && li + 1 == layers.size() && !last_tap);
        // Runs that attend on their own, so that each one's exchange crosses beside the next's
        // attention.
        const bool runs_attend = !piped.runs.empty() && pieces.size() == 1 && !branching &&
                                 !quantized && !seals && attends;
        if (!runs_attend) {
            auto scope = workspace->scope();
            auto int8  = qkvg_matrix();
            if (piped.runs.empty()) {
                project(x, p.qkvg, int8, qkvg, t);
            } else {
                for (std::size_t i = 0; i < piped.runs.size(); ++i) { project_run(i, int8); }
                piped.block = -1;
            }
        }
        float* attn          = nullptr;
        void* fa_space       = nullptr;
        std::size_t fa_bytes = 0;
        // The gated attention rows, BF16; a sealed block attends into them, then gates in place.
        __nv_bfloat16* gated = nullptr;
        // A sealed block's staged rows.
        __half* sealed_rows = nullptr;
        if (attends) {
            gated = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(t) * q_floats * 2).data);
        }
        if (seals) {
            sealed_rows = static_cast<__half*>(
                workspace->alloc_bytes(std::size_t(t) * 2 * kv_heads * head_dim * sizeof(__half))
                    .data);
        } else if (attends) {
            attn = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
            fa_bytes =
                gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, widest);
            // Pascal's flash attention keeps no stream-k partials: its workspace is empty.
            if (fa_bytes != 0) { fa_space = workspace->alloc_bytes(fa_bytes).data; }
        }
        const auto gate_rows = [&](int row, int rows) {
            kernels::GateArgs g;
            g.attn        = seals ? nullptr : attn + std::int64_t(row) * q_floats;
            g.attn_bf16   = seals ? gated + std::int64_t(row) * q_floats : nullptr;
            g.qkvg        = qkvg + std::int64_t(row) * qkvg_rows;
            g.qkvg_stride = qkvg_rows;
            g.gate        = (query_heads + 2 * kv_heads) * head_dim;
            g.width       = q_floats;
            g.tokens      = rows;
            g.out         = gated + std::int64_t(row) * q_floats;
            timing_begin();
                kernels::gate(g, stream);
                timing_mark("gate");
        };
        bool fmm_gated = false; // the piece's rows already gated by the FMM-2 kernel
        loop_begin();
        for (const PassPiece& pc : pieces) {
            const int first = int(pc.first);
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg + std::int64_t(pc.row) * qkvg_rows;
            qa.tokens      = pc.t;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = d_pos + pc.row;
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q + std::int64_t(pc.row) * q_floats;
            qa.sequence    = int(pc.sequence);
            qa.slots       = branching ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
            // A sliding block attends over the staging ring: the window before the piece first
            // comes over from the sequence's ring, the piece's keys land there, and the window
            // that ends the piece goes back. A full block's keys and values land in the
            // sequence's cache, or a quantized one's in the F16 staging, from which they go into
            // its planes.
            const std::int64_t seq_offset =
                quantized ? 0 : std::int64_t(pc.sequence) * p.seq_stride;
            const __half* full_k = quantized ? static_cast<const __half*>(full_stage_k.p)
                                             : static_cast<const __half*>(p.k.p) + seq_offset;
            const __half* full_v = quantized ? static_cast<const __half*>(full_stage_v.p)
                                             : static_cast<const __half*>(p.v.p) + seq_offset;
            if (seals) {
                const std::int64_t kv_floats = std::int64_t(kv_heads) * head_dim;
                __half* k                    = sealed_rows + std::int64_t(pc.row) * kv_floats;
                __half* v                    = k + std::int64_t(t) * kv_floats;
                qa.k_cache                   = k;
                qa.v_cache                   = v;
                qa.sequence                  = 0;
                qa.head_stride               = head_dim;
                qa.slots                     = static_cast<const std::int32_t*>(d_row_slots.p);
                timing_begin();
                kernels::qkv_post(qa, stream);
                timing_mark("qkv_post");
                timing_begin();
                sealed_piece(p, pc, qa.q_out, k, v, d_pos + pc.row, branches, shared,
                             attends ? gated + std::int64_t(pc.row) * q_floats : nullptr);
                timing_mark("sealed_piece");
                continue;
            }
            kernels::RingCopyArgs keep;
            keep.kv_heads = kv_heads;
            keep.head_dim = head_dim;
            if (!p.full) {
                keep.src_k           = static_cast<const __half*>(p.k.p) + seq_offset;
                keep.src_v           = static_cast<const __half*>(p.v.p) + seq_offset;
                keep.dst_k           = static_cast<__half*>(staging_k.p);
                keep.dst_v           = static_cast<__half*>(staging_v.p);
                keep.src_head_stride = p.head_stride;
                keep.dst_head_stride = stage_stride;
                keep.src_ring        = p.ring;
                keep.dst_ring        = prefill_ring;
                keep.begin           = std::max(0, first - window);
                keep.end             = first;
                timing_begin();
                kernels::ring_copy(keep, stream);
                timing_mark("ring_copy");
                qa.k_cache     = static_cast<__half*>(staging_k.p);
                qa.v_cache     = static_cast<__half*>(staging_v.p);
                qa.sequence    = 0;
                qa.head_stride = stage_stride;
                qa.ring        = prefill_ring;
            } else {
                // full_k and full_v start at the sequence's rows (or the staging's), so the
                // kernel adds no sequence offset.
                qa.k_cache     = const_cast<__half*>(full_k);
                qa.v_cache     = const_cast<__half*>(full_v);
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                qa.head_stride = p.head_stride;
            }
            if (!runs_attend) { timing_begin(); kernels::qkv_post(qa, stream); timing_mark("qkv_post"); }
            if (fmm_prefill_ && p.full) {
                // The F16 rows qkv_post just wrote, into the dense shadow the FMM-2
                // kernels read. qa.k_cache/v_cache address slots by position.
                fmm_adapter::shadow_write(static_cast<const __half*>(qa.k_cache),
                                          static_cast<const __half*>(qa.v_cache), qa.head_stride,
                                          first, pc.t, kv_heads,
                                          static_cast<__half*>(p.fmm_shadow_k.p),
                                          static_cast<__half*>(p.fmm_shadow_v.p), stream);
            }
            if (!runs_attend && p.full && !quantized && (screen_stats(p) || fmm_stats(p))) {
                kernels::PageStatsF16Args stats;
                stats.k_cache     = qa.k_cache;
                stats.seq_stride  = qa.seq_stride;
                stats.head_stride = qa.head_stride;
                stats.positions   = qa.positions;
                stats.sequence    = int(pc.sequence);
                stats.slots       = qa.slots;
                stats.tokens      = qa.tokens;
                stats.heads       = kv_heads;
                stats.pages       = screen_pages(p);
                if (screen_stats(p)) {
                    stats.sum     = static_cast<float*>(p.screen_sum.p);
                    stats.max_abs = static_cast<float*>(p.screen_max.p);
                }
                fill_fmm(stats, p);
                timing_begin();
                    kernels::update_page_stats_f16(stats, stream);
                    timing_mark("page_stats");
                if (fmm_stats(p)) {
                    kernels::PageStatsV16Args vstats;
                    vstats.v_cache     = qa.v_cache;
                    vstats.seq_stride  = qa.seq_stride;
                    vstats.head_stride = qa.head_stride;
                    vstats.positions   = qa.positions;
                    vstats.sequence    = int(pc.sequence);
                    vstats.slots       = qa.slots;
                    vstats.tokens      = qa.tokens;
                    vstats.heads       = kv_heads;
                    vstats.pages       = screen_pages(p);
                    vstats.vmean       = static_cast<float*>(p.fmm_vmean.p);
                    timing_begin();
                    kernels::update_page_vmean_f16(vstats, stream);
                    timing_mark("page_stats");
                }
            }
            if (quantized) {
                // The piece's rows into the planes (slot = position, a branch pass's too), then
                // every row up to the piece's end back into the staging as the planes hold them.
                timing_begin();
                store_rows(p, full_k, full_v, p.head_stride, first, pc.t, first,
                           int(pc.sequence), nullptr, nullptr);
                timing_mark("store_rows");
                if (screen_stats(p) || fmm_stats(p)) {
                    kernels::PageStatsPlaneArgs stats;
                    stats.k_plane  = p.k_plane;
                    stats.positions = d_pos + pc.row;
                    stats.sequence = int(pc.sequence);
                    stats.tokens   = pc.t;
                    stats.heads    = kv_heads;
                    stats.pages    = screen_pages(p);
                    if (screen_stats(p)) {
                        stats.sum     = static_cast<float*>(p.screen_sum.p);
                        stats.max_abs = static_cast<float*>(p.screen_max.p);
                    }
                    fill_fmm(stats, p);
                    timing_begin();
                    kernels::update_page_stats_plane(stats, stream);
                    timing_mark("page_stats_plane");
                    if (fmm_stats(p)) {
                        kernels::PageStatsVPlaneArgs vstats;
                        vstats.v_plane   = p.v_plane;
                        vstats.positions = d_pos + pc.row;
                        vstats.sequence  = int(pc.sequence);
                        vstats.tokens    = pc.t;
                        vstats.heads     = kv_heads;
                        vstats.pages     = screen_pages(p);
                        vstats.vmean     = static_cast<float*>(p.fmm_vmean.p);
                        timing_begin();
                    kernels::update_page_vmean_plane(vstats, stream);
                    timing_mark("page_stats_plane");
                    }
                }
                for (const auto& [plane, dst] :
                     {std::pair{p.k_plane, full_k}, std::pair{p.v_plane, full_v}}) {
                    if (!attends) { break; }
                    kernels::KvLoadArgs load;
                    load.src             = plane;
                    load.sequence        = int(pc.sequence);
                    load.begin           = 0;
                    load.end             = first + pc.t;
                    load.heads           = kv_heads;
                    load.dst             = const_cast<__half*>(dst);
                    load.dst_head_stride = p.head_stride;
                    timing_begin();
                    kernels::kv_load(load, stream);
                    timing_mark("kv_load");
                }
            }
            if (!attends) { continue; }
            float* piece_q = q + std::int64_t(pc.row) * q_floats;
            if (quantized && p.k_plane.rotated) {
                timing_begin();
                ops::kv128::rotate_queries(piece_q, std::int64_t(pc.t) * query_heads, stream);
                timing_mark("rotate_queries");
            }
            gguf::FlashAttentionArgs fa;
            fa.head_dim       = head_dim;
            fa.query_heads    = query_heads;
            fa.kv_heads       = kv_heads;
            fa.tokens         = pc.t;
            fa.q              = piece_q;
            fa.q_token_stride = q_floats;
            fa.k = p.full ? full_k : static_cast<const __half*>(staging_k.p);
            fa.v = p.full ? full_v : static_cast<const __half*>(staging_v.p);
            fa.row_bytes  = std::int64_t(head_dim) * 2;
            fa.head_bytes = (p.full ? p.head_stride : stage_stride) * 2;
            fa.slots      = p.full ? pc.full_slots : prefill_ring;
            fa.mask       = p.full ? mask_full + pc.mask_at
                                   : mask_ring + std::size_t(pc.row) * prefill_ring;
            fa.first_position = first;
            fa.window         = p.full ? 0 : window;
            fa.mask_row_halves = fa.slots;
            fa.windows = (p.full ? windows.full : windows.ring) + 2 * std::size_t(pc.row);
            fa.out     = attn + std::int64_t(pc.row) * q_floats;
            fa.scale   = 1.0f / std::sqrt(float(head_dim));
            if (runs_attend) {
                const int tile = gguf::flash_attention_tile_rows(head_dim);
                auto scope     = workspace->scope();
                auto int8      = qkvg_matrix();
                auto output    = int8_matrix(p.output);
                for (std::size_t i = 0; i < piped.runs.size(); ++i) {
                    const auto [row, rows] = piped.runs[i];
                    project_run(i, int8);
                    auto run_qa      = qa;
                    run_qa.qkvg      = qa.qkvg + std::int64_t(row) * qkvg_rows;
                    run_qa.q_out     = qa.q_out + std::int64_t(row) * q_floats;
                    run_qa.positions = qa.positions + row;
                    run_qa.tokens    = rows;
                    timing_begin();
                    kernels::qkv_post(run_qa, stream);
                    timing_mark("qkv_post");
                    if (p.full && (screen_stats(p) || fmm_stats(p))) {
                        kernels::PageStatsF16Args stats;
                        stats.k_cache     = run_qa.k_cache;
                        stats.seq_stride  = run_qa.seq_stride;
                        stats.head_stride = run_qa.head_stride;
                        stats.positions   = run_qa.positions;
                        stats.sequence    = int(pc.sequence);
                        stats.slots       = run_qa.slots;
                        stats.tokens      = rows;
                        stats.heads       = kv_heads;
                        stats.pages       = screen_pages(p);
                        if (screen_stats(p)) {
                            stats.sum     = static_cast<float*>(p.screen_sum.p);
                            stats.max_abs = static_cast<float*>(p.screen_max.p);
                        }
                        fill_fmm(stats, p);
                        timing_begin();
                    kernels::update_page_stats_f16(stats, stream);
                    timing_mark("page_stats");
                        if (fmm_stats(p)) {
                            kernels::PageStatsV16Args vstats;
                            vstats.v_cache     = run_qa.v_cache;
                            vstats.seq_stride  = run_qa.seq_stride;
                            vstats.head_stride = run_qa.head_stride;
                            vstats.positions   = run_qa.positions;
                            vstats.sequence    = int(pc.sequence);
                            vstats.slots       = run_qa.slots;
                            vstats.tokens      = rows;
                            vstats.heads       = kv_heads;
                            vstats.pages       = screen_pages(p);
                            vstats.vmean       = static_cast<float*>(p.fmm_vmean.p);
                            timing_begin();
                    kernels::update_page_vmean_f16(vstats, stream);
                    timing_mark("page_stats");
                        }
                    }
                    auto run_fa           = fa;
                    run_fa.q              = fa.q + std::int64_t(row) * q_floats;
                    run_fa.out            = fa.out + std::int64_t(row) * q_floats;
                    run_fa.mask           = static_cast<const __half*>(fa.mask) +
                                            std::int64_t(row) * fa.mask_row_halves;
                    run_fa.windows        = fa.windows + 2 * std::int64_t(row / tile);
                    run_fa.first_position = first + row;
                    run_fa.tokens         = rows;
                    timing_begin();
                    gguf::flash_attention(run_fa, fa_space, fa_bytes, stream);
                    timing_mark("attn_fa");
                    gate_rows(row, rows);
                    timing_begin();
                    cross_attention(p, gated, i, output);
                    timing_mark("cross_attn");
                }
                piped.block = -1;
            } else if (fmm_prefill_ && p.full && pieces.size() == 1 && !branching &&
                       pc.sequence == 0 && first >= fmm_adapter::kMinActivatePos) {
                timing_begin();
                fmm_gated = fmm_attend_piece(li, p, pc, first, piece_q,
                                             qkvg + std::int64_t(pc.row) * qkvg_rows,
                                             gated + std::int64_t(pc.row) * q_floats,
                                             d_pos + pc.row);
                timing_mark("fmm_attend");
                if (!fmm_gated) { timing_begin();
                gguf::flash_attention(fa, fa_space, fa_bytes, stream);
                timing_mark("attn_fa"); }
            } else {
                timing_begin();
                gguf::flash_attention(fa, fa_space, fa_bytes, stream);
                timing_mark("attn_fa");
            }
            // The window that ends the sequence's rows of the piece goes back: all of them, or a
            // branch pass's shared rows (the branches' rows lie past them, later in the ring).
            const int kept = first + (branching ? int(shared) : pc.t);
            if (!p.full && kept > first) {
                kernels::RingCopyArgs back = keep;
                std::swap(back.src_head_stride, back.dst_head_stride);
                std::swap(back.src_ring, back.dst_ring);
                back.src_k = static_cast<const __half*>(staging_k.p);
                back.src_v = static_cast<const __half*>(staging_v.p);
                back.dst_k = static_cast<__half*>(p.k.p) + seq_offset;
                back.dst_v = static_cast<__half*>(p.v.p) + seq_offset;
                back.begin = std::max(0, kept - window);
                back.end   = kept;
                timing_begin();
                kernels::ring_copy(back, stream);
                timing_mark("ring_copy");
            }
        }
        loop_mark("piece_loop");
        ridge_capture_qkvg(int(li), qkvg, t);
        if (!attends) { return false; }
        if (!runs_attend && !fmm_gated) { gate_rows(0, t); }
        const int tap = spine ? spine_tap_after[li] : -1;
        if (piped.runs.empty()) {
            loop_begin();
            block_rest(li, h, gated, t, x, mlp_x, final_f32);
            loop_mark("block_rest_total");
        } else {
            if (!runs_attend) {
                auto scope  = workspace->scope();
                auto output = int8_matrix(p.output);
                for (std::size_t i = 0; i < piped.runs.size(); ++i) {
                    timing_begin();
                    cross_attention(p, gated, i, output);
                    timing_mark("cross_attn");
                }
            }
            const auto pr_t0 = std::chrono::steady_clock::now();
            loop_begin();
            piped_rest(li, mlp_x);
            loop_mark("piped_rest_total");
            if (timing_enabled_) {
                fprintf(stderr, "[muse-timing] piped_rest host_wall %.1f ms\n",
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - pr_t0).count());
            }
            // The drafter reads the residual after this block, whole.
            if (tap >= 0 && tap_rows > 0) { settle(); }
        }
        store_tap(tap, h, tap_first, tap_rows);
        return true;
    }

    // A prompt pass over the rows of `pieces` (one sequence each, consecutive rows in `tokens`):
    // the products, norms and MLPs run over all its rows at once, the keys, values and attention
    // of each piece over its own sequence. Branches come with one piece.
    // One full-attention prefill piece through the volta-revival FMM-2 kernels: ingest the
    // past up to local_tail behind the piece into the block's NopeFmmLayer, then attend the
    // piece in 1280-token sub-chunks (the kernels' wave shape). The kernels write the gated
    // output themselves, so on success the caller skips gate_rows. Any unseeded index falls
    // back to dense flash_attention.
    bool fmm_attend_piece(int li, const LayerPlan& p, const PassPiece& pc, int first,
                          float* piece_q, float* piece_qkvg, __nv_bfloat16* gated_out,
                          const std::int32_t* piece_positions) {
        const int fi = full_index_[li];
        if (fi < 0 || fi >= int(fmm_layers_.size())) { return false; }
        auto& layer   = fmm_layers_[fi];
        auto& tuning  = ops::muse_glimmer::nope_fmm_tuning();
        const int min_pos = (fi < 6 && tuning.top_pages > 0) ? tuning.early_exact
                                                             : fmm_adapter::kMinActivatePos;
        if (first < min_pos) { return false; }
        if (first == 0 || first < layer.indexed_end) {
            ops::muse_glimmer::nope_fmm_reset_layer(layer, stream);
        }
        ops::muse_glimmer::FullKvLayer shadow;
        shadow.dtype       = ops::muse_glimmer::KvCacheDType::FP16;
        shadow.k_f16       = static_cast<__half*>(p.fmm_shadow_k.p);
        shadow.v_f16       = static_cast<__half*>(p.fmm_shadow_v.p);
        shadow.max_context = int(options.max_context);
        const auto ingest_to = [&](int want_end) {
            if (want_end <= layer.indexed_end) { return; }
            int cur = layer.indexed_end;
            while (cur < want_end) {
                const int nxt = std::min(want_end, cur + fmm_adapter::kIngestStep);
                ops::muse_glimmer::nope_fmm_ingest_range(
                    fmm_blas_, layer, shadow, cur, nxt, fmm_workspace.p, fmm_workspace.bytes,
                    stream, fmm_kv_base_, kv_heads);
                cur = nxt;
            }
        };
        ingest_to(first - tuning.local_tail);
        if (!layer.seeded || layer.indexed_end <= ops::muse_glimmer::NopeFmmConfig::kSinkTokens) {
            return false;
        }
        const int gate_offset = (query_heads + 2 * kv_heads) * head_dim;
        const int top_pages   = fi < 6 ? tuning.top_pages : tuning.top_pages_late;
        for (int sub_off = 0; sub_off < pc.t; sub_off += 1280) {
            const int sub_len   = std::min(1280, pc.t - sub_off);
            const int sub_pos0  = first + sub_off;
            const int sub_pos1  = sub_pos0 + sub_len;
            ingest_to(sub_pos0 - tuning.local_tail);
            auto q_full    = workspace->alloc_bytes(std::size_t(sub_len) * fmm_adapter::kQHeads *
                                                    fmm_adapter::kHeadDim * sizeof(__half));
            auto qkvg_full = workspace->alloc_bytes(std::size_t(sub_len) * fmm_adapter::kQkvgRows *
                                                    sizeof(__half));
            auto attn_out  = workspace->alloc_bytes(std::size_t(sub_len) * fmm_adapter::kQHeads *
                                                    fmm_adapter::kHeadDim * sizeof(__half));
            auto inv_sx    = workspace->alloc_bytes(std::size_t(sub_len) * sizeof(float));
            fmm_adapter::build_full_q(piece_q + std::int64_t(sub_off) * query_heads * head_dim,
                                      sub_len, query_heads, fmm_q_base_,
                                      static_cast<__half*>(q_full.data), stream);
            fmm_adapter::build_full_gate(piece_qkvg + std::int64_t(sub_off) * qkvg_rows, sub_len,
                                         qkvg_rows, gate_offset, query_heads, fmm_q_base_,
                                         static_cast<__half*>(qkvg_full.data), stream);
            ops::muse_glimmer::nope_fmm2_prefill_attention(
                static_cast<const __half*>(q_full.data),
                static_cast<const __half*>(qkvg_full.data), piece_positions + sub_off, sub_len,
                sub_pos1, 1.0f / std::sqrt(float(head_dim)), shadow, layer, 8192, 32,
                static_cast<__half*>(attn_out.data), static_cast<float*>(inv_sx.data),
                fmm_workspace.p, fmm_workspace.bytes, stream, top_pages, fmm_kv_base_, kv_heads);
            fmm_adapter::copy_gated(static_cast<const __half*>(attn_out.data), sub_len,
                                    query_heads, fmm_q_base_,
                                    gated_out + std::int64_t(sub_off) * query_heads * head_dim,
                                    stream);
        }
        return true;
    }

    void ridge_capture_ensure_blas() {
        if (ridge_blas_ == nullptr) {
            if (cublasCreate(&ridge_blas_) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("muse_glimmer ridge capture: cublasCreate");
            }
            cublasSetStream(ridge_blas_, stream);
        }
    }

    // Accumulates xtx/xs for the split layer that is li (a no-op elsewhere).
    void ridge_capture_input(int li, const __nv_bfloat16* x, int t) {
        if (!ridge_capturing_) { return; }
        int si = -1;
        for (std::size_t i = 0; i < ridge_cap_splits_.size(); ++i) {
            if (ridge_cap_splits_[i] == li) { si = int(i); break; }
        }
        if (si < 0) { return; }
        ridge_capture_ensure_blas();
        const std::size_t chunk = std::size_t(options.prefill_chunk);
        auto* X = static_cast<float*>(ridge_cap_x.p) + std::size_t(si) * chunk * hidden;
        volta::dflash2_convert_bf16_to_fp32(x, X, std::size_t(t) * hidden, stream);
        const float one = 1.0F;
        auto* xtx = static_cast<float*>(ridge_cap_xtx.p) + std::size_t(si) * hidden * hidden;
        if (cublasSsyrk(ridge_blas_, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, hidden, t, &one, X,
                        hidden, &one, xtx, hidden) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("muse_glimmer ridge capture: Ssyrk");
        }
        auto* xs = static_cast<float*>(ridge_cap_xs.p) + std::size_t(si) * hidden;
        if (cublasSgemv(ridge_blas_, CUBLAS_OP_N, hidden, t, &one, X, hidden,
                        static_cast<float*>(ridge_cap_ones.p), 1, &one, xs, 1) !=
            CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("muse_glimmer ridge capture: Sgemv xs");
        }
    }

    // Accumulates ys and xty for layer li from its qkvg (rank-local K/V only).
    void ridge_capture_qkvg(int li, const float* qkvg, int t) {
        if (!ridge_capturing_ || li < ridge_cap_splits_.front()) { return; }
        ridge_capture_ensure_blas();
        const std::size_t rank_kout = std::size_t(2 * kv_heads * head_dim);
        auto* Y = static_cast<float*>(ridge_cap_y.p);
        volta::ridge_extract_kv(qkvg, t, query_heads, kv_heads, head_dim, qkvg_rows, Y, stream);
        const float one = 1.0F, zero = 0.0F;
        auto* ys = static_cast<float*>(ridge_cap_ys.p) +
                   std::size_t(li) * 2 * rank_kout;
        if (cublasSgemv(ridge_blas_, CUBLAS_OP_N, int(rank_kout), t, &one, Y, int(rank_kout),
                        static_cast<float*>(ridge_cap_ones.p), 1, &one, ys, 1) !=
            CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("muse_glimmer ridge capture: Sgemv ys");
        }
        auto* Y2 = static_cast<float*>(ridge_cap_y2.p);
        if (cublasSdgmm(ridge_blas_, CUBLAS_SIDE_LEFT, int(std::size_t(t) * rank_kout), 1, Y,
                        int(std::size_t(t) * rank_kout), Y, 1, Y2,
                        int(std::size_t(t) * rank_kout)) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("muse_glimmer ridge capture: Sdgmm");
        }
        if (cublasSgemv(ridge_blas_, CUBLAS_OP_N, int(rank_kout), t, &one, Y2, int(rank_kout),
                        static_cast<float*>(ridge_cap_ones.p), 1, &one, ys + rank_kout, 1) !=
            CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("muse_glimmer ridge capture: Sgemv ys2");
        }
        const std::size_t chunk = std::size_t(options.prefill_chunk);
        for (std::size_t si = 0; si < ridge_cap_splits_.size(); ++si) {
            if (li < ridge_cap_splits_[si]) { continue; }
            int pair = 0;
            for (std::size_t j = 0; j < si; ++j) {
                pair += int(config.num_hidden_layers) - ridge_cap_splits_[j];
            }
            pair += li - ridge_cap_splits_[si];
            auto* X = static_cast<float*>(ridge_cap_x.p) + si * chunk * hidden;
            auto* xty = static_cast<float*>(ridge_cap_xty.p) +
                        std::size_t(pair) * hidden * rank_kout;
            if (cublasSgemm(ridge_blas_, CUBLAS_OP_N, CUBLAS_OP_T, hidden, int(rank_kout), t,
                            &one, X, hidden, Y, int(rank_kout), &one, xty, hidden) !=
                CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("muse_glimmer ridge capture: Sgemm xty");
            }
        }
    }

    // Writes the accumulated sums in upstream capture_dump layout (rank-local
    // xty/ys); merge_rank_captures.py assembles the global file.
    void ridge_capture_dump() {
        if (!ridge_capturing_) { return; }
        CUDA_CHECK(cudaDeviceSynchronize());
        const std::string path = ridge_capture_prefix_ + ".rank" + std::to_string(rank);
        std::ofstream f(path, std::ios::binary);
        if (!f) { throw std::runtime_error("muse_glimmer ridge capture: cannot write " + path); }
        const std::int64_t hdr[2] = {ridge_cap_rows_, std::int64_t(ridge_cap_splits_.size())};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (const int s : ridge_cap_splits_) {
            const std::int64_t v = s;
            f.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
        const auto dump = [&](const DeviceBuffer& b) {
            std::vector<char> tmp(16u << 20);
            for (std::size_t o = 0; o < b.bytes; o += tmp.size()) {
                const std::size_t n = std::min(tmp.size(), b.bytes - o);
                CUDA_CHECK(cudaMemcpy(tmp.data(), static_cast<char*>(b.p) + o, n,
                                      cudaMemcpyDeviceToHost));
                f.write(tmp.data(), std::streamsize(n));
            }
        };
        dump(ridge_cap_xtx);
        dump(ridge_cap_xs);
        dump(ridge_cap_xty);
        dump(ridge_cap_ys);
        if (!f) { throw std::runtime_error("muse_glimmer ridge capture: write failed " + path); }
        fprintf(stderr, "[muse] ridge capture dumped %s (rows %lld)\n", path.c_str(),
                static_cast<long long>(ridge_cap_rows_));
    }

    // Ridge fill for one KV-only chunk at the split layer: for every layer from
    // ridge_split_ on, predict its K/V from x (the split layer's normed hidden
    // state) with the fitted maps and write them through the same qkv_post /
    // store_rows / ring writeback run_block uses, so RoPE, K-norm and KV
    // quantization are the exact ones. The chunk's own attention and MLP are
    // skipped: these tokens only ever feed later tokens' attention. Each rank
    // predicts only its own KV heads from the replicated hidden state.
    void ridge_fill_layers(const PassPiece& pc, int t, const std::int32_t* d_pos,
                           const __nv_bfloat16* x) {
        if (ridge_blas_ == nullptr) {
            if (cublasCreate(&ridge_blas_) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("muse_glimmer ridge: cublasCreate");
            }
            cublasSetStream(ridge_blas_, stream);
        }
        const int first        = int(pc.first);
        const int rank_kout    = ridge_maps_.rank_kout();
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * head_dim;
        auto scope             = workspace->scope();
        auto* x_f16            = static_cast<__half*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * sizeof(__half)).data);
        auto* pred             = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * rank_kout * sizeof(float)).data);
        auto* qkvg             = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * qkvg_rows * sizeof(float)).data);
        auto* q_scratch        = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * query_heads * head_dim * sizeof(float)).data);
        volta::volta_prefill_bf16_to_fp16(x, x_f16, std::int64_t(t) * hidden, stream);
        const float one = 1.0F, zero = 0.0F;
        for (std::size_t li = std::size_t(ridge_split_); li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            if (kv_heads == 0) { continue; }
            const int l = int(li);
            // moe_route's operand order: OP_T on the row-major [rank_kout][hidden]
            // map, OP_N on the row-major [t][hidden] hidden state; the FP32 product
            // lands in row-major [t][rank_kout] (ldc = rank_kout).
            if (cublasGemmEx(ridge_blas_, CUBLAS_OP_T, CUBLAS_OP_N, rank_kout, t, hidden,
                             &one, ridge_maps_.w_layer(l), CUDA_R_16F, hidden, x_f16, CUDA_R_16F,
                             hidden, &zero, pred, CUDA_R_32F, rank_kout, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("muse_glimmer ridge: GEMM");
            }
            CUDA_CHECK(cudaMemsetAsync(qkvg, 0, std::size_t(t) * qkvg_rows * sizeof(float), stream));
            volta::ridge_scatter_kv_f32(pred, ridge_maps_.sb_layer(l),
                                        ridge_maps_.sb_layer(l) + rank_kout, t, query_heads,
                                        kv_heads, head_dim, qkvg, qkvg_rows, stream);
            const bool quantized = p.full && kv.quantized();
            const std::int64_t seq_offset =
                quantized ? 0 : std::int64_t(pc.sequence) * p.seq_stride;
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg;
            qa.tokens      = t;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = d_pos + pc.row;
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q_scratch;
            qa.sequence    = 0;
            if (!p.full) {
                kernels::RingCopyArgs keep;
                keep.kv_heads       = kv_heads;
                keep.head_dim       = head_dim;
                keep.src_k          = static_cast<const __half*>(p.k.p) + seq_offset;
                keep.src_v          = static_cast<const __half*>(p.v.p) + seq_offset;
                keep.dst_k          = static_cast<__half*>(staging_k.p);
                keep.dst_v          = static_cast<__half*>(staging_v.p);
                keep.src_head_stride = p.head_stride;
                keep.dst_head_stride = stage_stride;
                keep.src_ring       = p.ring;
                keep.dst_ring       = prefill_ring;
                keep.begin          = std::max(0, first - window);
                keep.end            = first;
                kernels::ring_copy(keep, stream);
                qa.k_cache     = static_cast<__half*>(staging_k.p);
                qa.v_cache     = static_cast<__half*>(staging_v.p);
                qa.seq_stride  = 0;
                qa.head_stride = stage_stride;
                qa.ring        = prefill_ring;
            } else {
                qa.k_cache     = quantized ? static_cast<__half*>(full_stage_k.p)
                                           : static_cast<__half*>(p.k.p) + seq_offset;
                qa.v_cache     = quantized ? static_cast<__half*>(full_stage_v.p)
                                           : static_cast<__half*>(p.v.p) + seq_offset;
                qa.seq_stride  = 0;
                qa.head_stride = p.head_stride;
            }
            kernels::qkv_post(qa, stream);
            if (p.full && quantized) {
                store_rows(p, static_cast<const __half*>(qa.k_cache),
                           static_cast<const __half*>(qa.v_cache), p.head_stride, first, t,
                           first, int(pc.sequence), nullptr, nullptr);
            }
            if (!p.full) {
                kernels::RingCopyArgs back;
                back.kv_heads       = kv_heads;
                back.head_dim       = head_dim;
                back.src_k          = static_cast<const __half*>(staging_k.p);
                back.src_v          = static_cast<const __half*>(staging_v.p);
                back.dst_k          = static_cast<__half*>(p.k.p) + seq_offset;
                back.dst_v          = static_cast<__half*>(p.v.p) + seq_offset;
                back.src_head_stride = stage_stride;
                back.dst_head_stride = p.head_stride;
                back.src_ring       = prefill_ring;
                back.dst_ring       = p.ring;
                back.begin          = std::max(0, first + t - window);
                back.end            = first + t;
                kernels::ring_copy(back, stream);
            }
        }
    }

    void pass(std::vector<PassPiece>& pieces, std::span<const std::int32_t> tokens,
              std::span<const std::uint32_t> branches, std::uint32_t shared,
              const ScoreRows* score = nullptr) {
        const int t = int(tokens.size());
        const PromptRoutes routes(*this, t);
        // No logits: a full last block only writes its keys and values (Executor::forward),
        // unless the drafter reads its output.
        const bool kv_only =
            score == nullptr && std::all_of(pieces.begin(), pieces.end(),
                                            [](const PassPiece& pc) { return pc.logit_rows == 0; });
        const bool branching = !branches.empty();
        const bool several   = pieces.size() > 1;
        for (const PassPiece& pc : pieces) {
            if (pc.first + std::uint32_t(pc.t) > options.max_context) {
                throw std::invalid_argument("muse_glimmer forward: context capacity exceeded");
            }
        }
        timing_begin();
        for (const PassPiece& pc : pieces) { back(pc.sequence, pc.first + std::uint32_t(pc.t)); }
        timing_mark("back");
        std::vector<std::int32_t> pos(t);
        for (const PassPiece& pc : pieces) {
            for (int i = 0; i < pc.t; ++i) { pos[pc.row + i] = std::int32_t(pc.first) + i; }
        }
        // A branch pass: each branch row rotates at its branch's position, and takes the cache
        // slot of its place in the chunk (`slots`, the positions a plain chunk has); `starts` its
        // branch's first row, for the masks. The shared rows keep their own positions.
        std::vector<std::int32_t> slots, starts;
        if (branching) {
            const std::uint32_t first = pieces.front().first;
            slots                     = pos;
            starts.resize(t);
            for (std::size_t b = 0, row = shared; b < branches.size(); row += branches[b++]) {
                for (std::uint32_t j = 0; j < branches[b]; ++j) {
                    pos[row + j]    = std::int32_t(first + shared + j);
                    starts[row + j] = std::int32_t(row);
                }
            }
        }
        std::vector<std::int32_t> row_sequences;
        if (options.lora) {
            row_sequences.resize(t);
            for (const PassPiece& pc : pieces) {
                std::fill_n(row_sequences.begin() + pc.row, pc.t, std::int32_t(pc.sequence));
            }
        }
        timing_begin();
        stage(tokens, pos, row_sequences, slots, starts);
        timing_mark("stage");
        const auto* d_branch_starts =
            branching ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        timing_begin();
        embed(t, h);
        timing_mark("embed");
        if (receives_media) {
            // Branch rows continue the sequence with proposed tokens: only a chunk's shared rows
            // can be a prompt's media.
            for (const PassPiece& pc : pieces) {
                const int rows = branching ? int(shared) : pc.t;
                if (rows > 0) {
                    inject(pc.sequence, pc.first, rows, h + std::size_t(pc.row) * hidden);
                }
            }
        }
        // Masks: each piece's sliding ring (its rows of mask_ring) and full-attention prefix (its
        // rows of mask_full, one after another).
        auto* mask_ring = static_cast<__half*>(
            workspace->alloc_bytes(std::size_t(t) * prefill_ring * 2).data);
        auto* mask_full     = static_cast<__half*>(this->mask_full.p);
        std::size_t mask_at = 0;
        int widest          = 0;
        timing_begin();
        for (PassPiece& pc : pieces) {
            pc.full_slots = int(round_up(pc.first + std::uint32_t(pc.t), 256));
            pc.mask_at    = mask_at;
            mask_at += std::size_t(pc.t) * std::size_t(pc.full_slots);
            widest = std::max(widest, pc.t);
            kernels::build_mask(mask_ring + std::size_t(pc.row) * prefill_ring, pc.t, prefill_ring,
                                int(pc.first), prefill_ring, window, stream, d_branch_starts,
                                int(shared));
            if (mask_full == nullptr) { continue; }
            kernels::build_mask(mask_full + pc.mask_at, pc.t, pc.full_slots, int(pc.first), 0, 0,
                                stream, d_branch_starts, int(shared));
        }
        timing_mark("build_mask");
        timing_begin();
        const Windows windows = attention_windows(pieces, t, mask_ring, mask_full);
        timing_mark("attn_windows");
        // Each block's normalized input rows; after the last block, the final-normed rows.
        auto* x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
        auto* mlp_x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
        timing_begin();
        kernels::rms_norm(h, layers.front().input_norm, hidden, t, eps, x, nullptr, stream);
        timing_mark("rms_norm");
        // The drafter's taps of the rows each piece keeps (a branch pass's shared rows), those
        // within its window before `state_at` (or the end of the kept rows): earlier positions
        // leave the ring before any checkpoint or draft reads them. The pass stores one run of
        // rows, from the first piece's first tap on, and commits each piece's part to its lane.
        const auto kept_of = [&](const PassPiece& pc) { return branching ? int(shared) : pc.t; };
        const auto tap_from = [&](const PassPiece& pc) {
            const int kept = kept_of(pc);
            if (!options.dflash2) { return kept; }
            const std::int64_t end = pc.state_at == 0 ? std::int64_t(pc.first) + kept
                                                      : std::int64_t(pc.state_at);
            return int(std::clamp<std::int64_t>(
                end - tap_window - std::int64_t(pc.first), 0, kept));
        };
        const int kept_rows = branching ? int(shared) : t;
        const int tap_first =
            options.dflash2 ? pieces.front().row + tap_from(pieces.front()) : kept_rows;
        const int tap_rows  = kept_rows - tap_first;
        const bool last_tap = options.dflash2 && tap_rows > 0 && final_tap;
        float* final_f32    = last_tap && spine
                                  ? static_cast<float*>(
                                     workspace->alloc_bytes(std::size_t(t) * hidden * 4).data)
                                  : nullptr;
        piped = {};
        if (const int rows = run_rows(t); team != nullptr && rows < t) {
            piped.y = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
            piped.h         = h;
            piped.x         = x;
            piped.final_f32 = final_f32;
            for (int row = 0; row < t; row += rows) {
                piped.runs.push_back({row, std::min(rows, t - row)});
            }
        }
        bool finished = true;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            // Ridge fill: a KV-only single-piece chunk fully inside the fill region
            // stops at the split layer; ridge_fill_layers predicts the K/V of the
            // remaining layers from x (the split layer's normed hidden state).
            if (ridge_enabled_ && pieces.size() == 1 && branches.empty() && kv_only &&
                !last_tap && int(li) == ridge_split_ &&
                int(pieces.front().first) + pieces.front().t <= fill_until_) {
                ridge_fill_layers(pieces.front(), t, d_pos, x);
                break;
            }
            ridge_capture_input(int(li), x, t);
            if (!run_block(li, pieces, t, h, x, mlp_x, final_f32, mask_ring, mask_full, windows,
                           widest, d_pos, kv_only, last_tap, branches, shared, tap_first,
                           tap_rows)) {
                finished = false;
                break;
            }
        }
        settle();
        piped = {};
        if (finished && last_tap) { store_tap(spine_final_tap, final_f32, tap_first, tap_rows); }
        // Capture final-normed hidden for the logit rows (embeddings/logit-decide). Only the simple
        // single-piece prompt forward used by those paths; branching/score/kv_only leave it untouched.
        hidden_rows_captured = 0;
        if (finished && score == nullptr && !branching && !kv_only && !several && !pieces.empty()) {
            const PassPiece& pc = pieces.front();
            if (pc.logit_rows > 0) {
                const std::uint32_t rows = static_cast<std::uint32_t>(pc.logit_rows);
                const std::size_t bytes = std::size_t(rows) * hidden * 2;
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(hidden_bf16.p),
                                           x + std::int64_t(t - pc.logit_rows) * hidden, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                hidden_rows_captured = rows;
            }
        }
        if (spine && tap_rows > 0) {
            for (const PassPiece& pc : pieces) {
                const int from = tap_from(pc);
                spine->commit(spine->lane(pc.sequence), pc.first + std::uint32_t(from),
                              std::uint32_t(pc.row + from - tap_first),
                              std::uint32_t(kept_of(pc) - from), stream);
            }
        }
        if (branching) {
            // Each branch's last row to the front, in branch order; a branch's last row lies at or
            // past its index, so no copy overwrites a later one's source. The sequence ends after
            // its shared rows, its window there.
            const PassPiece& pc = pieces.front();
            std::size_t row     = shared;
            for (std::size_t b = 0; b < branches.size() && head_rows > 0; ++b) {
                row += branches[b];
                if (row - 1 == b) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(x + std::int64_t(b) * hidden,
                                           x + std::int64_t(row - 1) * hidden,
                                           std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                           stream));
            }
            head_logits(x, pc.logit_rows, 0);
            positions[pc.sequence]  = pc.first + shared;
            ring_floor[pc.sequence] = pc.first + shared;
            return;
        }
        if (score != nullptr) {
            // The head's rows, a logits buffer at a time.
            for (int at = 0; at < t; at += int(kMaxLogitRows)) {
                const int rows = std::min(int(kMaxLogitRows), t - at);
                if (!score->before(std::size_t(at) + rows)) { continue; }
                head_logits(x + std::int64_t(at) * hidden, rows, 0);
                score->hand(std::size_t(at), row_logits(std::size_t(rows)));
            }
        } else if (!kv_only && !several) {
            const PassPiece& pc = pieces.front();
            head_logits(x + std::int64_t(t - pc.logit_rows) * hidden, pc.logit_rows, 0);
        } else if (!kv_only) {
            // Each logit piece's last row to the front, in piece order; a piece's last row lies at
            // or past its index, so no copy overwrites a later one's source.
            int column = 0;
            for (const PassPiece& pc : pieces) {
                if (pc.logit_rows == 0) { continue; }
                const int row = pc.row + pc.t - 1;
                if (row != column && head_rows > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(x + std::int64_t(column) * hidden,
                                               x + std::int64_t(row) * hidden,
                                               std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                               stream));
                }
                ++column;
            }
            head_logits(x, column, 0);
        }
        for (const PassPiece& pc : pieces) {
            positions[pc.sequence]  = pc.first + std::uint32_t(pc.t);
            ring_floor[pc.sequence] = pc.first + std::uint32_t(pc.t);
        }
        if (ridge_capturing_) {
            for (const PassPiece& pc : pieces) { ridge_cap_rows_ += pc.t; }
            ridge_capture_dump();
        }
    }

    // ---- Decode -----------------------------------------------------------------------------------

    // A decode call's gated attention over the F16 caches or the quantized planes.
    void decode_planes(const LayerPlan& p, const float* q, const float* qkvg, int b,
                       __nv_bfloat16* out, bool pair_rows, bool tree) {
        auto scope       = workspace->scope();
        const int splits = p.full ? decode_splits_full : decode_splits_sliding;
        kernels::DecodeAttentionArgs da;
        da.q           = q;
        da.k_cache     = static_cast<const __half*>(p.k.p);
        da.v_cache     = static_cast<const __half*>(p.v.p);
        da.k_plane     = p.k_plane;
        da.v_plane     = p.v_plane;
        da.seq_stride  = p.seq_stride;
        da.head_stride = p.head_stride;
        da.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
        da.positions   = static_cast<const std::int32_t*>(d_positions.p);
        da.batch       = b;
        da.query_heads = query_heads;
        da.kv_heads    = kv_heads;
        da.ring        = p.ring;
        da.window      = window;
        da.splits      = splits;
        da.paths       = tree ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        da.pair_rows   = p.full && pair_rows;
        da.scale       = 1.0f / std::sqrt(float(head_dim));
        da.gate        = qkvg + (query_heads + 2 * kv_heads) * head_dim;
        da.gate_stride = qkvg_rows;
        da.partial     = static_cast<float*>(
            workspace
                ->alloc_bytes(kernels::decode_attention_workspace_floats(b, query_heads, splits) *
                              4)
                .data);
        if (p.full && !pair_rows && !tree && screen_stats(p)) {
            da.screen_sum       = static_cast<float*>(p.screen_sum.p);
            da.screen_max       = static_cast<float*>(p.screen_max.p);
            da.screen_budget    = screen_budget_;
            da.screen_max_pages = screen_pages(p);
            da.screen_scores = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(b) * kv_heads * da.screen_max_pages * 4).data);
            da.screen_pages = static_cast<std::int32_t*>(
                workspace->alloc_bytes(std::size_t(b) * kv_heads * screen_budget_ * 4).data);
            da.screen_count = static_cast<std::int32_t*>(
                workspace->alloc_bytes(std::size_t(b) * kv_heads * 4).data);
        }
        da.out = out;
        kernels::decode_attention(da, stream);
    }

    // One token per row; tokens, positions and sequences already staged on the device. With
    // `keep` (a decode step) each row's drafter taps go into its sequence's lane; a verification
    // keeps them for commit(). With `one` the rows are one sequence's consecutive positions,
    // which a sealed block reads in one call over its pages.
    // NINFER_MUSE_XCHANGE=layer:alpha mixes the completed residual row of a single-token
    // decode pass with the peer sequence's row at that layer (both move toward each other
    // by alpha; alpha > 1.5 zeroes the row as a control). Unset or malformed leaves every
    // pass untouched. Phase 0 of cross-stream exchange, as in qwen4_exp.
    [[nodiscard]] static std::pair<std::int32_t, float> xchange_setting() {
        static const std::pair<std::int32_t, float> setting = [] {
            const char* value = std::getenv("NINFER_MUSE_XCHANGE");
            if (value == nullptr) { return std::pair<std::int32_t, float>{-1, 0.0F}; }
            char* end = nullptr;
            const long layer = std::strtol(value, &end, 10);
            if (end == value || *end != ':' || layer < 0 || layer > 100000) {
                return std::pair<std::int32_t, float>{-1, 0.0F};
            }
            const char* alpha_begin = end + 1;
            const float alpha       = std::strtof(alpha_begin, &end);
            if (end == alpha_begin || *end != '\0' || alpha < 0.0F || alpha > 2.0F) {
                return std::pair<std::int32_t, float>{-1, 0.0F};
            }
            return std::pair<std::int32_t, float>{std::int32_t(layer), alpha};
        }();
        return setting;
    }

    // Publish each row's residual to its slot and mix the peer slot's row toward it by alpha.
    // The caller recomputes the normalized input from the mixed residual, since tail already
    // derived it from the unmixed one. No-op unless NINFER_MUSE_XCHANGE names this layer.
    void xchange_apply(std::span<const std::uint32_t> sequences, float* h, int b,
                       std::size_t li) {
        const auto [x_layer, x_alpha] = xchange_setting();
        if (x_layer < 0 || std::int32_t(li) != x_layer || sequences.size() != std::size_t(b)) {
            return;
        }
        const std::size_t elems = std::size_t(hidden);
        for (int r = 0; r < b; ++r) {
            const std::size_t slot = std::size_t(sequences[std::size_t(r)] % 2);
            float* row = h + std::size_t(r) * std::size_t(hidden);
            std::vector<float> peer;
            bool have_peer = false;
            {
                std::lock_guard<std::mutex> lock(xchange_mutex_);
                const std::size_t other = slot ^ 1;
                if (xchange_ready_[other] &&
                    xchange_writer_[other] != sequences[std::size_t(r)]) {
                    peer      = xchange_slots_[other];
                    have_peer = true;
                }
            }
            std::vector<float> own(elems);
            CUDA_CHECK(cudaMemcpy(own.data(), row, std::size_t(hidden) * sizeof(float),
                                  cudaMemcpyDeviceToHost));

            {
                std::lock_guard<std::mutex> lock(xchange_mutex_);
                if (xchange_slots_[slot].size() != std::size_t(hidden)) {
                    xchange_slots_[slot].resize(std::size_t(hidden));
                }
                std::copy(own.begin(), own.end(), xchange_slots_[slot].begin());
                xchange_writer_[slot] = sequences[std::size_t(r)];
                xchange_ready_[slot]  = true;
            }

            if (x_alpha > 1.5F) { // destructive control: zero the row outright
                std::vector<float> zeros(elems, 0.0F);
                CUDA_CHECK(cudaMemcpy(row, zeros.data(), std::size_t(hidden) * sizeof(float),
                                      cudaMemcpyHostToDevice));
                ++xchange_hits_;
                continue;
            }
            if (!have_peer) { continue; }
            std::vector<float> mixed(elems);
            for (std::size_t e = 0; e < std::size_t(hidden); ++e) {
                mixed[e] = own[e] + x_alpha * (peer[e] - own[e]);
            }
            CUDA_CHECK(cudaMemcpy(row, mixed.data(), std::size_t(hidden) * sizeof(float),
                                  cudaMemcpyHostToDevice));
            if (++xchange_hits_ % 25 == 0) {
                std::cerr << "muse_glimmer xchange: hits=" << xchange_hits_.load() << '\n';
            }
        }
    }

    void decode_body(int b, bool keep, bool one = false, bool pair_rows = false, bool tree = false,
                     std::span<const std::uint32_t> sequences = {}) {
        const bool gemv_order = !keep && options.draft_gemv_order;
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        embed(b, h);
        auto* x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(b) * hidden * 2).data);
        auto* mlp_x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(b) * hidden * 2).data);
        float* final_f32 =
            spine && spine_final_tap >= 0
                ? static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data)
                : nullptr;
        kernels::rms_norm(h, layers.front().input_norm, hidden, b, eps, x, nullptr, stream);
        const int q_floats = query_heads * head_dim;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            auto layer_scope   = workspace->scope();
            if (kv_heads == 0) { // a rank past the KV heads: the block's rest
                block_rest(li, h, nullptr, b, x, mlp_x, final_f32);
                if (keep && !sequences.empty() && xchange_setting().first >= 0 &&
                    std::int32_t(li) == xchange_setting().first) {
                    xchange_apply(sequences, h, b, li);
                    const bool last = li + 1 == layers.size();
                    kernels::rms_norm(h, last ? final_norm : layers[li + 1].input_norm, hidden, b,
                                      eps, x, last ? final_f32 : nullptr, stream);
                }
                continue;
            }
            auto* qkvg =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * qkvg_rows * 4).data);
            project(x, p.qkvg, qkvg, b, gemv_order);
            auto* q =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * q_floats * 4).data);
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg;
            qa.tokens      = b;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = static_cast<const std::int32_t*>(d_positions.p);
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q;
            qa.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
            const bool quantized = p.full && kv.quantized();
            const bool seals     = p.full && kv.sealed();
            if (quantized) {
                // A quantized full block's decode: qkv_post's query heads (with the rotated-query
                // Hadamard when the key plane is rotated) and its KV heads encoded straight into
                // the block's planes, in one kernel.
                kernels::QkvQuantizedArgs qq;
                qq.qkv       = qa;
                qq.k_plane   = p.k_plane;
                qq.v_plane   = p.v_plane;
                qq.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                kernels::qkv_post_quantized(qq, stream);
                if (screen_stats(p) || fmm_stats(p)) {
                    kernels::PageStatsPlaneArgs stats;
                    stats.k_plane  = p.k_plane;
                    stats.positions = static_cast<const std::int32_t*>(d_positions.p);
                    stats.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                    stats.tokens    = b;
                    stats.heads     = kv_heads;
                    stats.pages     = screen_pages(p);
                    if (screen_stats(p)) {
                        stats.sum     = static_cast<float*>(p.screen_sum.p);
                        stats.max_abs = static_cast<float*>(p.screen_max.p);
                    }
                    fill_fmm(stats, p);
                    timing_begin();
                    kernels::update_page_stats_plane(stats, stream);
                    timing_mark("page_stats_plane");
                    if (fmm_stats(p)) {
                        kernels::PageStatsVPlaneArgs vstats;
                        vstats.v_plane   = p.v_plane;
                        vstats.positions = static_cast<const std::int32_t*>(d_positions.p);
                        vstats.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                        vstats.tokens    = b;
                        vstats.heads     = kv_heads;
                        vstats.pages     = screen_pages(p);
                        vstats.vmean     = static_cast<float*>(p.fmm_vmean.p);
                        timing_begin();
                    kernels::update_page_vmean_plane(vstats, stream);
                    timing_mark("page_stats_plane");
                    }
                }
            } else {
                if (seals) {
                    // Row r's K and V at a workspace staging: a sealed call's rows [r][KV heads]
                    // [D], then into its pages at its sequence and position.
                    auto* rows = static_cast<__half*>(
                        workspace
                            ->alloc_bytes(std::size_t(b) * 2 * kv_heads * head_dim * sizeof(__half))
                            .data);
                    qa.k_cache     = rows;
                    qa.v_cache     = rows + std::int64_t(b) * kv_heads * head_dim;
                    qa.sequences   = nullptr;
                    qa.sequence    = 0;
                    qa.seq_stride  = 0;
                    qa.head_stride = head_dim;
                    qa.ring        = 0;
                    qa.slots       = static_cast<const std::int32_t*>(d_row_slots.p);
                } else {
                    qa.k_cache     = static_cast<__half*>(p.k.p);
                    qa.v_cache     = static_cast<__half*>(p.v.p);
                    qa.seq_stride  = p.seq_stride;
                    qa.head_stride = p.head_stride;
                    qa.ring        = p.ring;
                    qa.slots       = tree ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
                }
                kernels::qkv_post(qa, stream);
                if (!seals && p.full && (screen_stats(p) || fmm_stats(p))) {
                    kernels::PageStatsF16Args stats;
                    stats.k_cache     = qa.k_cache;
                    stats.seq_stride  = qa.seq_stride;
                    stats.head_stride = qa.head_stride;
                    stats.positions   = qa.positions;
                    stats.sequences   = qa.sequences;
                    stats.slots       = qa.slots;
                    stats.tokens      = b;
                    stats.heads       = kv_heads;
                    stats.pages       = screen_pages(p);
                    if (screen_stats(p)) {
                        stats.sum     = static_cast<float*>(p.screen_sum.p);
                        stats.max_abs = static_cast<float*>(p.screen_max.p);
                    }
                    fill_fmm(stats, p);
                    timing_begin();
                    kernels::update_page_stats_f16(stats, stream);
                    timing_mark("page_stats");
                    if (fmm_stats(p)) {
                        kernels::PageStatsV16Args vstats;
                        vstats.v_cache     = qa.v_cache;
                        vstats.seq_stride  = qa.seq_stride;
                        vstats.head_stride = qa.head_stride;
                        vstats.positions   = qa.positions;
                        vstats.sequences   = qa.sequences;
                        vstats.slots       = qa.slots;
                        vstats.tokens      = b;
                        vstats.heads       = kv_heads;
                        vstats.pages       = screen_pages(p);
                        vstats.vmean       = static_cast<float*>(p.fmm_vmean.p);
                        timing_begin();
                    kernels::update_page_vmean_f16(vstats, stream);
                    timing_mark("page_stats");
                    }
                }
            }
            auto* gated = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(b) * q_floats * 2).data);
            if (seals) {
                auto call      = sealed_call(q, qa.k_cache, qa.v_cache, one ? b : 1, one ? 1 : b);
                call.positions = static_cast<const std::int32_t*>(d_positions.p);
                call.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                call.out       = gated;
                sealed.attend(sealed_layer(p), call, *workspace, stream);
                kernels::GateArgs g;
                g.attn_bf16   = gated;
                g.qkvg        = qkvg;
                g.qkvg_stride = qkvg_rows;
                g.gate        = (query_heads + 2 * kv_heads) * head_dim;
                g.width       = q_floats;
                g.tokens      = b;
                g.out         = gated;
                timing_begin();
                kernels::gate(g, stream);
                timing_mark("gate");
            } else {
                decode_planes(p, q, qkvg, b, gated, pair_rows, tree);
            }
            block_rest(li, h, gated, b, x, mlp_x, final_f32, gemv_order);
            if (keep && !sequences.empty() && xchange_setting().first >= 0 &&
                std::int32_t(li) == xchange_setting().first) {
                xchange_apply(sequences, h, b, li);
                const bool last = li + 1 == layers.size();
                kernels::rms_norm(h, last ? final_norm : layers[li + 1].input_norm, hidden, b,
                                  eps, x, last ? final_f32 : nullptr, stream);
            }
            store_tap(spine ? spine_tap_after[li] : -1, h, 0, b);
        }
        if (final_f32 != nullptr) { store_tap(spine_final_tap, final_f32, 0, b); }
        head_logits(x, b, 0, gemv_order);
        if (spine && keep) {
            // At most commit_rows rows a call.
            const int step = int(std::min(options.sequences, kSpineRows));
            for (int at = 0; at < b; at += step) {
                const int n = std::min(step, b - at);
                spine->commit_rows(
                    Tensor(static_cast<std::int32_t*>(d_sequences.p) + at, DType::I32, {n}),
                    Tensor(static_cast<std::int32_t*>(d_positions.p) + at, DType::I32, {n}),
                    std::uint32_t(at), stream);
            }
        }
    }

    // Runs `body` from the graph of `key`: eagerly the first time, so every kernel is loaded
    // before the capture, then captured and replayed.
    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body) {
        // Cross-stream exchange hooks run on the host inside decode_body (sync copies);
        // captured graphs would replay without them, so every pass stays eager.
        if (!options.cuda_graphs || xchange_setting().first >= 0) {
            body();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (!entry.warmed) {
            body();
            entry.warmed = true;
            return;
        }
        if (team != nullptr) {
            run_team_graph(entry, body);
            return;
        }
        if (!entry.executable.ready()) {
            // Its kernels release their dependents early (pdl::arch_enter_glue), so the captured
            // launches become programmatic dependents on an sm_90+ device.
            if (entry.executable.capture_or_direct(stream, [&] {
                    const pdl::ArchScope dependents;
                    body();
                }) == basalt_port::CaptureRun::Direct) {
                return; // body ran eagerly; no graph to replay
            }
        }
        entry.executable.launch(stream);
    }

    // A team's graph: one over every rank's stream, which rank 0 captures, instantiates and
    // launches. Each rank's work joins rank 0's capture through an event (fork) and leaves it
    // through another (join). A launch follows every rank's earlier work, and each rank's later
    // work follows the launch.
    template <typename Body>
    void run_team_graph(GraphEntry& entry, Body&& body) {
        if (!entry.captured) {
            const auto ranked = [&] {
                // Its kernels release their dependents early (pdl::arch_enter_glue), so the
                // captured launches become programmatic dependents on an sm_90+ device.
                const pdl::ArchScope dependents;
                team->record(rank, [&] {
                    team->fork(rank);
                    body();
                    team->join(rank);
                });
            };
            if (root()) {
                entry.definition.capture(stream, ranked);
                entry.executable.instantiate(entry.definition);
            } else {
                ranked();
            }
            // Other streams remain in capture until rank 0 ends it. Keep the replay's
            // join events outside the graph.
            team->meet(rank);
            entry.captured = true;
        }
        team->join(rank);
        if (root()) { entry.executable.launch(stream); }
        team->fork(rank);
    }

    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens) {
        const int b = int(sequences.size());
        if (b <= 0 || std::uint32_t(b) > options.sequences || tokens.size() != sequences.size() ||
            b > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("muse_glimmer decode: invalid batch");
        }
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences) {
                throw std::invalid_argument("muse_glimmer decode: invalid sequence");
            }
            if (positions[sequences[i]] + 1 > options.max_context) {
                throw std::invalid_argument("muse_glimmer decode: context capacity exceeded");
            }
            pos[i] = std::int32_t(positions[sequences[i]]);
            seq[i] = std::int32_t(sequences[i]);
        }
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1); }
        stage(tokens, pos, seq);
        run_graph(std::uint32_t(b), [&] { decode_body(b, true, false, false, false, sequences); });
        for (int i = 0; i < b; ++i) {
            const std::uint32_t at = positions[sequences[i]]++;
            seal_rows(sequences[i], at, at + 1);
        }
    }

    // ---- Speculative rounds -----------------------------------------------------------------------

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}, const dspine::ProposalTree* tree = nullptr) {
        const int n = int(sequences.size());
        if (tree && (!options.draft_tree || n != 1 || sequences.front() != 0 ||
                     options.sequences != 1 || tokens.size() > 32 || kv.quantized() ||
                     kv.sealed() || model.ranks() != 1)) {
            throw std::invalid_argument("invalid Muse tree verification");
        }
        if (verify_drafts == 0 || n <= 0 ||
            (widths.empty() && tokens.size() % sequences.size() != 0) ||
            (!widths.empty() && widths.size() != sequences.size())) {
            throw std::invalid_argument("muse_glimmer verify: invalid call");
        }
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty()) { row_widths.assign(n, std::uint32_t(tokens.size()) / n); }
        int rows = 0;
        for (const std::uint32_t w : row_widths) {
            if (w < 1 || w > verify_drafts + 1) {
                throw std::invalid_argument("muse_glimmer verify: invalid width");
            }
            rows += int(w);
        }
        if (std::size_t(rows) != tokens.size() || rows > decode_rows()) {
            throw std::invalid_argument("muse_glimmer verify: invalid width");
        }
        std::vector<std::int32_t> pos(rows), seq(rows);
        for (int j = 0, at = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + j, s) != 0) {
                throw std::invalid_argument("muse_glimmer verify: invalid sequence");
            }
            if (positions[s] + row_widths[j] > options.max_context) {
                throw std::invalid_argument("muse_glimmer verify: context capacity exceeded");
            }
            for (std::uint32_t i = 0; i < row_widths[j]; ++i, ++at) {
                pos[at] = std::int32_t(positions[s] + i);
                seq[at] = std::int32_t(s);
            }
        }
        for (int j = 0; j < n; ++j) { back(sequences[j], positions[sequences[j]] + row_widths[j]); }
        if (tree) {
            std::array<std::int32_t, 32> logical{};
            for (int i = 0; i < rows; ++i) { logical[i] = pos.front() + tree->depth[i]; }
            stage(tokens, {logical.data(), tokens.size()}, seq, pos, {tree->mask.data(), tokens.size()});
            run_graph(kTreeVerifyKey + std::uint32_t(rows), [&] { decode_body(rows, false, true, false, true); });
            verify_widths = std::move(row_widths);
            return;
        }
        stage(tokens, pos, seq);
        const bool one = n == 1;
        const bool pair =
            one && (rows == 8 || rows == 16) && paired_rows[rows / 16] && pos[0] >= 16384;
        const auto key = pair ? kPairVerifyKey : (!one && kv.sealed() ? kSealedVerifyKey : kVerifyKey);
        run_graph(key + std::uint32_t(rows), [&] { decode_body(rows, false, one, pair); });
        verify_widths = std::move(row_widths);
    }

    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
        if (kept.size() != sequences.size() || verify_widths.size() != sequences.size()) {
            throw std::invalid_argument("muse_glimmer commit: invalid call");
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || kept[j] < 1 || kept[j] > verify_widths[j]) {
                throw std::invalid_argument("muse_glimmer commit: invalid row");
            }
        }
        // The verification left each sequence's taps at its rows' columns, in call order.
        if (spine) {
            std::vector<dspine::Runtime::Kept> rows;
            for (std::size_t j = 0, column = 0; j < sequences.size();
                 column += verify_widths[j++]) {
                rows.push_back({spine->lane(sequences[j]), positions[sequences[j]],
                                std::uint32_t(column), kept[j]});
            }
            spine->commit_round(rows, stream);
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            seal_rows(s, positions[s], positions[s] + kept[j]);
            positions[s] += kept[j];
        }
        verify_widths.clear();
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {}, dspine::ProposalTree* tree = nullptr) {
        if (!spine) { throw std::logic_error("muse_glimmer: an executor without a drafter"); }
        std::vector<std::uint32_t> lanes, at;
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + std::ptrdiff_t(j), s) != 0) {
                throw std::invalid_argument("muse_glimmer draft: invalid sequence");
            }
            lanes.push_back(spine->lane(s));
            at.push_back(positions[s]);
        }
        spine->draft(lanes, anchors, at, k, drafts, confidence, stream, samplers, tree);
    }

    // ---- The shared KV page pool -----------------------------------------------------------------

    // Before a call that writes or reads `sequence`'s positions below `end`, outside capture: its
    // full blocks' rows are mapped through the 256-slot tile that holds `end`. Admission granted a
    // request's positions already; a call past them takes pages the pool has left.
    void back(std::uint32_t sequence, std::uint32_t end) {
        if (pages && !pages->reserve(sequence, end, stream)) {
            throw InsufficientMemory("Muse Glimmer: the KV page pool has no pages left for " +
                                     std::to_string(end) + " positions of sequence " +
                                     std::to_string(sequence) + "; raise --kv-page-budget");
        }
    }

    // The pages of `sequence` past `positions` (never past its own position) go back to the pool
    // once the stream has finished with them.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        pages->trim(sequence, std::max(tokens, positions.at(sequence)));
    }

    // A few rows of a matrix whose prompt passes go through cuBLAS, in each form that some pass
    // takes (nvfp4_cublas_exact, the int8 one): the library sets up the products of a data type at
    // the first one, for about 0.1 s.
    void warm_cublas() {
        constexpr std::int32_t t = ops::detail::kNvfp4CublasFloorTokens + 1;
        const auto widest        = std::int32_t(options.prefill_chunk);
        const auto whole         = [](const JointProjection& w) {
            return w.parts.size() == 1 ? &w.parts.front() : nullptr;
        };
        bool exact = false, int8 = false;
        for (const LayerPlan& p : layers) {
            // The smallest first: an int8 form is the whole matrix.
            for (const ops::SingleProjectionWeight* w :
                 {&p.output, whole(p.qkvg), &p.down, whole(p.gate_up)}) {
                if (w == nullptr) { continue; }
                const bool in_bf16 = !exact && exact_rows(*w, t, widest);
                const bool in_int8 = !int8 && takes_int8(*w, t, widest);
                if (!in_bf16 && !in_int8) { continue; }
                auto scope       = workspace->scope();
                const auto k     = w->weight.k;
                const auto bytes = std::size_t(k) * t * sizeof(__nv_bfloat16);
                const Tensor x(workspace->alloc_bytes(bytes).data, DType::BF16, {k, t});
                CUDA_CHECK(cudaMemsetAsync(x.data, 0, bytes, stream));
                if (in_bf16) {
                    auto product = workspace->scope();
                    void* rows   = workspace->alloc_bytes(std::size_t(128) * t * 4).data;
                    ops::detail::nvfp4_cublas_exact(x, w->weight, 0, 128, rows, DType::FP32, 128,
                                                    *workspace, stream);
                    exact = true;
                }
                if (in_int8) {
                    auto form = ops::detail::nvfp4_cublas_matrix(w->weight, *workspace);
                    auto* out = static_cast<float*>(
                        workspace->alloc_bytes(std::size_t(w->weight.n) * t * 4).data);
                    ops::detail::nvfp4_cublas_write(form, x, stream);
                    ops::detail::nvfp4_cublas_multiply(form, x, out, *workspace, stream);
                    int8 = true;
                }
            }
        }
    }

    void warm_up() {
        // The prompt route once (kernels load at first launch) with a product of each cuBLAS form
        // that wide passes take, then each decode batch's graph and each verification width's.
        // The drafter drafts at every width once. With the KV page pool only the batches whose
        // sequences it holds at once; the others capture while serving.
        // No volta prepacks here: the prompt forward below would fill the pool ahead of the
        // graph captures, and on a large-context launch the captures then run out of memory.
        volta_warmup_suppress_ = true;
        if (spine) { spine->prepare(stream); }
        const std::vector<std::int32_t> prompt(std::min<std::uint32_t>(options.prefill_chunk, 16),
                                               2);
        forward(0, prompt, 1);
        warm_cublas();
        if (options.fast_prefill_int8_cores) { // and a pass wide enough for its route
            positions[0] = 0;
            const std::vector<std::int32_t> wide(
                std::min<std::uint32_t>(options.prefill_chunk, kNarrowPassRows + 1), 2);
            forward(0, wide, 1);
        }
        if (spine) {
            const std::uint32_t s      = 0;
            const std::int32_t anchor = 2;
            for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
                std::vector<std::int32_t> drafts(k);
                std::vector<float> confidence(k);
                draft({&s, 1}, {&anchor, 1}, k, drafts, confidence);
            }
        }
        positions[0] = 0;
        std::vector<std::uint32_t> sequences;
        std::vector<std::int32_t> tokens;
        for (std::uint32_t b = 1; b <= std::min<std::uint32_t>(options.sequences, 8); ++b) {
            const bool held = pages == nullptr || pages->reserve(b - 1, 1, stream);
            if (!(team != nullptr ? team->all(rank, held) : held)) { break; }
            sequences.push_back(b - 1);
            tokens.push_back(2);
            for (int pass = 0; pass < 2; ++pass) { // eagerly, then captured
                decode(sequences, tokens);
                for (const std::uint32_t s : sequences) { positions[s] = 0; }
            }
        }
        // The drafter's full round, and a table's rows, which may take more.
        for (const std::uint32_t k : {options.draft_tokens, verify_drafts}) {
            if (k == 0) { continue; }
            const std::uint32_t s = 0;
            std::vector<std::int32_t> row(k + 1, 2);
            for (int pass = 0; pass < 2; ++pass) {
                verify({&s, 1}, row);
                const std::uint32_t one = 1;
                commit({&s, 1}, {&one, 1});
                positions[0] = 0;
            }
            if (k == verify_drafts) { break; }
        }
        time_shared_rounds();
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        if (pages) {
            for (std::uint32_t s = 0; s < options.sequences; ++s) { pages->trim(s, 0); }
        }
        volta_warmup_suppress_ = false;
    }

    // The rounds several requests share, one of each total that the plan's first rounds choose from
    // (runtime::kSharedRoundTotals): captured, then timed by a replay, whose time the plan starts
    // from. A wider round is captured while serving.
    void time_shared_rounds() {
        const std::uint32_t most = std::min(options.sequences, Executor::kMaxDraftedSequences);
        if (options.shared_rows == 0 || most < 2) { return; }
        const std::uint32_t widest =
            std::min(options.shared_rows,
                     std::max(16U, most * (runtime::SharedRoundPlanner::kFirstDrafts + 1)));
        for (const std::uint32_t rows : runtime::kSharedRoundTotals) {
            // As few sequences as hold the rows, two at least.
            const std::uint32_t n = std::max(2U, (rows + verify_drafts) / (verify_drafts + 1));
            if (rows > widest || n > most) { break; }
            std::vector<std::uint32_t> sequences(n), widths(n, rows / n);
            std::iota(sequences.begin(), sequences.end(), 0U);
            for (std::uint32_t s = 0; s < rows % n; ++s) { ++widths[s]; }
            bool held = true;
            for (std::uint32_t s = 0; pages && s < n; ++s) {
                held = held && pages->reserve(s, widths[s], stream);
            }
            if (!(team != nullptr ? team->all(rank, held) : held)) { break; }
            const std::vector<std::int32_t> tokens(rows, 2);
            const std::vector<std::uint32_t> kept(n, 1U);
            double seconds = 0.0;
            for (int pass = 0; pass < 3; ++pass) { // eagerly, captured, timed
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                const auto start = std::chrono::steady_clock::now();
                verify(sequences, tokens, widths);
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                commit(sequences, kept);
                for (const std::uint32_t s : sequences) { positions[s] = 0; }
            }
            shared_round_seconds.emplace_back(rows, seconds);
        }
    }

    // ---- Checkpoints, images and rewinds ----------------------------------------------------------

    // What a block holds of one sequence beside rows by position, (start, bytes) of K and V: a
    // sliding block's rings or a sealed full block's edge store; nothing for another full block.
    std::vector<std::pair<std::uint8_t*, std::size_t>> ring_buffers(const LayerPlan& p,
                                                                    std::uint32_t sequence) const {
        if (kv_heads == 0 || (p.full && !kv.sealed())) { return {}; }
        if (p.full) {
            const std::size_t bytes = sealed.edge_bytes() / 2;
            auto* edges = static_cast<std::uint8_t*>(p.edges.p) + 2 * bytes * sequence;
            return {{edges, bytes}, {edges + bytes, bytes}};
        }
        const std::size_t bytes = std::size_t(p.seq_stride) * sizeof(__half);
        return {{static_cast<std::uint8_t*>(p.k.p) + sequence * bytes, bytes},
                {static_cast<std::uint8_t*>(p.v.p) + sequence * bytes, bytes}};
    }

    void copy_rings(std::uint32_t sequence, bool save) {
        if (!options.checkpoints) {
            throw std::logic_error("muse_glimmer: an executor without checkpoints");
        }
        if (spine) {
            const std::uint32_t live = spine->lane(sequence), kept = spine->lane(sequence, 1);
            spine->copy_lane(save ? live : kept, save ? kept : live, stream);
        }
        for (const LayerPlan& p : layers) {
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                auto* kept =
                    static_cast<std::uint8_t*>(p.checkpoint[i].p) + sequence * rings[i].second;
                CUDA_CHECK(cudaMemcpyAsync(save ? kept : rings[i].first,
                                           save ? rings[i].first : kept, rings[i].second,
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    // The blocks an image at `position` starts with.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    // The full-attention rows of `tokens` positions.
    [[nodiscard]] std::uint64_t full_bytes(std::uint32_t tokens) const {
        std::uint64_t bytes = 0;
        for (const LayerPlan& p : layers) {
            if (p.full) { bytes += std::uint64_t(kv_heads) * tokens * full_row_bytes(); }
        }
        return bytes;
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        std::uint64_t bytes = full_bytes(position);
        for (const LayerPlan& p : layers) {
            for (const auto& rings : ring_buffers(p, 0)) { bytes += rings.second; }
        }
        return bytes + (spine ? spine->image_bytes(position) : 0);
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, then the rings (from or to its checkpoint with `checkpoint`) and the
    // full-attention rows past them below `position`.
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool checkpoint, std::size_t first_page = 0) {
        if (page_bytes == 0 ||
            pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("muse_glimmer image: pages do not hold the image");
        }
        std::size_t at = 0;
        for (std::uint32_t block = 0; block < image_blocks(position); ++block) {
            at = copy_image_part(sequence, position, block, pages, page_bytes, save, checkpoint,
                                 first_page, at);
        }
        (void)copy_image_part(sequence, position, std::nullopt, pages, page_bytes, save,
                              checkpoint, first_page, at);
    }

    // One part of copy_image() from byte `at` of the image on, returning the byte after it: whole
    // image block `block`'s positions of every full block, or (none) the rest. A team's image lays
    // each whole block out rank by rank, then each rank's rest (Executor::save_image).
    std::size_t copy_image_part(std::uint32_t sequence, std::uint32_t position,
                                std::optional<std::uint32_t> block,
                                std::span<std::byte* const> pages, std::size_t page_bytes,
                                bool save, bool checkpoint, std::size_t first_page,
                                std::size_t at) {
        const auto copy = [&](std::uint8_t* device_bytes, std::size_t bytes) {
            while (bytes > 0) {
                const std::size_t in_page = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host           = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else {
                    copy_image_run(device_bytes, host, in_page, save, stream);
                }
                device_bytes += in_page;
                bytes -= in_page;
                at += in_page;
            }
        };
        // Each head's positions [begin, end) of a full-attention layer, area by area (F16 K and V,
        // the planes' codes and scales, or the sealed pages of every head).
        const auto full = [&](const LayerPlan& p, std::size_t begin, std::size_t end) {
            for (const KvArea* area : full_areas(p)) {
                auto* base = static_cast<std::uint8_t*>(area->p) +
                             std::size_t(sequence) * area->rows * area->row_bytes +
                             begin * area->position_bytes;
                for (int h = 0; h < area->rows; ++h) {
                    copy(base + h * area->row_bytes, (end - begin) * area->position_bytes);
                }
            }
        };
        if (block) {
            const std::size_t begin = std::size_t(*block) * kImageBlockTokens;
            for (const LayerPlan& p : layers) {
                if (p.full) { full(p, begin, begin + kImageBlockTokens); }
            }
            return at;
        }
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (const LayerPlan& p : layers) {
            if (p.full) { full(p, whole, position); }
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                std::uint8_t* device_bytes =
                    checkpoint ? static_cast<std::uint8_t*>(p.checkpoint[i].p) +
                                     sequence * rings[i].second
                               : rings[i].first;
                copy(device_bytes, rings[i].second);
            }
        }
        if (spine) {
            spine->copy_image(spine->lane(sequence, checkpoint ? 1 : 0), position, copy);
        }
        return at;
    }

    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page) {
        const std::uint32_t position = at != nullptr ? at->position : positions.at(sequence);
        copy_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
        return {position, at ? at->lora : lora_keys.at(sequence)};
    }

    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes) {
        if (image.position > options.max_context) {
            throw std::invalid_argument("muse_glimmer load_image: invalid image");
        }
        back(sequence, image.position);
        copy_image(sequence, image.position, pages, page_bytes, false, false);
        positions.at(sequence) = image.position;
        lora_keys.at(sequence) = image.lora;
        image_floors.loaded(sequence);
        ring_floor.at(sequence) = image.position;
    }

    void snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
        copy_rings(sequence, true);
        out.position = positions[sequence];
        out.lora     = lora_keys[sequence];
    }

    void restore(std::uint32_t sequence, const SequenceSnapshot& from) {
        copy_rings(sequence, false);
        positions[sequence] = from.position;
        lora_keys[sequence] = from.lora;
        image_floors.lower(sequence, from.position);
        ring_floor[sequence] = from.position;
    }

    // A position's window lies in the rings while the sequence has written fewer positions past
    // it than the rings hold beyond the window and a round's drafts, and the rings held the window
    // before it when they last came whole. The full-attention rows are kept by position; a sealed
    // cache's edge store holds fewer than the rings.
    [[nodiscard]] std::int64_t rewind_slack() const {
        const std::int64_t rings = std::int64_t(ring) - window - std::int64_t(verify_drafts);
        return kv.sealed() ? std::min<std::int64_t>(
                                 rings, models::SealedSequences::rewind_reach(verify_drafts))
                           : rings;
    }

    std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
        if (position < ring_floor.at(sequence) || position > positions.at(sequence)) { return 0; }
        return std::uint32_t(std::max<std::int64_t>(0, rewind_slack()));
    }

    bool rewind(std::uint32_t sequence, std::uint32_t tokens) {
        const std::uint32_t at = positions.at(sequence);
        if (tokens > at || at - tokens < ring_floor[sequence] ||
            std::int64_t(tokens) > rewind_slack()) {
            return false;
        }
        positions[sequence] = at - tokens;
        image_floors.lower(sequence, at - tokens);
        return true;
    }
};

namespace {

// The widest block a divided drafter runs: an anchor and its drafts for each row of a proposal.
std::size_t drafter_columns(const ExecutorOptions& options) {
    return options.dflash2
               ? std::size_t(options.draft_tokens + 1) * std::min(options.sequences, kSpineRows)
               : 0;
}

// The most a rank brings to rank 0 at once: its capped logits of a head pass, or its candidate
// lists of a proposal.
std::size_t team_gather_bytes(const Model& model, const ExecutorOptions& options) {
    if (!model.head_divided()) { return 0; }
    std::size_t rows = 0;
    for (std::size_t r = 1; r < model.ranks(); ++r) {
        rows = std::max<std::size_t>(rows, model.share(r).head_end - model.share(r).head_begin);
    }
    return std::max(rows * kHeadRows * sizeof(__nv_bfloat16),
                    drafter_columns(options) * 16 * sizeof(std::int64_t));
}

// A team's exchange: a slot holds the widest call's FP32 partial of the hidden rows.
TensorParallelExchangeOptions team_exchange(const Model& model, const ExecutorOptions& options) {
    TensorParallelExchangeOptions exchange;
    const std::size_t rows = std::max<std::size_t>(
        std::min<std::uint32_t>(options.prefill_chunk, 4096),
        std::max<std::size_t>(
            {ops::kMaximumDecodeRows, options.lookup_tokens + 1, drafter_columns(options)}));
    exchange.slot_bytes = rows * model.config().hidden_size * sizeof(float);
    exchange.transport  = options.tensor_transport;
    exchange.rounded_partials = options.tensor_prompt_partials;
    exchange.stage_pieces     = true;
    return exchange;
}

} // namespace

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options) {
    if (model.ranks() <= 1) {
        impl_ = std::make_unique<Impl>(model, device, options);
        return;
    }
    if (model.ranks() != device.size()) {
        throw std::invalid_argument("muse_glimmer executor: the model was loaded over " +
                                    std::to_string(model.ranks()) + " devices, the context has " +
                                    std::to_string(device.size()));
    }
    team_ = std::make_unique<RankTeam>(device, team_exchange(model, options),
                                       team_gather_bytes(model, options));
    for (std::size_t r = 0; r < device.size(); ++r) {
        const RankBinding bind(device, r);
        auto impl = std::make_unique<Impl>(model, device, options, r, team_.get());
        if (r == 0) {
            impl_ = std::move(impl);
        } else {
            impl->tap_window = impl_->tap_window;
            impl->final_tap  = impl_->final_tap;
            peers_.push_back(std::move(impl));
        }
    }
}

Executor::~Executor() {
    // Each rank's buffers go with its device current, after its stream's work.
    for (std::size_t r = peers_.size(); r > 0; --r) {
        const RankBinding bind(peers_[r - 1]->device, r);
        peers_[r - 1].reset();
    }
    if (team_ && impl_) {
        const RankBinding bind(impl_->device, 0);
        impl_.reset();
    }
}

template <typename Work>
void Executor::each_rank(Work&& work, bool parallel) {
    if (!team_) {
        work(*impl_);
        return;
    }
    if (parallel) {
        team_->run([&](std::size_t r) {
            work(r == 0 ? *impl_ : *peers_[r - 1]);
            team_->join(r);
        });
        return;
    }
    for (std::size_t r = 0; r <= peers_.size(); ++r) {
        const RankBinding bind(impl_->device, r);
        work(r == 0 ? *impl_ : *peers_[r - 1]);
    }
    team_->serial_join();
}

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

bool Executor::int8_prompts() const noexcept {
    return impl_->int8_prompts || std::any_of(peers_.begin(), peers_.end(),
                                              [](const auto& peer) { return peer->int8_prompts; });
}

std::span<const std::pair<std::uint32_t, double>> Executor::shared_round_seconds() const noexcept {
    return impl_->shared_round_seconds;
}

ExecutorMemory Executor::rank_memory(std::size_t rank) const {
    const Impl& impl = rank == 0 ? *impl_ : *peers_.at(rank - 1);
    const KvPagePool* pages = impl.pages.get();
    ExecutorMemory memory{.kv_bytes            = impl.kv_bytes,
                          .kv_backed_bytes     = impl.kv_bytes,
                          .kv_grows            = false,
                          .kv_pages            = pages ? pages->pages() : 0,
                          .kv_page_bytes       = pages ? pages->page_bytes() : 0,
                          .kv_page_positions   = pages ? pages->positions(0) : 0,
                          .workspace_bytes     = 0,
                          .drafter_bytes       = impl.spine ? impl.spine->device_bytes() : 0,
                          .vision_encode_bytes = impl.vision_workspace_bytes + impl.media_io_bytes,
                          .vision_window_bytes = impl.tower ? impl.tower->window_bytes() : 0,
                          .vision_pinned_bytes = impl.tower ? impl.tower->pinned_bytes() : 0};
    memory.workspace_bytes = impl.workspace_bytes + impl.media_io_bytes + impl.mask_full.bytes +
                             impl.lora_vectors.bytes + impl.lora_owners.bytes +
                             impl.lora_scales.bytes + impl.full_stage_k.bytes +
                             impl.full_stage_v.bytes +
                             (team_ ? team_->exchange().device_bytes() : 0);
    return memory;
}

ExecutorMemory Executor::memory() const noexcept {
    auto memory = rank_memory(0);
    for (std::size_t rank = 1; rank <= peers_.size(); ++rank) {
        const auto peer = rank_memory(rank);
        memory.kv_bytes += peer.kv_bytes;
        memory.kv_backed_bytes += peer.kv_backed_bytes;
        memory.workspace_bytes += peer.workspace_bytes;
        memory.vision_encode_bytes += peer.vision_encode_bytes;
        memory.drafter_bytes += peer.drafter_bytes;
    }
    return memory;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    std::uint64_t bytes = impl_->image_bytes(position);
    for (const auto& peer : peers_) { bytes += peer->image_bytes(position); }
    return bytes;
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    if (!team_) { return impl_->save_image(sequence, at, pages, page_bytes, first_page); }
    const std::uint32_t position = at != nullptr ? at->position : impl_->positions.at(sequence);
    copy_team_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
    return {position, at ? at->lora : impl_->lora_keys.at(sequence)};
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    const std::uint32_t tokens = impl_->image_blocks(position) * kImageBlockTokens;
    std::uint64_t bytes        = impl_->full_bytes(tokens);
    for (const auto& peer : peers_) { bytes += peer->full_bytes(tokens); }
    return bytes;
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    for (const auto& peer : peers_) { (void)peer->image_floors.take(sequence); }
    return impl_->image_floors.take(sequence);
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    if (!team_) {
        impl_->load_image(sequence, image, pages, page_bytes);
        return;
    }
    if (image.position > impl_->options.max_context) {
        throw std::invalid_argument("muse_glimmer load_image: invalid image");
    }
    each_rank([&](Impl& impl) { impl.back(sequence, image.position); }, false);
    copy_team_image(sequence, image.position, pages, page_bytes, false, false, 0);
    each_rank(
        [&](Impl& impl) {
            impl.positions.at(sequence) = image.position;
            impl.lora_keys.at(sequence) = image.lora;
            impl.image_floors.loaded(sequence);
            impl.ring_floor.at(sequence) = image.position;
        },
        false);
}

// A team's image: each whole block rank by rank, then each rank's rest, so that the blocks stay
// the image's first bytes (image_stable_bytes()).
void Executor::copy_team_image(std::uint32_t sequence, std::uint32_t position,
                               std::span<std::byte* const> pages, std::size_t page_bytes,
                               bool save, bool checkpoint, std::size_t first_page) {
    if (page_bytes == 0 ||
        pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
        throw std::invalid_argument("muse_glimmer image: pages do not hold the image");
    }
    std::size_t at  = 0;
    const auto part = [&](std::optional<std::uint32_t> block) {
        for (std::size_t r = 0; r <= peers_.size(); ++r) {
            const RankBinding bind(impl_->device, r);
            Impl& impl = r == 0 ? *impl_ : *peers_[r - 1];
            at = impl.copy_image_part(sequence, position, block, pages, page_bytes, save,
                                      checkpoint, first_page, at);
        }
    };
    try {
        for (std::uint32_t block = 0; block < impl_->image_blocks(position); ++block) {
            part(block);
        }
        part(std::nullopt);
    } catch (const HostCopyRefused&) {
        // The store gives the pages back once rank 0's stream is empty: it waits for the others.
        team_->serial_join();
        throw;
    }
    team_->serial_join();
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    each_rank(
        [&](Impl& impl) {
            impl.positions.at(sequence) = 0;
            impl.image_floors.lower(sequence, 0);
            impl.ring_floor.at(sequence) = 0;
            impl.clear_media(sequence);
            impl.reset_page_stats(sequence);
            if (!keep_pages) { impl.trim_pages(sequence, 0); }
        },
        false);
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return impl_->pages ? impl_->pages->pages() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

// The attending ranks' pools hold the same pages (as many KV heads each, one budget), so they
// grant a reservation together.
bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    bool held = true;
    each_rank(
        [&](Impl& impl) {
            if (impl.pages) { held = impl.pages->reserve(sequence, tokens, impl.stream) && held; }
        },
        false);
    return held;
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    each_rank([&](Impl& impl) { impl.trim_pages(sequence, tokens); }, false);
}

void Executor::set_media(std::uint32_t sequence, const qwen3_5::PreparedPromptData& prompt) {
    each_rank([&](Impl& impl) { impl.set_media(sequence, prompt); }, false);
}

double Executor::vision_seconds(std::uint32_t sequence) const {
    return impl_->vision_seconds(sequence);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::set_lora(std::uint32_t slot, std::span<const float> scales,
                        std::array<std::uint64_t, 2> key) {
    if (!impl_->options.lora) { return; }
    const auto& factors = impl_->options.lora->factors;
    std::array<float, kMaximumLoraAdapters> row{};
    if (scales.size() < factors.size()) {
        throw std::invalid_argument("Muse Glimmer: missing LoRA scales");
    }
    for (std::size_t i = 0; i < factors.size(); ++i) { row[i] = scales[i] * factors[i]; }
    each_rank(
        [&](Impl& impl) {
            impl.lora_keys.at(slot) = key;
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float*>(impl.lora_scales.p) + slot * factors.size(), row.data(),
                factors.size() * sizeof(float), cudaMemcpyHostToDevice, impl.stream));
        },
        false);
}

std::array<std::uint64_t, 2> Executor::lora_key(std::uint32_t slot) const {
    return impl_->lora_keys.at(slot);
}

void Executor::warm_up() {
    each_rank([](Impl& impl) { impl.warm_up(); }, true);
}

std::uint32_t Executor::prompt_step() const noexcept { return impl_->options.prefill_chunk; }

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::uint32_t state_at) {
    each_rank([&](Impl& impl) { impl.forward(sequence, tokens, logit_rows, {}, 0, state_at); },
              true);
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    each_rank([&](Impl& impl) { impl.score(sequence, tokens, first_row, take); }, true);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    each_rank(
        [&](Impl& impl) {
            impl.forward(sequence, tokens, static_cast<std::uint32_t>(lengths.size()), lengths);
        },
        true);
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    std::vector<std::int32_t> chunk(prompt.begin(), prompt.end());
    chunk.insert(chunk.end(), tokens.begin(), tokens.end());
    each_rank(
        [&](Impl& impl) {
            impl.forward(sequence, chunk, static_cast<std::uint32_t>(lengths.size()), lengths,
                         static_cast<std::uint32_t>(prompt.size()));
        },
        true);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    each_rank([&](Impl& impl) { impl.forward_pieces(pieces); }, true);
}

void Executor::begin_prompt_fill(std::uint32_t prompt_len, std::uint32_t cached) {
    each_rank(
        [&](Impl& impl) {
            impl.fill_until_ = 0;
            if (impl.ridge_enabled_ &&
                prompt_len - cached >= std::max<std::uint32_t>(std::uint32_t(impl.ridge_min_new_),
                                                               std::uint32_t(impl.ridge_tail_ + 1024))) {
                impl.fill_until_ = int((prompt_len - std::uint32_t(impl.ridge_tail_)) / 64 * 64);
            }
        },
        true);
}

void Executor::clear_ridge_fill() {
    each_rank([&](Impl& impl) { impl.fill_until_ = 0; }, true);
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    each_rank([&](Impl& impl) { impl.decode(sequences, tokens); }, true);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (rows == 0 || rows > kMaxLogitRows) {
        throw std::invalid_argument("muse_glimmer logits: invalid row count");
    }
    return Tensor(impl_->logits_bf16.p, DType::BF16,
                  {impl_->vocab, static_cast<std::int32_t>(rows)});
}

Tensor Executor::hidden_state(std::uint32_t rows) const {
    if (rows == 0 || rows > impl_->hidden_rows_captured) {
        throw std::invalid_argument("muse_glimmer hidden_state: rows not captured by the last forward");
    }
    return Tensor(impl_->hidden_bf16.p, DType::BF16,
                  {impl_->hidden, static_cast<std::int32_t>(rows)});
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

std::string Executor::exchange_description() const {
    return team_ ? team_->exchange().describe() : std::string();
}

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts; }

void Executor::draft_tree(std::int32_t anchor, std::uint32_t depth, dspine::ProposalTree& tree,
                          std::span<std::int32_t> greedy) {
    const std::uint32_t slot = 0;
    impl_->draft({&slot, 1}, {&anchor, 1}, depth, greedy, {}, {}, &tree);
}

void Executor::verify_tree(std::span<const std::int32_t> tokens, const dspine::ProposalTree& tree) {
    const std::uint32_t slot = 0;
    impl_->verify({&slot, 1}, tokens, {}, &tree);
}

void Executor::compact_tree(std::span<const std::int32_t> path) {
    kernels::TreeCommit a{};
    if (!impl_->options.draft_tree || impl_->verify_widths.size() != 1 || path.empty() ||
        path.front() != 0 || path.size() > std::size(a.path) ||
        path.back() >= int(impl_->verify_widths.front()) || impl_->layers.size() > std::size(a.layers)) {
        throw std::invalid_argument("invalid tree path");
    }
    impl_->spine->compact_features(path, impl_->stream);
    if (path.back() + 1 == int(path.size())) { return; }
    a.base = int(impl_->positions[0]);
    a.count = int(path.size());
    a.heads = impl_->kv_heads;
    std::copy(path.begin(), path.end(), a.path);
    for (const auto& layer : impl_->layers) {
        a.layers[a.blocks++] = {static_cast<__half*>(layer.k.p), static_cast<__half*>(layer.v.p),
                                layer.head_stride, layer.ring};
    }
    kernels::compact_tree(a, impl_->stream);
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    each_rank([&](Impl& impl) { impl.verify(sequences, tokens, widths); }, true);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> kept) {
    each_rank([&](Impl& impl) { impl.commit(sequences, kept); }, false);
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::uint32_t k,
                     std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> samplers) {
    if (team_ && !impl_->model.head_divided()) {
        const RankBinding bind(impl_->device, 0);
        impl_->draft(sequences, anchors, k, drafts, confidence, samplers);
        return;
    }
    each_rank([&](Impl& impl) { impl.draft(sequences, anchors, k, drafts, confidence, samplers); },
              true);
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    each_rank([&](Impl& impl) { impl.snapshot(sequence, out); }, false);
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    each_rank([&](Impl& impl) { impl.restore(sequence, from); }, false);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    return impl_->rewind_reach(sequence, position);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    bool rewound = true;
    each_rank([&](Impl& impl) { rewound = impl.rewind(sequence, tokens) && rewound; }, false);
    return rewound;
}

} // namespace ninfer::models::muse_glimmer
