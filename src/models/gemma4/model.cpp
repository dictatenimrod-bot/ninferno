#include "models/gemma4/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/expert_parallel.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"

#include <algorithm>
#include <stdexcept>
#include <array>
#include <string>
#include <utility>

namespace ninfer::models::gemma4 {
namespace {

using qwen3_5::loading::Bindings;
using qwen3_5::loading::ParameterPiece;

// Zero bytes after a matrix whose rows are not whole 256-value steps: the integer matrix kernel
// reads past the last row's end (gguf_project, moe_matrix_product).
constexpr std::uint64_t kRowTail = 512;

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config,
                                 bool vision) {
    const auto resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("text", "tokenizer.json");
    out.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.chat_template_jinja    = resource("text", "chat_template.jinja");
    out.generation_config_json = resource("text", "generation_config.json");
    if (vision) { out.processor_config_json = resource("vision", "processor_config.json"); }
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within embedding rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

void tail(Bindings& b, WeightId id) {
    for (const auto& part : b.at(id).reference.binding.parts) {
        if (is_gguf(b.binder.geometry(part.object).format)) {
            b.binder.device_tail(part.object, kRowTail);
        }
    }
}

ParameterPiece rows_piece(std::uint64_t begin, std::uint64_t end) {
    return {ParameterPiece::Cut::Rows, {{begin, end}}};
}

ParameterPiece columns_piece(std::uint64_t begin, std::uint64_t end) {
    return {ParameterPiece::Cut::Columns, {{begin, end}}};
}

bool share_has_attention(const TensorShare& share) {
    return share.attention_positions || share.query_head_end > share.query_head_begin;
}

// A copy of a whole vector parameter for `rank`: rank 0 binds it as it is, another rank a piece
// that covers it.
WeightId bind_vector_replica(Bindings& b, const std::string& name, std::uint64_t width,
                             QType format, std::size_t rank) {
    if (rank == 0) { return b.direct(name, {width}, format); }
    return b.piece(name, {width}, {}, format, rank, columns_piece(0, width));
}

// A rank's share of one attention layer: the query heads it projects (every head when attention
// is divided by positions), the key and value rows of the KV heads they read (every KV head by
// positions), the matching input columns of the output projection, and its copies of the per-head
// norms.
AttentionWeights bind_attention_share(Bindings& b, const TextConfig& config, std::uint32_t layer,
                                      const std::string& p, const std::string& a,
                                      std::size_t rank, const TensorShare& share) {
    const bool full          = config.full_attention.at(layer);
    const std::uint64_t h    = config.hidden_size;
    const std::uint64_t d    = config.layer_head_dim(layer);
    const std::uint64_t kv   = config.layer_kv_heads(layer);
    const std::uint64_t q    = std::uint64_t(config.num_attention_heads) * d;
    const std::uint64_t group = config.num_attention_heads / kv;
    // A position-split rank merges the ranks' attention partials into every query head, so it
    // projects the complete attention output; the ranks no longer add output partials. Under
    // NINFER_GEMMA4_MTP_HEADSPLIT rank 0 holds the two assistant-tapped blocks whole as well: that
    // full KV run is the drafter's mirror, written by the target itself, bit for bit.
    const bool whole = share.attention_positions ||
                       (share.mtp_mirror_heads && assistant_tapped_layer(config, layer));
    std::uint64_t output_begin = std::uint64_t(share.query_head_begin) * d;
    std::uint64_t output_end   = std::uint64_t(share.query_head_end) * d;
    if (whole) {
        output_begin = 0;
        output_end   = q;
    }
    std::uint64_t query_begin = output_begin;
    std::uint64_t query_end   = output_end;
    std::uint64_t kv_begin    = std::uint64_t(share.query_head_begin / group) * d;
    std::uint64_t kv_end      = std::uint64_t(share.query_head_end / group) * d;
    if (whole) {
        query_begin = 0;
        query_end   = q;
        kv_begin    = 0;
        kv_end      = kv * d;
    }
    const std::vector<std::string> mixer{p + "mixer_input"};
    AttentionWeights out;
    out.query = b.piece(a + "query", {q, h}, mixer, {}, rank, rows_piece(query_begin, query_end));
    out.key   = b.piece(a + "key", {kv * d, h}, mixer, {}, rank, rows_piece(kv_begin, kv_end));
    if (!full) {
        out.value = b.piece(a + "value", {kv * d, h}, mixer, {}, rank,
                            rows_piece(kv_begin, kv_end));
    }
    out.output = b.piece(a + "output", {h, q}, {p + "attention_output"}, {}, rank,
                         columns_piece(output_begin, output_end));
    out.query_norm = bind_vector_replica(b, a + "query_norm", d, QType::FP32, rank);
    out.key_norm   = bind_vector_replica(b, a + "key_norm", d, QType::FP32, rank);
    return out;
}

// A rank's share of the dense FFN: its rows of gate and up, and those input columns of down.
void bind_dense_ffn_share(Bindings& b, const TextConfig& config, const std::string& p,
                          std::size_t rank, const TensorShare& share, WeightId& gate,
                          WeightId& up, WeightId& down) {
    const std::uint64_t h     = config.hidden_size;
    const std::uint64_t width = config.intermediate_size;
    const auto rows           = rows_piece(share.ffn_begin, share.ffn_end);
    gate = b.piece(p + "mlp/gate", {width, h}, {p + "mlp_input"}, {}, rank, rows);
    up   = b.piece(p + "mlp/up", {width, h}, {p + "mlp_input"}, {}, rank, rows);
    down = b.piece(p + "mlp/down", {h, width}, {p + "mlp_product"}, {}, rank,
                   columns_piece(share.ffn_begin, share.ffn_end));
    tail(b, down);
}

// Dense tensor parallelism: each rank's query heads and dense FFN rows, in proportion to
// `tensor_split` (evenly without one). The shared ends are the positions where every layer's
// projections can cut whole stored runs; attention cuts at whole KV-head groups in heads mode (the
// ranks holding attention are a prefix, the rest hold none) or at whole query heads in positions
// mode. With `single_rank_attention` (an assistant/MTP component, which reads the target's caches
// on rank 0) rank 0 keeps every attention head and the other ranks hold none; the dense FFN still
// divides. Validation against `config` and the allowed ends lives with the family config.
std::vector<TensorShare> plan_dense_tensor_shares(Bindings& b, const TextConfig& config,
                                                  const std::vector<double>& split,
                                                  TensorAttention tensor_attention,
                                                  std::size_t ranks, bool single_rank_attention) {
    if (config.moe) {
        throw std::invalid_argument(
            "Gemma 4 dense tensor parallelism requires a dense model (without MoE)");
    }
    if (ranks < 2 || ranks > kMaximumTensorRanks) {
        throw std::invalid_argument("Gemma 4 dense tensor parallelism supports 2 to " +
                                    std::to_string(kMaximumTensorRanks) + " devices");
    }
    std::vector<double> weights = split;
    if (weights.empty()) { weights.assign(ranks, 1.0); }
    if (weights.size() != ranks) {
        throw std::invalid_argument("--tensor-split needs one weight per device");
    }
    // An explicit --tensor-attention positions wins over the assistant's single-rank-attention
    // rule: with no drafter active the target's layers may be position-split. A drafter/spec that
    // reads the target's caches is refused by the executor, which needs every head on rank 0.
    const bool positions = tensor_attention == TensorAttention::Positions;
    const std::uint64_t h    = config.hidden_size;
    const std::uint64_t width = config.intermediate_size;
    const std::uint32_t heads = config.num_attention_heads;
    std::vector<bool> query_ok(heads + 1, true);
    std::vector<bool> ffn_ok(width + 1, true);
    for (std::uint32_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        const std::string p = "text/layers/" + std::to_string(layer) + "/";
        const std::string a = p + "attention/";
        const bool full      = config.full_attention.at(layer);
        const std::uint64_t d = config.layer_head_dim(layer);
        const std::uint64_t kv = config.layer_kv_heads(layer);
        const std::uint64_t q = std::uint64_t(heads) * d;
        const std::uint64_t group = heads / kv;
        const auto query_rows = b.row_ends(a + "query", {q, h});
        const auto key_rows   = b.row_ends(a + "key", {kv * d, h});
        const auto value_rows = full ? key_rows : b.row_ends(a + "value", {kv * d, h});
        const auto output_cols =
            b.column_ends(a + "output", {h, q}, {p + "attention_output"});
        for (std::uint32_t qh = 0; qh <= heads; ++qh) {
            if (!query_ok[qh]) { continue; }
            bool ok = false;
            if (positions) {
                ok = output_cols[std::uint64_t(qh) * d];
            } else if (qh % group == 0) {
                const std::uint64_t kv_heads = qh / group;
                ok = query_rows[std::uint64_t(qh) * d] && key_rows[kv_heads * d] &&
                     value_rows[kv_heads * d] && output_cols[std::uint64_t(qh) * d];
            }
            query_ok[qh] = ok;
        }
        const auto gate_rows = b.row_ends(p + "mlp/gate", {width, h});
        const auto up_rows   = b.row_ends(p + "mlp/up", {width, h});
        const auto down_cols = b.column_ends(p + "mlp/down", {h, width}, {p + "mlp_product"});
        for (std::uint64_t row = 0; row <= width; ++row) {
            if (!ffn_ok[row]) { continue; }
            ffn_ok[row] = row % 32 == 0 && gate_rows[row] && up_rows[row] && down_cols[row];
        }
    }
    query_ok.front() = query_ok.back() = true;
    ffn_ok.front() = ffn_ok.back() = true;
    std::vector<std::uint64_t> ffn_ends;
    for (std::uint64_t row = 1; row < width; ++row) {
        if (ffn_ok[row]) { ffn_ends.push_back(row); }
    }
    std::vector<std::uint64_t> query_ends;
    for (std::uint32_t qh = 1; qh < heads; ++qh) {
        if (query_ok[qh]) { query_ends.push_back(qh); }
    }
    // NINFER_GEMMA4_MTP_HEADSPLIT: divide the heads as in the no-assistant case, but keep the two
    // blocks the assistant reads whole on rank 0. The flag is only consulted for an MTP plan in
    // heads mode, so every other path (and the flag unset) is exactly as before.
    const bool mirror = mtp_headsplit_setting() && single_rank_attention && !positions;
    // A head-split rank must own its share of the attention matrices: there is no peer-weight path
    // for them. The user's --tensor-split still divides the heads, but the FFN rows are split
    // evenly so rank 1 can pay for the attention shard out of the room the FFN gives back. With
    // the flag unset this is the original single weight vector, byte for byte.
    std::vector<double> ffn_weights = mirror ? std::vector<double>(ranks, 1.0) : weights;
    if (mirror) {
        const auto override_weights = mtp_headsplit_ffn_weights();
        if (override_weights.size() == ranks) { ffn_weights = override_weights; }
    }
    const auto ffn = split_shares(width, ffn_ends, ffn_weights);
    std::vector<std::uint32_t> query_heads(ranks + 1, heads);
    if (single_rank_attention && !positions && !mirror) {
        query_heads[0] = 0; // rank 0 holds [0, heads), every later rank [heads, heads): none
    } else if (positions) {
        const auto split_query = split_shares(heads, query_ends, weights);
        for (std::size_t rank = 0; rank <= ranks; ++rank) {
            query_heads[rank] = static_cast<std::uint32_t>(split_query[rank]);
        }
    } else {
        const std::size_t attending = std::min<std::size_t>(ranks, query_ends.size() + 1);
        const std::vector<double> attending_weights(
            weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(attending));
        const auto split_query = split_shares(heads, query_ends, attending_weights);
        for (std::size_t rank = 0; rank <= attending; ++rank) {
            query_heads[rank] = static_cast<std::uint32_t>(split_query[rank]);
        }
    }
    std::vector<TensorShare> out;
    out.reserve(ranks);
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        out.push_back({.query_head_begin = query_heads[rank],
                       .query_head_end   = query_heads[rank + 1],
                       .ffn_begin        = static_cast<std::uint32_t>(ffn[rank]),
                       .ffn_end          = static_cast<std::uint32_t>(ffn[rank + 1]),
                       .attention_positions = positions,
                       .mtp_mirror_heads    = mirror && rank == 0});
    }
    validate_tensor_shares(config, out, ffn_ends, query_ends);
    return out;
}

// Resolve stored GGUF rows directly. Disk mode validates without materializing the bank.
// Host mode borrows the materializer's pinned parent. Neither path repacks model weights.
std::vector<ExpertBlob> expert_blobs(const artifact::Reader& reader,
                                    const artifact::ParameterReference& reference,
                                    const artifact::MaterializedArtifact& backing,
                                    std::uint64_t experts, std::uint64_t rows, std::uint64_t k,
                                    QType& format, std::uint64_t& row_bytes) {
    std::vector<ExpertBlob> result;
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1) {
        throw artifact::ArtifactError(reference.name + ": expert bank must be one stored region");
    }
    const auto& part = parts.front();
    const auto& geometry = reader.geometry(part.object);
    if (!is_gguf(geometry.format) || geometry.shape.size() != 2 || geometry.shape[1] != k ||
        part.begin % k || part.end - part.begin != experts * rows * k) {
        throw artifact::ArtifactError(reference.name + ": experts must be stored GGUF block rows");
    }
    format = geometry.format;
    const auto block = gguf_block_shape(format);
    if (k % block.elements) {
        throw artifact::ArtifactError(reference.name + ": partial stored quantization block");
    }
    row_bytes = k / block.elements * block.bytes;
    reader.validate_object(part.object);
    const auto start = part.begin / k * row_bytes;
    for (std::uint64_t e = 0; e < experts; ++e) {
        ExpertBlob blob;
        blob.bytes = rows * row_bytes;
        blob.zero_tail = kRowTail;
        const auto offset = start + e * blob.bytes;
        // A host expert the pinned block could not hold is read from the files, as on disk.
        if (reference.residency == artifact::Residency::PinnedOrFiles &&
            backing.pinned(part.object)) {
            const auto* parent = backing.pinned_parent(part.object).data;
            blob.pinned = parent + offset;
            blob.pinned_device = backing.pinned_device_alias(blob.pinned, std::size_t(blob.bytes));
            blob.pinned_region = reinterpret_cast<std::uintptr_t>(parent);
        } else {
            const auto logical = reader.directory().tensor(part.object).offset + offset;
            for (const auto& segment : reader.segments(logical, blob.bytes)) {
                blob.extents.push_back({segment.file_index, segment.file_offset, segment.bytes});
            }
        }
        result.push_back(std::move(blob));
    }
    return result;
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::optional<AssistantConfig> assistant_config,
             std::optional<AssistantWeights> assistant, VisionParts vision,
             std::vector<BoundWeight> bound, FrontendResources resources, InstanceInfo info,
             artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      assistant_config_(std::move(assistant_config)), assistant_(std::move(assistant)),
      vision_config_(std::move(vision.config)), vision_(std::move(vision.weights)),
      vision_placement_(vision.placement), bound_(std::move(bound)),
      resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

ops::WeightInput Model::input(WeightId id) const {
    const auto& parameter = weight(id);
    if (parameter.uses.size() != 1) {
        throw std::invalid_argument(parameter.name + ": a weight input needs exactly one use");
    }
    const auto& use = parameter.uses.front();
    return ops::WeightInput{parameter.view, use.policy, use.activation_input_divisor};
}

std::vector<double> default_expert_split(const artifact::Reader& reader, const LoadOptions& options,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed) {
    // A DSpine drafter and its head-write table sit on rank 0 too.
    std::vector<std::uint64_t> rank_free(free_bytes.begin(), free_bytes.end());
    if (!options.dspine.empty() && !rank_free.empty()) {
        const std::uint64_t drafter = dspine::weight_bytes(options.dspine) +
                                      dspine::head_write_bytes(dspine::read_config(options.dspine));
        rank_free.front() -= std::min(rank_free.front(), drafter);
    }
    return models::default_expert_split(
        reader,
        [&](std::string_view name) {
            return name.starts_with("text/") || (options.assistant && name.starts_with("mtp/")) ||
                   (options.vision == VisionPlacement::Device && name.starts_with("vision/")) ||
                   (!options.dflash.empty() && name.starts_with(options.dflash + "/"));
        },
        [](std::string_view name) {
            return name.ends_with("/moe/gate_up") || name.ends_with("/moe/down");
        },
        rank_free, speed);
}

bool is_gemma4(const artifact::Reader& reader) {
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "Gemma4ForCausalLM";
}

bool has_assistant(const artifact::Reader& reader) {
    return is_gemma4(reader) && reader.directory().components.contains("mtp");
}

bool has_vision(const artifact::Reader& reader) {
    return is_gemma4(reader) && reader.directory().components.contains("vision");
}

bool has_dflash(const artifact::Reader& reader, std::string_view component) {
    if (!is_gemma4(reader) || (component != "dflash" && component != "dspark")) { return false; }
    const auto& components = reader.directory().components;
    const auto found       = components.find(std::string(component));
    if (found == components.end()) { return false; }
    const auto& config = found->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "Gemma4DFlashDraftModel";
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_gemma4(reader)) {
        throw artifact::ArtifactError("the artifact's text component is not Gemma4ForCausalLM");
    }
    TextConfig config = parse_text_config(reader.directory().component("text").config);
    if (!options.dspine.empty()) {
        if (options.assistant) {
            throw std::invalid_argument("Gemma 4 drafts with one drafter: its assistant or a DSpine "
                                        "drafter");
        }
        dspine::check_target(dspine::read_config(options.dspine), config.hidden_size,
                             config.vocab_size, config.num_hidden_layers, "Gemma 4");
    }
    std::optional<dflash::Config> dflash_config;
    if (!options.dflash.empty()) {
        if (options.assistant || !options.dspine.empty()) {
            throw std::invalid_argument("Gemma 4 drafts with one drafter: its assistant, a DSpine "
                                        "drafter or its " + options.dflash + " drafter");
        }
        if (!has_dflash(reader, options.dflash)) {
            throw artifact::ArtifactError(
                "the artifact holds no Gemma 4 " + options.dflash + " drafter (convert with "
                "--components text," + options.dflash + " --source " + options.dflash + "=DIR)");
        }
        const dflash::Config& fc = dflash_config.emplace(
            dflash::parse_config(reader.directory().component(options.dflash).config));
        // Tap position p is block p's output: the hidden state after it.
        dflash::check_target(fc, config.hidden_size, config.vocab_size, config.num_hidden_layers,
                             "Gemma 4");
        if ((fc.markov_rank != 0) != (options.dflash == "dspark")) {
            throw artifact::ArtifactError("Gemma 4 " + options.dflash + ": a dspark drafter has "
                                          "the Markov head, a dflash drafter none");
        }
        if (fc.logit_softcap != config.final_logit_softcapping) {
            throw artifact::ArtifactError("Gemma 4 " + options.dflash + ": the drafter's soft cap "
                                          "is not the model's");
        }
    }
    const bool vision = options.vision != VisionPlacement::None;
    if (vision && !has_vision(reader)) {
        throw artifact::ArtifactError(
            "the artifact holds no Gemma 4 vision tower (convert with --components text,vision)");
    }
    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config, vision);
    Bindings b(binder);
    const bool offload = options.experts != ExpertResidency::Device;
    if (offload && !config.moe) {
        throw artifact::ArtifactError("Gemma 4: expert residency requires an MoE model");
    }
    // Expert parallelism: rank r holds owners[block][r] of every MoE block. Dense tensor
    // parallelism: rank r holds its attention heads and dense FFN rows.
    ExpertOwners owners;
    std::vector<TensorShare> dense_shares;
    if (!options.expert_split.empty()) {
        if (!config.moe) {
            throw std::invalid_argument("--tensor-parallel divides Gemma 4's experts over the "
                                        "devices: it needs an MoE model");
        }
        if (offload) {
            throw std::invalid_argument("--tensor-parallel divides Gemma 4's experts over the "
                                        "devices: it needs --expert-residency device");
        }
        if (options.expert_split.size() != device.size() || device.size() < 2) {
            throw std::invalid_argument("expert parallelism needs one share per device rank");
        }
        owners = place_experts(config.num_experts, config.num_hidden_layers,
                               split_shares(config.num_experts,
                                            unit_positions(config.num_experts, 1),
                                            options.expert_split),
                               options.expert_counts);
    } else if (!options.tensor_split.empty()) {
        if (!options.expert_counts.empty()) {
            throw std::invalid_argument("Gemma 4: an expert placement needs expert parallelism");
        }
        dense_shares = plan_dense_tensor_shares(
            b, config, options.tensor_split, options.tensor_attention, device.size(),
            has_assistant(reader));
    } else if (!options.expert_counts.empty()) {
        throw std::invalid_argument("Gemma 4: an expert placement needs expert parallelism");
    } else if (device.size() != 1) {
        throw std::invalid_argument("Gemma 4 runs on one device, or divides its experts over "
                                    "several with --tensor-parallel");
    }
    std::vector<std::array<artifact::ParameterReference, 2>> expert_references;
    const std::uint64_t h = config.hidden_size;
    TextWeights weights;
    weights.output_head = b.parameter("text/output_head", {config.vocab_size, h},
                                      {"text/final_hidden"});
    weights.final_norm  = b.direct("text/final_norm", {h}, QType::FP32);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        const bool full     = config.full_attention[i];
        const std::uint64_t d  = config.layer_head_dim(i);
        const std::uint64_t kv = config.layer_kv_heads(i);
        const std::uint64_t q  = std::uint64_t(config.num_attention_heads) * d;
        LayerWeights layer;
        layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
        layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.post_ffn_norm       = b.direct(p + "post_ffn_norm", {h}, QType::FP32);
        layer.layer_scalar        = b.direct(p + "layer_scalar", {1}, QType::FP32);
        if (!dense_shares.empty()) {
            layer.attention = bind_attention_share(b, config, i, p, a, 0, dense_shares[0]);
            bind_dense_ffn_share(b, config, p, 0, dense_shares[0], layer.mlp_gate, layer.mlp_up,
                                 layer.mlp_down);
            for (std::size_t rank = 1; rank < dense_shares.size(); ++rank) {
                RankLayerWeights share;
                share.input_norm =
                    bind_vector_replica(b, p + "input_norm", h, QType::FP32, rank);
                share.post_attention_norm =
                    bind_vector_replica(b, p + "post_attention_norm", h, QType::FP32, rank);
                share.ffn_norm =
                    bind_vector_replica(b, p + "ffn_norm", h, QType::FP32, rank);
                share.post_ffn_norm =
                    bind_vector_replica(b, p + "post_ffn_norm", h, QType::FP32, rank);
                share.layer_scalar =
                    bind_vector_replica(b, p + "layer_scalar", 1, QType::FP32, rank);
                if (share_has_attention(dense_shares[rank])) {
                    share.attention = bind_attention_share(b, config, i, p, a, rank,
                                                           dense_shares[rank]);
                }
                bind_dense_ffn_share(b, config, p, rank, dense_shares[rank], share.mlp_gate,
                                     share.mlp_up, share.mlp_down);
                layer.rank_shares.push_back(std::move(share));
            }
        } else {
            layer.attention.query     = b.parameter(a + "query", {q, h}, {p + "mixer_input"});
            layer.attention.key       = b.parameter(a + "key", {kv * d, h}, {p + "mixer_input"});
            if (!full) {
                layer.attention.value = b.parameter(a + "value", {kv * d, h},
                                                    {p + "mixer_input"});
            }
            layer.attention.output = b.parameter(a + "output", {h, q}, {p + "attention_output"});
            layer.attention.query_norm = b.direct(a + "query_norm", {d}, QType::FP32);
            layer.attention.key_norm   = b.direct(a + "key_norm", {d}, QType::FP32);
            const std::uint64_t width  = config.intermediate_size;
            layer.mlp_gate = b.parameter(p + "mlp/gate", {width, h}, {p + "mlp_input"});
            layer.mlp_up   = b.parameter(p + "mlp/up", {width, h}, {p + "mlp_input"});
            layer.mlp_down = b.parameter(p + "mlp/down", {h, width}, {p + "mlp_product"});
            tail(b, layer.mlp_down);
        }
        if (config.moe) {
            const std::uint64_t e = config.num_experts, w = config.moe_intermediate_size;
            const std::string m   = p + "moe/";
            MoeWeights moe;
            moe.mlp_post_norm = b.direct(p + "mlp/post_norm", {h}, QType::FP32);
            moe.pre_norm      = b.direct(m + "pre_norm", {h}, QType::FP32);
            moe.post_norm     = b.direct(m + "post_norm", {h}, QType::FP32);
            moe.router        = b.direct(m + "router", {e, h}, QType::FP32);
            moe.router_scale  = b.direct(m + "router_scale", {h}, QType::FP32);
            moe.expert_scale  = b.direct(m + "expert_scale", {e}, QType::FP32);
            if (offload) {
                const auto residency = options.experts == ExpertResidency::Host
                                           ? artifact::Residency::PinnedOrFiles
                                           : artifact::Residency::Values;
                expert_references.push_back({
                    binder.parameter(m + "gate_up", {e * 2 * w, h}, residency),
                    binder.parameter(m + "down", {e * h, w}, residency)});
                // Uses still belong to the family contract, even without a resident operand.
                for (const auto& use : {std::pair{m + "gate_up", m + "input"},
                                        std::pair{m + "down", m + "product"}}) {
                    const auto& contract = binder.use(use.first, use.second);
                    if (!contract.activation_policy || !contract.auxiliaries.empty()) {
                        throw artifact::ArtifactError(use.first +
                            ": streamed GGUF experts require an activation policy and no auxiliaries");
                    }
                }
            } else if (!owners.empty()) {
                for (std::size_t r = 0; r < device.size(); ++r) {
                    const auto held    = owners[i][r];
                    const auto gate_up = qwen3_5::loading::expert_rows(held, 2 * w);
                    const auto down    = qwen3_5::loading::expert_rows(held, h);
                    moe.gate_up_shares.push_back(
                        b.piece(m + "gate_up", {e * 2 * w, h}, {m + "input"}, {}, r, gate_up));
                    moe.down_shares.push_back(
                        b.piece(m + "down", {e * h, w}, {m + "product"}, {}, r, down));
                    tail(b, moe.down_shares.back());
                    tail(b, moe.gate_up_shares.back());
                }
            } else {
                moe.gate_up = b.parameter(m + "gate_up", {e * 2 * w, h}, {m + "input"});
                moe.down = b.parameter(m + "down", {e * h, w}, {m + "product"});
                tail(b, *moe.down);
                tail(b, *moe.gate_up);
            }
            layer.moe = moe;
        }
        weights.layers.push_back(std::move(layer));
    }
    std::optional<AssistantConfig> assistant_config;
    std::optional<AssistantWeights> assistant;
    if (options.assistant) {
        if (!has_assistant(reader)) {
            throw artifact::ArtifactError(
                "the artifact holds no Gemma 4 assistant (convert with --components text,mtp)");
        }
        const AssistantConfig& ac = assistant_config.emplace(
            parse_assistant_config(reader.directory().component("mtp").config, config));
        const std::uint64_t ah = ac.hidden_size;
        AssistantWeights aw;
        aw.output_head     = b.parameter("mtp/output_head", {ac.vocab_size, ah},
                                         {"mtp/final_hidden"});
        aw.final_norm      = b.direct("mtp/final_norm", {ah}, QType::FP32);
        aw.pre_projection  = b.parameter("mtp/pre_projection", {ah, 2 * h}, {"mtp/stem_input"});
        aw.post_projection = b.parameter("mtp/post_projection", {h, ah}, {"mtp/final_hidden"});
        for (std::uint32_t i = 0; i < ac.full_attention.size(); ++i) {
            const std::string p = "mtp/layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            const std::uint64_t d =
                ac.full_attention[i] ? config.global_head_dim : config.head_dim;
            const std::uint64_t q = std::uint64_t(ac.num_attention_heads) * d;
            AssistantLayerWeights layer;
            layer.input_norm          = b.direct(p + "input_norm", {ah}, QType::FP32);
            layer.post_attention_norm = b.direct(p + "post_attention_norm", {ah}, QType::FP32);
            layer.ffn_norm            = b.direct(p + "ffn_norm", {ah}, QType::FP32);
            layer.post_ffn_norm       = b.direct(p + "post_ffn_norm", {ah}, QType::FP32);
            layer.layer_scalar        = b.direct(p + "layer_scalar", {1}, QType::FP32);
            layer.query      = b.parameter(a + "query", {q, ah}, {p + "mixer_input"});
            layer.query_norm = b.direct(a + "query_norm", {d}, QType::FP32);
            layer.output     = b.parameter(a + "output", {ah, q}, {p + "attention_output"});
            const std::uint64_t width = ac.intermediate_size;
            layer.mlp_gate = b.parameter(p + "mlp/gate", {width, ah}, {p + "mlp_input"});
            layer.mlp_up   = b.parameter(p + "mlp/up", {width, ah}, {p + "mlp_input"});
            layer.mlp_down = b.parameter(p + "mlp/down", {ah, width}, {p + "mlp_product"});
            tail(b, layer.mlp_down);
            aw.layers.push_back(std::move(layer));
        }
        assistant = std::move(aw);
    }
    Model::VisionParts vision_parts;
    if (vision) {
        const VisionConfig& vc = vision_parts.config.emplace(
            parse_vision_config(reader.directory().component("vision").config, config));
        const auto residency = options.vision == VisionPlacement::Host     ? artifact::Residency::Host
                               : options.vision == VisionPlacement::Pinned ? artifact::Residency::Pinned
                                                                           : artifact::Residency::Device;
        const std::uint64_t vh = vc.hidden_size, vw = vc.intermediate_size;
        const std::uint64_t d  = vc.head_dim;
        const auto matrix = [&](const std::string& name, artifact::Shape shape,
                                const std::string& input) {
            return b.parameter(name, std::move(shape), {input}, QType::BF16, residency);
        };
        const auto vector = [&](const std::string& name, std::uint64_t n) {
            return b.direct(name, {n}, QType::FP32, residency);
        };
        VisionWeights vw_;
        vw_.patch_embedding = matrix("vision/patch_embedding", {vh, vc.patch_features()},
                                     "vision/patches");
        vw_.position_table  = b.direct("vision/position_table",
                                       {2 * std::uint64_t(vc.position_embedding_size), vh},
                                       QType::BF16, residency);
        vw_.projection      = matrix("vision/projection", {vc.projection_dim, vh},
                                     "vision/soft_tokens");
        if (vc.standardize) {
            vw_.std_bias  = vector("vision/std_bias", vh);
            vw_.std_scale = vector("vision/std_scale", vh);
        }
        for (std::uint32_t i = 0; i < vc.num_hidden_layers; ++i) {
            const std::string p = "vision/layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            VisionLayerWeights layer;
            layer.input_norm          = vector(p + "input_norm", vh);
            layer.post_attention_norm = vector(p + "post_attention_norm", vh);
            layer.ffn_norm            = vector(p + "ffn_norm", vh);
            layer.post_ffn_norm       = vector(p + "post_ffn_norm", vh);
            layer.query               = matrix(a + "query", {vh, vh}, p + "mixer_input");
            layer.key                 = matrix(a + "key", {vh, vh}, p + "mixer_input");
            layer.value               = matrix(a + "value", {vh, vh}, p + "mixer_input");
            layer.output              = matrix(a + "output", {vh, vh}, p + "attention_output");
            layer.query_norm          = vector(a + "query_norm", d);
            layer.key_norm            = vector(a + "key_norm", d);
            layer.mlp_gate            = matrix(p + "mlp/gate", {vw, vh}, p + "mlp_input");
            layer.mlp_up              = matrix(p + "mlp/up", {vw, vh}, p + "mlp_input");
            layer.mlp_down            = matrix(p + "mlp/down", {vh, vw}, p + "mlp_product");
            vw_.layers.push_back(layer);
        }
        vision_parts.weights   = std::move(vw_);
        vision_parts.placement = options.vision;
    }
    // A DFlash or DSpark drafter on rank 0: its projections in the formats the converter chose,
    // its norms and Markov tables BF16.
    struct DFlashLayerIds {
        WeightId input_norm, post_attention_norm, query_norm, key_norm;
        WeightId query, key, value, output, gate, up, down;
    };
    struct DFlashIds {
        WeightId context_norm, final_norm, feature_projection;
        std::optional<WeightId> markov_embedding, markov_output;
        std::vector<DFlashLayerIds> layers;
    };
    std::optional<DFlashIds> dflash_ids;
    if (dflash_config) {
        const dflash::Config& fc = *dflash_config;
        const std::uint64_t dq = fc.query_width(), dkv = fc.key_width();
        const std::uint64_t inner = fc.intermediate_size;
        const auto bf16 = [&](const std::string& name, artifact::Shape shape) {
            return b.direct(name, std::move(shape), QType::BF16);
        };
        DFlashIds& ids = dflash_ids.emplace();
        const std::string n = options.dflash + "/";
        ids.context_norm    = bf16(n + "context_norm", {h});
        ids.final_norm      = bf16(n + "final_norm", {h});
        ids.feature_projection =
            b.parameter(n + "feature_projection", {h, std::uint64_t(fc.taps()) * h},
                        {n + "target_features"});
        if (fc.markov_rank != 0) {
            ids.markov_embedding = bf16(n + "markov/embedding", {fc.vocab_size, fc.markov_rank});
            ids.markov_output    = bf16(n + "markov/output", {fc.vocab_size, fc.markov_rank});
        }
        for (std::uint32_t i = 0; i < fc.num_hidden_layers; ++i) {
            const std::string p = n + "layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            DFlashLayerIds layer;
            layer.input_norm          = bf16(p + "input_norm", {h});
            layer.post_attention_norm = bf16(p + "post_attention_norm", {h});
            layer.query_norm          = bf16(a + "query_norm", {fc.head_dim});
            layer.key_norm            = bf16(a + "key_norm", {fc.head_dim});
            layer.query  = b.parameter(a + "query", {dq, h}, {p + "attention_input"});
            layer.key    = b.parameter(a + "key", {dkv, h}, {p + "attention_input"});
            layer.value  = b.parameter(a + "value", {dkv, h}, {p + "attention_input"});
            layer.output = b.parameter(a + "output", {h, dq}, {a + "output_input"});
            layer.gate   = b.parameter(p + "mlp/gate", {inner, h}, {p + "mlp_input"});
            layer.up     = b.parameter(p + "mlp/up", {inner, h}, {p + "mlp_input"});
            layer.down   = b.parameter(p + "mlp/down", {h, inner}, {p + "mlp_product"});
            ids.layers.push_back(layer);
        }
    }
    InstanceInfo info;
    info.name            = reader.directory().metadata.value("name", std::string("Gemma 4"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    auto backing =
        artifact::materialize(reader, std::move(materialization), device, observer, nullptr,
                              {.files_after_bytes    = options.expert_host_bytes,
                               .device_shortage_hint = qwen3_5::loading::device_experts_hint(
                                   options.experts, config.moe)});
    auto bound   = qwen3_5::loading::resolve_weights(std::move(pending), backing);
    std::vector<ExpertBanks> expert_banks;
    for (const auto& reference : expert_references) {
        ExpertBanks bank;
        auto gu = expert_blobs(reader, reference[0], backing, config.num_experts,
                               2 * config.moe_intermediate_size, h,
                               bank.gate_up_type, bank.gate_up_row_bytes);
        auto down = expert_blobs(reader, reference[1], backing, config.num_experts,
                                 h, config.moe_intermediate_size,
                                 bank.down_type, bank.down_row_bytes);
        for (std::size_t e = 0; e < gu.size(); ++e) {
            bank.delivery.experts.push_back({std::move(gu[e]), std::move(down[e])});
        }
        bank.delivery.aliases = {{0, 0}, {0, config.moe_intermediate_size * bank.gate_up_row_bytes},
                                 {0, 0}, {1, 0}};
        expert_banks.push_back(std::move(bank));
    }
    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                            std::move(assistant_config), std::move(assistant),
                                            std::move(vision_parts), std::move(bound),
                                            std::move(resources), std::move(info),
                                            std::move(backing)));
    model->expert_residency_ = options.experts;
    model->tensor_shares_    = std::move(dense_shares);
    model->expert_owners_    = std::move(owners);
    model->expert_banks_ = std::move(expert_banks);
    if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
        for (const auto& file : reader.directory().files) {
            model->expert_files_.push_back(file.path ? options.artifact.parent_path() / *file.path
                                                     : options.artifact);
        }
    }
    if (!options.dspine.empty()) {
        model->dspine_ = dspine::load_model(options.dspine, device, observer);
    }
    if (dflash_ids) {
        const auto tensor = [&](WeightId id, std::initializer_list<std::int32_t> extents) {
            const Tensor t = weight_tensor(model->weight(id).view, extents);
            if (t.dtype != DType::BF16) {
                throw artifact::ArtifactError(model->weight(id).name + ": must be BF16");
            }
            return t;
        };
        const auto linear = [&](WeightId id) {
            return ops::prepare_linear_weight(model->input(id));
        };
        DFlashDrafter& drafter = model->dflash_.emplace();
        drafter.component      = options.dflash;
        drafter.config         = std::move(*dflash_config);
        const dflash::Config& fc = drafter.config;
        const auto hh = std::int32_t(h), d = std::int32_t(fc.head_dim);
        dflash::Operands& p  = drafter.operands;
        p.context_norm       = tensor(dflash_ids->context_norm, {hh});
        p.final_norm         = tensor(dflash_ids->final_norm, {hh});
        p.feature_projection = linear(dflash_ids->feature_projection);
        if (dflash_ids->markov_embedding) {
            const auto rank = std::int32_t(fc.markov_rank), rows = std::int32_t(fc.vocab_size);
            p.markov_embedding = tensor(*dflash_ids->markov_embedding, {rank, rows});
            p.markov_output    = tensor(*dflash_ids->markov_output, {rank, rows});
        }
        for (const auto& lw : dflash_ids->layers) {
            dflash::LayerOperands l;
            l.input_norm          = tensor(lw.input_norm, {hh});
            l.post_attention_norm = tensor(lw.post_attention_norm, {hh});
            l.query_norm          = tensor(lw.query_norm, {d});
            l.key_norm            = tensor(lw.key_norm, {d});
            l.query               = linear(lw.query);
            l.key                 = linear(lw.key);
            l.value               = linear(lw.value);
            l.output              = linear(lw.output);
            l.gate                = linear(lw.gate);
            l.up                  = linear(lw.up);
            l.down                = linear(lw.down);
            p.layers.push_back(std::move(l));
        }
    }
    return model;
}

} // namespace ninfer::models::gemma4
