#include "models/muse_glimmer/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"
#include "ops/common/device_tier.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::muse_glimmer {
namespace {

using qwen3_5::loading::Bindings;
using qwen3_5::loading::ParameterPiece;

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config, bool vision) {
    const auto resource = [&](std::string_view role, std::string_view component = "text") {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    if (vision) { out.processor_config_json = resource("processor_config.json", "vision"); }
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within the head's scored rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

bool component_is(const artifact::Reader& reader, std::string_view component,
                  std::string_view architecture) {
    const auto& components = reader.directory().components;
    const auto found       = components.find(std::string(component));
    if (found == components.end()) { return false; }
    const auto& config = found->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0].is_string() &&
           config.at("architectures")[0].get_ref<const std::string&>() == architecture;
}

ParameterPiece rows_range(std::uint64_t begin, std::uint64_t end) {
    return {ParameterPiece::Cut::Rows, {{begin, end}}};
}

ParameterPiece columns_range(std::uint64_t begin, std::uint64_t end) {
    return {ParameterPiece::Cut::Columns, {{begin, end}}};
}

WeightId bind_vector_replica(Bindings& b, const std::string& name, std::uint64_t width,
                             QType format, std::size_t rank) {
    return b.piece(name, {width}, {}, format, rank, columns_range(0, width));
}

// Each rank's contiguous KV heads (with their query heads) and dense FFN rows in proportion to
// the split weights, ending where every layer's stored projections permit a cut.
std::vector<TensorShare> plan_tensor_shares(Bindings& b, const TextConfig& config,
                                            const LoadOptions& options, std::size_t ranks) {
    if (ranks < 2) { throw std::invalid_argument("Muse Glimmer TP needs two or more ranks"); }
    std::vector<double> weights = options.tensor_split;
    if (weights.empty()) { weights.assign(ranks, 1.0); }
    if (weights.size() != ranks) {
        throw std::invalid_argument("--tensor-split needs one weight per device");
    }
    for (const double w : weights) {
        if (!(std::isfinite(w) && w > 0)) {
            throw std::invalid_argument("--tensor-split weights must be positive and finite");
        }
    }
    const auto h      = config.hidden_size;
    const auto d      = config.head_dim;
    const auto q      = config.query_width();
    const auto kv     = config.key_width();
    const auto width  = config.intermediate_size;
    const auto heads  = config.num_attention_heads;
    const auto kvh    = config.num_key_value_heads;
    const auto group  = heads / kvh;
    std::vector<std::uint64_t> kv_allowed;
    for (std::uint32_t k = 1; k < kvh; ++k) { kv_allowed.push_back(k); }
    std::vector<bool> qh_allowed(heads + 1, true);
    std::vector<std::uint64_t> ffn_allowed;
    for (std::uint64_t r = 1; r < width; ++r) { ffn_allowed.push_back(r); }
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        const auto qr = b.row_ends(a + "query", {q, h});
        const auto kr = b.row_ends(a + "key", {kv, h});
        const auto vr = b.row_ends(a + "value", {kv, h});
        const auto gr = b.row_ends(a + "gate", {q, h});
        const auto oc = b.column_ends(a + "output", {h, q}, {a + "gated_output"});
        for (std::uint32_t k = 1; k < heads; ++k) {
            qh_allowed[k] = qh_allowed[k] && qr[k * d] && gr[k * d] && oc[k * d];
        }
        std::erase_if(kv_allowed, [&](std::uint64_t k) {
            return !(qr[k * group * d] && gr[k * group * d] && kr[k * d] && vr[k * d] &&
                     oc[k * group * d]);
        });
        const auto gate = b.row_ends(p + "mlp/gate", {width, h});
        const auto up   = b.row_ends(p + "mlp/up", {width, h});
        const auto down = b.column_ends(p + "mlp/down", {h, width}, {p + "mlp_product"});
        std::erase_if(ffn_allowed, [&](std::uint64_t r) {
            return !(gate[r] && up[r] && down[r]);
        });
    }
    // More ranks than KV heads: replicate the KV heads across the extra ranks instead of
    // splitting a head, and divide each KV head's query heads between its replicas. Ranks are
    // mapped round-robin onto the heads and then the sub-groups, so every replicate count and
    // query-head slice matches only when the rank count is a multiple of the KV head count. The
    // group's query heads must divide evenly between the replicas.
    const bool replicated_attention = ranks > kvh;
    if (replicated_attention && ranks % kvh != 0) {
        throw std::invalid_argument(
            "Muse Glimmer: tensor parallel with more ranks than KV heads needs a rank count "
            "divisible by the KV head count (" + std::to_string(kvh) + "); got " +
            std::to_string(ranks));
    }
    std::vector<std::uint64_t> kv_parts;
    if (replicated_attention) {
        if (kv_allowed.size() + 1 != kvh) {
            throw std::invalid_argument("Muse Glimmer: tensor parallel can only replicate "
                                        "whole KV heads when every head boundary is a legal cut");
        }
        if (group % (ranks / kvh) != 0) {
            throw std::invalid_argument(
                "Muse Glimmer: " + std::to_string(group) + " query heads per KV head do not "
                "divide over " + std::to_string(ranks / kvh) + " tensor-parallel replicas");
        }
    } else {
        kv_parts = split_shares(kvh, kv_allowed, weights);
    }
    const auto ffn_parts = split_shares(width, ffn_allowed, weights);
    std::vector<TensorShare> out(ranks);
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        const std::uint32_t head_begin =
            replicated_attention ? static_cast<std::uint32_t>(rank % kvh)
                                 : static_cast<std::uint32_t>(kv_parts[rank]);
        const std::uint32_t head_end =
            replicated_attention ? head_begin + 1 : static_cast<std::uint32_t>(kv_parts[rank + 1]);
        std::uint32_t q_begin = head_begin * static_cast<std::uint32_t>(group);
        std::uint32_t q_end   = head_end * static_cast<std::uint32_t>(group);
        if (replicated_attention) {
            const std::uint32_t replicas = static_cast<std::uint32_t>(ranks / kvh);
            const std::uint32_t per      = static_cast<std::uint32_t>(group) / replicas;
            q_begin += static_cast<std::uint32_t>(rank / kvh) * per;
            q_end = q_begin + per;
            if (!qh_allowed[q_begin] || (q_end < heads && !qh_allowed[q_end])) {
                throw std::invalid_argument(
                    "Muse Glimmer: tensor parallel cannot split the query heads between the "
                    "KV-head replicas at legal stored cuts");
            }
        }
        out[rank] = {.kv_head_begin    = head_begin,
                     .kv_head_end      = head_end,
                     .query_head_begin = q_begin,
                     .query_head_end   = q_end,
                     .ffn_begin        = static_cast<std::uint32_t>(ffn_parts[rank]),
                     .ffn_end          = static_cast<std::uint32_t>(ffn_parts[rank + 1])};
    }
    return out;
}

// One rank's share of one text block: replicas of the centered norms, the query/key/value/gate
// rows of its KV heads (one fused parent), the matching columns of the output projection, its rows
// of the fused gate/up parent and their input columns of down.
LayerWeights bind_layer_share(Bindings& b, const TextConfig& config, std::uint32_t i,
                              std::size_t rank, const TensorShare& share) {
    const std::uint64_t h     = config.hidden_size;
    const std::uint64_t d     = config.head_dim;
    const std::uint64_t q     = config.query_width();
    const std::uint64_t kv    = config.key_width();
    const std::uint64_t width = config.intermediate_size;
    const std::uint64_t group = config.num_attention_heads / config.num_key_value_heads;
    const std::uint64_t q_begin = std::uint64_t(share.query_head_begin) * d;
    const std::uint64_t q_end   = std::uint64_t(share.query_head_end) * d;
    const std::uint64_t kv_begin = std::uint64_t(share.kv_head_begin) * d;
    const std::uint64_t kv_end   = std::uint64_t(share.kv_head_end) * d;
    const std::string p = "text/layers/" + std::to_string(i) + "/";
    const std::string a = p + "attention/";
    LayerWeights layer;
    if (rank == 0) {
        layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
        layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.post_ffn_norm       = b.direct(p + "post_ffn_norm", {h}, QType::FP32);
    } else {
        layer.input_norm = bind_vector_replica(b, p + "input_norm", h, QType::FP32, rank);
        layer.post_attention_norm =
            bind_vector_replica(b, p + "post_attention_norm", h, QType::FP32, rank);
        layer.ffn_norm      = bind_vector_replica(b, p + "ffn_norm", h, QType::FP32, rank);
        layer.post_ffn_norm = bind_vector_replica(b, p + "post_ffn_norm", h, QType::FP32, rank);
    }
    const std::vector<std::string> attn_input{p + "attention_input"};
    const std::array<Bindings::JointPart, 4> attention_parts{
        Bindings::JointPart{a + "query", {q, h}, attn_input},
        Bindings::JointPart{a + "key", {kv, h}, attn_input},
        Bindings::JointPart{a + "value", {kv, h}, attn_input},
        Bindings::JointPart{a + "gate", {q, h}, attn_input}};
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 4> attention_ranges{
        std::pair{q_begin, q_end}, std::pair{kv_begin, kv_end},
        std::pair{kv_begin, kv_end}, std::pair{q_begin, q_end}};
    const auto qkvg = b.joint_rows(attention_parts, attention_ranges, rank);
    layer.query  = qkvg[0];
    layer.key    = qkvg[1];
    layer.value  = qkvg[2];
    layer.gate   = qkvg[3];
    layer.output = b.piece(a + "output", {h, q}, {a + "gated_output"}, {}, rank,
                           columns_range(q_begin, q_end));
    const std::vector<std::string> mlp_input{p + "mlp_input"};
    const std::array<Bindings::JointPart, 2> mlp_parts{
        Bindings::JointPart{p + "mlp/gate", {width, h}, mlp_input},
        Bindings::JointPart{p + "mlp/up", {width, h}, mlp_input}};
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 2> mlp_ranges{
        std::pair{std::uint64_t(share.ffn_begin), std::uint64_t(share.ffn_end)},
        std::pair{std::uint64_t(share.ffn_begin), std::uint64_t(share.ffn_end)}};
    const auto gate_up = b.joint_rows(mlp_parts, mlp_ranges, rank);
    layer.mlp_gate = gate_up[0];
    layer.mlp_up   = gate_up[1];
    layer.mlp_down =
        b.piece(p + "mlp/down", {h, width}, {p + "mlp_product"}, {}, rank,
                columns_range(share.ffn_begin, share.ffn_end));
    return layer;
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

ops::WeightInput Model::input(WeightId id) const {
    const auto& parameter = weight(id);
    if (parameter.uses.size() != 1) {
        throw std::invalid_argument(parameter.name + ": a weight input needs exactly one use");
    }
    const auto& use = parameter.uses.front();
    return ops::WeightInput{parameter.view, use.policy, use.activation_input_divisor};
}

bool is_muse_glimmer(const artifact::Reader& reader) {
    return component_is(reader, "text", "MuseGlimmerForCausalLM");
}

bool has_vision(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && component_is(reader, "vision", "MuseGlimmerVisionModel");
}

bool has_dflash2(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && component_is(reader, "dflash2", "MuseGlimmerDFlash2");
}

bool has_ablation(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && component_is(reader, "ablation", "MuseGlimmerAblation");
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_muse_glimmer(reader)) {
        throw artifact::ArtifactError("the artifact's text component is not MuseGlimmerForCausalLM");
    }
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Muse Glimmer runs on one device, or divides its dense "
                                    "layers over several with --tensor-parallel");
    }
    if (options.vision && !has_vision(reader)) {
        throw artifact::ArtifactError("the artifact has no Muse Glimmer vision tower (convert "
                                      "with --components text,vision)");
    }
    if (options.dflash2 && !has_dflash2(reader)) {
        throw artifact::ArtifactError("the artifact has no Muse Glimmer DFlash2 drafter (convert "
                                      "with --components text,dflash2 and --source dflash2=...)");
    }
    TextConfig config = parse_text_config(reader.directory().component("text").config);
    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config, options.vision);
    Bindings b(binder);
    const std::uint64_t h = config.hidden_size, d = config.head_dim;
    const std::uint64_t q = config.query_width(), kv = config.key_width();
    const std::uint64_t width = config.intermediate_size, rows = config.padded_vocab_size;
    TextWeights weights;
    weights.token_embedding = b.parameter("text/token_embedding", {rows, h});
    weights.output_head     = b.parameter("text/output_head", {rows, h}, {"text/final_hidden"});
    weights.final_norm      = b.direct("text/final_norm", {h}, QType::FP32);
    std::vector<TensorShare> shares;
    std::vector<RankTextWeights> rank_text;
    std::vector<std::uint64_t> head_rows;
    if (options.tensor_parallel) {
        shares = plan_tensor_shares(b, config, options, device.size());
        rank_text.resize(device.size());
        rank_text[0].final_norm = weights.final_norm;
        for (std::size_t rank = 1; rank < device.size(); ++rank) {
            rank_text[rank].final_norm =
                bind_vector_replica(b, "text/final_norm", h, QType::FP32, rank);
        }
        // The head's rows divided in proportion to the split, ending on stored 128-row tiles: each
        // rank projects its rows for decode and verification (rank 0 keeps the full head too, as
        // the DFlash2 drafter reads every row).
        std::vector<double> head_weights = options.tensor_split;
        if (head_weights.empty()) { head_weights.assign(device.size(), 1.0); }
        const std::vector<bool> head_allowed = b.row_ends("text/output_head", {rows, h});
        std::vector<std::uint64_t> head_ends;
        for (std::uint64_t row = 128; row < rows; row += 128) {
            if (head_allowed[row]) { head_ends.push_back(row); }
        }
        head_rows = split_shares(rows, head_ends, head_weights);
        for (std::size_t rank = 0; rank < device.size(); ++rank) {
            rank_text[rank].output_head =
                b.piece("text/output_head", {rows, h}, {"text/final_hidden"}, {}, rank,
                        rows_range(head_rows[rank], head_rows[rank + 1]));
        }
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            weights.layers.push_back(bind_layer_share(b, config, i, 0, shares[0]));
            for (std::size_t rank = 1; rank < device.size(); ++rank) {
                rank_text[rank].layers.push_back(bind_layer_share(b, config, i, rank, shares[rank]));
            }
        }
        rank_text[0].layers = weights.layers;
    } else {
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const std::string p = "text/layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            LayerWeights layer;
            layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
            layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
            layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
            layer.post_ffn_norm       = b.direct(p + "post_ffn_norm", {h}, QType::FP32);
            layer.query    = b.parameter(a + "query", {q, h}, {p + "attention_input"});
            layer.key      = b.parameter(a + "key", {kv, h}, {p + "attention_input"});
            layer.value    = b.parameter(a + "value", {kv, h}, {p + "attention_input"});
            layer.gate     = b.parameter(a + "gate", {q, h}, {p + "attention_input"});
            layer.output   = b.parameter(a + "output", {h, q}, {a + "gated_output"});
            layer.mlp_gate = b.parameter(p + "mlp/gate", {width, h}, {p + "mlp_input"});
            layer.mlp_up   = b.parameter(p + "mlp/up", {width, h}, {p + "mlp_input"});
            layer.mlp_down = b.parameter(p + "mlp/down", {h, width}, {p + "mlp_product"});
            weights.layers.push_back(layer);
        }
    }
    std::optional<VisionConfig> vision_config;
    std::optional<VisionWeights> vision;
    if (options.vision) {
        const VisionConfig& vc = vision_config.emplace(
            parse_vision_config(reader.directory().component("vision").config, config));
        const std::uint64_t vh = vc.hidden_size, inner = vc.intermediate_size;
        const std::uint64_t patch =
            3ull * vc.patch_temporal * vc.patch_size * vc.patch_size;
        const std::uint64_t cells  = std::uint64_t(vc.pos_emb_height) * vc.pos_emb_width;
        const std::uint64_t merged = vc.out_hidden_size, adapter = vc.projector_hidden_size;
        const std::string v = "vision/";
        VisionWeights& vw  = vision.emplace();
        const auto fp32    = [&](const std::string& name, std::uint64_t n) {
            return b.direct(name, {n}, QType::FP32);
        };
        vw.patch_embedding = b.parameter(v + "patch_embedding", {vh, patch}, {v + "patches"});
        vw.position_table  = b.direct(v + "position_table", {cells, vh}, QType::BF16);
        vw.ln_pre_weight   = fp32(v + "ln_pre/weight", vh);
        vw.ln_pre_bias     = fp32(v + "ln_pre/bias", vh);
        vw.ln_post_weight  = fp32(v + "ln_post/weight", vh);
        vw.ln_post_bias    = fp32(v + "ln_post/bias", vh);
        for (std::uint32_t i = 0; i < vc.num_hidden_layers; ++i) {
            const std::string p = v + "layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            VisionLayerWeights l;
            l.norm1_weight = fp32(p + "norm1/weight", vh);
            l.norm1_bias   = fp32(p + "norm1/bias", vh);
            l.norm2_weight = fp32(p + "norm2/weight", vh);
            l.norm2_bias   = fp32(p + "norm2/bias", vh);
            l.query        = b.parameter(a + "query", {vh, vh}, {p + "attention_input"});
            l.key          = b.parameter(a + "key", {vh, vh}, {p + "attention_input"});
            l.value        = b.parameter(a + "value", {vh, vh}, {p + "attention_input"});
            l.output       = b.parameter(a + "output", {vh, vh}, {a + "output_input"});
            l.query_bias   = fp32(a + "query_bias", vh);
            l.key_bias     = fp32(a + "key_bias", vh);
            l.value_bias   = fp32(a + "value_bias", vh);
            l.output_bias  = fp32(a + "output_bias", vh);
            l.fc1          = b.parameter(p + "mlp/fc1", {inner, vh}, {p + "mlp_input"});
            l.fc1_bias     = fp32(p + "mlp/fc1_bias", inner);
            l.fc2          = b.parameter(p + "mlp/fc2", {vh, inner}, {p + "mlp_product"});
            l.fc2_bias     = fp32(p + "mlp/fc2_bias", vh);
            vw.layers.push_back(l);
        }
        vw.adapter_fc1 = b.parameter(v + "adapter/fc1", {adapter, merged}, {v + "merged"});
        vw.adapter_fc2 = b.parameter(v + "adapter/fc2", {adapter, adapter}, {v + "adapter/hidden"});
        vw.projection  = b.parameter(v + "projection", {h, adapter}, {v + "adapter/output"});
    }
    // The DFlash2 drafter: its projections NVFP4 as the release stores them, its norms,
    // convolution bases and the selector's codebooks BF16.
    std::optional<dflash2::Config> dflash2_config;
    struct DFlash2LayerIds {
        WeightId input_norm, post_attention_norm, query_norm, key_norm, attention_base, mlp_base;
        WeightId query, key, value, output, gate, up, down, attention_projection, mlp_projection;
    };
    struct DFlash2Ids {
        WeightId context_norm, final_norm, feature_projection, selector_projection, predecessor,
            successor;
        std::vector<DFlash2LayerIds> layers;
    };
    std::optional<DFlash2Ids> dflash2_ids;
    if (options.dflash2) {
        const dflash2::Config& fc = dflash2_config.emplace(
            parse_dflash2_config(reader.directory().component("dflash2").config, config));
        const std::uint64_t dq = fc.query_width(), dkv = fc.key_width();
        const std::uint64_t inner = fc.intermediate_size, rank = fc.selector_rank;
        const std::uint64_t coefficients = 4 * std::uint64_t(fc.conv_groups());
        const auto bf16 = [&](const std::string& name, artifact::Shape shape) {
            return b.direct(name, std::move(shape), QType::BF16);
        };
        DFlash2Ids& ids = dflash2_ids.emplace();
        const std::string n = "dflash2/";
        ids.context_norm = bf16(n + "context_norm", {h});
        ids.final_norm   = bf16(n + "final_norm", {h});
        ids.feature_projection =
            b.parameter(n + "feature_projection", {h, std::uint64_t(fc.taps()) * h},
                        {n + "target_features"});
        ids.selector_projection = b.parameter(n + "candidate_selector/hidden_projection",
                                              {rank, h}, {n + "final_hidden"});
        ids.predecessor =
            bf16(n + "candidate_selector/predecessor_codebook", {fc.vocab_size, rank});
        ids.successor = bf16(n + "candidate_selector/successor_codebook", {fc.vocab_size, rank});
        for (std::uint32_t i = 0; i < fc.num_hidden_layers; ++i) {
            const std::string p = n + "layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            DFlash2LayerIds layer;
            layer.input_norm          = bf16(p + "input_norm", {h});
            layer.post_attention_norm = bf16(p + "post_attention_norm", {h});
            layer.query_norm          = bf16(a + "query_norm", {fc.head_dim});
            layer.key_norm            = bf16(a + "key_norm", {fc.head_dim});
            layer.attention_base      = bf16(p + "attention_conv/base_kernel", {2, 2, h});
            layer.mlp_base            = bf16(p + "mlp_conv/base_kernel", {2, 2, h});
            layer.query  = b.parameter(a + "query", {dq, h}, {p + "attention_input"});
            layer.key    = b.parameter(a + "key", {dkv, h}, {p + "attention_input"});
            layer.value  = b.parameter(a + "value", {dkv, h}, {p + "attention_input"});
            layer.output = b.parameter(a + "output", {h, dq}, {a + "output_input"});
            layer.gate   = b.parameter(p + "mlp/gate", {inner, h}, {p + "mlp_input"});
            layer.up     = b.parameter(p + "mlp/up", {inner, h}, {p + "mlp_input"});
            layer.down   = b.parameter(p + "mlp/down", {h, inner}, {p + "mlp_product"});
            layer.attention_projection = b.parameter(
                p + "attention_conv/kernel_projection", {coefficients, h}, {p + "attention_norm"});
            layer.mlp_projection = b.parameter(p + "mlp_conv/kernel_projection",
                                               {coefficients, h}, {p + "mlp_norm"});
            ids.layers.push_back(layer);
        }
    }
    std::optional<AblationConfig> ablation_config;
    std::optional<AblationWeights> ablation;
    if (options.ablation && has_ablation(reader)) {
        ablation_config =
            parse_ablation_config(reader.directory().component("ablation").config, config);
        AblationWeights& aw = ablation.emplace();
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const std::string p = "ablation/layers/" + std::to_string(i) + "/";
            aw.attention.push_back(b.direct(p + "attention", {h}, QType::FP32));
            aw.mlp.push_back(b.direct(p + "mlp", {h}, QType::FP32));
        }
        if (options.tensor_parallel) {
            rank_text[0].attention_directions = aw.attention;
            rank_text[0].mlp_directions       = aw.mlp;
            for (std::size_t rank = 1; rank < device.size(); ++rank) {
                for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                    const std::string p = "ablation/layers/" + std::to_string(i) + "/";
                    rank_text[rank].attention_directions.push_back(
                        bind_vector_replica(b, p + "attention", h, QType::FP32, rank));
                    rank_text[rank].mlp_directions.push_back(
                        bind_vector_replica(b, p + "mlp", h, QType::FP32, rank));
                }
            }
        }
    }
    InstanceInfo info;
    info.name = reader.directory().metadata.value("name", std::string("Muse-Glimmer-1.5"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    // The stored NVFP4 A4 permissions hold only where the device runs the 120a code; elsewhere the
    // projections run their A16 routes, which decode the stored codes before the product. Muse has
    // no --ada-fp8 knob: it stores no A8 permission.
    std::vector<ops::DeviceTier> tiers(device.size());
    std::vector<int> ccs(device.size());
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        tiers[rank] = ops::device_tier(device.rank(rank).device);
        ccs[rank]   = ops::device_compute_capability(device.rank(rank).device);
    }
    qwen3_5::loading::apply_rank_policies(b, tiers, ccs, false);
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    auto backing         = artifact::materialize(reader, std::move(materialization), device,
                                                 observer, nullptr, {});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);
    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->vision_config_   = std::move(vision_config);
    model->vision_          = std::move(vision);
    model->ablation_config_ = std::move(ablation_config);
    model->ablation_        = std::move(ablation);
    model->tensor_parallel_ = options.tensor_parallel;
    model->shares_          = std::move(shares);
    model->output_head_rows_ = std::move(head_rows);
    model->rank_text_       = std::move(rank_text);
    if (dflash2_ids) {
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
        const dflash2::Config& fc = *dflash2_config;
        const auto hh = std::int32_t(h), dd = std::int32_t(fc.head_dim);
        const auto rank = std::int32_t(fc.selector_rank), vocab = std::int32_t(fc.vocab_size);
        dflash2::Operands p;
        p.context_norm         = tensor(dflash2_ids->context_norm, {hh});
        p.final_norm           = tensor(dflash2_ids->final_norm, {hh});
        p.feature_projection   = linear(dflash2_ids->feature_projection);
        p.selector_projection  = linear(dflash2_ids->selector_projection);
        p.predecessor_codebook = tensor(dflash2_ids->predecessor, {rank, vocab});
        p.successor_codebook   = tensor(dflash2_ids->successor, {rank, vocab});
        for (const auto& lw : dflash2_ids->layers) {
            dflash2::LayerOperands l;
            l.input_norm           = tensor(lw.input_norm, {hh});
            l.post_attention_norm  = tensor(lw.post_attention_norm, {hh});
            l.query_norm           = tensor(lw.query_norm, {dd});
            l.key_norm             = tensor(lw.key_norm, {dd});
            l.attention_base       = tensor(lw.attention_base, {hh, 2, 2});
            l.mlp_base             = tensor(lw.mlp_base, {hh, 2, 2});
            l.query                = linear(lw.query);
            l.key                  = linear(lw.key);
            l.value                = linear(lw.value);
            l.output               = linear(lw.output);
            l.gate                 = linear(lw.gate);
            l.up                   = linear(lw.up);
            l.down                 = linear(lw.down);
            l.attention_projection = linear(lw.attention_projection);
            l.mlp_projection       = linear(lw.mlp_projection);
            p.layers.push_back(std::move(l));
        }
        model->dflash2_config_ = std::move(dflash2_config);
        model->dflash2_        = std::move(p);
    }
    return model;
}

} // namespace ninfer::models::muse_glimmer
