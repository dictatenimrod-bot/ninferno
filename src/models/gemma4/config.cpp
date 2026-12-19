#include "models/gemma4/config.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::gemma4 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t integer(const Json& config, const char* name) {
    if (!config.contains(name)) { throw ArtifactError(std::string("Gemma 4 config: missing ") + name); }
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(name) + ": exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

float real(const Json& config, const char* name, bool positive) {
    if (!config.contains(name) || !config.at(name).is_number()) {
        throw ArtifactError(std::string("Gemma 4 config: ") + name + " must be a real value");
    }
    const float value = config.at(name).get<float>();
    if (!std::isfinite(value) || value < 0 || (positive && value == 0)) {
        throw ArtifactError(std::string("Gemma 4 config: ") + name + " is out of range");
    }
    return value;
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "Gemma4ForCausalLM" || value.value("model_type", "") != "gemma4_text") {
        throw ArtifactError("Gemma 4 text config: architecture/model_type mismatch");
    }
    TextConfig out;
    out.hidden_size             = integer(value, "hidden_size");
    out.vocab_size              = integer(value, "vocab_size");
    out.num_hidden_layers       = integer(value, "num_hidden_layers");
    out.max_position_embeddings = integer(value, "max_position_embeddings");
    out.rms_norm_eps            = real(value, "rms_norm_eps", true);
    out.final_logit_softcapping = real(value, "final_logit_softcapping", false);
    out.num_attention_heads     = integer(value, "num_attention_heads");
    out.num_key_value_heads     = integer(value, "num_key_value_heads");
    out.head_dim                = integer(value, "head_dim");
    out.sliding_window          = integer(value, "sliding_window");
    out.rope_theta_sliding      = real(value, "rope_theta_sliding", true);
    out.num_global_key_value_heads = integer(value, "num_global_key_value_heads");
    out.global_head_dim            = integer(value, "global_head_dim");
    out.rope_theta_full            = real(value, "rope_theta_full", true);
    const float factor             = real(value, "partial_rotary_factor_full", true);
    out.rotary_pairs_full =
        static_cast<std::uint32_t>(factor * float(out.global_head_dim) / 2.0f + 1e-3f);
    out.intermediate_size = integer(value, "intermediate_size");
    out.moe               = value.value("enable_moe_block", false);
    if (out.moe) {
        out.num_experts           = integer(value, "num_experts");
        out.top_k_experts         = integer(value, "top_k_experts");
        out.moe_intermediate_size = integer(value, "moe_intermediate_size");
        if (out.top_k_experts > 8 || out.top_k_experts > out.num_experts ||
            out.num_experts > 1024 || out.moe_intermediate_size % 32 != 0) {
            throw ArtifactError("Gemma 4 config: unsupported expert geometry");
        }
    }
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("Gemma 4 config: layer_types must name every block");
    }
    for (const auto& kind : layers) {
        if (kind == "full_attention") {
            out.full_attention.push_back(true);
        } else if (kind == "sliding_attention") {
            out.full_attention.push_back(false);
        } else {
            throw ArtifactError("Gemma 4 config: unknown layer type");
        }
    }
    // The flash-attention kernels implement widths 256 (two query heads per KV head) and 512
    // (eight for the 26B-A4B and the 31B, sixteen for the 12B's full blocks); the decode kernels
    // the same.
    const std::uint32_t full_group = out.num_attention_heads / out.num_global_key_value_heads;
    if (out.head_dim != 256 || out.global_head_dim != 512 ||
        out.num_attention_heads != 2 * out.num_key_value_heads ||
        out.num_attention_heads != full_group * out.num_global_key_value_heads ||
        (full_group != 8 && full_group != 16) ||
        out.rotary_pairs_full == 0 || out.rotary_pairs_full > out.global_head_dim / 2 ||
        out.hidden_size % 256 != 0 || out.intermediate_size % 32 != 0) {
        throw ArtifactError("Gemma 4 config: attention geometry outside the implemented kernels");
    }
    return out;
}

bool assistant_tapped_layer(const TextConfig& config, std::uint32_t layer) {
    if (layer >= config.num_hidden_layers) { return false; }
    const bool full = config.full_attention.at(layer);
    for (std::uint32_t i = layer + 1; i < config.num_hidden_layers; ++i) {
        if (config.full_attention.at(i) == full) { return false; }
    }
    return true;
}

void validate_tensor_shares(const TextConfig& config, std::span<const TensorShare> shares,
                            std::span<const std::uint64_t> ffn_ends,
                            std::span<const std::uint64_t> query_ends) {
    if (config.moe) {
        throw std::invalid_argument(
            "Gemma 4 dense tensor parallelism requires a dense model (without MoE)");
    }
    if (shares.size() < 2 || shares.size() > kMaximumTensorRanks) {
        throw std::invalid_argument("Gemma 4 dense tensor parallelism supports 2 to " +
                                    std::to_string(kMaximumTensorRanks) + " devices");
    }
    if (config.intermediate_size == 0 || config.intermediate_size % 32 != 0 ||
        config.num_attention_heads == 0 || config.num_key_value_heads == 0 ||
        config.num_global_key_value_heads == 0) {
        throw std::invalid_argument("Gemma 4 config: geometry cannot be tensor-parallel");
    }
    const auto allowed_ffn = [&](std::uint64_t at) {
        return std::binary_search(ffn_ends.begin(), ffn_ends.end(), at);
    };
    const auto allowed_query = [&](std::uint64_t at) {
        return std::binary_search(query_ends.begin(), query_ends.end(), at);
    };
    const bool positions = shares.front().attention_positions;
    std::uint32_t ffn = 0, query = 0;
    bool attending = true;
    const std::uint32_t group_sliding = config.num_attention_heads / config.num_key_value_heads;
    const std::uint32_t group_full =
        config.num_attention_heads / config.num_global_key_value_heads;
    for (std::size_t rank = 0; rank < shares.size(); ++rank) {
        const TensorShare& share = shares[rank];
        if (share.attention_positions != positions) {
            throw std::invalid_argument("a tensor-parallel plan mixes attention modes");
        }
        if (share.ffn_begin != ffn || share.ffn_end <= share.ffn_begin ||
            share.ffn_end > config.intermediate_size || share.ffn_begin % 32 != 0 ||
            share.ffn_end % 32 != 0) {
            throw std::invalid_argument(
                "a tensor-parallel share's FFN rows are not contiguous whole 32-row steps");
        }
        if (rank + 1 < shares.size() && !allowed_ffn(share.ffn_end)) {
            throw std::invalid_argument(
                "a tensor-parallel FFN cut is not aligned with the stored runs");
        }
        ffn = share.ffn_end;
        if (positions) {
            if (share.query_head_begin != query ||
                share.query_head_end <= share.query_head_begin ||
                share.query_head_end > config.num_attention_heads) {
                throw std::invalid_argument(
                    "a position-split share's query heads are not contiguous whole heads");
            }
            if (rank + 1 < shares.size() && !allowed_query(share.query_head_end)) {
                throw std::invalid_argument(
                    "a tensor-parallel query-head cut is not aligned with the stored runs");
            }
            query = share.query_head_end;
            continue;
        }
        if (!attending) {
            if (share.query_head_begin != config.num_attention_heads ||
                share.query_head_end != config.num_attention_heads) {
                throw std::invalid_argument(
                    "a rank after the attention ranks holds no attention heads");
            }
            continue;
        }
        if (share.query_head_begin != query) {
            throw std::invalid_argument("a tensor-parallel share's query heads are not contiguous");
        }
        if (share.query_head_end == share.query_head_begin) {
            if (query != config.num_attention_heads) {
                throw std::invalid_argument("a rank before all query heads are held holds no "
                                            "attention");
            }
            attending = false;
            continue;
        }
        if (share.query_head_end > config.num_attention_heads ||
            share.query_head_begin % group_sliding != 0 ||
            share.query_head_end % group_sliding != 0 ||
            share.query_head_begin % group_full != 0 || share.query_head_end % group_full != 0) {
            throw std::invalid_argument(
                "a tensor-parallel share's attention heads must be whole KV-head groups");
        }
        if (rank + 1 < shares.size() && share.query_head_end < config.num_attention_heads &&
            !allowed_query(share.query_head_end)) {
            throw std::invalid_argument(
                "a tensor-parallel query-head cut is not aligned with the stored runs");
        }
        query = share.query_head_end;
    }
    if (ffn != config.intermediate_size) {
        throw std::invalid_argument("a tensor-parallel plan does not cover every FFN row");
    }
    if (query != config.num_attention_heads) {
        throw std::invalid_argument("a tensor-parallel plan does not cover every query head");
    }
}

AssistantConfig parse_assistant_config(const Json& value, const TextConfig& target) {
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "Gemma4AssistantForCausalLM") {
        throw ArtifactError("Gemma 4 assistant config: architecture mismatch");
    }
    AssistantConfig out;
    out.hidden_size          = integer(value, "hidden_size");
    out.backbone_hidden_size = integer(value, "backbone_hidden_size");
    out.intermediate_size    = integer(value, "intermediate_size");
    out.vocab_size           = integer(value, "vocab_size");
    out.num_attention_heads  = integer(value, "num_attention_heads");
    out.rms_norm_eps         = real(value, "rms_norm_eps", true);
    const auto& layers       = value.at("layer_types");
    if (!layers.is_array() || layers.size() != integer(value, "num_hidden_layers")) {
        throw ArtifactError("Gemma 4 assistant config: layer_types must name every block");
    }
    for (const auto& kind : layers) {
        if (kind != "full_attention" && kind != "sliding_attention") {
            throw ArtifactError("Gemma 4 assistant config: unknown layer type");
        }
        out.full_attention.push_back(kind == "full_attention");
    }
    const auto full = std::count(out.full_attention.begin(), out.full_attention.end(), true);
    const auto sliding = std::ptrdiff_t(out.full_attention.size()) - full;
    if (full == 0 || sliding == 0 || std::count(target.full_attention.begin(),
                                                target.full_attention.end(), true) == 0) {
        throw ArtifactError("Gemma 4 assistant config: needs both kinds of attention block");
    }
    // It reads the target's caches with the target's kernels: the same heads and widths.
    if (out.backbone_hidden_size != target.hidden_size || out.vocab_size != target.vocab_size ||
        out.num_attention_heads != target.num_attention_heads ||
        integer(value, "num_key_value_heads") != target.num_key_value_heads ||
        integer(value, "num_global_key_value_heads") != target.num_global_key_value_heads ||
        integer(value, "head_dim") != target.head_dim ||
        integer(value, "global_head_dim") != target.global_head_dim ||
        integer(value, "sliding_window") != target.sliding_window ||
        out.hidden_size % 256 != 0 || out.intermediate_size % 32 != 0) {
        throw ArtifactError("Gemma 4 assistant config: geometry differs from the target's");
    }
    return out;
}

VisionConfig parse_vision_config(const Json& value, const TextConfig& target) {
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "Gemma4VisionModel") {
        throw ArtifactError("Gemma 4 vision config: architecture mismatch");
    }
    VisionConfig out;
    out.hidden_size             = integer(value, "hidden_size");
    out.intermediate_size       = integer(value, "intermediate_size");
    out.num_hidden_layers       = integer(value, "num_hidden_layers");
    out.num_attention_heads     = integer(value, "num_attention_heads");
    out.head_dim                = integer(value, "head_dim");
    out.patch_size              = integer(value, "patch_size");
    out.pooling_kernel_size     = integer(value, "pooling_kernel_size");
    out.position_embedding_size = integer(value, "position_embedding_size");
    out.projection_dim          = integer(value, "projection_dim");
    out.default_output_length   = integer(value, "default_output_length");
    out.rope_theta              = real(value, "rope_theta", true);
    out.rms_norm_eps            = real(value, "rms_norm_eps", true);
    out.standardize             = value.value("standardize", false);
    out.bidirectional_attention = value.value("bidirectional_attention", false);
    const auto token = [&](const char* name) {
        const std::uint32_t id = integer(value, name);
        if (id >= target.vocab_size) {
            throw ArtifactError(std::string("Gemma 4 vision config: ") + name +
                                " is outside the vocabulary");
        }
        return static_cast<std::int32_t>(id);
    };
    out.image_token_id = token("image_token_id");
    out.video_token_id = token("video_token_id");
    out.boi_token_id   = token("boi_token_id");
    out.eoi_token_id   = token("eoi_token_id");
    // The packed attention kernel's registered profile is 16 heads of 72; the rest follows the
    // released tower.
    if (out.num_attention_heads != 16 || out.head_dim != 72 ||
        out.hidden_size != out.num_attention_heads * out.head_dim ||
        out.projection_dim != target.hidden_size || out.patch_size != 16 ||
        out.pooling_kernel_size == 0 || out.pooling_kernel_size > 4 ||
        out.intermediate_size % 16 != 0 || out.position_embedding_size == 0 ||
        out.num_hidden_layers == 0 || out.default_output_length == 0) {
        throw ArtifactError("Gemma 4 vision config: geometry outside the implemented kernels");
    }
    return out;
}

} // namespace ninfer::models::gemma4
