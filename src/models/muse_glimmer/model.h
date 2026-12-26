#pragma once

// Muse Glimmer 1.5: the immutable model a v3 artifact of tools/convert/muse_glimmer.py describes.
// The text matrices keep the release's NVFP4 codes, block scales and FP32 divisor (the MLPs with
// their calibrated activation divisors); the vision tower's attention and fc2 matrices keep their
// MXFP8 codes and exponents, its fc1 NVFP4, the rest BF16; norms, biases and the ablation vectors
// are FP32. An artifact of a GGUF keeps each text matrix in its own ggml blocks and the token table
// in BF16 or GGUF blocks. Scaled Hadamard matrices bind their own FP32 channel factors.
// The frontend resources are the release's tokenizer and chat template, which the shared
// frontend serves in its Muse Glimmer dialect.

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/startup.h"
#include "models/dflash2/drafter.h"
#include "models/muse_glimmer/config.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::muse_glimmer {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct LayerWeights {
    // The centered norms' gains 1 + w, FP32: before and after the attention and the MLP.
    WeightId input_norm, post_attention_norm, ffn_norm, post_ffn_norm;
    // One [Q; K; V; gate] parent, and O; one [gate; up] parent, and down. A GGUF's are a matrix
    // each.
    WeightId query, key, value, gate, output;
    WeightId mlp_gate, mlp_up, mlp_down;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::vector<LayerWeights> layers;
};

// A tensor-parallel rank's share of the divided dimensions: its contiguous KV heads (with the
// query heads that read them) and its rows of the dense FFN.
struct TensorShare {
    std::uint32_t kv_head_begin = 0, kv_head_end = 0;
    // The query heads (absolute, 0..num_attention_heads) this rank projects. They lie inside the
    // rank's KV heads' group; with more ranks than KV heads the group's query heads divide
    // between the replicas of that KV head instead of being replicated with it.
    std::uint32_t query_head_begin = 0, query_head_end = 0;
    std::uint32_t ffn_begin = 0, ffn_end = 0;
};

// One tensor-parallel rank's text weights beyond the token table: its layer pieces, its rows of
// the vocabulary head, a replica of the final norm, and the replicas of the ablation directions.
struct RankTextWeights {
    std::vector<LayerWeights> layers;
    WeightId final_norm;
    // This rank's rows of the vocabulary head, for decode and verification.
    WeightId output_head;
    std::vector<WeightId> attention_directions, mlp_directions;
};

struct VisionLayerWeights {
    WeightId norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    WeightId query, key, value, output;                     // MXFP8
    WeightId query_bias, key_bias, value_bias, output_bias; // FP32
    WeightId fc1, fc1_bias, fc2, fc2_bias;                  // NVFP4, FP32, MXFP8, FP32
};

struct VisionWeights {
    WeightId patch_embedding, position_table;
    WeightId ln_pre_weight, ln_pre_bias, ln_post_weight, ln_post_bias;
    WeightId adapter_fc1, adapter_fc2, projection;
    std::vector<VisionLayerWeights> layers;
};

// The ablation's unit directions v, FP32 [hidden], per block: the attention's and the MLP's.
struct AblationWeights {
    std::vector<WeightId> attention, mlp;
};

// What one rank runs of the DFlash2 drafter: the whole of it, or the rank's part of a divided one
// (dflash2::Share), whose config counts the rank's own heads and middle rows.
struct RankDrafter {
    dflash2::Config config;
    dflash2::Operands operands;
};

struct LoadOptions {
    std::filesystem::path artifact;
    // Binds the artifact's vision tower (its `vision` component).
    bool vision = false;
    // Keeps the tower's block matrices (attention, fc1 and fc2) in pinned host memory, which the
    // tower copies to a device window a block at a time (--vision-residency overlay).
    bool vision_overlay = false;
    // Binds the artifact's DFlash2 drafter (its `dflash2` component).
    bool dflash2 = false;
    // Applies the artifact's ablation (its `ablation` component) when it has one; false runs the
    // release's model from an artifact that carries one (the real-artifact tests compare both).
    bool ablation = true;
    // Dense tensor parallelism over the devices of the context (one share weight per rank), and
    // each rank's relative share of the attention KV heads and dense FFN rows; empty: even.
    bool tensor_parallel = false;
    std::vector<double> tensor_split;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] bool tensor_parallel() const noexcept { return tensor_parallel_; }
    [[nodiscard]] std::span<const TensorShare> tensor_shares() const noexcept { return shares_; }
    // Tensor parallelism: the output head's row boundaries per rank (empty on one device).
    [[nodiscard]] std::span<const std::uint64_t> output_head_rows() const noexcept {
        return output_head_rows_;
    }
    [[nodiscard]] const RankTextWeights& rank_text(std::size_t rank) const {
        return rank_text_.at(rank);
    }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    [[nodiscard]] ScaledHadamard scaled_basis(WeightId id, std::size_t rank) const;
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }
    // Tensor parallelism: the ranks and each one's share and weights (rank 0's layers are
    // weights().layers). One rank holds every block whole.
    [[nodiscard]] std::size_t ranks() const noexcept { return shares_.size(); }
    [[nodiscard]] const TensorShare& share(std::size_t rank) const { return shares_.at(rank); }
    [[nodiscard]] const RankWeights& rank_weights(std::size_t rank) const {
        return rank_weights_.at(rank);
    }

    // A dense model: every weight is resident on the device.
    [[nodiscard]] static constexpr ExpertResidency expert_residency() noexcept {
        return ExpertResidency::Device;
    }

    // The vision tower (LoadOptions::vision).
    [[nodiscard]] const std::optional<VisionConfig>& vision_config() const noexcept {
        return vision_config_;
    }
    [[nodiscard]] const std::optional<VisionWeights>& vision() const noexcept { return vision_; }
    // The tower's block matrices are in pinned host memory (LoadOptions::vision_overlay).
    [[nodiscard]] bool vision_overlay() const noexcept { return vision_overlay_; }

    // The DFlash2 drafter's config, whole (LoadOptions::dflash2), and what `rank` runs of it: null
    // on a rank past the first unless the ranks divide it.
    [[nodiscard]] const std::optional<dflash2::Config>& dflash2_config() const noexcept {
        return dflash2_config_;
    }
    [[nodiscard]] const RankDrafter* drafter(std::size_t rank) const noexcept {
        return rank < drafters_.size() ? &drafters_[rank] : nullptr;
    }
    // Whether every rank holds rows of the head, and its part of the drafter when there is one.
    [[nodiscard]] bool head_divided() const noexcept {
        return shares_.size() > 1 && shares_[1].head_end > shares_[1].head_begin;
    }

    // The ablation the model applies, when the artifact carries one and LoadOptions::ablation.
    [[nodiscard]] const std::optional<AblationConfig>& ablation_config() const noexcept {
        return ablation_config_;
    }
    [[nodiscard]] const std::optional<AblationWeights>& ablation() const noexcept {
        return ablation_;
    }

private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, const LoadOptions&,
                                             DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
    std::optional<VisionConfig> vision_config_;
    std::optional<VisionWeights> vision_;
    bool vision_overlay_ = false;
    std::optional<dflash2::Config> dflash2_config_;
    std::vector<RankDrafter> drafters_;
    std::vector<DeviceBuffer> drafter_copies_; // the other ranks' copies of its BF16 tensors
    std::optional<AblationConfig> ablation_config_;
    std::optional<AblationWeights> ablation_;
    bool tensor_parallel_ = false;
    std::vector<TensorShare> shares_;
    std::vector<std::uint64_t> output_head_rows_;
    std::vector<RankTextWeights> rank_text_;
};

// Whether the artifact's text component is Muse Glimmer's, and which of its other components it
// carries.
[[nodiscard]] bool is_muse_glimmer(const artifact::Reader& reader);
[[nodiscard]] bool has_vision(const artifact::Reader& reader);
[[nodiscard]] bool has_dflash2(const artifact::Reader& reader);
[[nodiscard]] bool has_ablation(const artifact::Reader& reader);
// Whether the text blocks keep a GGUF's blocks.
[[nodiscard]] bool has_gguf_text(const artifact::Reader& reader);
// Whether the text blocks keep packed INT4 in the tensor cores' order, which --int4-w4a8 multiplies.
[[nodiscard]] bool has_packed_int4_text(const artifact::Reader& reader);

// Whether `ranks` tensor-parallel ranks may divide the head: up to eight of them, whose candidate
// lists one merge takes. The drafter divides with it, which its attention does over two ranks; a
// model that loads one over more keeps both on rank 0, as does one whose stored blocks cut nowhere
// near the shares.
[[nodiscard]] bool divides_head(std::size_t ranks, bool dflash2) noexcept;

// What `--embedding-residency auto` selects: host memory for a GGUF's BF16 table (2.5 GiB; a step
// reads one 13 KiB row of it a token) where this host holds it (qwen3_5::host_embedding_suits), the
// device for the release's packed tables.
[[nodiscard]] bool host_embedding_suits(const artifact::Reader& reader);

[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace ninfer::models::muse_glimmer
