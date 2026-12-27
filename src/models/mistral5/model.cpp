#include "models/mistral5/model.h"
#include "artifact/views.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/expert_pinning.h"
#include "models/mistral5/kernels.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {

// BF16 bits to FP32.
[[nodiscard]] float bf16_float(std::uint16_t bits) {
    const std::uint32_t wide = std::uint32_t(bits) << 16;
    float out;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

// FP32 to FP16 bits, round to nearest even. Quantization scales are small positive values far
// from the overflow and underflow edges, where this stays exact to <0.1%.
[[nodiscard]] std::uint16_t float_half(float value) {
    std::uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const std::uint32_t sign = (x & 0x80000000U) >> 16;
    int exponent             = int((x >> 23) & 0xffU) - 127 + 15;
    std::uint32_t mantissa   = x & 0x7fffffU;
    if (exponent >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00U); }
    if (exponent <= 0) {
        if (exponent < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
        const std::uint32_t add = ((1U << (shift - 1)) - 1U) + ((mantissa >> shift) & 1U);
        return static_cast<std::uint16_t>(sign | ((mantissa + add) >> shift));
    }
    const std::uint32_t add = 0xfffU + ((mantissa >> 13) & 1U);
    return static_cast<std::uint16_t>(sign | (std::uint32_t(exponent) << 10) +
                                       ((mantissa + add) >> 13));
}

// A 12-bit block (QType::BF16_C12_G256) of 256 values in 400 bytes to its BF16 words, exactly
// (the layout in core/qtype.h; the device decoder is ops/hyper_connection/coded_bf16.cuh).
void decode_c12_block(const std::byte* block, std::uint16_t* out) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(block);
    std::uint32_t tail[4];
    std::memcpy(tail, bytes + 384, 16);
    const unsigned base = tail[0] & 0xffU;
    for (int i = 0; i < 256; ++i) {
        const unsigned code_byte = bytes[256 + (i / 8) * 4 + (i % 8) % 4];
        const unsigned nibble    = (i % 8) < 4 ? code_byte & 0xfU : code_byte >> 4;
        const unsigned high      = (base + (nibble & 7U)) | ((nibble & 8U) << 4);
        out[i]                   = static_cast<std::uint16_t>((high << 8) | bytes[i]);
    }
    const int fixes = int((tail[0] >> 8) & 0xffU);
    for (int k = 0; k < fixes; ++k) {
        const unsigned word   = tail[(k + 1) >> 1];
        const unsigned record = (word >> (16 * ((k + 1) & 1))) & 0xffffU;
        const int index       = int(record & 511U);
        if (index < 256) {
            out[index] = static_cast<std::uint16_t>((out[index] & 0x80ffU) | ((record >> 9) << 8));
        }
    }
}

// BF16 words [rows, cols] to the --dense-bits layout kernels::quantize_rows writes, on the host:
// codes block by block (32 values), then every block's FP16 scale.
void quantize_rows_host(const std::uint16_t* source, std::int64_t rows, int cols, int bits,
                        std::byte* packed) {
    const std::size_t blocks  = std::size_t(rows) * std::size_t(cols / 32);
    const std::size_t scale_at =
        std::size_t(ninfer::models::mistral5::kernels::rows_scale_offset(bits, rows, cols));
    const float levels = bits == 6 ? 31.0F : 127.0F;
    for (std::size_t block = 0; block < blocks; ++block) {
        const std::uint16_t* in = source + block * 32;
        float amax              = 0.0F;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(bf16_float(in[j]))); }
        const float scale  = amax / levels;
        const auto half    = float_half(scale);
        std::memcpy(packed + scale_at + block * 2, &half, 2);
        int q[32];
        for (int j = 0; j < 32; ++j) {
            const float v = scale > 0.0F ? bf16_float(in[j]) / scale : 0.0F;
            q[j]          = std::clamp(int(std::lround(v)), -int(levels), int(levels));
        }
        if (bits == 8) {
            auto* out = reinterpret_cast<std::int8_t*>(packed + block * 32);
            for (int j = 0; j < 32; ++j) { out[j] = static_cast<std::int8_t>(q[j]); }
        } else {
            std::uint64_t word[3] = {0, 0, 0};
            for (int j = 0; j < 32; ++j) {
                const auto code = std::uint64_t(q[j] + 31);
                const int bit = 6 * j, at = bit >> 6, shift = bit & 63;
                word[at] |= code << shift;
                if (shift > 58) { word[at + 1] |= code >> (64 - shift); }
            }
            std::memcpy(packed + block * 24, word, 24);
        }
    }
}

} // namespace

namespace ninfer::models::mistral5 {

bool is_mistral5(const artifact::Reader& reader) {
    const auto& parts = reader.directory().components;
    const auto text   = parts.find("text");
    return text != parts.end() && text->second.config.contains("architectures") &&
           text->second.config.at("architectures") ==
               nlohmann::json::array({"Mistral5ForCausalLM"});
}

namespace {

// Whether a layer's stored experts have w2 in column tiles, which only w2 and only the kernels of
// one geometry read.
template <class G>
bool stored_tiles(const artifact::Reader& reader, const std::string& layer,
                  artifact::ObjectHandle w1, artifact::ObjectHandle w2) {
    if (reader.geometry(w1).layout != QuantLayout::GgufBlocks) {
        throw artifact::ArtifactError(layer + "experts/w1 needs rows of MXFP4 blocks");
    }
    if (reader.geometry(w2).layout == QuantLayout::GgufBlocks) { return false; }
    if (!G::down_tiles) {
        throw artifact::ArtifactError(layer + "experts/w2 is stored in column tiles "
                                              "(column_tiles_m64_v1), which " +
                                      G::name + " has no kernels for");
    }
    return true;
}

template <class G>
std::unique_ptr<Model> load_as(const artifact::Reader& reader, const std::filesystem::path& path,
                               ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                               std::optional<std::uint64_t> locked_bytes,
                               const std::filesystem::path& routing_profile,
                               std::optional<std::uint64_t> expert_cache_bytes,
                               std::uint32_t max_context, int dense_bits, bool head_q6, bool mtp,
                               bool draft_head, bool vision, bool stream_vision,
                               bool host_embedding, DeviceContext& device,
                               const StartupObserver* observer,
                               std::span<const double> expert_split,
                               const ExpertRouteCounts& expert_counts) {
    constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    constexpr const char* pattern = G::pattern;
    constexpr int count = int(sizeof(G::pattern)) - 1;
    // A GDP layer's query, key and value rows and its gated output's width; an attention layer's
    // query rows and its indexer's.
    constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                  gdp_out = heads * value, attention_width = G::query_heads * 256,
                  index_q = G::index_heads * 128;
    const auto& c     = reader.directory().component("text").config;
    const auto& g     = c.at("gdp");
    const auto& m     = c.at("moe");
    const auto& d     = c.at("dsa");
    const auto& floor = g.at("decay").at("lower_bound");
    if (!is_mistral5(reader) || c.at("hybrid_layer_pattern") != pattern ||
        c.at("n_layers") != count || c.at("dim") != hidden || c.at("vocab_size") != vocab ||
        c.at("hidden_dim") != G::mlp || c.at("n_heads") != G::query_heads ||
        c.at("head_dim") != 256 || c.at("n_kv_heads") != 1 || c.at("nope") != "nope" ||
        c.at("norm_eps") != 1e-5 || c.at("ffn_type") != "squared_relu" ||
        c.at("squared_relu_tanh_clamp_scale") != 16 || g.at("num_householder") != 3 ||
        g.at("n_qk_heads") != heads || g.at("n_v_heads") != heads || g.at("qk_head_dim") != key ||
        g.at("v_head_dim") != value || g.at("conv_kernel_size") != 4 ||
        g.at("output_gate") != "mamba2" || g.at("decay").at("activation") != "softplus" ||
        (G::decay_floor == 0.f ? !floor.is_null() : floor != G::decay_floor) ||
        d.at("topk") != index_top || d.at("head_dim") != 128 || d.at("n_heads") != G::index_heads ||
        d.at("rope_head_dim") != 0 ||
        m.at("expert_latent_dim") != latent || m.at("expert_hidden_dim") != width ||
        m.at("num_experts") != experts || m.at("num_experts_per_tok") != selected ||
        m.at("routed_scale") != 3.16 || m.at("num_shared_experts") != 1 ||
        m.at("router_bias_space") != (G::logit_bias ? "logit" : "score") ||
        m.at("renorm_strategy") != "NORMALIZED_SIGMOID" ||
        !m.at("expert_latent_rms_norm").get<bool>() || !m.at("shortcut_moe_pos1").get<bool>() ||
        c.at("residual").at("wide_residual").at("num_residuals") != 3 ||
        c.at("residual").at("wide_residual").at("retention").at("max_forget") != 0.1) {
        throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                      " GDP, DSA and shortcut MoE configuration");
    }
    auto model        = std::make_unique<Model>();
    auto& out         = *model;
    out.flash         = std::is_same_v<G, Flash>;
    out.placement     = placement;
    out.identity.name = reader.directory().metadata.value("name", std::string(G::name));
    out.identity.artifact_id      = reader.artifact_id();
    out.identity.base_artifact_id = reader.base_artifact_id();
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    auto& front                  = out.frontend;
    front.tokenizer_json         = resource("tokenizer.json");
    front.tokenizer_config_json  = resource("tokenizer_config.json");
    front.chat_template_jinja    = resource("chat_template.jinja");
    front.generation_config_json = resource("generation_config.json");
    front.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            front.tokenizer_json, front.tokenizer_config_json, front.generation_config_json});
    if (front.tokenizer->vocab_size() != vocab || !front.tokenizer->has_exact_token_domain(vocab)) {
        throw artifact::ArtifactError("Mistral 5 requires the full Tekken vocabulary");
    }
    front.public_token_count = vocab;
    std::vector<std::pair<Weight*, artifact::ObjectHandle>> pending, pinned;
    std::vector<std::pair<Matrix*, artifact::ObjectHandle>> mxfp8;
    std::vector<std::pair<Matrix*, artifact::ParameterReference>> blocks;
    std::string component = "text/";
    // A Matrix takes BF16 words plain, in 12 bits each or as MXFP8 rows, or ggml blocks on the
    // device, a Weight the one format `type`.
    auto bind = [&](auto& slot, const std::string& name, artifact::Shape shape,
                    QType type                = QType::BF16,
                    artifact::Residency where = artifact::Residency::Device) {
        constexpr bool matrix = std::is_same_v<std::remove_reference_t<decltype(slot)>, Matrix>;
        auto ref = binder.parameter(component + name, shape, where,
                                    matrix ? std::nullopt : std::optional(type));
        if (ref.binding.parts.size() != 1 || ref.binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object = ref.binding.parts.front().object;
        Weight* data      = nullptr;
        if constexpr (matrix) {
            const auto& geometry = reader.geometry(object);
            slot.coded           = geometry.format == QType::BF16_C12_G256;
            slot.values          = std::int64_t(shape[0]) * shape[1];
            if (geometry.format == QType::MXFP8) {
                if (geometry.layout != QuantLayout::RowSplit || shape[1] % 256 ||
                    geometry.padded_columns != shape[1] || where != artifact::Residency::Device) {
                    throw artifact::ArtifactError(name + " needs MXFP8 rows of whole 256 columns");
                }
                mxfp8.emplace_back(&slot, object);
            } else if (geometry.layout == QuantLayout::GgufBlocks &&
                       where == artifact::Residency::Device &&
                       !is_gguf_expert_only(geometry.format)) {
                const auto shaped = gguf_block_shape(geometry.format);
                if (shape[1] % std::uint64_t(shaped.elements)) {
                    throw artifact::ArtifactError(name + " needs rows of whole ggml blocks");
                }
                slot.row_bytes = std::int64_t(shape[1]) / shaped.elements * shaped.bytes;
                blocks.emplace_back(&slot, ref);
            } else if (!slot.coded && geometry.format != QType::BF16) {
                throw artifact::ArtifactError(
                    name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows, or ggml "
                           "blocks");
            }
            const bool encoded = slot.coded || geometry.format == QType::MXFP8;
            out.coded |= encoded;
            if (encoded && name != "output/weight") {
                out.coded_values = std::max(out.coded_values, slot.values);
            }
            data = &slot.data;
        } else {
            data = &slot;
        }
        if (where == artifact::Residency::Device) { pending.emplace_back(data, object); }
        if (where == artifact::Residency::Pinned) { pinned.emplace_back(data, object); }
        return ref;
    };
    // The format of the token table or of a layer's stored experts, where it is one of ggml's block
    // types whose products need no rotated input and have expert kernels.
    const auto block_format = [&](const std::string& name) -> std::optional<QType> {
        const auto& bindings = reader.directory().bindings;
        const auto found     = bindings.find(component + name);
        if (found == bindings.end() || found->second.parts.size() != 1) { return std::nullopt; }
        const QType format = reader.geometry(found->second.parts[0].object).format;
        if (!is_gguf(format) || is_gguf_expert_only(format) || format == QType::GGUF_PTQ1_0) {
            return std::nullopt;
        }
        return format;
    };
    const auto table_format = block_format("tok_embeddings/weight");
    // --dense-bits: a dense Matrix requantized at load. Its BF16 words (the artifact's own, or
    // its 12-bit blocks decoded here) are read from the files as it is bound, encoded, uploaded
    // and dropped: no BF16 device or host copy stays. `kind` selects the mix's width.
    const auto bind_dense = [&](Matrix& slot, const std::string& name, artifact::Shape shape,
                                const char* kind, int head_bits = 0) {
        int bits = &slot == &out.head ? head_bits : dense_bits;
        if (bits == -1) { // the mix: the wide readers at 8, the rest at 6
            bits = std::string_view(kind) == "mixer" || std::string_view(kind) == "index" ||
                           std::string_view(kind) == "mtp"
                       ? 8
                       : 6;
        }
        const std::int64_t rows = std::int64_t(shape[0]), cols = std::int64_t(shape[1]);
        if (bits == 0 || cols % 32 != 0) {
            bind(slot, name, std::move(shape));
            return;
        }
        const auto& binding = reader.directory().bindings.at(component + name);
        if (binding.parts.size() != 1 || binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object  = binding.parts.front().object;
        const QType stored = reader.geometry(object).format;
        std::vector<std::uint16_t> words;
        words.resize(std::size_t(rows * cols));
        if (stored == QType::BF16) {
            auto ref = binder.parameter(component + name, shape, artifact::Residency::Values,
                                        std::nullopt);
            const auto values = binder.values(ref.binding, QType::BF16);
            std::memcpy(words.data(), values.data.data(), values.data.size());
        } else if (stored == QType::BF16_C12_G256) {
            const auto& tensor = reader.directory().tensor(object);
            std::vector<std::byte> coded(tensor.bytes);
            reader.read_into(tensor.offset, coded);
            const std::size_t blocks = std::size_t(rows * cols) / 256;
            if (coded.size() != blocks * 400) {
                throw artifact::ArtifactError(name + " needs whole 12-bit blocks");
            }
            for (std::size_t block = 0; block < blocks; ++block) {
                decode_c12_block(coded.data() + block * 400, words.data() + block * 256);
            }
        } else if (stored == QType::MXFP8) {
            // MXFP8 rows: an E4M3 code a value, then one E8M0 exponent a row's 32 values
            // (RowSplit, scales after the codes). Decode to BF16 words exactly, then requantize.
            const auto& tensor = reader.directory().tensor(object);
            std::vector<std::byte> raw(tensor.bytes);
            reader.read_into(tensor.offset, raw);
            const std::size_t codes = std::size_t(rows * cols);
            const std::size_t scales_at = std::size_t(reader.geometry(object).scale_offset);
            if (raw.size() < scales_at + codes / 32) {
                throw artifact::ArtifactError(name + " needs whole MXFP8 rows");
            }
            const auto* code = reinterpret_cast<const unsigned char*>(raw.data());
            const auto* scale = code + scales_at;
            for (std::size_t i = 0; i < codes; ++i) {
                const unsigned char c = code[i];
                const int sign = (c >> 7) & 1, exp = (c >> 3) & 15, mant = c & 7;
                float v;
                if (exp == 0) { v = std::ldexp(float(mant) / 8.0F, -6); }
                else if (exp == 15 && mant == 7) { v = 0.0F; } // NaN code: never stored
                else { v = std::ldexp(1.0F + float(mant) / 8.0F, exp - 7); }
                if (sign) { v = -v; }
                v = std::ldexp(v, int(scale[i / 32]) - 127);
                const unsigned bits32 = std::bit_cast<unsigned>(v);
                words[i] = std::uint16_t(bits32 >> 16);
            }
        } else {
            throw artifact::ArtifactError(name + " needs BF16 words, plain or in 12 bits each");
        }
        std::vector<std::byte> packed(std::size_t(kernels::rows_bytes(bits, rows, int(cols))));
        quantize_rows_host(words.data(), rows, int(cols), bits, packed.data());
        DeviceBuffer storage(packed.size());
        storage.copy_from_host(packed.data(), packed.size());
        slot.data   = storage.p;
        slot.scales = static_cast<const std::byte*>(storage.p) +
                      kernels::rows_scale_offset(bits, rows, int(cols));
        slot.bits   = bits;
        slot.values = rows * cols;
        out.coded   = true; // a wide call decodes it like a coded matrix (executor's words)
        if (&slot != &out.head) { out.coded_values = std::max(out.coded_values, slot.values); }
        out.dense_storage.push_back(std::move(storage));
    };
    const auto table =
        bind(out.embedding, "tok_embeddings/weight", {vocab, hidden},
             table_format.value_or(QType::BF16),
             host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    const int head_bits = head_q6 ? 6 : 0;
    bind_dense(out.head, "output/weight", {vocab, hidden}, "head", head_bits);
    if (head_bits) {
        std::fprintf(stderr, "Mistral 5: output head %d bits, %.0f MiB\n", head_bits,
                     double(kernels::rows_bytes(head_bits, vocab, hidden)) / 1048576);
    }
    bind(out.norm, "norm/weight", {hidden});
    bind(out.readout, "wide_residual_readout/read_logit", {3});
    std::vector<ExpertBankReferences> banks;
    out.layers.reserve(count + 1);
    // Expert parallelism over the devices' own experts: each rank's experts of each MoE layer, the
    // MTP layer's in plain ranges (no profile counts its routes).
    const std::size_t ranks = expert_split.size();
    std::vector<std::tuple<std::size_t, int, bool, artifact::ObjectHandle>> pieces;
    if (ranks) {
        if (placement != ExpertResidency::Device || ranks != device.size() || ranks < 2) {
            throw std::invalid_argument("Mistral 5 divides its device experts over two or more "
                                        "devices, a share each");
        }
        out.ends = split_shares(experts, unit_positions(experts, 1), expert_split);
        if (out.ends[1] == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
        out.owners = place_experts(experts, std::size_t(std::count(pattern, pattern + count, 'E')),
                                   out.ends, expert_counts);
        if (mtp) { out.owners.push_back(place_experts(experts, 1, out.ends, {}).front()); }
    }
    for (int i = 0; i < count + int(mtp); ++i) {
        const bool drafting = i == count;
        if (drafting) {
            const auto& config = reader.directory().component("mtp").config;
            const bool shortcut =
                config.contains("shortcut_moe") && config.at("shortcut_moe").is_boolean() &&
                config.at("shortcut_moe").get<bool>();
            if (config.at("n_layers") != 1 || config.at("depth") != 3 ||
                config.at("norm_strategy") != "megatron" || !config.at("is_moe").get<bool>() ||
                config.at("nope") != "nope" || config.at("dsa").at("topk") != index_top ||
                config.at("dsa").at("n_heads") != G::index_heads || shortcut != G::mtp_shortcut) {
                throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                              " MTP block");
            }
            component = "mtp/";
            auto& d   = out.mtp.emplace();
            bind(d.norm_e, "norm_e/weight", {hidden});
            bind(d.norm_h, "norm_h/weight", {hidden});
            bind(d.norm, "norm/weight", {hidden});
            bind_dense(d.linear, "linear/weight", {hidden, hidden * 2}, "mtp");
        }
        if (pattern[i] == 'E') { continue; }
        auto& l               = drafting ? out.mtp->layer : out.layers.emplace_back();
        l.kind                = drafting ? '*' : pattern[i];
        const std::string p   = "layers/" + std::to_string(drafting ? 0 : i) + "/";
        const auto connection = [&](Connection& x, const std::string& name) {
            const auto base = p + name + "_connection/";
            if (!drafting) {
                bind(x.read, base + "reader/read_logit", {3});
                bind(x.write, base + "writer/write_logit", {3});
                bind(x.retention, base + "writer/discount/retention_logit", {3});
            }
            bind(x.norm, p + name + "_norm/weight", {hidden});
        };
        if (l.kind == '-') {
            connection(l.ffn, "ffn");
            bind_dense(l.up, p + "ffn/ffn/w1/weight", {G::mlp, hidden}, "dense");
            bind_dense(l.down, p + "ffn/ffn/w2/weight", {hidden, G::mlp}, "dense");
            continue;
        }
        connection(l.mixer, "attention");
        const auto a = p + "attention/";
        if (l.kind == 'M') {
            l.state = out.recurrent++;
            bind_dense(l.q, a + "wq/weight", {gdp_q, hidden}, "mixer");
            bind_dense(l.k, a + "wk/weight", {gdp_k, hidden}, "mixer");
            bind_dense(l.v, a + "wv/weight", {gdp_v, hidden}, "mixer");
            bind(l.q_conv, a + "q_conv1d/weight", {gdp_q, 4});
            bind(l.k_conv, a + "k_conv1d/weight", {gdp_k, 4});
            bind(l.v_conv, a + "v_conv1d/weight", {gdp_v, 4});
            bind(l.decay, a + "w_decay/weight", {heads, hidden});
            bind(l.beta, a + "w_beta/weight", {3 * heads, hidden});
            bind_dense(l.gate, a + "wo_gate/weight", {gdp_out, hidden}, "mixer");
            bind(l.a_log, a + "decay/A_log", {heads});
            bind(l.dt, a + "decay/dt_bias", {heads});
            bind(l.o_norm, a + "o_norm/weight", {gdp_out});
            bind_dense(l.out, a + "wo/weight", {hidden, gdp_out}, "mixer");
        } else {
            l.state = out.attention++;
            bind_dense(l.q, a + "wq/weight", {attention_width, hidden}, "attn");
            bind_dense(l.k, a + "wk/weight", {256, hidden}, "attn");
            bind_dense(l.v, a + "wv/weight", {256, hidden}, "attn");
            bind_dense(l.out, a + "wo/weight", {hidden, attention_width}, "attn");
            const auto j = a + "indexer/";
            bind_dense(l.idx_q, j + "wq_b/weight", {index_q, hidden}, "index");
            bind(l.idx_k, j + "wk/weight", {128, hidden});
            bind(l.idx_w, j + "weights_proj/weight", {G::index_heads, hidden});
            bind(l.idx_norm, j + "q_input_norm/weight", {hidden});
            bind(l.idx_bias, j + "q_input_norm/bias", {hidden});
            bind(l.idx_k_norm, j + "k_norm/weight", {128});
            bind(l.idx_k_bias, j + "k_norm/bias", {128});
        }
        if (!drafting && pattern[i + 1] != 'E') { continue; }
        l.bank = out.routed++;
        connection(l.ffn, "ffn");
        if (!drafting) { bind(l.shortcut, p + "shortcut_moe_reader/read_logit", {3}); }
        if (!drafting || G::mtp_shortcut) {
            bind(l.pre_norm, p + "shortcut_moe_pre_norm/weight", {hidden});
        }
        bind(l.router, p + "gate/weight", {experts, hidden});
        bind(l.bias, p + "router_biases", {experts}, QType::FP32);
        bind_dense(l.compress, p + "routed_expert_down_proj/weight", {latent, hidden}, "latent");
        bind(l.latent_norm, p + "routed_expert_norm/weight", {latent});
        bind_dense(l.expand, p + "routed_expert_up_proj/weight", {hidden, latent}, "latent");
        bind_dense(l.up, p + "shared_experts/w1/weight", {width, hidden}, "shared");
        bind_dense(l.down, p + "shared_experts/w2/weight", {hidden, width}, "shared");
        const auto where = placement == ExpertResidency::Device ? artifact::Residency::Device
                           : placement == ExpertResidency::Host ? artifact::Residency::PinnedOrFiles
                                                                : artifact::Residency::Values;
        std::array<artifact::ObjectHandle, 2> stored_as;
        if constexpr (G::down_tiles) { binder.read_column_tiles(component + p + "experts/w2"); }
        if (!out.owners.empty()) {
            // Each rank's rows of the two banks, expert after expert, on its own device.
            for (const auto& [name, rows, columns, second] :
                 {std::tuple{p + "experts/w1", std::uint64_t(width), std::uint64_t(latent), false},
                  std::tuple{p + "experts/w2", std::uint64_t(latent), std::uint64_t(width), true}}) {
                const auto& bindings = reader.directory().bindings;
                const auto found     = bindings.find(component + name);
                if (found == bindings.end() || found->second.parts.size() != 1 ||
                    found->second.parts[0].begin != 0 ||
                    found->second.elements != std::uint64_t(experts) * rows * columns ||
                    !block_format(name)) {
                    throw artifact::ArtifactError(name +
                                                  " needs one object of ggml blocks of every "
                                                  "expert");
                }
                stored_as[second] = found->second.parts[0].object;
                for (std::size_t r = 0; r < ranks; ++r) {
                    artifact::ObjectSelection selection;
                    for (const std::uint32_t e : out.owners[std::size_t(l.bank)][r]) {
                        const std::uint64_t begin = std::uint64_t(e) * rows;
                        if (!selection.rows.empty() && selection.rows.back().second == begin) {
                            selection.rows.back().second += rows;
                        } else {
                            selection.rows.emplace_back(begin, begin + rows);
                        }
                    }
                    if (selection.rows.empty()) { continue; }
                    selection.columns = {{0, columns}};
                    pieces.emplace_back(r, l.bank, second,
                                        binder.select_device(found->second.parts[0].object,
                                                             std::move(selection), r));
                }
            }
        } else {
            auto w1 = bind(l.w1, p + "experts/w1", {experts * width, latent}, QType::GGUF_MXFP4,
                           where);
            auto w2 = bind(l.w2, p + "experts/w2", {experts * latent, width}, QType::GGUF_MXFP4,
                           where);
            stored_as = {w1.binding.parts[0].object, w2.binding.parts[0].object};
            if (where != artifact::Residency::Device) {
                banks.push_back({std::move(w1), std::move(w2)});
            }
        }
        l.tiled = stored_tiles<G>(reader, p, stored_as[0], stored_as[1]);
        if (l.bank > 0 && l.tiled != out.tiled) {
            throw artifact::ArtifactError(p + "experts/w2 needs the layout of the other layers'");
        }
        out.tiled = l.tiled;
    }
    if (vision) {
        const auto& config = reader.directory().component("vision").config;
        if (config.at("num_hidden_layers") != 30 || config.at("num_attention_heads") != 16 ||
            config.at("patch_size") != 14 || config.at("spatial_merge_size") != 2 ||
            config.at("hidden_size") != 2048 || config.at("max_image_size") != 1540 ||
            config.at("image_token_id") != 10 || config.at("image_break_token_id") != 12 ||
            config.at("image_end_token_id") != 13 || config.at("rope_theta") != 10000 ||
            !config.at("projector_gelu_tanh_approximate").get<bool>()) {
            throw artifact::ArtifactError("Expected the Mistral 5 Pixtral encoder");
        }
        component = "vision/";
        auto& v    = out.vision.emplace();
        v.streamed = stream_vision;
        // Streamed, a block's matrices go to the device as the tower reaches them.
        const auto blocks = stream_vision ? artifact::Residency::Pinned : artifact::Residency::Device;
        bind(v.patch, "vision_encoder/patch_conv/weight", {2048, 588});
        bind(v.pre, "vision_encoder/ln_pre/weight", {2048});
        bind(v.norm, "pre_mm_projector_norm/weight", {2048});
        bind(v.merge, "patch_merger/merging_layer/weight", {2048, 8192});
        bind(v.input, "vision_language_adapter/w_in/weight", {hidden, 2048});
        bind(v.output, "vision_language_adapter/w_out/weight", {hidden, hidden});
        int i = 0;
        for (auto& b : v.blocks) {
            const auto prefix = "vision_encoder/transformer/layers/" + std::to_string(i++) + "/";
            bind(b.attention_norm, prefix + "attention_norm/weight", {2048});
            bind(b.ffn_norm, prefix + "ffn_norm/weight", {2048});
            bind(b.q, prefix + "attention/wq/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.k, prefix + "attention/wk/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.v, prefix + "attention/wv/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.out, prefix + "attention/wo/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.gate, prefix + "feed_forward/w1/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.up, prefix + "feed_forward/w3/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.down, prefix + "feed_forward/w2/weight", {2048, 6144}, QType::BF16, blocks);
        }
    }
    std::optional<artifact::ParameterReference> drafts;
    if (mtp && draft_head) {
        drafts = binder.parameter("proposal/head", {vocab, hidden}, artifact::Residency::Device);
    }
    StoredExpertBanks stored(reader, banks,
                             {.experts = experts, .width = width, .input = latent, .gated = false,
                              .down_tiles = G::down_tiles});
    auto plan = std::move(binder).finish();
    if (placement == ExpertResidency::Host) {
        // The device cache the pinning may assume, since it leaves those experts out of host
        // memory: what is free after the plan's device weights, less what the executor then takes
        // (KV, workspace, the layer banks and the cache's reserve). An expert assumed cached that
        // finds no slot is read from the files at every miss, so this stays under the cache the
        // executor logs; a lower figure only duplicates experts in host memory.
        std::optional<std::uint64_t> assumed = expert_cache_bytes;
        if (!assumed) {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t planned = plan.device_capacity(0);
            // What the executor then takes: a fixed part (workspace, layer banks, the cache's
            // reserve) and the sequence state, which grows with the context. Measured on an
            // RTX 3090: the state was 382 MiB at 64K tokens and 1366 MiB at 256K (5248 bytes a
            // token and 54 MiB), and 5632 MiB in all left no hot expert without a place at 64K.
            // Free memory already excludes the re-packed dense weights. The two prefill
            // banks can lend slots during decode, but are not permanent homes. Allow for
            // allocation rounding, and never subtract the short-context KV loan here.
            constexpr std::uint64_t kFixed = 5344ULL << 20, kStateBytesPerToken = 5248;
            const std::uint64_t after = kFixed + kStateBytesPerToken * max_context +
                                        (mtp ? (64ULL << 20) + 1280ULL * max_context : 0);
            assumed = free > planned + after ? free - planned - after : 0;
            std::fprintf(stderr,
                         "Mistral 5: pinning assumes a %.0f MiB expert cache (%.0f MiB free, "
                         "%.0f MiB of device weights planned)\n",
                         double(*assumed) / 1048576, double(free) / 1048576,
                         double(planned) / 1048576);
        }
        // The most routed experts first across every layer, not the artifact's first banks whole.
        order_pinned_experts(plan, device, reader, "mistral5", stored.pieces(),
                             {.profile = routing_profile, .cache_bytes = assumed});
    }
    out.backing = artifact::materialize(reader, std::move(plan), device, observer, nullptr,
                                        {.files_after_bytes  = host_bytes,
                                         .locked_after_bytes = locked_bytes});
    for (const auto& [slot, id] : pending) { *slot = out.backing.device_parent(id).data; }
    for (const auto& [matrix, id] : mxfp8) {
        const auto& parent = out.backing.device_parent(id);
        if (parent.geometry.format != QType::MXFP8 || parent.geometry.layout != QuantLayout::RowSplit) {
            throw artifact::ArtifactError("Mistral 5 MXFP8 rows changed their layout at load");
        }
        matrix->scales = parent.data + parent.geometry.scale_offset;
    }
    for (auto& [matrix, reference] : blocks) {
        matrix->blocks =
            &out.blocks.emplace_back(native_weight(artifact::bind_view(reference, out.backing)));
    }
    for (const auto& [slot, id] : pinned) { *slot = out.backing.pinned_parent(id).data; }
    if (!out.owners.empty()) {
        out.pieces.assign(ranks, std::vector<Model::Piece>(std::size_t(out.routed)));
        for (const auto& [rank, bank, second, id] : pieces) {
            auto& piece = out.pieces[rank][std::size_t(bank)];
            (second ? piece.w2 : piece.w1) = out.backing.device_parent(id).data;
        }
        const auto own = [&](Layer& l) {
            if (l.bank < 0) { return; }
            l.w1 = out.pieces[0][std::size_t(l.bank)].w1;
            l.w2 = out.pieces[0][std::size_t(l.bank)].w2;
        };
        for (auto& l : out.layers) { own(l); }
        if (out.mtp) { own(out.mtp->layer); }
    }
    if (host_embedding) {
        out.embedding = out.backing.mapped_parent(table.binding.parts.front().object).data;
    }
    if (table_format) { out.table = native_weight(artifact::bind_view(table, out.backing)); }
    if (drafts) { out.mtp->head = native_weight(artifact::bind_view(*drafts, out.backing)); }
    out.banks = std::move(stored).resolve(reader, out.backing);
    if (!banks.empty()) {
        for (const auto& file : reader.directory().files) {
            out.files.push_back(file.path ? path.parent_path() / *file.path : path);
        }
    }
    return model;
}

} // namespace

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                            std::optional<std::uint64_t> locked_bytes,
                            const std::filesystem::path& routing_profile,
                            std::optional<std::uint64_t> expert_cache_bytes,
                            std::uint32_t max_context, int dense_bits, bool head_q6, bool mtp,
                            bool draft_head, bool vision, bool stream_vision,
                            bool host_embedding, DeviceContext& device,
                            const StartupObserver* observer, std::span<const double> expert_split,
                            const ExpertRouteCounts& expert_counts) {
    const auto& c = reader.directory().component("text").config;
    const auto as = c.at("dim") == Flash::hidden ? &load_as<Flash> : &load_as<Nano>;
    return as(reader, path, placement, host_bytes, locked_bytes, routing_profile, expert_cache_bytes,
              max_context, dense_bits, head_q6, mtp, draft_head, vision, stream_vision,
              host_embedding, device, observer, expert_split, expert_counts);
}

} // namespace ninfer::models::mistral5
