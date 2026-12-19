#include "models/qwen4_exp/head_lora.h"

#include "models/qwen3_5/frontend/digest.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::qwen4_exp {
namespace {

class HeadLoraError {
public:
    explicit HeadLoraError(const std::filesystem::path& path)
        : prefix_("LoRA adapter " + path.string() + ": ") {}

    [[noreturn]] void fail(const std::string& message) const {
        throw std::invalid_argument(prefix_ + message);
    }

    void require(bool condition, const std::string& message) const {
        if (!condition) { fail(message); }
    }

private:
    std::string prefix_;
};

std::vector<std::uint8_t> read_file(const std::filesystem::path& path,
                                    const HeadLoraError& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    error.require(in.good(), "cannot open the file");
    const std::streamoff size = in.tellg();
    error.require(size >= 0, "cannot size the file");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), size);
    error.require(in.good() || in.eof(), "cannot read the file");
    return bytes;
}

// The GGUF value and tensor types this reader meets (ggml.h, gguf.h), as the Qwen3.5 steering
// reader meets them.
enum GgufType : std::uint32_t {
    kGgufU8     = 0,
    kGgufI8     = 1,
    kGgufU16    = 2,
    kGgufI16    = 3,
    kGgufU32    = 4,
    kGgufI32    = 5,
    kGgufF32    = 6,
    kGgufBool   = 7,
    kGgufString = 8,
    kGgufArray  = 9,
    kGgufU64    = 10,
    kGgufI64    = 11,
    kGgufF64    = 12,
};
constexpr std::uint32_t kGgmlF32  = 0;
constexpr std::uint32_t kGgmlF16  = 1;
constexpr std::uint32_t kGgmlBF16 = 30;

struct GgufTensor {
    std::string name;
    std::array<std::uint64_t, 4> ne{1, 1, 1, 1};
    std::uint32_t dims   = 0;
    std::uint32_t type   = 0;
    std::uint64_t offset = 0;
};

// The parts of a GGUF file the adapters use: string and numeric metadata, and the tensor
// directory with each tensor's absolute file offset. The tensors' bytes are the file's own:
// an external payload is not read.
struct GgufFile {
    std::vector<std::uint8_t> bytes;
    std::map<std::string, std::string, std::less<>> strings;
    std::map<std::string, double, std::less<>> numbers;
    std::map<std::string, std::uint32_t, std::less<>> types;
    std::vector<GgufTensor> tensors;
};

class Cursor {
public:
    Cursor(std::span<const std::uint8_t> bytes, const HeadLoraError& error)
        : bytes_(bytes), error_(error) {}

    template <class T>
    T read() {
        need(sizeof(T));
        T value;
        std::memcpy(&value, bytes_.data() + position_, sizeof(T));
        position_ += sizeof(T);
        return value;
    }

    std::string string() {
        const auto size = read<std::uint64_t>();
        need(size);
        std::string value(reinterpret_cast<const char*>(bytes_.data() + position_),
                          static_cast<std::size_t>(size));
        position_ += static_cast<std::size_t>(size);
        return value;
    }

    void skip(std::uint64_t size) {
        need(size);
        position_ += static_cast<std::size_t>(size);
    }

    [[nodiscard]] std::size_t position() const noexcept { return position_; }

private:
    void need(std::uint64_t size) const {
        error_.require(size <= bytes_.size() - position_, "GGUF data runs past the end of the file");
    }

    std::span<const std::uint8_t> bytes_;
    const HeadLoraError& error_;
    std::size_t position_ = 0;
};

std::uint64_t scalar_bytes(std::uint32_t type, const HeadLoraError& error) {
    switch (type) {
    case kGgufU8:
    case kGgufI8:
    case kGgufBool: return 1;
    case kGgufU16:
    case kGgufI16: return 2;
    case kGgufU32:
    case kGgufI32:
    case kGgufF32: return 4;
    case kGgufU64:
    case kGgufI64:
    case kGgufF64: return 8;
    default: error.fail("unknown GGUF value type " + std::to_string(type));
    }
}

void skip_value(Cursor& cursor, std::uint32_t type, const HeadLoraError& error, int depth = 0) {
    if (type == kGgufString) {
        (void)cursor.string();
        return;
    }
    if (type != kGgufArray) {
        cursor.skip(scalar_bytes(type, error));
        return;
    }
    error.require(depth < 4, "GGUF arrays nest too deeply");
    const auto element = cursor.read<std::uint32_t>();
    const auto count   = cursor.read<std::uint64_t>();
    if (element == kGgufString || element == kGgufArray) {
        for (std::uint64_t index = 0; index < count; ++index) {
            skip_value(cursor, element, error, depth + 1);
        }
        return;
    }
    const std::uint64_t size = scalar_bytes(element, error);
    error.require(count <= std::numeric_limits<std::uint64_t>::max() / size,
                  "a GGUF array size overflows");
    cursor.skip(count * size);
}

double read_number(Cursor& cursor, std::uint32_t type, const HeadLoraError& error) {
    switch (type) {
    case kGgufU8: return cursor.read<std::uint8_t>();
    case kGgufI8: return cursor.read<std::int8_t>();
    case kGgufU16: return cursor.read<std::uint16_t>();
    case kGgufI16: return cursor.read<std::int16_t>();
    case kGgufU32: return cursor.read<std::uint32_t>();
    case kGgufI32: return cursor.read<std::int32_t>();
    case kGgufF32: return cursor.read<float>();
    case kGgufBool: return cursor.read<std::uint8_t>() != 0 ? 1.0 : 0.0;
    case kGgufU64: return static_cast<double>(cursor.read<std::uint64_t>());
    case kGgufI64: return static_cast<double>(cursor.read<std::int64_t>());
    case kGgufF64: return cursor.read<double>();
    default: error.fail("unknown GGUF value type " + std::to_string(type));
    }
}

GgufFile read_gguf(const std::filesystem::path& path, const HeadLoraError& error) {
    GgufFile file;
    file.bytes = read_file(path, error);
    Cursor cursor(file.bytes, error);
    const auto magic = cursor.read<std::uint32_t>();
    error.require(magic == 0x46554747U, "is not a GGUF file");
    const auto version = cursor.read<std::uint32_t>();
    error.require(version == 2 || version == 3,
                  "GGUF version " + std::to_string(version) + " is not supported");
    const auto tensor_count = cursor.read<std::uint64_t>();
    const auto value_count  = cursor.read<std::uint64_t>();
    error.require(tensor_count <= file.bytes.size() && value_count <= file.bytes.size(),
                  "GGUF counts exceed the file");
    for (std::uint64_t index = 0; index < value_count; ++index) {
        std::string key  = cursor.string();
        const auto type  = cursor.read<std::uint32_t>();
        file.types[key] = type;
        if (type == kGgufString) {
            file.strings[key] = cursor.string();
        } else if (type == kGgufArray) {
            skip_value(cursor, type, error);
        } else {
            file.numbers[key] = read_number(cursor, type, error);
        }
    }
    file.tensors.reserve(static_cast<std::size_t>(tensor_count));
    for (std::uint64_t index = 0; index < tensor_count; ++index) {
        GgufTensor tensor;
        tensor.name = cursor.string();
        tensor.dims = cursor.read<std::uint32_t>();
        error.require(tensor.dims >= 1 && tensor.dims <= 4,
                      "tensor '" + tensor.name + "' has " + std::to_string(tensor.dims) +
                          " dimensions");
        for (std::uint32_t dim = 0; dim < tensor.dims; ++dim) {
            tensor.ne[dim] = cursor.read<std::uint64_t>();
        }
        tensor.type   = cursor.read<std::uint32_t>();
        tensor.offset = cursor.read<std::uint64_t>();
        file.tensors.push_back(std::move(tensor));
    }
    std::uint64_t alignment = 32;
    if (const auto found = file.numbers.find("general.alignment"); found != file.numbers.end()) {
        alignment = static_cast<std::uint64_t>(found->second);
    }
    error.require(alignment != 0 && std::has_single_bit(alignment),
                  "general.alignment is not a power of two");
    const std::uint64_t data = (cursor.position() + alignment - 1) / alignment * alignment;
    for (GgufTensor& tensor : file.tensors) {
        constexpr std::uint64_t kElementLimit = 1ULL << 40U;
        std::uint64_t elements                = 1;
        for (const std::uint64_t extent : tensor.ne) {
            error.require(extent != 0 && extent <= kElementLimit &&
                              elements <= kElementLimit / extent,
                          "tensor '" + tensor.name + "' has an invalid shape");
            elements *= extent;
        }
        std::uint64_t element_bytes = 0;
        if (tensor.type == kGgmlF32) { element_bytes = 4; }
        if (tensor.type == kGgmlF16 || tensor.type == kGgmlBF16) { element_bytes = 2; }
        error.require(element_bytes != 0, "tensor '" + tensor.name + "' is ggml type " +
                                              std::to_string(tensor.type) +
                                              "; F32, F16 and BF16 are read");
        error.require(tensor.offset <= file.bytes.size() &&
                          data <= file.bytes.size() - tensor.offset &&
                          elements * element_bytes <= file.bytes.size() - data - tensor.offset,
                      "tensor '" + tensor.name + "' runs past the end of the file");
        tensor.offset += data;
    }
    return file;
}

std::uint64_t elements(const GgufTensor& tensor) {
    return tensor.ne[0] * tensor.ne[1] * tensor.ne[2] * tensor.ne[3];
}

float half_to_float(std::uint16_t bits) {
    const std::uint32_t sign     = (bits & 0x8000U) << 16U;
    const std::uint32_t exponent = (bits >> 10U) & 0x1fU;
    std::uint32_t mantissa       = bits & 0x3ffU;
    std::uint32_t out            = 0;
    if (exponent == 0x1fU) {
        out = sign | 0x7f800000U | (mantissa << 13U);
    } else if (exponent != 0) {
        out = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
    } else if (mantissa != 0) {
        std::uint32_t shift = 0;
        while ((mantissa & 0x400U) == 0) {
            mantissa <<= 1U;
            ++shift;
        }
        out = sign | ((113U - shift) << 23U) | ((mantissa & 0x3ffU) << 13U);
    } else {
        out = sign;
    }
    return std::bit_cast<float>(out);
}

std::vector<float> tensor_values(const GgufFile& file, const GgufTensor& tensor) {
    const auto count = static_cast<std::size_t>(elements(tensor));
    std::vector<float> values(count);
    const std::uint8_t* data = file.bytes.data() + tensor.offset;
    for (std::size_t index = 0; index < count; ++index) {
        if (tensor.type == kGgmlF32) {
            std::memcpy(&values[index], data + 4 * index, 4);
        } else {
            std::uint16_t bits = 0;
            std::memcpy(&bits, data + 2 * index, 2);
            values[index] = tensor.type == kGgmlF16
                                ? half_to_float(bits)
                                : std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
        }
    }
    return values;
}

std::string text_value(const GgufFile& file, std::string_view key) {
    const auto found = file.strings.find(key);
    return found == file.strings.end() ? std::string() : found->second;
}

} // namespace

std::vector<HeadLoraAdapter> load_head_lora_adapters(const std::vector<ninfer::LoraAdapterSource>& sources,
                                                     std::uint32_t hidden_size,
                                                     std::uint32_t vocab_size) {
    if (sources.size() > kMaximumLoraAdapters) {
        throw std::invalid_argument("at most " + std::to_string(kMaximumLoraAdapters) +
                                    " LoRA adapters can be loaded");
    }
    std::vector<HeadLoraAdapter> adapters;
    adapters.reserve(sources.size());
    for (const ninfer::LoraAdapterSource& source : sources) {
        const HeadLoraError error(source.path);
        error.require(std::isfinite(source.scale), "its scale is not finite");
        const GgufFile file = read_gguf(source.path, error);
        error.require(text_value(file, "general.type") == "adapter" &&
                          text_value(file, "adapter.type") == "lora",
                      "is not a LoRA adapter (general.type adapter, adapter.type lora)");
        error.require(text_value(file, "general.architecture") == "qwen4exp",
                      "is an adapter for '" + text_value(file, "general.architecture") +
                          "', and the model is 'qwen4exp'");
        error.require(!file.types.contains("adapter.alora.invocation_tokens"),
                      "is an activated LoRA, which this engine does not run");
        float alpha = 1.0F;
        if (const auto found = file.numbers.find("adapter.lora.alpha"); found != file.numbers.end()) {
            error.require(file.types.at("adapter.lora.alpha") == kGgufF32,
                          "adapter.lora.alpha is not an F32 value");
            alpha = static_cast<float>(found->second);
            error.require(std::isfinite(alpha), "adapter.lora.alpha is not finite");
        }

        const GgufTensor* a = nullptr;
        const GgufTensor* b = nullptr;
        for (const GgufTensor& tensor : file.tensors) {
            const std::string_view name = tensor.name;
            if (name == "output.weight.lora_a") {
                error.require(a == nullptr, "holds output.weight.lora_a twice");
                a = &tensor;
            } else if (name == "output.weight.lora_b") {
                error.require(b == nullptr, "holds output.weight.lora_b twice");
                b = &tensor;
            } else {
                error.fail("tensor '" + tensor.name +
                           "' is not a site this engine applies: it runs adapters that scale "
                           "the output head's logits, and only output.weight");
            }
        }
        error.require(a != nullptr && b != nullptr,
                      "holds no output.weight.lora_a/lora_b pair");
        const std::uint64_t rank = b->ne[0];
        error.require(rank >= 1 && rank <= kMaxHeadLoraRank,
                      "the adapter's rank is " + std::to_string(rank) + "; this engine runs "
                      "ranks 1 to " + std::to_string(kMaxHeadLoraRank));
        // llama.cpp's layout reversed into GGML dims: A [hidden, rank], B [rank, vocab].
        error.require(a->dims == 2 && a->ne[0] == hidden_size && a->ne[1] == rank &&
                          b->dims == 2 && b->ne[1] == vocab_size,
                      "'output.weight' has lora_a [" + std::to_string(a->ne[0]) + ", " +
                          std::to_string(a->ne[1]) + "] and lora_b [" + std::to_string(b->ne[0]) +
                          ", " + std::to_string(b->ne[1]) + "], and the model's hidden is " +
                          std::to_string(hidden_size) + " with a vocabulary of " +
                          std::to_string(vocab_size));
        std::vector<float> a_values = tensor_values(file, *a);
        std::vector<float> b_values = tensor_values(file, *b);
        for (const float value : a_values) {
            error.require(std::isfinite(value), "'output.weight.lora_a' holds a value that "
                                                "is not finite");
        }
        for (const float value : b_values) {
            error.require(std::isfinite(value), "'output.weight.lora_b' holds a value that "
                                                "is not finite");
        }
        HeadLoraAdapter adapter;
        adapter.path          = source.path;
        adapter.default_scale = source.scale;
        adapter.alpha         = alpha;
        adapter.rank          = static_cast<std::uint32_t>(rank);
        adapter.a             = std::move(a_values);
        adapter.b             = std::move(b_values);
        adapter.digest        = models::qwen3_5::frontend::sha256(
            std::span<const std::uint8_t>(file.bytes));
        adapters.push_back(std::move(adapter));
    }
    return adapters;
}

} // namespace ninfer::models::qwen4_exp