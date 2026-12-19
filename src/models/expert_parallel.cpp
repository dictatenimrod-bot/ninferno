#include "models/expert_parallel.h"

#include "core/tensor_split.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <stdexcept>

namespace ninfer::models {

namespace {

// P35 (volta-optimizations.md, INNOVATIONS.md:150): default_expert_split derives the ranks' ends
// from the runtime's free_bytes, so two cold starts with different card states deal the experts
// differently and change the order of the union. Pinning them explicitly makes the placement
// reproducible before a move to a 5-6 card NVLink server. An empty return means the variable is
// unset: place_experts then keeps today's behaviour byte for byte.
std::vector<std::uint64_t> placement_from_env(std::uint32_t experts) {
    const char* value = std::getenv("NINFER_EXPERT_PLACEMENT");
    if (value == nullptr) { return {}; }
    const std::string text(value);
    std::vector<std::uint64_t> ends;
    for (std::size_t at = 0;;) {
        const std::size_t comma = text.find(',', at);
        const std::string_view part(text.data() + at,
                                    (comma == std::string::npos ? text.size() : comma) - at);
        std::uint64_t end = 0;
        const auto [last, error] = std::from_chars(part.data(), part.data() + part.size(), end);
        if (part.empty() || error != std::errc{} || last != part.data() + part.size()) {
            throw std::invalid_argument("NINFER_EXPERT_PLACEMENT: expected comma-separated "
                                        "cumulative expert ends, e.g. 0,21,64,128");
        }
        ends.push_back(end);
        if (comma == std::string::npos) { break; }
        at = comma + 1;
    }
    if (ends.size() < 2 || ends.front() != 0 || ends.back() != experts) {
        throw std::invalid_argument("NINFER_EXPERT_PLACEMENT: the cumulative ends must start at 0 "
                                    "and end at " + std::to_string(experts) + " experts");
    }
    for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
        if (ends[r + 1] <= ends[r]) {
            throw std::invalid_argument("NINFER_EXPERT_PLACEMENT: every rank needs an expert");
        }
    }
    return ends;
}

} // namespace

std::uint64_t stored_bytes(const artifact::Reader& reader,
                           const std::function<bool(std::string_view)>& picked) {
    std::set<std::size_t> objects;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (!picked(name)) { continue; }
        for (const auto& part : binding.parts) { objects.insert(part.object.index); }
    }
    std::uint64_t total = 0;
    for (const std::size_t index : objects) {
        total += artifact::object_bytes(reader.directory().object(artifact::ObjectHandle{index}));
    }
    return total;
}
std::vector<double> default_expert_split(const artifact::Reader& reader,
                                         const std::function<bool(std::string_view)>& loaded,
                                         const std::function<bool(std::string_view)>& expert,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed) {
    if (free_bytes.size() < 2 || speed.size() != free_bytes.size()) {
        throw std::invalid_argument("an expert split needs the free bytes and speed of each rank");
    }
    // State, workspace and the CUDA context beside the weights: the sequences' state and the
    // activation planes on rank 0, a peer's planes, workspace and exchange buffers.
    constexpr std::uint64_t kFirstMargin = 3ULL << 30, kPeerMargin = 1ULL << 30;
    const std::uint64_t divided =
        stored_bytes(reader, [&](std::string_view name) { return loaded(name) && expert(name); });
    const std::uint64_t first =
        stored_bytes(reader, [&](std::string_view name) { return loaded(name) && !expert(name); });
    if (divided == 0) { return std::vector<double>(speed.begin(), speed.end()); }
    std::vector<double> capacity(free_bytes.size());
    for (std::size_t rank = 0; rank < free_bytes.size(); ++rank) {
        const std::uint64_t whole = rank == 0 ? kFirstMargin + first : kPeerMargin;
        capacity[rank] =
            free_bytes[rank] > whole ? double(free_bytes[rank] - whole) / double(divided) : 0.0;
    }
    return fill_shares(speed, capacity);
}

ExpertOwners place_experts(std::uint32_t experts, std::size_t layers,
                           std::span<const std::uint64_t> ends,
                           std::span<const std::vector<std::uint64_t>> counts) {
    const std::vector<std::uint64_t> pinned = placement_from_env(experts);
    if (!pinned.empty()) {
        if (pinned.size() != ends.size()) {
            throw std::invalid_argument("NINFER_EXPERT_PLACEMENT: " +
                                        std::to_string(pinned.size() - 1) +
                                        " ranks, but the run's split has " +
                                        std::to_string(ends.size()) + " ends");
        }
        ends = pinned;
    }
    if (ends.size() < 2 || ends.front() != 0 || ends.back() != experts) {
        throw std::invalid_argument("expert placement: the shares do not cover the experts");
    }
    for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
        if (ends[r + 1] <= ends[r]) {
            throw std::invalid_argument("expert placement: every rank needs an expert");
        }
    }
    if (!counts.empty() && counts.size() != layers) {
        throw std::invalid_argument("expert placement: the routing profile has " +
                                    std::to_string(counts.size()) + " layers, the model " +
                                    std::to_string(layers));
    }
    const std::size_t ranks = ends.size() - 1;
    ExpertOwners owners(layers, std::vector<std::vector<std::uint32_t>>(ranks));
    std::vector<std::uint32_t> order(experts);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        std::iota(order.begin(), order.end(), 0U);
        if (!counts.empty()) {
            const auto& routed = counts[layer];
            if (routed.size() != experts) {
                throw std::invalid_argument("expert placement: a profile layer of " +
                                            std::to_string(routed.size()) + " experts, the model's " +
                                            std::to_string(experts));
            }
            std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
                return routed[a] > routed[b];
            });
        }
        for (std::size_t r = 0; r < ranks; ++r) {
            auto& held = owners[layer][r];
            held.assign(order.begin() + std::ptrdiff_t(ends[r]),
                        order.begin() + std::ptrdiff_t(ends[r + 1]));
            std::sort(held.begin(), held.end());
        }
    }
    return owners;
}

std::string describe_expert_owners(const ExpertOwners& owners,
                                   std::span<const std::vector<std::uint64_t>> counts) {
    if (owners.empty()) { return {}; }
    const std::size_t ranks = owners.front().size();
    const auto consecutive  = [](const std::vector<std::uint32_t>& held) {
        return !held.empty() && held.back() - held.front() + 1 == held.size();
    };
    bool runs = true;
    for (const auto& layer : owners) {
        for (std::size_t r = 0; r < ranks; ++r) {
            runs = runs && consecutive(layer[r]) && layer[r] == owners.front()[r];
        }
    }
    std::string out;
    if (runs) {
        for (std::size_t r = 0; r < ranks; ++r) {
            const auto& held = owners.front()[r];
            out += (r == 0 ? "" : ", ") + std::to_string(held.front()) + "-" +
                   std::to_string(held.back());
        }
        return out;
    }
    std::vector<double> share(ranks, 0.0);
    double total = 0;
    for (std::size_t layer = 0; layer < owners.size() && layer < counts.size(); ++layer) {
        for (std::size_t r = 0; r < ranks; ++r) {
            for (const std::uint32_t e : owners[layer][r]) {
                share[r] += double(counts[layer][e]);
                total += double(counts[layer][e]);
            }
        }
    }
    for (std::size_t r = 0; r < ranks; ++r) {
        char percent[32];
        std::snprintf(percent, sizeof(percent), "%.1f%%", total > 0 ? 100.0 * share[r] / total : 0.0);
        out += (r == 0 ? "" : ", ") + std::to_string(owners.front()[r].size()) +
               (r == 0 ? " (" + std::string(percent) + " of the profile's routes)"
                       : " (" + std::string(percent) + ")");
    }
    return out;
}

} // namespace ninfer::models
