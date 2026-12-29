#pragma once

// Honeycomb (shisuiki/neuromance) batch-adaptive speculative depth K(B), ported from
// /tmp/opencode/honeycomb-src/packages/q4sfuse/q4sfuse/spec_k.py:24-54 and
// /tmp/opencode/honeycomb-src/packages/q27fuse/q27fuse/draftscreen.py (acceptance telemetry).
//
// OFF by default. Enabled only by env:
//   NINFER_HONEYCOMB_ADAPTIVE_K="K1@n1,K2@n2,..."  (e.g. "7@1,5@2,3@4")
//     From n_i decoding requests up, cap the widest speculator draft width at K_i.
//     An entry "-1@n" keeps the engine's own width; malformed values are ignored (fail-safe).
//   NINFER_HONEYCOMB_ADAPTIVE_K_ACCEPT=1
//     Additionally cap K from a thread-local EMA of observed draft acceptance, so low-acceptance
//     contexts fall back to 1..3 drafts without touching the existing adaptive-MTP controller.
//
// Both paths are inert when unset and leave ninfer::runtime::shared_round_drafts bit-identical.
// Scalar C++17: ppc64le-safe, no x86 intrinsics, no CUDA dependency, no prebuilt .so.

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace ninfer::runtime::honeycomb_spec_k {

inline constexpr std::string_view kLadderEnv = "NINFER_HONEYCOMB_ADAPTIVE_K";
inline constexpr std::string_view kAcceptEnv = "NINFER_HONEYCOMB_ADAPTIVE_K_ACCEPT";

struct LadderEntry {
    std::uint32_t min_reqs = 1;
    std::int32_t k         = -1; // -1: keep the engine's widest
};

class Ladder final {
public:
    static const Ladder& instance() noexcept {
        static const Ladder ladder;
        return ladder;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    [[nodiscard]] std::uint32_t k_for(std::size_t decoding, std::uint32_t widest) const noexcept {
        if (!enabled_ || decoding == 0 || widest == 0) { return widest; }
        std::int32_t chosen = -1;
        for (const auto& e : entries_) {
            if (decoding >= e.min_reqs) { chosen = e.k; }
            else { break; }
        }
        if (chosen < 0) { return widest; }
        return std::min(static_cast<std::uint32_t>(chosen), widest);
    }

private:
    Ladder() noexcept {
        const char* raw = std::getenv(kLadderEnv.data());
        if (raw == nullptr) { return; }
        std::string_view text(raw);
        while (!text.empty()) {
            const auto comma = text.find(',');
            auto part = text.substr(0, comma);
            const auto at = part.find('@');
            if (at == std::string_view::npos) { entries_.clear(); return; }
            std::int32_t k = 0, n = 0;
            const auto k_part = part.substr(0, at);
            const auto n_part = part.substr(at + 1);
            const auto rk = std::from_chars(k_part.data(), k_part.data() + k_part.size(), k);
            const auto rn = std::from_chars(n_part.data(), n_part.data() + n_part.size(), n);
            if (rk.ec != std::errc{} || rk.ptr != k_part.data() + k_part.size() ||
                rn.ec != std::errc{} || rn.ptr != n_part.data() + n_part.size() ||
                n < 1 || k < -1 || k > 63) {
                entries_.clear(); // fail-safe: ignore a malformed env value
                return;
            }
            entries_.push_back(LadderEntry{static_cast<std::uint32_t>(n), k});
            if (comma == std::string_view::npos) { break; }
            text.remove_prefix(comma + 1);
        }
        if (!entries_.empty()) {
            std::stable_sort(entries_.begin(), entries_.end(),
                             [](const LadderEntry& a, const LadderEntry& b) {
                                 return a.min_reqs < b.min_reqs;
                             });
            enabled_ = true;
        }
    }

    std::vector<LadderEntry> entries_;
    bool enabled_ = false;
};

// Thread-local EMA of per-draft acceptance, mirroring MtpAdaptiveSignal's fast/slow rates
// (/tmp/opencode/ninferno-kport/src/runtime/contract/mtp_adaptive.h:33-52). Used ONLY when
// NINFER_HONEYCOMB_ADAPTIVE_K_ACCEPT=1, and never modifies adaptive-MTP state.
class AcceptanceEma final {
public:
    void observe(std::uint32_t proposed, std::uint32_t accepted) noexcept {
        proposed = std::min(proposed, 15U);
        accepted = std::min(accepted, proposed);
        for (std::uint32_t pos = 0; pos < proposed; ++pos) {
            const float sample = pos < accepted ? 1.0F : 0.0F;
            fast_ += 0.375F * (sample - fast_);
            slow_ += 0.125F * (sample - slow_);
        }
        if (observations_ != UINT32_MAX) { ++observations_; }
    }

    [[nodiscard]] std::uint32_t cap(std::uint32_t widest) const noexcept {
        if (observations_ < 8U) { return widest; }
        const float rate = 0.75F * fast_ + 0.25F * slow_;
        if (rate < 0.30F) { return std::min(widest, 1U); }
        if (rate < 0.45F) { return std::min(widest, 3U); }
        return widest;
    }

private:
    float fast_ = 0.54F, slow_ = 0.54F;
    std::uint32_t observations_ = 0;
};

inline bool acceptance_enabled() noexcept {
    const char* v = std::getenv(kAcceptEnv.data());
    return v != nullptr && v[0] == '1';
}

inline AcceptanceEma& acceptance_ema() noexcept {
    static thread_local AcceptanceEma ema;
    return ema;
}

inline std::uint32_t effective_widest(std::size_t decoding, std::uint32_t widest) noexcept {
    std::uint32_t k = Ladder::instance().k_for(decoding, widest);
    if (k != 0 && acceptance_enabled()) {
        k = acceptance_ema().cap(k);
    }
    return k;
}

} // namespace ninfer::runtime::honeycomb_spec_k
