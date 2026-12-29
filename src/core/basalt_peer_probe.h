// basalt_peer_probe.h — Volta P2P default-off guard + 64 KiB bidirectional link probe.
//
// Source (verified by source inspection):
//   /tmp/opencode/lapilli-v100-src/src/core/card_link.cpp:26-46 (peer_access_off / Volta gate)
//   /tmp/opencode/lapilli-v100-src/src/core/card_link.cpp:50-93 (PairState, probe_word, check)
//   /tmp/opencode/lapilli-v100-src/src/core/card_link.cpp:95-260 (verify_peer_link: 4 stages)
//   /tmp/opencode/lapilli-v100-src/src/core/card_link.cpp:262-328 (disable both ways + warn)
//   /tmp/opencode/lapilli-v100-src/src/core/card_link_probe.cu:1-33 (UVA xor kernel)
//   /tmp/opencode/lapilli-v100-src/docs/v100.md:236,345-346 (silent corruption on test V100s)
//
// Why ninfer needs it:
//   ninfer's DeviceContext::enable_peer (src/core/device.cu:479-514) already has a small
//   3-word probe_peer (device.cu:121-164), IOMMU/BAR1 preflight (src/core/peer_preflight.cpp:82-104),
//   and NVLink topology query (src/core/nvlink.cpp:126-144). What it lacks is:
//     1. A Volta default-off guard: on sm_70, Basalt refuses direct P2P unless
//        BASALT_PEER_NO_P2P=0 explicitly asks for it, *before* enabling the link or probing.
//     2. A full 64 KiB check of BOTH DMA directions and BOTH UVA kernel directions
//        (MRd/MWr), with a deterministic word pattern and first-mismatch diagnostics.
//     3. Both-way disable + cached PairState so a corrupt pair is never retried.
//   On AC922 (6xV100 NVLink2) this is a safety gate, not a performance feature: set
//   NINFER_PEER_NO_P2P=0 explicitly to opt in once the link passes the 64 KiB probe.
//
// ninfer insertion points (absolute paths):
//   /tmp/opencode/ninferno-kport/src/core/device.cu:479 (start of DeviceContext::enable_peer):
//       if (basalt_port::peer_p2p_disabled_by_policy(count)) return false;
//       replace probe_peer(from.device, to.device) at device.cu:510 with
//       basalt_port::verify_peer_link(from.device, to.device, reason);
//       on failure call basalt_port::disable_pair_both_ways(from.device, to.device).
//   /tmp/opencode/ninferno-kport/src/core/stage_link.cu:68-75 (transport selection):
//       context.peer_access(from_rank, to_rank) already reflects the guard's verdict.
//   /tmp/opencode/ninferno-kport/src/core/tensor_parallel.cu:1379 (peer_ = context.peer_access()):
//       no change needed; an unavailable pair forces StagedHost or an explicit error.
//
// CUDA 12.4 / AC922: cudaMemcpyPeerAsync, cudaDeviceEnablePeerAccess, UVA kernel are all
// CUDA 10+ and sm_70 safe. Device-binding RAII (cudaSetDevice) is required before every
// CUDA call on each card; no x86 intrinsics in host code.
// OFF by default on Volta: opt in with NINFER_PEER_NO_P2P=0.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace ninfer::basalt_port {

// True when direct P2P must be refused by default. Basalt card_link.cpp:26-46:
//   * NINFER_PEER_NO_P2P (or BASALT_PEER_NO_P2P) set to anything but "0" -> off;
//   * set to "0" -> allowed (explicit opt-in, still subject to the 64 KiB probe);
//   * unset -> off if ANY visible device has compute capability major == 7 (Volta),
//     otherwise allowed (falls through to the existing preflight + probe).
bool peer_p2p_disabled_by_policy(int device_count, const char** reason = nullptr);

// 64 KiB bidirectional integrity probe between two peer-access-enabled devices.
// Returns empty string on success, otherwise the first failing stage + mismatch count.
// Stages (card_link.cpp:153-256):
//   1. DMA pull  (b -> a) via cudaMemcpyPeerAsync on a
//   2. DMA push  (a -> b) via cudaMemcpyPeerAsync on a
//   3. UVA kernel on a reads b (MRd), stores to a XOR 0x5A5A5A5A
//   4. UVA kernel on a writes b (MWr) from a XOR 0xA5A5A5A5
// Stage 3/4 run only when both cards report cudaDevAttrUnifiedAddressing.
std::string verify_peer_link(int a, int b);

// Disable peer access in both directions and mark the pair Corrupt in the guard cache.
void disable_pair_both_ways(int a, int b);

// Cached pair state for callers that want to avoid re-enabling a known-corrupt pair.
class PeerLinkGuard {
public:
    enum class State : std::uint8_t { Verified, Unavailable, Corrupt };

    // Enables peer access for (from, to) if policy allows, then runs verify_peer_link.
    // On probe failure both directions are disabled and cached as Corrupt.
    // `driver_can` receives whether cudaDeviceCanAccessPeer reported 1.
    bool allow(int from, int to, std::string& reason, bool* driver_can = nullptr);
    bool cached_state(int from, int to, State& state) const;
    void mark_corrupt(int a, int b);

private:
    mutable std::mutex mu_;
    std::map<std::pair<int, int>, State> state_;
};

} // namespace ninfer::basalt_port
