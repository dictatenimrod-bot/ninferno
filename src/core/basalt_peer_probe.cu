// basalt_peer_probe.cu — implementation of basalt_peer_probe.h (Basalt card_link.cpp/port).
#include "basalt_peer_probe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::basalt_port {
namespace {

// RAII device binding: every CUDA call must run with its target device current
// (same pattern as ninfer::DeviceBinding, src/core/device.cu:177-184).
class OnDevice {
public:
    explicit OnDevice(int device) {
        (void)cudaGetDevice(&previous_);
        if (previous_ != device) { (void)cudaSetDevice(device); current_set_ = device; }
    }
    ~OnDevice() {
        if (previous_ >= 0 && previous_ != current_set_) { (void)cudaSetDevice(previous_); }
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
private:
    int previous_   = -1;
    int current_set_ = -1;
};

constexpr int kProbeThreads = 256;

__device__ __forceinline__ void peer_uva_copy_xor_stage(uint32_t* __restrict__ dst,
                                                         const uint32_t* __restrict__ src,
                                                         std::size_t n_words, uint32_t mask,
                                                         unsigned int bx) {
    const std::size_t i = static_cast<std::size_t>(bx) * kProbeThreads + threadIdx.x;
    if (i < n_words) { dst[i] = src[i] ^ mask; }
}

__global__ void __launch_bounds__(kProbeThreads)
peer_uva_copy_xor_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src,
                         std::size_t n_words, uint32_t mask) {
    peer_uva_copy_xor_stage(dst, src, n_words, mask, blockIdx.x);
}

cudaError_t launch_peer_uva_copy_xor(uint32_t* dst, const uint32_t* src, std::size_t n_words,
                                     uint32_t mask, cudaStream_t stream) {
    if (n_words == 0) { return cudaSuccess; }
    const unsigned int blocks = static_cast<unsigned int>((n_words + kProbeThreads - 1) / kProbeThreads);
    peer_uva_copy_xor_kernel<<<blocks, kProbeThreads, 0, stream>>>(dst, src, n_words, mask);
    return cudaGetLastError();
}

std::mutex g_p2p_mu;
std::map<std::pair<int, int>, PeerLinkGuard::State> g_pair_state;

uint32_t probe_word(uint32_t i, uint32_t seed) {
    uint32_t x = (i + 1u) * 2654435761u ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    return x ^ (x >> 15);
}

void fill_probe_pattern(std::vector<uint32_t>& buf, uint32_t seed) {
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = probe_word(static_cast<uint32_t>(i), seed);
    }
}

bool check_probe_words(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want,
                       uint32_t xor_mask, const char* stage, std::string& reason) {
    std::size_t bad = 0, first_idx = 0;
    uint32_t first_got = 0, first_want = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const uint32_t exp = want[i] ^ xor_mask;
        if (got[i] != exp) {
            if (bad == 0) { first_idx = i; first_got = got[i]; first_want = exp; }
            ++bad;
        }
    }
    if (bad == 0) { return true; }
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "%s: %zu/%zu words mismatched (first at [%zu]: got 0x%08x, expected 0x%08x)",
                  stage, bad, got.size(), first_idx, first_got, first_want);
    reason = msg;
    return false;
}

} // namespace

bool peer_p2p_disabled_by_policy(int device_count, const char** why) {
    const char* e1 = std::getenv("NINFER_PEER_NO_P2P");
    const char* e2 = std::getenv("BASALT_PEER_NO_P2P");
    const char* reason = "Volta";
    bool off = false;
    if (e1 != nullptr && *e1 != '\0') {
        reason = "NINFER_PEER_NO_P2P";
        off = std::strcmp(e1, "0") != 0;
    } else if (e2 != nullptr && *e2 != '\0') {
        reason = "BASALT_PEER_NO_P2P";
        off = std::strcmp(e2, "0") != 0;
    } else {
        for (int a = 0; a < device_count && !off; ++a) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, a) == cudaSuccess &&
                major == 7) {
                off = true;
            }
            (void)cudaGetLastError();
        }
    }
    if (why != nullptr) { *why = reason; }
    return off;
}

std::string verify_peer_link(int a, int b) {
    constexpr std::size_t kProbeWords = 16384; // 64 KiB
    constexpr std::size_t kProbeBytes = kProbeWords * sizeof(uint32_t);

    uint32_t* d_a = nullptr;
    uint32_t* d_b = nullptr;
    cudaStream_t st_a = nullptr;
    cudaStream_t st_b = nullptr;

    auto cleanup = [&]() {
        if (st_a != nullptr) { OnDevice on(a); (void)cudaStreamDestroy(st_a); st_a = nullptr; }
        if (st_b != nullptr) { OnDevice on(b); (void)cudaStreamDestroy(st_b); st_b = nullptr; }
        if (d_a != nullptr) { OnDevice on(a); (void)cudaFree(d_a); d_a = nullptr; }
        if (d_b != nullptr) { OnDevice on(b); (void)cudaFree(d_b); d_b = nullptr; }
        (void)cudaGetLastError();
    };
    auto fail_cuda = [&](const char* stage, cudaError_t err) -> std::string {
        std::string reason = std::string(stage) + ": " + cudaGetErrorString(err);
        cleanup();
        return reason;
    };

    {
        OnDevice on(a);
        cudaError_t e = cudaMalloc(&d_a, kProbeBytes);
        if (e != cudaSuccess) { return fail_cuda("cudaMalloc(src)", e); }
        e = cudaStreamCreateWithFlags(&st_a, cudaStreamNonBlocking);
        if (e != cudaSuccess) { return fail_cuda("cudaStreamCreateWithFlags(a)", e); }
    }
    {
        OnDevice on(b);
        cudaError_t e = cudaMalloc(&d_b, kProbeBytes);
        if (e != cudaSuccess) { return fail_cuda("cudaMalloc(dst)", e); }
        e = cudaStreamCreateWithFlags(&st_b, cudaStreamNonBlocking);
        if (e != cudaSuccess) { return fail_cuda("cudaStreamCreateWithFlags(b)", e); }
    }

    std::vector<uint32_t> h_src(kProbeWords);
    std::vector<uint32_t> h_chk(kProbeWords);
    const uint32_t pair_tag = (static_cast<uint32_t>(a & 0xff) << 8) | static_cast<uint32_t>(b & 0xff);

    // 1. DMA pull (b -> a) via cudaMemcpyPeerAsync.
    fill_probe_pattern(h_src, 0x11110001u ^ pair_tag);
    {
        OnDevice on(b);
        cudaError_t e = cudaMemcpyAsync(d_b, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_b);
        if (e == cudaSuccess) { e = cudaStreamSynchronize(st_b); }
        if (e != cudaSuccess) { return fail_cuda("H2D(peer)", e); }
    }
    {
        OnDevice on(a);
        cudaError_t e = cudaMemsetAsync(d_a, 0xCD, kProbeBytes, st_a);
        if (e == cudaSuccess) { e = cudaMemcpyPeerAsync(d_a, a, d_b, b, kProbeBytes, st_a); }
        if (e == cudaSuccess) { e = cudaMemcpyAsync(h_chk.data(), d_a, kProbeBytes, cudaMemcpyDeviceToHost, st_a); }
        if (e == cudaSuccess) { e = cudaStreamSynchronize(st_a); }
        if (e != cudaSuccess) { return fail_cuda("cudaMemcpyPeerAsync(pull)", e); }
    }
    {
        std::string reason;
        if (!check_probe_words(h_chk, h_src, 0u, "cudaMemcpyPeerAsync pull", reason)) { cleanup(); return reason; }
    }

    // 2. DMA push (a -> b) via cudaMemcpyPeerAsync.
    fill_probe_pattern(h_src, 0x22220002u ^ pair_tag);
    {
        OnDevice on(b);
        cudaError_t e = cudaMemsetAsync(d_b, 0xCD, kProbeBytes, st_b);
        if (e == cudaSuccess) { e = cudaStreamSynchronize(st_b); }
        if (e != cudaSuccess) { return fail_cuda("memset(b)", e); }
    }
    {
        OnDevice on(a);
        cudaError_t e = cudaMemcpyAsync(d_a, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_a);
        if (e == cudaSuccess) { e = cudaMemcpyPeerAsync(d_b, b, d_a, a, kProbeBytes, st_a); }
        if (e == cudaSuccess) { e = cudaStreamSynchronize(st_a); }
        if (e != cudaSuccess) { return fail_cuda("cudaMemcpyPeerAsync(push)", e); }
    }
    {
        OnDevice on(b);
        cudaError_t e = cudaMemcpyAsync(h_chk.data(), d_b, kProbeBytes, cudaMemcpyDeviceToHost, st_b);
        if (e == cudaSuccess) { e = cudaStreamSynchronize(st_b); }
        if (e != cudaSuccess) { return fail_cuda("D2H(push)", e); }
    }
    {
        std::string reason;
        if (!check_probe_words(h_chk, h_src, 0u, "cudaMemcpyPeerAsync push", reason)) { cleanup(); return reason; }
    }

    // 3 & 4. Direct UVA kernel peer read (MRd) and peer write (MWr).
    int uva_a = 0, uva_b = 0;
    const bool have_uva =
        cudaDeviceGetAttribute(&uva_a, cudaDevAttrUnifiedAddressing, a) == cudaSuccess &&
        cudaDeviceGetAttribute(&uva_b, cudaDevAttrUnifiedAddressing, b) == cudaSuccess &&
        uva_a != 0 && uva_b != 0;
    (void)cudaGetLastError();

    if (have_uva) {
        constexpr uint32_t kReadMask = 0x5A5A5A5Au;
        fill_probe_pattern(h_src, 0x33330003u ^ pair_tag);
        {
            OnDevice on(b);
            cudaError_t e = cudaMemcpyAsync(d_b, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_b);
            if (e == cudaSuccess) { e = cudaStreamSynchronize(st_b); }
            if (e != cudaSuccess) { return fail_cuda("H2D(uva_read)", e); }
        }
        {
            OnDevice on(a);
            cudaError_t e = cudaMemsetAsync(d_a, 0xCD, kProbeBytes, st_a);
            if (e == cudaSuccess) { e = launch_peer_uva_copy_xor(d_a, d_b, kProbeWords, kReadMask, st_a); }
            if (e == cudaSuccess) { e = cudaMemcpyAsync(h_chk.data(), d_a, kProbeBytes, cudaMemcpyDeviceToHost, st_a); }
            if (e == cudaSuccess) { e = cudaStreamSynchronize(st_a); }
            if (e != cudaSuccess) { return fail_cuda("kernel UVA peer read", e); }
        }
        {
            std::string reason;
            if (!check_probe_words(h_chk, h_src, kReadMask, "kernel UVA peer read", reason)) { cleanup(); return reason; }
        }

        constexpr uint32_t kWriteMask = 0xA5A5A5A5u;
        fill_probe_pattern(h_src, 0x44440004u ^ pair_tag);
        {
            OnDevice on(b);
            cudaError_t e = cudaMemsetAsync(d_b, 0xCD, kProbeBytes, st_b);
            if (e == cudaSuccess) { e = cudaStreamSynchronize(st_b); }
            if (e != cudaSuccess) { return fail_cuda("memset(uva_write)", e); }
        }
        {
            OnDevice on(a);
            cudaError_t e = cudaMemcpyAsync(d_a, h_src.data(), kProbeBytes, cudaMemcpyHostToDevice, st_a);
            if (e == cudaSuccess) { e = launch_peer_uva_copy_xor(d_b, d_a, kProbeWords, kWriteMask, st_a); }
            if (e == cudaSuccess) { e = cudaStreamSynchronize(st_a); }
            if (e != cudaSuccess) { return fail_cuda("kernel UVA peer write", e); }
        }
        {
            OnDevice on(b);
            cudaError_t e = cudaMemcpyAsync(h_chk.data(), d_b, kProbeBytes, cudaMemcpyDeviceToHost, st_b);
            if (e == cudaSuccess) { e = cudaStreamSynchronize(st_b); }
            if (e != cudaSuccess) { return fail_cuda("D2H(uva_write)", e); }
        }
        {
            std::string reason;
            if (!check_probe_words(h_chk, h_src, kWriteMask, "kernel UVA peer write", reason)) { cleanup(); return reason; }
        }
    }

    cleanup();
    return {};
}

void disable_pair_both_ways(int a, int b) {
    {
        OnDevice on(a);
        (void)cudaDeviceDisablePeerAccess(b);
        (void)cudaGetLastError();
    }
    {
        std::lock_guard<std::mutex> lk(g_p2p_mu);
        g_pair_state[{a, b}] = PeerLinkGuard::State::Corrupt;
    }
    int rev_can = 0;
    const bool rev_supported =
        cudaDeviceCanAccessPeer(&rev_can, b, a) == cudaSuccess && rev_can != 0;
    (void)cudaGetLastError();
    if (rev_supported) {
        OnDevice on(b);
        (void)cudaDeviceDisablePeerAccess(a);
        (void)cudaGetLastError();
    }
    std::lock_guard<std::mutex> lk(g_p2p_mu);
    g_pair_state[{b, a}] = rev_supported ? PeerLinkGuard::State::Corrupt
                                         : PeerLinkGuard::State::Unavailable;
}

bool PeerLinkGuard::allow(int from, int to, std::string& reason, bool* driver_can) {
    if (driver_can != nullptr) { *driver_can = false; }
    if (from < 0 || to < 0 || from == to) { return false; }
    // The single Volta gate, before any link is opened or probed (card_link.cpp:286-288).
    // On AC922 set NINFER_PEER_NO_P2P=0 to opt in; the 64 KiB probe still gates the pair.
    if (peer_p2p_disabled_by_policy(std::max(from, to) + 1)) {
        const char* why = nullptr;
        (void)peer_p2p_disabled_by_policy(std::max(from, to) + 1, &why);
        reason = std::string("direct P2P disabled by policy (") + (why ? why : "Volta") + ")";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_p2p_mu);
    const auto it = g_pair_state.find({from, to});
    if (it != g_pair_state.end()) {
        if (driver_can != nullptr) { *driver_can = it->second != State::Unavailable; }
        return it->second == State::Verified;
    }
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
        (void)cudaGetLastError();
        g_pair_state[{from, to}] = State::Unavailable;
        return false;
    }
    if (driver_can != nullptr) { *driver_can = true; }
    {
        OnDevice on(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            g_pair_state[{from, to}] = State::Unavailable;
            return false;
        }
        (void)cudaGetLastError();
    }
    const std::string failure = verify_peer_link(from, to);
    if (!failure.empty()) {
        // Lock is held; disable both directions without re-entering disable_pair_both_ways's lock.
        {
            OnDevice on(from);
            (void)cudaDeviceDisablePeerAccess(to);
            (void)cudaGetLastError();
        }
        g_pair_state[{from, to}] = State::Corrupt;
        int rev_can = 0;
        const bool rev_supported =
            cudaDeviceCanAccessPeer(&rev_can, to, from) == cudaSuccess && rev_can != 0;
        (void)cudaGetLastError();
        if (rev_supported) {
            OnDevice on(to);
            (void)cudaDeviceDisablePeerAccess(from);
            (void)cudaGetLastError();
        }
        g_pair_state[{to, from}] = rev_supported ? State::Corrupt : State::Unavailable;
        reason = "GPU " + std::to_string(from) + " <-> GPU " + std::to_string(to) +
                 " failed its direct-link data check (" + failure +
                 "); transfers stage through host memory (on Linux, iommu=pt can fix the link)";
        return false;
    }
    g_pair_state[{from, to}] = State::Verified;
    return true;
}

bool PeerLinkGuard::cached_state(int from, int to, State& state) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = state_.find({from, to});
    if (it == state_.end()) { return false; }
    state = it->second;
    return true;
}

void PeerLinkGuard::mark_corrupt(int a, int b) {
    std::lock_guard<std::mutex> lk(mu_);
    state_[{a, b}] = State::Corrupt;
    state_[{b, a}] = State::Corrupt;
}

} // namespace ninfer::basalt_port
