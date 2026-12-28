// The Volta (sm_70) fused kernels ported from the vr-dense reference, against host oracles at the
// shapes the prefill path uses:
//  - nvfp4 prepack + prefill GEMM: a native BlockScaleK16M128x4 NVFP4 matrix [N, K] (E2M1 codes,
//    E4M3FN scales, random bytes) packed to the QPN-K64 layout and multiplied against FP16
//    activations, versus the native codes and scales decoded on the CPU and the product summed
//    in FP32 (the kernel's FP16 decode chain is exact at the test's divisor and scale range, so
//    only the final FP16 store and the FP32 accumulation order move).
//  - nvfp4 prefill SwiGLU: the same GEMM over a stacked [gate | up] matrix with the fused
//    silu(gate) * up epilogue, versus silu of two CPU dot products; inv_sh comes back all ones.
//  - plain GEMM + SwiGLU epilogue (the NINFER_MUSE_VOLTA_PLAIN_MLP route): the stacked GEMM's
//    FP16 [gate; up] product through prefill_glue.h's element-wise epilogue into BF16, versus
//    the fused kernel's own FP16 output at the same shape.
//  - prepack roundtrip: the QPN-K64 planes dequantized back to FP16 weights, versus the direct
//    CPU decode of the native codes and scales -- exact at the test's shapes.
//  - fused LM head softcap: the QPN-K64 head's small-T route (T = 1, 4, 16; multipliers 1.0 and
//    0.7, softcap 30, valid_vocab = n, inv_sx all ones as the executor's head_logits stages),
//    versus the native codes and scales decoded on the CPU, dotted with x and capped on the
//    host; the T > 1 route stages its raw logits in FP16 before the cap, the T = 1 route
//    keeps everything in FP32.
//  - fused QK-norm + NeoX RoPE + FP16 KV append at the model's real head shape (32 query heads
//    over 2 KV heads of width 128, stride 8704 -- the kernel's fixed layout), versus a weightless
//    RMSNorm + NeoX rotation on the CPU, with and without the rotation; the V rows copied
//    bit-exactly and every other cache slot left untouched.
//
// The CPU decoders reproduce the kernels' own bit manipulation (decode_e2m1_quad_raw and
// decode_e4m3_shift_h in nvfp4_prefill.cu, identical to the vr-dense reference), and a sanity case
// checks they agree with the textbook E2M1 / E4M3FN values for every code byte.

#include "core/device_buffer.h"
#include "models/muse_glimmer/volta/norms_rope.h"
#include "models/muse_glimmer/volta/nvfp4_lm_head.h"
#include "models/muse_glimmer/volta/nvfp4_prefill.h"
#include "models/muse_glimmer/volta/prefill_glue.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace vt = ninfer::models::muse_glimmer::volta;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

int failures = 0;

void report(bool ok, const std::string& what) {
    std::cout << (ok ? "OK   " : "FAIL ") << what << '\n';
    failures += ok ? 0 : 1;
}

std::string num(double x) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g", x);
    return text;
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& values) {
    DeviceBuffer buffer(std::max<std::size_t>(values.size() * sizeof(T), 16));
    if (!values.empty()) { buffer.copy_from_host(values.data(), values.size() * sizeof(T)); }
    return buffer;
}

template <typename T>
std::vector<T> download(const DeviceBuffer& buffer, std::size_t count) {
    std::vector<T> values(count);
    buffer.copy_to_host(values.data(), count * sizeof(T));
    return values;
}

template <typename T>
T* ptr(DeviceBuffer& b) {
    return static_cast<T*>(b.p);
}

// ---- the reference's decoders, reproduced on the CPU ------------------------------------------------

// E2M1: sign, two exponent bits, one mantissa bit; the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
double e2m1_value(unsigned nibble) {
    const unsigned e = (nibble >> 1) & 3u, m = nibble & 1u;
    const double v   = e == 0 ? 0.5 * m : std::ldexp(1.0 + 0.5 * m, int(e) - 1);
    return (nibble & 8u) != 0 ? -v : v;
}

// E4M3 (fn): bias 7, subnormals m / 8 * 2^-6. The test never generates the 0x7F / 0xFF NaN
// encodings, where the kernel's bit shift would instead yield 1.875.
double e4m3_value(unsigned byte) {
    const unsigned e = (byte >> 3) & 15u, m = byte & 7u;
    const double v   = e == 0 ? std::ldexp(double(m) / 8.0, -6) : std::ldexp(1.0 + m / 8.0, int(e) - 7);
    return (byte & 0x80u) != 0 ? -v : v;
}

// decode_e2m1_quad_raw's bit pattern, one nibble at a time: the sign lands on the half's sign
// bit, the three payload bits on bits 11..9 -- exactly true_value * 2^-14 for all 16 nibbles
// (the e == 0 ones come out as half subnormals, which is where the 0.5 lives).
double e2m1_raw_value(unsigned nibble) {
    const std::uint16_t bits = std::uint16_t(((nibble & 8u) << 12) | ((nibble & 7u) << 9));
    return __half2float(__ushort_as_half(bits));
}

// decode_e4m3_shift_h: the payload byte shifted seven places into a half -- the sign on bit 15,
// the four exponent bits on bits 13..10 and the mantissa on bits 9..7: exactly true_value * 2^-8.
double e4m3_shift_value(std::uint8_t byte) {
    const std::uint16_t bits =
        std::uint16_t((byte & 0x80u) << 8) | std::uint16_t((byte & 0x7fu) << 7);
    return __half2float(__ushort_as_half(bits));
}

void decoder_sanity_case() {
    bool ok = true;
    for (unsigned n = 0; n < 16; ++n) { ok &= e2m1_raw_value(n) == e2m1_value(n) / 16384.0; }
    for (unsigned b = 0; b < 256; ++b) {
        if ((b & 0x7f) == 0x7f) { continue; } // the NaN encodings the reference never stores
        ok &= e4m3_shift_value(std::uint8_t(b)) * 256.0 == e4m3_value(b);
    }
    report(ok, "CPU decoders match the kernels' bit manipulation (E2M1 x16, E4M3FN x254)");
}

// The K16M128x4 scale layout: 512-byte tiles of 128 rows by four 16-value groups, in row tiles of
// k / 64 such tiles; within a tile, the four rows 32 apart share one 16-byte line, group g & 3
// its byte (models/muse_glimmer/kernels.h TokenRows).
std::size_t scale_at(int row, int group, int k) {
    const std::size_t tile = std::size_t(row / 128) * std::size_t(k / 64) + std::size_t(group / 4);
    const int r            = row % 128;
    return tile * 512 + std::size_t(r % 32) * 16 + std::size_t(r / 32) * 4 + std::size_t(group % 4);
}

// A random native NVFP4 matrix: [N, K/2] code bytes (even k in the low nibble), scales random
// E4M3FN bytes with exponents in [4, 11] and random signs.
void fill_native_nvfp4(std::mt19937& rng, int n, int k, std::vector<std::uint8_t>& codes,
                       std::vector<std::uint8_t>& scales) {
    codes.assign(std::size_t(n) * (k / 2), 0);
    scales.assign(std::size_t((n + 127) / 128) * 128 * (k / 16), 0);
    for (auto& c : codes) { c = std::uint8_t(rng()); }
    for (int r = 0; r < n; ++r) {
        for (int g = 0; g < k / 16; ++g) {
            const unsigned e = 4u + unsigned(rng() % 8u);
            scales[scale_at(r, g, k)] =
                std::uint8_t((e << 3) | (rng() & 7u) | ((rng() & 1u) << 7));
        }
    }
}

// The weights the native codes and scales represent, after the divisor: what every kernel's
// decode chain has to add up to.
std::vector<double> native_weights(const std::vector<std::uint8_t>& codes,
                                   const std::vector<std::uint8_t>& scales, int n, int k,
                                   float inv_div) {
    std::vector<double> w(std::size_t(n) * k);
    for (int r = 0; r < n; ++r) {
        for (int j = 0; j < k; ++j) {
            const std::uint8_t byte   = codes[std::size_t(r) * (k / 2) + j / 2];
            const unsigned nibble     = (j & 1) == 0 ? (byte & 0xfu) : (byte >> 4);
            w[std::size_t(r) * k + j] =
                e2m1_value(nibble) * e4m3_value(scales[scale_at(r, j / 16, k)]) * double(inv_div);
        }
    }
    return w;
}

// 2^-7 keeps every intermediate of the kernels' FP16 decode chain exact: the folded divisor
// inv_weight_divisor * 2^22 is half(2^15) (the reference's folding overflows FP16 at divisors
// above ~0.0156, which the real model's divisors are far below), the scaled E4M3 group scales
// and the decoded E2M1 * scale products stay within the half's exact-representable range at
// the test's code and scale distributions.
constexpr float kInvDiv = 0.0078125f;

// ---- prepack + prefill GEMM -------------------------------------------------------------------------------

void prepack_gemm_case(std::mt19937& rng) {
    constexpr int n = 256, k = 512;
    std::vector<std::uint8_t> codes, scales;
    fill_native_nvfp4(rng, n, k, codes, scales);
    const auto w = native_weights(codes, scales, n, k, kInvDiv);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto d_codes = upload(codes), d_scales = upload(scales);
    DeviceBuffer d_pack(std::size_t(n) * k / 2), d_pack_s(std::size_t(n) * k / 16);
    vt::volta_nvfp4_prepack(d_codes.p, d_scales.p, d_pack.p, d_pack_s.p, n, k, nullptr);
    const vt::VoltaNvfp4Matrix weight{.codes = static_cast<const std::uint8_t*>(d_pack.p),
                                      .scales = static_cast<const std::uint8_t*>(d_pack_s.p),
                                      .inv_weight_divisor = kInvDiv,
                                      .n                  = n,
                                      .k                  = k,
                                      .prepacked          = true};
    for (const int m : {64, 13}) {
        std::vector<half> x(std::size_t(m) * k);
        for (auto& v : x) { v = __float2half(normal(rng)); }
        auto d_x = upload(x);
        DeviceBuffer d_out(std::size_t(m) * n * 2);
        vt::volta_nvfp4_prefill_gemm(ptr<half>(d_x), weight, ptr<half>(d_out), m, nullptr);
        check(cudaDeviceSynchronize(), "nvfp4 prefill gemm");
        const auto got = download<half>(d_out, std::size_t(m) * n);
        bool        ok = true;
        double      worst_rel = 0, worst_abs = 0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double want = 0;
                for (int kk = 0; kk < k; ++kk) {
                    want += double(__half2float(x[std::size_t(i) * k + kk])) *
                            w[std::size_t(j) * k + kk];
                }
                const double e = std::fabs(double(__half2float(got[std::size_t(i) * n + j])) - want);
                ok &= e <= 2e-2 * (std::fabs(want) + 1e-3);
                worst_abs = std::max(worst_abs, e);
                worst_rel = std::max(worst_rel, e / (std::fabs(want) + 1e-3));
            }
        }
        report(ok, "nvfp4 prepack + prefill gemm M=" + std::to_string(m) + " N=" +
                       std::to_string(n) + " K=" + std::to_string(k) + ": max rel " +
                       num(worst_rel) + ", max abs " + num(worst_abs));
    }
}

// ---- prepack + fused SwiGLU ---------------------------------------------------------------------------------

void prepack_swiglu_case(std::mt19937& rng) {
    constexpr int inter = 128, k = 512, n = 2 * inter;
    std::vector<std::uint8_t> codes, scales;
    fill_native_nvfp4(rng, n, k, codes, scales);
    const auto w = native_weights(codes, scales, n, k, kInvDiv);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto d_codes = upload(codes), d_scales = upload(scales);
    DeviceBuffer d_pack(std::size_t(n) * k / 2), d_pack_s(std::size_t(n) * k / 16);
    vt::volta_nvfp4_prepack(d_codes.p, d_scales.p, d_pack.p, d_pack_s.p, n, k, nullptr);
    const vt::VoltaNvfp4Matrix gate_up{.codes = static_cast<const std::uint8_t*>(d_pack.p),
                                       .scales = static_cast<const std::uint8_t*>(d_pack_s.p),
                                       .inv_weight_divisor = kInvDiv,
                                       .n                  = n,
                                       .k                  = k,
                                       .prepacked          = true};
    for (const int m : {64, 17}) {
        std::vector<half> x(std::size_t(m) * k);
        for (auto& v : x) { v = __float2half(normal(rng)); }
        auto d_x = upload(x);
        DeviceBuffer d_h(std::size_t(m) * inter * 2), d_inv_sh(std::size_t(m) * 4);
        vt::volta_nvfp4_prefill_swiglu(ptr<half>(d_x), gate_up, ptr<half>(d_h),
                                       ptr<float>(d_inv_sh), m, nullptr);
        check(cudaDeviceSynchronize(), "nvfp4 prefill swiglu");
        const auto got = download<half>(d_h, std::size_t(m) * inter);
        const auto inv = download<float>(d_inv_sh, std::size_t(m));
        bool ones = true;
        for (const float v : inv) { ones &= v == 1.0f; }
        bool        ok = ones;
        double      worst_rel = 0, worst_abs = 0;
        for (int i = 0; i < m; ++i) {
            for (int c = 0; c < inter; ++c) {
                double g = 0, u = 0;
                for (int kk = 0; kk < k; ++kk) {
                    const double xv = double(__half2float(x[std::size_t(i) * k + kk]));
                    g += xv * w[std::size_t(c) * k + kk];
                    u += xv * w[std::size_t(inter + c) * k + kk];
                }
                const double want = g / (1.0 + std::exp(-g)) * u;
                const double e =
                    std::fabs(double(__half2float(got[std::size_t(i) * inter + c])) - want);
                ok &= e <= 2e-2 * (std::fabs(want) + 1e-3);
                worst_abs = std::max(worst_abs, e);
                worst_rel = std::max(worst_rel, e / (std::fabs(want) + 1e-3));
            }
        }
        report(ok, "nvfp4 prepack + fused swiglu M=" + std::to_string(m) + " inter=" +
                       std::to_string(inter) + " K=" + std::to_string(k) + ": max rel " +
                       num(worst_rel) + ", max abs " + num(worst_abs) +
                       (ones ? "" : ", inv_sh not all ones"));
    }
}

// ---- plain GEMM + element-wise SwiGLU epilogue versus the fused kernel ----------------------------------------

// The NINFER_MUSE_VOLTA_PLAIN_MLP route: the stacked GEMM writes its FP16 [gate; up] product,
// prefill_glue.h's epilogue runs the SwiGLU in FP32 over those FP16 rows and stores BF16. The
// fused kernel instead applies the epilogue to the GEMM's FP32 accumulators, so the two agree
// only up to the plain route's FP16 rounding of gate and up. That rounding is amplified by the
// SwiGLU derivative (up to ~1.5x|up| on the gate term), so the absolute error grows with the
// output magnitude while the relative error stays at FP16 level (~6e-3 measured): the bound is
// relative only, and a layout or arithmetic mistake (rel ~1) still fails it by two orders.
void plain_gemm_swiglu_case(std::mt19937& rng) {
    constexpr int inter = 128, k = 512, n = 2 * inter;
    std::vector<std::uint8_t> codes, scales;
    fill_native_nvfp4(rng, n, k, codes, scales);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto d_codes = upload(codes), d_scales = upload(scales);
    DeviceBuffer d_pack(std::size_t(n) * k / 2), d_pack_s(std::size_t(n) * k / 16);
    vt::volta_nvfp4_prepack(d_codes.p, d_scales.p, d_pack.p, d_pack_s.p, n, k, nullptr);
    const vt::VoltaNvfp4Matrix gate_up{.codes = static_cast<const std::uint8_t*>(d_pack.p),
                                       .scales = static_cast<const std::uint8_t*>(d_pack_s.p),
                                       .inv_weight_divisor = kInvDiv,
                                       .n                  = n,
                                       .k                  = k,
                                       .prepacked          = true};
    for (const int m : {64, 17}) {
        std::vector<half> x(std::size_t(m) * k);
        for (auto& v : x) { v = __float2half(normal(rng)); }
        auto d_x = upload(x);
        DeviceBuffer d_fused(std::size_t(m) * inter * 2), d_inv_sh(std::size_t(m) * 4);
        vt::volta_nvfp4_prefill_swiglu(ptr<half>(d_x), gate_up, ptr<half>(d_fused),
                                       ptr<float>(d_inv_sh), m, nullptr);
        DeviceBuffer d_gu(std::size_t(m) * n * 2), d_mid(std::size_t(m) * inter * 2);
        vt::volta_nvfp4_prefill_gemm(ptr<half>(d_x), gate_up, ptr<half>(d_gu), m, nullptr);
        vt::volta_prefill_swiglu_f16(ptr<half>(d_gu), ptr<__nv_bfloat16>(d_mid), std::int64_t(m),
                                     inter, nullptr);
        check(cudaDeviceSynchronize(), "plain gemm + swiglu epilogue");
        const auto fused = download<half>(d_fused, std::size_t(m) * inter);
        const auto plain = download<__nv_bfloat16>(d_mid, std::size_t(m) * inter);
        bool        ok = true;
        double      worst_rel = 0, worst_abs = 0;
        for (int i = 0; i < m; ++i) {
            for (int c = 0; c < inter; ++c) {
                const double f = double(__half2float(fused[std::size_t(i) * inter + c]));
                const double p = double(__bfloat162float(plain[std::size_t(i) * inter + c]));
                const double e = std::fabs(p - f);
                ok &= e <= 2e-2 * (std::fabs(f) + 1e-3);
                worst_abs = std::max(worst_abs, e);
                worst_rel = std::max(worst_rel, e / (std::fabs(f) + 1e-3));
            }
        }
        report(ok, "plain gemm + swiglu epilogue vs fused swiglu M=" + std::to_string(m) +
                       " inter=" + std::to_string(inter) + " K=" + std::to_string(k) +
                       ": max rel " + num(worst_rel) + ", max abs " + num(worst_abs));
    }
}

// ---- prepack roundtrip -------------------------------------------------------------------------------------

void prepack_roundtrip_case(std::mt19937& rng) {
    constexpr int n = 256, k = 512;
    std::vector<std::uint8_t> codes, scales;
    fill_native_nvfp4(rng, n, k, codes, scales);
    const auto w = native_weights(codes, scales, n, k, kInvDiv);
    auto d_codes = upload(codes), d_scales = upload(scales);
    DeviceBuffer d_pack(std::size_t(n) * k / 2), d_pack_s(std::size_t(n) * k / 16);
    vt::volta_nvfp4_prepack(d_codes.p, d_scales.p, d_pack.p, d_pack_s.p, n, k, nullptr);
    const vt::VoltaNvfp4Matrix weight{.codes = static_cast<const std::uint8_t*>(d_pack.p),
                                      .scales = static_cast<const std::uint8_t*>(d_pack_s.p),
                                      .inv_weight_divisor = kInvDiv,
                                      .n                  = n,
                                      .k                  = k,
                                      .prepacked          = true};
    DeviceBuffer d_f16(std::size_t(n) * k * 2);
    vt::nvfp4_dequant_qpn64_to_fp16(weight, ptr<half>(d_f16), 1, 0, n, nullptr);
    check(cudaDeviceSynchronize(), "nvfp4 dequant qpn64");
    const auto got = download<half>(d_f16, std::size_t(n) * k);
    // The kernel's decode chain (E2M1 * 2^-14 times the E4M3 group scale times the folded
    // divisor) is exact at this divisor and scale range, so the roundtrip has to be bit-equal
    // to the direct decode, up to the signed zero the codes can carry.
    std::size_t wrong = 0;
    double      worst = 0;
    for (int r = 0; r < n; ++r) {
        for (int j = 0; j < k; ++j) {
            const std::size_t at = std::size_t(r) * k + j;
            const double want    = w[at];
            const double e =
                std::fabs(double(__half2float(got[at])) - want); // -0.0 == 0.0 here
            worst = std::max(worst, e);
            wrong += e == 0.0 ? 0 : 1;
        }
    }
    report(wrong == 0, "nvfp4 prepack roundtrip through QPN-K64 dequant N=" + std::to_string(n) +
                           " K=" + std::to_string(k) + ": wrong " + std::to_string(wrong) +
                           ", max err " + num(worst));
}

// ---- fused LM head: QPN-K64 softcap logits versus the CPU decode ------------------------------------------------

// The Volta LM head's small-T route, at the shapes the prefill decoder calls it with per chunk:
// the QPN-K64 head's capped logits versus the native codes and scales decoded on the CPU,
// dotted with x and capped on the host. The T = 1 kernel folds the divisor, inv_sx, the output
// multiplier and the tanh softcap into one FP32 chain; T = 2..16 stages the raw logits in FP16
// (the divisor fold is exact at kInvDiv) and the epilogue applies the multiplier and cap to
// them. inv_sx is all ones and valid_vocab = n, exactly as the executor's head_logits builds
// them (the BF16->FP16 staging is exact, so the rows carry no prescale).
void lm_head_softcap_case(std::mt19937& rng) {
    constexpr int n = 256, k = 512;
    constexpr float softcap = 30.0f;
    std::vector<std::uint8_t> codes, scales;
    fill_native_nvfp4(rng, n, k, codes, scales);
    const auto w = native_weights(codes, scales, n, k, kInvDiv);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto d_codes = upload(codes), d_scales = upload(scales);
    DeviceBuffer d_pack(std::size_t(n) * k / 2), d_pack_s(std::size_t(n) * k / 16);
    vt::volta_nvfp4_prepack(d_codes.p, d_scales.p, d_pack.p, d_pack_s.p, n, k, nullptr);
    const vt::VoltaNvfp4Matrix head{.codes = static_cast<const std::uint8_t*>(d_pack.p),
                                    .scales = static_cast<const std::uint8_t*>(d_pack_s.p),
                                    .inv_weight_divisor = kInvDiv,
                                    .n                  = n,
                                    .k                  = k,
                                    .prepacked          = true};
    // The executor's sizing: 16 chunks' worth of raw FP16 logits (the T = 1 route ignores it).
    DeviceBuffer d_ws(std::size_t(16) * n * sizeof(half));
    for (const int m : {1, 4, 16}) {
        for (const float multiplier : {1.0f, 0.7f}) {
            std::vector<half> x(std::size_t(m) * k);
            for (auto& v : x) { v = __float2half(normal(rng)); }
            std::vector<float> ones(std::size_t(m), 1.0f);
            auto d_x      = upload(x);
            auto d_inv_sx = upload(ones);
            DeviceBuffer d_logits(std::size_t(m) * n * 4);
            vt::nvfp4_lm_head_softcap(ptr<half>(d_x), ptr<float>(d_inv_sx), head, n, multiplier,
                                      softcap, m, ptr<float>(d_logits), nullptr, d_ws.p,
                                      d_ws.bytes, nullptr);
            check(cudaDeviceSynchronize(), "nvfp4 lm head softcap");
            const auto got = download<float>(d_logits, std::size_t(m) * n);
            bool        ok = true;
            double      worst_rel = 0, worst_abs = 0;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    double dot = 0;
                    for (int kk = 0; kk < k; ++kk) {
                        dot += double(__half2float(x[std::size_t(i) * k + kk])) *
                               w[std::size_t(j) * k + kk];
                    }
                    // The T > 1 route rounds the raw logits through FP16 before the cap, the
                    // T = 1 route does not; the reference follows each route.
                    const double raw =
                        m == 1 ? dot : double(__half2float(__float2half(float(dot))));
                    const double want =
                        softcap * std::tanh(double(multiplier) * raw / double(softcap));
                    const double e = std::fabs(double(got[std::size_t(i) * n + j]) - want);
                    // The T = 1 kernel accumulates its K16 groups in half2 and the T > 1
                    // kernels stage the raw logits in FP16, so near-zero logits carry rounding
                    // noise of order 1e-2 that a relative bound alone would flake on: rel 2e-2
                    // for the bulk, abs 0.1 (~cap/300) for the rest. A layout or formula
                    // mistake would move logits by O(1) and fail both.
                    ok &= e <= 2e-2 * (std::fabs(want) + 1e-3) || e <= 0.1;
                    worst_abs = std::max(worst_abs, e);
                    worst_rel = std::max(worst_rel, e / (std::fabs(want) + 1e-3));
                }
            }
            report(ok, "nvfp4 lm head softcap M=" + std::to_string(m) + " N=" +
                           std::to_string(n) + " K=" + std::to_string(k) + " mult=" +
                           num(multiplier) + " cap=" + num(softcap) + ": max rel " +
                           num(worst_rel) + ", max abs " + num(worst_abs));
        }
    }
}

// ---- fused QK-norm + NeoX RoPE + KV append -------------------------------------------------------------------

void qknorm_rope_case(std::mt19937& rng) {
    constexpr int t = 8, stride = 8704, heads = 32, kv = 2, d = 128;
    constexpr float theta = 500000.0f, eps = 1e-5f;
    const std::vector<int> positions{0, 1, 2, 3, 64, 65, 66, 67};
    constexpr int f_max_ctx = 128;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<half> qkvg(std::size_t(t) * stride);
    for (auto& v : qkvg) { v = __float2half(normal(rng)); }
    auto d_qkvg = upload(qkvg), d_pos = upload(positions);
    DeviceBuffer d_qout(std::size_t(t) * heads * d * 2);
    DeviceBuffer d_k(std::size_t(f_max_ctx) * kv * d * 2), d_v(d_k.bytes);
    // The reference folds log(theta) / 128 into the argument the kernel receives.
    const float log_theta_over_128 = std::log(theta) / 128.0f;
    auto expect_head = [&](const half* src, int position, bool rope, std::vector<double>& n) {
        double sq = 0;
        for (int i = 0; i < d; ++i) {
            const double v = double(__half2float(src[i]));
            n[i]           = v;
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / d + eps);
        for (auto& v : n) { v *= inv; }
        if (rope) {
            for (int i = 0; i < d / 2; ++i) {
                const double ang = double(position) * std::exp(-2 * i * log_theta_over_128);
                const double c   = std::cos(ang), s = std::sin(ang);
                const double a   = n[i], b = n[i + d / 2];
                n[i]          = a * c - b * s;
                n[i + d / 2]  = b * c + a * s;
            }
        }
    };
    for (const bool rope : {true, false}) {
        d_k.fill(0);
        d_v.fill(0);
        vt::fused_qknorm_rope_kv_append(
            ptr<half>(d_qkvg), ptr<std::int32_t>(d_pos), rope, theta, eps, ptr<half>(d_qout), t,
            nullptr, nullptr, 0, 0, ptr<half>(d_k), ptr<half>(d_v), nullptr, nullptr, nullptr,
            nullptr, nullptr, 0, f_max_ctx, nullptr, nullptr, nullptr);
        check(cudaDeviceSynchronize(), "fused_qknorm_rope_kv_append");
        const auto q  = download<half>(d_qout, std::size_t(t) * heads * d);
        const auto kk = download<half>(d_k, std::size_t(f_max_ctx) * kv * d);
        const auto vv = download<half>(d_v, std::size_t(f_max_ctx) * kv * d);
        double      worst_q = 0, worst_k = 0;
        std::size_t wrong_v = 0, wrong_other = 0;
        bool        ok_q = true, ok_k = true;
        std::vector<double> n(d);
        for (int tk = 0; tk < t; ++tk) {
            const half* row = qkvg.data() + std::size_t(tk) * stride;
            for (int h = 0; h < heads; ++h) {
                expect_head(row + h * d, positions[tk], rope, n);
                for (int i = 0; i < d; ++i) {
                    const std::size_t at = (std::size_t(tk) * heads + h) * d + i;
                    const double e = std::fabs(double(__half2float(q[at])) - n[i]);
                    worst_q = std::max(worst_q, e);
                    ok_q &= e <= 2e-2 * (std::fabs(n[i]) + 1e-2);
                }
            }
            for (int h = 0; h < kv; ++h) {
                expect_head(row + 4096 + h * d, positions[tk], rope, n);
                for (int i = 0; i < d; ++i) {
                    const std::size_t at = (std::size_t(positions[tk]) * kv + h) * d + i;
                    const double e = std::fabs(double(__half2float(kk[at])) - n[i]);
                    worst_k = std::max(worst_k, e);
                    ok_k &= e <= 2e-2 * (std::fabs(n[i]) + 1e-2);
                }
                for (int i = 0; i < d; ++i) {
                    const std::size_t at = (std::size_t(positions[tk]) * kv + h) * d + i;
                    const double from   = double(__half2float(row[4352 + h * d + i]));
                    wrong_v += __half2float(vv[at]) == from ? 0 : 1;
                }
            }
        }
        // Every slot no position wrote to keeps its zeroes.
        for (int slot = 0; slot < f_max_ctx; ++slot) {
            bool written = false;
            for (const int p : positions) { written |= p == slot; }
            if (written) { continue; }
            for (int h = 0; h < kv; ++h) {
                for (int i = 0; i < d; ++i) {
                    const std::size_t at = (std::size_t(slot) * kv + h) * d + i;
                    wrong_other += __half2float(kk[at]) == 0.0f ? 0 : 1;
                    wrong_other += __half2float(vv[at]) == 0.0f ? 0 : 1;
                }
            }
        }
        report(ok_q && ok_k && wrong_v == 0 && wrong_other == 0,
               std::string("fused_qknorm_rope_kv_append ") +
                   (rope ? "rotated" : "unrotated") + " T=" + std::to_string(t) + ": q max " +
                   num(worst_q) + ", k max " + num(worst_k) + ", v wrong " +
                   std::to_string(wrong_v) + ", other slots wrong " +
                   std::to_string(wrong_other));
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::mt19937 rng(20261227);
        decoder_sanity_case();
        prepack_gemm_case(rng);
        prepack_swiglu_case(rng);
        plain_gemm_swiglu_case(rng);
        prepack_roundtrip_case(rng);
        lm_head_softcap_case(rng);
        qknorm_rope_case(rng);
    } catch (const std::exception& error) {
        std::cout << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "all passed" : std::to_string(failures) + " failed") << '\n';
    return failures == 0 ? 0 : 1;
}