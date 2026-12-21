#pragma once

// CUDA 12.8 added <cuda_fp4.h> (E2M1 storage types and conversions) for Blackwell FP4.
// Builds of the pre-Blackwell tiers still include it for the widening/encoding helpers, and
// the VOLTA/Pascal targets (e.g. V100/sm_70 on AC922) stay on the CUDA 12.x branch that
// CMakeLists.txt names. Provide the minimal E2M1 types and bit-identical saturating
// round-to-nearest-even conversions when the toolkit predates the header, so those builds do
// not require CUDA 12.8+.

#if defined(__has_include)
#    if __has_include(<cuda_fp4.h>)
#        define NINFER_HAVE_CUDA_FP4_HEADER 1
#    endif
#endif

#if defined(NINFER_HAVE_CUDA_FP4_HEADER)
#    include <cuda_fp4.h>
#else
#    include <cuda_bf16.h>
#    include <cuda_fp16.h>
#    include <cuda_fp8.h>

#    include <cstdint>
#    include <cstring>

#    if defined(__CUDACC__)
#        define NINFER_FP4_HD __host__ __device__
#    else
#        define NINFER_FP4_HD
#    endif

typedef unsigned char __nv_fp4_storage_t;
typedef unsigned char __nv_fp4x2_storage_t;
typedef unsigned short __nv_fp4x4_storage_t;

typedef enum __nv_fp4_interpretation_t {
    __NV_E2M1 = 0,
} __nv_fp4_interpretation_t;

namespace ninfer::fp4_compat {

// One saturating round-to-nearest-even float -> E2M1 conversion, matching the software
// fallback of CUDA 12.8's cuda_fp4.hpp (the path an sm_70 image takes there too).
NINFER_FP4_HD inline __nv_fp4_storage_t cvt_double_to_e2m1(double x,
                                                           enum cudaRoundMode rounding) {
    unsigned long long xbits;
#    if defined(__CUDA_ARCH__)
    xbits = __double_as_longlong(x);
#    else
    std::memcpy(&xbits, &x, sizeof(xbits));
#    endif

    constexpr unsigned char kMaxNorm              = 0x7U;
    constexpr unsigned char kMantissaMask         = 0x1U;
    constexpr unsigned short kExpBias             = 1U;
    constexpr unsigned long long kSignificandBits = 2ULL;
    constexpr unsigned long long kMinDenormO2     = 0x3FD0000000000000ULL; // 2^-2
    constexpr unsigned long long kOverflowThresh  = 0x4018000000000000ULL; // 6.0
    constexpr unsigned long long kMinNorm         = 0x3FF0000000000000ULL; // 2^0
    constexpr unsigned long long kInfBits         = 0x7FF0000000000000ULL;
    constexpr unsigned long long kHalfUlp = 1ULL << (53ULL - kSignificandBits - 1ULL);

    unsigned char sign = static_cast<unsigned char>((xbits >> 63ULL) << 3U);
    const unsigned char exp = static_cast<unsigned char>(
        (((static_cast<unsigned short int>(xbits >> 52ULL)) & 0x7FFU) - 1023U + kExpBias));
    unsigned char mantissa = static_cast<unsigned char>(xbits >> (53ULL - kSignificandBits)) &
                             kMantissaMask;
    const unsigned long long absx = xbits & 0x7FFFFFFFFFFFFFFFULL;

    unsigned char res;
    if (absx <= kMinDenormO2) {
        res = 0U;
    } else if (absx > kOverflowThresh) {
        if (absx > kInfBits) { sign = 0U; } // NaN converts to positive max
        res = kMaxNorm;
    } else if (absx >= kMinNorm) {
        res            = static_cast<unsigned char>((exp << (kSignificandBits - 1U)) | mantissa);
        const unsigned long long round = xbits & ((kHalfUlp << 1ULL) - 1ULL);
        if (rounding == cudaRoundNearest) {
            if ((round > kHalfUlp) || ((round == kHalfUlp) && (mantissa & 1U))) {
                res = static_cast<unsigned char>(res + 1U);
            }
        }
    } else { // Denormal range
        const unsigned char shift = static_cast<unsigned char>(1U - exp);
        mantissa |= static_cast<unsigned char>(1U << (kSignificandBits - 1U));
        res = static_cast<unsigned char>(mantissa >> shift);
        if (rounding == cudaRoundNearest) {
            const unsigned long long round =
                (xbits | (1ULL << (53ULL - 1ULL))) &
                ((kHalfUlp << (shift + 1ULL)) - 1ULL);
            if ((round > (kHalfUlp << shift)) || ((round == (kHalfUlp << shift)) && (res & 1U))) {
                res = static_cast<unsigned char>(res + 1U);
            }
        }
    }
    return static_cast<__nv_fp4_storage_t>(res | sign);
}

NINFER_FP4_HD inline float e2m1_to_float(unsigned code) {
    const unsigned mag = code & 0x7U;
    const float value  = mag == 0U ? 0.0F
                         : mag == 1U ? 0.5F
                         : mag == 2U ? 1.0F
                         : mag == 3U ? 1.5F
                         : mag == 4U ? 2.0F
                         : mag == 5U ? 3.0F
                         : mag == 6U ? 4.0F
                                     : 6.0F;
    return (code & 0x8U) != 0U ? -value : value;
}

} // namespace ninfer::fp4_compat

NINFER_FP4_HD inline __nv_fp4_storage_t
__nv_cvt_float_to_fp4(const float x, const __nv_fp4_interpretation_t, const enum cudaRoundMode rounding) {
    return ninfer::fp4_compat::cvt_double_to_e2m1(static_cast<double>(x), rounding);
}

NINFER_FP4_HD inline __nv_fp4x2_storage_t
__nv_cvt_float2_to_fp4x2(const float2 x, const __nv_fp4_interpretation_t,
                         const enum cudaRoundMode rounding) {
    const __nv_fp4_storage_t hi = ninfer::fp4_compat::cvt_double_to_e2m1(
        static_cast<double>(x.y), rounding);
    const __nv_fp4_storage_t lo = ninfer::fp4_compat::cvt_double_to_e2m1(
        static_cast<double>(x.x), rounding);
    return static_cast<__nv_fp4x2_storage_t>((static_cast<unsigned>(hi) << 4U) | lo);
}

struct alignas(1) __nv_fp4x2_e2m1 {
    __nv_fp4x2_storage_t __x = 0;

    __nv_fp4x2_e2m1() = default;

    explicit NINFER_FP4_HD __nv_fp4x2_e2m1(const float2 f) {
        __x = __nv_cvt_float2_to_fp4x2(f, __NV_E2M1, cudaRoundNearest);
    }

    explicit NINFER_FP4_HD operator float2() const {
        const unsigned lo = __x & 0xFU;
        const unsigned hi = (__x >> 4U) & 0xFU;
        return make_float2(ninfer::fp4_compat::e2m1_to_float(lo),
                           ninfer::fp4_compat::e2m1_to_float(hi));
    }
};

#    undef NINFER_FP4_HD
#endif
