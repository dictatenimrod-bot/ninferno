# Cross toolchain for IBM Power System AC922 (POWER9, ppc64le Linux) + NVIDIA V100 (sm_70).
#
# Usage:
#   cmake -S . -B build-ac922 \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/ac922-power9-ppc64le.cmake \
#     -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
#     -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 ...
#
# Requirements on the build host:
#   * powerpc64le-linux-gnu-g++ / gcc (Debian/Ubuntu: g++-powerpc64le-linux-gnu)
#   * a CUDA toolkit whose host target is ppc64le (CUDA 12.4 era; verify availability,
#     current NVIDIA docs no longer list ppc64le). nvcc runs on the build host, but its
#     host compiler and runtime headers/libs must target ppc64le.
#   * CMake >= 3.20 and Ninja.
#
# The CPU path is scalar on purpose (POWER9 has VSX/AltiVec, not AVX); a VSX backend can be
# added later behind the same GgufCpuBackend interface. Pass -DNINFER_FORCE_SCALAR_CPU=ON
# to keep x86 SIMD units/flags out of the build even if the toolchain file is reused on x86.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR ppc64le)

set(CMAKE_C_COMPILER   powerpc64le-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER powerpc64le-linux-gnu-g++)
set(CMAKE_CUDA_HOST_COMPILER powerpc64le-linux-gnu-g++)

# Search only the target sysroot for libraries/headers; keep host tools (nvcc, ninja, python).
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# POWER9: VSX/AltiVec (128-bit SIMD), little-endian ABI. -mcpu=power9 pulls in -mvsx/-maltivec.
set(CMAKE_C_FLAGS_INIT   "-mcpu=power9 -mtune=power9")
set(CMAKE_CXX_FLAGS_INIT "-mcpu=power9 -mtune=power9")
set(CMAKE_CUDA_FLAGS_INIT "-Xcompiler=-mcpu=power9,-mtune=power9")

# V100 is CC 7.0; keep CUDA 12.4-era features only (no 120a/PDL/TMA paths).
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "V100 / sm_70" FORCE)
