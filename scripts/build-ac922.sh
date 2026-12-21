#!/usr/bin/env bash
# Preliminary raw build for IBM Power System AC922 (POWER9 ppc64le + V100/sm_70).
#
# This is scaffolding for a machine that is not available yet: it configures a cross build
# with the scalar CPU path (no AVX; POWER9 VSX backend can come later) and CUDA 12.4-era
# features only. The resulting build-ac922 tree is meant to be debugged on the target.
# Missing <cuda_fp4.h> (CUDA <12.8) is covered by src/ops/common/cuda_fp4_compat.cuh.
#
# Usage:
#   CUDA_HOME=/path/to/cuda-12.4 scripts/build-ac922.sh [extra cmake args...]
#
# Requirements checked below:
#   * powerpc64le-linux-gnu-g++ (Debian/Ubuntu: g++-powerpc64le-linux-gnu)
#   * nvcc from CUDA 12.4 with ppc64le host support (verify on the target/archive)
#   * CMake >= 3.20, Ninja
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${NINFER_AC922_BUILD:-$repo/build-ac922}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v cmake >/dev/null || die "cmake not found"
command -v ninja >/dev/null || die "ninja not found"
command -v powerpc64le-linux-gnu-g++ >/dev/null ||
  die "powerpc64le-linux-gnu-g++ not found (install g++-powerpc64le-linux-gnu)"
[ -x "$CUDA_HOME/bin/nvcc" ] || die "nvcc not found at $CUDA_HOME/bin/nvcc (set CUDA_HOME)"

nvcc_version="$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
case "$nvcc_version" in
  12.4*) ;;
  *) printf 'WARNING: CUDA %s is not 12.4; the target stack is CUDA 12.4 (set ALLOW_CUDA_MISMATCH=1 to continue)\n' "$nvcc_version" >&2
     [ "${ALLOW_CUDA_MISMATCH:-0}" = 1 ] || exit 1 ;;
esac

# The CUDA toolkit must ship ppc64le host target libs; nvcc alone is not enough to link.
cuda_ppc_dir="$CUDA_HOME/targets/ppc64le-linux"
if [ ! -d "$cuda_ppc_dir" ]; then
  die "CUDA toolkit at $CUDA_HOME has no targets/ppc64le-linux (need a ppc64le/POWER build of CUDA 12.4)"
fi
if ! ls "$cuda_ppc_dir"/lib*/libcudart.so* >/dev/null 2>&1 &&
   ! ls "$cuda_ppc_dir"/lib*/stubs/libcudart.so* >/dev/null 2>&1; then
  printf 'WARNING: no libcudart under %s/lib*; linking may fail — check the toolkit layout\n' "$cuda_ppc_dir" >&2
fi

# dav1d is cross-built through meson on any architecture (nasm is x86-only and not needed here).
command -v meson >/dev/null ||
  die "meson not found (required to build dav1d/ffmpeg media deps; apt/pip install meson)"

cmake -S "$repo" -B "$build_dir" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$repo/cmake/toolchains/ac922-power9-ppc64le.cmake" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DNINFER_BUILD_APPS=ON \
  -DNINFER_BUILD_TESTS=OFF \
  -DNINFER_FORCE_SCALAR_CPU=ON \
  "$@"

cmake --build "$build_dir" --target ninfer ninfer-serve -j"$(nproc)"

printf '\nRaw AC922 build ready: %s\n' "$build_dir"
printf 'Next on the target:\n'
printf '  %s/apps/ninfer --version\n' "$build_dir"
printf '  %s/apps/ninfer-serve --version\n' "$build_dir"
printf 'Known gap to debug on target: cross-building media deps (ffmpeg/dav1d need a meson cross file)\n'
