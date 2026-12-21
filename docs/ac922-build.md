# AC922 raw build — starting point (POWER9 ppc64le + V100)

Status: scaffolding only. No AC922 hardware/OS yet; this document is the place to start when the
machine appears. The target is a preliminary raw build that can then be debugged on real metal.

## What is already in the tree

- `cmake/toolchains/ac922-power9-ppc64le.cmake` — cross toolchain: `powerpc64le-linux-gnu-g++`,
  `-mcpu=power9 -mvsx`, CUDA host compiler, `sm_70`.
- `scripts/build-ac922.sh` — prerequisite checks + configure + build of `ninfer`/`ninfer-serve`.
- `src/ops/common/cuda_fp4_compat.cuh` — when the toolkit predates CUDA 12.8 (which added
  `<cuda_fp4.h>`), supplies the E2M1 types and saturating round-to-nearest-even conversions the
  NVFP4 codecs use, so `sm_70` still builds on CUDA 12.4; CUDA 12.8+ uses the vendor header.
  CMakeLists accepts CUDA 12.4+ for non-Blackwell tiers (120a still needs CUDA 13.1+).
- `NINFER_FORCE_SCALAR_CPU=ON` (CMake option, default OFF) — skips all x86 AVX/SSE units and
  flags; every CPU-expert dispatch falls back to the scalar backend (the path AC922 uses until a
  VSX backend exists). Validated on V100: `build-sm70-scalar` passes the CPU/MoE test set.
- x86-only code is already guarded by `CMAKE_SYSTEM_PROCESSOR`/`NINFER_CPU_EXPERT_X86` in
  `src/ops/basic_sources.cmake`, `src/ops/sparse_moe/sources.cmake`,
  `src/models/mistral5/sources.cmake`, `src/models/gemma4/sources.cmake`; runtime dispatch in
  `src/ops/moe_experts/{moe_expert_cpu,gguf_expert_cpu}.cpp` compiles scalar without those macros.
  `src/core/stream_copy.h` and `cpu_spin_pool.cpp` have generic non-x86 fallbacks.

## Prerequisites on the build host

1. Cross compiler: `g++-powerpc64le-linux-gnu` / `gcc-powerpc64le-linux-gnu`
   (Debian/Ubuntu package names). Verify: `powerpc64le-linux-gnu-g++ --version`.
2. CUDA 12.4 toolkit **with ppc64le target libs** (`$CUDA_HOME/targets/ppc64le-linux/...`).
   Current NVIDIA docs no longer list ppc64le — check the CUDA 12.4 archive/driver support before
   downloading. The tree accepts CUDA 12.4+ (`cuda_fp4_compat.cuh` covers the missing FP4 header)
   while `sm_70` stays on the 12.x branch; CUDA 12.8+ is the primary tested toolchain.
   `nvcc` runs on the build host; its host compiler must be the cross g++.
3. CMake ≥ 3.20, Ninja, `meson` (dav1d media dep is cross-built through meson on any arch;
   `nasm` is x86-only and not required here), `pkg-config`, zlib dev headers for the target.
4. Optional for smoke runs without hardware: `qemu-ppc64le` (user-mode) — CPU-only paths only,
   no CUDA.

## Build

```bash
CUDA_HOME=/path/to/cuda-12.4 ./scripts/build-ac922.sh
# result: build-ac922/apps/ninfer and build-ac922/apps/ninfer-serve
```

The script fails early with a specific message if the cross compiler, CUDA 12.4 version, ppc64le
CUDA target libs, or meson are missing.

## First-debug checklist (error → where to look)

| Symptom | Likely cause | Where/fix |
|---|---|---|
| `powerpc64le-linux-gnu-g++ not found` | cross toolchain missing | install `g++-powerpc64le-linux-gnu`; check `CMAKE_CXX_COMPILER` in toolchain file |
| `CUDA ... has no targets/ppc64le-linux` | toolkit is x86/arm-only | need a ppc64le build of CUDA 12.4 (archive/driver); do not expect current docs to list it |
| `nvcc ... unsupported GNU version` / host compiler errors | wrong host compiler for cross nvcc | toolchain sets `CMAKE_CUDA_HOST_COMPILER`; ensure it is the cross g++ |
| `Could not find NINFER_MESON` / dav1d configure fails | meson missing or no cross file | install meson; if meson refuses cross compile, prebuild media libs and pass `-DNINFER_CI_MEDIA=<prefix>` with `third_party/media/install` + `tls.cmake` (see `/tmp/opencode/ci-media` pattern) |
| `nasm` required | x86 branch taken | `CMAKE_SYSTEM_PROCESSOR` must be `ppc64le`; do not force x86 toolchain file |
| x86 intrinsics / `-mavx*` errors | x86 SIMD units got enabled | configure with `-DNINFER_FORCE_SCALAR_CPU=ON`; verify `NINFER_CPU_EXPERT_X86` is absent from `compile_commands.json` |
| link error `libcudart.so` missing | CUDA target libs layout differs | check `$CUDA_HOME/targets/ppc64le-linux/lib*`; adjust `CMAKE_LIBRARY_PATH`/sysroot |
| media/mbedtls cross-build fails late | ExternalProject needs target-aware flags | prefer `NINFER_CI_MEDIA` with prebuilt ppc64le media+tiny `tls.cmake`, or provide a meson cross file |

## After the first successful build (on the target)

1. `build-ac922/apps/ninfer --version`, `ninfer-serve --version`.
2. CPU-only smoke under `qemu-ppc64le` (no CUDA): tokenizer/prompt paths if applicable.
3. On real GPU: run the scalar CPU-expert tests (`ninfer_stream_cpu_test`,
   `ninfer_moe_expert_cpu_test`, `ninfer_gguf_expert_cpu_test`) and one host/disk expert load
   (`--expert-residency host --expert-cache-mib ...`) with the Artemis 5-record dataset.
4. Record: `lscpu`, `numactl -H`, `nvidia-smi topo -m`, `nvidia-smi nvlink -s` — needed to place
   NUMA-local pinned arenas (next optimization stage).

## Known gaps

- No VSX/AltiVec CPU-expert backend yet (scalar only).
- Media deps (ffmpeg/dav1d) cross-build is the most likely first failure; `NINFER_CI_MEDIA` is the
  documented escape hatch.
- CUDA 12.4 ppc64le toolkit/driver availability is unverified — this is the biggest external blocker.
  The source side builds an `sm_70` image with CUDA 12.4.131 on the x86 host (`ninfer`/`ninfer-serve`);
  the compat header's E2M1 encode/decode is bit-identical to CUDA 12.8's native header (216-value
  host comparison), but a real ppc64le cross-build still has to be done on the target.
