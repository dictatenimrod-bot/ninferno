# ninferno

English | [Русский](README.ru.md)

**ninferno** is a V100/Volta-tuned fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all) (`dictatenimrod-bot/ninferno`). It keeps upstream NInfer-all features and APIs (OpenAI / Anthropic / llama.cpp-compatible serving) while carrying local patches for Tesla V100 (`sm_70`) and a few workflow features used in this fork.

Upstream project and documentation: [iamwavecut.github.io/ninfer-all/docs](https://iamwavecut.github.io/ninfer-all/docs/).

> This README describes the fork delta. For model support, general CLI/server options, and upstream behavior, use the upstream docs.

## What is different from ninfer-all

- **Upstream sync (kept).** Merged with upstream `origin/master` at commit `3fa9fc8e3` (2026-12-19), preserving upstream optimizations.
- **Local V100/Volta (`sm_70`) work.** Local branch carries Volta-focused fixes/paths (commits `e08bcce2a`, `a40faa7e7`), including a Volta `sm_70` dense FlashAttention prompt kernel (`volta_flash_prompt`), sparse-attention Volta paths, Gated DeltaNet/convolution/Volta-optimized wrappers, and FP8 attention fixes. This is a local tuning fork, not a vendor benchmark claim.
- **V100 flash-attention fix (commit `81ff3997e`).** `fix(ops): gate flash-attention LSE export so stream-k fixup metadata stays intact` — fixed ggml flash-attention LSE export overwriting stream-k fixup metadata on V100; this removed Muse long-prompt `Non-finite draft confidence` hang/error on V100 (LSE export itself is used by Gemma4 TP).
- **Opt-in experimental Strata env vars (off by default).**
  - `NINFER_STRATA_PREFETCH=1` — static next-layer expert prefetch (Strata lookahead) instead of learned wide successor. Off by default. A/B experiments on host/disk residency measured no gain on `qwen4`/`tiel`.
  - `NINFER_STRATA_FUSED_GEMM=1` — opt-in fused dequant + FP16 tensor-core SwiGLU prototype for dense `q4_g64` `gate_up` on `sm_70`. Off by default. Only fires on dense `q4_g64` MLP artifacts.
- **Muse Glimmer 1.5 30B TP2.** Added 2-GPU tensor parallelism for Muse Glimmer. Preset: [`configs/muse-glimmer-tp2.ini`](configs/muse-glimmer-tp2.ini) (`tensor-parallel = true`, `tensor-split = 0.5,0.5`, DFlash2 drafter, vision enabled). DFlash2 drafter and vision tower work under TP2.
- **Gemma 4 dense TP fixes.** Fixed Gemma 4 dense tensor-parallel executor initialization for `verify_drafts` and `image_floors`; Artemis 31B/12B dense TP reaches ready and answers requests.
- **Sidecar component overlays (no base artifact rebuild).** `--component-overlay PATH` (repeatable, applied after `--loop-adapter` in order) attaches a `metadata.overlay: true` single-file `.ninfer` overlay to a base artifact without modifying/rebuilding the base. Overlay components replace base components of the same name; cross-uses (e.g. overlay drafter `final_hidden` feeding base `text/output_head`) are supported.
- **Qwen4 output-head LoRA hot-swap (implemented, commit `7c8169f22`).** Existing LoRA flags are reused for Qwen4 output-head adapters (details below).

## Build (Linux / V100)

Same build flow as upstream ([docs/build-linux.md](docs/build-linux.md)). Tested on 4× Tesla V100-SXM2 16 GB, CUDA 12.8, `sm_70` (tests used GPUs 2,3 with `CUDA_VISIBLE_DEVICES=2,3`).

```bash
cmake -S . -B build-sm70-b -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DNINFER_BUILD_APPS=ON

cmake --build build-sm70-b --parallel
```

Binary: `build-sm70-b/apps/ninfer-serve`.

Example (Muse Glimmer TP2 preset, equivalent to `muse-glimmer-tp2`):

```bash
CUDA_VISIBLE_DEVICES=2,3 NINFER_MUSE_NVFP4_INT8_MAX_TOKENS=32 \
  ./build-sm70-b/apps/ninfer-serve /data/fast2/models/muse-glimmer/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --devices 2,3 --tensor-parallel --tensor-split 0.5,0.5 --max-context 400000 \
  --max-concurrency 1 --kv-dtype rk4v4 --spec dflash2 --draft-tokens 4 \
  --prefill-chunk 1024 --lookup-ngram 8 --nvfp4-w4a8-int --vision
```

`NINFER_MUSE_NVFP4_INT8_MAX_TOKENS` is only relevant for the Muse NVFP4 int8 path shown above; it is not a generic ninferno setting. `configs/muse-glimmer-tp2.ini` is the 40k-context config variant and expects its relative model path from a working directory containing `models/` (or pass the model artifact explicitly).

## Launch presets (llama-ctl)

The local `llama-ctl` control plane (`/data/fast/work/v100/bin/llama-ctl.json`, `presets` array) contains ready-to-run presets. The table below lists **all `ninfer-all` / `ninfer-muse` backend presets** from that file (exact values). Other backends in the same file (`strata4`, `buun`, `ninfer-v100`) are local non-ninfer presets and are not documented here.

| id | label | backend | model | ctx | extra | opts |
|---|---|---|---|---:|---|---|
| `qwen4-pipe2-800k` | Qwen4-35B-A3B · 2 карты 0+1 · 2 потока · 800k · MTP (без зрения) | `ninfer-all` | `/data/fast2/models/qwen4-macaq-3bit-vision.ninfer` | 800000 | `--ngram-table /data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer --kv-capacity auto --kv-headroom-mib 1024 --device-state-slots 2 --host-state-slots 2 --host-kv-mib 0 --prefill-chunk 2048 --ngram-draft-tokens 7` | `alias=qwen4-pipe2-800k;gpu=0,1;stages=20,20;conc=2;kvd=rk4v4;spec=mtp;drafttokens=1;vision=1` |
| `gemma4-12b-mtp` | Gemma-4-12B Heretic Q4_K_M · 1 карта · 262k · MTP (bf16 KV) | `ninfer-all` | `/data/fast2/models/gemma4-12b-heretic/gemma-4-12B-q4km-mtp.ninfer` | 262144 |  | `alias=gemma4-12b;gpu=2;kvd=bf16;spec=mtp;drafttokens=7;conc=1` |
| `artemis-31b-tp` | Artemis 31B Q6 · ninfer TP 2+3 · 40k · MTP | `ninfer-all` | `/data/fast2/models/artemis-31b/artemis-31b-q6k-mtp.ninfer` | 40000 | `--tensor-split 0.4,0.6` | `alias=artemis;gpu=2,3;tp=1;kvd=rk4v4;conc=1;spec=mtp;drafttokens=3;env=NINFER_GEMMA4_MTP_HEADSPLIT=1|NINFER_GEMMA4_MTP_HEADSPLIT_FFN=0.47,0.53` |
| `muse-glimmer-tp2` | Muse-Glimmer 1.5 30B NVFP4 · ninfer TP 2+3 · 400k · vision+DFlash2 | `ninfer-muse` | `/data/fast2/models/muse-glimmer/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer` | 400000 | `--tensor-split 0.5,0.5 --prefill-chunk 1024 --lookup-ngram 8 --nvfp4-w4a8-int` | `alias=muse-glimmer;gpu=2,3;tp=1;conc=1;kvd=rk4v4;spec=dflash2;drafttokens=4;vision=1;env=NINFER_MUSE_NVFP4_INT8_MAX_TOKENS=32` |
| `qwen4-pipe4-4x800k` | Qwen4-35B-A3B · pipeline 4 GPU · 4 потока · 800k · vision+MTP | `ninfer-all` | `/data/fast2/models/qwen4-macaq-3bit-vision.ninfer` | 800000 | `--ngram-table /data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer --kv-capacity auto --kv-headroom-mib 1024 --device-state-slots 2 --host-state-slots 2 --host-kv-mib 0` | `alias=qwen4-pipe4;gpu=0,1,2,3;stages=10,10,10,10;conc=4;kvd=rk4v4;spec=mtp;drafttokens=1;vision=1` |
| `qwen4-pipe2-4x400k` | Qwen4-35B-A3B · pipeline 2 GPU · 4 потока · 400k · MTP (без зрения) | `ninfer-all` | `/data/fast2/models/qwen4-macaq-3bit-vision.ninfer` | 400000 | `--ngram-table /data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer --kv-capacity auto --kv-headroom-mib 1024 --device-state-slots 2 --host-state-slots 2 --host-kv-mib 0` | `alias=qwen4-pipe2;gpu=0,1;stages=20,20;conc=4;kvd=rk4v4;spec=mtp;drafttokens=1;vision=1` |
| `qwen4-pipe4-8x400k` | Qwen4-35B-A3B · pipeline 4 GPU · 8 потоков · 400k · vision+MTP | `ninfer-all` | `/data/fast2/models/qwen4-macaq-3bit-vision.ninfer` | 400000 | `--ngram-table /data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer --kv-capacity auto --kv-headroom-mib 1024 --device-state-slots 2 --host-state-slots 2 --host-kv-mib 0` | `alias=qwen4-pipe4-8;gpu=0,1,2,3;stages=10,10,10,10;conc=8;kvd=rk4v4;spec=mtp;drafttokens=1;vision=1` |
| `qwen4-tp2` | Qwen4-35B-A3B IQ4 · TP2 2+3 · 262k · vision · 1 поток | `ninfer-all` | `/data/fast2/models/qwen4-35b-a3b-vision.ninfer` | 262144 | `--ngram-table /data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer --tensor-attention heads --tensor-parallel-transport peer-read --request-log-jsonl /home/nimrod/Projects/v100/logs/llama/qwen4-requests.jsonl --request-log-max-mib 64 --request-log-keep 2` | `alias=qwen4;gpu=2,3;tp=1;kvd=rk4v4;spec=mtp;drafttokens=3;vision=1` |
| `goetia-mtp-max` | Goetia 26B · NInfer MTP · TP2 2+3 · 4×256k · rk4v4 | `ninfer-all` | `/home/nimrod/Projects/v100/models/goetia-q4xs-mtp.ninfer` | 262144 | `--host-kv-mib 0` | `alias=goetia-mtp-max;gpu=2,3;tp=1;conc=1;kvd=rk4v4;spec=mtp;drafttokens=1` |
| `tiel-tp2` | Tiel-Coder 35B — NInfer TP2 (2×V100) | `ninfer-all` | `/data/models/v100-models/tiel-q4ks-native-mtp.ninfer` | 524288 | `--tensor-attention heads --tensor-parallel-transport peer-read --kv-dtype rk8v4 --spec mtp --draft-tokens 3` | `alias=tiel;gpu=2,3;tp=1;conc=2` |
| `cyber-tp3` | Bonsai Cyber 2.5 27B · TP2 NVLink · 2×262k · vision · MTP4 adapt · 2 потока | `ninfer-all` | `/data/fast2/models/bonsai25-cyber-vision-gpu.ninfer` | 262144 | `--kv-capacity 524288 --prefill-cublas --prefill-chunk 4096 --vision` | `alias=cyber-tp3;gpu=2,3;tp=1;conc=2;kvd=rk4v4;spec=mtp;drafttokens=4;adaptivemtp=1` |

### llama-ctl opts mapping

`llama-ctl` maps preset fields to `ninfer-serve` arguments:

| preset field | `ninfer-serve` / runtime effect |
|---|---|
| `model` | model artifact path (positional argument) |
| `ctx` | `--max-context <ctx>` |
| `gpu` | `--devices <gpu>` (llama-ctl also sets `CUDA_VISIBLE_DEVICES=<gpu>`) |
| `stages` | `--stage-layers <stages>` |
| `tp=1` | `--tensor-parallel` |
| `kvd` | `--kv-dtype <kvd>` |
| `conc` | `--max-concurrency <conc>` |
| `spec` | `--spec <spec>` |
| `drafttokens` | `--draft-tokens <drafttokens>` |
| `vision=1` | `--vision` |
| `env=A=B|C=D` | environment variables (`A=B`, `C=D`) |
| `extra` | appended verbatim to the command |
| `alias` | control-plane name only (not a `ninfer-serve` flag) |

Equivalent `ninfer-serve` command for `artemis-31b-tp` (copyable without llama-ctl):

```bash
CUDA_VISIBLE_DEVICES=2,3 \
NINFER_GEMMA4_MTP_HEADSPLIT=1 \
NINFER_GEMMA4_MTP_HEADSPLIT_FFN=0.47,0.53 \
  ./build-sm70-b/apps/ninfer-serve /data/fast2/models/artemis-31b/artemis-31b-q6k-mtp.ninfer \
  --devices 2,3 --tensor-parallel --tensor-split 0.4,0.6 \
  --max-context 40000 --kv-dtype rk4v4 --max-concurrency 1 \
  --spec mtp --draft-tokens 3
```

## Sidecar component overlays

Overlays let you attach a component to an existing base `.ninfer` without rebuilding/copying the base artifact. The engine merges overlay files beside the base; overlay component names replace base components with the same name.

### Python tooling

Extract selected component(s) from a donor artifact:

```bash
python3 -m scripts.pods.extract_overlay \
  --base /path/base.ninfer \
  --donor /path/donor.ninfer \
  --component vision \
  --output /path/vision-overlay.ninfer
```

Build a DFlash2 overlay from safetensors (example):

```bash
python3 -m scripts.pods.attach_dflash2 --overlay \
  --base /path/qwen4-macaq-3bit.ninfer \
  --safetensors /path/drafter.safetensors \
  --config /path/drafter-config.json \
  --matrix-format q8_0 \
  --output /path/qwen4-dflash2-q8_0.overlay.ninfer
```

Notes:
- `extract_overlay.py` requires `--base`, `--donor`, at least one `--component` (repeatable), and `--output`. Optional `--source KEY=VALUE` records provenance.
- `attach_dflash2.py` supports `--gguf` or `--safetensors` (mutually exclusive), `--config`, `--overlay`, `--matrix-format bf16|q8_0|q4_0` (safetensors projections), and optional `--target-feature stream_mean|attention_read`.
- DFlash2 donor source used during development: `RadixArk/Qwen4-35B-A3B-Dflash2` (not committed; large files).
- Development smoke artifacts (not committed): vision / MTP / DFlash2 (`q8_0`) overlays built for `qwen4-macaq-3bit.ninfer`.

### Runtime examples

Vision overlay (pipeline):

```bash
./build-sm70-b/apps/ninfer-serve /path/qwen4-macaq-3bit.ninfer \
  --component-overlay /path/qwen4-vision.overlay.ninfer \
  --vision /path/qwen4-vision.overlay.ninfer
```

MTP overlay (pipeline, 1 draft):

```bash
./build-sm70-b/apps/ninfer-serve /path/qwen4-macaq-3bit.ninfer \
  --component-overlay /path/qwen4-mtp.overlay.ninfer \
  --spec mtp --draft-tokens 1
```

DFlash2 overlay (tensor parallel; DFlash2 currently rejects pipeline `--stage-layers`):

```bash
./build-sm70-b/apps/ninfer-serve /path/qwen4-macaq-3bit.ninfer \
  --component-overlay /path/qwen4-dflash2-q8_0.overlay.ninfer \
  --tensor-parallel --tensor-split 0.5,0.5 \
  --spec dflash2 --draft-tokens 4
```

## Qwen4 output-head LoRA (implemented)

Qwen4 output-head LoRA hot-swap is implemented in this fork (commit `7c8169f22`) on top of existing adapter flags.

- Flags: `--lora FILE[,FILE...]`, `--lora-scaled FILE:SCALE[,...]`, `--lora-init-without-apply`.
- Per-request OpenAI/Anthropic field: `"lora": [{"id": N, "scale": S}]` (`id` is adapter position in load order).
- Adapter format/target: llama.cpp GGUF v2/v3, arch `qwen4exp`, only `output.weight.lora_a/b` (rank 1..64, F16/F32/BF16).
- Apply: `scale * alpha/rank * B @ (A @ x)` to logits per request.
- Qwen4 scope/limits: only `output.weight` is supported; other target tensors/control vectors are refused for Qwen4.
- Runtime behavior: `GET /lora-adapters` reports loaded adapters; per-request nonzero LoRA scale disables prefix reuse; CUDA graphs are disabled when adapters are loaded.
- Tested adapter (local, not in repo): `/data/fast/tmp/qwen4-ru-lora/qwen4-35b-a3b-ru-fix.gguf` (HF source: `0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA`, Apache-2.0).

Honest quality note: on macaq 3-bit with a greedy Russian prompt, scale 0 and 1 produced the same first 64 tokens; scale 10/50 changed output. Russian-cleanliness/quality tuning for this adapter is quant/model/scale-dependent; no quality claim is made here.

Example command:

```bash
./build-sm70-b/apps/ninfer-serve /path/qwen4-macaq-3bit.ninfer \
  --lora-scaled /data/fast/tmp/qwen4-ru-lora/qwen4-35b-a3b-ru-fix.gguf:1.0
```

## Measurements (local, 2026-12-19)

All numbers below are real local measurements on **2× Tesla V100-SXM2 16 GB (`sm_70`)** unless noted. They are local V100 test data, not upstream vendor claims.

### Real-dataset measurements (numbers only)

| Model / case | Build | Preset / setup | Prompt/output tokens | Prefill tok/s | Decode tok/s | MTP/spec accepted | Notes |
|---|---|---|---:|---:|---:|---:|---|
| Artemis-31B Q6K MTP (`artemis-31b-q6k-mtp.ninfer`) | current fork (`build-sm70-b`) | `artemis-31b-tp`; 2×V100 TP 0.4/0.6; ctx 40000; rk4v4; spec mtp; draft 3; `NINFER_GEMMA4_MTP_HEADSPLIT=1`; `NINFER_GEMMA4_MTP_HEADSPLIT_FFN=0.47,0.53`; temp 0.8; top_p 0.95; max_tokens 512; `--no-prefix-reuse`; 5 records `/home/nimrod/Projects/datasets/{gpu2,gpu1}/artemis/train.jsonl` (gpu2 idx 65,128,86; gpu1 idx 18,41), seeds 1001..1005 | 9621/106, 13349/512, 4224/512, 9388/512, 20622/462 | 1304 | 46.6 | 1068/3071 (34.8%) | total wall 89.1 s (5 cases); per-case prefill/decode: 1330/78.7, 1320/47.6, 1420/48.1, 1360/43.1, 1240/43.8 |
| Artemis-31B Q6K MTP (`artemis-31b-q6k-mtp.ninfer`) | pre-merge ninfer-all snapshot (`build-sm70`, `ga5191b412`) | same preset/dataset/cases | same prompts; outputs 101/491/512/512/512 | 1306 | 46.9 | 1095/3075 (35.6%) | log: `/data/fast/tmp/real_pc4096.log`; difference within run noise |
| Qwen4-35B-A3B macaq 3-bit (`qwen4-macaq-3bit-vision.ninfer`) | current fork (`build-sm70-b`) | `qwen4-pipe2-800k`; 2×V100 stage-layers 20,20; ctx 800000; conc 2; rk4v4; spec mtp draft 1; vision 1; ngram table `/data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer`; prefill-chunk 2048; ngram-draft-tokens 7; default prefix cache; dataset `/home/nimrod/Projects/datasets/gpu1/qwen4/train.jsonl` idx 0,2,4,6,8; temp 0.8; top_p 0.95; max_tokens 512; seeds 2001..2005 | agg 11778/1599; per-case 6075/468, 551/36, 1970/203, 1992/512, 1190/380 | 2873 | 135.3 | 653/960 (68.0%) | wall 15.7 s; per-case prefill/decode: 3000/129.6, 2140/134.9, 2840/131.7, 3000/140.1, 2590/138.6; log `/data/fast/tmp/qwen4_ds_new.log` |
| Qwen4-35B-A3B macaq 3-bit (`qwen4-macaq-3bit-vision.ninfer`) | pre-merge ninfer-all snapshot (`/data/fast/tmp/ninfer-serve-snap`) | same preset/dataset/cases | agg 11778/1363; per-case outputs 369/46/218/512/218 | 2586 | 107.2 | 547/812 (67.4%) | wall 17.0 s; per-case prefill/decode: 2970/107.1, 2070/115.9, 2340/104.8, 2330/108.6, 2180/105.1; log `/data/fast/tmp/qwen4_ds_old.log` |
| Muse Glimmer 1.5 30B NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`) | current fork (`build-sm70-b`, after `81ff3997e`) | `muse-glimmer-tp2`; 2×V100 TP 0.5/0.5; ctx 400000; rk4v4; spec dflash2 draft 4; vision 1; `NINFER_MUSE_NVFP4_INT8_MAX_TOKENS=32`; prefill-chunk 1024; lookup-ngram 8; nvfp4-w4a8-int; `--no-prefix-reuse`; 5 records `/home/nimrod/Projects/datasets/{gpu2,gpu1}/artemis/train.jsonl` idx 65,128,18,41,86; temp 0.8; top_p 0.95; max_tokens 512; seeds 1001..1005 | agg 54066/2471; per-case 8847/441, 13038/512, 3948/494, 8726/512, 19507/512 | 1704 | 65.5 | 1174/3982 (29.5%) | wall 69.8 s; per-case prefill/decode: 1700/79.6, 1710/61.0, 1660/66.4, 1730/67.1, 1700/58.7; log `/data/fast/tmp/muse_real_final400k.log` |
| Muse Glimmer 1.5 30B NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`) | old local pre-merge Muse TP2 build (`/data/fast/work/v100/ninfer-muse/build-sm70/apps/ninfer-serve`, `...g3fa9fc8e3-dirty`) | same dataset/script; ctx 40000 | agg 54066/2471 (same per-case outputs) | 1704 | 65.5 | 1174/3982 (29.5%) | wall 69.7 s; log `/data/fast/tmp/muse_real_old40k.log`; baseline is not the pre-merge ninfer-all snapshot; ctx differs (40k vs 400k) |
| Qwen4-35B-A3B macaq 3-bit + output-head LoRA (`qwen4-ru-fix.gguf`) | current fork (`build-sm70-b`) | 2×V100 TP 0.5/0.5; MTP 1 draft; prompt 42; output 64; 4 requests | 42/64 | n/a | 137.1–148.1 | 29/34 (scale 0/1), 28/62 (scale 10/50 mixed) | `/lora-adapters` reports adapter; scale 0/1 vs 10/50 changes output; no Russian-quality claim |

The earlier Artemis smoke 28.5 tok/s value was a 2-generated-token smoke run and is not a performance measurement; it is replaced by the real-dataset row above.

### Qwen4-35B-A3B A/B (upstream merge, 2026-12-19)

3-bit macaq artifact (`qwen4-macaq-3bit*.ninfer`), 2×V100, 2-stage pipeline, 800k context config, n-gram table on, MTP 1 draft, thinking template default. Prompt/output: 1,282 / 128 tokens and 8,614 / 128 tokens.

| Run | Prefill (tok/s) | Decode (tok/s) | Notes |
|---|---:|---:|---|
| Before upstream merge (premerge local branch) | 2250 / 3110 | 112.2 / 113.7 | log: `/data/fast/tmp/q4_ab_old.log` |
| After upstream merge (`3fa9fc8e3`, same config) | 2380 / 4450 | 145.0 / 144.4 | +29% / +27% decode; log: `/data/fast/tmp/q4_ab_new.log` |

### Muse Glimmer 1.5 30B NVFP4 TP2 (smoke)

Artifact: `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`. Setup: 2×V100 tensor-parallel `0.5/0.5`, `max-context 400000`, `kv rk4v4`, DFlash2 4 drafts + lookup-ngram 8, NVFP4 w4a8-int, vision enabled, prompt 159, output 16 (smoke).

| TTFT | Prefill | Decode | DFlash2 accepted |
|---:|---:|---:|---:|
| 219 ms | 731.5 tok/s | 81.8 tok/s | 10/17 (58.8%) |

Log: `/data/fast/tmp/preset_smoke_muse.log`.

### Qwen4 macaq 3-bit base + sidecar overlays (smoke)

Base: `qwen4-macaq-3bit*.ninfer`. Setup: 2×V100, `max-context 16384`, `kv rk4v4`, `--no-ngram-table` (experimental; without n-gram table quality degrades), prompt 29, output 16 (smoke).

| Overlay / mode | TTFT | Prefill | Decode | Acceptance | Log |
|---|---:|---:|---:|---:|---|
| Vision overlay, 2-stage pipeline | 76.8 ms | 384.3 tok/s | 101.5 tok/s | n/a | `/data/fast/tmp/qwen4_overlay_vision.log` |
| MTP overlay (1 draft), 2-stage pipeline | n/a | 382.9 tok/s | 156.8 tok/s | 7/7 (100%) | `/data/fast/tmp/qwen4_overlay_mtp.log` |
| DFlash2 overlay (4 drafts), TP 0.5/0.5 | n/a | 406.9 tok/s | 159.3 tok/s | 9/20 (45%) | `/data/fast/tmp/qwen4_overlay_dflash2.log` |

## Comparison with ninfer-all on supported models

Local V100 test data (not upstream vendor claims). Baseline is a local pre-merge snapshot/build used in the same test setup (not pure upstream master), unless noted otherwise.

| Model | Baseline | Current fork | Notes |
|---|---:|---:|---|
| Artemis-31B Q6K MTP (real dataset, TP2 0.4/0.6, 5 cases) | pre-merge ninfer-all snapshot (`build-sm70`, `ga5191b412`): prefill 1306 tok/s; decode 46.9 tok/s; MTP 1095/3075 (35.6%) | prefill 1304 tok/s; decode 46.6 tok/s; MTP 1068/3071 (34.8%) | same preset/dataset/cases; difference within run noise |
| Qwen4-35B-A3B macaq 3-bit (real dataset, `qwen4-pipe2-800k`, 5 cases) | pre-merge ninfer-all snapshot (`/data/fast/tmp/ninfer-serve-snap`): prefill 2586 tok/s; decode 107.2 tok/s; spec 547/812 (67.4%) | prefill 2873 tok/s; decode 135.3 tok/s; spec 653/960 (68.0%) | same preset/dataset/cases; +11% prefill, +26% decode |
| Muse Glimmer 1.5 30B NVFP4 (real dataset, 5 cases) | old local pre-merge Muse TP2 build (`...g3fa9fc8e3-dirty`, ctx 40000): prefill 1704 tok/s; decode 65.5 tok/s; spec 1174/3982 (29.5%) | current fork after `81ff3997e` (`muse-glimmer-tp2`, ctx 400000): prefill 1704 tok/s; decode 65.5 tok/s; spec 1174/3982 (29.5%) | baseline is not the pre-merge ninfer-all snapshot; same dataset/cases; ctx differs (40k vs 400k) |

## Upstream docs / credits / license

- Upstream: [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)
- Upstream docs: [iamwavecut.github.io/ninfer-all/docs](https://iamwavecut.github.io/ninfer-all/docs/)
- NInfer-all lineage and credits: see upstream [README](https://github.com/iamwavecut/ninfer-all#license) and [CONTRIBUTORS.md](https://github.com/iamwavecut/ninfer-all/blob/master/CONTRIBUTORS.md).

License: Apache-2.0 (see [`LICENSE`](LICENSE)), same as upstream.
