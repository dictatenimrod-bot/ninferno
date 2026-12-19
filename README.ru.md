# ninferno

[English](README.md) | Русский

**ninferno** — это форк [NInfer-all](https://github.com/iamwavecut/ninfer-all) (`dictatenimrod-bot/ninferno`), настроенный под V100/Volta. Он сохраняет возможности и API upstream NInfer-all (OpenAI / Anthropic / llama.cpp-совместимый сервер), но содержит локальные патчи для Tesla V100 (`sm_70`) и несколько workflow-фич, используемых в этом форке.

Upstream-проект и документация: [iamwavecut.github.io/ninfer-all/docs](https://iamwavecut.github.io/ninfer-all/docs/).

> Этот README описывает отличия форка. По поддержке моделей, общим CLI/server-опциям и поведению upstream используйте документацию upstream.

## Отличия от ninfer-all

- **Синхронизация с upstream (сохранена).** Выполнен merge с upstream `origin/master` на коммите `3fa9fc8e3` (2026-12-19) с сохранением upstream-оптимизаций.
- **Локальная работа под V100/Volta (`sm_70`).** В ветке есть Volta-специфичные фиксы/пути (коммиты `e08bcce2a`, `a40faa7e7`), включая dense FlashAttention prompt kernel для Volta `sm_70` (`volta_flash_prompt`), Volta-пути для sparse attention, Gated DeltaNet/convolution/Volta-оптимизированные обёртки и исправления FP8 attention. Это локальный tuning-форк, а не заявление о вендорных бенчмарках.
- **Фикс V100 flash-attention (коммит `81ff3997e`).** `fix(ops): gate flash-attention LSE export so stream-k fixup metadata stays intact` — исправлена перезапись stream-k fixup metadata экспортом LSE в ggml flash-attention на V100; это убрало зависание/ошибку Muse на длинных prompt'ах (`Non-finite draft confidence`) на V100 (сам экспорт LSE используется Gemma4 TP).
- **Опциональные экспериментальные Strata env vars (по умолчанию выключены).**
  - `NINFER_STRATA_PREFETCH=1` — статический prefetch экспертов следующего слоя (Strata lookahead) вместо learned wide successor. По умолчанию выключен. A/B-эксперименты на host/disk residency не показали выигрыша на `qwen4`/`tiel`.
  - `NINFER_STRATA_FUSED_GEMM=1` — opt-in прототип fused dequant + FP16 tensor-core SwiGLU для dense `q4_g64` `gate_up` на `sm_70`. По умолчанию выключен. Срабатывает только на dense `q4_g64` MLP-артефактах.
- **Muse Glimmer 1.5 30B TP2.** Добавлен tensor parallelism на 2 GPU для Muse Glimmer. Пресет: [`configs/muse-glimmer-tp2.ini`](configs/muse-glimmer-tp2.ini) (`tensor-parallel = true`, `tensor-split = 0.5,0.5`, DFlash2 drafter, vision включён). DFlash2 drafter и vision tower работают под TP2.
- **Фиксы Gemma 4 dense TP.** Исправлена инициализация Gemma 4 dense tensor-parallel executor для `verify_drafts` и `image_floors`; dense TP для Artemis 31B/12B доходит до ready и отвечает на запросы.
- **Sidecar component overlays (без пересборки base-артефакта).** `--component-overlay PATH` (повторяемый флаг, применяется после `--loop-adapter` по порядку) подключает однофайловый `.ninfer` overlay (`metadata.overlay: true`) к base-артефакту без изменения/пересборки base. Компоненты overlay заменяют компоненты base с тем же именем; cross-use (например, `final_hidden` drafter'а из overlay в base `text/output_head`) поддерживаются.
- **Hot-swap LoRA для output head Qwen4 (реализовано, коммит `7c8169f22`).** Для output-head адаптеров Qwen4 переиспользуются существующие LoRA-флаги (подробности ниже).

## Сборка (Linux / V100)

Сборка такая же, как в upstream ([docs/build-linux.md](docs/build-linux.md)). Проверено на 4× Tesla V100-SXM2 16 GB, CUDA 12.8, `sm_70` (тесты запускались на GPU 2,3 через `CUDA_VISIBLE_DEVICES=2,3`).

```bash
cmake -S . -B build-sm70-b -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DNINFER_BUILD_APPS=ON

cmake --build build-sm70-b --parallel
```

Бинарник: `build-sm70-b/apps/ninfer-serve`.

Пример (пресет Muse Glimmer TP2, эквивалент `muse-glimmer-tp2`):

```bash
CUDA_VISIBLE_DEVICES=2,3 NINFER_MUSE_NVFP4_INT8_MAX_TOKENS=32 \
  ./build-sm70-b/apps/ninfer-serve /data/fast2/models/muse-glimmer/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --devices 2,3 --tensor-parallel --tensor-split 0.5,0.5 --max-context 400000 \
  --max-concurrency 1 --kv-dtype rk4v4 --spec dflash2 --draft-tokens 4 \
  --prefill-chunk 1024 --lookup-ngram 8 --nvfp4-w4a8-int --vision
```

`NINFER_MUSE_NVFP4_INT8_MAX_TOKENS` относится только к Muse NVFP4 int8-пути, показанному выше; это не общая настройка ninferno. `configs/muse-glimmer-tp2.ini` — вариант конфига на 40k context; он ожидает относительный путь к модели из рабочего каталога, где есть `models/` (или передайте путь к артефакту модели явно).

## Настройки пресетов (llama-ctl)

Локальный control-plane `llama-ctl` (`/data/fast/work/v100/bin/llama-ctl.json`, массив `presets`) содержит готовые пресеты запуска. Ниже перечислены **все пресеты с backend `ninfer-all` / `ninfer-muse`** из этого файла (точные значения). Другие backend'ы в том же файле (`strata4`, `buun`, `ninfer-v100`) — локальные non-ninfer пресеты и здесь не документируются.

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

### Маппинг opts llama-ctl

`llama-ctl` преобразует поля пресета в аргументы `ninfer-serve`:

| поле пресета | эффект в `ninfer-serve` / runtime |
|---|---|
| `model` | путь к артефакту модели (позиционный аргумент) |
| `ctx` | `--max-context <ctx>` |
| `gpu` | `--devices <gpu>` (llama-ctl также выставляет `CUDA_VISIBLE_DEVICES=<gpu>`) |
| `stages` | `--stage-layers <stages>` |
| `tp=1` | `--tensor-parallel` |
| `kvd` | `--kv-dtype <kvd>` |
| `conc` | `--max-concurrency <conc>` |
| `spec` | `--spec <spec>` |
| `drafttokens` | `--draft-tokens <drafttokens>` |
| `vision=1` | `--vision` |
| `env=A=B|C=D` | переменные окружения (`A=B`, `C=D`) |
| `extra` | добавляется в команду как есть (verbatim) |
| `alias` | только имя в control-plane (не флаг `ninfer-serve`) |

Эквивалентная команда `ninfer-serve` для `artemis-31b-tp` (можно запускать без llama-ctl):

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

Overlay позволяют подключить компонент к существующему base `.ninfer` без пересборки/копирования base-артефакта. Движок объединяет overlay-файлы с base; компоненты overlay заменяют base-компоненты с тем же именем.

### Python-инструменты

Извлечь выбранные компоненты из donor-артефакта:

```bash
python3 -m scripts.pods.extract_overlay \
  --base /path/base.ninfer \
  --donor /path/donor.ninfer \
  --component vision \
  --output /path/vision-overlay.ninfer
```

Собрать DFlash2 overlay из safetensors (пример):

```bash
python3 -m scripts.pods.attach_dflash2 --overlay \
  --base /path/qwen4-macaq-3bit.ninfer \
  --safetensors /path/drafter.safetensors \
  --config /path/drafter-config.json \
  --matrix-format q8_0 \
  --output /path/qwen4-dflash2-q8_0.overlay.ninfer
```

Примечания:
- `extract_overlay.py` требует `--base`, `--donor`, минимум один `--component` (повторяемый) и `--output`. Опциональный `--source KEY=VALUE` записывает provenance.
- `attach_dflash2.py` поддерживает `--gguf` или `--safetensors` (взаимоисключающие), `--config`, `--overlay`, `--matrix-format bf16|q8_0|q4_0` (для safetensors-проекций) и опциональный `--target-feature stream_mean|attention_read`.
- Источник DFlash2-donor, использованный при разработке: `RadixArk/Qwen4-35B-A3B-Dflash2` (не коммитился; большие файлы).
- Smoke-артефакты разработки (не коммитились): vision / MTP / DFlash2 (`q8_0`) overlay, собранные для `qwen4-macaq-3bit.ninfer`.

### Примеры запуска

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

DFlash2 overlay (tensor parallel; DFlash2 сейчас не принимает pipeline `--stage-layers`):

```bash
./build-sm70-b/apps/ninfer-serve /path/qwen4-macaq-3bit.ninfer \
  --component-overlay /path/qwen4-dflash2-q8_0.overlay.ninfer \
  --tensor-parallel --tensor-split 0.5,0.5 \
  --spec dflash2 --draft-tokens 4
```

## Qwen4 output-head LoRA (реализовано)

Hot-swap LoRA для output head Qwen4 реализован в этом форке (коммит `7c8169f22`) поверх существующих adapter-флагов.

- Флаги: `--lora FILE[,FILE...]`, `--lora-scaled FILE:SCALE[,...]`, `--lora-init-without-apply`.
- Поле запроса OpenAI/Anthropic: `"lora": [{"id": N, "scale": S}]` (`id` — позиция адаптера в порядке загрузки).
- Формат/таргет адаптера: llama.cpp GGUF v2/v3, arch `qwen4exp`, только `output.weight.lora_a/b` (rank 1..64, F16/F32/BF16).
- Применение: `scale * alpha/rank * B @ (A @ x)` к logits на каждый запрос.
- Ограничения для Qwen4: поддерживается только `output.weight`; другие target-тензоры/control vectors для Qwen4 отклоняются.
- Поведение runtime: `GET /lora-adapters` показывает загруженные адаптеры; ненулевой per-request LoRA scale отключает prefix reuse; CUDA graphs отключаются при загруженных адаптерах.
- Проверенный адаптер (локальный, не в репозитории): `/data/fast/tmp/qwen4-ru-lora/qwen4-35b-a3b-ru-fix.gguf` (источник HF: `0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA`, Apache-2.0).

Честная заметка по качеству: на macaq 3-bit с greedy Russian prompt scale 0 и 1 дали одинаковые первые 64 токена; scale 10/50 изменили вывод. Настройка «русской чистоты/качества» для этого адаптера зависит от кванта/модели/scale; здесь не делается claim о качестве русского.

Пример команды:

```bash
./build-sm70-b/apps/ninfer-serve /path/qwen4-macaq-3bit.ninfer \
  --lora-scaled /data/fast/tmp/qwen4-ru-lora/qwen4-35b-a3b-ru-fix.gguf:1.0
```

## Замеры (локальные, 2026-12-19)

Все числа ниже — реальные локальные замеры на **2× Tesla V100-SXM2 16 GB (`sm_70`)**, если не указано иначе. Это локальные тестовые данные V100, а не вендорские claims upstream.

### Замеры на реальном датасете (только числа)

| Модель / кейс | Сборка | Пресет / сетап | Токены prompt/output | Prefill tok/s | Decode tok/s | MTP/spec accepted | Примечания |
|---|---|---|---:|---:|---:|---:|---|
| Artemis-31B Q6K MTP (`artemis-31b-q6k-mtp.ninfer`) | текущий форк (`build-sm70-b`) | `artemis-31b-tp`; 2×V100 TP 0.4/0.6; ctx 40000; rk4v4; spec mtp; draft 3; `NINFER_GEMMA4_MTP_HEADSPLIT=1`; `NINFER_GEMMA4_MTP_HEADSPLIT_FFN=0.47,0.53`; temp 0.8; top_p 0.95; max_tokens 512; `--no-prefix-reuse`; 5 записей `/home/nimrod/Projects/datasets/{gpu2,gpu1}/artemis/train.jsonl` (gpu2 idx 65,128,86; gpu1 idx 18,41), seeds 1001..1005 | 9621/106, 13349/512, 4224/512, 9388/512, 20622/462 | 1304 | 46.6 | 1068/3071 (34.8%) | общий wall 89.1 с (5 кейсов); prefill/decode по кейсам: 1330/78.7, 1320/47.6, 1420/48.1, 1360/43.1, 1240/43.8 |
| Artemis-31B Q6K MTP (`artemis-31b-q6k-mtp.ninfer`) | pre-merge snapshot ninfer-all (`build-sm70`, `ga5191b412`) | тот же пресет/датасет/кейсы | те же prompt; output 101/491/512/512/512 | 1306 | 46.9 | 1095/3075 (35.6%) | лог: `/data/fast/tmp/real_pc4096.log`; разница в пределах шума прогона |
| Qwen4-35B-A3B macaq 3-bit (`qwen4-macaq-3bit-vision.ninfer`) | текущий форк (`build-sm70-b`) | `qwen4-pipe2-800k`; 2×V100 stage-layers 20,20; ctx 800000; conc 2; rk4v4; spec mtp draft 1; vision 1; ngram table `/data/fast2/models/qwen4-35b-a3b-ngram-table.ninfer`; prefill-chunk 2048; ngram-draft-tokens 7; default prefix cache; dataset `/home/nimrod/Projects/datasets/gpu1/qwen4/train.jsonl` idx 0,2,4,6,8; temp 0.8; top_p 0.95; max_tokens 512; seeds 2001..2005 | agg 11778/1599; по кейсам 6075/468, 551/36, 1970/203, 1992/512, 1190/380 | 2873 | 135.3 | 653/960 (68.0%) | wall 15.7 с; prefill/decode по кейсам: 3000/129.6, 2140/134.9, 2840/131.7, 3000/140.1, 2590/138.6; лог `/data/fast/tmp/qwen4_ds_new.log` |
| Qwen4-35B-A3B macaq 3-bit (`qwen4-macaq-3bit-vision.ninfer`) | pre-merge snapshot ninfer-all (`/data/fast/tmp/ninfer-serve-snap`) | тот же пресет/датасет/кейсы | agg 11778/1363; output по кейсам 369/46/218/512/218 | 2586 | 107.2 | 547/812 (67.4%) | wall 17.0 с; prefill/decode по кейсам: 2970/107.1, 2070/115.9, 2340/104.8, 2330/108.6, 2180/105.1; лог `/data/fast/tmp/qwen4_ds_old.log` |
| Muse Glimmer 1.5 30B NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`) | текущий форк (`build-sm70-b`, после `81ff3997e`) | `muse-glimmer-tp2`; 2×V100 TP 0.5/0.5; ctx 400000; rk4v4; spec dflash2 draft 4; vision 1; `NINFER_MUSE_NVFP4_INT8_MAX_TOKENS=32`; prefill-chunk 1024; lookup-ngram 8; nvfp4-w4a8-int; `--no-prefix-reuse`; 5 записей `/home/nimrod/Projects/datasets/{gpu2,gpu1}/artemis/train.jsonl` idx 65,128,18,41,86; temp 0.8; top_p 0.95; max_tokens 512; seeds 1001..1005 | agg 54066/2471; по кейсам 8847/441, 13038/512, 3948/494, 8726/512, 19507/512 | 1704 | 65.5 | 1174/3982 (29.5%) | wall 69.8 с; prefill/decode по кейсам: 1700/79.6, 1710/61.0, 1660/66.4, 1730/67.1, 1700/58.7; лог `/data/fast/tmp/muse_real_final400k.log` |
| Muse Glimmer 1.5 30B NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`) | старый локальный pre-merge Muse TP2 build (`/data/fast/work/v100/ninfer-muse/build-sm70/apps/ninfer-serve`, `...g3fa9fc8e3-dirty`) | тот же датасет/скрипт; ctx 40000 | agg 54066/2471 (те же output по кейсам) | 1704 | 65.5 | 1174/3982 (29.5%) | wall 69.7 с; лог `/data/fast/tmp/muse_real_old40k.log`; baseline не является pre-merge snapshot ninfer-all; отличается ctx (40k vs 400k) |
| Qwen4-35B-A3B macaq 3-bit + output-head LoRA (`qwen4-ru-fix.gguf`) | текущий форк (`build-sm70-b`) | 2×V100 TP 0.5/0.5; MTP 1 draft; prompt 42; output 64; 4 запроса | 42/64 | n/a | 137.1–148.1 | 29/34 (scale 0/1), 28/62 (scale 10/50 mixed) | `/lora-adapters` видит адаптер; scale 0/1 vs 10/50 меняют вывод; claim о качестве русского не делается |

Старое smoke-значение Artemis 28.5 tok/s было получено на 2 сгенерированных токенах и не является измерением производительности; оно заменено строкой real-dataset выше.

### Qwen4-35B-A3B A/B (merge upstream, 2026-12-19)

3-bit macaq артефакт (`qwen4-macaq-3bit*.ninfer`), 2×V100, 2-stage pipeline, конфиг 800k context, n-gram table включён, MTP 1 draft, thinking template по умолчанию. Prompt/output: 1,282 / 128 токенов и 8,614 / 128 токенов.

| Прогон | Prefill (tok/s) | Decode (tok/s) | Примечания |
|---|---:|---:|---|
| До merge upstream (premerge local branch) | 2250 / 3110 | 112.2 / 113.7 | лог: `/data/fast/tmp/q4_ab_old.log` |
| После merge upstream (`3fa9fc8e3`, тот же конфиг) | 2380 / 4450 | 145.0 / 144.4 | +29% / +27% decode; лог: `/data/fast/tmp/q4_ab_new.log` |

### Muse Glimmer 1.5 30B NVFP4 TP2 (smoke)

Артефакт: `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`. Сетап: 2×V100 tensor-parallel `0.5/0.5`, `max-context 400000`, `kv rk4v4`, DFlash2 4 drafts + lookup-ngram 8, NVFP4 w4a8-int, vision включён, prompt 159, output 16 (smoke).

| TTFT | Prefill | Decode | DFlash2 accepted |
|---:|---:|---:|---:|
| 219 ms | 731.5 tok/s | 81.8 tok/s | 10/17 (58.8%) |

Лог: `/data/fast/tmp/preset_smoke_muse.log`.

### Qwen4 macaq 3-bit base + sidecar overlays (smoke)

Base: `qwen4-macaq-3bit*.ninfer`. Сетап: 2×V100, `max-context 16384`, `kv rk4v4`, `--no-ngram-table` (экспериментально; без n-gram table качество деградирует), prompt 29, output 16 (smoke).

| Overlay / режим | TTFT | Prefill | Decode | Acceptance | Лог |
|---|---:|---:|---:|---:|---|
| Vision overlay, 2-stage pipeline | 76.8 ms | 384.3 tok/s | 101.5 tok/s | n/a | `/data/fast/tmp/qwen4_overlay_vision.log` |
| MTP overlay (1 draft), 2-stage pipeline | n/a | 382.9 tok/s | 156.8 tok/s | 7/7 (100%) | `/data/fast/tmp/qwen4_overlay_mtp.log` |
| DFlash2 overlay (4 drafts), TP 0.5/0.5 | n/a | 406.9 tok/s | 159.3 tok/s | 9/20 (45%) | `/data/fast/tmp/qwen4_overlay_dflash2.log` |

## Сравнение с ninfer-all на поддерживаемых моделях

Локальные тестовые данные V100 (не вендорские claims upstream). Baseline — локальный pre-merge snapshot/build в том же сетапе (не чистый upstream master), если не указано иначе.

| Модель | Baseline | Текущий форк | Примечания |
|---|---:|---:|---|
| Artemis-31B Q6K MTP (real dataset, TP2 0.4/0.6, 5 кейсов) | pre-merge snapshot ninfer-all (`build-sm70`, `ga5191b412`): prefill 1306 tok/s; decode 46.9 tok/s; MTP 1095/3075 (35.6%) | prefill 1304 tok/s; decode 46.6 tok/s; MTP 1068/3071 (34.8%) | тот же пресет/датасет/кейсы; разница в пределах шума прогона |
| Qwen4-35B-A3B macaq 3-bit (real dataset, `qwen4-pipe2-800k`, 5 кейсов) | pre-merge snapshot ninfer-all (`/data/fast/tmp/ninfer-serve-snap`): prefill 2586 tok/s; decode 107.2 tok/s; spec 547/812 (67.4%) | prefill 2873 tok/s; decode 135.3 tok/s; spec 653/960 (68.0%) | тот же пресет/датасет/кейсы; +11% prefill, +26% decode |
| Muse Glimmer 1.5 30B NVFP4 (real dataset, 5 кейсов) | старый локальный pre-merge Muse TP2 build (`...g3fa9fc8e3-dirty`, ctx 40000): prefill 1704 tok/s; decode 65.5 tok/s; spec 1174/3982 (29.5%) | текущий форк после `81ff3997e` (`muse-glimmer-tp2`, ctx 400000): prefill 1704 tok/s; decode 65.5 tok/s; spec 1174/3982 (29.5%) | baseline не является pre-merge snapshot ninfer-all; тот же датасет/кейсы; отличается ctx (40k vs 400k) |

## Upstream docs / credits / license

- Upstream: [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)
- Документация upstream: [iamwavecut.github.io/ninfer-all/docs](https://iamwavecut.github.io/ninfer-all/docs/)
- Линейка NInfer-all и авторы: см. upstream [README](https://github.com/iamwavecut/ninfer-all#license) и [CONTRIBUTORS.md](https://github.com/iamwavecut/ninfer-all/blob/master/CONTRIBUTORS.md).

Лицензия: Apache-2.0 (см. [`LICENSE`](LICENSE)), как в upstream.
