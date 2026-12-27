<p align="center">
  <img src="assets/logo.svg" alt="Flux Inference Engine — Native Rust + Blackwell CUDA/PTX Runtime" width="840" />
</p>

<h1 align="center">Flux Inference Engine</h1>

<p align="center">
  <strong>Self-contained Rust + custom Blackwell CUDA/PTX LLM inference server.</strong><br>
  Zero Python in the inference binary · OpenAI &amp; Anthropic-compatible API (+ Ollama discovery) · Formally checked invariants
</p>

<p align="center">
  <a href="https://theapathy.github.io/flux-engine/"><img alt="Docs" src="https://img.shields.io/badge/docs-theapathy.github.io-0EA5E9?style=flat-square"></a>
  <a href="https://github.com/TheApathy/flux-engine/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/TheApathy/flux-engine/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/TheApathy/flux-engine/actions/workflows/formal-verify.yml"><img alt="Formal Verification" src="https://github.com/TheApathy/flux-engine/actions/workflows/formal-verify.yml/badge.svg"></a>
  <a href="https://github.com/TheApathy/flux-engine/actions/workflows/release.yml"><img alt="Release" src="https://github.com/TheApathy/flux-engine/actions/workflows/release.yml/badge.svg"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/TheApathy/flux-engine"><img alt="OpenSSF Scorecard" src="https://api.scorecard.dev/projects/github.com/TheApathy/flux-engine/badge"></a>
  <a href="LICENSE"><img alt="License: AGPL-3.0-only" src="https://img.shields.io/badge/license-AGPL--3.0--only-blue?style=flat-square"></a>
</p>

<p align="center">
  <a href="#qwen4-35b-a3b"><img src="assets/qwen4-35b-gb10-hero.png" alt="Flux Engine V1.3.0 — Qwen4-35B-A3B on one NVIDIA DGX Spark (GB10): 85.35% GPQA-Diamond (+7.07 pp, Physics 95.35%), 97.27% GSM8K, 81.40% MMLU-Pro, 16,425 tok/s NVFP4 16K cold prefill (0.99 s), 936.7 tok/s C=16 DFlash2 Code / 756.5 tok/s C=32 Native-MTP, 203.8 tok/s DFlash2 peak, 12.04 s boot, D4S4 5.07 GiB PLE, and TP=1..8 natural KV scaling" width="880" /></a>
</p>

---

## Overview

**Flux Engine** (`v1.3.4`, `AGPL-3.0-only`) is an independently maintained Rust + CUDA/PTX LLM inference engine built on [`MonumentalSystems/atlas`](https://github.com/MonumentalSystems/atlas) and [`Avarok-Cybersecurity/atlas`](https://github.com/Avarok-Cybersecurity/atlas) via [`TheApathy/apathy-atlas`](https://github.com/TheApathy/apathy-atlas).

- **Native Rust + Blackwell CUDA/PTX + Typed Multi-Backend Kernels:** Single native inference binary (`flux-server` has zero Python runtime dependency; optional container launcher `flux-autodetect`, PLE repackers, and benchmark harnesses use Python 3). Compiles target-specific kernels with static dispatch and compile-time `KernelSignature` validation for **GB10 (`sm_121a`, 128 GB UMA)**, discrete **SM120** (RTX 50-series / RTX PRO 5000 & 6000), Phase-A **SM103**, **Apple Silicon Metal 4** (sparse residency + thermal guard), and **Slang** (`Vulkan` SPIR-V & `WebGPU` WGSL).
- **Drop-In Serving, Zero-Decode Decisions & Operations:** OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), zero-decode single-prefill-pass calibrated rubrics (`/v1/decisions`, `/v1/systemone` with `choice`/`noul`/`score`), Ollama model-discovery (`/api/tags`, `/api/show`), and `@theapathy/flux-pi-extension` (`clients/flux-pi-extension/`) — with SSE streaming, continuous batching, lossless greedy & Gumbel-Max speculative verification (`MTP` / `DFlash2` + `Weaver` `M<=16` dynamic tree verify on BF16 KV), `D4S4` `2.125 bpw` PLE compression (`5.07 GiB` resident), Hadamard-64 QTIP (`k2`/`k3`/`k4` trellis + KL bit-budget allocator) and tiered 1-bit/BF16 LM-head acceleration (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`), CUDA VMM on-demand `SparseGpuBuffer` KV pools + host-RAM KV spill tier (`ATLAS_KV_HOST_TIER_GB`), `ATLAS_TP_FP8_WIRE=1` FP8 TP all-reduce, `BlockAttnRes` depth-wise residuals, radix prefix caching, structured JSON/EBNF output (`xgrammar`), native `flux-bench card` ANSI/PNG card rendering, Prometheus `/metrics`, Ratatui TUI, and Web UI.
- **Multi-Model Coverage & Native Co-Residency:** Supports `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Looped-Qwen3.8-Flash-Next` (`LoopCD`), `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `DeepSeek-V4.1`, `GLM-5.3-Flash`, `Gemma-4`, `Qwen3.6-35B-A3B`, `Qwen3.5`, `Mistral-Small-4`, `MiniMax-M2.7`, and `Nemotron-3` ([`docs/compatibility/model-matrix.yaml`](docs/compatibility/model-matrix.yaml)) — and natively co-hosts **2+ models behind one HTTP port** (`flux-cli serve --models-config <TOML>` / `--co-model`) with process-isolated workers, full per-model fast paths, selective live `load`/`offload`, and Z3-proved UMA admission ([`docs/MULTI_MODEL.md`](docs/MULTI_MODEL.md)).
- **Formally Checked & Signed Supply Chain:** 19 Z3 SMT symbolic model proofs (UNSAT), a 99,596-state Python TLA+-style BFS scheduler model checker, a CI zero-spill PTX/SASS gate on 28 flagship kernels (`21 sm_121a` + `7 sm_120a`), SSH-signed commits/tags, SLSA Build L3 provenance on source releases, keyless Cosign + Rekor & GitHub Artifact Attestations on GHCR containers, and deterministic SPDX 2.3 SBOMs ([`SIGNING.md`](SIGNING.md)).

## Documentation & Navigation

| Area | Links |
|---|---|
| **Docs & API** | [Documentation Site](https://theapathy.github.io/flux-engine/) · [OpenAPI Explorer](https://theapathy.github.io/flux-engine/api-explorer/) · [`SUPPORTED_FORMATS_AND_QUANTS.md`](docs/SUPPORTED_FORMATS_AND_QUANTS.md) · [`GETTING_STARTED.md`](docs/GETTING_STARTED.md) · [`MULTI_MODEL.md`](docs/MULTI_MODEL.md) · [`FLAGS.md`](docs/FLAGS.md) · [`docs/API.md`](docs/API.md) |
| **Serve & Deploy** | [Quick Start](#serve-it-now) · [Build from Source](#or-build-from-source) · [`deploy/` (systemd, K8s, Grafana)](deploy/README.md) · [`docs/clients/` (Claude Code, Codex, OpenCode)](docs/clients/README.md) |
| **Benchmarks & Specs** | [Profile Tables](#why-the-defaults-are-baked-in) · [`repro-kit/`](repro-kit/README.md) · [`BENCHMARK_VERIFICATION.md`](docs/verification/BENCHMARK_VERIFICATION.md) · [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/KERNEL-PROFILE.md`](docs/KERNEL-PROFILE.md) |
| **Engineering & Security** | [`AGENTS.md`](AGENTS.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SIGNING.md`](SIGNING.md) · [`.github/SECURITY.md`](.github/SECURITY.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CREDITS.md`](CREDITS.md) |

## Qualified Performance (`v1.3.4` — `GB10` & Discrete `SM120`)

| Hardware / Model | Measured Result | Verification |
|---|---|---|
| **GB10 (`sm_121a`) · `Qwen4-35B-A3B`** (`35B` / `3B` active, `NVFP4-Hybrid` · `FP8` · `BF16` · `QTIP`) — `v1.3.4` | **SparkModelBench `tp1-128gb` `#1` (`97.5`)** · **15,821 tok/s** `16K` cold prefill (`1.02 s`, `NVFP4 + DFlash2`; **16,069–16,425** w/o `DFlash2`, `0.99 s`) · **12,371** @ `128K` (**12,530–13,056** w/o `DFlash2`) · **12,165** pf / **101.8 tok/s** dec @ `136.6K` Estonia · **203.8 tok/s** `DFlash2` peak (`218.1 → 936.7` `sparkDash` Code `C=1..16`, `140.9 / 147.5–153.5` `--coding-peak`) · **756.5 tok/s** `C=32` Native-MTP · **12.04–12.18 s** `spark` boot (`5.35 s` slab load) · Natural `TP=1..8` KV scaling (`2.10M → 16.78M` BF16 / `33.55M` NVFP4 @ `6× Spark`) | Merged SparkModelBench `#1` (`qwen4-35b-a3b-theapathy-flux-v133`) · **85.35%** GPQA-Diamond (`169/198`, **`+7.07 pp`**, Physics **95.35%**; **78.28%** @ `T=0`) · **97.27%** GSM8K (`1,283/1,319` @ `T=0`, **96.21%** @ `T=1.0`) · **81.40%** MMLU-Pro (`814/1,000`) · **5/5 PASS** `136.6K` Estonia (`0` decoys, `0` trunc); linear `BF16 → FP8 → NVFP4` prefill **6,334 → 12,008 → 15,821 / 16,425 tok/s**; see [Qwen4-35B-A3B](#qwen4-35b-a3b) |
| **GB10 (`sm_121a`) · `Qwen3.8-27B-NVFP4`** (dense hybrid + `DFlash2`, `v1.3.4`) | **SparkModelBench `tp1-128gb` `#1` (`91.3`)** · Cold prefill **1,986** (`4K`) / **1,781** (`8K`) / **1,549** (`16K`) / **1,210 tok/s** (`32K`) · **81.1 tok/s** (`DFlash2` arith) · **64.0** (`DFlash γ=15`, `BF16` KV) · **172.6** (`C=8` hoisted) | Merged SparkModelBench `#1` (`qwen38-27b-theapathy-flux-v133`) · `ATLAS_TENSOR_FP8_LOGPROBS_ONLY=1` NLL **`1.36119 / 0.62748` (`0.94649` overall)**, `0` non-finite across `55,671` tokens · Zero-flag built-in recipe (`qwen3.8-27b-dflash2-v133-local.yaml`) + `ATLAS_DENSE_FFN_QTIP_DIR` sidecar support |
| **GB10 (`sm_121a`) · `Qwen3.8-Flash-Next-NVFP4`** (`125B + 51B` PLE, `6B` active) — Prefill & QTIP | **6,501 tok/s** (`16K` peak) · **6,359** (`32K`) · **5,937** (`128K`) · **5,525** (`255K`) · **12,056** warm 8K cache · Full `H=2560` tiered 1-bit/BF16 LM-head + `48L/E=512/K=10` QTIP MoE support (`v1.3.4`) | Zero-flag built-in recipe (`qwen3.8-flash-next-v133-local.yaml`) · `w16384` default (peak prefill uses local `fi_gdn` AOT); interactive `w4096` delivers **4,991–5,448 tok/s** (`>= 9.7 GiB` free UMA) |
| **GB10 (`sm_121a`) · `Qwen3.8-Flash-Next-NVFP4`** — Speculative Decode | **91.3 tok/s** (`K=5` MTP code) · **113.4** (`DFlash2 W=8` arith, **89.1** code, **86.1** math) · **43.1** (`K=1` oracle) · **580.7** (`C=8` `K=5`) | `0` greedy token divergence vs `K=1` (BF16 KV); **97.27%** GSM8K (`1,283/1,319`, plain `K=1`); **5/5 PASS** `262K` & `136.5K` needle |
| **SM120 (`1× RTX PRO 6000 WS`, `600 W`) · `Qwen3.8-Flash-Next-NVFP4`** | **30,869** srv / **30,102** cli `16K` W4A8 (**34,308** opt-in W4A4) · **661** `C=1` arith (**678** opt-in NVFP4 `lm_head`; **370** code) · **3,406** `C=64` steady (**2,024** wall; **3,687** `C=16` arith wall) | **`1M` YaRN4: 3/3 PASS** (`1,011,019` tok in `82.1 s`, `12,319 tok/s`); `1.46M–2.30M` NVFP4 KV pool (peak prefill uses local `fi_gdn` AOT) |
| **SM120 (`1× RTX PRO 6000 WS`, `600 W`) · `Qwen3.8-27B-NVFP4`** | **16,248** srv / **15,727** cli `8K` prefill · **497.1** `C=1` arith (**300.0** code) · **1,073.8** `C=8` arith wall (**711.4** mixed) · **1,974.8** `C=64` plain steady (**1,479.8** wall) | `C=1` edit **312.3**; `C=64` plain steady at `454 W` · [full profile tables](#why-the-defaults-are-baked-in) |

Rows below the `Qwen4-35B-A3B` row are `v1.0.3` measurements, kept for reference.

<a id="qwen4-35b-a3b"></a>

## Flagship: `Qwen4-35B-A3B` on One DGX Spark (`v1.3.0`)

Measured end-to-end over HTTP (`lil-bench v0.7.9`, cold, prefix cache off) on **`1× NVIDIA DGX Spark`** (`GB10`, `sm_121a`, 128 GiB LPDDR5X @ 273 GB/s). `Qwen4-35B-A3B` has 40 layers (30 Gated-DeltaNet linear-attention + 10 QSA full-attention, `H=2048`, 256 routed experts top-8 + shared expert, hyper-connections, PLE n-gram table, built-in MTP). The same checkpoint family runs at all three precisions, and prefill scales roughly linearly with weight width:

| Precision | Launch | 16K Cold Prefill (`tok/s`) | vs `BF16` | `lil-bench --coding-peak` (5× 2K, mean / peak `tok/s`) | `spark` / E2E Boot |
|---|---|---:|---:|---:|---:|
| **`BF16`** (16-bit Tensor-Core prefill + genuine `BF16` GDN/Attn/Router/LM-head `Native-MTP` verify) | `FLUX_PRECISION=bf16` on the 56 GiB 33-shard checkpoint | **6,334** (`2.56 s` TTFT) | `1.00×` | **70.5 / 72.5** (`60.1` `0..64K` mean) | **24.21 s** (`24.66 s`) |
| **`FP8`** + `DFlash2` (56 GiB, 33 shards) | `Qwen/Qwen4-35B-A3B-FP8` (default tier) | **12,008** (`1.35 s` TTFT) | `1.90×` | **133.5 / 137.1–143.6** (`72.6` `0..64K` mean) | **15.71 s** (`16.38 s`) |
| **`NVFP4`** + `DFlash2` / `NVFP4` (43 GiB) | `Qwen4-35B-A3B-NVFP4` (ModelOpt) | **15,821** (`1.02 s`, `DFlash2`) / **16,069–16,425** (`0.99 s` peak) | `2.50×–2.59×` | **140.9 / 147.5–153.5** (`77.4` `0..128K` mean) | **12.04–12.18 s** (`12.55 s`) |

- **Cold prefill sweep (`4K → 128K`, `lil-bench v0.7.9`):**
  - `NVFP4 + DFlash2`: **12,744** (`4K`) · **14,903** (`8K`) · **15,821** (`16K`) · **14,969** (`32K`) · **14,093** (`64K`) · **12,371 tok/s** (`128K`); without `DFlash2`: **13,409** (`4K`) · **15,265** (`8K`) · **16,069–16,425** (`16K`, `0.99 s`) · **15,239** (`32K`) · **14,292** (`64K`) · **12,530–13,056 tok/s** (`128K`). `16K` needle PASS (`3.11 s` E2E).
  - `FP8 + DFlash2`: **10,335** (`4K`) · **11,417** (`8K`) · **12,008** (`16K`) · **11,561** (`32K`) · **11,090 tok/s** (`64K`).
  - `BF16` (`FLUX_PRECISION=bf16`, pure 16-bit GDN/Attn/Router/LM-head `Native-MTP` verify): **5,982** (`4K`) · **6,190** (`8K`) · **6,334** (`16K`, `2.56 s`) · **6,276** (`32K`) · **6,142 tok/s** (`64K`); sustained `0..64K` decode **53.8–63.4 tok/s** (**60.1** mean); `16K` needle PASS (`6.47 s` E2E).
- **Auto-paired `DFlash2` decode & batched `C=1..16`** (`Qwen4LayerAttnHc` + TC ring capture + Gumbel sampling + adaptive `GammaDownshift`): `C=1` **154.5** (`ON`) / **155.2** (`OFF`) / **203.8 tok/s** peak (`77.4 tok/s` mean sustained filler across `0..128K`, SGLang: `136.7 / 136.9 / 183.7`); on `sparkDash 1.8.6 DecodeBench` (`400` tok, `T=0`, `thinking=off`), **`NVFP4 + DFlash2` reaches `218.1` (`C=1`) · `338.1` (`C=2`) · `477.7` (`C=4`) · `678.6` (`C=8`) · `936.7 tok/s` (`C=16`) on `Code`** and **`95.7` (`C=1`) · `193.2` (`C=2`) · `277.2` (`C=4`) · `417.7` (`C=8`) · `635.4 tok/s` (`C=16`) on `Prose`** (vs SGLang + `DFlash2` `181.9 / 318.7 / 531.9` `Code` and `79.4 / 125.8 / 199.2` `Prose`); on `lil-bench` sustained filler: **61.4** (`C=1`) · **151.3** (`C=2`) · **212.5** (`C=4`) · **325.4** (`C=8`) · **523.9 tok/s** (`C=16`, `279.9 steps/s`) at `ctx=0`, and **52.2** (`C=1`) · **124.2** (`C=2`) · **197.0** (`C=4`) · **281.5** (`C=8`) · **421.3 tok/s** (`C=16`, `197.6 steps/s`) at `ctx=8192`.
- **Native-MTP concurrency (`C=1..32`) & natural `TP=1..8` / `PP=1..8` KV pool scaling**, cross-sequence batched verify with CUDA graphs: **756.5 tok/s** at `C=32` (`ctx=0`) and **557.7 tok/s** at `ctx=8k`, `8.72×` over `C=1`. Physics-based `calculate_uma_kv_budget()` scales the KV pool continuously from live `MemAvailable` and topology (`FLUX_KV_POOL_UNCAPPED=1`): up to **`2.10M` BF16 / `4.19M` NVFP4** tokens on `1×` headless Spark (`786,960` on shared co-tenant UMA), **`5.24M`** (`2×`), **`8.39M`** (`4×`), **`12.58M` (`TP=6`) / `16.78M` (`PP=6`) BF16 (`33.55M` NVFP4)** on `6×` Spark (`FLUX_MODE=6x-spark`), and **`16.78M` (`TP=8`) / `25.17M` (`PP=8`) BF16 (`50.33M` NVFP4)** on `8×` Spark (`FLUX_MODE=8x-spark`).
- **Full-split accuracy (`FLUX_MODE=accuracy` QAD + `T=0` greedy) & `136.6K` long-context certification (`lil-bench v0.7.9`, `BF16` KV, `0` truncations / `0` errors across all suites):**
  - **GPQA-Diamond (`FLUX_MODE=accuracy` + `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`, `T=1.0, top_p=0.95, top_k=20`, `C=32` Native-MTP):** **85.35%** (`169 / 198`, **`+7.07 pp` / `+14` items** over `T=0` RTN `78.28%` [`155/198`], Wilson 95% CI `79.76%–89.60%`; **`Physics` `95.35%`** [`82/86`], **`Chemistry` `79.57%`** [`74/93`], **`Biology` `68.42%`** [`13/19`], `0` `hit_max_tokens`, `1,203.5` median completion tok). Keeps exact `16-bit BF16` target `lm_head.weight` (`ATLAS_QWEN4_TARGET_LMHEAD_MODE=bf16`, `0` extra VRAM) + `MXFP8` dense/router projections + `local_hessian` ModelOpt MoE scales + lossless Gumbel speculative verify.
  - **GSM8K** (`1,319` items, `C=32` Native-MTP): **97.27%** (`1,283 / 1,319`, CI `96.24%–98.02%`, `653.0 tok/s` wall-clock in `9m 02s` @ `T=0`) and **96.21%** (`1,269 / 1,319`, `0` truncations @ single-sample `T=1.0, top_p=0.95, top_k=20`).
  - **MMLU-Pro** (`1,000` stratified 10-option items, `C=32` Native-MTP, `T=0`): **81.40%** (`814 / 1,000`, CI `78.87%–83.69%`; `math` **93.8%**, `biology` **93.3%**, `CS` **91.2%**, `physics` **89.8%**, `business` **89.4%**).
  - **Estonia `136.6K` 6-hop chain** (`5` runs, `136,554` prompt tokens, `Latvia` decoy, `C=1` `DFlash2`): **5/5 PASS (100.0%)**, `0` decoys, **12,165 tok/s** cold prefill (`11.23 s` scout / `10.99 s` avg TTFT) and **101.8 tok/s** per-request decode (`100.4` agg, `36.2 s` avg E2E).
- **Coalesced `cuMemcpyBatchAsync_v2` cold & warm boot:** Collapsing ~61k–64k per-tensor `cuMemcpyHtoDAsync` calls + restoring the 36-slot zero-copy ring (`AllocAheadPool` opt-in via `ATLAS_FAST_LOAD_ALLOC_AHEAD=1`) loads all 7 `NVFP4` shards (`42.49 GB`, `124,417` tensors) in **5.35 s** (`Shards 1–3` with `124,288` tensors in **2.20 s**), for **12.04–12.18 s** `spark` boot (**12.55 s** E2E, `39.7 GiB` `MemAvailable`, warm **12.29 s**); `FP8` boots in **15.71 s** (`16.38 s` E2E) and `BF16` with resident 16-bit decode arms in **24.21 s** (`24.66 s` E2E).

<p align="center">
  <img src="assets/qwen4-35b-gb10-benchmarks.svg" alt="Qwen4-35B-A3B on one NVIDIA GB10: BF16 / FP8 / NVFP4 cold prefill from 4K to 128K, DFlash2 and coding-peak decode, C=32 Native-MTP / C=16 DFlash2 concurrency, 85.35% GPQA-Diamond accuracy, and cold boot (v1.3.0)" width="880" />
</p>

```bash
# 1. Qwen4-35B-A3B on GB10: auto-detects NVFP4-Hybrid / NVFP4 / FP8 and auto-pairs DFlash2
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  -e FLUX_MODEL=/models/Qwen4-35B-A3B-NVFP4-Hybrid \
  -e FLUX_DRAFT_MODEL=/models/Qwen4-35B-A3B-DFlash2 \
  ghcr.io/theapathy/flux-engine:v1.3.4-gb10

# 2. Certified 85.35% GPQA-Diamond High-Accuracy Serving (BF16 LM-head + MXFP8 routers/QSA, C=32 MTP)
docker run -d --name flux-qad --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  -e FLUX_MODEL=/models/Qwen4-35B-A3B-NVFP4-Hybrid \
  -e FLUX_DRAFT_MODEL=none \
  -e FLUX_MODE=accuracy \
  -e FLUX_CONCURRENCY=32 \
  ghcr.io/theapathy/flux-engine:v1.3.4-gb10
docker exec -it flux-qad lil-bench accuracy gpqa-diamond --speedrun --accuracy-sampling

# 3. BF16 upper-bound compute tier on the same host (FP8 checkpoint, 16-bit Tensor Cores)
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  -e FLUX_MODEL=/models/Qwen4-35B-A3B-FP8 \
  -e FLUX_PRECISION=bf16 \
  ghcr.io/theapathy/flux-engine:v1.3.4-gb10
```

<a id="serve-it-now"></a>

## Quick Start (Serve It Now)

### 1. Run with Docker (GHCR)

Mount your local models directory at `/models` — the entrypoint auto-detects the checkpoint architecture, quantization config, PLE shards, vision towers, and companion `DFlash2`/`MTP` drafters. Official signed multi-arch images (`:v1.3.4` / `:latest`) resolve automatically to **GB10 (`linux/arm64`, `:v1.3.4-gb10`)** and **SM120 (`linux/amd64`, `:v1.3.4-sm120`)**, with statically compiled FlashInfer FA2 prefill and tuned deterministic recipes built in. *(Pure-source GHCR builds fall back cleanly to the native CUDA GDN prefill path; for peak FlashInfer GDN AOT prefill throughput, see [`crates/spark-model/csrc/fi_gdn/NOTICE`](crates/spark-model/csrc/fi_gdn/NOTICE).)*

```bash
# NVIDIA GB10 / DGX Spark (linux/arm64) — auto-detects model & recipe under /models
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  ghcr.io/theapathy/flux-engine:v1.3.4-gb10

# Discrete Blackwell SM120 (RTX 5090 / RTX PRO 6000, linux/amd64)
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  ghcr.io/theapathy/flux-engine:v1.3.4-sm120
```

Verify the running server:

```bash
curl -sf http://127.0.0.1:8899/health
curl -sf http://127.0.0.1:8899/v1/models
```

<details>
<summary><b>More Docker examples</b> (high concurrency, selecting a checkpoint, <code>list-models</code>, optional <code>io_uring</code>)</summary>

```bash
# High-concurrency C=16 serving (auto-attaches companion DFlash2 if present under /models)
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  -e FLUX_CONCURRENCY=16 \
  ghcr.io/theapathy/flux-engine:v1.3.0-gb10

# Serve a specific checkpoint with an explicit companion drafter
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  -e FLUX_MODEL=/models/Qwen3.8-27B-NVFP4 \
  -e FLUX_DRAFT_MODEL=/models/Qwen3.8-27B-DFlash2 \
  -e FLUX_MODE=auto \
  ghcr.io/theapathy/flux-engine:gb10

# Scan all local checkpoints under /models without launching a server
docker run --rm --gpus all -v "$MODELS_ROOT:/models:ro" \
  ghcr.io/theapathy/flux-engine:gb10 list-models /models
```

> **Optional `io_uring` for NVMe PLE offload:** Docker's default seccomp profile works out of the box (`ple_offload.rs` falls back to `pread64`). To enable kernel `io_uring` async DMA for `Qwen3.8-Flash-Next` NVMe PLE shards, pass `--security-opt seccomp=unconfined` or a custom seccomp profile allowing `io_uring_setup` / `io_uring_enter`.
>
> **One-time PLE offload preparation for `JMNI-Labs/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid`:** Upstream Flash-Next checkpoints ship with resident `ple_embed_tokens` (~99 GiB full checkpoint on disk, of which ~25 GiB is PLE). On single `96 GB` SM120 or `128 GB` GB10 hosts, materialize the `ple-offload/` NVFP4 passthrough shards in `<45 s` once before first serve:
> ```bash
> docker run --rm -v "$MODELS_ROOT:/models" --entrypoint /usr/local/bin/repack-ple \
>   ghcr.io/theapathy/flux-engine:v1.3.0 --mode offload --source /models/Qwen3.8-Flash-Next-NVFP4
> ```
> To eliminate cloud/loopback disk IOPS during prefill on discrete SM120 hosts, pass `--shm-size=32g -e FLUX_PLE_RAM_STAGE=1` to stage `ple-offload/` into `/dev/shm`.

</details>

<details>
<summary><b>Container environment variables</b> (<code>FLUX_*</code> reference — 23 options)</summary>

| Environment Variable | Default | Purpose |
|---|---|---|
| `FLUX_MODEL` | *(auto-discovered in `/models`)* | Path to local model checkpoint directory inside the container |
| `FLUX_MODE` | `auto` | Operating profile: `auto`, `max-prefill` (`w16384`), `interactive` (`w4096`), `fast-prefill` (`fast`), `decode` (`lossless-decode`), `accuracy` (`high-accuracy` / `qad`), `long-context` (`136k`), `agent`, `256k`, `1m-nvfp4`, `6x-spark` (`tp6`/`pp6`), `8x-spark` (`tp8`/`pp8`), `exact` (`exact-reference`) |
| `FLUX_HOST` | `0.0.0.0` *(container)* / `127.0.0.1` *(raw binary)* | Bind address inside container namespace (pair with `-p 127.0.0.1:8899:8899` on host) |
| `FLUX_PORT` | `8899` *(container)* / `8888` *(raw binary)* | HTTP listening port (`/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/health`) |
| `FLUX_CONCURRENCY` | `1` | Target concurrent request slots (`1..128`; auto-sizes shared KV pool & batched speculation) |
| `FLUX_MAX_SEQ_LEN` | Model/mode-dependent (`36864`–`262144`; `1048576` in `1m-nvfp4`; image sentinel `131072`) | Maximum context length in tokens (`--max-seq-len`) |
| `FLUX_KV_CACHE_DTYPE` | unset *(auto-selected: `bf16`, `nvfp4`, or `fp8` by model/mode)* | KV cache precision (`bf16` required for lossless greedy speculative verification; also supports `fp8`, `nvfp4`, `turbo4`, `turbo3`, `turbo8`, `fp8k_turbo4v`) |
| `FLUX_GPU_MEMORY_UTILIZATION` | `0.85` (GB10 Flash-Next) / `0.78` (GB10 Gemma-4) / `0.55` (other GB10) / `0.90`–`0.92` (discrete) | Safe GPU/UMA memory fraction (`--gpu-memory-utilization`) |
| `FLUX_DRAFT_MODEL` | *(optional; built-in `mtp.*` used by default)* | Path to companion `DFlash` or external `MTP` drafter directory |
| `FLUX_GAMMA` | `auto` (`4` for MTP `K=5`, `block_size - 1` for DFlash) | Speculative draft tokens per step (`gamma`) |
| `FLUX_DFLASH_LOOKUP` | `off` | Opt-in lossless context-lookup drafting on top of DFlash (27B): `sam` or `retrieval` |
| `FLUX_DISABLE_SPECULATION` | `0` *(unset)* | Set to `1` to disable all speculative decoding (`FLUX_DRAFT_MODEL=none` disables external sidecars) |
| `FLUX_THINKING` | unset (`MODEL.toml` default) | Default `<think>` reasoning traces (`on`, `off`, or unset) |
| `FLUX_THINKING_BUDGET` | `MODEL.toml` profile (`262144`) | Optional server-ceiling override for reasoning tokens |
| `FLUX_CPU_AFFINITY` | unset (`5-9,15-19` in multi-Spark cluster recipes) | CPU core pinning mask applied via `os.sched_setaffinity` |
| `FLUX_PLE_RAM_STAGE` | `0` *(opt-in)* | Stage `ple-offload/` shards into `/dev/shm` `tmpfs` (`--shm-size=32g` required) |
| `FLUX_PLE_RAM_DIR` | `/dev/shm/flux-ple-offload` | Base `tmpfs` directory for `--ple-ram` / `FLUX_PLE_RAM_STAGE=1` |
| `FLUX_PRECISION` | unset *(checkpoint quantization)* | `bf16` selects the 16-bit BF16 upper-bound compute tier (`Qwen4-35B-A3B`), with no FP8/FP4 activation quantization |
| `FLUX_LOOP_ADAPTER` | unset | `Looped-Qwen3.8-Flash-Next` v3 adapter directory or `.safetensors` (`--loop-adapter`) |
| `FLUX_LOOP_PASSES` | adapter `num_passes` | Latent core passes `T` (`--loop-passes`, `1..=num_passes`) |
| `FLUX_LOOP_CD_WEIGHT` | adapter `loop_cd_omega` | `LoopCD` contrast weight `ω` (`--loop-cd-weight`; `0` disables, `> 0` requires `T >= 2`) |
| `FLUX_DFLASH_WEAVER_TREE` | `0` *(opt-in)* | Enable `Weaver` dynamic multi-branch `M<=16` `DFlash2` token-tree speculation & lossless Gumbel-Max / greedy tree verification (`ATLAS_DFLASH_TREE_BUDGET=1..16`) |
| `FLUX_KV_VMM_SPARSE` | `0` *(opt-in)* | Back the shared KV pool with CUDA Driver VMM (`cuMemAddressReserve` + `cuMemMap`, e.g. `1` or `256M`) so physical pages commit on demand |

See [`FLAGS.md`](docs/FLAGS.md), [`docs/CONTAINER_GUIDE.md`](docs/CONTAINER_GUIDE.md), and [`docs/OPERATOR-GUIDE.md`](docs/OPERATOR-GUIDE.md) for the complete CLI and environment reference.

</details>

### 2. Verify Throughput & Determinism

```bash
git clone https://github.com/TheApathy/flux-engine.git
python3 flux-engine/bench/qwen38-flash-next-gb10/lil_decode_bench.py \
  --endpoint http://127.0.0.1:8899/v1/chat/completions \
  --output /tmp/flash_next_probe.json --repetitions 3 --max-tokens 256
```

On a single GB10 (`sm_121a`), single-stream `K=5` decode reaches **62.6–91.3 tok/s** on code/repetition prompts, **50.6–66.2 tok/s** on prose/chat, **53.0–55.3 tok/s** at `8K–64K`, **46.1 tok/s** at `128K`, and **41.8 tok/s** at `255K–262K` — with `deterministic: true` (`3×256` bit-identical raw logits) and identical `stable_output_sha256` across repetitions. For the full `8K–128K` prefill and lossless `K=5` sweep:

```bash
docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 \
  -v "$PWD/results:/results" \
  -v "$MODELS_ROOT:/models:ro" \
  ghcr.io/theapathy/flux-engine:v1.3.0-gb10 \
  bench run \
    --config /opt/flux/repro-kit/benchmark-config.yaml \
    --output /results/results.json
```

<a id="why-the-defaults-are-baked-in"></a>

### Why the defaults are baked in

The tuned `FLUX_*` / `ATLAS_*` profile variables in [`recipes/`](recipes/) are
load-bearing. Measured on the same single GB10 (`sm_121a`) across operating
profiles (`v1.0.x` / `v0.9.15` vs `v0.9.12-6k-stable` baseline):

> **Which mode to run:** `FLUX_MODE=auto` (default) selects `flux-nextgen-max-prefill-decode.env` (`262,144`-token capacity with `w16384` chunking; the legacy `v9` `flux-v9-max-prefill.env` defaults to `135,168`-token context). Select `--mode 256k` when you explicitly want the native-`262K` **BF16 QSA correctness profile** (BF16 QSA Q/K/V prefill operands, QSA verify rows `0`): it costs **~5% prefill** against FP8 QSA at `16K`–`128K` and ~`15%` at `8K` (measured A/B on GB10), and the launcher logs one `INFO` line when it engages.

| Operating Profile (`--mode` / Recipe) | 8K Prefill | 16K Prefill | 32K / 64K Prefill | 128K / 255K Prefill | Decode (`tok/s`) | Free UMA Floor |
|---|---:|---:|---:|---:|---:|---:|
| **`v1.0.3` (`flux-nextgen-max-prefill-decode.env`, `w16384` default)** | **5,994** (`12,056` warm cache) | **6,501** *(peak cold)* | **6,359** @ 32K / **6,224** @ 64K | **5,937** @ 128K / **5,525** @ 255K | **91.26** (`K=5` code) · **87.72** (`code_400`) · **113.4** (`DFlash2` arith) · **89.07** (`DFlash2` code, **86.08** math) · **66.20** (prose) · **53.03** @ 64K · **46.1** @ 128K · **41.8** @ 262K (greedy `0-ULP` vs `K=1`) | `>= 7,429 MiB` |
| **`v9-w4096` (`flux-v9-w4096-interactive.env`, `w4096`)** | **5,448** (`5,450` pk) | **5,327** (`5,341` pk) | **5,295** @ 32K / **5,158** @ 64K | **5,063** @ 128K / **4,991** @ 255K | **91.26** (code) · **87.72** (code-400) · **63.98** (chat) · **62.59** (mixed code) | **`>= 9,890 MiB`** |
| **Native Concurrency (`C=2..8` batched `K=5`, `C=1..16` `DFlash2`)** | — | — | — | — | `C=2..5`: **173.6 / 258.2 / 340.5 / 420.3** (`code`) · **121.9 / 181.9 / 241.7 / 295.7** (`prose`) · `C=8`: **580.7** (`K=5`) · `DFlash2 C=16`: **234.5** | `>= 9,500 MiB` |
| **Native `262K` (`--mode 256k`, `262,144` tokens; BF16 correctness profile)** | — | — | — | **5,525** (`5/5` needles `1%..99%`) | **41.8** @ 255K/262K · **46.1** @ 128K (`100%` parity) | **`>= 11,452 MiB`** |
| **`v0.9.12-6k-stable` (historical baseline, `w16384`)** | 5,830.2 | 6,082.2 | 5,969.6 @ 32K / 5,828.3 @ 64K | 5,694.4 @ 128K | 56.5 (`57.4` peak) | `7,072 – 8,450 MiB` |
| **`estonia-136k` (`flux-estonia-136k.env`, `136,576` tok)** | — | — | — | **5,400.4** (`25.29 s` TTFT) | **43.8** avg / **48.2** peak cli (**48.6** peak srv, `5/5 PASS`) | **8,412 – 8,431 MiB** |
| **`exact-reference` (`flux-exact-reference.env`, `K=1` oracle)** | 3,420 | 3,390 | 3,350 | — | **43.06** @ `C=1` *(up from 33.5)* · **85.5** @ `C=8` native batched QSA | `8,800+ MiB` |
| **Untuned baseline (unoptimized default kernels)** | ~1,480 | ~1,410 | ~1,320 | OOM / watchdog | ~18.4 | `< 6,144 MiB` |

<p align="center">
  <img src="assets/prefill-curve.svg" alt="Qwen3.8-Flash-Next-NVFP4 Single-GB10 Prefill Throughput Curve (v1.0.3, 8K to 255K)" width="880" />
</p>

And on **`Qwen3.8-27B-NVFP4`** (`bench/qwen38-gb10/`, GB10 `sm_121a` — prefill **`1,773 tok/s`** @ `2K`, **`1,636 tok/s`** @ `8K`):

| Configuration | Decode (`tok/s`) |
|---|---:|
| **`z-lab/Qwen3.8-27B-DFlash2` (`--dflash-gamma 7`, `W=8`, arith / code-mixed)** | **81.1** (`arith`) / **58.0** (`code` / `1,500`-tok probe) |
| **`DFlash γ=15` (`FP8-KV`, lossy KV peak)** | **72.4** |
| **Qualified `DFlash γ=15` (`BF16-KV`, `5/5` bit-identical repeat determinism)** | **64.0** |
| **Hoisted Batched `DFlash2` (`C=2 / C=4 / C=8`)** | **76.2 / 79.3 / 172.6** |
| No speculation, tuned kernels (`BF16/FP8 KV` / `NVFP4 KV`) | **13.9** / **25.7** |
| Speculation on, **no tuning at all** | 8.8 |

<p align="center">
  <img src="assets/decode-comparison.svg" alt="Single-Stream GB10 Decode Throughput vs 273 GB/s LPDDR5x Bandwidth Ceiling (v1.0.3)" width="880" />
</p>

Every `FLUX_*` and `ATLAS_*` flag is documented in [`FLAGS.md`](docs/FLAGS.md),
[`bench/qwen38-flash-next-gb10/FLAGS.md`](bench/qwen38-flash-next-gb10/FLAGS.md),
and [`bench/qwen38-gb10/FLAGS.md`](bench/qwen38-gb10/FLAGS.md). To switch recipes
on the host, source [`scripts/flux_env_bridge.sh`](scripts/flux_env_bridge.sh)
(`source scripts/flux_env_bridge.sh --mode interactive-w4096`) or use the
self-verifying wrappers in [`bench/qwen38-flash-next-gb10/`](bench/qwen38-flash-next-gb10/).

### Checkpoint verification

Verify a local `Qwen3.8-Flash-Next-NVFP4-Offload` checkpoint directory against its SHA-256 manifest (`548` primary + `3` MTP files) before serving:

```bash
./repro-kit/flux-bench verify-manifest --models-dir "$MODELS_ROOT"
```

## Or build from source

Produces the same decode throughput from a clean checkout (for peak prefill parity, export `FLASHINFER_HOME` and optional locally source-built `fi_gdn` AOT objects per [`docs/SM120_SM103_BRINGUP.md`](docs/SM120_SM103_BRINGUP.md) and [`crates/spark-model/csrc/fi_gdn/NOTICE`](crates/spark-model/csrc/fi_gdn/NOTICE)):

```bash
git clone https://github.com/TheApathy/flux-engine.git
cd flux-engine

# nvcc must be ON PATH: cudarc's build script shells out to a bare
# `nvcc --version` and does NOT consult CUDA_HOME. A clean checkout has no
# cached build-script output, so this fails there even though it succeeds on a
# tree that has built before.
export PATH=/usr/local/cuda/bin:$PATH

# Build both Qwen3.8-Flash-Next and Qwen3.8-27B NVFP4 targets into flux-server:
FLUX_TARGET_MODEL='qwen3.8-flash-next,qwen3.8-27b' FLUX_TARGET_QUANT=nvfp4 \
  cargo build --release -p spark-server
```

Check the build log line, without `FLUX_TARGET_MODEL` (or `ATLAS_TARGET_MODEL`)
and `FLUX_TARGET_QUANT`, the build targets the default fallback and produces a
binary that will refuse `--kernel-target qwen3.8-flash-next`:

```text
atlas-kernels: compiled N kernels for target 0 (gb10, qwen3.8-flash-next, nvfp4)
```

Then serve directly with zero-config `spark serve <model>` (or with the self-verifying launcher below). On Blackwell/`Qwen4` hosts, `ATLAS_AUTO_PROFILE` is on by default — selecting tuned runtime defaults without ever overriding explicit user or recipe environment variables (`ATLAS_AUTO_PROFILE=0` disables). Use `spark doctor` for pre-flight hardware/checkpoint diagnostics and `spark bench` for quick throughput/latency checks; concurrent multimodal (`C>1`) vision requests drain-and-serialize automatically with configurable `ATLAS_VISION_MAX_SLOTS`:

```bash
# Zero-config native CLI (auto-profiled on Blackwell/Qwen4)
./target/release/spark doctor
./target/release/spark serve /path/to/Qwen4-35B-A3B-NVFP4-Hybrid
./target/release/spark bench --endpoint http://127.0.0.1:8888

# Same-weights Qwen4-35B-A3B recipe (same NVFP4-Hybrid weights for scoring and answers:
# BF16 dense spine + 8.50-bpw INT8 Block-32 LM head + exact W4A16 decode MoE + Q4-DSpark-16;
# slower than the v1.3.3 QTIP-split configuration; strict 12,288 MiB floor):
#   Built-in recipe ID: qwen4/qwen4-35b-a3b-same-weights-int8-dspark16-local
#   Operating env file: recipes/flux-qwen4-35b-same-weights-int8-dspark16.env
#
# Launcher mode selection (`repro-kit/flux-autodetect`):
#   - Unknown or unloadable `--mode` / `FLUX_MODE` values now exit with a clear error listing valid modes.
#   - `--mode qtip-dspark16` loads `flux-qwen4-35b-qtip-dspark16.env` and pairs `DSpark16` (missing QTIP
#     sidecar files fail fast before weights load, without silent fallback to `DFlash2`).
#   - `--mode ultra-prefill` resolves to its documented recipe (`flux-gb10-ultra-prefill.env`; on DGX
#     Spark GB10 `auto` already applies it, while other hardware now loads it instead of falling back to `auto`).

# Or launch with the self-verifying wrapper (uses built-in mtp.* directly; set MTP_DIR=/path/to/external-mtp to override):
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid \
  ./bench/qwen38-flash-next-gb10/serve.sh
```

## Test it

Run either the bundled standalone probes or the turnkey [**`local-inference-lab/llm-inference-bench`**](https://github.com/local-inference-lab/llm-inference-bench) (`v0.7.9`) suite via [`bench/llm-inference-bench/run-lil-bench.sh`](bench/llm-inference-bench/run-lil-bench.sh):

```bash
# 1. Turnkey local-inference-lab/llm-inference-bench profiles (auto-clones LIL if needed)
./bench/llm-inference-bench/run-lil-bench.sh matrix      # 0..128K context + sustained decode matrix
./bench/llm-inference-bench/run-lil-bench.sh prefill     # Standalone cold-prefill sweep (8K..128K)
./bench/llm-inference-bench/run-lil-bench.sh estonia     # 136,576-token 6-hop Estonia needle benchmark
./bench/llm-inference-bench/run-lil-bench.sh coding      # Burst C=1 decode throughput probe
./bench/llm-inference-bench/run-lil-bench.sh speedrun    # High-concurrency C=32 accuracy speedrun (GSM8K + MMLU-Pro + GPQA)
./bench/llm-inference-bench/run-lil-bench.sh gsm8k       # Full 1,319-item GSM8K accuracy benchmark
./bench/llm-inference-bench/run-lil-bench.sh mmlu-pro    # Stratified 1,000-item MMLU-Pro accuracy benchmark
./bench/llm-inference-bench/run-lil-bench.sh gpqa          # 198-item GPQA Diamond accuracy benchmark (T=0)
./bench/llm-inference-bench/run-lil-bench.sh gpqa-accuracy # 198-item GPQA Diamond Qwen4 model-card sampling (T=1.0, top_p=0.95)

# 2. Bundled zero-dependency K=5 lossless decode & 136.5K Estonia verifiers
python3 bench/qwen38-flash-next-gb10/lil_decode_bench.py \
  --endpoint http://127.0.0.1:8899/v1/chat/completions \
  --output /tmp/flash_next_probe.json --repetitions 3 --max-tokens 256

python3 bench/qwen38-flash-next-gb10/estonia_bench.py \
  --endpoint http://127.0.0.1:8899/v1/chat/completions \
  --output /tmp/estonia_136k.json --repetitions 5
```

<details>
<summary><b>Historical <code>v0.9.12</code> / <code>v0.9.15</code> GB10 parity receipts &amp; archived reference cards</b></summary>

Measured the same way across all three execution paths on GB10 (`sm_121a`, historical `v0.9.12-6k-stable` container-vs-source-vs-host parity receipt — `<= 0.12%` variance across build paths):

| Path | 16K Prefill (`tok/s`) | `K=5` Decode (`tok/s`) | 136.5K Estonia |
|---|---:|---:|---:|
| Published container (`ghcr.io/theapathy/flux-engine:gb10`) | 6,076.7 | 56.5 | 5/5 PASS (`5,400.4` prefill / `48.2` peak cli) |
| Clean checkout, cold build from source | 6,074.8 | 56.5 | 5/5 PASS (`5,400.4` prefill / `48.2` peak cli) |
| Host, prebuilt pinned binary | 6,082.2 | 56.5 | 5/5 PASS (`5,400.4` prefill / `48.2` peak cli) |

All three produce byte-identical greedy token sequences (`dbba921ce205` at 8K,
`0695b563acde` at 16K/64K, `e47125968b3b` at 32K, `c51cdffb6e38` at 128K) and
match `K=1` non-speculative greedy decode **2,560 / 2,560 tokens bit-for-bit**.

*Historical `v0.9.15` Plain `K=1` vs Native-MTP `K=5` parity campaign cards on single GB10 (superseded by the `v1.0.3` GB10 & SM120 cards below):*

<p align="center">
  <img src="assets/flux-v0915-prefill-plain-k5-card.svg" alt="Historical v0.9.15 Qwen3.8-Flash-Next Prefill Throughput Card (Plain K=1 and Native-MTP K=5, 8K to 262K)" width="880" />
</p>

<p align="center">
  <img src="assets/flux-v0915-decode-plain-k5-card.svg" alt="Historical v0.9.15 Qwen3.8-Flash-Next Decode Throughput Card (Plain K=1 vs Native-MTP K=5, C=1 to C=8, incl. Estonia 136.5K)" width="880" />
</p>

</details>

<a id="where-things-are"></a>

## Where things are

| Area | Entrypoints |
|---|---|
| Operator quickstart, build gotchas, OpenAI query examples, and GB10 UMA guide | [`docs/OPERATOR-GUIDE.md`](docs/OPERATOR-GUIDE.md) · [`docs/README.md`](docs/README.md) |
| HTTP API matrix (`OpenAI`, `Anthropic`, `Ollama`), native multi-model serving & Claude Code / agent setup | [`docs/API.md`](docs/API.md) · [`docs/MULTI_MODEL.md`](docs/MULTI_MODEL.md) · [`docs/CLAUDE_CODE.md`](docs/CLAUDE_CODE.md) · [`llms.txt`](llms.txt) |
| Contributor & coding-agent guide (`CLAUDE.md`) | [`CLAUDE.md`](CLAUDE.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| Universal container guide (`ghcr.io/theapathy/flux-engine:v1.3.0`) & auto-detection | [`docs/CONTAINER_GUIDE.md`](docs/CONTAINER_GUIDE.md) |
| Benchmark methodology, roofline physics & quality-gate verification | [`docs/verification/`](docs/verification/README.md) · [`BENCHMARK_VERIFICATION.md`](docs/verification/BENCHMARK_VERIFICATION.md) |
| Turnkey `local-inference-lab/llm-inference-bench` (`v0.7.9`) runner & reference reports | [`bench/llm-inference-bench/`](bench/llm-inference-bench/) & [`bench/llm-inference-bench/README.md`](bench/llm-inference-bench/README.md) |
| Engine card, model card, & kernel profile (`1,348 ms/8K`) | [`ENGINE-CARD.md`](docs/ENGINE-CARD.md) · [`MODEL-CARD.md`](docs/MODEL-CARD.md) · [`docs/KERNEL-PROFILE.md`](docs/KERNEL-PROFILE.md) |
| Complete `FLUX_*` / `ATLAS_*` environment variable and CLI flag reference | [`FLAGS.md`](docs/FLAGS.md) |
| `Qwen3.8-Flash-Next` GB10 harness, launchers, Estonia & decode probes | [`bench/qwen38-flash-next-gb10/`](bench/qwen38-flash-next-gb10/) & [`bench/qwen38-flash-next-gb10/FLAGS.md`](bench/qwen38-flash-next-gb10/FLAGS.md) |
| `Qwen3.8-Flash-Next` stage breakdown (`1,348 ms/8K`) and null-lever record | [`docs/QWEN38_FLASH_NEXT_PERFORMANCE_RECIPE.md`](docs/QWEN38_FLASH_NEXT_PERFORMANCE_RECIPE.md) |
| `Qwen3.8-27B` DFlash GB10 harness, coding probe, and flag reference | [`bench/qwen38-gb10/`](bench/qwen38-gb10/) & [`bench/qwen38-gb10/FLAGS.md`](bench/qwen38-gb10/FLAGS.md) |
| `Qwen3.8-27B` measurement record and per-flag evidence | [`docs/QWEN38_PERFORMANCE_RECIPE.md`](docs/QWEN38_PERFORMANCE_RECIPE.md) |
| Operating mode recipes (`max-prefill`, `w4096`, `fast-prefill`, `k5-decode`, `estonia-136k`, `exact`) | [`recipes/`](recipes/) & [`recipes/README.md`](recipes/README.md) |
| OCI Reproducibility Kit (`flux`, `flux-bench`, Compose topologies, methodology Q&A) | [`repro-kit/`](repro-kit/) & [`repro-kit/METHODOLOGY.md`](repro-kit/METHODOLOGY.md) |
| Sanitized endpoint reproduction verifiers & expected hashes | [`repro/`](repro/README.md) · [`REPRODUCING.md`](docs/REPRODUCING.md) · [`bench/qwen38-gb10/coding-repro/`](bench/qwen38-gb10/coding-repro/) |
| Rust domain crates (`16` crates) & `sm_121a` CUDA/PTX kernel targets (`kernels/gb10/`) | [`crates/`](crates/README.md) · [`kernels/`](kernels/README.md) · [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/FLUX_KERNELS.md`](docs/FLUX_KERNELS.md) |
| Release history, signing, citation, trademarks & upstream attribution | [`CHANGELOG.md`](CHANGELOG.md) · [`SIGNING.md`](SIGNING.md) · [`CITATION.cff`](CITATION.cff) · [`TRADEMARKS.md`](docs/TRADEMARKS.md) · [`docs/CUSTOM-FLUX-PLAYBOOK.md`](docs/CUSTOM-FLUX-PLAYBOOK.md) · [`CREDITS.md`](CREDITS.md) |
| Per-model Dockerfiles and multi-Spark deployment | [`docker/`](docker/README.md) · [`docker/docker-guide.md`](docker/docker-guide.md) · [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) |

## Requirements

- **Primary GPU targets:** NVIDIA GB10 / DGX Spark (`sm_121a`, 48 SMs, 32 MiB L2, 128 GB unified LPDDR5x) and discrete Blackwell (`SM120` — RTX 50-series / RTX PRO 5000 & 6000). Single-stream GB10 decode is bound by the ~273 GB/s unified memory ceiling, while large-chunk prefill (`w16384` and `w4096`) is bound by register-backed block-scaled Tensor Core throughput (`NVFP4` × `MXFP8`) and L2 residency.
- **Additional targets:** Blackwell Ultra (`SM103` `sm_103a`, Phase-A compile-verified) and experimental Apple Silicon (`Metal`); datacenter Blackwell (`SM100a`) and Hopper (`SM90a`) currently ship as recipe/autodetect stubs on the roadmap (see [`docs/SM120_SM103_BRINGUP.md`](docs/SM120_SM103_BRINGUP.md)).
- **Toolchain (for source builds):** CUDA `13.0+` (`nvcc` on `PATH`), Rust `1.88+` (pinned `1.93.1` in `rust-toolchain.toml`), or Docker + NVIDIA Container Toolkit for prebuilt images.

---

<a id="philosophy"></a>

## 🧭 Philosophy

Flux Engine builds on the core thesis of Atlas: production LLM inference
benefits from a self-contained native binary with explicit, static kernel
dispatch for hybrid architectures combining linear attention, sparse attention,
and routed MoE.

### Hardware + Model Specific Kernels

We make no generalizations where generalizations leave 2× on the table. CUDA
targets in `kernels/gb10/` compile directly to target-specific PTX/SASS
(`sm_121f`, `sm_120a`, or `sm_103a`), with 28 critical hot-path kernels (`21`
`sm_121a` + `7` `sm_120a`) gated in CI for zero register spills (`-Xptxas -v`,
opt-in `--fmad=false`).
On `Qwen3.8-Flash-Next`, fusing the 4-stream hyper-connection bus (`mHC`),
routing 512 experts through compact W4A8 grouped GEMMs,
scoring QSA blocks with `ldmatrix.x4` at 5 CTAs/SM, and streaming 128 NVFP4 PLE
shards over 4 DMA rings lifts single-Spark 16K prefill to **6,501 tok/s** (and discrete Blackwell SM120 to **30,869** exact W4A8 / **34,308** opt-in W4A4 server TTFT, with local `fi_gdn` AOT) and
keeps greedy `K=5` speculative verification **bit-identical to `K=1` (`2,560 / 2,560` tokens exact)**.

---

<a id="architecture"></a>

## 🏛️ Architecture

<p align="center">
  <img src="assets/sm121a-architecture.svg" alt="SM121a Layer Execution Pipeline & 8K Stage Census" width="880" />
</p>

The diagram below shows how a single HTTP request flows from the API surface
down to hardware-specific CUDA kernel execution. **Dashed borders** mark the
**plug-and-play** trait boundaries where a new hardware target, model family,
communication backend, or storage backend plugs in.

```mermaid
flowchart TB
    classDef server fill:#2d6a4f,stroke:#1b4332,color:#d8f3dc
    classDef scheduler fill:#1e6091,stroke:#184e77,color:#d9ed92
    classDef model fill:#b5179e,stroke:#7209b7,color:#ffe5fc
    classDef layer fill:#7209b7,stroke:#560bad,color:#ffd6ff
    classDef kernel fill:#f48c06,stroke:#dc2f02,color:#fff
    classDef storage fill:#264653,stroke:#1d3557,color:#a8dadc
    classDef comm fill:#3a86ff,stroke:#1d3557,color:#fff
    classDef trait stroke-dasharray: 6 4,stroke-width:2px

    HTTP["HTTP Server (flux-server / spark)<br/>OpenAI · Anthropic · Responses"]:::server
    SCHED["SLO-Aware Scheduler (slai)<br/>batches, K=5 MTP & DFlash verify, KV alloc"]:::scheduler

    HTTP --> SCHED

    subgraph MODEL ["🔌 trait Model"]
      direction TB
      TRANSFORMER["TransformerModel<br/>chunked prefill, decode & lossless verify loop"]:::model
    end
    class MODEL trait

    SCHED --> MODEL

    subgraph LOADER ["🔌 trait ModelWeightLoader"]
      direction LR
      QWFN["Qwen3.8-Flash-Next<br/>125B+51B PLE (6B active)"]:::layer
      QW38["Qwen3.8-27B<br/>Dense + DFlash"]:::layer
      DSV4["DeepSeek-V4.1<br/>MLA + MoE"]:::layer
      GLM5["GLM-5.3<br/>MLA + MoE"]:::layer
      SGEMMA["Gemma-4<br/>26B-A4B / 31B"]:::layer
      QW36["Qwen3.5 / 3.6<br/>35B-A3B / 122B"]:::layer
      MINIMAX["MiniMax M2.7<br/>229B-A10B"]:::layer
      NEMO["Nemotron-3<br/>Nano / Super"]:::layer
    end
    class LOADER trait

    TRANSFORMER --> LOADER

    subgraph LAYERS ["🔌 trait TransformerLayer"]
      direction LR
      ATTN["Attention<br/>(QSA, GQA, MLA, sliding)"]:::layer
      SSM["Linear Attn / SSM<br/>(GDN, Mamba-2)"]:::layer
      MOE["MoE<br/>(W4A8 / W4A16 routed + shared)"]:::layer
      MHC["4-Stream mHC & PLE<br/>(t128 roof + 4-ring DMA)"]:::layer
      MTP["Speculative Heads<br/>(Built-in K=5 MTP, DFlash2)"]:::layer
    end
    class LAYERS trait

    LOADER --> LAYERS

    subgraph GPU ["🔌 trait GpuBackend"]
      direction LR
      CUDA["CUDA backend<br/>(GB10 sm_121a / SM120a)"]:::kernel
      APPLE["Apple Metal<br/>(experimental)"]:::kernel
      TRAIT["Future backends<br/>(trait seams)"]:::kernel
    end
    class GPU trait

    LAYERS --> GPU

    subgraph KERNELS ["🔌 kernels/<hw>/<model>/<quant>/ — auto-discovered"]
      direction LR
      K_GB10["gb10/qwen3.8-flash-next/nvfp4<br/>+ 19 other concrete targets (19 GB10 + 1 Metal)"]:::kernel
    end
    class KERNELS trait

    CUDA --> KERNELS

    subgraph EP ["🔌 trait CommBackend"]
      direction LR
      NCCL["NCCL / RoCEv2<br/>(EP=2/4, all-reduce)"]:::comm
    end
    class EP trait

    LAYERS -.-> EP

    subgraph STORE ["🔌 trait StorageBackend"]
      direction LR
      IORING["io_uring + 4-Ring DMA<br/>(NVMe KV swap & PLE streaming)"]:::storage
    end
    class STORE trait

    SCHED -.-> STORE

    KERNELS -. "kernels selected by<br/>(hardware × model × quant)<br/>at build time" .-> CUDA
```

For a deep technical walkthrough of the `sm_121a` kernels (`cutlass_5222` W4A8
MoE, `qwen4_qsa_prefill_select`, `gdn_umma_prefill`, fused `rmsnorm + mxfp8_quant`,
and 6-bit/4-bit/8-bit TurboQuant+ KV cache), read [**`ARCHITECTURE.md`**](docs/ARCHITECTURE.md).

---

<a id="models"></a>

## 📦 What We Ship Today

Every model below runs on NVIDIA GB10 (`sm_121a`) with hand-tuned
`(hardware × model × quant)` kernels under `kernels/gb10/`:

| Family | Model | Checkpoint / HuggingFace ID | Params / Active | Architecture |
|---|---|---|---:|---|
| **Qwen4** | **Qwen4-35B-A3B** (`NVFP4-Hybrid` / `NVFP4` / `FP8` / `BF16` compute) | `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` (`FLARE` QAD) / `Qwen/Qwen4-35B-A3B-FP8` *(+ `Qwen4-35B-A3B-DFlash2`)* | 35B / 3B | 30 GDN + 10 QSA, 256-expert top-8 MoE + shared expert, hyper-connections, PLE n-gram table, built-in MTP, auto-paired `DFlash2` |
| **Qwen3.8-Flash-Next** | **Qwen3.8-Flash-Next-NVFP4** | `JMNI-Labs/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` / `Blackfrost-AI/CYBER-FROST-3.8-NVFP4-V2` / `nvidia/Qwen3.8-Flash-Next-NVFP4` *(+ `ple-offload/`)* | 125B+51B PLE / 6B | 36 GDN + 12 QSA + 512+1 MoE top-10 + 4-stream mHC + built-in `K=5` MTP |
| **Qwen3.8** | **Qwen3.8-27B-NVFP4** | `nvidia/Qwen3.8-27B-NVFP4` *(+ `z-lab/Qwen3.8-27B-DFlash2`)* | 27B dense | 48 GDN + 16 GQA, dense FFN, MRoPE, `DFlash` / `DFlash2` speculative decode |
| **DeepSeek-V4.1** | **DeepSeek-V4.1-Flash-Next** | `deepseek-ai/DeepSeek-V4.1-Flash-Next` (`deepseek_v41`) | 284B CB3 MoE / MLA | Multi-Head Latent Attention (`head_dim=512`, `qk_rope_head_dim=64`, `q_lora_rank=1280`, MQA `kv_heads=1`) + 384-expert CB3 MoE + Engram + DSpark |
| **DeepSeek-V4.1** | **DeepSeek-V4.1-Flash-1214** (as published) | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) | 284B FP4/FP8 MoE / MLA | Same architecture, served from DeepSeek's own shards: 384 of 384 experts per layer, cached in memory and read from NVMe + DSpark |
| **GLM-5.3** | **GLM-5.3-Flash EXL3 2.05 bpw** | `GLM-5.3-Flash` (`glm5.3-flash`) | 320B / 18B | KDA linear attention + NoPE DSA + 4-stream mHC + routed MoE; target-only (no speculation) |
| **Gemma-4** | **Gemma-4-26B-A4B / 31B** | `bg-digitalservices/Gemma-4-26B-A4B-it-NVFP4A16` / `nvidia/Gemma-4-31B-IT-NVFP4` | 26B / 4B & 31B dense | Alternating sliding + full GQA attention, GeGLU MoE / dense FFN |
| **Qwen3.6** | **Qwen3.6-35B-A3B** | `Qwen/Qwen3.6-35B-A3B-FP8` | 35B / 3B | GDN + GQA attention + 256-expert MoE + MTP, MRoPE |
| **Qwen3.5** | **Qwen3.5-35B-A3B** | `Sehyo/Qwen3.5-35B-A3B-NVFP4` | 35B / 3B | GDN + GQA attention + 256-expert MoE + MTP |
| **Qwen3.5** | **Qwen3.5-122B-A10B** | `Sehyo/Qwen3.5-122B-A10B-NVFP4` | 122B / 10B | GDN + GQA attention + MoE + MTP (1x Spark or EP=2 across 2x Spark) |
| **Qwen3-Next** | **Qwen3-Next-80B-A3B** | `nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4` | 80B / 3B | SSM + GQA attention + 512-expert MoE |
| **Qwen3-VL** | **Qwen3-VL-30B-A3B** | `ig1/Qwen3-VL-30B-A3B-Instruct-NVFP4` | 30B / 3B | Vision ViT + GQA attention + MoE |
| **Mistral** | **Mistral-Small-4-119B** | `mistralai/Mistral-Small-4-119B-2603-NVFP4` | 119B / 6.5B | Attention + MoE |
| **MiniMax** | **MiniMax-M2.7** | `lukealonso/MiniMax-M2.7-NVFP4` | 229B / ~10B | Attention + 256-expert sigmoid-routed MoE + MTP |
| **Nemotron-H** | **Nemotron-3-Nano-30B / Super-120B** | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | 30B / 3B & 120B / 12B | Mamba-2 + GQA attention + MoE |

---

<a id="performance"></a>

## ⚡ Performance

<p align="center">
  <img src="assets/gb10-benchmarks.svg" alt="NVIDIA GB10 / DGX Spark (sm_121a) Prefill, Lossless Decode & Concurrency Benchmarks (v1.0.3)" width="880" />
</p>

Measured end-to-end through the HTTP API on a single NVIDIA GB10 (`sm_121a`,
128 GB unified LPDDR5x):

| Model | Mode / Recipe | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** (`v1.3.0`) | `NVFP4-Hybrid` / `FP8` / `BF16` + `DFlash2` / Native-MTP | **15,821** @ 16K (`NVFP4+DFlash2`, **16,069–16,425** w/o `DFlash2`) \| **12,008** (`FP8`) \| **6,334** (`BF16`) \| **12,371–13,056** @ 128K | **203.8** (`DFlash2` peak, `218.1→936.7` `sparkDash` Code) \| **140.9 / 147.5–153.5** (`--coding-peak`) \| **756.5** (`C=32` MTP) | **85.35%** GPQA-D (`+7.07 pp`) · **97.27%** GSM8K · **12.04 s** boot · [details](#qwen4-35b-a3b) |
| **Qwen3.8-Flash-Next-NVFP4** | `max-prefill` (`w16384`, `K=5` MTP / `DFlash2 W=8`) | **5,994** @ 8K \| **6,501** @ 16K \| **6,359** @ 32K \| **5,937** @ 128K | **91.3** (`K=5` code) \| **113.4** (`DFlash2` arith, **89.1** code, **86.1** math) \| **43.1** (`K=1` oracle) | Greedy verify `0-ULP` vs `K=1` (BF16 KV); GSM8K `97.27%` (`1,283/1,319`, plain `K=1`); warm 8K cache `12,056 eff. tok/s` |
| **Qwen3.8-Flash-Next-NVFP4** | `interactive` (`w4096`) | **5,448** @ 8K \| **5,327** @ 16K \| **5,063** @ 128K | **91.3** peak code (`62.6–64.0` mixed) | `5/5 >= 5,000 tok/s` (`8K..128K`), `>= 9,890 MiB` (`>= 9.7 GiB`) free UMA floor |
| **Qwen3.8-Flash-Next-NVFP4** | Native Concurrency (`C=5 / C=8` batched `K=5`, `C=16` `DFlash2`) | — | **420.3** (`C=5` code) \| **580.7** (`C=8` `K=5`) \| **234.5** (`C=16` `DFlash2`) | `295.7 tok/s` (`C=5` prose), `85.5 tok/s` (`C=8` `K=1` QSA) |
| **Qwen3.8-Flash-Next-NVFP4** | `256k` (`262,144` native context) | **5,525** (`w16384`) / **4,991** (`w4096`) | **41.8** @ 255K–262K (`46.1` @ 128K) | **5/5 (100% PASS)** exact needle retrieval (`1%..99%` depth), `>= 11,452 MiB` (`11.2 GiB`) free |
| **Qwen3.8-Flash-Next-NVFP4** | `estonia-136k` (`136,576` tokens) | **5,400.4** (`25.29 s` TTFT) | **43.8** avg / **48.2** peak cli (**48.6** peak srv) | **5/5 (100% PASS)** 6-hop needle past `Latvia` decoy |
| **Qwen3.8-27B-NVFP4** | `DFlash` (`γ=15`) / `DFlash2` (`γ=7`, hoisted `C=8`) | **1,773** @ 2K \| **1,636** @ 8K | **81.1** (`DFlash2` arith) \| **64.0** (`BF16` KV) \| **72.4** (`FP8` KV, lossy) \| **172.6** (`C=8`) | BF16-KV `DFlash γ=15`: `5/5` bit-identical repeat determinism; plain `13.9` (`25.7` NVFP4 KV) |
| **Qwen3.6-35B-A3B** | NVFP4 / FP8 + MTP (`K=2`) | **3,600+** | **157** (`NVFP4`) / **130** (`FP8`) | Hybrid MoE with native `K=2` MTP and tool calling |
| **Qwen3.5-35B-A3B** | NVFP4 + MTP (`K=2`) | **3,800+** | **131** | 35B-A3B MoE with native `K=2` MTP speculation on a single GB10 |
| **Qwen3-Next-80B-A3B** | FP8 KV + MTP | **2,900+** | **74–104** | Pure-Rust FP8 KV + native MTP speculative decode on a single GB10 |
| **Qwen3-VL-30B-A3B** | NVFP4 KV | — | **97** | Vision + text |
| **Nemotron-3-Nano-30B-A3B** | FP8 KV | — | **88** | Mamba-2 + attention + MoE |
| **Gemma-4-26B-A4B** | NVFP4 | **3,100+** | **67** | GeGLU MoE + sliding/full attention |
| **Qwen3.5-122B-A10B** | EP=2, MTP `K=2` (`2× Spark`) / `1× Spark` | — | **46–51** (`EP=2`) / **32–33** (`1×`) | Single-Spark fits 16K context with `--ssm-cache-slots 0` |
| **Mistral-Small-4-119B** | NVFP4 | — | **33** | 119B MoE on a single Spark |
| **MiniMax-M2.7** | NVFP4 (`229B` / `10B` active) | — | **28** | 256-expert sigmoid-routed MoE + MTP |
| **Nemotron-Super-120B** | NVFP4 (`120B` / `12B` active) | — | **24** | Mamba-2 + GQA attention + MoE |
| **DeepSeek-V4.1** | CB3 MoE + MLA (`deepseek_v41`) | **1,980 – 2,010** (`8K–16K`) | **14.8** plain / **19.0 – 30.8** (`DSpark`) | MLA (`head_dim=512`, `qk_rope_head_dim=64`, `q_lora_rank=1280`) + CB3 MoE |
| **DeepSeek-V4.1 (published shards)** | FP4 MoE + MLA (`deepseek_v41`) | **~745** (`34.5K`) / **~800** (`59K`) | **9.5 – 15.1** (`DSpark`) | All 384 experts per layer at released precision on 1× DGX Spark; memory + NVMe |
| **GLM-5.3-Flash** | EXL3 2.05 bpw, target-only | **928** @ 2K / **694** @ 8K | **14.2–14.6** (`8.6` @ 32K) | KDA + DSA + mHC MoE; no speculation |

#### Discrete Blackwell (`SM120` — `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition`, `600 W`, `96 GB GDDR7`)

<p align="center">
  <img src="assets/sm120-benchmarks.svg" alt="Discrete Blackwell SM120 (1x RTX PRO 6000 Workstation 600W) Prefill, Decode & Concurrency Benchmarks (v1.0.3)" width="880" />
</p>

Live SM120 results (server TTFT / HTTP client TTFT explicitly labeled; peak prefill uses locally source-built `fi_gdn` AOT; see [`docs/SM120_SM103_BRINGUP.md`](docs/SM120_SM103_BRINGUP.md) for recipes, methodology, and full tables):

| Model | Workload / Mode | Prefill (`tok/s`, srv / cli) | Decode (`tok/s`) | Notes |
|---|---|---:|---:|---|
| **Qwen3.8-Flash-Next-NVFP4** | `C=1` `DFlash2` (`W=8`, `BF16` KV, `mmap` PLE) | **30,869** / **30,102** @ 16K \| **30,394** / **28,789** @ 32K (**34,308** opt-in `W4A4` srv) | **661.1** arith \| **507.0** code-edit \| **370.1** code \| **330.9** reasoning | **`11.66 ms/round`** default FP8 `lm_head`; **`678.3`** arith / **`550.5`** edit / **`358.8`** code at **`11.29–11.40 ms/round`** (opt-in NVFP4 `lm_head`); `5/5` needles |
| **Qwen3.8-Flash-Next-NVFP4** | Concurrency (`C=16..64`) | — | **3,687.1** (`C=16` arith wall) \| **3,405.7** (`C=64` steady, `2,023.5` wall) | `1,886.0 tok/s` `C=16` mixed steady; `C=64` steady measured with `K=4`, `win=256`, `--kv-pool-tokens 32768` |
| **Qwen3.8-27B-NVFP4** | Hoisted Batched `DFlash2` (`C=1..8`) & `C=64` plain | **16,248** / **15,727** @ 8K \| **15,012** / **14,581** @ 16K (`3/3` needles) | **497.1** (`C=1` arith) \| **1,073.8** (`C=8` arith wall, `1,118.9` steady) \| **1,974.8** (`C=64` plain steady, `1,479.8` wall) | `C=1` edit `312.3` / code `300.0`; `C=2` `590.1` wall; `C=4` `600.1` arith / `514.3` mixed wall; `C=8` `711.4` mixed wall; `C=64` at `454 W` |
| **Qwen3.8-Flash-Next-NVFP4** | `1M` YaRN4 (`1,011,019` tok) & Pooled NVFP4 KV | **12,303–12,319** (`82.07–82.18 s` TTFT) | **3/3 PASS** (`1,011,019`-tok passkey) | `1× 96 GB` live-verified: `1.46M` (`hp=auto` `4×BF16+8×NVFP4`) to `2.30M` (`hp=0`; `2.00 Mi` in `13.50 GiB` raw KV / `16.72 GiB` incl. QSA indexer); planner-calculated multi-GPU pools: `6.3M` (`2×`) → `8.4M` (`4×`) → `16.8M` (`8×`) |

---

<a id="kv-cache"></a>

## 🗜️ KV Cache Quantization (`TurboQuant+`)

Flux Engine stores attention key/value state in quantized formats selected via
`--kv-cache-dtype`, including the **TurboQuant+** family (`wht_bf16.cu` +
`reshape_and_cache_turbo.cu` + `tq_plus_innerq.cu`) with Walsh-Hadamard rotation,
Lloyd-Max codebooks, matched-`L2`-norm scaling, and asymmetric 6-bit/4-bit/8-bit
compositions. Mix dtypes per layer with `--kv-high-precision-layers` to keep
boundary layers at BF16 while compressing the middle.

| CLI flag / Mode | Bits/elem | Scale overhead | Technique | When to use |
|---|---:|---|---|---|
| `bf16` | 16 | — | Raw BF16 storage | Maximum precision, used in `Qwen3.8-Flash-Next` (`12` QSA layers keep KV footprint small even at 136.5K) |
| `fp8` | 8 | Per-tensor FP32 scale | FP8 E4M3 with static or calibrated scale | Safe baseline: half the memory of BF16, minimal quality loss |
| `turbo8` | 8 | Per-group BF16 scale (2B / 16 elems) | Walsh-Hadamard rotation → FP8 E4M3 + matched-`L2` norm | Outlier suppression on deep models (e.g. MiniMax M2.7, 62 layers) |
| `fp8k_turbo4v` (`fp8k4v`) | 6 avg | Per-group FP8 scale | Asymmetric FP8 Keys + TurboQuant+ 4-bit Values + InnerQ equalization | Near-lossless long-context compression (`bf16k_turbo4v` and `turbo4k_turbo3v` also supported; see `docs/turboquant-plus.md`) |
| `nvfp4` | 4 | Per-group FP8 scale (1B / 16 elems) | E2M1 packed nibbles (NVIDIA NVFP4 format) | 4× compression vs BF16 |
| `turbo4` | 4 | Per-group FP8 scale (1B / 16 elems) | Walsh-Hadamard rotation → Lloyd-Max 4-bit codebook | ~2× lower MSE than NVFP4 at the same bit rate and footprint |
| `turbo3` | 3 | Per-group FP8 scale (1B / 16 elems) | Walsh-Hadamard rotation → Lloyd-Max 3-bit codebook | Maximum online KV compression (`22%` smaller than `turbo4`; asymmetric `bf16k_turbo2v` / `fp8k_turbo2v` also supported) |

---

<a id="quick-start"></a>

## 🚀 Host Launch Recipes

### Recipe A — `Qwen3.8-Flash-Next-NVFP4` (`v1.0.3` 16K-chunk max-prefill + `K=5` greedy-exact decode)

5,994 tok/s @ 8K, **6,501 tok/s** peak @ 16K (`6,359` @ 32K, `5,937` @ 128K), and up to **91.3 tok/s** `K=5` decode (`89.1` code / `113.4` arith with `DFlash2 W=8`; uses the checkpoint's built-in `mtp.*` head automatically; pass `MTP_DIR=/path/to/mtp` only if overriding with an external sidecar):

```bash
FLUX_MODE=auto MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid \
  ./bench/qwen38-flash-next-gb10/serve.sh
```

### Recipe B — `Qwen3.8-Flash-Next-NVFP4` (`v9-w4096` interactive, `>= 9.7 GiB` free UMA floor)

**4,991–5,448 tok/s** prefill across 8K..255K and up to **91.3 tok/s** decode while keeping `>= 9,890 MiB` (`>= 9.7 GiB`) of free unified memory:

```bash
MODEL_DIR=/path/to/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid \
  ./bench/qwen38-flash-next-gb10/serve-w4096.sh
```

### Recipe C — `Qwen3.8-27B-NVFP4` (`DFlash2` `gamma=7` or `DFlash` `gamma=15`, **64.0–81.1 tok/s** GB10)

```bash
MODEL_DIR=/path/to/nvidia-Qwen3.8-27B-NVFP4 \
DRAFT=/path/to/z-lab-Qwen3.8-27B-DFlash2 \
  ./bench/qwen38-gb10/serve.sh
```

### Recipe D — `Qwen3.6-35B-A3B` (FP8 hybrid MoE, ~130 tok/s with MTP `K=2`)

```bash
./target/release/flux-server serve Qwen/Qwen3.6-35B-A3B-FP8 \
  --port 8888 \
  --max-seq-len 65536 \
  --kv-cache-dtype fp8 \
  --kv-high-precision-layers auto \
  --gpu-memory-utilization 0.55 \
  --scheduling-policy slai \
  --enable-prefix-caching \
  --speculative \
  --num-drafts 1 \
  --tool-call-parser qwen3_coder
```

### Recipe E — `Looped-Qwen3.8-Flash-Next` v3 + `LoopCD` contrastive decoding (Issue #18)

`--loop-adapter` loads a latent-looping adapter (`ckpt_final.safetensors` + `ckpt_final.json` with `"version": 3`, `"arch": "qwen4_exp"`, `"mode": "gated_workspace"`). The adapter re-runs a core layer span `[core_start, core_end)` for `T` passes (`--loop-passes`, `1..=num_passes`, at most `8`) with per-pass conditioning and LoRA adapters (plus optional coda LoRA layers). `--loop-cd-weight ω` turns on `LoopCD`, which contrasts the final pass against a reference pass (`prev` = `T-2` or `first` = pass `0`, set in `ckpt_final.json`). `ω = 0` disables the contrast, and any `ω > 0` needs `T >= 2`.

```bash
# Host binary: T=4 latent passes + LoopCD (omega = 0.5) on the hidden stream
ATLAS_LOOP_CD_MODE=hidden \
./target/release/flux-server serve /path/to/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid \
  --loop-adapter /path/to/looped-qwen3.8-flash-next-v3 \
  --loop-passes 4 \
  --loop-cd-weight 0.5

# Container: same knobs through FLUX_LOOP_* (forwarded by flux-autodetect)
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8899:8899 \
  -v "$MODELS_ROOT:/models:ro" \
  -e FLUX_MODEL=/models/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid \
  -e FLUX_LOOP_ADAPTER=/models/looped-qwen3.8-flash-next-v3 \
  -e FLUX_LOOP_PASSES=4 \
  -e FLUX_LOOP_CD_WEIGHT=0.5 \
  ghcr.io/theapathy/flux-engine:v1.3.0-gb10
```

`ATLAS_LOOP_CD_MODE=logits` applies the contrast after `lm_head` instead (`(1 + ω)·logits_T − ω·logits_ref`). The same flags are also read from `ATLAS_LOOP_ADAPTER` / `ATLAS_LOOP_PASSES` / `ATLAS_LOOP_CD_WEIGHT`.

### Hitting the Endpoint

`flux-server` speaks OpenAI (`/v1/chat/completions`, `/v1/completions`,
`/v1/responses`), Anthropic (`/v1/messages`), and Ollama model-discovery (`/api/tags`, `/api/show`) on the same port:

```bash
curl http://127.0.0.1:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-Flash-Next-NVFP4",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256,
    "temperature": 0.0
  }'
```

More recipes (multi-node `2x/4x DGX Spark` over 200GbE ConnectX-7 RoCEv2, single-Spark
122B, NVMe high-speed swap) live in [`docs/OPERATOR-GUIDE.md`](docs/OPERATOR-GUIDE.md) and
[`recipes/README.md`](recipes/README.md).

---

<a id="debugging"></a>

## 🔬 Kernel Debugging

Flux Engine exposes environment-gated diagnostic dumps and one-shot engagement
receipts (`*_ENGAGED`) with zero runtime overhead when unset. For the full
diagnostic playbook (building an HF CPU oracle, per-layer divergence
comparators, and MoE/SSM/QSA state inspection), see
[**`docs/DEBUGGING_METHODOLOGY.md`**](docs/DEBUGGING_METHODOLOGY.md).

| Env var | What it captures / controls |
|---|---|
| `ATLAS_DUMP_EXPERT_IDS=1` | Emits per-layer MoE router gate inputs (`ATLAS_GATE_INPUT`), top-10 logits (`ATLAS_GATE_LOGITS`), selected expert IDs (`ATLAS_EXPERT_IDS`), routed/shared outputs (`ATLAS_ROUTED_ONLY`, `ATLAS_SHARED_OUT`), and SSM pre-norm residual traces (`ATLAS_PRENORM_HIDDEN`). |
| `FLUX_MODE=exact-reference` | Switches `Qwen3.8-Flash-Next` to exact reference mode (`ATLAS_DISABLE_SPECULATION=1`, `GDN_NORM_FP8=1`, BF16 QSA) for 0-ULP differential testing and `LOSSLESS 10/10` greedy token verification. |
| `ATLAS_WEIGHT_CACHE=1` | Serves per-layer transposed NVFP4 weights from disk cache, cutting cold load time from ~45–60 s to ~17 s (`docs/weight-cache.md`). |

---

<a id="new-hardware"></a>

## 🔌 Adding a New Hardware Target

Implement two traits (`ComputeTarget` for the build-time compiler and
`GpuBackend` for the runtime), drop kernel sources into `kernels/<your-hw>/`,
and add one match arm in the registry. `MockGpuBackend` in `spark-runtime` lets
you test the scaffold without a GPU. Full guide in [`docs/HARDWARE.md`](docs/HARDWARE.md#adding-a-new-hardware-target).

<a id="new-model"></a>

## 🧬 Adding a New Model

Implement `ModelWeightLoader` in `crates/spark-model/src/weight_loader/`, add
one match arm in `crates/spark-model/src/factory.rs`, and drop a `MODEL.toml` in
`kernels/<hw>/<model>/<quant>/`. Full guide in [`docs/HARDWARE.md`](docs/HARDWARE.md#adding-a-new-model-family).

---

<a id="citations"></a>

## 📚 Citations & Acknowledgments

We stand on the shoulders of the open-source inference, systems, and model-architecture communities whose foundational work made this engine possible:

- **Upstream Atlas** ([`MonumentalSystems/atlas`](https://github.com/MonumentalSystems/atlas), [`Avarok-Cybersecurity/atlas`](https://github.com/Avarok-Cybersecurity/atlas)): foundational pure-Rust LLM runtime, `sm_121a` kernel stack, `qwen4_exp` target architecture, and native multi-sequence batching.
- **Local Inference Lab (`LIL`)** (`llm-inference-bench`): standardized multi-context prefill/decode, multi-stream concurrency, and 136.6K Estonia long-context evaluation harness and methodology.
- **Mia (`MiaAI-Lab`)** ([`MiaAI-Lab`](https://github.com/MiaAI-Lab)): `Qwen3.8-Flash-Next` mixed-precision `NVFP4`/`MXFP8` (`QAD5500-Hybrid` & PLE Offload) checkpoint quantization, single-DGX-Spark (`GB10`) research, and long-context benchmarking.
- **Nero**: engineering contributions, kernel optimization, and DGX Spark (`GB10`) model & benchmark validation.
- **Qwen Team & DeepSeek-AI Research** ([`QwenLM`](https://github.com/QwenLM), [`deepseek-ai`](https://github.com/deepseek-ai)): `Qwen3.8-Flash-Next` hybrid Gated DeltaNet + QSA + 512-expert MoE + NVFP4 PLE architecture, native Multi-Token Prediction (`MTP`), Manifold-Constrained Hyper-Connections (`mHC`, [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)), and Lightning Indexer sparse attention.
- **FlashAttention-2 & FlashAttention-4** (Dao et al., [arXiv:2307.08691](https://arxiv.org/abs/2307.08691), [arXiv:2603.05451](https://arxiv.org/abs/2603.05451)): tiled online softmax, Flash-Decoding split-K reductions, conditional rescaling, and polynomial `sw_exp`.
- **FlashInfer** (Ye et al., [arXiv:2501.01005](https://arxiv.org/abs/2501.01005)): block-sparse paged KV cache and CuTe-DSL chunked Gated DeltaNet WY recurrence (`atlas_gdn_fi_sm121a_prefill_f16`).
- **NVIDIA CUTLASS & TensorRT Model Optimizer (`ModelOpt`)** ([`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass), [`NVIDIA/TensorRT-Model-Optimizer`](https://github.com/NVIDIA/TensorRT-Model-Optimizer)): block-scaled `NVFP4`/`MXFP8` Tensor Core MMA, `ldmatrix`/`cp.async` tile abstractions (`cutlass_5222`), and mixed-precision `NVFP4`/`MXFP8` checkpoint quantization (`QAD`).
- **TurboQuant & TurboQuant+** (Zandieh et al., [arXiv:2504.19874](https://arxiv.org/abs/2504.19874), and [`TheTom/turboquant_plus`](https://github.com/TheTom/turboquant_plus)): Randomized Hadamard Transform + Lloyd-Max codebooks + matched-`L2`-norm scaling (`docs/turboquant-plus.md`).
- **SpecForge / DFlash & XGrammar** ([`z-lab/dflash`](https://github.com/z-lab/dflash), [`mlc-ai/xgrammar`](https://github.com/mlc-ai/xgrammar)): block-diffusion speculative drafting and pushdown-automaton constrained decoding ported to safe Rust in `crates/xgrammar`.

See [`CITATION.cff`](CITATION.cff), [`docs/CITATIONS.md`](docs/CITATIONS.md), and [`CREDITS.md`](CREDITS.md) for machine-readable citation metadata and the complete list of upstream authors, contributors, and papers.

---

<a id="license"></a>

## ⚖️ License, Security & Attribution

Flux Engine is licensed under the **GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`)**. See [`LICENSE`](LICENSE),
[`SOURCE_AND_LICENSES.md`](SOURCE_AND_LICENSES.md), and
[`TRADEMARKS.md`](docs/TRADEMARKS.md) for brand and naming guidelines.

Source releases are protected by SSH-signed Git tags, isolated **SLSA Build Level 3** provenance (`slsa-github-generator`), keyless Sigstore Cosign blob signatures, and deterministic SPDX 2.3 SBOMs; GHCR container images are protected by keyless Sigstore Cosign OIDC+Rekor signatures, GitHub Artifact Attestations, and BuildKit SBOMs — see [`SIGNING.md`](SIGNING.md) for verification commands and [`.github/SECURITY.md`](.github/SECURITY.md) for vulnerability reporting.

Flux Engine is developed from a fork of **Atlas**, originally created by
[**Monumental Systems (`MonumentalSystems/atlas`)**](https://github.com/MonumentalSystems/atlas)
and maintained upstream by
[**Avarok Cybersecurity (`Avarok-Cybersecurity/atlas`)**](https://github.com/Avarok-Cybersecurity/atlas),
via [**`TheApathy/apathy-atlas`**](https://github.com/TheApathy/apathy-atlas).
See [`CREDITS.md`](CREDITS.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
for full upstream lineage, contributor recognition, and third-party license
disclosures.
