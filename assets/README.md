<p align="left"><a href="../README.md"><b>← Flux Engine</b></a> · <b>Visual Telemetry &amp; SVG Architecture Assets (<code>assets/</code>)</b></p>

# Flux Engine Visual Telemetry & Architecture Assets (`assets/`)

Dark/light-compatible vector graphics (`SVG`) and rendered benchmark summary cards (`PNG`) used in **Flux Engine** documentation.

---

## Asset Index

| Asset File | Dimensions / Format | Purpose |
|---|---|---|
| [`qwen4-35b-gb10-hero.png`](qwen4-35b-gb10-hero.png) | `1600×800` PNG (RGB, ~1.0 MB) | **`Qwen4-35B-A3B` GB10 Hero Card (`FLUX ENGINE V1.2.9` README banner)**: `16,425 tok/s` NVFP4 16K cold prefill (`0.99 s`), `936.7 tok/s` `C=16` `DFlash2` & `756.5 tok/s` `C=32` Native-MTP decode, `218.1 tok/s` `C=1` Code (`153.5 lil-bench`), `97.3%` GSM8K · `81.4%` MMLU-Pro · **`85.4%` GPQA-Diamond (`+7.1 pp`)** · `5/5` Estonia `136.6K`, natural `TP=1..8` KV scaling up to `32M+`, and `12.0 s` boot. |
| [`qwen4-35b-gb10-benchmarks.svg`](qwen4-35b-gb10-benchmarks.svg) | `1160×696` SVG | **`Qwen4-35B-A3B` Tri-Precision & Accuracy GB10 Benchmark Card (`v1.2.9`)**: `BF16` / `FP8` / `NVFP4` cold prefill from `4K` to `128K` (`15,821` DFlash2 / `16,069–16,425` peak @ 16K, `12,165` @ `136.6K`), `DFlash2` vs SGLang decode, `--coding-peak`, `C=32` Native-MTP & `C=16` `DFlash2`, steady boot (`12.04–12.18 s` NVFP4, `15.71 s` FP8, `24.21 s` BF16), and certified accuracy (`97.27%` GSM8K, `81.40%` MMLU-Pro, **`85.35%` GPQA-Diamond [`169/198`, Physics `95.3%`]**, `5/5` Estonia `136.6K`). |
| [`logo.svg`](logo.svg) / [`flux-engine-hero.svg`](flux-engine-hero.svg) | `1160×248` SVG | **Flux Engine Hero Banner**: Blackwell `sm_121a` Tensor Core emblem, `v1.0.3 · RELEASE` badge, and hardware telemetry highlights. |
| [`social-preview.svg`](social-preview.svg) / [`.png`](social-preview.png) | `1280×640` SVG / PNG | **GitHub Social Preview Card (`2:1`)**: OpenGraph preview banner featuring Flux Engine, Blackwell `SM121a`/`SM120a` native kernels, Native Rust runtime, DFlash2/MTP speculation, drop-in APIs, and Cosign / source-release SLSA L3 provenance highlights. |
| [`prefill-curve.svg`](prefill-curve.svg) | `1160×540` SVG | **Single-GB10 Prefill Throughput Curve (`8K` → `255K`, `v1.0.3`)**: Max-Prefill (`w16384`, `6,501 tok/s` @ 16K peak, `5,937` @ 128K, `5,525` @ 255K) vs `w4096` interactive (`5,448 → 4,991 tok/s`) vs `K=1` reference vs untuned baseline. |
| [`decode-comparison.svg`](decode-comparison.svg) | `1160×544` SVG | **Single-Stream GB10 Decode Roofline Comparison (`v1.0.3`)**: `Qwen3.8-Flash-Next` `MTP K=5` (`91.3 tok/s`) & `DFlash2 W=8` (`89.1 tok/s`) and `Qwen3.8-27B` `DFlash γ=15` (`72.4` FP8-KV / `64.0` BF16-KV) & `DFlash2 γ=7` (`58.0 tok/s`) vs `273 GB/s` LPDDR5x ceiling. |
| [`gb10-benchmarks.svg`](gb10-benchmarks.svg) | `1160×552` SVG | **NVIDIA GB10 / DGX Spark Benchmark Summary (`sm_121a`, `128 GB` UMA, `v1.0.3`)**: Cold & warm prefill (`12,056` warm 8K, `6,501` 16K peak, `5,525` 255K, `5,400` 136.5K Estonia `5/5 PASS`, `1,773`/`1,636` 27B) and speculative decode/concurrency scaling (BF16-KV lossless + FP8-KV peak: `91.3` `K=5` / `113.4` `DFlash2` `C=1` → `580.7` `C=8` Flash-Next; `81.1` `C=1` → `172.6` `C=8` 27B). |
| [`sm120-benchmarks.svg`](sm120-benchmarks.svg) | `1160×552` SVG | **Discrete Blackwell SM120 Benchmark Summary (`1× RTX PRO 6000 WS`, `600 W`, `96 GB GDDR7`, `v1.0.3`)**: Cold prefill (`30,869` W4A8 / `34,308` opt-in W4A4 @ 16K, `16,248` 27B @ 8K, `1M` YaRN4 `3/3 PASS` in `82.1 s`) and decode/concurrency scaling (`661`–`678` `C=1` → `3,406` `C=64` Flash-Next; `497` `C=1` → `1,975` `C=64` 27B steady at `454 W`). |
| [`sm121a-architecture.svg`](sm121a-architecture.svg) | `1280×480` SVG | **SM121a Layer Execution Pipeline & 8K Stage Census (`v1.0.3`)**: 7-stage execution flow (CI zero-spill hot paths) across `NVMe PLE Ring4`, `4-stream mHC`, `36× GDN / 12× QSA`, `Router + v8 Planner`, `W4A8 MoE`, and `MTP K=5 Verify`. |
| [`flux-v0915-prefill-plain-k5-card.svg`](flux-v0915-prefill-plain-k5-card.svg) / [`.png`](flux-v0915-prefill-plain-k5-card.png) | `1240×770` SVG / PNG | **Prefill Throughput Card (`8K` → `262K`)**: Plain `K=1` and Native-MTP `K=5` across `W16384` (`6,420.3 tok/s` 16K chunk peak) and `W4096` profiles. |
| [`flux-v0915-decode-plain-k5-card.svg`](flux-v0915-decode-plain-k5-card.svg) / [`.png`](flux-v0915-decode-plain-k5-card.png) | `1240×810` SVG / PNG | **Decode Throughput Card**: Single-stream short/long-context (`8K` → `262K`, incl. Estonia `136.5K` `5/5 PASS`) and multi-stream `C=1..8` concurrent decode. |
| [`flux-v0915-k5-card.svg`](flux-v0915-k5-card.svg) / [`.png`](flux-v0915-k5-card.png) | `1240×820` SVG / PNG | **Native-MTP `K=5` Qualification Summary Card**: Prefill, lossless `0-ULP` decode parity, and `C=1..8` batched concurrency verification. |
| [`flux-v0915-plain-card.svg`](flux-v0915-plain-card.svg) / [`.png`](flux-v0915-plain-card.png) | `1240×790` SVG / PNG | **Plain `K=1` Reference Summary Card**: Non-speculative baseline throughput (`8K` → `262K`), GSM8K (`97.27%`), and needle-in-a-haystack verification. |
| [`favicon.svg`](favicon.svg) | `512×512` SVG | Geometric Blackwell `sm_121a` vector icon. |
