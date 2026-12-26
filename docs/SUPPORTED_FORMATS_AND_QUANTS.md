<p align="left"><a href="../README.md"><b>← Flux Engine</b></a> · <a href="README.md"><b>Documentation Index</b></a> · <b>Supported Formats, Quants &amp; Expected Performance</b></p>

# Supported Checkpoints, Quantization Formats, Serving Options & Expected Performance

A complete reference to the model checkpoints, weight formats, quantization schemes, accuracy/speed controls, and verified **prefill, decode, concurrency, and KL divergence** expectations in **Flux Engine**.

---

## 1. Supported Weight & Quantization Formats

Flux Engine auto-detects checkpoint formats directly from HuggingFace `config.json` and `.safetensors` headers (zero external sidecar flags required for native formats).

| Format / Quantization | Bits/Weight | Native Auto-Detect | Supported Layers | Key Characteristics |
| :--- | :---: | :---: | :--- | :--- |
| **BF16 / FP16** | `16.0` | Yes | All dense, attention, GDN, MoE, LM-head | Lossless reference precision; highest memory footprint. |
| **FP8 Block-Scaled (`E4M3` 128×128)** | `8.0` | Yes | Dense, attention, routed/shared MoE | Default Qwen4 FP8 re-quants routed MoE to NVFP4 for speed; set `ATLAS_QWEN4_NATIVE_FP8_MOE=1` for true 8-bit FP8 routed MoE across decode, verify, `C=8`, and `16K+` prefill. |
| **OCP MXFP8 (`E4M3` + `E8M0`)** | `8.25` | Yes | Qwen4/Flash-Next/GLM-5.3 non-routed spine | Used in hybrid checkpoints (`NVFP4-Hybrid`, `QAD5500-Hybrid`, `FQ4`) to preserve sensitive attention/GDN/shared projections. |
| **ModelOpt NVFP4 (`E2M1` + `E4M3`/16)** | `4.5` | Yes | Dense, attention, GDN, MoE, LM-head | Fast Blackwell Tensor Core prefill (`W4A4` / `W4A8`, up to `16.4K tok/s` on GB10) and high-concurrency decode. |
| **Native QTIP Hadamard-64 (`bits_x2=4..10`)** | `2.0–5.0` | Yes (`qtip.hyb2048_lut`) | Qwen4-35B-A3B & Qwen3.8-Flash-Next routed MoE (plus dense FFN sidecar) | Standalone HF `.safetensors` (`qtip_{w13,w2}_{q,rs}`) with zero-spill `sm_121a`/`sm_120a` kernels, fused `reduce_slots8_blend_bf16` chunked prefill, EM-fitted `HYB-2048` or per-layer Bennett Lloyd–Max codebooks (`--per-layer-lut bennett3\|bennett4`), optional Block-16 LDLQ/ADMM/2-opt polishing, shared-centroid MoE residual decomposition (`--shared-centroid-moe`), analytical reverse water-filling (`--water-filling`, `--mixed-bpw`), warp-parallel tANS packing (`--entropy-pack tans`), and Shard-1 gauge preconditioning (Bregman softmax shift, Ruiz/SwiGLU balancing, K-FAC/OAS shrinkage, spike/Kronecker peeling) via `scripts/quantize_qwen4_qtip.py`. Also supports dual-resident decode-only sidecar (`ATLAS_QWEN4_QTIP_MOE_DIR`, `ATLAS_QWEN4_QTIP_DECODE_ONLY=1`). |
| **FluxQuant-4 (`FQ4` / `fq4-e8f16`)** | `2.0–3.25` | Yes | `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash-Next`, Qwen4 sidecar | Gosset $E_8$ lattice quantization (`2.0–3.25 bpw`) with zero pruning; see [`FLUXQUANT4.md`](FLUXQUANT4.md). |
| **DeepSeek FP4 (`E2M1`, one power-of-two scale per 32 weights)** | `4.25` | Yes | `DeepSeek-V4.1-Flash` routed experts | Read directly from DeepSeek's published shards, with no conversion or requantization. Experts that do not fit in memory are read from NVMe when routed to. |
| **EXL3 / EXLR8-v4 Trellis (`exl3`, `exlr8-v4`)** | `2.0–6.0` | Yes | `GLM-5.3-Flash` (`45L`) & `GLM-5.3` (`78L`, `256E`) dense + routed MoE | Native Blackwell `mul1` (`cb=2`) & `mul1-f16` trellis kernels covering **`K2–K6` dense GEMM/GEMV/reconstruct** and **multi-width `K2/K3/K4` routed MoE**, plus `Exlr8Manifest` selective shard/width planning (`ATLAS_EXLR8_TARGET_BPW=3.22`) that loads only chosen expert widths into VRAM. |
| **Compressed-Tensors / AWQ / GPTQ (`W4A16`)** | `4.0–4.5` | Yes | Standard HuggingFace 4-bit checkpoints | Automatic detection and Blackwell W4A16/NVFP4 execution. |

---

## 2. Supported Model Families

| Model Family | Architectures / Examples | Quant Formats | Speculative / Acceleration Support |
| :--- | :--- | :--- | :--- |
| **Qwen4 MoE & Dense (`qwen4_exp` / `qwen4` / `qwen4_text`)** | `Qwen4-35B-A3B` (`40L`, `256E`, `H=2048`, QSA + GDN + mHC + PLE) + Day-0 Dense Qwen4 (`qwen4`/`qwen4_text`, `num_experts=0`, optional PLE, `FfnComponent::Dense`) | `BF16`, `FP8`, `NVFP4-Hybrid`, **Native QTIP (`4.0`/`5.0 bpw`)**, `FQ4` | `Q4-DSpark-16` (`γ=15`), `DFlash2`, Native MTP, tiered 1-bit/BF16 LM-head, BF16-dense multi-row mode |
| **Qwen3.8 Flash-Next (`qwen4_exp`)** | `Qwen3.8-Flash-Next` (`125B+51B PLE`, `48L`, `512E`, `H=2560`) | `NVFP4-QAD5500-Hybrid`, `NVFP4-Offload`, **Native QTIP (`4.0`/`5.0 bpw`)** | Native MTP (`K=5`/`K=7`), `DFlash2`, NVMe-streamed PLE, `H=2560` tiered 1-bit/BF16 LM-head |
| **Qwen3.8 / Qwen3.6 / Qwen3 Dense** | `Qwen3.8-27B`, `AEON-Q36-27B`, Qwen3/Qwen2.5 dense + VL | `BF16`, `FP8`, `NVFP4`, dense FFN QTIP sidecar | `DFlash2` (`γ=15`), `FP8`/`NVFP4` KV cache, Qwen ViT CUDA vision encoder |
| **GLM-5.3 MoE** | `GLM-5.3-Flash` (`45L`, `288E`) & full `GLM-5.3` (`78L`, `256E`, `glm53v`, up to `1M` ctx) | `FQ4` (`fq4-e8f16`), `EXL3` (`2.05 bpw`), **`EXLR8-v4` (`K2/K3/K4` routed + `K6` dense)**, `NVFP4`, `FP8` | Hybrid `DFlash2` + `--dflash --ngram`, `FP8`/`BF16` MLA KV cache + host-RAM tier (`--kv-host-tier-gb`), `TP=4` FP8 P2P wire |
| **DeepSeek-V4.1 MoE** | `DeepSeek-V4.1-Flash-Next` (`MLA` + MoE + vision) | `FQ4`, `NVFP4`, `FP8` | Native MTP, `512K` context, CUDA vision encoder |
| **DeepSeek-V4.1 MoE, as published** | `DeepSeek-V4.1-Flash-1214` (384 of 384 experts, memory + NVMe) | DeepSeek FP4 experts, `FP8` spine, `BF16` embedding/head | DSpark (in checkpoint), `64K` context in the shipped recipe |
| **Gemma-4 / Llama / Mistral / MiniMax-M2 / Looped (`ouro`/`varloop`)** | `Gemma-4 26B-A4B`, `Llama-3.x`, `MiniMax-M2`, `Looped-Qwen3.8-Flash-Next`, native `Ouro`/`varloop` | `BF16`, `FP8`, `NVFP4`, `W4A16`, `LoopCD` / adaptive halting | Paged attention, prefix caching, `xgrammar`, PonderNet/Ouro early-exit compaction + speculative rollback |

---

## 3. Useful Engine Options & Precision/Speed Knobs

### Accuracy vs. Speed Controls (`Qwen4` / `qwen4_exp`)

| Option / Environment Variable | Effect | When to Use |
| :--- | :--- | :--- |
| **Default Native QTIP Recipe** *(zero QTIP env vars)* | Auto-detects `qtip.hyb2048_lut` + `qtip_{w13,w2}_{q,rs}`, runs fused `reduce_slots8_blend_bf16` chunked prefill (`16K+`) and LUT4 decode/verify. | Maximum interactive speed (`185–217 tok/s` C=1, `360–426 tok/s` C=8). |
| `ATLAS_QWEN4_DENSE_NATIVE=1` `ATLAS_QWEN4_LMHEAD_BF16=0` `ATLAS_QWEN4_PREFILL_NATIVE=0` `ATLAS_QWEN4_TARGET_LMHEAD_MODE=bf16` | Keeps the small (~2 GiB) dense projections (`GDN`, `QSA`, `mHC`, `shared_expert`, `router`, plus exact BF16 LM-head) in native **BF16** across `C=1`, `DSpark16` verify, and `C=8` while keeping routed MoE in QTIP (`4.0`/`5.0 bpw`). | **Maximum accuracy (`0.013–0.020` mean KL, `95–98%` Top-1 vs true `FP8+BF16`)** — recommended for coding audits, complex math/logic, and exact FP8-parity tasks. |
| `ATLAS_QWEN4_NATIVE_FP8_MOE=1` | Serves genuine 8-bit FP8 E4M3 routed experts on `Qwen4-35B-A3B-FP8` instead of on-the-fly `Fp8Dequanted -> NVFP4` re-quantization. | True 8-bit FP8 baseline or exact `FP8 + BF16` oracle (combined with `ATLAS_QWEN4_DENSE_NATIVE=1`). |
| `ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1` + `--margin-refine-tau <τ>` | 3-bit hot / 1-bit cold Pass-1 LM-head scan + **exact BF16 Top-128 refinement**; optional `--margin-refine-tau` skips refinement on confident high-margin tokens (`logit_1 - logit_2 >= τ`). | Cuts LM-head decode bandwidth while preserving exact BF16 top-128 logits; `--margin-refine-tau 1.5` measured **`+7.1%` faster prose** (`130.8 → 140.1 tok/s`) with `0.0000` KL delta. |
| `ATLAS_QWEN4_TARGET_LMHEAD_MODE=fp8\|bf16` | Selects per-row FP8 (`default`) or coalesced BF16 TC GEMM for full-vocab target LM-head without disabling `NATIVE_BATCH_QSA` or DFlash. | Set `bf16` for exact full-vocab logprobs / `C=8` BF16-dense serving. |
| `ATLAS_DUMP_MOE_CALIB_DIR=/path` | Captures real post-norm MoE input activations (`layer-XX.bf16`) during prefill for Block-16 LDLQ quantization. | Pass to `scripts/quantize_qwen4_qtip.py --calib-dir /path --damp 0.50`. |

### Speculative Decoding, KV Cache, Prefix Caching & Serving Features

- **Speculative Decoding:**
  - `--dflash --draft-model <path> --dflash-gamma 15 --dflash-quantization nvfp4` — `Q4-DSpark-16` / `DFlash2` (`32K` hot-vocab head, WideEngram-56, retained verify CUDA graphs).
  - `--speculative --num-drafts 4` — Native MTP (`K=5`/`K=7`) with history/n-gram drafting.
  - `--quant-draft-bf16-verify --num-drafts <1..15>` — Drafter-free dual-view self-verification (drafts with a decode-only QTIP sidecar or `DualPlaneNvfp4` fast plane and verifies in batched `M <= 16` against resident BF16/FP8/NVFP4 target weights).
  - `ATLAS_LAYER_SKIP_SELF_VERIFY=1` — Drafter-free layer-skipping self-drafting (skips 35–50% of middle MoE/SSM layers while preserving boundary and attention/QSA layers, then verifies `M <= 16` tokens in one full-depth pass via exact Leviathan maximal coupling for `0.0000` KL).
  - `ATLAS_MOE_L2_PREFETCH=1` & `ATLAS_QTIP_TC_VERIFY=1` — Blackwell `sm_121a`/`sm_120a` TMA L2 expert prefetching (`cp.async.bulk.prefetch.L2.global`, `1.10×–1.12×` lower MoE read latency) and Tensor-Core `mma.sync.m16n8k16` Bennett/QTIP verify GEMM (`3.07×–6.99×` faster than SIMT at `M=16`).
  - `--dflash --ngram` — Hybrid `DFlash2` + n-gram acceleration for `GLM-5.3-Flash`.
- **KV Cache, Compression & Memory Tiering:**
  - `--kv-cache-dtype bf16 | fp8 | nvfp4` (plus `TurboQuant+` KV compression and `--kv-subspace-rank 4|8|16` principal-subspace protection; see [`turboquant-plus.md`](turboquant-plus.md)).
  - `--kv-host-tier-gb <GB>` (`ATLAS_KV_HOST_TIER_GB`) — Pinned host-RAM KV tier (L2 ahead of NVMe `HighSpeedSwap`) with **`Turbo4Bit` (`3.55×` vs BF16, `37.1 dB` SQNR)** and **`Nvfp4Block16` (`3.55×` vs BF16)** host-tier KV page compression, unlocking `1M` extended-context (`--max-seq-len 1048576`) without requiring all blocks to stay HBM-resident.
  - **Lossless `DFloat4 + CSF` NVFP4 & warp-parallel tANS compression** (`16–21%+` lossless VRAM savings on scale+nibbles; up to **`44.3%` lossless savings** on real FP8-E4M3 block scales and **`23.2%`** on 3-bit Bennett index pairs at 32 KB warp tiles) and **Zero-Stall Dual-Precision MoE Residency** (hot NVFP4/QTIP-5bpw + VRAM-resident 2.0–2.5 bpw shadow cold experts + `DFlash2`/`MTP` lookahead promotion).
  - `ATLAS_QWEN4_GDN_H_FP16=1` — Halves GDN recurrent state memory for `C=8..32` concurrent cohorts.
  - Host/NVMe-streamed PLE (`D4S4` / `io_uring`) keeps large per-layer embeddings off GPU VRAM.
- **Prefix Caching, Spine Fusion & Exact Replay:**
  - `--enable-prefix-caching --experimental-dflash-prefix-caching` with `ATLAS_MARCONI_EXACT=1` and opt-in **Compute-Time Cost-Density GDSF eviction** (`ATLAS_PREFIX_CACHE_POLICY=gdsf`, protecting expensive deep hybrid attention+GDN prefixes with gated D2H offload and ancestor-safe retry promotion).
  - Zero-spill `sm_121a`/`sm_120a` persistent spine kernels (`qwen4_spine_router_gate_fused.cu`): single-launch PDL `RMSNorm + Packed [E+16, H] Router + Shared-Gate`, `M=1..64` 3-stage PDL decode mHC, and fused `Shared+Routed MoE + Next-Layer FP8 RMSNorm` epilogue.
- **Multi-GPU, APIs, Recipes & Benchmark Cards:**
  - Native `TP=1..8` and `EP=1..8` across single-node and multi-node clusters, including **4-rank PCIe Gen5 FP8 P2P wire AllReduce** (`ATLAS_TP_FP8_WIRE=1 ATLAS_TP_FP8_P2P=1`, registered `128 MiB` `TP=4` FP8 staging buffers; built-in recipe `glm-5.3-exlr8-tp4-rtxpro6000.yaml` / `recipes/flux-glm53-exlr8-tp4.env`).
  - OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), Ollama discovery, `xgrammar` constrained JSON/grammar decoding, and compact ANSI/PNG benchmark cards (`repro-kit/flux-bench card` or `python3 scripts/flux_bench_card.py bench.json --png card.png`).

---

## 4. Expected Prefill, Decode, Concurrency & KL Divergence (`1× NVIDIA GB10, sm_121a`)

### A. `Qwen4-35B-A3B` Format & Quant Comparison (`DSpark16 γ=15`, `BF16` KV)

All KL numbers below are **exact decode-step `KL(True FP8+BF16 Oracle || Q)`** measured on 48 diverse prompts (`pos=1`), where the ground-truth oracle is `Qwen4-35B-A3B-FP8` running with `ATLAS_QWEN4_DENSE_NATIVE=1 ATLAS_QWEN4_NATIVE_FP8_MOE=1` (100% pure BF16 non-routed + 100% native 8-bit FP8 routed experts, zero NVFP4 anywhere).

<p align="center">
  <img src="../assets/qwen4-native-qtip-fp8-gb10.png" alt="Qwen4-35B-A3B Native QTIP vs True 8-Bit FP8 on GB10 — KL, Prefill, Decode, and C=8" width="900" />
</p>

| Checkpoint & Serving Mode | GPU VRAM (Weights) | Mean KL vs True `FP8+BF16` | Median KL | Max KL | Top-1 / Top-5 | Code C=1 (`tok/s`) | Prose C=1 (`tok/s`) | 8K Decode / TTFT | 16K Decode / TTFT (`tok/s`) | `C=8` Agg (`tok/s`) | 20-Task Eval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **True Native 8-Bit FP8 MoE** (`ATLAS_QWEN4_NATIVE_FP8_MOE=1`, fast dense) | ~36 GiB | `0.1144` | `0.0111` | `1.2324` | `88.9%` / `100%` | `119.3` | `85.0` | `67.8` / `3,502 ms` | `71.9` / `7,042 ms` (`2.3K`) | `122.0` | `19/20` *(BF16d)* |
| **FP8 Default** (`Fp8Dequanted -> NVFP4` routed) | ~22 GiB | `0.0999` | `0.0076` | `1.3067` | `93.3%` / `100%` | `174.9` | `116.3` | `84.8` / `832 ms` | `84.6` / `1,666 ms` (`9.8K`) | `232.6` | — |
| **NVFP4-Hybrid** *(W4A4/W4A8 prefill champion)* | ~20 GiB | `0.0892` | `0.0146` | `0.7450` | `93.0%` / `100%` | `188.6–203.8` | `128+` | — | **`~1,020 ms` (`15.8K`)** | **`430.2`** | — |
| **QTIP 3.25 bpw** *(decode sidecar on NVFP4)* | ~33 GiB *(dual)* | `0.0882` | `0.0155` | `0.7105` | `90.7%` / `100%` | `200+` | `130+` | — | `~1,020 ms` (`15.8K`) | `430+` | — |
| **Native QTIP 4.0 bpw LDLQ — Fast** *(zero env vars, fused prefill)* | **~19.3 GiB** | `0.0973` | `0.0107` | `1.3381` | `90.7%` / `100%` | **`217.3`** | **`135.4`** | `89.2` / `1,122 ms` | **`108.1` / `2,191 ms` (`7.5K`)** | **`426.3`** | — |
| **Native QTIP 4.0 bpw LDLQ — BF16-Dense** *(multi-row `DSpark16`/`C=8`)* | **~19.3 GiB** | **`0.0204`** | **`0.0033`** | **`0.1642`** | **`95.3%` / `100%`** | `119.5` | `78.5` | `60.2` / `1,586 ms` | `60.2` / `3,113 ms` (`5.3K`) | `138.5` | `18/20 (90%)` |
| **Native QTIP 5.0 bpw (`b=10`) — Fast** *(zero env vars)* | **~23.1 GiB** | `0.1226` | `0.0202` | `1.4484` | `89.2%` / `100%` | `187.2` | `110.0` | `90.3` / `1,174 ms` | `94.0` / `2,297 ms` (`7.1K`) | `364.4` | — |
| **Native QTIP 5.0 bpw (Data-Free) — BF16-Dense** | **~23.1 GiB** | **`0.0130`** | **`0.0014`** | **`0.1445`** | `90.5%` / `100%` | `117.9` | `69.9` | `66.2` / `1,646 ms` | `56.3` / `3,151 ms` (`5.2K`) | `139.4` | — |
| **Native QTIP 5.0 bpw LDLQ (`damp=0.50`) — BF16-Dense** | **~23.1 GiB** | **`0.0197`** | **`0.0052`** | **`0.1651`** | **`97.7%` / `100%`** | `117.5` | `69.8` | `60.0` / `1,622 ms` | `61.3` / `3,169 ms` (`5.2K`) | `138.3` | `18/20 (90%)` |

> **Key Takeaway:** On `Qwen4-35B-A3B`, **~80% of quantization KL comes from NVFP4 re-quantization of the ~2 GiB dense spine (`GDN`/`QSA`/`mHC`/`shared`/`router`/`lm_head`), not from 4–5 bpw QTIP routed experts**. Keeping that small dense spine in native BF16 gives **`4.8×–8.8×` lower KL than FP8+NVFP4-dense** while running **`2.2×` faster 16K prefill** and **`1.14×` faster `C=8`** than true native 8-bit FP8.

---

### B. Other Flagship Models on `1× GB10` (`sm_121a`) & `1× SM120`

| Model & Quant | Hardware | Expected Prefill (`8K–16K`) | Expected C=1 Decode | Expected `C=8` Agg | Built-in Recipe / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.8-27B-NVFP4`** (`DFlash2 γ=15`, `BF16` KV) | `1× GB10` | `1,781` (`8K`) / `1,549 tok/s` (`16K`) | `64.0–81.1 tok/s` | `172.6 tok/s` | `qwen3.8-27b-dflash2-v133-local.yaml` (`0` non-finite over `55.6K` tok) |
| **`Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid`** (`125B+51B PLE`, `NVFP4` KV) | `1× GB10` | `6,501 tok/s` (`16K`), `5,525` (`255K`) | `89.1–113.4` (`DFlash2`), `91.3` (`K=5` MTP) | `580.7 tok/s` (`K=5`) | `qwen3.8-flash-next-v133-local.yaml` (`97.27%` GSM8K, `5/5` 262K needles) |
| **`Qwen3.8-Flash-Next-QTIP-4bpw` / `3.4 bpw` WF** (`3.0–5.0 bpw` native safetensors) | `1× GB10` | Native chunked QTIP prefill (`16K`) | `39.7 tok/s` code / `25.1` prose (`3.4 bpw` WF, `55.98 GB` on-disk, `11.5s` boot, `30.8 GiB` free UMA at `C=4`) | Native `48L/512E` kernels | `qwen3.8-flash-next-qtip-4bpw-v133-local.yaml` + `scripts/quantize_qwen4_qtip.py --mixed-bpw 3.4 --water-filling` |
| **`Qwen3.8-Flash-Next-NVFP4`** | `1× RTX PRO 6000 (SM120)` | `30.9K` W4A8 / `34.3K tok/s` W4A4 | `370` code / `661–678` arith | `3,406 tok/s` (`C=64`) | `1M` YaRN4 verified (`3/3` PASS) |
| **`GLM-5.3-Flash-FQ4`** (`fq4-e8f16` `2.0–3.25 bpw`) | `1× GB10` | Grouped `FQ4` prefill | Hybrid `DFlash2 + ngram` | Concurrent MLA KV | `glm-5.3-flash-fq4-dflash2-local.yaml`; see [`FLUXQUANT4.md`](FLUXQUANT4.md) |
| **`DeepSeek-V4.1-Flash-Next`** (`FQ4` / `NVFP4`) | `1× GB10` | `512K` context MLA | Native MTP | `1×` spark run-alone | `deepseek-v4.1-flash-next.yaml` |
| **`DeepSeek-V4.1-Flash-1214`** (published shards, no conversion) | `1× GB10` | `~550` (`8.7K`) / `~745` (`34.5K`) / `~800 tok/s` (`59K`) | `9.5–15.1 tok/s` (DSpark) | `~10.6 tok/s` (`C=4`) | `deepseek-v4.1-flash-1214-single-spark.yaml`; experts read from local NVMe |

---

## 5. Quick Selection Guide: Which Format Should You Run?

1. **Best all-around speed + high-concurrency (`C=8`, agentic loops, `pass@k`):**
   - **`Qwen4-35B-A3B-QTIP-4bpw-LDLQ`** (Fast mode, zero env vars): **`217.3 tok/s` code**, **`426.3 tok/s` `C=8`**, `~19.3 GiB` GPU, `2.19 s` 16K TTFT.
   - Or **`Qwen4-35B-A3B-NVFP4-Hybrid`** if cold 16K–128K prefill latency (`~1.0 s` / `15.8K tok/s`) is your #1 bottleneck.
2. **Best accuracy (code audits, tricky math/logic, exact FP8 parity):**
   - **`Qwen4-35B-A3B-QTIP-5bpw` (LDLQ `damp=0.50`) + BF16-Dense**: **`97.7%` Top-1 / `100%` Top-5**, **`0.0197` mean KL (`0.165` max)** vs true `FP8 + BF16`, `100%` 8K/16K needles, `117.5 tok/s` code, `2.2×` faster 16K prefill than true FP8.
   - Use **Data-Free `5.0 bpw` + BF16-Dense** for lowest overall distribution divergence (**`0.0130` mean / `0.0014` median KL**) at `T > 0` sampling.
3. **Converting your own checkpoint to standalone native QTIP (`4.0` or `5.0 bpw`):**
   ```bash
   # Data-free standalone native 5.0 bpw QTIP checkpoint (~12 min on GB10):
   python3 scripts/quantize_qwen4_qtip.py \
     --src /path/to/Qwen4-35B-A3B-FP8 \
     --out /path/to/Qwen4-35B-A3B-QTIP-5bpw \
     --bits 5.0 --beam 16

   # Optional Block-16 LDLQ (W13 + per-expert W2) using real calibration activations:
   python3 scripts/quantize_qwen4_qtip.py \
     --src /path/to/Qwen4-35B-A3B-FP8 \
     --out /path/to/Qwen4-35B-A3B-QTIP-5bpw \
     --bits 5.0 --beam 16 --calib-dir /path/to/calib_acts --damp 0.50

   # Mixed-bit K2/K3/K4 (3.22 bpw average) routed MoE + native BF16/MXFP8 dense spine:
   python3 scripts/quantize_qwen4_qtip.py \
     --src /path/to/Qwen4-35B-A3B-FP8 \
     --out /path/to/Qwen4-35B-A3B-QTIP-3p22bpw \
     --mixed-bpw 3.22 --candidate-bpws 2.0,3.0,4.0 --beam 16
   ```
