<p align="left"><a href="../README.md"><b>← Flux Engine</b></a> · <a href="README.md"><b>Documentation Index</b></a> · <b>FluxQuant-4 (<code>fq4-e8f16</code>)</b></p>

# FluxQuant-4 (`fq4-e8f16`): Zero-Pruning Sub-2.2 bpw Lattice MoE Quantization

**FluxQuant-4 (`fq4-e8f16`)** is Flux Engine's native low-bit vector-quantization format for frontier-scale Mixture-of-Experts models (`300B–600B+` parameters) on unified-memory NVIDIA Blackwell (`GB10` / `sm_121a`, `119.7 GiB` UMA, `273 GB/s` LPDDR5X) and discrete Blackwell (`sm_120a`).

It keeps **100% of routed experts active (`0%` expert pruning)** while fitting a `320B` MoE (`GLM-5.3-Flash`, `288/288` experts) completely resident inside single-node GB10 UMA (`84.4–87.4 GiB` resident, `0.08660` Mean Forward KL) — and scales to `545B` MoEs (`DeepSeek-V4.1-Flash`, `384/384` experts) via 4096B page-aligned zero-page-cache tiered UMA + NVMe residency.

---

## 1. Format & Quantization Architecture

### 1.1 Hadamard Matrix Gauge + Gosset $E_8$ Lattice (`E8-16` / Adaptive `w2-E8-24`)
Every routed expert weight matrix (`w1`, `w3`, `w2`) is rotated by a deterministic 128-wide randomized Walsh-Hadamard matrix gauge ($Q_{\text{out}} W Q_{\text{in}}^T$) to flatten channel outliers into isotropic Gaussian blocks, then quantized in 8-dimensional blocks onto the **Gosset $E_8$ lattice**:

- **Base rate (`E8-16`, `2.0625 bpw`):** 16-bit $E_8$ lattice codeword per 8 weights (`2.0 bpw`) + shared FP16 per-group scale (`g = 64` or `128`). Fixed-rate layout eliminates variable-length entropy decode overhead and enables direct `uint4` coalesced loads at hardware memory bandwidth.
- **Adaptive per-expert residual bitplane (`E8-24`, `3.0625 bpw`):** Sensitive projections — scored per layer by combined router bias frequency and calibration activation Hessian importance — carry a 1-byte/8-weight nested $E_8$ residual bitplane (`+1.0 bpw`) scaled by per-expert `expert_res_beta[e]`.
  - Experts with `expert_res_beta[e] == 0.0` incur **zero storage and zero runtime branch cost** (`has_res` is warp-uniform per expert CTA).
  - Supports both **`w2`-only adaptive allocation** (protecting `down_proj` against 2-bit collapse, matching `tekosML/Qwen4-35B-A3B-EXL3-16GB`'s no-2-bit-`down_proj` principle) and **mixed `k2`/`k3` per-expert allocation** across `w1`/`w3`/`w2` (matching `kindlingai/glm-5.3-exlr8-k2-k3-k4`).
  - For **`GLM-5.3-Flash`** (`42` MoE layers × `288` experts = `12,096` experts), allocating `w2-E8-24` to `4,320` router+Hessian top experts (`256/288` on sensitive edge layers L3–5 & L42–44; `192/288` on L6, L8, L40–41; `72/288` on interior KDA; `40/288` on interior DSA) with **Full-Matrix `K × K` (`4096×4096` / `2048×2048`) Block-64 LDLQ** (`cuSOLVER` FP64 reverse Cholesky, `rel_damp = 0.75`, `28K` diverse calibration activations + `65/35` chat/general router blend) yields **`2.184 bpw` overall (`77.402 GiB`)**, **`0.08660` Mean Forward KL**, **`0.3325` Max KL**, **`91.67%` Top-1**, and **`0.9356` Logit Pearson** (`100%` UMA-resident on 1× DGX Spark).
  - For **`DeepSeek-V4.1-Flash`** (`40` MoE layers × `384` experts = `15,360` experts, `545B`), protecting **100% of `w2` (`384/384`) at `3.06 bpw`** plus **full `3.06 bpw` (`w1` + `w3` + `w2`) on the top `128/384` router-biased hot experts per layer** yields **`2.627 bpw` overall (`178.51 GB` / `166.25 GiB`, saving `25.2 GB` vs `DFloat4`)**, **`0.07177` Mean Forward KL**, **`95.83%` Top-1 Match**, and **`2.91×` faster MoE decode** (`420.0 us/layer` vs `1,224.2 us/layer`).
- **Calibration, Refit & Future Zero-Byte Tuning (`atlas-quant`):**
  1. Calibration activation Hessian $H = X^T X + \lambda_{\text{damp}} I$ per layer and projection.
  2. Exact Cholesky LDLQ Schur-diagonal error feedback across input groups.
  3. 2-pass Rayleigh scale refit + block-Hessian coordinate-descent polish.
  4. *(Optional future lever, informed by `glm-5.3-exlr8@golden-beta` `qh280`/`qh387`):* Post-quantization LayerNorm tuning (`input_layernorm` / `post_attention_layernorm` / `q_a_layernorm` / `kv_a_layernorm`) can trim an additional `-1%` to `-2.7%` KL at zero extra VRAM or runtime cost.

### 1.2 Spine, Drafter, MoE Engine & `FP8_LATENT` DSA KV
- **Non-routed target spine (`spine/`):**
  - Norms, embeddings, router gates, small projections, and attention biases remain lossless `BF16` / `F32`.
  - Supports load-time quantization into either **Hadamard-128 `NVFP4`** (`ATLAS_GLM53_FQ4_BF16_SPINE=nvfp4`, **`6.96 GiB`**, `887` BF16/F32 + `1` MXFP8 + `222` NVFP4 tensors — default in both built-in `GLM-5.3-Flash-FQ4` recipes) or **OCP `MXFP8`** (`9.97 GiB`, `223` MXFP8 tensors; `lm_head` chunk-streamed `16,384` rows/chunk).
  - **V2 Zero-SMEM `FP16x2` NVFP4 Small-`M` GEMV (`glm53_fq4_spine_rot_f16_sm121` + `glm53_fq4_spine_nvfp4_gemv_m{1,5,8}_sm121`):** 8-warp (`block=256`), zero-SMEM, zero-barrier `uint4` + `cvt.rn.f16x2.e2m1x2` + `__hfma2` with overflow-proof per-row `amax/256` scaling, achieving **`231 GB/s` at `M=1` (`1.78×` faster than MXFP8)** and **`184 GB/s` at `M=5` (`1.42×` faster than MXFP8)** while preserving **`0.1037` Mean KL / `91.67%` Top-1 / `100%` Top-5**.
- **Full-NVFP4 `DFlash2` Speculative Drafter (`ATLAS_GLM53_DFLASH2_BF16_MLP=nvfp4`):**
  - Compresses all 26 drafter projections (`1,920 MiB` BF16) into a single **`546.4 MiB`** device slab (`+1,373.6 MiB` UMA reclaimed vs BF16, `-112.5 MiB` vs `hybrid` `658.9 MiB`), using the same V2 `FP16x2` NVFP4 GEMV kernels.
  - Combines **zero-sync `KV_PREFIX=1`** (`cuMemsetD32Async` anchor staging + single `copy_d2h_pair_on_stream`), **sliced `lm_head` / `topk` / selector** (`serving_head_rows=4` hits the faster `m5` kernel instead of `m8`), and a **12-slot CUDA graph cache** (`5` body + `7` per-width tail slots).
- **V2/V3 Unified Flattened-CSR MoE & Non-MoE Kernels:**
  - `glm53_fq4_csr_bucket_prefill_sm121` emits flattened `BM=64` worklists (`work_eid`, `work_row_start`, `work_cnt`, `d_num_chunks`) consumed by `fq4_e8f16_moe_sm121` with cooperative 1× CTA SMEM `A`-tile staging + `st.global.cs` streaming output stores for `2048`-row layer-major prefill, and a **zero-barrier L1-cached `execute_e8f16_tile_csr_small_m` fast path (`cnt <= 16`)** for `DFlash2` verify and `C=2..8` batched decode.
  - Non-MoE prefill & decode acceleration: `cuBLASLt` `f32_gemm_act_weight_t(16,24,16)` prewarm (`-134 ms` Layer-0 cold-start), 8-warp `glm53_dsa_dense_causal_fast` (`BF16` + `FP8`), 128-token tiled fused KDA conv, CTA-wide 1× KDA RR column norm, token-major vectorized `dsa_absorb_{key,value}_bank_tm_small_m`, and fused deterministic `dsa_indexer_kg_bf16_small_m`.
- **`FP8_LATENT` Per-Row-Scaled DSA KV Cache (`ATLAS_GLM53_DSA_KV_FP8=1`):**
  - Quantizes the 11 DSA layers' compressed KV latent (`512`-dim) + RoPE key (`64`-dim) to E4M3 FP8 with per-row FP32 scales, cutting total GLM-5.3 KV footprint by **46.7%** (`6,383 B/tok` vs `11,971 B/tok` BF16).
  - Fits a **`64K × C=8 = 524,288`-token KV pool** in `4,680 MiB` arena (`READY memavail = 7,378 MiB`, `0` breaches) and supports up to **`768K × C=1`** (`5,234 MiB` arena) on a single `119.7 GiB` DGX Spark with **`0.1135` Mean KL / `87.50%` Top-1 / `100%` Top-5**.

---

## 2. On-Disk Checkpoint Layout & Natural Flux Integration

Flux automatically detects FluxQuant-4 checkpoints at load time with no manual `--quantization` override:

```text
<model_dir>/
├── config.json
├── tokenizer.json / tokenizer_config.json / generation_config.json
├── spine/                          # Standalone checkpoints (e.g., GLM-5.3-Flash-FQ4)
│   ├── spine-global.safetensors
│   └── spine-layer-00..44.safetensors
└── fq4-k<E>/                       # Routed MoE pack (e.g., fq4-k288, fq4-k384)
    ├── manifest.json               # format: "<family>-fq4-e8f16-k<E>" or "<family>-fq4-df4-k<E>"
    └── layers/
        └── layer-XX.safetensors    # 4096B page-aligned [w1 | w3 | w2] expert bundles + metadata
```

### Automatic Engine Integrations
- **Format auto-detection (`serve_load.rs`, `fq4_arena.rs`, `glm53_fq4.rs`, `model/dsv41.rs`):**
  - `GLM-5.3-Flash-FQ4` is detected automatically whenever `fq4-k288/manifest.json` and `spine/spine-global.safetensors` exist; `DeepSeek-V4.1` automatically prefers `fq4-k384/manifest.json` over `k154-cb3/`.
  - `Fq4ExpertArena` inspects `manifest.json` (`*-fq4-e8f16-*` vs `*-fq4-df4-*`) and selects the matching `fq4_e8f16_moe_sm121` or `fq4_dfloat4_moe_sm121` kernel path automatically.
- **Zero-waste UMA allocators (`fq4_arena.rs`):**
  - `MetaSlabAllocator` packs all metadata across all layers into `32 MiB` device slabs (**`3` slabs = `96.0 MiB`** across 42 layers, reclaiming `+2.48 GiB` of Tegra 2 MiB allocation rounding).
  - `RollingSlabPacker` packs variable-sized (`E8-16` + `w2-E8-24`) 4096B-aligned expert bundles into `<= 88 MiB` slabs with zero tail waste.
  - When the full pack fits inside `free_uma - headroom`, **100% of experts pin permanently in UMA** (`0` LRU slots, `0` NVMe I/O); when a larger model (e.g., `545B` DeepSeek-V4.1) exceeds single-node UMA, `Fq4ExpertArena` automatically partitions router-bias-ranked hot experts into pinned UMA + a dynamic GPU-UMA LRU tier (`>= 48` slots/layer) backed by `pread` + `POSIX_FADV_DONTNEED` (zero Linux page-cache growth).
- **Pre-load fit estimation (`FLUX_FIT_CHECK`):** `fit_estimate.rs` natively reads `fq4-k*/manifest.json` (`total_pack_bytes`) and `spine/*.safetensors` to estimate peak UMA residency before allocation.
- **Built-in recipes & profiles:** Registered in `crates/spark-server/src/recipe/builtin/` so Flux's model library, TUI, and `spark serve` pick up the tuned profile automatically by checkpoint directory name:
  - `glm5.3/glm-5.3-flash-fq4-local` (`GLM-5.3-Flash-FQ4`, target-only)
  - `glm5.3/glm-5.3-flash-fq4-dflash2-local` (`GLM-5.3-Flash-FQ4` + Hybrid `DFlash2` + lossless `--dflash --ngram`)

---

## 3. Serving Commands & Controls

### One-Command Serving (Target-Only — GLM-5.3-Flash & DeepSeek-V4.1-Flash)
```bash
# GLM-5.3-Flash-FQ4 (320B, 288/288 experts 100% UMA-resident, 64K x C=8 = 524K FP8 DSA KV pool)
spark serve /home/flocka/models/GLM-5.3-Flash-FQ4 \
  --bind 127.0.0.1 --port 8888 \
  --max-seq-len 65536 --max-batch-size 8 --max-num-seqs 8 \
  --oom-guard-mb 6144

# DeepSeek-V4.1-Flash (545B, 384/384 active experts, auto-detects fq4-k384/)
spark serve /home/flocka/models/DeepSeek-V4.1-Flash-Next-DGX-Spark-512K \
  --bind 127.0.0.1 --port 8888 \
  --max-seq-len 8192 --max-batch-size 1 \
  --kv-cache-dtype bf16 --oom-guard-mb 6144
```

### Speculative Serving (Full-NVFP4 `DFlash2` + Lossless Prompt-Lookup `--dflash --ngram`)
```bash
FLUX_MEM_FLOOR_MIB=6144 \
ATLAS_GLM53_UNVALIDATED_BRINGUP=1 \
spark serve /home/flocka/models/GLM-5.3-Flash-FQ4 \
  --bind 127.0.0.1 --port 8888 \
  --max-seq-len 2048 --max-batch-size 1 \
  --oom-guard-mb 6144 \
  --dflash --ngram \
  --draft-model /home/flocka/models/GLM-5.3-Flash-DFlash2-bf582e4 \
  --dflash-gamma 8 --glm-dflash-max-drafts 4 --dflash-window-size 2048
```
- Built-in recipe `glm-5.3-flash-fq4-dflash2-local` defaults to `--glm-dflash-max-drafts 4` (`ATLAS_GLM53_PREFIX_COMMIT_ROWS=4`, `ATLAS_GLM53_DFLASH2_BF16_MLP=nvfp4`, `ATLAS_GLM53_DFLASH2_KV_PREFIX=1`) because `M=5` hits the fast `m5` NVFP4 spine GEMV (`184 GB/s`), reads `~30` unique routed experts vs `~46` at `M=8`, and slices `lm_head` to `4` rows (`30.1 tok/s` code, `28.2 tok/s` prose, `792 tok/s` prefill).
- Use `--glm-dflash-max-drafts 7` (`ATLAS_GLM53_PREFIX_COMMIT_ROWS=7`) for verbatim code edits with high N-gram match rates (`41.3 tok/s` verbatim edit).

### Environment Controls (All Catalogued in `env_catalog.tsv`)
| Variable | Default | Purpose |
|---|---|---|
| `ATLAS_FQ4_RESIDENT_EXPERTS` | auto-fit | Override pinned + LRU resident expert slots per layer (`ATLAS_DSV41_FQ4_RESIDENT_EXPERTS` accepted as legacy alias). |
| `ATLAS_FQ4_MIN_HEADROOM_GB` | `4.0` (GLM) / `16.0` (DSV41) | Minimum free UMA headroom preserved when sizing `Fq4ExpertArena`. |
| `ATLAS_FQ4_WIDTH_PROFILE` | `full` (`auto` in recipes) | `EXLR8`-style load-time bitplane profile (`full`, `e8-16`/`k2`, `auto`, or named `manifest.json` `width_profiles` entry). `auto` dynamically trims lowest-priority interior `w2-E8-24` residuals (zero re-quantization) so 100% of experts stay UMA-resident while honoring `FLUX_MEM_FLOOR_MIB`. |
| `ATLAS_GLM53_DSA_KV_FP8` | `0` (`1` in target recipe) | Enable `FP8_LATENT` per-row-scaled DSA KV cache (`6,383 B/tok`, `-46.7%` KV memory; enables `64K × C=8` or `768K × C=1` on 1× DGX Spark). |
| `ATLAS_GLM53_DFLASH2_BF16_MLP` | `hybrid` (`nvfp4` in recipe) | `DFlash2` quantization mode: `nvfp4` (`546.4 MiB`, V2 `FP16x2` GEMV), `hybrid` (`658.9 MiB`), `mxfp8` (`992.6 MiB`), or `1` (full BF16, `1,920 MiB`). |
| `ATLAS_GLM53_FQ4_BF16_SPINE` | `mxfp8` (`nvfp4` in recipes) | Target spine mode: `nvfp4` (`6.96 GiB`, V2 `FP16x2` GEMV), `mxfp8` (`9.97 GiB`), `hybrid`, or `1` (full BF16). |
| `ATLAS_GLM53_FQ4_MAX_BATCH` | `1` (`8` in target recipe) | Pre-allocated concurrent batch width for `Fq4` MoE CSR buffers and per-slot decode routing (`C=1..8`). |
| `ATLAS_GLM53_FQ4_BF16_LM_HEAD` | `0` | Keep `lm_head` in BF16 instead of chunked OCP `MXFP8`. |

---

## 4. Quantization & Verification Tooling

All converters and full-vocabulary KL gates ship inside the workspace:

- **GLM-5.3-Flash (`320B`, `288/288` experts):**
  - End-to-end conversion from upstream checkpoint: `crates/atlas-quant/examples/convert_glm53_fq4_k288.rs`
  - Fast GPU UMA adaptive `E8-16` / `w2-E8-24` LDLQ transcoder: `crates/atlas-quant/examples/transcode_glm53_fq4_uma.rs`
  - 45-layer full-vocabulary (`V = 154,880`) teacher-forced KL gate: `crates/spark-model/examples/glm53_kl_gate.rs`
- **DeepSeek-V4.1-Flash (`545B`, `384/384` experts):**
  - Upstream `MXFP4` GPU converter: `crates/atlas-quant/examples/convert_dsv41_fq4_k384.rs`
  - Local GPU adaptive `E8-16` / `E8-24` atomic in-place transcoder: `crates/atlas-quant/examples/transcode_dsv41_fq4_e8f16.rs`
  - Layer-0 GPU parity & latency microtest (`Decode == Verify == Prefill`): `crates/spark-model/examples/dsv41_fq4_layer0_microtest.rs`
  - 40-layer full-vocabulary (`V = 129,280`) teacher-forced KL gate: `crates/spark-model/examples/dsv41_kl_gate.rs`

```bash
# Verify 45-layer GLM-5.3-Flash-FQ4 against the exact BF16 reference logits
ATLAS_TARGET_MODEL=glm5.3-flash ATLAS_TARGET_QUANT=exl3 \
  cargo run --release -p spark-model --example glm53_kl_gate

# Verify 40-layer DeepSeek-V4.1-Flash (`dsv41-fq4-e8f16-k384`) against the unpruned MXFP4 oracle
ATLAS_TARGET_MODEL=deepseek-v4.1 ATLAS_TARGET_QUANT=cb3 \
  cargo run --release -p spark-model --example dsv41_kl_gate
```

---

## 5. Verified Measurements (Single DGX Spark, `sm_121a`, `273 GB/s`)

### 5.1 `GLM-5.3-Flash-FQ4` (`320B`, `288/288` Active Experts, `0%` Pruning)

#### Accuracy (`glm53_kl_gate`, `V = 154,880`, 24 multi-domain positions + 440 unseen Chat/Raw PPL tokens)
| Checkpoint | Resident UMA | Mean Forward KL | Max KL | Top-1 | Top-5 | Logit Pearson | Unseen PPL (`440` tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw` | `100.77 GiB` | `0.0945` nats | — | — | — | — | — |
| `GLM-5.3-Flash-FQ4` (legacy `128×128` Blk-LDLQ, `3.6K` cal) | `85.8 GiB` | `0.08884` nats | `0.4851` | `87.50%` (`21/24`) | `100%` | `0.927084` | `4.5658` (`7.85` raw) |
| **`GLM-5.3-Flash-FQ4` (`MXFP8` spine + `BF16` KV, `Full-K` LDLQ)** | **`87.4 GiB`** | **`0.08660` nats** | **`0.3325` (`-31.5%`)** | **`91.67%` (`22/24`)** | **`100%`** | **`0.935638` (`+0.0086`)** | **`4.1602` (`-8.9%`; `6.35` raw `-19.1%`)** |
| **`GLM-5.3-Flash-FQ4` (`V2 NVFP4` spine + `BF16` KV, DFlash2 recipe)** | **`84.4 GiB`** | **`0.10367` nats** | — | **`91.67%` (`22/24`)** | **`100%`** | **`0.9286`** | — |
| **`GLM-5.3-Flash-FQ4` (`V2 NVFP4` spine + `FP8_LATENT` KV, target recipe)** | **`84.4 GiB`** | **`0.11351` nats** | — | **`87.50%` (`21/24`)** | **`100%`** | **`0.9241`** | — |

#### Measured Serving Throughput (`spark serve`, 1× DGX Spark, `FLUX_MEM_FLOOR_MIB=6144`, `0` Suspect Replies)
| Built-in Recipe | Configuration | Cold Prefill (`tok/s`) | `C=1` Decode (`tok/s`) | Concurrent Decode (`C=2 / C=4 / C=8`) | Startup `MemAvailable` |
|---|---|---:|---:|---:|---:|
| **`glm-5.3-flash-fq4-local`** *(Target-Only)* | `V2 NVFP4` spine + `FP8_LATENT` DSA KV (`64K × 8 = 524K` pool), `R=2048` SMEM-CSR MoE | **`804.7`** (`2.8K`) / **`825.6`** (`11.3K`) / **`827.3`** (`22.1K`) / **`813.8`** (`45.4K`) | **`17.87`** (`89%` roofline; `14.29` @ `45.4K`) | **`26.64` / `38.77` / `47.66`** (`13.26` / `9.64` / `5.93` per stream) | **`7,378 MiB`** (`0` breaches) |
| **`glm-5.3-flash-fq4-dflash2-local`** *(Speculative)* | `V2 NVFP4` spine + full-`NVFP4` `DFlash2` (`546.4 MiB`, `drafts=4`, `KV_PREFIX=1`, sliced `lm_head`) + N-gram, `4,320/4,320` `w2-E8-24` intact | **`791.5`** (`1.5K`, `6.4×` vs `123`) | **`30.13`** code (`+60%`) / **`28.15`** prose (`+113%`) | *(single-stream speculative)* | **`7,713 MiB`** (`0` breaches) |
| **`768K` Extreme Context** *(Override)* | `ATLAS_FQ4_WIDTH_PROFILE=e8-16` + `FP8_LATENT` DSA KV (`--max-seq-len 786432`, `5,234 MiB` arena, `R=1024`) | `TTFT 300 ms` (smoke) | **`17.46`** (`768K` pool live) | `C=1` | **`7,525 MiB`** (`+1,381 MiB` headroom, `0` breaches) |

#### Live Speculative Decode (`spark serve`, `--dflash --ngram`, `FLUX_MEM_FLOOR_MIB=6144`)
| Configuration | `DFlash2` Proposal | `wide_stage` Verify | `commit_total` | Verbatim Edit (N-gram) | Rust Edit (N-gram) | Algebra CRT (Cold) | Idiomatic Rust (Cold) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `drafts=4` (`M=5`) | `9.7 ms` (Hybrid) | **`125.0–126.9 ms`** (`min 111.2 ms`) | `~2.5 ms` | *(cap ~39 tok/s)* | **`35.2 tok/s`** (`4.00/4.00` acc) | `26.2 tok/s` | `18.8 tok/s` |
| `drafts=7` (`M=8`) | **`9.70–9.80 ms`** (`min 9.44 ms`) | `157.9–158.7 ms` (`min 141.6 ms`) | **`3.09 ms`** | **`41.3 tok/s`** (`38/42` zero-GPU N-gram steps, `7.52` tok/step) | `33.3 tok/s` (`25/37` N-gram steps) | **`29.2 tok/s`** | **`19.9 tok/s`** |

#### Official `lil-bench` (`llm-inference-bench v0.7.9`, `C=1`, `ATLAS_THINK_SPEC=1`, `LAYER_MAJOR_PREFILL=1` `64` rows, `hybrid` spine)
| Metric | Before (`THINK_SPEC=0`, `WIDE_PREFILL=8`) | **Optimized (`THINK_SPEC=1`, `LAYER_MAJOR=64`, `hybrid` spine)** | Gain |
|---|---:|---:|---:|
| **Speculative Token Coverage** | `8.8%` (`456 / 5,155`) | **`99.87%`** (`6,678 / 6,687`, `52.2%` accept = `3.09 tok/step`) | **`11.3×`** |
| **Prefill `512` / `1k`** | `37.0` / `~30.5 tok/s` | **`128.0` / `123.0 tok/s`** (`TTFT = 3.99s / 8.29s`) | **`3.5×–4.0×`** |
| **Sustained Decode (`0 / 512 / 1k`)** | `12.46 / 12.96 / — tok/s` | **`21.94 / 16.95 / 14.47 tok/s`** | **`1.31×–1.76×`** |
| **Coding Peak (`2/2` runs, `0` CJK)** | `13.30 tok/s` (`TTFT 0.78s`) | **`27.46 tok/s`** (`TTFT 0.36s`) | **`2.06×`** |
| **`hotel-lights` (`1,800` tok)** | `12.78 tok/s` (`TTFT 2.76s`) | **`21.70 tok/s`** (`TTFT 0.95s`) | **`1.70×`** |
| **Startup `MemAvailable`** | `7,369 MiB` | **`8,207 MiB`** (`+2,063 MiB` headroom, `0` breaches) | **`+838 MiB`** |

#### Zero-Sync GPU Grouped Prefill (`256`-Row Layer-Major + `ATLAS_FQ4_WIDTH_PROFILE=auto`, Pure `MXFP8` Spine)
- Adding `glm53_fq4_compact_prefill_slots_sm121` + `forward_grouped_prefill_resident_zero_sync` removes all 42 per-layer host syncs / 294 D2H+H2D transfers per chunk, quantizes each token once (`8×` less Hadamard+NVFP4 work), and expands layer-major prefill from `64` → `256` rows (`3.4×` less MoE weight traffic) with **bit-exact KL parity** (`0.08660` Mean KL, `0.3325` Max KL, `91.67%` Top-1, `0.935638` Pearson):
  - **Cold Prefill (`548` / `1,119` tok):** **`210.1` / `268.6 tok/s`** (`TTFT = 2.61s / 4.17s` — **`1.64×` / `2.18×` faster** than `64`-row `128.0 / 123.0 tok/s`).
  - **Live Speculative Decode (`DFlash2 + N-gram`, `drafts=4`):** **`23.31 tok/s`** (Rust code), **`21.23 tok/s`** (`548` ctx), **`19.64 tok/s`** (`1,119` ctx), **`17.08 tok/s`** (short prose), **`Suspect characters: PASS (0 replies)`**.
  - **UMA Safety (`FLUX_MEM_FLOOR_MIB=6144`):** `AutoFit` automatically trims interior `w2-E8-24` residuals when host RAM is tight (`READY memavail_mib=7073`, `288/288` experts 100% resident, `0` `MEM_FLOOR_BREACH`).

#### Roofline Physics Notes (`GB10`, `273 GB/s` LPDDR5X)
- `fq4_e8f16_moe_sm121` achieves **`226–279 GB/s` (`83–100%` of GB10 peak)**; small-`M` `MXFP8` spine GEMV achieves **`233–396 GB/s`**.
- An `M = 8` (`drafts = 7`) verify step reads ~22–25 GB across 42 MoE layers + spine (`~140–160 ms` physical floor → `50.6 tok/s` hard 100%-acceptance ceiling; **`41.3 tok/s` achieves `82%` of that ceiling**).

---

### 5.2 `DeepSeek-V4.1-Flash` (`545B`, `384/384` Active Experts, `0%` Pruning)

#### Pack & Kernel Comparison (`dsv41-fq4-e8f16-k384` vs Legacy `dsv41-fq4-df4-k384`)
| Metric | Legacy `DFloat4` (`k384`) | **`dsv41-fq4-e8f16-k384` (Hot-128 Full `E8-24` + 100% `w2-E8-24`)** |
|---|---:|---:|
| **40-Layer Pack Size** | `203.71 GB` (`~2.97 bpw`) | **`178.51 GB` (`166.25 GiB`, `2.627 bpw`, `-25.2 GB` saved)** |
| **UMA Metadata Footprint** | `2.80 GB` | **`160.0 MiB` (`5` slabs via `MetaSlabAllocator`, `-94.3%`)** |
| **Weight SQNR (`w1 / w3 / w2`)** | — | **`11.53 / 11.52 / 15.20 dB`** (`15.20 dB` on all 3 matrices for top-128 hot experts) |
| **`T=1` Layer-0 MoE Latency** | `1,224.2 us/layer` (`48.97 ms/tok`) | **`420.0 us/layer` (`16.80 ms/tok` — `2.91×` faster)** |
| **`Decode == Verify == Prefill`** | `cos = 1.000000` (`99.00 dB`) | **`cos = 1.000000` (`99.00 dB`)** |

#### Accuracy (`dsv41_kl_gate`, `V = 129,280`, 24 multi-domain positions vs Exact Unpruned `MXFP4` Oracle)
| Metric | `dsv41-fq4-e8f16-k384` (`384/384` Active Experts) |
|---|---:|
| **Mean Forward KL** | **`0.07177` nats** |
| **Median Forward KL** | **`0.00862` nats** |
| **P90 / Max Forward KL** | **`0.16867` / `0.45231` nats** |
| **Mean Reverse KL / JSD** | **`0.08031` / `0.01671` nats** |
| **Top-1 Argmax Match** | **`95.83%` (`23/24`)** |
| **Top-1 in Candidate Top-5** | **`100.00%` (`24/24`)** |
| **Mean Logit Pearson** | **`0.955586`** |

#### Live Single-Spark Serving & Official `lil-bench` (`spark serve`, `0%` Pruning, `FLUX_MEM_FLOOR_MIB=6144`)
- Auto-detected `fq4-k384/manifest.json` (`fq4_e8f16_moe_sm121`), `0` `MEM_FLOOR_BREACH`, `READY memavail_mib=7899` (`97` pinned + `48` LRU = `145/384` UMA slots, `78.90 GB` resident with `ATLAS_FQ4_MIN_HEADROOM_GB=8.0`).
- Official `lil-bench matrix` (`C=1`, `0 / 2k / 4k`): **`42.0 / 51.0 tok/s` prefill** (`TTFT = 49.97s / 80.61s`), **`1.32 / 1.33 / 1.28 tok/s` sustained decode** (`0%` context-depth degradation from `0` to `4k`; NVMe cold-expert `pread` latency dominates over the `16.8 ms/tok` GPU MoE compute on single-Spark `545B > 119.7 GiB` UMA).
