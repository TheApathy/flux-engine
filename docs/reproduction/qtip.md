<p align="left"><a href="../../README.md"><b>← Flux Engine</b></a> · <a href="../README.md"><b>Documentation (<code>docs/</code>)</b></a> · <a href="README.md"><b>Reproduction Playbooks</b></a> · <b>QTIP Quantization Recipes</b></p>

# QTIP & QTIP-APEX Quantization Playbook

This guide documents how to reproduce all **Top 4** native QTIP / QTIP-APEX checkpoints served by **Flux Engine** on a single NVIDIA DGX Spark (`GB10`, `sm_121a`, `128 GiB` UMA), how to verify them with `flux-cli`, and how to safely reclaim disk space from superseded intermediate QTIP checkpoints without breaking shared engram shards.

Set your model root and scratch working directory before running the commands below:

```bash
export FLUX_MODELS_ROOT=/path/to/models
export QTIP_APEX_WORK_DIR=/tmp/dsv41_apex
export QTIP_APEX_LAB_DIR=/tmp/dsv41_formal_kl_lab
```

---

## 1. Recommended Top-4 QTIP Portfolio (Single DGX Spark)

If local NVMe storage is constrained, keep only the **Top 4** production QTIP checkpoints below — every older V1/V2 or sidecar variant is strictly superseded and can be regenerated from source using the recipes in Sections 2–4:

| Rank | Checkpoint Name | Model Family | Format / Bitrate | Weight Footprint (Standalone) | Companion Drafter | Why Keep |
| :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **1** | `DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3` | `deepseek_v41` (`384/384` experts, `0%` pruned) | `QTIP-APEX-V3` (`QTIPA002`, `1.30 bpw` eff., `B=1..7`) | `82.0 GiB` QTIP layers + `208.7 GiB` dense/MTP/NVMe engram shards (`290.7 GiB` total) | Built-in `DSpark MTP-QTIP-APEX` | Highest single-Spark DeepSeek-V4.1 intelligence (`91.06%` 4-suite avg: GSM8K `98.0%`, HumanEval `96.95%`, MBPP `94.0%`, BFCL v4 `75.29%`; mean KL `0.11636`) |
| **2** | `Qwen3.8-Flash-Next-QTIP-3p4bpw-WF` | `qwen4_exp` (`125B + 51B` PLE, `512E`) | Native QTIP mixed-bit reverse water-filling (`3.41 bpw` avg, `K3/K4`) | `110.5 GiB` | `Qwen3.8-Flash-Next-DFlash2` | Best single-Spark Qwen3.8-Flash-Next QTIP (`total_kl = 0.000090`, fits with full PLE + KV headroom) |
| **3** | `Qwen4-35B-A3B-QTIP-5bpw` | `qwen4_exp` (`35B-A3B`, `256E`) | Native QTIP uniform `5.0 bpw` (`bits_x2=10`) | `44.9 GiB` | `Qwen4-35B-A3B-DFlash2` / `Q4-DSpark-16` | Maximum-accuracy Qwen4-35B-A3B QTIP (`0.013` mean KL vs true `FP8+BF16` with `ATLAS_QWEN4_DENSE_NATIVE=1`) |
| **4** | `Qwen4-35B-A3B-QTIP-4bpw-LDLQ` | `qwen4_exp` (`35B-A3B`, `256E`) | Native QTIP uniform `4.0 bpw` (`bits_x2=8`) + Block-16 LDLQ | `41.1 GiB` | `Qwen4-35B-A3B-DFlash2` / `Q4-DSpark-16` | Fastest / smallest daily-driver Qwen4-35B-A3B QTIP with Hessian error diffusion |

Superseded variants that can be removed once reproduced or archived (and rebuilt any time using this guide):
- DeepSeek-V4.1 older iterations: `QTIP-APEX-72G-K384` (V1), `QTIP-APEX-K384` (V1), `QTIP-APEX-72G-V2`, `QTIP-APEX-75G-V2`, `QTIP-APEX-78G-V2`, `QTIP-APEX-K384-V2`.
- Legacy Qwen4 raw binary sidecar: `Qwen4-35B-A3B-QTIP-sidecar` (superseded by standalone `.safetensors` QTIP checkpoints).

---

## 2. Reproducing Qwen4-35B-A3B Native QTIP (`5bpw` and `4bpw-LDLQ`)

All standalone Qwen4 and Qwen3.8-Flash-Next native QTIP checkpoints are built by [`scripts/quantize_qwen4_qtip.py`](../../scripts/quantize_qwen4_qtip.py). The script auto-compiles the `sm_121a` CUDA Viterbi trellis encoder and emits drop-in HuggingFace `.safetensors` shards containing `qtip.hyb2048_lut` and per-layer `{lp}.mlp.experts.qtip_{w13,w2}_{q,rs}` tensors (zero sidecar env vars needed at serve time).

### Step 2.1 (Optional, required for `4bpw-LDLQ`): Capture Post-Norm MoE Calibration Activations

Run a short prefill pass with `ATLAS_DUMP_MOE_CALIB_DIR` against the FP8/BF16 source checkpoint to dump per-layer post-norm MoE input activations (`layer-XX.bf16`):

```bash
export ATLAS_DUMP_MOE_CALIB_DIR=/tmp/qwen4_moe_calib
flux-cli serve \
  "$FLUX_MODELS_ROOT/Qwen4-35B-A3B-FP8" \
  --bind 127.0.0.1 --port 8899
# Send a diverse calibration batch (code, math, prose, tool-use) to /v1/chat/completions,
# then stop the server once layer-00.bf16 .. layer-39.bf16 are populated.
```

### Step 2.2: Build `Qwen4-35B-A3B-QTIP-4bpw-LDLQ` (`4.0 bpw` + Block-16 LDLQ)

```bash
python3 scripts/quantize_qwen4_qtip.py \
  --src "$FLUX_MODELS_ROOT/Qwen4-35B-A3B-FP8" \
  --out "$FLUX_MODELS_ROOT/Qwen4-35B-A3B-QTIP-4bpw-LDLQ" \
  --bits 4.0 \
  --beam 16 \
  --calib-dir /tmp/qwen4_moe_calib \
  --damp 0.50 \
  --arch sm_121a
```

### Step 2.3: Build `Qwen4-35B-A3B-QTIP-5bpw` (`5.0 bpw` Native)

```bash
python3 scripts/quantize_qwen4_qtip.py \
  --src "$FLUX_MODELS_ROOT/Qwen4-35B-A3B-FP8" \
  --out "$FLUX_MODELS_ROOT/Qwen4-35B-A3B-QTIP-5bpw" \
  --bits 5.0 \
  --beam 16 \
  --arch sm_121a
```

> **Tip:** To serve standalone Qwen4 QTIP checkpoints at maximum FP8-parity accuracy (BF16 dense projections + BF16 LM-head while keeping routed MoE in QTIP), see [`recipes/flux-qwen4-35b-qtip-bf16dense.env`](../../recipes/flux-qwen4-35b-qtip-bf16dense.env) (the older `recipes/flux-qwen4-35b-qtip-dspark16.env` is legacy decode-only sidecar mode).

---

## 3. Reproducing Qwen3.8-Flash-Next Mixed-Bit QTIP (`3.4bpw-WF`)

`Qwen3.8-Flash-Next-QTIP-3p4bpw-WF` uses analytical reverse water-filling (`--water-filling --mixed-bpw 3.40`) over `K3/K4` (`3.0 / 4.0 bpw`) candidate rates across the 48 routed MoE layers while keeping the sensitive Shard-1 spine (attention/QSA, GDN, mHC, shared expert, router, LM-head, PLE) intact:

```bash
python3 scripts/quantize_qwen4_qtip.py \
  --src "$FLUX_MODELS_ROOT/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid" \
  --out "$FLUX_MODELS_ROOT/Qwen3.8-Flash-Next-QTIP-3p4bpw-WF" \
  --mixed-bpw 3.40 \
  --candidate-bpws 3.0,4.0 \
  --water-filling \
  --profile-name qtip-mixed-3.40bpw \
  --beam 16 \
  --arch sm_121a
```

Verify the emitted `$FLUX_MODELS_ROOT/Qwen3.8-Flash-Next-QTIP-3p4bpw-WF/width_profile.json` reports:
- `"average_bpw": 3.4083` (`total_bytes ≈ 51.46 GB` routed MoE payload)
- `"total_kl": 0.000090`

---

## 4. Reproducing DeepSeek-V4.1-Flash-1214 `QTIP-APEX-82G-V3` (`0%` Pruning)

`DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3` packs **all `384 / 384` experts across all `40` MoE layers (`0%` pruning)** into the coalesced `QTIPA002` (`PlaneU64V2`) layout consumed natively by `kernels/gb10/deepseek-v4.1/cb3/fq15_ternary_moe.cu` (symlink to `kernels/gb10/fluxquant4/fq15_ternary_moe.cu`).

### 4.1 Architecture & Exact Format Contract

| Parameter | Value |
| :--- | :--- |
| Source checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (FP8 / MXFP4 source) |
| Expert coverage | `384 / 384` experts × `40` layers (`0%` pruning) |
| Bit-rate ladder (`B` = bits per 2-weight trellis pair) | `B ∈ {1, 2, 3, 4, 5, 6, 7}` (`0.50` to `3.50` payload bpw) |
| Mean effective bitrate | `1.2958 bpw` (`1.2870 bpw` payload, `82.00 GiB` packed MoE) |
| Binary container | `fq15-k384/layers/layer-XX.qtipa` (`QTIPA002` coalesced `uint2[N/32][K/128][B][32]` + `f32 rscale[N]`) |
| 12-bit bijective codebook (`fq15-k384/qtip_lut4096_f16.bin`) | `16,384 B` (`4096 × 2 × f16` LE): `fib_2048x2 + mul_1297` (`2048` conditional-RMS χ(2) radial shells × antipodal `±p`, permuted by `(st * 1297 + 137) & 4095`; `4,096 / 4,096` unique FP16 pairs) |
| Hadamard gauge | `H_in = 1024`, `H_down = 256`, `row_only = true`, `vp_baked = true` |
| Hessian LDLQ shrinkage | Per-expert Ledoit-Wolf shrunk $H_{\text{dn}}$ and $H_{\text{in}}$ with `ldlq_lam_in = 0.12`, `ldlq_lam_dn = 0.12` (BOS tokens excluded from calibration) |
| Global `(b_gu, b_dn)` expert histogram (`15,360` experts total) | `(1,2): 3729`, `(2,2): 861`, `(2,3): 5320`, `(3,4): 3487`, `(3,5): 231`, `(4,5): 1300`, `(4,6): 83`, `(5,6): 272`, `(6,7): 77` |
| Speculative drafter | Built-in `fq15-k384/mtp/mtp-{0,1,2}.qtipa` (`DSpark MTP-QTIP-APEX`) |

### 4.2 End-to-End Packing Pipeline Stages

The complete `QTIP-APEX-V3` toolchain is checked in under [`scripts/qtip_apex_v3/`](../../scripts/qtip_apex_v3/README.md):

1. **Compile the `sm_121a` CUDA encoder (`qtip_apex_v3_enc.cu`):**
   `nvcc -O3 -arch=sm_121a --shared -Xcompiler -fPIC scripts/qtip_apex_v3/qtip_apex_v3_enc.cu -o "$QTIP_APEX_WORK_DIR/libqtip_apex_v3_enc.so"`
2. **Generate the `4096`-entry bijective LUT ([`build_bij4096_lut.py`](../../scripts/qtip_apex_v3/build_bij4096_lut.py)):** constructs 2,048 golden-angle conditional-RMS χ(2) pairs plus their antipodal negations (`±p`), normalizes to unit RMS (`1.0000`), and assigns state `st ∈ [0, 4096)` via `(st * 1297 + 137) & 4095`.
3. **Collect BOS-excluded Hessians, `X_cal` activations & 40-layer KL sensitivity:** run the workspace Rust examples `dsv41_collect_hessians` (with `--dump-x-cal`, producing `$QTIP_APEX_WORK_DIR/hessians/expert_stats.json` and `$QTIP_APEX_WORK_DIR/xcal_v3/`) and `dsv41_formal_kl_lab` (producing `$QTIP_APEX_LAB_DIR/sensitivity_40L.json`), then optionally run [`verify_v3_l16_gate.py`](../../scripts/qtip_apex_v3/verify_v3_l16_gate.py) (`--parity-only` for standalone `B=1..7` bit-exact `max_abs_err == 0.0` verification, or full mode with Layer-16 calibration dumps).
4. **Solve the global `82.00 GiB` Lagrangian bit allocation ([`solve_apex_v3_allocation.py`](../../scripts/qtip_apex_v3/solve_apex_v3_allocation.py)):** solves the discrete marginal-distortion knapsack across all `40 × 384 = 15,360` experts to exactly `88,046,753,920` bytes (`82.00 GiB`) with `0%` pruned experts (minimum pair `(1, 2)`).
5. **Pack all 40 layers into `QTIPA002` ([`pack_dsv41_1214_apex_v3.py`](../../scripts/qtip_apex_v3/pack_dsv41_1214_apex_v3.py)) & align router weights + bias ([`calibrate_router_v3.py`](../../scripts/qtip_apex_v3/calibrate_router_v3.py)):** applies `H_in=1024` / `H_down=256` Hadamard transforms with `VP` baked, runs Block-16 LDLQ + 12-bit Viterbi trellis encoding, emits `fq15-k384/layers/layer-{00..39}.qtipa` + `manifest.json`, calibrates each layer's `ffn.gate.weight` + `ffn.gate.bias`, and preserves MLA attention, embeddings, LM-head, MTP (`fq15-k384/mtp/*`), and SSD-streamed engram shards (`model-00047-of-00048.safetensors` & `model-00048-of-00048.safetensors`, `190 GiB` combined).

---

## 5. Safely Cleaning Up Superseded DeepSeek QTIP Directories (Hardlink/Symlink Checklist)

Because `DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3` may share the `190 GiB` NVMe engram shards (`model-00047` / `model-00048`), dense shards, or `fq15-k384/mtp/` with earlier checkpoints via file or directory symlinks, **always materialize every symlink into direct hardlinks BEFORE removing older directories**:

```bash
# 1. Verify which symlinks inside 82G-V3 point to another checkpoint directory:
find "$FLUX_MODELS_ROOT/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3" -type l -ls

# 2. Replace every file and directory symlink inside 82G-V3 with direct hardlinks
#    (zero extra disk cost on the same filesystem; falls back to copy2 across filesystems):
python3 - "$FLUX_MODELS_ROOT/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3" <<'PY'
import os, pathlib, shutil, sys

def link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

root = pathlib.Path(sys.argv[1])
while True:
    links = [p for p in sorted(root.rglob("*")) if p.is_symlink()]
    if not links:
        break
    for p in links:
        target = p.resolve(strict=True)
        tmp = p.with_name(p.name + ".materialize_tmp")
        if target.is_dir():
            tmp.mkdir(parents=True, exist_ok=True)
            for child in sorted(target.rglob("*")):
                rel = child.relative_to(target)
                out = tmp / rel
                src = child.resolve(strict=True)
                if src.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                else:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    link_or_copy(src, out)
            p.unlink()
            tmp.rename(p)
        else:
            link_or_copy(target, tmp)
            os.replace(tmp, p)
        print(f"materialized: {p.relative_to(root)}")
PY

# 3. Confirm ZERO symlinks remain inside 82G-V3 before deleting any older directory:
test -z "$(find "$FLUX_MODELS_ROOT/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3" -type l)" && echo "STANDALONE OK"
```

Once `STANDALONE OK` prints, older superseded DeepSeek QTIP directories (`72G-K384`, `72G-V2`, `75G-V2`, `78G-V2`, `K384`, `K384-V2`) can be removed safely, freeing ~`350 GiB` while keeping `82G-V3` (`290.7 GiB` including engram shards) 100% intact.

---

## 6. Verifying & Switching Models with `flux-cli`

```bash
# List all ready models, standard/uncensored mode labels, and companion drafters
flux-cli models

# Interactively pick from ready models (or switch directly with offload-first)
flux-cli switch
flux-cli switch DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3 --offload-first

# Release 100% of GPU/UMA weights without shutting down flux-server
flux-cli offload
```
