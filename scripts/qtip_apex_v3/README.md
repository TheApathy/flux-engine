<p align="left"><a href="../../README.md"><b>← Flux Engine</b></a> · <a href="../../docs/reproduction/qtip.md"><b>QTIP Playbook</b></a> · <b>QTIP-APEX-V3 Toolchain</b></p>

# DeepSeek-V4.1-Flash-1214 `QTIP-APEX-V3` Packer Toolchain (`0%` Pruning)

Standalone GPU toolchain for packing **all `384 / 384` routed MoE experts (`0%` pruning)** of `DeepSeek-V4.1-Flash-1214` into the coalesced `QTIPA002` (`PlaneU64V2`) format (`B ∈ {1..7}`, `82.00 GiB`, `1.30 bpw` effective) served natively by Flux Engine on a single DGX Spark (`sm_121a`).

## Files

| File | Purpose |
| :--- | :--- |
| [`qtip_apex_v3_enc.cu`](qtip_apex_v3_enc.cu) | Blackwell `sm_121a` CUDA encoder (`B=1..7` factored 12-bit Viterbi, 16-pair overlap lookahead, periodic FP16 baseline renorm) + bit-exact `PlaneU64V2` reference decoder |
| [`build_bij4096_lut.py`](build_bij4096_lut.py) | Generates the `16,384 B` bijective zero-collision 2D Gaussian codebook (`fib_2048x2 + mul_1297` → `qtip_lut4096_f16.bin`, `4,096 / 4,096` unique FP16 pairs) |
| [`solve_apex_v3_allocation.py`](solve_apex_v3_allocation.py) | Sink-debiased global Lagrangian allocator across all `40 × 384 = 15,360` experts (`B=1..7`, `0%` pruning) targeting `82.00 GiB` |
| [`pack_dsv41_1214_apex_v3.py`](pack_dsv41_1214_apex_v3.py) | Resumable, streaming, disk-safe GPU packer emitting `fq15-k384/layers/layer-{00..39}.qtipa` and `manifest.json` (Ledoit-Wolf shrunk $H_{\text{in}}, H_{\text{dn}}$, `VP` baked into `w2` `rscale`) |
| [`calibrate_router_v3.py`](calibrate_router_v3.py) | Teacher-forced router weight & bias alignment (`ffn.gate.weight` + `ffn.gate.bias`; `0` extra VRAM bytes, `0.000 ms` decode latency overhead) |
| [`verify_v3_l16_gate.py`](verify_v3_l16_gate.py) | Live GPU Layer-16 parity (`max_abs_err == 0.0` for all `B=1..7`, supports `--parity-only`), held-out distortion $D_{\text{emp}}(B)$, and SwiGLU VP gate |

## Prerequisites (Calibration & Sensitivity Inputs)

Before running steps 3–5 below, generate the BOS-excluded calibration Hessians, `X_cal` router/MoE activations, and 40-layer KL sensitivity profile using the workspace Rust examples against the reference FP8/base checkpoint:
- `dsv41_collect_hessians --dump-x-cal` → produces `$QTIP_APEX_WORK_DIR/hessians/expert_stats.json` and `$QTIP_APEX_WORK_DIR/xcal_v3/`.
- `dsv41_formal_kl_lab` → produces `$QTIP_APEX_LAB_DIR/sensitivity_40L.json`.

> **Note on `--src-model-dir`:** `pack_dsv41_1214_apex_v3.py` links top-level dense/MLA/engram shards, tokenizer/config files, and `fq15-k384/mtp/` from `--src-model-dir` into `--out-dir`, while streaming raw MXFP4 routed expert shards one layer at a time from HuggingFace into `--dl-dir` (set `HF_TOKEN` if required). Provide a MoE-stripped dense+engram+MTP base directory for `--src-model-dir` to avoid linking unused raw routed MoE shards.

## Quick Build & Run

```bash
export FLUX_MODELS_ROOT=/path/to/models
export QTIP_APEX_WORK_DIR=/tmp/dsv41_apex
export QTIP_APEX_LAB_DIR=/tmp/dsv41_formal_kl_lab
mkdir -p "$QTIP_APEX_WORK_DIR"

# 1. Compile the sm_121a CUDA encoder library
nvcc -O3 -arch=sm_121a --shared -Xcompiler -fPIC \
  scripts/qtip_apex_v3/qtip_apex_v3_enc.cu \
  -o "$QTIP_APEX_WORK_DIR/libqtip_apex_v3_enc.so"

# 2. Generate the bijective 4096-entry 2D Gaussian codebook (pure CPU NumPy;
#    add `--benchmark --so-path "$QTIP_APEX_WORK_DIR/libqtip_apex_v3_enc.so"` to sweep on GPU)
python3 scripts/qtip_apex_v3/build_bij4096_lut.py \
  --out "$QTIP_APEX_WORK_DIR/qtip_lut4096_f16.bin"

# 3. Verify bit-exact B=1..7 encode/decode parity on GPU (optional standalone smoke gate)
python3 scripts/qtip_apex_v3/verify_v3_l16_gate.py --parity-only

# 4. Solve global 82.00 GiB Lagrangian allocation (0% pruning, 384/384 experts)
python3 scripts/qtip_apex_v3/solve_apex_v3_allocation.py \
  --target-gib 82.0 \
  --hessian-dir "$QTIP_APEX_WORK_DIR/hessians" \
  --sensitivity "$QTIP_APEX_LAB_DIR/sensitivity_40L.json" \
  --model-dir "$FLUX_MODELS_ROOT/DeepSeek-V4.1-Flash-1214-Base-Spine" \
  --out-json "$QTIP_APEX_WORK_DIR/apex_v3_allocation_82g.json"

# 5. Pack all 40 layers into a QTIPA002 checkpoint
python3 scripts/qtip_apex_v3/pack_dsv41_1214_apex_v3.py \
  --src-model-dir "$FLUX_MODELS_ROOT/DeepSeek-V4.1-Flash-1214-Base-Spine" \
  --out-dir "$FLUX_MODELS_ROOT/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3" \
  --allocation "$QTIP_APEX_WORK_DIR/apex_v3_allocation_82g.json" \
  --lut4096 "$QTIP_APEX_WORK_DIR/qtip_lut4096_f16.bin" \
  --xcal-dir "$QTIP_APEX_WORK_DIR/xcal_v3"
```

See [`docs/reproduction/qtip.md`](../../docs/reproduction/qtip.md) for the full Top-4 QTIP reproduction guide and safe engram hardlink cleanup procedure.
