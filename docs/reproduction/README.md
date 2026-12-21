<p align="left"><a href="../../README.md"><b>← Flux Engine</b></a> · <a href="../README.md"><b>Documentation (<code>docs/</code>)</b></a> · <b>Reproduction Playbooks (<code>docs/reproduction/</code>)</b></p>

# Model Reproduction Playbooks (`docs/reproduction/`)

Step-by-step operator reproduction guides for verifying deterministic outputs, single-stream prefill, and speculative decode throughput on NVIDIA GB10 (`sm_121a`).

---

## Playbooks

| Document | Model Target | Summary |
|---|---|---|
| [`qwen38.md`](qwen38.md) | `Qwen3.8-27B-NVFP4` & `Qwen3.8-Flash-Next-NVFP4` | Running `repro/qwen38-coding/run.py`, evidence sanitization policy, and `verify_no_leaks.py` checks on DGX Spark (`GB10`). |
| [`qtip.md`](qtip.md) | `DeepSeek-V4.1-Flash-1214`, `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` | Reproducing the Top-4 native QTIP & QTIP-APEX (`0%` pruning) checkpoints, `scripts/quantize_qwen4_qtip.py` flags, and safe engram hardlink cleanup. |

For full host and container reproduction steps, see [`REPRODUCING.md`](../REPRODUCING.md) and [`repro-kit/README.md`](../../repro-kit/README.md).
