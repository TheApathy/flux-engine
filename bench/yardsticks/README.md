# DuoDiscover Yardstick & Clean-Room Fidelity Harness (`bench/yardsticks/`)

Reusable two-loop optimization infrastructure for **Flux Engine** on NVIDIA DGX Spark (`GB10`, `sm_121a`) and discrete Blackwell (`SM120`), modeled after **DuoDiscover / Antigravity `/teamwork`** (*target & yardstick co-discovery + Kendall's $\tau$ rank-fidelity verification + clean-room trust boundary*).

## Why This Exists on GB10 (`32 MiB` L2 vs `273 GB/s` LPDDR5X)

Full end-to-end serving evaluations (`cargo build --release` + `12 s` weight load + `lil-bench`) take `15–45` minutes and contend for `GPU 0`, while naive standalone CUDA microbenchmarks stay warm inside GB10's **`32 MiB` L2 cache (`2,188 GB/s`)** and suffer Goodhart's law ("lying yardsticks") when merged into a 40-layer model pass.

`bench/yardsticks/` enforces three invariants:
1. **Cold-L2 Standalone CUDA Yardsticks (`l2_flush_cuda.cuh`):** `FluxYardstickTimer` streams **`64 MiB` (`2×` GB10 L2)** between timed kernel launches so every sub-second kernel iteration reflects real DRAM roofline traffic.
2. **Continuous Kendall's $\tau$ Fidelity (`duodiscover.py`):** Pairs fast yardstick scores against serialized clean-room true evaluations in an append-only `ledger.jsonl`, filters jitter pairs inside `--noise-floor-pct`, and requires **$\tau \ge 0.5$ with zero top-1 rank inversion** (`VALIDATED` vs `DRIFTED`).
3. **Clean-Room Diff & Zero-Spill Gates (`audit-diff`, `audit-ptxas`):** Verifies that candidate diffs touch only allowlisted files and incur `0` bytes of PTXAS register spills on `sm_121a`.

## Quick Usage

```bash
# Run unit tests for the fidelity & anti-Goodhart harness:
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q bench/yardsticks/test_duodiscover.py

# Audit a CUDA kernel for zero register spills on GB10 (sm_121a):
python3 bench/yardsticks/duodiscover.py audit-ptxas \
  --cu kernels/gb10/common/qwen4_ple_d4s4.cu --arch sm_121a

# Initialize an optimization ledger track and verify Kendall's tau:
python3 bench/yardsticks/duodiscover.py init-track \
  --ledger /tmp/flux-opt-ledger.jsonl --track ple_d4s4 \
  --metric gbps --direction higher \
  --allowlist kernels/gb10/common/qwen4_ple_d4s4.cu
```

## Ready-to-Run Antigravity `/teamwork` Prompts

In an Antigravity CLI/IDE session, invoke `/teamwork` directly with a concrete target and clean-room verification command:

- **PLE `D4S4` Gather & SQNR:**
  `/teamwork Optimize kernels/gb10/common/qwen4_ple_d4s4.cu cold-L2 gather GB/s and repack_qwen4_ple_d4s4.py d4s4-h64 SQNR using bench/yardsticks/l2_flush_cuda.cuh while keeping 0 PTXAS spills and passing pytest repro-kit/tests/test_repack_qwen4_ple_d4s4.py and cargo test --release -p spark-model --lib d4s4.`
- **Block Attention Residuals (`AttnRes`):**
  `/teamwork Optimize kernels/gb10/common/attn_res_gate.cu cold-L2 latency on sm_121a across S=4..16, H=2048..4096 while keeping 0 PTXAS spills and passing cargo test --release -p spark-model --lib attn_res.`
- **Multi-Question Zero-Decode `/v1/decisions` & `/v1/systemone`:**
  `/teamwork Optimize multi-question wall latency and shared <state> tokenization in crates/spark-server/src/decisions/ while keeping cargo test --release -p spark-server --bin flux-server decisions passing.`
