#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Kraken-style tiered formal verification build gate for Flux Engine.
#
# Usage:
#   bash scripts/formal_build_gate.sh [--fast] [--skip-cuda] [--skip-kani] [--json <out.json>]
#
# Tiers executed:
#   1. Z3 SMT NextGen invariants (repro-kit/formal/verify_nextgen_invariants.py)
#   2. Z3 SMT Kraken source-coupled build invariants (verify_kraken_build_invariants.py)
#   3. TLA+-style exhaustive scheduler BFS model checker (verify_scheduler_tla_model.py)
#   4. Adversarial Anti-Vacuity, Mutation-Sensitivity & TCB Audit (verify_spec_soundness.py)
#   5. AWS Kani Rust MIR symbolic verification (run_kani.sh, when installed & not --skip-kani)
#   6. Compiled sm_121a PTX + disassembled SASS ISA binary verifier (verify_ptx_isa_contracts.py,
#      when nvcc is present & neither --fast nor --skip-cuda is passed)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FORMAL_DIR="${ROOT}/repro-kit/formal"

FAST=0
SKIP_CUDA=0
SKIP_KANI=0
JSON_OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast)
      FAST=1
      SKIP_CUDA=1
      shift
      ;;
    --skip-cuda)
      SKIP_CUDA=1
      shift
      ;;
    --skip-kani)
      SKIP_KANI=1
      shift
      ;;
    --json)
      JSON_OUT="${2:?--json requires an output path}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

TMP_DIR="$(mktemp -d -t flux-formal-gate-XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> [Tier 1a] Z3 SMT NextGen Invariants"
python3 -B "${FORMAL_DIR}/verify_nextgen_invariants.py" > "${TMP_DIR}/nextgen.json"
echo "    PASS ($(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d["proofs"]))' "${TMP_DIR}/nextgen.json") theorems)"

echo "==> [Tier 1b] Z3 SMT Kraken Source-Coupled Build Invariants"
python3 -B "${FORMAL_DIR}/verify_kraken_build_invariants.py" > "${TMP_DIR}/kraken.json"
echo "    PASS ($(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["proved_count"])' "${TMP_DIR}/kraken.json") theorems)"

echo "==> [Tier 2] TLA+-style Exhaustive Scheduler State-Machine BFS"
python3 -B "${FORMAL_DIR}/verify_scheduler_tla_model.py" > "${TMP_DIR}/tla.json"
python3 - "${TMP_DIR}/tla.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"    PASS ({d['reachable_states']} states, {d['transitions_checked']} transitions, deadlocks={d['deadlocks']})")
PY

echo "==> [Tier 3] Adversarial Anti-Vacuity, Mutation-Sensitivity & TCB Audit"
python3 -B "${FORMAL_DIR}/verify_spec_soundness.py" > "${TMP_DIR}/soundness.json"
python3 - "${TMP_DIR}/soundness.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"    PASS ({d['theorems_audited']} audited, non_vacuous={d['all_non_vacuous']}, mutations_caught={d['all_mutations_caught']})")
PY

if [[ -f "${ROOT}/repro-kit/scripts/sync_ci_pins.py" ]]; then
  echo "==> [Tier 3b] Chained SHA-256 Source-Contract Pin Check"
  python3 -B "${ROOT}/repro-kit/scripts/sync_ci_pins.py" --check > "${TMP_DIR}/pins.log"
  echo "    PASS (all chained SHA-256 pins in sync)"
fi

KANI_STATUS="skipped"
KANI_HOME="${KANI_HOME:-${HOME}/.kani/kani-0.68.0}"
if [[ "${SKIP_KANI}" -eq 0 && -d "${KANI_HOME}" ]]; then
  echo "==> [Tier 4] AWS Kani Rust MIR Symbolic Verification"
  bash "${FORMAL_DIR}/run_kani.sh" > "${TMP_DIR}/kani.log" 2>&1
  KANI_LINE="$(grep -E 'Complete - [0-9]+ successfully verified harnesses, 0 failures' "${TMP_DIR}/kani.log" || true)"
  if [[ -z "${KANI_LINE}" ]]; then
    cat "${TMP_DIR}/kani.log" >&2
    echo "    FAIL: Kani harness summary missing or failed" >&2
    exit 1
  fi
  KANI_STATUS="${KANI_LINE}"
  echo "    PASS (${KANI_LINE})"
else
  echo "==> [Tier 4] AWS Kani Rust MIR: skipped (KANI_HOME absent or --skip-kani)"
fi

PTX_STATUS="skipped"
NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "${NVCC_BIN}" && -x /usr/local/cuda/bin/nvcc ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
if [[ "${SKIP_CUDA}" -eq 0 && -n "${NVCC_BIN}" ]]; then
  echo "==> [Tier 5] Compiled sm_121a PTX + Disassembled SASS ISA Binary Contracts"
  python3 -B "${FORMAL_DIR}/verify_ptx_isa_contracts.py" > "${TMP_DIR}/ptx.json"
  PTX_STATUS="$(python3 - "${TMP_DIR}/ptx.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"PROVED ({d['kernels_verified']} kernels, {d['entries_verified']} entries)")
PY
)"
  echo "    PASS (${PTX_STATUS})"
else
  echo "==> [Tier 5] Compiled sm_121a PTX+SASS: skipped (--fast/--skip-cuda or nvcc absent)"
fi

if [[ -n "${JSON_OUT}" ]]; then
  python3 - "${TMP_DIR}" "${JSON_OUT}" "${KANI_STATUS}" "${PTX_STATUS}" "${FAST}" <<'PY'
import json
from pathlib import Path
import sys

tmp = Path(sys.argv[1])
out = Path(sys.argv[2])
attestation = {
    "gate": "flux-kraken-formal-build-gate",
    "fast_mode": sys.argv[5] == "1",
    "nextgen": json.loads((tmp / "nextgen.json").read_text()),
    "kraken": json.loads((tmp / "kraken.json").read_text()),
    "tla": json.loads((tmp / "tla.json").read_text()),
    "soundness": json.loads((tmp / "soundness.json").read_text()),
    "kani": sys.argv[3],
    "ptx_sass_isa": sys.argv[4],
}
if (tmp / "ptx.json").is_file():
    attestation["ptx_sass_details"] = json.loads((tmp / "ptx.json").read_text())
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(attestation, indent=2) + "\n")
PY
  echo "==> Wrote TCB attestation: ${JSON_OUT}"
fi

echo "==> FORMAL BUILD GATE PASSED"
