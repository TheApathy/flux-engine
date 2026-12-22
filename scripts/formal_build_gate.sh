#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Kraken-style tiered formal verification build gate for Flux Engine.
#
# Usage:
#   bash scripts/formal_build_gate.sh [--fast] [--skip-cuda] [--skip-kani] [--require-kani] [--json <out.json>]
#
# Tiers executed:
#   1. Z3 SMT NextGen invariants (repro-kit/formal/verify_nextgen_invariants.py)
#   2. Z3 SMT Kraken source-coupled build invariants (verify_kraken_build_invariants.py)
#   3. TLA+-style exhaustive scheduler BFS model checker (verify_scheduler_tla_model.py)
#   4. Adversarial Anti-Vacuity, Mutation-Sensitivity & TCB Audit (verify_spec_soundness.py)
#   5. AWS Kani Rust MIR symbolic verification:
#      - Tier 4a: standalone `kani_proofs.rs` (44 harnesses)
#      - Tier 4b: workspace-native `#[cfg(kani)]` real-MIR proofs across `atlas-core`,
#                 `rest-store`, and `xgrammar` (`run_workspace_kani.sh`, 26 harnesses)
#   6. Compiled `sm_121a` PTX/SASS binary verification:
#      - Tier 5a: `verify_ptx_isa_contracts.py` (67 kernels / 825 entries when nvcc present)
#      - Tier 5b: `verify_ptx_functional_equiv.py` (symbolic PTX-to-Z3 equivalence lifter;
#                 live `nvcc -ptx -arch=sm_121a` when CUDA enabled, `--offline-selftest` in `--fast`/CPU CI)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FORMAL_DIR="${ROOT}/repro-kit/formal"

FAST=0
SKIP_CUDA=0
SKIP_KANI=0
REQUIRE_KANI=0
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
    --require-kani)
      REQUIRE_KANI=1
      shift
      ;;
    --json)
      JSON_OUT="${2:?--json requires an output path}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "${REQUIRE_KANI}" -eq 1 && "${SKIP_KANI}" -eq 1 ]]; then
  echo "FAIL: --require-kani conflicts with --skip-kani" >&2
  exit 2
fi

# Discover Kani dynamically (no hardcoded version path):
#   1) Explicit KANI_HOME env var
#   2) `cargo-kani` / `kani-driver` on PATH
#   3) Latest standalone bundle matching `$HOME/.kani/*/bin/kani-driver`
DISCOVERED_KANI_HOME=""
DISCOVERED_KANI_BIN=""
KANI_VERSION="absent"

if [[ -n "${KANI_HOME:-}" && -d "${KANI_HOME}" ]]; then
  DISCOVERED_KANI_HOME="${KANI_HOME}"
  if [[ -x "${KANI_HOME}/bin/kani-driver" ]]; then
    DISCOVERED_KANI_BIN="${KANI_HOME}/bin/kani-driver"
  fi
fi

if [[ -z "${DISCOVERED_KANI_HOME}" && -n "${HOME:-}" && -d "${HOME}/.kani" ]]; then
  shopt -s nullglob
  KANI_CANDIDATES=("${HOME}"/.kani/*/bin/kani-driver)
  shopt -u nullglob
  if [[ "${#KANI_CANDIDATES[@]}" -gt 0 ]]; then
    LATEST_DRV="$(printf '%s\n' "${KANI_CANDIDATES[@]}" | sort -V | tail -n 1)"
    DISCOVERED_KANI_BIN="${LATEST_DRV}"
    DISCOVERED_KANI_HOME="$(cd "$(dirname "${LATEST_DRV}")/.." && pwd)"
  fi
fi

if [[ -z "${DISCOVERED_KANI_BIN}" ]]; then
  if command -v cargo-kani >/dev/null 2>&1; then
    DISCOVERED_KANI_BIN="$(command -v cargo-kani)"
  elif command -v kani-driver >/dev/null 2>&1; then
    DISCOVERED_KANI_BIN="$(command -v kani-driver)"
  fi
fi

if [[ -n "${DISCOVERED_KANI_BIN}" ]]; then
  KANI_VERSION="$("${DISCOVERED_KANI_BIN}" --version 2>/dev/null | head -n 1 || basename "${DISCOVERED_KANI_HOME:-${DISCOVERED_KANI_BIN}}")"
elif [[ "${REQUIRE_KANI}" -eq 1 ]]; then
  echo "FAIL: --require-kani specified, but no Kani binary found (checked KANI_HOME, PATH cargo-kani/kani-driver, and \$HOME/.kani/*/bin)" >&2
  exit 1
fi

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
print(
    f"    PASS ({d['reachable_states']} states, {d['transitions_checked']} transitions, "
    f"submodels={len(d.get('submodels', []))}, deadlocks={d['deadlocks']}, violations={d.get('violations', 0)})"
)
PY

echo "==> [Tier 3] Adversarial Anti-Vacuity, Mutation-Sensitivity & TCB Audit"
python3 -B "${FORMAL_DIR}/verify_spec_soundness.py" > "${TMP_DIR}/soundness.json"
python3 - "${TMP_DIR}/soundness.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(
    f"    PASS ({d['theorems_audited']} audited [kraken={d.get('kraken_theorems_audited', 0)}, "
    f"nextgen={d.get('nextgen_theorems_audited', 0)}], non_vacuous={d['all_non_vacuous']}, "
    f"mutations_caught={d['all_mutations_caught']}, uncoupled={len(d.get('uncoupled_bound_sources', []))})"
)
PY

if [[ -f "${ROOT}/repro-kit/scripts/sync_ci_pins.py" ]]; then
  echo "==> [Tier 3b] Chained SHA-256 Source-Contract Pin Check"
  python3 -B "${ROOT}/repro-kit/scripts/sync_ci_pins.py" --check > "${TMP_DIR}/pins.log"
  echo "    PASS (all chained SHA-256 pins in sync)"
fi

KANI_STATUS="skipped"
if [[ "${SKIP_KANI}" -eq 0 ]]; then
  if [[ -n "${DISCOVERED_KANI_HOME}" && -x "${DISCOVERED_KANI_HOME}/bin/kani-driver" ]]; then
    echo "==> [Tier 4] AWS Kani Rust MIR Symbolic Verification (${KANI_VERSION})"
    KANI_HOME="${DISCOVERED_KANI_HOME}" bash "${FORMAL_DIR}/run_kani.sh" > "${TMP_DIR}/kani.log" 2>&1
    KANI_LINE="$(grep -E 'Complete - [0-9]+ successfully verified harnesses, 0 failures' "${TMP_DIR}/kani.log" || true)"
    if [[ -z "${KANI_LINE}" ]]; then
      cat "${TMP_DIR}/kani.log" >&2
      echo "    FAIL: Kani harness summary missing or failed" >&2
      exit 1
    fi
    KANI_STATUS="${KANI_LINE}"
    echo "    PASS (${KANI_LINE})"
    if [[ "${FAST}" -eq 0 && -x "${FORMAL_DIR}/run_workspace_kani.sh" ]]; then
      echo "==> [Tier 4b] Workspace-Native Real-MIR Kani Proofs (atlas-core, rest-store, xgrammar)"
      KANI_HOME="${DISCOVERED_KANI_HOME}" bash "${FORMAL_DIR}/run_workspace_kani.sh" > "${TMP_DIR}/ws_kani.log" 2>&1
      WS_KANI_SUMMARY="$(python3 - "${TMP_DIR}/ws_kani.log" <<'PY'
import re, sys
txt = open(sys.argv[1]).read()
matches = re.findall(r"Complete - (\d+) successfully verified harnesses, (\d+) failures", txt)
if len(matches) < 3 or any(int(f) != 0 for _, f in matches):
    sys.exit(1)
total = sum(int(ok) for ok, _ in matches)
print(f"Complete - {total} workspace-native real-MIR harnesses verified across {len(matches)} crates, 0 failures")
PY
)" || {
        cat "${TMP_DIR}/ws_kani.log" >&2
        echo "    FAIL: Workspace-native Kani verification failed" >&2
        exit 1
      }
      KANI_STATUS="${KANI_STATUS} + ${WS_KANI_SUMMARY}"
      echo "    PASS (${WS_KANI_SUMMARY})"
    fi
  elif [[ -n "${DISCOVERED_KANI_BIN}" ]]; then
    echo "==> [Tier 4] AWS Kani Rust MIR Symbolic Verification (${KANI_VERSION})"
    KANI_WORK="${TMP_DIR}/kani-work"
    mkdir -p "${KANI_WORK}"
    if [[ "$(basename "${DISCOVERED_KANI_BIN}")" == "cargo-kani" ]]; then
      (cd "${KANI_WORK}" && "${DISCOVERED_KANI_BIN}" kani "${FORMAL_DIR}/kani_proofs.rs") > "${TMP_DIR}/kani.log" 2>&1
    else
      (cd "${KANI_WORK}" && "${DISCOVERED_KANI_BIN}" "${FORMAL_DIR}/kani_proofs.rs") > "${TMP_DIR}/kani.log" 2>&1
    fi
    KANI_LINE="$(grep -E 'Complete - [0-9]+ successfully verified harnesses, 0 failures' "${TMP_DIR}/kani.log" || true)"
    if [[ -z "${KANI_LINE}" ]]; then
      cat "${TMP_DIR}/kani.log" >&2
      echo "    FAIL: Kani harness summary missing or failed" >&2
      exit 1
    fi
    KANI_STATUS="${KANI_LINE}"
    echo "    PASS (${KANI_LINE})"
  elif [[ "${REQUIRE_KANI}" -eq 1 ]]; then
    echo "==> [Tier 4] FAIL: --require-kani specified, but no Kani binary found (checked KANI_HOME, PATH cargo-kani/kani-driver, and \$HOME/.kani/*/bin)" >&2
    exit 1
  else
    KANI_STATUS="skipped (kani not installed)"
    echo "==> [Tier 4] AWS Kani Rust MIR: skipped (no Kani binary discovered)"
  fi
else
  KANI_STATUS="skipped (--skip-kani)"
  echo "==> [Tier 4] AWS Kani Rust MIR: skipped (--skip-kani)"
fi

PTX_STATUS="skipped"
NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "${NVCC_BIN}" && -x /usr/local/cuda/bin/nvcc ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
NVCC_VERSION="absent"
if [[ -n "${NVCC_BIN}" ]]; then
  NVCC_VERSION="$("${NVCC_BIN}" --version 2>/dev/null | tail -n 1 || echo "available")"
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
  PTX_STATUS="skipped (--fast/--skip-cuda or nvcc absent)"
  echo "==> [Tier 5] Compiled sm_121a PTX+SASS: ${PTX_STATUS}"
fi

PTX_EQ_STATUS="skipped"
if [[ -f "${FORMAL_DIR}/verify_ptx_functional_equiv.py" ]]; then
  if [[ "${SKIP_CUDA}" -eq 0 && -n "${NVCC_BIN}" ]]; then
    echo "==> [Tier 5b] Symbolic sm_121a PTX-to-Z3 Functional Equivalence Lifter (live nvcc)"
    python3 -B "${FORMAL_DIR}/verify_ptx_functional_equiv.py" --json > "${TMP_DIR}/ptx_eq.json"
  else
    echo "==> [Tier 5b] Symbolic sm_121a PTX-to-Z3 Functional Equivalence Lifter (offline selftest)"
    python3 -B "${FORMAL_DIR}/verify_ptx_functional_equiv.py" --offline-selftest --json > "${TMP_DIR}/ptx_eq.json"
  fi
  PTX_EQ_STATUS="$(python3 - "${TMP_DIR}/ptx_eq.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["all_non_vacuous"] and d["all_proved"] and d["all_mutations_caught"], d
print(f"PROVED ({d['theorems_proved']}/{d['theorems_total']} theorems, {d['total_ptx_instructions_lifted']} PTX instrs, mode={d['mode']})")
PY
)"
  echo "    PASS (${PTX_EQ_STATUS})"
fi

# Always emit explicit TCB version attestation to stdout (works on CPU-only CI & GPU hosts alike).
python3 - "${TMP_DIR}/soundness.json" "${KANI_VERSION}" "${KANI_STATUS}" "${NVCC_VERSION}" "${PTX_STATUS}" "${PTX_EQ_STATUS}" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
tcb = s["tcb"]
print("==> [TCB Attestation]")
print(f"    git_head={tcb['git_head']} python={tcb['python']} z3={tcb['z3']}")
print(
    f"    bound_sources={tcb['bound_source_count']} "
    f"tla_bound_sources={tcb.get('tla_bound_source_count', 0)} "
    f"coupling={tcb['source_coupling_status']}"
)
print(f"    kani_version={sys.argv[2]} | tier4={sys.argv[3]}")
print(f"    nvcc_version={sys.argv[4]} | tier5={sys.argv[5]}")
print(f"    ptx_z3_equiv={sys.argv[6]}")
PY

if [[ -n "${JSON_OUT}" ]]; then
  python3 - "${TMP_DIR}" "${JSON_OUT}" "${KANI_STATUS}" "${PTX_STATUS}" "${FAST}" "${KANI_VERSION}" "${NVCC_VERSION}" "${PTX_EQ_STATUS}" <<'PY'
import json
from pathlib import Path
import sys

tmp = Path(sys.argv[1])
out = Path(sys.argv[2])
soundness = json.loads((tmp / "soundness.json").read_text())
attestation = {
    "gate": "flux-kraken-formal-build-gate",
    "fast_mode": sys.argv[5] == "1",
    "tcb_versions": {
        "git_head": soundness["tcb"]["git_head"],
        "python": soundness["tcb"]["python"],
        "platform": soundness["tcb"]["platform"],
        "z3": soundness["tcb"]["z3"],
        "kani": sys.argv[6],
        "nvcc": sys.argv[7],
    },
    "nextgen": json.loads((tmp / "nextgen.json").read_text()),
    "kraken": json.loads((tmp / "kraken.json").read_text()),
    "tla": json.loads((tmp / "tla.json").read_text()),
    "soundness": soundness,
    "kani": sys.argv[3],
    "ptx_sass_isa": sys.argv[4],
    "ptx_z3_equiv": sys.argv[8],
}
if (tmp / "ptx.json").is_file():
    attestation["ptx_sass_details"] = json.loads((tmp / "ptx.json").read_text())
if (tmp / "ptx_eq.json").is_file():
    attestation["ptx_z3_equiv_details"] = json.loads((tmp / "ptx_eq.json").read_text())
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(attestation, indent=2) + "\n")
PY
  echo "==> Wrote TCB attestation: ${JSON_OUT}"
fi

echo "==> FORMAL BUILD GATE PASSED"
