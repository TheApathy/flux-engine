#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Kraken-style adversarial spec soundness audit (Anti-Vacuity + Mutation Sensitivity + TCB).

Addresses the core Trusted Computing Base (TCB) failure modes highlighted in
Google Security Engineering's "Formal Verification in the Age of LLMs: Trust,
Scale, and Kraken" (Dec 2026):
  1. Vacuous theorem statements (`False => P`): every theorem's premises alone
     MUST be satisfiable (`SAT` with a concrete witness).
  2. Insensitive/rubber-stamp specifications: mutating each modeled invariant to
     reintroduce the real production bug MUST yield a concrete `SAT` counterexample.
  3. Uncoupled shadow models: 100% of `bound_sources` across ALL Kraken theorems
     (`K1`–`K32`) plus TLA+ scheduler models MUST be coupled via live regex/AST
     guards to production Rust/CUDA/YAML files, and fixed NextGen theorems (`T2, T6,
     T8, T11, T15, T16, T18`) MUST pass Anti-Vacuity + Mutation Sensitivity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Callable

import z3

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import verify_kraken_build_invariants as kraken  # noqa: E402
import verify_nextgen_invariants as nextgen  # noqa: E402
import verify_scheduler_tla_model as tla  # noqa: E402


ROOT = SCRIPT_DIR.parents[1]


@dataclass(frozen=True)
class SoundnessCheck:
    theorem: str
    suite: str
    premises_satisfiable: bool
    theorem_proved: bool
    mutation_caught: bool
    elapsed_ms: float
    status: str


def _tool_version(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0]) if not os.path.isabs(cmd[0]) else (cmd[0] if Path(cmd[0]).is_file() else None)
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, *cmd[1:]],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = (proc.stdout or proc.stderr).strip().splitlines()
        return out[0] if out else "available"
    except OSError:
        return None


def _discover_kani() -> tuple[bool, str | None]:
    """Discover Kani dynamically via KANI_HOME, PATH (`cargo-kani`/`kani-driver`), or `~/.kani/*/bin`."""
    env_home = os.environ.get("KANI_HOME")
    if env_home:
        drv = Path(env_home) / "bin" / "kani-driver"
        if drv.is_file():
            return True, _tool_version([str(drv), "--version"]) or f"bundle:{Path(env_home).name}"
    for binary in ("cargo-kani", "kani-driver"):
        found = shutil.which(binary)
        if found:
            return True, _tool_version([found, "--version"]) or binary
    kani_root = Path.home() / ".kani"
    if kani_root.is_dir():
        candidates = sorted(kani_root.glob("*/bin/kani-driver"))
        if candidates:
            drv = candidates[-1]
            return True, _tool_version([str(drv), "--version"]) or f"bundle:{drv.parents[1].name}"
    return False, None


def _git_head() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def _audit_builder(
    name: str,
    suite_name: str,
    builder: Callable[[bool], tuple[list[z3.BoolRef], list[z3.BoolRef]]],
) -> SoundnessCheck:
    t0 = time.perf_counter()

    # 1. Anti-Vacuity: premises alone must be SAT.
    premises, neg_conc = builder(False)
    s_vac = z3.Solver()
    s_vac.add(*premises)
    vac_res = s_vac.check()
    if vac_res != z3.sat:
        raise AssertionError(
            f"ANTI-VACUITY FAILURE in {name}: premises alone returned {vac_res} (vacuous theorem!)"
        )

    # 2. Theorem Proof: premises + negated conclusion must be UNSAT.
    s_proof = z3.Solver()
    s_proof.add(*premises)
    s_proof.add(*neg_conc)
    proof_res = s_proof.check()
    if proof_res != z3.unsat:
        model = str(s_proof.model()) if proof_res == z3.sat else str(proof_res)
        raise AssertionError(
            f"THEOREM PROOF FAILURE in {name}: returned {proof_res}, counterexample={model}"
        )

    # 3. Mutation-Sensitivity: broken invariant must yield a SAT counterexample.
    mut_premises, mut_neg_conc = builder(True)
    s_mut = z3.Solver()
    s_mut.add(*mut_premises)
    s_mut.add(*mut_neg_conc)
    mut_res = s_mut.check()
    if mut_res != z3.sat:
        raise AssertionError(
            f"MUTATION-SENSITIVITY FAILURE in {name}: mutated broken invariant returned {mut_res} "
            "(spec failed to catch injected bug!)"
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SoundnessCheck(
        theorem=name,
        suite=suite_name,
        premises_satisfiable=True,
        theorem_proved=True,
        mutation_caught=True,
        elapsed_ms=round(elapsed_ms, 2),
        status="AUDITED (NON-VACUOUS, PROVED & MUTATION-SENSITIVE)",
    )


def verify_spec_soundness() -> dict[str, object]:
    checks: list[SoundnessCheck] = []

    # 1. Audit ALL Kraken theorems (K1-K5, K7-K32 -> 31 theorems).
    for name, _stmt, _sources, builder in kraken.THEOREM_SPECS:
        checks.append(_audit_builder(name, "kraken", builder))

    # 2. Audit ALL fixed NextGen theorems (T2, T6, T8, T11, T15, T16, T18 -> 7 theorems).
    for name, builder in nextgen.NEXTGEN_AUDITED_SPECS:
        checks.append(_audit_builder(name, "nextgen", builder))

    kraken_audited = sum(1 for c in checks if c.suite == "kraken")
    nextgen_audited = sum(1 for c in checks if c.suite == "nextgen")
    if kraken_audited < 31 or nextgen_audited < 7 or len(checks) < 38:
        raise AssertionError(
            f"SPEC SOUNDNESS COVERAGE REGRESSION: expected >=38 theorems (31 Kraken + 7 NextGen), "
            f"got {len(checks)} ({kraken_audited} Kraken + {nextgen_audited} NextGen)"
        )

    # 3. Verify 100% bound_sources coverage + K6 source coupling + TLA source coupling.
    uncoupled = kraken.uncoupled_bound_sources()
    if uncoupled:
        raise AssertionError(
            f"SOURCE-COUPLING COMPLETENESS FAILURE: {len(uncoupled)} uncoupled bound_sources: {uncoupled}"
        )
    k6, digests = kraken.verify_source_coupling()
    tla_coupling = tla.verify_tla_source_coupling()

    kani_available, kani_version = _discover_kani()
    tcb = {
        "git_head": _git_head(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "z3": z3.get_version_string(),
        "kani_available": kani_available,
        "kani_version": kani_version,
        "nvcc": _tool_version(["nvcc", "--version"])
        or _tool_version(["/usr/local/cuda/bin/nvcc", "--version"]),
        "cuobjdump": bool(shutil.which("cuobjdump") or Path("/usr/local/cuda/bin/cuobjdump").is_file()),
        "bound_source_count": len(digests),
        "tla_bound_source_count": tla_coupling["bound_source_count"],
        "source_coupling_status": k6.status,
        "tla_source_coupling_status": tla_coupling["status"],
    }
    return {
        "suite": "kraken-spec-soundness",
        "theorems_audited": len(checks),
        "kraken_theorems_audited": kraken_audited,
        "nextgen_theorems_audited": nextgen_audited,
        "uncoupled_bound_sources": uncoupled,
        "all_non_vacuous": all(c.premises_satisfiable for c in checks),
        "all_proved": all(c.theorem_proved for c in checks),
        "all_mutations_caught": all(c.mutation_caught for c in checks),
        "checks": [asdict(c) for c in checks],
        "tcb": tcb,
        "source_sha256": digests,
    }


def main() -> int:
    payload = verify_spec_soundness()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
