#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Kraken-style adversarial spec soundness audit (Anti-Vacuity + Mutation Sensitivity + TCB).

Addresses the two core Trusted Computing Base (TCB) failure modes highlighted in
Google Security Engineering's "Formal Verification in the Age of LLMs: Trust,
Scale, and Kraken" (Dec 2026):
  1. Vacuous theorem statements (`False => P`): every theorem's premises alone
     MUST be satisfiable (`SAT` with a concrete witness).
  2. Insensitive/rubber-stamp specifications: mutating each modeled invariant to
     reintroduce the real production bug MUST yield a concrete `SAT` counterexample.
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

import z3

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import verify_kraken_build_invariants as kraken  # noqa: E402


ROOT = SCRIPT_DIR.parents[1]


@dataclass(frozen=True)
class SoundnessCheck:
    theorem: str
    premises_satisfiable: bool
    mutation_caught: bool
    elapsed_ms: float
    status: str


def _tool_version(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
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


def verify_spec_soundness() -> dict[str, object]:
    checks: list[SoundnessCheck] = []
    for name, _stmt, _sources, builder in kraken.THEOREM_SPECS:
        t0 = time.perf_counter()

        # 1. Anti-Vacuity: premises alone must be SAT.
        premises, _ = builder(False)
        s_vac = z3.Solver()
        s_vac.add(*premises)
        vac_res = s_vac.check()
        if vac_res != z3.sat:
            raise AssertionError(
                f"ANTI-VACUITY FAILURE in {name}: premises alone returned {vac_res} (vacuous theorem!)"
            )

        # 2. Mutation-Sensitivity: broken invariant must yield a SAT counterexample.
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
        checks.append(
            SoundnessCheck(
                theorem=name,
                premises_satisfiable=True,
                mutation_caught=True,
                elapsed_ms=round(elapsed_ms, 2),
                status="AUDITED (NON-VACUOUS & MUTATION-SENSITIVE)",
            )
        )

    # 3. Verify K6 source coupling also holds cleanly.
    k6, digests = kraken.verify_source_coupling()

    kani_home = Path(os.environ.get("KANI_HOME") or (Path.home() / ".kani" / "kani-0.68.0"))
    tcb = {
        "git_head": _git_head(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "z3": z3.get_version_string(),
        "kani_available": kani_home.is_dir(),
        "nvcc": _tool_version(["nvcc", "--version"]) or _tool_version(["/usr/local/cuda/bin/nvcc", "--version"]),
        "cuobjdump": bool(shutil.which("cuobjdump") or Path("/usr/local/cuda/bin/cuobjdump").is_file()),
        "bound_source_count": len(digests),
        "source_coupling_status": k6.status,
    }
    return {
        "suite": "kraken-spec-soundness",
        "theorems_audited": len(checks),
        "all_non_vacuous": all(c.premises_satisfiable for c in checks),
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
