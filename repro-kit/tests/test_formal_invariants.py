# SPDX-License-Identifier: AGPL-3.0-only
"""Pytest gate executing the Flux formal verification suites (Z3, Kani MIR, TLA+, PTX/SASS ISA)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
FORMAL_SCRIPT = ROOT / "repro-kit" / "formal" / "verify_nextgen_invariants.py"
KRAKEN_SCRIPT = ROOT / "repro-kit" / "formal" / "verify_kraken_build_invariants.py"
SOUNDNESS_SCRIPT = ROOT / "repro-kit" / "formal" / "verify_spec_soundness.py"
PTX_ISA_SCRIPT = ROOT / "repro-kit" / "formal" / "verify_ptx_isa_contracts.py"
TLA_MODEL_SCRIPT = ROOT / "repro-kit" / "formal" / "verify_scheduler_tla_model.py"
KANI_SCRIPT = ROOT / "repro-kit" / "formal" / "run_kani.sh"


def _discover_kani_home() -> Path | None:
    env_home = os.environ.get("KANI_HOME")
    if env_home and Path(env_home).is_dir():
        return Path(env_home)
    kani_root = Path.home() / ".kani"
    if kani_root.is_dir():
        candidates = sorted(kani_root.glob("*/bin/kani-driver"))
        if candidates:
            return candidates[-1].parents[1]
    return None


KANI_HOME = _discover_kani_home()
NVCC_BIN = Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FormalInvariantSuiteTests(unittest.TestCase):
    def test_all_z3_formal_theorems_hold(self) -> None:
        # Execute in a subprocess so libz3's internal C++ thread pool does not
        # persist in the pytest process and trip single-thread containment tests.
        proc = subprocess.run(
            [sys.executable, "-B", str(FORMAL_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Z3 formal verification failed:\n{proc.stdout}\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        results = payload["proofs"]
        self.assertGreaterEqual(len(results), 23)
        for r in results:
            self.assertTrue(r["status"].startswith("PROVED"), f"Theorem {r['name']} failed: {r}")

    @unittest.skipUnless(KANI_HOME is not None and KANI_HOME.is_dir(), "AWS Kani standalone bundle not installed")
    def test_all_five_kani_rust_mir_harnesses_verify(self) -> None:
        env = dict(os.environ)
        assert KANI_HOME is not None
        env["KANI_HOME"] = str(KANI_HOME)
        proc = subprocess.run(
            [str(KANI_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Kani failed:\n{proc.stdout}\n{proc.stderr}")
        m = re.search(r"Complete - ([0-9]+) successfully verified harnesses, 0 failures", proc.stdout)
        self.assertIsNotNone(m, f"Missing Kani summary line in stdout:\n{proc.stdout}")
        assert m is not None
        self.assertGreaterEqual(int(m.group(1)), 12)

    def test_kraken_source_coupled_build_invariants_and_soundness_hold(self) -> None:
        proc_k = subprocess.run(
            [sys.executable, "-B", str(KRAKEN_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc_k.returncode,
            0,
            f"Kraken build invariants failed:\n{proc_k.stdout}\n{proc_k.stderr}",
        )
        k_payload = json.loads(proc_k.stdout)
        self.assertGreaterEqual(int(k_payload["proved_count"]), 20)
        for r in k_payload["proofs"]:
            self.assertTrue(r["status"].startswith("PROVED"), f"Theorem {r['name']} failed: {r}")

        proc_s = subprocess.run(
            [sys.executable, "-B", str(SOUNDNESS_SCRIPT)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc_s.returncode,
            0,
            f"Kraken spec soundness audit failed:\n{proc_s.stdout}\n{proc_s.stderr}",
        )
        s_payload = json.loads(proc_s.stdout)
        self.assertTrue(s_payload["all_non_vacuous"])
        self.assertTrue(s_payload["all_proved"])
        self.assertTrue(s_payload["all_mutations_caught"])
        self.assertEqual(s_payload["uncoupled_bound_sources"], [])
        self.assertGreaterEqual(int(s_payload["kraken_theorems_audited"]), 19)
        self.assertGreaterEqual(int(s_payload["nextgen_theorems_audited"]), 7)
        self.assertGreaterEqual(int(s_payload["theorems_audited"]), 26)

    def test_tla_scheduler_explicit_state_model_checker_holds(self) -> None:
        mod = _load_module("verify_scheduler_tla_model", TLA_MODEL_SCRIPT)
        summary = mod.verify_tla_state_space()
        self.assertEqual(summary["deadlocks"], 0)
        self.assertEqual(summary["violations"], 0)
        self.assertTrue(summary["all_mutations_caught"])
        self.assertGreater(int(summary["reachable_states"]), 100)
        submodels = summary["submodels"]
        self.assertGreaterEqual(len(submodels), 5)
        for sub in submodels:
            self.assertEqual(sub["deadlocks"], 0, f"Submodel {sub['model']} had deadlocks")
            self.assertEqual(sub["violations"], 0, f"Submodel {sub['model']} had violations")
            self.assertTrue(sub["mutation_caught"], f"Submodel {sub['model']} missed mutant")

    @unittest.skipUnless(NVCC_BIN.is_file(), "CUDA nvcc not available on host")
    def test_sm121a_compiled_ptx_and_sass_isa_contracts_hold(self) -> None:
        mod = _load_module("verify_ptx_isa_contracts", PTX_ISA_SCRIPT)
        proofs = mod.verify_all_ptx_isa()
        self.assertGreaterEqual(len(proofs), 43)
        for p in proofs:
            self.assertEqual(p.max_stack_bytes, 0)
            self.assertEqual(p.max_spill_stores, 0)
            self.assertEqual(p.max_spill_loads, 0)


if __name__ == "__main__":
    unittest.main()
