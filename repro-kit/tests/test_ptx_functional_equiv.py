# SPDX-License-Identifier: AGPL-3.0-only
"""Pytest suite for Micro-Kraken compiled `sm_121a` PTX-to-Z3 functional equivalence."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
LIFTER_SCRIPT = ROOT / "repro-kit" / "formal" / "ptx_z3_lifter.py"
VERIFIER_SCRIPT = ROOT / "repro-kit" / "formal" / "verify_ptx_functional_equiv.py"
NVCC_BIN = Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")

EXPECTED_THEOREMS = (
    "PTX-EQ-1",
    "PTX-EQ-2",
    "PTX-EQ-3",
    "PTX-EQ-4",
    "PTX-EQ-5",
    "PTX-EQ-6",
    "PTX-EQ-7",
    "PTX-EQ-8",
    "PTX-EQ-9",
    "PTX-EQ-10",
    "PTX-EQ-11",
    "PTX-EQ-12",
    "PTX-EQ-13",
    "PTX-EQ-14",
)
EXPECTED_SOURCES = (
    "kernels/gb10/deepseek-v4.1/cb3/fq15_ternary_moe.cu",
    "kernels/gb10/common/dense_gemv_fp8w.cu",
    "kernels/gb10/common/paged_decode_attn_fp8.cu",
    "kernels/gb10/common/sampler_topk_candidates.cu",
    "crates/spark-runtime/src/sampler/device_topk.rs",
    "kernels/gb10/common/transpose_u8.cu",
    "kernels/gb10/common/eym_spike_gemm.cu",
    "kernels/gb10/common/tans_bf16_gemv.cu",
    "kernels/gb10/common/tans_fp8_gemv.cu",
    "crates/atlas-quant/src/tans_fp8.rs",
    "kernels/gb10/common/modular_delta_apply.cu",
    "kernels/gb10/common/dyadic_bf16_gemv.cu",
    "kernels/gb10/common/pascal_shell16_gemv.cu",
    "crates/atlas-quant/src/proof_codecs.rs",
    "kernels/gb10/common/fq15_complement_lut_gemv.cu",
    "kernels/gb10/common/voronoi_lmhead_refine.cu",
    "kernels/gb10/common/fq15_complement_moe.cu",
    "crates/spark-model/src/weight_loader/deepseek_v41/fq15_complement_lut.rs",
    "kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu",
    "kernels/gb10/qwen4-35b-a3b/nvfp4/qwen4_qtip_moe.cu",
)


class PtxFunctionalEquivTests(unittest.TestCase):
    def _assert_attestation_valid(self, payload: dict[str, object], expected_mode: str) -> None:
        self.assertEqual(payload["suite"], "sm121a-ptx-z3-functional-equivalence")
        self.assertEqual(payload["mode"], expected_mode)
        self.assertEqual(payload["arch"], "sm_121a")
        self.assertEqual(payload["theorems_proved"], 14)
        self.assertEqual(payload["theorems_total"], 14)
        self.assertTrue(payload["all_non_vacuous"])
        self.assertTrue(payload["all_proved"])
        self.assertTrue(payload["all_mutations_caught"])
        self.assertGreaterEqual(int(payload["total_ptx_instructions_lifted"]), 2250)

        proofs = payload["proofs"]
        assert isinstance(proofs, list)
        self.assertEqual(tuple(p["theorem"] for p in proofs), EXPECTED_THEOREMS)
        for p in proofs:
            self.assertTrue(p["premises_satisfiable"], f"{p['theorem']} failed anti-vacuity")
            self.assertTrue(p["theorem_proved"], f"{p['theorem']} failed proof")
            self.assertTrue(p["mutation_caught"], f"{p['theorem']} missed PTX mutation")
            self.assertGreater(int(p["ptx_instructions_lifted"]), 0)
            self.assertTrue(str(p["anti_vacuity_witness"]).strip())
            self.assertTrue(str(p["mutation_description"]).strip())
            self.assertTrue(str(p["mutation_counterexample"]).strip())
            self.assertTrue(str(p["status"]).startswith("PROVED"))

        digests = payload["bound_sources_sha256"]
        assert isinstance(digests, dict)
        for rel_src in EXPECTED_SOURCES:
            self.assertIn(rel_src, digests)
            self.assertEqual(len(str(digests[rel_src])), 64)

        raw_json = json.dumps(payload)
        self.assertNotIn(str(Path.home()), raw_json)
        self.assertNotIn("/" + "home/", raw_json)

    def test_ptx_z3_lifter_isa_primitives_and_mutators(self) -> None:
        # Execute Z3 checks in a subprocess so libz3's thread pool stays isolated from pytest.
        driver = """
import sys
import z3
sys.path.insert(0, sys.argv[1])
import ptx_z3_lifter as lifter

# 1. Verify bitfield, permute, mul.hi, mad.wide, predicated instructions, and diamond CFG
snippet = '''
.visible .entry isa_smoke(.param .u32 p_a, .param .u32 p_b)
{
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<4>;
    ld.param.u32 %r1, [p_a];
    ld.param.u32 %r2, [p_b];
    bfe.u32 %r3, %r1, 8, 8;
    bfi.b32 %r4, %r3, %r2, 16, 8;
    prmt.b32 %r5, %r1, %r2, 0x7654;
    mul.hi.u32 %r6, %r1, %r2;
    mad.wide.u32 %rd1, %r1, %r2, 7;
    setp.eq.u32 %p1, %r1, 0;
    mov.b32 %r7, 11;
    @%p1 mov.b32 %r7, 22;
    @!%p1 bra $L_NZ;
    add.u32 %r8, %r7, 1;
    bra.uni $L_DONE;
$L_NZ:
    add.u32 %r8, %r7, 2;
$L_DONE:
    ret;
}
'''
fn = lifter.parse_ptx_function(snippet)
a = z3.BitVec("a", 32)
b = z3.BitVec("b", 32)
res = lifter.PtxSymbolicExecutor(fn, params={"p_a": a, "p_b": b}).execute()
st = res.exit_state.regs
s = z3.Solver()
expected_bfe = z3.ZeroExt(24, z3.Extract(15, 8, a))
expected_bfi = (b & z3.BitVecVal(0xFF00FFFF, 32)) | (expected_bfe << 16)
expected_hi = z3.Extract(63, 32, z3.ZeroExt(32, a) * z3.ZeroExt(32, b))
expected_mad = z3.ZeroExt(32, a) * z3.ZeroExt(32, b) + z3.BitVecVal(7, 64)
expected_r8 = z3.If(a == 0, z3.BitVecVal(23, 32), z3.BitVecVal(13, 32))
s.add(z3.Or(
    st["%r3"] != expected_bfe,
    st["%r4"] != expected_bfi,
    st["%r5"] != b,
    st["%r6"] != expected_hi,
    st["%rd1"] != expected_mad,
    st["%r8"] != expected_r8,
))
assert s.check() == z3.unsat

# 2. Verify FP32 FTZ flushing and BF16 round-trip conversion
fp_snippet = '''
    cvt.f32.bf16 %f1, %rs1;
    abs.ftz.f32 %f2, %f1;
    add.rn.ftz.f32 %f3, %f2, 0f00000000;
    cvt.rn.bf16.f32 %rs2, %f3;
    ret;
'''
fp_fn = lifter.parse_ptx_snippet(fp_snippet, name="fp_smoke")
bf = z3.BitVec("bf", 16)
fp_res = lifter.PtxSymbolicExecutor(fp_fn, init_regs={"%rs1": bf}).execute()
# Any subnormal BF16 (exp==0, mant!=0) must flush to +0.0 (0x0000) under .ftz
s2 = z3.Solver()
is_bf_sub = z3.And(z3.Extract(14, 7, bf) == 0, z3.Extract(6, 0, bf) != 0)
s2.add(is_bf_sub, fp_res.exit_state.regs["%rs2"] != z3.BitVecVal(0, 16))
assert s2.check() == z3.unsat

# 3. Verify back-edge rejection prevents silent unsound loop lifting
loop_fn = lifter.parse_ptx_snippet("$L_LOOP:\\n add.s32 %r1, %r1, 1;\\n bra $L_LOOP;\\n", name="loop")
try:
    lifter.PtxSymbolicExecutor(loop_fn).execute()
    raise AssertionError("Expected back-edge ValueError")
except ValueError as exc:
    assert "Back-edge" in str(exc)

# 4. Verify predicate-flip mutator actually modifies AST
mut_fn, desc = lifter.mutate_flip_setp_cmp(fn, "eq", "ne")
assert "setp.ne." in desc and mut_fn.instruction_count() == fn.instruction_count()
print("OK")
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", driver, str(LIFTER_SCRIPT.parent)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"PTX-Z3 lifter ISA unit test failed:\n{proc.stdout}\n{proc.stderr}",
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_offline_selftest_proves_all_fourteen_theorems_and_json_attestation(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(VERIFIER_SCRIPT), "--offline-selftest", "--json"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Offline PTX->Z3 selftest failed:\n{proc.stdout}\n{proc.stderr}",
        )
        payload = json.loads(proc.stdout)
        self._assert_attestation_valid(payload, expected_mode="offline-selftest")

    @unittest.skipUnless(NVCC_BIN.is_file(), "CUDA nvcc not available on host")
    def test_live_nvcc_sm121a_proves_all_fourteen_theorems(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(VERIFIER_SCRIPT), "--json"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Live sm_121a PTX->Z3 verification failed:\n{proc.stdout}\n{proc.stderr}",
        )
        payload = json.loads(proc.stdout)
        self._assert_attestation_valid(payload, expected_mode="live-nvcc")
        self.assertIn("release", str(payload["nvcc_version"]))
        self.assertGreater(float(payload["nvcc_compile_ms"]), 0.0)


if __name__ == "__main__":
    unittest.main()
