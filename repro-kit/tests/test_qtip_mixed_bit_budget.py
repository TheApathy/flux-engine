#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline unit tests for Workstream C: Mixed-Bit K2/K3/K4 + BF16 Dense QTIP Quantizer."""

from __future__ import annotations

import json
import py_compile
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib-only offline CI runners
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import quantize_qwen4_qtip as qq  # noqa: E402


def _build_synthetic_candidates(
    num_layers: int,
    candidate_bits_x2: tuple[int, ...],
    num_experts: int = 256,
    hidden: int = 2048,
    inter: int = 512,
    include_row_scales: bool = True,
) -> list[qq.LayerBudgetCandidate]:
    """Build deterministic convex distortion curves with realistic U-shaped edge sensitivity."""
    num_weights = qq.qtip_layer_routed_weights(num_experts, hidden, inter)
    # Convex distortion decay per bit-width (strictly decreasing marginal gain -Δkl/Δbytes).
    base_kl_by_bx2 = {
        4: 0.1600,  # k2   (2.0 bpw)
        5: 0.0720,  # k2.5 (2.5 bpw)
        6: 0.0320,  # k3   (3.0 bpw)
        7: 0.0145,  # k3.5 (3.5 bpw)
        8: 0.0065,  # k4   (4.0 bpw)
        10: 0.0014,  # k5  (5.0 bpw)
    }
    candidates: list[qq.LayerBudgetCandidate] = []
    for l_idx in range(num_layers):
        # Smoothly varying interior sensitivity + strong edge-layer protection.
        edge_w = qq.edge_layer_sensitivity_weight(l_idx, num_layers, edge_boost=4.0)
        interior_mod = 1.0 + 0.15 * ((l_idx * 7) % 11) / 10.0
        sens = edge_w * interior_mod
        opts = [
            qq.LayerRateOption(
                rate=qq.bits_x2_to_rate_label(bx2),
                bits_x2=bx2,
                bytes=qq.qtip_layer_routed_bytes(
                    num_experts, hidden, inter, bx2, include_row_scales=include_row_scales
                ),
                kl_divergence=base_kl_by_bx2[bx2] * sens,
            )
            for bx2 in candidate_bits_x2
        ]
        candidates.append(
            qq.LayerBudgetCandidate(
                layer_id=f"layer_{l_idx:02d}",
                num_weights=num_weights,
                options=opts,
            )
        )
    return candidates


class TestQtipMixedBitBudgetAllocator(unittest.TestCase):
    """Convex Pareto KL/distortion-guided mixed-bit allocator tests."""

    def test_hits_322_bpw_target_across_40_48_75_layer_models(self):
        model_configs = [
            # (label, num_layers, num_experts, hidden, inter)
            ("qwen4-35b-40L", 40, 256, 2048, 512),
            ("qwen38-flash-48L", 48, 512, 2560, 640),
            ("deep-moe-75L", 75, 256, 2048, 512),
        ]
        candidate_sets = [
            ("k2-k3-k4", (4, 6, 8)),
            ("k2.5-k3-k3.5-k4", (5, 6, 7, 8)),
        ]
        target_bpw = 3.22

        for model_name, num_layers, num_experts, hidden, inter in model_configs:
            for cand_name, cand_bx2 in candidate_sets:
                with self.subTest(model=model_name, candidates=cand_name):
                    cands = _build_synthetic_candidates(
                        num_layers=num_layers,
                        candidate_bits_x2=cand_bx2,
                        num_experts=num_experts,
                        hidden=hidden,
                        inter=inter,
                        include_row_scales=True,
                    )
                    plan = qq.allocate_mixed_bit_budget_for_bpw(cands, target_bpw)
                    self.assertLessEqual(plan.total_bytes, plan.target_bytes)
                    self.assertEqual(len(plan.allocations), num_layers)
                    self.assertLessEqual(
                        abs(plan.average_bpw - target_bpw),
                        0.05,
                        f"{model_name} ({cand_name}): got average_bpw={plan.average_bpw:.4f}, target={target_bpw}",
                    )
                    # Edge layers (first and last) must receive the highest candidate rate (K4 = bits_x2=8).
                    self.assertEqual(plan.allocations[0].bits_x2, max(cand_bx2))
                    self.assertEqual(plan.allocations[-1].bits_x2, max(cand_bx2))
                    # Must actually use mixed widths (at least 2 distinct rates).
                    used_rates = {a.bits_x2 for a in plan.allocations}
                    self.assertGreaterEqual(len(used_rates), 2)

    def test_exact_parity_with_rust_bit_budget_unit_test(self):
        """Matches `crates/atlas-quant/src/bit_budget.rs::allocator_protects_high_kl_sensitivity_layers_within_budget`."""
        def make_layer(layer_id: str, sensitivity: float) -> qq.LayerBudgetCandidate:
            return qq.LayerBudgetCandidate(
                layer_id=layer_id,
                num_weights=1_000_000,
                options=[
                    qq.LayerRateOption("k2", 4, 250_000, 0.08 * sensitivity),
                    qq.LayerRateOption("k3", 6, 375_000, 0.02 * sensitivity),
                    qq.LayerRateOption("k4", 8, 500_000, 0.004 * sensitivity),
                ],
            )

        cands = [
            make_layer("layer_00", 5.0),
            make_layer("layer_01", 1.0),
            make_layer("layer_02", 1.0),
            make_layer("layer_03", 5.0),
        ]
        plan = qq.allocate_mixed_bit_budget(cands, 1_500_000)
        self.assertEqual(plan.total_bytes, 1_500_000)
        self.assertAlmostEqual(plan.average_bpw, 3.0, places=6)
        self.assertEqual([a.rate for a in plan.allocations], ["k4", "k2", "k2", "k4"])

        profile_json = plan.to_width_profile_json("gb10-3bpw-mixed")
        self.assertIn('"profile": "gb10-3bpw-mixed"', profile_json)
        self.assertIn('"rate": "k4"', profile_json)
        self.assertIn('"rate": "k2"', profile_json)

    def test_convex_pareto_prunes_dominated_and_non_convex_points(self):
        opts = [
            qq.LayerRateOption("k2", 4, 250, 1.00),
            qq.LayerRateOption("k2.5", 5, 312, 0.90),  # Non-convex interior: slope (0.10/62) < next (0.70/63)
            qq.LayerRateOption("k3", 6, 375, 0.20),
            qq.LayerRateOption("k3.5", 7, 437, 0.25),  # Dominated (higher KL than k3)
            qq.LayerRateOption("k4", 8, 500, 0.05),
        ]
        hull = qq.convex_pareto_frontier(opts)
        self.assertEqual([o.rate for o in hull], ["k2", "k3", "k4"])

    def test_rejects_infeasible_budget_and_invalid_kl(self):
        cands = _build_synthetic_candidates(2, (4, 6, 8), num_experts=4, hidden=64, inter=64)
        with self.assertRaisesRegex(ValueError, "infeasible byte budget"):
            qq.allocate_mixed_bit_budget(cands, 10)

        bad_neg = [
            qq.LayerBudgetCandidate(
                layer_id="bad",
                num_weights=100,
                options=[qq.LayerRateOption("k2", 4, 25, -0.1)],
            )
        ]
        with self.assertRaisesRegex(ValueError, "invalid KL/distortion"):
            qq.allocate_mixed_bit_budget(bad_neg, 100)

        bad_nan = [
            qq.LayerBudgetCandidate(
                layer_id="bad_nan",
                num_weights=100,
                options=[qq.LayerRateOption("k2", 4, 25, float("nan"))],
            )
        ]
        with self.assertRaisesRegex(ValueError, "invalid KL/distortion"):
            qq.allocate_mixed_bit_budget(bad_nan, 100)


class TestWidthProfileSchemaRoundTrip(unittest.TestCase):
    """Schema round-tripping matching `MixedBitBudgetPlan::to_width_profile_json`."""

    def test_roundtrip_all_supported_rates_enum_and_canonical(self):
        # Canonical labels emitted by Rust TrellisRate::label() AND enum names (K2, K2_5, K3, K3_5, K4, K5).
        expected_bx2 = [4, 5, 6, 7, 8, 10]
        enum_labels = ["K2", "K2_5", "K3", "K3_5", "K4", "K5"]
        canonical_labels = ["k2", "k2.5", "k3", "k3.5", "k4", "k5"]

        for label, bx2 in zip(enum_labels, expected_bx2):
            self.assertEqual(qq.parse_rate_to_bits_x2(label), bx2)
        for label, bx2 in zip(canonical_labels, expected_bx2):
            self.assertEqual(qq.parse_rate_to_bits_x2(label), bx2)
            self.assertEqual(qq.bits_x2_to_rate_label(bx2), label)

        # Build a 6-layer plan covering all 6 rates and serialize with to_width_profile_json.
        allocs = [
            qq.LayerAllocation(
                layer_id=f"layer_{i:02d}",
                rate=canonical_labels[i],
                bits_x2=expected_bx2[i],
                bytes=1000 * expected_bx2[i],
                kl_divergence=0.01 / (i + 1),
            )
            for i in range(6)
        ]
        tot_b = sum(a.bytes for a in allocs)
        plan = qq.MixedBitBudgetPlan(
            target_bytes=tot_b,
            total_bytes=tot_b,
            total_weights=tot_b * 2,
            average_bpw=4.0,
            total_kl=sum(a.kl_divergence for a in allocs),
            allocations=allocs,
        )
        json_str = plan.to_width_profile_json("qtip-all-rates-test")
        parsed = json.loads(json_str)

        # Verify exact Rust MixedBitBudgetPlan::to_width_profile_json top-level & per-layer keys.
        self.assertEqual(
            set(parsed.keys()),
            {"profile", "target_bytes", "total_bytes", "average_bpw", "total_kl", "layers"},
        )
        self.assertEqual(parsed["profile"], "qtip-all-rates-test")
        self.assertEqual(len(parsed["layers"]), 6)
        for idx, layer_obj in enumerate(parsed["layers"]):
            self.assertEqual(set(layer_obj.keys()), {"layer_id", "rate", "bytes", "kl"})
            self.assertEqual(layer_obj["layer_id"], f"layer_{idx:02d}")
            self.assertEqual(layer_obj["rate"], canonical_labels[idx])

        # Round-trip from file on disk.
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / "width_profile.json"
            p_path.write_text(json_str)
            loaded_bx2, meta = qq.load_width_profile(p_path, num_layers=6)
            self.assertEqual(loaded_bx2, expected_bx2)
            self.assertEqual(meta["profile"], "qtip-all-rates-test")

        # Also test loading enum-cased rates (`K2`, `K2_5`, `K3`, `K3_5`, `K4`, `K5`) + HF layer paths.
        enum_schema = {
            "profile": "enum-rates",
            "target_bytes": tot_b,
            "total_bytes": tot_b,
            "average_bpw": 3.3333,
            "total_kl": 0.025,
            "layers": [
                {
                    "layer_id": f"model.language_model.layers.{i}.mlp",
                    "rate": enum_labels[i],
                    "bytes": 1000 * expected_bx2[i],
                    "kl": 0.004,
                }
                for i in range(6)
            ],
        }
        loaded_enum, _ = qq.load_width_profile(enum_schema, num_layers=6)
        self.assertEqual(loaded_enum, expected_bx2)

        # Also test loading simple `{layer_idx: bpw}` map.
        simple_map = {"0": 2.0, "1": 2.5, "2": 3.0, "3": 3.5, "4": 4.0, "5": 5.0}
        loaded_simple, _ = qq.load_width_profile(simple_map, num_layers=6)
        self.assertEqual(loaded_simple, expected_bx2)

    def test_non_routed_tensors_preserved_untouched(self):
        non_routed = [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.linear_attn.in_proj_qkvz.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.12.self_attn.o_proj.weight_scale_inv",
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        ]
        routed = [
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.39.mlp.experts.255.down_proj.weight_scale",
            "model.language_model.layers.47.mlp.experts.511.up_proj.weight_scale_inv",
        ]
        for k in non_routed:
            self.assertIsNone(qq.ROUTED_EXPERT_RE.match(k), f"non-routed tensor falsely matched: {k}")
        for k in routed:
            self.assertIsNotNone(qq.ROUTED_EXPERT_RE.match(k), f"routed tensor missed: {k}")


class TestQtipBitPackingMath(unittest.TestCase):
    """Exact bit-width, byte-size, and 16-bit trellis window contract matching `qtip_backend.rs`."""

    def test_qtip_backend_byte_sizes_and_inference(self):
        geoms = [
            # Qwen4-35B-A3B
            (256, 2048, 512),
            # Qwen3.8-Flash-Next
            (512, 2560, 640),
        ]
        for num_experts, hidden, inter in geoms:
            w13_rs = qq.qtip_w13_routed_rs_bytes(num_experts, inter)
            w2_rs = qq.qtip_w2_routed_rs_bytes(num_experts, hidden)
            self.assertEqual(w13_rs, num_experts * (inter // 16) * 32 * 2)
            self.assertEqual(w2_rs, num_experts * hidden * 2)

            for bx2 in (4, 5, 6, 7, 8, 10):
                tb = qq.qtip_tile_bytes(bx2)
                self.assertEqual(tb, 16 * bx2)
                self.assertEqual(tb % 16, 0)
                self.assertEqual(qq.qtip_tile_u32_words(bx2), 4 * bx2)

                w13_q = qq.qtip_w13_routed_q_bytes(num_experts, hidden, inter, bx2)
                w2_q = qq.qtip_w2_routed_q_bytes(num_experts, hidden, inter, bx2)
                # Matches qtip_backend.rs::qtip_w13_routed_q_bytes & qtip_w2_routed_q_bytes verbatim.
                self.assertEqual(w13_q, num_experts * (inter // 16) * (hidden // 16) * (2 * bx2) * 16)
                self.assertEqual(w2_q, num_experts * (hidden // 32) * (inter // 16) * (2 * bx2) * 16)
                # Exact bpw check on payload bytes (excluding FP16 row scales):
                self.assertEqual(w13_q * 8, num_experts * 2 * inter * hidden * bx2 // 2)
                self.assertEqual(w2_q * 8, num_experts * hidden * inter * bx2 // 2)
                # Round-trip bits_x2 inference matching qtip_backend.rs::qtip_infer_bits_x2_from_*_bytes:
                self.assertEqual(qq.qtip_infer_bits_x2_from_w13_bytes(num_experts, hidden, inter, w13_q), bx2)
                self.assertEqual(qq.qtip_infer_bits_x2_from_w2_bytes(num_experts, hidden, inter, w2_q), bx2)

    def test_lsb_bitpack_and_trellis_window_recurrence(self):
        """Verify packed bitstream yields exact 16-bit windows expected by `qwen4_qtip_moe.cu`."""
        py_rng = random.Random(12345)
        for bx2 in (4, 5, 6, 7, 8, 10):
            with self.subTest(bits_x2=bx2):
                s_bits = 16 - bx2
                # Pure-Python reference check (runs on stdlib-only CI runners too).
                syms_row = [py_rng.randrange(0, 1 << bx2) for _ in range(128)]
                bitstream = 0
                for t, sym in enumerate(syms_row):
                    bitstream |= sym << (t * bx2)
                packed_bytes = bitstream.to_bytes(16 * bx2, "little")
                self.assertEqual(len(packed_bytes), 16 * bx2)
                state_py = 0
                for t, sym in enumerate(syms_row):
                    bit_pos = (t + 1) * bx2 - 16
                    if bit_pos < 0:
                        win = (bitstream << (-bit_pos)) & 0xFFFF
                    else:
                        win = (bitstream >> bit_pos) & 0xFFFF
                    expected_win = ((sym << s_bits) | state_py) & 0xFFFF
                    self.assertEqual(win, expected_win)
                    state_py = expected_win >> bx2

                if np is not None:
                    rng = np.random.default_rng(12345 + bx2)
                    syms = rng.integers(0, 1 << bx2, size=(8, 128), dtype=np.uint32)
                    packed = qq.pack_tile_symbols_np(syms, bx2)
                    self.assertEqual(packed.shape, (8, 16 * bx2))
                    wins = qq.extract_tile_windows_np(packed, bx2)
                    self.assertEqual(wins.shape, (8, 128))

                    state = np.zeros(8, dtype=np.uint32)
                    for t in range(128):
                        expected_win = ((syms[:, t] << np.uint32(s_bits)) | state) & np.uint32(0xFFFF)
                        np.testing.assert_array_equal(wins[:, t], expected_win)
                        state = expected_win >> np.uint32(bx2)


class TestSyntaxAndNvccCompile(unittest.TestCase):
    """Syntax check of quantizer script + nvcc compile smoke check of `CUDA_ENCODER_SRC`."""

    def test_py_compile_quantizer_script(self):
        script_path = SCRIPTS_DIR / "quantize_qwen4_qtip.py"
        compiled = py_compile.compile(str(script_path), doraise=True)
        self.assertTrue(bool(compiled))

    def test_nvcc_compiles_cuda_encoder_src_all_bit_widths(self):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if not Path(nvcc).exists():
            self.skipTest("nvcc not installed in this environment")

        # Verify CUDA_ENCODER_SRC declares kernels/dispatch for bits_x2 = 4, 5, 6, 7, 8, 10.
        for bx2 in (4, 5, 6, 7, 8, 10):
            self.assertIn(f"case {bx2}:", qq.CUDA_ENCODER_SRC)

        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "qtip_enc_smoke.cu"
            so_path = Path(td) / "libqtip_enc_smoke.so"
            cu_path.write_text(qq.CUDA_ENCODER_SRC)
            # Compile PTX/shared library cleanly (sm_80 is universally supported by CUDA 12/13;
            # also compile for sm_121a if supported on Blackwell GB10).
            arch = "sm_121a"
            proc = subprocess.run(
                [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", f"-arch={arch}", "-o", str(so_path), str(cu_path)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 and "Unsupported gpu architecture" in proc.stderr:
                arch = "sm_80"
                proc = subprocess.run(
                    [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", f"-arch={arch}", "-o", str(so_path), str(cu_path)],
                    capture_output=True,
                    text=True,
                )
            self.assertEqual(
                proc.returncode,
                0,
                f"nvcc compile failed (arch={arch}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(so_path.is_file() and so_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
