# SPDX-License-Identifier: AGPL-3.0-only

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ModuleNotFoundError:
    import pytest

    pytest.skip("numpy is not installed", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "repro-kit" / "scripts" / "repack_qwen4_ple_d4s4.py"
SPEC = importlib.util.spec_from_file_location("repack_qwen4_ple_d4s4", MODULE_PATH)
assert SPEC and SPEC.loader
R = importlib.util.module_from_spec(SPEC)
# dataclasses resolve string annotations through sys.modules.
sys.modules[SPEC.name] = R
SPEC.loader.exec_module(R)

AUTODETECT_PATH = ROOT / "repro-kit" / "flux-autodetect"


def _load_flux_autodetect():
    loader = importlib.machinery.SourceFileLoader("flux_autodetect_d4s4_test", str(AUTODETECT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


FA = _load_flux_autodetect()

CUDA_SOURCE = ROOT / "kernels" / "gb10" / "common" / "qwen4_ple_d4s4.cu"
RUST_SOURCE = ROOT / "crates" / "spark-model" / "src" / "layers" / "qwen4_ple" / "d4s4.rs"

# Pinned in d4s4.rs (PY_CODEBOOK_SHA256 / PY_GOLDEN); changing the format must update both.
CODEBOOK_SHA256 = "b7d034fa81ffa709bfe3430e16d49acb4efaede8f147b6308d80508596219e30"
GOLDEN = {
    ("d4s4", 0): "2edc5e82145965572576c37bc1b9e30a70ffa58f72b2c6ab68e7fc0688766caa",
    ("d4s4", 64): "7c347f02a12e862e1ffb13dd3243a44f381e8e28b58bccc9732558271ad2653f",
    ("nvfp4", 0): "cf38949cb7d4c8b59a84a64050bb7bb9defd3ec22bbfc8d83843c8bb0b3dd407",
    ("nvfp4", 64): "f5607d30d3a10e1d22096445fc2d96170370d05933920624aaddcd25114405a5",
}


def warp_fwht(coords: np.ndarray) -> np.ndarray:
    """Emulate the CUDA kernel's lane layout: lane l owns elements 2l and 2l + 1."""
    lanes = np.stack([coords[0::2] + coords[1::2], coords[0::2] - coords[1::2]], axis=1).astype(np.int64)
    mask = 1
    while mask < 32:
        other = lanes[np.arange(32) ^ mask]
        upper = (np.arange(32) & mask) != 0
        lanes = np.where(upper[:, None], other - lanes, lanes + other)
        mask <<= 1
    return lanes.reshape(-1)


class CodebookTests(unittest.TestCase):
    def test_codebook_is_256_lowest_energy_d4_points_in_canonical_order(self):
        cb = R.D4_CODEBOOK.astype(np.int32)
        self.assertEqual(cb.shape, (256, 4))
        self.assertTrue(((cb.sum(axis=1) % 2) == 0).all())
        keys = [(int((p**2).sum()), *map(int, p)) for p in cb]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), 256)
        shells = {n: sum(1 for k in keys if k[0] == n) for n in (0, 2, 4, 6, 8, 10)}
        self.assertEqual(shells, {0: 1, 2: 24, 4: 24, 6: 96, 8: 24, 10: 87})
        self.assertEqual(R.codebook_sha256(), CODEBOOK_SHA256)

    def test_cuda_and_rust_pin_the_same_codebook(self):
        text = CUDA_SOURCE.read_text()
        body = text[text.index("// BEGIN D4_CODEBOOK") : text.index("// END D4_CODEBOOK")]
        body = body[body.index("= {") + 3 :]
        numbers = [int(tok) for tok in re.findall(r"-?\d+", body)]
        self.assertEqual(numbers, R.D4_CODEBOOK.reshape(-1).tolist())
        self.assertIn('extern "C" __global__ void qwen4_ple_d4s4_gather_bf16(', text)
        rust = RUST_SOURCE.read_text()
        self.assertIn(CODEBOOK_SHA256, rust)
        for digest in GOLDEN.values():
            self.assertIn(digest, rust)

    def test_cuda_warp_butterfly_matches_reference_fwht(self):
        rng = np.random.default_rng(7)
        for _ in range(16):
            codes = rng.integers(0, 256, size=16)
            coords = R.D4_CODEBOOK[codes].astype(np.int64).reshape(-1)
            np.testing.assert_array_equal(warp_fwht(coords), R.fwht64(coords))


class FormatTests(unittest.TestCase):
    def test_hadamard_is_an_exact_involution(self):
        h = R.fwht64(np.eye(64, dtype=np.float32)) * R.HADAMARD_NORM
        np.testing.assert_allclose(h @ h, np.eye(64), atol=1e-6)
        x = np.random.default_rng(3).integers(-3, 4, size=(5, 64)).astype(np.float32)
        np.testing.assert_array_equal(R.fwht64(R.fwht64(x)) * np.float32(1 / 64), x)

    def test_golden_decode_bits_match_rust_reference(self):
        for (mode, hadamard), digest in GOLDEN.items():
            raw = R.golden_decode_bf16(mode, hadamard)
            self.assertEqual(len(raw), 3 * 160 * 2)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, (mode, hadamard))

    def test_d4s4_decode_formula_is_integer_fwht_times_scale(self):
        codes = np.arange(32, dtype=np.uint8).reshape(1, 32) * 7
        scales = np.array([[0x38, 0x41]], dtype=np.uint8)  # 1.0 and 2.25
        g = 0.5
        out = R.dequantize_d4s4(codes, scales, g, 128, 64)
        coords = R.D4_CODEBOOK[codes[0]].astype(np.int32).reshape(2, 64)
        expected = np.concatenate(
            [R.fwht64(coords[0]) * np.float32(0.5 * 0.125), R.fwht64(coords[1]) * np.float32(1.125 * 0.125)]
        ).astype(np.float32)
        np.testing.assert_array_equal(out[0], expected)

    def test_bf16_rounding_is_nearest_even(self):
        vals = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, -2.5, 3.0e-3], dtype=np.float32)
        bits = R.f32_to_bf16_bits(vals)
        self.assertEqual(bits.tolist()[:4], [0x3F80, 0x3F80, 0x3F82, 0xC020])

    def test_quantized_codes_are_nearest_codewords(self):
        x = R.heavy_tailed_table(64, 128, 5)
        g = R.d4s4_global_scale(float(R.d4s4_group_guess(x, 64).max()))
        codes, scales = R.quantize_d4s4(x, g, 64)
        groups = R.fwht64(x.reshape(-1, 64)) * R.HADAMARD_NORM
        s = R.FP8_E4M3_LUT[scales.reshape(-1)] * np.float32(g)
        vecs = (groups / s[:, None]).reshape(-1, 4)
        chosen = R.D4_CODEBOOK_F32[codes.reshape(-1)]
        dist_chosen = ((vecs - chosen) ** 2).sum(axis=1)
        dist_best = ((vecs[:, None, :] - R.D4_CODEBOOK_F32[None]) ** 2).sum(axis=2).min(axis=1)
        np.testing.assert_allclose(dist_chosen, dist_best, rtol=1e-5, atol=1e-6)


class RepackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.src = cls.root / "src"
        cls.src.mkdir()
        cls.refs = R.write_synthetic_checkpoint(cls.src, rows=1536, width=128)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def repack(self, mode, hadamard, tag=""):
        out = self.root / f"out-{mode}-{hadamard}{tag}"
        manifest = R.repack(self.src, out, mode=mode, hadamard=hadamard, chunk_rows=500, verbose=False)
        return manifest, out

    def restored(self, out_dir, manifest):
        for entry in manifest["tensors"]:
            codes, scales, g = R.load_packed(out_dir, entry)
            yield entry, R.dequantize(manifest["mode"], codes, scales, g, entry["width"], manifest["hadamard"])

    def test_d4s4_hadamard_quality_and_compression(self):
        manifest, out_dir = self.repack("d4s4", 64)
        self.assertEqual(manifest["format"], "qwen4-ple-d4s4-v1")
        self.assertEqual(manifest["codebook"]["sha256"], CODEBOOK_SHA256)
        for entry, restored in self.restored(out_dir, manifest):
            ref = self.refs[entry["source_name"]]
            cos = R.cosine_rows(ref, restored)
            self.assertGreater(float(cos.mean()), 0.94, entry["source_name"])
            self.assertGreater(float(np.median(cos)), 0.94)
            self.assertGreater(R.sqnr_db(ref, restored), 9.5)
        stats = manifest["stats"]
        self.assertAlmostEqual(stats["bits_per_weight"], 2.125, places=2)
        self.assertGreater(stats["ratio_vs_fp8"], 3.5)
        self.assertGreater(stats["ratio_vs_bf16"], 7.0)
        self.assertLess(stats["projected_qwen4_35b_resident_gib"], 5.2)

    def test_hadamard_beats_plain_d4s4_on_heavy_tails(self):
        def mean_cos(hadamard):
            manifest, out_dir = self.repack("d4s4", hadamard, tag="-cmp")
            return np.mean([R.cosine_rows(self.refs[e["source_name"]], r).mean() for e, r in self.restored(out_dir, manifest)])

        self.assertGreater(mean_cos(64), mean_cos(0) + 0.01)

    def test_nvfp4_mode(self):
        for hadamard in (0, 64):
            manifest, out_dir = self.repack("nvfp4", hadamard)
            self.assertEqual(manifest["format"], "qwen4-ple-nvfp4-v1")
            self.assertIsNone(manifest["codebook"])
            for entry, restored in self.restored(out_dir, manifest):
                self.assertGreater(float(R.cosine_rows(self.refs[entry["source_name"]], restored).mean()), 0.98)
            self.assertAlmostEqual(manifest["stats"]["bits_per_weight"], 4.5, places=2)

    def test_checkpoint_manifest_index_and_checksums(self):
        manifest, out_dir = self.repack("d4s4", 64, tag="-chk")
        manifest_path = out_dir / "ple_d4s4_manifest.json"
        self.assertTrue(manifest_path.is_file())
        on_disk = json.loads(manifest_path.read_text())
        self.assertEqual(on_disk, json.loads(json.dumps(manifest)))
        self.assertEqual([t["shard"] for t in manifest["tensors"]], [0, 1])
        self.assertEqual([t["source_dtype"] for t in manifest["tensors"]], ["F8_E4M3", "BF16"])

        index = json.loads((out_dir / "model.safetensors.index.json").read_text())
        wm = index["weight_map"]
        self.assertIn("model.language_model.layers.2.ple.key_proj.weight", wm)
        for entry in manifest["tensors"]:
            path = out_dir / entry["file"]
            self.assertFalse(path.is_symlink())
            self.assertEqual(path.stat().st_size, entry["bytes"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
            header, _ = R.read_safetensors_header(path)
            c_name = entry["codes_name"]
            s_name = entry["scales_name"]
            g_name = entry["global_scale_name"]
            self.assertTrue(c_name.endswith(".d4s4_codes"))
            self.assertTrue(s_name.endswith(".d4s4_scales"))
            self.assertTrue(g_name.endswith(".d4s4_global_scale"))
            self.assertIn(c_name, wm)
            self.assertIn(s_name, wm)
            self.assertIn(g_name, wm)
            self.assertNotIn(entry["source_name"], wm)
            self.assertEqual(header[c_name]["dtype"], "U8")
            self.assertEqual(header[c_name]["shape"], [entry["rows"], entry["padded_width"] // 4])
            self.assertEqual(header[s_name]["dtype"], "F8_E4M3")
            self.assertEqual(header[s_name]["shape"], [entry["rows"], entry["padded_width"] // 64])
            self.assertEqual(header[g_name]["shape"], [1])
            _, _, g = R.load_packed(out_dir, entry)
            self.assertEqual(np.float32(g), np.float32(entry["global_scale"]))
        self.assertFalse(list(out_dir.glob("*.partial")))

    def test_sidecar_layout_preserves_legacy_manifest_and_shard_schema(self):
        sidecar_dir = self.root / "sidecar" / R.MANIFEST_DIR
        manifest = R.repack(self.src, sidecar_dir, mode="d4s4", hadamard=64, chunk_rows=500, verbose=False)
        self.assertTrue((sidecar_dir / "manifest.json").is_file())
        entry = manifest["tensors"][0]
        header, _ = R.read_safetensors_header(sidecar_dir / entry["file"])
        self.assertIn("codes", header)
        self.assertIn("scales", header)
        self.assertIn("global_scale", header)

    def test_symlink_unchanged_shards_default_and_copy_override(self):
        out_sym = self.root / "cli-symlink-default"
        self.assertEqual(
            R.main(["--source", str(self.src), "--output", str(out_sym), "--mode", "d4s4"]),
            0,
        )
        shard1_sym = out_sym / "model-00001-of-00002.safetensors"
        shard2_sym = out_sym / "model-00002-of-00002.safetensors"
        self.assertTrue(shard1_sym.is_symlink(), "unchanged shard must be symlinked by default")
        self.assertEqual(shard1_sym.resolve(), (self.src / "model-00001-of-00002.safetensors").resolve())
        self.assertFalse(shard2_sym.is_symlink(), "PLE shard must be repacked cleanly, never symlinked")
        sym_manifest = json.loads((out_sym / "ple_d4s4_manifest.json").read_text())
        self.assertEqual(sym_manifest["backbone_shards"]["unchanged_policy"], "symlink")
        self.assertEqual(sym_manifest["backbone_shards"]["symlinked"], ["model-00001-of-00002.safetensors"])
        self.assertEqual(sym_manifest["backbone_shards"]["repacked"], ["model-00002-of-00002.safetensors"])

        out_copy = self.root / "cli-copy-override"
        self.assertEqual(
            R.main(
                [
                    "--source",
                    str(self.src),
                    "--output",
                    str(out_copy),
                    "--mode",
                    "d4s4",
                    "--copy-unchanged-shards",
                ]
            ),
            0,
        )
        shard1_copy = out_copy / "model-00001-of-00002.safetensors"
        self.assertFalse(shard1_copy.is_symlink(), "--copy-unchanged-shards must copy instead of symlinking")
        self.assertEqual(shard1_copy.read_bytes(), (self.src / "model-00001-of-00002.safetensors").read_bytes())
        copy_manifest = json.loads((out_copy / "ple_d4s4_manifest.json").read_text())
        self.assertEqual(copy_manifest["backbone_shards"]["unchanged_policy"], "copy")
        self.assertEqual(copy_manifest["backbone_shards"]["copied"], ["model-00001-of-00002.safetensors"])

    def test_protect_layers_and_shared_expert_policy_in_mixed_checkpoint(self):
        mixed_src = self.root / "mixed-src"
        mixed_src.mkdir()
        ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        ple_rows = R.heavy_tailed_table(256, 128, 77)
        ple_bf16 = R.f32_to_bf16_bits(ple_rows)
        layer1_fp8 = np.arange(64, dtype=np.uint8).reshape(8, 8)
        shared_bf16 = np.arange(16, dtype=np.uint16).reshape(4, 4) + 100
        R.write_safetensors(
            mixed_src / "model-00001-of-00001.safetensors",
            [
                (f"{ple_prefix}.shard_0.weight", "BF16", [256, 128], ple_bf16.tobytes()),
                ("model.language_model.layers.1.mlp.experts.0.gate_proj.weight", "F8_E4M3", [8, 8], layer1_fp8.tobytes()),
                ("model.language_model.layers.12.mlp.shared_expert.down_proj.weight", "BF16", [4, 4], shared_bf16.tobytes()),
                ("model.language_model.layers.39.self_attn.q_proj.weight", "BF16", [4, 4], shared_bf16.tobytes()),
            ],
            {"format": "pt"},
        )
        (mixed_src / "tokenizer-compat").mkdir()
        (mixed_src / "tokenizer-compat" / "tokenizer.json").write_text('{"version":"1.0"}\n')
        (mixed_src / "config.json").write_text('{"model_type":"qwen4_moe"}\n')

        mixed_out = self.root / "mixed-out"
        rc = R.main(
            [
                "--source",
                str(mixed_src),
                "--output",
                str(mixed_out),
                "--mode",
                "d4s4",
                "--symlink-unchanged-shards",
                "--protect-layers",
                "0,1,38,39",
                "--protect-shared-expert",
            ]
        )
        self.assertEqual(rc, 0)
        manifest = json.loads((mixed_out / "ple_d4s4_manifest.json").read_text())
        policy = manifest["protection_policy"]
        self.assertEqual(policy["protected_layers"], [0, 1, 38, 39])
        self.assertTrue(policy["protect_shared_expert"])
        self.assertEqual(policy["preserved_higher_precision_tensors"], 3)
        # Verify layer-1 PLE was STILL repacked to D4S4 while layer-1 MoE + shared_expert + layer-39 stayed FP8/BF16!
        header, base = R.read_safetensors_header(mixed_out / "model-00001-of-00001.safetensors")
        self.assertIn(f"{ple_prefix}.shard_0.d4s4_codes", header)
        self.assertNotIn(f"{ple_prefix}.shard_0.weight", header)
        self.assertEqual(header["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"]["dtype"], "F8_E4M3")
        self.assertEqual(header["model.language_model.layers.12.mlp.shared_expert.down_proj.weight"]["dtype"], "BF16")
        self.assertEqual(header["model.language_model.layers.39.self_attn.q_proj.weight"]["dtype"], "BF16")
        raw = (mixed_out / "model-00001-of-00001.safetensors").read_bytes()
        b0, b1 = header["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"]["data_offsets"]
        self.assertEqual(raw[base + b0 : base + b1], layer1_fp8.tobytes())
        # Verify tokenizer.json convenience link to tokenizer-compat/tokenizer.json
        self.assertTrue((mixed_out / "tokenizer.json").is_file())

    def test_corrupted_shard_is_rejected(self):
        manifest, out_dir = self.repack("d4s4", 0, tag="-corrupt")
        entry = manifest["tensors"][0]
        path = out_dir / entry["file"]
        data = bytearray(path.read_bytes())
        data[-5] ^= 0xFF
        path.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            R.load_packed(out_dir, entry)

    def test_padded_width_rows_decode_to_logical_width(self):
        x = R.heavy_tailed_table(40, 160, 9)
        g = R.d4s4_global_scale(float(R.d4s4_group_guess(x, 64).max()))
        codes, scales = R.quantize_d4s4(x, g, 64)
        self.assertEqual(codes.shape, (40, 48))
        self.assertEqual(scales.shape, (40, 3))
        restored = R.dequantize_d4s4(codes, scales, g, 160, 64)
        self.assertEqual(restored.shape, (40, 160))
        self.assertGreater(float(R.cosine_rows(x, restored).mean()), 0.93)

    def test_cli_requires_source_and_rejects_bad_arguments(self):
        with self.assertRaises(SystemExit):
            R.main([])
        with self.assertRaises(SystemExit):
            R.main(["--source", str(self.src), "--output", str(self.root / "x"), "--hadamard", "32"])
        with self.assertRaises(SystemExit):
            R.main(["--source", str(self.src), "--output", str(self.root / "x"), "--protect-layers", "0,bad"])


class AutodetectD4s4Tests(unittest.TestCase):
    def _base_35b_info(self, path: str, ple_d4s4: bool = False):
        return {
            "kernel_target": "qwen4-35b-a3b",
            "selected_binary": "/opt/flux/bin/flux-server-real",
            "path": path,
            "name": Path(path).name,
            "ple_dir": None,
            "ple_d4s4": ple_d4s4,
            "quantization": "NVFP4",
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_experts": 256,
            "speculative": {
                "mode": "dflash",
                "drafter_path": "/models/Qwen4-35B-A3B-DFlash2",
                "gamma": 7,
                "num_drafts": 7,
                "native_mtp_k": 0,
            },
            "requires_qwen4_qsa": True,
            "recommended_max_seq_len": 262144,
            "max_position_embeddings": 262144,
            "recommended_tool_call_parser": "qwen3_coder",
        }

    def test_detects_ple_d4s4_via_manifest_or_safetensors_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            by_manifest = root / "m1"
            by_manifest.mkdir()
            (by_manifest / "ple_d4s4_manifest.json").write_text('{"mode":"d4s4","format":"qwen4-ple-d4s4-v1"}\n')
            self.assertTrue(FA.has_ple_d4s4_checkpoint(by_manifest))

            by_index = root / "m2"
            by_index.mkdir()
            (by_index / "model.safetensors.index.json").write_text(
                '{"weight_map":{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.d4s4_codes":"model-00004.safetensors"}}\n'
            )
            self.assertTrue(FA.has_ple_d4s4_checkpoint(by_index))

            plain = root / "m3"
            plain.mkdir()
            (plain / "model.safetensors.index.json").write_text(
                '{"weight_map":{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":"model-00004.safetensors"}}\n'
            )
            self.assertFalse(FA.has_ple_d4s4_checkpoint(plain))

    def test_uma_kv_budget_charges_5_1_gib_ple_and_unlocks_c64_on_gb10(self):
        hw_gb10 = {
            "hardware_recipe": "flux-nextgen-max-prefill-decode.env",
            "unified_memory_architecture": True,
            "sm_family": "gb10-sm121a",
            "mem_available_gib": 94.0,
        }
        fp8_info = self._base_35b_info("/models/Qwen4-35B-A3B-NVFP4-Hybrid", ple_d4s4=False)
        d4s4_info = self._base_35b_info("/models/Qwen4-35B-A3B-NVFP4-D4S4", ple_d4s4=True)

        uma_fp8 = FA.calculate_uma_kv_budget(fp8_info, hw_gb10, concurrency=16)
        uma_d4s4 = FA.calculate_uma_kv_budget(d4s4_info, hw_gb10, concurrency=16)

        self.assertEqual(uma_fp8["ple_resident_gib"], 19.1)
        self.assertEqual(uma_fp8["model_weights_per_gpu_gib"], 42.5)
        self.assertEqual(uma_d4s4["ple_resident_gib"], 5.1)
        self.assertEqual(uma_d4s4["model_weights_per_gpu_gib"], 28.5)
        self.assertAlmostEqual(
            uma_d4s4["model_weights_per_gpu_gib"] - uma_fp8["model_weights_per_gpu_gib"],
            -14.0,
            places=2,
        )
        self.assertGreater(uma_d4s4["max_kv_pool_tokens"], uma_fp8["max_kv_pool_tokens"] + 500_000)

        with (
            mock.patch.dict(os.environ, {"FLUX_CONCURRENCY": "64"}, clear=True),
            mock.patch.object(FA, "detect_hardware_topology", return_value=hw_gb10),
            mock.patch.object(FA, "_load_recipe_env", return_value={}),
        ):
            plan_c64 = FA.build_launch_plan(d4s4_info, "auto", [])

        self.assertTrue(plan_c64["speculative_enabled"])
        self.assertEqual(plan_c64["env"]["FLUX_CONCURRENCY"], "64")
        self.assertEqual(plan_c64["env"]["FLUX_MAX_SEQ_LEN"], "32768")
        self.assertEqual(plan_c64["env"]["ATLAS_QWEN4_ADAPTIVE_MAX_ROWS"], "256")
        self.assertGreaterEqual(int(plan_c64["env"]["FLUX_KV_POOL_TOKENS"]), 1048576)

    def test_single_32gb_rtx_5090_reports_28_5_gib_resident_fit_for_d4s4(self):
        hw_5090 = {
            "gpu_count": 1,
            "gpu_detected": True,
            "gpu_names": ["NVIDIA GeForce RTX 5090"],
            "compute_capability": "12.0",
            "sm_family": "blackwell-sm120a",
            "arch_target": "sm_120a",
            "gpu_tier": "1x-sm120-32gb",
            "unified_memory_architecture": False,
            "single_host_multi_gpu": False,
            "vram_per_gpu_gib": [31.8],
            "per_gpu_vram_gib": 31.8,
            "total_vram_gib": 31.8,
            "effective_memory_gib": 31.8,
            "hardware_default_seq_len": 65536,
            "hardware_max_seq_len_fp8_kv": 262144,
            "recommended_tp_size": 1,
            "hardware_recipe": "nvidia-blackwell-sm120.env",
        }
        fp8_info = self._base_35b_info("/models/Qwen4-35B-A3B-NVFP4-Hybrid", ple_d4s4=False)
        d4s4_info = self._base_35b_info("/models/Qwen4-35B-A3B-NVFP4-D4S4", ple_d4s4=True)

        budget_fp8 = FA.calculate_discrete_vram_budget(fp8_info, hw_5090, kv_cache_dtype="nvfp4")
        self.assertFalse(budget_fp8["fits"])

        budget_d4s4 = FA.calculate_discrete_vram_budget(d4s4_info, hw_5090, kv_cache_dtype="nvfp4")
        self.assertTrue(budget_d4s4["fits"], budget_d4s4["fit_reason"])
        self.assertEqual(budget_d4s4["model_weights_per_gpu_gib"], 28.5)
        self.assertEqual(budget_d4s4["ple_resident_gib"], 5.1)
        self.assertEqual(budget_d4s4["min_gpus_recommended"], 1)
        self.assertIn("28.5 GiB weights/GPU", budget_d4s4["fit_reason"])

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(FA, "detect_hardware_topology", return_value=hw_5090),
            mock.patch.object(FA, "_load_recipe_env", return_value={}),
        ):
            plan_5090 = FA.build_launch_plan(d4s4_info, "auto", [])
        self.assertEqual(plan_5090["kv_cache_dtype"], "nvfp4")
        self.assertEqual(plan_5090["max_prefill_tokens"], 8192)


if __name__ == "__main__":
    unittest.main()
