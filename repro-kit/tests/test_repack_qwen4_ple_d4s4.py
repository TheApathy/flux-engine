# SPDX-License-Identifier: AGPL-3.0-only

import hashlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "repro-kit" / "scripts" / "repack_qwen4_ple_d4s4.py"
SPEC = importlib.util.spec_from_file_location("repack_qwen4_ple_d4s4", MODULE_PATH)
assert SPEC and SPEC.loader
R = importlib.util.module_from_spec(SPEC)
# dataclasses resolve string annotations through sys.modules.
sys.modules[SPEC.name] = R
SPEC.loader.exec_module(R)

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
        self.assertIn("extern \"C\" __global__ void qwen4_ple_d4s4_gather_bf16(", text)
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

    def repack(self, mode, hadamard):
        out = self.root / f"out-{mode}-{hadamard}"
        manifest = R.repack(self.src, out, mode=mode, hadamard=hadamard, chunk_rows=500, verbose=False)
        return manifest, out / R.MANIFEST_DIR

    def restored(self, mdir, manifest):
        for entry in manifest["tensors"]:
            codes, scales, g = R.load_packed(mdir, entry)
            yield entry, R.dequantize(manifest["mode"], codes, scales, g, entry["width"], manifest["hadamard"])

    def test_d4s4_hadamard_quality_and_compression(self):
        manifest, mdir = self.repack("d4s4", 64)
        self.assertEqual(manifest["format"], "qwen4-ple-d4s4-v1")
        self.assertEqual(manifest["codebook"]["sha256"], CODEBOOK_SHA256)
        for entry, restored in self.restored(mdir, manifest):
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
            manifest, mdir = self.repack("d4s4", hadamard)
            return np.mean([R.cosine_rows(self.refs[e["source_name"]], r).mean() for e, r in self.restored(mdir, manifest)])

        self.assertGreater(mean_cos(64), mean_cos(0) + 0.01)

    def test_nvfp4_mode(self):
        for hadamard in (0, 64):
            manifest, mdir = self.repack("nvfp4", hadamard)
            self.assertEqual(manifest["format"], "qwen4-ple-nvfp4-v1")
            self.assertIsNone(manifest["codebook"])
            for entry, restored in self.restored(mdir, manifest):
                self.assertGreater(float(R.cosine_rows(self.refs[entry["source_name"]], restored).mean()), 0.98)
            self.assertAlmostEqual(manifest["stats"]["bits_per_weight"], 4.5, places=2)

    def test_manifest_layout_and_checksums(self):
        manifest, mdir = self.repack("d4s4", 64)
        on_disk = json.loads((mdir / "manifest.json").read_text())
        self.assertEqual(on_disk, json.loads(json.dumps(manifest)))
        self.assertEqual([t["shard"] for t in manifest["tensors"]], [0, 1])
        self.assertEqual([t["source_dtype"] for t in manifest["tensors"]], ["F8_E4M3", "BF16"])
        for entry in manifest["tensors"]:
            path = mdir / entry["file"]
            self.assertEqual(path.stat().st_size, entry["bytes"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
            header, _ = R.read_safetensors_header(path)
            self.assertEqual(header["codes"]["dtype"], "U8")
            self.assertEqual(header["codes"]["shape"], [entry["rows"], entry["padded_width"] // 4])
            self.assertEqual(header["scales"]["dtype"], "F8_E4M3")
            self.assertEqual(header["scales"]["shape"], [entry["rows"], entry["padded_width"] // 64])
            self.assertEqual(header["global_scale"]["shape"], [1])
            _, _, g = R.load_packed(mdir, entry)
            self.assertEqual(np.float32(g), np.float32(entry["global_scale"]))
        self.assertFalse(list(mdir.glob("*.partial")))

    def test_corrupted_shard_is_rejected(self):
        manifest, mdir = self.repack("d4s4", 0)
        entry = manifest["tensors"][0]
        path = mdir / entry["file"]
        data = bytearray(path.read_bytes())
        data[-5] ^= 0xFF
        path.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            R.load_packed(mdir, entry)

    def test_padded_width_rows_decode_to_logical_width(self):
        x = R.heavy_tailed_table(40, 160, 9)
        g = R.d4s4_global_scale(float(R.d4s4_group_guess(x, 64).max()))
        codes, scales = R.quantize_d4s4(x, g, 64)
        self.assertEqual(codes.shape, (40, 48))
        self.assertEqual(scales.shape, (40, 3))
        restored = R.dequantize_d4s4(codes, scales, g, 160, 64)
        self.assertEqual(restored.shape, (40, 160))
        self.assertGreater(float(R.cosine_rows(x, restored).mean()), 0.93)

    def test_cli_requires_source_and_rejects_bad_hadamard(self):
        with self.assertRaises(SystemExit):
            R.main([])
        with self.assertRaises(SystemExit):
            R.main(["--source", str(self.src), "--output", str(self.root / "x"), "--hadamard", "32"])

    def test_cli_repack_writes_manifest(self):
        out = self.root / "cli"
        self.assertEqual(R.main(["--source", str(self.src), "--output", str(out), "--mode", "d4s4", "--hadamard", "64"]), 0)
        self.assertTrue((out / "ple-d4s4" / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
