# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for native TUI benchmark card rendering in repro-kit/flux-bench."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
REPO_ROOT = KIT.parent
FLUX_BENCH_PATH = KIT / "flux-bench"
CARD_CLI_PATH = REPO_ROOT / "scripts" / "flux_bench_card.py"


def _load_flux_bench():
    loader = importlib.machinery.SourceFileLoader("flux_bench_card_mod", str(FLUX_BENCH_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


FB = _load_flux_bench()


class FluxBenchCardTests(unittest.TestCase):
    def _sample_results(self):
        return {
            "status": "PASS",
            "engine": {"release_version": "1.3.3"},
            "model": {
                "model_id": "nvidia/Qwen3.8-27B-NVFP4",
                "quantization": "ModelOpt QAD FP8+NVFP4",
            },
            "hardware": {"gpu": "1x NVIDIA DGX Spark (GB10)", "nvcc_arch": "sm_121a"},
            "headline_summary": {
                "w16384_max_prefill": {
                    "8k_median_tps": 1999,
                    "32k_median_tps": 1787,
                    "64k_median_tps": 1551,
                    "128k_median_tps": 1220,
                },
                "k5_lossless_speculative_decode": {
                    "coding_peak_client_max_tps": 79.9,
                    "coding_peak_client_median_tps": 77.5,
                    "mean_acceptance_length": 4.2,
                    "lossless_greedy_gate": "PASS",
                },
                "estonia_136k_long_context_needle": {
                    "avg_client_decode_tps": 27.9,
                    "avg_ttft_seconds": 107.4,
                    "pass_rate": "23/24",
                },
            },
        }

    def test_ansi_card_renders_sections_and_bars(self):
        spec = FB.build_card_spec(self._sample_results())
        ansi = FB.render_card_ansi(spec, width=80, color=True)
        self.assertIn("\033[38;2;", ansi)
        self.assertIn("Decode · tok/s, one stream", ansi)
        self.assertIn("Prefill · tok/s, cold prompt", ansi)
        self.assertIn("1,999", ansi)
        self.assertIn("79.9", ansi)

        plain = FB.render_card_ansi(spec, width=80, color=False)
        self.assertNotIn("\033[", plain)
        for line in plain.splitlines():
            self.assertEqual(len(line), 80)

    def test_stdlib_png_fallback_writes_valid_png(self):
        spec = FB.build_card_spec(self._sample_results())
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "card_stdlib.png"
            FB._render_card_png_stdlib(spec, out, width=960)
            raw = out.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", raw[16:24])
            self.assertEqual(w, 960)
            self.assertGreater(h, 200)

    def test_render_card_png_and_cli_card_subcommand(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            res_json = td_path / "results.json"
            res_json.write_text(json.dumps(self._sample_results()), encoding="utf-8")
            png_out = td_path / "card.png"
            rc = FB.main(["card", str(res_json), "--png", str(png_out), "--no-color"])
            self.assertEqual(rc, 0)
            raw = png_out.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")

    def test_sparkmodelbench_run_dir_card_spec(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            (rd / "entry.json").write_text(
                json.dumps(
                    {
                        "model_display": "Qwen3.8-27B",
                        "engine_display": "Flux Engine v1.3.3",
                        "hardware_short": "1x DGX Spark (TP1)",
                        "precision_short": "NVFP4-QAD · BF16 KV",
                    }
                ),
                encoding="utf-8",
            )
            (rd / "result.json").write_text(
                json.dumps(
                    {
                        "generation": {
                            "code": {"median_tok_s": 77.53},
                            "prose": {"median_tok_s": 27.90},
                            "structured": {"median_tok_s": 134.97},
                        },
                        "prefill": [
                            {"prompt_tokens": 8192, "first_tok_s": 1998.94},
                            {"prompt_tokens": 32768, "first_tok_s": 1787.19},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (rd / "concurrency.json").write_text(
                json.dumps(
                    {
                        "levels": [
                            {"requests": 1, "aggregate_tok_s": 51.30},
                            {"requests": 8, "aggregate_tok_s": 144.82},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (rd / "fidelity.json").write_text(json.dumps({"overall_mean_nll": 0.95819}), encoding="utf-8")
            (rd / "needles.json").write_text(json.dumps({"passed": 23, "total": 24}), encoding="utf-8")

            spec = FB.build_card_spec({}, run_dir=rd)
            self.assertEqual(len(spec["sections"]), 3)
            plain = FB.render_card_ansi(spec, width=84, color=False)
            self.assertIn("QWEN3.8-27B", plain)
            self.assertIn("135.0", plain)
            self.assertIn("144.8", plain)
            self.assertIn("23/24 PASS", plain)

    def test_sparkmodelbench_v2_lanes_schema(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            (rd / "entry.json").write_text(
                json.dumps({"model_display": "Qwen3.8-27B", "hardware_short": "1x DGX Spark (TP1)"}),
                encoding="utf-8",
            )
            (rd / "result.json").write_text(
                json.dumps(
                    {
                        "lanes": {
                            "decode": {
                                "code": {"tokens_s": 77.53},
                                "prose": {"tokens_s": 27.90},
                                "structured": {"tokens_s": 134.97},
                            },
                            "prefill": {
                                "8192": {"cold": {"tokens_s": 1998.94}},
                                "131072": {"cold": {"tokens_s": 1219.88}},
                            },
                            "concurrency": {
                                "1": {"aggregate_tokens_s": 51.30},
                                "8": {"aggregate_tokens_s": 144.82},
                            },
                            "fidelity": {"overall": {"mean_nll": 0.95819}},
                            "needles": {"passed": 23, "total": 24},
                            "quality": {"task1": {"passed": True}, "task2": {"passed": False}},
                        }
                    }
                ),
                encoding="utf-8",
            )
            spec = FB.build_card_spec({}, run_dir=rd)
            self.assertEqual(len(spec["sections"]), 3)
            plain = FB.render_card_ansi(spec, width=84, color=False)
            self.assertIn("1,999", plain)
            self.assertIn("1,220", plain)
            self.assertIn("RigMark Quality: 1/2 PASS", plain)

    def _sample_high_density_tp4(self):
        return {
            "title_left": "GLM-5.3V · FLUX ENGINE",
            "engine": {
                "name": "flux-engine",
                "release_version": "1.4.0",
                "git_ref": "main",
                "git_rev": "9f3c2a1",
            },
            "model": {
                "checkpoint_id": "zai-org/GLM-5.3V-EXL3",
                "bpw": 3.22,
                "drafter": "DFlash2 + glm53v",
            },
            "hardware": {
                "gpu_count": 4,
                "gpu": "NVIDIA RTX PRO 6000 Blackwell",
                "vram_per_gpu_gib": 96,
                "interconnect": "PCIe Gen5 P2P",
                "tp": 4,
                "nodes": 1,
            },
            "runtime": {
                "wire": "FP8 P2P wire",
                "kv_cache": "FP8 KV",
                "host_tier": True,
                "context": "1M ctx",
            },
            "decode": {
                "code": 148.6,
                "prose": 112.4,
            },
            "prefill": {
                "240K": 7180,
                "8K": 14280,
                "128K": 9620,
                "32K": 12940,
            },
            "concurrency": {
                "1": 148.6,
                "2": 268.2,
                "4": 462.5,
                "8": 714.0,
            },
            "limits": {
                "max_context": "1M",
                "kv_pool": "512K",
                "max_concurrent": 16,
                "decode_at_depth": {
                    "240K": 68.5,
                    "8K": 144.2,
                    "128K": 91.4,
                    "32K": 126.8,
                },
                "vram": {
                    "per_gpu_gib": [84.2, 81.6, 81.6, 81.6],
                    "total_per_gpu_gib": 96,
                },
                "suspect_characters": {
                    "passed": True,
                    "affected_replies": 0,
                },
            },
        }

    def test_high_density_tp4_card_ansi_and_png(self):
        data = self._sample_high_density_tp4()
        spec = FB.build_card_spec(data)

        self.assertEqual(spec["title_left"], "GLM-5.3V · FLUX ENGINE")
        self.assertEqual(spec["title_right"], "main 9f3c2a1 TP=4 · 1 node")
        self.assertEqual(spec["model_line"], "zai-org/GLM-5.3V-EXL3 (3.22 bpw, DFlash2 + glm53v)")
        self.assertEqual(
            spec["hardware_line"],
            "4x NVIDIA RTX PRO 6000 Blackwell (96 GiB VRAM each, PCIe Gen5 P2P)",
        )
        self.assertEqual(
            spec["runtime_line"],
            "flux-engine 1.4.0 · FP8 P2P wire · FP8 KV + host tier · 1M ctx",
        )
        self.assertEqual([s["title"] for s in spec["sections"]], [
            "Decode · tok/s, one stream",
            "Prefill · tok/s, cold prompt",
            "Concurrency · total tok/s",
        ])
        # Prefill depths must be sorted ascending even when input keys are unordered
        self.assertEqual([r["label"] for r in spec["sections"][1]["rows"]], ["8K", "32K", "128K", "240K"])
        self.assertEqual(
            [r["label"] for r in spec["sections"][2]["rows"]],
            ["1 stream", "2 streams", "4 streams", "8 streams"],
        )
        self.assertEqual(spec["footer_title"], "Limits")

        # Plain (--no-color) ANSI rendering
        plain = FB.render_card_ansi(spec, width=80, color=False)
        self.assertNotIn("\033[", plain)
        for line in plain.splitlines():
            self.assertEqual(len(line), 80)
        self.assertIn("main 9f3c2a1 TP=4 · 1 node", plain)
        self.assertIn("3.22 bpw, DFlash2 + glm53v", plain)
        self.assertIn("4x NVIDIA RTX PRO 6000 Blackwell (96 GiB VRAM each, PCIe Gen5 P2P)", plain)
        self.assertIn("FP8 P2P wire · FP8 KV + host tier · 1M ctx", plain)
        self.assertIn("14,280", plain)
        self.assertIn("7,180", plain)
        self.assertIn("714.0", plain)
        self.assertIn("max context 1M · KV pool 512K · max concurrent 16", plain)
        self.assertIn("Decode @ 8K / 32K / 128K / 240K: 144.2 / 126.8 / 91.4 / 68.5 tok/s", plain)
        self.assertIn("VRAM (GPU 0 / 1-3): 84.2 / 81.6 GiB of 96 GiB", plain)
        self.assertIn("Suspect characters: PASS (0 replies)", plain)

        # Color ANSI rendering
        colored = FB.render_card_ansi(spec, width=80, color=True)
        self.assertIn("\033[38;2;", colored)
        self.assertIn("\033[38;2;255;107;26m", colored)  # orange/amber bar color
        self.assertIn("Suspect characters: PASS (0 replies)", colored)

        # PNG rendering (Pillow / TrueType path + stdlib fallback)
        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "tp4_card.png"
            FB.render_card_png(spec, png_path)
            raw = png_path.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", raw[16:24])
            self.assertGreater(w, 0)
            self.assertGreater(h, 400)

            stdlib_path = Path(td) / "tp4_stdlib.png"
            FB._render_card_png_stdlib(spec, stdlib_path, width=960)
            raw_s = stdlib_path.read_bytes()
            self.assertEqual(raw_s[:8], b"\x89PNG\r\n\x1a\n")
            ws, hs = struct.unpack(">II", raw_s[16:24])
            self.assertEqual(ws, 960)
            self.assertGreater(hs, 300)

    def test_single_gpu_vram_and_suspect_chars_fail(self):
        data = {
            "model": {"checkpoint_id": "org/Demo-27B", "bpw": 4.0},
            "hardware": {"gpu": "NVIDIA RTX PRO 6000 Blackwell", "vram_gib": 96, "tp": 1, "nodes": 1},
            "decode": [{"label": "code", "tok_s": 88.2}],
            "prefill": [{"prompt_tokens": 8192, "tok_s": 3100}],
            "limits": {
                "max_context": 262144,
                "kv_pool": 131072,
                "max_concurrent": 4,
                "vram": {"used_gib": 42.5, "total_gib": 96},
                "suspect_characters": {"passed": False, "affected_replies": 2, "total_replies": 32},
            },
        }
        spec = FB.build_card_spec(data)
        plain = FB.render_card_ansi(spec, width=80, color=False)
        self.assertIn("DEMO-27B · FLUX ENGINE", plain)
        self.assertIn("TP=1 · 1 node", plain)
        self.assertIn("max context 262,144 · KV pool 131,072 · max concurrent 4", plain)
        self.assertIn("VRAM: 42.5 GiB of 96 GiB", plain)
        self.assertIn("Suspect characters: FAIL (2/32 replies)", plain)
        # Verify FAIL uses the fail tone in footer_lines
        self.assertIn(("Suspect characters: FAIL (2/32 replies)", "fail"), spec["footer_lines"])

    def test_scripts_flux_bench_card_cli_smoke(self):
        self.assertTrue(CARD_CLI_PATH.is_file(), f"Missing CLI wrapper: {CARD_CLI_PATH}")
        self.assertTrue(os.access(CARD_CLI_PATH, os.X_OK), "scripts/flux_bench_card.py must be executable")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bench_json = td_path / "bench.json"
            png_out = td_path / "card.png"
            bench_json.write_text(json.dumps(self._sample_high_density_tp4()), encoding="utf-8")

            proc = subprocess.run(
                [sys.executable, str(CARD_CLI_PATH), str(bench_json), "--png", str(png_out), "--no-color"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("\033[", proc.stdout)
            self.assertIn("GLM-5.3V · FLUX ENGINE", proc.stdout)
            self.assertIn("main 9f3c2a1 TP=4 · 1 node", proc.stdout)
            self.assertIn("VRAM (GPU 0 / 1-3): 84.2 / 81.6 GiB of 96 GiB", proc.stdout)
            self.assertIn("Suspect characters: PASS (0 replies)", proc.stdout)
            self.assertTrue(png_out.is_file())
            raw = png_out.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", raw[16:24])
            # Pillow renders at requested png_width (2280); stdlib 5x7 fallback renders at 1080.
            self.assertGreaterEqual(w, 800)
            self.assertGreater(h, 400)

            # Color output check
            proc_color = subprocess.run(
                [sys.executable, str(CARD_CLI_PATH), str(bench_json)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_color.returncode, 0, msg=proc_color.stderr)
            self.assertIn("\033[38;2;", proc_color.stdout)


if __name__ == "__main__":
    unittest.main()
