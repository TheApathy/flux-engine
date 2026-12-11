# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for native TUI benchmark card rendering in repro-kit/flux-bench."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
FLUX_BENCH_PATH = KIT / "flux-bench"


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


if __name__ == "__main__":
    unittest.main()
