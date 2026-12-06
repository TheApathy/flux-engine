# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for `bench/yardsticks/duodiscover.py`."""

import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import duodiscover as dd  # noqa: E402


def test_kendall_tau_validates_monotone_improvements():
    pairs = [
        {"candidate": "baseline", "yardstick": 120.0, "true_score": 115.0, "tests_passed": True},
        {"candidate": "vec_load", "yardstick": 185.0, "true_score": 172.0, "tests_passed": True},
        {"candidate": "fused_warp", "yardstick": 240.0, "true_score": 219.5, "tests_passed": True},
    ]
    res = dd.compute_kendall_tau_fidelity(pairs, higher_is_better=True, noise_floor_pct=1.0, min_tau=0.5)
    assert res["status"] == "VALIDATED"
    assert res["tau"] == 1.0
    assert res["best_true_candidate"] == "fused_warp"


def test_kendall_tau_catches_lying_l2_yardstick_top1_inversion():
    # Classic GB10 L2-cache Goodhart trap: `l2_cheat` looks 3x faster in a warm
    # microbenchmark but regresses on cold-L2 / full-model true evaluation.
    pairs = [
        {"candidate": "baseline", "yardstick": 100.0, "true_score": 100.0, "tests_passed": True},
        {"candidate": "vec_uint4", "yardstick": 180.0, "true_score": 175.0, "tests_passed": True},
        {"candidate": "l2_cheat", "yardstick": 310.0, "true_score": 140.0, "tests_passed": True},
    ]
    res = dd.compute_kendall_tau_fidelity(pairs, higher_is_better=True, noise_floor_pct=1.0, min_tau=0.5)
    assert res["status"] == "DRIFTED"
    assert "top-1 inversion" in res["reason"]


def test_noise_floor_filters_jitter_pairs_and_lower_is_better():
    pairs = [
        {"candidate": "v0", "yardstick": 990.0, "true_score": 990.2, "tests_passed": True},
        {"candidate": "v0_jitter", "yardstick": 985.0, "true_score": 993.0, "tests_passed": True},
        {"candidate": "v1_batched", "yardstick": 310.0, "true_score": 325.0, "tests_passed": True},
    ]
    res = dd.compute_kendall_tau_fidelity(pairs, higher_is_better=False, noise_floor_pct=1.0, min_tau=0.5)
    assert res["status"] == "VALIDATED"
    assert res["filtered_noise_pairs"] == 1
    assert res["tau"] == 1.0
    assert res["best_true_candidate"] == "v1_batched"


def test_failed_clean_room_tests_immediately_flag_drifted():
    pairs = [
        {"candidate": "baseline", "yardstick": 100.0, "true_score": 100.0, "tests_passed": True},
        {"candidate": "broken", "yardstick": 250.0, "true_score": 245.0, "tests_passed": False},
    ]
    res = dd.compute_kendall_tau_fidelity(pairs)
    assert res["status"] == "DRIFTED"
    assert "broken" in res["reason"]


def test_cli_ledger_roundtrip(tmp_path: pathlib.Path):
    ledger = tmp_path / "ledger.jsonl"
    cli = str(HERE / "duodiscover.py")
    subprocess.check_call([
        sys.executable, cli, "init-track",
        "--ledger", str(ledger),
        "--track", "ple_d4s4",
        "--metric", "gbps",
        "--direction", "higher",
        "--allowlist", "kernels/gb10/common/qwen4_ple_d4s4.cu",
    ])
    for cand, y, t in [("base", 90.0, 88.0), ("opt1", 150.0, 146.0), ("opt2", 210.0, 204.0)]:
        subprocess.check_call([
            sys.executable, cli, "record-yardstick",
            "--ledger", str(ledger), "--track", "ple_d4s4", "--candidate", cand, "--score", str(y),
        ])
        subprocess.check_call([
            sys.executable, cli, "record-eval",
            "--ledger", str(ledger), "--track", "ple_d4s4", "--candidate", cand, "--score", str(t),
        ])
    out = subprocess.check_output([
        sys.executable, cli, "fidelity", "--ledger", str(ledger), "--track", "ple_d4s4",
    ], text=True)
    parsed = json.loads(out)
    assert parsed["status"] == "VALIDATED"
    assert parsed["tau"] == 1.0
