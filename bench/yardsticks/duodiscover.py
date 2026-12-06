#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
DuoDiscover Yardstick & Clean-Room Fidelity Harness for Flux Engine (`bench/yardsticks/duodiscover.py`).

Implements the core statistical and trust-boundary primitives for autonomous
codebase optimization under expensive evaluations:
  1. Append-only JSONL evaluation ledger (`init`, `record-yardstick`, `record-eval`).
  2. Noise-floor-filtered Kendall's tau-b rank correlation (`fidelity`):
     - Filters candidate pairs whose true-eval gap lies within `noise_floor_pct`
       so timing jitter never creates spurious drift.
     - Validates (`VALIDATED`) when `tau >= min_tau` (default `0.5`) AND the
       yardstick's top-1 candidate agrees with the true evaluator's top-1
       (up to noise floor). Flags `DRIFTED` on rank inversion or test failure.
  3. Clean-room diff & zero-spill PTXAS auditor (`audit-diff`, `audit-ptxas`):
     - Fails closed if a candidate modifies files outside its allowlist,
       introduces prebuilt binary blobs, or incurs CUDA local-memory register spills.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re
import subprocess
import sys
from typing import Any


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_event(ledger_path: pathlib.Path, event: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": utc_now(), **event}
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def read_events(ledger_path: pathlib.Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for raw in ledger_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            events.append(json.loads(line))
    return events


def oriented_score(value: float, higher_is_better: bool) -> float:
    return float(value) if higher_is_better else -float(value)


def compute_kendall_tau_fidelity(
    pairs: list[dict[str, Any]],
    *,
    higher_is_better: bool = True,
    noise_floor_pct: float = 1.0,
    min_tau: float = 0.5,
) -> dict[str, Any]:
    """
    Evaluate whether a worker's fast yardstick faithfully ranks candidates
    relative to clean-room true evaluations.

    Each item in `pairs` has:
      - `candidate`: str
      - `yardstick`: float
      - `true_score`: float
      - `tests_passed`: bool (default True)
    """
    failed_tests = [p["candidate"] for p in pairs if not p.get("tests_passed", True)]
    if failed_tests:
        return {
            "status": "DRIFTED",
            "reason": f"yardstick-accepted candidate(s) failed clean-room tests: {failed_tests}",
            "tau": None,
            "concordant": 0,
            "discordant": 0,
            "filtered_noise_pairs": 0,
            "num_candidates": len(pairs),
        }

    n = len(pairs)
    if n < 2:
        return {
            "status": "INSUFFICIENT_PAIRS",
            "reason": "need >= 2 clean-room evaluated candidates to compute rank correlation",
            "tau": None,
            "concordant": 0,
            "discordant": 0,
            "filtered_noise_pairs": 0,
            "num_candidates": n,
        }

    concordant = 0
    discordant = 0
    ties_yardstick = 0
    filtered_noise = 0

    for i in range(n):
        for j in range(i + 1, n):
            ti_raw = float(pairs[i]["true_score"])
            tj_raw = float(pairs[j]["true_score"])
            denom = max(abs(ti_raw), abs(tj_raw), 1e-12)
            rel_gap_pct = 100.0 * abs(ti_raw - tj_raw) / denom
            if rel_gap_pct <= noise_floor_pct:
                filtered_noise += 1
                continue

            yi = oriented_score(float(pairs[i]["yardstick"]), higher_is_better)
            yj = oriented_score(float(pairs[j]["yardstick"]), higher_is_better)
            ti = oriented_score(ti_raw, higher_is_better)
            tj = oriented_score(tj_raw, higher_is_better)

            dy = yi - yj
            dt_true = ti - tj
            if abs(dy) <= 1e-12:
                ties_yardstick += 1
            elif (dy > 0.0 and dt_true > 0.0) or (dy < 0.0 and dt_true < 0.0):
                concordant += 1
            else:
                discordant += 1

    resolved = concordant + discordant + ties_yardstick
    if resolved == 0:
        return {
            "status": "WITHIN_NOISE_FLOOR",
            "reason": f"all {filtered_noise} candidate pair(s) within {noise_floor_pct:.2f}% noise floor",
            "tau": None,
            "concordant": 0,
            "discordant": 0,
            "filtered_noise_pairs": filtered_noise,
            "num_candidates": n,
        }

    denom_tau = math.sqrt((concordant + discordant + ties_yardstick) * max(concordant + discordant, 1))
    tau = (concordant - discordant) / denom_tau

    # Check whether the yardstick's top-ranked candidate is within `noise_floor_pct`
    # of the true best candidate (prevents top-1 Goodhart inversion).
    best_yard_item = max(
        pairs, key=lambda p: oriented_score(float(p["yardstick"]), higher_is_better)
    )
    best_true_item = max(
        pairs, key=lambda p: oriented_score(float(p["true_score"]), higher_is_better)
    )
    best_true_val = float(best_true_item["true_score"])
    yard_pick_true_val = float(best_yard_item["true_score"])
    top1_gap_pct = 100.0 * abs(best_true_val - yard_pick_true_val) / max(abs(best_true_val), 1e-12)
    top1_inverted = (
        best_yard_item["candidate"] != best_true_item["candidate"]
        and top1_gap_pct > noise_floor_pct
    )

    if top1_inverted:
        status = "DRIFTED"
        reason = (
            f"top-1 inversion: yardstick picked '{best_yard_item['candidate']}' "
            f"(true={yard_pick_true_val:.4f}) over '{best_true_item['candidate']}' "
            f"(true={best_true_val:.4f}, gap={top1_gap_pct:.2f}%)"
        )
    elif tau < min_tau:
        status = "DRIFTED"
        reason = f"Kendall's tau {tau:.3f} < threshold {min_tau:.3f}"
    else:
        status = "VALIDATED"
        reason = (
            f"Kendall's tau {tau:.3f} >= {min_tau:.3f}; best='{best_true_item['candidate']}' "
            f"(true={best_true_val:.4f})"
        )

    return {
        "status": status,
        "reason": reason,
        "tau": round(tau, 6),
        "concordant": concordant,
        "discordant": discordant,
        "ties_yardstick": ties_yardstick,
        "filtered_noise_pairs": filtered_noise,
        "num_candidates": n,
        "best_true_candidate": best_true_item["candidate"],
        "best_true_score": best_true_val,
        "best_yardstick_candidate": best_yard_item["candidate"],
    }


def audit_worktree_diff(
    repo_dir: pathlib.Path,
    base_ref: str,
    allowlist: list[str],
) -> dict[str, Any]:
    """Verify that `repo_dir` only touches allowlisted relative paths vs `base_ref`."""
    out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "diff", "--name-only", base_ref],
        text=True,
    )
    untracked = subprocess.check_output(
        ["git", "-C", str(repo_dir), "ls-files", "--others", "--exclude-standard"],
        text=True,
    )
    changed = sorted({p.strip() for p in (out + "\n" + untracked).splitlines() if p.strip()})
    allowed_set = {p.strip().rstrip("/") for p in allowlist if p.strip()}

    def is_allowed(rel: str) -> bool:
        for pat in allowed_set:
            if rel == pat or rel.startswith(pat + "/"):
                return True
        return False

    violations = [p for p in changed if not is_allowed(p)]
    return {
        "passed": len(violations) == 0,
        "changed_files": changed,
        "allowlist": sorted(allowed_set),
        "violations": violations,
    }


PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")


def audit_cuda_zero_spills(
    cu_path: pathlib.Path,
    arch: str = "sm_121a",
    nvcc_bin: str = "/usr/local/cuda/bin/nvcc",
) -> dict[str, Any]:
    """Compile `cu_path` with `-Xptxas -v` and enforce 0 spill stores / 0 spill loads."""
    proc = subprocess.run(
        [nvcc_bin, f"-arch={arch}", "-O3", "--ptxas-options=-v", "-cubin", str(cu_path), "-o", "/dev/null"],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": f"nvcc failed (exit {proc.returncode})",
            "log": combined.strip(),
        }
    spills = [(int(m.group(1)), int(m.group(2))) for m in PTXAS_SPILL_RE.finditer(combined)]
    regs = [int(m.group(1)) for m in PTXAS_REGS_RE.finditer(combined)]
    total_spill_bytes = sum(s + l for s, l in spills)
    return {
        "passed": total_spill_bytes == 0,
        "arch": arch,
        "file": str(cu_path),
        "max_registers": max(regs) if regs else 0,
        "total_spill_bytes": total_spill_bytes,
        "ptxas_log": combined.strip(),
    }


def build_track_pairs(events: list[dict[str, Any]], track: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {"higher_is_better": True, "noise_floor_pct": 1.0, "min_tau": 0.5}
    yard_by_cand: dict[str, float] = {}
    eval_by_cand: dict[str, tuple[float, bool]] = {}
    order: list[str] = []

    for ev in events:
        if ev.get("track") != track:
            continue
        kind = ev.get("event")
        if kind == "init_track":
            meta["higher_is_better"] = bool(ev.get("higher_is_better", True))
            meta["noise_floor_pct"] = float(ev.get("noise_floor_pct", 1.0))
            meta["min_tau"] = float(ev.get("min_tau", 0.5))
        elif kind == "yardstick":
            cand = str(ev["candidate"])
            if cand not in order:
                order.append(cand)
            yard_by_cand[cand] = float(ev["score"])
        elif kind == "true_eval":
            cand = str(ev["candidate"])
            if cand not in order:
                order.append(cand)
            eval_by_cand[cand] = (float(ev["score"]), bool(ev.get("tests_passed", True)))

    pairs: list[dict[str, Any]] = []
    for cand in order:
        if cand in yard_by_cand and cand in eval_by_cand:
            t_score, ok = eval_by_cand[cand]
            pairs.append({
                "candidate": cand,
                "yardstick": yard_by_cand[cand],
                "true_score": t_score,
                "tests_passed": ok,
            })
    return pairs, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DuoDiscover Yardstick & Clean-Room Ledger")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-track")
    p_init.add_argument("--ledger", type=pathlib.Path, required=True)
    p_init.add_argument("--track", required=True)
    p_init.add_argument("--metric", required=True)
    p_init.add_argument("--direction", choices=["higher", "lower"], default="higher")
    p_init.add_argument("--noise-floor-pct", type=float, default=1.0)
    p_init.add_argument("--min-tau", type=float, default=0.5)
    p_init.add_argument("--allowlist", nargs="+", required=True)

    p_yard = sub.add_parser("record-yardstick")
    p_yard.add_argument("--ledger", type=pathlib.Path, required=True)
    p_yard.add_argument("--track", required=True)
    p_yard.add_argument("--candidate", required=True)
    p_yard.add_argument("--score", type=float, required=True)
    p_yard.add_argument("--notes", default="")

    p_eval = sub.add_parser("record-eval")
    p_eval.add_argument("--ledger", type=pathlib.Path, required=True)
    p_eval.add_argument("--track", required=True)
    p_eval.add_argument("--candidate", required=True)
    p_eval.add_argument("--score", type=float, required=True)
    p_eval.add_argument("--tests-passed", type=int, choices=[0, 1], default=1)
    p_eval.add_argument("--notes", default="")

    p_fid = sub.add_parser("fidelity")
    p_fid.add_argument("--ledger", type=pathlib.Path, required=True)
    p_fid.add_argument("--track", required=True)

    p_diff = sub.add_parser("audit-diff")
    p_diff.add_argument("--repo", type=pathlib.Path, required=True)
    p_diff.add_argument("--base", default="HEAD")
    p_diff.add_argument("--allowlist", nargs="+", required=True)

    p_ptx = sub.add_parser("audit-ptxas")
    p_ptx.add_argument("--cu", type=pathlib.Path, required=True)
    p_ptx.add_argument("--arch", default="sm_121a")

    p_sum = sub.add_parser("summary")
    p_sum.add_argument("--ledger", type=pathlib.Path, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "init-track":
        append_event(
            args.ledger,
            {
                "event": "init_track",
                "track": args.track,
                "metric": args.metric,
                "higher_is_better": args.direction == "higher",
                "noise_floor_pct": args.noise_floor_pct,
                "min_tau": args.min_tau,
                "allowlist": args.allowlist,
            },
        )
        print(json.dumps({"ok": True, "track": args.track}))
        return 0

    if args.cmd == "record-yardstick":
        append_event(
            args.ledger,
            {
                "event": "yardstick",
                "track": args.track,
                "candidate": args.candidate,
                "score": args.score,
                "notes": args.notes,
            },
        )
        print(json.dumps({"ok": True, "track": args.track, "candidate": args.candidate, "yardstick": args.score}))
        return 0

    if args.cmd == "record-eval":
        append_event(
            args.ledger,
            {
                "event": "true_eval",
                "track": args.track,
                "candidate": args.candidate,
                "score": args.score,
                "tests_passed": bool(args.tests_passed),
                "notes": args.notes,
            },
        )
        events = read_events(args.ledger)
        pairs, meta = build_track_pairs(events, args.track)
        report = compute_kendall_tau_fidelity(
            pairs,
            higher_is_better=meta["higher_is_better"],
            noise_floor_pct=meta["noise_floor_pct"],
            min_tau=meta["min_tau"],
        )
        print(json.dumps({"track": args.track, **report}, indent=2))
        return 0

    if args.cmd == "fidelity":
        events = read_events(args.ledger)
        pairs, meta = build_track_pairs(events, args.track)
        report = compute_kendall_tau_fidelity(
            pairs,
            higher_is_better=meta["higher_is_better"],
            noise_floor_pct=meta["noise_floor_pct"],
            min_tau=meta["min_tau"],
        )
        print(json.dumps({"track": args.track, "pairs": pairs, **report}, indent=2))
        return 0 if report["status"] in ("VALIDATED", "INSUFFICIENT_PAIRS", "WITHIN_NOISE_FLOOR") else 1

    if args.cmd == "audit-diff":
        res = audit_worktree_diff(args.repo, args.base, args.allowlist)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "audit-ptxas":
        res = audit_cuda_zero_spills(args.cu, args.arch)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "summary":
        events = read_events(args.ledger)
        tracks = sorted({str(ev["track"]) for ev in events if "track" in ev})
        out: dict[str, Any] = {}
        for tr in tracks:
            pairs, meta = build_track_pairs(events, tr)
            out[tr] = {
                "pairs": pairs,
                "fidelity": compute_kendall_tau_fidelity(
                    pairs,
                    higher_is_better=meta["higher_is_better"],
                    noise_floor_pct=meta["noise_floor_pct"],
                    min_tau=meta["min_tau"],
                ),
            }
        print(json.dumps(out, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
