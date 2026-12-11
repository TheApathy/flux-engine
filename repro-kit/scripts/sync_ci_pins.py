#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Verify or synchronize chained SHA-256 contract pins across spark-server and repro-kit.

Usage:
    python3 repro-kit/scripts/sync_ci_pins.py --check
    python3 repro-kit/scripts/sync_ci_pins.py --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_regex_pin(path: Path, pattern: str, replacement_fmt: str, actual: str, write: bool) -> Tuple[bool, str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(pattern, text, flags=re.MULTILINE)
    if not m:
        raise RuntimeError(f"Pin pattern not found in {path}: {pattern}")
    current = m.group(1)
    if current == actual:
        return False, f"OK   {path.relative_to(REPO_ROOT)} ({actual[:12]})"
    if write:
        updated = re.sub(pattern, replacement_fmt.format(sha=actual), text, count=1, flags=re.MULTILINE)
        path.write_text(updated, encoding="utf-8")
        return True, f"SYNC {path.relative_to(REPO_ROOT)}: {current[:12]} -> {actual[:12]}"
    return True, f"DRIFT {path.relative_to(REPO_ROOT)}: pinned={current[:12]} actual={actual[:12]}"


def sync_all_pins(repo_root: Path = REPO_ROOT, write: bool = False) -> Tuple[int, List[str]]:
    """Verify or sync the full chained SHA-256 contract pin graph.

    Returns (drift_count, log_lines).
    """
    logs: List[str] = []
    drifts = 0

    def record(res: Tuple[bool, str]) -> None:
        nonlocal drifts
        changed, msg = res
        if changed:
            drifts += 1
        logs.append(msg)

    # 1. Context-extension source authority pins (spark-server/src/main_modules/)
    ctx_test = repo_root / "crates/spark-server/src/main_modules/context_extension_source_authority_tests.rs"
    ctx_sources = [
        ("CONTEXT_SHA256", repo_root / "crates/spark-server/src/main_modules/context_extension.rs"),
        ("RUNTIME_SHA256", repo_root / "crates/spark-server/src/main_modules/context_extension_runtime.rs"),
        ("ADMISSION_SHA256", repo_root / "crates/spark-server/src/main_modules/context_extension_admission.rs"),
        ("SERVE_LOAD_SHA256", repo_root / "crates/spark-server/src/main_modules/serve_load.rs"),
        ("SERVE_PHASES_SHA256", repo_root / "crates/spark-server/src/main_modules/serve_phases/mod.rs"),
        ("BUILD_SHA256", repo_root / "crates/spark-server/src/main_modules/serve_phases/build.rs"),
    ]
    for const_name, src_path in ctx_sources:
        if src_path.is_file() and ctx_test.is_file():
            actual = sha256_file(src_path)
            pat = rf'(const {const_name}: &str =\s*")([0-9a-f]{{64}})(";)'
            text = ctx_test.read_text(encoding="utf-8")
            m = re.search(pat, text, flags=re.MULTILINE)
            if not m:
                raise RuntimeError(f"Constant {const_name} not found in {ctx_test}")
            if m.group(2) != actual:
                drifts += 1
                if write:
                    ctx_test.write_text(
                        re.sub(pat, rf"\g<1>{actual}\g<3>", text, count=1, flags=re.MULTILINE),
                        encoding="utf-8",
                    )
                    logs.append(f"SYNC {ctx_test.relative_to(repo_root)}::{const_name}: {m.group(2)[:12]} -> {actual[:12]}")
                else:
                    logs.append(f"DRIFT {ctx_test.relative_to(repo_root)}::{const_name}: pinned={m.group(2)[:12]} actual={actual[:12]}")
            else:
                logs.append(f"OK   {ctx_test.relative_to(repo_root)}::{const_name} ({actual[:12]})")

    # 2. Tier-1: cli.rs and completions.rs -> repro-kit contract files
    cli_sha = sha256_file(repo_root / "crates/spark-server/src/cli.rs")
    comp_sha = sha256_file(repo_root / "crates/spark-server/src/api/completions.rs")

    tier1_targets = [
        (
            repo_root / "repro-kit/examples/prefill-decode-host-reference.example.json",
            r'"cli_source_sha256":\s*"([0-9a-f]{64})"',
            '"cli_source_sha256": "{sha}"',
            cli_sha,
        ),
        (
            repo_root / "repro-kit/examples/prefill-decode-host-reference.example.json",
            r'"completions_source_sha256":\s*"([0-9a-f]{64})"',
            '"completions_source_sha256": "{sha}"',
            comp_sha,
        ),
        (
            repo_root / "repro-kit/r15-gates/prefill-decode-profiles",
            r'"cli_source_sha256":\s*"([0-9a-f]{64})"',
            '"cli_source_sha256": "{sha}"',
            cli_sha,
        ),
        (
            repo_root / "repro-kit/r15-gates/prefill-decode-profiles",
            r'"completions_source_sha256":\s*"([0-9a-f]{64})"',
            '"completions_source_sha256": "{sha}"',
            comp_sha,
        ),
        (
            repo_root / "repro-kit/r15_exact_image_release.py",
            r'"cli_source_sha256":\s*"([0-9a-f]{64})"',
            '"cli_source_sha256": "{sha}"',
            cli_sha,
        ),
        (
            repo_root / "repro-kit/r15_exact_image_release.py",
            r'"completions_source_sha256":\s*"([0-9a-f]{64})"',
            '"completions_source_sha256": "{sha}"',
            comp_sha,
        ),
    ]
    for path, pat, repl, actual in tier1_targets:
        record(_replace_regex_pin(path, pat, repl, actual, write))

    # test_r16_omitted_thinking_budget_source.py pins cli.rs and completions.rs in tuple literals
    omit_test = repo_root / "repro-kit/tests/test_r16_omitted_thinking_budget_source.py"
    for rel_src, actual in (
        ("crates/spark-server/src/cli.rs", cli_sha),
        ("crates/spark-server/src/api/completions.rs", comp_sha),
    ):
        text = omit_test.read_text(encoding="utf-8")
        pat = rf'("{re.escape(rel_src)}",(?:\s*#[^\n]*\n)+\s*")([0-9a-f]{{64}})(")'
        m = re.search(pat, text, flags=re.MULTILINE)
        if not m:
            raise RuntimeError(f"Tuple pin for {rel_src} not found in {omit_test}")
        if m.group(2) != actual:
            drifts += 1
            if write:
                omit_test.write_text(
                    re.sub(pat, rf"\g<1>{actual}\g<3>", text, count=1, flags=re.MULTILINE),
                    encoding="utf-8",
                )
                logs.append(f"SYNC {omit_test.relative_to(repo_root)} ({rel_src}): {m.group(2)[:12]} -> {actual[:12]}")
            else:
                logs.append(f"DRIFT {omit_test.relative_to(repo_root)} ({rel_src}): pinned={m.group(2)[:12]} actual={actual[:12]}")
        else:
            logs.append(f"OK   {omit_test.relative_to(repo_root)} ({rel_src}: {actual[:12]})")

    # 3. Tier-2: prefill-decode-profiles -> r15-container-suite-plan.example.json
    pdp_sha = sha256_file(repo_root / "repro-kit/r15-gates/prefill-decode-profiles")
    plan_path = repo_root / "repro-kit/examples/r15-container-suite-plan.example.json"
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    cur_pdp = plan_data["gate_jobs"]["prefill-decode-profiles"]["program_sha256"]
    if cur_pdp != pdp_sha:
        drifts += 1
        if write:
            plan_text = plan_path.read_text(encoding="utf-8")
            plan_path.write_text(plan_text.replace(cur_pdp, pdp_sha, 1), encoding="utf-8")
            logs.append(f"SYNC {plan_path.relative_to(repo_root)} (prefill-decode-profiles): {cur_pdp[:12]} -> {pdp_sha[:12]}")
        else:
            logs.append(f"DRIFT {plan_path.relative_to(repo_root)} (prefill-decode-profiles): pinned={cur_pdp[:12]} actual={pdp_sha[:12]}")
    else:
        logs.append(f"OK   {plan_path.relative_to(repo_root)} (prefill-decode-profiles: {pdp_sha[:12]})")

    # 4. Tier-3: r15-container-suite-plan.example.json -> r15-exact-image-launch.example.json
    plan_sha = sha256_file(plan_path)
    launch_path = repo_root / "repro-kit/examples/r15-exact-image-launch.example.json"
    record(
        _replace_regex_pin(
            launch_path,
            r'"plan_sha256":\s*"([0-9a-f]{64})"',
            '"plan_sha256": "{sha}"',
            plan_sha,
            write,
        )
    )

    return drifts, logs


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or sync chained SHA-256 contract pins.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Exit non-zero if any contract pin is out of date")
    group.add_argument("--write", action="store_true", help="Cascade and rewrite all drifted contract pins")
    args = parser.parse_args(argv)

    drifts, logs = sync_all_pins(REPO_ROOT, write=args.write)
    for line in logs:
        print(line)
    if args.check and drifts > 0:
        print(f"\nFound {drifts} drifted pin(s). Re-run with --write to synchronize.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
