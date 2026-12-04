#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Automated Supply-Chain, Backdoor, Malware & Trojan-Source Auditor for Flux Engine.

Scans all Git-tracked files (or a directory tree) with zero external dependencies for:
  1. Trojan Source (CVE-2021-42574) bidirectional Unicode overrides/isolates.
  2. Reverse shells, cryptominers, obfuscated eval/exec payloads, and pre-main
     constructor hooks (`.init_array`, `#[ctor]`) across Rust, CUDA, Python,
     Shell, Dockerfiles, and GitHub Actions workflows.
  3. `Cargo.lock` supply-chain provenance: every external crate must originate
     from `crates.io-index` with a 64-char SHA-256 checksum (zero `git+` sources).
  4. `Dockerfile` digest pinning (`@sha256:...`) and zero `curl|sh` / `wget|bash`
     remote code execution patterns.
  5. `build.rs` compile-time safety (no outbound sockets, `curl`, `wget`, or `git clone`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

TROJAN_SOURCE_CODEPOINTS = frozenset(
    {
        "\u061c",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
    }
)
# CVE-2021-42574 directional overrides/isolates (excluding benign U+200E/U+200F marks in Unicode tables).
TROJAN_BIDI_OVERRIDES = TROJAN_SOURCE_CODEPOINTS - {"\u200e", "\u200f"}
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

TEXT_SCAN_SUFFIXES = frozenset(
    {
        ".rs",
        ".cu",
        ".cuh",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".py",
        ".sh",
        ".bash",
        ".toml",
        ".yml",
        ".yaml",
        ".js",
        ".ts",
    }
)

MALWARE_SIGNATURES: List[Tuple[str, re.Pattern[str]]] = [
    ("reverse_shell_dev_tcp", re.compile(r"/dev/tcp/[0-9A-Za-z._-]+/\d+")),
    ("netcat_exec_shell", re.compile(r"\bnc(?:at)?\b[^\n]*\s-[ec]\s+(?:/bin/)?(?:ba)?sh\b")),
    ("cryptominer_stratum", re.compile(r"stratum\+(?:tcp|ssl)://", re.IGNORECASE)),
    ("cryptominer_xmrig", re.compile(r"\bxmrig\b", re.IGNORECASE)),
    (
        "pipe_download_to_shell",
        re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:/usr/bin/env\s+)?(?:ba|z|da|k)?sh\b"),
    ),
    (
        "base64_pipe_to_shell",
        re.compile(r"\bbase64\s+(?:-d|--decode)\b[^\n|]*\|\s*(?:ba)?sh\b"),
    ),
    (
        "python_obfuscated_exec",
        re.compile(r"\b(?:eval|exec)\s*\(\s*(?:compile\s*\(\s*)?(?:base64|zlib|marshal|codecs)\."),
    ),
    (
        "rust_pre_main_ctor",
        re.compile(r"#\s*\[\s*(?:ctor::)?ctor\s*\]|link_section\s*=\s*\"\.(?:init_array|ctors)\""),
    ),
]

BUILD_RS_FORBIDDEN: List[Tuple[str, re.Pattern[str]]] = [
    ("build_rs_network_url", re.compile(r"https?://")),
    ("build_rs_network_cli", re.compile(r"\b(?:curl|wget)\b")),
    ("build_rs_tcp_socket", re.compile(r"\bTcpStream::connect\b|\bUdpSocket::bind\b")),
    ("build_rs_git_remote", re.compile(r"\bgit\b[^\n]*\b(?:clone|fetch|pull)\b")),
]

CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def list_candidate_files(root: Path) -> List[Path]:
    git_dir = root / ".git"
    if git_dir.exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
        rels = [p.decode("utf-8", errors="surrogateescape") for p in res.stdout.split(b"\x00") if p]
        return [root / r for r in rels if (root / r).is_file()]
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "target", "__pycache__", ".venv"}]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.is_file() and not p.is_symlink():
                files.append(p)
    return sorted(files)


def should_scan_text(path: Path) -> bool:
    if path.suffix.lower() in TEXT_SCAN_SUFFIXES:
        return True
    name = path.name
    return name.startswith("Dockerfile") or name in {"flux-autodetect", "Cargo.lock"}


def scan_trojan_and_signatures(root: Path, files: List[Path]) -> List[Dict[str, object]]:
    findings: List[Dict[str, object]] = []
    self_rel = Path("repro-kit/scripts/audit_supply_chain_and_backdoors.py")
    test_rel = Path("repro-kit/tests/test_audit_supply_chain_and_backdoors.py")

    for path in files:
        rel = path.relative_to(root)
        is_vendor = len(rel.parts) > 0 and rel.parts[0] == "vendor"
        if is_vendor and (".github" in rel.parts or "contrib" in rel.parts):
            continue
        if not should_scan_text(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        bidi_set = TROJAN_BIDI_OVERRIDES if is_vendor else TROJAN_SOURCE_CODEPOINTS
        for lineno, line in enumerate(text.splitlines(), start=1):
            for ch in line:
                if ch in bidi_set:
                    findings.append(
                        {
                            "category": "trojan_source_bidi",
                            "file": str(rel),
                            "line": lineno,
                            "detail": f"Forbidden bidirectional Unicode codepoint U+{ord(ch):04X}",
                        }
                    )
                    break

        if rel in (self_rel, test_rel):
            continue

        for rule_name, pattern in MALWARE_SIGNATURES:
            if is_vendor and rule_name == "rust_pre_main_ctor":
                continue
            for match in pattern.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                findings.append(
                    {
                        "category": rule_name,
                        "file": str(rel),
                        "line": lineno,
                        "detail": match.group(0)[:120],
                    }
                )

        if path.name == "build.rs":
            no_block = BLOCK_COMMENT_RE.sub("", text)
            stripped_lines = [
                ln for ln in no_block.splitlines() if not ln.lstrip().startswith("//")
            ]
            code_only = "\n".join(stripped_lines)
            for rule_name, pattern in BUILD_RS_FORBIDDEN:
                if is_vendor and rule_name == "build_rs_network_url":
                    continue
                for match in pattern.finditer(code_only):
                    findings.append(
                        {
                            "category": rule_name,
                            "file": str(rel),
                            "line": 1,
                            "detail": match.group(0)[:120],
                        }
                    )
    return findings


def audit_cargo_lock(root: Path) -> Tuple[int, List[Dict[str, object]]]:
    lock_path = root / "Cargo.lock"
    if not lock_path.is_file():
        return 0, []
    text = lock_path.read_text(encoding="utf-8")
    findings: List[Dict[str, object]] = []
    external_count = 0
    for block in text.split("[[package]]")[1:]:
        name_m = re.search(r'^name\s*=\s*"([^"]+)"', block, re.MULTILINE)
        src_m = re.search(r'^source\s*=\s*"([^"]+)"', block, re.MULTILINE)
        chk_m = re.search(r'^checksum\s*=\s*"([^"]+)"', block, re.MULTILINE)
        if src_m is None:
            continue  # workspace member
        external_count += 1
        pkg = name_m.group(1) if name_m else "<unknown>"
        src = src_m.group(1)
        if src != CRATES_IO_SOURCE:
            findings.append(
                {
                    "category": "cargo_lock_untrusted_source",
                    "file": "Cargo.lock",
                    "line": 1,
                    "detail": f"Crate '{pkg}' uses non-crates.io source '{src}'",
                }
            )
        if chk_m is None or not SHA256_RE.match(chk_m.group(1)):
            findings.append(
                {
                    "category": "cargo_lock_missing_checksum",
                    "file": "Cargo.lock",
                    "line": 1,
                    "detail": f"Crate '{pkg}' is missing a 64-hex SHA-256 checksum",
                }
            )
    return external_count, findings


def audit_dockerfiles(root: Path, files: List[Path]) -> Tuple[int, List[Dict[str, object]]]:
    findings: List[Dict[str, object]] = []
    dockerfile_count = 0
    for path in files:
        rel = path.relative_to(root)
        if len(rel.parts) > 0 and rel.parts[0] == "vendor":
            continue
        if not (path.name.startswith("Dockerfile") and "docker" in rel.parts):
            continue
        dockerfile_count += 1
        text = path.read_text(encoding="utf-8")
        known_stages: set[str] = set()
        arg_defaults: Dict[str, str] = {}
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            arg_m = re.match(r"^ARG\s+([A-Za-z0-9_]+)=(.+)$", line, re.IGNORECASE)
            if arg_m:
                arg_defaults[arg_m.group(1)] = arg_m.group(2).strip().strip('"')
                continue
            from_m = re.match(
                r"^FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+([A-Za-z0-9._-]+))?",
                line,
                re.IGNORECASE,
            )
            if not from_m:
                continue
            image_ref, stage_alias = from_m.group(1), from_m.group(2)
            for k, v in arg_defaults.items():
                image_ref = image_ref.replace(f"${{{k}}}", v).replace(f"${k}", v)
            if image_ref not in known_stages and image_ref != "scratch":
                if "@sha256:" not in image_ref:
                    findings.append(
                        {
                            "category": "dockerfile_unpinned_base_image",
                            "file": str(rel),
                            "line": lineno,
                            "detail": f"Base image '{image_ref}' is not pinned by @sha256 digest",
                        }
                    )
            if stage_alias:
                known_stages.add(stage_alias)
    return dockerfile_count, findings


def run_audit(root: Path) -> Dict[str, object]:
    files = list_candidate_files(root)
    sig_findings = scan_trojan_and_signatures(root, files)
    ext_crates, lock_findings = audit_cargo_lock(root)
    docker_cnt, docker_findings = audit_dockerfiles(root, files)
    all_findings = sig_findings + lock_findings + docker_findings
    return {
        "passed": len(all_findings) == 0,
        "root": str(root),
        "scanned_files": len(files),
        "external_cargo_crates": ext_crates,
        "audited_dockerfiles": docker_cnt,
        "findings_count": len(all_findings),
        "findings": all_findings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root to audit (defaults to flux-engine root).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    args = parser.parse_args()

    report = run_audit(args.root.resolve())
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[security-audit] {status}: scanned_files={report['scanned_files']} "
            f"cargo_crates={report['external_cargo_crates']} "
            f"dockerfiles={report['audited_dockerfiles']} "
            f"findings={report['findings_count']}"
        )
        for item in report["findings"]:
            print(
                f"  - [{item['category']}] {item['file']}:{item['line']}: {item['detail']}",
                file=sys.stderr,
            )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
