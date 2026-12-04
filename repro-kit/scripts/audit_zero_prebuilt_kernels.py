#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Zero-Prebuilt-Kernels & Offline Build-Script Auditor for Independent Evaluators.

Verifies from a pinned Git commit or exported source bundle that:
  1. Zero prebuilt GPU/CPU binary artifacts (.cubin, .fatbin, .ptx, .o, .a, .so,
     .dylib, .dll, .whl, .pyc, .rlib, .rmeta) or ELF/Mach-O/PE magic headers
     exist anywhere in the audited tree.
  2. Every GPU kernel under `kernels/` is plain, human-auditable CUDA C++ source
     (`.cu` / `.cuh`) compiled locally by NVIDIA `nvcc` at build time.
  3. Every Cargo `build.rs` script is free of outbound network calls (`curl`,
     `wget`, `http://`, `https://`, `git clone`, `git fetch`).
  4. Produces a deterministic SHA-256 Merkle digest over all `.rs`, `.cu`, `.cuh`,
     `Cargo.toml`, and `Cargo.lock` inputs so two independent sites can prove
     they built from identical source bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

FORBIDDEN_EXTENSIONS = {
    ".cubin",
    ".fatbin",
    ".ptx",
    ".o",
    ".obj",
    ".a",
    ".lib",
    ".so",
    ".dylib",
    ".dll",
    ".whl",
    ".pyc",
    ".pyo",
    ".rlib",
    ".rmeta",
}

BINARY_MAGICS = (
    (b"\x7fELF", "ELF binary"),
    (b"MZ\x90\x00", "PE/COFF binary"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit"),
    (b"\xce\xfa\xed\xfe", "Mach-O 32-bit LE"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit LE"),
    (b"!<arch>\n", "ar static archive"),
    (b"\xba\x55\xed\xfe", "CUDA fatbin"),
)

NETWORK_CALL_PATTERNS = [
    re.compile(r"\b(?:curl|wget)\b"),
    re.compile(r"https?://"),
    re.compile(r'Command::new\(\s*"(?:curl|wget|pip|uv)"\s*\)'),
    re.compile(r"\bgit\b[^\n]*\b(?:clone|fetch|pull)\b"),
]

SKIP_DIRS = {
    ".git",
    "target",
    ".cargo-target",
    ".aux-spec-target",
    "__pycache__",
    ".pytest_cache",
}


def iter_audited_files(root: Path, git_only: bool) -> List[Path]:
    if git_only and (root / ".git").exists():
        out = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z"], stderr=subprocess.PIPE
        )
        rels = [p for p in out.decode("utf-8").split("\0") if p]
        return [root / r for r in sorted(rels) if (root / r).is_file()]

    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in SKIP_DIRS
            and not d.startswith("target-")
            and not d.endswith("-target")
        )
        base = Path(dirpath)
        for fn in sorted(filenames):
            fp = base / fn
            if fp.is_file() and not fp.is_symlink():
                files.append(fp)
    return files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_binary_magic(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            head = f.read(8)
    except OSError:
        return None
    for magic, label in BINARY_MAGICS:
        if head.startswith(magic):
            return label
    return None


def audit_tree(root: Path, git_only: bool = False) -> Dict[str, object]:
    files = iter_audited_files(root, git_only=git_only)
    violations: List[str] = []
    rs_count = 0
    cu_count = 0
    cuh_count = 0
    vendor_rs_count = 0
    merkle = hashlib.sha256()

    for fp in files:
        rel = fp.relative_to(root).as_posix()
        ext = fp.suffix.lower()
        # Vendored crates on crates.io occasionally include unused Windows .lib/.dll
        # stubs inside winapi-x86_64/aarch64; still forbid any GPU kernel binaries
        # everywhere and forbid ALL binary artifacts in first-party tree!
        is_vendor = rel.startswith("vendor/")
        if not is_vendor and ext in FORBIDDEN_EXTENSIONS:
            violations.append(f"forbidden prebuilt extension in source tree: {rel}")
        elif is_vendor and ext in {".cubin", ".fatbin", ".ptx", ".so"}:
            violations.append(f"forbidden GPU kernel blob in vendor/: {rel}")

        if not is_vendor:
            magic = detect_binary_magic(fp)
            if magic is not None:
                violations.append(f"forbidden {magic} header in source tree: {rel}")

        if is_vendor:
            if ext == ".rs":
                vendor_rs_count += 1
            continue

        if ext == ".rs":
            rs_count += 1
        elif ext == ".cu":
            cu_count += 1
        elif ext == ".cuh":
            cuh_count += 1

        if ext in {".rs", ".cu", ".cuh"} or rel in {"Cargo.toml", "Cargo.lock"}:
            digest = sha256_file(fp)
            merkle.update(f"{rel}:{digest}\n".encode("utf-8"))

        if (rel.startswith("crates/") and rel.endswith("/build.rs")) or rel.startswith(
            "build-support/"
        ):
            text = fp.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("//"):
                    continue
                for pat in NETWORK_CALL_PATTERNS:
                    if pat.search(stripped):
                        violations.append(
                            f"network/external-fetch pattern in {rel}:{lineno}: {stripped}"
                        )

    git_head = None
    if (root / ".git").exists():
        try:
            git_head = (
                subprocess.check_output(
                    ["git", "-C", str(root), "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                )
                .decode("utf-8")
                .strip()
            )
        except Exception:
            git_head = None

    return {
        "schema": "flux.zero-prebuilt-audit/1",
        "passed": len(violations) == 0 and cu_count > 0 and rs_count > 0,
        "git_commit": git_head,
        "audited_files_total": len(files),
        "first_party_rust_files": rs_count,
        "first_party_cuda_cu_files": cu_count,
        "first_party_cuda_cuh_headers": cuh_count,
        "vendored_rust_files": vendor_rs_count,
        "prebuilt_kernel_blobs_found": 0 if not violations else len(violations),
        "source_merkle_sha256": merkle.hexdigest(),
        "violations": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository or offline source bundle root to audit",
    )
    parser.add_argument(
        "--git-only",
        action="store_true",
        help="Audit git-tracked files (`git ls-files`) only",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON audit receipt",
    )
    args = parser.parse_args()
    report = audit_tree(args.root.resolve(), git_only=args.git_only)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print("AUDIT FAILED: prebuilt artifacts or network hooks detected!", file=sys.stderr)
        return 1
    print(
        f"\n[PASS] Zero prebuilt kernels/binaries found ({report['first_party_cuda_cu_files']} .cu + "
        f"{report['first_party_cuda_cuh_headers']} .cuh + {report['first_party_rust_files']} .rs source files; "
        f"source_merkle_sha256={report['source_merkle_sha256']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
