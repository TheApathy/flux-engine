#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone CLI wrapper for the Flux Engine benchmark card renderer.

Delegates spec normalization, ANSI terminal rendering, and PNG card export to
``repro-kit/flux-bench`` with zero external dependencies.

Usage:
    python3 scripts/flux_bench_card.py bench.json [--png card.png] [--width 80] [--no-color]
    python3 scripts/flux_bench_card.py path/to/run_dir [--png card.png] [--no-color]
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
FLUX_BENCH_PATH = REPO_ROOT / "repro-kit" / "flux-bench"

_FLUX_BENCH_MOD: Optional[ModuleType] = None


def load_flux_bench() -> ModuleType:
    """Load and cache ``repro-kit/flux-bench`` as a Python module."""
    global _FLUX_BENCH_MOD
    if _FLUX_BENCH_MOD is not None:
        return _FLUX_BENCH_MOD
    if not FLUX_BENCH_PATH.is_file():
        raise FileNotFoundError(f"flux-bench not found at {FLUX_BENCH_PATH}")
    loader = importlib.machinery.SourceFileLoader("flux_bench_cli_mod", str(FLUX_BENCH_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise RuntimeError(f"Unable to build module spec for {FLUX_BENCH_PATH}")
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    _FLUX_BENCH_MOD = mod
    return mod


def build_card_spec(results_data: Dict[str, Any], run_dir: Optional[Path] = None) -> Dict[str, Any]:
    return load_flux_bench().build_card_spec(results_data, run_dir=run_dir)


def render_card_ansi(spec: Dict[str, Any], width: int = 80, color: bool = True) -> str:
    return load_flux_bench().render_card_ansi(spec, width=width, color=color)


def render_card_png(spec: Dict[str, Any], out_path: Path, width: int = 2280) -> Path:
    return load_flux_bench().render_card_png(spec, out_path, width=width)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flux_bench_card.py",
        description="Render a dark-amber Flux Engine benchmark card (ANSI terminal and/or PNG).",
    )
    parser.add_argument(
        "source",
        help="Path to a benchmark JSON file, a SparkModelBench run directory, or '-' for stdin",
    )
    parser.add_argument("--png", default=None, help="Optional output path to export the card as PNG")
    parser.add_argument("--width", type=int, default=80, help="Terminal card width in columns (default: 80)")
    parser.add_argument("--png-width", type=int, default=2280, help="PNG width in pixels (default: 2280)")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color escape sequences")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    fb = load_flux_bench()

    if args.source == "-":
        try:
            data = json.loads(sys.stdin.read())
        except json.JSONDecodeError as exc:
            print(f"[flux-bench-card] invalid JSON on stdin: {exc}", file=sys.stderr)
            return 1
        spec = fb.build_card_spec(data)
    else:
        src = Path(args.source)
        if src.is_dir():
            spec = fb.build_card_spec({}, run_dir=src)
        elif src.is_file():
            try:
                data = json.loads(src.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                print(f"[flux-bench-card] invalid JSON in {src}: {exc}", file=sys.stderr)
                return 1
            spec = fb.build_card_spec(data)
        else:
            print(f"[flux-bench-card] card source not found: {src}", file=sys.stderr)
            return 1

    print(fb.render_card_ansi(spec, width=args.width, color=not args.no_color))
    if args.png:
        png_out = fb.render_card_png(spec, Path(args.png), width=args.png_width)
        print(f"[flux-bench-card] Wrote benchmark card PNG: {png_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
