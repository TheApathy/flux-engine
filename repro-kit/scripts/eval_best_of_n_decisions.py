#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Zero-decode ``/v1/decisions`` Best-of-N (``BoN``) accuracy evaluation harness.

Evaluates ``gpqa-diamond`` (198 items), ``mmlu-pro`` (1,000 items), and ``gsm8k``
(1,319 items) against a Flux Engine (or OpenAI-compatible + ``/v1/decisions``)
server:

1. Generates ``N`` (default ``4``) independent thinking/reasoning completions per
   question (``T=1.0, top_p=0.95, top_k=20``) across bounded ``--concurrency``
   (default ``32``).
2. Extracts canonical final answers across ``\\boxed{...}``, ``Answer: X``,
   ``#### <num>``, and multiple-choice letters (``A..D`` on GPQA-Diamond,
   ``A..J`` on MMLU-Pro).
3. Computes ``pass@1`` (sample #0), ``maj@N`` (plurality vote), ``oracle_pass@N``
   (any of ``N`` correct), and **``decisions_bon@N``**:
   - Fast-path consensus: when all ``N`` traces extract the exact same valid
     answer (and ``--always-verify`` is not set), accepts that consensus answer
     with **0** verifier calls.
   - Zero-decode tie-breaker: whenever ``>= 2`` distinct candidate answers
     appear (e.g., ``2-vs-2`` tie or ``2-vs-1-vs-1`` split), builds a compact
     ``<state>`` with the problem and final ``~600`` chars of each trace labeled
     ``Candidate 1..N`` and issues **one zero-decode ``POST /v1/decisions``**
     (``choice`` rubric over the contested candidate answers,
     ``output_tokens: 0``), combining empirical vote support with the calibrated
     ``/v1/decisions`` posterior and normalized Shannon confidence.
4. Emits structured JSON and Markdown reports with ``pass@1``, ``maj@N``,
   ``decisions_bon@N``, ``oracle_pass@N``, Wilson 95% confidence intervals,
   per-domain breakdowns (``Physics``, ``Chemistry``, ``Biology`` on GPQA;
   per-subject on MMLU-Pro), and verifier call/latency telemetry.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

SCHEMA_VERSION = "flux-bon-decisions-eval-v1"
MC_OPTION_LETTERS = "ABCDEFGHIJ"

GSM8K_PROMPT_SUFFIX = (
    "\n\nSolve the problem step by step if you need to. End your response with "
    "the final numeric answer alone on the last line."
)

MMLU_PRO_PROMPT_TEMPLATE = (
    "Answer the following multiple-choice question.\n\n"
    "{question}\n\n"
    "Options:\n"
    "{options}\n\n"
    "Reason as needed, then end your response with only the chosen option "
    "letter on the last line, in the form:\nAnswer: <letter>"
)

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "gsm8k": {
        "dataset": "gsm8k_test",
        "filename": "gsm8k_test.jsonl",
        "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "expected_items": 1319,
        "kind": "numeric",
        "default_max_tokens": 8192,
    },
    "mmlu-pro": {
        "dataset": "mmlu_pro_1000",
        "filename": "mmlu_pro_1000.jsonl",
        "sha256": "a229ed37f28bea012bf08e81d8ae3358dda17ef7370dca360f632952e3bdcaca",
        "expected_items": 1000,
        "kind": "mc",
        "default_max_tokens": 12288,
    },
    "gpqa-diamond": {
        "dataset": "gpqa_diamond",
        "filename": "gpqa_diamond.jsonl",
        "sha256": "a8472c5a82ea2df8f209c17713aba1a6d409120c609ec0582dae0cb940c7e28c",
        "expected_items": 198,
        "kind": "mc",
        "default_max_tokens": 32768,
    },
}

PROFILE_ALIASES: Dict[str, str] = {
    "gsm8k": "gsm8k",
    "gsm-8k": "gsm8k",
    "gsm8k_test": "gsm8k",
    "mmlu-pro": "mmlu-pro",
    "mmlupro": "mmlu-pro",
    "mmlu-pro-1000": "mmlu-pro",
    "mmlu_pro_1000": "mmlu-pro",
    "gpqa-diamond": "gpqa-diamond",
    "gpqa": "gpqa-diamond",
    "gpqa_diamond": "gpqa-diamond",
}


# ─────────────────────────────────────────────────────────────────────────────
# Answer Extraction & Canonicalization
# ─────────────────────────────────────────────────────────────────────────────

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", flags=re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", flags=re.IGNORECASE)
_ANSWER_ANCHOR_RE = re.compile(
    r"^[ \t>*#_`~]*(?:the\s+)?(?:final\s+answer|correct\s+answer|answer)[*_`~\s]*(?:is|:|=)[*_`~\s]*(?P<value>.+?)\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_MARKDOWN_LEAD_RE = re.compile(r"^(?:\s*(?:[>#*_`~]+|[-*•]\s+))+")
_MARKDOWN_TAIL_RE = re.compile(r"[\s*_`~]+$")
_LATEX_WRAPPER_RE = re.compile(
    r"^\\(?:text|mathrm|mathbf|textbf|mathit|textit|hbox|mbox)\s*\{([^{}]*)\}$"
)
_MC_ANSWER_TAG_RE = re.compile(
    r"(?i)\banswer\b[^A-Za-z0-9]{0,12}([A-J])(?![A-Za-z0-9])"
)
_MC_ANSWER_IS_RE = re.compile(
    r"(?i:\b(?:answer|option|choice)\s+is\s*[\*_`\(\[\"']{0,3})([A-J])(?![A-Za-z0-9])"
)
_MC_CHOSEN_RE = re.compile(
    r"(?i)\b(?:correct|best|right|chosen)\s+(?:answer|option|choice)\s*(?:is|:|=)\s*[\*_`\(\[\"']{0,3}([A-J])(?![A-Za-z0-9])"
)
_MC_BARE_LETTER_RE = re.compile(r"^[\s>*_`#\-\(\[]*([A-Ja-j])[\s.):\],!*_`\"']*$")
_MC_PREFIX_LETTER_RE = re.compile(
    r"^(?:option|choice)?\s*[\(\[]*([A-Ja-j])[\)\]]*(?:[.):\-]\s+\S+|\s*$)",
    flags=re.IGNORECASE,
)
_GSM8K_HASH_RE = re.compile(r"####\s*([^\n]+)")
_LOOSE_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_LATEX_FRAC_RE = re.compile(
    r"^[-+]?\\(?:d?frac)\s*\{\s*([-+]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([-+]?\d+(?:\.\d+)?)\s*\}$"
)
_PLAIN_FRAC_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)\s*$")


def split_visible_answer_text(content_text: str) -> Tuple[str, bool]:
    """Strip ``<think>...</think>`` blocks and flag unclosed ``<think>`` streams."""
    if not content_text:
        return "", False
    text = _THINK_BLOCK_RE.sub("", content_text)
    unclosed = False
    open_match = _THINK_OPEN_RE.search(text)
    if open_match:
        text = text[: open_match.start()]
        unclosed = True
    last_close = None
    for last_close in _THINK_CLOSE_RE.finditer(text):
        pass
    if last_close is not None:
        text = text[last_close.end() :]
    return text, unclosed


def clean_answer_line(line: str) -> str:
    """Strip markdown emphasis, bullets, headings, and trailing sentence punctuation."""
    text = (line or "").strip()
    for _ in range(6):
        before = text
        text = _MARKDOWN_LEAD_RE.sub("", text)
        text = _MARKDOWN_TAIL_RE.sub("", text)
        text = text.strip().rstrip(".!。").strip()
        if text == before:
            break
    return text


def extract_final_answer_line(text: str) -> str:
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def find_anchored_answers(text: str) -> List[str]:
    if not text:
        return []
    return [clean_answer_line(m.group("value")) for m in _ANSWER_ANCHOR_RE.finditer(text)]


def extract_boxed_expressions(text: str) -> List[str]:
    """Extract ``\\boxed{...}`` and ``\\fbox{...}`` expressions with nested-brace balance."""
    if not text:
        return []
    results: List[str] = []
    idx = 0
    n = len(text)
    tokens = ("\\boxed", "\\fbox")
    while idx < n:
        next_pos = -1
        matched_tok = ""
        for tok in tokens:
            pos = text.find(tok, idx)
            if pos != -1 and (next_pos == -1 or pos < next_pos):
                next_pos = pos
                matched_tok = tok
        if next_pos == -1:
            break
        after = next_pos + len(matched_tok)
        # Ensure we didn't match a longer macro like `\boxedtext`
        if after < n and text[after].isalpha():
            idx = after
            continue
        cursor = after
        while cursor < n and text[cursor].isspace():
            cursor += 1
        if cursor < n and text[cursor] == "{":
            depth = 0
            start_inner = cursor + 1
            pos = cursor
            while pos < n:
                ch = text[pos]
                if ch == "\\" and pos + 1 < n and text[pos + 1] in "{}":
                    pos += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        results.append(text[start_inner:pos].strip())
                        idx = pos + 1
                        break
                pos += 1
            else:
                idx = after
        elif cursor < n:
            # Handle brace-less single-token `\boxed C` or `\boxed 42`
            end_tok = cursor
            while end_tok < n and not text[end_tok].isspace() and text[end_tok] not in ".,;$)":
                end_tok += 1
            if end_tok > cursor:
                results.append(text[cursor:end_tok].strip())
            idx = max(after, end_tok)
        else:
            break
    return results


def _unwrap_latex_box(expr: str) -> str:
    s = (expr or "").strip().strip("$").strip()
    for _ in range(5):
        m = _LATEX_WRAPPER_RE.match(s)
        if m:
            s = m.group(1).strip()
            continue
        if len(s) >= 2 and ((s[0] == "(" and s[-1] == ")") or (s[0] == "[" and s[-1] == "]")):
            s = s[1:-1].strip()
            continue
        break
    return clean_answer_line(s)


def canonicalize_number(val: float) -> str:
    """Format a numeric value deterministically so ``18``, ``18.0``, and ``$18.00`` match."""
    if not math.isfinite(val):
        return ""
    rounded = round(val)
    if abs(val - rounded) < 1e-9:
        return str(int(rounded))
    formatted = f"{val:.8f}".rstrip("0").rstrip(".")
    return "0" if formatted in ("-0", "") else formatted


def parse_number_loose(text: str) -> Optional[float]:
    if not text:
        return None
    normalized = text.replace("{,}", ",")
    cleaned = _unwrap_latex_box(normalized)
    m_latex_frac = _LATEX_FRAC_RE.match(cleaned)
    if m_latex_frac:
        denom = float(m_latex_frac.group(2))
        if denom != 0.0:
            val = float(m_latex_frac.group(1)) / denom
            return -val if cleaned.startswith("-") and val > 0 else val
    m_plain_frac = _PLAIN_FRAC_RE.match(cleaned)
    if m_plain_frac:
        denom = float(m_plain_frac.group(2))
        if denom != 0.0:
            return float(m_plain_frac.group(1)) / denom
    for token in reversed(_LOOSE_NUMBER_RE.findall(normalized)):
        try:
            return float(token.replace(",", ""))
        except ValueError:
            continue
    return None


def extract_mc_answer(visible_text: str, num_options: int = 10) -> str:
    """Extract canonical option letter (``A..D`` or ``A..J``) from visible output."""
    if not visible_text or not visible_text.strip():
        return ""
    allowed = MC_OPTION_LETTERS[: max(2, min(num_options, len(MC_OPTION_LETTERS)))]

    # 1. `\boxed{...}` conclusions (from last to first)
    for boxed in reversed(extract_boxed_expressions(visible_text)):
        unwrapped = _unwrap_latex_box(boxed)
        bare = _MC_BARE_LETTER_RE.match(unwrapped)
        if bare and bare.group(1).upper() in allowed:
            return bare.group(1).upper()
        pref = _MC_PREFIX_LETTER_RE.match(unwrapped)
        if pref and pref.group(1).upper() in allowed:
            return pref.group(1).upper()

    # 2. Explicit `Final answer: X` / `Answer: X` anchored lines
    for anchored in reversed(find_anchored_answers(visible_text)):
        for boxed in reversed(extract_boxed_expressions(anchored)):
            unwrapped = _unwrap_latex_box(boxed)
            bare = _MC_BARE_LETTER_RE.match(unwrapped)
            if bare and bare.group(1).upper() in allowed:
                return bare.group(1).upper()
        bare = _MC_BARE_LETTER_RE.match(anchored)
        if bare and bare.group(1).upper() in allowed:
            return bare.group(1).upper()
        pref = _MC_PREFIX_LETTER_RE.match(anchored)
        if pref and pref.group(1).upper() in allowed:
            return pref.group(1).upper()
        for match in reversed(list(_MC_ANSWER_TAG_RE.finditer(anchored))):
            letter = match.group(1).upper()
            if letter in allowed:
                return letter

    # 3. Final non-empty line (exact parity with `llm_decode_bench.py`)
    final_line = extract_final_answer_line(visible_text)
    for match in reversed(list(_MC_ANSWER_TAG_RE.finditer(final_line))):
        letter = match.group(1).upper()
        if letter in allowed:
            return letter
    bare_last = _MC_BARE_LETTER_RE.match(clean_answer_line(final_line))
    if bare_last and bare_last.group(1).upper() in allowed:
        return bare_last.group(1).upper()

    # 4. Full visible text explicit answer assertions
    for pattern in (_MC_ANSWER_TAG_RE, _MC_ANSWER_IS_RE, _MC_CHOSEN_RE):
        for match in reversed(list(pattern.finditer(visible_text))):
            letter = match.group(1).upper()
            if letter in allowed:
                return letter

    return ""


def extract_gsm8k_answer(visible_text: str) -> str:
    """Extract canonical numeric string from visible GSM8K output."""
    if not visible_text or not visible_text.strip():
        return ""

    # 1. `\boxed{...}` conclusions
    for boxed in reversed(extract_boxed_expressions(visible_text)):
        val = parse_number_loose(boxed)
        if val is not None:
            return canonicalize_number(val)

    # 2. `#### <number>` GSM8K delimiter
    hash_matches = list(_GSM8K_HASH_RE.finditer(visible_text))
    for hm in reversed(hash_matches):
        val = parse_number_loose(hm.group(1))
        if val is not None:
            return canonicalize_number(val)

    # 3. Explicit `Answer: <number>` / `Final answer: <number>` lines
    for anchored in reversed(find_anchored_answers(visible_text)):
        val = parse_number_loose(anchored)
        if val is not None:
            return canonicalize_number(val)

    # 4. Last non-empty line, then full visible text fallback (`llm_decode_bench.py` parity)
    last_line = extract_final_answer_line(visible_text)
    val = parse_number_loose(last_line)
    if val is not None:
        return canonicalize_number(val)

    val = parse_number_loose(visible_text)
    return canonicalize_number(val) if val is not None else ""


def extract_candidate_answer(raw_content: str, item: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(canonical_answer, visible_text)`` for a completion."""
    visible_text, _unclosed = split_visible_answer_text(raw_content or "")
    if item["kind"] == "mc":
        ans = extract_mc_answer(visible_text, int(item.get("num_options") or 10))
    else:
        ans = extract_gsm8k_answer(visible_text)
    return ans, visible_text


def is_answer_correct(answer: str, item: Dict[str, Any]) -> bool:
    if not answer:
        return False
    if item["kind"] == "mc":
        return answer.upper() == str(item["expected_answer"]).upper()
    try:
        pred = float(answer)
        expected = float(item["expected_number"])
    except (TypeError, ValueError):
        return False
    return math.isclose(pred, expected, rel_tol=0.0, abs_tol=1e-4)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Resolution & Loading
# ─────────────────────────────────────────────────────────────────────────────

def normalize_profile_name(raw: str) -> str:
    key = (raw or "").strip().lower()
    if key not in PROFILE_ALIASES:
        known = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(f"Unknown accuracy profile {raw!r}; expected one of: {known}")
    return PROFILE_ALIASES[key]


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_dataset_file(profile_name: str, explicit_path: Optional[str] = None) -> Tuple[Path, str]:
    spec = DATASET_SPECS[profile_name]
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit dataset path does not exist: {p}")
        return p, sha256_of_file(p)

    filename = str(spec["filename"])
    expected_sha = str(spec["sha256"])
    repro_root = Path(__file__).resolve().parents[1]
    lil_env = os.environ.get("LIL_BENCH_DIR", "").strip()
    cache_env = os.environ.get("LLM_BENCH_DATASET_CACHE_DIR", "").strip()

    search_dirs: List[Path] = []
    if lil_env:
        search_dirs.append(Path(lil_env) / "data")
    search_dirs.extend(
        [
            repro_root / "llm-inference-bench" / "data",
            Path("/opt/flux/llm-inference-bench/data"),
            Path("/opt/flux/repro-kit/llm-inference-bench/data"),
        ]
    )
    if cache_env:
        search_dirs.append(Path(cache_env))
    search_dirs.append(Path.home() / ".cache" / "llm_decode_bench" / "datasets")

    mismatches: List[str] = []
    for directory in search_dirs:
        cand = directory / filename
        if cand.is_file():
            digest = sha256_of_file(cand)
            if digest == expected_sha:
                return cand, digest
            mismatches.append(f"{cand} (sha256 {digest[:16]}... != {expected_sha[:16]}...)")

    detail = "; ".join(mismatches) if mismatches else f"searched {[str(d) for d in search_dirs]}"
    raise FileNotFoundError(
        f"Offline dataset {filename!r} for profile {profile_name!r} not found ({detail})"
    )


def load_dataset_items(
    profile_name: str,
    *,
    dataset_path: Optional[str] = None,
    limit: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load canonical benchmark items matching ``llm_decode_bench.py`` prompts & IDs."""
    canonical = normalize_profile_name(profile_name)
    spec = DATASET_SPECS[canonical]
    path, digest = resolve_dataset_file(canonical, dataset_path)

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    if dataset_path is None and len(rows) != int(spec["expected_items"]):
        raise RuntimeError(
            f"Dataset {canonical} at {path} has {len(rows)} rows, expected {spec['expected_items']}"
        )

    items: List[Dict[str, Any]] = []
    if canonical == "gsm8k":
        for idx, row in enumerate(rows):
            question = str(row.get("question") or "").strip()
            raw_answer = str(row.get("answer") or "")
            marker = raw_answer.rsplit("#### ", 1)
            if len(marker) != 2 or not question:
                raise RuntimeError(f"GSM8K row {idx} at {path} is malformed")
            expected_num = float(marker[1].strip().replace(",", ""))
            expected_str = canonicalize_number(expected_num)
            items.append(
                {
                    "item_id": str(row.get("item_id") or f"gsm8k-{idx:04d}"),
                    "index": idx,
                    "kind": "numeric",
                    "category": str(row.get("category") or "math"),
                    "question": question,
                    "options": [],
                    "num_options": 0,
                    "prompt": question + GSM8K_PROMPT_SUFFIX,
                    "state_problem": question,
                    "expected_answer": expected_str,
                    "expected_number": expected_num,
                }
            )
    elif canonical in ("mmlu-pro", "gpqa-diamond"):
        for idx, row in enumerate(rows):
            question = str(row.get("question") or "").strip()
            options = [str(o) for o in (row.get("options") or [])]
            answer = str(row.get("answer") or "").strip().upper()
            max_opts = 4 if canonical == "gpqa-diamond" else len(options)
            if (
                not question
                or len(options) < 2
                or (canonical == "gpqa-diamond" and len(options) != 4)
                or answer not in MC_OPTION_LETTERS[:max_opts]
            ):
                raise RuntimeError(f"{canonical} row {idx} at {path} is malformed")
            options_text = "\n".join(
                f"{MC_OPTION_LETTERS[i]}. {opt}" for i, opt in enumerate(options)
            )
            if canonical == "mmlu-pro":
                item_id = f"mmlupro-{int(row.get('question_id') if row.get('question_id') is not None else idx)}"
            else:
                item_id = f"gpqa-{str(row.get('record_id') or idx)}"
            items.append(
                {
                    "item_id": item_id,
                    "index": idx,
                    "kind": "mc",
                    "category": str(row.get("category") or "uncategorized"),
                    "subdomain": str(row.get("subdomain") or ""),
                    "question": question,
                    "options": options,
                    "num_options": len(options),
                    "prompt": MMLU_PRO_PROMPT_TEMPLATE.format(
                        question=question, options=options_text
                    ),
                    "state_problem": f"{question}\n\nOptions:\n{options_text}",
                    "expected_answer": answer,
                }
            )

    total_loaded = len(items)
    if 0 < limit < len(items):
        # Deterministic stride subset preserving category stratification across the file
        n = len(items)
        items = [items[(i * n) // limit] for i in range(limit)]

    meta = {
        "profile": canonical,
        "dataset": spec["dataset"],
        "dataset_path": str(path),
        "dataset_sha256": digest,
        "items_total_in_file": total_loaded,
        "items_evaluated": len(items),
    }
    return items, meta


# ─────────────────────────────────────────────────────────────────────────────
# Statistical Confidence Intervals & Calibration Math
# ─────────────────────────────────────────────────────────────────────────────

def wilson_95_ci(successes: int, total: int) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval ``(low, high)`` in ``[0, 1]``."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054  # 97.5th standard normal quantile
    z2 = z * z
    n = float(total)
    p_hat = max(0.0, min(1.0, float(successes) / n))
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    radicand = max(0.0, (p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))
    half = (z * math.sqrt(radicand)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def normalized_shannon_confidence(probs: Sequence[float]) -> float:
    """Normalized Shannon certainty ``1 - H(p) / ln(K)`` in ``[0, 1]``."""
    k = len(probs)
    if k <= 1:
        return 1.0
    max_ent = math.log(float(k))
    if max_ent <= 0.0:
        return 1.0
    ent = 0.0
    for p in probs:
        if p > 0.0 and math.isfinite(p):
            ent -= p * math.log(p)
    return max(0.0, min(1.0, 1.0 - ent / max_ent))


# ─────────────────────────────────────────────────────────────────────────────
# Zero-Decode `/v1/decisions` Rubric Construction & Posterior Fusion
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SampleTrace:
    sample_index: int
    extracted_answer: str
    visible_text: str
    reasoning_text: str
    finish_reason: str
    completion_tokens: int
    prompt_tokens: int
    latency_s: float


def summarize_trace_tail(trace: SampleTrace, max_chars: int = 600) -> str:
    """Extract compact conclusion/derivation summary (~final ``max_chars`` chars)."""
    source = (trace.visible_text or "").strip()
    prefix_tag = ""
    if not source and trace.reasoning_text:
        source = trace.reasoning_text.strip()
        prefix_tag = "[incomplete reasoning tail] "
    if not source:
        return "[empty completion]"
    # Collapse runs of >=3 newlines so the tail carries dense derivation signal.
    compact = re.sub(r"\n{3,}", "\n\n", source)
    if len(compact) <= max_chars:
        return prefix_tag + compact
    sliced = compact[-max_chars:]
    # Prefer snapping to a whitespace boundary inside the first 48 chars of the slice
    ws = sliced.find(" ")
    if 0 < ws <= 48:
        sliced = sliced[ws + 1 :]
    return f"{prefix_tag}...{sliced}"


def build_decisions_rubric_payload(
    item: Dict[str, Any],
    samples: Sequence[SampleTrace],
    candidate_answers: Sequence[str],
    *,
    model: str,
    trace_tail_chars: int = 600,
) -> Dict[str, Any]:
    """Construct a single-pass ``POST /v1/decisions`` ``choice`` request over ``candidate_answers``."""
    state_lines: List[str] = [
        "Problem:",
        str(item["state_problem"]).strip(),
        "",
        f"Candidate Traces (N={len(samples)}):",
    ]
    supporters: Dict[str, List[int]] = {ans: [] for ans in candidate_answers}
    for idx, s in enumerate(samples, start=1):
        ans_label = s.extracted_answer if s.extracted_answer else "UNPARSED"
        if s.extracted_answer in supporters:
            supporters[s.extracted_answer].append(idx)
        state_lines.append(
            f"[Candidate {idx} | Extracted Answer: {ans_label}]\n"
            f"{summarize_trace_tail(s, max_chars=trace_tail_chars)}"
        )

    criteria: Dict[str, str] = {}
    options_list: Sequence[str] = item.get("options") or []
    for ans in candidate_answers:
        cand_list = ", ".join(f"Candidate {i}" for i in supporters.get(ans, []))
        vote_note = (
            f"proposed by {cand_list} ({len(supporters.get(ans, []))}/{len(samples)} traces)"
            if cand_list
            else "candidate option"
        )
        if item["kind"] == "mc" and ans in MC_OPTION_LETTERS:
            opt_idx = MC_OPTION_LETTERS.index(ans)
            opt_text = options_list[opt_idx] if opt_idx < len(options_list) else ""
            criteria[ans] = (
                f"Option {ans}: {opt_text} — select if derivations concluding {ans} ({vote_note}) "
                f"are mathematically and scientifically sound."
            )
        else:
            criteria[ans] = (
                f"Final numeric answer {ans} — select if derivations concluding {ans} ({vote_note}) "
                f"have valid step-by-step arithmetic and problem logic."
            )

    payload: Dict[str, Any] = {
        "state": "\n".join(state_lines),
        "questions": {
            "verify_candidate": {
                "type": "choice",
                "instructions": (
                    "Audit Candidate 1..N derivations against the Problem in <state>. "
                    "Check for calculation slips, sign errors, misread constraints, or false "
                    "eliminations, and select the contested candidate answer supported by the "
                    "most rigorous, error-free derivation."
                ),
                "criteria": criteria,
            }
        },
    }
    if model and model != "default":
        payload["model"] = model
    return payload


def select_plurality_winner(
    vote_counts: Dict[str, int], first_seen: Dict[str, int]
) -> Tuple[str, bool]:
    """Return ``(maj_winner, is_tied_top)`` using plurality with earliest-sample tie-break."""
    if not vote_counts:
        return "", False
    max_votes = max(vote_counts.values())
    top_candidates = [ans for ans, cnt in vote_counts.items() if cnt == max_votes]
    is_tie = len(top_candidates) > 1
    winner = min(top_candidates, key=lambda a: first_seen.get(a, 10**9))
    return winner, is_tie


def combine_votes_and_decisions_posterior(
    candidate_answers: Sequence[str],
    vote_counts: Dict[str, int],
    first_seen: Dict[str, int],
    raw_probabilities: Dict[str, float],
    raw_confidence: Optional[float],
    *,
    base_weight: float = 0.25,
    conf_weight: float = 0.50,
) -> Tuple[str, Dict[str, float], float, Dict[str, float]]:
    """Combine empirical trace vote share with calibrated ``/v1/decisions`` posterior.

    Uses confidence-adaptive convex fusion:
        ``lambda = clamp(base_weight + conf_weight * shannon_confidence, 0.0, 1.0)``
        ``score[a] = (1 - lambda) * vote_share[a] + lambda * p_decisions[a]``

    Properties:
      * Exact ``2-vs-2`` (or ``1-vs-1-vs-1-vs-1``) ties have identical ``vote_share``
        and are resolved 100% by the calibrated ``/v1/decisions`` posterior.
      * Uncertain ``/v1/decisions`` posteriors (``confidence -> 0``) preserve plurality
        on ``2-vs-1-vs-1`` / ``3-vs-1`` splits.
      * High-confidence ``/v1/decisions`` posteriors rescue a correct minority derivation
        when the majority traces share a common trap error.
    """
    if not candidate_answers:
        return "", {}, 0.0, {}

    total_valid_votes = max(1, sum(vote_counts.get(a, 0) for a in candidate_answers))

    # Extract and renormalize posterior probabilities across `candidate_answers`
    raw_vec: List[float] = []
    for a in candidate_answers:
        p = raw_probabilities.get(a, 0.0)
        raw_vec.append(float(p) if isinstance(p, (int, float)) and math.isfinite(p) and p >= 0.0 else 0.0)
    prob_sum = sum(raw_vec)
    if prob_sum > 0.0:
        norm_probs = [p / prob_sum for p in raw_vec]
    else:
        uniform = 1.0 / float(len(candidate_answers))
        norm_probs = [uniform for _ in candidate_answers]

    computed_conf = normalized_shannon_confidence(norm_probs)
    if raw_confidence is not None and isinstance(raw_confidence, (int, float)) and math.isfinite(raw_confidence):
        confidence = max(0.0, min(1.0, float(raw_confidence)))
    else:
        confidence = computed_conf

    verifier_lambda = max(0.0, min(1.0, base_weight + conf_weight * confidence))
    vote_weight = 1.0 - verifier_lambda

    calibrated_map: Dict[str, float] = {}
    combined_scores: Dict[str, float] = {}
    for a, p_dec in zip(candidate_answers, norm_probs):
        v_share = float(vote_counts.get(a, 0)) / float(total_valid_votes)
        calibrated_map[a] = p_dec
        combined_scores[a] = vote_weight * v_share + verifier_lambda * p_dec

    winner = max(
        candidate_answers,
        key=lambda a: (
            round(combined_scores[a], 12),
            round(calibrated_map[a], 12),
            vote_counts.get(a, 0),
            -first_seen.get(a, 10**9),
        ),
    )
    return winner, calibrated_map, confidence, combined_scores


# ─────────────────────────────────────────────────────────────────────────────
# Async HTTP Execution Engine
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalConfig:
    base_url: str
    model: str
    profile: str
    best_of_n: int = 4
    concurrency: int = 32
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 16384
    seed: int = 20261018
    decisions_verify: bool = True
    always_verify: bool = False
    trace_tail_chars: int = 600
    verifier_base_weight: float = 0.25
    verifier_conf_weight: float = 0.50
    request_timeout: float = 900.0
    api_key: str = ""
    dataset_path: Optional[str] = None
    limit: int = 0
    opt_out_host: bool = True
    opt_out_logs: bool = False


@dataclass
class VerifierReceipt:
    called: bool = False
    reason: str = "consensus_fast_path"
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    confidence: float = 1.0
    probabilities: Dict[str, float] = field(default_factory=dict)
    combined_scores: Dict[str, float] = field(default_factory=dict)
    raw_choice: str = ""
    error: str = ""


async def _post_json_with_retries(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    *,
    max_retries: int = 3,
) -> Tuple[Dict[str, Any], float]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, json=payload, headers=headers)
                elapsed = time.perf_counter() - t0
                if resp.status_code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                    retry_after = float(resp.headers.get("Retry-After", "0.5") or 0.5)
                    await asyncio.sleep(min(5.0, max(0.2, retry_after * (attempt + 1))))
                    continue
                resp.raise_for_status()
                return resp.json(), elapsed
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise
        if attempt + 1 < max_retries:
            await asyncio.sleep(0.25 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


async def _sample_one_completion(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    cfg: EvalConfig,
    headers: Dict[str, str],
    item: Dict[str, Any],
    sample_idx: int,
) -> SampleTrace:
    body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_tokens": cfg.max_tokens,
        "stream": False,
    }
    if cfg.model and cfg.model != "default":
        body["model"] = cfg.model
    if cfg.top_k > 0:
        body["top_k"] = cfg.top_k
    if cfg.seed >= 0:
        body["seed"] = int(cfg.seed + int(item["index"]) * 1009 + sample_idx)

    chat_url = f"{cfg.base_url.rstrip('/')}/v1/chat/completions"
    data, elapsed = await _post_json_with_retries(client, sem, chat_url, body, headers)

    choices = data.get("choices") or []
    choice0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice0.get("message") if isinstance(choice0.get("message"), dict) else {}
    raw_content = str(msg.get("content") or choice0.get("text") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str(choice0.get("finish_reason") or "")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)

    extracted, visible = extract_candidate_answer(raw_content, item)
    return SampleTrace(
        sample_index=sample_idx,
        extracted_answer=extracted,
        visible_text=visible,
        reasoning_text=reasoning,
        finish_reason=finish_reason,
        completion_tokens=comp_tokens,
        prompt_tokens=prompt_tokens,
        latency_s=elapsed,
    )


async def _evaluate_single_item(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    cfg: EvalConfig,
    headers: Dict[str, str],
    item: Dict[str, Any],
) -> Dict[str, Any]:
    sample_tasks = [
        _sample_one_completion(client, sem, cfg, headers, item, s_idx)
        for s_idx in range(cfg.best_of_n)
    ]
    samples: List[SampleTrace] = list(await asyncio.gather(*sample_tasks))
    samples.sort(key=lambda s: s.sample_index)

    # Tally valid candidate answers in deterministic sample-appearance order
    vote_counts: Dict[str, int] = {}
    first_seen: Dict[str, int] = {}
    candidate_order: List[str] = []
    for s in samples:
        ans = s.extracted_answer
        if ans:
            if ans not in vote_counts:
                vote_counts[ans] = 0
                first_seen[ans] = s.sample_index
                candidate_order.append(ans)
            vote_counts[ans] += 1

    pass1_answer = samples[0].extracted_answer if samples else ""
    maj_answer, is_tie = select_plurality_winner(vote_counts, first_seen)

    all_valid_unanimous = (
        len(candidate_order) == 1 and vote_counts[candidate_order[0]] == len(samples)
    )
    contested = len(candidate_order) >= 2

    receipt = VerifierReceipt()
    if not candidate_order:
        bon_answer = ""
        receipt.reason = "no_valid_candidates"
    elif not cfg.decisions_verify:
        bon_answer = maj_answer
        receipt.reason = "decisions_verify_disabled"
    elif not contested and not cfg.always_verify:
        bon_answer = candidate_order[0]
        receipt.reason = "consensus_fast_path" if all_valid_unanimous else "single_valid_candidate"
    else:
        payload = build_decisions_rubric_payload(
            item,
            samples,
            candidate_order,
            model=cfg.model,
            trace_tail_chars=cfg.trace_tail_chars,
        )
        decisions_url = f"{cfg.base_url.rstrip('/')}/v1/decisions"
        try:
            resp_data, dec_elapsed = await _post_json_with_retries(
                client, sem, decisions_url, payload, headers
            )
            answers_map = resp_data.get("answers") or resp_data.get("decisions") or {}
            q_ans = (
                answers_map.get("verify_candidate")
                if isinstance(answers_map, dict)
                else None
            )
            if not isinstance(q_ans, dict) and isinstance(answers_map, dict) and answers_map:
                first_val = next(iter(answers_map.values()))
                if isinstance(first_val, dict):
                    q_ans = first_val
            q_ans = q_ans or {}
            raw_probs = q_ans.get("probabilities") if isinstance(q_ans.get("probabilities"), dict) else {}
            raw_conf = q_ans.get("confidence")
            usage = resp_data.get("usage") if isinstance(resp_data.get("usage"), dict) else {}

            bon_answer, cal_probs, conf, comb_scores = combine_votes_and_decisions_posterior(
                candidate_order,
                vote_counts,
                first_seen,
                raw_probs,
                raw_conf,
                base_weight=cfg.verifier_base_weight,
                conf_weight=cfg.verifier_conf_weight,
            )
            receipt = VerifierReceipt(
                called=True,
                reason="tie_break" if is_tie else ("contested_split" if contested else "always_verify"),
                latency_ms=dec_elapsed * 1000.0,
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
                confidence=conf,
                probabilities=cal_probs,
                combined_scores=comb_scores,
                raw_choice=str(q_ans.get("choice") or ""),
            )
        except Exception as exc:
            bon_answer = maj_answer
            receipt = VerifierReceipt(
                called=True,
                reason="verifier_error_fallback_maj",
                error=f"{type(exc).__name__}: {exc}",
            )

    pass1_ok = is_answer_correct(pass1_answer, item)
    maj_ok = is_answer_correct(maj_answer, item)
    bon_ok = is_answer_correct(bon_answer, item)
    oracle_ok = any(is_answer_correct(s.extracted_answer, item) for s in samples)

    trace_records = []
    for s in samples:
        rec: Dict[str, Any] = {
            "sample_index": s.sample_index,
            "extracted_answer": s.extracted_answer,
            "correct": is_answer_correct(s.extracted_answer, item),
            "finish_reason": s.finish_reason,
            "completion_tokens": s.completion_tokens,
            "prompt_tokens": s.prompt_tokens,
            "latency_s": round(s.latency_s, 4),
        }
        if not cfg.opt_out_logs:
            rec["conclusion_excerpt"] = summarize_trace_tail(s, max_chars=cfg.trace_tail_chars)
        trace_records.append(rec)

    return {
        "item_id": item["item_id"],
        "index": item["index"],
        "category": item["category"],
        "expected_answer": item["expected_answer"],
        "pass_at_1_answer": pass1_answer,
        "maj_at_n_answer": maj_answer,
        "decisions_bon_answer": bon_answer,
        "pass_at_1_correct": pass1_ok,
        "maj_at_n_correct": maj_ok,
        "decisions_bon_correct": bon_ok,
        "oracle_pass_at_n_correct": oracle_ok,
        "vote_counts": vote_counts,
        "distinct_valid_candidates": len(candidate_order),
        "unanimous_consensus": all_valid_unanimous,
        "contested": contested,
        "plurality_tie": is_tie,
        "verifier": {
            "called": receipt.called,
            "reason": receipt.reason,
            "latency_ms": round(receipt.latency_ms, 3),
            "input_tokens": receipt.input_tokens,
            "output_tokens": receipt.output_tokens,
            "confidence": round(receipt.confidence, 6),
            "raw_choice": receipt.raw_choice,
            "probabilities": {k: round(v, 6) for k, v in receipt.probabilities.items()},
            "combined_scores": {k: round(v, 6) for k, v in receipt.combined_scores.items()},
            **({"error": receipt.error} if receipt.error else {}),
        },
        "samples": trace_records,
    }


def _metric_block(correct: int, total: int) -> Dict[str, Any]:
    rate = (float(correct) / float(total)) if total > 0 else 0.0
    lo, hi = wilson_95_ci(correct, total)
    return {
        "correct": correct,
        "total": total,
        "rate": round(rate, 6),
        "rate_pct": round(rate * 100.0, 2),
        "wilson_95_ci": [round(lo, 6), round(hi, 6)],
        "wilson_95_ci_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(float(len(sorted_vals) - 1), q * float(len(sorted_vals) - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def aggregate_evaluation_report(
    cfg: EvalConfig,
    dataset_meta: Dict[str, Any],
    item_results: List[Dict[str, Any]],
    wall_time_s: float,
) -> Dict[str, Any]:
    item_results = sorted(item_results, key=lambda r: int(r["index"]))
    total = len(item_results)
    n = cfg.best_of_n

    p1_c = sum(1 for r in item_results if r["pass_at_1_correct"])
    maj_c = sum(1 for r in item_results if r["maj_at_n_correct"])
    bon_c = sum(1 for r in item_results if r["decisions_bon_correct"])
    ora_c = sum(1 for r in item_results if r["oracle_pass_at_n_correct"])

    p1_blk = _metric_block(p1_c, total)
    maj_blk = _metric_block(maj_c, total)
    bon_blk = _metric_block(bon_c, total)
    ora_blk = _metric_block(ora_c, total)

    # Domain / category breakdown (Physics, Chemistry, Biology on GPQA; subjects on MMLU-Pro)
    by_domain_items: Dict[str, List[Dict[str, Any]]] = {}
    for r in item_results:
        cat = str(r.get("category") or "overall").strip() or "overall"
        by_domain_items.setdefault(cat, []).append(r)

    domain_breakdown: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(by_domain_items):
        sub = by_domain_items[cat]
        sub_tot = len(sub)
        domain_breakdown[cat] = {
            "total": sub_tot,
            "pass_at_1": _metric_block(sum(1 for x in sub if x["pass_at_1_correct"]), sub_tot),
            "maj_at_n": _metric_block(sum(1 for x in sub if x["maj_at_n_correct"]), sub_tot),
            "decisions_bon_at_n": _metric_block(
                sum(1 for x in sub if x["decisions_bon_correct"]), sub_tot
            ),
            "oracle_pass_at_n": _metric_block(
                sum(1 for x in sub if x["oracle_pass_at_n_correct"]), sub_tot
            ),
        }

    # Verifier & token statistics
    verifier_latencies = sorted(
        float(r["verifier"]["latency_ms"])
        for r in item_results
        if r["verifier"]["called"] and not r["verifier"].get("error")
    )
    verifier_calls = sum(1 for r in item_results if r["verifier"]["called"])
    verifier_errors = sum(1 for r in item_results if r["verifier"].get("error"))
    verifier_in_tok = sum(int(r["verifier"]["input_tokens"]) for r in item_results)
    verifier_out_tok = sum(int(r["verifier"]["output_tokens"]) for r in item_results)
    consensus_fast_path = sum(
        1 for r in item_results if not r["verifier"]["called"] and r["unanimous_consensus"]
    )
    contested_count = sum(1 for r in item_results if r["contested"])
    tie_count = sum(1 for r in item_results if r["plurality_tie"])
    flips_gained = sum(
        1 for r in item_results if r["decisions_bon_correct"] and not r["maj_at_n_correct"]
    )
    flips_lost = sum(
        1 for r in item_results if not r["decisions_bon_correct"] and r["maj_at_n_correct"]
    )

    all_comp_tokens = sorted(
        int(s["completion_tokens"]) for r in item_results for s in r["samples"]
    )
    truncated_samples = sum(
        1
        for r in item_results
        for s in r["samples"]
        if str(s.get("finish_reason") or "").lower() == "length"
    )
    avg_comp_tok = (
        float(sum(all_comp_tokens)) / float(len(all_comp_tokens)) if all_comp_tokens else 0.0
    )
    p90_comp_tok = _percentile([float(x) for x in all_comp_tokens], 0.90)

    primary_blk = bon_blk if cfg.decisions_verify else maj_blk
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema": SCHEMA_VERSION,
        "timestamp": ts,
        "model": cfg.model,
        "metadata": {
            "version": "0.7.9",
            "model": cfg.model,
            "server": "REDACTED" if cfg.opt_out_host else cfg.base_url,
            "test_profile": dataset_meta["profile"],
            "dataset": dataset_meta["dataset"],
            "dataset_path": (
                Path(str(dataset_meta["dataset_path"])).name
                if cfg.opt_out_host
                else dataset_meta["dataset_path"]
            ),
            "dataset_sha256": dataset_meta["dataset_sha256"],
            "fixed_concurrency": cfg.concurrency,
            "best_of_n": n,
            "decisions_verify": cfg.decisions_verify,
            "always_verify": cfg.always_verify,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "max_tokens": cfg.max_tokens,
            "seed": cfg.seed,
            "timestamp": ts,
        },
        # `selected_concurrency` + `selected_summary` keep `lil-bench card` compatible
        "selected_concurrency": cfg.concurrency,
        "selected_summary": {
            "attempted": total,
            "completed": total,
            "correct": primary_blk["correct"],
            "correct_rate": primary_blk["rate"],
            "truncated": truncated_samples,
            "hit_max_tokens": truncated_samples,
            "completion_tokens": {
                "avg": round(avg_comp_tok, 2),
                "p90": round(p90_comp_tok, 2),
                "total": sum(all_comp_tokens),
            },
        },
        "bon_summary": {
            "best_of_n": n,
            "items_evaluated": total,
            "wall_time_s": round(wall_time_s, 3),
            "pass@1": p1_blk,
            f"maj@{n}": maj_blk,
            f"decisions_bon@{n}": bon_blk,
            f"oracle_pass@{n}": ora_blk,
            "pass_at_1": p1_blk,
            "maj_at_n": maj_blk,
            "decisions_bon_at_n": bon_blk,
            "oracle_pass_at_n": ora_blk,
            "deltas_pct_points": {
                "maj_vs_pass1": round((maj_blk["rate"] - p1_blk["rate"]) * 100.0, 2),
                "decisions_bon_vs_pass1": round((bon_blk["rate"] - p1_blk["rate"]) * 100.0, 2),
                "decisions_bon_vs_maj": round((bon_blk["rate"] - maj_blk["rate"]) * 100.0, 2),
            },
        },
        "verifier_stats": {
            "enabled": cfg.decisions_verify,
            "always_verify": cfg.always_verify,
            "verifier_calls": verifier_calls,
            "verifier_errors": verifier_errors,
            "consensus_fast_path_items": consensus_fast_path,
            "contested_items": contested_count,
            "plurality_tie_items": tie_count,
            "flips_maj_wrong_to_bon_right": flips_gained,
            "flips_maj_right_to_bon_wrong": flips_lost,
            "net_correct_gain_vs_maj": flips_gained - flips_lost,
            "input_tokens_total": verifier_in_tok,
            "output_tokens_total": verifier_out_tok,
            "latency_ms": {
                "mean": round(
                    sum(verifier_latencies) / len(verifier_latencies), 3
                )
                if verifier_latencies
                else 0.0,
                "p50": round(_percentile(verifier_latencies, 0.50), 3),
                "p90": round(_percentile(verifier_latencies, 0.90), 3),
                "max": round(max(verifier_latencies), 3) if verifier_latencies else 0.0,
                "total_s": round(sum(verifier_latencies) / 1000.0, 3),
            },
        },
        "domain_breakdown": domain_breakdown,
        "items": item_results,
    }


def render_markdown_summary(report: Dict[str, Any]) -> str:
    meta = report["metadata"]
    bon = report["bon_summary"]
    vstats = report["verifier_stats"]
    n = int(bon["best_of_n"])

    def _fmt_metric(m: Dict[str, Any]) -> str:
        ci = m["wilson_95_ci_pct"]
        return f"**{m['rate_pct']:.2f}%** (`{m['correct']}/{m['total']}`, 95% CI `[{ci[0]:.2f}%, {ci[1]:.2f}%]`)"

    lines: List[str] = [
        f"# Zero-Decode `/v1/decisions` Best-of-{n} Report — `{meta['test_profile']}`",
        "",
        "## 1. Configuration",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| **Model** | `{report['model']}` |",
        f"| **Profile / Dataset** | `{meta['test_profile']}` (`{meta['dataset']}`, `{bon['items_evaluated']}` items) |",
        f"| **Dataset SHA-256** | `{meta['dataset_sha256'][:16]}...` |",
        f"| **Sampling (`N={n}`)** | `temperature={meta['temperature']}`, `top_p={meta['top_p']}`, `top_k={meta['top_k']}`, `concurrency={meta['fixed_concurrency']}` |",
        f"| **Zero-Decode Verifier** | `decisions_verify={meta['decisions_verify']}`, `always_verify={meta['always_verify']}` |",
        f"| **Wall Time** | `{bon['wall_time_s']:.2f}s` |",
        "",
        f"## 2. Headline Accuracy (`N={n}`)",
        "",
        "| Metric | Score & Wilson 95% CI | Delta vs `pass@1` |",
        "| :--- | :--- | ---: |",
        f"| `pass@1` (Sample #0) | {_fmt_metric(bon['pass_at_1'])} | `—` |",
        f"| `maj@{n}` (Plurality Vote) | {_fmt_metric(bon['maj_at_n'])} | `{bon['deltas_pct_points']['maj_vs_pass1']:+.2f} pp` |",
        f"| **`decisions_bon@{n}`** (`/v1/decisions` Tie-Break) | {_fmt_metric(bon['decisions_bon_at_n'])} | **`{bon['deltas_pct_points']['decisions_bon_vs_pass1']:+.2f} pp`** (`{bon['deltas_pct_points']['decisions_bon_vs_maj']:+.2f} pp` vs `maj@{n}`) |",
        f"| `oracle_pass@{n}` (Upper Bound) | {_fmt_metric(bon['oracle_pass_at_n'])} | `{(bon['oracle_pass_at_n']['rate'] - bon['pass_at_1']['rate']) * 100.0:+.2f} pp` |",
        "",
        "## 3. Zero-Decode `/v1/decisions` Verifier Telemetry",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| **Unanimous Consensus Fast-Path (`0` Verifier Calls)** | `{vstats['consensus_fast_path_items']}` |",
        f"| **Contested Items (`>= 2` Distinct Answers)** | `{vstats['contested_items']}` (exact plurality ties: `{vstats['plurality_tie_items']}`) |",
        f"| **`POST /v1/decisions` Calls** | `{vstats['verifier_calls']}` |",
        f"| **Verifier Input / Output Tokens** | `{vstats['input_tokens_total']:,}` in / **`{vstats['output_tokens_total']}` out** |",
        f"| **Verifier Latency (mean / p50 / p90 / max)** | `{vstats['latency_ms']['mean']:.1f} ms` / `{vstats['latency_ms']['p50']:.1f} ms` / `{vstats['latency_ms']['p90']:.1f} ms` / `{vstats['latency_ms']['max']:.1f} ms` |",
        f"| **Net Accuracy Gain vs `maj@{n}`** | `{vstats['net_correct_gain_vs_maj']:+d}` items (`+{vstats['flips_maj_wrong_to_bon_right']}` rescued / `-{vstats['flips_maj_right_to_bon_wrong']}` regressed) |",
        "",
        "## 4. Domain Breakdown",
        "",
        f"| Domain / Category | Items | `pass@1` | `maj@{n}` | `decisions_bon@{n}` | `oracle_pass@{n}` | `decisions_bon@{n}` 95% CI |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for domain, d in report["domain_breakdown"].items():
        ci = d["decisions_bon_at_n"]["wilson_95_ci_pct"]
        lines.append(
            f"| `{domain}` | `{d['total']}` | "
            f"`{d['pass_at_1']['rate_pct']:.2f}%` | "
            f"`{d['maj_at_n']['rate_pct']:.2f}%` | "
            f"**{d['decisions_bon_at_n']['rate_pct']:.2f}%** | "
            f"`{d['oracle_pass_at_n']['rate_pct']:.2f}%` | "
            f"`[{ci[0]:.2f}%, {ci[1]:.2f}%]` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


async def run_best_of_n_evaluation(cfg: EvalConfig) -> Dict[str, Any]:
    if cfg.best_of_n < 1:
        raise ValueError(f"best_of_n must be >= 1, got {cfg.best_of_n}")
    if cfg.concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {cfg.concurrency}")

    items, dataset_meta = load_dataset_items(
        cfg.profile,
        dataset_path=cfg.dataset_path,
        limit=cfg.limit,
    )
    sem = asyncio.Semaphore(cfg.concurrency)
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    limits = httpx.Limits(
        max_connections=max(32, cfg.concurrency * 2),
        max_keepalive_connections=max(16, cfg.concurrency),
    )
    timeout = httpx.Timeout(cfg.request_timeout, connect=30.0)

    t0 = time.perf_counter()
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        tasks = [
            _evaluate_single_item(client, sem, cfg, headers, item)
            for item in items
        ]
        results = list(await asyncio.gather(*tasks))
    wall_time_s = time.perf_counter() - t0

    return aggregate_evaluation_report(cfg, dataset_meta, results, wall_time_s)


# ─────────────────────────────────────────────────────────────────────────────
# CLI Helpers & Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def auto_detect_model(base_url: str, api_key: str = "") -> str:
    env_model = os.environ.get("FLUX_MODEL_ID", "").strip()
    if env_model:
        return env_model
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = data.get("data", [])
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
    except Exception:
        pass
    return "default"


def resolve_writable_output_path(path_s: str) -> Path:
    p = Path(path_s)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        if os.access(p.parent, os.W_OK):
            return p
    except OSError:
        pass
    fallback = Path("/tmp/flux-results") / p.name
    fallback.parent.mkdir(parents=True, exist_ok=True)
    return fallback


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-decode /v1/decisions Best-of-N accuracy harness for Flux Engine."
    )
    parser.add_argument(
        "profile",
        nargs="?",
        default=None,
        help="Accuracy benchmark profile: gpqa-diamond, mmlu-pro, gsm8k, or all",
    )
    parser.add_argument(
        "--test-profile",
        dest="profile_flag",
        default=None,
        help="Alias for positional profile argument",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("FLUX_BENCH_HOST", "127.0.0.1"),
        help="Server hostname (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        default=os.environ.get("FLUX_PORT", "8899"),
        help="Server port (default: 8899)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Explicit server base URL (overrides --host/--port)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("FLUX_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
        help="Optional Bearer API key",
    )
    parser.add_argument("--model", default=None, help="Target served model ID")
    parser.add_argument(
        "-n",
        "--best-of-n",
        type=int,
        default=4,
        help="Number of independent samples per question (default: 4)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=32,
        help="Maximum concurrent in-flight HTTP requests (default: 32)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p (default: 0.95)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Top-k sampling cutoff (default: 20; 0 to omit)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Per-completion max_tokens budget (default: profile-tuned 8K/12K/32K)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261018,
        help="Base deterministic seed per (item, sample); set -1 to omit",
    )
    parser.add_argument(
        "--decisions-verify",
        dest="decisions_verify",
        action="store_true",
        default=True,
        help="Enable zero-decode POST /v1/decisions tie-breaking on contested items (default: enabled)",
    )
    parser.add_argument(
        "--no-decisions-verify",
        dest="decisions_verify",
        action="store_false",
        help="Disable /v1/decisions verification (compute pass@1 and maj@N only)",
    )
    parser.add_argument(
        "--always-verify",
        action="store_true",
        default=False,
        help="Invoke POST /v1/decisions even when all N traces unanimously agree",
    )
    parser.add_argument(
        "--trace-tail-chars",
        type=int,
        default=600,
        help="Characters from the end of each trace included in <state> (default: 600)",
    )
    parser.add_argument(
        "--verifier-base-weight",
        type=float,
        default=0.25,
        help="Minimum weight on /v1/decisions posterior when Shannon confidence=0 (default: 0.25)",
    )
    parser.add_argument(
        "--verifier-conf-weight",
        type=float,
        default=0.50,
        help="Additional weight scaled by normalized Shannon confidence (default: 0.50)",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Optional explicit path to a JSONL dataset file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate a deterministic stride subset of K items (0 = full dataset)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=900.0,
        help="Per-request HTTP timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (default: /results/accuracy-bon-{profile}.json)",
    )
    parser.add_argument(
        "--markdown-output",
        default=None,
        help="Output Markdown summary path (default: alongside --output with .md suffix)",
    )
    parser.add_argument(
        "--opt-out-host-info",
        dest="opt_out_host",
        action="store_true",
        default=True,
        help="Redact server URL and host filesystem paths in output JSON (default: ON)",
    )
    parser.add_argument(
        "--include-host-info",
        dest="opt_out_host",
        action="store_false",
        help="Retain server URL and dataset path in output JSON",
    )
    parser.add_argument(
        "--opt-out-prompt-logs",
        dest="opt_out_logs",
        action="store_true",
        default=False,
        help="Omit per-sample conclusion excerpts from output JSON",
    )
    parser.add_argument(
        "--include-prompt-logs",
        dest="opt_out_logs",
        action="store_false",
        help="Retain per-sample conclusion excerpts in output JSON",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_profile = args.profile or args.profile_flag or "gpqa-diamond"
    base_url = args.base_url or f"http://{args.host}:{args.port}"
    model = args.model or auto_detect_model(base_url, args.api_key)

    if raw_profile.strip().lower() == "all":
        profiles = ["gsm8k", "mmlu-pro", "gpqa-diamond"]
        offline = (
            os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
            or os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in ("1", "true", "yes")
        )
        if offline:
            try:
                resolve_dataset_file("gpqa-diamond")
            except FileNotFoundError:
                profiles = ["gsm8k", "mmlu-pro"]
                print(
                    "[eval-bon] NOTE: Skipping gpqa-diamond in offline mode because gpqa_diamond.jsonl is not cached.",
                    file=sys.stderr,
                )
    else:
        try:
            profiles = [normalize_profile_name(raw_profile)]
        except ValueError as exc:
            print(f"[eval-bon] ERROR: {exc}", file=sys.stderr)
            return 2

    requested_out = Path(args.output) if args.output else None

    for prof in profiles:
        spec = DATASET_SPECS[prof]
        max_tokens = (
            int(args.max_tokens)
            if args.max_tokens is not None
            else int(spec["default_max_tokens"])
        )
        if requested_out is None:
            raw_json_path = f"/results/accuracy-bon-{prof}.json"
        elif len(profiles) == 1:
            raw_json_path = str(requested_out)
        else:
            stem = requested_out.stem.removesuffix("-all")
            raw_json_path = str(requested_out.with_name(f"{stem}-{prof}.json"))

        out_json = resolve_writable_output_path(raw_json_path)
        if args.markdown_output and len(profiles) == 1:
            out_md = resolve_writable_output_path(str(args.markdown_output))
        else:
            out_md = out_json.with_suffix(".md")

        cfg = EvalConfig(
            base_url=base_url,
            model=model,
            profile=prof,
            best_of_n=args.best_of_n,
            concurrency=args.concurrency,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=max_tokens,
            seed=args.seed,
            decisions_verify=args.decisions_verify,
            always_verify=args.always_verify,
            trace_tail_chars=args.trace_tail_chars,
            verifier_base_weight=args.verifier_base_weight,
            verifier_conf_weight=args.verifier_conf_weight,
            request_timeout=args.request_timeout,
            api_key=args.api_key,
            dataset_path=args.dataset_path if len(profiles) == 1 else None,
            limit=args.limit,
            opt_out_host=args.opt_out_host,
            opt_out_logs=args.opt_out_logs,
        )

        print(
            f"[eval-bon] Running {prof} Best-of-{cfg.best_of_n} "
            f"(concurrency={cfg.concurrency}, T={cfg.temperature}, top_p={cfg.top_p}, "
            f"top_k={cfg.top_k}, decisions_verify={cfg.decisions_verify})...",
            flush=True,
        )
        report = asyncio.run(run_best_of_n_evaluation(cfg))
        md_text = render_markdown_summary(report)

        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        out_md.write_text(md_text, encoding="utf-8")

        bon = report["bon_summary"]
        vstats = report["verifier_stats"]
        n = cfg.best_of_n
        print(
            f"[eval-bon] {prof} complete -> pass@1={bon['pass_at_1']['rate_pct']:.2f}% | "
            f"maj@{n}={bon['maj_at_n']['rate_pct']:.2f}% | "
            f"decisions_bon@{n}={bon['decisions_bon_at_n']['rate_pct']:.2f}% | "
            f"oracle@{n}={bon['oracle_pass_at_n']['rate_pct']:.2f}% | "
            f"verifier_calls={vstats['verifier_calls']} (output_tokens={vstats['output_tokens_total']}) | "
            f"json={out_json} md={out_md}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
