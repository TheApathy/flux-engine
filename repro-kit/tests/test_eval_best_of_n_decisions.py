# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for zero-decode ``/v1/decisions`` Best-of-N accuracy harness and ``lil-bench`` wiring."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest

REPRO_KIT_DIR = Path(__file__).resolve().parents[1]
BON_SCRIPT_PATH = REPRO_KIT_DIR / "scripts" / "eval_best_of_n_decisions.py"
LIL_BENCH_PATH = REPRO_KIT_DIR / "lil-bench"


def _load_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


BON = _load_module("eval_best_of_n_decisions_mod", BON_SCRIPT_PATH)
LIL = _load_module("flux_lil_bench_bon_mod", LIL_BENCH_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Answer Extraction & Canonicalization Tests
# ─────────────────────────────────────────────────────────────────────────────


def test_mc_answer_extraction_handles_boxed_anchors_think_and_option_bounds():
    gpqa_item = {"kind": "mc", "num_options": 4, "expected_answer": "C"}
    mmlu_item = {"kind": "mc", "num_options": 10, "expected_answer": "J"}

    # Closed <think> block with distractor letter inside private reasoning + \boxed{\text{C}}
    ans, vis = BON.extract_candidate_answer(
        "<think>Maybe Answer: B? Let me re-derive... No, it is C.</think>\n"
        "By energy-time uncertainty, the answer is \\boxed{\\text{C}}.",
        gpqa_item,
    )
    assert ans == "C"
    assert "Maybe Answer: B" not in vis

    # Unclosed <think> (truncated mid-thought) must NOT extract reasoning tokens
    ans_trunc, vis_trunc = BON.extract_candidate_answer(
        "<think>I think Answer: C because 2+2=4", gpqa_item
    )
    assert ans_trunc == ""
    assert vis_trunc == ""

    # GPQA only has 4 options (A..D), so option H must be rejected as invalid
    ans_oob, _ = BON.extract_candidate_answer("Answer: H", gpqa_item)
    assert ans_oob == ""

    # MMLU-Pro supports up to 10 options (A..J)
    ans_j1, _ = BON.extract_candidate_answer(
        "Evaluating all ten choices carefully:\nFinal answer: **J**.", mmlu_item
    )
    assert ans_j1 == "J"

    ans_j2, _ = BON.extract_candidate_answer(
        "Therefore we conclude \\boxed{(J)}.", mmlu_item
    )
    assert ans_j2 == "J"


def test_gsm8k_numeric_extraction_and_canonical_equivalence():
    gsm_item = {"kind": "numeric", "expected_answer": "1800", "expected_number": 1800.0}

    for text in (
        "Step 1: 900 * 2 = 1800.\n\\boxed{1{,}800}",
        "Total revenue is $1,800.00\n#### 1,800",
        "<think>scratchpad 9999</think>Answer: $1800.0",
        "She earns 1800",
    ):
        ans, _ = BON.extract_candidate_answer(text, gsm_item)
        assert ans == "1800", f"failed on {text!r}: got {ans!r}"
        assert BON.is_answer_correct(ans, gsm_item)

    frac_item = {"kind": "numeric", "expected_answer": "2.5", "expected_number": 2.5}
    ans_frac, _ = BON.extract_candidate_answer("Result: \\boxed{\\frac{5}{2}}", frac_item)
    assert ans_frac == "2.5"
    assert BON.is_answer_correct(ans_frac, frac_item)


def test_wilson_95_ci_and_posterior_vote_fusion_properties():
    lo0, hi0 = BON.wilson_95_ci(0, 0)
    assert (lo0, hi0) == (0.0, 0.0)

    lo_all, hi_all = BON.wilson_95_ci(198, 198)
    assert 0.97 < lo_all < 1.0
    assert math.isclose(hi_all, 1.0, abs_tol=1e-9)

    # 1) 2-vs-2 tie: always resolved by /v1/decisions posterior
    winner_tie, _, conf_tie, _ = BON.combine_votes_and_decisions_posterior(
        ["B", "C"],
        {"B": 2, "C": 2},
        {"B": 0, "C": 1},
        {"B": 0.42, "C": 0.58},
        None,
    )
    assert winner_tie == "C"
    assert 0.0 < conf_tie < 0.1

    # 2) 2-vs-1-vs-1 split with noisy/uncertain verifier: preserves plurality B
    winner_noisy, _, _, _ = BON.combine_votes_and_decisions_posterior(
        ["B", "C", "D"],
        {"B": 2, "C": 1, "D": 1},
        {"B": 0, "C": 2, "D": 3},
        {"B": 0.30, "C": 0.32, "D": 0.38},
        None,
    )
    assert winner_noisy == "B"

    # 3) 2-vs-1-vs-1 split with confident verifier: rescues minority D
    winner_rescue, _, conf_rescue, _ = BON.combine_votes_and_decisions_posterior(
        ["B", "C", "D"],
        {"B": 2, "C": 1, "D": 1},
        {"B": 0, "C": 2, "D": 3},
        {"B": 0.04, "C": 0.04, "D": 0.92},
        None,
    )
    assert winner_rescue == "D"
    assert conf_rescue > 0.60


def test_offline_pinned_datasets_load_cleanly():
    gsm_items, gsm_meta = BON.load_dataset_items("gsm8k", limit=12)
    assert gsm_meta["items_total_in_file"] == 1319
    assert len(gsm_items) == 12

    mmlu_items, mmlu_meta = BON.load_dataset_items("mmlu-pro", limit=15)
    assert mmlu_meta["items_total_in_file"] == 1000
    assert len(mmlu_items) == 15
    assert all(it["kind"] == "mc" and it["category"] for it in mmlu_items)

    try:
        gpqa_path, _ = BON.resolve_dataset_file("gpqa-diamond")
    except FileNotFoundError:
        gpqa_path = None
    if gpqa_path is not None:
        gpqa_items, gpqa_meta = BON.load_dataset_items("gpqa-diamond")
        assert gpqa_meta["items_total_in_file"] == 198
        assert len(gpqa_items) == 198
        assert {it["category"] for it in gpqa_items} == {"Biology", "Chemistry", "Physics"}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Local Mock HTTP Server (`/v1/chat/completions` + `/v1/decisions`)
# ─────────────────────────────────────────────────────────────────────────────


class MockFluxServer:
    """Thread-safe local HTTP server mocking `/v1/models`, `/v1/chat/completions`, and `/v1/decisions`."""

    def __init__(
        self,
        chat_responder: Callable[[Dict[str, Any], int], Tuple[str, int]],
        decisions_responder: Callable[[Dict[str, Any]], Tuple[Dict[str, float], float]],
        model_id: str = "Qwen4-35B-A3B-NVFP4-mock",
    ) -> None:
        self.chat_responder = chat_responder
        self.decisions_responder = decisions_responder
        self.model_id = model_id
        self.lock = threading.Lock()
        self.chat_requests: List[Dict[str, Any]] = []
        self.decisions_requests: List[Dict[str, Any]] = []
        self._per_prompt_counter: Dict[str, int] = {}

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": outer.model_id, "max_model_len": 131072}],
                        },
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))

                if self.path == "/v1/chat/completions":
                    prompt = req["messages"][-1]["content"]
                    with outer.lock:
                        outer.chat_requests.append(req)
                        call_idx = outer._per_prompt_counter.get(prompt, 0)
                        outer._per_prompt_counter[prompt] = call_idx + 1
                    content, comp_toks = outer.chat_responder(req, call_idx)
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-{call_idx}",
                            "object": "chat.completion",
                            "model": outer.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": content},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 96,
                                "completion_tokens": comp_toks,
                                "total_tokens": 96 + comp_toks,
                            },
                        },
                    )
                    return

                if self.path == "/v1/decisions":
                    # Enforce Flux Engine `ValidatedDecisionRequest` contract!
                    assert isinstance(req.get("state"), str) and req["state"].strip()
                    questions = req.get("questions")
                    assert isinstance(questions, dict) and len(questions) == 1
                    q_name, q_spec = next(iter(questions.items()))
                    assert q_spec["type"] == "choice"
                    assert isinstance(q_spec.get("criteria"), dict) and len(q_spec["criteria"]) >= 1

                    with outer.lock:
                        outer.decisions_requests.append(req)

                    probs, conf = outer.decisions_responder(req)
                    best_key = max(probs.items(), key=lambda kv: kv[1])[0]
                    ans_obj = {
                        q_name: {
                            "type": "choice",
                            "choice": best_key,
                            "probabilities": probs,
                            "confidence": conf,
                        }
                    }
                    self._send_json(
                        200,
                        {
                            "object": "decisions",
                            "model": outer.model_id,
                            "answers": ans_obj,
                            "decisions": ans_obj,
                            "usage": {
                                "input_tokens": 384,
                                "output_tokens": 0,
                            },
                        },
                    )
                    return

                self._send_json(404, {"error": f"unknown route {self.path}"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "MockFluxServer":
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5.0)


def _write_gpqa_fixture(path: Path) -> None:
    rows = [
        {
            "record_id": "rec_phys_consensus",
            "category": "Physics",
            "subdomain": "Quantum Mechanics",
            "question": "Q0_CONSENSUS: Which energy spacing resolves two states?",
            "options": ["10^-4 eV", "10^-11 eV", "10^-8 eV", "10^-9 eV"],
            "answer": "A",
            "answer_index": 0,
        },
        {
            "record_id": "rec_chem_tie2v2",
            "category": "Chemistry",
            "subdomain": "Organic Chemistry",
            "question": "Q1_TIE_2V2: How many carbons are in epoxide product 3?",
            "options": ["9", "10", "11", "12"],
            "answer": "C",
            "answer_index": 2,
        },
        {
            "record_id": "rec_bio_split2v1v1",
            "category": "Biology",
            "subdomain": "Molecular Biology",
            "question": "Q2_SPLIT_2V1V1: Which repair pathway resolves this lesion?",
            "options": ["MMR", "BER", "NHEJ", "NER"],
            "answer": "D",
            "answer_index": 3,
        },
        {
            "record_id": "rec_phys_maj3v1",
            "category": "Physics",
            "subdomain": "Relativity",
            "question": "Q3_MAJ_3V1: What is the Lorentz gamma factor at v=0.6c?",
            "options": ["1.15", "1.25", "1.50", "1.60"],
            "answer": "B",
            "answer_index": 1,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_end_to_end_gpqa_2v2_tiebreak_consensus_fastpath_and_domain_ci():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dataset_file = tmp_dir / "gpqa_mock.jsonl"
        _write_gpqa_fixture(dataset_file)

        # Deterministic per-(question, sample_seed_order) traces:
        # Note: use seed % N ordering or seed offset (`seed = base + idx * 1009 + sample_idx`)
        base_seed = 20261018

        def chat_fn(req: Dict[str, Any], _call_order: int) -> Tuple[str, int]:
            assert req["temperature"] == 1.0
            assert req["top_p"] == 0.95
            assert req["top_k"] == 20
            prompt = req["messages"][-1]["content"]
            seed = int(req["seed"])

            if "Q0_CONSENSUS" in prompt:
                s_idx = seed - (base_seed + 0 * 1009)
                variants = [
                    "<think>check units</think>Therefore \\boxed{A}",
                    "Derivation complete.\nAnswer: A",
                    "Comparing lifetimes gives \\boxed{\\text{A}}.",
                    "Final answer: A",
                ]
                return variants[s_idx % 4], 220

            if "Q1_TIE_2V2" in prompt:
                s_idx = seed - (base_seed + 1 * 1009)
                # Sample 0 -> B (wrong, makes pass@1 and earliest-tiebreak maj@4 FAIL!)
                # Sample 1 -> C (correct)
                # Sample 2 -> B (wrong)
                # Sample 3 -> C (correct)
                long_prefix = "Step-by-step carbon skeleton trace " * 30  # > 1,000 chars
                if s_idx in (0, 2):
                    return (
                        f"{long_prefix}\nForgot Corey-Chaykovsky methylene insertion carbon -> \\boxed{{B}}",
                        410,
                    )
                return (
                    f"{long_prefix}\n9 (cinnamaldehyde) + 1 (MeMgBr) + 1 (ylide epoxidation) = 11 carbons -> \\boxed{{C}}",
                    430,
                )

            if "Q2_SPLIT_2V1V1" in prompt:
                s_idx = seed - (base_seed + 2 * 1009)
                # 2 votes B (wrong), 1 vote C (wrong), 1 vote D (correct)
                answers = ["B", "B", "C", "D"]
                pick = answers[s_idx % 4]
                return f"Pathway analysis yields Answer: {pick}", 310

            if "Q3_MAJ_3V1" in prompt:
                s_idx = seed - (base_seed + 3 * 1009)
                # 3 votes B (correct), 1 vote D (wrong)
                answers = ["B", "B", "B", "D"]
                pick = answers[s_idx % 4]
                return f"1 / sqrt(1 - 0.36) = 1 / 0.8 = 1.25 -> \\boxed{{{pick}}}", 190

            raise AssertionError(f"unexpected prompt {prompt}")

        def decisions_fn(req: Dict[str, Any]) -> Tuple[Dict[str, float], float]:
            state = req["state"]
            criteria = req["questions"]["verify_candidate"]["criteria"]
            # State must include Candidate 1..4 labels and clip >1000-char traces to ~600 chars
            for k in range(1, 5):
                assert f"[Candidate {k} |" in state

            if "Q1_TIE_2V2" in state:
                assert set(criteria.keys()) == {"B", "C"}
                # Verify long trace was compactly summarized rather than dumped verbatim
                assert len(state) < 3400
                probs = {"B": 0.11, "C": 0.89}
                return probs, BON.normalized_shannon_confidence(list(probs.values()))

            if "Q2_SPLIT_2V1V1" in state:
                assert set(criteria.keys()) == {"B", "C", "D"}
                probs = {"B": 0.04, "C": 0.04, "D": 0.92}
                return probs, BON.normalized_shannon_confidence(list(probs.values()))

            if "Q3_MAJ_3V1" in state:
                assert set(criteria.keys()) == {"B", "D"}
                # Deliberately noisy slightly-wrong posterior: 3-vs-1 vote + low confidence must keep B!
                probs = {"B": 0.43, "D": 0.57}
                return probs, BON.normalized_shannon_confidence(list(probs.values()))

            if "Q0_CONSENSUS" in state:
                probs = {"A": 1.0}
                return probs, 1.0

            raise AssertionError(f"unexpected decisions state: {state}")

        out_json = tmp_dir / "gpqa_bon.json"
        out_md = tmp_dir / "gpqa_bon.md"

        with MockFluxServer(chat_fn, decisions_fn) as srv:
            rc = BON.main(
                [
                    "gpqa-diamond",
                    "--base-url",
                    srv.base_url,
                    "--best-of-n",
                    "4",
                    "--concurrency",
                    "8",
                    "--decisions-verify",
                    "--dataset-path",
                    str(dataset_file),
                    "--output",
                    str(out_json),
                    "--markdown-output",
                    str(out_md),
                    "--include-prompt-logs",
                ]
            )
            assert rc == 0
            # 4 items * 4 samples = 16 chat completion calls
            assert len(srv.chat_requests) == 16
            # Item 0 had 4/4 consensus -> 0 verifier calls! Only Items 1, 2, 3 hit /v1/decisions!
            assert len(srv.decisions_requests) == 3

            # Also verify `--always-verify` calls /v1/decisions on all 4 items
            out_always = tmp_dir / "gpqa_always.json"
            rc2 = BON.main(
                [
                    "gpqa-diamond",
                    "--base-url",
                    srv.base_url,
                    "--best-of-n",
                    "4",
                    "--always-verify",
                    "--dataset-path",
                    str(dataset_file),
                    "--output",
                    str(out_always),
                ]
            )
            assert rc2 == 0
            assert len(srv.decisions_requests) == 3 + 4

        report = json.loads(out_json.read_text(encoding="utf-8"))
        md_text = out_md.read_text(encoding="utf-8")

        assert report["model"] == "Qwen4-35B-A3B-NVFP4-mock"
        bon = report["bon_summary"]
        assert bon["pass@1"]["correct"] == 2  # Q0 & Q3
        assert bon["maj@4"]["correct"] == 2  # Q0 & Q3 (Q1 2-vs-2 tie lost, Q2 2-vs-1-vs-1 lost)
        assert bon["decisions_bon@4"]["correct"] == 4  # All 4 right!
        assert bon["oracle_pass@4"]["correct"] == 4

        vstats = report["verifier_stats"]
        assert vstats["consensus_fast_path_items"] == 1
        assert vstats["contested_items"] == 3
        assert vstats["plurality_tie_items"] == 1
        assert vstats["verifier_calls"] == 3
        assert vstats["output_tokens_total"] == 0
        assert vstats["net_correct_gain_vs_maj"] == 2

        domains = report["domain_breakdown"]
        assert set(domains.keys()) == {"Biology", "Chemistry", "Physics"}
        assert domains["Physics"]["decisions_bon_at_n"]["correct"] == 2
        assert domains["Chemistry"]["decisions_bon_at_n"]["correct"] == 1
        assert domains["Biology"]["decisions_bon_at_n"]["correct"] == 1

        assert "decisions_bon@4" in md_text
        assert "`Physics`" in md_text
        assert "`Chemistry`" in md_text
        assert "`Biology`" in md_text


# ─────────────────────────────────────────────────────────────────────────────
# 3. `repro-kit/lil-bench accuracy --best-of-n <N> --decisions-verify` CLI Tests
# ─────────────────────────────────────────────────────────────────────────────


def test_lil_bench_accuracy_cli_integration_with_mock_server():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        gsm_dataset = tmp_dir / "gsm8k_mini.jsonl"
        rows = [
            {
                "question": "GSM_CONSENSUS: Janet sells 9 duck eggs at $2 each. How much does she make?",
                "answer": "9 * 2 = 18\n#### 18",
            },
            {
                "question": "GSM_TIE: A store has 24 apples and sells half, then gets 6 more. How many now?",
                "answer": "24 / 2 = 12; 12 + 6 = 18\n#### 18",
            },
        ]
        gsm_dataset.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        base_seed = 20261018

        def chat_fn(req: Dict[str, Any], _idx: int) -> Tuple[str, int]:
            prompt = req["messages"][-1]["content"]
            seed = int(req["seed"])
            if "GSM_CONSENSUS" in prompt:
                s_idx = seed - (base_seed + 0 * 1009)
                # Mix "$18.00", "\boxed{18}", "18" -> all canonicalize to "18" (0 verifier calls!)
                forms = ["$18.00", "\\boxed{18}", "Answer: 18.0", "#### 18"]
                return forms[s_idx % 4], 120
            s_idx = seed - (base_seed + 1 * 1009)
            # 2-vs-2 tie: samples 0 & 2 say wrong "12", samples 1 & 3 say right "18"
            if s_idx in (0, 2):
                return "24 / 2 = 12. Forgot to add 6.\n\\boxed{12}", 140
            return "24 / 2 = 12, plus 6 more = 18.\n\\boxed{18}", 150

        def decisions_fn(req: Dict[str, Any]) -> Tuple[Dict[str, float], float]:
            criteria = req["questions"]["verify_candidate"]["criteria"]
            assert set(criteria.keys()) == {"12", "18"}
            probs = {"12": 0.08, "18": 0.92}
            return probs, BON.normalized_shannon_confidence(list(probs.values()))

        out_json = tmp_dir / "lil_gsm_bon.json"
        with MockFluxServer(chat_fn, decisions_fn) as srv:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(LIL_BENCH_PATH),
                    "accuracy",
                    "gsm8k",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(srv.port),
                    "--best-of-n",
                    "4",
                    "--decisions-verify",
                    "--dataset-path",
                    str(gsm_dataset),
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
            assert len(srv.chat_requests) == 8
            assert len(srv.decisions_requests) == 1

        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["bon_summary"]["pass@1"]["correct"] == 1
        assert report["bon_summary"]["maj@4"]["correct"] == 1
        assert report["bon_summary"]["decisions_bon@4"]["correct"] == 2
        assert report["selected_summary"]["correct"] == 2
        assert (tmp_dir / "lil_gsm_bon.md").is_file()


def test_lil_bench_accuracy_flag_routing_preserves_legacy_and_wires_bon():
    captured: List[List[str]] = []
    orig_argv = sys.argv
    orig_run = LIL.run_lil_cmd
    orig_ctx = LIL._server_context_len
    try:
        LIL._server_context_len = lambda host, port: 65536
        LIL.run_lil_cmd = lambda cmd, out_p, opts: captured.append(cmd) or 0

        with tempfile.TemporaryDirectory() as tmp:
            # 1. With --best-of-n 4 --decisions-verify -> routes to eval_best_of_n_decisions.py
            sys.argv = [
                "lil-bench",
                "accuracy",
                "gpqa-diamond",
                "--best-of-n",
                "4",
                "--decisions-verify",
                "--model",
                "Qwen4-35B-A3B",
                "--output",
                str(Path(tmp) / "bon.json"),
            ]
            assert LIL.main() == 0

            # 2. Without BoN flags -> routes to legacy llm_decode_bench.py unchanged
            sys.argv = [
                "lil-bench",
                "accuracy",
                "gpqa-diamond",
                "--model",
                "Qwen4-35B-A3B",
                "--output",
                str(Path(tmp) / "plain.json"),
            ]
            assert LIL.main() == 0
    finally:
        sys.argv = orig_argv
        LIL.run_lil_cmd = orig_run
        LIL._server_context_len = orig_ctx

    assert len(captured) == 2
    bon_cmd, plain_cmd = captured
    assert Path(bon_cmd[1]).name == "eval_best_of_n_decisions.py"
    assert bon_cmd[2] == "gpqa-diamond"
    assert bon_cmd[bon_cmd.index("--best-of-n") + 1] == "4"
    assert bon_cmd[bon_cmd.index("--concurrency") + 1] == "32"
    assert bon_cmd[bon_cmd.index("--temperature") + 1] == "1.0"
    assert bon_cmd[bon_cmd.index("--top-p") + 1] == "0.95"
    assert bon_cmd[bon_cmd.index("--top-k") + 1] == "20"
    assert bon_cmd[bon_cmd.index("--max-tokens") + 1] == "32768"
    assert "--decisions-verify" in bon_cmd

    assert Path(plain_cmd[1]).name == "llm_decode_bench.py"
    assert plain_cmd[plain_cmd.index("--test-profile") + 1] == "gpqa-diamond"
    assert plain_cmd[plain_cmd.index("--profile-concurrency") + 1] == "1"


def test_mmlu_pro_10_option_four_way_split_and_lil_bench_card_compatibility():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        mmlu_dataset = tmp_dir / "mmlu_pro_mini.jsonl"
        ten_opts = [f"Choice {i}" for i in range(10)]
        rows = [
            {
                "question_id": 101,
                "category": "computer science",
                "question": "MMLU_4WAY: Which asymptotic bound holds?",
                "options": ten_opts,
                "answer": "I",
                "answer_index": 8,
            },
            {
                "question_id": 102,
                "category": "law",
                "question": "MMLU_CONS: Which doctrine applies?",
                "options": ten_opts,
                "answer": "G",
                "answer_index": 6,
            },
        ]
        mmlu_dataset.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        base_seed = 20261018

        def chat_fn(req: Dict[str, Any], _idx: int) -> Tuple[str, int]:
            prompt = req["messages"][-1]["content"]
            seed = int(req["seed"])
            if "MMLU_4WAY" in prompt:
                s_idx = seed - (base_seed + 0 * 1009)
                # 1-vs-1-vs-1-vs-1 4-way split across options F, H, I, J
                picks = ["F", "H", "J", "I"]
                return f"Detailed complexity analysis -> Answer: {picks[s_idx % 4]}", 260
            return "Clear precedent -> \\boxed{G}", 180

        def decisions_fn(req: Dict[str, Any]) -> Tuple[Dict[str, float], float]:
            criteria = req["questions"]["verify_candidate"]["criteria"]
            assert set(criteria.keys()) == {"F", "H", "J", "I"}
            probs = {"F": 0.05, "H": 0.05, "J": 0.10, "I": 0.80}
            return probs, BON.normalized_shannon_confidence(list(probs.values()))

        out_json = tmp_dir / "mmlu_bon.json"
        with MockFluxServer(chat_fn, decisions_fn) as srv:
            assert (
                BON.main(
                    [
                        "mmlu-pro",
                        "--base-url",
                        srv.base_url,
                        "--best-of-n",
                        "4",
                        "--dataset-path",
                        str(mmlu_dataset),
                        "--output",
                        str(out_json),
                    ]
                )
                == 0
            )
            assert len(srv.decisions_requests) == 1

            # Verify --no-decisions-verify makes 0 verifier calls and falls back to maj@4
            out_nover = tmp_dir / "mmlu_nover.json"
            assert (
                BON.main(
                    [
                        "mmlu-pro",
                        "--base-url",
                        srv.base_url,
                        "--best-of-n",
                        "4",
                        "--no-decisions-verify",
                        "--dataset-path",
                        str(mmlu_dataset),
                        "--output",
                        str(out_nover),
                    ]
                )
                == 0
            )
            assert len(srv.decisions_requests) == 1

        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert set(report["domain_breakdown"].keys()) == {"computer science", "law"}
        assert report["bon_summary"]["maj@4"]["correct"] == 1
        assert report["bon_summary"]["decisions_bon@4"]["correct"] == 2

        nover_report = json.loads(out_nover.read_text(encoding="utf-8"))
        assert nover_report["verifier_stats"]["verifier_calls"] == 0
        assert nover_report["bon_summary"]["decisions_bon@4"]["correct"] == 1

        # Verify `lil-bench card` can render the BoN JSON artifact cleanly
        cards = LIL.generate_cards(tmp_dir / "card", [out_json], {"host": True}, title_override="")
        assert Path(cards["svg"]).is_file()
        assert "100.00%" in Path(cards["markdown"]).read_text(encoding="utf-8")

