// SPDX-License-Identifier: AGPL-3.0-only

//! GPU-free unit tests for the `ATLAS_THINK_SPEC` accept filter.
//!
//! The walk is exercised end-to-end without a device: BF16 logit rows are
//! fabricated on the host and served through the `fetch_row` closure, and
//! the `ActiveSeq` under test uses a blocking sink + disabled SSM ring so
//! `emit_token` runs its full bookkeeping with no model. Global
//! `OnceLock` state (watchdog params, think-efficiency config) is never
//! set by any test in this crate, so every test sees the inert defaults
//! (`confidence_early_stop=true`, wave off) — the same state a pre-boot
//! caller sees.

use super::super::*;
use super::super::{
    VerifyLogitsFormat, advance_content_grammar, apply_speculative_fuzzy_stop,
    batched_dflash_content_raw_argmax_eligible, commit_chatml_role_boundary,
    content_policy_required, dflash_content_accept, fuzzy_repetition_outside_tool,
    tree_content_raw_argmax_eligible, update_tool_body_phase,
};
use super::{ThinkSpecCtx, dflash_thinking_accept, fast_path_seq_eligible, position_fast_path_ok};
use crate::grammar::{GrammarEngine, GrammarState};
use spark_model::traits::SequenceState;
use std::time::Duration;

// Tiny test vocabulary (10 ids). Content ids: 0, 1, 9.
const SUPPRESS: u32 = 2;
const FENCE: u32 = 3;
const THINK_START: u32 = 4;
const THINK_END: u32 = 5;
const TC_START: u32 = 6;
const EOS: u32 = 7;
const TC_END: u32 = 8;
const VOCAB: usize = 10;

fn seq_state() -> SequenceState {
    SequenceState {
        tokens: Vec::new(),
        block_table: Vec::new(),
        seq_len: 0,
        qwen4_qsa_required: false,
        layer_states: Vec::new(),
        rotary_positions: spark_model::traits::RotaryPositions::identity(),
        proposer_state: None,
        proposer_state_alt: None,
        slot_idx: 0,
        marconi_skip_to: 0,
        session_hash: 0,
        cache_salt: 0,
        vision_cache_salt_applied: false,
        collect_prompt_logprobs: false,
        collect_prompt_top_logprobs: 0,
        prompt_logprobs: Vec::new(),
        verify_frame: None,
        chunked_prefill_meta: None,
        qwen4_prefill_lineage: spark_model::traits::Qwen4PrefillLineage::Unset,
        cached_prefix_tokens: 0,
        kv_valid_tokens: 0,
        prompt_len: 0,
        disk_block_ids: Vec::new(),
        mtp_lastk_host_buf: Vec::new(),
        mtp_lastk_host_filled: 0,
        mtp_lastk_end_abs: 0,
        disk_last_offloaded_per_layer: Vec::new(),
    }
}

/// An `ActiveSeq` mid-`<think>`, greedy, neutral penalties (fast-path
/// eligible), blocking sink, disabled SSM ring.
fn think_seq() -> ActiveSeq {
    ActiveSeq {
        stop_cause: None,
        defer_emit: Default::default(),
        seq: seq_state(),
        session_hash: 0,
        prompt_prefix_hash: 0,
        prefix_hash: 0,
        record_state: super::continuation::RecordState::Live,
        reset_proof: None,
        last_token: 0,
        output_tokens: Vec::new(),
        max_output_tokens: 1000,
        remaining: 1000,
        min_tokens: 0,
        eos_tokens: vec![EOS],
        ignore_eos: false,
        finished: false,
        sink: ResponseSink::Blocking(None),
        intervention_ledger: None,
        cancel_flag: None,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 0.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        repetition_penalty_window: 0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        lz_penalty: 0.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 3,
        dry_sequence_breakers: Vec::new(),
        logit_bias: Vec::new(),
        inside_thinking: true,
        enable_thinking: true,
        thinking_budget: None,
        spontaneous_think_budget: 512,
        thinking_tokens: 5,
        force_end_thinking: false,
        consecutive_confident: 0,
        in_code_fence: false,
        think_end_token: Some(THINK_END),
        think_start_token: Some(THINK_START),
        think_ended: false,
        think_just_ended: false,
        think_skip_count: 0,
        post_think_gate_steps: 0,
        tool_call_end_token: Some(TC_END),
        require_tool_call: false,
        tool_call_start_token: Some(TC_START),
        tool_call_opened: false,
        inside_tool_body: false,
        suppress_tool_call: false,
        disable_mtp: false,
        content_started: false,
        content_tokens: 0,
        prose_tokens_since_last_tool: 0,
        think_watchdog_fires: 0,
        rollback_count: 0,
        ssm_rollback_ring: SsmDecodeRing::new(0),
        grammar_state: None,
        pending_drafts: Vec::new(),
        draft_origin: DraftOrigin::default(),
        last_verify_accepted: 0,
        self_context: Default::default(),
        pending_tree_payload: None,
        pending_dflash_sampled_proposal: None,
        last_token_time: Instant::now(),
        request_start: Instant::now(),
        decode_start: Instant::now(),
        seed: None,
        top_logprobs: None,
        logprobs_data: Vec::new(),
        timeout_at: None,
        decode_timeout_at: None,
        stall_mark: StallMark::default(),
        adaptive: crate::adaptive_sampler::AdaptiveSamplingState::new(0.0),
        cached_prompt_tokens: 0,
        difficulty_probe: Default::default(),
        think_nudge: None,
        budget_nudge: None,
        channel_close: Default::default(),
    }
}

fn ctx(suppress: &[u32]) -> ThinkSpecCtx<'_> {
    ThinkSpecCtx {
        enabled: true,
        code_fence_token: Some(FENCE),
        reflection_suppress_ids: suppress,
        adaptive_sampling: false,
        honor_eos_inside_thinking: Some(false),
    }
}

#[test]
fn speculative_thinking_honors_absolute_output_cap() {
    let mut a = think_seq();
    a.max_output_tokens = 3;
    a.remaining = 100;

    emit_token(&mut a, 9, None);
    assert!(!a.finished);
    emit_token(&mut a, 9, None);
    assert!(!a.finished);
    emit_token(&mut a, 9, None);

    assert!(a.finished);
    assert_eq!(a.output_tokens.len(), 3);
    assert_eq!(a.remaining, 100, "thinking remains free inside hard cap");
}

/// Encode f32 logits as little-endian BF16 bytes (truncation — test
/// values are chosen to be exactly representable).
fn bf16_row(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn fp32_row(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A `[VOCAB]` row whose argmax is `top` (logit 8.0) over a -8.0 floor,
/// with optional per-id overrides.
fn row_with(top: u32, overrides: &[(u32, f32)]) -> Vec<u8> {
    let mut v = vec![-8.0f32; VOCAB];
    v[top as usize] = 8.0;
    for &(id, l) in overrides {
        v[id as usize] = l;
    }
    bf16_row(&v)
}

fn no_rows(_i: usize, _buf: &mut Vec<u8>) -> bool {
    panic!("fast path must not fetch logits rows");
}

/// Fill-buffer adapter over a slice of fabricated rows.
fn serve_rows(rows: &[Vec<u8>]) -> impl FnMut(usize, &mut Vec<u8>) -> bool + '_ {
    move |i, buf| {
        buf.clear();
        buf.extend_from_slice(&rows[i]);
        true
    }
}

fn no_snapshot(_a: &mut ActiveSeq) {}

fn json_grammar_after_empty_object() -> GrammarState {
    let mut vocab: Vec<String> = (0u8..128).map(|byte| String::from(byte as char)).collect();
    vocab.push("<tool_call>".to_string());
    vocab.push("</tool_call>".to_string());
    vocab.push("<eos>".to_string());
    let mut engine = GrammarEngine::new(&vocab, &[130]).unwrap();
    let compiled = engine.compile_json_grammar().unwrap();
    let mut state = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    assert!(state.accept_token(b'{' as u32));
    assert!(state.accept_token(b'}' as u32));
    assert!(!state.is_terminated());
    state
}

fn looping_hermes_grammar_before_close() -> (GrammarState, Vec<u32>) {
    let mut vocab: Vec<String> = (0u8..128).map(|byte| String::from(byte as char)).collect();
    vocab.push("<tool_call>".to_string());
    vocab.push("</tool_call>".to_string());
    vocab.push("<eos>".to_string());
    let tools =
        serde_json::from_value::<Vec<crate::tool_parser::ToolDefinition>>(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {}}
            }
        }]))
        .unwrap();
    let mut engine = GrammarEngine::new(&vocab, &[130]).unwrap();
    let compiled = engine
        .compile_hermes_tool_grammar(&tools, true, false)
        .unwrap();
    let mut state = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    let prefix: Vec<u32> = std::iter::once(128)
        .chain(r#"{"name":"ping","arguments":{}}"#.bytes().map(u32::from))
        .collect();
    for &token in &prefix {
        state.fill_bitmask();
        assert!(state.is_token_allowed(token));
        assert!(state.accept_token(token));
    }
    (state, prefix)
}

#[test]
fn speculative_tool_close_stops_on_terminal_grammar() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.grammar_state = Some(json_grammar_after_empty_object());
    a.tool_call_end_token = Some(130);

    emit_token(&mut a, 130, None);

    assert!(a.finished);
    assert_eq!(a.output_tokens, vec![130]);
    assert!(a.grammar_state.as_ref().unwrap().is_terminated());
}

#[test]
fn fixed_verifier_emit_stops_on_legacy_tool_close() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.inside_tool_body = true;
    a.think_ended = true;

    emit_token(&mut a, TC_END, None);

    assert!(a.finished);
    assert_eq!(a.output_tokens, vec![TC_END]);
    assert!(!a.inside_tool_body);
}

#[test]
fn speculative_tool_close_keeps_nonterminal_multicall_grammar_open() {
    const OPEN: u32 = 128;
    const CLOSE: u32 = 129;
    const STOP: u32 = 130;
    let (mut grammar, mut expected) = looping_hermes_grammar_before_close();
    grammar.fill_bitmask();
    assert!(grammar.is_token_allowed(CLOSE));
    assert!(!grammar.only_stop_tokens_remain());

    let mut a = think_seq();
    a.inside_thinking = false;
    a.inside_tool_body = true;
    a.think_ended = true;
    a.eos_tokens = vec![STOP];
    a.tool_call_start_token = Some(OPEN);
    a.tool_call_end_token = Some(CLOSE);
    a.output_tokens = expected.clone();
    a.grammar_state = Some(grammar);

    emit_token(&mut a, CLOSE, None);
    expected.push(CLOSE);

    assert!(!a.finished);
    assert_eq!(a.output_tokens, expected);
    let grammar = a.grammar_state.as_mut().unwrap();
    assert!(!grammar.is_terminated());
    assert!(!grammar.only_stop_tokens_remain());
    grammar.fill_bitmask();
    assert!(grammar.is_token_allowed(STOP));
    assert!(grammar.is_token_allowed(OPEN));
    assert!(grammar.is_token_allowed(b'a' as u32));
    assert!(!a.inside_tool_body);
    assert!(!a.think_ended, "multi-call close must permit re-thinking");

    emit_token(&mut a, OPEN, None);
    expected.push(OPEN);
    assert!(!a.finished);
    assert!(a.inside_tool_body);
    assert_eq!(a.output_tokens, expected);
}

#[test]
fn generic_policy_walk_stops_at_one_legacy_tool_close() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.inside_tool_body = true;
    let rows = [row_with(TC_END, &[]), row_with(1, &[])];

    let out = dflash_content_accept(
        &mut a,
        &[TC_END],
        &[TC_END, 1],
        &ctx(&[]),
        VerifyLogitsFormat::Bf16,
        VOCAB,
        serve_rows(&rows),
    );

    assert_eq!(out.num_accepted, 1);
    assert!(out.bonus.is_none());
    assert!(a.finished);
    assert_eq!(a.output_tokens, vec![TC_END]);
}

#[test]
fn content_grammar_close_is_advanced_exactly_once() {
    let mut vocab: Vec<String> = (0u8..128).map(|byte| String::from(byte as char)).collect();
    vocab.push("<tool_call>".to_string());
    vocab.push("</tool_call>".to_string());
    vocab.push("<eos>".to_string());
    let mut engine = GrammarEngine::new(&vocab, &[130]).unwrap();
    let compiled = engine.compile_json_grammar().unwrap();
    let mut state = GrammarState::new(&compiled, engine.vocab_size()).unwrap();
    assert!(state.accept_token(b'{' as u32));

    let mut a = think_seq();
    a.inside_thinking = false;
    a.tool_call_end_token = Some(b'}' as u32);
    a.grammar_state = Some(state);
    advance_content_grammar(&mut a, b'}' as u32);

    let state = a.grammar_state.as_mut().unwrap();
    assert!(state.fill_bitmask());
    assert!(state.is_token_allowed(130));
    assert!(
        !state.is_terminated(),
        "close token must not consume EOS too"
    );
}

#[test]
fn tool_body_phase_is_symmetric_for_serial_and_speculative_callers() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.prose_tokens_since_last_tool = 17;

    update_tool_body_phase(&mut a, TC_START);
    assert!(a.inside_tool_body);
    assert_eq!(a.prose_tokens_since_last_tool, 0);
    update_tool_body_phase(&mut a, 9);
    assert!(a.inside_tool_body);
    update_tool_body_phase(&mut a, TC_END);
    assert!(!a.inside_tool_body);
}

#[test]
fn speculative_real_content_resets_stray_think_end_run() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.think_skip_count = 49;

    emit_token(&mut a, 9, None);

    assert_eq!(a.think_skip_count, 0);
    assert!(!a.finished);
    assert_eq!(a.output_tokens, vec![9]);
}

#[test]
fn speculative_emit_applies_expired_request_deadline() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.timeout_at = Some(Instant::now() - Duration::from_millis(1));

    emit_token(&mut a, 9, None);

    assert!(a.finished);
    assert_eq!(a.output_tokens, vec![9]);
}

#[test]
fn speculative_fuzzy_repeat_stops_outside_but_not_inside_tool_body() {
    let pattern: Vec<u32> = (20..50).collect();
    let repeated: Vec<u32> = pattern.iter().copied().cycle().take(90).collect();

    let mut outside = think_seq();
    outside.inside_thinking = false;
    outside.output_tokens = repeated.clone();
    assert!(fuzzy_repetition_outside_tool(&outside).is_some());
    assert!(apply_speculative_fuzzy_stop(&mut outside));
    assert!(outside.finished);

    let mut inside = think_seq();
    inside.inside_thinking = false;
    inside.output_tokens.push(TC_START);
    inside.output_tokens.extend(repeated);
    assert!(fuzzy_repetition_outside_tool(&inside).is_none());
    assert!(!apply_speculative_fuzzy_stop(&mut inside));
    assert!(!inside.finished);
}

#[test]
fn content_policy_fp32_rows_apply_plain_sampler_bias() {
    let mut a = think_seq();
    a.inside_thinking = false;
    // The raw target argmax and draft are token 1. Plain serving applies this
    // request's logit bias first, making token 0 the true target token.
    a.logit_bias = vec![(0, 20.0)];
    let rows = [fp32_row(&[
        -8.0, 8.0, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0,
    ])];

    let out = dflash_content_accept(
        &mut a,
        &[1],
        &[1],
        &ctx(&[]),
        VerifyLogitsFormat::Fp32,
        VOCAB,
        serve_rows(&rows),
    );

    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(0));
    assert_eq!(a.output_tokens, vec![0]);
    assert_eq!(a.last_token, 0);
}

#[test]
fn post_think_unmasked_verified_argmax_skips_host_row_fetch() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;

    let out = dflash_content_accept(
        &mut a,
        &[],
        &[1],
        &ctx(&[]),
        VerifyLogitsFormat::Bf16,
        VOCAB,
        no_rows,
    );

    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(1));
    assert_eq!(a.output_tokens, vec![1]);
    assert_eq!(a.last_token, 1);
}

#[test]
fn post_think_masked_verified_argmax_fetches_row_and_uses_first_unmasked_tie() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    let rows = [row_with(THINK_END, &[(1, 7.0), (9, 7.0)])];
    let mut fetches = 0usize;

    let out = dflash_content_accept(
        &mut a,
        &[],
        &[THINK_END],
        &ctx(&[]),
        VerifyLogitsFormat::Bf16,
        VOCAB,
        |i, buf| {
            fetches += 1;
            buf.clear();
            buf.extend_from_slice(&rows[i]);
            true
        },
    );

    assert_eq!(fetches, 1);
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(1));
    assert_eq!(a.output_tokens, vec![1]);
    assert_eq!(a.last_token, 1);
}

#[test]
fn post_think_out_of_vocab_verified_argmax_fails_closed_without_fetch() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;

    let out = dflash_content_accept(
        &mut a,
        &[],
        &[VOCAB as u32],
        &ctx(&[]),
        VerifyLogitsFormat::Bf16,
        VOCAB,
        no_rows,
    );

    assert_eq!(out.num_accepted, 0);
    assert!(out.bonus.is_none());
    assert!(a.finished);
    assert!(a.output_tokens.is_empty());
}

#[test]
fn content_policy_malformed_row_fails_closed() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    let out = dflash_content_accept(
        &mut a,
        &[1],
        &[1],
        &ctx(&[]),
        VerifyLogitsFormat::Fp32,
        VOCAB,
        |_, buf| {
            buf.extend_from_slice(&[0, 1, 2]);
            true
        },
    );

    assert_eq!(out.num_accepted, 0);
    assert!(out.bonus.is_none());
    assert!(a.finished);
    assert!(a.output_tokens.is_empty());
}

#[test]
fn post_think_content_policy_d2h_failure_fails_closed() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;

    let out = dflash_content_accept(
        &mut a,
        &[1],
        &[1],
        &ctx(&[]),
        VerifyLogitsFormat::Fp32,
        VOCAB,
        |_, _| false,
    );

    assert_eq!(out.num_accepted, 0);
    assert!(out.bonus.is_none());
    assert!(a.finished);
    assert!(a.output_tokens.is_empty());
}

#[test]
fn ordinary_post_think_answer_may_stop_immediately() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.thinking_tokens = 0;
    a.output_tokens = vec![1];
    let remaining = a.remaining;

    emit_token(&mut a, EOS, None);

    assert_eq!(a.output_tokens, vec![1, EOS]);
    assert!(a.finished, "ordinary answers must honor their first EOS");
    assert_eq!(a.remaining, remaining - 1);
    assert_eq!(a.content_tokens, 1);
}

#[test]
fn required_tool_call_still_suppresses_post_think_eos() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.require_tool_call = true;
    a.output_tokens = vec![1];

    emit_token(&mut a, EOS, None);

    assert_eq!(a.output_tokens, vec![1], "suppressed EOS is discarded");
    assert!(!a.finished, "required tool calls must remain protected");
}

#[test]
fn chatml_role_boundary_overrides_post_think_and_tool_eos_guards() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.require_tool_call = true;
    a.min_tokens = 16;
    a.grammar_state = Some(json_grammar_after_empty_object());

    assert!(eos_is_suppressed(&a, 1));
    assert!(commit_chatml_role_boundary(&mut a, EOS, Some(EOS), &None));
    assert!(a.finished);
    assert_eq!(a.output_tokens, vec![EOS]);
    assert!(
        !a.grammar_state.as_ref().unwrap().is_terminated(),
        "hard stop must precede grammar advance"
    );

    let mut thinking = think_seq();
    assert!(!commit_chatml_role_boundary(
        &mut thinking,
        EOS,
        Some(EOS),
        &None
    ));
    assert!(!thinking.finished);
    assert!(thinking.output_tokens.is_empty());
}

// ── Pure gate tests ─────────────────────────────────────────────────────────

#[test]
fn seq_eligibility_requires_greedy_and_neutral_penalties() {
    let a = think_seq();
    assert!(fast_path_seq_eligible(&a));
    let mut t = think_seq();
    t.temperature = 0.7;
    assert!(!fast_path_seq_eligible(&t));
    let mut r = think_seq();
    r.repetition_penalty = 1.1;
    assert!(!fast_path_seq_eligible(&r));
    let mut b = think_seq();
    b.logit_bias = vec![(1, 2.0)];
    assert!(!fast_path_seq_eligible(&b));
    let mut l = think_seq();
    l.top_logprobs = Some(4);
    assert!(!fast_path_seq_eligible(&l));
}

#[test]
fn post_think_tree_policy_routes_to_flat_generic_walk() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.thinking_tokens = 0;
    assert!(content_policy_required(&a, &ctx(&[])));
    assert!(!tree_content_raw_argmax_eligible(&a, &ctx(&[])));

    // The flat generic walker supports FP32 rows and applies the same
    // post-think tag mask as serial serving. A raw forbidden <think> argmax
    // must therefore become content rather than being committed.
    let mut logits = vec![-8.0f32; VOCAB];
    logits[THINK_START as usize] = 8.0;
    logits[1] = 7.0;
    let rows = [fp32_row(&logits)];
    let out = dflash_content_accept(
        &mut a,
        &[THINK_START],
        &[THINK_START],
        &ctx(&[]),
        VerifyLogitsFormat::Fp32,
        VOCAB,
        serve_rows(&rows),
    );

    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(1));
    assert_eq!(a.output_tokens, vec![1]);
    assert_eq!(a.last_token, 1);
}

#[test]
fn tree_policy_stays_closed_for_branch_dependent_interventions() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.output_tokens.resize(16, 1);

    a.think_just_ended = true;
    assert!(!tree_content_raw_argmax_eligible(&a, &ctx(&[])));
    a.think_just_ended = false;
    a.require_tool_call = true;
    assert!(!tree_content_raw_argmax_eligible(&a, &ctx(&[])));
    a.require_tool_call = false;
    a.min_tokens = 32;
    assert!(!tree_content_raw_argmax_eligible(&a, &ctx(&[])));
}

#[test]
fn batched_dflash_eligibility_allows_post_think_bf16_and_gates_policies() {
    let mut a = think_seq();
    a.inside_thinking = false;
    a.think_ended = true;
    a.think_just_ended = false;
    a.output_tokens.resize(16, 1);

    // Post-thinking (--disable-thinking / after </think>) neutral greedy is
    // eligible on BF16 logits because step_verify_dflash_batched runs
    // dflash_think_mask_verified_at_row on the resident BF16 logits slab.
    assert!(batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
    // FP32 logits cannot run the BF16 think-mask row scan, so stay fail-closed.
    assert!(!batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        true
    ));
    // Non-post-thinking neutral greedy is allowed on both BF16 and FP32.
    a.think_ended = false;
    assert!(batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        true
    ));
    // Any active intervention closes the batched path.
    a.think_ended = true;
    a.inside_thinking = true;
    assert!(!batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
    a.inside_thinking = false;
    a.think_just_ended = true;
    // Without require_tool_call, think_just_ended is a no-op for content
    // sampling and clears itself on the next emitted token.
    assert!(batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
    a.require_tool_call = true;
    assert!(!batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
    a.require_tool_call = false;
    a.think_just_ended = false;
    a.temperature = 0.6;
    assert!(!batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
    a.temperature = 0.0;
    a.require_tool_call = true;
    assert!(!batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
    a.require_tool_call = false;
    a.min_tokens = 32;
    assert!(!batched_dflash_content_raw_argmax_eligible(
        &a,
        &ctx(&[]),
        false
    ));
}

#[test]
fn position_gate_slow_paths_sensitive_argmaxes() {
    let sup = [SUPPRESS];
    assert!(position_fast_path_ok(
        1,
        &sup,
        Some(TC_START),
        false,
        false,
        false
    ));
    assert!(!position_fast_path_ok(
        SUPPRESS,
        &sup,
        Some(TC_START),
        false,
        false,
        false
    ));
    assert!(!position_fast_path_ok(
        TC_START,
        &sup,
        Some(TC_START),
        false,
        false,
        false
    ));
    assert!(!position_fast_path_ok(
        1,
        &sup,
        Some(TC_START),
        true,
        false,
        false
    )); // wave
    assert!(!position_fast_path_ok(
        1,
        &sup,
        Some(TC_START),
        false,
        true,
        false
    )); // F2 window
    assert!(!position_fast_path_ok(
        1,
        &sup,
        Some(TC_START),
        false,
        false,
        true
    )); // qualification receipt
}

// ── Fast path ───────────────────────────────────────────────────────────────

#[test]
fn fast_path_accepts_matching_drafts_without_d2h() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    let drafts = [1, 0, 9];
    let verified = [1, 0, 9, 1]; // bonus row predicts 1
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 3);
    assert_eq!(out.bonus, Some(1));
    assert_eq!(a.output_tokens, vec![1, 0, 9, 1]);
    assert_eq!(a.last_token, 1);
    assert_eq!(a.thinking_tokens, 5 + 4);
    assert!(a.inside_thinking && !a.finished);
}

#[test]
fn fast_path_truncates_at_divergence() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    let drafts = [1, 0, 9];
    let verified = [1, 9, 0, 1]; // target at slot 1 is 9, draft said 0
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 1);
    assert_eq!(out.bonus, Some(9));
    assert_eq!(a.output_tokens, vec![1, 9]);
    assert_eq!(a.last_token, 9);
}

/// The fast path commits the raw verify argmax (device reduction, FIRST id of
/// an exact BF16 tie wins); the slow path re-derives the token through the
/// host sampler. Both must commit the same token on an exact tie, or greedy
/// thinking forks from plain decode (measured on Qwen3.8-27B: " to" and
/// " answer" tied at -0.7212).
#[test]
fn fast_and_slow_paths_agree_on_an_exact_tie() {
    let sup = [SUPPRESS];
    let tie = [row_with(1, &[(9, 8.0)])]; // ids 1 and 9 tied at 8.0
    let verified = [1, 0]; // device argmax: first id of the tie

    let mut fast = think_seq();
    let out_fast = dflash_thinking_accept(
        &mut fast,
        &[],
        &verified[..1],
        &ctx(&sup),
        no_rows,
        no_snapshot,
    );

    let mut slow = think_seq();
    slow.top_logprobs = Some(1); // logprobs force the host-sampler walk
    let out_slow = dflash_thinking_accept(
        &mut slow,
        &[],
        &verified[..1],
        &ctx(&sup),
        serve_rows(&tie),
        no_snapshot,
    );

    assert_eq!(out_fast.bonus, Some(1));
    assert_eq!(out_slow.bonus, out_fast.bonus);
    assert_eq!(slow.output_tokens, fast.output_tokens);
}

// ── F1 reflection suppression ───────────────────────────────────────────────

#[test]
fn suppressed_argmax_with_close_runner_up_truncates() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    // Raw argmax is SUPPRESS (5.0); runner-up 1 at 4.0 is within the -10
    // penalty → plain-path argmax is 1, so the draft (SUPPRESS) is wrong.
    let rows = [bf16_row(&{
        let mut v = vec![-8.0f32; VOCAB];
        v[SUPPRESS as usize] = 5.0;
        v[1] = 4.0;
        v
    })];
    let drafts = [SUPPRESS, 0];
    let verified = [SUPPRESS, 0, 1];
    let out = dflash_thinking_accept(
        &mut a,
        &drafts,
        &verified,
        &ctx(&sup),
        serve_rows(&rows),
        no_snapshot,
    );
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(1));
    assert_eq!(a.output_tokens, vec![1]);
}

#[test]
fn suppressed_argmax_still_dominant_is_accepted() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    // SUPPRESS at 24.0 vs runner-up 1.0: still argmax after -10 → the
    // draft matches the plain-path token and acceptance continues.
    let mut fetched = 0usize;
    let row0 = bf16_row(&{
        let mut v = vec![-8.0f32; VOCAB];
        v[SUPPRESS as usize] = 24.0;
        v[1] = 1.0;
        v
    });
    let drafts = [SUPPRESS, 1];
    let verified = [SUPPRESS, 1, 0];
    let out = dflash_thinking_accept(
        &mut a,
        &drafts,
        &verified,
        &ctx(&sup),
        |i, buf: &mut Vec<u8>| {
            fetched += 1;
            assert_eq!(i, 0, "only the suppressed-argmax row needs D2H");
            buf.clear();
            buf.extend_from_slice(&row0);
            true
        },
        no_snapshot,
    );
    assert_eq!(fetched, 1);
    assert_eq!(out.num_accepted, 2);
    assert_eq!(out.bonus, Some(0));
    assert_eq!(a.output_tokens, vec![SUPPRESS, 1, 0]);
}

// ── Tool-call hard mask ─────────────────────────────────────────────────────

#[test]
fn tool_call_start_argmax_is_remapped_to_runner_up() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    let rows = [row_with(TC_START, &[(1, 4.0)])];
    let drafts = [TC_START];
    let verified = [TC_START, 0];
    let out = dflash_thinking_accept(
        &mut a,
        &drafts,
        &verified,
        &ctx(&sup),
        serve_rows(&rows),
        no_snapshot,
    );
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(1)); // -inf mask → runner-up
    assert_eq!(a.output_tokens, vec![1]);
}

// ── Forced </think> injection ───────────────────────────────────────────────

#[test]
fn forced_injection_truncates_all_positions_to_think_end() {
    let mut a = think_seq();
    a.force_end_thinking = true;
    let sup = [SUPPRESS];
    let drafts = [1, 0];
    let verified = [1, 0, 9];
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(THINK_END));
    assert_eq!(a.output_tokens, vec![THINK_END]);
    assert!(!a.inside_thinking && a.think_ended && a.think_just_ended);
    assert!(!a.force_end_thinking); // cleared by the transition
    assert_eq!(a.consecutive_confident, 0);
    assert_eq!(a.last_token, THINK_END);
}

#[test]
fn forced_injection_defers_inside_code_fence() {
    let mut a = think_seq();
    a.force_end_thinking = true;
    a.in_code_fence = true;
    a.thinking_budget = Some(100); // 5 << 300 → no hard override
    let sup = [SUPPRESS];
    let drafts = [1];
    let verified = [1, 0];
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 1);
    assert_eq!(out.bonus, Some(0));
    assert!(
        a.inside_thinking,
        "deferred injection must not close thinking"
    );
}

#[test]
fn forced_injection_hard_override_fires_mid_fence() {
    let mut a = think_seq();
    a.force_end_thinking = true;
    a.in_code_fence = true;
    a.thinking_budget = Some(2);
    a.thinking_tokens = 6; // >= 3 * budget → hard override
    let sup = [SUPPRESS];
    let out = dflash_thinking_accept(&mut a, &[1], &[1, 0], &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(THINK_END));
    assert!(!a.inside_thinking);
}

#[test]
fn budget_exhaustion_mid_walk_arms_injection_for_next_position() {
    let mut a = think_seq();
    a.thinking_tokens = 10;
    a.thinking_budget = Some(11); // first accepted token exhausts it
    let sup = [SUPPRESS];
    let drafts = [1, 0, 9];
    let verified = [1, 0, 9, 1];
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 1); // token 1 accepted, then </think> injected
    assert_eq!(out.bonus, Some(THINK_END));
    assert_eq!(a.output_tokens, vec![1, THINK_END]);
}

// ── Phase boundaries ────────────────────────────────────────────────────────

#[test]
fn think_end_in_drafts_stops_as_bonus_never_as_accepted_draft() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    let drafts = [1, THINK_END, 9];
    let verified = [1, THINK_END, 9, 0];
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 1);
    assert_eq!(out.bonus, Some(THINK_END));
    assert_eq!(a.output_tokens, vec![1, THINK_END]);
    assert!(!a.inside_thinking && a.think_ended);
    assert_eq!(a.last_token, THINK_END);
    // Draft 9 (post-transition) was never committed.
    assert_eq!(a.thinking_tokens, 5 + 1);
}

#[test]
fn eos_inside_thinking_is_suppressed_but_fed_back() {
    let mut a = think_seq();
    let sup = [SUPPRESS];
    let drafts = [EOS, 1];
    let verified = [EOS, 1, 0];
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(EOS));
    assert!(
        a.output_tokens.is_empty(),
        "suppressed EOS never reaches output"
    );
    assert!(!a.finished, "EOS inside thinking must not end the sequence");
    assert!(a.inside_thinking);
    assert_eq!(
        a.thinking_tokens,
        5 + 1,
        "plain path counts it as a thinking token"
    );
    assert_eq!(a.last_token, EOS, "plain path feeds the EOS back as input");
}

#[test]
fn qwen_spec_policy_closes_thinking_on_first_eos_then_stops_on_second() {
    let mut a = think_seq();
    let (tx, mut rx) = tokio::sync::mpsc::channel(4);
    a.sink = ResponseSink::Streaming(tx);
    a.top_logprobs = Some(2);
    let sup = [SUPPRESS];
    let mut policy = ctx(&sup);
    policy.honor_eos_inside_thinking = Some(true);
    let drafts = [EOS, 1];
    let verified = [EOS, 1, 0];
    let rows = [row_with(EOS, &[])];
    let out = dflash_thinking_accept(
        &mut a,
        &drafts,
        &verified,
        &policy,
        serve_rows(&rows),
        no_snapshot,
    );
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(EOS));
    assert!(a.output_tokens.is_empty());
    assert!(!a.finished, "the implicit close discards the first EOS");
    assert!(!a.inside_thinking && a.think_ended && a.think_just_ended);
    assert_eq!(a.last_token, EOS, "the sampled EOS is fed back");
    assert_eq!(a.thinking_tokens, 5 + 1);
    assert!(
        a.logprobs_data.is_empty(),
        "implicit-close EOS is absent from output and response logprobs"
    );
    assert!(matches!(rx.try_recv(), Ok(StreamEvent::ThinkingDone)));
    assert!(matches!(
        rx.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    ));

    emit_token(&mut a, EOS, None);
    assert!(a.finished, "the second EOS terminates in content phase");
    assert_eq!(a.output_tokens, vec![EOS]);
}

// ── F2 confidence early stop (slow-path state evolution) ────────────────────

#[test]
fn f2_window_slow_paths_every_position_and_tracks_confidence() {
    let mut a = think_seq();
    a.thinking_tokens = 400; // window open (confidence_early_stop default true)
    let sup = [SUPPRESS];
    // Peaked rows: top-1 prob ≈ 1.0 ≥ 0.95 → each position increments the run.
    let mut fetched = 0usize;
    let drafts = [1, 0, 9];
    let verified = [1, 0, 9, 1];
    let out = dflash_thinking_accept(
        &mut a,
        &drafts,
        &verified,
        &ctx(&sup),
        |i, buf: &mut Vec<u8>| {
            fetched += 1;
            buf.clear();
            buf.extend_from_slice(&row_with(verified[i], &[]));
            true
        },
        no_snapshot,
    );
    assert_eq!(fetched, 4, "open F2 window forces D2H on every position");
    assert_eq!(out.num_accepted, 3);
    assert_eq!(out.bonus, Some(1));
    assert_eq!(
        a.consecutive_confident, 4,
        "one increment per processed position"
    );
}

#[test]
fn f2_confidence_parity_with_manual_plain_path_replay() {
    // Twin check: the walk's F2/consecutive_confident evolution must equal
    // a hand-rolled plain-path loop (process_seq_logits + plain emission)
    // over the same rows — they share the same implementation, so this
    // pins the walk's state threading (order + increments).
    let sup = [SUPPRESS];
    let targets = [1u32, 0, 9, 1];
    let rows: Vec<Vec<u8>> = targets.iter().map(|&t| row_with(t, &[])).collect();

    let mut spec = think_seq();
    spec.thinking_tokens = 400;
    let drafts = [1, 0, 9];
    let verified = [1, 0, 9, 1];
    let rows_c = rows.clone();
    let _ = dflash_thinking_accept(
        &mut spec,
        &drafts,
        &verified,
        &ctx(&sup),
        serve_rows(&rows_c),
        no_snapshot,
    );

    let mut plain = think_seq();
    plain.thinking_tokens = 400;
    let (te, ts, tcs, tce) = (
        plain.think_end_token,
        plain.think_start_token,
        plain.tool_call_start_token,
        plain.tool_call_end_token,
    );
    for row in &rows {
        let (tok, _) = process_seq_logits(
            &mut plain, row, 0, VOCAB, 2, false, te, ts, tcs, tce, &sup, false,
        );
        // Plain emission block for a regular thinking token.
        plain.output_tokens.push(tok);
        plain.thinking_tokens += 1;
        plain.last_token = tok;
    }
    assert_eq!(spec.consecutive_confident, plain.consecutive_confident);
    assert_eq!(spec.force_end_thinking, plain.force_end_thinking);
    assert_eq!(spec.thinking_tokens, plain.thinking_tokens);
    assert_eq!(spec.output_tokens, plain.output_tokens);
}

#[test]
fn f2_run_resets_on_unconfident_position() {
    let mut a = think_seq();
    a.thinking_tokens = 400;
    a.consecutive_confident = 7;
    let sup = [SUPPRESS];
    // Flat-ish row: two near-equal logits → top-1 prob ≈ 0.52 < 0.95.
    // `verified` has a single row, so position 0 is the bonus row. Token 0 is
    // a hair below token 1 (bf16 7.90625 vs 8.0) so the argmax is 1 without
    // relying on tie-breaking (greedy now takes the FIRST of equal maxima).
    let rows = [row_with(1, &[(0, 7.9)])];
    let out = dflash_thinking_accept(
        &mut a,
        &[1],
        &[1],
        &ctx(&sup),
        serve_rows(&rows),
        no_snapshot,
    );
    // target is 1, matching the draft.
    assert_eq!(out.num_accepted, 0); // i+1 >= verified.len() → bonus row
    assert_eq!(out.bonus, Some(1));
    assert_eq!(
        a.consecutive_confident, 0,
        "unconfident token resets the run"
    );
}

// ── THINK_LOOP watchdog ─────────────────────────────────────────────────────

#[test]
fn think_loop_watchdog_fires_and_injects_think_end() {
    let mut a = think_seq();
    a.thinking_tokens = 55; // next commit → 56, a multiple of the stride (8)
    // Committed output tail carries a period-4 needle repeated 3x.
    let mut out_toks: Vec<u32> = (0..36).map(|i| 100 + i).collect();
    for _ in 0..3 {
        out_toks.extend_from_slice(&[9, 8, 1, 3]);
    }
    a.output_tokens = out_toks;
    let sup = [SUPPRESS];
    let drafts = [1, 0];
    let verified = [1, 0, 9];
    let out = dflash_thinking_accept(&mut a, &drafts, &verified, &ctx(&sup), no_rows, no_snapshot);
    assert_eq!(out.num_accepted, 1, "watchdog armed after the first accept");
    assert_eq!(out.bonus, Some(THINK_END));
    assert_eq!(a.think_watchdog_fires, 1);
}

// ── Slow-path plumbing ──────────────────────────────────────────────────────

#[test]
fn nonzero_temperature_slow_paths_every_position() {
    let mut a = think_seq();
    a.temperature = 0.7;
    a.top_k = 1; // restricts sampling to the argmax → deterministic
    let sup = [SUPPRESS];
    let mut fetched = 0usize;
    let drafts = [1, 0];
    let verified = [1, 0, 9];
    let out = dflash_thinking_accept(
        &mut a,
        &drafts,
        &verified,
        &ctx(&sup),
        |i, buf: &mut Vec<u8>| {
            fetched += 1;
            buf.clear();
            buf.extend_from_slice(&row_with(verified[i], &[]));
            true
        },
        no_snapshot,
    );
    assert_eq!(fetched, 3);
    assert_eq!(out.num_accepted, 2);
    assert_eq!(out.bonus, Some(9));
}

#[test]
fn d2h_failure_finishes_sequence_without_bonus() {
    let mut a = think_seq();
    a.temperature = 0.7; // force the slow path
    let sup = [SUPPRESS];
    let out = dflash_thinking_accept(
        &mut a,
        &[1],
        &[1, 0],
        &ctx(&sup),
        |_, _: &mut Vec<u8>| false,
        no_snapshot,
    );
    assert_eq!(out.num_accepted, 0);
    assert!(out.bonus.is_none());
    assert!(a.finished);
    assert!(a.output_tokens.is_empty());
}

#[test]
fn content_hidden_terminal_rows_are_counted_without_visible_output() {
    for suppressed_eos in [false, true] {
        let mut a = think_seq();
        a.inside_thinking = false;
        a.think_ended = false;
        let token = if suppressed_eos { EOS } else { THINK_END };
        if suppressed_eos {
            a.min_tokens = 100;
            a.remaining = 1;
        } else {
            a.think_skip_count = 49;
        }
        let out = dflash_content_accept(
            &mut a,
            &[token],
            &[token, 0],
            &ctx(&[]),
            VerifyLogitsFormat::Bf16,
            VOCAB,
            serve_rows(&[row_with(token, &[]), row_with(0, &[])]),
        );
        assert!(a.finished);
        assert!(a.output_tokens.is_empty());
        assert_eq!(out.consumed_rows, 1);
    }
}

#[test]
fn thinking_hidden_eos_reports_classification_but_cancelled_eos_does_not() {
    use std::sync::{Arc, atomic::AtomicBool};
    let mut a = think_seq();
    let before = a.thinking_tokens;
    assert!(super::commit_thinking_token(
        &mut a,
        EOS,
        None,
        Some(FENCE),
        false,
        &mut no_snapshot,
    ));
    assert_eq!(a.thinking_tokens, before + 1);
    assert!(a.output_tokens.is_empty());
    a.cancel_flag = Some(Arc::new(AtomicBool::new(true)));
    assert!(!super::commit_thinking_token(
        &mut a,
        EOS,
        None,
        Some(FENCE),
        false,
        &mut no_snapshot,
    ));
    assert_eq!(a.thinking_tokens, before + 1);
    assert!(a.output_tokens.is_empty());
}

#[test]
fn thinking_silent_close_is_one_classified_bonus() {
    let mut a = think_seq();
    a.thinking_budget = Some(0);
    a.force_end_thinking = true;
    let out = dflash_thinking_accept(
        &mut a,
        &[THINK_END],
        &[THINK_END, 0],
        &ctx(&[]),
        serve_rows(&[row_with(THINK_END, &[]), row_with(0, &[])]),
        no_snapshot,
    );
    assert_eq!(out.consumed_rows, 1);
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(THINK_END));
    assert!(a.output_tokens.is_empty());
    assert!(!a.inside_thinking);
}

#[test]
fn policy_cancellation_between_sampling_and_emission_has_no_phantom_row() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    for thinking in [false, true] {
        let mut a = think_seq();
        a.inside_thinking = thinking;
        a.top_logprobs = Some(1); // force the row/sample path before admission
        let cancel = Arc::new(AtomicBool::new(false));
        a.cancel_flag = Some(cancel.clone());
        let fetch = |_: usize, buf: &mut Vec<u8>| {
            *buf = row_with(9, &[]);
            cancel.store(true, Ordering::Release);
            true
        };
        let out = if thinking {
            dflash_thinking_accept(&mut a, &[9], &[9, 0], &ctx(&[]), fetch, no_snapshot)
        } else {
            dflash_content_accept(
                &mut a,
                &[9],
                &[9, 0],
                &ctx(&[]),
                VerifyLogitsFormat::Bf16,
                VOCAB,
                fetch,
            )
        };
        assert!(a.finished);
        assert!(a.output_tokens.is_empty());
        assert_eq!((out.num_accepted, out.consumed_rows), (0, 0));
        assert_eq!(out.bonus, None);
    }
}

#[test]
fn policy_download_failure_preserves_prior_classified_count() {
    for thinking in [false, true] {
        let mut a = think_seq();
        a.inside_thinking = thinking;
        a.top_logprobs = Some(1);
        let fetch = |i: usize, buf: &mut Vec<u8>| {
            *buf = row_with(9, &[]);
            i == 0
        };
        let out = if thinking {
            dflash_thinking_accept(&mut a, &[9, 1], &[9, 1, 0], &ctx(&[]), fetch, no_snapshot)
        } else {
            dflash_content_accept(
                &mut a,
                &[9, 1],
                &[9, 1, 0],
                &ctx(&[]),
                VerifyLogitsFormat::Bf16,
                VOCAB,
                fetch,
            )
        };
        assert!(a.finished);
        assert_eq!((out.num_accepted, out.consumed_rows), (1, 1));
        assert_eq!(out.bonus, None);
    }
}
