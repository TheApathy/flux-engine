// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::Arc;

use super::*;

fn toks() -> Arc<[u32]> {
    Arc::from(vec![10u32, 11, 12])
}

#[test]
fn enabled_by_default_and_disabled_by_zero() {
    assert!(parse_enabled(None).unwrap());
    assert!(parse_enabled(Some("")).unwrap());
    assert!(parse_enabled(Some("1")).unwrap());
    assert!(!parse_enabled(Some("0")).unwrap());
    assert!(!parse_enabled(Some(" off ")).unwrap());
    assert!(parse_enabled(Some("maybe")).is_err());
}

#[test]
fn text_is_the_qwen_budget_wording() {
    assert!(BUDGET_NUDGE_TEXT.contains(
        "Considering the limited time by the user, I have to give the solution based on \
         the thinking directly now."
    ));
    assert!(!BUDGET_NUDGE_TEXT.contains("</think>"));
}

#[test]
fn validate_rejects_empty_and_structural() {
    assert!(validate_tokens(vec![], &[]).is_err());
    assert!(validate_tokens(vec![1, 2, 3], &[2]).is_err());
    assert_eq!(&*validate_tokens(vec![1, 3], &[2]).unwrap(), &[1, 3]);
}

#[test]
fn plan_needs_room_for_nudge_plus_think_end() {
    // 3 nudge tokens + 1 `</think>` = 4 positions.
    assert!(BudgetNudge::plan(Some(toks()), 96, 100).is_some());
    // Room 3 < 4: bare `</think>` only.
    assert!(BudgetNudge::plan(Some(toks()), 97, 100).is_none());
    // Exhausted or over the cap: no nudge, no underflow.
    assert!(BudgetNudge::plan(Some(toks()), 100, 100).is_none());
    assert!(BudgetNudge::plan(Some(toks()), 150, 100).is_none());
    // Disabled.
    assert!(BudgetNudge::plan(None, 0, 100).is_none());
}

#[test]
fn advances_through_every_token_then_completes() {
    let n = BudgetNudge::plan(Some(toks()), 0, 100).unwrap();
    assert_eq!(n.len(), 3);
    assert_eq!(n.pending_token(), Some(10));
    let n = n.advanced(10).unwrap();
    assert_eq!(n.pending_token(), Some(11));
    let n = n.advanced(11).unwrap();
    assert_eq!(n.pending_token(), Some(12));
    assert!(n.advanced(12).is_none());
}

#[test]
fn a_foreign_token_mid_nudge_abandons_it() {
    let n = BudgetNudge::plan(Some(toks()), 0, 100).unwrap();
    // Before the first nudge token (the arming token, a fence deferral) the
    // nudge waits.
    assert_eq!(n.advanced(99), Some(n.clone()));
    let n = n.advanced(10).unwrap();
    assert!(n.advanced(99).is_none());
}

#[test]
fn injected_positions_never_pass_the_response_cap() {
    // Every boundary: if a nudge starts, output_len + nudge + `</think>`
    // fits max_output_tokens.
    for max in 0..12usize {
        for used in 0..=max + 2 {
            if let Some(n) = BudgetNudge::plan(Some(toks()), used, max) {
                assert!(used + n.len() < max, "used={used} max={max}");
            }
        }
    }
}

// ── Scheduler paths (mock model) ────────────────────────────────────────────

const TE: u32 = 60;
const THINK_TOK: u32 = 40;
const NUDGE: [u32; 3] = [49, 50, 51];

fn thinking_seq(
    budget: u32,
    max_output: usize,
) -> (
    crate::scheduler::ActiveSeq,
    tokio::sync::oneshot::Receiver<anyhow::Result<crate::api::InferenceResponse>>,
) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut a = crate::scheduler::test_fixtures::active_seq(
        crate::scheduler::ResponseSink::Blocking(Some(tx)),
        0,
    );
    a.output_tokens.clear();
    a.max_output_tokens = max_output;
    a.remaining = max_output;
    a.inside_thinking = true;
    a.enable_thinking = true;
    a.think_ended = false;
    a.content_started = false;
    a.content_tokens = 0;
    a.think_end_token = Some(TE);
    a.thinking_budget = Some(budget);
    (a, rx)
}

fn model() -> crate::scheduler::test_fixtures::model::TestModel {
    let m = crate::scheduler::test_fixtures::model::recording();
    let mut row = vec![0.0f32; 64];
    row[THINK_TOK as usize] = 8.0;
    *m.host_logits.lock().unwrap() = row;
    m
}

fn steps(
    model: &dyn spark_model::traits::Model,
    a: crate::scheduler::ActiveSeq,
    n: usize,
) -> crate::scheduler::ActiveSeq {
    let mut active = vec![a];
    for _ in 0..n {
        if active[0].finished {
            break;
        }
        crate::scheduler::process_decode_logits(
            model,
            &mut active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            Some(TE),
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
    }
    active.pop().expect("sequence stays active")
}

fn run(budget: u32, max_output: usize, tokens: Option<Arc<[u32]>>) -> Vec<u32> {
    set_test_tokens(tokens);
    let m = model();
    let (a, _rx) = thinking_seq(budget, max_output);
    let a = steps(&m, a, budget as usize + 8);
    set_test_tokens(None);
    assert!(a.output_tokens.len() <= max_output, "never past max_tokens");
    a.output_tokens
}

#[test]
fn budget_close_injects_the_nudge_before_think_end() {
    let out = run(4, 100, Some(Arc::from(NUDGE.to_vec())));
    let te = out.iter().position(|&t| t == TE).expect("thinking closed");
    assert_eq!(
        &out[..te],
        &[THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, 49, 50, 51]
    );
}

#[test]
fn nudge_off_keeps_the_bare_think_end() {
    let out = run(4, 100, None);
    let te = out.iter().position(|&t| t == TE).expect("thinking closed");
    assert_eq!(&out[..te], &[THINK_TOK; 4]);
}

#[test]
fn no_room_for_the_nudge_closes_bare() {
    // 4 thinking tokens used, 3 left: nudge (3) + `</think>` (1) does not fit.
    let out = run(4, 7, Some(Arc::from(NUDGE.to_vec())));
    assert_eq!(&out[..5], &[THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, TE]);
    // Exactly enough room: nudge then `</think>` fills the cap.
    let out = run(4, 8, Some(Arc::from(NUDGE.to_vec())));
    assert_eq!(
        out,
        vec![THINK_TOK, THINK_TOK, THINK_TOK, THINK_TOK, 49, 50, 51, TE]
    );
}

#[test]
fn nudge_waits_for_a_closed_code_fence_like_think_end() {
    let (mut a, _rx) = thinking_seq(4, 100);
    a.thinking_tokens = 4;
    a.force_end_thinking = true;
    a.budget_nudge = BudgetNudge::plan(Some(toks()), 4, 100);
    a.in_code_fence = true;
    assert_eq!(forced_token(&a), None, "deferred inside a fence");
    on_thinking_token(&mut a, THINK_TOK);
    assert!(a.budget_nudge.is_some(), "a deferred nudge keeps waiting");
    a.in_code_fence = false;
    assert_eq!(forced_token(&a), Some(10));
    // Past 3x the budget the hard override fires mid-fence, nudge first.
    a.in_code_fence = true;
    a.thinking_tokens = 12;
    assert_eq!(forced_token(&a), Some(10));
    on_think_closed(&mut a);
    assert_eq!(forced_token(&a), None);
}

#[test]
fn speculative_budget_nudge_splices_and_accepts_full_frame_without_d2h() {
    use crate::scheduler::think_spec_accept::{ThinkSpecCtx, dflash_thinking_accept};

    let (mut a, _rx) = thinking_seq(4, 100);
    a.thinking_tokens = 4;
    a.temperature = 1.0;
    a.top_k = 20;
    a.top_p = 0.95;
    a.force_end_thinking = true;
    a.budget_nudge = BudgetNudge::plan(Some(Arc::from(vec![49u32, 50, 51])), 4, 100);

    // Budget nudge stays in speculative/batched mode (does not eject cohort).
    assert!(!crate::scheduler::think_nudge::injection_pending(&a));
    // Full K=5 draft window (4 drafts) gets `[49, 50, 51, TE]` directly.
    let chain = full_forced_draft_chain(&a, 4).expect("4 forced tokens fill K=5");
    assert_eq!(chain, vec![49, 50, 51, TE]);

    // Non-greedy verify walk commits all 3 nudge tokens + `</think>` bonus
    // in ONE frame with ZERO D2H fetches (`fetch_row` panics if called).
    let ctx = ThinkSpecCtx {
        enabled: true,
        code_fence_token: None,
        reflection_suppress_ids: &[],
        adaptive_sampling: false,
        honor_eos_inside_thinking: Some(false),
    };
    let verified = [THINK_TOK; 5];
    let mut think_ended_fired = false;
    let out = dflash_thinking_accept(
        &mut a,
        &chain,
        &verified,
        &ctx,
        |_, _| panic!("forced budget nudge must not issue D2H even at T=1.0"),
        |_| think_ended_fired = true,
    );
    assert_eq!(out.num_accepted, 3);
    assert_eq!(out.bonus, Some(TE));
    assert_eq!(a.output_tokens, vec![49, 50, 51, TE]);
    assert!(!a.inside_thinking);
    assert!(a.think_ended);
    assert!(think_ended_fired);
}

#[test]
fn muse_glimmer_multi_token_channel_close_completes_plain_and_speculative_paths() {
    use crate::muse_glimmer::{EOM_ID, MESSAGE_ID, START_ID, TestServingGuard};
    use crate::scheduler::think_spec_accept::{ThinkSpecCtx, dflash_thinking_accept};

    let _serving = TestServingGuard::new(true);
    let bare_close: Arc<[u32]> = Arc::from(vec![EOM_ID, START_ID, 52, MESSAGE_ID]);
    let full_close: Arc<[u32]> = Arc::from(vec![49, 50, EOM_ID, START_ID, 52, MESSAGE_ID]);

    // Tight-room fallback selects `bare_close` when `full_close` doesn't fit.
    let tight = BudgetNudge::plan_closing(
        Some(Arc::clone(&full_close)),
        Some(Arc::clone(&bare_close)),
        96,
        100,
    )
    .expect("bare_close (4 tokens) fits room=4");
    assert!(tight.closes_thinking());
    assert_eq!(tight.len(), 4);
    assert_eq!(tight.pending_token(), Some(EOM_ID));
    assert!(
        BudgetNudge::plan_closing(
            Some(Arc::clone(&full_close)),
            Some(Arc::clone(&bare_close)),
            97,
            100,
        )
        .is_none(),
        "room=3 < bare_close.len()=4 must return None"
    );

    // 1. Plain decode: hits budget=3 -> injects nudge + `<|eom|><|start|>assistant to=user<|message|>`,
    // stays inside thinking across mid-sequence `<|eom|>`, closes on final `<|message|>`, then
    // emits content token `THINK_TOK`.
    set_test_channel_close(Some(Arc::clone(&full_close)), Arc::clone(&bare_close));
    let m = model();
    let (mut a, _rx) = thinking_seq(3, 100);
    a.think_end_token = None;
    let mut active = vec![a];
    for _ in 0..10 {
        crate::scheduler::process_decode_logits(
            &m,
            &mut active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            None,
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
    }
    let a = active.pop().expect("active");
    set_test_tokens(None);
    assert_eq!(
        a.output_tokens,
        vec![
            THINK_TOK, THINK_TOK, THINK_TOK, 49, 50, EOM_ID, START_ID, 52, MESSAGE_ID, THINK_TOK,
        ]
    );
    assert!(!a.inside_thinking);
    assert!(a.think_ended);
    assert!(a.budget_nudge.is_none());

    // 2. Speculative DFlash-2 path: full 6-token multi-token close splices into drafts and
    // commits in ONE verify frame with ZERO D2H fetches; final `<|message|>` is the boundary bonus.
    let (mut spec_seq, _rx2) = thinking_seq(4, 100);
    spec_seq.think_end_token = None;
    spec_seq.thinking_tokens = 4;
    spec_seq.temperature = 1.0;
    spec_seq.force_end_thinking = true;
    spec_seq.budget_nudge = BudgetNudge::plan_closing(
        Some(Arc::clone(&full_close)),
        Some(Arc::clone(&bare_close)),
        4,
        100,
    );
    let chain = full_forced_draft_chain(&spec_seq, 6).expect("6 forced tokens fill draft window");
    assert_eq!(chain, vec![49, 50, EOM_ID, START_ID, 52, MESSAGE_ID]);

    let ctx = ThinkSpecCtx {
        enabled: true,
        code_fence_token: None,
        reflection_suppress_ids: &[],
        adaptive_sampling: false,
        honor_eos_inside_thinking: Some(false),
    };
    let verified = [THINK_TOK; 7];
    let mut think_ended_fired = false;
    let out = dflash_thinking_accept(
        &mut spec_seq,
        &chain,
        &verified,
        &ctx,
        |_, _| panic!("multi-token channel close must not issue D2H even at T=1.0"),
        |_| think_ended_fired = true,
    );
    assert_eq!(out.num_accepted, 5);
    assert_eq!(out.bonus, Some(MESSAGE_ID));
    assert_eq!(
        spec_seq.output_tokens,
        vec![49, 50, EOM_ID, START_ID, 52, MESSAGE_ID]
    );
    assert!(!spec_seq.inside_thinking);
    assert!(spec_seq.think_ended);
    assert!(spec_seq.budget_nudge.is_none());
    assert!(think_ended_fired);

    // 3. Natural `<|eom|>` closes Muse Glimmer thinking when no budget close is active;
    // subsequent `<|eom|>` outside thinking (e.g. commentary/tool channels) stays untouched.
    let (mut nat, _rx3) = thinking_seq(100, 200);
    nat.think_end_token = None;
    assert!(token_closes_thinking(&nat, EOM_ID, false));
    nat.inside_thinking = false;
    nat.think_ended = true;
    assert!(!token_closes_thinking(&nat, EOM_ID, false));
}

#[test]
fn natural_nudge_prefix_on_arming_step_or_inside_code_fence_does_not_advance_or_suppress_eom() {
    use crate::muse_glimmer::{EOM_ID, MESSAGE_ID, START_ID, TestServingGuard};

    let _serving = TestServingGuard::new(true);
    // Nudge starts with `THINK_TOK` (simulating natural `\n\n` matching `BUDGET_NUDGE_TEXT[0]`).
    let bare_close: Arc<[u32]> = Arc::from(vec![EOM_ID, START_ID, 52, MESSAGE_ID]);
    let full_close: Arc<[u32]> = Arc::from(vec![THINK_TOK, 50, EOM_ID, START_ID, 52, MESSAGE_ID]);

    // 1. Plain decode arming step: emitting `THINK_TOK` (which equals `full_close[0]`) on
    //    the step that hits budget=2 must NOT advance `nudge.next`; the next step must still
    //    inject the full sequence starting at `full_close[0]`.
    set_test_channel_close(Some(Arc::clone(&full_close)), Arc::clone(&bare_close));
    let m = model();
    let (mut a, _rx) = thinking_seq(2, 100);
    a.think_end_token = None;
    let mut active = vec![a];
    for _ in 0..9 {
        crate::scheduler::process_decode_logits(
            &m,
            &mut active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            None,
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
    }
    let a = active.pop().expect("active");
    set_test_tokens(None);
    assert_eq!(
        a.output_tokens,
        vec![
            THINK_TOK, THINK_TOK, THINK_TOK, 50, EOM_ID, START_ID, 52, MESSAGE_ID, THINK_TOK,
        ],
        "arming step must not consume full_close[0]"
    );

    // 2. Deferred inside a code fence: natural token matching `full_close[0]` must NOT
    //    advance `nudge.next`, and a natural `<|eom|>` emitted while deferred must still close.
    let (mut deferred, _rx2) = thinking_seq(4, 100);
    deferred.think_end_token = None;
    deferred.thinking_tokens = 4;
    deferred.force_end_thinking = true;
    deferred.in_code_fence = true;
    deferred.budget_nudge = BudgetNudge::plan_closing(
        Some(Arc::clone(&full_close)),
        Some(Arc::clone(&bare_close)),
        4,
        100,
    );
    assert!(!close_allowed(&deferred));
    on_thinking_token(&mut deferred, THINK_TOK);
    assert_eq!(
        deferred
            .budget_nudge
            .as_ref()
            .and_then(BudgetNudge::pending_token),
        Some(THINK_TOK),
        "natural token matching nudge[0] while deferred inside code fence must not advance nudge"
    );
    assert!(
        !deferred
            .budget_nudge
            .as_ref()
            .is_some_and(BudgetNudge::is_mid_injection)
    );
    assert!(
        token_closes_thinking(&deferred, EOM_ID, false),
        "natural <|eom|> while close is deferred inside a code fence must close thinking"
    );
}

fn ascii_json_grammar_state() -> crate::grammar::GrammarState {
    let mut vocab: Vec<String> = (0u8..128).map(|b| String::from(b as char)).collect();
    vocab.push("<eos>".to_string());
    let mut engine = crate::grammar::GrammarEngine::new(&vocab, &[128]).expect("grammar engine");
    let compiled = engine
        .compile_json_grammar()
        .expect("compile builtin json grammar");
    crate::grammar::GrammarState::new(&compiled, engine.vocab_size()).expect("grammar state")
}

#[test]
fn muse_glimmer_natural_eom_with_grammar_keeps_grammar_dormant_until_message_in_plain_decode() {
    use crate::muse_glimmer::{EOM_ID, MESSAGE_ID, START_ID, TestServingGuard};

    const ASSISTANT_TOK: u32 = 52;
    const TO_TOK: u32 = 53;
    const EQ_USER_TOK: u32 = 54;
    const VOCAB: usize = (MESSAGE_ID as usize) + 8;

    let _serving = TestServingGuard::new(true);
    let bare_close: Arc<[u32]> = Arc::from(vec![
        EOM_ID,
        START_ID,
        ASSISTANT_TOK,
        TO_TOK,
        EQ_USER_TOK,
        MESSAGE_ID,
    ]);
    set_test_channel_close(None, Arc::clone(&bare_close));

    let m = crate::scheduler::test_fixtures::model::recording();
    let (mut a, _rx) = thinking_seq(100, 200);
    a.think_end_token = None;
    a.grammar_state = Some(ascii_json_grammar_state());

    // Step 0: model naturally emits `<|eom|>` at the end of `to=self`.
    let mut row = vec![-10.0f32; VOCAB];
    row[EOM_ID as usize] = 10.0;
    *m.host_logits.lock().unwrap() = row;
    let mut active = vec![a];
    crate::scheduler::process_decode_logits(
        &m,
        &mut active,
        spark_runtime::gpu::DevicePtr::NULL,
        std::time::Instant::now(),
        None,
        None,
        None,
        None,
        None,
        &[],
        false,
        false,
    );
    assert_eq!(active[0].output_tokens, vec![EOM_ID]);
    assert!(
        active[0].inside_thinking,
        "natural <|eom|> with grammar_state.is_some() must keep grammar dormant"
    );
    assert!(!active[0].think_ended);
    assert_eq!(forced_token(&active[0]), Some(START_ID));

    // Steps 1..=5: logits favor invalid JSON byte `'x'` over `'{'`, yet the
    // forced open-channel tail `<|start|>assistant to=user<|message|>` commits
    // with grammar still dormant until `<|message|>` commits.
    let mut body_row = vec![-10.0f32; VOCAB];
    body_row[b'x' as usize] = 10.0;
    body_row[b'{' as usize] = 5.0;
    *m.host_logits.lock().unwrap() = body_row;

    for expected_tok in [START_ID, ASSISTANT_TOK, TO_TOK, EQ_USER_TOK] {
        crate::scheduler::process_decode_logits(
            &m,
            &mut active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            None,
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
        assert_eq!(active[0].output_tokens.last(), Some(&expected_tok));
        assert!(
            active[0].inside_thinking,
            "grammar must remain dormant through channel-header token {expected_tok}"
        );
    }

    // Step 5 commits `<|message|>`, which flips `inside_thinking = false`.
    crate::scheduler::process_decode_logits(
        &m,
        &mut active,
        spark_runtime::gpu::DevicePtr::NULL,
        std::time::Instant::now(),
        None,
        None,
        None,
        None,
        None,
        &[],
        false,
        false,
    );
    assert_eq!(active[0].output_tokens.last(), Some(&MESSAGE_ID));
    assert!(!active[0].inside_thinking);
    assert!(active[0].think_ended);
    assert!(active[0].budget_nudge.is_none());

    // Step 6: first token of `to=user` body — XGrammar is now active, masks
    // `'x'` (`+10.0`) to `-inf`, and selects `'{'` (`+5.0`)!
    crate::scheduler::process_decode_logits(
        &m,
        &mut active,
        spark_runtime::gpu::DevicePtr::NULL,
        std::time::Instant::now(),
        None,
        None,
        None,
        None,
        None,
        &[],
        false,
        false,
    );
    set_test_tokens(None);
    assert_eq!(
        active[0].output_tokens,
        vec![
            EOM_ID,
            START_ID,
            ASSISTANT_TOK,
            TO_TOK,
            EQ_USER_TOK,
            MESSAGE_ID,
            u32::from(b'{'),
        ],
        "XGrammar must activate cleanly on the very first token after <|message|>"
    );
}

#[test]
fn muse_glimmer_natural_eom_with_grammar_splices_open_channel_in_dflash_verify() {
    use crate::muse_glimmer::{EOM_ID, MESSAGE_ID, START_ID, TestServingGuard};
    use crate::scheduler::think_spec_accept::{ThinkSpecCtx, dflash_thinking_accept};

    const ASSISTANT_TOK: u32 = 52;
    const TO_TOK: u32 = 53;
    const EQ_USER_TOK: u32 = 54;

    let _serving = TestServingGuard::new(true);
    let bare_close: Arc<[u32]> = Arc::from(vec![
        EOM_ID,
        START_ID,
        ASSISTANT_TOK,
        TO_TOK,
        EQ_USER_TOK,
        MESSAGE_ID,
    ]);
    set_test_channel_close(None, Arc::clone(&bare_close));

    let (mut a, _rx) = thinking_seq(100, 200);
    a.think_end_token = None;
    a.grammar_state = Some(ascii_json_grammar_state());

    let ctx = ThinkSpecCtx {
        enabled: true,
        code_fence_token: None,
        reflection_suppress_ids: &[],
        adaptive_sampling: false,
        honor_eos_inside_thinking: Some(false),
    };

    // Frame 1: target naturally emits `<|eom|>` at pos 0 (draft mismatch).
    let frame1 = dflash_thinking_accept(
        &mut a,
        &[THINK_TOK, THINK_TOK, THINK_TOK],
        &[EOM_ID, THINK_TOK, THINK_TOK, THINK_TOK],
        &ctx,
        |_, _| panic!("greedy fast-path EOM row must not issue D2H"),
        |_| panic!("natural <|eom|> with grammar must not end thinking before <|message|>"),
    );
    assert_eq!(frame1.num_accepted, 0);
    assert_eq!(frame1.bonus, Some(EOM_ID));
    assert!(a.inside_thinking);
    assert!(!a.think_ended);

    // Proposal splice injects `<|start|>assistant to=user<|message|>` into the next drafts.
    let mut drafts = vec![THINK_TOK; 5];
    splice_forced_drafts(&a, &mut drafts);
    assert_eq!(
        drafts,
        vec![START_ID, ASSISTANT_TOK, TO_TOK, EQ_USER_TOK, MESSAGE_ID]
    );

    // Frame 2: verify accepts `<|start|>assistant to=user` and closes thinking on `<|message|>`.
    let mut think_ended_fired = false;
    let frame2 = dflash_thinking_accept(
        &mut a,
        &drafts,
        &[THINK_TOK; 6],
        &ctx,
        |_, _| panic!("forced open-channel tail must not issue D2H"),
        |_| think_ended_fired = true,
    );
    set_test_tokens(None);
    assert_eq!(frame2.num_accepted, 4);
    assert_eq!(frame2.bonus, Some(MESSAGE_ID));
    assert!(!a.inside_thinking);
    assert!(a.think_ended);
    assert!(think_ended_fired);
    assert_eq!(
        a.output_tokens,
        vec![
            EOM_ID,
            START_ID,
            ASSISTANT_TOK,
            TO_TOK,
            EQ_USER_TOK,
            MESSAGE_ID
        ]
    );
    let gs = a.grammar_state.as_mut().expect("grammar intact");
    assert!(gs.fill_bitmask());
    assert!(
        gs.is_token_allowed(u32::from(b'{')),
        "grammar must remain at JSON root state after <|message|>"
    );
    assert!(
        !gs.is_token_allowed(u32::from(b'x')),
        "grammar must reject non-JSON first body token right after <|message|>"
    );
}

#[test]
fn muse_glimmer_request_aware_close_covers_user_tool_open_and_specific_tool() {
    use crate::muse_glimmer::{
        EOM_ID, MESSAGE_ID, PostCloseThoughtBan, START_ID, TestServingGuard,
    };

    const ASSISTANT_TOK: u32 = 52;
    const TO_TOK: u32 = 53;
    const EQ_USER_TOK: u32 = 54;
    const EQ_FN_TOK: u32 = 55;
    const EQ_SELF_TOK: u32 = 56;
    const EQ_TOK: u32 = 57;
    const SELF_TOK: u32 = 58;
    const THOUGHT_TOK: u32 = 59;
    const FN_NAME_TOK: u32 = 61;

    let ban = PostCloseThoughtBan {
        after_to: vec![EQ_SELF_TOK],
        eq_token: Some(EQ_TOK),
        after_eq: vec![SELF_TOK, THOUGHT_TOK],
    };
    let _serving =
        TestServingGuard::with_thought_headers_and_ban(true, vec![vec![TO_TOK, EQ_SELF_TOK]], ban);
    let nudge_prefix: Arc<[u32]> = Arc::from(vec![49u32, 50]);
    let user_close: Arc<[u32]> = Arc::from(vec![
        EOM_ID,
        START_ID,
        ASSISTANT_TOK,
        TO_TOK,
        EQ_USER_TOK,
        MESSAGE_ID,
    ]);
    let tool_open_close: Arc<[u32]> = Arc::from(vec![EOM_ID, START_ID, ASSISTANT_TOK, TO_TOK]);
    set_test_channel_close_with_tool_open(
        Some(Arc::clone(&nudge_prefix)),
        Arc::clone(&user_close),
        Some(Arc::clone(&tool_open_close)),
    );

    // 1. `!tools_active` (`ChannelClosePolicy::User`): forces `to=user<|message|>`, no post-close ban.
    {
        let m = model();
        let (mut a, _rx) = thinking_seq(2, 100);
        a.think_end_token = None;
        a.channel_close.policy = ChannelClosePolicy::User;
        let mut active = vec![a];
        for _ in 0..10 {
            crate::scheduler::process_decode_logits(
                &m,
                &mut active,
                spark_runtime::gpu::DevicePtr::NULL,
                std::time::Instant::now(),
                None,
                None,
                None,
                None,
                None,
                &[],
                false,
                false,
            );
        }
        assert_eq!(
            active[0].output_tokens,
            vec![
                THINK_TOK,
                THINK_TOK,
                49,
                50,
                EOM_ID,
                START_ID,
                ASSISTANT_TOK,
                TO_TOK,
                EQ_USER_TOK,
                MESSAGE_ID,
            ]
        );
        assert!(!active[0].inside_thinking);
        assert!(!has_post_close_ban(&active[0]));
    }

    // 2. `ToolChoice::Specific` (`ChannelClosePolicy::SpecificTool`): forces `to=<fn><|message|>`.
    {
        let m = model();
        let (mut a, _rx) = thinking_seq(2, 100);
        a.think_end_token = None;
        let specific_tail: Arc<[u32]> = Arc::from(vec![
            EOM_ID,
            START_ID,
            ASSISTANT_TOK,
            TO_TOK,
            EQ_FN_TOK,
            MESSAGE_ID,
        ]);
        a.channel_close.policy = ChannelClosePolicy::SpecificTool(specific_tail);
        let mut active = vec![a];
        for _ in 0..10 {
            crate::scheduler::process_decode_logits(
                &m,
                &mut active,
                spark_runtime::gpu::DevicePtr::NULL,
                std::time::Instant::now(),
                None,
                None,
                None,
                None,
                None,
                &[],
                false,
                false,
            );
        }
        assert_eq!(
            active[0].output_tokens,
            vec![
                THINK_TOK,
                THINK_TOK,
                49,
                50,
                EOM_ID,
                START_ID,
                ASSISTANT_TOK,
                TO_TOK,
                EQ_FN_TOK,
                MESSAGE_ID,
            ]
        );
        assert!(!active[0].inside_thinking);
        assert!(!has_post_close_ban(&active[0]));
    }

    // 3. `tools_active` (`ChannelClosePolicy::ToolOpen`): forces `assistant to`,
    //    then bans `=self` on step 0 (`AfterTo`) and `self`/`thought` on step 1
    //    if standalone `=` was emitted (`AfterEq`), then clears to `Inactive`.
    {
        let m = model();
        let (mut a, _rx) = thinking_seq(2, 100);
        a.think_end_token = None;
        a.channel_close.policy = ChannelClosePolicy::ToolOpen;
        let mut active = vec![a];
        // 2 thinking + 2 nudge + 4 tool_open_close = 8 steps to close on `TO_TOK`.
        for _ in 0..8 {
            crate::scheduler::process_decode_logits(
                &m,
                &mut active,
                spark_runtime::gpu::DevicePtr::NULL,
                std::time::Instant::now(),
                None,
                None,
                None,
                None,
                None,
                &[],
                false,
                false,
            );
        }
        assert_eq!(
            active[0].output_tokens,
            vec![
                THINK_TOK,
                THINK_TOK,
                49,
                50,
                EOM_ID,
                START_ID,
                ASSISTANT_TOK,
                TO_TOK,
            ]
        );
        assert!(!active[0].inside_thinking);
        assert_eq!(
            active[0].channel_close.post_close_guard,
            PostCloseHeaderGuard::AfterTo
        );
        assert_eq!(post_close_banned_tokens(&active[0]), vec![EQ_SELF_TOK]);

        // Step 8: model wants `=self` (+10.0) over `=` (+6.0); guard masks `=self`,
        // forcing `=` and transitioning to `AfterEq`.
        let mut row_after_to = vec![-10.0f32; 64];
        row_after_to[EQ_SELF_TOK as usize] = 10.0;
        row_after_to[EQ_TOK as usize] = 6.0;
        *m.host_logits.lock().unwrap() = row_after_to;
        crate::scheduler::process_decode_logits(
            &m,
            &mut active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            None,
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
        assert_eq!(active[0].output_tokens.last(), Some(&EQ_TOK));
        assert_eq!(
            active[0].channel_close.post_close_guard,
            PostCloseHeaderGuard::AfterEq
        );
        assert_eq!(
            post_close_banned_tokens(&active[0]),
            vec![SELF_TOK, THOUGHT_TOK]
        );

        // Step 9: model wants `thought` (+10.0) and `self` (+9.0) over `FN_NAME_TOK` (+5.0);
        // guard masks both, forcing `FN_NAME_TOK` and clearing to `Inactive`.
        let mut row_after_eq = vec![-10.0f32; 64];
        row_after_eq[THOUGHT_TOK as usize] = 10.0;
        row_after_eq[SELF_TOK as usize] = 9.0;
        row_after_eq[FN_NAME_TOK as usize] = 5.0;
        *m.host_logits.lock().unwrap() = row_after_eq;
        crate::scheduler::process_decode_logits(
            &m,
            &mut active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            None,
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
        assert_eq!(active[0].output_tokens.last(), Some(&FN_NAME_TOK));
        assert_eq!(
            active[0].channel_close.post_close_guard,
            PostCloseHeaderGuard::Inactive
        );
        assert!(!has_post_close_ban(&active[0]));
    }

    // 4. Direct merged recipient token (e.g. `=get`) clears `AfterTo` immediately.
    {
        let (mut a, _rx) = thinking_seq(2, 100);
        a.inside_thinking = false;
        a.think_ended = true;
        a.channel_close.post_close_guard = PostCloseHeaderGuard::AfterTo;
        on_post_close_content_token(&mut a, EQ_FN_TOK);
        assert_eq!(
            a.channel_close.post_close_guard,
            PostCloseHeaderGuard::Inactive
        );
    }

    // 5. Sidecar request registry round-trip and discard.
    {
        let (req, _rx) = crate::scheduler::test_fixtures::blocking_request(vec![1, 2, 3]);
        register_request_channel_close(&req, ChannelClosePolicy::ToolOpen);
        let state = take_request_channel_close(&req);
        assert_eq!(state.policy, ChannelClosePolicy::ToolOpen);
        assert_eq!(
            take_request_channel_close(&req).policy,
            ChannelClosePolicy::User
        );

        let (req2, _rx2) = crate::scheduler::test_fixtures::blocking_request(vec![4, 5, 6]);
        register_request_channel_close(&req2, ChannelClosePolicy::ToolOpen);
        discard_request_channel_close(&req2);
        assert_eq!(
            take_request_channel_close(&req2).policy,
            ChannelClosePolicy::User
        );
    }

    set_test_tokens(None);
}

#[test]
fn muse_glimmer_spontaneous_to_self_under_thinking_off_tracks_reasoning_refunds_remaining_and_caps()
{
    use crate::muse_glimmer::{
        EOM_ID, MESSAGE_ID, PostCloseThoughtBan, START_ID, TestServingGuard,
    };

    const TO_TOK: u32 = 10;
    const EQ_SELF_TOK: u32 = 11;
    const EQ_FN_TOK: u32 = 12;
    const ASSISTANT_TOK: u32 = 52;
    const VOCAB: usize = (MESSAGE_ID as usize) + 8;

    assert_eq!(
        resolve_muse_glimmer_spontaneous_think_budget(262_144, Some(24), 4096),
        24
    );
    assert_eq!(
        resolve_muse_glimmer_spontaneous_think_budget(262_144, None, 4096),
        DEFAULT_MUSE_GLIMMER_THINKING_OFF_BUDGET
    );
    assert_eq!(
        resolve_muse_glimmer_spontaneous_think_budget(262_144, None, 40),
        20
    );

    let _serving = TestServingGuard::with_thought_headers_and_ban(
        true,
        vec![vec![TO_TOK, EQ_SELF_TOK]],
        PostCloseThoughtBan {
            after_to: vec![EQ_SELF_TOK],
            eq_token: None,
            after_eq: vec![],
        },
    );
    let nudge_prefix: Arc<[u32]> = Arc::from(vec![49u32, 50]);
    let user_close: Arc<[u32]> = Arc::from(vec![
        EOM_ID,
        START_ID,
        ASSISTANT_TOK,
        TO_TOK,
        54,
        MESSAGE_ID,
    ]);
    let tool_open_close: Arc<[u32]> = Arc::from(vec![EOM_ID, START_ID, ASSISTANT_TOK, TO_TOK]);
    set_test_channel_close_with_tool_open(Some(nudge_prefix), user_close, Some(tool_open_close));

    // 1. Plain decode + streaming: spontaneous ` to=self<|message|>` under `enable_thinking=false`
    //    and `tools_active=true` (`ChannelClosePolicy::ToolOpen`).
    let m = crate::scheduler::test_fixtures::model::recording();
    let (tx, mut rx) = tokio::sync::mpsc::channel(32);
    let mut a = crate::scheduler::test_fixtures::active_seq(
        crate::scheduler::ResponseSink::Streaming(tx),
        0,
    );
    a.output_tokens.clear();
    a.max_output_tokens = 200;
    a.remaining = 200;
    a.enable_thinking = false;
    a.inside_thinking = false;
    a.think_ended = false;
    a.think_end_token = None;
    a.thinking_budget = None;
    a.spontaneous_think_budget = 5;
    a.content_started = false;
    a.content_tokens = 0;
    a.channel_close.policy = ChannelClosePolicy::ToolOpen;

    let mut active = vec![a];
    let step_tok = |active: &mut Vec<crate::scheduler::ActiveSeq>, tok: u32| {
        *m.argmax.lock().unwrap() = vec![tok];
        let mut row = vec![-10.0f32; VOCAB];
        row[tok as usize] = 10.0;
        *m.host_logits.lock().unwrap() = row;
        crate::scheduler::process_decode_logits(
            &m,
            active,
            spark_runtime::gpu::DevicePtr::NULL,
            std::time::Instant::now(),
            None,
            None,
            None,
            None,
            None,
            &[],
            false,
            false,
        );
    };

    // Emit header ` to`, `=self`, `<|message|>`.
    step_tok(&mut active, TO_TOK);
    step_tok(&mut active, EQ_SELF_TOK);
    assert!(!active[0].inside_thinking);
    assert_eq!(active[0].remaining, 198);

    step_tok(&mut active, MESSAGE_ID);
    assert!(
        active[0].inside_thinking,
        "spontaneous to=self<|message|> must enter inside_thinking"
    );
    assert_eq!(
        active[0].remaining, 200,
        "initial header tokens must be refunded to remaining so max_tokens is not burned"
    );
    assert_eq!(active[0].thinking_tokens, 3);
    assert_eq!(active[0].thinking_budget, Some(5));

    // Emit 2 thinking tokens -> hits cap 5 -> arms bare tool-open close (no English nudge
    // prefix because `enable_thinking == false`).
    step_tok(&mut active, THINK_TOK);
    assert_eq!(active[0].thinking_tokens, 4);
    assert_eq!(active[0].remaining, 200);
    assert!(!active[0].force_end_thinking);

    step_tok(&mut active, THINK_TOK);
    assert_eq!(active[0].thinking_tokens, 5);
    assert!(active[0].force_end_thinking);
    assert_eq!(forced_token(&active[0]), Some(EOM_ID));

    // Next 4 steps emit bare `<|eom|><|start|>assistant to` and close thinking with guard armed.
    for expected in [EOM_ID, START_ID, ASSISTANT_TOK, TO_TOK] {
        step_tok(&mut active, THINK_TOK);
        assert_eq!(active[0].output_tokens.last(), Some(&expected));
    }
    assert!(!active[0].inside_thinking);
    assert!(active[0].think_ended);
    assert_eq!(
        active[0].channel_close.post_close_guard,
        PostCloseHeaderGuard::AfterTo
    );

    // Every token MUST have streamed as `StreamEvent::Token` (never suppressed on Muse Glimmer)
    // so `MuseGlimmerRouter` tracks channel boundaries cleanly.
    let mut streamed = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        match ev {
            crate::api::StreamEvent::Token(t) => streamed.push(t),
            _ => panic!("Muse Glimmer must not suppress stream tokens (got non-Token StreamEvent)"),
        }
    }
    assert_eq!(
        streamed,
        vec![
            TO_TOK,
            EQ_SELF_TOK,
            MESSAGE_ID,
            THINK_TOK,
            THINK_TOK,
            EOM_ID,
            START_ID,
            ASSISTANT_TOK,
            TO_TOK,
        ]
    );

    // 2. Speculative `emit_token` path enters spontaneous thinking identically, while
    //    direct `to=<fn><|message|>` stays outside thinking.
    let mut spec_self = crate::scheduler::test_fixtures::active_seq(
        crate::scheduler::ResponseSink::Blocking(None),
        0,
    );
    spec_self.output_tokens.clear();
    spec_self.max_output_tokens = 200;
    spec_self.remaining = 200;
    spec_self.enable_thinking = false;
    spec_self.inside_thinking = false;
    spec_self.think_ended = false;
    spec_self.think_end_token = None;
    spec_self.spontaneous_think_budget = 6;
    crate::scheduler::emit_step::emit_token(&mut spec_self, TO_TOK, None);
    crate::scheduler::emit_step::emit_token(&mut spec_self, EQ_SELF_TOK, None);
    crate::scheduler::emit_step::emit_token(&mut spec_self, MESSAGE_ID, None);
    assert!(spec_self.inside_thinking);
    assert_eq!(spec_self.remaining, 200);
    assert_eq!(spec_self.thinking_tokens, 3);
    assert_eq!(spec_self.thinking_budget, Some(6));

    let mut direct_tool = crate::scheduler::test_fixtures::active_seq(
        crate::scheduler::ResponseSink::Blocking(None),
        0,
    );
    direct_tool.output_tokens.clear();
    direct_tool.max_output_tokens = 200;
    direct_tool.remaining = 200;
    direct_tool.enable_thinking = false;
    direct_tool.inside_thinking = false;
    direct_tool.think_ended = false;
    direct_tool.think_end_token = None;
    crate::scheduler::emit_step::emit_token(&mut direct_tool, TO_TOK, None);
    crate::scheduler::emit_step::emit_token(&mut direct_tool, EQ_FN_TOK, None);
    crate::scheduler::emit_step::emit_token(&mut direct_tool, MESSAGE_ID, None);
    assert!(
        !direct_tool.inside_thinking,
        "direct to=<fn><|message|> under enable_thinking=false must not enter thinking"
    );
    assert_eq!(direct_tool.thinking_tokens, 0);
    assert_eq!(direct_tool.remaining, 197);

    set_test_tokens(None);
}

#[test]
fn f2_gumbel_and_dense_immediately_emit_channel_close_when_think_end_is_none() {
    use crate::muse_glimmer::{EOM_ID, MESSAGE_ID, START_ID, TestServingGuard};
    use crate::scheduler::spec_policy_accept::VerifyLogitsFormat;
    use crate::scheduler::stochastic_verify_walk::gumbel_thinking_accept;
    use crate::scheduler::think_spec_accept::ThinkSpecCtx;

    let _serving = TestServingGuard::new(true);
    let bare_close: Arc<[u32]> = Arc::from(vec![EOM_ID, START_ID, 52, MESSAGE_ID]);
    let full_close: Arc<[u32]> = Arc::from(vec![49, 50, EOM_ID, START_ID, 52, MESSAGE_ID]);
    set_test_channel_close(Some(Arc::clone(&full_close)), Arc::clone(&bare_close));

    let confident_f32_row = || {
        let mut row = vec![-12.0f32; 64];
        row[THINK_TOK as usize] = 12.0;
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes
    };

    // 1. `gumbel_thinking_accept` with `think_end_token == None`: firing F2 immediately
    //    arms channel close and emits `full_close[0]` (49) on that same row.
    let (mut g_seq, _rx) = thinking_seq(10_000, 2048);
    g_seq.think_end_token = None;
    g_seq.thinking_budget = None;
    g_seq.temperature = 0.7;
    g_seq.seed = Some(42);
    g_seq.thinking_tokens = crate::scheduler::confidence::CONFIDENCE_EARLY_STOP_MIN_THINKING;
    g_seq.consecutive_confident =
        crate::scheduler::helpers::watchdog_params().confidence_run_length - 1;

    let ctx = ThinkSpecCtx {
        enabled: true,
        code_fence_token: None,
        reflection_suppress_ids: &[],
        adaptive_sampling: false,
        honor_eos_inside_thinking: Some(false),
    };
    let row_bytes = confident_f32_row();
    let out = gumbel_thinking_accept(
        &mut g_seq,
        &[THINK_TOK],
        2,
        VerifyLogitsFormat::Fp32,
        64,
        &ctx,
        |_, buf| {
            buf.clear();
            buf.extend_from_slice(&row_bytes);
            true
        },
        |_| {},
    );
    assert!(g_seq.force_end_thinking);
    assert!(g_seq.budget_nudge.is_some());
    assert_eq!(
        out.bonus,
        Some(49),
        "gumbel_thinking_accept must emit first forced channel-close token on the F2 firing step"
    );

    // 2. Dense `process_seq_logits` with `think_end_token == None` matches identically.
    let (mut d_seq, _rx2) = thinking_seq(10_000, 2048);
    d_seq.think_end_token = None;
    d_seq.thinking_budget = None;
    d_seq.thinking_tokens = crate::scheduler::confidence::CONFIDENCE_EARLY_STOP_MIN_THINKING;
    d_seq.consecutive_confident =
        crate::scheduler::helpers::watchdog_params().confidence_run_length - 1;
    let (tok, _) = crate::scheduler::decode_logits_seq::process_seq_logits(
        &mut d_seq,
        &row_bytes,
        0,
        64,
        4,
        true,
        None,
        None,
        None,
        None,
        &[],
        false,
    );
    set_test_tokens(None);
    assert!(d_seq.force_end_thinking);
    assert!(d_seq.budget_nudge.is_some());
    assert_eq!(tok, 49);
}

#[test]
fn rejected_blocking_request_discards_channel_close_and_cannot_hijack_subsequent_identical_prompt()
{
    use crate::scheduler::PendingQueue;
    use crate::scheduler::mod_helpers::spawn_request_receiver;
    use crate::scheduler::test_fixtures::blocking_request;
    use parking_lot::{Condvar, Mutex};

    let prompt = vec![101u32, 202, 303, 404, 505, 606, 707, 808];

    // 1. Register a `ToolOpen` close policy on a blocking request, enqueue it
    //    into a `RequestReceiver` (recording enqueue time too), then drop the
    //    receiver so `request_receiver::reject` runs on shutdown.
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    let pending = Arc::new((
        Mutex::new(PendingQueue {
            requests: Vec::new(),
            closed: false,
        }),
        Condvar::new(),
    ));
    let receiver = spawn_request_receiver(rx, Arc::clone(&pending), 4);

    let (req1, resp_rx1) = blocking_request(prompt.clone());
    let key1 = register_request_channel_close(&req1, ChannelClosePolicy::ToolOpen);
    crate::scheduler::admission::record_pending_enqueued(&req1, std::time::Instant::now());
    tx.try_send(req1).expect("enqueue req1");

    // Wait until the receiver has moved `req1` into `pending`.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        if !pending.0.lock().requests.is_empty() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for receiver to buffer req1"
        );
        std::thread::yield_now();
    }

    // Dropping the receiver runs `request_receiver::reject(req1)` and delivers
    // the shutdown error while discarding both sidecar entries.
    drop(receiver);
    assert!(
        resp_rx1.blocking_recv().expect("error delivered").is_err(),
        "rejected request must receive scheduler-stopped error"
    );
    assert!(
        !request_channel_close_registry().lock().contains_key(&key1),
        "request_receiver::reject must discard registered ChannelClosePolicy"
    );

    // 2. Submit a subsequent identical-prompt blocking request (with default
    //    `ChannelClosePolicy::User`, never calling `register_request_channel_close`).
    //    Even if the allocator reuses the exact heap buffer address, it must
    //    NOT inherit `req1`'s discarded `ToolOpen` policy.
    let (req2, _resp_rx2) = blocking_request(prompt.clone());
    assert!(
        crate::scheduler::admission::take_pending_enqueued(&req2).is_none(),
        "rejected request's enqueue timestamp must not leak onto a later request"
    );
    assert_eq!(
        take_request_channel_close(&req2).policy,
        ChannelClosePolicy::User,
        "subsequent identical-prompt request must never be hijacked by a rejected request's close policy"
    );

    // 3. Even before discard, `RequestCloseKey` distinguishes mutated prompt
    //    contents sharing the same allocation pointer and length.
    let (mut req_a, _rx_a) = blocking_request(prompt);
    let key_before = request_close_key(&req_a);
    if let crate::api::InferenceRequest::Blocking { prompt_tokens, .. } = &mut req_a {
        prompt_tokens[0] = 999;
    }
    let key_after = request_close_key(&req_a);
    assert_ne!(
        key_before, key_after,
        "RequestCloseKey must fold prompt_tokens content hash against heap-pointer reuse"
    );
}
