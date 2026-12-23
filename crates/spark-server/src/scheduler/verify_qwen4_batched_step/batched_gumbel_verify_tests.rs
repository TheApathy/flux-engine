// SPDX-License-Identifier: AGPL-3.0-only

use super::{
    presample_batched_gumbel_frame_ragged_with_policy, presample_batched_gumbel_frame_with_policy,
    stage_batched_gumbel_frame_if_eligible_with_policy,
};
use crate::scheduler::spec_policy_accept::{
    batched_gumbel_seq_eligible, presample_single_seq_gumbel_with_policy,
    presampled_content_row_ok, run_dflash_content_accept_at_row_with_presampled,
    stage_single_seq_gumbel_if_eligible_with_policy,
};
use crate::scheduler::stochastic_verify_walk::{
    SpecVerifyPolicy, run_gumbel_thinking_accept_at_row,
};
use crate::scheduler::think_spec_accept::{
    presampled_thinking_row_ok, run_dflash_thinking_accept_at_row_with_presampled,
};
use crate::scheduler::{ActiveSeq, ResponseSink, ThinkSpecCtx};
use anyhow::Result;
use spark_model::traits::{Model, SequenceState};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::sampler::device_topk::GumbelVerifyRowSpec;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const VOCAB: usize = 128;
const THINK_START: u32 = 4;
const THINK_END: u32 = 5;
const TOOL_CALL: u32 = 6;
const EOS_ID: u32 = 127;
const LOGITS_BASE: u64 = 0x20_0000;

fn think_ctx<'a>(enabled: bool, suppress: &'a [u32], adaptive: bool) -> ThinkSpecCtx<'a> {
    ThinkSpecCtx {
        enabled,
        code_fence_token: None,
        reflection_suppress_ids: suppress,
        adaptive_sampling: adaptive,
        honor_eos_inside_thinking: Some(false),
    }
}

fn make_gumbel_seq(slot: usize, inside_thinking: bool, seed: u64) -> ActiveSeq {
    let mut a = crate::scheduler::test_fixtures::active_seq(ResponseSink::Blocking(None), slot);
    a.seq.prompt_len = 8;
    a.seq.seq_len = 8;
    a.output_tokens.clear();
    a.temperature = 0.8;
    a.top_k = 20;
    a.top_p = 0.95;
    a.min_p = 0.0;
    a.top_n_sigma = 0.0;
    a.repetition_penalty = 1.0;
    a.presence_penalty = 0.0;
    a.frequency_penalty = 0.0;
    a.lz_penalty = 0.0;
    a.dry_multiplier = 0.0;
    a.logit_bias.clear();
    a.seed = Some(seed);
    a.max_output_tokens = 200;
    a.remaining = 200;
    a.eos_tokens = vec![EOS_ID];
    a.inside_thinking = inside_thinking;
    a.enable_thinking = inside_thinking;
    a.think_ended = !inside_thinking;
    a.think_just_ended = false;
    a.think_start_token = Some(THINK_START);
    a.think_end_token = Some(THINK_END);
    a.tool_call_start_token = Some(TOOL_CALL);
    a
}

fn bf16_row_with_masked_leader(masked: u32, fallback_tok: u32) -> Vec<u8> {
    let mut f32s = vec![-8.0f32; VOCAB];
    f32s[masked as usize] = 50.0;
    f32s[fallback_tok as usize] = 40.0;
    f32s.into_iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

struct MockGumbelModel {
    inner: Box<dyn Model>,
    rows_bf16: Vec<Vec<u8>>,
    gumbel_calls: AtomicUsize,
    recorded_reqs: Mutex<Vec<Vec<GumbelVerifyRowSpec>>>,
    staged_reqs: Mutex<Vec<Vec<GumbelVerifyRowSpec>>>,
    in_graph_tokens: Mutex<Option<Vec<u32>>>,
    d2h_calls: AtomicUsize,
    return_none: bool,
}

impl MockGumbelModel {
    fn new(rows_bf16: Vec<Vec<u8>>, return_none: bool) -> Self {
        Self {
            inner: Box::new(crate::scheduler::test_fixtures::model::recording()),
            rows_bf16,
            gumbel_calls: AtomicUsize::new(0),
            recorded_reqs: Mutex::new(Vec::new()),
            staged_reqs: Mutex::new(Vec::new()),
            in_graph_tokens: Mutex::new(None),
            d2h_calls: AtomicUsize::new(0),
            return_none,
        }
    }
}

impl Model for MockGumbelModel {
    fn prefill(&self, t: &[u32], s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
        self.inner.prefill(t, s, st)
    }
    fn prefill_chunk(
        &self,
        t: &[u32],
        s: &mut SequenceState,
        o: usize,
        l: usize,
        last: bool,
        st: u64,
    ) -> Result<DevicePtr> {
        self.inner.prefill_chunk(t, s, o, l, last, st)
    }
    fn decode(&self, t: u32, s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
        self.inner.decode(t, s, st)
    }
    fn decode_batch(&self, t: &[u32], s: &mut [&mut SequenceState], st: u64) -> Result<DevicePtr> {
        self.inner.decode_batch(t, s, st)
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn bind_gpu_to_thread(&self) -> Result<()> {
        Ok(())
    }
    fn synchronize_stream(&self, _: u64) -> Result<()> {
        Ok(())
    }
    fn alloc_sequence(&self) -> Result<SequenceState> {
        self.inner.alloc_sequence()
    }
    fn free_sequence(&self, s: &mut SequenceState) -> Result<()> {
        self.inner.free_sequence(s)
    }
    fn compact_sequence(&self, s: &mut SequenceState, k: usize) -> Result<bool> {
        self.inner.compact_sequence(s, k)
    }
    fn cache_sequence(&self, s: &SequenceState) {
        self.inner.cache_sequence(s)
    }
    fn logits_buffer_ptr(&self) -> DevicePtr {
        DevicePtr(LOGITS_BASE)
    }
    fn copy_logits_to_host(&self, ptr: DevicePtr, out: &mut [u8]) -> Result<()> {
        self.d2h_calls.fetch_add(1, Ordering::SeqCst);
        let row_bytes = VOCAB * 2;
        let byte_off = (ptr.0 - LOGITS_BASE) as usize;
        let start_row = byte_off / row_bytes;
        let count_rows = out.len() / row_bytes;
        for r in 0..count_rows {
            let src = &self.rows_bf16[start_row + r];
            out[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(src);
        }
        Ok(())
    }
    fn argmax_on_device(&self, p: DevicePtr, st: u64) -> Result<u32> {
        self.inner.argmax_on_device(p, st)
    }
    fn argmax_batch(&self, p: DevicePtr, n: usize, st: u64) -> Result<Vec<u32>> {
        self.inner.argmax_batch(p, n, st)
    }
    fn sample_gumbel_verify_rows_batched(
        &self,
        logits_base: DevicePtr,
        vocab_stride: usize,
        reqs: &[GumbelVerifyRowSpec],
    ) -> Result<Option<Vec<u32>>> {
        assert_eq!(logits_base, DevicePtr(LOGITS_BASE));
        assert_eq!(vocab_stride, VOCAB);
        self.gumbel_calls.fetch_add(1, Ordering::SeqCst);
        self.recorded_reqs.lock().unwrap().push(reqs.to_vec());
        if self.return_none {
            return Ok(None);
        }
        Ok(Some(
            reqs.iter().map(|r| 20 + (r.row_idx as u32 % 50)).collect(),
        ))
    }
    fn stage_next_verify_gumbel_rows(&self, reqs: &[GumbelVerifyRowSpec]) {
        self.staged_reqs.lock().unwrap().push(reqs.to_vec());
    }
    fn take_in_graph_gumbel_verify_tokens(&self) -> Option<Vec<u32>> {
        self.in_graph_tokens.lock().unwrap().take()
    }
    fn hidden_after_norm(&self) -> DevicePtr {
        DevicePtr::NULL
    }
    fn decode_verify(&self, t: &[u32], s: &mut SequenceState, st: u64) -> Result<Vec<u32>> {
        self.inner.decode_verify(t, s, st)
    }
    fn run_mtp_propose_multi(
        &self,
        tok: u32,
        pos: usize,
        k: usize,
        s: &mut SequenceState,
        st: u64,
        mask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        Model::run_mtp_propose_multi(&*self.inner, tok, pos, k, s, st, mask)
    }
    fn trim_proposer_state(&self, s: &mut SequenceState, n: usize, st: u64) -> Result<()> {
        self.inner.trim_proposer_state(s, n, st)
    }
    fn decode_verify_graphed(
        &self,
        t: &[u32; 2],
        s: &mut SequenceState,
        st: u64,
    ) -> Result<[u32; 2]> {
        self.inner.decode_verify_graphed(t, s, st)
    }
    fn decode_verify_graphed_k3(
        &self,
        t: &[u32; 3],
        s: &mut SequenceState,
        st: u64,
    ) -> Result<[u32; 3]> {
        self.inner.decode_verify_graphed_k3(t, s, st)
    }
    fn decode_verify_graphed_k4(
        &self,
        t: &[u32; 4],
        s: &mut SequenceState,
        st: u64,
    ) -> Result<[u32; 4]> {
        self.inner.decode_verify_graphed_k4(t, s, st)
    }
    fn checkpoint_ssm_states(&self, s: &mut SequenceState) -> Result<()> {
        self.inner.checkpoint_ssm_states(s)
    }
    fn rollback_ssm_states(&self, s: &mut SequenceState, n: usize) -> Result<()> {
        self.inner.rollback_ssm_states(s, n)
    }
    fn has_ssm_layers(&self) -> bool {
        false
    }
    fn generate_speculative(
        &self,
        p: &[u32],
        sp: &spark_runtime::sampler::SamplingParams,
        nd: usize,
    ) -> Result<spark_model::engine::GenerateResult> {
        self.inner.generate_speculative(p, sp, nd)
    }
    fn has_proposer(&self) -> bool {
        true
    }
    fn has_self_speculative(&self) -> bool {
        false
    }
    fn decode_draft(&self, t: u32, s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
        self.inner.decode_draft(t, s, st)
    }
    fn save_hidden_for_mtp(&self, r: usize, st: u64) -> Result<()> {
        self.inner.save_hidden_for_mtp(r, st)
    }
    fn run_mtp_propose(
        &self,
        t: u32,
        p: usize,
        s: &mut SequenceState,
        st: u64,
    ) -> Result<Option<u32>> {
        self.inner.run_mtp_propose(t, p, s, st)
    }
}

#[test]
fn batched_gumbel_eligibility_enforces_every_lossless_guard() {
    let ctx = think_ctx(true, &[], false);
    let thinking = make_gumbel_seq(0, true, 100);
    let content = make_gumbel_seq(1, false, 200);
    assert!(batched_gumbel_seq_eligible(&thinking, 5, &ctx));
    assert!(batched_gumbel_seq_eligible(&content, 5, &ctx));

    // Full-vocab with top_p >= 1.0 is allowed; top_k==0 with top_p < 1.0 is not.
    let mut full_vocab = make_gumbel_seq(1, false, 200);
    full_vocab.top_k = 0;
    full_vocab.top_p = 1.0;
    assert!(batched_gumbel_seq_eligible(&full_vocab, 5, &ctx));
    full_vocab.top_p = 0.95;
    assert!(!batched_gumbel_seq_eligible(&full_vocab, 5, &ctx));

    // Every single lossless exclusion must reject in both content and thinking.
    let check_ineligible = |mutate: fn(&mut ActiveSeq), label: &str| {
        let mut sc = make_gumbel_seq(1, false, 200);
        mutate(&mut sc);
        assert!(
            !batched_gumbel_seq_eligible(&sc, 5, &ctx),
            "expected ineligible in content: {label}"
        );
        let mut st = make_gumbel_seq(0, true, 100);
        mutate(&mut st);
        assert!(
            !batched_gumbel_seq_eligible(&st, 5, &ctx),
            "expected ineligible in thinking: {label}"
        );
    };
    check_ineligible(|s| s.temperature = 0.0, "greedy");
    check_ineligible(|s| s.temperature = f32::NAN, "nan_temp");
    check_ineligible(|s| s.min_p = 0.05, "min_p");
    check_ineligible(|s| s.top_n_sigma = 1.5, "top_n_sigma");
    check_ineligible(|s| s.presence_penalty = 0.2, "presence_penalty");
    check_ineligible(|s| s.frequency_penalty = 0.1, "frequency_penalty");
    check_ineligible(|s| s.repetition_penalty = 1.1, "repetition_penalty");
    check_ineligible(|s| s.lz_penalty = 0.3, "lz_penalty");
    check_ineligible(|s| s.dry_multiplier = 0.5, "dry_multiplier");
    check_ineligible(|s| s.logit_bias = vec![(10, -2.0)], "logit_bias");
    check_ineligible(|s| s.top_logprobs = Some(2), "logprobs");
    check_ineligible(|s| s.top_p = 0.0, "top_p_zero");
    check_ineligible(|s| s.top_k = 257, "top_k_over_256");

    // Context-level guards.
    assert!(!batched_gumbel_seq_eligible(
        &thinking,
        5,
        &think_ctx(true, &[9], false)
    ));
    assert!(!batched_gumbel_seq_eligible(
        &thinking,
        5,
        &think_ctx(true, &[], true)
    ));
    assert!(!batched_gumbel_seq_eligible(
        &thinking,
        5,
        &think_ctx(false, &[], false)
    ));

    // Thinking budget exact boundary: `thinking_tokens + k_verify <= budget` is ok; `>` is not.
    let mut budgeted = make_gumbel_seq(0, true, 100);
    budgeted.thinking_budget = Some(100);
    budgeted.thinking_tokens = 95;
    assert!(batched_gumbel_seq_eligible(&budgeted, 5, &ctx));
    budgeted.thinking_tokens = 96;
    assert!(!batched_gumbel_seq_eligible(&budgeted, 5, &ctx));

    // Thinking answer-runway exact boundary (`max_output_tokens = 200` -> runway 100):
    // frames approaching cutoff stay eligible (mid-frame crossing is caught row-by-row
    // by `emit_step` + `presampled_thinking_row_ok`), while row 0 at/past cutoff rejects.
    let mut runway = make_gumbel_seq(0, true, 100);
    runway.thinking_budget = None;
    runway.max_output_tokens = 200;
    runway.output_tokens = vec![10; 99];
    assert!(batched_gumbel_seq_eligible(&runway, 5, &ctx));
    runway.output_tokens = vec![10; 100];
    assert!(!batched_gumbel_seq_eligible(&runway, 5, &ctx));

    // Content phase-specific guards.
    let mut c = make_gumbel_seq(1, false, 200);
    c.think_just_ended = true;
    assert!(!batched_gumbel_seq_eligible(&c, 5, &ctx));
    c.think_just_ended = false;
    c.suppress_tool_call = true;
    assert!(!batched_gumbel_seq_eligible(&c, 5, &ctx));
    c.suppress_tool_call = false;
    c.require_tool_call = true;
    assert!(!batched_gumbel_seq_eligible(&c, 5, &ctx));
    c.require_tool_call = false;
    c.min_tokens = 10;
    assert!(!batched_gumbel_seq_eligible(&c, 5, &ctx));
}

#[test]
fn presampled_dynamic_guards_invalidate_on_state_transition_and_masked_tokens() {
    let ctx = think_ctx(true, &[], false);
    let mut t = make_gumbel_seq(0, true, 10);
    let pos = crate::scheduler::stochastic_verify_walk::seq_abs_pos(&t);
    assert!(presampled_thinking_row_ok(&t, 12, VOCAB, pos, &ctx));
    assert!(!presampled_thinking_row_ok(&t, TOOL_CALL, VOCAB, pos, &ctx));
    assert!(!presampled_thinking_row_ok(
        &t,
        VOCAB as u32,
        VOCAB,
        pos,
        &ctx
    ));
    assert!(!presampled_thinking_row_ok(&t, 12, VOCAB, pos + 1, &ctx));
    t.force_end_thinking = true;
    assert!(!presampled_thinking_row_ok(&t, 12, VOCAB, pos, &ctx));
    t.force_end_thinking = false;
    t.inside_thinking = false;
    assert!(!presampled_thinking_row_ok(&t, 12, VOCAB, pos, &ctx));

    let mut c = make_gumbel_seq(1, false, 20);
    let cpos = crate::scheduler::stochastic_verify_walk::seq_abs_pos(&c);
    assert!(presampled_content_row_ok(&c, 12, VOCAB, cpos, &ctx));
    assert!(!presampled_content_row_ok(
        &c,
        THINK_START,
        VOCAB,
        cpos,
        &ctx
    ));
    assert!(!presampled_content_row_ok(&c, THINK_END, VOCAB, cpos, &ctx));
    assert!(!presampled_content_row_ok(
        &c,
        VOCAB as u32,
        VOCAB,
        cpos,
        &ctx
    ));
    assert!(!presampled_content_row_ok(&c, 12, VOCAB, cpos + 1, &ctx));
    c.suppress_tool_call = true;
    assert!(!presampled_content_row_ok(&c, 12, VOCAB, cpos, &ctx));
}

#[test]
fn presample_batched_gumbel_frame_collects_eligible_rows_in_one_call() {
    let ctx = think_ctx(true, &[], false);
    let s0 = make_gumbel_seq(0, true, 111);
    let mut s1 = make_gumbel_seq(1, false, 222);
    s1.presence_penalty = 0.5; // ineligible
    let s2 = make_gumbel_seq(2, false, 333);
    let active = [s0, s1, s2];
    let idxs = [0usize, 1, 2];
    let model = MockGumbelModel::new(Vec::new(), false);

    // Non-Gumbel policy does zero GPU calls.
    assert!(
        presample_batched_gumbel_frame_with_policy(
            &model,
            &active,
            &idxs,
            5,
            &ctx,
            SpecVerifyPolicy::Argmax,
        )
        .unwrap()
        .is_none()
    );
    assert_eq!(model.gumbel_calls.load(Ordering::SeqCst), 0);

    // Gumbel policy launches ONE call with 10 rows: seq 0 (`0..5`) + seq 2 (`10..15`).
    let frame = presample_batched_gumbel_frame_with_policy(
        &model,
        &active,
        &idxs,
        5,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    )
    .unwrap()
    .expect("batched gumbel frame must engage");
    assert_eq!(model.gumbel_calls.load(Ordering::SeqCst), 1);
    assert_eq!(frame.seq_offsets, vec![Some(0), None, Some(5)]);
    assert_eq!(frame.tokens.len(), 10);
    let recorded = model.recorded_reqs.lock().unwrap();
    let row_idxs: Vec<usize> = recorded[0].iter().map(|r| r.row_idx).collect();
    assert_eq!(row_idxs, vec![0, 1, 2, 3, 4, 10, 11, 12, 13, 14]);
    assert_eq!(recorded[0][0].abs_pos, 8);
    assert_eq!(recorded[0][4].abs_pos, 12);
    assert_eq!(recorded[0][5].abs_pos, 8);
    assert_eq!(recorded[0][9].abs_pos, 12);

    // Unsupported model (`Ok(None)`) returns `Ok(None)` cleanly.
    let unsupported = MockGumbelModel::new(Vec::new(), true);
    assert!(
        presample_batched_gumbel_frame_with_policy(
            &unsupported,
            &active,
            &idxs,
            5,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn presample_batched_gumbel_frame_ragged_indexes_cumulative_row_bases_and_k1() {
    let ctx = think_ctx(true, &[], false);
    let s0 = make_gumbel_seq(0, true, 111); // K=7, row_base=0 (eligible)
    let mut s1 = make_gumbel_seq(1, false, 222);
    s1.presence_penalty = 0.5; // K=3, row_base=7 (ineligible -> skipped)
    let s2 = make_gumbel_seq(2, false, 333); // K=1, row_base=10 (anchor-only eligible)
    let s3 = make_gumbel_seq(3, false, 444); // K=5, row_base=11 (eligible)
    let active = [s0, s1, s2, s3];
    let idxs = [0usize, 1, 2, 3];
    let k_per_seq = [7usize, 3, 1, 5];
    let row_bases = [0usize, 7, 10, 11];
    let model = MockGumbelModel::new(Vec::new(), false);

    let frame = presample_batched_gumbel_frame_ragged_with_policy(
        &model,
        &active,
        &idxs,
        &k_per_seq,
        &row_bases,
        &ctx,
        None,
        SpecVerifyPolicy::Gumbel,
    )
    .unwrap()
    .expect("ragged batched gumbel frame must engage");

    assert_eq!(model.gumbel_calls.load(Ordering::SeqCst), 1);
    assert_eq!(frame.seq_offsets, vec![Some(0), None, Some(7), Some(8)]);
    assert_eq!(frame.tokens.len(), 7 + 1 + 5);
    let recorded = model.recorded_reqs.lock().unwrap();
    let row_idxs: Vec<usize> = recorded[0].iter().map(|r| r.row_idx).collect();
    assert_eq!(row_idxs, vec![0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15]);
    // Verify abs_pos resets cleanly for each sequence (K=1 has single abs_pos=8).
    assert_eq!(recorded[0][0].abs_pos, 8);
    assert_eq!(recorded[0][6].abs_pos, 14);
    assert_eq!(recorded[0][7].abs_pos, 8);
    assert_eq!(recorded[0][8].abs_pos, 8);
    assert_eq!(recorded[0][12].abs_pos, 12);
}

#[test]
fn presampled_walk_uses_zero_d2h_and_falls_back_cleanly_on_boundary_or_mask() {
    let ctx = think_ctx(true, &[], false);

    // A. Normal thinking walk accepting 2 drafts + bonus -> 0 logits D2H!
    {
        let model = MockGumbelModel::new(Vec::new(), false);
        let mut a = make_gumbel_seq(0, true, 10);
        let out = run_dflash_thinking_accept_at_row_with_presampled(
            &model,
            &mut a,
            0,
            &[10, 11],
            &[99, 99, 99],
            &ctx,
            Some(&[10, 11, 12]),
        )
        .unwrap();
        assert_eq!(model.d2h_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            (out.num_accepted, out.bonus, out.consumed_rows),
            (2, Some(12), 3)
        );
        assert_eq!(a.output_tokens, vec![10, 11, 12]);
        assert!(a.inside_thinking);
    }

    // B. `</think>` boundary ends thinking cleanly on that row with 0 logits D2H.
    {
        let model = MockGumbelModel::new(Vec::new(), false);
        let mut a = make_gumbel_seq(0, true, 11);
        let out = run_dflash_thinking_accept_at_row_with_presampled(
            &model,
            &mut a,
            0,
            &[10, THINK_END],
            &[99, 99, 99],
            &ctx,
            Some(&[10, THINK_END, 25]),
        )
        .unwrap();
        assert_eq!(model.d2h_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            (out.num_accepted, out.bonus, out.consumed_rows),
            (1, Some(THINK_END), 2)
        );
        assert!(!a.inside_thinking);
        assert!(a.think_ended);
        assert_eq!(a.output_tokens, vec![10, THINK_END]);
    }

    // C. Masked `<tool_call>` in pre-sampled row 1 invalidates and falls back to D2H.
    {
        let rows = vec![
            bf16_row_with_masked_leader(TOOL_CALL, 31),
            bf16_row_with_masked_leader(TOOL_CALL, 33),
            bf16_row_with_masked_leader(TOOL_CALL, 35),
        ];
        let model = MockGumbelModel::new(rows, false);
        let mut a = make_gumbel_seq(0, true, 12);
        let out = run_dflash_thinking_accept_at_row_with_presampled(
            &model,
            &mut a,
            0,
            &[10, 15],
            &[99, 99, 99],
            &ctx,
            Some(&[10, TOOL_CALL, 20]),
        )
        .unwrap();
        assert_eq!(model.d2h_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            (out.num_accepted, out.bonus, out.consumed_rows),
            (1, Some(33), 2)
        );
        assert_eq!(a.output_tokens, vec![10, 33]);
    }

    // D. Masked `</think>` in post-think content row 0 invalidates and falls back to D2H.
    {
        let rows = vec![
            bf16_row_with_masked_leader(THINK_END, 44),
            bf16_row_with_masked_leader(THINK_END, 45),
        ];
        let model = MockGumbelModel::new(rows, false);
        let mut a = make_gumbel_seq(1, false, 13);
        let out = run_dflash_content_accept_at_row_with_presampled(
            &model,
            &mut a,
            0,
            &[25],
            &[99, 99],
            &ctx,
            Some(&[THINK_END, 25]),
        )
        .unwrap();
        assert_eq!(model.d2h_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            (out.num_accepted, out.bonus, out.consumed_rows),
            (0, Some(44), 1)
        );
        assert_eq!(a.output_tokens, vec![44]);
    }
}

#[test]
fn in_graph_gumbel_staging_consumes_tokens_with_zero_extra_launch_and_falls_back_cleanly() {
    let ctx = think_ctx(true, &[], false);

    // 1. Batched ragged cohort: all eligible -> stages once, consumes in-graph with 0 extra launches.
    {
        let s0 = make_gumbel_seq(0, true, 111);
        let s1 = make_gumbel_seq(1, false, 222);
        let active = [s0, s1];
        let idxs = [0usize, 1];
        let k_per_seq = [4usize, 2];
        let row_bases = [0usize, 4];
        let model = MockGumbelModel::new(Vec::new(), false);

        let staged_mask = stage_batched_gumbel_frame_if_eligible_with_policy(
            &model,
            &active,
            &idxs,
            &k_per_seq,
            &row_bases,
            6,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        assert_eq!(staged_mask, Some(vec![true, true]));
        {
            let staged_all = model.staged_reqs.lock().unwrap();
            assert_eq!(staged_all.len(), 1);
            let staged = &staged_all[0];
            assert_eq!(staged.len(), 6);
            assert_eq!(
                staged.iter().map(|r| r.row_idx).collect::<Vec<_>>(),
                vec![0, 1, 2, 3, 4, 5]
            );
        }

        *model.in_graph_tokens.lock().unwrap() = Some(vec![70, 71, 72, 73, 80, 81]);
        let frame = presample_batched_gumbel_frame_ragged_with_policy(
            &model,
            &active,
            &idxs,
            &k_per_seq,
            &row_bases,
            &ctx,
            staged_mask.as_deref(),
            SpecVerifyPolicy::Gumbel,
        )
        .unwrap()
        .expect("in-graph tokens must be consumed");
        assert_eq!(model.gumbel_calls.load(Ordering::SeqCst), 0);
        assert_eq!(frame.tokens, vec![70, 71, 72, 73, 80, 81]);
        assert_eq!(frame.seq_offsets, vec![Some(0), Some(4)]);
    }

    // 2. Mixed cohort (Gumbel + host-policy/budget_nudge skip + greedy T==0):
    //    stages per-seq `temp > 0`, `temp == -1.0`, `temp == 0.0` in ONE unified
    //    frame, consuming in-graph tokens for eligible seqs with 0 extra GPU launches!
    {
        let s0 = make_gumbel_seq(0, true, 111); // K=4, row_base=0 (Gumbel)
        let mut s1 = make_gumbel_seq(1, true, 222);
        s1.force_end_thinking = true; // K=2, row_base=4 (HostPolicySkip -> temp=-1.0)
        let mut s2 = make_gumbel_seq(2, false, 333);
        s2.temperature = 0.0; // K=3, row_base=6 (GreedyArgmax -> temp=0.0)
        let s3 = make_gumbel_seq(3, false, 444); // K=2, row_base=9 (Gumbel)
        let active = [s0, s1, s2, s3];
        let idxs = [0usize, 1, 2, 3];
        let k_per_seq = [4usize, 2, 3, 2];
        let row_bases = [0usize, 4, 6, 9];
        let model = MockGumbelModel::new(Vec::new(), false);

        let staged_mask = stage_batched_gumbel_frame_if_eligible_with_policy(
            &model,
            &active,
            &idxs,
            &k_per_seq,
            &row_bases,
            11,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        assert_eq!(staged_mask, Some(vec![true, false, false, true]));
        {
            let staged_all = model.staged_reqs.lock().unwrap();
            assert_eq!(staged_all.len(), 1);
            let staged = &staged_all[0];
            assert_eq!(staged.len(), 11);
            assert_eq!(
                staged.iter().map(|r| r.row_idx).collect::<Vec<_>>(),
                (0..11).collect::<Vec<_>>()
            );
            assert!(staged[0..4].iter().all(|r| r.temperature > 0.0));
            assert!(staged[4..6].iter().all(|r| r.temperature == -1.0));
            assert!(staged[6..9].iter().all(|r| r.temperature == 0.0));
            assert!(staged[9..11].iter().all(|r| r.temperature > 0.0));
        }

        // Simulate unified GPU kernel output: valid tokens for Gumbel & greedy rows,
        // `u32::MAX` sentinel for the skipped `force_end_thinking` rows (4..6).
        *model.in_graph_tokens.lock().unwrap() =
            Some(vec![10, 11, 12, 13, u32::MAX, u32::MAX, 30, 31, 32, 40, 41]);
        let frame = presample_batched_gumbel_frame_ragged_with_policy(
            &model,
            &active,
            &idxs,
            &k_per_seq,
            &row_bases,
            &ctx,
            staged_mask.as_deref(),
            SpecVerifyPolicy::Gumbel,
        )
        .unwrap()
        .expect("mixed cohort must consume in-graph Gumbel tokens for eligible seqs");
        assert_eq!(
            model.gumbel_calls.load(Ordering::SeqCst),
            0,
            "mixed cohort must consume in-graph tokens with zero extra GPU launches"
        );
        assert_eq!(frame.seq_offsets, vec![Some(0), None, None, Some(9)]);
        assert_eq!(&frame.tokens[0..4], &[10, 11, 12, 13]);
        assert_eq!(&frame.tokens[9..11], &[40, 41]);
    }

    // 2b. Pure greedy cohort -> skips heap staging (verify_qwen4_batched auto-stages temp=0.0).
    {
        let mut g0 = make_gumbel_seq(0, false, 111);
        g0.temperature = 0.0;
        let mut g1 = make_gumbel_seq(1, false, 222);
        g1.temperature = 0.0;
        let active = [g0, g1];
        let model = MockGumbelModel::new(Vec::new(), false);
        let staged_mask = stage_batched_gumbel_frame_if_eligible_with_policy(
            &model,
            &active,
            &[0, 1],
            &[4, 2],
            &[0, 4],
            6,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        assert_eq!(staged_mask, None);
        assert!(model.staged_reqs.lock().unwrap().is_empty());
    }

    // 3. C=1 single-sequence staging (eligible Gumbel + budget-nudge skip) &
    //    zero-extra-launch consumption (row_base == 0 only).
    {
        let a = make_gumbel_seq(0, false, 333);
        let model = MockGumbelModel::new(Vec::new(), false);
        stage_single_seq_gumbel_if_eligible_with_policy(
            &model,
            &a,
            5,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        assert_eq!(model.staged_reqs.lock().unwrap().len(), 1);
        assert_eq!(model.staged_reqs.lock().unwrap()[0].len(), 5);
        assert!(
            model.staged_reqs.lock().unwrap()[0]
                .iter()
                .all(|r| r.temperature > 0.0)
        );

        // Ineligible T>0 C=1 (e.g. force_end_thinking) stages temp=-1.0 skip so the
        // C=1 CUDA graph key stays constant across token 128 budget nudge.
        let mut nudged = make_gumbel_seq(0, true, 333);
        nudged.force_end_thinking = true;
        stage_single_seq_gumbel_if_eligible_with_policy(
            &model,
            &nudged,
            5,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        {
            let staged_all = model.staged_reqs.lock().unwrap();
            assert_eq!(staged_all.len(), 2);
            assert_eq!(staged_all[1].len(), 5);
            assert!(staged_all[1].iter().all(|r| r.temperature == -1.0));
        }

        *model.in_graph_tokens.lock().unwrap() = Some(vec![41, 42, 43, 44, 45]);
        let tokens = presample_single_seq_gumbel_with_policy(
            &model,
            &a,
            0,
            5,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        )
        .unwrap()
        .expect("C=1 in-graph tokens must be consumed");
        assert_eq!(model.gumbel_calls.load(Ordering::SeqCst), 0);
        assert_eq!(tokens, vec![41, 42, 43, 44, 45]);

        // When eager fallback yields None from take_in_graph_gumbel_verify_tokens,
        // presample_single_seq_gumbel falls back to sample_gumbel_verify_rows_batched.
        let fallback = presample_single_seq_gumbel_with_policy(
            &model,
            &a,
            0,
            5,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        )
        .unwrap()
        .expect("fallback batched launch must succeed");
        assert_eq!(model.gumbel_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fallback.len(), 5);
    }
}

#[test]
fn run_gumbel_thinking_accept_at_row_performs_lazy_per_row_d2h() {
    let ctx = think_ctx(true, &[], false);

    // A. Forced budget nudge + armed `</think>` across 5 verify rows: ZERO D2H calls!
    {
        let model = MockGumbelModel::new(Vec::new(), false);
        let mut a = make_gumbel_seq(0, true, 55);
        a.max_output_tokens = 64;
        a.remaining = 64;
        a.force_end_thinking = true;
        a.budget_nudge = crate::scheduler::think_budget_nudge::BudgetNudge::plan(
            Some(std::sync::Arc::from([30u32, 31, 32])),
            0,
            64,
        );
        let out =
            run_gumbel_thinking_accept_at_row(&model, &mut a, 0, &[30, 31, 32, THINK_END], 5, &ctx);
        assert_eq!(model.d2h_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            (out.num_accepted, out.bonus, out.consumed_rows),
            (3, Some(THINK_END), 4)
        );
        assert_eq!(a.output_tokens, vec![30, 31, 32, THINK_END]);
    }

    // B. Unforced row 0 mismatch over a 5-row verify frame: copies ONLY row 0 (1 D2H).
    //    `rows_bf16` only supplies row 0, proving rows 1..5 are never downloaded.
    {
        let rows = vec![bf16_row_with_masked_leader(TOOL_CALL, 31)];
        let model = MockGumbelModel::new(rows, false);
        let mut a = make_gumbel_seq(0, true, 56);
        a.max_output_tokens = 64;
        a.remaining = 64;
        let out = run_gumbel_thinking_accept_at_row(&model, &mut a, 0, &[99, 98, 97, 96], 5, &ctx);
        assert_eq!(model.d2h_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            (out.num_accepted, out.bonus, out.consumed_rows),
            (0, Some(31), 1)
        );
        assert_eq!(a.output_tokens, vec![31]);
    }
}

// ── Bug #4: 1-bit LM-head stale `buffers.logits()` poisoned-logits tests ─────

const POISON_TOK: u32 = 99;
const TRUE_TOK: u32 = 17;
const SUPPRESSED_TOK: u32 = 42;

fn bf16_row_peak(leader: u32, leader_val: f32, runner_up: Option<(u32, f32)>) -> Vec<u8> {
    let mut f32s = vec![-8.0f32; VOCAB];
    f32s[leader as usize] = leader_val;
    if let Some((tok, val)) = runner_up {
        f32s[tok as usize] = val;
    }
    f32s.into_iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// Test harness modeling `qwen4_lm_head_1bit` vs full BF16 LM head on top of a
/// poisoned `buffers.logits()` arena (`POISON_TOK = 99` at `+50.0`):
///
/// - When `allow_1bit` is staged by the scheduler, mirrors the fixed model's
///   fail-closed gate (`allow_1bit && gumbel_1bit_reqs_ok`).
/// - When the scheduler never called `stage_next_verify_allow_1bit_lmhead`
///   (`None`), simulates the pre-fix buggy `verify_d` / `verify_qwen4_batched`
///   behavior (`gumbel_1bit_reqs_ok` alone, which engaged 1-bit for `T == 0`
///   and `T > 0, top_k <= 128` without materializing `buffers.logits()`).
/// - When 1-bit engages, `buffers.logits()` is NOT written (retaining the
///   poisoned `POISON_TOK` rows), while raw argmaxes / in-graph Gumbel tokens
///   come from the true distribution.
struct Poisoned1BitVerifyModel {
    inner: Box<dyn Model>,
    true_rows_bf16: Vec<Vec<u8>>,
    live_logits_bf16: Mutex<Vec<Vec<u8>>>,
    staged_gumbel_reqs: Mutex<Option<Vec<GumbelVerifyRowSpec>>>,
    staged_allow_1bit: Mutex<Option<bool>>,
    in_graph_tokens: Mutex<Option<Vec<u32>>>,
    last_used_1bit: Mutex<bool>,
    d2h_calls: AtomicUsize,
}

impl Poisoned1BitVerifyModel {
    fn new(true_rows_bf16: Vec<Vec<u8>>) -> Self {
        let poisoned = (0..true_rows_bf16.len())
            .map(|_| bf16_row_peak(POISON_TOK, 50.0, None))
            .collect();
        Self {
            inner: Box::new(crate::scheduler::test_fixtures::model::recording()),
            true_rows_bf16,
            live_logits_bf16: Mutex::new(poisoned),
            staged_gumbel_reqs: Mutex::new(None),
            staged_allow_1bit: Mutex::new(None),
            in_graph_tokens: Mutex::new(None),
            last_used_1bit: Mutex::new(false),
            d2h_calls: AtomicUsize::new(0),
        }
    }

    /// Execute one simulated verify forward and return per-row raw argmaxes
    /// (and populate `in_graph_tokens` when `staged_gumbel_reqs` has `T > 0`).
    fn run_verify(&self, in_graph_sample_override: Option<Vec<u32>>) -> Vec<u32> {
        let staged_reqs = self.staged_gumbel_reqs.lock().unwrap().take();
        let staged_allow = self.staged_allow_1bit.lock().unwrap().take();
        let gumbel_1bit_reqs_ok = !staged_reqs.as_ref().is_some_and(|reqs| {
            reqs.iter()
                .any(|r| r.temperature < 0.0 || (r.temperature > 0.0 && r.top_k > 128))
        });
        // Pre-fix bug: when scheduler never staged `allow_1bit` (`None`), model
        // gated solely on `gumbel_1bit_reqs_ok` (true for all T==0 and T>0,k<=128).
        let allow_1bit = staged_allow.unwrap_or(true);
        let use_1bit = allow_1bit && gumbel_1bit_reqs_ok;
        *self.last_used_1bit.lock().unwrap() = use_1bit;

        if !use_1bit {
            *self.live_logits_bf16.lock().unwrap() = self.true_rows_bf16.clone();
        }
        // Compute true raw argmaxes from `true_rows_bf16`.
        let raw_argmaxes: Vec<u32> = self
            .true_rows_bf16
            .iter()
            .map(|row| spark_runtime::sampler::argmax_bf16_first_wins(row, |_| true).unwrap_or(0))
            .collect();
        if let Some(samples) = in_graph_sample_override {
            *self.in_graph_tokens.lock().unwrap() = Some(samples);
        } else if staged_reqs
            .as_ref()
            .is_some_and(|reqs| reqs.iter().any(|r| r.temperature > 0.0))
        {
            *self.in_graph_tokens.lock().unwrap() = Some(raw_argmaxes.clone());
        }
        raw_argmaxes
    }

    fn used_1bit(&self) -> bool {
        *self.last_used_1bit.lock().unwrap()
    }
}

impl Model for Poisoned1BitVerifyModel {
    fn prefill(&self, t: &[u32], s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
        self.inner.prefill(t, s, st)
    }
    fn prefill_chunk(
        &self,
        t: &[u32],
        s: &mut SequenceState,
        o: usize,
        l: usize,
        last: bool,
        st: u64,
    ) -> Result<DevicePtr> {
        self.inner.prefill_chunk(t, s, o, l, last, st)
    }
    fn decode(&self, t: u32, s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
        self.inner.decode(t, s, st)
    }
    fn decode_batch(&self, t: &[u32], s: &mut [&mut SequenceState], st: u64) -> Result<DevicePtr> {
        self.inner.decode_batch(t, s, st)
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn bind_gpu_to_thread(&self) -> Result<()> {
        Ok(())
    }
    fn synchronize_stream(&self, _: u64) -> Result<()> {
        Ok(())
    }
    fn alloc_sequence(&self) -> Result<SequenceState> {
        self.inner.alloc_sequence()
    }
    fn free_sequence(&self, s: &mut SequenceState) -> Result<()> {
        self.inner.free_sequence(s)
    }
    fn compact_sequence(&self, s: &mut SequenceState, k: usize) -> Result<bool> {
        self.inner.compact_sequence(s, k)
    }
    fn cache_sequence(&self, s: &SequenceState) {
        self.inner.cache_sequence(s)
    }
    fn logits_buffer_ptr(&self) -> DevicePtr {
        DevicePtr(LOGITS_BASE)
    }
    fn copy_logits_to_host(&self, ptr: DevicePtr, out: &mut [u8]) -> Result<()> {
        self.d2h_calls.fetch_add(1, Ordering::SeqCst);
        let row_bytes = VOCAB * 2;
        let byte_off = (ptr.0 - LOGITS_BASE) as usize;
        let start_row = byte_off / row_bytes;
        let count_rows = out.len() / row_bytes;
        let rows = self.live_logits_bf16.lock().unwrap();
        for r in 0..count_rows {
            let src = &rows[start_row + r];
            out[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(src);
        }
        Ok(())
    }
    fn argmax_on_device(&self, p: DevicePtr, st: u64) -> Result<u32> {
        self.inner.argmax_on_device(p, st)
    }
    fn argmax_batch(&self, p: DevicePtr, n: usize, st: u64) -> Result<Vec<u32>> {
        self.inner.argmax_batch(p, n, st)
    }
    fn stage_next_verify_gumbel_rows(&self, reqs: &[GumbelVerifyRowSpec]) {
        *self.staged_gumbel_reqs.lock().unwrap() = if reqs.is_empty() {
            None
        } else {
            Some(reqs.to_vec())
        };
    }
    fn take_in_graph_gumbel_verify_tokens(&self) -> Option<Vec<u32>> {
        self.in_graph_tokens.lock().unwrap().take()
    }
    fn stage_next_verify_allow_1bit_lmhead(&self, allow: bool) {
        *self.staged_allow_1bit.lock().unwrap() = Some(allow);
    }
    fn verify_logits_valid(&self) -> bool {
        !*self.last_used_1bit.lock().unwrap()
    }
    fn hidden_after_norm(&self) -> DevicePtr {
        DevicePtr::NULL
    }
    fn decode_verify(&self, t: &[u32], s: &mut SequenceState, st: u64) -> Result<Vec<u32>> {
        self.inner.decode_verify(t, s, st)
    }
    fn run_mtp_propose_multi(
        &self,
        tok: u32,
        pos: usize,
        k: usize,
        s: &mut SequenceState,
        st: u64,
        mask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        Model::run_mtp_propose_multi(&*self.inner, tok, pos, k, s, st, mask)
    }
    fn trim_proposer_state(&self, s: &mut SequenceState, n: usize, st: u64) -> Result<()> {
        self.inner.trim_proposer_state(s, n, st)
    }
    fn decode_verify_graphed(
        &self,
        t: &[u32; 2],
        s: &mut SequenceState,
        st: u64,
    ) -> Result<[u32; 2]> {
        self.inner.decode_verify_graphed(t, s, st)
    }
    fn decode_verify_graphed_k3(
        &self,
        t: &[u32; 3],
        s: &mut SequenceState,
        st: u64,
    ) -> Result<[u32; 3]> {
        self.inner.decode_verify_graphed_k3(t, s, st)
    }
    fn decode_verify_graphed_k4(
        &self,
        t: &[u32; 4],
        s: &mut SequenceState,
        st: u64,
    ) -> Result<[u32; 4]> {
        self.inner.decode_verify_graphed_k4(t, s, st)
    }
    fn checkpoint_ssm_states(&self, s: &mut SequenceState) -> Result<()> {
        self.inner.checkpoint_ssm_states(s)
    }
    fn rollback_ssm_states(&self, s: &mut SequenceState, n: usize) -> Result<()> {
        self.inner.rollback_ssm_states(s, n)
    }
    fn has_ssm_layers(&self) -> bool {
        false
    }
    fn generate_speculative(
        &self,
        p: &[u32],
        sp: &spark_runtime::sampler::SamplingParams,
        nd: usize,
    ) -> Result<spark_model::engine::GenerateResult> {
        self.inner.generate_speculative(p, sp, nd)
    }
    fn has_proposer(&self) -> bool {
        true
    }
    fn has_self_speculative(&self) -> bool {
        false
    }
    fn decode_draft(&self, t: u32, s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
        self.inner.decode_draft(t, s, st)
    }
    fn save_hidden_for_mtp(&self, r: usize, st: u64) -> Result<()> {
        self.inner.save_hidden_for_mtp(r, st)
    }
    fn run_mtp_propose(
        &self,
        t: u32,
        p: usize,
        s: &mut SequenceState,
        st: u64,
    ) -> Result<Option<u32>> {
        self.inner.run_mtp_propose(t, p, s, st)
    }
}

fn make_greedy_seq(slot: usize, inside_thinking: bool) -> ActiveSeq {
    let mut a = make_gumbel_seq(slot, inside_thinking, 77);
    a.temperature = 0.0;
    a.top_k = 0;
    a.top_p = 1.0;
    a.seed = None;
    a
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_t0_top_logprobs() {
    let ctx = think_ctx(true, &[], false);
    let mut a = make_greedy_seq(0, false);
    a.think_ended = false;
    a.tool_call_start_token = None;
    a.top_logprobs = Some(5);
    let model = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 4]);

    stage_single_seq_gumbel_if_eligible_with_policy(&model, &a, 4, &ctx, SpecVerifyPolicy::Gumbel);
    let verified = model.run_verify(None);
    let out = run_dflash_content_accept_at_row_with_presampled(
        &model,
        &mut a,
        0,
        &[1, 2, 3],
        &verified,
        &ctx,
        None,
    )
    .expect("content accept outcome");
    assert_eq!(
        out.bonus,
        Some(TRUE_TOK),
        "must emit TRUE_TOK from materialized logits, not POISON_TOK={POISON_TOK}"
    );
    assert_eq!(a.output_tokens, vec![TRUE_TOK]);
    assert!(
        !model.used_1bit(),
        "top_logprobs=Some(5) must forbid 1-bit LM-head"
    );
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_t0_thinking_f2_400_boundary() {
    let ctx = think_ctx(true, &[], false);
    // 1) Already at 400 thinking tokens (F2 window open on row 0).
    {
        let mut a = make_greedy_seq(0, true);
        a.tool_call_start_token = None;
        a.thinking_tokens = 400;
        let model = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 5]);

        stage_single_seq_gumbel_if_eligible_with_policy(
            &model,
            &a,
            5,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        let verified = model.run_verify(None);
        let out = run_dflash_thinking_accept_at_row_with_presampled(
            &model,
            &mut a,
            0,
            &[1, 2, 3, 4],
            &verified,
            &ctx,
            None,
        )
        .expect("thinking accept outcome");
        assert_eq!(out.bonus, Some(TRUE_TOK));
        assert_eq!(a.output_tokens, vec![TRUE_TOK]);
        assert!(
            !model.used_1bit(),
            "thinking_tokens=400 must forbid 1-bit LM-head"
        );
    }
    // 2) Crossing 400 mid-frame (`395 + k=8 > 400`): rows 0..5 accept via fast
    //    path, then row 5 enters F2 slow path and reads `buffers.logits()`.
    {
        let mut a = make_greedy_seq(0, true);
        a.tool_call_start_token = None;
        a.thinking_tokens = 395;
        let model = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);

        stage_single_seq_gumbel_if_eligible_with_policy(
            &model,
            &a,
            8,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        let verified = model.run_verify(None);
        assert!(
            !model.used_1bit(),
            "thinking_tokens=395 with k=8 crossing 400 must forbid 1-bit LM-head"
        );
        // Drafts match TRUE_TOK on rows 0..5 (crossing 395 -> 400), mismatch on row 5.
        let drafts = [TRUE_TOK, TRUE_TOK, TRUE_TOK, TRUE_TOK, TRUE_TOK, 1, 2];
        let out = run_dflash_thinking_accept_at_row_with_presampled(
            &model, &mut a, 0, &drafts, &verified, &ctx, None,
        )
        .expect("thinking accept outcome");
        assert_eq!(out.num_accepted, 5);
        assert_eq!(out.bonus, Some(TRUE_TOK));
        assert!(
            !a.output_tokens.contains(&POISON_TOK),
            "must never read POISON_TOK after crossing 400 thinking tokens mid-frame"
        );
    }
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_t0_thinking_suppressed_id_argmax() {
    let suppress = [SUPPRESSED_TOK];
    let ctx = think_ctx(true, &suppress, false);
    let mut a = make_greedy_seq(0, true);
    a.tool_call_start_token = None;
    // Raw argmax is SUPPRESSED_TOK (+50.0); after -10.0 reflection suppression,
    // TRUE_TOK (+45.0) wins. Poisoned logits would wrongly emit POISON_TOK (99).
    let row = bf16_row_peak(SUPPRESSED_TOK, 50.0, Some((TRUE_TOK, 45.0)));
    let model = Poisoned1BitVerifyModel::new(vec![row; 4]);

    stage_single_seq_gumbel_if_eligible_with_policy(&model, &a, 4, &ctx, SpecVerifyPolicy::Gumbel);
    let verified = model.run_verify(None);
    let out = run_dflash_thinking_accept_at_row_with_presampled(
        &model,
        &mut a,
        0,
        &[1, 2, 3],
        &verified,
        &ctx,
        None,
    )
    .expect("thinking accept outcome");
    assert_eq!(out.bonus, Some(TRUE_TOK));
    assert_eq!(a.output_tokens, vec![TRUE_TOK]);
    assert!(
        !model.used_1bit(),
        "non-empty reflection_suppress_ids inside <think> must forbid 1-bit LM-head"
    );
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_t1_topk20_rejected_presampled_row() {
    let ctx = think_ctx(true, &[], false);
    // Content seq after `</think>` (`think_ended = true`, `think_start_token = Some(THINK_START)`):
    // Gumbel presample returns THINK_START, `presampled_content_row_ok` rejects it
    // and falls back to `copy_logits_to_host`, which must read TRUE_TOK, not POISON_TOK.
    let mut a = make_gumbel_seq(0, false, 1234);
    a.temperature = 1.0;
    a.top_k = 20;
    a.top_p = 1.0;
    a.think_ended = true;
    // True logits have THINK_START masked out and TRUE_TOK overwhelmingly highest (+40 vs -8).
    let row = bf16_row_peak(THINK_START, 50.0, Some((TRUE_TOK, 40.0)));
    let model = Poisoned1BitVerifyModel::new(vec![row; 4]);

    stage_single_seq_gumbel_if_eligible_with_policy(&model, &a, 4, &ctx, SpecVerifyPolicy::Gumbel);
    let verified = model.run_verify(Some(vec![THINK_START; 4]));
    let presampled =
        presample_single_seq_gumbel_with_policy(&model, &a, 0, 4, &ctx, SpecVerifyPolicy::Gumbel)
            .unwrap();
    let out = run_dflash_content_accept_at_row_with_presampled(
        &model,
        &mut a,
        0,
        &[1, 2, 3],
        &verified,
        &ctx,
        presampled.as_deref(),
    )
    .expect("content accept outcome");
    assert_eq!(out.bonus, Some(TRUE_TOK));
    assert_eq!(a.output_tokens, vec![TRUE_TOK]);
    assert!(
        !model.used_1bit(),
        "think_ended content with think_start/end tokens must forbid 1-bit LM-head"
    );
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_penalties_and_logit_bias() {
    let ctx = think_ctx(true, &[], false);
    for (label, mutate) in [
        (
            "repetition_penalty",
            (|a: &mut ActiveSeq| a.repetition_penalty = 1.1) as fn(&mut ActiveSeq),
        ),
        ("presence_penalty", |a: &mut ActiveSeq| {
            a.presence_penalty = 0.5
        }),
        ("logit_bias", |a: &mut ActiveSeq| {
            a.logit_bias = vec![(10, -2.0)]
        }),
    ] {
        let mut a = make_greedy_seq(0, false);
        a.think_ended = false;
        a.tool_call_start_token = None;
        mutate(&mut a);
        let model = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 4]);

        stage_single_seq_gumbel_if_eligible_with_policy(
            &model,
            &a,
            4,
            &ctx,
            SpecVerifyPolicy::Gumbel,
        );
        let verified = model.run_verify(None);
        let out = run_dflash_content_accept_at_row_with_presampled(
            &model,
            &mut a,
            0,
            &[1, 2, 3],
            &verified,
            &ctx,
            None,
        )
        .expect("content accept outcome");
        assert_eq!(out.bonus, Some(TRUE_TOK), "{label} read poisoned logits");
        assert_eq!(a.output_tokens, vec![TRUE_TOK], "{label}");
        assert!(!model.used_1bit(), "{label} must forbid 1-bit LM-head");
    }
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_thinking_tool_call_start_token() {
    let ctx = think_ctx(true, &[], false);
    let mut a = make_greedy_seq(0, true);
    a.tool_call_start_token = Some(TOOL_CALL);
    // Raw argmax is TOOL_CALL (+50.0); hard-masked inside `<think>` so host
    // fallback must read materialized logits and emit TRUE_TOK (+40.0).
    let row = bf16_row_peak(TOOL_CALL, 50.0, Some((TRUE_TOK, 40.0)));
    let model = Poisoned1BitVerifyModel::new(vec![row; 4]);

    stage_single_seq_gumbel_if_eligible_with_policy(&model, &a, 4, &ctx, SpecVerifyPolicy::Gumbel);
    let verified = model.run_verify(None);
    let out = run_dflash_thinking_accept_at_row_with_presampled(
        &model,
        &mut a,
        0,
        &[1, 2, 3],
        &verified,
        &ctx,
        None,
    )
    .expect("thinking accept outcome");
    assert_eq!(out.bonus, Some(TRUE_TOK));
    assert_eq!(a.output_tokens, vec![TRUE_TOK]);
    assert!(
        !model.used_1bit(),
        "tool_call_start_token=Some inside <think> must forbid 1-bit LM-head"
    );
}

#[test]
fn bug4_1bit_lmhead_poisoned_logits_mixed_batch_fast_plus_slow() {
    let ctx = think_ctx(true, &[], false);
    // Seq 0: pure fast greedy content (allows 1-bit by itself).
    // Seq 1: slow greedy thinking at 400 tokens (requires full BF16 logits).
    let mut s0 = make_greedy_seq(0, false);
    s0.think_ended = false;
    s0.tool_call_start_token = None;
    let mut s1 = make_greedy_seq(1, true);
    s1.tool_call_start_token = None;
    s1.thinking_tokens = 400;
    let mut active = [s0, s1];
    let idxs = [0usize, 1];
    let k_per_seq = [4usize, 4];
    let row_bases = [0usize, 4];
    let model = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);

    let _ = stage_batched_gumbel_frame_if_eligible_with_policy(
        &model,
        &active,
        &idxs,
        &k_per_seq,
        &row_bases,
        8,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    );
    let verified = model.run_verify(None);
    let out1 = run_dflash_thinking_accept_at_row_with_presampled(
        &model,
        &mut active[1],
        4,
        &[1, 2, 3],
        &verified[4..8],
        &ctx,
        None,
    )
    .expect("thinking accept outcome");
    assert_eq!(out1.bonus, Some(TRUE_TOK));
    assert_eq!(active[1].output_tokens, vec![TRUE_TOK]);
    assert!(
        !model.used_1bit(),
        "mixed batch with any slow sequence must forbid 1-bit LM-head for the whole batch"
    );

    // Also verify fast greedy + slow top_logprobs=Some(5) in a mixed batch.
    let mut f0 = make_greedy_seq(0, false);
    f0.think_ended = false;
    f0.tool_call_start_token = None;
    let mut f1 = make_greedy_seq(1, false);
    f1.think_ended = false;
    f1.tool_call_start_token = None;
    f1.top_logprobs = Some(5);
    let mut active2 = [f0, f1];
    let model2 = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    let _ = stage_batched_gumbel_frame_if_eligible_with_policy(
        &model2,
        &active2,
        &idxs,
        &k_per_seq,
        &row_bases,
        8,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    );
    let verified2 = model2.run_verify(None);
    assert!(!model2.used_1bit());
    let out2 = run_dflash_content_accept_at_row_with_presampled(
        &model2,
        &mut active2[1],
        4,
        &[1, 2, 3],
        &verified2[4..8],
        &ctx,
        None,
    )
    .expect("content accept outcome");
    assert_eq!(out2.bonus, Some(TRUE_TOK));
    assert_eq!(active2[1].output_tokens, vec![TRUE_TOK]);
}

#[test]
fn bug4_1bit_lmhead_positive_fast_path_allows_clean_greedy_and_gumbel() {
    let ctx = think_ctx(true, &[], false);

    // 1. Pure greedy content without think_ended/tags/logprobs/penalties: 1-bit allowed.
    let mut g = make_greedy_seq(0, false);
    g.think_ended = false;
    g.tool_call_start_token = None;
    let model_g = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 4]);
    stage_single_seq_gumbel_if_eligible_with_policy(
        &model_g,
        &g,
        4,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    );
    let verified_g = model_g.run_verify(None);
    assert!(
        model_g.used_1bit(),
        "clean greedy content seq should remain eligible for 1-bit LM-head"
    );
    let out_g = run_dflash_content_accept_at_row_with_presampled(
        &model_g,
        &mut g,
        0,
        &[1, 2, 3],
        &verified_g,
        &ctx,
        None,
    )
    .expect("content accept outcome");
    assert_eq!(out_g.bonus, Some(TRUE_TOK));
    assert_eq!(model_g.d2h_calls.load(Ordering::SeqCst), 0);

    // 2. Clean Gumbel content (T=0.8, top_k=20 <= 128, think_ended=false): 1-bit allowed.
    let mut s = make_gumbel_seq(0, false, 999);
    s.think_ended = false;
    s.tool_call_start_token = None;
    let model_s = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 4]);
    stage_single_seq_gumbel_if_eligible_with_policy(
        &model_s,
        &s,
        4,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    );
    let verified_s = model_s.run_verify(Some(vec![TRUE_TOK; 4]));
    assert!(
        model_s.used_1bit(),
        "clean Gumbel T=0.8 top_k=20 content seq should remain eligible for 1-bit LM-head"
    );
    let presampled =
        presample_single_seq_gumbel_with_policy(&model_s, &s, 0, 4, &ctx, SpecVerifyPolicy::Gumbel)
            .unwrap();
    let out_s = run_dflash_content_accept_at_row_with_presampled(
        &model_s,
        &mut s,
        0,
        &[1, 2, 3],
        &verified_s,
        &ctx,
        presampled.as_deref(),
    )
    .expect("content accept outcome");
    assert_eq!(out_s.bonus, Some(TRUE_TOK));
    assert_eq!(model_s.d2h_calls.load(Ordering::SeqCst), 0);

    // 3. Gumbel with top_k > 128: must NOT allow 1-bit even on clean content.
    let mut s_big_k = make_gumbel_seq(0, false, 999);
    s_big_k.think_ended = false;
    s_big_k.tool_call_start_token = None;
    s_big_k.top_k = 200;
    let model_big = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 4]);
    stage_single_seq_gumbel_if_eligible_with_policy(
        &model_big,
        &s_big_k,
        4,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    );
    let _ = model_big.run_verify(Some(vec![TRUE_TOK; 4]));
    assert!(
        !model_big.used_1bit(),
        "top_k > 128 must forbid 1-bit LM-head"
    );
}

#[test]
fn bug4_review_a_identical_t1_topk20_prompts_dropped_staging_must_not_run_1bit() {
    let ctx = think_ctx(true, &[], false);
    // Two identical clean T=1.0 top_k=20 prompts in one batch:
    // scheduler stages both Gumbel reqs AND allow_1bit=true, then batched verify
    // dedup (`unique_leaders.len() != seqs.len()`) filters `staged_gumbel_reqs`
    // down to `None` (`publish_in_graph_gumbel = false`).
    let mut s0 = make_gumbel_seq(0, false, 501);
    s0.temperature = 1.0;
    s0.top_k = 20;
    s0.think_ended = false;
    s0.tool_call_start_token = None;
    let mut s1 = make_gumbel_seq(1, false, 502);
    s1.temperature = 1.0;
    s1.top_k = 20;
    s1.think_ended = false;
    s1.tool_call_start_token = None;
    let active = [s0, s1];
    let idxs = [0usize, 1];
    let k_per_seq = [4usize, 4];
    let row_bases = [0usize, 4];

    let model = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    let staged_mask = stage_batched_gumbel_frame_if_eligible_with_policy(
        &model,
        &active,
        &idxs,
        &k_per_seq,
        &row_bases,
        8,
        &ctx,
        SpecVerifyPolicy::Gumbel,
    );
    assert_eq!(staged_mask, Some(vec![true, true]));

    // Mirror `verify_qwen4_batched.rs`: consume staged reqs + allow_1bit,
    // simulate dedup dropping `staged_gumbel_reqs` to `None` (`publish_in_graph_gumbel = false`),
    // and evaluate the model's REAL `verify_lmhead_1bit_gumbel_reqs_ok` gate.
    let raw_staged = model.staged_gumbel_reqs.lock().unwrap().take();
    let raw_had_non_greedy = raw_staged
        .as_ref()
        .is_some_and(|reqs| reqs.iter().any(|r| r.temperature != 0.0));
    let allow_1bit = model
        .staged_allow_1bit
        .lock()
        .unwrap()
        .take()
        .unwrap_or(false);
    assert!(raw_had_non_greedy && allow_1bit);

    let gumbel_1bit_reqs_ok =
        spark_model::model::TransformerModel::verify_lmhead_1bit_gumbel_reqs_ok(
            raw_had_non_greedy,
            false, // dedup dropped in-graph Gumbel -> publish_in_graph_gumbel == false
            None,  // filtered staged_gumbel_reqs == None
        );
    let batched_1bit_used = allow_1bit && gumbel_1bit_reqs_ok;
    assert!(
        !batched_1bit_used,
        "when dedup drops staged T>0 Gumbel reqs, model must materialize full BF16 logits so \
         fallback sample_gumbel_verify_rows_batched does not hit stale buffers.logits()"
    );
}

#[test]
fn bug4_review_b_t1_accepted_tool_call_draft_mid_frame_must_not_hit_stale_logits() {
    /// Fail-closed mock whose `copy_logits_to_host` mirrors `ensure_logits_readable`
    /// after a 1-bit LM-head verify (`buffers_logits_valid == false`).
    struct StaleLogitsFailModel(Poisoned1BitVerifyModel);

    impl Model for StaleLogitsFailModel {
        fn prefill(&self, t: &[u32], s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
            self.0.prefill(t, s, st)
        }
        fn prefill_chunk(
            &self,
            t: &[u32],
            s: &mut SequenceState,
            o: usize,
            l: usize,
            last: bool,
            st: u64,
        ) -> Result<DevicePtr> {
            self.0.prefill_chunk(t, s, o, l, last, st)
        }
        fn decode(&self, t: u32, s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
            self.0.decode(t, s, st)
        }
        fn decode_batch(
            &self,
            t: &[u32],
            s: &mut [&mut SequenceState],
            st: u64,
        ) -> Result<DevicePtr> {
            self.0.decode_batch(t, s, st)
        }
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn bind_gpu_to_thread(&self) -> Result<()> {
            self.0.bind_gpu_to_thread()
        }
        fn synchronize_stream(&self, st: u64) -> Result<()> {
            self.0.synchronize_stream(st)
        }
        fn alloc_sequence(&self) -> Result<SequenceState> {
            self.0.alloc_sequence()
        }
        fn free_sequence(&self, s: &mut SequenceState) -> Result<()> {
            self.0.free_sequence(s)
        }
        fn compact_sequence(&self, s: &mut SequenceState, k: usize) -> Result<bool> {
            self.0.compact_sequence(s, k)
        }
        fn cache_sequence(&self, s: &SequenceState) {
            self.0.cache_sequence(s)
        }
        fn logits_buffer_ptr(&self) -> DevicePtr {
            self.0.logits_buffer_ptr()
        }
        fn copy_logits_to_host(&self, ptr: DevicePtr, _out: &mut [u8]) -> Result<()> {
            anyhow::bail!(
                "copy_logits_to_host: refused to read stale buffers.logits() (ptr={:#x})",
                ptr.0
            )
        }
        fn argmax_on_device(&self, p: DevicePtr, st: u64) -> Result<u32> {
            self.0.argmax_on_device(p, st)
        }
        fn argmax_batch(&self, p: DevicePtr, n: usize, st: u64) -> Result<Vec<u32>> {
            self.0.argmax_batch(p, n, st)
        }
        fn hidden_after_norm(&self) -> DevicePtr {
            self.0.hidden_after_norm()
        }
        fn decode_verify(&self, t: &[u32], s: &mut SequenceState, st: u64) -> Result<Vec<u32>> {
            self.0.decode_verify(t, s, st)
        }
        fn checkpoint_ssm_states(&self, s: &mut SequenceState) -> Result<()> {
            self.0.checkpoint_ssm_states(s)
        }
        fn rollback_ssm_states(&self, s: &mut SequenceState, n: usize) -> Result<()> {
            self.0.rollback_ssm_states(s, n)
        }
        fn generate_speculative(
            &self,
            p: &[u32],
            sp: &spark_runtime::sampler::SamplingParams,
            nd: usize,
        ) -> Result<spark_model::engine::GenerateResult> {
            self.0.generate_speculative(p, sp, nd)
        }
        fn has_proposer(&self) -> bool {
            self.0.has_proposer()
        }
        fn has_self_speculative(&self) -> bool {
            self.0.has_self_speculative()
        }
        fn decode_draft(&self, t: u32, s: &mut SequenceState, st: u64) -> Result<DevicePtr> {
            self.0.decode_draft(t, s, st)
        }
        fn save_hidden_for_mtp(&self, r: usize, st: u64) -> Result<()> {
            self.0.save_hidden_for_mtp(r, st)
        }
        fn run_mtp_propose(
            &self,
            t: u32,
            p: usize,
            s: &mut SequenceState,
            st: u64,
        ) -> Result<Option<u32>> {
            self.0.run_mtp_propose(t, p, s, st)
        }
        fn run_mtp_propose_multi(
            &self,
            tok: u32,
            pos: usize,
            k: usize,
            s: &mut SequenceState,
            st: u64,
            mask: Option<&[i32]>,
        ) -> Result<Vec<u32>> {
            self.0.run_mtp_propose_multi(tok, pos, k, s, st, mask)
        }
        fn trim_proposer_state(&self, s: &mut SequenceState, n: usize, st: u64) -> Result<()> {
            self.0.trim_proposer_state(s, n, st)
        }
        fn decode_verify_graphed(
            &self,
            t: &[u32; 2],
            s: &mut SequenceState,
            st: u64,
        ) -> Result<[u32; 2]> {
            self.0.decode_verify_graphed(t, s, st)
        }
        fn decode_verify_graphed_k3(
            &self,
            t: &[u32; 3],
            s: &mut SequenceState,
            st: u64,
        ) -> Result<[u32; 3]> {
            self.0.decode_verify_graphed_k3(t, s, st)
        }
        fn decode_verify_graphed_k4(
            &self,
            t: &[u32; 4],
            s: &mut SequenceState,
            st: u64,
        ) -> Result<[u32; 4]> {
            self.0.decode_verify_graphed_k4(t, s, st)
        }
    }

    let ctx = think_ctx(true, &[], false);
    let mut a = make_gumbel_seq(0, false, 601);
    a.temperature = 1.0;
    a.top_k = 20;
    a.think_ended = false;
    a.inside_tool_body = false;
    a.tool_call_start_token = Some(TOOL_CALL);
    let model = StaleLogitsFailModel(Poisoned1BitVerifyModel::new(vec![
        bf16_row_peak(
            TRUE_TOK, 10.0, None
        );
        4
    ]));

    // Draft row 0 matches TOOL_CALL, followed by more rows in the same verify frame.
    // Emitting TOOL_CALL flips `inside_tool_body` from false -> true, which must end
    // the walk cleanly as a phase boundary instead of continuing to row 1 and hitting
    // `copy_logits_to_host` on stale 1-bit verify logits.
    let drafts = [TOOL_CALL, 11, 12];
    let verified = [TOOL_CALL, 11, 12, 13];
    let presampled = [TOOL_CALL, 11, 12, 13];
    let out = run_dflash_content_accept_at_row_with_presampled(
        &model,
        &mut a,
        0,
        &drafts,
        &verified,
        &ctx,
        Some(&presampled),
    )
    .expect("content accept outcome");

    assert!(
        !a.finished,
        "mid-frame <tool_call> transition must not fail closed via stale copy_logits_to_host"
    );
    assert!(a.inside_tool_body);
    assert_eq!(out.num_accepted, 0);
    assert_eq!(out.bonus, Some(TOOL_CALL));
    assert_eq!(out.consumed_rows, 1);
    assert_eq!(a.output_tokens, vec![TOOL_CALL]);
}

#[test]
fn bug4b_dflash_batched_step_staging_is_strictly_greedy_and_blocks_logits_readers() {
    use crate::scheduler::verify_dflash_batched_step::stage_dflash_batched_verify_allow_logits_skip;

    let ctx = think_ctx(true, &[], false);
    let toks_2x4 = vec![vec![1u32, 2, 3, 4], vec![5, 6, 7, 8]];
    let idxs_2 = [0usize, 1];
    let clean_greedy = |slot: usize| {
        let mut a = make_greedy_seq(slot, false);
        a.think_ended = false;
        a.tool_call_start_token = None;
        a
    };

    // 1. Clean pure greedy content batch (C=2, K=4): allowed!
    let active_clean = [clean_greedy(0), clean_greedy(1)];
    let model_clean = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    let allowed = stage_dflash_batched_verify_allow_logits_skip(
        &model_clean,
        &active_clean,
        &idxs_2,
        &toks_2x4,
        &ctx,
    );
    assert!(
        allowed,
        "clean pure greedy C=2 content batch should allow fused argmax logits skip"
    );
    assert_eq!(
        *model_clean.staged_allow_1bit.lock().unwrap(),
        Some(true),
        "stage_dflash_batched_verify_allow_logits_skip must stage true on model"
    );

    // 2. Stochastic Gumbel-eligible sequence (T=0.8, top_k=20): MUST stage false
    //    because `verify_dflash_batched_step` never stages Gumbel rows.
    let mut stoch = make_gumbel_seq(1, false, 701);
    stoch.think_ended = false;
    stoch.tool_call_start_token = None;
    let active_stoch = [clean_greedy(0), stoch];
    let model_stoch = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    assert!(
        !stage_dflash_batched_verify_allow_logits_skip(
            &model_stoch,
            &active_stoch,
            &idxs_2,
            &toks_2x4,
            &ctx,
        ),
        "non-greedy sequence in dflash batched verify must forbid fused argmax"
    );
    assert_eq!(*model_stoch.staged_allow_1bit.lock().unwrap(), Some(false));

    // 3. `think_ended=true` with `<think>`/`</think>` tags: MUST stage false
    //    so `dflash_think_mask_verified_at_row` can read resident BF16 logits.
    let mut te = clean_greedy(1);
    te.think_ended = true;
    te.think_start_token = Some(THINK_START);
    let active_te = [clean_greedy(0), te];
    let model_te = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    assert!(
        !stage_dflash_batched_verify_allow_logits_skip(
            &model_te, &active_te, &idxs_2, &toks_2x4, &ctx,
        ),
        "think_ended content with think tags must forbid fused argmax"
    );
    assert_eq!(*model_te.staged_allow_1bit.lock().unwrap(), Some(false));

    // 4. `inside_thinking=true` with `tool_call_start_token=Some`: MUST stage false
    //    so `run_dflash_thinking_accept_at_row` can read resident BF16 logits.
    let mut th = make_greedy_seq(1, true);
    th.tool_call_start_token = Some(TOOL_CALL);
    let active_th = [clean_greedy(0), th];
    let model_th = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    assert!(
        !stage_dflash_batched_verify_allow_logits_skip(
            &model_th, &active_th, &idxs_2, &toks_2x4, &ctx,
        ),
        "inside_thinking with tool_call_start_token must forbid fused argmax"
    );
    assert_eq!(*model_th.staged_allow_1bit.lock().unwrap(), Some(false));

    // 5. `top_logprobs=Some(5)` on any sequence in the batch: MUST stage false.
    let mut lp = clean_greedy(1);
    lp.top_logprobs = Some(5);
    let active_lp = [clean_greedy(0), lp];
    let model_lp = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 8]);
    assert!(
        !stage_dflash_batched_verify_allow_logits_skip(
            &model_lp, &active_lp, &idxs_2, &toks_2x4, &ctx,
        ),
        "top_logprobs request must forbid fused argmax"
    );
    assert_eq!(*model_lp.staged_allow_1bit.lock().unwrap(), Some(false));

    // 6. Empty batch or length mismatch: MUST fail closed to false.
    let model_empty = Poisoned1BitVerifyModel::new(vec![bf16_row_peak(TRUE_TOK, 10.0, None); 4]);
    assert!(!stage_dflash_batched_verify_allow_logits_skip(
        &model_empty,
        &active_clean,
        &[],
        &[],
        &ctx,
    ));
    assert_eq!(*model_empty.staged_allow_1bit.lock().unwrap(), Some(false));
}
