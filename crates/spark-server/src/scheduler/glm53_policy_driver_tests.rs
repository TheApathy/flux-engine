// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail, ensure};
use spark_model::model::glm53::verify_policy_binding::{
    BoundVerifyRequest, VerifyBindingOwner, VerifyFrame,
};
use spark_model::model::glm53::verify_policy_transaction::{
    LogitsIo, VerifyCommitIo, VerifyOutcome, VerifyPolicy, VerifyRequest,
    run_verify_policy_transaction,
};
use spark_model::traits::{Model, SequenceState};
use spark_runtime::gpu::DevicePtr;

use super::{DecodeSettings, GlmNgramMode, NgramMatch, lookup_ngram_drafts, step};
use crate::scheduler::ResponseSink;
use crate::scheduler::test_fixtures::active_seq;

const VOCAB: usize = 256;
const CAPACITY: usize = 2047;
const LOGITS_BASE: DevicePtr = DevicePtr(0x10_0000);
const STREAM: u64 = 7;

fn settings(ngram_mode: GlmNgramMode) -> DecodeSettings<'static> {
    DecodeSettings {
        think_end_token: None,
        think_start_token: None,
        code_fence_token: None,
        tool_call_start_token: None,
        tool_call_end_token: None,
        reflection_suppress_ids: &[],
        adaptive_sampling: false,
        ngram_mode,
    }
}

struct MockState {
    position: usize,
    dflash2_context_tokens: usize,
    nonce: u64,
    oracle_stream: Vec<u32>,
    oracle_cursor: usize,
    dflash_proposals: Vec<Vec<u32>>,
    recorded_verify_inputs: Vec<Vec<u32>>,
    active_row_oracle: Vec<u32>,
}

struct MockGlmPolicyModel {
    binding: VerifyBindingOwner,
    state: Mutex<MockState>,
    propose_calls: AtomicUsize,
    verify_calls: AtomicUsize,
}

impl MockGlmPolicyModel {
    fn new(
        initial_position: usize,
        oracle_stream: Vec<u32>,
        dflash_proposals: Vec<Vec<u32>>,
    ) -> Self {
        Self {
            binding: VerifyBindingOwner::new(),
            state: Mutex::new(MockState {
                position: initial_position,
                dflash2_context_tokens: initial_position,
                nonce: 1,
                oracle_stream,
                oracle_cursor: 0,
                dflash_proposals,
                recorded_verify_inputs: Vec::new(),
                active_row_oracle: Vec::new(),
            }),
            propose_calls: AtomicUsize::new(0),
            verify_calls: AtomicUsize::new(0),
        }
    }

    fn position_and_captures(&self) -> (usize, usize) {
        let s = self.state.lock().expect("mock lock");
        (s.position, s.dflash2_context_tokens)
    }

    fn verify_inputs(&self) -> Vec<Vec<u32>> {
        self.state
            .lock()
            .expect("mock lock")
            .recorded_verify_inputs
            .clone()
    }

    fn mock_propose(&self, num_drafts: usize) -> Result<Vec<u32>> {
        self.propose_calls.fetch_add(1, Ordering::SeqCst);
        let mut s = self.state.lock().expect("mock lock");
        // Capture-continuity invariant enforced by Glm53Dflash2Runtime::enqueue_proposal_with_projection:
        ensure!(
            s.dflash2_context_tokens == s.position,
            "DFlash2 capture continuity broken: context_tokens={} != position={}",
            s.dflash2_context_tokens,
            s.position
        );
        ensure!(
            !s.dflash_proposals.is_empty(),
            "unexpected DFlash2 proposal call"
        );
        let proposal = s.dflash_proposals.remove(0);
        Ok(proposal.into_iter().take(num_drafts).collect())
    }
}

struct MockLogitsIo {
    total_bytes: usize,
}

impl LogitsIo for MockLogitsIo {
    fn copy_logits(&mut self, destination: &mut [u8]) -> Result<usize> {
        ensure!(
            destination.len() == self.total_bytes,
            "unexpected mock logits destination size"
        );
        Ok(self.total_bytes)
    }

    fn device_logits(&self) -> Option<DevicePtr> {
        Some(LOGITS_BASE)
    }
}

struct MockCommitIo<'a> {
    model: &'a MockGlmPolicyModel,
}

impl VerifyCommitIo for MockCommitIo<'_> {
    fn commit_prefix(&mut self, request: &VerifyRequest, rows: usize) -> Result<usize> {
        let mut s = self.model.state.lock().expect("mock lock");
        ensure!(
            s.position == request.start(),
            "mock commit start drift: {} != {}",
            s.position,
            request.start()
        );
        // Mirror Glm53Exl3Model: full verify commit calls `observe_target_rows`
        // and partial commit calls `commit_prefix_rows`/`replay_partial_wide`/`walk`,
        // advancing DFlash2 context captures in lockstep with committed target rows.
        s.position += rows;
        s.dflash2_context_tokens += rows;
        s.oracle_cursor += rows;
        s.active_row_oracle.clear();
        Ok(s.position)
    }

    fn abort_staged(&mut self) -> Result<()> {
        self.model
            .state
            .lock()
            .expect("mock lock")
            .active_row_oracle
            .clear();
        Ok(())
    }

    fn poison(&mut self) {}
}

impl Model for MockGlmPolicyModel {
    fn requires_verify_policy(&self) -> bool {
        true
    }

    fn bind_verify_policy_request(
        &self,
        tokens: &[u32],
        seq: &SequenceState,
        stream: u64,
    ) -> Result<BoundVerifyRequest> {
        let s = self.state.lock().expect("mock lock");
        let frame = VerifyFrame {
            generation: 1,
            nonce: s.nonce,
            position: s.position,
            capacity: CAPACITY,
            vocab: VOCAB,
            stream,
        };
        self.binding.bind(frame, &seq.tokens, tokens)
    }

    fn decode_verify_with_policy(
        &self,
        request: BoundVerifyRequest,
        policy: &mut dyn VerifyPolicy,
    ) -> Result<VerifyOutcome> {
        self.verify_calls.fetch_add(1, Ordering::SeqCst);
        let verified_req = {
            let mut s = self.state.lock().expect("mock lock");
            let current = VerifyFrame {
                generation: 1,
                nonce: s.nonce,
                position: s.position,
                capacity: CAPACITY,
                vocab: VOCAB,
                stream: STREAM,
            };
            let req = self.binding.consume(request, current)?;
            s.nonce += 1;
            s.recorded_verify_inputs.push(req.inputs().to_vec());
            let cursor = s.oracle_cursor;
            let row_count = req.inputs().len();
            ensure!(
                cursor + row_count <= s.oracle_stream.len(),
                "mock oracle stream exhausted: need {}..{}, have {}",
                cursor,
                cursor + row_count,
                s.oracle_stream.len()
            );
            s.active_row_oracle = s.oracle_stream[cursor..cursor + row_count].to_vec();
            req
        };
        let mut logits = MockLogitsIo {
            total_bytes: verified_req.inputs().len() * VOCAB * 2,
        };
        let mut commit = MockCommitIo { model: self };
        run_verify_policy_transaction(&verified_req, &mut logits, policy, &mut commit)
    }

    fn prefill(
        &self,
        _tokens: &[u32],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        bail!("prefill unused in mock")
    }

    fn prefill_chunk(
        &self,
        _tokens: &[u32],
        _seq: &mut SequenceState,
        _chunk_start: usize,
        _chunk_len: usize,
        _is_last_chunk: bool,
        _stream: u64,
    ) -> Result<DevicePtr> {
        bail!("prefill_chunk unused in mock")
    }

    fn decode(&self, _token: u32, _seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        bail!("ordinary decode unused in mock")
    }

    fn decode_batch(
        &self,
        _tokens: &[u32],
        _seqs: &mut [&mut SequenceState],
        _stream: u64,
    ) -> Result<DevicePtr> {
        bail!("decode_batch unused in mock")
    }

    fn vocab_size(&self) -> usize {
        VOCAB
    }

    fn bind_gpu_to_thread(&self) -> Result<()> {
        Ok(())
    }

    fn alloc_sequence(&self) -> Result<SequenceState> {
        Ok(SequenceState::for_model_owned_state(0))
    }

    fn copy_logits_to_host(&self, _logits_ptr: DevicePtr, _dst: &mut [u8]) -> Result<()> {
        bail!("copy_logits_to_host unused in greedy mock")
    }

    fn logits_buffer_ptr(&self) -> DevicePtr {
        LOGITS_BASE
    }

    fn argmax_on_device(&self, logits_ptr: DevicePtr, _stream: u64) -> Result<u32> {
        let row_bytes = (VOCAB * 2) as u64;
        ensure!(
            logits_ptr.0 >= LOGITS_BASE.0
                && (logits_ptr.0 - LOGITS_BASE.0).is_multiple_of(row_bytes),
            "unexpected mock logits pointer: {:#x}",
            logits_ptr.0
        );
        let row = ((logits_ptr.0 - LOGITS_BASE.0) / row_bytes) as usize;
        let s = self.state.lock().expect("mock lock");
        s.active_row_oracle
            .get(row)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("mock oracle missing row {row}"))
    }

    fn argmax_batch(&self, logits_ptr: DevicePtr, n: usize, stream: u64) -> Result<Vec<u32>> {
        ensure!(n == 1, "mock argmax_batch supports n=1");
        Ok(vec![self.argmax_on_device(logits_ptr, stream)?])
    }

    fn hidden_after_norm(&self) -> DevicePtr {
        DevicePtr::NULL
    }

    fn free_sequence(&self, _seq: &mut SequenceState) -> Result<()> {
        Ok(())
    }

    fn compact_sequence(&self, _seq: &mut SequenceState, _new_slot: usize) -> Result<bool> {
        Ok(true)
    }

    fn cache_sequence(&self, _seq: &SequenceState) {}

    fn checkpoint_ssm_states(&self, _seq: &mut SequenceState) -> Result<()> {
        Ok(())
    }

    fn rollback_ssm_states(&self, _seq: &mut SequenceState, _num_accepted: usize) -> Result<()> {
        Ok(())
    }

    fn has_proposer(&self) -> bool {
        true
    }

    fn proposer_is_dflash(&self) -> bool {
        true
    }

    fn has_self_speculative(&self) -> bool {
        false
    }

    fn save_hidden_for_mtp(&self, _token_idx: usize, _stream: u64) -> Result<()> {
        Ok(())
    }

    fn trim_proposer_state(
        &self,
        _seq: &mut SequenceState,
        _num_accepted: usize,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    fn run_mtp_propose(
        &self,
        _token: u32,
        _position: usize,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Option<u32>> {
        Ok(self.mock_propose(1)?.into_iter().next())
    }

    fn run_mtp_propose_multi(
        &self,
        _token: u32,
        _position: usize,
        num_drafts: usize,
        _seq: &mut SequenceState,
        _stream: u64,
        _grammar_bitmask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        self.mock_propose(num_drafts)
    }

    fn decode_draft(
        &self,
        _token: u32,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        bail!("decode_draft unused in mock")
    }

    fn decode_verify(
        &self,
        _tokens: &[u32],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Vec<u32>> {
        bail!("GLM mock requires decode_verify_with_policy")
    }

    fn decode_verify_graphed(
        &self,
        _tokens: &[u32; 2],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 2]> {
        bail!("GLM mock requires decode_verify_with_policy")
    }

    fn decode_verify_graphed_k3(
        &self,
        _tokens: &[u32; 3],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 3]> {
        bail!("GLM mock requires decode_verify_with_policy")
    }

    fn decode_verify_graphed_k4(
        &self,
        _tokens: &[u32; 4],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 4]> {
        bail!("GLM mock requires decode_verify_with_policy")
    }

    fn generate_speculative(
        &self,
        _prompt_tokens: &[u32],
        _params: &spark_runtime::sampler::SamplingParams,
        _num_drafts: usize,
    ) -> Result<spark_model::engine::GenerateResult> {
        bail!("generate_speculative unused in mock")
    }

    fn num_free_blocks(&self) -> usize {
        1024
    }

    fn num_total_blocks(&self) -> usize {
        1024
    }

    fn synchronize_stream(&self, _stream: u64) -> Result<()> {
        Ok(())
    }

    fn default_stream(&self) -> u64 {
        STREAM
    }
}

fn make_glm_active(
    prompt: Vec<u32>,
    last_token: u32,
) -> (
    Vec<crate::scheduler::ActiveSeq>,
    tokio::sync::oneshot::Receiver<Result<crate::api::InferenceResponse>>,
) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let mut seq = active_seq(ResponseSink::Blocking(Some(tx)), 0);
    let len = prompt.len();
    seq.seq.tokens = prompt;
    seq.seq.seq_len = len;
    seq.seq.prompt_len = len;
    seq.seq.kv_valid_tokens = len;
    seq.last_token = last_token;
    seq.output_tokens.clear();
    seq.eos_tokens = vec![255];
    seq.think_ended = false;
    seq.tool_call_end_token = None;
    seq.temperature = 0.0;
    seq.remaining = 64;
    seq.max_output_tokens = 64;
    (vec![seq], rx)
}

#[test]
fn lookup_ngram_extracts_exact_match_prefers_longest_then_most_recent() {
    // History ends with [10, 20] + last_token=30 -> 3-gram [10, 20, 30].
    // Two 3-gram occurrences exist: earlier followed by [1, 2, 3, 4], recent by [5, 6, 7, 8].
    let tokens = vec![10, 20, 30, 1, 2, 3, 4, 99, 10, 20, 30, 5, 6, 7, 8, 10, 20];
    assert_eq!(
        lookup_ngram_drafts(&tokens, 30, 4, VOCAB, None),
        Some(NgramMatch {
            drafts: vec![5, 6, 7, 8],
            match_len: 3,
        }),
        "equal-length matches must choose the most recent occurrence"
    );

    // Strictly longer earlier match (4-gram [99, 10, 20, 30]) beats shorter recent 3-gram.
    let longer_earlier = vec![
        99, 10, 20, 30, 1, 2, 3, 4, 88, 10, 20, 30, 5, 6, 7, 8, 99, 10, 20,
    ];
    assert_eq!(
        lookup_ngram_drafts(&longer_earlier, 30, 4, VOCAB, None),
        Some(NgramMatch {
            drafts: vec![1, 2, 3, 4],
            match_len: 4,
        }),
        "strictly longer suffix match must win over a shorter recent one"
    );

    // 2-gram match must be declined (requires >= 3-gram).
    let two_gram_only = vec![1, 20, 30, 41, 42, 43, 44, 2, 20];
    assert_eq!(
        lookup_ngram_drafts(&two_gram_only, 30, 4, VOCAB, None),
        None,
        "2-gram suffix must fall back to DFlash2"
    );

    // Match with fewer than `requested` trailing tokens must be skipped
    // (`end = 3`, `len = 6` -> only 3 tokens `[41, 10, 20]` follow, fewer than 4).
    let truncated_tail = vec![10, 20, 30, 41, 10, 20];
    assert_eq!(
        lookup_ngram_drafts(&truncated_tail, 30, 4, VOCAB, None),
        None,
        "insufficient continuation length must fall back to DFlash2"
    );

    // Grammar bitmask filtering skips a disallowed first draft token.
    let mut mask = vec![0i32; VOCAB.div_ceil(32)];
    // Allow token 1 (from earlier occurrence), disallow token 5 (from recent occurrence).
    mask[0] = 1i32 << 1;
    assert_eq!(
        lookup_ngram_drafts(&tokens, 30, 4, VOCAB, Some(&mask)),
        Some(NgramMatch {
            drafts: vec![1, 2, 3, 4],
            match_len: 3,
        }),
        "grammar-disallowed recent match should skip to an allowed match"
    );

    let empty_mask = vec![0i32; VOCAB.div_ceil(32)];
    assert_eq!(
        lookup_ngram_drafts(&tokens, 30, 4, VOCAB, Some(&empty_mask)),
        None,
        "grammar-disallowed candidates must fall back to DFlash2"
    );
}

#[test]
fn hybrid_ngram_skips_dflash2_on_match_preserves_captures_and_falls_back_losslessly() {
    // Prompt has repeated code span [10, 11, 12, 13, 14, 15, 16, 17].
    // Initial last_token = 1 does NOT form a 3-gram match -> Step 1 uses DFlash2.
    let prompt = vec![10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23];
    // Step 1 (DFlash2): inputs = [1, 10, 11, 12, 99]
    //   Oracle emits [10, 11, 12, 13] on rows 0..=3 -> 3 accepted drafts (10,11,12), bonus = 13.
    //   Committed inputs: [1, 10, 11, 12] -> seq.tokens now ends with [..., 10, 11, 12], last_token = 13!
    // Step 2 (N-gram hit! 4-gram [10, 11, 12, 13] matches prompt[0..4]!):
    //   N-gram proposes [14, 15, 16, 17] WITHOUT calling DFlash2::propose!
    //   inputs = [13, 14, 15, 16, 17].
    //   Oracle emits [14, 15, 16, 17, 50] -> all 4 drafts accepted + bonus 50!
    //   Committed inputs: [13, 14, 15, 16, 17] -> seq.tokens ends with [13..=17], last_token = 50.
    // Step 3 (No match for [16, 17, 50] -> seamless fallback to DFlash2 with aligned captures!):
    //   DFlash2 proposes [51, 52, 53, 54], oracle emits [51, 52, 60, 61, 62] -> accepts 2 + bonus 60.
    // Flat ground-truth target oracle stream across all 3 steps:
    //   Step 1 commits 4 rows: [10, 11, 12, 13] (anchor + 3 accepted drafts; bonus 13)
    //   Step 2 commits 5 rows: [14, 15, 16, 17, 50] (anchor + 4 accepted drafts; bonus 50)
    //   Step 3 commits 3 rows: [51, 52, 60] (anchor + 2 accepted drafts; bonus 60)
    //   Trailing lookahead entries [61, 62] cover unconsumed verify rows on step 3.
    let oracle_stream = vec![10, 11, 12, 13, 14, 15, 16, 17, 50, 51, 52, 60, 61, 62];
    let model = MockGlmPolicyModel::new(
        prompt.len(),
        oracle_stream,
        vec![vec![10, 11, 12, 99], vec![51, 52, 53, 54]],
    );
    let (mut active, mut rx) = make_glm_active(prompt.clone(), 1);
    let mut cache = vec![true];
    let s = settings(GlmNgramMode::Enabled);

    // Step 1: no n-gram match -> DFlash2 proposes.
    step(&model, &mut active, &mut cache, 4, &s);
    assert_eq!(
        active.len(),
        1,
        "step 1 retired: {:?}",
        rx.try_recv().map(|r| r.err())
    );
    assert_eq!(model.propose_calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.verify_calls.load(Ordering::SeqCst), 1);
    assert_eq!(active[0].last_token, 13);
    assert_eq!(
        model.position_and_captures(),
        (prompt.len() + 4, prompt.len() + 4)
    );

    // Step 2: 4-gram [10, 11, 12, 13] matches prompt -> DFlash2 skipped completely!
    step(&model, &mut active, &mut cache, 4, &s);
    assert_eq!(
        active.len(),
        1,
        "step 2 retired: {:?}",
        rx.try_recv().map(|r| r.err())
    );
    assert_eq!(
        model.propose_calls.load(Ordering::SeqCst),
        1,
        "DFlash2::propose must be skipped when hybrid n-gram matches"
    );
    assert_eq!(model.verify_calls.load(Ordering::SeqCst), 2);
    assert_eq!(active[0].last_token, 50);
    assert_eq!(
        model.position_and_captures(),
        (prompt.len() + 9, prompt.len() + 9),
        "target verifier must keep DFlash2 context captures aligned on n-gram steps"
    );

    // Step 3: novel suffix [16, 17, 50] -> falls back cleanly to DFlash2 with intact captures!
    step(&model, &mut active, &mut cache, 4, &s);
    assert_eq!(
        active.len(),
        1,
        "step 3 retired: {:?}",
        rx.try_recv().map(|r| r.err())
    );
    assert_eq!(
        model.propose_calls.load(Ordering::SeqCst),
        2,
        "non-matching step after n-gram must fall back seamlessly to DFlash2"
    );
    assert_eq!(model.verify_calls.load(Ordering::SeqCst), 3);
    assert_eq!(active[0].last_token, 60);
    assert_eq!(
        model.position_and_captures(),
        (prompt.len() + 12, prompt.len() + 12)
    );

    // Verify exact inputs sent to the target verifier on each step.
    assert_eq!(
        model.verify_inputs(),
        vec![
            vec![1, 10, 11, 12, 99],
            vec![13, 14, 15, 16, 17],
            vec![50, 51, 52, 53, 54],
        ]
    );
    // Verify lossless output stream across DFlash2 -> N-gram -> DFlash2 transitions.
    assert_eq!(
        active[0].output_tokens,
        vec![10, 11, 12, 13, 14, 15, 16, 17, 50, 51, 52, 60]
    );
}

#[test]
fn ngram_partial_accept_commits_exact_prefix_and_keeps_captures_aligned() {
    // Prompt ends with [10, 11], last_token = 12 -> 3-gram [10, 11, 12] matches prompt[0..3].
    let prompt = vec![10, 11, 12, 13, 14, 15, 16, 30, 31, 10, 11];
    // Flat ground-truth target oracle stream:
    //   Step 1 (N-gram): proposes [13, 14, 15, 16]. Target emits [13, 14, 77] (3 rows committed).
    //   Step 2 (DFlash2 fallback on [13, 14, 77]): proposes [78, 79, 80, 81]. Target emits [78, 82] (2 rows committed).
    let oracle_stream = vec![13, 14, 77, 78, 82, 92, 93, 94];
    let model = MockGlmPolicyModel::new(prompt.len(), oracle_stream, vec![vec![78, 79, 80, 81]]);
    let (mut active, mut rx) = make_glm_active(prompt.clone(), 12);
    let mut cache = vec![true];
    let s = settings(GlmNgramMode::Enabled);

    step(&model, &mut active, &mut cache, 4, &s);
    assert_eq!(
        active.len(),
        1,
        "step 1 retired: {:?}",
        rx.try_recv().map(|r| r.err())
    );
    assert_eq!(model.propose_calls.load(Ordering::SeqCst), 0);
    assert_eq!(active[0].seq.seq_len, prompt.len() + 3);
    assert_eq!(
        model.position_and_captures(),
        (prompt.len() + 3, prompt.len() + 3)
    );
    assert_eq!(active[0].last_token, 77);

    step(&model, &mut active, &mut cache, 4, &s);
    assert_eq!(
        active.len(),
        1,
        "step 2 retired: {:?}",
        rx.try_recv().map(|r| r.err())
    );
    assert_eq!(model.propose_calls.load(Ordering::SeqCst), 1);
    assert_eq!(active[0].seq.seq_len, prompt.len() + 5);
    assert_eq!(
        model.position_and_captures(),
        (prompt.len() + 5, prompt.len() + 5)
    );
    assert_eq!(active[0].output_tokens, vec![13, 14, 77, 78, 82]);
}

#[test]
fn disabled_ngram_mode_always_calls_dflash2_even_on_exact_match() {
    let prompt = vec![10, 11, 12, 13, 14, 15, 16, 30, 31, 10, 11];
    let oracle_stream = vec![40, 41, 42, 43, 44];
    let model = MockGlmPolicyModel::new(prompt.len(), oracle_stream, vec![vec![40, 41, 42, 43]]);
    let (mut active, mut rx) = make_glm_active(prompt, 12);
    let mut cache = vec![true];

    step(
        &model,
        &mut active,
        &mut cache,
        4,
        &settings(GlmNgramMode::Disabled),
    );
    assert_eq!(
        active.len(),
        1,
        "step retired: {:?}",
        rx.try_recv().map(|r| r.err())
    );
    assert_eq!(
        model.propose_calls.load(Ordering::SeqCst),
        1,
        "GlmNgramMode::Disabled must keep invoking DFlash2 unchanged"
    );
    assert_eq!(model.verify_inputs(), vec![vec![12, 40, 41, 42, 43]]);
    assert_eq!(active[0].output_tokens, vec![40, 41, 42, 43, 44]);
}
