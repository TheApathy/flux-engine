// SPDX-License-Identifier: AGPL-3.0-only

//! Production `Model` boundary for the single-sequence GLM-5.3 EXL3 target.

use anyhow::{Result, bail, ensure};
use spark_runtime::gpu::DevicePtr;

use crate::traits::{Model, SequenceState};

use super::target_model_exl3::Glm53Exl3Model;

const ONLY_SLOT: usize = 0;
use super::verify_policy_binding::BoundVerifyRequest;
use super::verify_policy_transaction::{VerifyOutcome, VerifyPolicy};

impl Model for Glm53Exl3Model {
    fn requires_verify_policy(&self) -> bool {
        true
    }

    fn bind_verify_policy_request(
        &self,
        tokens: &[u32],
        seq: &SequenceState,
        stream: u64,
    ) -> Result<BoundVerifyRequest> {
        self.bind_policy_request(tokens, seq, stream)
    }

    fn decode_verify_with_policy(
        &self,
        request: BoundVerifyRequest,
        policy: &mut dyn VerifyPolicy,
    ) -> Result<VerifyOutcome> {
        self.verify_dflash2_with_policy(request, policy)
    }

    fn poison_verify_policy(&self, stream: u64) {
        self.poison_verify(stream);
    }

    fn prefill(&self, tokens: &[u32], seq: &mut SequenceState, stream: u64) -> Result<DevicePtr> {
        let logits = self.prefill_for_slot(seq.slot_idx, tokens, 0, stream)?;
        seq.tokens = tokens.to_vec();
        seq.seq_len = tokens.len();
        seq.prompt_len = tokens.len();
        seq.kv_valid_tokens = tokens.len();
        Ok(logits)
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        _is_last_chunk: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            chunk_len > 0
                && chunk_start
                    .checked_add(chunk_len)
                    .is_some_and(|end| end <= tokens.len()),
            "GLM-5.3 EXL3 prefill_chunk [{chunk_start}..+{chunk_len}] out of bounds for {} tokens",
            tokens.len()
        );
        let chunk = &tokens[chunk_start..chunk_start + chunk_len];
        let logits = self.prefill_for_slot(seq.slot_idx, chunk, chunk_start, stream)?;
        if chunk_start == 0 {
            seq.tokens = chunk.to_vec();
            seq.prompt_len = tokens.len();
        } else {
            seq.tokens.extend_from_slice(chunk);
        }
        seq.seq_len = chunk_start + chunk_len;
        seq.kv_valid_tokens = seq.seq_len;
        Ok(logits)
    }

    fn decode(&self, token: u32, seq: &mut SequenceState, stream: u64) -> Result<DevicePtr> {
        let logits = self.decode_token_for_slot(seq.slot_idx, token, stream)?;
        seq.tokens.push(token);
        seq.seq_len += 1;
        seq.kv_valid_tokens = seq.seq_len;
        Ok(logits)
    }

    fn decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        stream: u64,
    ) -> Result<DevicePtr> {
        if tokens.is_empty() || tokens.len() != seqs.len() {
            bail!(
                "GLM-5.3 EXL3 decode batch mismatch: {} tokens and {} sequences",
                tokens.len(),
                seqs.len()
            );
        }
        if tokens.len() == 1 {
            return self.decode(tokens[0], seqs[0], stream);
        }
        let seq_slots: Vec<usize> = seqs.iter().map(|s| s.slot_idx).collect();
        self.decode_batch_slots(tokens, &seq_slots, stream)?;
        for (&token, seq) in tokens.iter().zip(seqs.iter_mut()) {
            seq.tokens.push(token);
            seq.seq_len += 1;
            seq.kv_valid_tokens = seq.seq_len;
        }
        Ok(self.logits_ptr())
    }

    fn vocab_size(&self) -> usize {
        self.vocab()
    }

    fn bind_gpu_to_thread(&self) -> Result<()> {
        self.bind_thread()
    }

    fn alloc_sequence(&self) -> Result<SequenceState> {
        if self.max_batch() == 1 {
            self.claim_sequence()?;
            return Ok(SequenceState::for_model_owned_state(ONLY_SLOT));
        }
        let slot = self.claim_sequence_slot()?;
        Ok(SequenceState::for_model_owned_state(slot))
    }

    fn copy_logits_to_host(&self, logits_ptr: DevicePtr, dst: &mut [u8]) -> Result<()> {
        self.copy_logits(logits_ptr, dst)
    }

    fn logits_buffer_ptr(&self) -> DevicePtr {
        self.logits_ptr()
    }

    fn argmax_on_device(&self, logits_ptr: DevicePtr, stream: u64) -> Result<u32> {
        self.argmax_rows_device(logits_ptr, 1, stream)?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("GLM-5.3 EXL3 device argmax returned empty result"))
    }

    fn argmax_batch(&self, logits_ptr: DevicePtr, n: usize, stream: u64) -> Result<Vec<u32>> {
        let max_batch = self.max_batch() as usize;
        if n == 0 || n > max_batch {
            bail!("GLM-5.3 EXL3 argmax batch expects 1..={max_batch} rows, got {n}");
        }
        self.argmax_rows_device(logits_ptr, n, stream)
    }

    fn hidden_after_norm(&self) -> DevicePtr {
        DevicePtr::NULL
    }

    fn free_sequence(&self, seq: &mut SequenceState) -> Result<()> {
        self.release_sequence_slot(seq.slot_idx);
        Ok(())
    }

    fn compact_sequence(&self, seq: &mut SequenceState, new_slot: usize) -> Result<bool> {
        if seq.slot_idx == new_slot {
            Ok(true)
        } else if self.max_batch() == 1 {
            bail!("GLM-5.3 EXL3 cannot compact its only sequence into slot {new_slot}")
        } else {
            // Multi-slot GLM-5.3 sequences own fixed KDA/DSA buffers in the arena.
            Ok(false)
        }
    }

    fn cache_sequence(&self, _seq: &SequenceState) {}

    fn checkpoint_ssm_states(&self, _seq: &mut SequenceState) -> Result<()> {
        Ok(())
    }

    fn rollback_ssm_states(&self, _seq: &mut SequenceState, _num_accepted: usize) -> Result<()> {
        // The GLM verifier restores and serially replays a partial prefix before
        // returning, so the scheduler-level rollback hook has no remaining work.
        Ok(())
    }

    fn has_proposer(&self) -> bool {
        self.has_dflash2()
    }

    fn proposer_is_dflash(&self) -> bool {
        self.has_dflash2()
    }

    fn proposer_arm_kind(&self, arm: u8) -> Option<crate::speculative::DraftProposerKind> {
        (arm == 0 && self.has_dflash2()).then_some(crate::speculative::DraftProposerKind::DFlash)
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
        token: u32,
        _position: usize,
        _seq: &mut SequenceState,
        stream: u64,
    ) -> Result<Option<u32>> {
        Ok(self.propose_dflash2(token, 1, stream)?.into_iter().next())
    }

    fn run_mtp_propose_multi(
        &self,
        token: u32,
        _position: usize,
        num_drafts: usize,
        _seq: &mut SequenceState,
        stream: u64,
        _grammar_bitmask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        self.propose_dflash2(token, num_drafts, stream)
    }

    fn decode_draft(
        &self,
        _token: u32,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        bail!("GLM-5.3 EXL3 has no trait-level drafter wired")
    }

    fn decode_verify(
        &self,
        _tokens: &[u32],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Vec<u32>> {
        bail!(
            "GLM EXL3 requires bound policy-before-commit verification; raw Model verifier refused"
        )
    }

    fn decode_verify_graphed(
        &self,
        tokens: &[u32; 2],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<[u32; 2]> {
        self.decode_verify(tokens, seq, stream)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("GLM DFlash2 K2 verifier returned the wrong row count"))
    }

    fn decode_verify_graphed_k3(
        &self,
        tokens: &[u32; 3],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<[u32; 3]> {
        self.decode_verify(tokens, seq, stream)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("GLM DFlash2 K3 verifier returned the wrong row count"))
    }

    fn decode_verify_graphed_k4(
        &self,
        tokens: &[u32; 4],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<[u32; 4]> {
        self.decode_verify(tokens, seq, stream)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("GLM DFlash2 K4 verifier returned the wrong row count"))
    }

    fn decode_verify_graphed_kgamma(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<Vec<u32>> {
        self.decode_verify(tokens, seq, stream)
    }

    fn generate_speculative(
        &self,
        _prompt_tokens: &[u32],
        _params: &spark_runtime::sampler::SamplingParams,
        _num_drafts: usize,
    ) -> Result<crate::engine::GenerateResult> {
        bail!("GLM-5.3 EXL3 speculative generation is not exposed through Model")
    }

    fn prepare_vision_embed(&self, images: &[(Vec<f32>, usize, usize)]) -> Result<()> {
        self.prepare_vision_images(images)
    }

    fn has_ssm_layers(&self) -> bool {
        true
    }

    fn is_mla(&self) -> bool {
        true
    }

    fn num_free_blocks(&self) -> usize {
        1 << 20
    }

    fn num_total_blocks(&self) -> usize {
        1 << 20
    }

    fn synchronize_stream(&self, stream: u64) -> Result<()> {
        self.gpu().synchronize(stream)
    }

    fn default_stream(&self) -> u64 {
        self.gpu().default_stream()
    }
}
