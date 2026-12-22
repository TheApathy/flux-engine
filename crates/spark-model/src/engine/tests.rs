// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn argmax_bf16(data: &[u8]) -> u32 {
    debug_assert!(data.len().is_multiple_of(2));
    let n = data.len() / 2;
    if n == 0 {
        return 0;
    }
    let mut best_idx = 0u32;
    let mut best_val = bf16_to_f32(data[0], data[1]);
    for i in 1..n {
        let val = bf16_to_f32(data[i * 2], data[i * 2 + 1]);
        if val > best_val {
            best_val = val;
            best_idx = i as u32;
        }
    }
    best_idx
}

#[inline]
fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = (lo as u32) | ((hi as u32) << 8);
    f32::from_bits(bits << 16)
}
use crate::traits::SequenceState;
use atlas_core::config::ModelConfig;
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::mock::MockGpuBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};

/// Mock model that returns predetermined logits.
struct MockModel {
    gpu: MockGpuBackend,
    vocab_size: usize,
    /// Token ID returned on each decode step (wraps around).
    output_sequence: Vec<u32>,
    buffers: BufferArena,
    _kv_cache: parking_lot::Mutex<PagedKvCache>,
    alloc_calls: AtomicUsize,
    free_calls: AtomicUsize,
    speculative_calls: AtomicUsize,
}

impl MockModel {
    fn new(output_sequence: Vec<u32>) -> Self {
        let config = ModelConfig::qwen3_next_80b_nvfp4();
        let gpu = MockGpuBackend::new();
        let buffers = BufferArena::new(&config, 1, 4096, 16, 1, &gpu).unwrap();
        let kv_config = KvCacheConfig {
            block_size: 16,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            num_layers: config.num_attention_layers(),
            dtype: KvCacheDtype::Fp8,
            layer_dtypes: vec![],
            layer_dims: vec![],
            cache_blocks_per_seq: None,
            subspace_rank: 0,
        };
        let kv_cache = PagedKvCache::new(kv_config, 10, &gpu).unwrap();

        Self {
            gpu,
            vocab_size: config.vocab_size,
            output_sequence,
            buffers,
            _kv_cache: parking_lot::Mutex::new(kv_cache),
            alloc_calls: AtomicUsize::new(0),
            free_calls: AtomicUsize::new(0),
            speculative_calls: AtomicUsize::new(0),
        }
    }

    /// Write BF16 logits that make `token_id` the argmax.
    fn write_logits_for_token(&self, token_id: u32) -> DevicePtr {
        let ptr = self.buffers.logits();
        let byte_len = self.vocab_size * 2;
        let mut logits = vec![0u8; byte_len];
        // Set all to -1.0 (BF16: 0xBF80)
        for i in 0..self.vocab_size {
            logits[i * 2] = 0x80;
            logits[i * 2 + 1] = 0xBF;
        }
        // Set target token to 10.0 (BF16: 0x4120)
        let idx = token_id as usize;
        if idx < self.vocab_size {
            logits[idx * 2] = 0x20;
            logits[idx * 2 + 1] = 0x41;
        }
        self.gpu.copy_h2d(&logits, ptr).unwrap();
        ptr
    }
}

impl Model for MockModel {
    fn synchronize_stream(&self, stream: u64) -> Result<()> {
        self.gpu.synchronize(stream)
    }

    fn prefill(
        &self,
        _tokens: &[u32],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<DevicePtr> {
        let token_id = self.output_sequence[0];
        Ok(self.write_logits_for_token(token_id))
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        _chunk_start: usize,
        _chunk_len: usize,
        is_last_chunk: bool,
        _stream: u64,
    ) -> Result<DevicePtr> {
        if is_last_chunk {
            self.prefill(tokens, seq, 0)
        } else {
            Ok(DevicePtr::NULL)
        }
    }

    fn decode(&self, _token: u32, seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        seq.seq_len += 1;
        let idx = seq.seq_len.min(self.output_sequence.len() - 1);
        let token_id = self.output_sequence[idx];
        Ok(self.write_logits_for_token(token_id))
    }

    fn decode_batch(
        &self,
        _tokens: &[u32],
        _seqs: &mut [&mut SequenceState],
        _stream: u64,
    ) -> Result<DevicePtr> {
        Ok(self.buffers.logits())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn bind_gpu_to_thread(&self) -> Result<()> {
        Ok(())
    }

    fn alloc_sequence(&self) -> Result<SequenceState> {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        Ok(SequenceState {
            tokens: Vec::new(),
            block_table: Vec::new(),
            seq_len: 0,
            rotary_positions: crate::traits::RotaryPositions::identity(),
            qwen4_qsa_required: false,
            layer_states: Vec::new(),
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
            qwen4_prefill_lineage: crate::traits::Qwen4PrefillLineage::Unset,
            cached_prefix_tokens: 0,
            kv_valid_tokens: 0,
            prompt_len: 0,
            disk_block_ids: Vec::new(),
            mtp_lastk_host_buf: Vec::new(),
            mtp_lastk_host_filled: 0,
            mtp_lastk_end_abs: 0,
            disk_last_offloaded_per_layer: Vec::new(),
        })
    }

    fn copy_logits_to_host(&self, logits_ptr: DevicePtr, dst: &mut [u8]) -> Result<()> {
        self.gpu.copy_d2h(logits_ptr, dst)
    }

    fn logits_buffer_ptr(&self) -> DevicePtr {
        DevicePtr(0)
    }

    fn argmax_on_device(&self, logits_ptr: DevicePtr, _stream: u64) -> Result<u32> {
        // Mock: copy to host and use CPU argmax
        let mut buf = vec![0u8; self.vocab_size * 2];
        self.gpu.copy_d2h(logits_ptr, &mut buf)?;
        Ok(argmax_bf16(&buf))
    }

    fn argmax_batch(&self, logits_ptr: DevicePtr, n: usize, stream: u64) -> Result<Vec<u32>> {
        let mut results = Vec::with_capacity(n);
        let v = self.vocab_size;
        for i in 0..n {
            let ptr = DevicePtr(logits_ptr.0 + (i * v * 2) as u64);
            results.push(self.argmax_on_device(ptr, stream)?);
        }
        Ok(results)
    }

    fn hidden_after_norm(&self) -> DevicePtr {
        self.buffers.norm_output()
    }

    fn decode_verify(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<Vec<u32>> {
        let mut results = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let logits = self.decode(token, seq, stream)?;
            let tok = self.argmax_on_device(logits, stream)?;
            results.push(tok);
        }
        Ok(results)
    }

    fn checkpoint_ssm_states(&self, _seq: &mut SequenceState) -> Result<()> {
        Ok(()) // No SSM states in mock
    }

    fn rollback_ssm_states(&self, _seq: &mut SequenceState, _num_accepted: usize) -> Result<()> {
        Ok(()) // No SSM states in mock
    }

    fn generate_speculative(
        &self,
        prompt_tokens: &[u32],
        params: &spark_runtime::sampler::SamplingParams,
        _num_drafts: usize,
    ) -> Result<crate::engine::GenerateResult> {
        self.speculative_calls.fetch_add(1, Ordering::Relaxed);
        // Fallback to regular generation in mock
        crate::engine::generate(self, prompt_tokens, params)
    }

    fn has_proposer(&self) -> bool {
        false
    }
    fn has_self_speculative(&self) -> bool {
        false
    }
    fn decode_draft(&self, token: u32, seq: &mut SequenceState, stream: u64) -> Result<DevicePtr> {
        self.decode(token, seq, stream)
    }

    fn cache_sequence(&self, _seq: &SequenceState) {}

    fn free_sequence(&self, _seq: &mut SequenceState) -> Result<()> {
        self.free_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn compact_sequence(&self, seq: &mut SequenceState, new_slot: usize) -> Result<bool> {
        seq.slot_idx = new_slot;
        Ok(true)
    }

    fn decode_verify_graphed(
        &self,
        tokens: &[u32; 2],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<[u32; 2]> {
        let r = self.decode_verify(&tokens[..], seq, stream)?;
        Ok([r[0], r[1]])
    }

    fn decode_verify_graphed_k3(
        &self,
        tokens: &[u32; 3],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<[u32; 3]> {
        let r = self.decode_verify(&tokens[..], seq, stream)?;
        Ok([r[0], r[1], r[2]])
    }

    fn decode_verify_graphed_k4(
        &self,
        tokens: &[u32; 4],
        seq: &mut SequenceState,
        stream: u64,
    ) -> Result<[u32; 4]> {
        let r = self.decode_verify(&tokens[..], seq, stream)?;
        Ok([r[0], r[1], r[2], r[3]])
    }

    fn save_hidden_for_mtp(&self, _token_idx: usize, _stream: u64) -> Result<()> {
        Ok(())
    }

    fn run_mtp_propose(
        &self,
        _token: u32,
        _position: usize,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Option<u32>> {
        Ok(None) // No proposer in mock
    }

    fn run_mtp_propose_multi(
        &self,
        _token: u32,
        _position: usize,
        _num_drafts: usize,
        _seq: &mut SequenceState,
        _stream: u64,
        _grammar_bitmask: Option<&[i32]>,
    ) -> Result<Vec<u32>> {
        Ok(Vec::new()) // No proposer in mock
    }

    fn trim_proposer_state(
        &self,
        _seq: &mut SequenceState,
        _num_accepted: usize,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }
}

#[test]
fn test_generate_stops_on_eos() {
    // Output: token 42, token 99, then EOS (token 2).
    let model = MockModel::new(vec![42, 99, 2]);

    let params = SamplingParams {
        stop_token_ids: vec![2],
        ..SamplingParams::greedy(10)
    };

    let result = generate(&model, &[1, 2, 3], &params).unwrap();
    assert_eq!(result.output_tokens, vec![42, 99, 2]);
    assert_eq!(result.finish_reason, "stop");
}

#[test]
fn test_generate_stops_on_max_tokens() {
    // Output: token 10 repeated.
    let model = MockModel::new(vec![10, 10, 10, 10, 10]);

    let params = SamplingParams {
        stop_token_ids: vec![2],
        ..SamplingParams::greedy(3)
    };

    let result = generate(&model, &[1], &params).unwrap();
    assert_eq!(result.output_tokens, vec![10, 10, 10]);
    assert_eq!(result.finish_reason, "length");
    assert_eq!(model.alloc_calls.load(Ordering::Relaxed), 1);
    assert_eq!(model.free_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn test_generate_zero_max_tokens_skips_model_work() {
    let model = MockModel::new(Vec::new());
    let params = SamplingParams::greedy(0);

    let result = generate(&model, &[1], &params).unwrap();
    assert!(result.output_tokens.is_empty());
    assert_eq!(result.finish_reason, "length");
    assert_eq!(model.alloc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.free_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.speculative_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn test_generate_streaming_zero_max_tokens_skips_callback() {
    let model = MockModel::new(Vec::new());
    let params = SamplingParams::greedy(0);
    let mut callback_calls = 0;

    let result = generate_streaming(&model, &[1], &params, |_| callback_calls += 1).unwrap();
    assert!(result.output_tokens.is_empty());
    assert_eq!(result.finish_reason, "length");
    assert_eq!(callback_calls, 0);
    assert_eq!(model.alloc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.free_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.speculative_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn test_generate_speculative_zero_max_tokens_skips_delegation() {
    let model = MockModel::new(Vec::new());
    let params = SamplingParams::greedy(0);

    let result = generate_speculative(&model, &[1], &params, 3).unwrap();
    assert!(result.output_tokens.is_empty());
    assert_eq!(result.finish_reason, "length");
    assert_eq!(model.speculative_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.alloc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.free_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn test_generate_speculative_nonzero_delegates_once() {
    let model = MockModel::new(vec![42]);
    let params = SamplingParams::greedy(1);

    let result = generate_speculative(&model, &[1], &params, 3).unwrap();
    assert_eq!(result.output_tokens, vec![42]);
    assert_eq!(result.finish_reason, "length");
    assert_eq!(model.speculative_calls.load(Ordering::Relaxed), 1);
    assert_eq!(model.alloc_calls.load(Ordering::Relaxed), 1);
    assert_eq!(model.free_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn test_generate_immediate_stop() {
    // First token is EOS.
    let model = MockModel::new(vec![2]);

    let params = SamplingParams {
        stop_token_ids: vec![2],
        ..SamplingParams::greedy(10)
    };

    let result = generate(&model, &[1], &params).unwrap();
    assert_eq!(result.output_tokens, vec![2]);
    assert_eq!(result.finish_reason, "stop");
}

#[test]
fn test_argmax_bf16_basic() {
    // [1.0, 3.0, 2.0] in BF16
    let data: Vec<u8> = vec![
        0x80, 0x3F, // 1.0
        0x40, 0x40, // 3.0
        0x00, 0x40, // 2.0
    ];
    assert_eq!(argmax_bf16(&data), 1);
}

/// Dispatch-gating: the default `decode_draft_sparse` trait impl (which the
/// MockModel does NOT override) must delegate to `decode_draft` — proving that
/// when the sparse feature is unavailable the ORIGINAL draft path runs
/// byte-for-byte. We verify both drafters produce the identical argmax token
/// and identical seq_len advancement from the same starting state.
#[test]
fn test_decode_draft_sparse_defaults_to_decode_draft() {
    let model = MockModel::new(vec![10, 20, 30, 40]);

    // Run the DENSE draft once.
    let mut seq_dense = model.alloc_sequence().unwrap();
    let dense_logits = model.decode_draft(7, &mut seq_dense, 0).unwrap();
    let dense_tok = model.argmax_on_device(dense_logits, 0).unwrap();
    let dense_len = seq_dense.seq_len;

    // Run the SPARSE draft (default trait impl → decode_draft) from the same
    // starting state. The threshold argument is ignored by the default impl.
    let mut seq_sparse = model.alloc_sequence().unwrap();
    let sparse_logits = model
        .decode_draft_sparse(7, 0.01, &mut seq_sparse, 0)
        .unwrap();
    let sparse_tok = model.argmax_on_device(sparse_logits, 0).unwrap();
    let sparse_len = seq_sparse.seq_len;

    assert_eq!(
        dense_tok, sparse_tok,
        "OFF-path: sparse draft default must yield the SAME token as dense draft"
    );
    assert_eq!(
        dense_len, sparse_len,
        "OFF-path: sparse draft default must advance seq_len identically"
    );
}

#[test]
fn test_generate_rejects_empty_prompt_without_allocating() {
    let model = MockModel::new(vec![42]);
    let params = SamplingParams::greedy(4);

    assert!(generate(&model, &[], &params).is_err());
    assert!(generate_streaming(&model, &[], &params, |_| {}).is_err());
    assert!(generate_speculative(&model, &[], &params, 2).is_err());
    assert_eq!(model.alloc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.free_calls.load(Ordering::Relaxed), 0);
    assert_eq!(model.speculative_calls.load(Ordering::Relaxed), 0);
}
