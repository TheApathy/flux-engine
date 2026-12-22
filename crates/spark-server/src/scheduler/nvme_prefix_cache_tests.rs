// SPDX-License-Identifier: AGPL-3.0-only

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail, ensure};
use parking_lot::Mutex;
use spark_model::engine::GenerateResult;
use spark_model::traits::{Model, SequenceState};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::sampler::SamplingParams;
use spark_storage::{
    PrefixSnapshotKey, PrefixSnapshotPayload, PrefixSnapshotStore, PrefixSnapshotStoreConfig,
    SnapshotKvDtype,
};

use super::{NvmePrefixCache, ScopedNvmePrefixCacheGuard};
use crate::scheduler::StartPrefillResult;
use crate::scheduler::lifecycle::finish_sequence;
use crate::scheduler::prefill_a_step::start_chunked_prefill;
use crate::scheduler::test_fixtures::blocking_request;

const BLOCK_SIZE: usize = 16;
const GRID_TOKENS: usize = 32;
const KV_BYTES_PER_BLOCK: usize = 128;
const GDN_H_BYTES: usize = 64;
const GDN_CONV_BYTES: usize = 32;
const PLE_CONV_BYTES: usize = 48;

#[derive(Clone, Debug, PartialEq, Eq)]
struct SlotSimState {
    kv_blocks: HashMap<u32, Vec<u8>>,
    gdn_h: Vec<u8>,
    gdn_conv: Vec<u8>,
    ple_conv: Vec<u8>,
}

/// Deterministic mock hybrid (`KV` + `GDN` + `PLE`) `Model` implementing exact
/// position-dependent state evolution across chunked prefill and decode so tests
/// can verify bit-exact boundary capture and cross-session restoration.
struct MockHybridNvmeModel {
    digest: String,
    next_slot: AtomicUsize,
    next_block: Mutex<u32>,
    slots: Mutex<HashMap<usize, SlotSimState>>,
    freed_blocks: Mutex<Vec<u32>>,
    prefill_calls: Mutex<Vec<(usize, usize, bool)>>,
    export_calls: AtomicUsize,
    import_calls: AtomicUsize,
    first_sampled_token: u32,
    fail_next_alloc: std::sync::atomic::AtomicBool,
    fail_next_free: std::sync::atomic::AtomicBool,
    synced_streams: Mutex<Vec<u64>>,
}

impl MockHybridNvmeModel {
    fn new(digest: &str, first_sampled_token: u32) -> Self {
        Self {
            digest: digest.to_string(),
            next_slot: AtomicUsize::new(0),
            next_block: Mutex::new(10),
            slots: Mutex::new(HashMap::new()),
            freed_blocks: Mutex::new(Vec::new()),
            prefill_calls: Mutex::new(Vec::new()),
            export_calls: AtomicUsize::new(0),
            import_calls: AtomicUsize::new(0),
            first_sampled_token,
            fail_next_alloc: std::sync::atomic::AtomicBool::new(false),
            fail_next_free: std::sync::atomic::AtomicBool::new(false),
            synced_streams: Mutex::new(Vec::new()),
        }
    }

    fn deterministic_kv_block(tokens_in_block: &[u32]) -> Vec<u8> {
        let mut out = vec![0u8; KV_BYTES_PER_BLOCK];
        for (i, byte) in out.iter_mut().enumerate() {
            let tok = tokens_in_block[i % tokens_in_block.len()];
            *byte = ((tok.wrapping_mul(37).wrapping_add(i as u32 * 13)) & 0xFF) as u8;
        }
        out
    }

    fn evolve_recurrent(
        gdn_h: &mut [u8],
        gdn_conv: &mut [u8],
        ple_conv: &mut [u8],
        pos: usize,
        token: u32,
    ) {
        for (i, b) in gdn_h.iter_mut().enumerate() {
            let mix = token
                .wrapping_mul(131)
                .wrapping_add((pos * 17 + i * 7) as u32);
            *b = b.wrapping_mul(33).wrapping_add((mix & 0xFF) as u8) ^ ((mix >> 8) as u8);
        }
        for (i, b) in gdn_conv.iter_mut().enumerate() {
            let mix = token
                .wrapping_mul(97)
                .wrapping_add((pos * 29 + i * 5) as u32);
            *b = b.rotate_left(1).wrapping_add((mix & 0xFF) as u8);
        }
        for (i, b) in ple_conv.iter_mut().enumerate() {
            let mix = token
                .wrapping_mul(53)
                .wrapping_add((pos * 41 + i * 11) as u32);
            *b = b.wrapping_add(((mix >> 3) & 0xFF) as u8) ^ 0x5A;
        }
    }

    fn snapshot_slot_state(
        &self,
        seq: &SequenceState,
    ) -> (Vec<Vec<u8>>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let slots = self.slots.lock();
        let st = slots.get(&seq.slot_idx).expect("slot state");
        let ordered_kv: Vec<Vec<u8>> = seq
            .block_table
            .iter()
            .map(|blk| st.kv_blocks.get(blk).expect("kv block").clone())
            .collect();
        (
            ordered_kv,
            st.gdn_h.clone(),
            st.gdn_conv.clone(),
            st.ple_conv.clone(),
        )
    }
}

impl Model for MockHybridNvmeModel {
    fn prefill(&self, tokens: &[u32], seq: &mut SequenceState, stream: u64) -> Result<DevicePtr> {
        self.prefill_chunk(tokens, seq, 0, tokens.len(), true, stream)
    }

    fn prefill_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        chunk_len: usize,
        is_last_chunk: bool,
        _stream: u64,
    ) -> Result<DevicePtr> {
        self.prefill_calls
            .lock()
            .push((chunk_start, chunk_len, is_last_chunk));
        ensure!(
            seq.seq_len == chunk_start,
            "MockHybridNvmeModel: seq_len ({}) != chunk_start ({chunk_start})",
            seq.seq_len
        );
        let end = chunk_start + chunk_len;
        let needed_blocks = end.div_ceil(BLOCK_SIZE);
        {
            let mut next_blk = self.next_block.lock();
            while seq.block_table.len() < needed_blocks {
                let id = *next_blk;
                *next_blk += 1;
                seq.block_table.push(id);
            }
        }
        {
            let mut slots = self.slots.lock();
            let st = slots.get_mut(&seq.slot_idx).expect("allocated slot");
            for pos in chunk_start..end {
                Self::evolve_recurrent(
                    &mut st.gdn_h,
                    &mut st.gdn_conv,
                    &mut st.ple_conv,
                    pos,
                    tokens[pos],
                );
            }
            let full_blocks = end / BLOCK_SIZE;
            let start_blk = chunk_start / BLOCK_SIZE;
            for blk_ord in start_blk..full_blocks {
                let phys = seq.block_table[blk_ord];
                let slice = &tokens[blk_ord * BLOCK_SIZE..(blk_ord + 1) * BLOCK_SIZE];
                st.kv_blocks
                    .insert(phys, Self::deterministic_kv_block(slice));
            }
            if !end.is_multiple_of(BLOCK_SIZE) {
                let tail_ord = full_blocks;
                let phys = seq.block_table[tail_ord];
                let mut padded = vec![0u32; BLOCK_SIZE];
                let rem = &tokens[tail_ord * BLOCK_SIZE..end];
                padded[..rem.len()].copy_from_slice(rem);
                st.kv_blocks
                    .insert(phys, Self::deterministic_kv_block(&padded));
            }
        }
        seq.tokens.extend_from_slice(&tokens[chunk_start..end]);
        seq.seq_len = end;
        seq.prompt_len = tokens.len();
        Ok(if is_last_chunk {
            DevicePtr(0xBEEF_0000)
        } else {
            DevicePtr::NULL
        })
    }

    fn decode(&self, token: u32, seq: &mut SequenceState, _stream: u64) -> Result<DevicePtr> {
        let pos = seq.seq_len;
        {
            let mut slots = self.slots.lock();
            let st = slots.get_mut(&seq.slot_idx).expect("allocated slot");
            Self::evolve_recurrent(
                &mut st.gdn_h,
                &mut st.gdn_conv,
                &mut st.ple_conv,
                pos,
                token,
            );
        }
        seq.tokens.push(token);
        seq.seq_len += 1;
        Ok(DevicePtr(0xBEEF_0000))
    }

    fn vocab_size(&self) -> usize {
        64
    }

    fn alloc_sequence(&self) -> Result<SequenceState> {
        if self.fail_next_alloc.swap(false, Ordering::SeqCst) {
            anyhow::bail!("injected alloc_sequence failure");
        }
        let slot = self.next_slot.fetch_add(1, Ordering::Relaxed);
        self.slots.lock().insert(
            slot,
            SlotSimState {
                kv_blocks: HashMap::new(),
                gdn_h: vec![0u8; GDN_H_BYTES],
                gdn_conv: vec![0u8; GDN_CONV_BYTES],
                ple_conv: vec![0u8; PLE_CONV_BYTES],
            },
        );
        Ok(SequenceState::for_model_owned_state(slot))
    }

    fn decode_batch(
        &self,
        tokens: &[u32],
        seqs: &mut [&mut SequenceState],
        stream: u64,
    ) -> Result<DevicePtr> {
        for (&tok, seq) in tokens.iter().zip(seqs.iter_mut()) {
            let _ = self.decode(tok, seq, stream)?;
        }
        Ok(DevicePtr(0xBEEF_0000))
    }

    fn bind_gpu_to_thread(&self) -> Result<()> {
        Ok(())
    }

    fn logits_buffer_ptr(&self) -> DevicePtr {
        DevicePtr(0xBEEF_0000)
    }

    fn argmax_batch(&self, _logits_ptr: DevicePtr, n: usize, _stream: u64) -> Result<Vec<u32>> {
        Ok(vec![self.first_sampled_token; n])
    }

    fn hidden_after_norm(&self) -> DevicePtr {
        DevicePtr::NULL
    }

    fn decode_verify(
        &self,
        _draft_tokens: &[u32],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Vec<u32>> {
        bail!("unexpected decode_verify in MockHybridNvmeModel")
    }

    fn checkpoint_ssm_states(&self, _seq: &mut SequenceState) -> Result<()> {
        Ok(())
    }

    fn rollback_ssm_states(&self, _seq: &mut SequenceState, _num_accepted: usize) -> Result<()> {
        Ok(())
    }

    fn generate_speculative(
        &self,
        _prompt: &[u32],
        _params: &SamplingParams,
        _num_drafts: usize,
    ) -> Result<GenerateResult> {
        bail!("unexpected generate_speculative in MockHybridNvmeModel")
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

    fn compact_sequence(&self, _seq: &mut SequenceState, _new_slot: usize) -> Result<bool> {
        Ok(false)
    }

    fn decode_verify_graphed(
        &self,
        _draft_tokens: &[u32; 2],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 2]> {
        bail!("unexpected decode_verify_graphed")
    }

    fn decode_verify_graphed_k3(
        &self,
        _draft_tokens: &[u32; 3],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 3]> {
        bail!("unexpected decode_verify_graphed_k3")
    }

    fn decode_verify_graphed_k4(
        &self,
        _draft_tokens: &[u32; 4],
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<[u32; 4]> {
        bail!("unexpected decode_verify_graphed_k4")
    }

    fn save_hidden_for_mtp(&self, _token_offset: usize, _stream: u64) -> Result<()> {
        Ok(())
    }

    fn run_mtp_propose(
        &self,
        _token: u32,
        _position: usize,
        _seq: &mut SequenceState,
        _stream: u64,
    ) -> Result<Option<u32>> {
        Ok(None)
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
        Ok(Vec::new())
    }

    fn trim_proposer_state(
        &self,
        _seq: &mut SequenceState,
        _accepted: usize,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    fn free_sequence(&self, seq: &mut SequenceState) -> Result<()> {
        if self.fail_next_free.swap(false, Ordering::SeqCst) {
            anyhow::bail!("injected free_sequence failure");
        }
        self.freed_blocks.lock().extend_from_slice(&seq.block_table);
        self.slots.lock().remove(&seq.slot_idx);
        seq.block_table.clear();
        seq.tokens.clear();
        seq.seq_len = 0;
        seq.cached_prefix_tokens = 0;
        seq.marconi_skip_to = 0;
        Ok(())
    }

    fn copy_logits_to_host(&self, _logits_ptr: DevicePtr, dst: &mut [u8]) -> Result<()> {
        dst.fill(0);
        let idx = self.first_sampled_token as usize;
        if (idx + 1) * 2 <= dst.len() {
            // BF16 encoding of `8.0f32` (`0x4100`) at `first_sampled_token`.
            dst[idx * 2..idx * 2 + 2].copy_from_slice(&0x4100u16.to_le_bytes());
        }
        Ok(())
    }

    fn argmax_on_device(&self, _logits_ptr: DevicePtr, _stream: u64) -> Result<u32> {
        Ok(self.first_sampled_token)
    }

    fn synchronize_stream(&self, stream: u64) -> Result<()> {
        self.synced_streams.lock().push(stream);
        Ok(())
    }

    fn prefix_snapshot_key_meta(&self) -> Option<(String, SnapshotKvDtype, u32)> {
        Some((
            self.digest.clone(),
            SnapshotKvDtype::Nvfp4,
            BLOCK_SIZE as u32,
        ))
    }

    fn can_use_nvme_prefix_snapshot(&self, _seq: &SequenceState, _tokens: &[u32]) -> bool {
        true
    }

    fn export_prefix_snapshot(
        &self,
        seq: &SequenceState,
        prefix_tokens: usize,
    ) -> Result<Option<PrefixSnapshotPayload>> {
        self.export_calls.fetch_add(1, Ordering::Relaxed);
        if prefix_tokens == 0
            || !prefix_tokens.is_multiple_of(BLOCK_SIZE)
            || seq.seq_len != prefix_tokens
        {
            return Ok(None);
        }
        let num_blocks = prefix_tokens / BLOCK_SIZE;
        if seq.block_table.len() < num_blocks {
            return Ok(None);
        }
        let slots = self.slots.lock();
        let Some(st) = slots.get(&seq.slot_idx) else {
            return Ok(None);
        };
        let mut kv_pages = Vec::with_capacity(num_blocks * KV_BYTES_PER_BLOCK);
        for &phys in &seq.block_table[..num_blocks] {
            let block_bytes = st
                .kv_blocks
                .get(&phys)
                .ok_or_else(|| anyhow::anyhow!("missing KV block {phys}"))?;
            kv_pages.extend_from_slice(block_bytes);
        }
        Ok(Some(PrefixSnapshotPayload {
            kv_pages,
            qsa_selectors: Vec::new(),
            gdn_h_state: st.gdn_h.clone(),
            gdn_conv_state: st.gdn_conv.clone(),
            ple_conv_state: st.ple_conv.clone(),
            num_kv_layers: 1,
            num_ssm_layers: 1,
            num_ple_layers: 1,
        }))
    }

    fn import_prefix_snapshot(
        &self,
        seq: &mut SequenceState,
        payload: &PrefixSnapshotPayload,
    ) -> Result<usize> {
        self.import_calls.fetch_add(1, Ordering::Relaxed);
        if !seq.block_table.is_empty() || seq.seq_len != 0 {
            bail!("expected empty SequenceState");
        }
        ensure!(
            payload.kv_pages.len().is_multiple_of(KV_BYTES_PER_BLOCK)
                && !payload.kv_pages.is_empty(),
            "bad kv_pages length"
        );
        ensure!(
            payload.gdn_h_state.len() == GDN_H_BYTES
                && payload.gdn_conv_state.len() == GDN_CONV_BYTES
                && payload.ple_conv_state.len() == PLE_CONV_BYTES,
            "bad recurrent section sizes"
        );
        let num_blocks = payload.kv_pages.len() / KV_BYTES_PER_BLOCK;
        let mut blocks = Vec::with_capacity(num_blocks);
        {
            let mut next_blk = self.next_block.lock();
            for _ in 0..num_blocks {
                blocks.push(*next_blk);
                *next_blk += 1;
            }
        }
        {
            let mut slots = self.slots.lock();
            let st = slots.get_mut(&seq.slot_idx).expect("allocated slot");
            for (ord, &phys) in blocks.iter().enumerate() {
                let slice =
                    &payload.kv_pages[ord * KV_BYTES_PER_BLOCK..(ord + 1) * KV_BYTES_PER_BLOCK];
                st.kv_blocks.insert(phys, slice.to_vec());
            }
            st.gdn_h.copy_from_slice(&payload.gdn_h_state);
            st.gdn_conv.copy_from_slice(&payload.gdn_conv_state);
            st.ple_conv.copy_from_slice(&payload.ple_conv_state);
        }
        let restored = num_blocks * BLOCK_SIZE;
        seq.block_table = blocks;
        seq.seq_len = restored;
        seq.cached_prefix_tokens = restored;
        seq.marconi_skip_to = restored;
        Ok(restored)
    }
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "flux-sched-nvme-pfx-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn manifest_miss_costs_zero_disk_reads_and_falls_through_cleanly() {
    let dir = temp_test_dir("manifest-miss");
    let cfg = PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(GRID_TOKENS);
    let mut store = PrefixSnapshotStore::open(cfg).unwrap();

    // Seed one unrelated `.snap` file and then delete its underlying `.snap` file
    // on disk WITHOUT updating the in-memory manifest for *other* keys: if a
    // manifest miss on `prompt_tokens` ever touched disk or scanned `.snap` files,
    // it would error; a pure RAM `BTreeMap` miss must touch zero files!
    let unrelated_tokens: Vec<u32> = (9_000..9_032).collect();
    let unrelated_key = PrefixSnapshotKey::from_tokens(
        "sched-miss-model",
        SnapshotKvDtype::Nvfp4,
        BLOCK_SIZE as u32,
        &unrelated_tokens,
    )
    .unwrap();
    let dummy_payload = PrefixSnapshotPayload {
        kv_pages: vec![0x11; KV_BYTES_PER_BLOCK * 2],
        qsa_selectors: Vec::new(),
        gdn_h_state: vec![0x22; GDN_H_BYTES],
        gdn_conv_state: vec![0x33; GDN_CONV_BYTES],
        ple_conv_state: vec![0x44; PLE_CONV_BYTES],
        num_kv_layers: 1,
        num_ssm_layers: 1,
        num_ple_layers: 1,
    };
    store.put(unrelated_key.clone(), &dummy_payload).unwrap();
    let unrelated_snap_path = dir.join(format!("{}.snap", unrelated_key.content_id()));
    std::fs::remove_file(&unrelated_snap_path).expect("remove unrelated snap");

    let nvme = Arc::new(NvmePrefixCache::new(Arc::new(Mutex::new(store)), None));
    let _guard = ScopedNvmePrefixCacheGuard::install(Some(Arc::clone(&nvme)));

    let model = MockHybridNvmeModel::new("sched-miss-model", 7);
    let prompt: Vec<u32> = (100..148).collect(); // 48 tokens (> grid 32)
    let (req, mut rx) = blocking_request(prompt.clone());
    let mut grammar = None;

    let res = start_chunked_prefill(
        None,
        None,
        None,
        None,
        None,
        &model,
        req,
        &[17],
        4096,
        0,
        0,
        &mut grammar,
        512,
    )
    .expect("cold prefill succeeds");

    assert_eq!(model.import_calls.load(Ordering::Relaxed), 0);
    let st = nvme.stats();
    assert_eq!(st.hits, 0);
    assert_eq!(st.misses, 1, "manifest miss counter must increment");
    assert_eq!(st.errors, 0, "manifest miss must trigger zero disk errors");
    assert_eq!(
        st.saves, 1,
        "grid boundary write-behind must persist the new 32-token prefix"
    );

    let mut active = match res {
        StartPrefillResult::Active(a) => a,
        _ => panic!("expected Active sequence"),
    };
    assert_eq!(active.cached_prompt_tokens, 0);
    finish_sequence(&model, &mut active);
    assert!(rx.try_recv().is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cross_session_scheduler_prefill_persists_exact_grid_and_restores_in_session_2() {
    let dir = temp_test_dir("cross-session-sched");
    let shared_prefix: Vec<u32> = (1_000..1_032).collect(); // 32 tokens = exact grid
    let mut prompt_session1 = shared_prefix.clone();
    prompt_session1.extend(2_000..2_016); // total 48 tokens

    let mut prompt_session2 = shared_prefix.clone();
    prompt_session2.extend(3_000..3_024); // total 56 tokens (different suffix!)

    // Compute ground-truth 32-token state by running a standalone reference model to 32 tokens.
    let expected_boundary_state = {
        let ref_model = MockHybridNvmeModel::new("sched-hybrid-v1", 5);
        let mut ref_seq = ref_model.alloc_sequence().unwrap();
        ref_model
            .prefill_chunk(&shared_prefix, &mut ref_seq, 0, GRID_TOKENS, true, 0)
            .unwrap();
        let state = ref_model.snapshot_slot_state(&ref_seq);
        ref_model.free_sequence(&mut ref_seq).unwrap();
        state
    };

    // ── Server Session 1: Cold prefill auto-steps onto grid=32, writes `.snap`, finishes ──
    {
        let store1 = PrefixSnapshotStore::open(
            PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(GRID_TOKENS),
        )
        .unwrap();
        let nvme1 = Arc::new(NvmePrefixCache::new(Arc::new(Mutex::new(store1)), None));
        let _guard = ScopedNvmePrefixCacheGuard::install(Some(nvme1));

        let model1 = MockHybridNvmeModel::new("sched-hybrid-v1", 5);
        let (req1, mut rx1) = blocking_request(prompt_session1);
        let mut grammar = None;
        let res1 = start_chunked_prefill(
            None,
            None,
            None,
            None,
            None,
            &model1,
            req1,
            &[17],
            4096,
            0,
            0,
            &mut grammar,
            512,
        )
        .expect("session 1 prefill");

        // Verify chunk 0 stepped cleanly to `[0..32]` (`is_last = false`) so GDN/PLE were
        // captured at EXACT position 32 before `[32..48]` advanced recurrent state!
        assert_eq!(
            *model1.prefill_calls.lock(),
            vec![(0, 32, false), (32, 16, true)]
        );
        assert_eq!(model1.export_calls.load(Ordering::Relaxed), 1);

        let mut active1 = match res1 {
            StartPrefillResult::Active(a) => a,
            _ => panic!("expected Active sequence in session 1"),
        };
        // Simulate decode mutating GDN/PLE past position 48 before finish_sequence!
        model1.decode(5, &mut active1.seq, 0).unwrap();
        finish_sequence(&model1, &mut active1);
        assert!(rx1.try_recv().is_ok());
        // Session 1 store + model drop here!
    }

    // ── Server Session 2: Reopen store from disk, restore 32-token prefix, prefill only `[32..56]` ──
    {
        let store2 = PrefixSnapshotStore::open(
            PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(GRID_TOKENS),
        )
        .unwrap();
        assert_eq!(
            store2.len(),
            1,
            "reopened manifest must contain saved entry"
        );
        let nvme2 = Arc::new(NvmePrefixCache::new(Arc::new(Mutex::new(store2)), None));
        let _guard = ScopedNvmePrefixCacheGuard::install(Some(Arc::clone(&nvme2)));

        let nvme_hits_before = crate::metrics::NVME_PREFIX_CACHE_HITS_TOTAL.get();
        let nvme_tok_before = crate::metrics::NVME_PREFIX_CACHE_HIT_TOKENS_TOTAL.get();
        let compat_hits_before = spark_runtime::prefix_cache::cache_hit_count();

        // Also Compute ground-truth full 56-token state for `prompt_session2` from scratch!
        let expected_full_56_state = {
            let ref_model = MockHybridNvmeModel::new("sched-hybrid-v1", 5);
            let mut ref_seq = ref_model.alloc_sequence().unwrap();
            ref_model
                .prefill_chunk(&prompt_session2, &mut ref_seq, 0, 56, true, 0)
                .unwrap();
            let state = ref_model.snapshot_slot_state(&ref_seq);
            ref_model.free_sequence(&mut ref_seq).unwrap();
            state
        };

        let model2 = MockHybridNvmeModel::new("sched-hybrid-v1", 5);
        // Verify direct `try_restore_before_prefill` reproduces exact 32-token boundary bytes:
        {
            let mut probe_seq = model2.alloc_sequence().unwrap();
            let restored =
                super::try_restore_before_prefill(&model2, &mut probe_seq, &prompt_session2, 0)
                    .expect("NVMe hit must succeed");
            assert_eq!(restored, super::NvmeRestoreOutcome::Unchanged(32));
            assert_eq!(probe_seq.cached_prefix_tokens, 32);
            assert_eq!(
                model2.snapshot_slot_state(&probe_seq),
                expected_boundary_state,
                "restored 32-token KV + GDN + PLE state must match Session 1 bit-identically"
            );
            model2.free_sequence(&mut probe_seq).unwrap();
        }

        // Now run full `start_chunked_prefill` in Session 2 and verify suffix `[32..56]`
        // produces the exact same 56-token state as cold prefill from token 0!
        let (req2, mut rx2) = blocking_request(prompt_session2.clone());
        let mut grammar = None;
        let res2 = start_chunked_prefill(
            None,
            None,
            None,
            None,
            None,
            &model2,
            req2,
            &[17],
            4096,
            0,
            0,
            &mut grammar,
            512,
        )
        .expect("session 2 prefill");

        // Only the 24-token suffix `[32..56]` was prefilled!
        assert_eq!(*model2.prefill_calls.lock(), vec![(32, 24, true)]);

        let mut active2 = match res2 {
            StartPrefillResult::Active(a) => a,
            _ => panic!("expected Active sequence in session 2"),
        };
        assert_eq!(active2.cached_prompt_tokens, 32);
        assert_eq!(active2.seq.cached_prefix_tokens, 32);
        assert_eq!(active2.seq.tokens, prompt_session2);
        assert_eq!(
            model2.snapshot_slot_state(&active2.seq),
            expected_full_56_state,
            "32-token NVMe restore + 24-token suffix prefill must match 56-token cold prefill bit-for-bit!"
        );

        let st2 = nvme2.stats();
        assert_eq!(st2.hits, 2);
        assert_eq!(st2.hit_tokens, 64);
        assert_eq!(st2.errors, 0);
        assert!(crate::metrics::NVME_PREFIX_CACHE_HITS_TOTAL.get() >= nvme_hits_before + 2);
        assert!(crate::metrics::NVME_PREFIX_CACHE_HIT_TOKENS_TOTAL.get() >= nvme_tok_before + 64);
        assert!(spark_runtime::prefix_cache::cache_hit_count() >= compat_hits_before + 2);

        finish_sequence(&model2, &mut active2);
        let resp = rx2.try_recv().expect("response delivered").expect("ok");
        assert_eq!(resp.cached_prompt_tokens, 32);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corrupted_snap_payload_fails_crc_check_prunes_entry_and_falls_back_to_cold_prefill() {
    let dir = temp_test_dir("corrupt-fallback");
    let prompt: Vec<u32> = (4_000..4_048).collect(); // 48 tokens

    let model = MockHybridNvmeModel::new("sched-corrupt-v1", 9);
    let (digest, kv_dtype, bs_u32) = model.prefix_snapshot_key_meta().unwrap();
    let key =
        PrefixSnapshotKey::from_tokens(digest, kv_dtype, bs_u32, &prompt[..GRID_TOKENS]).unwrap();

    // Write a valid snapshot first, then flip a byte inside the `.snap` payload section!
    let mut store = PrefixSnapshotStore::open(
        PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(GRID_TOKENS),
    )
    .unwrap();
    {
        let mut seed_seq = model.alloc_sequence().unwrap();
        model
            .prefill_chunk(
                &prompt[..GRID_TOKENS],
                &mut seed_seq,
                0,
                GRID_TOKENS,
                true,
                0,
            )
            .unwrap();
        let payload = model
            .export_prefix_snapshot(&seed_seq, GRID_TOKENS)
            .unwrap()
            .unwrap();
        store.put(key.clone(), &payload).unwrap();
        model.free_sequence(&mut seed_seq).unwrap();
        model.prefill_calls.lock().clear();
    }

    let snap_path = dir.join(format!("{}.snap", key.content_id()));
    let mut raw_file = std::fs::read(&snap_path).expect("read .snap");
    assert!(raw_file.len() > 4096 + 16);
    // Corrupt payload byte after the 4096-byte aligned header so CRC32 + SHA-256 fail!
    raw_file[4100] ^= 0xFF;
    std::fs::write(&snap_path, &raw_file).expect("overwrite corrupted .snap");

    let errors_before = crate::metrics::NVME_PREFIX_CACHE_ERRORS_TOTAL.get();
    let nvme = Arc::new(NvmePrefixCache::new(Arc::new(Mutex::new(store)), None));
    let _guard = ScopedNvmePrefixCacheGuard::install(Some(Arc::clone(&nvme)));

    let (req, mut rx) = blocking_request(prompt.clone());
    let mut grammar = None;
    let res = start_chunked_prefill(
        None,
        None,
        None,
        None,
        None,
        &model,
        req,
        &[17],
        4096,
        0,
        0,
        &mut grammar,
        512,
    )
    .expect("corrupt .snap must fall back to cold prefill without failing user request!");

    assert_eq!(
        nvme.stats().errors,
        1,
        "corrupt .snap load must increment per-instance and global error counters"
    );
    assert!(
        crate::metrics::NVME_PREFIX_CACHE_ERRORS_TOTAL.get() > errors_before,
        "corrupt .snap load must increment atlas_nvme_prefix_cache_errors_total"
    );
    assert_eq!(
        model.import_calls.load(Ordering::Relaxed),
        0,
        "corrupt payload must NEVER reach model.import_prefix_snapshot"
    );
    // Cold fallback ran from token 0 (`(0, 32, false)` -> healed `.snap` -> `(32, 16, true)`).
    assert_eq!(
        *model.prefill_calls.lock(),
        vec![(0, 32, false), (32, 16, true)]
    );

    let mut active = match res {
        StartPrefillResult::Active(a) => a,
        _ => panic!("expected Active sequence after cold fallback"),
    };
    assert_eq!(active.cached_prompt_tokens, 0);
    finish_sequence(&model, &mut active);
    assert!(rx.try_recv().is_ok());

    // Moreover, because the corrupt entry was pruned before cold prefill ran,
    // write-behind automatically healed the `.snap` entry with valid CRC/SHA-256!
    assert!(
        nvme.store().lock().get(&key).unwrap().is_some(),
        "self-healed .snap entry must pass full CRC32 + SHA-256 verification"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unexpected_import_token_count_frees_blocks_rezeros_slot_and_falls_back_cleanly() {
    let dir = temp_test_dir("unexpected-import-rollback");
    let prompt: Vec<u32> = (5_000..5_048).collect(); // 48 tokens (> grid 32)

    // Compute ground-truth cold 48-token state on a fresh reference model.
    let expected_cold_state = {
        let ref_model = MockHybridNvmeModel::new("sched-unexpected-v1", 11);
        let mut ref_seq = ref_model.alloc_sequence().unwrap();
        ref_model
            .prefill_chunk(&prompt, &mut ref_seq, 0, prompt.len(), true, 0)
            .unwrap();
        let st = ref_model.snapshot_slot_state(&ref_seq);
        ref_model.free_sequence(&mut ref_seq).unwrap();
        st
    };

    let model = MockHybridNvmeModel::new("sched-unexpected-v1", 11);
    let (digest, kv_dtype, bs_u32) = model.prefix_snapshot_key_meta().unwrap();
    let key_32 =
        PrefixSnapshotKey::from_tokens(digest, kv_dtype, bs_u32, &prompt[..GRID_TOKENS]).unwrap();

    // Store a valid 1-block (16-token) payload under the 32-token key so
    // `import_prefix_snapshot` legitimately allocates 1 KV block, writes dirty
    // non-zero GDN/PLE state, sets `seq_len = cached_prefix_tokens = marconi_skip_to = 16`,
    // and returns `Ok(16)` != `candidate (32)`.
    let mismatched_payload = PrefixSnapshotPayload {
        kv_pages: vec![0xA5; KV_BYTES_PER_BLOCK],
        qsa_selectors: Vec::new(),
        gdn_h_state: vec![0x5A; GDN_H_BYTES],
        gdn_conv_state: vec![0x3C; GDN_CONV_BYTES],
        ple_conv_state: vec![0xC3; PLE_CONV_BYTES],
        num_kv_layers: 1,
        num_ssm_layers: 1,
        num_ple_layers: 1,
    };
    let mut store = PrefixSnapshotStore::open(
        PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(GRID_TOKENS),
    )
    .unwrap();
    store.put(key_32.clone(), &mismatched_payload).unwrap();

    let nvme = Arc::new(NvmePrefixCache::new(Arc::new(Mutex::new(store)), None));
    let _guard = ScopedNvmePrefixCacheGuard::install(Some(Arc::clone(&nvme)));

    // First verify direct `try_restore_before_prefill` cleans up the dirty sequence state.
    {
        let mut probe_seq = model.alloc_sequence().unwrap();
        probe_seq.session_hash = 0x1234;
        probe_seq.qwen4_qsa_required = true;
        let restored = super::try_restore_before_prefill(&model, &mut probe_seq, &prompt, 0)
            .expect("aborted import reset must succeed when free+alloc succeed");
        assert_eq!(restored, super::NvmeRestoreOutcome::ResetAfterAbort);
        assert_eq!(
            model.import_calls.load(Ordering::Relaxed),
            1,
            "mismatched snapshot must reach import_prefix_snapshot and be rolled back"
        );
        assert!(
            probe_seq.block_table.is_empty(),
            "aborted import must release allocated KV blocks"
        );
        assert_eq!(probe_seq.seq_len, 0);
        assert_eq!(probe_seq.cached_prefix_tokens, 0);
        assert_eq!(probe_seq.marconi_skip_to, 0);
        assert_eq!(probe_seq.session_hash, 0x1234);
        assert!(probe_seq.qwen4_qsa_required);
        assert_eq!(
            model.freed_blocks.lock().len(),
            1,
            "allocated KV block from unexpected import must be freed via free_sequence"
        );
        let (kv, gdn_h, gdn_conv, ple_conv) = model.snapshot_slot_state(&probe_seq);
        assert!(kv.is_empty());
        assert!(
            gdn_h.iter().all(|&b| b == 0),
            "GDN h state must be re-zeroed"
        );
        assert!(
            gdn_conv.iter().all(|&b| b == 0),
            "GDN conv state must be re-zeroed"
        );
        assert!(
            ple_conv.iter().all(|&b| b == 0),
            "PLE conv state must be re-zeroed"
        );
        assert!(
            nvme.store().lock().get(&key_32).unwrap().is_none(),
            "mismatched snapshot key must be pruned"
        );
        model.free_sequence(&mut probe_seq).unwrap();
    }

    // Re-seed the mismatched payload and verify full `start_chunked_prefill` falls
    // back to a clean cold prefill matching the reference model bit-for-bit.
    nvme.store()
        .lock()
        .put(key_32.clone(), &mismatched_payload)
        .unwrap();
    let (req, mut rx) = blocking_request(prompt.clone());
    let mut grammar = None;
    let res = start_chunked_prefill(
        None,
        None,
        None,
        None,
        None,
        &model,
        req,
        &[17],
        4096,
        0,
        0,
        &mut grammar,
        512,
    )
    .expect("cold fallback after unexpected NVMe import must succeed");

    let mut active = match res {
        StartPrefillResult::Active(a) => a,
        _ => panic!("expected Active sequence"),
    };
    assert_eq!(active.cached_prompt_tokens, 0);
    assert_eq!(
        *model.prefill_calls.lock(),
        vec![(0, 32, false), (32, 16, true)]
    );
    assert_eq!(
        model.snapshot_slot_state(&active.seq),
        expected_cold_state,
        "cold fallback after aborted NVMe import must match clean cold prefill bit-for-bit"
    );
    finish_sequence(&model, &mut active);
    assert!(rx.try_recv().is_ok());

    // Verify fail-closed rollback on `alloc_sequence` failure (no UAF/cold reuse)
    // and `free_sequence` failure (block_table preserved, stream drained first).
    {
        let mut store = nvme.store().lock();
        store.remove(&key_32);
        store.put(key_32.clone(), &mismatched_payload).unwrap();
        drop(store);
        let mut seq_alloc_err = model.alloc_sequence().unwrap();
        model.synced_streams.lock().clear();
        model.fail_next_alloc.store(true, Ordering::SeqCst);
        let err = super::try_restore_before_prefill(&model, &mut seq_alloc_err, &prompt, 7)
            .expect_err("alloc_sequence failure must fail closed");
        assert!(
            matches!(err, super::NvmeRestoreError::AllocFailedAfterFree(_)),
            "expected AllocFailedAfterFree, got {err:?}"
        );
        assert!(
            model.synced_streams.lock().contains(&7),
            "prefill_stream must be drained before freeing dirty sequence"
        );
    }
    {
        let mut store = nvme.store().lock();
        store.remove(&key_32);
        store.put(key_32.clone(), &mismatched_payload).unwrap();
        drop(store);
        let mut seq_free_err = model.alloc_sequence().unwrap();
        model.synced_streams.lock().clear();
        model.fail_next_free.store(true, Ordering::SeqCst);
        let err = super::try_restore_before_prefill(&model, &mut seq_free_err, &prompt, 9)
            .expect_err("free_sequence failure must fail closed");
        assert!(
            matches!(err, super::NvmeRestoreError::FreeFailed(_)),
            "expected FreeFailed, got {err:?}"
        );
        assert!(
            !seq_free_err.block_table.is_empty(),
            "block_table must NOT be cleared when free_sequence fails"
        );
        assert!(
            model.synced_streams.lock().contains(&9),
            "prefill_stream must be drained before rollback"
        );
        // Clean up mock slot now that `fail_next_free` has been consumed.
        model.free_sequence(&mut seq_free_err).unwrap();
    }

    let _ = std::fs::remove_dir_all(&dir);
}
