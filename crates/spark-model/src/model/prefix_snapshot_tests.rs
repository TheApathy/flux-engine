// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::Arc;

use anyhow::Result;
use atlas_core::config::{LayerType, ModelConfig};
use spark_runtime::buffers::BufferArena;
use spark_runtime::gpu::mock::MockGpuBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
use spark_runtime::prefix_cache::{NoPrefixCaching, PrefixCache};
use spark_runtime::radix_tree::RadixTree;
use spark_storage::{
    PrefixSnapshotKey, PrefixSnapshotStore, PrefixSnapshotStoreConfig, StorePutOutcome,
};

use super::super::ssm_snapshot::PleConvLayerBinding;
use super::super::types::TransformerModel;
use crate::layer::{EmptyLayerState, ForwardContext, LayerState, SsmLayerState, TransformerLayer};
use crate::layers::{MtpQuantization, Qwen4QsaIndexer};
use crate::traits::Model;
use crate::weight_map::DenseWeight;

struct MockQsaAttnLayer {
    raw_pool: DevicePtr,
    comp_pool: DevicePtr,
    raw_bytes: usize,
    comp_bytes: usize,
    num_blocks: usize,
}

impl MockQsaAttnLayer {
    fn new(block_size: usize, num_blocks: usize, gpu: &dyn GpuBackend) -> Self {
        let (raw_bytes, comp_bytes) =
            Qwen4QsaIndexer::swap_block_byte_sizes(block_size).expect("QSA block sizes");
        let raw_pool = gpu.alloc(raw_bytes * num_blocks).expect("alloc raw_pool");
        let comp_pool = gpu.alloc(comp_bytes * num_blocks).expect("alloc comp_pool");
        Self {
            raw_pool,
            comp_pool,
            raw_bytes,
            comp_bytes,
            num_blocks,
        }
    }
}

impl TransformerLayer for MockQsaAttnLayer {
    fn has_qsa_side_cache(&self) -> bool {
        true
    }

    fn read_qsa_swap_block(
        &self,
        block_idx: u32,
        _kv_cache: &PagedKvCache,
        gpu: &dyn GpuBackend,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let idx = block_idx as usize;
        anyhow::ensure!(idx < self.num_blocks, "QSA block {idx} out of range");
        let mut raw = vec![0u8; self.raw_bytes];
        let mut comp = vec![0u8; self.comp_bytes];
        gpu.copy_d2h(self.raw_pool.offset(idx * self.raw_bytes), &mut raw)?;
        gpu.copy_d2h(self.comp_pool.offset(idx * self.comp_bytes), &mut comp)?;
        Ok((raw, comp))
    }

    fn write_qsa_swap_block(
        &self,
        block_idx: u32,
        raw_data: &[u8],
        comp_data: &[u8],
        _kv_cache: &PagedKvCache,
        gpu: &dyn GpuBackend,
    ) -> Result<()> {
        let idx = block_idx as usize;
        anyhow::ensure!(idx < self.num_blocks, "QSA block {idx} out of range");
        anyhow::ensure!(raw_data.len() == self.raw_bytes && comp_data.len() == self.comp_bytes);
        gpu.copy_h2d(raw_data, self.raw_pool.offset(idx * self.raw_bytes))?;
        gpu.copy_h2d(comp_data, self.comp_pool.offset(idx * self.comp_bytes))
    }

    fn decode(
        &self,
        _hidden: DevicePtr,
        _residual: DevicePtr,
        _state: &mut dyn LayerState,
        _kv_cache: &mut PagedKvCache,
        _seq_len: usize,
        _block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    fn alloc_state(&self, _gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        Ok(Box::new(EmptyLayerState))
    }
}

struct MockPlainLayer;

impl TransformerLayer for MockPlainLayer {
    fn decode(
        &self,
        _hidden: DevicePtr,
        _residual: DevicePtr,
        _state: &mut dyn LayerState,
        _kv_cache: &mut PagedKvCache,
        _seq_len: usize,
        _block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>,
        _ctx: &ForwardContext,
        _stream: u64,
    ) -> Result<()> {
        Ok(())
    }

    fn alloc_state(&self, _gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        Ok(Box::new(EmptyLayerState))
    }
}

struct SyntheticHybridFixture {
    model: TransformerModel,
    gpu: Arc<MockGpuBackend>,
    ple_live: DevicePtr,
    ple_checkpoint: DevicePtr,
    ple_stride: usize,
}

fn build_hybrid_fixture(qwen4_qsa_mode: bool, enable_l1_cache: bool) -> SyntheticHybridFixture {
    let gpu = Arc::new(MockGpuBackend::new());
    let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
    cfg.model_type = if qwen4_qsa_mode {
        "qwen4_moe".to_string()
    } else {
        "qwen3_next".to_string()
    };
    cfg.qwen4_qsa = qwen4_qsa_mode;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.vocab_size = 128;
    cfg.num_hidden_layers = 4;
    cfg.layer_types = vec![
        LayerType::LinearAttention,
        LayerType::FullAttention,
        LayerType::LinearAttention,
        LayerType::FullAttention,
    ];
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.linear_num_value_heads = 2;
    cfg.linear_num_key_heads = 2;
    cfg.linear_key_head_dim = 16;
    cfg.linear_value_head_dim = 16;
    cfg.linear_conv_kernel_dim = 4;
    cfg.hc_count = 0;
    cfg.hc_mult = 0;

    let max_seq_len = 256;
    let max_batch_size = 4;
    let num_kv_blocks = 32;
    let block_size = 16;

    let embed = DenseWeight {
        weight: gpu.alloc(cfg.vocab_size * cfg.hidden_size * 2).unwrap(),
    };
    let final_norm = DenseWeight {
        weight: gpu.alloc(cfg.hidden_size * 2).unwrap(),
    };
    let lm_head = DenseWeight {
        weight: gpu.alloc(cfg.vocab_size * cfg.hidden_size * 2).unwrap(),
    };
    let buffers = BufferArena::new(
        &cfg,
        128,
        max_seq_len,
        block_size,
        max_batch_size,
        gpu.as_ref(),
    )
    .unwrap();
    let kv_cfg = KvCacheConfig {
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 16,
        block_size,
        dtype: KvCacheDtype::Nvfp4,
        layer_dtypes: vec![KvCacheDtype::Nvfp4, KvCacheDtype::Bf16],
        layer_dims: Vec::new(),
        cache_blocks_per_seq: None,
        subspace_rank: 0,
    };
    let kv_cache = PagedKvCache::new(kv_cfg, num_kv_blocks, gpu.as_ref()).unwrap();

    let layers: Vec<Box<dyn TransformerLayer>> = vec![
        Box::new(MockPlainLayer),
        Box::new(MockQsaAttnLayer::new(
            block_size,
            num_kv_blocks,
            gpu.as_ref(),
        )),
        Box::new(MockPlainLayer),
        Box::new(MockPlainLayer),
    ];

    let prefix_cache: Box<dyn PrefixCache> = if enable_l1_cache {
        Box::new(RadixTree::new())
    } else {
        Box::new(NoPrefixCaching)
    };
    let ssm_cache_slots = if enable_l1_cache { 8 } else { 0 };

    let mut model = TransformerModel::new(
        cfg,
        embed,
        final_norm,
        None,
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        None,
        lm_head,
        None,
        layers,
        buffers,
        kv_cache,
        vec![],
        None,
        None,
        Arc::clone(&gpu) as Arc<dyn GpuBackend>,
        max_seq_len,
        max_batch_size,
        MtpQuantization::Bf16,
        false,
        prefix_cache,
        0,
        None,
        false,
        0,
        None,
        ssm_cache_slots,
        0,
    )
    .unwrap();

    let ple_stride = 256usize;
    let ple_live = gpu.alloc(ple_stride * max_batch_size).unwrap();
    let ple_checkpoint = gpu.alloc(ple_stride * max_batch_size).unwrap();
    let decode_ring_slots = model.ssm_snapshots.decode_ring_slots;
    model
        .ssm_snapshots
        .attach_ple_conv_layers(
            vec![PleConvLayerBinding {
                conv_state: ple_live,
                conv_checkpoint: ple_checkpoint,
                max_slots: max_batch_size,
            }],
            ple_stride,
            decode_ring_slots,
            max_batch_size,
            ssm_cache_slots,
            gpu.as_ref(),
        )
        .unwrap();

    SyntheticHybridFixture {
        model,
        gpu,
        ple_live,
        ple_checkpoint,
        ple_stride,
    }
}

fn pattern_bytes(len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let mix = (i as u32).wrapping_mul(131).wrapping_add(u32::from(salt));
            (mix ^ (mix >> 8)) as u8
        })
        .collect()
}

fn temp_store_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "flux-model-pfx-snap-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cross_session_hybrid_kv_qsa_gdn_ple_roundtrip_reproduces_every_byte_and_promotes_l1() {
    let dir = temp_store_dir("hybrid-roundtrip");
    let tokens: Vec<u32> = (500..548).collect(); // 48 tokens = 3 blocks of 16
    let (raw_qsa_bytes, comp_qsa_bytes) = Qwen4QsaIndexer::swap_block_byte_sizes(16).unwrap();

    // ── Session 1: Populate non-trivial KV + QSA + GDN + PLE bytes, export, and persist to disk ──
    let (persisted_key, expected_kv, expected_qsa, expected_gdn_h, expected_gdn_conv, expected_ple) = {
        let fx1 = build_hybrid_fixture(false, true);
        let mut seq1 = fx1.model.alloc_sequence().unwrap();

        // Scramble physical block allocation order (`[4, 2, 6]` after dummy blocks)
        // to prove export/import translates logical -> physical block tables cleanly.
        let (dummy_a, dummy_b, b0, b1, b2);
        let mut expected_kv = Vec::new();
        let mut expected_qsa = Vec::new();
        {
            let mut kv = fx1.model.kv_cache.lock();
            dummy_a = kv.alloc_block().unwrap();
            b0 = kv.alloc_block().unwrap();
            dummy_b = kv.alloc_block().unwrap();
            b1 = kv.alloc_block().unwrap();
            b2 = kv.alloc_block().unwrap();
            seq1.block_table = vec![b0, b1, b2];

            for (ord, &phys_blk) in seq1.block_table.iter().enumerate() {
                for layer_idx in 0..kv.num_layers() {
                    let k_len = kv.k_block_stride_bytes_for_layer(layer_idx);
                    let v_len = kv.v_block_stride_bytes_for_layer(layer_idx);
                    let k_bytes = pattern_bytes(k_len, (0x10 + ord * 7 + layer_idx) as u8);
                    let v_bytes = pattern_bytes(v_len, (0x50 + ord * 11 + layer_idx) as u8);
                    kv.write_block(layer_idx, phys_blk, &k_bytes, &v_bytes, fx1.gpu.as_ref())
                        .unwrap();
                    expected_kv.push((ord, layer_idx, k_bytes, v_bytes));
                }
                let raw = pattern_bytes(raw_qsa_bytes, (0x80 + ord) as u8);
                let comp = pattern_bytes(comp_qsa_bytes, (0x90 + ord) as u8);
                fx1.model.layers[1]
                    .write_qsa_swap_block(phys_blk, &raw, &comp, &kv, fx1.gpu.as_ref())
                    .unwrap();
                expected_qsa.push((raw, comp));
            }
            kv.free_block(dummy_a);
            kv.free_block(dummy_b);
        }

        let h_bytes = fx1.model.ssm_pool.h_bytes;
        let conv_bytes = fx1.model.ssm_pool.conv_bytes;
        let mut expected_gdn_h = Vec::new();
        let mut expected_gdn_conv = Vec::new();
        for (layer_idx, ls) in seq1.layer_states.iter().enumerate() {
            if fx1.model.config.layer_type(layer_idx) != LayerType::LinearAttention {
                continue;
            }
            let ssm = ls.as_any().downcast_ref::<SsmLayerState>().unwrap();
            let h_pat = pattern_bytes(h_bytes, (0xA1 + layer_idx) as u8);
            let c_pat = pattern_bytes(conv_bytes, (0xB1 + layer_idx) as u8);
            fx1.gpu.copy_h2d(&h_pat, ssm.h_state).unwrap();
            fx1.gpu.copy_h2d(&c_pat, ssm.conv_state).unwrap();
            expected_gdn_h.push(h_pat);
            expected_gdn_conv.push(c_pat);
        }

        let expected_ple = pattern_bytes(fx1.ple_stride, 0xCC);
        fx1.gpu
            .copy_h2d(
                &expected_ple,
                fx1.ple_live.offset(seq1.slot_idx * fx1.ple_stride),
            )
            .unwrap();

        seq1.tokens = tokens.clone();
        seq1.prompt_len = tokens.len();
        seq1.seq_len = tokens.len();

        let (digest, kv_dtype, bs_u32) = fx1.model.prefix_snapshot_key_meta().expect("key meta");
        let key = PrefixSnapshotKey::from_tokens(digest, kv_dtype, bs_u32, &tokens).unwrap();
        let payload = fx1
            .model
            .export_prefix_snapshot(&seq1, 48)
            .unwrap()
            .expect("hybrid snapshot exported");

        let mut store1 =
            PrefixSnapshotStore::open(PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(48))
                .unwrap();
        assert!(matches!(
            store1.put(key.clone(), &payload).unwrap(),
            StorePutOutcome::Stored { .. }
        ));

        fx1.model.free_sequence(&mut seq1).unwrap();
        // Drop store1 and fx1 here to close Session 1 completely.
        (
            key,
            expected_kv,
            expected_qsa,
            expected_gdn_h,
            expected_gdn_conv,
            expected_ple,
        )
    };

    // ── Session 2: Reopen PrefixSnapshotStore from disk and restore into a fresh model/slot ──
    {
        let mut store2 =
            PrefixSnapshotStore::open(PrefixSnapshotStoreConfig::new(&dir).with_grid_tokens(48))
                .unwrap();
        assert_eq!(store2.len(), 1);
        let reloaded = store2
            .get(&persisted_key)
            .unwrap()
            .expect("persisted snapshot reloaded in session 2");

        let fx2 = build_hybrid_fixture(false, true);
        let initial_free_blocks = fx2.model.num_free_blocks();

        // Claim slot 0 with a dummy sequence so `seq2` lands on slot 1 (proving slot relocation!).
        let mut slot0_holder = fx2.model.alloc_sequence().unwrap();
        assert_eq!(slot0_holder.slot_idx, 0);

        let mut seq2 = fx2.model.alloc_sequence().unwrap();
        assert_eq!(seq2.slot_idx, 1);

        let restored_tokens = fx2
            .model
            .import_prefix_snapshot(&mut seq2, &reloaded)
            .unwrap();
        assert_eq!(restored_tokens, 48);
        assert_eq!(seq2.seq_len, 48);
        assert_eq!(seq2.cached_prefix_tokens, 48);
        assert_eq!(seq2.block_table.len(), 3);

        // Verify every KV block (Nvfp4 + Bf16) and QSA selector page matches Session 1 bit-for-bit.
        {
            let kv = fx2.model.kv_cache.lock();
            for (ord, layer_idx, exp_k, exp_v) in &expected_kv {
                let phys = seq2.block_table[*ord];
                let (got_k, got_v) = kv.read_block(*layer_idx, phys, fx2.gpu.as_ref()).unwrap();
                assert_eq!(
                    &got_k, exp_k,
                    "KV K mismatch at block {ord} layer {layer_idx}"
                );
                assert_eq!(
                    &got_v, exp_v,
                    "KV V mismatch at block {ord} layer {layer_idx}"
                );
            }
            for (ord, (exp_raw, exp_comp)) in expected_qsa.iter().enumerate() {
                let phys = seq2.block_table[ord];
                let (got_raw, got_comp) = fx2.model.layers[1]
                    .read_qsa_swap_block(phys, &kv, fx2.gpu.as_ref())
                    .unwrap();
                assert_eq!(&got_raw, exp_raw, "QSA raw_ring mismatch at block {ord}");
                assert_eq!(
                    &got_comp, exp_comp,
                    "QSA compressed_keys mismatch at block {ord}"
                );
            }
        }

        // Verify GDN h_state + conv_state across all SSM layers on relocated slot 1.
        let mut ssm_ord = 0usize;
        for (layer_idx, ls) in seq2.layer_states.iter().enumerate() {
            if fx2.model.config.layer_type(layer_idx) != LayerType::LinearAttention {
                continue;
            }
            let ssm = ls.as_any().downcast_ref::<SsmLayerState>().unwrap();
            assert!(!ssm.h_is_f16, "restored GDN h_state must be canonical FP32");
            let mut got_h = vec![0u8; fx2.model.ssm_pool.h_bytes];
            let mut got_c = vec![0u8; fx2.model.ssm_pool.conv_bytes];
            fx2.gpu.copy_d2h(ssm.h_state, &mut got_h).unwrap();
            fx2.gpu.copy_d2h(ssm.conv_state, &mut got_c).unwrap();
            assert_eq!(
                got_h, expected_gdn_h[ssm_ord],
                "GDN h_state mismatch at {ssm_ord}"
            );
            assert_eq!(
                got_c, expected_gdn_conv[ssm_ord],
                "GDN conv_state mismatch at {ssm_ord}"
            );
            ssm_ord += 1;
        }
        assert_eq!(ssm_ord, 2);

        // Verify PLE conv_state AND mirrored conv_checkpoint on relocated slot 1.
        let mut got_ple_live = vec![0u8; fx2.ple_stride];
        let mut got_ple_ckpt = vec![0u8; fx2.ple_stride];
        fx2.gpu
            .copy_d2h(
                fx2.ple_live.offset(seq2.slot_idx * fx2.ple_stride),
                &mut got_ple_live,
            )
            .unwrap();
        fx2.gpu
            .copy_d2h(
                fx2.ple_checkpoint.offset(seq2.slot_idx * fx2.ple_stride),
                &mut got_ple_ckpt,
            )
            .unwrap();
        assert_eq!(got_ple_live, expected_ple, "PLE live conv_state mismatch");
        assert_eq!(
            got_ple_ckpt, expected_ple,
            "PLE conv_checkpoint must mirror restored live conv_state"
        );

        // Promote to L1 RadixTree + Marconi pool, finish sequence, and verify zero KV leaks!
        seq2.tokens = tokens.clone();
        seq2.prompt_len = tokens.len();
        fx2.model
            .promote_imported_prefix_to_l1(&mut seq2, &tokens, &reloaded)
            .unwrap();
        fx2.model.cache_sequence(&seq2);
        fx2.model.free_sequence(&mut seq2).unwrap();
        fx2.model.free_sequence(&mut slot0_holder).unwrap();

        let probe_seq = fx2.model.alloc_sequence().unwrap();
        assert_eq!(
            fx2.model.probe_l1_prefix_tokens(&probe_seq, &tokens),
            48,
            "promoted NVMe prefix must be immediately discoverable in L1 RadixTree + Marconi"
        );
        let mut probe_seq = probe_seq;
        fx2.model.free_sequence(&mut probe_seq).unwrap();

        // Evict all L1 cached blocks and verify 100% of KV blocks return to the free pool.
        let evicted = fx2.model.prefix_cache.evict(64);
        assert_eq!(evicted.len(), 3);
        super::apply_evicted_blocks(evicted, &mut fx2.model.kv_cache.lock());
        assert_eq!(fx2.model.num_free_blocks(), initial_free_blocks);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qsa_required_import_fails_closed_without_mutating_sequence_or_leaking_blocks() {
    let fx = build_hybrid_fixture(true, false);
    let mut short_seq = fx.model.alloc_sequence().unwrap();
    short_seq.qwen4_qsa_required = false; // Short turn (< 2048) skips QSA population
    let b0 = fx.model.kv_cache.lock().alloc_block().unwrap();
    short_seq.block_table = vec![b0];
    short_seq.tokens = (0..16).collect();
    short_seq.prompt_len = 16;
    short_seq.seq_len = 16;

    let payload = fx
        .model
        .export_prefix_snapshot(&short_seq, 16)
        .unwrap()
        .expect("short-turn snapshot exported");
    assert!(
        payload.qsa_selectors.is_empty(),
        "short non-QSA turn must not claim populated QSA side-cache pages"
    );

    let free_before = fx.model.num_free_blocks();
    let mut long_seq = fx.model.alloc_sequence().unwrap();
    long_seq.qwen4_qsa_required = true; // Long turn (>= 2048) requires QSA pages!

    let err = fx
        .model
        .import_prefix_snapshot(&mut long_seq, &payload)
        .expect_err("QSA-required sequence must refuse non-QSA snapshot");
    assert!(
        format!("{err:#}").contains("QSA"),
        "unexpected error message: {err:#}"
    );
    assert!(long_seq.block_table.is_empty());
    assert_eq!(long_seq.seq_len, 0);
    assert_eq!(long_seq.cached_prefix_tokens, 0);
    assert_eq!(fx.model.num_free_blocks(), free_before);

    fx.model.free_sequence(&mut long_seq).unwrap();
    fx.model.free_sequence(&mut short_seq).unwrap();
}
