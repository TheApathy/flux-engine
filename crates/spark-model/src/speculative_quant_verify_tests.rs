// SPDX-License-Identifier: AGPL-3.0-only

use spark_runtime::gpu::GpuBackend;
use spark_runtime::gpu::mock::MockGpuBackend;
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};

use super::*;

#[test]
fn config_and_uma_preflight_fail_closed() {
    assert!(!QuantSelfVerifyConfig::parse_enablement_str(None).unwrap());
    assert!(QuantSelfVerifyConfig::parse_enablement_str(Some("1")).unwrap());
    assert!(QuantSelfVerifyConfig::parse_enablement_str(Some("bogus")).is_err());
    assert!(QuantSelfVerifyConfig::try_new(true, 0, 1024).is_err());
    assert!(QuantSelfVerifyConfig::try_new(true, 16, 1024).is_err());

    // Standalone prefill QTIP must fail closed.
    let bad_qtip = DualViewResidency::QtipWithResidentVerify {
        qtip_draft_bytes: 13_000_000_000,
        verify_resident_bytes: 72_000_000_000,
        standalone_prefill: true,
    };
    let cfg = QuantSelfVerifyConfig::try_new(true, 12, 16_000_000_000).unwrap();
    assert_eq!(
        QuantSelfVerifyProposer::try_new(cfg, bad_qtip, 128_000_000_000).unwrap_err(),
        QuantVerifyError::StandalonePrefillDisallowed
    );

    // Insufficient UMA headroom must fail closed.
    let ok_qtip = DualViewResidency::QtipWithResidentVerify {
        qtip_draft_bytes: 13_000_000_000,
        verify_resident_bytes: 72_000_000_000,
        standalone_prefill: false,
    };
    assert!(matches!(
        QuantSelfVerifyProposer::try_new(cfg, ok_qtip, 95_000_000_000),
        Err(QuantVerifyError::InsufficientUmaHeadroom { .. })
    ));

    let mut proposer = QuantSelfVerifyProposer::try_new(cfg, ok_qtip, 128_000_000_000).unwrap();
    assert_eq!(proposer.view_mode(), QuantViewMode::DraftFastQuant);
    proposer.switch_to_verify();
    assert_eq!(proposer.view_mode(), QuantViewMode::VerifyExactDense);
    assert_eq!(proposer.verify_block_rows(12).unwrap(), 13);
    assert!(proposer.verify_block_rows(13).is_err());
    let cfg15 = QuantSelfVerifyConfig::try_new(true, 15, 16_000_000_000).unwrap();
    let proposer15 = QuantSelfVerifyProposer::try_new(cfg15, ok_qtip, 128_000_000_000).unwrap();
    assert_eq!(proposer15.verify_block_rows(15).unwrap(), 16);
    assert!(validate_verify_qrow_bounds(0, 16).is_ok());
    assert!(validate_verify_qrow_bounds(0, 17).is_err());
}

#[test]
fn leviathan_coupling_preserves_exact_target_marginal_distribution() {
    let p = [0.50_f32, 0.25, 0.15, 0.10];
    let q = [0.20_f32, 0.40, 0.30, 0.10];
    let p_next = [0.25_f32, 0.25, 0.25, 0.25];
    let mut counts = [0u64; 4];
    let trials = 40_000u64;
    for t in 0..trials {
        let u_q = splitmix64_u01(0x1234_5678, t * 4);
        let d = sample_categorical(&q, u_q).unwrap();
        let (acc, bonus) =
            leviathan_maximal_coupling_verify(&[d], &[&p, &p_next], &[&q], 0xCAFE_BABE, t * 4 + 1)
                .unwrap();
        let first_emitted = if acc == 1 { d } else { bonus };
        counts[first_emitted as usize] += 1;
    }
    for (i, &want) in p.iter().enumerate() {
        let emp = counts[i] as f32 / trials as f32;
        assert!(
            (emp - want).abs() < 0.015,
            "token {i}: empirical={emp:.4} vs target={want:.4}"
        );
    }
}

#[test]
fn mock_gpu_kv_and_ssm_rollback_on_partial_reject() {
    let gpu = MockGpuBackend::new();
    let cfg = KvCacheConfig {
        block_size: 16,
        num_kv_heads: 2,
        head_dim: 128,
        num_layers: 2,
        dtype: KvCacheDtype::Bf16,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
        subspace_rank: 0,
    };
    let mut kv = PagedKvCache::new(cfg, 8, &gpu).unwrap();
    let pre_blocks = [kv.alloc_block().unwrap()];
    let pre_free = kv.num_free_blocks();
    let ssm_checkpoint = gpu.alloc(256).unwrap();
    let ssm_live = gpu.alloc(256).unwrap();
    gpu.copy_h2d(&[0x5Au8; 256], ssm_checkpoint).unwrap();
    gpu.copy_h2d(&[0xA5u8; 256], ssm_live).unwrap();

    // Simulate verify allocating 1 speculative block for gamma=12, accepting 3 tokens,
    // rolling back extra block & restoring SSM checkpoint.
    let spec_blk = kv.alloc_block().unwrap();
    assert_eq!(kv.num_free_blocks(), pre_free - 1);
    kv.free_block(spec_blk);
    assert_eq!(kv.num_free_blocks(), pre_free);
    assert_eq!(pre_blocks.len(), 1);

    gpu.copy_d2d_async(ssm_checkpoint, ssm_live, 256, 0)
        .unwrap();
    let mut restored = [0u8; 256];
    gpu.copy_d2h(ssm_live, &mut restored).unwrap();
    assert!(restored.iter().all(|&b| b == 0x5A));
    gpu.free(ssm_checkpoint).unwrap();
    gpu.free(ssm_live).unwrap();
    kv.release(&gpu).unwrap();
}

#[test]
fn quant_view_scope_toggles_and_ssm_intermediates_provisioned() {
    assert_eq!(current_quant_view_mode(), None);
    {
        let _g1 = enter_quant_view_scope(Some(QuantViewMode::DraftFastQuant));
        assert_eq!(
            current_quant_view_mode(),
            Some(QuantViewMode::DraftFastQuant)
        );
        {
            let _g2 = enter_quant_view_scope(Some(QuantViewMode::VerifyExactDense));
            assert_eq!(
                current_quant_view_mode(),
                Some(QuantViewMode::VerifyExactDense)
            );
        }
        assert_eq!(
            current_quant_view_mode(),
            Some(QuantViewMode::DraftFastQuant)
        );
    }
    assert_eq!(current_quant_view_mode(), None);

    // Theorem #25 provisions `num_drafts + 2` SSM intermediates without compact_lazy_h.
    let spec =
        crate::model::ssm_pool_geometry::checked_ssm_speculative_geometry(true, false, 15, None)
            .unwrap();
    assert_eq!(spec.num_intermediates, 17);
}
