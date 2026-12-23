// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use crate::cli::{Cli, Command};
use clap::Parser;
use spark_model::model::ssm_pool_geometry::{
    SsmPoolGeometryInput, checked_ssm_pool_geometry, checked_ssm_speculative_geometry,
};

const EXPECTED_SNAPSHOT_BYTES: usize = 696;

fn serve_args() -> cli::ServeArgs {
    let cli = Cli::try_parse_from(["spark", "serve", "nvidia/model"]).unwrap();
    match cli.command {
        Command::Serve(args) => args,
    }
}

fn qwen4_qsa_config() -> ModelConfig {
    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    config.model_type = "qwen4_exp".to_string();
    config.qwen4_qsa = true;
    assert_eq!(config.num_attention_layers(), 12);
    config
}

fn expect_capacity_error(shape: (usize, usize, usize, usize, usize, usize), expected: &str) {
    let (max_batch, layers, h_bytes, conv_bytes, cache_slots, ring_slots) = shape;
    let error = checked_ssm_preflight_capacity(
        0,
        max_batch,
        layers,
        h_bytes,
        conv_bytes,
        cache_slots,
        ring_slots,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains(expected),
        "wrong error for {shape:?}: {error:#}"
    );
}

#[test]
fn representative_preflight_geometry_matches_the_pool_fixture() {
    let pool = checked_ssm_pool_geometry(SsmPoolGeometryInput {
        max_slots: 8,
        num_ssm_layers: 2,
        h_bytes: 8,
        conv_bytes: 4,
        has_mtp: false,
        compact_lazy_h: false,
        num_intermediates: 0,
        lazy_commit: false,
        num_key_heads: 0,
        key_head_dim: 0,
        num_value_heads: 0,
        value_head_dim: 0,
    })
    .unwrap();
    let capacity = checked_ssm_preflight_capacity(pool.total_bytes, 8, 2, 8, 4, 5, 3).unwrap();
    assert_eq!(capacity.ssm_pool_bytes, 216);
    assert_eq!(capacity.ssm_snapshot_bytes, EXPECTED_SNAPSHOT_BYTES);

    let zero = checked_ssm_preflight_capacity(
        0,
        usize::MAX,
        0,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(zero.ssm_pool_bytes, 0);
    assert_eq!(zero.ssm_snapshot_bytes, 0);
}

#[test]
fn server_and_constructor_share_flat_tree_and_lazy_geometry() {
    let flat = checked_ssm_speculative_geometry(true, true, 15, None).unwrap();
    let wide = checked_ssm_speculative_geometry(true, true, 15, Some(31)).unwrap();
    assert_eq!(flat.num_intermediates, 17);
    // f19b3482b gated the tree term on ATLAS_DDTREE_UNCAP (the same flag the
    // draft budget reads): without it the tree can never grow past `flat`, so
    // the pool no longer buys the 32 rows nothing could write. The UNCAP=1
    // arm is pinned in spark-model's ssm_pool_capacity_tests.
    assert_eq!(wide.num_intermediates, 17);
}

#[test]
fn every_snapshot_checked_boundary_is_contextual() {
    expect_capacity_error((usize::MAX, 1, 1, 1, 0, 2), "decode region slots");
    expect_capacity_error((1, 1, 1, 1, usize::MAX, 1), "snapshot slots");
    expect_capacity_error((0, 2, usize::MAX / 2 + 1, 1, 1, 0), "snapshot layer bytes");
    expect_capacity_error((0, 1, usize::MAX / 2 + 1, 1, 2, 0), "snapshot total bytes");
    expect_capacity_error((1, 1, 0, 1, 1, 0), "snapshot h bytes must be positive");
    expect_capacity_error((1, 1, 1, 0, 1, 0), "snapshot conv bytes must be positive");
}

#[test]
fn final_reserve_additions_fail_closed() {
    assert_eq!(speculative_cuda_headroom(None, 4096), 512 << 20);
    assert_eq!(speculative_cuda_headroom(Some(15), 4096), 4 << 30);

    for (parts, expected) in [
        ((usize::MAX, 1, 0, 0, 0, 0), "SSM pool + snapshot"),
        ((usize::MAX - 1, 0, 2, 0, 0, 0), "+ GDN"),
        ((usize::MAX - 1, 0, 0, 2, 0, 0), "+ PLE"),
        ((usize::MAX - 1, 0, 0, 0, 2, 0), "+ CUDA headroom"),
        ((usize::MAX - 1, 0, 0, 0, 0, 2), "+ buffer arena"),
    ] {
        let error = checked_reserve_totals(parts.0, parts.1, parts.2, parts.3, parts.4, parts.5)
            .unwrap_err();
        assert!(
            error.to_string().contains(expected),
            "wrong error: {error:#}"
        );
    }
}

#[test]
fn qwen4_ple_preflight_matches_c1_c128_and_fails_closed() {
    let mut config = qwen4_qsa_config();
    config.hidden_size = 2_560;
    config.hc_count = 4;
    let mut args = serve_args();

    args.max_batch_size = 1;
    assert_eq!(
        qwen4_ple_allocation_reserve(&args, &config).unwrap(),
        6_266_880
    );

    args.max_batch_size = 128;
    assert_eq!(
        qwen4_ple_allocation_reserve(&args, &config).unwrap(),
        802_160_640
    );

    args.max_batch_size = usize::MAX;
    let error = qwen4_ple_allocation_reserve(&args, &config).unwrap_err();
    assert!(
        error.to_string().contains("live state allocation overflow"),
        "wrong error: {error:#}"
    );

    config.model_type = "qwen3_next".to_string();
    assert_eq!(qwen4_ple_allocation_reserve(&args, &config).unwrap(), 0);
}

#[test]
fn qsa_fp8_shadow_preflight_matches_32k_and_max_profile_geometry() {
    let config = qwen4_qsa_config();
    let mut args = serve_args();
    args.block_size = 16;
    args.max_batch_size = 1;

    args.max_seq_len = 32_768;
    assert_eq!(
        qwen4_qsa_fp8_shadow_reserve(&args, &config, true).unwrap(),
        403_046_400
    );

    args.max_seq_len = 135_168;
    assert_eq!(
        qwen4_qsa_fp8_shadow_reserve(&args, &config, true).unwrap(),
        1_661_337_600
    );
}

#[test]
fn qsa_fp8_shadow_preflight_is_selector_and_qsa_gated() {
    let mut args = serve_args();
    args.block_size = 16;
    args.max_seq_len = 32_768;
    args.max_batch_size = 1;

    let config = qwen4_qsa_config();
    assert_eq!(
        qwen4_qsa_fp8_shadow_reserve(&args, &config, false).unwrap(),
        0
    );

    let mut qsa_off = config.clone();
    qsa_off.qwen4_qsa = false;
    assert_eq!(
        qwen4_qsa_fp8_shadow_reserve(&args, &qsa_off, true).unwrap(),
        0
    );

    let mut other_model = config;
    other_model.model_type = "qwen3_next".to_string();
    assert_eq!(
        qwen4_qsa_fp8_shadow_reserve(&args, &other_model, true).unwrap(),
        0
    );
}

#[test]
fn qsa_fp8_shadow_preflight_fails_closed_on_geometry_overflow() {
    let config = qwen4_qsa_config();
    let mut args = serve_args();
    args.block_size = 16;
    args.max_seq_len = 32_768;
    args.max_batch_size = usize::MAX;
    let error = qwen4_qsa_fp8_shadow_reserve(&args, &config, true).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("physical block reserve overflow"),
        "wrong error: {error:#}"
    );

    args.max_batch_size = u32::MAX as usize;
    args.max_seq_len = 16;
    let error = qwen4_qsa_fp8_shadow_reserve(&args, &config, true).unwrap_err();
    assert!(
        error.to_string().contains("block-id ABI"),
        "wrong error: {error:#}"
    );
}

#[test]
fn public_preflight_rejects_overflow_before_the_memory_comparison() {
    let mut args = serve_args();
    args.max_batch_size = usize::MAX;
    let config = ModelConfig::qwen3_next_80b_nvfp4();

    let error = match preflight_reserve(&args, &config, usize::MAX) {
        Ok(_) => panic!("overflowing public preflight unexpectedly succeeded"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("dummy-inclusive slots"));
}

fn mamba_config() -> ModelConfig {
    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    config.layer_types = vec![atlas_core::config::LayerType::LinearAttention];
    config.mamba_num_heads = 1;
    config.mamba_head_dim = 1;
    config.ssm_state_size = 1;
    config.n_groups = 0;
    config.linear_conv_kernel_dim = 1;
    config
}

fn expect_public_projection_error(config: &ModelConfig, expected: &str) {
    let error = match preflight_reserve(&serve_args(), config, usize::MAX) {
        Ok(_) => panic!("overflowing SSM projection unexpectedly succeeded"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains(expected),
        "wrong error: {error:#}"
    );
}

#[test]
fn raw_mamba_product_add_and_fp32_boundaries_fail_closed() {
    macro_rules! reject {
        ($expected:literal, $($field:ident = $value:expr),+ $(,)?) => {{
            let mut config = mamba_config();
            $(config.$field = $value;)+
            expect_public_projection_error(&config, $expected);
        }};
    }
    reject!(
        "Mamba inner width",
        mamba_num_heads = usize::MAX,
        mamba_head_dim = 2
    );
    reject!(
        "Mamba h state elements",
        mamba_num_heads = usize::MAX / 2 + 1,
        ssm_state_size = 2
    );
    reject!("Mamba h FP32 bytes", mamba_num_heads = usize::MAX / 4 + 1);
    reject!(
        "Mamba grouped state width",
        n_groups = usize::MAX,
        ssm_state_size = 2
    );
    reject!(
        "Mamba doubled grouped state width",
        n_groups = usize::MAX / 2 + 1
    );
    reject!(
        "Mamba conv input width",
        mamba_num_heads = 2,
        n_groups = usize::MAX / 2
    );
    reject!(
        "Mamba conv kernel elements",
        mamba_num_heads = 2,
        linear_conv_kernel_dim = usize::MAX
    );
    reject!(
        "Mamba conv FP32 bytes",
        linear_conv_kernel_dim = usize::MAX / 4 + 1
    );
}

#[test]
fn qwen4_compact_ssm_warning_reports_missing_flags_and_exact_extra_mib() {
    use std::collections::HashMap;

    let mut config = qwen4_qsa_config();
    config.linear_num_key_heads = 16;
    config.linear_key_head_dim = 128;
    config.linear_num_value_heads = 48;
    config.linear_value_head_dim = 128;
    config.linear_conv_kernel_dim = 4;

    let lookup = |pairs: &[(&str, &str)]| {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    };

    // Flash-Next batch=8, num_drafts=4 -> num_intermediates=6: missing K5_BATCH_SSM & K5_BATCH_GDN
    // adds +6,819 MiB (8,181 MiB vs 1,361 MiB compact).
    let input_b8 = SsmPoolGeometryInput::from_config(&config, 8, true, 6, false).unwrap();
    let full_b8 = checked_ssm_pool_geometry(input_b8).unwrap();
    let warn_b8 = qwen4_compact_ssm_warning_with(
        &config,
        input_b8,
        full_b8.total_bytes,
        false,
        true,
        lookup(&[
            ("ATLAS_QWEN4_K5_HYBRID", "1"),
            ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
        ]),
    )
    .expect("missing K5_BATCH_SSM/GDN must emit a warning");
    assert_eq!(
        warn_b8.missing_flags,
        vec!["ATLAS_QWEN4_K5_BATCH_SSM", "ATLAS_QWEN4_K5_BATCH_GDN"]
    );
    assert_eq!(warn_b8.ssm_pool_mib, 8181);
    assert_eq!(warn_b8.compact_ssm_pool_mib, 1361);
    assert_eq!(warn_b8.extra_mib, 6819);
    let msg = warn_b8.message();
    assert!(msg.contains("QWEN4_COMPACT_SSM_DISABLED"), "{msg}");
    assert!(
        msg.contains("ATLAS_QWEN4_K5_BATCH_SSM=1 ATLAS_QWEN4_K5_BATCH_GDN=1"),
        "{msg}"
    );
    assert!(msg.contains("+6819 MiB"), "{msg}");

    // Flash-Next batch=4, num_drafts=4 -> +3,807 MiB (4,545 MiB vs 737 MiB compact).
    let input_b4 = SsmPoolGeometryInput::from_config(&config, 4, true, 6, false).unwrap();
    let full_b4 = checked_ssm_pool_geometry(input_b4).unwrap();
    let warn_b4 = qwen4_compact_ssm_warning_with(
        &config,
        input_b4,
        full_b4.total_bytes,
        false,
        true,
        lookup(&[
            ("ATLAS_QWEN4_K5_HYBRID", "1"),
            ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
        ]),
    )
    .expect("batch=4 missing flags must emit a warning");
    assert_eq!(warn_b4.extra_mib, 3807);

    // No warning when compact_lazy_h is already active, explicitly opted out, or non-speculative.
    assert!(
        qwen4_compact_ssm_warning_with(
            &config,
            input_b8,
            full_b8.total_bytes,
            true,
            true,
            lookup(&[]),
        )
        .is_none()
    );
    assert!(
        qwen4_compact_ssm_warning_with(
            &config,
            input_b8,
            full_b8.total_bytes,
            false,
            true,
            lookup(&[("ATLAS_QWEN4_REPLAY_SSM", "0")]),
        )
        .is_none()
    );
    assert!(
        qwen4_compact_ssm_warning_with(
            &config,
            input_b8,
            full_b8.total_bytes,
            false,
            false,
            lookup(&[]),
        )
        .is_none()
    );
}

#[test]
fn ledger_model_state_pools_covers_both_measured_requested_receipts() {
    use spark_model::factory::step6_reserve::{
        Qwen4Step6ReserveInput, qwen4_step6_pools_breakdown_with,
    };
    use std::collections::HashMap;

    let mut config = qwen4_qsa_config();
    config.hidden_size = 2_560;
    config.vocab_size = 248_077;
    config.num_attention_heads = 24;
    config.num_key_value_heads = 2;
    config.head_dim = 256;
    config.hc_count = 4;
    config.ple_embed_dim = 2_560;
    config.linear_num_key_heads = 16;
    config.linear_key_head_dim = 128;
    config.linear_num_value_heads = 48;
    config.linear_value_head_dim = 128;
    config.linear_conv_kernel_dim = 4;

    let lookup = |pairs: &[(&str, &str)]| {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    };

    // Dec 10 compact batch=8 (requested_mib=2879.3): ledger model must be >= requested receipt.
    let dec10 = qwen4_step6_pools_breakdown_with(
        &config,
        Qwen4Step6ReserveInput {
            max_batch_size: 8,
            max_batch_tokens: 16_424,
            max_seq_len: 270_336,
            ssm_cache_slots: 8,
            mtp_active: spark_model::model::ssm_pool_geometry::SsmMtpActiveInput {
                has_qwen4_mtp_proposer: true,
                ..Default::default()
            },
            ngram_speculative: false,
            num_drafts: 4,
            wy17_lazy_commit: false,
        },
        lookup(&[
            ("ATLAS_QWEN4_K5_HYBRID", "1"),
            ("ATLAS_QWEN4_K5_BATCH_SSM", "1"),
            ("ATLAS_QWEN4_K5_BATCH_GDN", "1"),
            ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
            ("ATLAS_QWEN4_BATCHED_K5", "1"),
            ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
            ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
            ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
        ]),
    )
    .unwrap();
    let mut args = serve_args();
    args.max_batch_size = 8;
    let dec10_breakdown = ReserveBreakdown {
        ssm_pool_bytes: dec10.ssm_pool_bytes,
        ssm_snapshot_bytes: dec10.ssm_snapshot_bytes,
        ple_history_bytes: qwen4_ple_allocation_reserve(&args, &config).unwrap(),
        ple_prefill_scratch_bytes: dec10.ple_prefill_scratch_bytes,
        batched_k5_staging_bytes: dec10.batched_k5_staging_bytes,
        lm_head_1bit_bytes: dec10.lm_head_1bit_bytes,
        ..ReserveBreakdown::default()
    };
    assert!(
        dec10_breakdown.model_state_pools_bytes() >= 2_880 * MIB,
        "Dec 10 compact batch=8 ledger model {} MiB < requested receipt 2880 MiB",
        dec10_breakdown.model_state_pools_bytes() / MIB
    );

    // Dec 23 non-compact batch=4 b0/b2 (requested_mib=6165.6): ledger model >= requested receipt.
    let b2 = qwen4_step6_pools_breakdown_with(
        &config,
        Qwen4Step6ReserveInput {
            max_batch_size: 4,
            max_batch_tokens: 16_404,
            max_seq_len: 65_536,
            ssm_cache_slots: 8,
            mtp_active: spark_model::model::ssm_pool_geometry::SsmMtpActiveInput {
                has_qwen4_mtp_proposer: true,
                ..Default::default()
            },
            ngram_speculative: false,
            num_drafts: 4,
            wy17_lazy_commit: false,
        },
        lookup(&[
            ("ATLAS_QWEN4_K5_HYBRID", "1"),
            ("ATLAS_QWEN4_HYBRID_ALL_K", "1"),
            ("ATLAS_QWEN4_BATCHED_K5", "1"),
            ("ATLAS_QWEN4_PLE_PREFILL_BATCH", "1"),
            ("ATLAS_QWEN4_PLE_PREFILL_FUSED", "1"),
            ("ATLAS_QWEN4_LMHEAD_1BIT_REFINE", "1"),
            ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
        ]),
    )
    .unwrap();
    args.max_batch_size = 4;
    let b2_breakdown = ReserveBreakdown {
        ssm_pool_bytes: b2.ssm_pool_bytes,
        ssm_snapshot_bytes: b2.ssm_snapshot_bytes,
        ple_history_bytes: qwen4_ple_allocation_reserve(&args, &config).unwrap(),
        ple_prefill_scratch_bytes: b2.ple_prefill_scratch_bytes,
        batched_k5_staging_bytes: b2.batched_k5_staging_bytes,
        lm_head_1bit_bytes: b2.lm_head_1bit_bytes,
        ..ReserveBreakdown::default()
    };
    assert!(
        b2_breakdown.model_state_pools_bytes() >= 6_166 * MIB,
        "Dec 23 non-compact batch=4 ledger model {} MiB < requested receipt 6166 MiB",
        b2_breakdown.model_state_pools_bytes() / MIB
    );
}
