// SPDX-License-Identifier: AGPL-3.0-only

use clap::Parser;

use crate::cli::{Cli, Command};
use crate::main_modules::{
    build_layer_kv_dtypes, build_layer_kv_dtypes_from_set, is_full_boundary_override,
    parse_kv_high_precision_dtype,
};

#[test]
fn test_cli_parse_positional_model() {
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4",
        "--port",
        "9999",
        "--max-seq-len",
        "8192",
    ]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert_eq!(
                args.model.as_deref(),
                Some("nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4"),
            );
            assert!(args.model_from_path.is_none());
            assert_eq!(args.port, 9999);
            assert_eq!(args.max_seq_len, 8192);
            assert_eq!(args.gpu_memory_utilization, 0.90);
            assert_eq!(args.scheduling_policy, "fifo");
            assert_eq!(args.tbt_deadline_ms, 100);
        }
    }
}

#[test]
fn test_cli_parse_model_from_path() {
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "--model-from-path",
        "/tmp/model",
        "--port",
        "8888",
    ]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert!(args.model.is_none());
            assert_eq!(
                args.model_from_path,
                Some(std::path::PathBuf::from("/tmp/model")),
            );
        }
    }
}

#[test]
fn test_cli_parse_disable_loop_watchdog() {
    let cli =
        Cli::try_parse_from(["spark", "serve", "nvidia/model", "--disable-loop-watchdog"]).unwrap();
    match cli.command {
        Command::Serve(args) => assert!(args.disable_loop_watchdog),
    }
}

#[test]
fn test_cli_parse_disable_thinking_loop_watchdog() {
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "nvidia/model",
        "--disable-thinking-loop-watchdog",
    ])
    .unwrap();
    match cli.command {
        Command::Serve(args) => assert!(args.disable_thinking_loop_watchdog),
    }
}

#[test]
fn test_cli_parse_disable_confidence_early_stop() {
    let cli = Cli::parse_from([
        "spark",
        "serve",
        "test/model",
        "--disable-confidence-early-stop",
    ]);
    match cli.command {
        Command::Serve(args) => assert!(args.disable_confidence_early_stop),
    }
}

#[test]
fn test_cli_parse_allow_special_tokens_in_content() {
    let cli = Cli::parse_from(["spark", "serve", "test/model"]);
    match cli.command {
        Command::Serve(args) => assert!(!args.allow_special_tokens_in_content),
    }
    let cli = Cli::parse_from([
        "spark",
        "serve",
        "test/model",
        "--allow-special-tokens-in-content",
    ]);
    match cli.command {
        Command::Serve(args) => assert!(args.allow_special_tokens_in_content),
    }
}

#[test]
fn test_cli_parse_disable_simhash_watchdog() {
    let cli = Cli::parse_from(["spark", "serve", "test/model", "--disable-simhash-watchdog"]);
    match cli.command {
        Command::Serve(args) => assert!(args.disable_simhash_watchdog),
    }
}

#[test]
fn test_cli_parse_slai_policy() {
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "nvidia/model",
        "--scheduling-policy",
        "slai",
        "--tbt-deadline-ms",
        "50",
    ]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert_eq!(args.scheduling_policy, "slai");
            assert_eq!(args.tbt_deadline_ms, 50);
        }
    }
}

#[test]
fn test_build_layer_kv_dtypes_disabled() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // high_precision_layers=0 returns empty vec (backward compatible)
    let dtypes = build_layer_kv_dtypes(KvCacheDtype::Nvfp4, 12, 0, KvCacheDtype::Bf16);
    assert!(dtypes.is_empty());
}

#[test]
fn test_build_layer_kv_dtypes_bf16_all_layers() {
    // When `kv_dtype == boundary_dtype`, `build_layer_kv_dtypes` returns empty
    // because the uniform base dtype already matches every layer.
    use spark_runtime::kv_cache::KvCacheDtype;
    let dtypes = build_layer_kv_dtypes(KvCacheDtype::Bf16, 12, 2, KvCacheDtype::Bf16);
    assert!(dtypes.is_empty());
}

#[test]
fn test_build_layer_kv_dtypes_basic() {
    use spark_runtime::kv_cache::KvCacheDtype;
    let dtypes = build_layer_kv_dtypes(KvCacheDtype::Nvfp4, 12, 2, KvCacheDtype::Bf16);
    assert_eq!(dtypes.len(), 12);
    // First 2: BF16
    assert_eq!(dtypes[0], KvCacheDtype::Bf16);
    assert_eq!(dtypes[1], KvCacheDtype::Bf16);
    // Middle 8: NVFP4
    for i in 2..10 {
        assert_eq!(dtypes[i], KvCacheDtype::Nvfp4, "layer {i}");
    }
    // Last 2: BF16
    assert_eq!(dtypes[10], KvCacheDtype::Bf16);
    assert_eq!(dtypes[11], KvCacheDtype::Bf16);
}

#[test]
fn test_build_layer_kv_dtypes_overlap() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // 4 layers, hp=3 → all become BF16 (first 3 and last 3 overlap)
    let dtypes = build_layer_kv_dtypes(KvCacheDtype::Fp8, 4, 3, KvCacheDtype::Bf16);
    assert_eq!(dtypes.len(), 4);
    for d in &dtypes {
        assert_eq!(*d, KvCacheDtype::Bf16);
    }
}

#[test]
fn test_build_layer_kv_dtypes_single_layer() {
    use spark_runtime::kv_cache::KvCacheDtype;
    let dtypes = build_layer_kv_dtypes(KvCacheDtype::Nvfp4, 1, 1, KvCacheDtype::Bf16);
    assert_eq!(dtypes.len(), 1);
    assert_eq!(dtypes[0], KvCacheDtype::Bf16);
}

#[test]
fn test_build_layer_kv_dtypes_from_set_basic() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // Explicit measured set: layers 0, 5, 11 kept at BF16; the rest NVFP4.
    let dtypes =
        build_layer_kv_dtypes_from_set(KvCacheDtype::Nvfp4, 12, &[0, 5, 11], KvCacheDtype::Bf16);
    assert_eq!(dtypes.len(), 12);
    for i in 0..12 {
        let expected = if [0usize, 5, 11].contains(&i) {
            KvCacheDtype::Bf16
        } else {
            KvCacheDtype::Nvfp4
        };
        assert_eq!(dtypes[i], expected, "layer {i}");
    }
}

#[test]
fn test_build_layer_kv_dtypes_from_set_empty_is_uniform() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // Empty set → empty vec (uniform dtype), same no-benefit semantics as the positional builder.
    let dtypes = build_layer_kv_dtypes_from_set(KvCacheDtype::Fp8, 16, &[], KvCacheDtype::Bf16);
    assert!(dtypes.is_empty());
}

#[test]
fn test_build_layer_kv_dtypes_from_set_same_dtype_is_empty() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // boundary == base → no benefit → empty vec (matches build_layer_kv_dtypes).
    let dtypes =
        build_layer_kv_dtypes_from_set(KvCacheDtype::Bf16, 16, &[1, 2], KvCacheDtype::Bf16);
    assert!(dtypes.is_empty());
}

#[test]
fn test_build_layer_kv_dtypes_from_set_out_of_range_ignored() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // Index 99 is out of range for a 16-layer model — ignored, not a panic.
    // Valid index 3 still applies.
    let dtypes =
        build_layer_kv_dtypes_from_set(KvCacheDtype::Turbo4, 16, &[3, 99], KvCacheDtype::Bf16);
    assert_eq!(dtypes.len(), 16);
    assert_eq!(dtypes[3], KvCacheDtype::Bf16);
    let hp = dtypes.iter().filter(|d| **d == KvCacheDtype::Bf16).count();
    assert_eq!(hp, 1, "only the in-range index should apply");
}

#[test]
fn test_build_layer_kv_dtypes_from_set_duplicate_indices() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // Duplicates are idempotent — layer 2 set twice is still just layer 2.
    let dtypes =
        build_layer_kv_dtypes_from_set(KvCacheDtype::Nvfp4, 8, &[2, 2, 2], KvCacheDtype::Bf16);
    let hp = dtypes.iter().filter(|d| **d == KvCacheDtype::Bf16).count();
    assert_eq!(hp, 1);
    assert_eq!(dtypes[2], KvCacheDtype::Bf16);
}

#[test]
fn test_cli_parse_kv_high_precision_layer_set() {
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "nvidia/model",
        "--kv-high-precision-layer-set",
        "0,5,11",
    ]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert_eq!(args.kv_high_precision_layer_set, "0,5,11");
        }
    }
}

#[test]
fn test_cli_default_kv_high_precision_layer_set() {
    let cli = Cli::try_parse_from(["spark", "serve", "nvidia/model"]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert_eq!(args.kv_high_precision_layer_set, "");
        }
    }
}

#[test]
fn test_cli_parse_kv_high_precision_layers() {
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "nvidia/model",
        "--kv-high-precision-layers",
        "3",
    ]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert_eq!(args.kv_high_precision_layers, "3");
        }
    }
}

#[test]
fn test_cli_default_kv_high_precision_layers() {
    let cli = Cli::try_parse_from(["spark", "serve", "nvidia/model"]);
    assert!(cli.is_ok());
    match cli.unwrap().command {
        Command::Serve(args) => {
            assert_eq!(args.kv_high_precision_layers, "0");
        }
    }
}

#[test]
fn test_qwen38_27b_hp8_silent_100pct_bf16_override_detected() {
    use spark_runtime::kv_cache::KvCacheDtype;
    // Qwen3.8-27B has 16 full-attention layers; `--kv-high-precision-layers 8`
    // expands 0..8 AND 8..16 to BF16 -> 16/16 (100%) BF16, zero NVFP4 compression.
    assert!(is_full_boundary_override(
        KvCacheDtype::Nvfp4,
        16,
        8,
        KvCacheDtype::Bf16
    ));
    let dtypes = build_layer_kv_dtypes(KvCacheDtype::Nvfp4, 16, 8, KvCacheDtype::Bf16);
    assert_eq!(dtypes.len(), 16);
    assert!(
        dtypes.iter().all(|d| *d == KvCacheDtype::Bf16),
        "hp=8 on 16 attention layers promotes 16/16 layers to BF16"
    );

    // Partial boundary protection (e.g. hp=2 on 16 layers -> 4 BF16, 12 NVFP4)
    // is NOT a full override.
    assert!(!is_full_boundary_override(
        KvCacheDtype::Nvfp4,
        16,
        2,
        KvCacheDtype::Bf16
    ));
    let partial = build_layer_kv_dtypes(KvCacheDtype::Nvfp4, 16, 2, KvCacheDtype::Bf16);
    let nvfp4_count = partial
        .iter()
        .filter(|d| **d == KvCacheDtype::Nvfp4)
        .count();
    assert_eq!(nvfp4_count, 12);

    // Opt-in `--kv-high-precision-layers 0` (used with `ATLAS_BITFP4_KV=1`):
    // returns empty vec (uniform NVFP4 across all 16 layers) and is NOT an override.
    assert!(!is_full_boundary_override(
        KvCacheDtype::Nvfp4,
        16,
        0,
        KvCacheDtype::Bf16
    ));
    let uniform = build_layer_kv_dtypes(KvCacheDtype::Nvfp4, 16, 0, KvCacheDtype::Bf16);
    assert!(uniform.is_empty());

    // CLI parsing accepts explicit `--kv-high-precision-layers 0` alongside `--kv-cache-dtype nvfp4`.
    let cli = Cli::try_parse_from([
        "spark",
        "serve",
        "nvidia/qwen3.8-27b",
        "--kv-cache-dtype",
        "nvfp4",
        "--kv-high-precision-layers",
        "0",
    ])
    .unwrap();
    match cli.command {
        Command::Serve(args) => {
            assert_eq!(args.kv_cache_dtype.as_deref(), Some("nvfp4"));
            assert_eq!(args.kv_high_precision_layers, "0");
        }
    }
}

#[test]
fn test_parse_kv_high_precision_dtype_tiers_and_fail_closed() {
    use spark_runtime::kv_cache::KvCacheDtype;

    assert_eq!(
        parse_kv_high_precision_dtype(None).expect("unset defaults to bf16"),
        KvCacheDtype::Bf16
    );
    assert_eq!(
        parse_kv_high_precision_dtype(Some("bf16")).expect("bf16"),
        KvCacheDtype::Bf16
    );
    assert_eq!(
        parse_kv_high_precision_dtype(Some(" BF16 ")).expect("case-insensitive bf16"),
        KvCacheDtype::Bf16
    );
    assert_eq!(
        parse_kv_high_precision_dtype(Some("turbo8")).expect("turbo8"),
        KvCacheDtype::Turbo8
    );
    assert_eq!(
        parse_kv_high_precision_dtype(Some("Turbo8")).expect("case-insensitive turbo8"),
        KvCacheDtype::Turbo8
    );
    assert_eq!(
        parse_kv_high_precision_dtype(Some("fp8")).expect("fp8"),
        KvCacheDtype::Fp8
    );

    for bad in ["", "   ", "nvfp4", "turbo4", "turbo2", "int4", "auto", "1"] {
        let err = parse_kv_high_precision_dtype(Some(bad)).unwrap_err();
        assert!(
            err.to_string().contains("ATLAS_KV_HIGH_PRECISION_DTYPE"),
            "unexpected error message for {bad:?}: {err}"
        );
    }
}

#[test]
fn test_high_precision_tier_turbo8_routes_layers_and_reduces_pool_bytes() {
    use crate::main_modules::serve_phases::kv_block_bytes_all_layers_with_hp_dtype;
    use atlas_core::config::ModelConfig;
    use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype};

    let model_cfg = ModelConfig::qwen3_next_80b_nvfp4();
    let num_attn = model_cfg.num_attention_layers();
    assert!(num_attn >= 8);

    let layer_dtypes_bf16 =
        build_layer_kv_dtypes(KvCacheDtype::Nvfp4, num_attn, 2, KvCacheDtype::Bf16);
    let layer_dtypes_turbo8 =
        build_layer_kv_dtypes(KvCacheDtype::Nvfp4, num_attn, 2, KvCacheDtype::Turbo8);
    let layer_dtypes_fp8 =
        build_layer_kv_dtypes(KvCacheDtype::Nvfp4, num_attn, 2, KvCacheDtype::Fp8);

    let kv_cfg_bf16 = KvCacheConfig {
        block_size: 16,
        num_kv_heads: model_cfg.num_key_value_heads,
        head_dim: model_cfg.head_dim,
        num_layers: num_attn,
        dtype: KvCacheDtype::Nvfp4,
        layer_dtypes: layer_dtypes_bf16,
        layer_dims: vec![],
        cache_blocks_per_seq: None,
        subspace_rank: 0,
    };
    let kv_cfg_turbo8 = KvCacheConfig {
        layer_dtypes: layer_dtypes_turbo8,
        ..kv_cfg_bf16.clone()
    };
    let kv_cfg_fp8 = KvCacheConfig {
        layer_dtypes: layer_dtypes_fp8,
        ..kv_cfg_bf16.clone()
    };

    // Positional HP=2 routes first 2 and last 2 attention layers to Turbo8, middle to Nvfp4.
    assert_eq!(kv_cfg_turbo8.dtype_for_layer(0), KvCacheDtype::Turbo8);
    assert_eq!(kv_cfg_turbo8.dtype_for_layer(1), KvCacheDtype::Turbo8);
    assert_eq!(kv_cfg_turbo8.dtype_for_layer(2), KvCacheDtype::Nvfp4);
    assert_eq!(
        kv_cfg_turbo8.dtype_for_layer(num_attn - 3),
        KvCacheDtype::Nvfp4
    );
    assert_eq!(
        kv_cfg_turbo8.dtype_for_layer(num_attn - 2),
        KvCacheDtype::Turbo8
    );
    assert_eq!(
        kv_cfg_turbo8.dtype_for_layer(num_attn - 1),
        KvCacheDtype::Turbo8
    );

    // Per-HP-layer byte ratio: BF16 (16 bpw) vs Turbo8 (9 bpw) is exact 16/9 = 1.7778x (~1.78x).
    let hp_bf16_layer =
        kv_cfg_bf16.k_block_bytes_for_layer(0) + kv_cfg_bf16.v_block_bytes_for_layer(0);
    let hp_turbo8_layer =
        kv_cfg_turbo8.k_block_bytes_for_layer(0) + kv_cfg_turbo8.v_block_bytes_for_layer(0);
    assert_eq!(hp_bf16_layer * 9, hp_turbo8_layer * 16);

    // Pool bytes across all layers drop by 4 * (hp_bf16_layer - hp_turbo8_layer) per block,
    // and preflight's estimator matches KvCacheConfig::block_bytes_kv_all_layers byte-for-byte.
    let pool_bf16 = kv_cfg_bf16.block_bytes_kv_all_layers();
    let pool_turbo8 = kv_cfg_turbo8.block_bytes_kv_all_layers();
    let pool_fp8 = kv_cfg_fp8.block_bytes_kv_all_layers();
    assert!(pool_turbo8 < pool_bf16);
    assert!(pool_fp8 < pool_turbo8);
    assert_eq!(
        pool_bf16 - pool_turbo8,
        4 * (hp_bf16_layer - hp_turbo8_layer)
    );

    for (tier, expected) in [
        (KvCacheDtype::Bf16, pool_bf16),
        (KvCacheDtype::Turbo8, pool_turbo8),
        (KvCacheDtype::Fp8, pool_fp8),
    ] {
        let preflight_bytes =
            kv_block_bytes_all_layers_with_hp_dtype(&model_cfg, 16, "nvfp4", "2", "", tier)
                .expect("preflight hp_dtype sizing");
        assert_eq!(preflight_bytes, expected, "preflight mismatch for {tier:?}");
    }

    // Measured set routing (`--kv-high-precision-layer-set`) also honors `Turbo8`.
    let set_dtypes = build_layer_kv_dtypes_from_set(
        KvCacheDtype::Turbo4,
        num_attn,
        &[1, 5, 9],
        KvCacheDtype::Turbo8,
    );
    let kv_cfg_set = KvCacheConfig {
        dtype: KvCacheDtype::Turbo4,
        layer_dtypes: set_dtypes,
        ..kv_cfg_bf16
    };
    assert_eq!(kv_cfg_set.dtype_for_layer(0), KvCacheDtype::Turbo4);
    assert_eq!(kv_cfg_set.dtype_for_layer(1), KvCacheDtype::Turbo8);
    assert_eq!(kv_cfg_set.dtype_for_layer(5), KvCacheDtype::Turbo8);
    assert_eq!(kv_cfg_set.dtype_for_layer(9), KvCacheDtype::Turbo8);
}

#[test]
fn resolve_kv_cache_config_subspace_admits_auto_bf16_boundary_layers() {
    let args = crate::cli::ServeArgs::parse_from([
        "spark",
        "org/m",
        "--kv-cache-dtype",
        "turbo3",
        "--kv-subspace-rank",
        "8",
    ]);
    let model_cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
    let resolved = super::serve_phases::resolve_kv_cache_config(&args, &model_cfg, "")
        .expect("auto-HP Bf16 boundary layers must be admitted with --kv-subspace-rank 8");
    assert_eq!(resolved.subspace_rank, 8);
    assert!(
        resolved
            .layer_dtypes
            .contains(&spark_runtime::kv_cache::KvCacheDtype::Bf16)
    );
    assert!(
        resolved
            .layer_dtypes
            .contains(&spark_runtime::kv_cache::KvCacheDtype::Turbo3)
    );
}
