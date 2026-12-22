// SPDX-License-Identifier: AGPL-3.0-only

//! What can be tested about a swap without a GPU.
//!
//! The load itself needs hardware, so these cover the decisions made BEFORE
//! anything is released — which is deliberate, because those are exactly the
//! ones that must never reach the teardown. A refusal that fires late costs a
//! live server its model; a refusal that fires here costs nothing.
//!
//! These CPU tests cover refusal, cancellation, and source-order invariants.
//! They do NOT qualify process exec, CUDA teardown, or live serving; those
//! remain integration gates on real hardware.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{
    acquire_swap_guard, admit_in_process_initial_load, carry_process_flags, refuse_if_cancelled,
    refuse_if_shutting_down, wait_for_sole_owner,
};

// ── the drain window ────────────────────────────────────────────────────────

#[test]
fn a_holder_that_lets_go_is_waited_for_rather_than_refused() {
    // An in-flight request is a legitimate holder. Refusing the swap the
    // instant one exists would make swapping impossible under any load.
    let state = Arc::new(0u32);
    let borrowed = state.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        drop(borrowed);
    });
    assert_eq!(wait_for_sole_owner(&state, Duration::from_secs(5)), 0);
}

#[test]
fn a_holder_that_never_lets_go_is_reported_not_waited_on_forever() {
    // The deadlock this exists to prevent: a leaked Arc keeps request_tx open,
    // so joining the scheduler never returns. Bounded wait, then say how many
    // are stuck.
    let state = Arc::new(0u32);
    let _leaked = state.clone();
    let began = Instant::now();
    assert_eq!(wait_for_sole_owner(&state, Duration::from_millis(200)), 1);
    assert!(began.elapsed() < Duration::from_secs(2), "bounded");
}

#[test]
fn an_unshared_state_is_released_without_waiting() {
    let state = Arc::new(0u32);
    let began = Instant::now();
    assert_eq!(wait_for_sole_owner(&state, Duration::from_secs(30)), 0);
    assert!(
        began.elapsed() < Duration::from_millis(50),
        "no sleep at all"
    );
}

// ── refusals that must fire before anything is torn down ────────────────────

#[test]
fn a_shutting_down_process_refuses_to_start_a_load() {
    assert!(refuse_if_shutting_down(true).is_err());
    assert!(refuse_if_shutting_down(false).is_ok());
}

#[test]
fn only_a_completely_empty_host_may_load_without_restart_argv() {
    assert!(admit_in_process_initial_load(false, false, false, false).is_ok());
    for occupied in [
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
        (false, false, false, true),
    ] {
        let error = admit_in_process_initial_load(occupied.0, occupied.1, occupied.2, occupied.3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("exact restart argv is required"));
        assert!(error.contains("running model is untouched"));
    }
}

#[test]
fn recipe_exec_precedes_every_model_release_and_no_raw_join_remains() {
    let source = include_str!("model_swap.rs");
    let exec = source
        .find("return Err(super::swap_env::exec(")
        .expect("pre-teardown exec");
    let release = source
        .find("let carried = release_state(host, DRAIN_GRACE)?;")
        .expect("empty-host release");
    assert!(exec < release, "exec must happen before teardown");
    assert!(!source.contains(".join()"), "model swap must not raw-join");
}

#[test]
fn cancelled_launch_does_not_wait_for_the_swap_guard() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let host = crate::main_modules::model_host::ModelHost::empty();
    let _held = host.swap_guard();
    let cancel = AtomicBool::new(true);
    let began = Instant::now();
    assert!(refuse_if_cancelled(Some(&cancel)).is_err());
    assert!(acquire_swap_guard(&host, Some(&cancel)).is_err());
    assert!(cancel.load(Ordering::Acquire));
    assert!(began.elapsed() < Duration::from_millis(100));
}

// ── process flags survive a recipe ──────────────────────────────────────────

fn args_for(model: &str) -> crate::cli::ServeArgs {
    use clap::Parser;
    crate::cli::ServeArgs::parse_from(["serve", model])
}

#[test]
fn the_socket_is_not_moved_by_a_recipe() {
    // The listener is bound for the process lifetime, so a recipe's port is
    // unserveable by construction — carrying the live one is what keeps the
    // new model reachable at the address the operator is actually using.
    let mut previous = args_for("org/old");
    previous.bind = "0.0.0.0".into();
    previous.port = 9001;

    let mut next = args_for("org/new");
    next.bind = "127.0.0.1".into();
    next.port = 8000;

    carry_process_flags(&mut next, &previous);
    assert_eq!(next.bind, "0.0.0.0");
    assert_eq!(next.port, 9001);
    // and the thing the recipe DOES get to choose is untouched
    assert_eq!(next.model.as_deref(), Some("org/new"));
}

#[test]
fn request_dumping_is_not_silently_switched_off_by_a_swap() {
    // No recipe sets --dump, so without carrying it the file stays where it is
    // and is simply never written to again — the worst way for a diagnostic to
    // fail, because it looks like the traffic stopped.
    let mut previous = args_for("org/old");
    previous.dump = Some("/tmp/atlas-dump.jsonl".into());

    let mut next = args_for("org/new");
    assert!(next.dump.is_none());
    carry_process_flags(&mut next, &previous);
    assert_eq!(next.dump.as_deref(), Some("/tmp/atlas-dump.jsonl"));
}

#[test]
fn the_single_flight_recheck_compares_the_carried_argv_not_the_raw_recipe() {
    // The re-check after the guard is `previous == next`, and it runs AFTER
    // carrying. Comparing the raw recipe instead would make the two unequal
    // whenever any process flag was set, so every request queued behind a swap
    // would redo the load the winner had just finished — the stampede the
    // check exists to prevent.
    let mut previous = args_for("org/same");
    previous.port = 9001;
    previous.dump = Some("/tmp/d.jsonl".into());

    let mut next = args_for("org/same");
    assert_ne!(
        previous, next,
        "raw recipe differs on the process flags alone"
    );

    carry_process_flags(&mut next, &previous);
    assert_eq!(previous, next, "once carried, this is a no-op swap");
}

#[test]
fn a_different_checkpoint_is_still_a_real_swap_after_carrying() {
    let previous = args_for("org/old");
    let mut next = args_for("org/new");
    carry_process_flags(&mut next, &previous);
    assert_ne!(previous, next);
}

// ── offload-to-idle and quick-switch argv construction ──────────────────────

#[test]
fn build_idle_argv_preserves_process_flags_and_omits_model() {
    use clap::Parser as _;

    let host = crate::main_modules::model_host::ModelHost::empty();
    host.set_bound("0.0.0.0".to_string(), 8899);
    let mut boot = args_for("org/live");
    boot.bind = "0.0.0.0".to_string();
    boot.port = 8899;
    boot.gpu_ordinal = 2;
    boot.no_tui = true;
    boot.require_auth = true;
    boot.auth_token = Some("secret-tok".to_string());
    boot.cache_dir = Some(std::path::PathBuf::from("/tmp/hf-cache"));
    boot.dump = Some("/tmp/req.jsonl".to_string());
    boot.prefix_cache_dir = Some(std::path::PathBuf::from("/tmp/pfx"));
    host.set_boot_args(boot);

    let argv = super::build_idle_argv(&host);
    assert_eq!(argv[0], "flux-cli");
    assert_eq!(argv[1], "serve");
    assert!(!argv.iter().any(|a| a == "org/live"));

    let parsed = crate::cli::Cli::try_parse_from(&argv).expect("idle argv must parse");
    let crate::cli::Command::Serve(idle_args) = parsed.command;
    assert!(idle_args.model.is_none());
    assert!(idle_args.model_from_path.is_none());
    assert_eq!(idle_args.bind, "0.0.0.0");
    assert_eq!(idle_args.port, 8899);
    assert_eq!(idle_args.gpu_ordinal, 2);
    assert!(idle_args.no_tui);
    assert!(idle_args.require_auth);
    assert_eq!(idle_args.auth_token.as_deref(), Some("secret-tok"));
    assert_eq!(
        idle_args.cache_dir.as_deref(),
        Some(std::path::Path::new("/tmp/hf-cache"))
    );
    assert_eq!(idle_args.dump.as_deref(), Some("/tmp/req.jsonl"));
    assert_eq!(
        idle_args.prefix_cache_dir.as_deref(),
        Some(std::path::Path::new("/tmp/pfx"))
    );
}

#[test]
fn build_switch_argv_attaches_drafter_and_preserves_process_flags() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let draft_dir = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4-assistant");
    std::fs::create_dir_all(&draft_dir).expect("mkdir draft");
    std::fs::write(
        draft_dir.join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656}"#,
    )
    .expect("write draft config");

    let host = crate::main_modules::model_host::ModelHost::empty();
    host.set_bound("127.0.0.1".to_string(), 8899);
    let mut boot = args_for("org/old");
    boot.port = 8899;
    boot.no_tui = true;
    boot.require_auth = true;
    host.set_boot_args(boot);

    let (args, argv) = super::build_switch_argv(
        &host,
        &super::SwitchSpec {
            model: "/models/Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            model_type: Some("muse_glimmer".to_string()),
            drafter_path: Some(draft_dir.clone()),
            max_seq_len: None,
            max_batch_size: None,
            kv_cache_dtype: None,
        },
    )
    .expect("muse_glimmer switch argv builds");

    assert_eq!(
        args.model.as_deref(),
        Some("/models/Muse-Glimmer-1.5-30B-NVFP4")
    );
    assert!(args.dflash);
    assert_eq!(
        args.draft_model.as_deref(),
        Some(draft_dir.to_string_lossy().as_ref())
    );
    assert_eq!(args.dflash_gamma, Some(15));
    assert_eq!(args.dflash_window_size, 2048);
    assert_eq!(args.dflash_quantization, "nvfp4");
    assert_eq!(args.mtp_vocab, 202_048);
    assert_eq!(args.effective_kv_cache_dtype(), "bf16");
    assert_eq!(args.port, 8899);
    assert!(args.no_tui);
    assert!(args.require_auth);
    assert!(argv.iter().any(|a| a == "--dflash"));
    assert!(argv.iter().any(|a| a == "--draft-model"));
}

#[test]
fn build_switch_argv_handles_no_drafter_deepseek_qwen4_overrides_and_missing_drafter() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let q4_draft = tmp.path().join("Qwen4-35B-A3B-DFlash2");
    std::fs::create_dir_all(&q4_draft).expect("mkdir draft");
    std::fs::write(
        q4_draft.join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048}"#,
    )
    .expect("write draft config");

    let host = crate::main_modules::model_host::ModelHost::empty();
    host.set_bound("127.0.0.1".to_string(), 8899);

    // DeepSeek built-in DSpark must NOT pass --dflash, and explicit overrides apply.
    let (ds_args, ds_argv) = super::build_switch_argv(
        &host,
        &super::SwitchSpec {
            model: "/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3".to_string(),
            model_type: Some("deepseek_v41".to_string()),
            drafter_path: None,
            max_seq_len: Some(16384),
            max_batch_size: Some(2),
            kv_cache_dtype: Some("bf16".to_string()),
        },
    )
    .expect("deepseek switch argv builds");
    assert!(!ds_args.dflash);
    assert!(ds_args.draft_model.is_none());
    assert!(!ds_argv.iter().any(|a| a == "--dflash"));
    assert_eq!(ds_args.max_seq_len, 16384);
    assert_eq!(ds_args.max_batch_size, 2);
    assert_eq!(ds_args.effective_kv_cache_dtype(), "bf16");

    // DeepSeek default switch without explicit max_batch_size defaults to C=2 (not C=8).
    let (ds_default_args, _) = super::build_switch_argv(
        &host,
        &super::SwitchSpec {
            model: "/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3".to_string(),
            model_type: Some("deepseek_v41".to_string()),
            drafter_path: None,
            max_seq_len: None,
            max_batch_size: None,
            kv_cache_dtype: None,
        },
    )
    .expect("deepseek default switch argv builds");
    assert_eq!(ds_default_args.max_batch_size, 2);

    // Qwen4 family with drafter enables --qwen4-qsa, bf16 KV, and C=1 default batch size.
    let (q4_args, _) = super::build_switch_argv(
        &host,
        &super::SwitchSpec {
            model: "/models/Qwen4-35B-A3B-NVFP4-Hybrid".to_string(),
            model_type: Some("qwen4_moe".to_string()),
            drafter_path: Some(q4_draft),
            max_seq_len: None,
            max_batch_size: None,
            kv_cache_dtype: None,
        },
    )
    .expect("qwen4 switch argv builds");
    assert!(q4_args.dflash);
    assert!(q4_args.qwen4_qsa);
    assert_eq!(q4_args.effective_kv_cache_dtype(), "bf16");
    assert_eq!(q4_args.max_batch_size, 1);

    // Nonexistent drafter path must fail synchronously before touching any state.
    let err = super::build_switch_argv(
        &host,
        &super::SwitchSpec {
            model: "/models/Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            model_type: Some("muse_glimmer".to_string()),
            drafter_path: Some(tmp.path().join("does-not-exist-drafter")),
            max_seq_len: None,
            max_batch_size: None,
            kv_cache_dtype: None,
        },
    )
    .expect_err("missing drafter must fail closed");
    assert!(
        err.to_string().contains("does not exist"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn offload_to_idle_is_noop_when_host_is_already_empty() {
    let host = Arc::new(crate::main_modules::model_host::ModelHost::empty());
    assert!(super::offload_to_idle(&host).is_ok());
}

#[test]
fn reconcile_switch_profile_strips_conflicting_dflash_and_batched_k5_gates() {
    use clap::Parser as _;

    // 1. Qwen4-35B-A3B recipe with DFlash switched with default C=1, no --dflash-gamma,
    //    default bf16 drafter quant: strips batched-K5 + conflicting DRAFT_CAP / QUANTIZATION
    //    so release-flat DFlash validation passes.
    let q4_args = crate::cli::ServeArgs::parse_from([
        "serve",
        "/models/Qwen4-35B-A3B-NVFP4-Hybrid",
        "--dflash",
        "--draft-model",
        "/models/Qwen4-35B-A3B-DFlash2",
        "--max-batch-size",
        "1",
        "--kv-cache-dtype",
        "bf16",
        "--qwen4-qsa",
    ]);
    let profile = super::profile_for_switch(&q4_args, "qwen4_exp")
        .expect("profile lookup")
        .expect("qwen4 built-in profile");
    assert!(!profile.env.contains_key("ATLAS_QWEN4_BATCHED_K5"));
    assert!(!profile.env.contains_key("ATLAS_QWEN4_BATCHED_ADAPTIVE_K"));
    assert!(!profile.env.contains_key("ATLAS_QWEN4_BATCHED_K5_GDN_MULTI"));
    assert!(!profile.env.contains_key("ATLAS_DFLASH_DRAFT_CAP"));
    assert!(!profile.env.contains_key("ATLAS_DFLASH_QUANTIZATION"));
    crate::cli::validate_dflash_runtime_environment_with(&q4_args, |name| {
        profile.env.get(name).cloned()
    })
    .expect("reconciled Qwen4 DFlash switch env must pass release-flat validation");

    // 2. Switching with `--no-drafter` (`!args.dflash`) strips all ATLAS_DFLASH* and
    //    ATLAS_DFLASH2_* keys plus ATLAS_QWEN4_BATCHED_K5* when `!args.speculative`.
    let q4_plain = crate::cli::ServeArgs::parse_from([
        "serve",
        "/models/Qwen4-35B-A3B-NVFP4-Hybrid",
        "--max-batch-size",
        "8",
        "--kv-cache-dtype",
        "bf16",
        "--qwen4-qsa",
    ]);
    let plain_profile = super::profile_for_switch(&q4_plain, "qwen4_exp")
        .expect("profile lookup")
        .expect("qwen4 built-in profile");
    assert!(
        !plain_profile
            .env
            .keys()
            .any(|k| k.starts_with("ATLAS_DFLASH_") || k.starts_with("ATLAS_DFLASH2_")),
        "plain switch must strip all DFlash env keys: {:?}",
        plain_profile.env
    );
    assert!(!plain_profile.env.contains_key("ATLAS_QWEN4_BATCHED_K5"));
    assert!(
        !plain_profile
            .env
            .contains_key("ATLAS_QWEN4_BATCHED_ADAPTIVE_K")
    );
    assert!(
        !plain_profile
            .env
            .contains_key("ATLAS_QWEN4_BATCHED_K5_GDN_MULTI")
    );

    // 3. Matching Muse Glimmer DFlash args keep matching DRAFT_CAP / CTX_WINDOW / QUANT,
    //    while overriding window size strips only CTX_WINDOW.
    let mg_match = crate::cli::ServeArgs::parse_from([
        "serve",
        "/models/Muse-Glimmer-1.5-30B-NVFP4",
        "--dflash",
        "--draft-model",
        "/models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
        "--dflash-gamma",
        "15",
        "--dflash-window-size",
        "2048",
        "--dflash-quantization",
        "nvfp4",
    ]);
    let mg_prof = super::profile_for_switch(&mg_match, "muse_glimmer")
        .expect("mg profile lookup")
        .expect("mg built-in profile");
    assert_eq!(
        mg_prof
            .env
            .get("ATLAS_DFLASH_DRAFT_CAP")
            .map(String::as_str),
        Some("15")
    );
    assert_eq!(
        mg_prof
            .env
            .get("ATLAS_DFLASH_CTX_WINDOW")
            .map(String::as_str),
        Some("2048")
    );
    assert_eq!(
        mg_prof.env.get("ATLAS_DFLASH_QUANT").map(String::as_str),
        Some("nvfp4")
    );

    let mut mg_win_override = mg_match;
    mg_win_override.dflash_window_size = 4096;
    let mg_override_prof = super::profile_for_switch(&mg_win_override, "muse_glimmer")
        .expect("mg override lookup")
        .expect("mg built-in profile");
    assert!(!mg_override_prof.env.contains_key("ATLAS_DFLASH_CTX_WINDOW"));
    assert_eq!(
        mg_override_prof
            .env
            .get("ATLAS_DFLASH_DRAFT_CAP")
            .map(String::as_str),
        Some("15")
    );

    // 4. Sealed profile whose env was reconciled drops its sealed contract so
    //    prospective validation does not reject on pre-reconciliation SHA-256.
    let mut sealed = super::super::model_profile::profile_for(Some("q27-nvidia-nvfp4"), "qwen3_5")
        .expect("sealed profile lookup")
        .expect("q27 sealed built-in");
    assert!(sealed.contract.is_some());
    let plain_q27 = crate::cli::ServeArgs::parse_from(["serve", "/models/q27-nvidia-nvfp4"]);
    super::reconcile_switch_profile(&mut sealed, &plain_q27);
    assert!(sealed.contract.is_none());
    assert!(
        !sealed
            .env
            .keys()
            .any(|k| k.starts_with("ATLAS_DFLASH_") || k.starts_with("ATLAS_DFLASH2_"))
    );
}

#[test]
fn preflight_switch_model_gates_catches_qwen4_concurrency_and_glm53_speculation() {
    use clap::Parser as _;

    // Qwen4 C>1 with DFlash and no batched-K5 must fail closed in preflight.
    let mut q4_cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
    q4_cfg.model_type = "qwen4_exp".to_string();
    let q4_bad = crate::cli::ServeArgs::parse_from([
        "serve",
        "/models/Qwen4-35B-A3B-NVFP4-Hybrid",
        "--dflash",
        "--max-batch-size",
        "4",
        "--kv-cache-dtype",
        "bf16",
        "--qwen4-qsa",
    ]);
    let err = super::preflight_switch_model_gates(&q4_cfg, &q4_bad, |_| None)
        .expect_err("Qwen4 C>1 with DFlash and no batched-K5 must refuse in preflight");
    assert!(err.to_string().contains("Qwen4 concurrency"), "{err:#}");

    // Qwen4 C>1 target-only with BF16 KV and --qwen4-qsa passes cleanly.
    let q4_ok = crate::cli::ServeArgs::parse_from([
        "serve",
        "/models/Qwen4-35B-A3B-NVFP4-Hybrid",
        "--max-batch-size",
        "8",
        "--kv-cache-dtype",
        "bf16",
        "--qwen4-qsa",
    ]);
    super::preflight_switch_model_gates(&q4_cfg, &q4_ok, |_| None)
        .expect("Qwen4 C=8 target-only with QSA must pass preflight");

    // GLM-5.3 speculative switch without ATLAS_GLM53_UNVALIDATED_BRINGUP=1 refuses
    // cleanly before HTTP 202 when speculative admission is closed.
    let mut glm_cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
    glm_cfg.model_type = "glm5_next".to_string();
    let glm_dflash = crate::cli::ServeArgs::parse_from([
        "serve",
        "/models/GLM-5.3-Flash-FQ4",
        "--dflash",
        "--max-seq-len",
        "2048",
    ]);
    if !spark_model::model::glm53::Glm53Model::bringup_escape_set() {
        let glm_err = super::preflight_switch_model_gates(&glm_cfg, &glm_dflash, |_| None)
            .expect_err("GLM-5.3 speculative switch without bringup escape must refuse");
        assert!(
            glm_err
                .to_string()
                .contains(spark_model::model::glm53::GLM53_BRINGUP_ENV),
            "{glm_err:#}"
        );
    }
    super::preflight_switch_model_gates(&glm_cfg, &glm_dflash, |name| {
        (name == spark_model::model::glm53::GLM53_BRINGUP_ENV).then(|| "1".to_string())
    })
    .expect("GLM-5.3 speculative switch with ATLAS_GLM53_UNVALIDATED_BRINGUP=1 passes preflight");

    // GLM-5.3 target-only (`!args.dflash`) passes without the bringup escape.
    let glm_plain = crate::cli::ServeArgs::parse_from(["serve", "/models/GLM-5.3-Flash-FQ4"]);
    super::preflight_switch_model_gates(&glm_cfg, &glm_plain, |_| None)
        .expect("GLM-5.3 target-only switch passes preflight");
}
