// SPDX-License-Identifier: AGPL-3.0-only

use std::collections::BTreeMap;

use super::{
    Conflict, conflicts, is_profile_set, operator_environment_value_with, process_flags,
    process_flags_with_bound, record_profile_set, reexec_argv, reexec_env, swap_conflicts,
};

fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// The Qwen3.5 -> Flash-Next swap that failed on hardware: FN's gates were unset when the
/// first model ran, so every one of them may have latched "unset".
#[test]
fn a_variable_the_new_model_needs_that_is_unset_conflicts() {
    let wanted = map(&[("ATLAS_W4A16_GEMV_RT2", "1")]);
    let found = conflicts(&wanted, &BTreeMap::new(), |_| None);
    assert_eq!(
        found,
        vec![Conflict {
            key: "ATLAS_W4A16_GEMV_RT2".into(),
            latched: None,
            wanted: Some("1".into())
        }]
    );
}

/// An earlier profile's variable the new model doesn't want can't be taken back.
#[test]
fn a_variable_an_earlier_profile_set_conflicts_when_the_new_model_lacks_it() {
    let set = map(&[("ATLAS_QWEN4_PREFILL_ATTN_FLASH", "1")]);
    let found = conflicts(&BTreeMap::new(), &set, |k| set.get(k).cloned());
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].wanted, None);
    assert_eq!(
        found[0].to_string(),
        "ATLAS_QWEN4_PREFILL_ATTN_FLASH: 1 -> <unset>"
    );
}

/// Control for both tests above: the SAME environment again is compatible, and an operator
/// export wins over any profile (as `apply_env` already does), so neither conflicts.
#[test]
fn a_matching_or_operator_owned_environment_stays_in_process() {
    let set = map(&[("A", "1")]);
    let current = map(&[("A", "1"), ("B", "operator")]);
    let wanted = map(&[("A", "1"), ("B", "profile")]);
    assert!(conflicts(&wanted, &set, |k| current.get(k).cloned()).is_empty());
    // ...but the same B conflicts once a PROFILE owns it.
    let set = map(&[("A", "1"), ("B", "operator")]);
    assert_eq!(
        conflicts(&wanted, &set, |k| current.get(k).cloned()).len(),
        1
    );
}

#[test]
fn prospective_lookup_excludes_an_earlier_profiles_value() {
    use std::ffi::OsString;

    let profile_set = map(&[("ATLAS_PREFILL_FFN_FLASHINFER", "1")]);
    let current = |_: &str| Some(OsString::from("1"));
    assert!(
        operator_environment_value_with("ATLAS_PREFILL_FFN_FLASHINFER", &profile_set, current)
            .is_none(),
        "the next profile or clean re-exec environment must decide this gate"
    );
    assert_eq!(
        operator_environment_value_with("OPERATOR_OWNED", &profile_set, current),
        Some(OsString::from("1"))
    );
}

#[test]
fn nothing_has_latched_before_the_first_model() {
    let p = super::super::model_profile::profile_for(
        Some("Qwen3.8-Flash-Next-NVFP4-Offload"),
        "qwen4_exp",
    )
    .expect("valid built-in profiles")
    .expect("the FN built-in");
    assert!(!p.env.is_empty());
    assert!(swap_conflicts(Some(&p), false).is_empty());
}

#[test]
fn process_flags_are_picked_out_of_the_original_command_line() {
    let argv = strings(&[
        "spark",
        "serve",
        "m",
        "--port",
        "8897",
        "--bind=127.0.0.1",
        "--max-batch-size",
        "1",
        "--require-auth",
        "--auth-tokens-file",
        "/t",
        "--no-tui",
    ]);
    assert_eq!(
        process_flags(&argv),
        strings(&[
            "--port",
            "8897",
            "--bind=127.0.0.1",
            "--require-auth",
            "--auth-tokens-file",
            "/t",
            "--no-tui"
        ])
    );
}

/// A built-in recipe's argv (which pins its own port and host) plus the process's listener
/// parses, and the process's listener is the one that wins.
#[test]
fn the_reexec_command_line_parses_and_keeps_the_listener() {
    use clap::Parser as _;
    let recipe = crate::recipe::builtin::recipes()
        .into_iter()
        .find(|r| r.id == "qwen3.8/qwen3.8-flash-next-offload-local")
        .unwrap();
    let argv = recipe.argv(&BTreeMap::new()).unwrap();
    assert!(
        argv.iter().any(|a| a == "--port"),
        "control: the recipe pins a port of its own"
    );
    let out = reexec_argv(
        &argv,
        &strings(&["--port", "8897", "--bind", "127.0.0.1", "--no-tui"]),
    );
    let cli = crate::cli::Cli::try_parse_from(&out).unwrap_or_else(|e| panic!("{out:?}: {e}"));
    let crate::cli::Command::Serve(args) = cli.command;
    assert_eq!(
        (args.port, args.bind.as_str(), args.no_tui),
        (8897, "127.0.0.1", true)
    );
    assert_eq!(args.kernel_target.as_deref(), Some("qwen3.8-flash-next"));
}

#[test]
fn the_reexec_environment_is_the_operators_plus_the_new_profile() {
    let current = vec![
        ("PATH".to_string(), "/bin".to_string()),
        ("OLD_PROFILE".to_string(), "1".to_string()),
        ("MINE".to_string(), "operator".to_string()),
        (
            "ATLAS_SWAP_PROFILE_ENV_KEYS".to_string(),
            "OLD_PROFILE".to_string(),
        ),
    ];
    let env = reexec_env(
        current,
        &map(&[("OLD_PROFILE", "1")]),
        &map(&[("NEW", "2"), ("MINE", "profile")]),
    );
    assert_eq!(
        env,
        map(&[
            ("ATLAS_SWAP_PROFILE_ENV_KEYS", "NEW"),
            ("MINE", "operator"),
            ("NEW", "2"),
            ("PATH", "/bin"),
        ])
    );
}

#[test]
fn a_reexec_preserves_and_rejects_stale_operator_dflash_overrides() {
    let recipe = crate::recipe::builtin::recipes()
        .into_iter()
        .find(|recipe| recipe.id == "qwen3.8/qwen3.8-27b-dflash2-v14-safe-local")
        .expect("official DFlash2 profile");
    let args = recipe
        .serve_args(&BTreeMap::new())
        .expect("valid DFlash2 argv");
    let profile = super::super::model_profile::profile_for_recipe(&recipe)
        .expect("valid built-in profile")
        .expect("exact DFlash2 launch profile");
    for name in [
        "ATLAS_DFLASH_BRANCH",
        "ATLAS_DFLASH_CATERPILLAR",
        "ATLAS_DFLASH_DEEPLOOP",
    ] {
        let env = reexec_env(
            [(name.to_string(), "1".to_string())],
            &BTreeMap::new(),
            &profile.env,
        );
        assert_eq!(
            env.get(name).map(String::as_str),
            Some("1"),
            "an operator export must still win when the re-exec environment is built"
        );
        let error = crate::cli::validate_dflash_runtime_environment_with(&args, |candidate| {
            env.get(candidate).cloned()
        })
        .expect_err("the new process must fail closed on the inherited DFlash override");
        assert!(error.contains(name), "{name}: {error}");
    }
}

#[test]
fn process_flags_and_reexec_argv_preserve_gpu_ordinal_and_prefix_cache_dir() {
    let original = strings(&[
        "flux-cli",
        "serve",
        "old-model",
        "--port",
        "8897",
        "--gpu-ordinal",
        "2",
        "--prefix-cache-dir",
        "/tmp/pfx-live",
        "--no-tui",
    ]);
    let carried = process_flags(&original);
    assert_eq!(
        carried,
        strings(&[
            "--port",
            "8897",
            "--gpu-ordinal",
            "2",
            "--prefix-cache-dir",
            "/tmp/pfx-live",
            "--no-tui",
        ])
    );

    let recipe_argv = strings(&[
        "flux-cli",
        "serve",
        "new-model",
        "--gpu-ordinal",
        "0",
        "--prefix-cache-dir=/tmp/stale",
        "--kv-cache-dtype",
        "bf16",
    ]);
    let out = reexec_argv(&recipe_argv, &carried);
    assert_eq!(
        out,
        strings(&[
            "flux-cli",
            "serve",
            "new-model",
            "--kv-cache-dtype",
            "bf16",
            "--port",
            "8897",
            "--gpu-ordinal",
            "2",
            "--prefix-cache-dir",
            "/tmp/pfx-live",
            "--no-tui",
        ])
    );
}

#[test]
fn record_profile_set_marks_keys_profile_owned_and_reexec_strips_them() {
    const UNIQUE_KEY: &str = "ATLAS_TEST_RECORD_PROFILE_SET_HYGIENE_91827";
    assert!(!is_profile_set(UNIQUE_KEY));
    record_profile_set(UNIQUE_KEY, "1");
    assert!(is_profile_set(UNIQUE_KEY));

    let current = vec![
        ("PATH".to_string(), "/bin".to_string()),
        (UNIQUE_KEY.to_string(), "1".to_string()),
        ("ATLAS_PROFILE".to_string(), "1".to_string()),
        ("ATLAS_DFLASH_SAM".to_string(), "1".to_string()),
        ("OPERATOR_KEEP".to_string(), "yes".to_string()),
    ];
    let profile_owned = map(&[
        (UNIQUE_KEY, "1"),
        ("ATLAS_PROFILE", "1"),
        ("ATLAS_DFLASH_SAM", "1"),
    ]);
    let env = reexec_env(current, &profile_owned, &BTreeMap::new());
    assert!(!env.contains_key(UNIQUE_KEY));
    assert!(!env.contains_key("ATLAS_PROFILE"));
    assert!(!env.contains_key("ATLAS_DFLASH_SAM"));
    assert_eq!(env.get("OPERATOR_KEEP").map(String::as_str), Some("yes"));
    assert_eq!(env.get("PATH").map(String::as_str), Some("/bin"));
}

#[test]
fn process_flags_with_bound_preserves_recipe_defined_port_and_bind_across_reexec() {
    use clap::Parser as _;

    // Initial server booted via `--recipe` with custom YAML port 9911 / host 0.0.0.0:
    // original argv has no explicit `--port` or `--bind`.
    let recipe_boot_argv = strings(&[
        "flux-cli",
        "serve",
        "--recipe",
        "custom-port.yaml",
        "--no-tui",
    ]);
    let carried = process_flags_with_bound(&recipe_boot_argv, Some(("0.0.0.0", 9911)));
    assert_eq!(
        carried,
        strings(&["--no-tui", "--bind", "0.0.0.0", "--port", "9911"])
    );

    let incoming_recipe = strings(&[
        "flux-cli",
        "serve",
        "/models/Muse-Glimmer-1.5-30B-NVFP4",
        "--port",
        "8888",
        "--bind",
        "127.0.0.1",
    ]);
    let reexec = reexec_argv(&incoming_recipe, &carried);
    let cli = crate::cli::Cli::try_parse_from(&reexec).expect("valid reexec argv");
    let crate::cli::Command::Serve(args) = cli.command;
    assert_eq!(args.port, 9911);
    assert_eq!(args.bind, "0.0.0.0");
    assert!(args.no_tui);

    // Explicit CLI `--port=8897` and `--host 10.0.0.5` in original argv win and are never duplicated.
    let explicit_argv = strings(&[
        "flux-cli",
        "serve",
        "m",
        "--port=8897",
        "--host",
        "10.0.0.5",
    ]);
    assert_eq!(
        process_flags_with_bound(&explicit_argv, Some(("0.0.0.0", 9911))),
        strings(&["--port=8897", "--host", "10.0.0.5"])
    );

    // Partial original argv (`--bind` present, `--port` omitted) only appends `--port`.
    let partial_argv = strings(&["flux-cli", "serve", "m", "--bind", "127.0.0.1"]);
    assert_eq!(
        process_flags_with_bound(&partial_argv, Some(("0.0.0.0", 9911))),
        strings(&["--bind", "127.0.0.1", "--port", "9911"])
    );
}
