// SPDX-License-Identifier: AGPL-3.0-only

//! Auto-tuned zero-config runtime profiles.
//!
//! Plain `spark serve <model>` automatically applies safe, proven hardware and
//! model-family defaults (such as Blackwell + Qwen4/Flash-Next) without
//! requiring dozens of manual `ATLAS_*` environment variables, while NEVER
//! overriding any environment variable explicitly set by the user or a recipe.
//!
//! Opt out with `ATLAS_AUTO_PROFILE=0` (default is enabled; invalid values fail
//! closed).

use std::collections::BTreeMap;

/// Environment variable controlling whether auto-tuned runtime defaults apply.
pub(crate) const AUTO_PROFILE_ENV: &str = "ATLAS_AUTO_PROFILE";

/// Minimum SM architecture (major * 10 + minor) for Blackwell GPUs (SM120 / SM121).
pub(crate) const BLACKWELL_MIN_SM_ARCH: u32 = 120;

/// Proven zero-config defaults for Qwen4 / Flash-Next on Blackwell (`sm_arch >= 120`).
const QWEN4_BLACKWELL_DEFAULTS: &[(&str, &str)] = &[
    ("ATLAS_UNIFIED_MOE_LAYOUT", "1"),
    ("ATLAS_MOE_T_LANES", "1"),
    ("ATLAS_QWEN4_PLE_IO_TIMEOUT_MS", "30000"),
    ("ATLAS_MARCONI_EXACT", "1"),
    ("ATLAS_QWEN4_GDN_H_FP16", "1"),
    ("ATLAS_W4A16_GEMV_RT2", "1"),
    ("ATLAS_QWEN4_HC_GEMV_V2", "1"),
    ("ATLAS_QWEN4_PREFILL_MOE_W4A4", "1"),
    ("ATLAS_QWEN4_PREFILL_SHARED_W4A4", "1"),
    ("ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM", "1"),
    ("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS", "2,2"),
    ("ATLAS_QWEN4_PREFILL_ATTN_FLASH", "2"),
];

/// Deterministic plan produced by [`compute_auto_profile_defaults`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AutoProfilePlan {
    /// Model type string passed to the planner.
    pub model_type: String,
    /// Selected profile name, or `None` if opted out or no profile matched.
    pub profile_name: Option<&'static str>,
    /// Defaults to apply (guaranteed absent from `existing_env`).
    pub to_apply: Vec<(&'static str, &'static str)>,
    /// Candidate keys skipped because they were already present in `existing_env`.
    pub skipped_existing: Vec<&'static str>,
}

/// Summary of applying an auto-profile plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AutoProfileReport {
    /// Whether auto-profile was enabled.
    pub enabled: bool,
    /// Selected profile name, or `None` if disabled or no profile matched.
    pub profile_name: Option<&'static str>,
    /// Defaults that were applied.
    pub applied: Vec<(&'static str, &'static str)>,
    /// Candidate keys preserved because the user or recipe already set them.
    pub skipped_existing: Vec<&'static str>,
}

/// Convert CUDA `(major, minor)` compute capability into numeric `sm_arch`
/// (e.g. `(12, 1) -> 121`, `(12, 0) -> 120`, `None -> 0`).
#[must_use]
pub(crate) fn sm_arch_from_compute_capability(cc: Option<(u32, u32)>) -> u32 {
    cc.map_or(0, |(major, minor)| {
        major.saturating_mul(10).saturating_add(minor)
    })
}

/// Parse `ATLAS_AUTO_PROFILE` with default-ON, fail-closed semantics.
///
/// # Errors
/// Returns an error if `raw` is `Some` and does not match a recognized boolean
/// literal (`0`/`1`/`off`/`on`/`false`/`true`/`no`/`yes`, case-insensitive).
pub(crate) fn parse_auto_profile_enabled(raw: Option<&str>) -> Result<bool, String> {
    let Some(val) = raw else {
        return Ok(true);
    };
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!(
            "invalid {AUTO_PROFILE_ENV} value {val:?}: expected one of 0, 1, off, on, false, true, no, yes"
        )),
    }
}

/// Pure, deterministic planner returning the list of `(key, value)` env defaults
/// that are NOT already present in `existing_env`.
#[must_use]
pub(crate) fn compute_auto_profile_defaults(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    existing_env: &BTreeMap<String, String>,
) -> AutoProfilePlan {
    let opted_out = matches!(
        parse_auto_profile_enabled(existing_env.get(AUTO_PROFILE_ENV).map(String::as_str)),
        Ok(false)
    );
    if opted_out || !is_qwen4_exp || sm_arch < BLACKWELL_MIN_SM_ARCH {
        return AutoProfilePlan {
            model_type: model_type.to_owned(),
            profile_name: None,
            to_apply: Vec::new(),
            skipped_existing: Vec::new(),
        };
    }

    let mut to_apply = Vec::with_capacity(QWEN4_BLACKWELL_DEFAULTS.len());
    let mut skipped_existing = Vec::new();
    for &(key, value) in QWEN4_BLACKWELL_DEFAULTS {
        if existing_env.contains_key(key) {
            skipped_existing.push(key);
        } else {
            to_apply.push((key, value));
        }
    }

    AutoProfilePlan {
        model_type: model_type.to_owned(),
        profile_name: Some("qwen4_blackwell"),
        to_apply,
        skipped_existing,
    }
}

/// Validate `ATLAS_AUTO_PROFILE`, compute defaults, and apply missing entries via
/// `set_env` without touching any key already present in `existing_env`.
///
/// # Errors
/// Fails closed if `ATLAS_AUTO_PROFILE` is set to an unrecognized value.
pub(crate) fn apply_auto_profile_defaults_with<F>(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    existing_env: &BTreeMap<String, String>,
    mut set_env: F,
) -> Result<AutoProfileReport, String>
where
    F: FnMut(&str, &str),
{
    let enabled =
        parse_auto_profile_enabled(existing_env.get(AUTO_PROFILE_ENV).map(String::as_str))?;
    if !enabled {
        return Ok(AutoProfileReport {
            enabled: false,
            profile_name: None,
            applied: Vec::new(),
            skipped_existing: Vec::new(),
        });
    }

    let plan = compute_auto_profile_defaults(model_type, is_qwen4_exp, sm_arch, existing_env);
    for &(key, value) in &plan.to_apply {
        set_env(key, value);
    }

    Ok(AutoProfileReport {
        enabled: true,
        profile_name: plan.profile_name,
        applied: plan.to_apply,
        skipped_existing: plan.skipped_existing,
    })
}

/// Apply missing auto-tuned runtime defaults to the current process environment
/// and emit a single concise `AUTO_PROFILE_APPLIED` receipt line when a profile
/// matches.
///
/// # Errors
/// Fails closed if `ATLAS_AUTO_PROFILE` is set to an invalid value.
pub(crate) fn apply_auto_profile_defaults(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
) -> Result<AutoProfileReport, String> {
    let existing_env: BTreeMap<String, String> = std::env::vars().collect();
    let report = apply_auto_profile_defaults_with(
        model_type,
        is_qwen4_exp,
        sm_arch,
        &existing_env,
        |key, value| {
            // Double-check right before mutation so we never overwrite an
            // existing process environment variable.
            if std::env::var_os(key).is_none() {
                // SAFETY: Called once during model-load setup after GPU device
                // discovery and before `build_model` or scheduler threads read
                // these Qwen4/MoE runtime flags.
                unsafe {
                    std::env::set_var(key, value);
                }
            }
        },
    )?;

    if let Some(profile) = report.profile_name {
        tracing::info!(
            profile,
            model_type,
            sm_arch,
            applied = report.applied.len(),
            skipped = report.skipped_existing.len(),
            "AUTO_PROFILE_APPLIED profile={profile} model_type={model_type} sm_arch={sm_arch} applied={} skipped={}",
            report.applied.len(),
            report.skipped_existing.len(),
        );
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn qwen4_blackwell_applies_all_defaults_when_env_empty() {
        let env = BTreeMap::new();
        let plan = compute_auto_profile_defaults("qwen4_exp", true, 121, &env);

        assert_eq!(plan.profile_name, Some("qwen4_blackwell"));
        assert_eq!(QWEN4_BLACKWELL_DEFAULTS.len(), 12);
        assert_eq!(plan.to_apply.len(), 12);
        assert_eq!(plan.to_apply, QWEN4_BLACKWELL_DEFAULTS);
        assert!(plan.skipped_existing.is_empty());

        let applied_map: BTreeMap<&str, &str> = plan.to_apply.into_iter().collect();
        assert_eq!(applied_map.get("ATLAS_QWEN4_PREFILL_MOE_W4A4"), Some(&"1"));
        assert_eq!(
            applied_map.get("ATLAS_QWEN4_PREFILL_SHARED_W4A4"),
            Some(&"1")
        );
        assert_eq!(
            applied_map.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM"),
            Some(&"1")
        );
        assert_eq!(
            applied_map.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS"),
            Some(&"2,2")
        );
        assert_eq!(
            applied_map.get("ATLAS_QWEN4_PREFILL_ATTN_FLASH"),
            Some(&"2")
        );
    }

    #[test]
    fn qwen4_sm120_boundary_matches_blackwell() {
        let env = BTreeMap::new();
        let plan = compute_auto_profile_defaults("qwen4_exp", true, 120, &env);

        assert_eq!(plan.profile_name, Some("qwen4_blackwell"));
        assert_eq!(plan.to_apply.len(), QWEN4_BLACKWELL_DEFAULTS.len());
    }

    #[test]
    fn opt_out_via_zero_disables_auto_profile() {
        let env = env_map(&[(AUTO_PROFILE_ENV, "0")]);
        let plan = compute_auto_profile_defaults("qwen4_exp", true, 121, &env);
        assert_eq!(plan.profile_name, None);
        assert!(plan.to_apply.is_empty());
        assert!(plan.skipped_existing.is_empty());

        let mut applied = BTreeMap::new();
        let report = apply_auto_profile_defaults_with("qwen4_exp", true, 121, &env, |k, v| {
            applied.insert(k.to_owned(), v.to_owned());
        })
        .expect("opt-out value 0 must succeed");

        assert!(!report.enabled);
        assert_eq!(report.profile_name, None);
        assert!(report.applied.is_empty());
        assert!(report.skipped_existing.is_empty());
        assert!(applied.is_empty());
    }

    #[test]
    fn opt_out_aliases_and_case_insensitivity() {
        for off in ["0", "false", "FALSE", "off", "Off", "no", " NO "] {
            assert_eq!(
                parse_auto_profile_enabled(Some(off)),
                Ok(false),
                "expected {off:?} to disable auto-profile"
            );
        }
        for on in ["1", "true", "TRUE", "on", "On", "yes", " YES "] {
            assert_eq!(
                parse_auto_profile_enabled(Some(on)),
                Ok(true),
                "expected {on:?} to enable auto-profile"
            );
        }
        assert_eq!(parse_auto_profile_enabled(None), Ok(true));
    }

    #[test]
    fn invalid_auto_profile_value_fails_closed() {
        for bad in ["", "   ", "2", "maybe", "enabled", "disabled", "true1"] {
            let env = env_map(&[(AUTO_PROFILE_ENV, bad)]);
            let mut called = false;
            let err = apply_auto_profile_defaults_with("qwen4_exp", true, 121, &env, |_, _| {
                called = true;
            })
            .expect_err("invalid ATLAS_AUTO_PROFILE value must fail closed");

            assert!(
                err.contains(AUTO_PROFILE_ENV),
                "error for {bad:?} should mention {AUTO_PROFILE_ENV}: {err}"
            );
            assert!(
                !called,
                "set_env must not be invoked when ATLAS_AUTO_PROFILE={bad:?} is invalid"
            );
        }
    }

    #[test]
    fn explicit_user_or_recipe_overrides_are_never_overwritten() {
        let mut env = env_map(&[
            ("ATLAS_MARCONI_EXACT", "0"),
            ("ATLAS_QWEN4_PLE_IO_TIMEOUT_MS", "60000"),
            ("ATLAS_W4A16_GEMV_RT2", "0"),
            ("ATLAS_QWEN4_PREFILL_MOE_W4A4", "0"),
            ("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS", "4,4"),
            ("ATLAS_QWEN4_PREFILL_ATTN_FLASH", "1"),
        ]);

        let mut writes = BTreeMap::new();
        let report = apply_auto_profile_defaults_with("qwen4_exp", true, 121, &env, |k, v| {
            writes.insert(k.to_owned(), v.to_owned());
        })
        .expect("apply should succeed");

        assert!(report.enabled);
        assert_eq!(report.profile_name, Some("qwen4_blackwell"));
        assert_eq!(
            report.skipped_existing,
            vec![
                "ATLAS_QWEN4_PLE_IO_TIMEOUT_MS",
                "ATLAS_MARCONI_EXACT",
                "ATLAS_W4A16_GEMV_RT2",
                "ATLAS_QWEN4_PREFILL_MOE_W4A4",
                "ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS",
                "ATLAS_QWEN4_PREFILL_ATTN_FLASH",
            ]
        );
        assert_eq!(report.applied.len(), QWEN4_BLACKWELL_DEFAULTS.len() - 6);
        assert!(!writes.contains_key("ATLAS_MARCONI_EXACT"));
        assert!(!writes.contains_key("ATLAS_QWEN4_PLE_IO_TIMEOUT_MS"));
        assert!(!writes.contains_key("ATLAS_W4A16_GEMV_RT2"));
        assert!(!writes.contains_key("ATLAS_QWEN4_PREFILL_MOE_W4A4"));
        assert!(!writes.contains_key("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS"));
        assert!(!writes.contains_key("ATLAS_QWEN4_PREFILL_ATTN_FLASH"));

        // Merge applied defaults into env and verify user values remain intact.
        for (k, v) in writes {
            env.insert(k, v);
        }
        assert_eq!(
            env.get("ATLAS_MARCONI_EXACT").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_PLE_IO_TIMEOUT_MS").map(String::as_str),
            Some("60000")
        );
        assert_eq!(
            env.get("ATLAS_W4A16_GEMV_RT2").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_PREFILL_MOE_W4A4").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS")
                .map(String::as_str),
            Some("4,4")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_PREFILL_ATTN_FLASH")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            env.get("ATLAS_UNIFIED_MOE_LAYOUT").map(String::as_str),
            Some("1")
        );
        assert_eq!(env.get("ATLAS_MOE_T_LANES").map(String::as_str), Some("1"));
        assert_eq!(
            env.get("ATLAS_QWEN4_GDN_H_FP16").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_HC_GEMV_V2").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_PREFILL_SHARED_W4A4")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            env.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM")
                .map(String::as_str),
            Some("1")
        );
    }

    #[test]
    fn non_qwen4_and_older_sm_are_no_ops() {
        let env = BTreeMap::new();

        // Non-Qwen4 on Blackwell -> no-op.
        let non_qwen4 = compute_auto_profile_defaults("deepseek_v3", false, 121, &env);
        assert_eq!(non_qwen4.profile_name, None);
        assert!(non_qwen4.to_apply.is_empty());
        assert!(non_qwen4.skipped_existing.is_empty());

        // Qwen4 on Hopper (SM90) and Ada (SM89) and unknown (0) -> no-op.
        for sm in [0, 80, 89, 90, 100, 119] {
            let older = compute_auto_profile_defaults("qwen4_exp", true, sm, &env);
            assert_eq!(
                older.profile_name, None,
                "sm_arch={sm} should not match Blackwell profile"
            );
            assert!(older.to_apply.is_empty());
            assert!(older.skipped_existing.is_empty());
        }
    }

    #[test]
    fn applying_defaults_twice_is_idempotent() {
        let mut env = BTreeMap::new();

        let mut first_writes = Vec::new();
        let first = apply_auto_profile_defaults_with("qwen4_exp", true, 121, &env, |k, v| {
            first_writes.push((k.to_owned(), v.to_owned()));
        })
        .expect("first apply must succeed");
        assert_eq!(first.applied.len(), QWEN4_BLACKWELL_DEFAULTS.len());
        assert!(first.skipped_existing.is_empty());
        for (k, v) in first_writes {
            env.insert(k, v);
        }

        let snapshot_after_first = env.clone();

        let mut second_writes = 0usize;
        let second = apply_auto_profile_defaults_with("qwen4_exp", true, 121, &env, |_, _| {
            second_writes += 1;
        })
        .expect("second apply must succeed");

        assert_eq!(second_writes, 0);
        assert!(second.applied.is_empty());
        assert_eq!(
            second.skipped_existing.len(),
            QWEN4_BLACKWELL_DEFAULTS.len()
        );
        assert_eq!(env, snapshot_after_first);
    }

    #[test]
    fn compute_capability_maps_to_expected_sm_arch() {
        assert_eq!(sm_arch_from_compute_capability(Some((12, 1))), 121);
        assert_eq!(sm_arch_from_compute_capability(Some((12, 0))), 120);
        assert_eq!(sm_arch_from_compute_capability(Some((9, 0))), 90);
        assert_eq!(sm_arch_from_compute_capability(None), 0);
    }
}
