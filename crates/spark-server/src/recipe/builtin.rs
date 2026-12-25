// SPDX-License-Identifier: AGPL-3.0-only

//! Recipes shipped INSIDE the binary, for models the public index does not carry yet.
//!
//! The Library lists a checkpoint only as well as it knows a recipe for it; a model with no
//! recipe gets a "starting point" guessed from a donor, and for DeepSeek-V4.1 any donor guess
//! is wrong (its memory needs, its expert-pack env and its run-alone admission exist nowhere
//! else). So the measured configuration ships here, in the same YAML format as the index, and
//! [`with_builtins`] adds it beneath the fetched recipes — a published recipe with the same id
//! wins, so this steps aside the moment upstream carries one.
//!
//! The YAML may carry an `atlas:` block (model_type, memory, run-alone, env) that
//! [`Recipe::parse`] ignores and `main_modules::model_profile` reads.

use super::Recipe;

/// `(id, yaml)` for every built-in recipe. The id is `family/stem`, like the index's.
pub const BUILTIN_YAML: &[(&str, &str)] = &[
    (
        "deepseek/deepseek-v4.1-flash-next",
        include_str!("builtin/deepseek-v4.1-flash-next.yaml"),
    ),
    // The all-models matrix configurations, with each model pinned to its tuned kernel
    // target and carrying the environment its measured numbers need.
    (
        "qwen3.8/qwen3.8-27b-optimized-local",
        include_str!("builtin/qwen3.8-27b-optimized-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-27b-dflash2-v14-safe-local",
        include_str!("builtin/qwen3.8-27b-dflash2-safe-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-27b-dflash2-v15-safe-local",
        include_str!("builtin/qwen3.8-27b-dflash2-v15-safe-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-27b-dflash2-v133-local",
        include_str!("builtin/qwen3.8-27b-dflash2-v133-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-offload-local",
        include_str!("builtin/qwen3.8-flash-next-offload-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-prefill4k-champion",
        include_str!("builtin/qwen3.8-flash-next-prefill4k-champion.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-native-mtp-safe-local",
        include_str!("builtin/qwen3.8-flash-next-native-mtp-safe-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local",
        include_str!("builtin/qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-v133-local",
        include_str!("builtin/qwen3.8-flash-next-v133-local.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-qtip-4bpw-v133-local",
        include_str!("builtin/qwen3.8-flash-next-qtip-4bpw-v133-local.yaml"),
    ),
    (
        "qwen4/qwen4-35b-a3b-qtip-dspark16-local",
        include_str!("builtin/qwen4-35b-a3b-qtip-dspark16-local.yaml"),
    ),
    (
        "qwen4/qwen4-35b-a3b-qtip-4bpw-dspark16-local",
        include_str!("builtin/qwen4-35b-a3b-qtip-4bpw-dspark16-local.yaml"),
    ),
    (
        "qwen4/qwen4-35b-a3b-qtip-5bpw-dspark16-local",
        include_str!("builtin/qwen4-35b-a3b-qtip-5bpw-dspark16-local.yaml"),
    ),
    (
        "qwen4/qwen4-35b-a3b-qtip-5bpw-bf16dense-local",
        include_str!("builtin/qwen4-35b-a3b-qtip-5bpw-bf16dense-local.yaml"),
    ),
    (
        "qwen4/qwen4-35b-a3b-same-weights-int8-dspark16-local",
        include_str!("builtin/qwen4-35b-a3b-same-weights-int8-dspark16-local.yaml"),
    ),
    (
        "glm5.3/glm-5.3-flash-exl3-local",
        include_str!("builtin/glm-5.3-flash-exl3-local.yaml"),
    ),
    (
        "glm5.3/glm-5.3-flash-exl3-dflash2-local",
        include_str!("builtin/glm-5.3-flash-exl3-dflash2-local.yaml"),
    ),
    (
        "glm5.3/glm-5.3-flash-fq4-local",
        include_str!("builtin/glm-5.3-flash-fq4-local.yaml"),
    ),
    (
        "glm5.3/glm-5.3-flash-fq4-dflash2-local",
        include_str!("builtin/glm-5.3-flash-fq4-dflash2-local.yaml"),
    ),
    (
        "glm5.3/glm-5.3-exlr8-tp4-rtxpro6000",
        include_str!("builtin/glm-5.3-exlr8-tp4-rtxpro6000.yaml"),
    ),
    (
        "qwen3.6/aeon-q36-27b-full-local",
        include_str!("builtin/aeon-q36-27b-full-local.yaml"),
    ),
    (
        "muse/muse-glimmer-1.5-30b-dflash2-local",
        include_str!("builtin/muse-glimmer-1.5-30b-dflash2-local.yaml"),
    ),
    // Single-Spark (128 GiB GB10 UMA) lossless tANS-BF16 / tANS-FP8 / hybrid-spine profiles.
    (
        "qwen4/qwen4-35b-a3b-tans-bf16-single-spark",
        include_str!("builtin/qwen4-35b-a3b-tans-bf16-single-spark.yaml"),
    ),
    (
        "muse/muse-glimmer-1.5-30b-tans-bf16-single-spark",
        include_str!("builtin/muse-glimmer-1.5-30b-tans-bf16-single-spark.yaml"),
    ),
    (
        "qwen3.8/qwen3.8-flash-next-tans-fp8-single-spark",
        include_str!("builtin/qwen3.8-flash-next-tans-fp8-single-spark.yaml"),
    ),
    (
        "deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark",
        include_str!("builtin/deepseek-v4.1-qtip-apex-tans-spine-single-spark.yaml"),
    ),
    // DeepSeek's own shards, unconverted: experts that do not fit are read from NVMe.
    (
        "deepseek/deepseek-v4.1-flash-1214-single-spark",
        include_str!("builtin/deepseek-v4.1-flash-1214-single-spark.yaml"),
    ),
];

/// Every built-in recipe, parsed. A built-in that fails to parse is a build defect and is
/// caught by the tests below, so it is skipped with an error log rather than taking the
/// Library down.
pub fn recipes() -> Vec<Recipe> {
    BUILTIN_YAML
        .iter()
        .filter_map(|(id, text)| match Recipe::parse(*id, text) {
            Ok(mut r) => {
                r.built_in = true;
                Some(r)
            }
            Err(e) => {
                tracing::error!("built-in recipe {id} does not parse: {e:#}");
                None
            }
        })
        .collect()
}

/// `fetched` plus every built-in whose id it does not already carry.
pub fn with_builtins(fetched: &[Recipe]) -> Vec<Recipe> {
    with_builtins_for(fetched, |_| true)
}

/// Map a built-in YAML filename stem (e.g. `"deepseek-v4.1-flash-next"` or
/// `"qwen3.8-27b-dflash2-safe-local"`) to its canonical `family/stem` id in
/// [`BUILTIN_YAML`].
pub(super) fn canonical_id_for_builtin_stem(stem: &str) -> Option<&'static str> {
    if stem == "qwen3.8-27b-dflash2-safe-local" {
        return Some("qwen3.8/qwen3.8-27b-dflash2-v14-safe-local");
    }
    BUILTIN_YAML
        .iter()
        .map(|(id, _)| *id)
        .find(|id| id.rsplit('/').next() == Some(stem))
}

/// Map a canonical built-in recipe id (e.g. `"deepseek/deepseek-v4.1-flash-next"`
/// or `"qwen3.8/qwen3.8-27b-dflash2-v14-safe-local"`) to its filename stem
/// under `crates/spark-server/src/recipe/builtin/`.
pub(super) fn builtin_stem_for_id(id: &str) -> Option<&'static str> {
    if id == "qwen3.8/qwen3.8-27b-dflash2-v14-safe-local" {
        return Some("qwen3.8-27b-dflash2-safe-local");
    }
    BUILTIN_YAML
        .iter()
        .map(|(builtin_id, _)| *builtin_id)
        .find(|builtin_id| *builtin_id == id)
        .and_then(|builtin_id| builtin_id.rsplit('/').next())
}

/// [`with_builtins`], restricted to built-ins whose `model` passes `present` — the Library
/// adds one only when its checkpoint is on disk.
pub fn with_builtins_for(fetched: &[Recipe], present: impl Fn(&str) -> bool) -> Vec<Recipe> {
    let mut all = fetched.to_vec();
    for b in recipes() {
        let existing_pos = all.iter().position(|r| {
            r.id == b.id || canonical_id_for_builtin_stem(&r.id) == Some(b.id.as_str())
        });
        if let Some(pos) = existing_pos {
            // If the fetched copy matches the compiled-in YAML identically
            // (ignoring `built_in` and legacy stem-only ids), preserve the
            // built-in identity so sealed `atlas.env` profiles remain intact.
            let mut normalized = all[pos].clone();
            normalized.id = b.id.clone();
            normalized.built_in = true;
            if normalized == b {
                all[pos] = b;
            }
        } else if present(&b.model) {
            all.push(b);
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_parses_and_is_atlas() {
        let all = recipes();
        assert_eq!(
            all.len(),
            BUILTIN_YAML.len(),
            "a built-in recipe failed to parse"
        );
        for r in &all {
            assert!(r.is_atlas(), "{} must be runtime: atlas", r.id);
            assert_eq!(
                r.defaults.get("host").map(String::as_str),
                Some("127.0.0.1"),
                "{} must default to localhost bind",
                r.id
            );
        }
    }

    #[test]
    fn deepseek_v41_builds_a_valid_serve_command() {
        let r = recipes()
            .into_iter()
            .find(|r| r.id == "deepseek/deepseek-v4.1-flash-next")
            .unwrap();
        assert_eq!(r.model, "DeepSeek-V4.1-Flash-Next-DGX-Spark-512K");
        let args = r
            .serve_args(&Default::default())
            .expect("argv must pass clap and validation");
        assert_eq!(args.max_seq_len, 8192);
        assert_eq!(args.max_batch_size, 1);
    }

    /// Every built-in renders a command line clap accepts, and the two qwen3_5/5120
    /// checkpoints (which the auto-pick would both put on qwen3.6-27b) are pinned to their
    /// own targets.
    #[test]
    fn every_builtin_builds_a_valid_serve_command_with_its_kernel_target() {
        let want = [
            ("optimized-qwen", Some("qwen3.8-27b")),
            (
                "Qwen3.8-Flash-Next-NVFP4-Offload",
                Some("qwen3.8-flash-next"),
            ),
            (
                "Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid",
                Some("qwen3.8-flash-next"),
            ),
            ("Qwen3.8-Flash-Next-QTIP-4bpw", Some("qwen3.8-flash-next")),
            ("Qwen4-35B-A3B-NVFP4-Hybrid", Some("qwen4-35b-a3b")),
            ("Qwen4-35B-A3B-QTIP-4bpw-LDLQ", Some("qwen4-35b-a3b")),
            ("Qwen4-35B-A3B-QTIP-5bpw", Some("qwen4-35b-a3b")),
            ("AEON-Q36-27B-Full", Some("qwen3.6-27b")),
            ("GLM-5.3-Flash-exl3-2.05bpw", None),
            ("GLM-5.3-Flash-FQ4", None),
        ];
        let all = recipes();
        for (model, target) in want {
            let r = all
                .iter()
                .find(|r| r.model == model)
                .unwrap_or_else(|| panic!("{model}"));
            let args = r
                .serve_args(&Default::default())
                .unwrap_or_else(|e| panic!("{model}: {e:#}"));
            assert_eq!(args.kernel_target.as_deref(), target, "{model}");
        }
    }

    #[test]
    fn safe_qwen38_profiles_pin_checkpoint_geometry_and_bounded_copies() {
        let all = recipes();
        let dflash = all
            .iter()
            .find(|r| r.id == "qwen3.8/qwen3.8-27b-dflash2-v14-safe-local")
            .expect("official DFlash2 profile");
        let dflash_args = dflash
            .serve_args(&Default::default())
            .expect("valid DFlash2 argv");
        assert_eq!(dflash.model, "q27-nvidia-nvfp4");
        assert!(dflash_args.dflash);
        assert_eq!(
            dflash_args.draft_model.as_deref(),
            Some("/models/drafter-dflash2-incoai")
        );
        assert_eq!(dflash_args.dflash_gamma, Some(7));
        assert_eq!(dflash_args.dflash_window_size, 4096);
        assert_eq!(dflash_args.dflash_quantization, "nvfp4");
        assert_eq!(dflash_args.dflash_draft_sample_method, "greedy");
        assert_eq!(dflash_args.dflash_method, "flat");
        let dflash_profile = crate::main_modules::model_profile::profile_for_recipe(dflash)
            .expect("valid built-in profile")
            .expect("exact DFlash2 launch profile");
        crate::cli::validate_dflash_runtime_environment_with(&dflash_args, |name| {
            dflash_profile.env.get(name).cloned()
        })
        .expect("the exact built-in DFlash2 environment is release-flat");
        let inherited_error =
            crate::cli::validate_dflash_runtime_environment_with(&dflash_args, |name| {
                (name == "ATLAS_DFLASH_BRANCH")
                    .then(|| "1".to_string())
                    .or_else(|| dflash_profile.env.get(name).cloned())
            })
            .expect_err(
                "an inherited branch override must defeat neither recipe nor TUI admission",
            );
        assert!(inherited_error.contains("ATLAS_DFLASH_BRANCH"));
        assert_eq!(
            dflash_profile
                .env
                .get("ATLAS_DFLASH_METHOD")
                .map(String::as_str),
            Some("flat")
        );
        assert!(
            dflash_profile
                .env
                .keys()
                .all(|key| !key.starts_with("ATLAS_DDTREE_")),
            "the flat release profile must not carry an apparent DDTree control surface"
        );

        let mtp = all
            .iter()
            .find(|r| r.id == "qwen3.8/qwen3.8-flash-next-native-mtp-safe-local")
            .expect("safe native-MTP profile");
        let mtp_args = mtp
            .serve_args(&Default::default())
            .expect("valid native-MTP argv");
        assert!(mtp_args.speculative);
        assert_eq!(
            mtp_args.mtp_from_path.as_deref(),
            Some(std::path::Path::new(
                "/models/Qwen3.8-Flash-Next-Inferact-MTP"
            ))
        );
        assert_eq!(mtp_args.num_drafts, 4);
        assert_eq!(
            mtp_args.mtp_vocab, 0,
            "native MTP qualification must use full vocab"
        );
        let mtp_profile = crate::main_modules::model_profile::profile_for_recipe(mtp)
            .expect("valid built-in profile")
            .expect("exact native-MTP launch profile");
        let cache = "ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE";
        let reserve = "ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE_RESERVE_GB";
        let ple_timeout = "ATLAS_QWEN4_PLE_IO_TIMEOUT_MS";
        assert_eq!(mtp_profile.env.get(cache).map(String::as_str), Some("0"));
        assert!(
            !mtp_profile.env.contains_key(reserve),
            "a disabled resident cache must not advertise a reserve-based safety contract"
        );
        assert_eq!(
            mtp_profile.env.get(ple_timeout).map(String::as_str),
            Some("30000")
        );
        assert!(
            !dflash_profile.env.contains_key(reserve),
            "the MoE cache reserve must not leak into dense DFlash2"
        );
        let reserve_count = all
            .iter()
            .filter(|recipe| {
                crate::main_modules::model_profile::profile_for_recipe(recipe)
                    .expect("valid built-in profile")
                    .is_some_and(|profile| profile.env.contains_key(reserve))
            })
            .count();
        // Under environment_policy sealed-v1 every built-in lists the reserve in
        // `forbidden_env` (model_profile_sealed_tests refuses it for both
        // Flash-Next profiles); none advertises it in `env`.
        assert_eq!(reserve_count, 0, "no built-in advertises the reserve");

        for recipe in [dflash, mtp] {
            let profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
                .expect("valid built-in profile")
                .expect("exact built-in launch profile");
            assert_eq!(
                profile
                    .env
                    .get("ATLAS_BOUNDED_HOST_COPY")
                    .map(String::as_str),
                Some("1"),
                "{}",
                recipe.id
            );
            assert_eq!(
                profile
                    .env
                    .get("ATLAS_H2D_LEGACY_DRAIN")
                    .map(String::as_str),
                Some("0"),
                "{}",
                recipe.id
            );
            assert_eq!(
                profile.env.get("ATLAS_DFLASH_ASYNC").map(String::as_str),
                Some("0"),
                "{}",
                recipe.id
            );
        }
    }

    #[test]
    fn release_dflash_profiles_build_only_the_nvfp4_lm_head() {
        let all = recipes();
        for id in [
            "qwen3.8/qwen3.8-27b-optimized-local",
            "qwen3.8/qwen3.8-27b-dflash2-v14-safe-local",
            "qwen3.8/qwen3.8-27b-dflash2-v15-safe-local",
        ] {
            let recipe = all
                .iter()
                .find(|recipe| recipe.id == id)
                .unwrap_or_else(|| panic!("missing built-in {id}"));
            let args = recipe
                .serve_args(&Default::default())
                .unwrap_or_else(|error| panic!("{id}: {error:#}"));
            let profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
                .unwrap_or_else(|error| panic!("invalid profile for {id}: {error:#}"))
                .unwrap_or_else(|| panic!("missing profile for {id}"));
            assert_eq!(
                profile
                    .env
                    .get("ATLAS_DFLASH_LM_HEAD_NVFP4")
                    .map(String::as_str),
                Some("1"),
                "{id}"
            );
            assert_eq!(
                profile
                    .env
                    .get("ATLAS_DFLASH_LM_HEAD_FP8")
                    .map(String::as_str),
                Some("0"),
                "{id}"
            );
            crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
                profile.env.get(name).cloned()
            })
            .unwrap_or_else(|error| panic!("{id}: {error}"));
        }
    }

    /// A published recipe with the same id wins; a different id is additive.
    #[test]
    fn a_fetched_recipe_with_the_same_id_replaces_the_builtin() {
        let mut fetched = recipes();
        fetched[0].description = "published upstream".into();
        let merged = with_builtins(&fetched);
        assert_eq!(merged.len(), fetched.len());
        assert_eq!(merged[0].description, "published upstream");
        // Control: with nothing fetched, the built-ins appear.
        assert_eq!(with_builtins(&[]).len(), BUILTIN_YAML.len());
        // And only for checkpoints that are present.
        assert!(with_builtins_for(&[], |_| false).is_empty());

        // Legacy stem-only cached/fetched copies of built-ins must deduplicate
        // and preserve `built_in = true` when identical to the shipped YAML.
        let mut legacy_fetched: Vec<Recipe> = recipes()
            .into_iter()
            .map(|mut r| {
                r.id = builtin_stem_for_id(&r.id)
                    .expect("every built-in has a filename stem")
                    .to_string();
                r.built_in = false;
                r
            })
            .collect();
        let merged_legacy = with_builtins(&legacy_fetched);
        assert_eq!(
            merged_legacy.len(),
            BUILTIN_YAML.len(),
            "stem-only fetched built-ins must not duplicate all 22 recipes"
        );
        assert!(
            merged_legacy
                .iter()
                .all(|r| r.built_in && r.id.contains('/'))
        );
        // If a remote copy actually differs, it stays non-built-in (never smuggling atlas.env).
        legacy_fetched[0].description = "remote edit".into();
        let merged_edited = with_builtins(&legacy_fetched);
        assert_eq!(merged_edited.len(), BUILTIN_YAML.len());
        assert!(!merged_edited[0].built_in);
    }

    #[test]
    fn qwen38_27b_v133_recipe_parses_with_certified_gb10_profile() {
        let all = recipes();
        let v133 = all
            .iter()
            .find(|r| r.id == "qwen3.8/qwen3.8-27b-dflash2-v133-local")
            .expect("Qwen3.8-27B v1.3.3 built-in");
        assert_eq!(v133.model, "Qwen3.8-27B-NVFP4");
        let args = v133
            .serve_args(&Default::default())
            .expect("valid Qwen3.8-27B v1.3.3 argv");
        assert_eq!(args.kernel_target.as_deref(), Some("qwen3.8-27b"));
        assert!(args.dflash);
        assert_eq!(args.dflash_gamma, Some(15));
        assert_eq!(args.max_seq_len, 155_648);
        assert_eq!(args.kv_pool_tokens, Some(196_608));
        assert_eq!(args.max_prefill_tokens, 4096);
        assert_eq!(args.prefill_chunk_with_active_decode, 2304);
        assert_eq!(args.decode_gap_target_ms, 1400);
        let profile = crate::main_modules::model_profile::profile_for_recipe(v133)
            .expect("valid built-in profile")
            .expect("exact Qwen3.8-27B v1.3.3 profile");
        crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
            profile.env.get(name).cloned()
        })
        .expect("Qwen3.8-27B v1.3.3 built-in env must pass release-flat DFlash rules");
        assert_eq!(
            profile
                .env
                .get("ATLAS_DFLASH_BATCHED_DRAFT_CAP")
                .map(String::as_str),
            Some("7")
        );
        assert_eq!(
            profile.env.get("ATLAS_PREFILL_ATTN_FI").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile.env.get("ATLAS_W4A4_DECODE_SK3").map(String::as_str),
            Some("0")
        );
    }

    #[test]
    fn qwen38_flash_next_v133_recipe_enables_1bit_lmhead_and_nvfp4_kv() {
        let all = recipes();
        let fn_v133 = all
            .iter()
            .find(|r| r.id == "qwen3.8/qwen3.8-flash-next-v133-local")
            .expect("Qwen3.8-Flash-Next v1.3.3 built-in");
        assert_eq!(fn_v133.model, "Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid");
        let args = fn_v133
            .serve_args(&Default::default())
            .expect("valid Qwen3.8-Flash-Next v1.3.3 argv");
        assert_eq!(args.kernel_target.as_deref(), Some("qwen3.8-flash-next"));
        assert!(args.speculative);
        assert_eq!(args.num_drafts, 4);
        assert_eq!(args.max_seq_len, 270_336);
        let profile = crate::main_modules::model_profile::profile_for_recipe(fn_v133)
            .expect("valid built-in profile")
            .expect("exact Qwen3.8-Flash-Next v1.3.3 profile");
        assert_eq!(
            profile
                .env
                .get("ATLAS_QWEN4_LMHEAD_1BIT_REFINE")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_QWEN4_GDN_H_FP16")
                .map(String::as_str),
            Some("1")
        );
    }

    #[test]
    fn qwen38_flash_next_qad5500_recipe_matches_env_mirror_and_strict_12g_floor() {
        let all = recipes();
        let id = "qwen3.8/qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local";
        let recipe = all
            .iter()
            .find(|r| r.id == id)
            .expect("Qwen3.8-Flash-Next QAD5500 built-in");
        assert_eq!(recipe.model, "Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid");

        let args = recipe
            .serve_args(&Default::default())
            .expect("valid QAD5500 argv");
        assert_eq!(args.kernel_target.as_deref(), Some("qwen3.8-flash-next"));
        assert_eq!(args.oom_guard_mb, 12_288);
        assert_eq!(args.max_seq_len, 270_336);
        assert_eq!(args.kv_pool_tokens, Some(270_336));
        assert_eq!(args.max_batch_size, 8);
        assert_eq!(args.ssm_cache_slots, 8);
        assert!(args.qwen4_qsa);
        assert!(args.speculative);
        assert_eq!(args.num_drafts, 4);
        assert_eq!(args.mtp_vocab, 0);

        let profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
            .expect("valid built-in profile")
            .expect("exact QAD5500 profile");
        assert_eq!(
            profile.env.get("ATLAS_MEM_FLOOR_MIB").map(String::as_str),
            Some("12288")
        );
        assert_eq!(
            profile.env.get("FLUX_MEM_FLOOR_MIB").map(String::as_str),
            Some("12288")
        );
        for forbidden in [
            "ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE",
            "FLUX_MEMAVAILABLE_FLOOR_OVERRIDE",
            "ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE_RESERVE_GB",
        ] {
            assert!(
                !profile.env.contains_key(forbidden),
                "published QAD5500 recipe must not set {forbidden}"
            );
        }
        for (key, expected) in [
            ("ATLAS_QWEN4_PREFILL_NATIVE", "1"),
            ("ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE", "0"),
            ("ATLAS_QWEN4_PREFILL_MHC_GATEPRE", "1"),
            (
                "ATLAS_QWEN4_PREFILL_MHC_FUSED",
                "inject,cross,combine,nostage,upmix,injgemm,postpre",
            ),
            ("ATLAS_QWEN4_LMHEAD_1BIT_REFINE", "0"),
            ("ATLAS_QWEN4_RELEASE_SPEC_UNUSED", "1"),
            ("ATLAS_QWEN4_RELEASE_UNUSED", "1"),
            ("ATLAS_QWEN4_RELEASE_BF16_QKVZ", "1"),
            ("ATLAS_FAST_LOAD_ROUTED_GROUPS", "1"),
            ("ATLAS_FAST_LOAD_ROUTED_GROUPS_EAGER", "1"),
            ("ATLAS_QWEN4_TARGET_LMHEAD_MODE", "fp8"),
            ("ATLAS_QWEN4_TEXT_ONLY", "0"),
            ("ATLAS_QWEN4_K5_BATCH_ATTN_QKV", "1"),
            ("ATLAS_MARCONI_EXACT", "1"),
            ("ATLAS_MARCONI_EXACT_ONLY", "1"),
            ("ATLAS_PREFILL_SRPT_SLO_ALIGN", "1"),
            ("ATLAS_QWEN4_BATCHED_VERIFY_GRAPH_NVFP4", "1"),
            ("ATLAS_QWEN4_QSA_NVFP4_GQA12", "1"),
        ] {
            assert_eq!(
                profile.env.get(key).map(String::as_str),
                Some(expected),
                "QAD5500 built-in YAML mismatch on {key}"
            );
        }

        // Strict key-for-key, value-for-value parity with recipes/*.env mirror.
        let env_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env");
        let raw = std::fs::read_to_string(&env_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", env_path.display()));
        let mut env_mirror = std::collections::BTreeMap::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (k, v) = trimmed
                .split_once('=')
                .unwrap_or_else(|| panic!("{}:{} missing '='", env_path.display(), idx + 1));
            let prev = env_mirror.insert(k.trim().to_string(), v.trim().to_string());
            assert!(
                prev.is_none(),
                "duplicate key {k} in {}",
                env_path.display()
            );
        }
        assert_eq!(
            env_mirror, profile.env,
            "recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env must match built-in YAML 1-to-1"
        );
    }

    #[test]
    fn glm53_fq4_dflash2_ngram_recipe_parses_with_hybrid_profile() {
        let all = recipes();
        let fq4 = all
            .iter()
            .find(|r| r.id == "glm5.3/glm-5.3-flash-fq4-dflash2-local")
            .expect("GLM-5.3-Flash-FQ4 DFlash2+Ngram built-in");
        assert_eq!(fq4.model, "GLM-5.3-Flash-FQ4");
        assert_eq!(fq4.quantization, "fq4-e8f16");
        let args = fq4
            .serve_args(&Default::default())
            .expect("valid GLM-5.3-Flash-FQ4 argv");
        assert!(args.dflash);
        assert!(args.ngram_speculative);
        assert_eq!(args.glm_dflash_max_drafts, Some(4));
        let profile = crate::main_modules::model_profile::profile_for_recipe(fq4)
            .expect("valid built-in profile")
            .expect("exact GLM-5.3-Flash-FQ4 profile");
        assert_eq!(
            profile
                .env
                .get("ATLAS_FQ4_RESIDENT_EXPERTS")
                .map(String::as_str),
            Some("288")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_GLM53_DFLASH2_BF16_MLP")
                .map(String::as_str),
            Some("nvfp4")
        );
    }

    #[test]
    fn glm53_exlr8_tp4_rtxpro6000_recipe_wires_fp8_p2p_and_host_kv_tier() {
        let all = recipes();
        let exlr8 = all
            .iter()
            .find(|r| r.id == "glm5.3/glm-5.3-exlr8-tp4-rtxpro6000")
            .expect("GLM-5.3 EXLR8 TP=4 RTX PRO 6000 built-in");
        assert_eq!(exlr8.model, "GLM-5.3-EXLR8-3.22bpw");
        assert_eq!(exlr8.min_nodes, 4);
        assert_eq!(exlr8.quantization, "exlr8-3.22bpw");
        assert_eq!(exlr8.kv_dtype, "fp8");

        let args = exlr8
            .serve_args(&Default::default())
            .expect("valid GLM-5.3 EXLR8 TP=4 argv");
        assert_eq!(args.tp_size, 4);
        assert_eq!(args.world_size, 4);
        assert_eq!(args.max_seq_len, 1_048_576);
        assert_eq!(args.effective_kv_cache_dtype(), "fp8");
        assert!(args.high_speed_swap);
        assert_eq!(args.kv_host_tier_gb, Some(256.0));

        let profile = crate::main_modules::model_profile::profile_for_recipe(exlr8)
            .expect("valid built-in profile")
            .expect("exact GLM-5.3 EXLR8 TP=4 profile");
        assert_eq!(
            profile.env.get("ATLAS_TP_FP8_WIRE").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile.env.get("ATLAS_TP_FP8_P2P").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_EXLR8_TARGET_BPW")
                .map(String::as_str),
            Some("3.22")
        );
        assert_eq!(
            profile.env.get("ATLAS_KV_HOST_TIER_GB").map(String::as_str),
            Some("256")
        );
    }

    #[test]
    fn muse_glimmer_15_30b_dflash2_recipe_parses_with_gb10_profile() {
        let all = recipes();
        let mg = all
            .iter()
            .find(|r| r.id == "muse/muse-glimmer-1.5-30b-dflash2-local")
            .expect("Muse-Glimmer-1.5-30B DFlash-2 built-in");
        assert_eq!(mg.model, "Muse-Glimmer-1.5-30B-NVFP4");
        assert_eq!(mg.kv_dtype, "bf16");
        let args = mg
            .serve_args(&Default::default())
            .expect("valid Muse-Glimmer-1.5-30B argv");
        assert_eq!(args.effective_kv_cache_dtype(), "bf16");
        assert_eq!(args.kernel_target.as_deref(), Some("muse-glimmer-1.5-30b"));
        assert!(args.dflash);
        assert_eq!(args.dflash_gamma, Some(15));
        assert_eq!(args.max_batch_size, 16);
        let profile = crate::main_modules::model_profile::profile_for_recipe(mg)
            .expect("valid built-in profile")
            .expect("exact Muse-Glimmer-1.5-30B profile");
        assert_eq!(profile.resident_gb, 34.0);
        assert!(
            !profile
                .env
                .contains_key("ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP"),
            "Muse Glimmer built-in recipe must not force unmodeled merged gate/up copies"
        );
        assert_eq!(
            profile.env.get("ATLAS_MEM_FLOOR_MIB").map(String::as_str),
            Some("6144")
        );
        assert_eq!(
            profile.env.get("FLUX_MEM_FLOOR_MIB").map(String::as_str),
            Some("6144")
        );
        crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
            profile.env.get(name).cloned()
        })
        .expect("Muse-Glimmer-1.5-30B built-in env must pass release-flat DFlash rules");
        assert_eq!(
            profile.env.get("ATLAS_CUBLAS_GEMM").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_27B_PROJ_CUBLASLT_NVFP4")
                .map(String::as_str),
            Some("0")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_MULTISEQ_PROJ_CUBLASLT_NVFP4")
                .map(String::as_str),
            Some("0")
        );
        assert_eq!(
            profile.env.get("ATLAS_THINK_SPEC").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_SM120_COALESCED_M16")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_FFN_KGAMMA_CUBLASLT_MIN_M")
                .map(String::as_str),
            Some("17")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_DFLASH_BATCHED_DRAFT_CAP")
                .map(String::as_str),
            Some("7")
        );
        assert_eq!(
            profile.env.get("ATLAS_ATTN_PROJ_TC").map(String::as_str),
            Some("1")
        );
        // Both official and uncensored checkpoints resolve to the muse_glimmer profile.
        let by_dir = crate::main_modules::model_profile::profile_for(
            Some("/models/Muse-Glimmer-1.5-30B-NVFP4"),
            "muse_glimmer",
        )
        .unwrap()
        .expect("official directory match");
        assert_eq!(by_dir.recipe_id, "muse/muse-glimmer-1.5-30b-dflash2-local");
        let by_type = crate::main_modules::model_profile::profile_for(
            Some("/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4"),
            "muse_glimmer",
        )
        .unwrap()
        .expect("model_type fallback match");
        assert_eq!(by_type.recipe_id, "muse/muse-glimmer-1.5-30b-dflash2-local");
    }

    #[test]
    fn every_builtin_recipe_with_slot_mxfp8_declares_required_w4a8_prerequisites() {
        for r in recipes() {
            let Some(profile) = crate::main_modules::model_profile::profile_for_recipe(&r)
                .expect("valid built-in profile")
            else {
                continue;
            };
            let env = &profile.env;
            if env
                .get("ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8")
                .map(String::as_str)
                == Some("1")
            {
                assert_eq!(
                    env.get("ATLAS_QWEN4_PREFILL_MOE_W4A8").map(String::as_str),
                    Some("1"),
                    "built-in recipe '{}' enables SLOT_MXFP8 without ATLAS_QWEN4_PREFILL_MOE_W4A8=1",
                    r.id
                );
                assert!(
                    matches!(
                        env.get("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE")
                            .map(String::as_str),
                        Some("2" | "7")
                    ),
                    "built-in recipe '{}' enables SLOT_MXFP8 without W4A8_WIDE=2|7",
                    r.id
                );
                let compact_v2: usize = env
                    .get("ATLAS_QWEN4_PREFILL_MOE_COMPACT_V2")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                assert!(
                    compact_v2 > 0,
                    "built-in recipe '{}' enables SLOT_MXFP8 without COMPACT_V2>0",
                    r.id
                );
            }
        }
    }

    #[test]
    fn high_memory_builtin_recipes_declare_memory_watch_floors() {
        let all = recipes();
        for (id, expected_mib, check_flux_key) in [
            ("deepseek/deepseek-v4.1-flash-next", "4096", true),
            ("glm5.3/glm-5.3-flash-fq4-local", "4096", true),
            ("glm5.3/glm-5.3-flash-exl3-local", "4096", true),
            ("glm5.3/glm-5.3-flash-exl3-dflash2-local", "4096", true),
            ("qwen3.8/qwen3.8-flash-next-offload-local", "6144", true),
            (
                "qwen3.8/qwen3.8-flash-next-native-mtp-safe-local",
                "6144",
                false,
            ),
        ] {
            let recipe = all
                .iter()
                .find(|r| r.id == id)
                .unwrap_or_else(|| panic!("missing built-in {id}"));
            let profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
                .unwrap_or_else(|e| panic!("{id}: {e:#}"))
                .unwrap_or_else(|| panic!("{id}: missing atlas profile"));
            assert_eq!(
                profile.env.get("ATLAS_MEM_FLOOR_MIB").map(String::as_str),
                Some(expected_mib),
                "{id} missing ATLAS_MEM_FLOOR_MIB"
            );
            if check_flux_key {
                assert_eq!(
                    profile.env.get("FLUX_MEM_FLOOR_MIB").map(String::as_str),
                    Some(expected_mib),
                    "{id} missing FLUX_MEM_FLOOR_MIB"
                );
            }
        }

        let glm_fq4 = all
            .iter()
            .find(|r| r.id == "glm5.3/glm-5.3-flash-fq4-local")
            .expect("glm-5.3-flash-fq4-local");
        let glm_profile = crate::main_modules::model_profile::profile_for_recipe(glm_fq4)
            .expect("valid profile")
            .expect("atlas profile");
        assert_eq!(
            glm_profile
                .env
                .get("ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE")
                .map(String::as_str),
            Some("1")
        );
    }

    #[test]
    fn single_spark_lossless_and_hybrid_builtin_recipes_parse_validate_and_stay_portable() {
        let all = recipes();
        let expected = [
            (
                "qwen4/qwen4-35b-a3b-tans-bf16-single-spark",
                "Qwen4-35B-A3B-BF16",
                "qwen4_exp",
                Some("qwen4-35b-a3b"),
                48.0,
                12.0,
                false,
                true,
                false,
            ),
            (
                "muse/muse-glimmer-1.5-30b-tans-bf16-single-spark",
                "Muse-Glimmer-1.5-30B-BF16",
                "muse_glimmer",
                Some("muse-glimmer-1.5-30b"),
                42.0,
                10.0,
                false,
                true,
                false,
            ),
            (
                "qwen3.8/qwen3.8-flash-next-tans-fp8-single-spark",
                "Qwen3.8-Flash-Next-FP8",
                "qwen4_exp",
                Some("qwen3.8-flash-next"),
                104.0,
                8.0,
                true,
                false,
                true,
            ),
            (
                "deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark",
                "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3",
                "deepseek_v41",
                None,
                84.0,
                16.0,
                true,
                false,
                false,
            ),
        ];

        for (
            id,
            model,
            model_type,
            kernel_target,
            resident_gb,
            headroom_gb,
            run_alone,
            expects_dflash,
            expects_tans_fp8,
        ) in expected
        {
            let (_, raw_yaml) = BUILTIN_YAML
                .iter()
                .find(|(bid, _)| *bid == id)
                .unwrap_or_else(|| panic!("missing {id} in BUILTIN_YAML"));
            assert!(
                !raw_yaml.contains("/home/") && !raw_yaml.contains("/Users/"),
                "built-in recipe {id} must not hardcode host user paths"
            );

            let recipe = all
                .iter()
                .find(|r| r.id == id)
                .unwrap_or_else(|| panic!("missing parsed built-in {id}"));
            assert_eq!(recipe.version, "2", "{id}");
            assert_eq!(recipe.model, model, "{id}");
            assert_eq!(recipe.min_nodes, 1, "{id} must be single-node");

            let args = recipe
                .serve_args(&Default::default())
                .unwrap_or_else(|e| panic!("{id} serve_args failed: {e:#}"));
            assert_eq!(args.kernel_target.as_deref(), kernel_target, "{id}");
            assert_eq!(args.dflash, expects_dflash, "{id}");

            let profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
                .unwrap_or_else(|e| panic!("{id} invalid profile: {e:#}"))
                .unwrap_or_else(|| panic!("{id} missing atlas profile"));
            assert_eq!(profile.model_type, model_type, "{id}");
            assert_eq!(profile.resident_gb, resident_gb, "{id}");
            assert_eq!(profile.headroom_gb, headroom_gb, "{id}");
            assert_eq!(profile.run_alone, run_alone, "{id}");
            assert_eq!(
                profile.env.get("ATLAS_TANS_BF16_DENSE").map(String::as_str),
                Some("1"),
                "{id} must enable ATLAS_TANS_BF16_DENSE"
            );
            assert_eq!(
                profile
                    .env
                    .get("ATLAS_TANS_FP8_WEIGHTS")
                    .map(String::as_str),
                expects_tans_fp8.then_some("1"),
                "{id} ATLAS_TANS_FP8_WEIGHTS mismatch"
            );

            if expects_dflash {
                crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
                    profile.env.get(name).cloned()
                })
                .unwrap_or_else(|e| panic!("{id} DFlash env validation failed: {e}"));
            }
        }

        // Exact directory lookup resolves the single-Spark DeepSeek QTIP-APEX tANS-spine profile,
        // while model_type fallback stays pinned to the canonical DeepSeek-V4.1 profile.
        let by_dir = crate::main_modules::model_profile::profile_for(
            Some("/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"),
            "deepseek_v41",
        )
        .expect("valid profiles")
        .expect("exact QTIP-APEX directory match");
        assert_eq!(
            by_dir.recipe_id,
            "deepseek/deepseek-v4.1-qtip-apex-tans-spine-single-spark"
        );
        let fallback_ds =
            crate::main_modules::model_profile::profile_for_model_type("deepseek_v41")
                .expect("valid profiles")
                .expect("canonical deepseek_v41 fallback preserved");
        assert_eq!(fallback_ds.recipe_id, "deepseek/deepseek-v4.1-flash-next");
    }

    #[test]
    fn qwen4_35b_same_weights_int8_dspark16_recipe_parses_validates_and_preserves_defaults() {
        let id = "qwen4/qwen4-35b-a3b-same-weights-int8-dspark16-local";
        let (_, raw_yaml) = BUILTIN_YAML
            .iter()
            .find(|(bid, _)| *bid == id)
            .expect("missing qwen4 same-weights-int8 built-in YAML");
        assert!(
            !raw_yaml.contains("/home/") && !raw_yaml.contains("/Users/"),
            "built-in recipe {id} must not hardcode host user paths"
        );
        assert!(
            raw_yaml.to_ascii_lowercase().contains("slower than"),
            "built-in recipe {id} must note the v1.3.3 speed trade-off"
        );
        assert!(
            !raw_yaml.to_ascii_lowercase().contains("exact same-weights"),
            "built-in recipe {id} must not use 'exact same-weights' wording"
        );

        let all = recipes();
        let recipe = all
            .iter()
            .find(|r| r.id == id)
            .expect("parsed qwen4 same-weights-int8 built-in");
        assert_eq!(recipe.version, "2");
        assert_eq!(recipe.model, "Qwen4-35B-A3B-NVFP4-Hybrid");
        assert_eq!(recipe.quantization, "nvfp4-bf16dense-int8lmhead");
        assert_eq!(recipe.kv_dtype, "bf16");

        let args = recipe
            .serve_args(&Default::default())
            .expect("valid qwen4 same-weights-int8 serve_args");
        assert_eq!(
            args.model_name.as_deref(),
            Some("Qwen4-35B-A3B-NVFP4-Hybrid")
        );
        assert_eq!(args.kernel_target.as_deref(), Some("qwen4-35b-a3b"));
        assert_eq!(args.max_seq_len, 270_336);
        assert_eq!(args.kv_pool_tokens, Some(270_336));
        assert_eq!(args.oom_guard_mb, 12_288);
        assert!(args.qwen4_qsa);
        assert!(args.dflash);
        assert_eq!(
            args.draft_model.as_deref(),
            Some("/models/Qwen4-35B-A3B-DSpark16")
        );
        assert_eq!(args.dflash_gamma, Some(15));
        assert_eq!(args.dflash_quantization, "nvfp4");
        assert_eq!(args.mtp_vocab, 0);

        let profile = crate::main_modules::model_profile::profile_for_recipe(recipe)
            .expect("valid built-in profile")
            .expect("qwen4 same-weights-int8 profile");
        assert_eq!(profile.recipe_id, id);
        assert_eq!(profile.model_type, "qwen4_exp");
        assert_eq!(
            profile.env.len(),
            227,
            "must carry all 225 ATLAS_* keys (omitting only MODELS_DIR, LMHEAD_HOT_VOCAB_FILE, FAST_START) + 2 FLUX_* keys"
        );
        for omitted in [
            "ATLAS_MODELS_DIR",
            "ATLAS_QWEN4_LMHEAD_HOT_VOCAB_FILE",
            "ATLAS_FAST_START",
        ] {
            assert!(
                !profile.env.contains_key(omitted),
                "recipe must omit {omitted}"
            );
        }
        assert_eq!(
            profile.env.get("ATLAS_MEM_FLOOR_MIB").map(String::as_str),
            Some("12288")
        );
        assert_eq!(
            profile.env.get("FLUX_MEM_FLOOR_MIB").map(String::as_str),
            Some("12288")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_QWEN4_DENSE_NATIVE")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_LM_HEAD_INT8_BLOCK32")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_QWEN4_TARGET_LMHEAD_MODE")
                .map(String::as_str),
            Some("bf16")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_MTP_LASTK_PREFILL")
                .map(String::as_str),
            Some("0")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_QWEN4_GDN_H_FP16")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            profile
                .env
                .get("ATLAS_QWEN4_MTP_VOCAB_PRUNE")
                .map(String::as_str),
            Some("0")
        );
        assert_eq!(
            profile
                .env
                .get("FLUX_QWEN4_MTP_VOCAB_PRUNE")
                .map(String::as_str),
            Some("0")
        );
        assert!(
            !profile.env.contains_key("ATLAS_QWEN4_QTIP_MOE_DIR"),
            "same-weights recipe must not set a QTIP decode sidecar"
        );
        crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
            profile.env.get(name).cloned()
        })
        .expect("qwen4 same-weights-int8 env must satisfy release-flat DFlash rules");

        // Adding this opt-in recipe must not alter the existing default directory lookup.
        let by_dir = crate::main_modules::model_profile::profile_for(
            Some("/models/Qwen4-35B-A3B-NVFP4-Hybrid"),
            "qwen4_exp",
        )
        .expect("valid profiles")
        .expect("existing default directory match");
        assert_eq!(by_dir.recipe_id, "qwen4/qwen4-35b-a3b-qtip-dspark16-local");
    }

    #[test]
    fn every_builtin_recipe_with_prefill_native_avoids_fused_4bit_hc_prep_unless_allowlisted() {
        const ALLOWLIST: &[(&str, &str)] = &[(
            "qwen3.8/qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local",
            "v1.3.7/v1.3.8 keeps Flash-Next QAD5500 HC prefill in 4-bit to match measured runs; PREP=0 is tracked for a future release",
        )];

        let mut seen_allowlisted = std::collections::BTreeSet::new();
        let mut saw_qtip_dspark16 = false;

        for r in recipes() {
            let Some(profile) = crate::main_modules::model_profile::profile_for_recipe(&r)
                .expect("valid built-in profile")
            else {
                continue;
            };
            let env = &profile.env;
            let prefill_native = env.get("ATLAS_QWEN4_PREFILL_NATIVE").map(String::as_str);
            let hc_fused_prep = env
                .get("ATLAS_QWEN4_PREFILL_HC_FUSED_PREP")
                .map(String::as_str);

            if prefill_native == Some("1") && hc_fused_prep == Some("1") {
                let entry = ALLOWLIST.iter().find(|(id, _)| *id == r.id);
                assert!(
                    entry.is_some_and(|(_, reason)| !reason.is_empty()),
                    "built-in recipe '{}' sets ATLAS_QWEN4_PREFILL_NATIVE=1 together with \
                     ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=1 (silently keeping HC prefill in 4-bit); \
                     set ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=0 or explicitly allow-list with a reason",
                    r.id
                );
                seen_allowlisted.insert(r.id.clone());
            }

            if r.id == "qwen4/qwen4-35b-a3b-qtip-dspark16-local" {
                saw_qtip_dspark16 = true;
                assert_eq!(
                    prefill_native,
                    Some("1"),
                    "qwen4-35b-a3b-qtip-dspark16-local must set ATLAS_QWEN4_PREFILL_NATIVE=1"
                );
                assert_eq!(
                    hc_fused_prep,
                    Some("0"),
                    "qwen4-35b-a3b-qtip-dspark16-local must set ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=0"
                );
            }
        }

        assert!(
            saw_qtip_dspark16,
            "missing qwen4/qwen4-35b-a3b-qtip-dspark16-local"
        );
        let expected_allowlisted: std::collections::BTreeSet<String> =
            ALLOWLIST.iter().map(|(id, _)| (*id).to_string()).collect();
        assert_eq!(
            seen_allowlisted, expected_allowlisted,
            "PREFILL_NATIVE + HC_FUSED_PREP allow-list must stay exact with no stale entries"
        );
    }
}
