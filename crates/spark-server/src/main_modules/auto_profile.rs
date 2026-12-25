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
use std::sync::OnceLock;

/// Environment variable controlling whether auto-tuned runtime defaults apply.
pub(crate) const AUTO_PROFILE_ENV: &str = "ATLAS_AUTO_PROFILE";

/// Minimum SM architecture (major * 10 + minor) for Blackwell GPUs (SM120 / SM121).
pub(crate) const BLACKWELL_MIN_SM_ARCH: u32 = 120;

/// Proven zero-config base defaults for Qwen4 / Flash-Next on Blackwell (`sm_arch >= 120`).
/// Safe across NVFP4, QTIP, FP8, and all built-in recipes.
const QWEN4_BLACKWELL_DEFAULTS: &[(&str, &str)] = &[
    ("FLUX_MEM_FLOOR_MIB", "6144"),
    ("ATLAS_MEM_FLOOR_MIB", "6144"),
    ("ATLAS_UNIFIED_MOE_LAYOUT", "1"),
    ("ATLAS_MOE_T_LANES", "1"),
    ("ATLAS_QWEN4_PLE_IO_TIMEOUT_MS", "30000"),
    ("ATLAS_MARCONI_EXACT", "1"),
    ("ATLAS_QWEN4_GDN_H_FP16", "1"),
    ("ATLAS_W4A16_GEMV_RT2", "1"),
    ("ATLAS_QWEN4_HC_GEMV_V2", "1"),
    ("ATLAS_QWEN4_PREFILL_ATTN_FLASH", "2"),
];

/// Additional W4A4 prefill defaults applied for Qwen4 / Flash-Next on Blackwell
/// ONLY when the caller/recipe has already enabled its hard compact-W4A8
/// prerequisites (`COMPACT=1`, `COMPACT_T=1`, `COMPACT_K32=1`, `COMPACT_V2>0`,
/// `W4A8=1`, `W4A8_WIDE=7`) without conflicting selectors. Applying W4A4
/// without those prerequisites fails Layer-0 validation (e.g. on QTIP MoE
/// checkpoints, `W4A8_WIDE=2` recipes, or zero-flag `flux-cli switch`).
const QWEN4_BLACKWELL_W4A4_DEFAULTS: &[(&str, &str)] = &[
    ("ATLAS_QWEN4_PREFILL_MOE_W4A4", "1"),
    ("ATLAS_QWEN4_PREFILL_SHARED_W4A4", "1"),
    ("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS", "2,2"),
];

fn env_is_enabled_one(env: &BTreeMap<String, String>, key: &str) -> bool {
    env.get(key)
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"))
}

fn qwen4_w4a4_prerequisites_met(existing_env: &BTreeMap<String, String>) -> bool {
    let compact_v2_ok = existing_env
        .get("ATLAS_QWEN4_PREFILL_MOE_COMPACT_V2")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .is_some_and(|n| n > 0);
    let wide_is_7 = existing_env
        .get("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE")
        .is_some_and(|v| v.trim() == "7");
    let no_conflicts = !env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_V28_M64")
        && !env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_V29_M256")
        && !env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_V30_2CTA")
        && existing_env
            .get("ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8")
            .is_none_or(|v| v.trim() != "2");
    env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_COMPACT")
        && env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_COMPACT_T")
        && env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_COMPACT_K32")
        && compact_v2_ok
        && env_is_enabled_one(existing_env, "ATLAS_QWEN4_PREFILL_MOE_W4A8")
        && wide_is_7
        && no_conflicts
}

/// Proven zero-config defaults for Muse Glimmer 1.5 30B NVFP4 (+ DFlash-2) on
/// Blackwell (`sm_arch >= 120`). Unlocks cuBLAS BF16 dynamic-conv projection,
/// SM120 coalesced M=16 single-stream verify, and batched K=8 (gamma=7)
/// cuBLASLt NVFP4 verify CUDA graphs scaling C=1..16 without manual env vars.
const MUSE_GLIMMER_BLACKWELL_DEFAULTS: &[(&str, &str)] = &[
    ("FLUX_MEM_FLOOR_MIB", "6144"),
    ("ATLAS_MEM_FLOOR_MIB", "6144"),
    ("ATLAS_BOUNDED_HOST_COPY", "1"),
    ("ATLAS_H2D_LEGACY_DRAIN", "0"),
    ("ATLAS_DFLASH_METHOD", "flat"),
    ("ATLAS_DFLASH_CTX_WINDOW", "2048"),
    ("ATLAS_DFLASH_DRAFT_CAP", "15"),
    ("ATLAS_DFLASH_BATCHED_DRAFT_CAP", "7"),
    ("ATLAS_DFLASH2_WIDTH_16", "1"),
    ("ATLAS_DFLASH2_ADAPTIVE_GAMMA", "0"),
    ("ATLAS_DFLASH_ASYNC", "0"),
    ("ATLAS_DFLASH_SPEC_CYCLE_V2", "1"),
    ("ATLAS_DFLASH_LOOKUP", "off"),
    ("ATLAS_DFLASH_SAM", "0"),
    ("ATLAS_DFLASH_NGRAM_BONUS", "1"),
    ("ATLAS_DFLASH_NOISE_ONLY", "1"),
    ("ATLAS_DFLASH_NOISE_GRAPH", "1"),
    ("ATLAS_DFLASH_EARLY_STAGE1", "1"),
    ("ATLAS_DFLASH_STAGE1_GRAPH", "1"),
    ("ATLAS_DFLASH_QUANT", "nvfp4"),
    ("ATLAS_DFLASH_QUANTIZATION", "nvfp4"),
    ("ATLAS_DFLASH_SWA", "1"),
    ("ATLAS_DFLASH_HONOR_IS_CAUSAL", "1"),
    ("ATLAS_DFLASH_DRAFT_SPLITK", "8"),
    ("ATLAS_DFLASH_PREFILL_PIPE", "1"),
    ("ATLAS_DFLASH_CAPTURE_STRIDED", "1"),
    ("ATLAS_DFLASH_LM_HEAD_NVFP4", "1"),
    ("ATLAS_DFLASH_LM_HEAD_FP8", "0"),
    ("ATLAS_DFLASH_FFN_KGAMMA", "1"),
    ("ATLAS_DFLASH_ATTN_KGAMMA", "1"),
    ("ATLAS_DFLASH_BATCHED_VERIFY", "1"),
    ("ATLAS_DFLASH_BATCHED_VERIFY_GRAPH", "1"),
    ("ATLAS_MTP_ACCEPT_LOG", "1"),
    ("ATLAS_CUBLAS_GEMM", "1"),
    ("ATLAS_CUBLASLT_NVFP4", "1"),
    ("ATLAS_27B_PROJ_CUBLASLT_NVFP4", "0"),
    ("ATLAS_MULTISEQ_PROJ_CUBLASLT_NVFP4", "0"),
    ("ATLAS_KV_DTYPE", "bf16"),
    ("ATLAS_THINK_SPEC", "1"),
    ("ATLAS_ATTN_PROJ_CUBLASLT", "1"),
    ("ATLAS_ATTN_PROJ_TC", "1"),
    ("ATLAS_ATTN_QKV_BATCHED", "1"),
    ("ATLAS_ATTN_QKV_EXACT_STRIDED", "1"),
    ("ATLAS_ATTN_QKV_FUSED", "1"),
    ("ATLAS_ATTN_QKV_SPLITK", "4"),
    ("ATLAS_FFN_TC", "1"),
    ("ATLAS_FFN_FUSED_GATEUP", "1"),
    ("ATLAS_FFN_KGAMMA_M16", "1"),
    ("ATLAS_FFN_KGAMMA_M128", "1"),
    ("ATLAS_FFN_KGAMMA_WIDE", "1"),
    ("ATLAS_FFN_M16_TRANSPOSED", "1"),
    ("ATLAS_FFN_DOWN_SPLITK", "4"),
    ("ATLAS_NVFP4_GATE_UP_M128", "1"),
    ("ATLAS_NO_GEMV_SW", "1"),
    ("ATLAS_SM120_COALESCED_M16", "1"),
    ("ATLAS_FFN_KGAMMA_CUBLASLT", "1"),
    ("ATLAS_FFN_KGAMMA_CUBLASLT_MIN_M", "17"),
    ("ATLAS_FLASH_ATTN_KGAMMA_SPLITK", "1"),
    ("ATLAS_FA2_KGAMMA", "1"),
    ("ATLAS_PAGED_DECODE_RAGGED_GQA", "1"),
    ("ATLAS_MULTISEQ_GRAPHS", "1"),
    ("ATLAS_LM_HEAD_TC", "1"),
    ("ATLAS_LM_HEAD_T", "1"),
    ("ATLAS_ACCEPT_FAST_ARGMAX", "1"),
    ("ATLAS_VERIFY_GRAPH_RETAIN_ACROSS_REQS", "1"),
    ("ATLAS_CUDA_PDL", "1"),
    ("ATLAS_CUDA_WFET_SYNC", "1"),
];

/// Proven zero-config defaults for DeepSeek-V4.1-Flash-1214 on Blackwell
/// (`sm_arch >= 120`, DGX Spark GB10 128 GiB UMA). Enables non-blocking H2D
/// drain, `attn_only` NVFP4 spine (protecting shared experts, Engram, and
/// outlier attention projections in exact FP8), exact BF16 LM head
/// (`ATLAS_DSV41_FP8_HEAD=0`), FP8 embedding, fused mHC v3 + Tensor-Core
/// prefill mHC GEMM, shared-expert overlap, and 8K prefill chunks.
const DEEPSEEK_V41_BLACKWELL_DEFAULTS: &[(&str, &str)] = &[
    ("ATLAS_H2D_LEGACY_DRAIN", "0"),
    ("FLUX_MEM_FLOOR_MIB", "4096"),
    ("ATLAS_MEM_FLOOR_MIB", "4096"),
    ("ATLAS_DSV41_NVFP4_SPINE", "attn_only"),
    ("ATLAS_DSV41_FP8_HEAD", "0"),
    ("ATLAS_DSV41_FP8_EMBED", "1"),
    ("ATLAS_DSV41_HC_FUSED_V3", "1"),
    ("ATLAS_DSV41_ATTN_FA", "0"),
    ("ATLAS_DSV41_SHARED_OVERLAP", "1"),
    ("ATLAS_DSV41_CHUNK", "8192"),
    ("ATLAS_DSV41_E811_HEADROOM_GIB", "4.5"),
];

/// Defaults for the PUBLISHED DeepSeek-V4.1-Flash checkpoint served from memory plus NVMe
/// ([`spark_model::weight_loader::deepseek_v41::native_arena`]): every weight at its released
/// precision (no requantized spine or embedding), DeepSeek's own drafter, and the largest prefill
/// chunk, because a layer reads the same experts for any long chunk.
const DEEPSEEK_V41_PUBLISHED_DEFAULTS: &[(&str, &str)] = &[
    ("ATLAS_H2D_LEGACY_DRAIN", "0"),
    ("FLUX_MEM_FLOOR_MIB", "4096"),
    ("ATLAS_MEM_FLOOR_MIB", "4096"),
    ("ATLAS_DSV41_NVFP4_SPINE", "off"),
    ("ATLAS_DSV41_FP8_HEAD", "0"),
    ("ATLAS_DSV41_FP8_EMBED", "0"),
    ("ATLAS_DSV41_HC_FUSED_V3", "1"),
    ("ATLAS_DSV41_ATTN_FA", "0"),
    ("ATLAS_DSV41_SHARED_OVERLAP", "1"),
    ("ATLAS_DSV41_CHUNK", "8192"),
    ("ATLAS_DSV41_DSPARK", "1"),
    ("ATLAS_DSV41_DSPARK_ADAPTIVE", "1"),
];

/// What a DeepSeek-V4.1 checkpoint directory holds, as far as its defaults differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Dsv41Checkpoint {
    /// A converted expert pack.
    #[default]
    Pack,
    /// A converted expert pack with the drafter's experts packed too.
    PackWithDrafter,
    /// The published shards.
    Published,
}

impl Dsv41Checkpoint {
    fn of(model_type: &str, model_dir: Option<&std::path::Path>) -> Self {
        use spark_model::weight_loader::deepseek_v41::{has_mtp_qtip_apex, native_index};
        match model_dir.filter(|_| model_type == "deepseek_v41") {
            Some(dir) if has_mtp_qtip_apex(dir) => Self::PackWithDrafter,
            Some(dir) if native_index::serves_native_experts(dir) => Self::Published,
            _ => Self::Pack,
        }
    }
}

/// Additional defaults applied for DeepSeek-V4.1 on Blackwell ONLY when the
/// checkpoint includes a packed MTP-QTIP-APEX drafter (`fq15-k384/mtp/manifest.json`).
/// `cycle_break=1` runs inline with DSpark, so `ATLAS_DSV41_CYCLE_BREAK` stays default ON.
const DEEPSEEK_V41_MTP_APEX_DEFAULTS: &[(&str, &str)] = &[
    ("ATLAS_DSV41_DSPARK", "1"),
    ("ATLAS_DSV41_DSPARK_ADAPTIVE", "0"),
];

/// Proven zero-config defaults for GLM-5.3-Flash (`glm5_next`) on Blackwell
/// (`sm_arch >= 120`, DGX Spark GB10 128 GiB UMA): aligns the UMA watch floor
/// (`4096 MiB`) for ~90-94 GiB resident FQ4 checkpoints, uses exact BF16 KV
/// cache (no calibrated FP8 KV scales), and disables legacy H2D stream drain.
const GLM53_BLACKWELL_DEFAULTS: &[(&str, &str)] = &[
    ("ATLAS_H2D_LEGACY_DRAIN", "0"),
    ("ATLAS_MEM_FLOOR_MIB", "4096"),
    ("FLUX_MEM_FLOOR_MIB", "4096"),
    ("ATLAS_KV_DTYPE", "bf16"),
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
    compute_auto_profile_defaults_for_checkpoint(
        model_type,
        is_qwen4_exp,
        sm_arch,
        Dsv41Checkpoint::Pack,
        existing_env,
    )
}

/// Pure, deterministic planner returning the list of `(key, value)` env defaults
/// that are NOT already present in `existing_env`, accounting for checkpoint-local
/// capabilities such as an MTP-QTIP-APEX drafter.
#[must_use]
pub(crate) fn compute_auto_profile_defaults_for_checkpoint(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    dsv41: Dsv41Checkpoint,
    existing_env: &BTreeMap<String, String>,
) -> AutoProfilePlan {
    let opted_out = matches!(
        parse_auto_profile_enabled(existing_env.get(AUTO_PROFILE_ENV).map(String::as_str)),
        Ok(false)
    );
    let selected: Option<(
        &'static str,
        &[(&'static str, &'static str)],
        &[(&'static str, &'static str)],
    )> = if opted_out || sm_arch < BLACKWELL_MIN_SM_ARCH {
        None
    } else if is_qwen4_exp {
        let extra = if qwen4_w4a4_prerequisites_met(existing_env) {
            QWEN4_BLACKWELL_W4A4_DEFAULTS
        } else {
            &[]
        };
        Some(("qwen4_blackwell", QWEN4_BLACKWELL_DEFAULTS, extra))
    } else if model_type == "muse_glimmer" {
        Some((
            "muse_glimmer_blackwell",
            MUSE_GLIMMER_BLACKWELL_DEFAULTS,
            &[],
        ))
    } else if model_type == "deepseek_v41" {
        Some(match dsv41 {
            Dsv41Checkpoint::Pack => (
                "deepseek_v41_blackwell",
                DEEPSEEK_V41_BLACKWELL_DEFAULTS,
                &[],
            ),
            Dsv41Checkpoint::PackWithDrafter => (
                "deepseek_v41_blackwell",
                DEEPSEEK_V41_BLACKWELL_DEFAULTS,
                DEEPSEEK_V41_MTP_APEX_DEFAULTS,
            ),
            Dsv41Checkpoint::Published => (
                "deepseek_v41_published",
                DEEPSEEK_V41_PUBLISHED_DEFAULTS,
                &[],
            ),
        })
    } else if model_type == "glm5_next" {
        Some(("glm5_next_blackwell", GLM53_BLACKWELL_DEFAULTS, &[]))
    } else {
        None
    };
    let Some((profile_name, defaults, extra)) = selected else {
        return AutoProfilePlan {
            model_type: model_type.to_owned(),
            profile_name: None,
            to_apply: Vec::new(),
            skipped_existing: Vec::new(),
        };
    };

    let mut to_apply = Vec::with_capacity(defaults.len() + extra.len());
    let mut skipped_existing = Vec::new();
    for &(key, value) in defaults.iter().chain(extra.iter()) {
        if existing_env.contains_key(key) {
            skipped_existing.push(key);
        } else {
            to_apply.push((key, value));
        }
    }

    AutoProfilePlan {
        model_type: model_type.to_owned(),
        profile_name: Some(profile_name),
        to_apply,
        skipped_existing,
    }
}

/// Validate `ATLAS_AUTO_PROFILE`, compute defaults, and apply missing entries via
/// `set_env` without touching any key already present in `existing_env`.
///
/// # Errors
/// Fails closed if `ATLAS_AUTO_PROFILE` is set to an unrecognized value.
#[allow(dead_code)]
pub(crate) fn apply_auto_profile_defaults_with<F>(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    existing_env: &BTreeMap<String, String>,
    set_env: F,
) -> Result<AutoProfileReport, String>
where
    F: FnMut(&str, &str),
{
    apply_auto_profile_defaults_with_checkpoint(
        model_type,
        is_qwen4_exp,
        sm_arch,
        Dsv41Checkpoint::Pack,
        existing_env,
        set_env,
    )
}

/// Checkpoint-aware variant of [`apply_auto_profile_defaults_with`].
///
/// # Errors
/// Fails closed if `ATLAS_AUTO_PROFILE` is set to an unrecognized value.
pub(crate) fn apply_auto_profile_defaults_with_checkpoint<F>(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    dsv41: Dsv41Checkpoint,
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

    let plan = compute_auto_profile_defaults_for_checkpoint(
        model_type,
        is_qwen4_exp,
        sm_arch,
        dsv41,
        existing_env,
    );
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

struct PreTokioAutoProfile {
    model_type: String,
    sm_arch: u32,
    report: AutoProfileReport,
}

static PRE_TOKIO_REPORT: OnceLock<PreTokioAutoProfile> = OnceLock::new();

fn parse_proc_status_threads(status: &str) -> Option<u32> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("Threads:")?.trim().parse::<u32>().ok())
}

/// Return `true` only when `/proc/self/status` proves this process currently has
/// exactly one OS thread (`Threads: 1`), the soundness precondition for calling
/// `std::env::set_var` without racing concurrent readers/writers of `environ`.
fn is_single_threaded_process() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .as_deref()
            .and_then(parse_proc_status_threads)
            == Some(1)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn parse_compute_cap_str(raw: &str) -> Option<(u32, u32)> {
    let (major, minor) = raw.trim().split_once('.')?;
    Some((major.trim().parse().ok()?, minor.trim().parse().ok()?))
}

/// Parse `nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader,nounits`
/// output and resolve the `sm_arch` for logical `gpu_ordinal` (accounting for
/// numeric `CUDA_VISIBLE_DEVICES` remapping when present).
fn parse_nvidia_smi_sm_arch(
    stdout: &str,
    gpu_ordinal: usize,
    cuda_visible_devices: Option<&str>,
) -> u32 {
    let mut devices: Vec<(usize, u32)> = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((idx_raw, cap_raw)) = trimmed.split_once(',') else {
            continue;
        };
        let Ok(idx) = idx_raw.trim().parse::<usize>() else {
            continue;
        };
        let Some(cc) = parse_compute_cap_str(cap_raw) else {
            continue;
        };
        devices.push((idx, sm_arch_from_compute_capability(Some(cc))));
    }
    if devices.is_empty() {
        return 0;
    }

    let physical_ordinal = cuda_visible_devices
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|raw| {
            let entries: Vec<&str> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            entries.get(gpu_ordinal)?.parse::<usize>().ok()
        })
        .unwrap_or(gpu_ordinal);

    devices
        .iter()
        .find(|&&(idx, _)| idx == physical_ordinal)
        .map(|&(_, sm)| sm)
        .or_else(|| (gpu_ordinal == 0 && devices.len() == 1).then_some(devices[0].1))
        .unwrap_or(0)
}

/// Query `sm_arch` for `gpu_ordinal` via a short-lived `nvidia-smi` child process
/// without initializing CUDA in-process (preserving `Threads: 1`).
#[must_use]
pub(crate) fn probe_sm_arch_for_ordinal(gpu_ordinal: usize) -> u32 {
    let Ok(output) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return 0;
    };
    if !output.status.success() {
        return 0;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    parse_nvidia_smi_sm_arch(&stdout, gpu_ordinal, visible.as_deref())
}

/// Cached `sm_arch` probed during pre-Tokio startup, if any.
#[must_use]
pub(crate) fn pre_tokio_sm_arch() -> Option<u32> {
    PRE_TOKIO_REPORT.get().map(|entry| entry.sm_arch)
}

fn emit_applied_receipt(model_type: &str, sm_arch: u32, report: &AutoProfileReport) {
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
}

/// Align `ServeArgs` DFlash and KV-dtype CLI defaults with the auto-profile
/// defaults (and explicit `ATLAS_KV_DTYPE` env override) so downstream
/// validation and memory projection see matching authoritative CLI flags on
/// zero-flag `serve <model> [--dflash]`, while preserving explicit CLI
/// `--dflash-*` and `--kv-cache-dtype` overrides without conflict.
fn sync_cli_args_from_report(
    args: &mut crate::cli::ServeArgs,
    report: &AutoProfileReport,
    env_kv_dtype: Option<&str>,
) {
    if args.kv_cache_dtype.is_none() {
        if let Some(env_val) = env_kv_dtype.map(str::trim).filter(|s| !s.is_empty()) {
            args.kv_cache_dtype = Some(env_val.to_ascii_lowercase());
        } else if let Some(&(_, value)) =
            report.applied.iter().find(|&&(k, _)| k == "ATLAS_KV_DTYPE")
        {
            args.kv_cache_dtype = Some(value.to_owned());
        }
    }
    if !args.dflash {
        return;
    }
    for &(key, value) in &report.applied {
        match key {
            "ATLAS_DFLASH_DRAFT_CAP" if args.dflash_gamma.is_none() => {
                if let Ok(gamma) = value.parse::<usize>() {
                    args.dflash_gamma = Some(gamma);
                }
            }
            "ATLAS_DFLASH_CTX_WINDOW" if args.dflash_window_size == 4096 => {
                if let Ok(win) = value.parse::<usize>() {
                    args.dflash_window_size = win;
                }
            }
            "ATLAS_DFLASH_QUANT" if args.dflash_quantization == "bf16" => {
                args.dflash_quantization = value.to_owned();
            }
            _ => {}
        }
    }
}

/// Keys that must not be injected into process env when an explicit CLI flag
/// already chose a non-default value (avoids authoritative CLI-vs-env mismatch).
fn cli_protected_env_keys(args: &crate::cli::ServeArgs) -> Vec<&'static str> {
    let mut keys = Vec::new();
    if args.kv_cache_dtype.is_some() {
        keys.push("ATLAS_KV_DTYPE");
    }
    if args.dflash {
        if args.dflash_gamma.is_some() {
            keys.push("ATLAS_DFLASH_DRAFT_CAP");
        }
        if args.dflash_window_size != 4096 {
            keys.push("ATLAS_DFLASH_CTX_WINDOW");
        }
        if args.dflash_quantization != "bf16" {
            keys.push("ATLAS_DFLASH_QUANT");
            keys.push("ATLAS_DFLASH_QUANTIZATION");
        }
    }
    keys
}

/// Validate CLI `--kv-host-tier-gb` and determine whether pre-Tokio setup must
/// publish `ATLAS_KV_HOST_TIER_GB` before worker threads start.
fn plan_pre_tokio_kv_host_tier_env(
    kv_host_tier_gb: Option<f64>,
    existing_atlas: Option<&str>,
) -> Result<Option<String>, String> {
    let Some(gb) = kv_host_tier_gb else {
        return Ok(None);
    };
    if !gb.is_finite() || gb < 0.0 {
        return Err(format!(
            "--kv-host-tier-gb must be finite and >= 0.0, got {gb}"
        ));
    }
    let formatted = format!("{gb}");
    if existing_atlas == Some(formatted.as_str()) {
        return Ok(None);
    }
    Ok(Some(formatted))
}

fn propagate_pre_tokio_kv_host_tier(args: &crate::cli::ServeArgs) -> Result<(), String> {
    let existing = std::env::var("ATLAS_KV_HOST_TIER_GB").ok();
    let Some(formatted) =
        plan_pre_tokio_kv_host_tier_env(args.kv_host_tier_gb, existing.as_deref())?
    else {
        return Ok(());
    };
    if !is_single_threaded_process() {
        return Err(
            "cannot propagate --kv-host-tier-gb to ATLAS_KV_HOST_TIER_GB once worker threads are running"
                .to_owned(),
        );
    }
    let was_absent = std::env::var_os("ATLAS_KV_HOST_TIER_GB").is_none();
    // SAFETY: `is_single_threaded_process()` verified via `/proc/self/status` that
    // `Threads: 1` before Tokio or any worker threads start.
    unsafe {
        std::env::set_var("ATLAS_KV_HOST_TIER_GB", &formatted);
    }
    if was_absent {
        crate::main_modules::swap_env::record_profile_set("ATLAS_KV_HOST_TIER_GB", &formatted);
    }
    Ok(())
}

/// Apply auto-tuned runtime defaults while synchronous `main()` is still
/// strictly single-threaded (`Threads: 1`), before the Tokio runtime or any
/// worker threads start.
///
/// Skips when `--recipe` / `FLUX_RECIPE` is active (so `recipe_contract`
/// audits the operator's exact environment untouched), validates
/// `ATLAS_AUTO_PROFILE` fail-closed, probes GPU `sm_arch` via `nvidia-smi`,
/// syncs untouched DFlash CLI defaults with applied profile values, and caches
/// the report so `serve_load` emits the `AUTO_PROFILE_APPLIED` receipt once
/// tracing is initialized.
///
/// # Errors
/// Fails closed if `--kv-host-tier-gb` is invalid or `ATLAS_AUTO_PROFILE` is set
/// to an invalid value.
pub(crate) fn apply_pre_tokio_auto_profile(args: &mut crate::cli::ServeArgs) -> Result<(), String> {
    propagate_pre_tokio_kv_host_tier(args)?;
    let enabled = parse_auto_profile_enabled(std::env::var(AUTO_PROFILE_ENV).ok().as_deref())?;
    if !enabled {
        return Ok(());
    }
    if matches!(
        crate::recipe_contract::mode(
            args.recipe.as_deref(),
            std::env::var_os(crate::recipe_contract::RECIPE_ENV).as_deref(),
        ),
        crate::recipe_contract::Mode::Recipe(_)
    ) {
        return Ok(());
    }
    let Ok(model_dir) = crate::main_modules::serve_phases::resolve_model_dir(args) else {
        return Ok(());
    };
    let Ok((config, _)) = crate::main_modules::serve_phases::load_model_config(&model_dir) else {
        return Ok(());
    };
    let sm_arch = probe_sm_arch_for_ordinal(args.gpu_ordinal);
    let skip_keys = cli_protected_env_keys(args);
    let env_kv_dtype = std::env::var("ATLAS_KV_DTYPE").ok();
    let report = apply_auto_profile_defaults_inner(
        &config.model_type,
        config.is_qwen4_exp(),
        sm_arch,
        Some(&model_dir),
        &skip_keys,
        false,
    )?;
    sync_cli_args_from_report(args, &report, env_kv_dtype.as_deref());
    let _ = PRE_TOKIO_REPORT.set(PreTokioAutoProfile {
        model_type: config.model_type,
        sm_arch,
        report,
    });
    Ok(())
}

/// Emit the cached pre-Tokio `AUTO_PROFILE_APPLIED` receipt when it matches this
/// load, or fall back to [`apply_auto_profile_defaults`] (which is idempotent
/// when defaults are already present and refuses unsafe multi-threaded mutation).
///
/// # Errors
/// Fails closed if `ATLAS_AUTO_PROFILE` is set to an invalid value.
pub(crate) fn log_or_apply_auto_profile(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    model_dir: Option<&std::path::Path>,
) -> Result<AutoProfileReport, String> {
    if let Some(cached) = PRE_TOKIO_REPORT.get()
        && cached.model_type == model_type
        && (sm_arch == 0 || cached.sm_arch == sm_arch)
    {
        emit_applied_receipt(model_type, cached.sm_arch, &cached.report);
        return Ok(cached.report.clone());
    }
    apply_auto_profile_defaults(model_type, is_qwen4_exp, sm_arch, model_dir)
}

/// Apply missing auto-tuned runtime defaults to the current process environment
/// and emit a single concise `AUTO_PROFILE_APPLIED` receipt line when a profile
/// matches.
///
/// Refuses to mutate process `environ` when the process is already multi-threaded
/// (such as an in-process `/v1/flux/swap` without re-exec), logging a warning
/// instead of risking undefined behavior from `std::env::set_var`.
///
/// # Errors
/// Fails closed if `ATLAS_AUTO_PROFILE` is set to an invalid value.
pub(crate) fn apply_auto_profile_defaults(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    model_dir: Option<&std::path::Path>,
) -> Result<AutoProfileReport, String> {
    apply_auto_profile_defaults_inner(model_type, is_qwen4_exp, sm_arch, model_dir, &[], true)
}

fn apply_auto_profile_defaults_inner(
    model_type: &str,
    is_qwen4_exp: bool,
    sm_arch: u32,
    model_dir: Option<&std::path::Path>,
    skip_keys: &[&str],
    emit_log: bool,
) -> Result<AutoProfileReport, String> {
    let dsv41 = Dsv41Checkpoint::of(model_type, model_dir);
    let mut existing_env: BTreeMap<String, String> = std::env::vars().collect();
    for &key in skip_keys {
        existing_env
            .entry(key.to_owned())
            .or_insert_with(|| "<cli-authoritative>".to_owned());
    }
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

    let plan = compute_auto_profile_defaults_for_checkpoint(
        model_type,
        is_qwen4_exp,
        sm_arch,
        dsv41,
        &existing_env,
    );
    let report = if plan.to_apply.is_empty() {
        AutoProfileReport {
            enabled: true,
            profile_name: plan.profile_name,
            applied: Vec::new(),
            skipped_existing: plan.skipped_existing,
        }
    } else if !is_single_threaded_process() {
        tracing::warn!(
            profile = plan.profile_name.unwrap_or("none"),
            model_type,
            sm_arch,
            pending = plan.to_apply.len(),
            "Skipping auto-profile process env mutation because the process is already multi-threaded (Threads != 1); set env vars before startup or use exec-based swap"
        );
        AutoProfileReport {
            enabled: true,
            profile_name: plan.profile_name,
            applied: Vec::new(),
            skipped_existing: plan.skipped_existing,
        }
    } else {
        for &(key, value) in &plan.to_apply {
            // Double-check right before mutation so we never overwrite an
            // existing process environment variable.
            if std::env::var_os(key).is_none() {
                // SAFETY: `is_single_threaded_process()` verified via `/proc/self/status`
                // that this process currently has `Threads: 1`, so no concurrent thread can
                // read or write process `environ` during `std::env::set_var`.
                unsafe {
                    std::env::set_var(key, value);
                }
                crate::main_modules::swap_env::record_profile_set(key, value);
            }
        }
        AutoProfileReport {
            enabled: true,
            profile_name: plan.profile_name,
            applied: plan.to_apply,
            skipped_existing: plan.skipped_existing,
        }
    };

    if emit_log {
        emit_applied_receipt(model_type, sm_arch, &report);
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
        assert_eq!(QWEN4_BLACKWELL_DEFAULTS.len(), 10);
        assert_eq!(plan.to_apply.len(), 10);
        assert_eq!(plan.to_apply, QWEN4_BLACKWELL_DEFAULTS);
        assert!(plan.skipped_existing.is_empty());

        let applied_map: BTreeMap<&str, &str> = plan.to_apply.into_iter().collect();
        assert_eq!(applied_map.get("FLUX_MEM_FLOOR_MIB"), Some(&"6144"));
        assert_eq!(applied_map.get("ATLAS_MEM_FLOOR_MIB"), Some(&"6144"));
        assert_eq!(
            applied_map.get("ATLAS_QWEN4_PREFILL_ATTN_FLASH"),
            Some(&"2")
        );
        // Without compact W4A8 wide=7 prerequisites, W4A4 must NOT be injected
        // (would fail Layer-0 validation on QTIP / zero-flag launches).
        assert!(!applied_map.contains_key("ATLAS_QWEN4_PREFILL_MOE_W4A4"));
    }

    #[test]
    fn qwen4_w4a4_defaults_only_apply_when_compact_w4a8_wide7_prerequisites_exist() {
        let w4a8_wide7 = env_map(&[
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT_T", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT_K32", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT_V2", "8"),
            ("ATLAS_QWEN4_PREFILL_MOE_W4A8", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE", "7"),
        ]);
        let plan = compute_auto_profile_defaults("qwen4_exp", true, 121, &w4a8_wide7);
        assert_eq!(
            plan.to_apply.len(),
            QWEN4_BLACKWELL_DEFAULTS.len() + QWEN4_BLACKWELL_W4A4_DEFAULTS.len()
        );
        let map: BTreeMap<&str, &str> = plan.to_apply.into_iter().collect();
        assert_eq!(map.get("ATLAS_QWEN4_PREFILL_MOE_W4A4"), Some(&"1"));
        assert_eq!(map.get("ATLAS_QWEN4_PREFILL_SHARED_W4A4"), Some(&"1"));
        assert_eq!(
            map.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM"),
            None,
            "non-deterministic DIRECT_ACCUM must not be auto-injected"
        );
        assert_eq!(
            map.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS"),
            Some(&"2,2")
        );

        // W4A8_WIDE=2 (e.g. prefill4k-champion / native-mtp-safe) must NOT get W4A4.
        let mut wide2 = w4a8_wide7.clone();
        wide2.insert("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE".into(), "2".into());
        let plan_wide2 = compute_auto_profile_defaults("qwen4_exp", true, 121, &wide2);
        let map_wide2: BTreeMap<&str, &str> = plan_wide2.to_apply.into_iter().collect();
        assert!(!map_wide2.contains_key("ATLAS_QWEN4_PREFILL_MOE_W4A4"));

        // SLOT_MXFP8=2 conflicts with W4A4 and must NOT get W4A4.
        let mut slot2 = w4a8_wide7;
        slot2.insert("ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8".into(), "2".into());
        let plan_slot2 = compute_auto_profile_defaults("qwen4_exp", true, 121, &slot2);
        let map_slot2: BTreeMap<&str, &str> = plan_slot2.to_apply.into_iter().collect();
        assert!(!map_slot2.contains_key("ATLAS_QWEN4_PREFILL_MOE_W4A4"));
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
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT_T", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT_K32", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_COMPACT_V2", "8"),
            ("ATLAS_QWEN4_PREFILL_MOE_W4A8", "1"),
            ("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE", "7"),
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
                "ATLAS_QWEN4_PREFILL_ATTN_FLASH",
                "ATLAS_QWEN4_PREFILL_MOE_W4A4",
                "ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS",
            ]
        );
        assert_eq!(
            report.applied.len(),
            QWEN4_BLACKWELL_DEFAULTS.len() + QWEN4_BLACKWELL_W4A4_DEFAULTS.len() - 6
        );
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
            env.get("ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM"),
            None,
            "non-deterministic DIRECT_ACCUM must not be auto-injected"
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
    fn muse_glimmer_blackwell_applies_zero_config_profile_and_passes_dflash_rules() {
        let env = BTreeMap::new();
        let plan = compute_auto_profile_defaults("muse_glimmer", false, 121, &env);
        assert_eq!(plan.profile_name, Some("muse_glimmer_blackwell"));
        assert_eq!(plan.to_apply.len(), MUSE_GLIMMER_BLACKWELL_DEFAULTS.len());
        assert!(plan.skipped_existing.is_empty());

        let applied: BTreeMap<&str, &str> = plan.to_apply.iter().copied().collect();
        assert_eq!(applied.get("FLUX_MEM_FLOOR_MIB"), Some(&"6144"));
        assert_eq!(applied.get("ATLAS_MEM_FLOOR_MIB"), Some(&"6144"));
        assert!(
            !applied.contains_key("ATLAS_CUBLASLT_NVFP4_MERGED_GATEUP"),
            "Muse Glimmer auto-profile must not force unmodeled ~7.7 GiB merged gate/up copies"
        );
        assert_eq!(applied.get("ATLAS_CUBLAS_GEMM"), Some(&"1"));
        assert_eq!(applied.get("ATLAS_27B_PROJ_CUBLASLT_NVFP4"), Some(&"0"));
        assert_eq!(
            applied.get("ATLAS_MULTISEQ_PROJ_CUBLASLT_NVFP4"),
            Some(&"0")
        );
        assert_eq!(applied.get("ATLAS_KV_DTYPE"), Some(&"bf16"));
        assert_eq!(applied.get("ATLAS_THINK_SPEC"), Some(&"1"));
        assert_eq!(applied.get("ATLAS_DFLASH_BATCHED_VERIFY"), Some(&"1"));
        assert_eq!(applied.get("ATLAS_DFLASH_BATCHED_VERIFY_GRAPH"), Some(&"1"));
        assert_eq!(applied.get("ATLAS_DFLASH_BATCHED_DRAFT_CAP"), Some(&"7"));
        assert_eq!(applied.get("ATLAS_SM120_COALESCED_M16"), Some(&"1"));
        assert_eq!(applied.get("ATLAS_FFN_KGAMMA_CUBLASLT_MIN_M"), Some(&"17"));
        assert_eq!(applied.get("ATLAS_ATTN_QKV_BATCHED"), Some(&"1"));
        assert!(!applied.contains_key("ATLAS_ATTN_QKV_BATCHED_PLAIN"));
        assert_eq!(applied.get("ATLAS_DFLASH_QUANT"), Some(&"nvfp4"));
        assert_eq!(applied.get("ATLAS_DFLASH_QUANTIZATION"), Some(&"nvfp4"));

        // Older SMs stay no-op.
        let older = compute_auto_profile_defaults("muse_glimmer", false, 90, &env);
        assert_eq!(older.profile_name, None);
        assert!(older.to_apply.is_empty());

        // Must pass release-flat DFlash environment rules.
        let recipe = crate::recipe::builtin::recipes()
            .into_iter()
            .find(|r| r.id == "muse/muse-glimmer-1.5-30b-dflash2-local")
            .expect("muse glimmer built-in recipe");
        let args = recipe
            .serve_args(&Default::default())
            .expect("valid serve args");
        crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
            applied.get(name).map(|v| (*v).to_owned())
        })
        .expect("muse_glimmer_blackwell auto-profile must satisfy release-flat DFlash rules");
    }

    #[test]
    fn deepseek_v41_blackwell_applies_base_and_optional_mtp_apex_defaults() {
        let env = BTreeMap::new();
        let base = compute_auto_profile_defaults_for_checkpoint(
            "deepseek_v41",
            false,
            121,
            Dsv41Checkpoint::Pack,
            &env,
        );
        assert_eq!(base.profile_name, Some("deepseek_v41_blackwell"));
        assert_eq!(base.to_apply.len(), DEEPSEEK_V41_BLACKWELL_DEFAULTS.len());
        let base_map: BTreeMap<&str, &str> = base.to_apply.iter().copied().collect();
        assert_eq!(base_map.get("ATLAS_H2D_LEGACY_DRAIN"), Some(&"0"));
        assert_eq!(base_map.get("FLUX_MEM_FLOOR_MIB"), Some(&"4096"));
        assert_eq!(base_map.get("ATLAS_MEM_FLOOR_MIB"), Some(&"4096"));
        assert_eq!(base_map.get("ATLAS_DSV41_NVFP4_SPINE"), Some(&"attn_only"));
        assert_eq!(base_map.get("ATLAS_DSV41_FP8_HEAD"), Some(&"0"));
        assert_eq!(base_map.get("ATLAS_DSV41_FP8_EMBED"), Some(&"1"));
        assert_eq!(base_map.get("ATLAS_DSV41_ATTN_FA"), Some(&"0"));
        assert!(!base_map.contains_key("ATLAS_DSV41_DSPARK"));

        // Explicit user env overrides for FP8 head and NVFP4 spine are preserved.
        let override_env = env_map(&[
            ("ATLAS_DSV41_FP8_HEAD", "1"),
            ("ATLAS_DSV41_NVFP4_SPINE", "all"),
        ]);
        let overridden = compute_auto_profile_defaults_for_checkpoint(
            "deepseek_v41",
            false,
            121,
            Dsv41Checkpoint::Pack,
            &override_env,
        );
        assert!(
            overridden
                .skipped_existing
                .contains(&"ATLAS_DSV41_FP8_HEAD")
        );
        assert!(
            overridden
                .skipped_existing
                .contains(&"ATLAS_DSV41_NVFP4_SPINE")
        );
        assert!(
            !overridden
                .to_apply
                .iter()
                .any(|&(k, _)| k == "ATLAS_DSV41_FP8_HEAD" || k == "ATLAS_DSV41_NVFP4_SPINE")
        );

        let with_mtp = compute_auto_profile_defaults_for_checkpoint(
            "deepseek_v41",
            false,
            121,
            Dsv41Checkpoint::PackWithDrafter,
            &env,
        );
        assert_eq!(with_mtp.profile_name, Some("deepseek_v41_blackwell"));
        assert_eq!(
            with_mtp.to_apply.len(),
            DEEPSEEK_V41_BLACKWELL_DEFAULTS.len() + DEEPSEEK_V41_MTP_APEX_DEFAULTS.len()
        );
        let mtp_map: BTreeMap<&str, &str> = with_mtp.to_apply.iter().copied().collect();
        assert_eq!(mtp_map.get("ATLAS_DSV41_DSPARK"), Some(&"1"));
        assert_eq!(mtp_map.get("ATLAS_DSV41_DSPARK_ADAPTIVE"), Some(&"0"));
        assert!(
            !mtp_map.contains_key("ATLAS_DSV41_CYCLE_BREAK"),
            "cycle_break runs inline with DSpark and must stay default ON"
        );

        // The published checkpoint keeps every weight as released.
        let published = compute_auto_profile_defaults_for_checkpoint(
            "deepseek_v41",
            false,
            121,
            Dsv41Checkpoint::Published,
            &env,
        );
        assert_eq!(published.profile_name, Some("deepseek_v41_published"));
        let map: BTreeMap<&str, &str> = published.to_apply.iter().copied().collect();
        for (key, value) in [
            ("ATLAS_DSV41_NVFP4_SPINE", "off"),
            ("ATLAS_DSV41_FP8_EMBED", "0"),
            ("ATLAS_DSV41_FP8_HEAD", "0"),
            ("ATLAS_DSV41_DSPARK", "1"),
        ] {
            assert_eq!(map.get(key), Some(&value), "{key}");
        }

        // Older SMs stay no-op.
        let older = compute_auto_profile_defaults_for_checkpoint(
            "deepseek_v41",
            false,
            90,
            Dsv41Checkpoint::PackWithDrafter,
            &env,
        );
        assert_eq!(older.profile_name, None);
        assert!(older.to_apply.is_empty());
    }

    #[test]
    fn proc_status_thread_count_and_nvidia_smi_sm_arch_parsers() {
        assert_eq!(
            parse_proc_status_threads("Name:\tspark\nState:\tR (running)\nThreads:\t1\n"),
            Some(1)
        );
        assert_eq!(
            parse_proc_status_threads("Name:\tspark\nThreads:\t16\n"),
            Some(16)
        );
        assert_eq!(parse_proc_status_threads("Name:\tspark\n"), None);

        let smi = "0, 9.0\n1, 12.1\n";
        assert_eq!(parse_nvidia_smi_sm_arch(smi, 0, None), 90);
        assert_eq!(parse_nvidia_smi_sm_arch(smi, 1, None), 121);
        assert_eq!(parse_nvidia_smi_sm_arch(smi, 0, Some("1,0")), 121);
        assert_eq!(parse_nvidia_smi_sm_arch(smi, 1, Some("1,0")), 90);
        assert_eq!(parse_nvidia_smi_sm_arch("", 0, None), 0);
    }

    #[test]
    fn compute_capability_maps_to_expected_sm_arch() {
        assert_eq!(sm_arch_from_compute_capability(Some((12, 1))), 121);
        assert_eq!(sm_arch_from_compute_capability(Some((12, 0))), 120);
        assert_eq!(sm_arch_from_compute_capability(Some((9, 0))), 90);
        assert_eq!(sm_arch_from_compute_capability(None), 0);
    }

    #[test]
    fn sync_dflash_cli_args_aligns_zero_flag_glimmer_and_respects_explicit_cli() {
        use clap::Parser as _;

        // Zero-flag `--dflash`: untouched CLI defaults align with auto-profile (including BF16 KV)
        // and pass validation.
        let mut args = crate::cli::ServeArgs::parse_from(["spark", "org/glimmer", "--dflash"]);
        assert_eq!(args.kv_cache_dtype, None);
        let env = BTreeMap::new();
        let report = apply_auto_profile_defaults_with("muse_glimmer", false, 121, &env, |_, _| {})
            .expect("profile applies");
        sync_cli_args_from_report(&mut args, &report, None);
        assert_eq!(args.kv_cache_dtype.as_deref(), Some("bf16"));
        assert_eq!(args.effective_kv_cache_dtype(), "bf16");
        assert_eq!(args.dflash_gamma, Some(15));
        assert_eq!(args.dflash_window_size, 2048);
        assert_eq!(args.dflash_quantization, "nvfp4");
        let applied: BTreeMap<&str, &str> = report.applied.iter().copied().collect();
        crate::cli::validate_dflash_runtime_environment_with(&args, |name| {
            applied.get(name).map(|v| (*v).to_owned())
        })
        .expect("zero-flag muse_glimmer --dflash must pass authoritative env validation");

        // Explicit `ATLAS_KV_DTYPE=nvfp4` env override beats auto-profile BF16 default.
        let mut env_args = crate::cli::ServeArgs::parse_from(["spark", "org/glimmer", "--dflash"]);
        let env_with_kv = env_map(&[
            ("ATLAS_KV_DTYPE", "nvfp4"),
            ("ATLAS_27B_PROJ_CUBLASLT_NVFP4", "1"),
        ]);
        let env_report =
            apply_auto_profile_defaults_with("muse_glimmer", false, 121, &env_with_kv, |_, _| {})
                .expect("profile applies with overrides");
        assert!(env_report.skipped_existing.contains(&"ATLAS_KV_DTYPE"));
        assert!(
            env_report
                .skipped_existing
                .contains(&"ATLAS_27B_PROJ_CUBLASLT_NVFP4")
        );
        sync_cli_args_from_report(&mut env_args, &env_report, Some("nvfp4"));
        assert_eq!(env_args.kv_cache_dtype.as_deref(), Some("nvfp4"));

        // Explicit `--dflash-gamma 8` and `--kv-cache-dtype nvfp4`: protected from auto-profile
        // env injection and preserved.
        let mut explicit = crate::cli::ServeArgs::parse_from([
            "spark",
            "org/glimmer",
            "--dflash",
            "--dflash-gamma",
            "8",
            "--kv-cache-dtype",
            "nvfp4",
        ]);
        let protected = cli_protected_env_keys(&explicit);
        assert!(protected.contains(&"ATLAS_DFLASH_DRAFT_CAP"));
        assert!(protected.contains(&"ATLAS_KV_DTYPE"));
        sync_cli_args_from_report(&mut explicit, &report, None);
        assert_eq!(explicit.kv_cache_dtype.as_deref(), Some("nvfp4"));

        // Explicit `--kv-cache-dtype fp8` MUST be protected from auto-profile BF16 substitution
        // and from `ATLAS_KV_DTYPE=bf16` env overrides.
        let mut explicit_fp8 = crate::cli::ServeArgs::parse_from([
            "spark",
            "org/glimmer",
            "--dflash",
            "--kv-cache-dtype",
            "fp8",
        ]);
        assert!(cli_protected_env_keys(&explicit_fp8).contains(&"ATLAS_KV_DTYPE"));
        sync_cli_args_from_report(&mut explicit_fp8, &report, Some("bf16"));
        assert_eq!(explicit_fp8.kv_cache_dtype.as_deref(), Some("fp8"));
        assert_eq!(explicit_fp8.effective_kv_cache_dtype(), "fp8");
    }

    #[test]
    fn recorded_auto_profile_keys_are_stripped_on_reexec_while_operator_exports_survive() {
        let mut live_env = env_map(&[
            ("PATH", "/usr/bin"),
            ("ATLAS_KV_DTYPE", "nvfp4"),
            ("ATLAS_CUSTOM_OPERATOR_FLAG", "keep"),
        ]);
        let initial_env = live_env.clone();
        let mut profile_recorded = BTreeMap::new();
        let report =
            apply_auto_profile_defaults_with("muse_glimmer", false, 121, &initial_env, |k, v| {
                live_env.insert(k.to_owned(), v.to_owned());
                profile_recorded.insert(k.to_owned(), v.to_owned());
            })
            .expect("muse_glimmer auto-profile applies");
        assert!(!report.applied.is_empty());
        assert!(
            !profile_recorded.contains_key("ATLAS_KV_DTYPE"),
            "operator-exported ATLAS_KV_DTYPE must not be recorded as profile-owned"
        );
        assert!(
            profile_recorded.contains_key("ATLAS_DFLASH_QUANT"),
            "auto-profiled key must be recorded as profile-owned"
        );

        // Offload to idle (`wanted = empty`): every auto-profiled key disappears,
        // while operator exports survive untouched.
        let idle_env = crate::main_modules::swap_env::reexec_env(
            live_env.clone(),
            &profile_recorded,
            &BTreeMap::new(),
        );
        for &(key, _) in &report.applied {
            assert!(
                !idle_env.contains_key(key),
                "auto-profiled key {key} leaked into offload env"
            );
        }
        assert_eq!(idle_env.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(
            idle_env.get("ATLAS_KV_DTYPE").map(String::as_str),
            Some("nvfp4")
        );
        assert_eq!(
            idle_env
                .get("ATLAS_CUSTOM_OPERATOR_FLAG")
                .map(String::as_str),
            Some("keep")
        );

        // Switch to a different profile: old auto-profiled keys disappear and
        // the incoming profile applies cleanly without clobbering operator exports.
        let next_wanted = env_map(&[("ATLAS_DSV41_DSPARK", "1"), ("ATLAS_KV_DTYPE", "bf16")]);
        let switched_env =
            crate::main_modules::swap_env::reexec_env(live_env, &profile_recorded, &next_wanted);
        assert!(!switched_env.contains_key("ATLAS_DFLASH_QUANT"));
        assert!(!switched_env.contains_key("ATLAS_27B_PROJ_CUBLASLT_NVFP4"));
        assert_eq!(
            switched_env.get("ATLAS_DSV41_DSPARK").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            switched_env.get("ATLAS_KV_DTYPE").map(String::as_str),
            Some("nvfp4"),
            "operator export must still beat incoming profile"
        );
    }

    #[test]
    fn pre_tokio_kv_host_tier_plan_validates_and_avoids_redundant_writes() {
        assert_eq!(plan_pre_tokio_kv_host_tier_env(None, None), Ok(None));
        assert_eq!(
            plan_pre_tokio_kv_host_tier_env(Some(256.0), None),
            Ok(Some("256".to_owned()))
        );
        assert_eq!(
            plan_pre_tokio_kv_host_tier_env(Some(256.0), Some("256")),
            Ok(None)
        );
        assert_eq!(
            plan_pre_tokio_kv_host_tier_env(Some(0.0), Some("256")),
            Ok(Some("0".to_owned()))
        );
        assert!(plan_pre_tokio_kv_host_tier_env(Some(-1.0), None).is_err());
        assert!(plan_pre_tokio_kv_host_tier_env(Some(f64::NAN), None).is_err());
        assert!(plan_pre_tokio_kv_host_tier_env(Some(f64::INFINITY), None).is_err());
    }
}
