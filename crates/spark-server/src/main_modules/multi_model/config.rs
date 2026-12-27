// SPDX-License-Identifier: AGPL-3.0-only

//! Declarative manifest and CLI specification for native multi-model serving.
//!
//! A single `flux-cli serve` invocation may host multiple co-resident models
//! behind one OpenAI/Anthropic/Ollama-compatible HTTP listener via either:
//! - `--models-config <PATH>` (a TOML manifest with per-model fast-path env,
//!   drafter, KV pool, and memory estimates), or
//! - `--co-model <SPEC>` alongside a primary positional `MODEL` (quick CLI
//!   shorthand: `<PATH>` or `<NAME>=<PATH>`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use clap::{ArgMatches, CommandFactory, parser::ValueSource};
use serde::{Deserialize, Serialize};

use super::admission::{DEFAULT_MULTI_MODEL_FLOOR_MIB, HARD_MIN_FLOOR_MIB};
use crate::cli::ServeArgs;

/// Flags reserved for the control plane that per-model `extra_args` must not override.
const RESERVED_WORKER_FLAGS: &[&str] = &[
    "--port",
    "--bind",
    "--models-config",
    "--co-model",
    "--require-auth",
    "--auth-token",
    "--auth-tokens-file",
];

/// Security & memory-safety env keys that a model slot must never override.
const RESERVED_SAFETY_ENV_KEYS: &[&str] = &[
    "FLUX_MEM_FLOOR_MIB",
    "ATLAS_MEM_FLOOR_MIB",
    "ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE",
    "FLUX_MEMAVAILABLE_FLOOR_OVERRIDE",
    "FLUX_API_KEY",
    "ATLAS_API_KEY",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
];

/// Control-plane `ServeArgs` argument IDs honored when `--models-config` is active
/// (and also honored as outer control-plane flags in `--co-model` mode).
pub(crate) const OUTER_ALLOWED_SERVE_ARG_IDS: &[&str] = &[
    "models_config",
    "bind",
    "port",
    "require_auth",
    "auth_tokens_file",
    "auth_token",
    "cache_dir",
    "gpu_ordinal",
    "oom_guard_mb",
    "no_tui",
];

/// Per-model `ServeArgs` argument IDs forwarded by `--co-model` into the
/// primary/secondary [`ModelSlotSpec`] definitions.
pub(crate) const CO_MODEL_FORWARDED_SERVE_ARG_IDS: &[&str] = &[
    "co_model",
    "model",
    "model_from_path",
    "model_name",
    "kernel_target",
    "qwen4_qsa",
    "max_seq_len",
    "max_prefill_tokens",
    "max_batch_size",
    "max_num_seqs",
    "kv_pool_tokens",
    "kv_cache_dtype",
    "gpu_memory_utilization",
    "ssm_cache_slots",
    "dflash",
    "draft_model",
    "dflash_gamma",
    "dflash_quantization",
    "speculative_cuda_headroom_mb",
    "mtp_vocab",
    "disable_thinking",
    "tool_call_parser",
];

static RECORDED_EXPLICIT_SERVE_ARG_IDS: OnceLock<Vec<String>> = OnceLock::new();

/// Record the explicit CLI/env `ServeArgs` IDs parsed by `main` before Tokio
/// starts so `serve_multi_model` can enforce the strict allowlist without
/// changing `run_application`'s signature.
pub(crate) fn record_explicit_serve_arg_ids(ids: Vec<String>) {
    let _ = RECORDED_EXPLICIT_SERVE_ARG_IDS.set(ids);
}

/// Return the explicit CLI/env `ServeArgs` IDs captured during CLI parsing.
#[must_use]
pub(crate) fn recorded_explicit_serve_arg_ids() -> &'static [String] {
    RECORDED_EXPLICIT_SERVE_ARG_IDS
        .get()
        .map_or(&[], Vec::as_slice)
}

/// Collect every `ServeArgs` argument ID explicitly supplied on the command
/// line or via a clap `env = ...` binding so multi-model mode can refuse any
/// unforwarded flag via an explicit allowlist rather than a hand-maintained
/// blocklist.
#[must_use]
pub(crate) fn collect_explicit_serve_arg_ids(matches: &ArgMatches) -> Vec<String> {
    // Clap derive creates synthetic `ArgGroup` entries (such as `"ServeArgs"`)
    // that also appear in `ArgMatches::ids()` with `ValueSource::CommandLine`;
    // exclude group IDs so only concrete CLI/env arguments are checked.
    let group_ids: BTreeSet<String> = ServeArgs::command()
        .get_groups()
        .map(|g| g.get_id().as_str().to_string())
        .collect();
    matches
        .ids()
        .filter(|id| {
            !group_ids.contains(id.as_str())
                && matches!(
                    matches.value_source(id.as_str()),
                    Some(ValueSource::CommandLine | ValueSource::EnvVariable)
                )
        })
        .map(|id| id.as_str().to_string())
        .collect()
}

fn display_serve_arg(id: &str) -> String {
    let cmd = ServeArgs::command();
    if let Some(arg) = cmd.get_arguments().find(|a| a.get_id().as_str() == id) {
        if let Some(long) = arg.get_long() {
            return format!("--{long}");
        }
        if let Some(names) = arg.get_value_names()
            && let Some(first) = names.first()
        {
            return first.as_str().to_string();
        }
    }
    format!("--{}", id.replace('_', "-"))
}

/// Validate that every explicitly provided CLI/env `ServeArgs` ID is either an
/// outer control-plane argument or (in `--co-model` mode) explicitly forwarded
/// to workers.
pub(crate) fn validate_explicit_serve_args(
    is_manifest_mode: bool,
    explicit_arg_ids: &[String],
) -> Result<()> {
    let mut unsupported: Vec<String> = explicit_arg_ids
        .iter()
        .filter(|id| {
            let id_str = id.as_str();
            let allowed = if is_manifest_mode {
                OUTER_ALLOWED_SERVE_ARG_IDS.contains(&id_str)
            } else {
                CO_MODEL_FORWARDED_SERVE_ARG_IDS.contains(&id_str)
                    || (OUTER_ALLOWED_SERVE_ARG_IDS.contains(&id_str) && id_str != "models_config")
            };
            !allowed
        })
        .map(|id| display_serve_arg(id))
        .collect();
    unsupported.sort();
    unsupported.dedup();
    if !unsupported.is_empty() {
        let mode = if is_manifest_mode {
            "--models-config"
        } else {
            "--co-model"
        };
        bail!(
            "{mode} does not forward {}; declare per-model settings in a --models-config <TOML> manifest instead",
            unsupported.join(", ")
        );
    }
    Ok(())
}

/// Default readiness timeout (seconds) when waiting for a worker process to pass `/health`.
pub(crate) const DEFAULT_READY_TIMEOUT_SECS: u64 = 300;

/// Default maximum time (seconds) for an individual worker startup warmup request.
pub(crate) const DEFAULT_WARMUP_TIMEOUT_SECS: u64 = 90;

/// Top-level TOML manifest for `flux-cli serve --models-config <PATH>`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MultiModelConfig {
    /// Host-wide minimum `MemAvailable` safety floor (MiB) enforced during
    /// admission, loading, and continuous serving. Clamped to `>= 4096 MiB`.
    #[serde(default = "default_oom_guard_mb")]
    pub oom_guard_mb: u64,

    /// Run a tiny warmup completion on each model right after it becomes healthy
    /// so lazy FP8 weight caches and CUDA graphs materialize before measuring
    /// `MemAvailable` for the next co-resident model.
    #[serde(default = "default_true")]
    pub startup_warmup: bool,

    /// Drop Linux page cache (`posix_fadvise(DONTNEED)`) on checkpoint and
    /// drafter safetensors shards before and after each worker load so CUDA
    /// `cuMemGetInfo` sees full free memory.
    #[serde(default = "default_true")]
    pub drop_shard_page_cache: bool,

    /// Maximum seconds to wait for each worker's `/health` endpoint during load.
    #[serde(default = "default_ready_timeout_secs")]
    pub ready_timeout_secs: u64,

    /// Maximum resident models allowed simultaneously (fail-closed safety bound).
    #[serde(default = "default_max_models")]
    pub max_models: usize,

    /// Ordered list of models to boot sequentially on startup. May be empty to
    /// boot an idle multi-model router ready for `POST /v1/models/load`.
    #[serde(default)]
    pub models: Vec<ModelSlotSpec>,
}

impl Default for MultiModelConfig {
    fn default() -> Self {
        Self {
            oom_guard_mb: DEFAULT_MULTI_MODEL_FLOOR_MIB,
            startup_warmup: true,
            drop_shard_page_cache: true,
            ready_timeout_secs: DEFAULT_READY_TIMEOUT_SECS,
            max_models: default_max_models(),
            models: Vec::new(),
        }
    }
}

fn default_oom_guard_mb() -> u64 {
    DEFAULT_MULTI_MODEL_FLOOR_MIB
}

fn default_true() -> bool {
    true
}

fn default_ready_timeout_secs() -> u64 {
    DEFAULT_READY_TIMEOUT_SECS
}

fn default_max_models() -> usize {
    8
}

/// Specification for a single co-resident model worker.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelSlotSpec {
    /// Public model ID exposed in `/v1/models` and matched against `"model"` in
    /// inference requests. Defaults to the path basename when omitted.
    #[serde(default)]
    pub name: String,

    /// Local checkpoint directory path or HuggingFace model ID.
    pub path: String,

    /// Optional alternate `flux-cli` binary path for this worker. Defaults to
    /// `std::env::current_exe()`.
    #[serde(default)]
    pub binary: Option<PathBuf>,

    /// Explicit `--kernel-target` override (e.g., `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`).
    #[serde(default)]
    pub kernel_target: Option<String>,

    /// Mark this slot as the default fallback model when a request omits `"model"`.
    #[serde(default)]
    pub default: bool,

    /// Enable `--qwen4-qsa` for Qwen4 contexts beyond 2048 tokens.
    #[serde(default)]
    pub qwen4_qsa: bool,

    /// Maximum sequence length (`--max-seq-len`).
    #[serde(default)]
    pub max_seq_len: Option<usize>,

    /// Maximum prefill tokens per chunk (`--max-prefill-tokens`).
    #[serde(default)]
    pub max_prefill_tokens: Option<usize>,

    /// Maximum concurrent sequences per decode step (`--max-batch-size`).
    #[serde(default)]
    pub max_batch_size: Option<usize>,

    /// Maximum queued/active sequences (`--max-num-seqs`).
    #[serde(default)]
    pub max_num_seqs: Option<usize>,

    /// Shared paged KV cache pool size in tokens (`--kv-pool-tokens`).
    #[serde(default)]
    pub kv_pool_tokens: Option<usize>,

    /// KV cache dtype (`bf16`, `fp8`, `nvfp4`).
    #[serde(default)]
    pub kv_cache_dtype: Option<String>,

    /// GPU memory utilization fraction (`0.0..=1.0`).
    #[serde(default)]
    pub gpu_memory_utilization: Option<f64>,

    /// Number of Marconi SSM snapshot slots (`--ssm-cache-slots`).
    #[serde(default)]
    pub ssm_cache_slots: Option<usize>,

    /// Enable `--dflash` speculative decoding.
    #[serde(default)]
    pub dflash: bool,

    /// Local path or HF ID for the `--draft-model` checkpoint.
    #[serde(default)]
    pub draft_model: Option<String>,

    /// Optional `--dflash-gamma` override.
    #[serde(default)]
    pub dflash_gamma: Option<usize>,

    /// Optional `--dflash-quantization` (`bf16` or `nvfp4`).
    #[serde(default)]
    pub dflash_quantization: Option<String>,

    /// Optional `--speculative-cuda-headroom-mb` override.
    #[serde(default)]
    pub speculative_cuda_headroom_mb: Option<usize>,

    /// Optional `--mtp-vocab` override.
    #[serde(default)]
    pub mtp_vocab: Option<usize>,

    /// Optional `--disable-thinking` flag.
    #[serde(default)]
    pub disable_thinking: bool,

    /// Optional `--tool-call-parser` format.
    #[serde(default)]
    pub tool_call_parser: Option<String>,

    /// Optional `--gpu-ordinal` override (defaults to parent's `--gpu-ordinal`).
    #[serde(default)]
    pub gpu_ordinal: Option<usize>,

    /// Operator-declared peak UMA footprint estimate (MiB) used by coordinated
    /// pre-load admission. When omitted, admission estimates from on-disk shard
    /// bytes (`1.25x` safetensors + drafter payload).
    #[serde(default)]
    pub estimated_footprint_mib: Option<u64>,

    /// Additional CLI flags forwarded verbatim to `flux-cli serve` (cannot
    /// include reserved control-plane flags such as `--port` or `--bind`).
    #[serde(default)]
    pub extra_args: Vec<String>,

    /// Isolated environment variables applied ONLY to this model's worker
    /// process (e.g., `ATLAS_QWEN4_*`, `ATLAS_FFN_M16_TRANSPOSED`).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

/// Restricted HTTP payload accepted by `POST /v1/models/load`.
///
/// Deliberately omits `binary`, `env`, and `extra_args` (manifest-only) and
/// uses `#[serde(deny_unknown_fields)]` so an HTTP admin caller can never spawn
/// arbitrary binaries, inject `LD_PRELOAD`, or override worker flags.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct HttpLoadSlotRequest {
    #[serde(default)]
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub kernel_target: Option<String>,
    #[serde(default)]
    pub default: bool,
    #[serde(default)]
    pub qwen4_qsa: bool,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub max_prefill_tokens: Option<usize>,
    #[serde(default)]
    pub max_batch_size: Option<usize>,
    #[serde(default)]
    pub max_num_seqs: Option<usize>,
    #[serde(default)]
    pub kv_pool_tokens: Option<usize>,
    #[serde(default)]
    pub kv_cache_dtype: Option<String>,
    #[serde(default)]
    pub gpu_memory_utilization: Option<f64>,
    #[serde(default)]
    pub ssm_cache_slots: Option<usize>,
    #[serde(default)]
    pub dflash: bool,
    #[serde(default)]
    pub draft_model: Option<String>,
    #[serde(default)]
    pub dflash_gamma: Option<usize>,
    #[serde(default)]
    pub dflash_quantization: Option<String>,
    #[serde(default)]
    pub speculative_cuda_headroom_mb: Option<usize>,
    #[serde(default)]
    pub mtp_vocab: Option<usize>,
    #[serde(default)]
    pub disable_thinking: bool,
    #[serde(default)]
    pub tool_call_parser: Option<String>,
    #[serde(default)]
    pub gpu_ordinal: Option<usize>,
    #[serde(default)]
    pub estimated_footprint_mib: Option<u64>,
}

impl HttpLoadSlotRequest {
    /// Convert a validated network load request into an internal [`ModelSlotSpec`]
    /// with zero arbitrary binary, env, or extra_args injection.
    #[must_use]
    pub fn into_slot_spec(self) -> ModelSlotSpec {
        ModelSlotSpec {
            name: self.name,
            path: self.path,
            binary: None,
            kernel_target: self.kernel_target,
            default: self.default,
            qwen4_qsa: self.qwen4_qsa,
            max_seq_len: self.max_seq_len,
            max_prefill_tokens: self.max_prefill_tokens,
            max_batch_size: self.max_batch_size,
            max_num_seqs: self.max_num_seqs,
            kv_pool_tokens: self.kv_pool_tokens,
            kv_cache_dtype: self.kv_cache_dtype,
            gpu_memory_utilization: self.gpu_memory_utilization,
            ssm_cache_slots: self.ssm_cache_slots,
            dflash: self.dflash,
            draft_model: self.draft_model,
            dflash_gamma: self.dflash_gamma,
            dflash_quantization: self.dflash_quantization,
            speculative_cuda_headroom_mb: self.speculative_cuda_headroom_mb,
            mtp_vocab: self.mtp_vocab,
            disable_thinking: self.disable_thinking,
            tool_call_parser: self.tool_call_parser,
            gpu_ordinal: self.gpu_ordinal,
            estimated_footprint_mib: self.estimated_footprint_mib,
            extra_args: Vec::new(),
            env: BTreeMap::new(),
        }
    }
}

impl ModelSlotSpec {
    /// Returns `true` if this slot enables the single-tenant Qwen4 seqstate cache.
    #[must_use]
    pub(crate) fn env_enables_seqstate_cache(&self) -> bool {
        for key in ["ATLAS_QWEN4_SEQSTATE_CACHE", "FLUX_QWEN4_SEQSTATE_CACHE"] {
            if let Some(val) = self.env.get(key) {
                let norm = val.trim().to_ascii_lowercase();
                if matches!(norm.as_str(), "1" | "true" | "yes" | "on") {
                    return true;
                }
            }
        }
        false
    }
    /// Resolve the canonical served model name (explicit `name`, falling back
    /// to the trimmed path basename).
    #[must_use]
    pub fn resolved_name(&self) -> String {
        let trimmed = self.name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        derive_model_name(&self.path)
    }

    /// Validate this slot's configuration fail-closed before any process spawn.
    ///
    /// # Errors
    /// Returns an error describing every invalid field, reserved flag, or
    /// malformed environment variable.
    pub fn validate(&self) -> Result<()> {
        let name = self.resolved_name();
        if name.is_empty() {
            bail!("model slot has empty name and path");
        }
        if name.chars().any(|c| c.is_control() || c == '\0') {
            bail!("model name {name:?} contains control characters");
        }
        if self.path.trim().is_empty() {
            bail!("model slot {name:?} has empty path");
        }
        if self.max_seq_len == Some(0) {
            bail!("model slot {name:?}: max_seq_len must be >= 1");
        }
        if self.max_batch_size == Some(0) {
            bail!("model slot {name:?}: max_batch_size must be >= 1");
        }
        if self.max_num_seqs == Some(0) {
            bail!("model slot {name:?}: max_num_seqs must be >= 1");
        }
        if self.kv_pool_tokens == Some(0) {
            bail!("model slot {name:?}: kv_pool_tokens must be >= 1");
        }
        if self.estimated_footprint_mib == Some(0) {
            bail!("model slot {name:?}: estimated_footprint_mib must be >= 1");
        }
        if let Some(util) = self.gpu_memory_utilization
            && (!util.is_finite() || !(0.0..=1.0).contains(&util))
        {
            bail!("model slot {name:?}: gpu_memory_utilization must be in 0.0..=1.0, got {util}");
        }
        if let Some(dtype) = self.kv_cache_dtype.as_deref()
            && !matches!(dtype, "bf16" | "fp8" | "nvfp4")
        {
            bail!("model slot {name:?}: kv_cache_dtype {dtype:?} must be one of: bf16, fp8, nvfp4");
        }
        if self.dflash
            && self
                .draft_model
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            bail!("model slot {name:?}: dflash=true requires a non-empty draft_model");
        }
        if let Some(dq) = self.dflash_quantization.as_deref()
            && !matches!(dq, "bf16" | "nvfp4")
        {
            bail!("model slot {name:?}: dflash_quantization {dq:?} must be one of: bf16, nvfp4");
        }
        if let Some(bin) = self.binary.as_deref()
            && !bin.is_file()
        {
            bail!(
                "model slot {name:?}: custom binary '{}' does not exist or is not a file",
                bin.display()
            );
        }
        for arg in &self.extra_args {
            let flag = arg.split('=').next().unwrap_or(arg.as_str());
            if RESERVED_WORKER_FLAGS.contains(&flag) {
                bail!(
                    "model slot {name:?}: extra_args may not set reserved control-plane flag {flag:?}"
                );
            }
        }
        for (k, v) in &self.env {
            if k.trim().is_empty() || k.contains('=') || k.contains('\0') {
                bail!("model slot {name:?}: invalid environment variable name {k:?}");
            }
            if RESERVED_SAFETY_ENV_KEYS
                .iter()
                .any(|r| r.eq_ignore_ascii_case(k.trim()))
            {
                bail!(
                    "model slot {name:?}: environment variable {k:?} is reserved by the multi-model supervisor"
                );
            }
            if v.contains('\0') {
                bail!("model slot {name:?}: environment variable {k:?} contains NUL byte");
            }
        }
        Ok(())
    }

    /// Build the exact `flux-cli serve` worker argument vector for loopback
    /// port `worker_port`, enforcing `floor_mib` via `--oom-guard-mb`.
    #[must_use]
    pub fn build_worker_argv(
        &self,
        worker_port: u16,
        default_gpu_ordinal: usize,
        floor_mib: u64,
        cache_dir: Option<&Path>,
    ) -> Vec<String> {
        let mut argv = vec![
            "serve".to_string(),
            self.path.clone(),
            "--model-name".to_string(),
            self.resolved_name(),
            "--bind".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            worker_port.to_string(),
            "--gpu-ordinal".to_string(),
            self.gpu_ordinal.unwrap_or(default_gpu_ordinal).to_string(),
            "--oom-guard-mb".to_string(),
            floor_mib.to_string(),
            "--no-tui".to_string(),
        ];

        if let Some(dir) = cache_dir {
            argv.push("--cache-dir".to_string());
            argv.push(dir.display().to_string());
        }
        if let Some(kt) = self.kernel_target.as_deref() {
            argv.push("--kernel-target".to_string());
            argv.push(kt.to_string());
        }
        if self.qwen4_qsa {
            argv.push("--qwen4-qsa".to_string());
        }
        if let Some(v) = self.max_seq_len {
            argv.push("--max-seq-len".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.max_prefill_tokens {
            argv.push("--max-prefill-tokens".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.max_batch_size {
            argv.push("--max-batch-size".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.max_num_seqs {
            argv.push("--max-num-seqs".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.kv_pool_tokens {
            argv.push("--kv-pool-tokens".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.kv_cache_dtype.as_deref() {
            argv.push("--kv-cache-dtype".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.gpu_memory_utilization {
            argv.push("--gpu-memory-utilization".to_string());
            argv.push(v.to_string());
        }
        if let Some(v) = self.ssm_cache_slots {
            argv.push("--ssm-cache-slots".to_string());
            argv.push(v.to_string());
        }
        if self.dflash {
            argv.push("--dflash".to_string());
        }
        if let Some(dm) = self.draft_model.as_deref() {
            argv.push("--draft-model".to_string());
            argv.push(dm.to_string());
        }
        if let Some(g) = self.dflash_gamma {
            argv.push("--dflash-gamma".to_string());
            argv.push(g.to_string());
        }
        if let Some(dq) = self.dflash_quantization.as_deref() {
            argv.push("--dflash-quantization".to_string());
            argv.push(dq.to_string());
        }
        if let Some(hm) = self.speculative_cuda_headroom_mb {
            argv.push("--speculative-cuda-headroom-mb".to_string());
            argv.push(hm.to_string());
        }
        if let Some(mv) = self.mtp_vocab {
            argv.push("--mtp-vocab".to_string());
            argv.push(mv.to_string());
        }
        if self.disable_thinking {
            argv.push("--disable-thinking".to_string());
        }
        if let Some(tp) = self.tool_call_parser.as_deref() {
            argv.push("--tool-call-parser".to_string());
            argv.push(tp.to_string());
        }
        argv.extend(self.extra_args.iter().cloned());
        argv
    }
}

impl MultiModelConfig {
    /// Parse and validate a TOML multi-model manifest from a string.
    ///
    /// # Errors
    /// Returns a parse or validation error if the TOML is malformed or violates
    /// safety invariants.
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let mut cfg: Self = toml::from_str(raw).context("parsing multi-model TOML manifest")?;
        cfg.normalize_and_validate()?;
        Ok(cfg)
    }

    /// Read, parse, and validate a TOML multi-model manifest from disk.
    ///
    /// # Errors
    /// Returns an I/O, parse, or validation error.
    pub fn from_toml_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading multi-model config '{}'", path.display()))?;
        Self::from_toml_str(&raw)
            .with_context(|| format!("validating multi-model config '{}'", path.display()))
    }

    /// Build a [`MultiModelConfig`] from CLI `ServeArgs` when `--models-config`
    /// or `--co-model` is active.
    ///
    /// `explicit_arg_ids` lists every `ServeArgs` clap argument ID supplied on
    /// the command line or via clap `env = ...` bindings; any ID outside the
    /// explicit mode allowlist fails closed instead of being silently dropped.
    ///
    /// # Errors
    /// Returns an error if the manifest or CLI flags are inconsistent, invalid,
    /// or include unforwarded flags.
    pub fn from_serve_args(args: &ServeArgs, explicit_arg_ids: &[String]) -> Result<Self> {
        if let Some(ref path) = args.models_config {
            validate_explicit_serve_args(true, explicit_arg_ids)?;
            let mut cfg = Self::from_toml_file(path)?;
            // Explicit CLI --oom-guard-mb above default overrides manifest floor upwards.
            let cli_floor = args.oom_guard_mb as u64;
            if cli_floor > cfg.oom_guard_mb {
                cfg.oom_guard_mb = cli_floor;
            }
            cfg.normalize_and_validate()?;
            return Ok(cfg);
        }

        validate_explicit_serve_args(false, explicit_arg_ids)?;

        let primary_path = args
            .model_from_path
            .as_ref()
            .map(|p| p.display().to_string())
            .or_else(|| args.model.clone())
            .ok_or_else(|| {
                anyhow::anyhow!("--co-model requires a primary MODEL or --model-from-path argument")
            })?;

        // C4(c): Without an explicit --kv-pool-tokens bound, the primary worker sizes
        // its KV cache from gpu_memory_utilization and can starve co-resident models.
        if args.kv_pool_tokens.is_none() {
            bail!(
                "--co-model requires an explicit --kv-pool-tokens <N> so the primary worker \
                 leaves UMA headroom for co-resident models (or use --models-config <TOML>)"
            );
        }

        // C4(a): Forward operator-exported ATLAS_*/FLUX_* tuning keys (excluding reserved
        // safety/auth keys) to the primary slot so --co-model preserves primary routing.
        // Uses `vars_os()` so non-UTF-8 environment entries never panic.
        let mut primary_env = BTreeMap::new();
        for (raw_k, raw_v) in std::env::vars_os() {
            let (Some(k), Some(v)) = (raw_k.to_str(), raw_v.to_str()) else {
                continue;
            };
            let is_engine_key = k.starts_with("ATLAS_") || k.starts_with("FLUX_");
            if !is_engine_key {
                continue;
            }
            if RESERVED_SAFETY_ENV_KEYS
                .iter()
                .any(|r| r.eq_ignore_ascii_case(k))
                || matches!(
                    k,
                    "FLUX_RECIPE"
                        | "FLUX_ADMIN_TOKEN_FILE"
                        | "ATLAS_ADMIN_TOKEN_FILE"
                        | "ATLAS_SWAP_PROFILE_ENV_KEYS"
                )
            {
                continue;
            }
            primary_env.insert(k.to_string(), v.to_string());
        }
        if !primary_env.is_empty() {
            tracing::info!(
                forwarded_env_count = primary_env.len(),
                "forwarding operator ATLAS_*/FLUX_* tuning keys to primary --co-model slot"
            );
        }

        let primary = ModelSlotSpec {
            name: args
                .model_name
                .clone()
                .unwrap_or_else(|| derive_model_name(&primary_path)),
            path: primary_path,
            binary: None,
            kernel_target: args.kernel_target.clone(),
            default: true,
            qwen4_qsa: args.qwen4_qsa,
            max_seq_len: Some(args.max_seq_len),
            max_prefill_tokens: Some(args.max_prefill_tokens),
            max_batch_size: Some(args.max_batch_size),
            max_num_seqs: Some(args.max_num_seqs),
            kv_pool_tokens: args.kv_pool_tokens,
            kv_cache_dtype: args.kv_cache_dtype.clone(),
            gpu_memory_utilization: Some(args.gpu_memory_utilization),
            ssm_cache_slots: Some(args.ssm_cache_slots),
            dflash: args.dflash,
            draft_model: args.draft_model.clone(),
            dflash_gamma: args.dflash_gamma,
            dflash_quantization: Some(args.dflash_quantization.clone()),
            speculative_cuda_headroom_mb: Some(args.speculative_cuda_headroom_mb),
            mtp_vocab: usize::try_from(args.mtp_vocab).ok(),
            disable_thinking: args.disable_thinking,
            tool_call_parser: args.tool_call_parser.clone(),
            gpu_ordinal: Some(args.gpu_ordinal),
            estimated_footprint_mib: None,
            extra_args: Vec::new(),
            env: primary_env,
        };

        let mut models = vec![primary];
        for raw_spec in &args.co_model {
            let (name, path) = parse_co_model_spec(raw_spec)?;
            models.push(ModelSlotSpec {
                name,
                path,
                binary: None,
                kernel_target: None,
                default: false,
                qwen4_qsa: false,
                max_seq_len: Some(args.max_seq_len.min(16_384)),
                max_prefill_tokens: Some(args.max_prefill_tokens.min(4_096)),
                max_batch_size: Some(args.max_batch_size.min(2)),
                max_num_seqs: Some(args.max_num_seqs.min(4)),
                kv_pool_tokens: args.kv_pool_tokens.or(Some(args.max_seq_len.min(16_384))),
                kv_cache_dtype: args.kv_cache_dtype.clone(),
                gpu_memory_utilization: Some(args.gpu_memory_utilization),
                ssm_cache_slots: Some(0),
                dflash: false,
                draft_model: None,
                dflash_gamma: None,
                dflash_quantization: None,
                speculative_cuda_headroom_mb: None,
                mtp_vocab: None,
                disable_thinking: args.disable_thinking,
                tool_call_parser: None,
                gpu_ordinal: Some(args.gpu_ordinal),
                estimated_footprint_mib: None,
                extra_args: Vec::new(),
                env: BTreeMap::new(),
            });
        }

        let mut cfg = Self {
            oom_guard_mb: (args.oom_guard_mb as u64).max(DEFAULT_MULTI_MODEL_FLOOR_MIB),
            startup_warmup: true,
            drop_shard_page_cache: true,
            ready_timeout_secs: DEFAULT_READY_TIMEOUT_SECS,
            max_models: default_max_models().max(models.len()),
            models,
        };
        cfg.normalize_and_validate()?;
        Ok(cfg)
    }

    /// Normalize names and enforce all cross-slot invariants fail-closed.
    ///
    /// # Errors
    /// Returns an error on floor violation, duplicate names, multiple defaults,
    /// or slot validation failures.
    pub fn normalize_and_validate(&mut self) -> Result<()> {
        if self.oom_guard_mb < HARD_MIN_FLOOR_MIB {
            bail!(
                "multi-model oom_guard_mb ({} MiB) is below hard minimum safety floor ({} MiB)",
                self.oom_guard_mb,
                HARD_MIN_FLOOR_MIB
            );
        }
        if self.max_models == 0 {
            bail!("multi-model max_models must be >= 1");
        }
        if self.ready_timeout_secs == 0 {
            bail!("multi-model ready_timeout_secs must be >= 1");
        }
        if self.models.len() > self.max_models {
            bail!(
                "multi-model config declares {} models, exceeding max_models={}",
                self.models.len(),
                self.max_models
            );
        }

        let mut seen = BTreeSet::new();
        let mut defaults = 0usize;
        for slot in &mut self.models {
            slot.name = slot.resolved_name();
            slot.validate()?;
            if !seen.insert(slot.name.clone()) {
                bail!("duplicate model name {:?} in multi-model config", slot.name);
            }
            if slot.default {
                defaults += 1;
            }
        }
        if defaults > 1 {
            bail!("multi-model config marks {defaults} models as default=true; at most 1 allowed");
        }
        if defaults == 0
            && let Some(first) = self.models.first_mut()
        {
            first.default = true;
        }
        Ok(())
    }
}

/// Parse a `--co-model` argument of the form `<PATH>` or `<NAME>=<PATH>`.
///
/// # Errors
/// Returns an error if the spec is empty or either side of `=` is empty.
pub(crate) fn parse_co_model_spec(raw: &str) -> Result<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--co-model value must not be empty");
    }
    if let Some((lhs, rhs)) = trimmed.split_once('=') {
        let name = lhs.trim();
        let path = rhs.trim();
        if name.is_empty() || path.is_empty() {
            bail!("--co-model {raw:?}: expected '<NAME>=<PATH>' with non-empty name and path");
        }
        Ok((name.to_string(), path.to_string()))
    } else {
        Ok((derive_model_name(trimmed), trimmed.to_string()))
    }
}

/// Derive a clean default served model name from a local path or HF repo ID.
#[must_use]
pub(crate) fn derive_model_name(raw_path: &str) -> String {
    let trimmed = raw_path.trim().trim_end_matches('/');
    Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed)
        .to_string()
}
