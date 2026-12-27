// SPDX-License-Identifier: AGPL-3.0-only

//! Interactive and scripted CLI model lifecycle commands:
//! - `flux-cli models`  — inspect live server state & local/HF model catalog
//! - `flux-cli offload` — fail-closed offload to 0 GiB idle while keeping the server up
//! - `flux-cli switch`  — interactive or scripted offload-before-load / atomic model switcher

use std::fmt::Write as _;
use std::io::{self, BufRead, Write as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use spark_model::weight_map::variant_delta::{VariantDeltaPackReader, VariantDeltaSummary};

use crate::api::model_control::{CatalogResponse, SwitchRequest};
use crate::main_modules::model_catalog::{self, CatalogEntry, DrafterSelection};

const HTTP_PROBE_TIMEOUT_SECS: u64 = 5;
const HTTP_CONTROL_TIMEOUT_SECS: u64 = 30;
const POLL_INTERVAL: Duration = Duration::from_millis(250);
const POST_ACCEPT_SETTLE: Duration = Duration::from_millis(500);

/// CLI arguments for `flux-cli models`.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct ModelsArgs {
    /// Model directory to scan first (in addition to env vars, `$HOME/models`, and HF cache).
    #[arg(long, value_name = "PATH")]
    pub models_dir: Option<PathBuf>,

    /// Server host to query for live status.
    #[arg(long, default_value = "127.0.0.1", value_name = "HOST")]
    pub host: String,

    /// Server port to query for live status.
    #[arg(long, default_value_t = 8899, value_name = "PORT")]
    pub port: u16,

    /// Emit machine-readable JSON instead of a formatted table.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// CLI arguments for `flux-cli offload`.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct OffloadArgs {
    /// Running server host.
    #[arg(long, default_value = "127.0.0.1", value_name = "HOST")]
    pub host: String,

    /// Running server port.
    #[arg(long, default_value_t = 8899, value_name = "PORT")]
    pub port: u16,

    /// Unload only this named model on a multi-model server, keeping sibling models live.
    /// Omit to unload all resident models to 0 GiB idle.
    #[arg(long, value_name = "NAME")]
    pub model: Option<String>,

    /// Maximum seconds to wait for the server to return in 0 GiB idle mode.
    #[arg(long, default_value_t = 120, value_name = "SECS")]
    pub timeout: u64,
}

/// CLI arguments for `flux-cli load` (co-load an additional model into a running
/// native multi-model server via `POST /v1/models/load`).
#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct LoadArgs {
    /// Local checkpoint directory path or HuggingFace model ID to co-load.
    #[arg(value_name = "MODEL")]
    pub path: String,

    /// Public served model name exposed in `/v1/models` (defaults to path basename).
    #[arg(long, alias = "served-model-name", value_name = "NAME")]
    pub model_name: Option<String>,

    /// Explicit `--kernel-target` override for the spawned worker.
    #[arg(long, value_name = "TARGET")]
    pub kernel_target: Option<String>,

    /// Mark the loaded model as the default fallback model.
    #[arg(long, default_value_t = false)]
    pub default: bool,

    /// Enable `--qwen4-qsa` for Qwen4 contexts > 2048.
    #[arg(long, default_value_t = false)]
    pub qwen4_qsa: bool,

    /// Maximum sequence length (`--max-seq-len`).
    #[arg(long, value_name = "N")]
    pub max_seq_len: Option<usize>,

    /// Maximum prefill tokens per chunk (`--max-prefill-tokens`).
    #[arg(long, value_name = "N")]
    pub max_prefill_tokens: Option<usize>,

    /// Maximum concurrent sequences per decode step (`--max-batch-size`).
    #[arg(long, value_name = "N")]
    pub max_batch_size: Option<usize>,

    /// Shared KV pool size in tokens (`--kv-pool-tokens`).
    #[arg(long, value_name = "N")]
    pub kv_pool_tokens: Option<usize>,

    /// KV cache dtype (`bf16`, `fp8`, `nvfp4`).
    #[arg(long, value_name = "DTYPE")]
    pub kv_cache_dtype: Option<String>,

    /// GPU memory utilization fraction (`0.0..=1.0`).
    #[arg(long, value_name = "FRAC")]
    pub gpu_memory_utilization: Option<f64>,

    /// Enable `--dflash` speculative decoding.
    #[arg(long, default_value_t = false)]
    pub dflash: bool,

    /// Local path or HF ID for the `--draft-model` checkpoint.
    #[arg(long, value_name = "PATH")]
    pub draft_model: Option<String>,

    /// Optional `--dflash-gamma` override.
    #[arg(long, value_name = "N")]
    pub dflash_gamma: Option<usize>,

    /// Optional `--dflash-quantization` (`bf16` or `nvfp4`).
    #[arg(long, value_name = "QUANT")]
    pub dflash_quantization: Option<String>,

    /// Explicit peak UMA footprint estimate (MiB) for pre-load admission.
    #[arg(long, value_name = "MIB")]
    pub estimated_footprint_mib: Option<u64>,

    /// Running multi-model server host.
    #[arg(long, default_value = "127.0.0.1", value_name = "HOST")]
    pub host: String,

    /// Running multi-model server port.
    #[arg(long, default_value_t = 8899, value_name = "PORT")]
    pub port: u16,

    /// Maximum seconds to wait for the model worker to boot and warm up.
    #[arg(long, default_value_t = 360, value_name = "SECS")]
    pub timeout: u64,

    /// Emit raw JSON response from `/v1/models/load`.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// CLI arguments for `flux-cli switch`.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct SwitchArgs {
    /// Target model (1-based catalog index, name, unambiguous substring, or local path).
    /// Omit to open the interactive switcher.
    #[arg(value_name = "MODEL")]
    pub model: Option<String>,

    /// Model directory to scan first.
    #[arg(long, value_name = "PATH")]
    pub models_dir: Option<PathBuf>,

    /// Server host.
    #[arg(long, default_value = "127.0.0.1", value_name = "HOST")]
    pub host: String,

    /// Server port.
    #[arg(long, default_value_t = 8899, value_name = "PORT")]
    pub port: u16,

    /// Offload the currently loaded model to 0 GiB idle before loading the target model.
    #[arg(long, default_value_t = false)]
    pub offload_first: bool,

    /// Disable automatic drafter pairing (`--dflash` is omitted).
    #[arg(long, default_value_t = false, conflicts_with = "draft_model")]
    pub no_drafter: bool,

    /// Explicit drafter checkpoint path (overrides automatic pairing).
    #[arg(long, value_name = "PATH", conflicts_with = "no_drafter")]
    pub draft_model: Option<PathBuf>,

    /// Override `--max-seq-len` on the target server.
    #[arg(long, value_name = "N")]
    pub max_seq_len: Option<usize>,

    /// Override `--max-batch-size` on the target server.
    #[arg(long, value_name = "N")]
    pub max_batch_size: Option<usize>,

    /// Override `--kv-cache-dtype` on the target server.
    #[arg(long, value_name = "DTYPE")]
    pub kv_cache_dtype: Option<String>,

    /// Return immediately after the server accepts the switch without polling for readiness.
    #[arg(long, default_value_t = false)]
    pub no_wait: bool,

    /// Maximum seconds to wait for the target model to become ready.
    #[arg(long, default_value_t = 300, value_name = "SECS")]
    pub timeout: u64,

    /// Optional `FLXD01` multi-variant delta pack (`.flxd`) to validate before switching.
    #[arg(long, value_name = "PATH")]
    pub delta_pack: Option<PathBuf>,
}

fn build_http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build()
        .into()
}

fn env_api_key() -> Option<String> {
    std::env::var("FLUX_API_KEY")
        .ok()
        .or_else(|| std::env::var("ATLAS_API_KEY").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    trimmed.eq_ignore_ascii_case("localhost")
        || trimmed
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

fn read_local_admin_token_from(paths: &[PathBuf]) -> Option<String> {
    for path in paths {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let token = raw.trim();
            if !token.is_empty() {
                return Some(token.to_string());
            }
        }
    }
    None
}

fn read_local_admin_token(port: u16) -> Option<String> {
    read_local_admin_token_from(&crate::runtime_settings::local_admin::candidate_paths(port))
}

fn attach_write_auth<B>(
    mut req: ureq::RequestBuilder<B>,
    host: &str,
    port: u16,
    api_key: Option<&str>,
    local_admin_token: Option<&str>,
) -> ureq::RequestBuilder<B> {
    if let Some(tok) = api_key {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    if is_loopback_host(host) {
        if let Some(tok) = local_admin_token {
            req = req.header(crate::runtime_settings::local_admin::HEADER, tok);
        } else if let Some(tok) = read_local_admin_token(port) {
            req = req.header(crate::runtime_settings::local_admin::HEADER, &tok);
        }
    }
    req
}

fn percent_encode_query(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// Format `host:port` for HTTP URLs and status output, bracketing bare IPv6 literals
/// (e.g. `::1` -> `[::1]:8899`) while avoiding double-bracketing `[::1]`.
#[must_use]
pub(crate) fn format_host_port(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') {
        format!("{trimmed}:{port}")
    } else if trimmed.contains(':') {
        format!("[{trimmed}]:{port}")
    } else {
        format!("{trimmed}:{port}")
    }
}

fn catalog_url(host: &str, port: u16, models_dir: Option<&Path>) -> String {
    let base = format!("http://{}/v1/models/catalog", format_host_port(host, port));
    match models_dir {
        Some(dir) => format!(
            "{base}?models_dir={}",
            percent_encode_query(&dir.to_string_lossy())
        ),
        None => base,
    }
}

fn is_server_not_running_error(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::ConnectionFailed => true,
        ureq::Error::Io(io_err) => io_err.kind() == io::ErrorKind::ConnectionRefused,
        _ => false,
    }
}

fn extract_error_message(body: &str, status: u16) -> String {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(body)
        && let Some(msg) = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(serde_json::Value::as_str)
    {
        return format!("HTTP {status}: {msg}");
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {trimmed}")
    }
}

fn fetch_live_catalog(
    agent: &ureq::Agent,
    host: &str,
    port: u16,
    models_dir: Option<&Path>,
    api_key: Option<&str>,
) -> Option<Result<CatalogResponse>> {
    let url = catalog_url(host, port, models_dir);
    let mut req = agent.get(&url);
    if let Some(tok) = api_key {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut res = match req.call() {
        Ok(r) => r,
        Err(err) if is_server_not_running_error(&err) => return None,
        Err(err) => return Some(Err(anyhow::anyhow!("querying {url}: {err}"))),
    };
    let status = res.status().as_u16();
    let body = match res.body_mut().read_to_string() {
        Ok(b) => b,
        Err(err) => return Some(Err(anyhow::anyhow!("reading catalog response: {err}"))),
    };
    if status != 200 {
        return Some(Err(anyhow::anyhow!(extract_error_message(&body, status))));
    }
    Some(serde_json::from_str(&body).context("parsing /v1/models/catalog JSON"))
}

fn local_catalog_fallback(models_dir: Option<&Path>) -> CatalogResponse {
    let snap = model_catalog::scan_catalog(models_dir, None);
    let (mem_available_mib, mem_total_mib) = model_catalog::read_host_meminfo_mib();
    CatalogResponse {
        status: "not_running".to_string(),
        active_model: None,
        active_path: None,
        active_drafter: None,
        mem_available_mib,
        mem_total_mib,
        models: snap.models,
        drafters: snap.drafters,
    }
}

fn format_size_gib(bytes: u64) -> String {
    const MIB_BYTES: u64 = 1024 * 1024;
    const GIB_BYTES: u64 = 1024 * 1024 * 1024;
    if bytes == 0 {
        "-".to_string()
    } else if bytes < MIB_BYTES {
        "<1 MiB".to_string()
    } else if bytes >= GIB_BYTES {
        format!("{:.1} GiB", bytes as f64 / GIB_BYTES as f64)
    } else {
        format!("{:.0} MiB", bytes as f64 / MIB_BYTES as f64)
    }
}

fn format_mem_gib(avail_mib: Option<u64>, total_mib: Option<u64>) -> String {
    match (avail_mib, total_mib) {
        (Some(a), Some(t)) => format!("{:.1} / {:.1} GiB", a as f64 / 1024.0, t as f64 / 1024.0),
        (Some(a), None) => format!("{:.1} GiB", a as f64 / 1024.0),
        _ => "unavailable".to_string(),
    }
}

fn status_badge(entry: &CatalogEntry) -> &'static str {
    if entry.active {
        "* LIVE"
    } else if !entry.has_weights {
        "no-wts"
    } else if entry.kernel_supported {
        "ready"
    } else {
        "no-kern"
    }
}

fn uncensored_badge(entry: &CatalogEntry) -> &'static str {
    if entry.uncensored {
        "uncensored"
    } else {
        "standard"
    }
}

fn display_label_with_mode(entry: &CatalogEntry) -> String {
    if entry.uncensored {
        format!("{} [uncensored]", entry.name)
    } else {
        entry.name.clone()
    }
}

fn active_display_label(resp: &CatalogResponse, fallback: &str) -> String {
    if let Some(active_entry) = resp.models.iter().find(|m| m.active) {
        return display_label_with_mode(active_entry);
    }
    match resp.active_model.as_deref() {
        Some(active_model) => {
            if model_catalog::detect_uncensored(active_model, resp.active_path.as_deref()) {
                format!("{active_model} [uncensored]")
            } else {
                active_model.to_string()
            }
        }
        None => fallback.to_string(),
    }
}

fn truncate_cell(s: &str, max_width: usize) -> String {
    if s.chars().count() <= max_width {
        return s.to_string();
    }
    if max_width <= 3 {
        return ".".repeat(max_width);
    }
    let prefix: String = s.chars().take(max_width - 3).collect();
    format!("{prefix}...")
}

/// Format a catalog snapshot into a crisp human-readable table.
#[must_use]
pub(crate) fn format_catalog_table(
    resp: &CatalogResponse,
    models: &[CatalogEntry],
    host: &str,
    port: u16,
    server_reachable: bool,
) -> String {
    let mut out = String::with_capacity(1024);
    let addr = format_host_port(host, port);
    let server_line = if !server_reachable {
        format!("NOT RUNNING on {addr}")
    } else if resp.status == "serving" {
        let name = active_display_label(resp, "<unknown>");
        match resp.active_drafter.as_deref() {
            Some(d) => format!("LIVE: {name} on {addr}  (drafter: {d})"),
            None => format!("LIVE: {name} on {addr}"),
        }
    } else {
        format!("IDLE (0 GiB GPU) on {addr}")
    };
    let mem_line = format_mem_gib(resp.mem_available_mib, resp.mem_total_mib);

    let _ = writeln!(out, "Flux Models  |  {server_line}");
    let _ = writeln!(out, "Memory       |  MemAvailable: {mem_line}");
    let _ = writeln!(out);

    if models.is_empty() {
        let _ = writeln!(out, "  (no local or HF-cached models found)");
        return out;
    }

    let name_w = models
        .iter()
        .map(|m| m.name.chars().count())
        .max()
        .unwrap_or(5)
        .clamp(12, 48);
    let arch_w = models
        .iter()
        .map(|m| m.model_type.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(8, 20);
    let quant_w = models
        .iter()
        .map(|m| m.quant.chars().count())
        .max()
        .unwrap_or(5)
        .clamp(8, 18);

    let _ = writeln!(
        out,
        "{:>3}  {:<7}  {:<name_w$}  {:<10}  {:<arch_w$}  {:<quant_w$}  {:>9}  Drafter",
        "#", "Status", "Model", "Mode", "Arch", "Quant", "Size"
    );
    let _ = writeln!(
        out,
        "{}",
        "-".repeat(3 + 2 + 7 + 2 + name_w + 2 + 10 + 2 + arch_w + 2 + quant_w + 2 + 9 + 2 + 24)
    );

    for (idx, m) in models.iter().enumerate() {
        let drafter = m.drafter_label.as_deref().unwrap_or("-");
        let size = format_size_gib(m.size_bytes);
        let name_cell = truncate_cell(&m.name, name_w);
        let arch_cell = truncate_cell(&m.model_type, arch_w);
        let quant_cell = truncate_cell(&m.quant, quant_w);
        let _ = writeln!(
            out,
            "{:>3}  {:<7}  {:<name_w$}  {:<10}  {:<arch_w$}  {:<quant_w$}  {:>9}  {}",
            idx + 1,
            status_badge(m),
            name_cell,
            uncensored_badge(m),
            arch_cell,
            quant_cell,
            size,
            drafter,
        );
    }
    out
}

/// Open and fail-closed validate a `FLXD01` multi-variant delta pack on disk.
///
/// # Errors
/// Returns an error if the file does not exist or fails `FLXD01` magic, bounds, or SHA-256 checks.
pub(crate) fn inspect_delta_pack(path: &Path) -> Result<VariantDeltaSummary> {
    let reader = VariantDeltaPackReader::open(path)
        .with_context(|| format!("validating FLXD01 delta pack '{}'", path.display()))?;
    Ok(reader.summary())
}

/// Format verified `FLXD01` base -> target variant metadata for CLI status output.
#[must_use]
pub(crate) fn format_delta_pack_status(path: &Path, summary: &VariantDeltaSummary) -> String {
    const GIB_F64: f64 = (1024u64 * 1024 * 1024) as f64;
    let delta_gib = summary.archive_bytes as f64 / GIB_F64;
    let human_size = format_size_gib(summary.archive_bytes);
    let label = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| path.to_string_lossy());
    let mut out = String::with_capacity(256);
    let _ = writeln!(
        out,
        "FLXD01 Delta |  {} -> {} ({label})",
        summary.base_model_name, summary.target_model_name
    );
    let _ = writeln!(
        out,
        "             |  Delta: {delta_gib:.3} GiB ({human_size}) | Compression: {:.2}x | Tensors: {} total ({} identical skipped, {} modular, {} raw)",
        summary.compression_ratio(),
        summary.total_tensors,
        summary.identical_tensors,
        summary.modular_delta_tensors,
        summary.raw_replace_tensors,
    );
    let _ = writeln!(
        out,
        "             |  Base SHA-256: {}",
        summary.base_merkle_hex()
    );
    out
}

/// Discover sorted `.flxd` variant delta packs directly inside `dir`.
#[must_use]
pub(crate) fn discover_delta_packs_in_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut packs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("flxd"))
        })
        .collect();
    packs.sort();
    packs
}

/// Format a status summary block for any `.flxd` variant delta packs found in `packs`.
#[must_use]
pub(crate) fn format_discovered_delta_packs(packs: &[PathBuf]) -> String {
    if packs.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out);
    for pack in packs {
        match inspect_delta_pack(pack) {
            Ok(summary) => out.push_str(&format_delta_pack_status(pack, &summary)),
            Err(err) => {
                let _ = writeln!(out, "FLXD01 Delta |  INVALID ({}): {err:#}", pack.display());
            }
        }
    }
    out
}

fn fetch_multi_model_health(
    agent: &ureq::Agent,
    host: &str,
    port: u16,
) -> Option<serde_json::Value> {
    let url = format!("http://{}/health", format_host_port(host, port));
    let mut res = agent.get(&url).call().ok()?;
    if res.status().as_u16() != 200 {
        return None;
    }
    let body = res.body_mut().read_to_string().ok()?;
    let val: serde_json::Value = serde_json::from_str(&body).ok()?;
    (val.get("mode").and_then(serde_json::Value::as_str) == Some("multi-model")).then_some(val)
}

fn format_multi_model_table(health: &serde_json::Value, host: &str, port: u16) -> String {
    let mut out = String::with_capacity(512);
    let addr = format_host_port(host, port);
    let models = health
        .get("models")
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let avail = health
        .get("mem_available_mib")
        .and_then(serde_json::Value::as_u64);
    let total = health
        .get("mem_total_mib")
        .and_then(serde_json::Value::as_u64);
    let floor = health
        .get("mem_floor_mib")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(12_288);

    let _ = writeln!(
        out,
        "Flux Multi-Model  |  LIVE ({} resident) on {addr}",
        models.len()
    );
    let _ = writeln!(
        out,
        "Memory            |  MemAvailable: {}  (floor: {:.1} GiB)",
        format_mem_gib(avail, total),
        floor as f64 / 1024.0
    );
    let _ = writeln!(out);

    if models.is_empty() {
        let _ = writeln!(
            out,
            "  (0 resident models — use `flux-cli load <PATH> --port {port}`)"
        );
        return out;
    }

    let name_w = models
        .iter()
        .filter_map(|m| m.get("name").and_then(serde_json::Value::as_str))
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(8)
        .clamp(12, 44);
    let _ = writeln!(
        out,
        "{:>3}  {:<7}  {:<name_w$}  {:>6}  {:>8}  {:>6}  {:>6}  Drafter",
        "#", "Role", "Model", "Port", "MaxSeq", "KV", "DFlash"
    );
    let _ = writeln!(out, "{}", "-".repeat(52 + name_w));
    for (idx, m) in models.iter().enumerate() {
        let name = m
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("-");
        let is_def = m
            .get("default")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let wport = m
            .get("port")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let max_seq = m
            .get("max_seq_len")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let kv = m
            .get("kv_cache_dtype")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("-");
        let dflash = m
            .get("dflash")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let draft = m
            .get("draft_model")
            .and_then(serde_json::Value::as_str)
            .map(super::multi_model::config::derive_model_name)
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(
            out,
            "{:>3}  {:<7}  {:<name_w$}  {:>6}  {:>8}  {:>6}  {:>6}  {}",
            idx + 1,
            if is_def { "DEFAULT" } else { "CO-RES" },
            truncate_cell(name, name_w),
            wport,
            max_seq,
            kv,
            if dflash { "on" } else { "off" },
            draft,
        );
    }
    out
}

/// Execute `flux-cli models`.
///
/// # Errors
/// Returns an error if the running server returned an auth/HTTP error or JSON formatting fails.
pub(crate) fn run_models(args: ModelsArgs) -> Result<()> {
    let agent = build_http_agent(HTTP_PROBE_TIMEOUT_SECS);
    let api_key = env_api_key();

    if let Some(multi_health) = fetch_multi_model_health(&agent, &args.host, args.port) {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&multi_health)?);
        } else {
            print!(
                "{}",
                format_multi_model_table(&multi_health, &args.host, args.port)
            );
        }
        return Ok(());
    }

    let (resp, server_reachable) = match fetch_live_catalog(
        &agent,
        &args.host,
        args.port,
        args.models_dir.as_deref(),
        api_key.as_deref(),
    ) {
        Some(Ok(live)) => (live, true),
        Some(Err(err)) => return Err(err),
        None => (local_catalog_fallback(args.models_dir.as_deref()), false),
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&resp)?);
    } else {
        print!(
            "{}",
            format_catalog_table(&resp, &resp.models, &args.host, args.port, server_reachable)
        );
        if let Some(ref dir) = args.models_dir {
            let packs = discover_delta_packs_in_dir(dir);
            if !packs.is_empty() {
                print!("{}", format_discovered_delta_packs(&packs));
            }
        }
    }
    Ok(())
}

/// Execute `flux-cli load`: dynamically co-load an additional model into a
/// running multi-model control plane (`POST /v1/models/load`).
///
/// # Errors
/// Returns an error if `--env` entries are malformed, the server is unreachable,
/// UMA admission refuses the load, or worker boot fails.
pub(crate) fn run_load(args: LoadArgs) -> Result<()> {
    let payload = super::multi_model::config::HttpLoadSlotRequest {
        name: args.model_name.clone().unwrap_or_default(),
        path: args.path.clone(),
        kernel_target: args.kernel_target.clone(),
        default: args.default,
        qwen4_qsa: args.qwen4_qsa,
        max_seq_len: args.max_seq_len,
        max_prefill_tokens: args.max_prefill_tokens,
        max_batch_size: args.max_batch_size,
        max_num_seqs: None,
        kv_pool_tokens: args.kv_pool_tokens,
        kv_cache_dtype: args.kv_cache_dtype.clone(),
        gpu_memory_utilization: args.gpu_memory_utilization,
        ssm_cache_slots: None,
        dflash: args.dflash,
        draft_model: args.draft_model.clone(),
        dflash_gamma: args.dflash_gamma,
        dflash_quantization: args.dflash_quantization.clone(),
        speculative_cuda_headroom_mb: None,
        mtp_vocab: None,
        disable_thinking: false,
        tool_call_parser: None,
        gpu_ordinal: None,
        estimated_footprint_mib: args.estimated_footprint_mib,
    };
    payload.clone().into_slot_spec().validate()?;

    let addr = format_host_port(&args.host, args.port);
    let url = format!("http://{addr}/v1/models/load");
    let api_key = env_api_key();
    let agent = build_http_agent(args.timeout.max(HTTP_CONTROL_TIMEOUT_SECS));
    let req = attach_write_auth(
        agent.post(&url),
        &args.host,
        args.port,
        api_key.as_deref(),
        None,
    );
    let mut res = req
        .send_json(&payload)
        .with_context(|| format!("POST {url} (is a Flux multi-model server running on {addr}?)"))?;
    let status = res.status().as_u16();
    let body = res
        .body_mut()
        .read_to_string()
        .context("reading load response body")?;

    if status != 200 {
        bail!("{}", extract_error_message(&body, status));
    }
    if args.json {
        println!("{body}");
        return Ok(());
    }
    let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
    let loaded_name = val
        .get("slot")
        .and_then(|s| s.get("name"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(&payload.path);
    let load_secs = val
        .get("load_secs")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let resident = val
        .get("models")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
        .unwrap_or(1);
    println!(
        "Loaded {loaded_name} on {addr} in {load_secs:.1}s ({resident} resident model{})",
        if resident == 1 { "" } else { "s" }
    );
    Ok(())
}

fn post_unload_and_wait(
    host: &str,
    port: u16,
    timeout_secs: u64,
    api_key: Option<&str>,
) -> Result<CatalogResponse> {
    post_unload_and_wait_with_admin_token(host, port, timeout_secs, api_key, None)
}

fn post_unload_and_wait_with_admin_token(
    host: &str,
    port: u16,
    timeout_secs: u64,
    api_key: Option<&str>,
    admin_token_override: Option<&str>,
) -> Result<CatalogResponse> {
    post_unload_model_with_admin_token(
        host,
        port,
        timeout_secs,
        None,
        api_key,
        admin_token_override,
    )
}

fn post_unload_model_with_admin_token(
    host: &str,
    port: u16,
    timeout_secs: u64,
    target_model: Option<&str>,
    api_key: Option<&str>,
    admin_token_override: Option<&str>,
) -> Result<CatalogResponse> {
    let addr = format_host_port(host, port);
    let control_agent = build_http_agent(HTTP_CONTROL_TIMEOUT_SECS);
    let url = format!("http://{addr}/v1/models/unload");
    let req = attach_write_auth(
        control_agent.post(&url),
        host,
        port,
        api_key,
        admin_token_override,
    );
    let payload = match target_model.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => serde_json::json!({ "model": name }),
        None => serde_json::json!({}),
    };
    let mut res = req
        .send_json(payload)
        .with_context(|| format!("POST {url} (is a Flux server running on {addr}?)"))?;
    let status = res.status().as_u16();
    let body = res
        .body_mut()
        .read_to_string()
        .context("reading unload response body")?;

    if status == 200 {
        let parsed: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let resp_status = parsed
            .get("status")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if resp_status == "unloaded" || resp_status == "idle" {
            let mem_avail = parsed
                .get("mem_available_mib")
                .and_then(serde_json::Value::as_u64);
            let remaining = parsed
                .get("remaining_models")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.get("name").and_then(serde_json::Value::as_str))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let mem = format_mem_gib(mem_avail, None);
            if let Some(name) = target_model {
                println!(
                    "Unloaded {name} | remaining: [{}] | MemAvailable: {mem}",
                    remaining.join(", ")
                );
            } else {
                println!("Offloaded all models -> idle (0 GiB GPU) | MemAvailable: {mem}");
            }
            return Ok(local_catalog_fallback(None));
        }

        let probe = build_http_agent(HTTP_PROBE_TIMEOUT_SECS);
        let catalog = fetch_live_catalog(&probe, host, port, None, api_key)
            .transpose()?
            .unwrap_or_else(|| local_catalog_fallback(None));
        let mem = format_mem_gib(catalog.mem_available_mib, None);
        println!("Already idle (0 GiB GPU) | MemAvailable: {mem}");
        return Ok(catalog);
    }

    if status != 202 {
        bail!("{}", extract_error_message(&body, status));
    }

    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
    let prev = parsed
        .get("previous_model")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("<model>")
        .to_string();

    // Wait briefly so the 150ms flush delay + exec handoff begins before polling.
    std::thread::sleep(POST_ACCEPT_SETTLE);

    let probe = build_http_agent(HTTP_PROBE_TIMEOUT_SECS);
    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    loop {
        match fetch_live_catalog(&probe, host, port, None, api_key) {
            Some(Ok(catalog)) if catalog.status == "idle" => {
                let mem = format_mem_gib(catalog.mem_available_mib, None);
                println!("Offloaded {prev} -> idle (0 GiB GPU) | MemAvailable: {mem}");
                return Ok(catalog);
            }
            Some(Ok(_)) | None => {}
            Some(Err(err)) => return Err(err),
        }
        if Instant::now() >= deadline {
            bail!("timed out after {timeout_secs}s waiting for {addr} to return in idle mode");
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// Execute `flux-cli offload`.
///
/// # Errors
/// Returns an error if the server is unreachable, rejects offload, or times out.
pub(crate) fn run_offload(args: OffloadArgs) -> Result<()> {
    let api_key = env_api_key();
    let _ = post_unload_model_with_admin_token(
        &args.host,
        args.port,
        args.timeout,
        args.model.as_deref(),
        api_key.as_deref(),
        None,
    )?;
    Ok(())
}

fn switch_draft_model_field(args: &SwitchArgs) -> Option<String> {
    if args.no_drafter {
        Some("none".to_string())
    } else {
        args.draft_model
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
    }
}

fn post_switch_and_wait(
    args: &SwitchArgs,
    target_query: &str,
    was_already_active: bool,
    api_key: Option<&str>,
) -> Result<()> {
    post_switch_and_wait_with_admin_token(args, target_query, was_already_active, api_key, None)
}

fn post_switch_and_wait_with_admin_token(
    args: &SwitchArgs,
    target_query: &str,
    was_already_active: bool,
    api_key: Option<&str>,
    admin_token_override: Option<&str>,
) -> Result<()> {
    let addr = format_host_port(&args.host, args.port);
    let control_agent = build_http_agent(HTTP_CONTROL_TIMEOUT_SECS);
    let url = format!("http://{addr}/v1/models/switch");
    let payload = SwitchRequest {
        model: target_query.to_string(),
        models_dir: args
            .models_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        draft_model: switch_draft_model_field(args),
        max_seq_len: args.max_seq_len,
        max_batch_size: args.max_batch_size,
        kv_cache_dtype: args.kv_cache_dtype.clone(),
    };
    let req = attach_write_auth(
        control_agent.post(&url),
        &args.host,
        args.port,
        api_key,
        admin_token_override,
    );
    let mut res = req
        .send_json(&payload)
        .with_context(|| format!("POST {url}"))?;
    let status = res.status().as_u16();
    let body = res
        .body_mut()
        .read_to_string()
        .context("reading switch response body")?;

    if status == 200 {
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let name = val
            .get("model")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(target_query);
        println!("Already serving {name} on {addr}");
        return Ok(());
    }

    if status != 202 {
        bail!("{}", extract_error_message(&body, status));
    }

    let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
    let target_name = val
        .get("target_model")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(target_query)
        .to_string();
    let target_path = val
        .get("target_path")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let drafter = val
        .get("drafter")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);

    match drafter.as_deref() {
        Some(d) => println!("Switching to {target_name} (drafter: {d})..."),
        None => println!("Switching to {target_name}..."),
    }

    if args.no_wait {
        return Ok(());
    }

    std::thread::sleep(POST_ACCEPT_SETTLE);

    let probe = build_http_agent(HTTP_PROBE_TIMEOUT_SECS);
    let deadline = Instant::now() + Duration::from_secs(args.timeout.max(1));
    let mut saw_disconnect_or_idle = false;
    loop {
        match fetch_live_catalog(
            &probe,
            &args.host,
            args.port,
            args.models_dir.as_deref(),
            api_key,
        ) {
            Some(Ok(catalog)) if catalog.status == "serving" => {
                let target_active = catalog.models.iter().any(|m| {
                    m.active
                        && (m.name == target_name
                            || target_path
                                .as_deref()
                                .is_some_and(|tp| m.path.to_string_lossy() == tp))
                }) || catalog
                    .active_model
                    .as_deref()
                    .is_some_and(|am| am == target_name)
                    || target_path
                        .as_deref()
                        .is_some_and(|tp| catalog.active_path.as_deref() == Some(tp));
                if target_active && (!was_already_active || saw_disconnect_or_idle) {
                    let active = catalog.active_model.as_deref().unwrap_or(&target_name);
                    let mem = format_mem_gib(catalog.mem_available_mib, None);
                    println!("Serving {active} on {addr} | MemAvailable: {mem}");
                    return Ok(());
                }
            }
            Some(Ok(_)) | None => {
                saw_disconnect_or_idle = true;
            }
            Some(Err(err)) => return Err(err),
        }
        if Instant::now() >= deadline {
            bail!(
                "timed out after {}s waiting for {target_name} to start serving on {addr}",
                args.timeout,
            );
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

fn has_switch_overrides(args: &SwitchArgs) -> bool {
    args.no_drafter
        || args.draft_model.is_some()
        || args.max_seq_len.is_some()
        || args.max_batch_size.is_some()
        || args.kv_cache_dtype.is_some()
        || args.delta_pack.is_some()
}

fn is_probable_hf_repo_id(path: &Path) -> bool {
    if path.is_absolute() {
        return false;
    }
    let raw = path.to_string_lossy();
    if raw.starts_with('.') || raw.starts_with('~') {
        return false;
    }
    let mut parts = raw.split('/');
    let Some(org) = parts.next() else {
        return false;
    };
    let Some(repo) = parts.next() else {
        return false;
    };
    parts.next().is_none()
        && !org.is_empty()
        && !repo.is_empty()
        && org != "."
        && org != ".."
        && repo != "."
        && repo != ".."
}

fn validate_draft_model_arg(draft: &Path) -> Result<()> {
    if draft.is_dir() {
        anyhow::ensure!(
            draft.join("config.json").is_file() || draft.join("params.json").is_file(),
            "draft model '{}' has no config.json or params.json",
            draft.display()
        );
        return Ok(());
    }
    if !draft.exists() && is_probable_hf_repo_id(draft) {
        return Ok(());
    }
    bail!(
        "draft model '{}' does not exist or has no config.json",
        draft.display()
    );
}

fn validate_target_and_serve_args(entry: &CatalogEntry, args: &SwitchArgs) -> Result<()> {
    use clap::Parser as _;

    anyhow::ensure!(
        entry.has_weights,
        "model '{}' has no weight files on disk ({})",
        entry.name,
        entry.path.display()
    );
    anyhow::ensure!(
        entry.kernel_supported,
        "model '{}' ({}, hidden={}) has no compiled kernels in this build",
        entry.name,
        entry.model_type,
        entry.hidden_size
    );
    if let Some(ref draft) = args.draft_model {
        validate_draft_model_arg(draft)?;
    }
    let argv = build_direct_serve_argv(entry, args);
    let parsed = crate::cli::Cli::try_parse_from(&argv)
        .map_err(|err| anyhow::anyhow!("invalid switch arguments: {err}"))?;
    let crate::cli::Command::Serve(serve_args) = parsed.command;
    crate::cli::validate_serve_args(&serve_args).map_err(anyhow::Error::msg)?;
    super::model_swap::validate_switch_batch(&entry.model_type, serve_args.max_batch_size)
}

/// Build the argv used when `flux-cli switch` launches `flux-cli serve` directly
/// (when no server is running on `host:port`).
#[must_use]
pub(crate) fn build_direct_serve_argv(entry: &CatalogEntry, args: &SwitchArgs) -> Vec<String> {
    let drafter_sel = if args.no_drafter {
        DrafterSelection::None
    } else if let Some(ref p) = args.draft_model {
        DrafterSelection::Explicit(p.clone())
    } else {
        DrafterSelection::Auto
    };
    let mut argv = model_catalog::build_local_launch_argv_with_overrides(
        entry,
        &drafter_sel,
        &model_catalog::LaunchOverrides {
            max_seq_len: args.max_seq_len,
            max_batch_size: args.max_batch_size,
            kv_cache_dtype: args.kv_cache_dtype.as_deref(),
        },
    );
    argv.push("--bind".to_string());
    argv.push(args.host.clone());
    argv.push("--port".to_string());
    argv.push(args.port.to_string());
    argv
}

fn prepare_cold_start_launch(
    entry: &CatalogEntry,
    args: &SwitchArgs,
) -> Result<(Vec<String>, std::collections::BTreeMap<String, String>)> {
    use clap::Parser as _;

    let argv = build_direct_serve_argv(entry, args);
    let parsed = crate::cli::Cli::try_parse_from(&argv)
        .map_err(|err| anyhow::anyhow!("invalid switch arguments: {err}"))?;
    let crate::cli::Command::Serve(serve_args) = parsed.command;
    let (_model_type, profile) = crate::main_modules::model_swap::preflight_switch(&serve_args)?;
    let env = merge_cold_start_profile_env(std::env::vars(), profile.as_ref().map(|p| &p.env));
    Ok((argv, env))
}

fn merge_cold_start_profile_env(
    current: impl IntoIterator<Item = (String, String)>,
    profile_env: Option<&std::collections::BTreeMap<String, String>>,
) -> std::collections::BTreeMap<String, String> {
    let empty = std::collections::BTreeMap::new();
    let wanted = profile_env.unwrap_or(&empty);
    let mut env = crate::main_modules::swap_env::reexec_env(current, &empty, wanted);
    crate::main_modules::flashinfer_artifact::sanitize_reexec_env(&mut env);
    env
}

fn exec_local_serve(entry: &CatalogEntry, args: &SwitchArgs) -> Result<()> {
    let (argv, env) = prepare_cold_start_launch(entry, args)?;
    let exe = std::env::current_exe().context("cannot determine current executable path")?;
    let addr = format_host_port(&args.host, args.port);
    println!("Launching {} on {addr}...", entry.name);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let err = std::process::Command::new(&exe)
            .args(argv.get(1..).unwrap_or_default())
            .env_clear()
            .envs(&env)
            .exec();
        Err(anyhow::anyhow!("failed to exec {}: {err}", exe.display()))
    }
    #[cfg(not(unix))]
    {
        let status = std::process::Command::new(&exe)
            .args(argv.get(1..).unwrap_or_default())
            .env_clear()
            .envs(&env)
            .status()
            .with_context(|| format!("spawning {}", exe.display()))?;
        if !status.success() {
            bail!("serve exited with {status}");
        }
        Ok(())
    }
}

fn prompt_line(prompt: &str) -> Result<Option<String>> {
    print!("{prompt}");
    io::stdout().flush().context("flushing stdout")?;
    let mut line = String::new();
    let n = io::stdin()
        .lock()
        .read_line(&mut line)
        .context("reading interactive input")?;
    if n == 0 {
        return Ok(None);
    }
    Ok(Some(line.trim().to_string()))
}

fn run_interactive_switch(args: &SwitchArgs, api_key: Option<&str>) -> Result<()> {
    let probe = build_http_agent(HTTP_PROBE_TIMEOUT_SECS);
    loop {
        let (catalog, server_reachable) = match fetch_live_catalog(
            &probe,
            &args.host,
            args.port,
            args.models_dir.as_deref(),
            api_key,
        ) {
            Some(Ok(live)) => (live, true),
            Some(Err(err)) => return Err(err),
            None => (local_catalog_fallback(args.models_dir.as_deref()), false),
        };

        let runnable: Vec<CatalogEntry> = catalog
            .models
            .iter()
            .filter(|m| m.has_weights)
            .cloned()
            .collect();

        println!();
        print!(
            "{}",
            format_catalog_table(&catalog, &runnable, &args.host, args.port, server_reachable)
        );
        println!();

        let Some(input) =
            prompt_line("Select # / name, 'u' offload to 0 GiB, 'r' refresh, 'q' quit: ")?
        else {
            return Ok(());
        };
        if input.is_empty() {
            continue;
        }
        let addr = format_host_port(&args.host, args.port);
        match input.to_ascii_lowercase().as_str() {
            "q" | "quit" | "exit" => return Ok(()),
            "r" | "refresh" => continue,
            "u" | "offload" | "unload" => {
                if !server_reachable {
                    println!("No server running on {addr}.");
                    continue;
                }
                if let Err(err) = post_unload_and_wait(&args.host, args.port, args.timeout, api_key)
                {
                    eprintln!("Offload failed: {err:#}");
                }
                continue;
            }
            _ => {}
        }

        let target = match model_catalog::resolve_model_query(&runnable, &input) {
            Ok(m) => m.clone(),
            Err(err) => {
                eprintln!("{err:#}");
                continue;
            }
        };

        if !target.kernel_supported {
            eprintln!(
                "Model '{}' ({}, hidden={}) has no compiled kernels in this build — choose a `ready` model.",
                target.name, target.model_type, target.hidden_size
            );
            continue;
        }
        if let Err(err) = validate_target_and_serve_args(&target, args) {
            eprintln!("Invalid switch configuration: {err:#}");
            continue;
        }

        if server_reachable {
            let skip_offload = target.active && !has_switch_overrides(args);
            let mut offloaded = false;
            if catalog.status == "serving" && !skip_offload {
                let active = active_display_label(&catalog, "current model");
                let target_label = display_label_with_mode(&target);
                let question = format!(
                    "Offload '{active}' first before loading '{target_label}'? [Y/n/d(irect)]: "
                );
                let Some(answer) = prompt_line(&question)? else {
                    return Ok(());
                };
                match answer.to_ascii_lowercase().as_str() {
                    "" | "y" | "yes" => {
                        if let Err(err) =
                            post_unload_and_wait(&args.host, args.port, args.timeout, api_key)
                        {
                            eprintln!("Offload failed: {err:#}");
                            continue;
                        }
                        offloaded = true;
                    }
                    "d" | "direct" => {}
                    _ => {
                        println!("Cancelled.");
                        continue;
                    }
                }
            }
            let was_already_active = !offloaded && catalog.status == "serving" && target.active;
            if let Err(err) =
                post_switch_and_wait(args, &target.serve_spec, was_already_active, api_key)
            {
                eprintln!("Switch failed: {err:#}");
                continue;
            }
            return Ok(());
        } else {
            let target_label = display_label_with_mode(&target);
            let question = format!("No server on {addr} — launch '{target_label}' now? [Y/n]: ");
            let Some(answer) = prompt_line(&question)? else {
                return Ok(());
            };
            if matches!(answer.to_ascii_lowercase().as_str(), "" | "y" | "yes") {
                return exec_local_serve(&target, args);
            }
        }
    }
}

/// Execute `flux-cli switch` (interactive when `MODEL` is omitted, scripted otherwise).
///
/// # Errors
/// Returns an error if model resolution, offload, switch, or process launch fails.
pub(crate) fn run_switch(args: SwitchArgs) -> Result<()> {
    // Fail-closed validate any `--delta-pack <PATH.flxd>` archive BEFORE touching
    // the running server, issuing an offload, or starting an interactive session.
    if let Some(ref pack_path) = args.delta_pack {
        let summary = inspect_delta_pack(pack_path)?;
        print!("{}", format_delta_pack_status(pack_path, &summary));
    }

    let api_key = env_api_key();
    let Some(ref query) = args.model else {
        return run_interactive_switch(&args, api_key.as_deref());
    };

    let probe = build_http_agent(HTTP_PROBE_TIMEOUT_SECS);
    match fetch_live_catalog(
        &probe,
        &args.host,
        args.port,
        args.models_dir.as_deref(),
        api_key.as_deref(),
    ) {
        Some(Ok(catalog)) => {
            // Resolve and validate the target BEFORE any `--offload-first` unload so a typo,
            // missing weights, unsupported architecture, or missing drafter never tears down
            // the live model (fail-closed offload-before-load).
            let target = match model_catalog::resolve_model_query(&catalog.models, query) {
                Ok(found) => Some(found.clone()),
                Err(err) => {
                    let direct = Path::new(query.trim());
                    if direct.is_dir() {
                        Some(
                            model_catalog::inspect_direct_model_dir(direct, &catalog.drafters)
                                .with_context(|| {
                                    format!(
                                        "directory '{}' has no servable primary model config.json",
                                        direct.display()
                                    )
                                })?,
                        )
                    } else if args.offload_first {
                        return Err(err);
                    } else {
                        None
                    }
                }
            };
            if let Some(ref draft) = args.draft_model {
                validate_draft_model_arg(draft)?;
            }
            if args.offload_first
                && let Some(ref m) = target
            {
                validate_target_and_serve_args(m, &args)?;
            }
            let target_spec = target
                .as_ref()
                .map(|m| m.serve_spec.clone())
                .unwrap_or_else(|| query.clone());
            let target_was_active = catalog.status == "serving"
                && (target.as_ref().is_some_and(|m| m.active)
                    || catalog
                        .active_model
                        .as_deref()
                        .is_some_and(|am| am.eq_ignore_ascii_case(query.trim()))
                    || catalog
                        .active_path
                        .as_deref()
                        .is_some_and(|ap| ap == query.trim()));
            let already_active =
                target.as_ref().is_some_and(|m| m.active) && !has_switch_overrides(&args);

            let mut offloaded = false;
            if args.offload_first && catalog.status == "serving" && !already_active {
                let _ =
                    post_unload_and_wait(&args.host, args.port, args.timeout, api_key.as_deref())?;
                offloaded = true;
            }
            let was_already_active = !offloaded && target_was_active;
            post_switch_and_wait(&args, &target_spec, was_already_active, api_key.as_deref())
        }
        Some(Err(err)) => Err(err),
        None => {
            let snap = model_catalog::scan_catalog(args.models_dir.as_deref(), None);
            let target = match model_catalog::resolve_model_query(&snap.models, query) {
                Ok(found) => found.clone(),
                Err(err) => {
                    let direct = Path::new(query.trim());
                    if direct.is_dir() {
                        model_catalog::inspect_direct_model_dir(direct, &snap.drafters)
                            .with_context(|| {
                                format!(
                                    "directory '{}' has no servable primary model config.json",
                                    direct.display()
                                )
                            })?
                    } else {
                        return Err(err);
                    }
                }
            };
            validate_target_and_serve_args(&target, &args)?;
            exec_local_serve(&target, &args)
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::cli::{EntryCli, EntryCommand};

    #[test]
    fn cli_parses_models_offload_and_switch_commands() {
        let m = EntryCli::try_parse_from([
            "flux-cli",
            "models",
            "--models-dir",
            "/tmp/models",
            "--host",
            "127.0.0.1",
            "--port",
            "8899",
            "--json",
        ])
        .expect("parse models");
        let EntryCommand::Models(m_args) = m.command else {
            panic!("expected Models");
        };
        assert_eq!(m_args.models_dir, Some(PathBuf::from("/tmp/models")));
        assert_eq!(m_args.host, "127.0.0.1");
        assert_eq!(m_args.port, 8899);
        assert!(m_args.json);

        let o = EntryCli::try_parse_from([
            "flux-cli",
            "offload",
            "--host",
            "127.0.0.1",
            "--port",
            "8899",
            "--timeout",
            "90",
        ])
        .expect("parse offload");
        let EntryCommand::Offload(o_args) = o.command else {
            panic!("expected Offload");
        };
        assert_eq!(o_args.host, "127.0.0.1");
        assert_eq!(o_args.port, 8899);
        assert_eq!(o_args.timeout, 90);
        assert_eq!(o_args.model, None);

        let selective = EntryCli::try_parse_from([
            "flux-cli",
            "offload",
            "--port",
            "8888",
            "--model",
            "muse-glimmer-30b-uncensored",
        ])
        .expect("parse selective offload");
        let EntryCommand::Offload(sel_args) = selective.command else {
            panic!("expected Offload");
        };
        assert_eq!(
            sel_args.model.as_deref(),
            Some("muse-glimmer-30b-uncensored")
        );

        let load = EntryCli::try_parse_from([
            "flux-cli",
            "load",
            "/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4",
            "--model-name",
            "muse-glimmer-30b-uncensored",
            "--kernel-target",
            "muse-glimmer-1.5-30b",
            "--dflash",
            "--draft-model",
            "/models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
            "--kv-cache-dtype",
            "fp8",
            "--estimated-footprint-mib",
            "37000",
            "--port",
            "8888",
        ])
        .expect("parse load");
        let EntryCommand::Load(l_args) = load.command else {
            panic!("expected Load");
        };
        assert_eq!(
            l_args.model_name.as_deref(),
            Some("muse-glimmer-30b-uncensored")
        );
        assert!(l_args.dflash);
        assert_eq!(l_args.estimated_footprint_mib, Some(37_000));

        let s = EntryCli::try_parse_from([
            "flux-cli",
            "switch",
            "82g-v3",
            "--models-dir",
            "/models",
            "--port",
            "8899",
            "--offload-first",
            "--no-drafter",
            "--max-seq-len",
            "65536",
            "--max-batch-size",
            "4",
            "--kv-cache-dtype",
            "bf16",
            "--no-wait",
            "--timeout",
            "240",
        ])
        .expect("parse switch");
        let EntryCommand::Switch(s_args) = s.command else {
            panic!("expected Switch");
        };
        assert_eq!(s_args.model.as_deref(), Some("82g-v3"));
        assert!(s_args.offload_first);
        assert!(s_args.no_drafter);
        assert_eq!(s_args.max_seq_len, Some(65536));
        assert_eq!(s_args.max_batch_size, Some(4));
        assert_eq!(s_args.kv_cache_dtype.as_deref(), Some("bf16"));
        assert!(s_args.no_wait);
        assert_eq!(s_args.timeout, 240);

        // Interactive mode (omitted MODEL) also parses cleanly.
        let interactive = EntryCli::try_parse_from(["flux-cli", "switch"]).expect("interactive");
        let EntryCommand::Switch(i_args) = interactive.command else {
            panic!("expected Switch");
        };
        assert!(i_args.model.is_none());
        assert_eq!(i_args.port, 8899);

        // --no-drafter conflicts with --draft-model
        assert!(
            EntryCli::try_parse_from([
                "flux-cli",
                "switch",
                "glimmer",
                "--no-drafter",
                "--draft-model",
                "/models/draft",
            ])
            .is_err()
        );
    }

    #[test]
    fn format_catalog_table_renders_live_ready_and_memory_header() {
        let model = CatalogEntry {
            name: "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3".to_string(),
            path: PathBuf::from("/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"),
            serve_spec: "/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3".to_string(),
            source: "local".to_string(),
            model_type: "deepseek_v41".to_string(),
            architectures: vec!["DeepseekV41ForCausalLM".to_string()],
            quant: "qtip-apex 1.30bpw".to_string(),
            size_bytes: 88 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 5120,
            experts: 384,
            context: 131072,
            drafter_path: None,
            drafter_label: Some("DSpark MTP-QTIP-APEX (built-in)".to_string()),
            uncensored: false,
            active: true,
        };
        let uncensored_model = CatalogEntry {
            name: "Muse-Glimmer-1.5-30B-Uncensored-NVFP4".to_string(),
            path: PathBuf::from("/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4"),
            serve_spec: "/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4".to_string(),
            source: "local".to_string(),
            model_type: "muse_glimmer".to_string(),
            architectures: vec!["MuseGlimmerForConditionalGeneration".to_string()],
            quant: "nvfp4".to_string(),
            size_bytes: 16 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 6656,
            experts: 0,
            context: 32768,
            drafter_path: None,
            drafter_label: Some("Muse-Glimmer-1.5-30B-NVFP4-assistant".to_string()),
            uncensored: true,
            active: false,
        };
        let resp = CatalogResponse {
            status: "serving".to_string(),
            active_model: Some(model.name.clone()),
            active_path: Some(model.serve_spec.clone()),
            active_drafter: model.drafter_label.clone(),
            mem_available_mib: Some(24 * 1024),
            mem_total_mib: Some(128 * 1024),
            models: vec![model.clone(), uncensored_model],
            drafters: vec![],
        };
        let table = format_catalog_table(&resp, &resp.models, "127.0.0.1", 8899, true);
        assert!(
            table.contains("LIVE: DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"),
            "{table}"
        );
        assert!(table.contains("* LIVE"), "{table}");
        assert!(table.contains("Mode"), "{table}");
        assert!(table.contains("standard"), "{table}");
        assert!(table.contains("uncensored"), "{table}");
        assert!(table.contains("24.0 / 128.0 GiB"), "{table}");
        assert!(table.contains("88.0 GiB"), "{table}");
        assert!(table.contains("DSpark MTP-QTIP-APEX (built-in)"), "{table}");
    }

    #[test]
    fn direct_serve_argv_respects_drafter_and_overrides() {
        let mg = CatalogEntry {
            name: "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            path: PathBuf::from("/models/Muse-Glimmer-1.5-30B-NVFP4"),
            serve_spec: "/models/Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            source: "local".to_string(),
            model_type: "muse_glimmer".to_string(),
            architectures: vec!["MuseGlimmerForConditionalGeneration".to_string()],
            quant: "nvfp4".to_string(),
            size_bytes: 20 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 6656,
            experts: 0,
            context: 32768,
            drafter_path: Some(PathBuf::from(
                "/models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
            )),
            drafter_label: Some("Muse-Glimmer-1.5-30B-NVFP4-assistant".to_string()),
            uncensored: false,
            active: false,
        };
        let EntryCommand::Switch(args) =
            EntryCli::parse_from(["flux-cli", "switch", "glimmer", "--port", "8899"]).command
        else {
            panic!("expected Switch");
        };
        let argv = build_direct_serve_argv(&mg, &args);
        assert!(argv.contains(&"--dflash".to_string()), "{argv:?}");
        assert!(
            argv.contains(&"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant".to_string()),
            "{argv:?}"
        );
        assert!(argv.contains(&"8899".to_string()), "{argv:?}");
        // Must parse cleanly through Cli!
        let parsed = crate::cli::Cli::try_parse_from(&argv).expect("valid serve argv");
        let crate::cli::Command::Serve(serve_args) = parsed.command;
        assert!(serve_args.dflash);
        assert_eq!(serve_args.port, 8899);
        assert_eq!(serve_args.effective_kv_cache_dtype(), "bf16");

        // Overriding --max-batch-size on a Qwen4 model with a paired drafter replaces the
        // family default instead of duplicating the flag.
        let q4 = CatalogEntry {
            name: "Qwen4-35B-A3B-NVFP4-Hybrid".to_string(),
            path: PathBuf::from("/models/Qwen4-35B-A3B-NVFP4-Hybrid"),
            serve_spec: "/models/Qwen4-35B-A3B-NVFP4-Hybrid".to_string(),
            source: "local".to_string(),
            model_type: "qwen4_exp".to_string(),
            architectures: vec!["Qwen4MoeForConditionalGeneration".to_string()],
            quant: "nvfp4".to_string(),
            size_bytes: 22 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 2048,
            experts: 256,
            context: 1_048_576,
            drafter_path: Some(PathBuf::from("/models/Qwen4-35B-A3B-DFlash2")),
            drafter_label: Some("Qwen4-35B-A3B-DFlash2".to_string()),
            uncensored: false,
            active: false,
        };
        let EntryCommand::Switch(q4_switch) = EntryCli::parse_from([
            "flux-cli",
            "switch",
            "qwen4",
            "--max-batch-size",
            "4",
            "--kv-cache-dtype",
            "nvfp4",
        ])
        .command
        else {
            panic!("expected Switch");
        };
        let q4_argv = build_direct_serve_argv(&q4, &q4_switch);
        let parsed_q4 =
            crate::cli::Cli::try_parse_from(&q4_argv).expect("overridden Qwen4 argv must parse");
        let crate::cli::Command::Serve(q4_serve) = parsed_q4.command;
        assert!(q4_serve.qwen4_qsa);
        assert_eq!(q4_serve.max_batch_size, 4);
        assert_eq!(q4_serve.effective_kv_cache_dtype(), "nvfp4");

        // Passing --max-seq-len 2048 on Qwen4 omits --qwen4-qsa uniformly with build_switch_argv.
        let EntryCommand::Switch(q4_short) =
            EntryCli::parse_from(["flux-cli", "switch", "qwen4", "--max-seq-len", "2048"]).command
        else {
            panic!("expected Switch");
        };
        let q4_short_argv = build_direct_serve_argv(&q4, &q4_short);
        let parsed_short = crate::cli::Cli::try_parse_from(&q4_short_argv).expect("short q4 argv");
        let crate::cli::Command::Serve(q4_short_serve) = parsed_short.command;
        assert!(!q4_short_serve.qwen4_qsa);
        assert_eq!(q4_short_serve.max_seq_len, 2048);
    }

    #[test]
    fn format_host_port_brackets_bare_ipv6_and_avoids_double_bracketing() {
        assert_eq!(format_host_port("127.0.0.1", 8899), "127.0.0.1:8899");
        assert_eq!(format_host_port("localhost", 8899), "localhost:8899");
        assert_eq!(format_host_port("::1", 8899), "[::1]:8899");
        assert_eq!(format_host_port("[::1]", 8899), "[::1]:8899");
        assert_eq!(format_host_port("2001:db8::1", 8899), "[2001:db8::1]:8899");
        assert_eq!(
            catalog_url("::1", 8899, None),
            "http://[::1]:8899/v1/models/catalog"
        );
    }

    #[test]
    fn format_size_gib_handles_zero_sub_mib_mib_and_gib() {
        assert_eq!(format_size_gib(0), "-");
        assert_eq!(format_size_gib(1), "<1 MiB");
        assert_eq!(format_size_gib(512_000), "<1 MiB");
        assert_eq!(format_size_gib(1_048_575), "<1 MiB");
        assert_eq!(format_size_gib(1_048_576), "1 MiB");
        assert_eq!(format_size_gib(1024 * 1024 * 1024), "1.0 GiB");
    }

    #[test]
    fn format_catalog_table_truncates_long_cells_and_keeps_columns_aligned() {
        let long_model = CatalogEntry {
            name: "A-Very-Long-Model-Checkpoint-Name-That-Exceeds-Forty-Eight-Characters-Total"
                .to_string(),
            path: PathBuf::from("/models/long"),
            serve_spec: "/models/long".to_string(),
            source: "local".to_string(),
            model_type: "super_extremely_long_architecture_identifier".to_string(),
            architectures: vec![],
            quant: "custom-quantization-format-2026".to_string(),
            size_bytes: 512,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 4096,
            experts: 0,
            context: 32768,
            drafter_path: None,
            drafter_label: Some("draft-col".to_string()),
            uncensored: false,
            active: false,
        };
        let short_model = CatalogEntry {
            name: "Short-Model".to_string(),
            path: PathBuf::from("/models/short"),
            serve_spec: "/models/short".to_string(),
            source: "local".to_string(),
            model_type: "qwen4_exp".to_string(),
            architectures: vec![],
            quant: "nvfp4".to_string(),
            size_bytes: 2 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 2560,
            experts: 0,
            context: 32768,
            drafter_path: None,
            drafter_label: Some("draft-col".to_string()),
            uncensored: false,
            active: false,
        };
        // Active model is outside the scanned list; header must fall back to detect_uncensored.
        let resp = CatalogResponse {
            status: "serving".to_string(),
            active_model: Some("Custom-Active-Model".to_string()),
            active_path: Some("/models/Custom-Uncensored-Dir".to_string()),
            active_drafter: None,
            mem_available_mib: Some(16 * 1024),
            mem_total_mib: Some(128 * 1024),
            models: vec![long_model, short_model],
            drafters: vec![],
        };

        let table = format_catalog_table(&resp, &resp.models, "::1", 8899, true);
        assert!(
            table.contains("LIVE: Custom-Active-Model [uncensored] on [::1]:8899"),
            "{table}"
        );
        assert!(table.contains("..."), "expected truncated cells:\n{table}");
        assert!(table.contains("<1 MiB"), "{table}");

        let lines: Vec<&str> = table.lines().collect();
        let header = lines
            .iter()
            .find(|l| l.contains("Status") && l.contains("Drafter"))
            .expect("header row");
        let row1 = lines
            .iter()
            .find(|l| l.trim_start().starts_with("1 "))
            .expect("row 1");
        let row2 = lines
            .iter()
            .find(|l| l.trim_start().starts_with("2 "))
            .expect("row 2");
        let col_pos = |line: &str, needle: &str| {
            line.find(needle)
                .unwrap_or_else(|| panic!("missing {needle:?} in {line:?}"))
        };
        assert_eq!(
            col_pos(header, "Drafter"),
            col_pos(row1, "draft-col"),
            "row 1 Drafter column misaligned:\n{header}\n{row1}"
        );
        assert_eq!(
            col_pos(header, "Drafter"),
            col_pos(row2, "draft-col"),
            "row 2 Drafter column misaligned:\n{header}\n{row2}"
        );
    }

    #[test]
    fn offload_first_fails_closed_on_invalid_kv_cache_dtype_without_unloading() {
        assert_refused_before_unload("muse_glimmer", None, Some("bogus_dtype"), "kv-cache-dtype");
    }

    #[test]
    fn offload_first_refuses_oversized_deepseek_batch_without_unloading() {
        assert_refused_before_unload("deepseek_v41", Some(17), None, "max-batch-size");
    }

    fn assert_refused_before_unload(
        model_type: &str,
        batch: Option<usize>,
        kv: Option<&str>,
        expected: &str,
    ) {
        use std::io::Read as _;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let active_entry = CatalogEntry {
            name: "Active-Model".to_string(),
            path: PathBuf::from("/models/Active-Model"),
            serve_spec: "/models/Active-Model".to_string(),
            source: "local".to_string(),
            model_type: "deepseek_v41".to_string(),
            architectures: vec![],
            quant: "qtip-apex".to_string(),
            size_bytes: 80 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 5120,
            experts: 384,
            context: 131072,
            drafter_path: None,
            drafter_label: None,
            uncensored: false,
            active: true,
        };
        let target_entry = CatalogEntry {
            name: "Target-Model".to_string(),
            path: PathBuf::from("/models/Target-Model"),
            serve_spec: "/models/Target-Model".to_string(),
            source: "local".to_string(),
            model_type: model_type.to_string(),
            architectures: vec![],
            quant: "nvfp4".to_string(),
            size_bytes: 20 * 1024 * 1024 * 1024,
            has_weights: true,
            kernel_supported: true,
            layers: 40,
            hidden_size: 6656,
            experts: 0,
            context: 32768,
            drafter_path: None,
            drafter_label: None,
            uncensored: false,
            active: false,
        };
        let catalog = CatalogResponse {
            status: "serving".to_string(),
            active_model: Some("Active-Model".to_string()),
            active_path: Some("/models/Active-Model".to_string()),
            active_drafter: None,
            mem_available_mib: Some(24 * 1024),
            mem_total_mib: Some(128 * 1024),
            models: vec![active_entry, target_entry],
            drafters: vec![],
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let port = listener.local_addr().expect("local_addr").port();
        let unload_calls = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let srv_unload = Arc::clone(&unload_calls);
        let srv_done = Arc::clone(&done);
        let body = serde_json::to_string(&catalog).expect("serialize catalog");

        let handle = std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if srv_done.load(Ordering::Acquire) {
                    break;
                }
                let mut stream = stream;
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.starts_with("POST /v1/models/unload") {
                    srv_unload.fetch_add(1, Ordering::SeqCst);
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let args = SwitchArgs {
            model: Some("Target-Model".to_string()),
            models_dir: None,
            host: "127.0.0.1".to_string(),
            port,
            offload_first: true,
            no_drafter: false,
            draft_model: None,
            max_seq_len: None,
            max_batch_size: batch,
            kv_cache_dtype: kv.map(str::to_owned),
            no_wait: true,
            timeout: 10,
            delta_pack: None,
        };

        let result = run_switch(args);
        done.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(("127.0.0.1", port));
        handle.join().expect("mock server thread");

        let err = result.expect_err("invalid switch must fail before offload");
        assert!(
            err.to_string().contains(expected),
            "unexpected error: {err:#}"
        );
        assert_eq!(
            unload_calls.load(Ordering::SeqCst),
            0,
            "fail-closed pre-validation must never invoke /v1/models/unload"
        );
    }

    #[test]
    fn draft_model_validation_allows_hf_repo_ids_and_rejects_missing_local_paths() {
        assert!(validate_draft_model_arg(Path::new("z-lab/Qwen3.6-35B-A3B-DFlash")).is_ok());
        assert!(validate_draft_model_arg(Path::new("/nonexistent/local/drafter")).is_err());
        assert!(validate_draft_model_arg(Path::new("./nonexistent/drafter")).is_err());
        assert!(validate_draft_model_arg(Path::new("nonexistent-single-dir")).is_err());
    }

    #[test]
    fn fetch_live_catalog_error_classifier_fails_closed_on_timeouts_and_bad_uris() {
        assert!(is_server_not_running_error(&ureq::Error::ConnectionFailed));
        assert!(is_server_not_running_error(&ureq::Error::Io(
            io::Error::from(io::ErrorKind::ConnectionRefused),
        )));
        assert!(!is_server_not_running_error(&ureq::Error::Timeout(
            ureq::Timeout::Global,
        )));
        assert!(!is_server_not_running_error(&ureq::Error::HostNotFound));
        assert!(!is_server_not_running_error(&ureq::Error::BadUri(
            "bad".to_string()
        )));
        assert!(!is_server_not_running_error(&ureq::Error::Io(
            io::Error::from(io::ErrorKind::TimedOut),
        )));
    }

    #[test]
    fn local_admin_token_reader_loopback_gate_and_http_header_attachment() {
        use std::io::Read as _;
        use std::sync::{Arc, Mutex};

        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("10.0.0.5"));
        assert!(!is_loopback_host("example.com"));

        let tmp = tempfile::tempdir().expect("tempdir");
        let missing = tmp.path().join("missing.token");
        let empty = tmp.path().join("empty.token");
        let valid = tmp.path().join("admin.8899.token");
        std::fs::write(&empty, "   \n").expect("write empty");
        std::fs::write(&valid, "deadbeef1234\n").expect("write token");
        assert_eq!(
            read_local_admin_token_from(&[missing, empty, valid]).as_deref(),
            Some("deadbeef1234")
        );

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new(Vec::<String>::new()));
        let cap_srv = Arc::clone(&captured);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming().take(2).flatten() {
                let mut stream = stream;
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                cap_srv.lock().expect("lock").push(req);
                let body = r#"{"status":"already_idle","model":"m"}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let switch_args = SwitchArgs {
            model: Some("Target-Model".to_string()),
            models_dir: None,
            host: "127.0.0.1".to_string(),
            port,
            offload_first: false,
            no_drafter: false,
            draft_model: None,
            max_seq_len: None,
            max_batch_size: None,
            kv_cache_dtype: None,
            no_wait: true,
            timeout: 5,
            delta_pack: None,
        };
        post_switch_and_wait_with_admin_token(
            &switch_args,
            "Target-Model",
            false,
            None,
            Some("tok-switch-123"),
        )
        .expect("switch 200");
        let _ = post_unload_and_wait_with_admin_token(
            "127.0.0.1",
            port,
            5,
            None,
            Some("tok-unload-456"),
        );
        handle.join().expect("server thread");

        let reqs = captured.lock().expect("lock");
        assert_eq!(reqs.len(), 2);
        assert!(
            reqs[0]
                .to_ascii_lowercase()
                .contains("x-flux-admin-token: tok-switch-123"),
            "switch request missing x-flux-admin-token: {}",
            reqs[0]
        );
        assert!(
            reqs[1]
                .to_ascii_lowercase()
                .contains("x-flux-admin-token: tok-unload-456"),
            "unload request missing x-flux-admin-token: {}",
            reqs[1]
        );
    }

    #[test]
    fn cold_start_profile_env_merges_without_overwriting_operator_exports() {
        let mut wanted = std::collections::BTreeMap::new();
        wanted.insert("FLUX_MEM_FLOOR_MIB".to_string(), "4096".to_string());
        wanted.insert("ATLAS_CUSTOM_GATE".to_string(), "1".to_string());
        let current = vec![
            ("PATH".to_string(), "/usr/bin".to_string()),
            ("FLUX_MEM_FLOOR_MIB".to_string(), "8192".to_string()),
        ];
        let merged = merge_cold_start_profile_env(current, Some(&wanted));
        assert_eq!(merged.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(
            merged.get("FLUX_MEM_FLOOR_MIB").map(String::as_str),
            Some("8192"),
            "operator export must win over profile env"
        );
        assert_eq!(
            merged.get("ATLAS_CUSTOM_GATE").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            merged
                .get("ATLAS_SWAP_PROFILE_ENV_KEYS")
                .map(String::as_str),
            Some("ATLAS_CUSTOM_GATE")
        );
    }

    #[test]
    fn cli_parses_delta_pack_flag_on_switch_command() {
        let parsed = EntryCli::try_parse_from([
            "flux-cli",
            "switch",
            "glimmer",
            "--delta-pack",
            "/models/glimmer-uncensored.flxd",
        ])
        .expect("parse switch with --delta-pack");
        let EntryCommand::Switch(s_args) = parsed.command else {
            panic!("expected Switch");
        };
        assert_eq!(s_args.model.as_deref(), Some("glimmer"));
        assert_eq!(
            s_args.delta_pack,
            Some(PathBuf::from("/models/glimmer-uncensored.flxd"))
        );
        assert!(has_switch_overrides(&s_args));

        let without = EntryCli::try_parse_from(["flux-cli", "switch", "glimmer"])
            .expect("parse switch without --delta-pack");
        let EntryCommand::Switch(w_args) = without.command else {
            panic!("expected Switch");
        };
        assert!(w_args.delta_pack.is_none());
    }

    #[test]
    fn delta_pack_validation_formats_verified_status_and_fails_closed_on_missing_or_corrupt() {
        use spark_model::weight_map::variant_delta::VariantDeltaPackWriter;

        let tmp = tempfile::tempdir().expect("tempdir");
        let valid_path = tmp.path().join("glimmer-uncensored.flxd");
        let corrupt_path = tmp.path().join("corrupt.flxd");
        let missing_path = tmp.path().join("does-not-exist.flxd");
        let ignored_path = tmp.path().join("notes.txt");

        let base_merkle = [0xABu8; 32];
        let target_merkle = [0xCDu8; 32];
        let base_u4 = vec![0x3Cu8; 2048];
        let mut target_u4 = base_u4.clone();
        for (idx, byte) in target_u4.iter_mut().enumerate().take(64) {
            *byte = (*byte).wrapping_add((idx % 3) as u8);
        }
        let unchanged = vec![0x55u8; 1024];

        let mut writer = VariantDeltaPackWriter::create(
            &valid_path,
            "Muse-Glimmer-1.5-30B-NVFP4",
            "Muse-Glimmer-1.5-30B-Uncensored-NVFP4",
            base_merkle,
            target_merkle,
        )
        .expect("create flxd");
        writer
            .add_u4_tensor("blk.0.attn_q.weight", &base_u4, &target_u4)
            .expect("add delta tensor");
        writer
            .add_u4_tensor("blk.1.unchanged.weight", &unchanged, &unchanged)
            .expect("add identical tensor");
        writer.finish().expect("finish flxd");

        std::fs::write(&corrupt_path, b"NOT_A_VALID_FLXD01_ARCHIVE").expect("write corrupt");
        std::fs::write(&ignored_path, b"ignore me").expect("write txt");

        // Valid archive inspects and formats all required metadata cleanly.
        let summary = inspect_delta_pack(&valid_path).expect("valid flxd must pass");
        let status = format_delta_pack_status(&valid_path, &summary);
        assert!(status.contains("Muse-Glimmer-1.5-30B-NVFP4"), "{status}");
        assert!(
            status.contains("Muse-Glimmer-1.5-30B-Uncensored-NVFP4"),
            "{status}"
        );
        assert!(status.contains("GiB"), "{status}");
        assert!(status.contains("Compression:"), "{status}");
        assert!(status.contains("1 identical skipped"), "{status}");
        assert!(status.contains(&"ab".repeat(32)), "{status}");

        // Discovery finds sorted `.flxd` files and skips non-`.flxd` files.
        let discovered = discover_delta_packs_in_dir(tmp.path());
        assert_eq!(discovered, vec![corrupt_path.clone(), valid_path.clone()]);
        let block = format_discovered_delta_packs(&discovered);
        assert!(block.contains("INVALID"), "{block}");
        assert!(
            block.contains("Muse-Glimmer-1.5-30B-Uncensored-NVFP4"),
            "{block}"
        );

        // Fail-closed in `run_switch` BEFORE any HTTP call on missing or corrupt `.flxd`!
        for bad_path in [missing_path, corrupt_path] {
            let args = SwitchArgs {
                model: Some("glimmer".to_string()),
                models_dir: None,
                host: "127.0.0.1".to_string(),
                port: 1, // unreachable port: must fail on FLXD01 validation before any connect!
                offload_first: true,
                no_drafter: false,
                draft_model: None,
                max_seq_len: None,
                max_batch_size: None,
                kv_cache_dtype: None,
                no_wait: true,
                timeout: 5,
                delta_pack: Some(bad_path),
            };
            let err = run_switch(args)
                .expect_err("corrupt/missing --delta-pack must fail closed before switch");
            assert!(
                err.to_string().contains("validating FLXD01 delta pack"),
                "unexpected error: {err:#}"
            );
        }
    }
}
