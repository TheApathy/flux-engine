// SPDX-License-Identifier: AGPL-3.0-only

//! `spark doctor`: host, memory, GPU/CUDA, auto-profile, and model diagnostics.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::cli::FLUX_VERSION;
use crate::main_modules::auto_profile::{
    AUTO_PROFILE_ENV, compute_auto_profile_defaults, parse_auto_profile_enabled,
    sm_arch_from_compute_capability,
};

const BYTES_PER_KIB: u64 = 1024;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_GB: f64 = 1_000_000_000.0;
const NVIDIA_PARAMS_PATH: &str = "/proc/driver/nvidia/params";

/// NVIDIA driver P2P and Resizable BAR override keys inspected in `/proc/driver/nvidia/params`.
pub(crate) const NVIDIA_P2P_PARAM_KEYS: &[&str] = &[
    "ForceP2P",
    "RMForceP2PType",
    "RMPcieP2PType",
    "GrdmaPciTopoCheckOverride",
    "EnableResizableBar",
];

const NVIDIA_P2P_OVERRIDE_KEYS: &[&str] = &[
    "ForceP2P",
    "RMForceP2PType",
    "RMPcieP2PType",
    "GrdmaPciTopoCheckOverride",
];

/// CLI arguments for `spark doctor`.
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct DoctorArgs {
    /// Optional local model directory to inspect (`config.json` and `.safetensors` shards).
    #[arg(long, value_name = "PATH")]
    pub model: Option<PathBuf>,

    /// Emit machine-readable JSON instead of the human-readable report.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Host operating system and architecture summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct SystemInfo {
    pub os: String,
    pub arch: String,
    pub cpu_count: Option<usize>,
    pub flux_version: String,
}

/// Parsed `/proc/meminfo` memory headroom summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct MemInfo {
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub mem_total_gib: f64,
    pub mem_available_gib: f64,
    pub available_pct: f64,
}

/// Single GPU entry parsed from `nvidia-smi`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct GpuDevice {
    pub index: usize,
    pub name: String,
    pub compute_capability: Option<String>,
    pub sm_arch: u32,
    pub memory_total_mib: Option<u64>,
    pub driver_version: Option<String>,
}

/// CUDA toolchain and GPU discovery report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct GpuReport {
    pub nvidia_smi_available: bool,
    pub gpus: Vec<GpuDevice>,
    pub nvcc_version: Option<String>,
}

/// Per-GPU PCIe link generation and lane width parsed from `nvidia-smi`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PcieLinkInfo {
    pub gpu_index: usize,
    pub link_gen_current: Option<u32>,
    pub link_gen_max: Option<u32>,
    pub link_width_current: Option<u32>,
    pub link_width_max: Option<u32>,
    pub is_uma_or_na: bool,
}

/// Parsed P2P and Resizable BAR override settings from `/proc/driver/nvidia/params`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct NvidiaP2pParams {
    pub params_readable: bool,
    pub registry_dwords: Option<String>,
    pub configured_keys: BTreeMap<String, String>,
    pub p2p_override_configured: bool,
}

impl NvidiaP2pParams {
    fn unreadable() -> Self {
        Self {
            params_readable: false,
            registry_dwords: None,
            configured_keys: BTreeMap::new(),
            p2p_override_configured: false,
        }
    }
}

/// PCIe link health and NVIDIA P2P override audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PcieP2pHealth {
    pub is_uma_single_node: bool,
    pub links: Vec<PcieLinkInfo>,
    pub p2p_params: NvidiaP2pParams,
    pub summary: String,
}

/// Auto-profile (`ATLAS_AUTO_PROFILE`) diagnostic status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct AutoProfileStatus {
    pub env_var: String,
    pub raw_value: Option<String>,
    pub enabled: Option<bool>,
    pub error: Option<String>,
    pub matched_profile: Option<String>,
}

/// Quantization summary extracted from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct QuantizationSummary {
    pub quant_method: Option<String>,
    pub bits: Option<u64>,
}

/// Model architecture summary extracted from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct ModelConfigSummary {
    pub model_type: Option<String>,
    pub num_hidden_layers: Option<u64>,
    pub num_experts: Option<u64>,
    pub hidden_size: Option<u64>,
    pub quantization_config: Option<QuantizationSummary>,
}

/// Combined model directory inspection (`config.json` + `.safetensors` shards).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ModelInspection {
    pub path: String,
    pub config_present: bool,
    pub config: Option<ModelConfigSummary>,
    pub config_error: Option<String>,
    pub safetensors_shards: usize,
    pub safetensors_total_bytes: u64,
    pub safetensors_total_gb: f64,
}

/// Complete `spark doctor` diagnostic report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct DoctorReport {
    pub system: SystemInfo,
    pub memory: Option<MemInfo>,
    pub gpu: GpuReport,
    pub pcie_p2p: PcieP2pHealth,
    pub auto_profile: AutoProfileStatus,
    pub model: Option<ModelInspection>,
}

/// Execute `spark doctor` and print either the human-readable or JSON report.
///
/// # Errors
/// Returns an error if `--model` points to a nonexistent path or if JSON serialization fails.
pub(crate) fn run(args: DoctorArgs) -> Result<()> {
    let report = collect_report(args.model.as_deref())?;
    if args.json {
        let json = format_json_report(&report)?;
        println!("{json}");
    } else {
        print!("{}", format_human_report(&report));
    }
    Ok(())
}

/// Collect live host, GPU, auto-profile, and optional model diagnostics.
fn collect_report(model_path: Option<&Path>) -> Result<DoctorReport> {
    let system = SystemInfo {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        cpu_count: std::thread::available_parallelism().ok().map(|n| n.get()),
        flux_version: FLUX_VERSION.to_owned(),
    };

    let memory = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|contents| parse_meminfo(&contents));

    let gpu = probe_gpu();
    let pcie_p2p = probe_pcie_p2p(&gpu.gpus);

    let model = match model_path {
        Some(path) => Some(inspect_model_dir(path)?),
        None => None,
    };

    let raw_auto_profile = std::env::var(AUTO_PROFILE_ENV).ok();
    let sm_arch = gpu.gpus.first().map_or(0, |g| g.sm_arch);
    let model_type = model
        .as_ref()
        .and_then(|m| m.config.as_ref())
        .and_then(|c| c.model_type.as_deref());
    let auto_profile =
        evaluate_auto_profile_status(raw_auto_profile.as_deref(), sm_arch, model_type);

    Ok(DoctorReport {
        system,
        memory,
        gpu,
        pcie_p2p,
        auto_profile,
        model,
    })
}

/// Parse Linux `/proc/meminfo` for `MemTotal` and `MemAvailable`.
#[must_use]
pub(crate) fn parse_meminfo(contents: &str) -> Option<MemInfo> {
    let mut mem_total_kib: Option<u64> = None;
    let mut mem_available_kib: Option<u64> = None;
    let mut mem_free_kib: Option<u64> = None;

    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            mem_total_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            mem_available_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            mem_free_kib = parse_kib_field(rest);
        }
    }

    let total_kib = mem_total_kib?;
    let available_kib = mem_available_kib.or(mem_free_kib)?;
    let mem_total_bytes = total_kib.saturating_mul(BYTES_PER_KIB);
    let mem_available_bytes = available_kib.saturating_mul(BYTES_PER_KIB);
    let mem_total_gib = mem_total_bytes as f64 / BYTES_PER_GIB;
    let mem_available_gib = mem_available_bytes as f64 / BYTES_PER_GIB;
    let available_pct = if mem_total_bytes > 0 {
        (mem_available_bytes as f64 / mem_total_bytes as f64) * 100.0
    } else {
        0.0
    };

    Some(MemInfo {
        mem_total_bytes,
        mem_available_bytes,
        mem_total_gib,
        mem_available_gib,
        available_pct,
    })
}

fn parse_kib_field(field: &str) -> Option<u64> {
    field.split_whitespace().next()?.parse::<u64>().ok()
}

/// Probe `nvidia-smi` and `nvcc`, degrading gracefully when absent.
fn probe_gpu() -> GpuReport {
    let smi_output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let (nvidia_smi_available, gpus) = match smi_output {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            (true, parse_nvidia_smi_csv(&stdout))
        }
        _ => (false, Vec::new()),
    };

    let nvcc_version = Command::new("nvcc")
        .arg("--version")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| parse_nvcc_version(&String::from_utf8_lossy(&out.stdout)));

    GpuReport {
        nvidia_smi_available,
        gpus,
        nvcc_version,
    }
}

/// Parse CSV lines from `nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits`.
#[must_use]
pub(crate) fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 3 {
            continue;
        }
        let Ok(index) = cols[0].parse::<usize>() else {
            continue;
        };
        let name = cols[1].to_owned();
        let compute_capability = clean_smi_field(cols[2]);
        let sm_arch = compute_capability
            .as_deref()
            .and_then(parse_compute_cap)
            .map_or(0, |cc| sm_arch_from_compute_capability(Some(cc)));
        let memory_total_mib = cols
            .get(3)
            .and_then(|s| clean_smi_field(s))
            .and_then(|s| s.parse::<u64>().ok());
        let driver_version = cols.get(4).and_then(|s| clean_smi_field(s));

        devices.push(GpuDevice {
            index,
            name,
            compute_capability,
            sm_arch,
            memory_total_mib,
            driver_version,
        });
    }
    devices
}

fn clean_smi_field(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("[N/A]")
        || trimmed.eq_ignore_ascii_case("[Not Supported]")
        || trimmed == "N/A"
    {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Probe per-GPU PCIe link health via `nvidia-smi` and P2P driver overrides via
/// `/proc/driver/nvidia/params`, degrading gracefully on UMA/integrated or CPU-only hosts.
fn probe_pcie_p2p(gpus: &[GpuDevice]) -> PcieP2pHealth {
    let links = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| parse_pcie_csv(&String::from_utf8_lossy(&out.stdout)))
        .unwrap_or_default();

    let p2p_params = match fs::read_to_string(NVIDIA_PARAMS_PATH) {
        Ok(contents) => parse_nvidia_p2p_params(&contents),
        Err(_) => NvidiaP2pParams::unreadable(),
    };

    build_pcie_p2p_health(gpus, links, p2p_params)
}

/// Assemble a [`PcieP2pHealth`] summary from probed GPUs, PCIe links, and driver params.
#[must_use]
pub(crate) fn build_pcie_p2p_health(
    gpus: &[GpuDevice],
    links: Vec<PcieLinkInfo>,
    p2p_params: NvidiaP2pParams,
) -> PcieP2pHealth {
    let is_uma_single_node = (gpus.len() == 1
        && (gpus[0].memory_total_mib.is_none() || links.first().is_some_and(|l| l.is_uma_or_na)))
        || (gpus.is_empty() && links.len() == 1 && links[0].is_uma_or_na);

    let summary = if is_uma_single_node {
        "UMA single-node (N/A)".to_owned()
    } else if gpus.is_empty() && links.is_empty() {
        "no GPUs detected".to_owned()
    } else if p2p_params.p2p_override_configured {
        "P2P override configured".to_owned()
    } else if !p2p_params.params_readable {
        format!("P2P params unavailable ({NVIDIA_PARAMS_PATH} not readable)")
    } else if gpus.len() > 1 || links.len() > 1 {
        "P2P override not configured (recommended on multi-GPU PCIe hosts)".to_owned()
    } else {
        "P2P override not configured (single discrete GPU)".to_owned()
    };

    PcieP2pHealth {
        is_uma_single_node,
        links,
        p2p_params,
        summary,
    }
}

/// Parse CSV lines from
/// `nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader,nounits`.
#[must_use]
pub(crate) fn parse_pcie_csv(stdout: &str) -> Vec<PcieLinkInfo> {
    let mut links = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 5 {
            continue;
        }
        let Ok(gpu_index) = cols[0].parse::<usize>() else {
            continue;
        };
        let link_gen_current = clean_smi_field(cols[1]).and_then(|s| s.parse::<u32>().ok());
        let link_gen_max = clean_smi_field(cols[2]).and_then(|s| s.parse::<u32>().ok());
        let link_width_current = clean_smi_field(cols[3]).and_then(|s| s.parse::<u32>().ok());
        let link_width_max = clean_smi_field(cols[4]).and_then(|s| s.parse::<u32>().ok());
        let is_uma_or_na = link_gen_current.is_none()
            && link_gen_max.is_none()
            && link_width_current.is_none()
            && link_width_max.is_none();

        links.push(PcieLinkInfo {
            gpu_index,
            link_gen_current,
            link_gen_max,
            link_width_current,
            link_width_max,
            is_uma_or_na,
        });
    }
    links
}

/// Parse `/proc/driver/nvidia/params` for `NVreg_RegistryDwords` P2P override keys
/// (`ForceP2P`, `RMForceP2PType`, `RMPcieP2PType`, `GrdmaPciTopoCheckOverride`,
/// `EnableResizableBar`).
#[must_use]
pub(crate) fn parse_nvidia_p2p_params(contents: &str) -> NvidiaP2pParams {
    let mut registry_dwords: Option<String> = None;
    let mut configured_keys = BTreeMap::new();

    for line in contents.lines() {
        let Some((raw_key, raw_val)) = line.split_once(':') else {
            continue;
        };
        let key = raw_key.trim();
        let stripped_key = key.strip_prefix("NVreg_").unwrap_or(key);
        let val = trim_param_quotes(raw_val);

        if stripped_key.eq_ignore_ascii_case("RegistryDwords")
            || stripped_key.eq_ignore_ascii_case("RegistryDwordsPerDevice")
        {
            if val.is_empty() {
                continue;
            }
            if stripped_key.eq_ignore_ascii_case("RegistryDwords") {
                registry_dwords = Some(val.to_owned());
            }
            for token in val.split([';', ',', ' ', '\t']) {
                let token = token.trim();
                let Some((dword_key, dword_val)) = token.split_once('=') else {
                    continue;
                };
                let dword_val = trim_param_quotes(dword_val);
                if let Some(canonical) = match_p2p_param_key(dword_key.trim())
                    && is_truthy_param_value(dword_val)
                {
                    configured_keys.insert(canonical.to_owned(), dword_val.to_owned());
                }
            }
        } else if let Some(canonical) = match_p2p_param_key(stripped_key)
            && is_truthy_param_value(val)
        {
            configured_keys.insert(canonical.to_owned(), val.to_owned());
        }
    }

    let p2p_override_configured = NVIDIA_P2P_OVERRIDE_KEYS
        .iter()
        .any(|&key| configured_keys.contains_key(key));

    NvidiaP2pParams {
        params_readable: true,
        registry_dwords,
        configured_keys,
        p2p_override_configured,
    }
}

fn trim_param_quotes(raw: &str) -> &str {
    raw.trim().trim_matches('"').trim_matches('\'').trim()
}

fn match_p2p_param_key(key: &str) -> Option<&'static str> {
    NVIDIA_P2P_PARAM_KEYS
        .iter()
        .copied()
        .find(|candidate| candidate.eq_ignore_ascii_case(key))
}

fn is_truthy_param_value(val: &str) -> bool {
    let trimmed = val.trim();
    !trimmed.is_empty()
        && !trimmed.eq_ignore_ascii_case("0")
        && !trimmed.eq_ignore_ascii_case("0x0")
        && !trimmed.eq_ignore_ascii_case("false")
        && !trimmed.eq_ignore_ascii_case("off")
        && !trimmed.eq_ignore_ascii_case("no")
}

fn parse_compute_cap(raw: &str) -> Option<(u32, u32)> {
    let (major, minor) = raw.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Extract the CUDA release version from `nvcc --version` output.
#[must_use]
pub(crate) fn parse_nvcc_version(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        if let Some(idx) = line.find("release ") {
            let after = &line[idx + "release ".len()..];
            let version = after
                .split(|c: char| c == ',' || c.is_whitespace())
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())?;
            return Some(version.to_owned());
        }
    }
    None
}

/// Evaluate `ATLAS_AUTO_PROFILE` state and (when GPU + model type are known) whether a profile matches.
#[must_use]
pub(crate) fn evaluate_auto_profile_status(
    raw_value: Option<&str>,
    sm_arch: u32,
    model_type: Option<&str>,
) -> AutoProfileStatus {
    match parse_auto_profile_enabled(raw_value) {
        Ok(enabled) => {
            let matched_profile = if enabled {
                model_type.and_then(|mt| {
                    let is_qwen4_exp = mt.to_ascii_lowercase().contains("qwen4")
                        || mt.to_ascii_lowercase().contains("qwen3_next")
                        || mt.to_ascii_lowercase().contains("flash_next");
                    let plan =
                        compute_auto_profile_defaults(mt, is_qwen4_exp, sm_arch, &BTreeMap::new());
                    plan.profile_name.map(str::to_owned)
                })
            } else {
                None
            };
            AutoProfileStatus {
                env_var: AUTO_PROFILE_ENV.to_owned(),
                raw_value: raw_value.map(str::to_owned),
                enabled: Some(enabled),
                error: None,
                matched_profile,
            }
        }
        Err(err) => AutoProfileStatus {
            env_var: AUTO_PROFILE_ENV.to_owned(),
            raw_value: raw_value.map(str::to_owned),
            enabled: None,
            error: Some(err),
            matched_profile: None,
        },
    }
}

/// Inspect a local model directory for `config.json` metadata and `.safetensors` shards.
///
/// # Errors
/// Returns an error if `path` does not exist or cannot be read as a directory.
pub(crate) fn inspect_model_dir(path: &Path) -> Result<ModelInspection> {
    let meta = fs::metadata(path)
        .with_context(|| format!("model path does not exist: {}", path.display()))?;
    if !meta.is_dir() {
        anyhow::bail!("model path is not a directory: {}", path.display());
    }

    let config_path = path.join("config.json");
    let (config_present, config, config_error) = if config_path.is_file() {
        match fs::read_to_string(&config_path) {
            Ok(raw) => match parse_model_config(&raw) {
                Ok(summary) => (true, Some(summary), None),
                Err(err) => (true, None, Some(err.to_string())),
            },
            Err(err) => (
                true,
                None,
                Some(format!("failed to read config.json: {err}")),
            ),
        }
    } else {
        (false, None, None)
    };

    let mut safetensors_shards: usize = 0;
    let mut safetensors_total_bytes: u64 = 0;
    for entry in
        fs::read_dir(path).with_context(|| format!("reading model directory {}", path.display()))?
    {
        let entry = entry?;
        let entry_path = entry.path();
        if entry_path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            && let Ok(entry_meta) = entry.metadata()
            && entry_meta.is_file()
        {
            safetensors_shards += 1;
            safetensors_total_bytes = safetensors_total_bytes.saturating_add(entry_meta.len());
        }
    }

    Ok(ModelInspection {
        path: path.display().to_string(),
        config_present,
        config,
        config_error,
        safetensors_shards,
        safetensors_total_bytes,
        safetensors_total_gb: safetensors_total_bytes as f64 / BYTES_PER_GB,
    })
}

/// Parse key architectural fields from a HuggingFace `config.json` string.
///
/// # Errors
/// Returns an error if `raw_json` is not valid JSON or not a JSON object.
pub(crate) fn parse_model_config(raw_json: &str) -> Result<ModelConfigSummary> {
    let root: serde_json::Value =
        serde_json::from_str(raw_json).context("parsing config.json as JSON")?;
    let Some(obj) = root.as_object() else {
        anyhow::bail!("config.json root must be a JSON object");
    };
    let text_cfg = obj
        .get("text_config")
        .and_then(serde_json::Value::as_object);

    let model_type = obj
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            text_cfg
                .and_then(|tc| tc.get("model_type"))
                .and_then(serde_json::Value::as_str)
        })
        .map(str::to_owned);

    let lookup_u64 = |keys: &[&str]| -> Option<u64> {
        for &key in keys {
            if let Some(v) = obj.get(key).and_then(serde_json::Value::as_u64) {
                return Some(v);
            }
            if let Some(v) = text_cfg
                .and_then(|tc| tc.get(key))
                .and_then(serde_json::Value::as_u64)
            {
                return Some(v);
            }
        }
        None
    };

    let num_hidden_layers = lookup_u64(&["num_hidden_layers", "n_layer"]);
    let num_experts = lookup_u64(&["num_experts", "num_local_experts", "n_routed_experts"]);
    let hidden_size = lookup_u64(&["hidden_size", "n_embd"]);

    let quant_obj = obj
        .get("quantization_config")
        .or_else(|| text_cfg.and_then(|tc| tc.get("quantization_config")))
        .and_then(serde_json::Value::as_object);

    let quantization_config = quant_obj.map(|q| QuantizationSummary {
        quant_method: q
            .get("quant_method")
            .or_else(|| q.get("quant_algo"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        bits: q.get("bits").and_then(serde_json::Value::as_u64),
    });

    Ok(ModelConfigSummary {
        model_type,
        num_hidden_layers,
        num_experts,
        hidden_size,
        quantization_config,
    })
}

/// Render a human-readable diagnostic report.
#[must_use]
pub(crate) fn format_human_report(report: &DoctorReport) -> String {
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Flux Doctor (v{})", report.system.flux_version);
    let _ = writeln!(out, "========================================");
    let cpus = report
        .system
        .cpu_count
        .map_or_else(|| "unknown".to_owned(), |n| n.to_string());
    let _ = writeln!(
        out,
        "System:       {}/{} ({cpus} CPUs)",
        report.system.os, report.system.arch
    );

    if let Some(mem) = &report.memory {
        let _ = writeln!(
            out,
            "Memory (UMA): {:.2} GiB available / {:.2} GiB total ({:.1}% headroom)",
            mem.mem_available_gib, mem.mem_total_gib, mem.available_pct
        );
    } else {
        let _ = writeln!(
            out,
            "Memory (UMA): unavailable (/proc/meminfo not readable)"
        );
    }

    match &report.gpu.nvcc_version {
        Some(ver) => {
            let _ = writeln!(out, "CUDA nvcc:    release {ver}");
        }
        None => {
            let _ = writeln!(out, "CUDA nvcc:    not found");
        }
    }

    if !report.gpu.nvidia_smi_available {
        let _ = writeln!(out, "GPU:          none detected (nvidia-smi unavailable)");
    } else if report.gpu.gpus.is_empty() {
        let _ = writeln!(out, "GPU:          none detected");
    } else {
        for gpu in &report.gpu.gpus {
            let cc = gpu.compute_capability.as_deref().unwrap_or("unknown");
            let mem = gpu
                .memory_total_mib
                .map_or_else(|| "UMA/shared".to_owned(), |mib| format!("{mib} MiB"));
            let driver = gpu.driver_version.as_deref().unwrap_or("unknown");
            let _ = writeln!(
                out,
                "GPU [{}]:      {} (SM {}, cc {}, mem {}, driver {})",
                gpu.index, gpu.name, gpu.sm_arch, cc, mem, driver
            );
        }
    }

    if report.pcie_p2p.is_uma_single_node {
        let _ = writeln!(out, "PCIe & P2P:   {}", report.pcie_p2p.summary);
    } else {
        let keys_suffix = if report.pcie_p2p.p2p_params.configured_keys.is_empty() {
            String::new()
        } else {
            let pairs: Vec<String> = report
                .pcie_p2p
                .p2p_params
                .configured_keys
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            format!(" ({})", pairs.join(", "))
        };
        let _ = writeln!(
            out,
            "PCIe & P2P:   {}{keys_suffix}",
            report.pcie_p2p.summary
        );
        for link in &report.pcie_p2p.links {
            if link.is_uma_or_na {
                let _ = writeln!(out, "  PCIe [{}]:  UMA/integrated (N/A)", link.gpu_index);
            } else {
                let gen_cur = link
                    .link_gen_current
                    .map_or_else(|| "?".to_owned(), |v| v.to_string());
                let gen_max = link
                    .link_gen_max
                    .map_or_else(|| "?".to_owned(), |v| v.to_string());
                let width_cur = link
                    .link_width_current
                    .map_or_else(|| "?".to_owned(), |v| v.to_string());
                let width_max = link
                    .link_width_max
                    .map_or_else(|| "?".to_owned(), |v| v.to_string());
                let _ = writeln!(
                    out,
                    "  PCIe [{}]:  Gen{gen_cur} x{width_cur} (max Gen{gen_max} x{width_max})",
                    link.gpu_index
                );
            }
        }
    }

    match (report.auto_profile.enabled, &report.auto_profile.error) {
        (Some(true), _) => {
            let source = report
                .auto_profile
                .raw_value
                .as_deref()
                .map_or("default", |_| "env");
            let matched = report
                .auto_profile
                .matched_profile
                .as_deref()
                .map_or_else(String::new, |p| format!(" (matched: {p})"));
            let _ = writeln!(
                out,
                "Auto-Profile: enabled ({source}, {}){matched}",
                report.auto_profile.env_var
            );
        }
        (Some(false), _) => {
            let _ = writeln!(
                out,
                "Auto-Profile: disabled ({}={})",
                report.auto_profile.env_var,
                report.auto_profile.raw_value.as_deref().unwrap_or("0")
            );
        }
        (None, Some(err)) => {
            let _ = writeln!(out, "Auto-Profile: INVALID ({err})");
        }
        (None, None) => {
            let _ = writeln!(out, "Auto-Profile: unknown");
        }
    }

    if let Some(model) = &report.model {
        let _ = writeln!(out, "----------------------------------------");
        let _ = writeln!(out, "Model Path:   {}", model.path);
        if let Some(cfg) = &model.config {
            let _ = writeln!(
                out,
                "  model_type:        {}",
                cfg.model_type.as_deref().unwrap_or("unknown")
            );
            let _ = writeln!(
                out,
                "  num_hidden_layers: {}",
                cfg.num_hidden_layers
                    .map_or_else(|| "unknown".to_owned(), |n| n.to_string())
            );
            let _ = writeln!(
                out,
                "  num_experts:       {}",
                cfg.num_experts
                    .map_or_else(|| "dense (none)".to_owned(), |n| n.to_string())
            );
            let quant_desc = match &cfg.quantization_config {
                Some(q) => {
                    let method = q.quant_method.as_deref().unwrap_or("unknown");
                    match q.bits {
                        Some(bits) => format!("{method} ({bits}-bit)"),
                        None => method.to_owned(),
                    }
                }
                None => "none (BF16/FP16)".to_owned(),
            };
            let _ = writeln!(out, "  quantization:      {quant_desc}");
        } else if let Some(err) = &model.config_error {
            let _ = writeln!(out, "  config.json:       ERROR ({err})");
        } else {
            let _ = writeln!(out, "  config.json:       missing");
        }
        let _ = writeln!(
            out,
            "  safetensors:       {} shard(s), {:.2} GB on disk",
            model.safetensors_shards, model.safetensors_total_gb
        );
    }

    out
}

/// Serialize a [`DoctorReport`] to pretty JSON.
///
/// # Errors
/// Returns an error if serialization fails.
pub(crate) fn format_json_report(report: &DoctorReport) -> Result<String> {
    serde_json::to_string_pretty(report).context("serializing doctor report as JSON")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_meminfo_extracts_total_and_available_headroom() {
        let sample = "\
MemTotal:       131072000 kB
MemFree:         20000000 kB
MemAvailable:    98304000 kB
Buffers:           500000 kB
";
        let info = parse_meminfo(sample).expect("valid /proc/meminfo should parse");
        assert_eq!(info.mem_total_bytes, 131_072_000 * 1024);
        assert_eq!(info.mem_available_bytes, 98_304_000 * 1024);
        assert!((info.available_pct - 75.0).abs() < 1e-6);
        assert!((info.mem_total_gib - 125.0).abs() < 1e-6);
    }

    #[test]
    fn parse_meminfo_falls_back_to_memfree_and_rejects_empty() {
        let fallback = "MemTotal: 1048576 kB\nMemFree: 524288 kB\n";
        let info = parse_meminfo(fallback).expect("fallback to MemFree should parse");
        assert!((info.available_pct - 50.0).abs() < 1e-6);
        assert!(parse_meminfo("Buffers: 123 kB\n").is_none());
    }

    #[test]
    fn parse_nvidia_smi_csv_handles_standard_and_uma_gpus() {
        let smi = "\
0, NVIDIA GB10, 12.1, [N/A], 575.51.03
1, NVIDIA RTX 5090, 12.0, 32607, 575.51.03
";
        let gpus = parse_nvidia_smi_csv(smi);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].name, "NVIDIA GB10");
        assert_eq!(gpus[0].compute_capability.as_deref(), Some("12.1"));
        assert_eq!(gpus[0].sm_arch, 121);
        assert_eq!(gpus[0].memory_total_mib, None);
        assert_eq!(gpus[0].driver_version.as_deref(), Some("575.51.03"));

        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].sm_arch, 120);
        assert_eq!(gpus[1].memory_total_mib, Some(32607));
    }

    #[test]
    fn parse_nvcc_version_extracts_release() {
        let sample = "\
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Cuda compilation tools, release 13.0, V13.0.48
";
        assert_eq!(parse_nvcc_version(sample).as_deref(), Some("13.0"));
        assert_eq!(parse_nvcc_version("unrelated output"), None);
    }

    #[test]
    fn inspect_model_dir_reads_config_and_counts_safetensors_shards() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let config_json = r#"{
            "model_type": "qwen3_next",
            "num_hidden_layers": 48,
            "num_experts": 128,
            "hidden_size": 2560,
            "quantization_config": {
                "quant_method": "modelopt",
                "bits": 4
            }
        }"#;
        fs::write(dir.path().join("config.json"), config_json).expect("write config.json");
        fs::write(
            dir.path().join("model-00001-of-00002.safetensors"),
            vec![0u8; 4096],
        )
        .expect("write shard 1");
        fs::write(
            dir.path().join("model-00002-of-00002.safetensors"),
            vec![0u8; 8192],
        )
        .expect("write shard 2");
        fs::write(dir.path().join("tokenizer.json"), "{}").expect("write tokenizer.json");

        let inspection = inspect_model_dir(dir.path()).expect("inspect model dir");
        assert!(inspection.config_present);
        assert!(inspection.config_error.is_none());
        let cfg = inspection.config.expect("config summary present");
        assert_eq!(cfg.model_type.as_deref(), Some("qwen3_next"));
        assert_eq!(cfg.num_hidden_layers, Some(48));
        assert_eq!(cfg.num_experts, Some(128));
        assert_eq!(cfg.hidden_size, Some(2560));
        assert_eq!(
            cfg.quantization_config,
            Some(QuantizationSummary {
                quant_method: Some("modelopt".to_owned()),
                bits: Some(4),
            })
        );
        assert_eq!(inspection.safetensors_shards, 2);
        assert_eq!(inspection.safetensors_total_bytes, 12_288);
    }

    #[test]
    fn parse_pcie_csv_handles_discrete_gen5_and_uma_na() {
        let discrete = "\
0, 5, 5, 16, 16
1, 5, 5, 16, 16
2, 4, 5, 8, 16
";
        let links = parse_pcie_csv(discrete);
        assert_eq!(links.len(), 3);
        assert_eq!(
            links[0],
            PcieLinkInfo {
                gpu_index: 0,
                link_gen_current: Some(5),
                link_gen_max: Some(5),
                link_width_current: Some(16),
                link_width_max: Some(16),
                is_uma_or_na: false,
            }
        );
        assert_eq!(links[2].link_gen_current, Some(4));
        assert_eq!(links[2].link_gen_max, Some(5));
        assert_eq!(links[2].link_width_current, Some(8));
        assert_eq!(links[2].link_width_max, Some(16));
        assert!(!links[2].is_uma_or_na);

        let uma = "\
0, [N/A], [N/A], [N/A], [N/A]
1, [Not Supported], [Not Supported], N/A, N/A
";
        let uma_links = parse_pcie_csv(uma);
        assert_eq!(uma_links.len(), 2);
        assert_eq!(
            uma_links[0],
            PcieLinkInfo {
                gpu_index: 0,
                link_gen_current: None,
                link_gen_max: None,
                link_width_current: None,
                link_width_max: None,
                is_uma_or_na: true,
            }
        );
        assert!(uma_links[1].is_uma_or_na);
    }

    #[test]
    fn parse_nvidia_p2p_params_configured_missing_and_partial() {
        let configured = "\
EnableResizableBar: 1
RegistryDwords: \"ForceP2P=1;RMForceP2PType=1;RMPcieP2PType=1;GrdmaPciTopoCheckOverride=1\"
RegistryDwordsPerDevice: \"\"
";
        let parsed_full = parse_nvidia_p2p_params(configured);
        assert!(parsed_full.params_readable);
        assert!(parsed_full.p2p_override_configured);
        assert_eq!(
            parsed_full.registry_dwords.as_deref(),
            Some("ForceP2P=1;RMForceP2PType=1;RMPcieP2PType=1;GrdmaPciTopoCheckOverride=1")
        );
        assert_eq!(parsed_full.configured_keys.len(), 5);
        assert_eq!(
            parsed_full
                .configured_keys
                .get("ForceP2P")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            parsed_full
                .configured_keys
                .get("EnableResizableBar")
                .map(String::as_str),
            Some("1")
        );

        let missing = "\
EnableResizableBar: 0
RegistryDwords: \"\"
RegistryDwordsPerDevice: \"\"
";
        let parsed_missing = parse_nvidia_p2p_params(missing);
        assert!(parsed_missing.params_readable);
        assert!(!parsed_missing.p2p_override_configured);
        assert!(parsed_missing.registry_dwords.is_none());
        assert!(parsed_missing.configured_keys.is_empty());

        let partial_rebar_only = "\
EnableResizableBar: 1
RegistryDwords: \"\"
";
        let parsed_rebar = parse_nvidia_p2p_params(partial_rebar_only);
        assert!(parsed_rebar.params_readable);
        assert!(!parsed_rebar.p2p_override_configured);
        assert_eq!(parsed_rebar.configured_keys.len(), 1);
        assert_eq!(
            parsed_rebar
                .configured_keys
                .get("EnableResizableBar")
                .map(String::as_str),
            Some("1")
        );

        let partial_single_p2p = "\
NVreg_RegistryDwords: \"GrdmaPciTopoCheckOverride=1;ForceP2P=0\"
";
        let parsed_single = parse_nvidia_p2p_params(partial_single_p2p);
        assert!(parsed_single.params_readable);
        assert!(parsed_single.p2p_override_configured);
        assert_eq!(parsed_single.configured_keys.len(), 1);
        assert_eq!(
            parsed_single
                .configured_keys
                .get("GrdmaPciTopoCheckOverride")
                .map(String::as_str),
            Some("1")
        );
    }

    #[test]
    fn json_and_human_report_formatting_round_trips() {
        let gpus = parse_nvidia_smi_csv("0, NVIDIA GB10, 12.1, [N/A], 575.51");
        let pcie_p2p = build_pcie_p2p_health(
            &gpus,
            parse_pcie_csv("0, [N/A], [N/A], [N/A], [N/A]"),
            parse_nvidia_p2p_params("EnableResizableBar: 0\nRegistryDwords: \"\"\n"),
        );
        let report = DoctorReport {
            system: SystemInfo {
                os: "linux".to_owned(),
                arch: "aarch64".to_owned(),
                cpu_count: Some(20),
                flux_version: "0.10.0".to_owned(),
            },
            memory: parse_meminfo("MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n"),
            gpu: GpuReport {
                nvidia_smi_available: true,
                gpus,
                nvcc_version: Some("13.0".to_owned()),
            },
            pcie_p2p,
            auto_profile: evaluate_auto_profile_status(None, 121, Some("qwen3_next")),
            model: None,
        };

        let json_str = format_json_report(&report).expect("serialize JSON");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON output");
        assert_eq!(parsed["system"]["arch"], "aarch64");
        assert_eq!(parsed["gpu"]["gpus"][0]["sm_arch"], 121);
        assert_eq!(parsed["pcie_p2p"]["is_uma_single_node"], true);
        assert_eq!(parsed["pcie_p2p"]["summary"], "UMA single-node (N/A)");
        assert_eq!(parsed["auto_profile"]["enabled"], true);
        assert_eq!(parsed["auto_profile"]["matched_profile"], "qwen4_blackwell");

        let human = format_human_report(&report);
        assert!(human.contains("Flux Doctor (v0.10.0)"));
        assert!(human.contains("NVIDIA GB10"));
        assert!(human.contains("SM 121"));
        assert!(human.contains("PCIe & P2P:   UMA single-node (N/A)"));
        assert!(human.contains("qwen4_blackwell"));
    }

    #[test]
    fn pcie_p2p_health_formats_multi_gpu_gen5_with_overrides() {
        let gpus = parse_nvidia_smi_csv(
            "0, NVIDIA RTX PRO 6000, 12.0, 97887, 575.51\n1, NVIDIA RTX PRO 6000, 12.0, 97887, 575.51\n",
        );
        let links = parse_pcie_csv("0, 5, 5, 16, 16\n1, 5, 5, 16, 16\n");
        let params = parse_nvidia_p2p_params(
            "EnableResizableBar: 1\nRegistryDwords: \"ForceP2P=1;RMForceP2PType=1\"\n",
        );
        let pcie_p2p = build_pcie_p2p_health(&gpus, links, params);
        assert!(!pcie_p2p.is_uma_single_node);
        assert_eq!(pcie_p2p.summary, "P2P override configured");

        let report = DoctorReport {
            system: SystemInfo {
                os: "linux".to_owned(),
                arch: "x86_64".to_owned(),
                cpu_count: Some(64),
                flux_version: "0.10.0".to_owned(),
            },
            memory: None,
            gpu: GpuReport {
                nvidia_smi_available: true,
                gpus,
                nvcc_version: Some("13.0".to_owned()),
            },
            pcie_p2p,
            auto_profile: evaluate_auto_profile_status(None, 120, None),
            model: None,
        };

        let human = format_human_report(&report);
        assert!(human.contains(
            "PCIe & P2P:   P2P override configured (EnableResizableBar=1, ForceP2P=1, RMForceP2PType=1)"
        ));
        assert!(human.contains("PCIe [0]:  Gen5 x16 (max Gen5 x16)"));
        assert!(human.contains("PCIe [1]:  Gen5 x16 (max Gen5 x16)"));
    }

    #[test]
    fn cli_parses_doctor_flags() {
        use clap::Parser;
        let parsed = crate::cli::EntryCli::try_parse_from([
            "spark",
            "doctor",
            "--model",
            "/tmp/fake-model",
            "--json",
        ])
        .expect("parse spark doctor");
        match parsed.command {
            crate::cli::EntryCommand::Doctor(args) => {
                assert_eq!(args.model, Some(PathBuf::from("/tmp/fake-model")));
                assert!(args.json);
            }
            other => panic!("expected Doctor command, got {other:?}"),
        }
    }
}
