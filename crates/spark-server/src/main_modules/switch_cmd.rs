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

    /// Maximum seconds to wait for the server to return in 0 GiB idle mode.
    #[arg(long, default_value_t = 120, value_name = "SECS")]
    pub timeout: u64,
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

fn catalog_url(host: &str, port: u16, models_dir: Option<&Path>) -> String {
    let base = format!("http://{host}:{port}/v1/models/catalog");
    match models_dir {
        Some(dir) => format!(
            "{base}?models_dir={}",
            percent_encode_query(&dir.to_string_lossy())
        ),
        None => base,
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
        Err(_) => return None,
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
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes == 0 {
        "-".to_string()
    } else if bytes >= 1024 * 1024 * 1024 {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.0} MiB", bytes as f64 / MIB)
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
    let server_line = if !server_reachable {
        format!("NOT RUNNING on {host}:{port}")
    } else if resp.status == "serving" {
        let name = resp.active_model.as_deref().unwrap_or("<unknown>");
        match resp.active_drafter.as_deref() {
            Some(d) => format!("LIVE: {name} on {host}:{port}  (drafter: {d})"),
            None => format!("LIVE: {name} on {host}:{port}"),
        }
    } else {
        format!("IDLE (0 GiB GPU) on {host}:{port}")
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
        .map(|m| m.name.len())
        .max()
        .unwrap_or(5)
        .clamp(12, 48);
    let arch_w = models
        .iter()
        .map(|m| m.model_type.len())
        .max()
        .unwrap_or(4)
        .clamp(8, 20);
    let quant_w = models
        .iter()
        .map(|m| m.quant.len())
        .max()
        .unwrap_or(5)
        .clamp(8, 18);

    let _ = writeln!(
        out,
        "{:>3}  {:<7}  {:<name_w$}  {:<arch_w$}  {:<quant_w$}  {:>9}  Drafter",
        "#", "Status", "Model", "Arch", "Quant", "Size"
    );
    let _ = writeln!(
        out,
        "{}",
        "-".repeat(3 + 2 + 7 + 2 + name_w + 2 + arch_w + 2 + quant_w + 2 + 9 + 2 + 24)
    );

    for (idx, m) in models.iter().enumerate() {
        let drafter = m.drafter_label.as_deref().unwrap_or("-");
        let size = format_size_gib(m.size_bytes);
        let _ = writeln!(
            out,
            "{:>3}  {:<7}  {:<name_w$}  {:<arch_w$}  {:<quant_w$}  {:>9}  {}",
            idx + 1,
            status_badge(m),
            m.name,
            m.model_type,
            m.quant,
            size,
            drafter,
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
    }
    Ok(())
}

fn post_unload_and_wait(
    host: &str,
    port: u16,
    timeout_secs: u64,
    api_key: Option<&str>,
) -> Result<CatalogResponse> {
    let control_agent = build_http_agent(HTTP_CONTROL_TIMEOUT_SECS);
    let url = format!("http://{host}:{port}/v1/models/unload");
    let mut req = control_agent.post(&url);
    if let Some(tok) = api_key {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut res = req
        .send_json(serde_json::json!({}))
        .with_context(|| format!("POST {url} (is a Flux server running on {host}:{port}?)"))?;
    let status = res.status().as_u16();
    let body = res
        .body_mut()
        .read_to_string()
        .context("reading unload response body")?;

    if status == 200 {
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
        if let Some(Ok(catalog)) = fetch_live_catalog(&probe, host, port, None, api_key)
            && catalog.status == "idle"
        {
            let mem = format_mem_gib(catalog.mem_available_mib, None);
            println!("Offloaded {prev} -> idle (0 GiB GPU) | MemAvailable: {mem}");
            return Ok(catalog);
        }
        if Instant::now() >= deadline {
            bail!(
                "timed out after {timeout_secs}s waiting for {host}:{port} to return in idle mode"
            );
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
    let _ = post_unload_and_wait(&args.host, args.port, args.timeout, api_key.as_deref())?;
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
    api_key: Option<&str>,
) -> Result<()> {
    let control_agent = build_http_agent(HTTP_CONTROL_TIMEOUT_SECS);
    let url = format!("http://{}:{}/v1/models/switch", args.host, args.port);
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
    let mut req = control_agent.post(&url);
    if let Some(tok) = api_key {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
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
        println!("Already serving {name} on {}:{}", args.host, args.port);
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
                    .is_some_and(|am| am == target_name);
                if target_active || saw_disconnect_or_idle {
                    let active = catalog.active_model.as_deref().unwrap_or(&target_name);
                    let mem = format_mem_gib(catalog.mem_available_mib, None);
                    println!(
                        "Serving {active} on {}:{} | MemAvailable: {mem}",
                        args.host, args.port
                    );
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
                "timed out after {}s waiting for {target_name} to start serving on {}:{}",
                args.timeout,
                args.host,
                args.port
            );
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

fn set_or_push_flag(argv: &mut Vec<String>, flag: &str, value: String) {
    if let Some(pos) = argv.iter().position(|a| a == flag)
        && pos + 1 < argv.len()
    {
        argv[pos + 1] = value;
    } else {
        argv.push(flag.to_string());
        argv.push(value);
    }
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
    let mut argv = model_catalog::build_local_launch_argv(entry, &drafter_sel);
    if let Some(max_seq) = args.max_seq_len {
        set_or_push_flag(&mut argv, "--max-seq-len", max_seq.to_string());
    }
    if let Some(max_batch) = args.max_batch_size {
        set_or_push_flag(&mut argv, "--max-batch-size", max_batch.to_string());
    }
    if let Some(ref kv) = args.kv_cache_dtype {
        set_or_push_flag(&mut argv, "--kv-cache-dtype", kv.clone());
    }
    argv.push("--bind".to_string());
    argv.push(args.host.clone());
    argv.push("--port".to_string());
    argv.push(args.port.to_string());
    argv
}

fn exec_local_serve(entry: &CatalogEntry, args: &SwitchArgs) -> Result<()> {
    let argv = build_direct_serve_argv(entry, args);
    let exe = std::env::current_exe().context("cannot determine current executable path")?;
    println!("Launching {} on {}:{}...", entry.name, args.host, args.port);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let err = std::process::Command::new(&exe)
            .args(argv.get(1..).unwrap_or_default())
            .exec();
        Err(anyhow::anyhow!("failed to exec {}: {err}", exe.display()))
    }
    #[cfg(not(unix))]
    {
        let status = std::process::Command::new(&exe)
            .args(argv.get(1..).unwrap_or_default())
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
        match input.to_ascii_lowercase().as_str() {
            "q" | "quit" | "exit" => return Ok(()),
            "r" | "refresh" => continue,
            "u" | "offload" | "unload" => {
                if !server_reachable {
                    println!("No server running on {}:{}.", args.host, args.port);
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

        if server_reachable {
            if catalog.status == "serving" && !target.active {
                let active = catalog.active_model.as_deref().unwrap_or("current model");
                let question = format!(
                    "Offload '{active}' first before loading '{}'? [Y/n/d(irect)]: ",
                    target.name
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
                    }
                    "d" | "direct" => {}
                    _ => {
                        println!("Cancelled.");
                        continue;
                    }
                }
            }
            if let Err(err) = post_switch_and_wait(args, &target.serve_spec, api_key) {
                eprintln!("Switch failed: {err:#}");
                continue;
            }
            return Ok(());
        } else {
            let question = format!(
                "No server on {}:{} — launch '{}' now? [Y/n]: ",
                args.host, args.port, target.name
            );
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
                anyhow::ensure!(
                    draft.is_dir()
                        && (draft.join("config.json").is_file()
                            || draft.join("params.json").is_file()),
                    "draft model '{}' does not exist or has no config.json",
                    draft.display()
                );
            }
            if args.offload_first
                && let Some(ref m) = target
            {
                anyhow::ensure!(
                    m.has_weights,
                    "model '{}' has no weight files on disk ({})",
                    m.name,
                    m.path.display()
                );
                anyhow::ensure!(
                    m.kernel_supported,
                    "model '{}' ({}, hidden={}) has no compiled kernels in this build",
                    m.name,
                    m.model_type,
                    m.hidden_size
                );
            }
            let target_spec = target
                .as_ref()
                .map(|m| m.serve_spec.clone())
                .unwrap_or_else(|| query.clone());
            let already_active = target.as_ref().is_some_and(|m| m.active);

            if args.offload_first && catalog.status == "serving" && !already_active {
                let _ =
                    post_unload_and_wait(&args.host, args.port, args.timeout, api_key.as_deref())?;
            }
            post_switch_and_wait(&args, &target_spec, api_key.as_deref())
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
            anyhow::ensure!(
                target.has_weights,
                "model '{}' has no weight files on disk ({})",
                target.name,
                target.path.display()
            );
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
            active: true,
        };
        let resp = CatalogResponse {
            status: "serving".to_string(),
            active_model: Some(model.name.clone()),
            active_path: Some(model.serve_spec.clone()),
            active_drafter: model.drafter_label.clone(),
            mem_available_mib: Some(24 * 1024),
            mem_total_mib: Some(128 * 1024),
            models: vec![model.clone()],
            drafters: vec![],
        };
        let table = format_catalog_table(&resp, &resp.models, "127.0.0.1", 8899, true);
        assert!(
            table.contains("LIVE: DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"),
            "{table}"
        );
        assert!(table.contains("* LIVE"), "{table}");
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
        assert_eq!(serve_args.kv_cache_dtype, "bf16");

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
        assert_eq!(q4_serve.kv_cache_dtype, "nvfp4");
    }
}
