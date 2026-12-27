// SPDX-License-Identifier: AGPL-3.0-only

//! Production native multi-model serving (`2+` co-resident models behind a
//! single `flux-cli serve` port).
//!
//! Architecture:
//! - The control plane stays strictly `0 GiB` GPU and exposes ONE unified
//!   OpenAI/Anthropic/Ollama HTTP listener (`--bind` / `--port`).
//! - Each resident model runs inside an isolated `flux-cli serve` worker child
//!   process bound to an internal loopback port (`PR_SET_PDEATHSIG(SIGTERM)`),
//!   guaranteeing zero `OnceLock` / global-state / PTX-registry collisions,
//!   100% OS-level memory reclamation on selective unload, and true fault
//!   isolation across models.
//! - Coordinated UMA admission (`admission.rs`, formally proved by Z3 theorem
//!   `K40`) enforces the host `12,288 MiB` floor before every load, drops shard
//!   page cache, pre-warms lazy caches sequentially, and runs a continuous
//!   LIFO secondary-shedding watchdog.

pub(crate) mod admission;
pub(crate) mod config;
pub(crate) mod proxy;
pub(crate) mod router;
pub(crate) mod supervisor;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::Result;

use crate::cli::ServeArgs;
use crate::main_modules::serve::build_auth_config;

/// Returns `true` when `args` activates native multi-model control-plane mode
/// (`--models-config` or one or more `--co-model` flags).
#[must_use]
pub(crate) fn is_multi_model_request(args: &ServeArgs) -> bool {
    args.models_config.is_some() || !args.co_model.is_empty()
}

/// Entry point for native multi-model serving invoked from `serve::serve`.
///
/// # Errors
/// Returns an error if configuration validation, auth setup, initial worker
/// admission/boot, or TCP listener binding fails. Any workers started prior to
/// a startup failure are cleanly terminated before returning.
pub(crate) async fn serve_multi_model(args: ServeArgs) -> Result<()> {
    let config = config::MultiModelConfig::from_serve_args(
        &args,
        config::recorded_explicit_serve_arg_ids(),
    )?;
    let auth = build_auth_config(&args)?;

    // Initialize local keyless admin token on loopback (matches single-model serve).
    crate::runtime_settings::local_admin::init(args.port);

    tracing::info!(
        bind = %args.bind,
        port = args.port,
        declared_models = config.models.len(),
        mem_floor_mib = admission::effective_floor_mib(config.oom_guard_mb),
        startup_warmup = config.startup_warmup,
        "Flux native multi-model control plane starting (0 GiB GPU supervisor)..."
    );

    let supervisor = Arc::new(supervisor::MultiModelSupervisor::new(
        config,
        args.gpu_ordinal,
        args.cache_dir.clone(),
        auth,
    )?);

    // Start the split watchdogs (floor monitor + worker exit/health monitor) BEFORE
    // initial boot so UMA floor enforcement and lock-free shedding are active
    // throughout startup & warmup (A1, C3).
    let watchdogs = supervisor.spawn_watchdog();

    // Boot all initially declared models sequentially with coordinated UMA admission.
    let outcomes = match supervisor.boot_initial_models().await {
        Ok(o) => o,
        Err(err) => {
            watchdogs.abort();
            return Err(err);
        }
    };
    for outcome in &outcomes {
        tracing::info!(
            model = %outcome.slot.name,
            port = outcome.slot.port,
            default = outcome.slot.default,
            load_secs = format!("{:.2}", outcome.load_secs),
            warmed_up = outcome.warmed_up,
            measured_drop_mib = ?outcome.measured_drop_mib,
            "resident model ready"
        );
    }

    let serve_result = router::bind_and_serve(Arc::clone(&supervisor), &args.bind, args.port).await;

    // Guaranteed clean teardown of watchdogs and every worker child process.
    supervisor.shutdown_all().await;
    watchdogs.abort();
    serve_result
}
