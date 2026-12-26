// SPDX-License-Identifier: AGPL-3.0-only

//! Model lifecycle transitions with fail-closed restart boundaries.
//!
//! A scheduler owns the model and may have CUDA work or PLE I/O in flight.
//! There is no portable way to kill a Rust thread, so a live recipe switch must
//! not clear the host and then wait forever for that thread. The production TUI
//! path instead validates the complete prospective launch while the old model
//! is healthy, then `exec`s the exact recipe argv. POSIX replaces all old
//! threads and the CUDA context atomically; an exec error returns before any
//! state is released. Callers without restart argv may initialise an empty host
//! only and are refused transactionally if any model, scheduler, GPU, or prior
//! argv is present.
//!
//! Shutdown has a different terminal condition: it stops admission, releases
//! the request sender, and waits to a fixed deadline for the scheduler. It
//! joins only after `JoinHandle::is_finished()` proves the join non-blocking.
//! A missed deadline uses non-unwinding process exit while the handle and GPU
//! remain owned; the supervisor/OS, not Rust destructors racing a live kernel,
//! reclaims the context.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;

use super::model_host::ModelHost;
use super::serve_load::{Carried, load_model};
use crate::cli;

/// What a swap needs to know to undo itself.
#[derive(Debug)]
pub(crate) struct SwapOutcome {
    /// The argv of the model that was replaced, for a restore offer.
    pub previous: Option<cli::ServeArgs>,
}

/// Do not start a multi-minute load into a process that is on its way out.
///
/// The accept loop stops the moment shutdown is requested, so the model would
/// finish loading with nothing left to serve it — and the release it performs
/// first would take the OUTGOING model down with it, turning a clean drain into
/// an abrupt one.
///
/// Takes the answer rather than reading the global, so the rule is testable
/// without a test mutating a process-wide latch that has no reset and that
/// every other test calling `swap` would then trip over.
fn refuse_if_shutting_down(shutting_down: bool) -> Result<()> {
    anyhow::ensure!(
        !shutting_down,
        "shutdown is in progress — not starting a model load"
    );
    Ok(())
}

fn admit_in_process_initial_load(
    has_previous_args: bool,
    has_model: bool,
    has_scheduler: bool,
    has_gpu: bool,
) -> Result<()> {
    anyhow::ensure!(
        !has_previous_args && !has_model && !has_scheduler && !has_gpu,
        "live in-process model swap is disabled: exact restart argv is required; the running model is untouched"
    );
    Ok(())
}

fn refuse_if_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    anyhow::ensure!(
        !cancel.is_some_and(|flag| flag.load(Ordering::Acquire)),
        "model launch preflight was cancelled; the running model is untouched"
    );
    Ok(())
}

fn acquire_swap_guard<'a>(
    host: &'a ModelHost,
    cancel: Option<&AtomicBool>,
) -> Result<parking_lot::MutexGuard<'a, ()>> {
    let Some(cancel) = cancel else {
        return Ok(host.swap_guard());
    };
    loop {
        refuse_if_cancelled(Some(cancel))?;
        if let Some(guard) = host.try_swap_guard_for(std::time::Duration::from_millis(50)) {
            return Ok(guard);
        }
    }
}

/// Refuse a model this binary has no kernels for, BEFORE anything is released.
///
/// The check itself already exists inside the load — but it runs at phase 3,
/// long after the outgoing model has been torn down. Discovering it there costs
/// a live server its model for a reason that was knowable from a JSON file
/// before anything was touched.
/// Returns the checkpoint's `model_type` so the caller can look up its launch profile
/// without reading config.json twice.
fn preflight_model_config(args: &cli::ServeArgs) -> Result<atlas_core::config::ModelConfig> {
    let model_dir = super::serve_phases::resolve_model_dir(args)?;
    let (config, _) = super::serve_phases::load_model_config(&model_dir)?;
    if atlas_kernels::ptx_for_config(&config.model_type, config.hidden_size).is_none() {
        anyhow::bail!(
            "this build has no compiled kernels for model_type '{}' / hidden_size={} \
             (available: {:?}) — the running model is untouched",
            config.model_type,
            config.hidden_size,
            atlas_kernels::available_targets()
                .iter()
                .map(|t| &t.target.model)
                .collect::<Vec<_>>()
        );
    }
    Ok(config)
}

fn preflight_kernel_target(args: &cli::ServeArgs) -> Result<String> {
    let config = preflight_model_config(args)?;
    validate_switch_batch(&config.model_type, args.max_batch_size)?;
    Ok(config.model_type)
}

/// A successful exec destroys the old server even if the new loader later
/// refuses the batch. Check the same bound before acceptance and explicit unload.
pub(super) fn validate_switch_batch(model_type: &str, batch: usize) -> Result<()> {
    if model_type == "deepseek_v41" {
        let limit = spark_model::model::dsv41::DSV41_MAX_BATCH_SIZE;
        anyhow::ensure!(
            (1..=limit).contains(&batch),
            "DeepSeek-V4.1 --max-batch-size {batch} is outside 1..={limit}"
        );
    }
    Ok(())
}

fn host_bound_listener(host: &ModelHost) -> Option<(String, u16)> {
    host.bound()
        .or_else(|| host.effective_process_args().map(|a| (a.bind, a.port)))
}

/// Copy the flags that describe the PROCESS, not the model, from the argv that
/// is running onto the argv that is about to.
///
/// A recipe describes a model: its checkpoint, quantization, context, batch
/// shape. It has no business deciding which socket the operator bound. The
/// socket is the starkest case — it is bound for the process lifetime and
/// cannot move, so a recipe's port is unserveable by construction.
fn carry_process_flags(next: &mut cli::ServeArgs, previous: &cli::ServeArgs) {
    next.bind = previous.bind.clone();
    next.port = previous.port;
    next.gpu_ordinal = previous.gpu_ordinal;
    // Request dumping is an operator's observability choice, and no recipe sets
    // it. Without this, a swap replaces argv with the recipe's and the dump
    // silently stops — the file stays where it was, simply never written to
    // again, which is the worst way for a diagnostic to fail.
    next.dump = previous.dump.clone();
    if next.prefix_cache_dir.is_none() {
        next.prefix_cache_dir = previous.prefix_cache_dir.clone();
    }
    // Auth is NOT carried here, because it is not carried through argv at all:
    // `swap` hands `load_model` the policy the host has held since boot, so a
    // recipe cannot drop `--require-auth` however its flags are written.
}

/// How long in-flight requests get to release the outgoing model before the
/// swap gives up and puts it back.
const DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(30);
const SCHEDULER_RETIRE_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

/// Block until `state` has no other owners, returning how many remain.
///
/// Split out from `release_state` so the waiting rule is testable without
/// standing up an `AppState`, which needs a loaded model.
fn wait_for_sole_owner<T>(state: &Arc<T>, grace: std::time::Duration) -> usize {
    let deadline = std::time::Instant::now() + grace;
    while Arc::strong_count(state) > 1 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    Arc::strong_count(state) - 1
}

/// Take the outgoing model out of the host and drop it, carrying the
/// process-scoped stores forward.
///
/// The wait is the point. An `Arc<AppState>` that outlives this window keeps
/// `request_tx` open, so the scheduler never drains and the join below never
/// returns — the swap wedges the server with no model loaded and no way back.
/// Two kinds of holder reach this point and the wait separates them: an
/// in-flight request finishes on its own, while a structural leak never does
/// and is reported as a refusal, with the model put back and still serving.
///
/// This is the reason the router is stated on the `ModelHost` rather than on an
/// `Arc<AppState>`: a state bound into a router layer is held for the router's
/// lifetime, so it could never reach a strong count of 1 and this function
/// could only ever refuse.
fn release_state(host: &Arc<ModelHost>, grace: std::time::Duration) -> Result<Carried> {
    // Nothing loaded. Nothing to drain, nothing to lose. NOT `Carried::
    // from_env()` on this branch: rebuilding them here is the silent
    // store-loss this whole type exists to prevent.
    let Some(state) = host.take() else {
        return host
            .process()
            .ok_or_else(|| anyhow::anyhow!("process-scoped state was never installed"));
    };
    // Taken off the outgoing state in the same breath as it leaves the host, so
    // there is no window in which these could be rebuilt by mistake.
    let carried = Carried::from_previous(&state);
    let holders = wait_for_sole_owner(&state, grace);
    if holders > 0 {
        // Transactional: the host had it a moment ago and nothing has been
        // freed, so putting it back restores the exact state we started in.
        host.publish(state);
        anyhow::bail!(
            "cannot swap: {holders} reference(s) to the running model outlived \
             the {}s drain window, so it can never be released. The model is \
             still serving. This is a leaked `Arc<AppState>` — most likely one \
             bound into a router layer or a spawned task rather than resolved \
             per request.",
            grace.as_secs()
        );
    }
    drop(state);
    Ok(carried)
}

/// Release the serving model and JOIN its scheduler before the process exits.
///
/// Returning from `main` while the scheduler thread is still dropping the model
/// races process teardown: the CUDA driver deinitialises underneath the drop,
/// `TransformerModel::drop`'s stream sync fails with CUDA_ERROR_DEINITIALIZED
/// and aborts, and every clean Ctrl+C dumps core. Same two steps a swap takes
/// before loading (release the state that owns `request_tx`, then join), under
/// the same guard so a swap in flight is not torn in half.
pub(crate) fn retire_for_shutdown(host: &Arc<ModelHost>) -> Result<()> {
    retire_for_shutdown_with(host, crate::scheduler::retirement::begin)
}

fn retire_for_shutdown_with(host: &Arc<ModelHost>, begin_retirement: impl FnOnce()) -> Result<()> {
    let Some(_swapping) = host.try_swap_guard_for(DRAIN_GRACE) else {
        super::scheduler_retire::fail_stop(
            "shutdown could not acquire the model lifecycle guard within 30s; restart required",
        );
    };
    // The HTTP drain window is over: begin scheduler retirement BEFORE waiting
    // for `Arc<AppState>` sole ownership. Active streaming/blocking handlers
    // hold `Arc<AppState>` until the scheduler stops their in-flight prefill
    // chunk or decode token and closes their sink; signaling retirement first
    // breaks the circular wait where `release_state` waited on handlers that
    // were waiting on the scheduler. One GPU chunk is still not preemptible,
    // so the grace must cover the longest one.
    begin_retirement();
    if let Err(error) = release_state(host, DRAIN_GRACE) {
        super::scheduler_retire::fail_stop(&format!(
            "shutdown could not release the serving state: {error:#}; restart required"
        ));
    }
    let Some(handle) = host.take_scheduler() else {
        if host.has_gpu_backend() {
            super::scheduler_retire::fail_stop(
                "GPU state is resident but its scheduler handle is missing; safe retirement cannot be proven",
            );
        }
        return Ok(());
    };
    let grace = super::scheduler_retire::retire_grace(SCHEDULER_RETIRE_GRACE);
    if !super::scheduler_retire::wait_until_finished(&handle, grace) {
        // Keep the proof-bearing handle owned until fail-stop.  Dropping it
        // would detach a thread that may still touch the model/GPU.
        host.set_scheduler(handle);
        super::scheduler_retire::fail_stop(&format!(
            "scheduler did not retire within {}s (one in-flight GPU chunk can exceed it; raise {}); leaving GPU state quarantined and exiting for supervisor restart",
            grace.as_secs(),
            super::scheduler_retire::RETIRE_GRACE_ENV,
        ));
    }
    match super::scheduler_retire::join_finished(handle) {
        Ok(result) => result,
        Err(handle) => {
            host.set_scheduler(handle);
            super::scheduler_retire::fail_stop(
                "scheduler completion proof was lost before join; leaving GPU state quarantined and exiting for supervisor restart",
            )
        }
    }
}

/// Mark the router/listening phases done and announce ready.
///
/// The listener is bound at boot and a swap never touches it, so `load_model`
/// cannot emit these itself — but a dashboard that never sees them keeps a
/// half-finished checklist and a LOADING pill over a server that is serving.
/// Both the swap and the restore need it, which is why it is a function and not
/// two copies.
fn signal_listener_phases(host: &Arc<ModelHost>) {
    if let Some((bind, port)) = host.bound() {
        spark_runtime::progress::phase(10, "router");
        spark_runtime::progress::phase(11, "listening");
        spark_runtime::progress::ready(port);
        tracing::info!(
            "swap complete: serving {} on {bind}:{port}",
            host.live_model().as_deref().unwrap_or("<unknown>"),
        );
    }
}

/// Replace the running model with the one `next` describes.
///
/// Blocking — it loads a model. Call it off the runtime.
pub(crate) fn swap(host: &Arc<ModelHost>, next: cli::ServeArgs) -> Result<SwapOutcome> {
    swap_with_profile(host, next, None, None)
}

/// [`swap`], able to re-exec: `recipe_argv` is the `spark serve` argv `next`
/// was parsed from. Every live recipe change uses this process boundary after
/// prospective validation and before teardown. Without exact restart argv a
/// non-empty host is refused while the running model remains untouched.
pub(crate) fn swap_with(
    host: &Arc<ModelHost>,
    next: cli::ServeArgs,
    recipe_argv: Option<Vec<String>>,
) -> Result<SwapOutcome> {
    swap_with_profile(host, next, recipe_argv, None)
}

/// [`swap_with`] with the exact selected built-in's launch profile.
///
/// Several named recipes intentionally target the same checkpoint but carry
/// different measured environments.  Passing the selected profile keeps that
/// identity through the TUI instead of resolving by model basename and taking
/// whichever recipe happens to appear first.
pub(crate) fn swap_with_profile(
    host: &Arc<ModelHost>,
    next: cli::ServeArgs,
    recipe_argv: Option<Vec<String>>,
    selected_profile: Option<super::model_profile::ModelProfile>,
) -> Result<SwapOutcome> {
    swap_with_profile_cancel(host, next, recipe_argv, selected_profile, None)
}

pub(crate) fn swap_with_profile_cancel(
    host: &Arc<ModelHost>,
    next: cli::ServeArgs,
    recipe_argv: Option<Vec<String>>,
    selected_profile: Option<super::model_profile::ModelProfile>,
    cancel: Option<&AtomicBool>,
) -> Result<SwapOutcome> {
    // Serialised HERE, not at one call site. Two swaps at once both call
    // `ModelHost::take`; the second gets `None`, mistakes it for a modelless
    // boot, and loads a second model onto a GPU that is already loading one.
    // A dashboard user pressing `s` twice is enough to reach that.
    // A recipe governs exactly one model for the process lifetime.
    crate::recipe_contract::resolved::refuse_swap()?;
    let _swapping = acquire_swap_guard(host, cancel)?;
    refuse_if_cancelled(cancel)?;

    // Taken from the host, not a parameter: a caller that has to supply the
    // outgoing argv is a caller that can forget, and forgetting it silently
    // disables restore-on-failure.
    let previous_args = host.args();

    let mut next = next;
    if let Some(previous) = previous_args.as_ref() {
        if next.port != previous.port || next.bind != previous.bind {
            tracing::warn!(
                "this recipe asks to bind {}:{}, but the listener is on {}:{} for the \
                 process lifetime — serving the new model there instead",
                next.bind,
                next.port,
                previous.bind,
                previous.port
            );
        }
        carry_process_flags(&mut next, previous);
    }

    // Whoever waited on the guard may be asking for what the winner just
    // loaded. Re-checked AFTER the guard, not before: while a request waited,
    // the winner may have loaded exactly the model it wanted, and repeating a
    // multi-minute load is a second outage for nothing.
    //
    // Compared as a WHOLE argv rather than by model id, because switching
    // between two recipes for the SAME checkpoint is a real swap. And AFTER
    // carrying, not before: `previous_args` is the LIVE argv and already holds
    // the carried flags while `next` does not, so comparing them first would
    // make the two unequal whenever any process flag was set — which is exactly
    // when requests queue behind a swap.
    if previous_args.as_ref() == Some(&next) && host.current().is_some() {
        tracing::info!("swap: the requested model is already the one serving — nothing to do");
        return Ok(SwapOutcome {
            previous: previous_args,
        });
    }

    // Refuse before anything is torn down. A bad flag combination, a missing
    // checkpoint or an impossible VRAM budget must cost nothing — the window
    // where the server has no model is opened only for a config that has
    // already passed everything cheap.
    cli::validate_serve_args(&next).map_err(|e| anyhow::anyhow!("{e}"))?;

    refuse_if_shutting_down(crate::tui::shutdown::requested())?;
    refuse_if_cancelled(cancel)?;

    // The load spawns Tokio tasks. Entering here rather than at each call site
    // means a caller that is already inside the runtime and one that is not
    // (the TUI's plain thread) both work, and neither has to know which it is.
    let runtime = host.runtime();
    let _entered = runtime.as_ref().map(|h| h.enter());

    // Multi-rank is out of scope and must fail loudly rather than half-swap:
    // the EP worker takes the model by `Option::take` and only returns when the
    // head exits, so there is no "load a different model" command to send it.
    //
    // UNTESTED ON HARDWARE, and unavoidably so — multi-node needs two boxes and
    // a real EP deployment. What is verified is that the refusal fires; what is
    // not is the behaviour of a head or worker that reaches this path in a
    // genuine world_size > 1 run.
    anyhow::ensure!(
        next.world_size <= 1 && next.rank == 0,
        "hot-swap is single-node only (world_size={}, rank={})",
        next.world_size,
        next.rank
    );

    // Cheapest checks first: this one reads the checkpoint's config.json, so it
    // runs after the ones that need nothing but the argv.
    let model_type = preflight_kernel_target(&next)?;
    refuse_if_cancelled(cancel)?;

    // A model with a launch profile (memory, run-alone, env) — DeepSeek-V4.1 today. Refused
    // HERE, before anything is released, only when it could never fit on this machine at all;
    // the real admission is after the release below, on the memory that is actually free.
    let profile = match selected_profile {
        Some(profile) => {
            anyhow::ensure!(
                profile.model_type == model_type,
                "{} launch profile declares model_type {:?}, but the selected checkpoint is {:?}",
                profile.recipe_id,
                profile.model_type,
                model_type
            );
            Some(profile)
        }
        None => profile_for_switch(&next, &model_type)?,
    };
    // A measured profile is an exact contract, not a bag of defaults. Validate the
    // environment the re-exec or initial load would actually see. In particular this
    // prevents an inherited cache/reserve override from silently turning the memory-safe
    // native-MTP profile into the memory-marginal high-prefill profile (or vice versa).
    if let Some(profile) = profile.as_ref()
        && let Some(receipt) = profile.validate_environment_with(
            |name| {
                let operator = super::swap_env::operator_environment_value(name);
                super::model_profile::unicode_environment_value(name, operator)
                    .map(|value| value.or_else(|| profile.env.get(name).cloned()))
            },
            option_env!("ATLAS_RELEASE_PROFILE_TRACK"),
        )?
    {
        super::model_profile::log_receipt(&receipt);
    }
    // Validate the environment the next load would see before opening the
    // modelless window. Use `operator_environment_value` so profile-owned keys
    // from the currently loaded model (which re-exec clears) do not pollute the
    // prospective check for the next model.
    cli::validate_dflash_runtime_environment_with(&next, |name| {
        super::swap_env::operator_environment_value(name)
            .map(|value| {
                value
                    .into_string()
                    .unwrap_or_else(|_| "<non-Unicode>".to_string())
            })
            .or_else(|| {
                profile
                    .as_ref()
                    .and_then(|candidate| candidate.env.get(name).cloned())
            })
    })
    .map_err(anyhow::Error::msg)?;
    super::flashinfer_artifact::preflight_prospective(&model_type, profile.as_ref())
        .map_err(anyhow::Error::msg)?;
    refuse_if_cancelled(cancel)?;
    if let Some(p) = profile.as_ref().filter(|p| p.run_alone) {
        let total = super::model_profile::mem_total_bytes()?;
        let scope = if spark_runtime::startup_ledger::is_discrete_device() {
            "this GPU"
        } else {
            "this machine"
        };
        anyhow::ensure!(
            total >= p.required_bytes(false),
            "{} needs {:.1} GB free but {scope} has {:.1} GB in total — the running model \
             is untouched",
            p.recipe_id,
            p.required_bytes(false) as f64 / 1e9,
            total as f64 / 1e9
        );
    }

    // A recipe launch always crosses a process boundary.  Even an apparently
    // compatible environment cannot make an in-process teardown safe when a
    // scheduler or PLE worker fails to retire: POSIX exec replaces every old
    // thread and the CUDA driver context without freeing allocations under a
    // live kernel.  Crucially this happens BEFORE `release_state`, so an exec
    // error leaves the old model serving.
    if let Some(argv) = recipe_argv.as_ref() {
        refuse_if_cancelled(cancel)?;
        anyhow::ensure!(
            super::swap_env::reexec_enabled(),
            "recipe launch requires a clean process restart; re-exec is disabled (ATLAS_SWAP_REEXEC=0), so the running model is untouched"
        );
        let empty = std::collections::BTreeMap::new();
        let bound = host_bound_listener(host);
        tracing::warn!("swap: validated recipe will replace the process before model teardown");
        return Err(super::swap_env::exec(
            argv,
            profile.as_ref().map_or(&empty, |p| &p.env),
            bound.as_ref().map(|(h, p)| (h.as_str(), *p)),
        ));
    }

    // A caller without exact restart argv may initialise an empty host, but it
    // may never retire live state in-process.  Refuse transactionally rather
    // than reintroducing an unbounded join or detaching a GPU owner.
    admit_in_process_initial_load(
        previous_args.is_some(),
        host.current().is_some(),
        host.has_scheduler(),
        host.has_gpu_backend(),
    )?;

    // The policy the host has held since boot. NOT rebuilt from `next`: a
    // recipe's argv must not be able to drop `--require-auth` from a server
    // that was started with it.
    let auth = host.auth();

    // Empty-host initialisation only: the live-host case returned through
    // pre-teardown exec or was refused above.
    let carried = release_state(host, DRAIN_GRACE)?;

    // Load the first model into the empty host.
    let next_args = next.clone();
    // Forward the dashboard's run-handle channel so the reloaded scheduler
    // republishes its levers and stats to the TUI.
    let tui_handles_tx = host.tui_handles();
    // Launch profile: verify its environment is already present (never mutate
    // process env once Tokio/TUI threads are running), then run-alone admission
    // on currently free memory.
    let admitted = match profile.as_ref() {
        None => Ok(()),
        Some(p) => super::model_profile::ensure_env_present(p).and_then(|()| {
            if let Some(receipt) = p.validate_environment_with(
                |name| {
                    super::model_profile::unicode_environment_value(name, std::env::var_os(name))
                },
                option_env!("ATLAS_RELEASE_PROFILE_TRACK"),
            )? {
                super::model_profile::log_receipt(&receipt);
            }
            let dspark_on = std::env::var("ATLAS_DSV41_DSPARK")
                .ok()
                .or_else(|| p.env.get("ATLAS_DSV41_DSPARK").cloned())
                .is_some_and(|v| v == "1");
            let is_discrete = spark_runtime::startup_ledger::is_discrete_device();
            super::model_profile::mem_available_bytes().and_then(|available| {
                super::model_profile::admit_for_device(p, available, dspark_on, is_discrete)
            })
        }),
    };
    let load_result = match admitted {
        Err(e) => Err(e),
        Ok(()) => load_model(next, tui_handles_tx, carried, auth),
    };
    let load_err = match load_result {
        Ok(Some(prepared)) => {
            host.set_scheduler(prepared.scheduler);
            host.set_gpu_backend(prepared.gpu);
            host.set_oom_watchdog(prepared.oom_watchdog);
            host.set_args(next_args);
            host.publish(prepared.state);
            signal_listener_phases(host);
            super::mem_watch::mark_ready();
            return Ok(SwapOutcome {
                previous: previous_args,
            });
        }
        Ok(None) => anyhow::anyhow!("hot-swap reached an EP-worker path on rank 0"),
        Err(e) => e,
    };

    // `admit_in_process_initial_load` guarantees this path only runs on an
    // empty host (`previous_args.is_none()`), so there is no outgoing model to
    // restore; live recipe swaps always cross `swap_env::exec` before teardown.
    Err(load_err.context("the new model failed to load into the empty host"))
}

/// Parameters for building a live model switch command line via [`build_switch_argv`].
#[derive(Debug, Clone, Default)]
pub(crate) struct SwitchSpec {
    /// Positional model path or HuggingFace model id to serve.
    pub model: String,
    /// Model architecture (`model_type`), when already known from catalog inspection.
    pub model_type: Option<String>,
    /// External drafter checkpoint path (passed via `--dflash --draft-model`), if enabled.
    /// Leave `None` for DeepSeek-V4.1 built-in DSpark or when `--no-drafter` is requested.
    pub drafter_path: Option<std::path::PathBuf>,
    /// Optional `--max-seq-len` override.
    pub max_seq_len: Option<usize>,
    /// Optional `--max-batch-size` override.
    pub max_batch_size: Option<usize>,
    /// Optional `--kv-cache-dtype` override.
    pub kv_cache_dtype: Option<String>,
}

const OFFLOAD_DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

fn append_process_flags(argv: &mut Vec<String>, host: &ModelHost) {
    let process_args = host.effective_process_args();
    let (bind, port) = host
        .bound()
        .or_else(|| process_args.as_ref().map(|a| (a.bind.clone(), a.port)))
        .unwrap_or_else(|| ("127.0.0.1".to_string(), 8888));

    argv.push("--bind".to_string());
    argv.push(bind);
    argv.push("--port".to_string());
    argv.push(port.to_string());

    let Some(args) = process_args else {
        return;
    };
    if args.gpu_ordinal != 0 {
        argv.push("--gpu-ordinal".to_string());
        argv.push(args.gpu_ordinal.to_string());
    }
    if args.no_tui {
        argv.push("--no-tui".to_string());
    }
    if args.require_auth {
        argv.push("--require-auth".to_string());
    }
    if let Some(path) = args.auth_tokens_file {
        argv.push("--auth-tokens-file".to_string());
        argv.push(path.to_string_lossy().into_owned());
    } else if let Some(token) = args.auth_token {
        argv.push("--auth-token".to_string());
        argv.push(token);
    }
    if let Some(cache_dir) = args.cache_dir {
        argv.push("--cache-dir".to_string());
        argv.push(cache_dir.to_string_lossy().into_owned());
    }
    if let Some(dump) = args.dump {
        argv.push("--dump".to_string());
        argv.push(dump);
    }
    if let Some(prefix_dir) = args.prefix_cache_dir {
        argv.push("--prefix-cache-dir".to_string());
        argv.push(prefix_dir.to_string_lossy().into_owned());
    }
}

/// Build an idle-server re-exec argv (`flux-cli serve --bind ... --port ...`, with NO
/// positional `[MODEL]`) preserving every process-scoped flag on `host`.
///
/// Re-execing with this argv tears down 100% of the CUDA context and UMA weights and
/// brings the server immediately back up in 0 GiB idle mode on the exact same port.
#[must_use]
pub(crate) fn build_idle_argv(host: &ModelHost) -> Vec<String> {
    let mut argv = vec!["flux-cli".to_string(), "serve".to_string()];
    append_process_flags(&mut argv, host);
    argv
}

fn validate_drafter_path_exists(
    draft_path: &std::path::Path,
    cache_dir: Option<&std::path::Path>,
) -> Result<()> {
    let local_ok = draft_path.is_dir()
        && (draft_path.join("config.json").is_file() || draft_path.join("params.json").is_file());
    if local_ok {
        return Ok(());
    }
    let raw = draft_path.to_string_lossy();
    crate::model_resolver::resolve_model_dir(&raw, cache_dir).map_err(|err| {
        anyhow::anyhow!(
            "draft model '{}' does not exist or has no config.json: {err:#}",
            draft_path.display()
        )
    })?;
    Ok(())
}

/// Build and synchronously validate `(ServeArgs, argv)` for switching `host` to `req`.
///
/// Carries process-scoped flags from `host`, attaches `--dflash --draft-model <path>` when
/// `req.drafter_path` is present (and never for built-in DeepSeek-V4.1 DSpark), aligns
/// family-required DFlash/QSA flags so release-flat admission passes, validates drafter
/// existence, and validates the parsed `ServeArgs` before returning.
///
/// # Errors
/// Returns an error if the drafter path does not exist, argv fails clap parsing, or
/// [`cli::validate_serve_args`] rejects the configuration.
pub(crate) fn build_switch_argv(
    host: &ModelHost,
    req: &SwitchSpec,
) -> Result<(cli::ServeArgs, Vec<String>)> {
    use clap::Parser as _;

    anyhow::ensure!(
        !req.model.trim().is_empty(),
        "target model must not be empty"
    );

    let cache_dir = host.effective_process_args().and_then(|a| a.cache_dir);
    if let Some(draft_path) = req.drafter_path.as_deref() {
        validate_drafter_path_exists(draft_path, cache_dir.as_deref())?;
    }

    let model_type = req.model_type.as_deref().map(str::to_owned).or_else(|| {
        let dir = std::path::Path::new(&req.model);
        dir.is_dir()
            .then(|| super::serve_phases::load_model_config(dir).ok())
            .flatten()
            .map(|(cfg, _)| cfg.model_type)
    });
    let mt = model_type.as_deref().unwrap_or("");

    let mut argv = super::model_catalog::build_model_serve_argv(
        &req.model,
        mt,
        req.drafter_path.as_deref(),
        &super::model_catalog::LaunchOverrides {
            max_seq_len: req.max_seq_len,
            max_batch_size: req.max_batch_size,
            kv_cache_dtype: req.kv_cache_dtype.as_deref(),
        },
    );

    append_process_flags(&mut argv, host);

    let parsed = cli::Cli::try_parse_from(&argv)
        .map_err(|err| anyhow::anyhow!("switch produced an invalid command line: {err}"))?;
    let cli::Command::Serve(args) = parsed.command;
    cli::validate_serve_args(&args).map_err(anyhow::Error::msg)?;
    Ok((args, argv))
}

const QTIP_SIDECAR_DIR_KEYS: [&str; 2] = ["ATLAS_QWEN4_QTIP_MOE_DIR", "ATLAS_DENSE_FFN_QTIP_DIR"];

const NATIVE_MTP_SWITCH_KEYS: [&str; 4] = [
    "ATLAS_QWEN4_MTP_CHAIN",
    "ATLAS_MTP_THINK_SPEC",
    "ATLAS_MTP_LASTK_DEFER",
    "ATLAS_HISTORY_DRAFTS",
];

/// Reconcile a matched built-in launch profile's environment against synthesized
/// `flux-cli switch` flags before prospective validation and `exec()`.
///
/// Built-in recipes carry DFlash, native-MTP, QTIP sidecar, GLM-5.3, and Qwen4
/// batched-K5 gates tuned for their own default argv. When `flux-cli switch`
/// disables speculation, overrides batch size / KV dtype, or runs outside a
/// container carrying an optional sidecar directory, leaving contradictory
/// recipe env keys behind would fail validation or crash the child process
/// after `exec()`.
fn reconcile_switch_profile(
    profile: &mut super::model_profile::ModelProfile,
    args: &cli::ServeArgs,
) {
    reconcile_switch_profile_with_dir_exists(profile, args, |path| path.is_dir());
}

fn reconcile_switch_profile_with_dir_exists(
    profile: &mut super::model_profile::ModelProfile,
    args: &cli::ServeArgs,
    dir_exists: impl Fn(&std::path::Path) -> bool,
) {
    let initial_len = profile.env.len();
    if !args.dflash {
        profile.env.retain(|k, _| {
            !k.starts_with("ATLAS_DFLASH_")
                && !k.starts_with("ATLAS_DFLASH2_")
                && !k.starts_with("ATLAS_GLM53_DFLASH2_")
                && k != "ATLAS_DSPARK_ASYMMETRIC_ATTN"
        });
    } else {
        if let Some(raw) = profile.env.get("ATLAS_DFLASH_DRAFT_CAP")
            && raw.trim().parse::<usize>().ok() != args.dflash_gamma
        {
            profile.env.remove("ATLAS_DFLASH_DRAFT_CAP");
        }
        if let Some(raw) = profile.env.get("ATLAS_DFLASH_CTX_WINDOW")
            && raw.trim().parse::<usize>().ok() != Some(args.dflash_window_size)
        {
            profile.env.remove("ATLAS_DFLASH_CTX_WINDOW");
        }
        for key in ["ATLAS_DFLASH_QUANT", "ATLAS_DFLASH_QUANTIZATION"] {
            if profile
                .env
                .get(key)
                .is_some_and(|v| v.as_str() != args.dflash_quantization)
            {
                profile.env.remove(key);
            }
        }
    }
    if !(args.speculative || args.dflash) || args.max_batch_size < 2 {
        for key in [
            "ATLAS_QWEN4_BATCHED_K5",
            "ATLAS_QWEN4_BATCHED_ADAPTIVE_K",
            "ATLAS_QWEN4_BATCHED_K5_GDN_MULTI",
        ] {
            profile.env.remove(key);
        }
    }
    if !args.speculative {
        for key in NATIVE_MTP_SWITCH_KEYS {
            profile.env.remove(key);
        }
    }
    if let Some(raw) = profile.env.get("ATLAS_GLM53_FQ4_MAX_BATCH")
        && raw.trim().parse::<usize>().ok() != Some(args.max_batch_size)
    {
        profile.env.remove("ATLAS_GLM53_FQ4_MAX_BATCH");
    }
    if let Some(raw) = profile.env.get("ATLAS_GLM53_DSA_KV_FP8") {
        let kv_is_fp8 = args.effective_kv_cache_dtype().eq_ignore_ascii_case("fp8");
        let env_is_fp8 = raw.trim() == "1";
        let env_is_bf16 = raw.trim() == "0";
        if (env_is_fp8 && !kv_is_fp8) || (env_is_bf16 && kv_is_fp8) {
            profile.env.remove("ATLAS_GLM53_DSA_KV_FP8");
        }
    }
    for sidecar_key in QTIP_SIDECAR_DIR_KEYS {
        let missing = profile.env.get(sidecar_key).is_some_and(|dir| {
            let trimmed = dir.trim();
            trimmed.is_empty() || !dir_exists(std::path::Path::new(trimmed))
        });
        if missing {
            profile.env.remove(sidecar_key);
            if sidecar_key == "ATLAS_QWEN4_QTIP_MOE_DIR" {
                profile.env.remove("ATLAS_QWEN4_QTIP_DECODE_ONLY");
            }
        }
    }
    // A reconciled switch environment intentionally diverges from the sealed
    // recipe's exact env digest, so drop any sealed contract once keys are stripped.
    if profile.env.len() != initial_len {
        profile.contract = None;
    }
}

/// Fail closed before HTTP `202` if the operator explicitly exported a QTIP sidecar
/// directory (`ATLAS_QWEN4_QTIP_MOE_DIR` or `ATLAS_DENSE_FFN_QTIP_DIR`) that does not
/// exist on disk. Profile-injected sidecar paths are already reconciled separately.
fn validate_operator_sidecar_dirs_with(
    operator_env: impl Fn(&str) -> Option<std::ffi::OsString>,
    dir_exists: impl Fn(&std::path::Path) -> bool,
) -> Result<()> {
    for key in QTIP_SIDECAR_DIR_KEYS {
        if let Some(raw) = operator_env(key) {
            let value = raw.into_string().map_err(|_| {
                anyhow::anyhow!("{key} is not valid Unicode in the operator environment")
            })?;
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                let path = std::path::Path::new(trimmed);
                anyhow::ensure!(
                    dir_exists(path),
                    "{key}={trimmed:?} does not exist on disk — refusing switch before teardown"
                );
            }
        }
    }
    Ok(())
}

/// Validate model-family startup gates prospectively before returning HTTP `202`
/// so unsupported switches fail with HTTP `400` while the live server stays up.
fn preflight_switch_model_gates(
    config: &atlas_core::config::ModelConfig,
    args: &cli::ServeArgs,
    effective_env: impl Fn(&str) -> Option<String>,
) -> Result<()> {
    validate_switch_batch(&config.model_type, args.max_batch_size)?;
    super::serve_phases::validate_w4a4_decode_sk3_startup_with_env(args, &effective_env)?;
    super::serve_phases::validate_qtip_sidecar_startup_with_env(
        config,
        &effective_env,
        &spark_model::layers::moe::qtip_sidecar_files_present,
    )?;
    anyhow::ensure!(
        !args.qwen4_qsa || config.is_qwen4_exp(),
        "--qwen4-qsa requires a qwen4_exp checkpoint"
    );
    anyhow::ensure!(
        !(config.is_qwen4_exp() && args.max_seq_len > 2048 && !args.qwen4_qsa),
        "Qwen4 contexts above 2048 require --qwen4-qsa; dense fallback is intentionally capped"
    );
    if config.model_type == "deepseek_v41" {
        spark_model::factory::parse_dsv41_chunk(effective_env("ATLAS_DSV41_CHUNK").as_deref())?;
    }
    if config.is_qwen4_exp() {
        let batched_k5 = spark_model::layers::qwen4_verify_lanes::parse_batched_k5_selector(
            effective_env("ATLAS_QWEN4_BATCHED_K5").as_deref(),
        )
        .map_err(anyhow::Error::msg)?;
        let batched_adaptive_k =
            spark_model::layers::qwen4_verify_lanes::parse_adaptive_k_selector(
                effective_env("ATLAS_QWEN4_BATCHED_ADAPTIVE_K").as_deref(),
            )
            .map_err(anyhow::Error::msg)?;
        let serial_k5_gate = spark_model::model::qwen4_k5_cmulti::parse_k5_cmulti(
            effective_env("ATLAS_QWEN4_K5_CMULTI")
                .as_deref()
                .map(std::ffi::OsStr::new),
        )
        .map_err(anyhow::Error::msg)?;
        let cross_request_verify = effective_env("ATLAS_MTP_K2_BATCH_CSEQ").as_deref() == Some("1")
            || effective_env("ATLAS_MTP_K3_BATCH_CSEQ").as_deref() == Some("1")
            || effective_env("ATLAS_DFLASH_BATCHED_VERIFY").as_deref() == Some("1");
        let native_mtp_only = args.speculative
            && !args.dflash
            && !args.self_speculative
            && !args.ngram_speculative
            && !args.quant_draft_bf16_verify;
        super::qwen4_concurrency::validate_qwen4_concurrency(
            super::qwen4_concurrency::Qwen4Concurrency {
                qsa: args.qwen4_qsa,
                max_batch_size: args.max_batch_size,
                kv_cache_dtype: args.effective_kv_cache_dtype(),
                native_context: config.max_position_embeddings,
                max_seq_len: args.max_seq_len,
                speculative: args.speculative
                    || args.dflash
                    || args.self_speculative
                    || args.ngram_speculative
                    || args.quant_draft_bf16_verify,
                native_mtp_only,
                dflash_only: args.dflash
                    && !args.self_speculative
                    && !args.ngram_speculative
                    && !args.quant_draft_bf16_verify,
                batched_k5,
                batched_adaptive_k,
                num_drafts: args.num_drafts,
                swap_space_gb: args.swap_space_gb,
                high_speed_swap: args.high_speed_swap,
                prefix_caching: args.enable_prefix_caching,
                ssm_cache_slots: args.ssm_cache_slots,
                world_size: args.world_size,
                tp_size: args.tp_size,
                ep_size: args.ep_size,
                serial_k5: super::qwen4_concurrency::SerialK5Request {
                    gate: serial_k5_gate,
                    native_mtp_only,
                    num_drafts: args.num_drafts,
                    cross_request_verify,
                },
                kv_pool_tokens: args.kv_pool_tokens,
            },
        )
        .map_err(anyhow::Error::msg)?;
    }
    if config.model_type == "glm5_next"
        && args.dflash
        && effective_env(spark_model::model::glm53::GLM53_BRINGUP_ENV).as_deref() != Some("1")
    {
        spark_model::model::glm53::Glm53Model::admit(
            spark_model::model::glm53::Glm53AdmissionScope::Speculative,
        )?;
    }
    Ok(())
}

/// Resolve the launch profile to pass into `swap_with_profile` for a catalog switch.
///
/// QTIP-APEX DeepSeek-V4.1 checkpoints (`fq15-k384/manifest.json`) rely on pre-Tokio
/// `auto_profile` (`ATLAS_DSV41_DSPARK=1`, `ATLAS_DSV41_CHUNK=8192`) rather than the
/// legacy CB3 K124 built-in env (`ATLAS_DSV41_DSPARK=0`, `ATLAS_DSV41_PACKED_KEEP=124`).
/// Returning a clean `env`-empty profile preserves run-alone total-memory admission
/// while letting the re-exec'd process apply its QTIP-APEX auto-profile cleanly. The published
/// shards are the same case: their auto-profile serves them, the CB3 env does not.
pub(crate) fn profile_for_switch(
    args: &cli::ServeArgs,
    model_type: &str,
) -> Result<Option<super::model_profile::ModelProfile>> {
    if model_type == "deepseek_v41"
        && let Ok(model_dir) = super::serve_phases::resolve_model_dir(args)
        && (model_dir.join("fq15-k384/manifest.json").is_file()
            || spark_model::weight_loader::deepseek_v41::native_index::serves_native_experts(
                &model_dir,
            ))
    {
        let name = model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("deepseek-v4.1-qtip-apex")
            .to_string();
        return Ok(Some(super::model_profile::ModelProfile {
            recipe_id: name,
            model_type: "deepseek_v41".to_string(),
            resident_gb: 82.0,
            dspark_extra_gb: 0.0,
            headroom_gb: 8.0,
            run_alone: true,
            env: std::collections::BTreeMap::new(),
            contract: None,
        }));
    }
    let mut profile = super::model_profile::profile_for(
        args.model_from_path
            .as_deref()
            .and_then(|p| p.to_str())
            .or(args.model.as_deref()),
        model_type,
    )?;
    if let Some(ref mut p) = profile {
        reconcile_switch_profile(p, args);
    }
    Ok(profile)
}

/// Synchronously validate a prospective switch before acknowledging HTTP `202 Accepted`.
///
/// Checks `validate_serve_args`, shutdown latch, single-node scope, compiled kernel target,
/// drafter existence, prospective DFlash/profile environment contracts, Qwen4 concurrency and
/// GLM-5.3 speculative admission, FlashInfer artifact availability, and run-alone total memory
/// fit — all without touching the running model.
///
/// # Errors
/// Returns an error describing the refusal; the currently serving model remains untouched.
pub(crate) fn preflight_switch(
    args: &cli::ServeArgs,
) -> Result<(String, Option<super::model_profile::ModelProfile>)> {
    cli::validate_serve_args(args).map_err(anyhow::Error::msg)?;
    refuse_if_shutting_down(crate::tui::shutdown::requested())?;
    anyhow::ensure!(
        args.world_size <= 1 && args.rank == 0,
        "hot-swap is single-node only (world_size={}, rank={})",
        args.world_size,
        args.rank
    );
    if args.dflash
        && let Some(ref draft) = args.draft_model
    {
        validate_drafter_path_exists(std::path::Path::new(draft), args.cache_dir.as_deref())?;
    }
    validate_operator_sidecar_dirs_with(super::swap_env::operator_environment_value, |path| {
        path.is_dir()
    })?;
    let config = preflight_model_config(args)?;
    let model_type = config.model_type.clone();
    let profile = profile_for_switch(args, &model_type)?;
    if let Some(p) = profile.as_ref()
        && let Some(receipt) = p.validate_environment_with(
            |name| {
                let operator = super::swap_env::operator_environment_value(name);
                super::model_profile::unicode_environment_value(name, operator)
                    .map(|value| value.or_else(|| p.env.get(name).cloned()))
            },
            option_env!("ATLAS_RELEASE_PROFILE_TRACK"),
        )?
    {
        super::model_profile::log_receipt(&receipt);
    }
    let effective_env = |name: &str| {
        super::swap_env::operator_environment_value(name)
            .map(|value| {
                value
                    .into_string()
                    .unwrap_or_else(|_| "<non-Unicode>".to_string())
            })
            .or_else(|| profile.as_ref().and_then(|c| c.env.get(name).cloned()))
    };
    cli::validate_dflash_runtime_environment_with(args, &effective_env)
        .map_err(anyhow::Error::msg)?;
    preflight_switch_model_gates(&config, args, effective_env)?;
    super::flashinfer_artifact::preflight_prospective(&model_type, profile.as_ref())
        .map_err(anyhow::Error::msg)?;
    if let Some(p) = profile.as_ref().filter(|p| p.run_alone) {
        let total = super::model_profile::mem_total_bytes()?;
        let scope = if spark_runtime::startup_ledger::is_discrete_device() {
            "this GPU"
        } else {
            "this machine"
        };
        anyhow::ensure!(
            total >= p.required_bytes(false),
            "{} needs {:.1} GB free but {scope} has {:.1} GB in total — the running model \
             is untouched",
            p.recipe_id,
            p.required_bytes(false) as f64 / 1e9,
            total as f64 / 1e9
        );
    }
    Ok((model_type, profile))
}

fn wait_for_inflight_requests_to_drain(host: &ModelHost, grace: std::time::Duration) {
    let deadline = std::time::Instant::now() + grace;
    while let Some(state) = host.current() {
        // Strong count <= 2 means only `host` + this local handle hold the state.
        if Arc::strong_count(&state) <= 2 || std::time::Instant::now() >= deadline {
            break;
        }
        drop(state);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Fail-closed offload of the currently loaded model to 0 GiB idle mode on the same port.
///
/// Serialized through `host.swap_guard()`. If no model is loaded, returns `Ok(())`
/// immediately. Otherwise waits briefly for in-flight requests to finish and atomically
/// replaces the process via [`super::swap_env::exec`] with [`build_idle_argv`], tearing
/// down 100% of the CUDA context and UMA weight allocations while coming back up as an
/// empty `ModelHost` on the same bind address and port.
///
/// # Errors
/// Returns an error (leaving the running model untouched) if a recipe contract forbids
/// swaps, shutdown is already underway, re-exec is disabled (`ATLAS_SWAP_REEXEC=0`), or
/// `exec` fails.
pub(crate) fn offload_to_idle(host: &Arc<ModelHost>) -> Result<()> {
    crate::recipe_contract::resolved::refuse_swap()?;
    let _swapping = host.swap_guard();
    if host.current().is_none() {
        return Ok(());
    }
    refuse_if_shutting_down(crate::tui::shutdown::requested())?;
    anyhow::ensure!(
        super::swap_env::reexec_enabled(),
        "offload to idle requires a clean process restart; re-exec is disabled (ATLAS_SWAP_REEXEC=0), so the running model is untouched"
    );
    wait_for_inflight_requests_to_drain(host, OFFLOAD_DRAIN_GRACE);
    let idle_argv = build_idle_argv(host);
    let empty = std::collections::BTreeMap::new();
    let bound = host_bound_listener(host);
    tracing::warn!("offload: replacing process with 0 GiB idle server");
    Err(super::swap_env::exec(
        &idle_argv,
        &empty,
        bound.as_ref().map(|(h, p)| (h.as_str(), *p)),
    ))
}

#[cfg(test)]
#[path = "model_swap_tests.rs"]
mod tests;

#[cfg(test)]
mod shutdown_retirement_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::wait_for_sole_owner;

    #[test]
    fn retirement_is_signaled_before_releasing_serving_state() {
        let source = include_str!("model_swap.rs");
        let retire_fn = source
            .split("pub(crate) fn retire_for_shutdown(")
            .nth(1)
            .expect("retire_for_shutdown definition")
            .split("fn signal_listener_phases(")
            .next()
            .expect("end of retire_for_shutdown");
        assert!(
            retire_fn.contains("crate::scheduler::retirement::begin"),
            "retire_for_shutdown must wire scheduler retirement"
        );
        let begin_pos = retire_fn
            .find("begin_retirement();")
            .expect("begin_retirement call");
        let release_pos = retire_fn
            .find("release_state(host, DRAIN_GRACE)")
            .expect("release_state call");
        assert!(
            begin_pos < release_pos,
            "scheduler retirement must begin before waiting for Arc<AppState> sole ownership"
        );
    }

    #[test]
    fn signaling_retirement_first_breaks_stream_holder_deadlock() {
        let state = Arc::new(42u32);
        let retired = Arc::new(AtomicBool::new(false));
        let holder_state = Arc::clone(&state);
        let holder_retired = Arc::clone(&retired);
        let handle = std::thread::spawn(move || {
            while !holder_retired.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(holder_state);
        });

        // Before retirement is signaled, the active stream holder keeps Arc alive.
        assert_eq!(wait_for_sole_owner(&state, Duration::from_millis(40)), 1);

        // Once retirement begins before release_state waits, the holder exits and drops Arc.
        retired.store(true, Ordering::Release);
        assert_eq!(wait_for_sole_owner(&state, Duration::from_secs(2)), 0);
        assert!(super::super::scheduler_retire::wait_until_finished(
            &handle,
            Duration::from_secs(2),
        ));
        super::super::scheduler_retire::join_finished(handle)
            .expect("holder thread finished")
            .expect("holder thread did not panic");
    }
}
