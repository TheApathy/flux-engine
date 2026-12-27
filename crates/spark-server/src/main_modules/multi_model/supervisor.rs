// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-model worker process supervisor, coordinated UMA admission, and
//! graceful LIFO memory-pressure shedding.
//!
//! Each co-resident model runs in its own isolated `flux-cli serve` child
//! process bound to loopback (`127.0.0.1:<port>`) protected by a per-boot
//! random bearer secret, keeping per-model `OnceLock` tuning flags, PTX
//! registries, CUDA contexts, and allocator pools strictly isolated while
//! sharing one unified OpenAI/Anthropic/Ollama HTTP front door.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Child as StdChild, Command as StdCommand, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, oneshot};

use super::admission::{
    AdmissionError, AdmissionReceipt, HostMemSnapshot, ShedCandidate, admit_co_resident_load,
    drop_dir_safetensors_page_cache, effective_floor_mib, estimate_slot_footprint_mib,
    read_host_meminfo, select_shed_victim,
};
use super::config::{DEFAULT_WARMUP_TIMEOUT_SECS, ModelSlotSpec, MultiModelConfig};
use super::proxy::{probe_worker_health, probe_worker_model_identity, run_worker_warmup};

const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(400);
const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const WORKER_GRACEFUL_STOP_TIMEOUT: Duration = Duration::from_secs(15);
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_millis(500);
const WATCHDOG_HEALTH_EVERY_TICKS: u64 = 4; // 2.0s health probe cadence
const CONSECUTIVE_FLOOR_BREACHES_TO_SHED: u32 = 3; // 1.5s sustained breach (B1)
const MAX_PORT_BIND_ATTEMPTS: usize = 8;

/// Error returned when resolving a requested `"model"` ID against resident slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolveError {
    /// Zero models are currently resident.
    NoModelsLoaded,
    /// Requested model ID does not match any resident slot.
    NotFound {
        requested: String,
        available: Vec<String>,
    },
}

/// Public immutable snapshot describing one resident model slot.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SlotStatus {
    pub name: String,
    pub path: String,
    pub port: u16,
    pub pid: Option<u32>,
    pub default: bool,
    pub load_order: u64,
    pub max_seq_len: usize,
    pub kv_cache_dtype: String,
    pub dflash: bool,
    pub draft_model: Option<String>,
    pub estimated_footprint_mib: u64,
    pub measured_drop_mib: Option<u64>,
    pub healthy: bool,
    pub status: String,
}

/// Outcome of loading a model slot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadOutcome {
    pub slot: SlotStatus,
    pub admission: AdmissionReceipt,
    pub load_secs: f64,
    pub warmed_up: bool,
    pub mem_before_mib: u64,
    pub mem_after_mib: u64,
    pub measured_drop_mib: u64,
}

/// Failure modes for [`MultiModelSupervisor::load_slot`], allowing HTTP
/// handlers to map admission, conflict, and runtime failures to exact status codes.
#[derive(Debug)]
pub(crate) enum LoadSlotError {
    DuplicateName(String),
    MaxModelsReached { current: usize, max: usize },
    ShuttingDown,
    Validation(String),
    AdmissionRefused(AdmissionError),
    Runtime(anyhow::Error),
}

impl std::fmt::Display for LoadSlotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateName(name) => write!(f, "model {name:?} is already loaded"),
            Self::MaxModelsReached { current, max } => {
                write!(f, "resident model limit reached ({current}/{max})")
            }
            Self::ShuttingDown => write!(f, "server is shutting down"),
            Self::Validation(msg) => write!(f, "{msg}"),
            Self::AdmissionRefused(err) => write!(f, "{err}"),
            Self::Runtime(err) => write!(f, "{err:#}"),
        }
    }
}

impl std::error::Error for LoadSlotError {}

/// Container/host path environment variables preserved across worker isolation
/// (`C5`), excluding admin token paths so workers never overwrite the supervisor's
/// local admin token file.
const RESOURCE_ENV_ALLOWLIST: &[&str] = &[
    "ATLAS_HOME",
    "FLUX_HOME",
    "ATLAS_MODEL_DIRS",
    "FLUX_MODEL_DIRS",
    "ATLAS_MODELS_ROOT",
    "FLUX_MODELS_ROOT",
    "ATLAS_CUBLASLT_CACHE_PATH",
    "FLUX_CUBLASLT_CACHE_PATH",
    "ATLAS_CACHE_DIR",
    "FLUX_CACHE_DIR",
];

/// RAII child-process guard (`C1`): guarantees that dropping a loading future
/// (e.g. HTTP client disconnect / `Ctrl-C` during `POST /v1/models/load`)
/// immediately terminates and reaps the worker process so tens of GiB of GPU
/// memory can never leak as an untracked orphan.
struct ManagedChild(StdChild);

impl ManagedChild {
    fn id(&self) -> u32 {
        self.0.id()
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.0.try_wait()
    }

    fn kill_and_reap(&mut self) {
        if let Ok(Some(_)) = self.0.try_wait() {
            return;
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

/// Handles for the split background watchdogs (`C3`): dedicated UMA floor task
/// plus independent worker exit-monitor / health-probe task.
pub(crate) struct WatchdogHandles {
    floor_task: tokio::task::JoinHandle<()>,
    exit_health_task: tokio::task::JoinHandle<()>,
}

impl WatchdogHandles {
    pub(crate) fn abort(&self) {
        self.floor_task.abort();
        self.exit_health_task.abort();
    }
}

struct SpawnWorkerRequest {
    binary: PathBuf,
    argv: Vec<String>,
    slot_env: BTreeMap<String, String>,
    floor_mib: u64,
    worker_secret: String,
    log_path: PathBuf,
    reply: oneshot::Sender<Result<ManagedChild>>,
}

/// Live resident slot owned by the supervisor.
struct ResidentSlot {
    spec: ModelSlotSpec,
    port: u16,
    load_order: u64,
    estimated_footprint_mib: u64,
    measured_drop_mib: Option<u64>,
    log_path: Option<PathBuf>,
    /// Internal per-boot bearer secret enforced by the worker (`None` only in mock tests).
    worker_token: Option<String>,
    /// Live health flag updated by the supervisor watchdog (A9).
    healthy: Arc<AtomicBool>,
    /// `None` only for externally managed mock workers registered in tests.
    child: Option<Arc<AsyncMutex<ManagedChild>>>,
    pid: Option<u32>,
}

impl ResidentSlot {
    fn to_status(&self, default_name: Option<&str>) -> SlotStatus {
        let name = self.spec.resolved_name();
        let healthy = self.healthy.load(Ordering::Acquire);
        SlotStatus {
            default: default_name == Some(name.as_str()),
            name,
            path: self.spec.path.clone(),
            port: self.port,
            pid: self.pid,
            load_order: self.load_order,
            max_seq_len: self.spec.max_seq_len.unwrap_or(32_768),
            kv_cache_dtype: self
                .spec
                .kv_cache_dtype
                .clone()
                .unwrap_or_else(|| "auto".to_string()),
            dflash: self.spec.dflash,
            draft_model: self.spec.draft_model.clone(),
            estimated_footprint_mib: self.estimated_footprint_mib,
            measured_drop_mib: self.measured_drop_mib,
            healthy,
            status: if healthy {
                "ready".to_string()
            } else {
                "unhealthy".to_string()
            },
        }
    }
}

/// Process-wide supervisor coordinating `N >= 0` isolated `flux-cli serve`
/// workers behind one control plane.
pub(crate) struct MultiModelSupervisor {
    config: MultiModelConfig,
    default_gpu_ordinal: usize,
    cache_dir: Option<PathBuf>,
    allowed_model_roots: Vec<PathBuf>,
    default_binary: PathBuf,
    log_dir: PathBuf,
    /// Dedicated long-lived spawner thread so `PR_SET_PDEATHSIG` tracks the
    /// supervisor lifetime rather than an ephemeral Tokio worker thread (B2).
    spawner_tx: Option<Mutex<std::sync::mpsc::Sender<SpawnWorkerRequest>>>,
    slots: RwLock<BTreeMap<String, ResidentSlot>>,
    default_model: RwLock<Option<String>>,
    next_load_order: AtomicU64,
    load_lock: AsyncMutex<()>,
    /// Set while `load_slot` is immediately killing a floor-breaching worker
    /// so the background floor watchdog does not shed a healthy sibling first (C2).
    load_aborting: AtomicBool,
    shutting_down: AtomicBool,
    auth: Option<Arc<crate::auth::AuthConfig>>,
    bound: RwLock<Option<(String, u16)>>,
    mem_probe: Arc<dyn Fn() -> Option<HostMemSnapshot> + Send + Sync>,
}

impl MultiModelSupervisor {
    /// Construct a new supervisor with zero models loaded yet.
    ///
    /// # Errors
    /// Returns an error if multi-tenant `ATLAS_QWEN4_SEQSTATE_CACHE=1` conflicts
    /// with multiple auth tokens, the current executable cannot be resolved,
    /// the private `0700` worker log directory cannot be created, or the
    /// dedicated spawner thread fails to start.
    pub(crate) fn new(
        config: MultiModelConfig,
        default_gpu_ordinal: usize,
        cache_dir: Option<PathBuf>,
        auth: Option<Arc<crate::auth::AuthConfig>>,
    ) -> Result<Self> {
        // A7: Enforce single-tenant seqstate cache isolation per slot against multi-token auth.
        if let Some(ref auth_cfg) = auth
            && auth_cfg.token_count() > 1
        {
            for slot in &config.models {
                if slot.env_enables_seqstate_cache() {
                    bail!(
                        "model {:?} sets ATLAS_QWEN4_SEQSTATE_CACHE=1, which is single-tenant and \
                         cannot run with {} bearer tokens (per-API-key isolation is not implemented)",
                        slot.resolved_name(),
                        auth_cfg.token_count()
                    );
                }
            }
        }

        let default_binary =
            std::env::current_exe().context("resolving current flux-cli executable path")?;
        let log_dir = create_private_log_dir()?;
        let mut allowed_model_roots = crate::main_modules::model_catalog::resolve_model_roots(None);
        if let Some(ref dir) = cache_dir {
            allowed_model_roots.push(dir.clone());
        }
        let spawner_tx = spawn_worker_thread()?;

        Ok(Self {
            config,
            default_gpu_ordinal,
            cache_dir,
            allowed_model_roots,
            default_binary,
            log_dir,
            spawner_tx: Some(Mutex::new(spawner_tx)),
            slots: RwLock::new(BTreeMap::new()),
            default_model: RwLock::new(None),
            next_load_order: AtomicU64::new(0),
            load_lock: AsyncMutex::new(()),
            load_aborting: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            auth,
            bound: RwLock::new(None),
            mem_probe: Arc::new(read_host_meminfo),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        config: MultiModelConfig,
        auth: Option<Arc<crate::auth::AuthConfig>>,
        mem_probe: Arc<dyn Fn() -> Option<HostMemSnapshot> + Send + Sync>,
    ) -> Self {
        let log_dir = create_private_log_dir().unwrap_or_else(|_| std::env::temp_dir());
        Self {
            config,
            default_gpu_ordinal: 0,
            cache_dir: None,
            allowed_model_roots: Vec::new(),
            default_binary: PathBuf::from("/bin/false"),
            log_dir,
            spawner_tx: None,
            slots: RwLock::new(BTreeMap::new()),
            default_model: RwLock::new(None),
            next_load_order: AtomicU64::new(0),
            load_lock: AsyncMutex::new(()),
            load_aborting: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            auth,
            bound: RwLock::new(None),
            mem_probe,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_spawner_for_test(mut self) -> Self {
        self.spawner_tx = spawn_worker_thread().ok().map(Mutex::new);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_model_roots_for_test(mut self, roots: Vec<PathBuf>) -> Self {
        self.allowed_model_roots = roots;
        self
    }

    /// Register an already-running loopback HTTP server as a resident slot (tests only).
    #[cfg(test)]
    pub(crate) fn register_test_slot(
        &self,
        mut spec: ModelSlotSpec,
        port: u16,
        worker_token: Option<String>,
    ) -> Result<SlotStatus> {
        spec.name = spec.resolved_name();
        let name = spec.name.clone();
        let is_default = spec.default;
        let load_order = self.next_load_order.fetch_add(1, Ordering::Relaxed);
        let footprint = estimate_slot_footprint_mib(
            spec.estimated_footprint_mib,
            &spec.path,
            spec.draft_model.as_deref(),
        )
        .unwrap_or(10_000);
        let slot = ResidentSlot {
            spec,
            port,
            load_order,
            estimated_footprint_mib: footprint,
            measured_drop_mib: None,
            log_path: None,
            worker_token,
            healthy: Arc::new(AtomicBool::new(true)),
            child: None,
            pid: None,
        };
        let mut guard = self.slots.write();
        let mut def = self.default_model.write();
        if is_default || def.is_none() {
            *def = Some(name.clone());
        }
        let status = slot.to_status(def.as_deref());
        guard.insert(name, slot);
        Ok(status)
    }

    #[cfg(test)]
    pub(crate) fn set_slot_healthy_for_test(&self, name: &str, healthy: bool) {
        if let Some(slot) = self.slots.read().get(name) {
            slot.healthy.store(healthy, Ordering::Release);
        }
    }

    /// Effective clamped UMA safety floor (MiB).
    #[must_use]
    pub(crate) fn floor_mib(&self) -> u64 {
        effective_floor_mib(self.config.oom_guard_mb)
    }

    #[must_use]
    pub(crate) fn auth(&self) -> Option<Arc<crate::auth::AuthConfig>> {
        self.auth.clone()
    }

    pub(crate) fn set_bound(&self, bind: String, port: u16) {
        *self.bound.write() = Some((bind, port));
    }

    #[must_use]
    pub(crate) fn bound(&self) -> Option<(String, u16)> {
        self.bound.read().clone()
    }

    #[must_use]
    pub(crate) fn host_memory(&self) -> Option<HostMemSnapshot> {
        (self.mem_probe)()
    }

    #[must_use]
    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn default_model_name(&self) -> Option<String> {
        self.default_model.read().clone()
    }

    /// Verify an HTTP-supplied model or draft path resolves to an existing
    /// directory strictly contained inside configured model roots (A5, matching
    /// `api/model_control.rs::is_path_within_roots`).
    pub(crate) fn validate_http_model_path(&self, raw: &str, field: &str) -> Result<(), String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!("{field} must not be empty"));
        }
        let candidate = Path::new(trimmed);
        let Ok(canon_candidate) = std::fs::canonicalize(candidate) else {
            return Err(format!(
                "{field} {trimmed:?} must be an existing directory inside configured model roots"
            ));
        };
        if !canon_candidate.is_dir() {
            return Err(format!("{field} {trimmed:?} is not a directory"));
        }
        let allowed = self.allowed_model_roots.iter().any(|root| {
            std::fs::canonicalize(root)
                .ok()
                .is_some_and(|canon_root| canon_candidate.starts_with(&canon_root))
        });
        if !allowed {
            return Err(format!(
                "{field} {trimmed:?} is outside configured model roots; refusing HTTP load"
            ));
        }
        Ok(())
    }

    /// Snapshot all currently resident slots in deterministic name order.
    #[must_use]
    pub(crate) fn list_slots(&self) -> Vec<SlotStatus> {
        let slots = self.slots.read();
        let def = self.default_model.read();
        slots
            .values()
            .map(|s| s.to_status(def.as_deref()))
            .collect()
    }

    /// Look up one resident slot's metadata by exact name.
    #[must_use]
    pub(crate) fn get_slot(&self, name: &str) -> Option<SlotStatus> {
        let slots = self.slots.read();
        let def = self.default_model.read();
        slots.get(name).map(|s| s.to_status(def.as_deref()))
    }

    /// Resolve a requested `"model"` field to `(resolved_name, worker_port, worker_token)`.
    ///
    /// - Exact match on resident slot name wins.
    /// - Case-trimmed empty / `None` resolves to `default_model`.
    /// - Any unknown non-empty model name fails closed with `ResolveError::NotFound`.
    pub(crate) fn resolve_worker(
        &self,
        requested: Option<&str>,
    ) -> Result<(String, u16, Option<String>), ResolveError> {
        let slots = self.slots.read();
        if slots.is_empty() {
            return Err(ResolveError::NoModelsLoaded);
        }
        let req = requested.map(str::trim).filter(|s| !s.is_empty());
        if let Some(name) = req {
            if let Some(slot) = slots.get(name) {
                return Ok((name.to_string(), slot.port, slot.worker_token.clone()));
            }
            // Fallback: match against the configured path or basename if unambiguous.
            let mut path_matches = slots.iter().filter(|(_, s)| {
                s.spec.path == name || super::config::derive_model_name(&s.spec.path) == name
            });
            if let (Some((k, v)), None) = (path_matches.next(), path_matches.next()) {
                return Ok((k.clone(), v.port, v.worker_token.clone()));
            }
            return Err(ResolveError::NotFound {
                requested: name.to_string(),
                available: slots.keys().cloned().collect(),
            });
        }
        let def = self.default_model.read();
        if let Some(def_name) = def.as_deref()
            && let Some(slot) = slots.get(def_name)
        {
            return Ok((def_name.to_string(), slot.port, slot.worker_token.clone()));
        }
        // Deterministic fallback to first resident slot if default was unloaded.
        let (first_name, first_slot) = slots.iter().next().ok_or(ResolveError::NoModelsLoaded)?;
        Ok((
            first_name.clone(),
            first_slot.port,
            first_slot.worker_token.clone(),
        ))
    }

    /// Sequentially boot every model declared in `self.config.models`.
    ///
    /// Fails closed on startup if any initial model fails validation, UMA
    /// admission, readiness, or warmup — cleaning up any already-started workers
    /// so no half-booted process leaks GPU memory.
    pub(crate) async fn boot_initial_models(&self) -> Result<Vec<LoadOutcome>> {
        let specs = self.config.models.clone();
        let mut outcomes = Vec::with_capacity(specs.len());
        for spec in specs {
            match self.load_slot(spec).await {
                Ok(outcome) => outcomes.push(outcome),
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        "initial multi-model startup failed; rolling back already-started workers"
                    );
                    self.shutdown_all().await;
                    return Err(anyhow::anyhow!("multi-model startup failed: {err}"));
                }
            }
        }
        Ok(outcomes)
    }

    /// Transactionally load one additional co-resident model WITHOUT disturbing
    /// any currently resident sibling models.
    ///
    /// Enforces:
    /// 1. Serialized load mutex (prevents concurrent load stampedes; emergency
    ///    watchdog shedding bypasses this lock via [`Self::shed_slot_emergency`]).
    /// 2. Slot validation, multi-token seqstate check (A7), duplicate-name refusal,
    ///    and `max_models` cap.
    /// 3. Pre-load shard page-cache drop (`posix_fadvise`) so CUDA sees clean free memory.
    /// 4. Fail-closed footprint resolution (A2: refuses unknown remote size) and
    ///    fail-closed `/proc/meminfo` read (A2: refuses if unreadable).
    /// 5. Fail-closed coordinated UMA admission (`admit_co_resident_load`, Z3 `K40`).
    /// 6. Isolated child spawn on dedicated spawner thread (`PR_SET_PDEATHSIG` +
    ///    `getppid` check, B2) with stripped `ATLAS_*`/`FLUX_*` env, per-boot
    ///    random `FLUX_API_KEY` (A6), and non-overridable floor env set LAST (A8).
    /// 7. Continuous `/health` + `/v1/models` identity (B3) + `MemAvailable >= floor`
    ///    monitoring during BOTH boot and warmup (A1).
    /// 8. Fail-closed warmup (A4) and measured `MemAvailable` drop telemetry (A3).
    pub(crate) async fn load_slot(
        &self,
        mut spec: ModelSlotSpec,
    ) -> Result<LoadOutcome, LoadSlotError> {
        let _load_guard = self.load_lock.lock().await;
        if self.is_shutting_down() {
            return Err(LoadSlotError::ShuttingDown);
        }

        spec.name = spec.resolved_name();
        spec.validate()
            .map_err(|e| LoadSlotError::Validation(format!("{e:#}")))?;
        let name = spec.name.clone();

        // A7: Multi-token seqstate isolation check per slot.
        if let Some(ref auth_cfg) = self.auth
            && auth_cfg.token_count() > 1
            && spec.env_enables_seqstate_cache()
        {
            return Err(LoadSlotError::Validation(format!(
                "model {name:?} sets ATLAS_QWEN4_SEQSTATE_CACHE=1, which is single-tenant and \
                 cannot run with {} bearer tokens",
                auth_cfg.token_count()
            )));
        }

        {
            let slots = self.slots.read();
            if slots.contains_key(&name) {
                return Err(LoadSlotError::DuplicateName(name));
            }
            if slots.len() >= self.config.max_models {
                return Err(LoadSlotError::MaxModelsReached {
                    current: slots.len(),
                    max: self.config.max_models,
                });
            }
        }

        // Drop file page cache on the prospective model & drafter shards first.
        if self.config.drop_shard_page_cache {
            let model_p = PathBuf::from(&spec.path);
            let draft_p = spec.draft_model.as_ref().map(PathBuf::from);
            let _ = tokio::task::spawn_blocking(move || {
                drop_dir_safetensors_page_cache(&model_p);
                if let Some(dp) = draft_p {
                    drop_dir_safetensors_page_cache(&dp);
                }
            })
            .await;
        }

        // A2: Fail closed if footprint cannot be determined from explicit value or local shards.
        let estimated_mib = estimate_slot_footprint_mib(
            spec.estimated_footprint_mib,
            &spec.path,
            spec.draft_model.as_deref(),
        )
        .ok_or_else(|| {
            LoadSlotError::Validation(format!(
                "cannot estimate UMA footprint for model {name:?} (no local .safetensors files); \
                 set `estimated_footprint_mib` explicitly to pass coordinated UMA admission"
            ))
        })?;

        // A2: Fail closed if host /proc/meminfo cannot be read.
        let mem_before = self.host_memory().ok_or_else(|| {
            LoadSlotError::Runtime(anyhow::anyhow!(
                "unable to read host /proc/meminfo for coordinated UMA admission"
            ))
        })?;
        let floor_mib = self.floor_mib();
        let admission =
            admit_co_resident_load(mem_before.mem_available_mib, estimated_mib, floor_mib)
                .map_err(LoadSlotError::AdmissionRefused)?;

        tracing::info!(
            model = %name,
            mem_available_mib = admission.mem_available_mib,
            projected_need_mib = admission.projected_need_mib,
            floor_mib = admission.effective_floor_mib,
            projected_post_load_mib = admission.projected_post_load_avail_mib,
            "MULTI_MODEL_ADMISSION_GRANTED"
        );

        let worker_port = allocate_loopback_port()
            .map_err(|e| LoadSlotError::Runtime(e.context("allocating worker loopback port")))?;
        let worker_secret = generate_random_hex_token(32)
            .map_err(|e| LoadSlotError::Runtime(e.context("generating worker auth secret")))?;
        let binary = spec
            .binary
            .clone()
            .unwrap_or_else(|| self.default_binary.clone());
        let argv = spec.build_worker_argv(
            worker_port,
            self.default_gpu_ordinal,
            floor_mib,
            self.cache_dir.as_deref(),
        );

        let sanitized_name: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let log_path = self
            .log_dir
            .join(format!("worker_{sanitized_name}_{worker_port}.log"));

        tracing::info!(
            model = %name,
            worker_port,
            binary = %binary.display(),
            log = %log_path.display(),
            "MULTI_MODEL_WORKER_SPAWN"
        );

        let t0 = Instant::now();
        let mut child = self
            .spawn_worker_via_thread(
                binary,
                argv,
                spec.env.clone(),
                floor_mib,
                worker_secret.clone(),
                log_path.clone(),
            )
            .await
            .map_err(|e| {
                LoadSlotError::Runtime(e.context(format!("spawning worker for model {name:?}")))
            })?;
        let pid = Some(child.id());

        let timeout = Duration::from_secs(self.config.ready_timeout_secs);
        if let Err(err) = self
            .wait_worker_ready(
                &name,
                worker_port,
                &worker_secret,
                &mut child,
                timeout,
                floor_mib,
                &log_path,
            )
            .await
        {
            // C2: On UMA floor breach, SIGKILL the loading offender immediately
            // while holding `load_aborting=true` so healthy siblings are untouched.
            if err.to_string().contains("UMA floor breach") {
                self.load_aborting.store(true, Ordering::Release);
                child.kill_and_reap();
                self.load_aborting.store(false, Ordering::Release);
            } else {
                terminate_child(&mut child, &name).await;
            }
            return Err(LoadSlotError::Runtime(err));
        }

        // A1 & A4: Run warmup under active UMA floor + process-exit watch; fail closed on any error!
        let warmed_up = if self.config.startup_warmup {
            let warmup_res = self
                .run_floor_guarded_warmup(
                    &name,
                    worker_port,
                    &worker_secret,
                    &mut child,
                    floor_mib,
                    Duration::from_secs(DEFAULT_WARMUP_TIMEOUT_SECS),
                )
                .await;
            if let Err(err) = warmup_res {
                if err.to_string().contains("UMA floor breach") {
                    self.load_aborting.store(true, Ordering::Release);
                    child.kill_and_reap();
                    self.load_aborting.store(false, Ordering::Release);
                } else {
                    terminate_child(&mut child, &name).await;
                }
                return Err(LoadSlotError::Runtime(err));
            }
            tracing::info!(model = %name, worker_port, warmed_up = true, "MULTI_MODEL_WORKER_WARMUP");
            true
        } else {
            false
        };

        let load_secs = t0.elapsed().as_secs_f64();

        // Reclaim file page cache read by this worker before measuring final post-load MemAvailable.
        if self.config.drop_shard_page_cache {
            let model_p = PathBuf::from(&spec.path);
            let draft_p = spec.draft_model.as_ref().map(PathBuf::from);
            let _ = tokio::task::spawn_blocking(move || {
                drop_dir_safetensors_page_cache(&model_p);
                if let Some(dp) = draft_p {
                    drop_dir_safetensors_page_cache(&dp);
                }
            })
            .await;
        }

        // A3: Measure exact MemAvailable drop across this slot's load + warmup.
        let mem_after_mib = self
            .host_memory()
            .map(|m| m.mem_available_mib)
            .unwrap_or(mem_before.mem_available_mib);
        let measured_drop_mib = mem_before.mem_available_mib.saturating_sub(mem_after_mib);

        let load_order = self.next_load_order.fetch_add(1, Ordering::Relaxed);
        let is_default = spec.default;
        let slot = ResidentSlot {
            spec,
            port: worker_port,
            load_order,
            estimated_footprint_mib: estimated_mib,
            measured_drop_mib: Some(measured_drop_mib),
            log_path: Some(log_path),
            worker_token: Some(worker_secret),
            healthy: Arc::new(AtomicBool::new(true)),
            child: Some(Arc::new(AsyncMutex::new(child))),
            pid,
        };

        let status = {
            let mut slots = self.slots.write();
            let mut def = self.default_model.write();
            if is_default || def.is_none() {
                *def = Some(name.clone());
            }
            let st = slot.to_status(def.as_deref());
            slots.insert(name.clone(), slot);
            st
        };

        tracing::info!(
            model = %name,
            worker_port,
            pid = ?pid,
            load_secs = format!("{load_secs:.2}"),
            mem_before_mib = mem_before.mem_available_mib,
            mem_after_mib,
            measured_drop_mib,
            estimated_footprint_mib = estimated_mib,
            "MULTI_MODEL_WORKER_READY"
        );

        Ok(LoadOutcome {
            slot: status,
            admission,
            load_secs,
            warmed_up,
            mem_before_mib: mem_before.mem_available_mib,
            mem_after_mib,
            measured_drop_mib,
        })
    }

    async fn spawn_worker_via_thread(
        &self,
        binary: PathBuf,
        argv: Vec<String>,
        slot_env: BTreeMap<String, String>,
        floor_mib: u64,
        worker_secret: String,
        log_path: PathBuf,
    ) -> Result<ManagedChild> {
        let tx = self
            .spawner_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("worker spawner thread unavailable"))?;
        let (reply_tx, reply_rx) = oneshot::channel();
        {
            let guard = tx.lock();
            guard
                .send(SpawnWorkerRequest {
                    binary,
                    argv,
                    slot_env,
                    floor_mib,
                    worker_secret,
                    log_path,
                    reply: reply_tx,
                })
                .map_err(|_| anyhow::anyhow!("worker spawner thread terminated unexpectedly"))?;
        }
        reply_rx
            .await
            .map_err(|_| anyhow::anyhow!("worker spawner thread dropped reply channel"))?
    }

    #[allow(clippy::too_many_arguments)]
    async fn wait_worker_ready(
        &self,
        name: &str,
        port: u16,
        worker_secret: &str,
        child: &mut ManagedChild,
        timeout: Duration,
        floor_mib: u64,
        log_path: &Path,
    ) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child
                .try_wait()
                .context("polling worker exit status during startup")?
            {
                let tail = read_log_tail(log_path, 25);
                bail!(
                    "worker for model {name:?} exited prematurely with {status} before /health became ready.\n--- worker log tail ({}) ---\n{tail}",
                    log_path.display()
                );
            }
            if let Some(mem) = self.host_memory()
                && mem.mem_available_mib < floor_mib
            {
                bail!(
                    "UMA floor breach during load of model {name:?}: MemAvailable={} MiB < floor {} MiB; aborting worker load cleanly (sibling models untouched)",
                    mem.mem_available_mib,
                    floor_mib
                );
            }
            // B3: Require BOTH /health==200 AND /v1/models identity matching `name`.
            if probe_worker_health(port, HEALTH_PROBE_TIMEOUT).await
                && probe_worker_model_identity(
                    port,
                    Some(worker_secret),
                    name,
                    HEALTH_PROBE_TIMEOUT,
                )
                .await
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let tail = read_log_tail(log_path, 25);
                bail!(
                    "timed out after {}s waiting for model {name:?} on 127.0.0.1:{port}.\n--- worker log tail ({}) ---\n{tail}",
                    timeout.as_secs(),
                    log_path.display()
                );
            }
            tokio::time::sleep(HEALTH_POLL_INTERVAL).await;
        }
    }

    /// A1 & A4: Race warmup against continuous `MemAvailable >= floor_mib` and
    /// child-exit checks so lazy cache allocations during warmup can never breach
    /// the host floor undetected and a failed warmup always fails the load.
    async fn run_floor_guarded_warmup(
        &self,
        name: &str,
        port: u16,
        worker_secret: &str,
        child: &mut ManagedChild,
        floor_mib: u64,
        timeout: Duration,
    ) -> Result<()> {
        let warmup_fut = run_worker_warmup(port, Some(worker_secret), name, timeout);
        tokio::pin!(warmup_fut);
        let mut ticker = tokio::time::interval(HEALTH_POLL_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Consume the immediate first tick.
        ticker.tick().await;

        loop {
            tokio::select! {
                res = &mut warmup_fut => {
                    return res.with_context(|| format!("startup warmup failed for model {name:?}"));
                }
                _ = ticker.tick() => {
                    if let Some(status) = child
                        .try_wait()
                        .context("polling worker exit status during warmup")?
                    {
                        bail!("worker for model {name:?} exited during warmup with {status}");
                    }
                    if let Some(mem) = self.host_memory()
                        && mem.mem_available_mib < floor_mib
                    {
                        bail!(
                            "UMA floor breach during warmup of model {name:?}: MemAvailable={} MiB < floor {} MiB; aborting worker cleanly (sibling models untouched)",
                            mem.mem_available_mib,
                            floor_mib
                        );
                    }
                }
            }
        }
    }

    /// Cleanly unload one specific resident model, leaving all sibling models
    /// running uninterrupted.
    ///
    /// Returns `Ok(true)` if the model was unloaded, `Ok(false)` if not found.
    pub(crate) async fn unload_slot(&self, name: &str) -> Result<bool> {
        let _load_guard = self.load_lock.lock().await;
        Ok(self.remove_and_terminate_slot(name).await)
    }

    /// Lock-free emergency shedding path invoked by the background UMA watchdog
    /// (A1): removes the victim from routing immediately and terminates its
    /// worker WITHOUT waiting on `load_lock`, so an in-progress load can never
    /// starve floor protection.
    async fn shed_slot_emergency(&self, name: &str) -> bool {
        self.remove_and_terminate_slot(name).await
    }

    async fn remove_and_terminate_slot(&self, name: &str) -> bool {
        let removed = {
            let mut slots = self.slots.write();
            let removed = slots.remove(name);
            if removed.is_some() {
                let mut def = self.default_model.write();
                if def.as_deref() == Some(name) {
                    *def = slots.keys().next().cloned();
                }
            }
            removed
        };

        let Some(slot) = removed else {
            return false;
        };

        if let Some(child_lock) = slot.child {
            let mut child = child_lock.lock().await;
            terminate_child(&mut child, name).await;
        }
        tracing::info!(
            model = %name,
            worker_port = slot.port,
            mem_available_mib = ?self.host_memory().map(|m| m.mem_available_mib),
            "MULTI_MODEL_WORKER_UNLOADED"
        );
        true
    }

    /// Cleanly unload all resident models (returning to 0 GiB idle).
    pub(crate) async fn unload_all(&self) -> Vec<String> {
        let _load_guard = self.load_lock.lock().await;
        let drained: Vec<(String, ResidentSlot)> = {
            let mut slots = self.slots.write();
            *self.default_model.write() = None;
            let keys: Vec<String> = slots.keys().cloned().collect();
            keys.into_iter()
                .filter_map(|k| slots.remove(&k).map(|v| (k, v)))
                .collect()
        };

        let mut unloaded = Vec::with_capacity(drained.len());
        // Shut down in reverse load order (secondary models first).
        let mut ordered = drained;
        ordered.sort_by(|a, b| b.1.load_order.cmp(&a.1.load_order));
        for (name, slot) in ordered {
            if let Some(child_lock) = slot.child {
                let mut child = child_lock.lock().await;
                terminate_child(&mut child, &name).await;
            }
            unloaded.push(name);
        }
        unloaded
    }

    /// Mark shutting down and terminate every resident worker cleanly.
    pub(crate) async fn shutdown_all(&self) {
        self.shutting_down.store(true, Ordering::Release);
        let unloaded = self.unload_all().await;
        if !unloaded.is_empty() {
            tracing::info!(models = ?unloaded, "MULTI_MODEL_SHUTDOWN_COMPLETE");
        }
    }

    /// Spawn two independent background supervisor loops (`C3`):
    /// 1. Dedicated 500ms UMA floor watchdog (`floor_task`) — never blocked by
    ///    health probes or slow `unload_slot` teardown; debounces 3 consecutive
    ///    breaches (`B1`), yields when a loading offender is already being killed
    ///    (`C2`), and sheds the LIFO secondary victim lock-free (`A1`).
    /// 2. Worker exit-monitor & health-probe task (`exit_health_task`) — uses
    ///    non-blocking `try_lock()` so unloads never stall exit detection, compares
    ///    PID before route eviction (`B4`), and updates live `healthy` state (`A9`).
    pub(crate) fn spawn_watchdog(self: &Arc<Self>) -> WatchdogHandles {
        let floor_sup = Arc::clone(self);
        let floor_task = tokio::spawn(async move {
            let floor_mib = floor_sup.floor_mib();
            let mut consecutive_breaches: u32 = 0;

            loop {
                tokio::time::sleep(WATCHDOG_POLL_INTERVAL).await;
                if floor_sup.is_shutting_down() {
                    break;
                }
                if floor_sup.load_aborting.load(Ordering::Acquire) {
                    consecutive_breaches = 0;
                    continue;
                }

                if let Some(mem) = floor_sup.host_memory() {
                    if mem.mem_available_mib < floor_mib {
                        consecutive_breaches = consecutive_breaches.saturating_add(1);
                        if consecutive_breaches >= CONSECUTIVE_FLOOR_BREACHES_TO_SHED {
                            let victim_name: Option<String> = {
                                let slots = floor_sup.slots.read();
                                let def = floor_sup.default_model.read();
                                let ordered: Vec<(String, ShedCandidate)> = slots
                                    .iter()
                                    .map(|(name, slot)| {
                                        (
                                            name.clone(),
                                            ShedCandidate {
                                                load_order: slot.load_order,
                                                is_primary: def.as_deref() == Some(name.as_str()),
                                            },
                                        )
                                    })
                                    .collect();
                                let candidates: Vec<ShedCandidate> =
                                    ordered.iter().map(|(_, c)| *c).collect();
                                select_shed_victim(&candidates, mem.mem_available_mib, floor_mib)
                                    .map(|idx| ordered[idx].0.clone())
                            };
                            if let Some(victim) = victim_name {
                                tracing::error!(
                                    victim = %victim,
                                    mem_available_mib = mem.mem_available_mib,
                                    floor_mib,
                                    consecutive_breaches,
                                    "MULTI_MODEL_MEM_FLOOR_BREACH — gracefully shedding secondary worker (LIFO, lock-free)"
                                );
                                floor_sup.shed_slot_emergency(&victim).await;
                                consecutive_breaches = 0;
                            }
                        }
                    } else {
                        consecutive_breaches = 0;
                    }
                }
            }
        });

        let monitor_sup = Arc::clone(self);
        let exit_health_task = tokio::spawn(async move {
            let mut tick_count: u64 = 0;

            loop {
                tokio::time::sleep(WATCHDOG_POLL_INTERVAL).await;
                if monitor_sup.is_shutting_down() {
                    break;
                }
                tick_count = tick_count.wrapping_add(1);

                let handles: Vec<(
                    String,
                    Option<u32>,
                    u16,
                    Arc<AtomicBool>,
                    Option<Arc<AsyncMutex<ManagedChild>>>,
                )> = {
                    let slots = monitor_sup.slots.read();
                    slots
                        .iter()
                        .map(|(name, slot)| {
                            (
                                name.clone(),
                                slot.pid,
                                slot.port,
                                Arc::clone(&slot.healthy),
                                slot.child.clone(),
                            )
                        })
                        .collect()
                };

                let probe_health_now = tick_count.is_multiple_of(WATCHDOG_HEALTH_EVERY_TICKS);
                for (name, expected_pid, port, healthy_flag, child_opt) in handles {
                    if let Some(child_lock) = child_opt {
                        // C3: Never block behind an in-flight unload's terminate_child wait.
                        let exited = match child_lock.try_lock() {
                            Ok(mut child) => child.try_wait().ok().flatten(),
                            Err(_) => continue,
                        };
                        if let Some(status) = exited {
                            tracing::error!(
                                model = %name,
                                pid = ?expected_pid,
                                exit_status = %status,
                                "MULTI_MODEL_WORKER_EXITED_UNEXPECTEDLY — evicting stale route"
                            );
                            let mut slots = monitor_sup.slots.write();
                            let pid_matches =
                                slots.get(&name).is_some_and(|cur| cur.pid == expected_pid);
                            if pid_matches {
                                slots.remove(&name);
                                let mut def = monitor_sup.default_model.write();
                                if def.as_deref() == Some(name.as_str()) {
                                    *def = slots.keys().next().cloned();
                                }
                            }
                            continue;
                        }
                    }

                    // A9: Live health propagation for every resident worker.
                    if probe_health_now {
                        let is_ok = probe_worker_health(port, HEALTH_PROBE_TIMEOUT).await;
                        let prev = healthy_flag.swap(is_ok, Ordering::AcqRel);
                        if prev && !is_ok {
                            tracing::warn!(
                                model = %name,
                                worker_port = port,
                                "MULTI_MODEL_WORKER_UNHEALTHY — propagating degraded state to /health"
                            );
                        } else if !prev && is_ok {
                            tracing::info!(
                                model = %name,
                                worker_port = port,
                                "MULTI_MODEL_WORKER_RECOVERED"
                            );
                        }
                    }
                }
            }
        });

        WatchdogHandles {
            floor_task,
            exit_health_task,
        }
    }
}

/// Generate a cryptographically random hex string (`n_bytes * 2` hex chars).
fn generate_random_hex_token(n_bytes: usize) -> Result<String> {
    use ring::rand::SecureRandom;
    let mut bytes = vec![0u8; n_bytes];
    ring::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| anyhow::anyhow!("system randomness unavailable"))?;
    let mut out = String::with_capacity(n_bytes * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

/// B5: Create a unique, unguessable `0700` private directory for worker logs,
/// refusing any pre-existing directory or symlink.
fn create_private_log_dir() -> Result<PathBuf> {
    let nonce = generate_random_hex_token(8)?;
    let dir = std::env::temp_dir().join(format!("flux-mm-{}-{nonce}", std::process::id()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .with_context(|| format!("creating private worker log dir '{}'", dir.display()))?;
        crate::runtime_settings::local_admin::dir_is_private(&dir)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir(&dir)
            .with_context(|| format!("creating worker log dir '{}'", dir.display()))?;
    }
    Ok(dir)
}

/// B2 & A8: Spawn the dedicated long-lived OS thread responsible for spawning
/// all worker child processes with `PR_SET_PDEATHSIG(SIGTERM)` + `getppid` check
/// and stripped `ATLAS_*`/`FLUX_*` environments.
fn spawn_worker_thread() -> Result<std::sync::mpsc::Sender<SpawnWorkerRequest>> {
    let (tx, rx) = std::sync::mpsc::channel::<SpawnWorkerRequest>();
    std::thread::Builder::new()
        .name("flux-mm-spawner".to_string())
        .spawn(move || {
            while let Ok(req) = rx.recv() {
                let res = spawn_isolated_worker(&req);
                // C1: If the caller future was dropped while fork+exec ran,
                // `ManagedChild::drop` automatically kills and reaps the orphan!
                let _ = req.reply.send(res);
            }
        })
        .context("spawning dedicated multi-model worker-spawner thread")?;
    Ok(tx)
}

fn spawn_isolated_worker(req: &SpawnWorkerRequest) -> Result<ManagedChild> {
    let log_file = std::fs::File::create(&req.log_path)
        .with_context(|| format!("creating worker log '{}'", req.log_path.display()))?;
    let log_file_err = log_file
        .try_clone()
        .context("cloning worker log file descriptor")?;

    let mut cmd = StdCommand::new(&req.binary);
    cmd.args(&req.argv)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err));

    // A8 & C5: Strip inherited `ATLAS_*` and `FLUX_*` tuning/recipe/auth vars
    // while preserving safe container path allowlist (`RESOURCE_ENV_ALLOWLIST`).
    let mut stripped_keys = Vec::new();
    for (k, _) in std::env::vars_os() {
        if let Some(s) = k.to_str()
            && (s.starts_with("ATLAS_") || s.starts_with("FLUX_"))
            && !RESOURCE_ENV_ALLOWLIST.contains(&s)
        {
            cmd.env_remove(&k);
            stripped_keys.push(s.to_string());
        }
    }
    if !stripped_keys.is_empty() {
        tracing::debug!(
            stripped = ?stripped_keys,
            "stripped inherited ATLAS_*/FLUX_* env keys before worker spawn"
        );
    }

    // Apply per-slot isolated manifest environment variables.
    for (k, v) in &req.slot_env {
        cmd.env(k, v);
    }

    // A6 & A8: Apply non-overridable UMA floor invariants and per-boot worker
    // secret LAST so slot env can never weaken safety bounds or auth.
    cmd.env("FLUX_MEM_FLOOR_MIB", req.floor_mib.to_string());
    cmd.env("ATLAS_MEM_FLOOR_MIB", req.floor_mib.to_string());
    cmd.env("ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE", "0");
    cmd.env("FLUX_NATIVE_EXPERT_STREAM", "0");
    cmd.env("FLUX_API_KEY", &req.worker_secret);

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `getpid()` has no preconditions and cannot fail.
        let parent_pid = unsafe { libc::getpid() };
        // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGTERM)`, `getppid()`, and `_exit()`
        // are async-signal-safe and run on this dedicated long-lived spawner
        // thread between `fork` and `exec`. Checking `getppid() != parent_pid`
        // closes the fork-before-prctl orphan race window (B2).
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }

    cmd.spawn()
        .map(ManagedChild)
        .with_context(|| format!("exec '{}'", req.binary.display()))
}

/// Bind an ephemeral loopback port (`127.0.0.1:0`) and return the assigned port.
fn allocate_loopback_port() -> Result<u16> {
    let mut last_err = None;
    for _ in 0..MAX_PORT_BIND_ATTEMPTS {
        match std::net::TcpListener::bind("127.0.0.1:0") {
            Ok(listener) => {
                let port = listener.local_addr()?.port();
                drop(listener);
                return Ok(port);
            }
            Err(err) => last_err = Some(err),
        }
    }
    Err(anyhow::anyhow!(
        "failed to allocate loopback port after {MAX_PORT_BIND_ATTEMPTS} attempts: {:?}",
        last_err
    ))
}

async fn terminate_child(child: &mut ManagedChild, name: &str) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    {
        let pid = child.id();
        // SAFETY: `pid` came from `Child::id()` of a live child owned by this process.
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
    }
    let deadline = Instant::now() + WORKER_GRACEFUL_STOP_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                tracing::info!(model = %name, status = %status, "worker exited cleanly after SIGTERM");
                return;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            Err(_) => break,
        }
    }
    tracing::warn!(
        model = %name,
        timeout_secs = WORKER_GRACEFUL_STOP_TIMEOUT.as_secs(),
        "worker did not exit after SIGTERM; escalating to SIGKILL"
    );
    child.kill_and_reap();
}

fn read_log_tail(path: &Path, max_lines: usize) -> String {
    let Ok(text) = std::fs::read_to_string(path) else {
        return "(worker log unreadable)".to_string();
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}
