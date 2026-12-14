// SPDX-License-Identifier: AGPL-3.0-only

//! Cross-layer (`l+1`) speculative MoE router predictor and async TMA L2 prefetch controller.
//!
//! Predicts layer `l+1`'s active experts from per-layer routing history so their weights
//! can be prefetched asynchronously into Blackwell's L2 cache during layer `l+1`'s
//! compute-bound Attention/GDN phase. Opt-in via `ATLAS_MOE_CROSS_LAYER_PREFETCH=1`
//! (default OFF, fail-closed on invalid values).

use std::fmt;
use std::sync::{Once, OnceLock};

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::l2_prefetch::{
    AsyncDownPrefetchToken, DEFAULT_PREFETCH_BLOCK_THREADS, KERNEL_PREFETCH_EXPERT_PTRS,
    TMA_MOE_L2_PREFETCH_MODULE, begin_async_down_prefetch_ptrs, env_enabled_cached as l2_enabled,
    join_async_down_prefetch,
};

/// Opt-in environment variable enabling cross-layer (`l+1`) speculative L2 prefetch (`"1"`).
pub const ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV: &str = "ATLAS_MOE_CROSS_LAYER_PREFETCH";

/// Default L2 prefetch budget (12 MiB out of GB10's 24 MiB L2), reserving 12 MiB for
/// Attention/GDN working sets so speculative prefetches never evict active compute tiles.
pub const DEFAULT_CROSS_LAYER_L2_BUDGET_BYTES: u64 = 12 * 1024 * 1024;

/// Default exponential moving average smoothing factor for per-layer hit-rate tracking.
pub const DEFAULT_HIT_RATE_EMA_ALPHA: f64 = 0.1;

/// Default minimum predicted hit-rate required to keep speculative prefetching active.
pub const DEFAULT_MIN_HIT_RATE: f64 = 0.35;

/// Initial per-layer hit-rate EMA before routing observations accumulate.
pub const DEFAULT_INITIAL_HIT_RATE: f64 = 0.5;

/// Default number of skipped tokens between periodic re-probes on a paused layer.
pub const DEFAULT_PROBE_INTERVAL: u64 = 32;

/// Default per-layer ring depth storing recently routed expert IDs.
pub const DEFAULT_RING_DEPTH: usize = 4;

const TMA_CHUNK_BYTES: u32 = 65_536;
const MAX_BLOCKS_PER_EXPERT: u32 = 4;

/// Runtime activation state for cross-layer speculative MoE L2 prefetching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CrossLayerPrefetchMode {
    /// Disabled (default): all planning and launch calls are zero-overhead no-ops.
    #[default]
    Disabled,
    /// Enabled (`ATLAS_MOE_CROSS_LAYER_PREFETCH=1`): plans and launches async prefetches.
    Enabled,
}

impl CrossLayerPrefetchMode {
    /// Reads [`ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV`], failing closed to [`Self::Disabled`].
    #[must_use]
    pub fn from_env() -> Self {
        let raw = std::env::var(ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV).ok();
        parse_cross_layer_prefetch_env(raw.as_deref()).unwrap_or(Self::Disabled)
    }

    /// Returns `true` when cross-layer prefetching is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Errors returned when validating cross-layer prefetch environment values or configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum CrossLayerPrefetchError {
    /// Unrecognized value for `ATLAS_MOE_CROSS_LAYER_PREFETCH` (only `"0"` and `"1"` are valid).
    InvalidEnvValue(String),
    /// Invalid configuration or planning parameter.
    InvalidConfig(&'static str),
    /// Layer index is outside `[0, num_layers)`.
    LayerOutOfRange { layer_idx: usize, num_layers: usize },
}

impl fmt::Display for CrossLayerPrefetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEnvValue(v) => {
                write!(f, "invalid {ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV}='{v}'")
            }
            Self::InvalidConfig(msg) => write!(f, "invalid cross-layer prefetch config: {msg}"),
            Self::LayerOutOfRange {
                layer_idx,
                num_layers,
            } => write!(
                f,
                "layer_idx {layer_idx} out of range for {num_layers} layers"
            ),
        }
    }
}

impl std::error::Error for CrossLayerPrefetchError {}

/// Strictly parses an optional `ATLAS_MOE_CROSS_LAYER_PREFETCH` value (`None`/`"0"` -> off, `"1"` -> on).
///
/// # Errors
/// Returns [`CrossLayerPrefetchError::InvalidEnvValue`] for any string other than `"0"` or `"1"`.
pub fn parse_cross_layer_prefetch_env(
    raw: Option<&str>,
) -> Result<CrossLayerPrefetchMode, CrossLayerPrefetchError> {
    match raw {
        None | Some("0") => Ok(CrossLayerPrefetchMode::Disabled),
        Some("1") => Ok(CrossLayerPrefetchMode::Enabled),
        Some(other) => Err(CrossLayerPrefetchError::InvalidEnvValue(other.to_owned())),
    }
}

/// Cached process-wide check for `ATLAS_MOE_CROSS_LAYER_PREFETCH=1` (zero overhead when off).
#[inline]
#[must_use]
pub fn env_enabled_cached() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| CrossLayerPrefetchMode::from_env().is_enabled())
}

/// Configuration for [`CrossLayerPrefetchController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossLayerPrefetchConfig {
    /// Activation mode (defaults to [`CrossLayerPrefetchMode::Disabled`]).
    pub mode: CrossLayerPrefetchMode,
    /// Total number of model layers tracked by the controller.
    pub num_layers: usize,
    /// Minimum hit-rate EMA required to keep speculative prefetching enabled for a layer.
    pub min_hit_rate: f64,
    /// EMA smoothing factor (`alpha`) in `(0.0, 1.0]`.
    pub ema_alpha: f64,
    /// Number of skipped plans while paused before issuing a periodic re-probe.
    pub probe_interval: u64,
    /// Default L2 budget cap in bytes (default 12 MiB out of GB10's 24 MiB L2).
    pub l2_budget_bytes: u64,
    /// Per-layer ring buffer depth for recently routed expert IDs.
    pub ring_depth: usize,
}

impl Default for CrossLayerPrefetchConfig {
    fn default() -> Self {
        Self {
            mode: CrossLayerPrefetchMode::Disabled,
            num_layers: 0,
            min_hit_rate: DEFAULT_MIN_HIT_RATE,
            ema_alpha: DEFAULT_HIT_RATE_EMA_ALPHA,
            probe_interval: DEFAULT_PROBE_INTERVAL,
            l2_budget_bytes: DEFAULT_CROSS_LAYER_L2_BUDGET_BYTES,
            ring_depth: DEFAULT_RING_DEPTH,
        }
    }
}

impl CrossLayerPrefetchConfig {
    /// Builds a configuration reading [`ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV`] (default OFF, fail-closed).
    #[must_use]
    pub fn from_env(num_layers: usize) -> Self {
        Self {
            mode: CrossLayerPrefetchMode::from_env(),
            num_layers,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), CrossLayerPrefetchError> {
        if !(0.0..=1.0).contains(&self.min_hit_rate) {
            return Err(CrossLayerPrefetchError::InvalidConfig(
                "min_hit_rate must be finite and in [0.0, 1.0]",
            ));
        }
        if !(self.ema_alpha > 0.0 && self.ema_alpha <= 1.0) {
            return Err(CrossLayerPrefetchError::InvalidConfig(
                "ema_alpha must be finite and in (0.0, 1.0]",
            ));
        }
        if self.probe_interval == 0 {
            return Err(CrossLayerPrefetchError::InvalidConfig(
                "probe_interval must be > 0",
            ));
        }
        if self.l2_budget_bytes == 0 {
            return Err(CrossLayerPrefetchError::InvalidConfig(
                "l2_budget_bytes must be > 0",
            ));
        }
        if self.ring_depth == 0 {
            return Err(CrossLayerPrefetchError::InvalidConfig(
                "ring_depth must be > 0",
            ));
        }
        Ok(())
    }
}

/// Adaptive self-gating state for a single layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerGateState {
    /// Speculative prefetching is active for this layer.
    Active,
    /// Speculative prefetching is paused due to low hit-rate; tracks skipped steps until re-probe.
    Paused { skipped_since_probe: u64 },
}

#[derive(Debug, Clone)]
struct LayerPrefetchState {
    last_experts: Vec<i32>,
    history_ring: Vec<Vec<i32>>,
    ring_cursor: usize,
    ema_hit_rate: f64,
    gate: LayerGateState,
    probe_in_flight: bool,
    observations: u64,
    probe_count: u64,
}

impl LayerPrefetchState {
    fn new(ring_depth: usize) -> Self {
        Self {
            last_experts: Vec::new(),
            history_ring: vec![Vec::new(); ring_depth],
            ring_cursor: 0,
            ema_hit_rate: DEFAULT_INITIAL_HIT_RATE,
            gate: LayerGateState::Active,
            probe_in_flight: false,
            observations: 0,
            probe_count: 0,
        }
    }
}

/// Read-only snapshot of a layer's adaptive cross-layer prefetch statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerPrefetchStats {
    /// Current hit-rate EMA in `[0.0, 1.0]`.
    pub ema_hit_rate: f64,
    /// Current adaptive gate state.
    pub gate: LayerGateState,
    /// Total routing observations recorded for this layer.
    pub observations: u64,
    /// Total periodic re-probes launched while paused.
    pub probe_count: u64,
}

/// Validated speculative prefetch plan for layer `l+1`.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub struct CrossLayerPrefetchPlan {
    /// Current layer index `l` initiating the speculative prefetch.
    pub source_layer: usize,
    /// Target layer index `l+1` whose experts will be prefetched.
    pub target_layer: usize,
    /// Predicted expert IDs capped to fit within `l2_budget_bytes`.
    pub expert_ids: Vec<i32>,
    /// Active payload bytes per expert.
    pub bytes_per_expert: u64,
    /// Total bytes scheduled for L2 prefetch (`expert_ids.len() * bytes_per_expert <= l2_budget_bytes`).
    pub total_bytes: u64,
    /// L2 budget cap applied to this plan.
    pub l2_budget_bytes: u64,
    /// Target layer's hit-rate EMA when this plan was generated.
    pub ema_hit_rate: f64,
    /// `true` when this plan was emitted as a periodic re-probe on a paused layer.
    pub is_probe: bool,
}

/// Device-side pointer tables and payload sizes for layer `l+1` expert prefetching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossLayerPrefetchTargets {
    /// `[num_experts]` u64 device pointers to `gate_proj` weights (or `DevicePtr::NULL`).
    pub gate_ptrs: DevicePtr,
    /// `[num_experts]` u64 device pointers to `up_proj` weights (or `DevicePtr::NULL`).
    pub up_ptrs: DevicePtr,
    /// `[num_experts]` u64 device pointers to `down_proj` weights (or `DevicePtr::NULL`).
    pub down_ptrs: DevicePtr,
    /// Device pointer to `i32` predicted expert IDs for layer `l+1`.
    pub expert_ids_dev: DevicePtr,
    /// Active payload bytes per expert for `gate_proj` and `up_proj` (each).
    pub gate_up_bytes: u32,
    /// Active payload bytes per expert for `down_proj`.
    pub down_bytes: u32,
}

/// Handle for an in-flight async cross-layer L2 prefetch; join before layer `l+1` MoE runs.
#[derive(Debug, Clone, Copy)]
pub enum CrossLayerPrefetchToken {
    /// Delegated to [`super::l2_prefetch::begin_async_down_prefetch_ptrs`].
    AsyncDown(AsyncDownPrefetchToken),
    /// Dispatched `moe_l2_prefetch_expert_ptrs` on the dedicated cross-layer async side-stream.
    SideStream { prefetch_stream: u64, join_ev: u64 },
}

/// Adaptive cross-layer (`l+1`) speculative MoE router predictor and L2 prefetch controller.
#[derive(Debug, Clone)]
pub struct CrossLayerPrefetchController {
    config: CrossLayerPrefetchConfig,
    layers: Vec<LayerPrefetchState>,
}

impl CrossLayerPrefetchController {
    /// Creates a controller from [`ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV`] (default OFF, fail-closed).
    #[must_use]
    pub fn from_env(num_layers: usize) -> Self {
        let config = CrossLayerPrefetchConfig::from_env(num_layers);
        let layers = (0..num_layers)
            .map(|_| LayerPrefetchState::new(config.ring_depth))
            .collect();
        Self { config, layers }
    }

    /// Creates a controller with explicit configuration, validating all invariants.
    ///
    /// # Errors
    /// Returns [`CrossLayerPrefetchError::InvalidConfig`] if any threshold, budget, or depth is invalid.
    pub fn try_new(config: CrossLayerPrefetchConfig) -> Result<Self, CrossLayerPrefetchError> {
        config.validate()?;
        let layers = (0..config.num_layers)
            .map(|_| LayerPrefetchState::new(config.ring_depth))
            .collect();
        Ok(Self { config, layers })
    }

    /// Returns the active [`CrossLayerPrefetchConfig`].
    #[must_use]
    pub const fn config(&self) -> &CrossLayerPrefetchConfig {
        &self.config
    }

    /// Returns `true` when cross-layer speculative prefetching is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.config.mode.is_enabled()
    }

    /// Returns the number of tracked layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns the most recently routed expert IDs recorded for `layer_idx`.
    #[must_use]
    pub fn last_experts(&self, layer_idx: usize) -> Option<&[i32]> {
        self.layers
            .get(layer_idx)
            .map(|st| st.last_experts.as_slice())
    }

    /// Returns a snapshot of `layer_idx`'s hit-rate EMA, gate state, and probe statistics.
    #[must_use]
    pub fn layer_stats(&self, layer_idx: usize) -> Option<LayerPrefetchStats> {
        self.layers.get(layer_idx).map(|st| LayerPrefetchStats {
            ema_hit_rate: st.ema_hit_rate,
            gate: st.gate,
            observations: st.observations,
            probe_count: st.probe_count,
        })
    }

    /// Records the actual routed expert IDs observed at `layer_idx`, updating the hit-rate EMA,
    /// per-layer ring history, and adaptive self-gating state.
    ///
    /// Returns the instantaneous hit-rate in `[0.0, 1.0]` if a prior prediction existed.
    ///
    /// # Errors
    /// Returns [`CrossLayerPrefetchError::LayerOutOfRange`] if `layer_idx >= num_layers`.
    pub fn record_actual_routing(
        &mut self,
        layer_idx: usize,
        actual_experts: &[i32],
    ) -> Result<Option<f64>, CrossLayerPrefetchError> {
        let num_layers = self.layers.len();
        let st =
            self.layers
                .get_mut(layer_idx)
                .ok_or(CrossLayerPrefetchError::LayerOutOfRange {
                    layer_idx,
                    num_layers,
                })?;

        let instantaneous_hit_rate = if !st.last_experts.is_empty() && !actual_experts.is_empty() {
            let hits = actual_experts
                .iter()
                .filter(|id| st.last_experts.contains(id))
                .count();
            let hit_rate = hits as f64 / actual_experts.len() as f64;
            let alpha = self.config.ema_alpha;
            st.ema_hit_rate = (1.0 - alpha) * st.ema_hit_rate + alpha * hit_rate;
            st.observations = st.observations.saturating_add(1);

            let was_probe = std::mem::take(&mut st.probe_in_flight);
            match st.gate {
                LayerGateState::Active => {
                    if st.ema_hit_rate < self.config.min_hit_rate {
                        st.gate = LayerGateState::Paused {
                            skipped_since_probe: 0,
                        };
                    }
                }
                LayerGateState::Paused { .. } => {
                    if was_probe && hit_rate >= self.config.min_hit_rate {
                        // Locality returned on a periodic probe: re-enable immediately.
                        st.ema_hit_rate = st.ema_hit_rate.max(self.config.min_hit_rate);
                        st.gate = LayerGateState::Active;
                    } else if st.ema_hit_rate >= self.config.min_hit_rate {
                        st.gate = LayerGateState::Active;
                    }
                }
            }
            Some(hit_rate)
        } else {
            st.probe_in_flight = false;
            None
        };

        st.last_experts.clear();
        st.last_experts.extend_from_slice(actual_experts);

        let slot = st.ring_cursor;
        st.history_ring[slot].clear();
        st.history_ring[slot].extend_from_slice(actual_experts);
        st.ring_cursor = (slot + 1) % self.config.ring_depth;

        Ok(instantaneous_hit_rate)
    }

    /// Plans a speculative L2 prefetch for layer `layer_idx + 1`, applying adaptive self-gating,
    /// periodic re-probing, and the L2 budget cap (default 12 MiB).
    ///
    /// Returns `Ok(None)` when disabled, on the final layer (`layer_idx + 1 >= num_layers`),
    /// when no predicted experts are available, when the target layer is paused (and not due
    /// for a periodic re-probe), or when a single expert exceeds `l2_budget_bytes`.
    ///
    /// # Errors
    /// Returns [`CrossLayerPrefetchError::InvalidConfig`] if `bytes_per_expert == 0` or
    /// `l2_budget_bytes == Some(0)` while enabled.
    pub fn plan_next_layer_prefetch(
        &mut self,
        layer_idx: usize,
        next_layer_experts: Option<&[i32]>,
        bytes_per_expert: u64,
        l2_budget_bytes: Option<u64>,
    ) -> Result<Option<CrossLayerPrefetchPlan>, CrossLayerPrefetchError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let budget = l2_budget_bytes.unwrap_or(self.config.l2_budget_bytes);
        if bytes_per_expert == 0 || budget == 0 {
            return Err(CrossLayerPrefetchError::InvalidConfig(
                "bytes_per_expert and l2_budget_bytes must be > 0",
            ));
        }

        let Some(target_layer) = layer_idx.checked_add(1) else {
            return Ok(None);
        };
        let Some(st) = self.layers.get_mut(target_layer) else {
            return Ok(None);
        };

        let is_probe = match &mut st.gate {
            LayerGateState::Active => false,
            LayerGateState::Paused {
                skipped_since_probe,
            } => {
                *skipped_since_probe = skipped_since_probe.saturating_add(1);
                if *skipped_since_probe < self.config.probe_interval {
                    return Ok(None);
                }
                *skipped_since_probe = 0;
                st.probe_count = st.probe_count.saturating_add(1);
                st.probe_in_flight = true;
                true
            }
        };

        let predicted: &[i32] = match next_layer_experts {
            Some(ids) => ids,
            None => st.last_experts.as_slice(),
        };
        if predicted.is_empty() {
            st.probe_in_flight = false;
            return Ok(None);
        }

        let max_experts_in_budget =
            usize::try_from(budget / bytes_per_expert).unwrap_or(usize::MAX);
        if max_experts_in_budget == 0 {
            st.probe_in_flight = false;
            return Ok(None);
        }

        let capped_count = predicted.len().min(max_experts_in_budget);
        let expert_ids = predicted[..capped_count].to_vec();
        let total_bytes = (capped_count as u64).saturating_mul(bytes_per_expert);

        Ok(Some(CrossLayerPrefetchPlan {
            source_layer: layer_idx,
            target_layer,
            expert_ids,
            bytes_per_expert,
            total_bytes,
            l2_budget_bytes: budget,
            ema_hit_rate: st.ema_hit_rate,
            is_probe,
        }))
    }

    /// Launches an async side-stream L2 prefetch for layer `layer_idx + 1`'s predicted experts
    /// so weights stream into L2 during layer `layer_idx + 1`'s compute-bound Attention/GDN phase.
    ///
    /// Delegates to [`super::l2_prefetch::begin_async_down_prefetch_ptrs`] when only `down_ptrs`
    /// is provided and `ATLAS_MOE_L2_PREFETCH=1` is active; otherwise dispatches
    /// `moe_l2_prefetch_expert_ptrs` on the dedicated cross-layer async side-stream.
    ///
    /// Returns `Ok(None)` when disabled, paused, on the final layer, or when the prefetch
    /// kernel/stream is unavailable.
    ///
    /// # Errors
    /// Returns an error if GPU stream/event synchronization or kernel launch fails.
    pub fn try_launch_cross_layer_prefetch(
        &mut self,
        gpu: &dyn GpuBackend,
        layer_idx: usize,
        next_layer_experts: Option<&[i32]>,
        targets: CrossLayerPrefetchTargets,
        main_stream: u64,
    ) -> Result<Option<CrossLayerPrefetchToken>> {
        if !self.is_enabled() || targets.expert_ids_dev.is_null() {
            return Ok(None);
        }

        let mut bytes_per_expert = 0u64;
        if !targets.gate_ptrs.is_null() {
            bytes_per_expert = bytes_per_expert.saturating_add(u64::from(targets.gate_up_bytes));
        }
        if !targets.up_ptrs.is_null() {
            bytes_per_expert = bytes_per_expert.saturating_add(u64::from(targets.gate_up_bytes));
        }
        if !targets.down_ptrs.is_null() {
            bytes_per_expert = bytes_per_expert.saturating_add(u64::from(targets.down_bytes));
        }
        if bytes_per_expert == 0 {
            return Ok(None);
        }

        let Some(plan) =
            self.plan_next_layer_prefetch(layer_idx, next_layer_experts, bytes_per_expert, None)?
        else {
            return Ok(None);
        };

        let capped_picks = u32::try_from(plan.expert_ids.len()).unwrap_or(u32::MAX);
        if capped_picks == 0 {
            return Ok(None);
        }

        // Delegate directly to `l2_prefetch::begin_async_down_prefetch_ptrs` for down-only
        // prefetches when the base L2 prefetch flag is also active.
        if targets.gate_ptrs.is_null() && targets.up_ptrs.is_null() && l2_enabled() {
            let tok = begin_async_down_prefetch_ptrs(
                gpu,
                targets.down_ptrs,
                targets.expert_ids_dev,
                targets.down_bytes,
                capped_picks,
                main_stream,
            )?;
            return Ok(tok.map(CrossLayerPrefetchToken::AsyncDown));
        }

        let (Some(kernel), Some(ps)) = (kernel_expert_ptrs(gpu), async_cross_layer_stream(gpu))
        else {
            return Ok(None);
        };

        let max_proj_bytes = targets.gate_up_bytes.max(targets.down_bytes);
        if max_proj_bytes == 0 {
            return Ok(None);
        }

        static LOGGED: Once = Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                "ENGAGED {ATLAS_MOE_CROSS_LAYER_PREFETCH_ENV}=1: cross-layer async TMA L2 prefetch (target_layer={}, picks={capped_picks}, total_bytes={}, budget={}B)",
                plan.target_layer,
                plan.total_bytes,
                plan.l2_budget_bytes
            );
        });

        gpu.record_event(ps.fork_ev, main_stream)?;
        gpu.stream_wait_event(ps.stream, ps.fork_ev)?;
        KernelLaunch::new(gpu, kernel)
            .grid([blocks_for_bytes(max_proj_bytes), capped_picks.min(32), 1])
            .block([DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1])
            .arg_ptr(targets.gate_ptrs)
            .arg_ptr(targets.up_ptrs)
            .arg_ptr(targets.down_ptrs)
            .arg_ptr(targets.expert_ids_dev)
            .arg_u32(targets.gate_up_bytes)
            .arg_u32(targets.down_bytes)
            .arg_u32(capped_picks)
            .launch(ps.stream)?;

        Ok(Some(CrossLayerPrefetchToken::SideStream {
            prefetch_stream: ps.stream,
            join_ev: ps.join_ev,
        }))
    }
}

/// Joins an in-flight cross-layer L2 prefetch branch back onto `main_stream`.
///
/// # Errors
/// Returns an error if GPU event recording or stream synchronization fails.
#[inline]
pub fn join_cross_layer_prefetch(
    gpu: &dyn GpuBackend,
    token: Option<CrossLayerPrefetchToken>,
    main_stream: u64,
) -> Result<()> {
    match token {
        None => Ok(()),
        Some(CrossLayerPrefetchToken::AsyncDown(tok)) => {
            join_async_down_prefetch(gpu, Some(tok), main_stream)
        }
        Some(CrossLayerPrefetchToken::SideStream {
            prefetch_stream,
            join_ev,
        }) => {
            gpu.record_event(join_ev, prefetch_stream)?;
            gpu.stream_wait_event(main_stream, join_ev)
        }
    }
}

#[must_use]
const fn blocks_for_bytes(bytes_per_expert: u32) -> u32 {
    let chunks = bytes_per_expert.div_ceil(TMA_CHUNK_BYTES);
    let blocks = chunks.div_ceil((DEFAULT_PREFETCH_BLOCK_THREADS / 32) * 4);
    if blocks == 0 {
        1
    } else if blocks > MAX_BLOCKS_PER_EXPERT {
        MAX_BLOCKS_PER_EXPERT
    } else {
        blocks
    }
}

fn kernel_expert_ptrs(gpu: &dyn GpuBackend) -> Option<KernelHandle> {
    static K: OnceLock<Option<KernelHandle>> = OnceLock::new();
    *K.get_or_init(|| {
        gpu.kernel(TMA_MOE_L2_PREFETCH_MODULE, KERNEL_PREFETCH_EXPERT_PTRS)
            .ok()
    })
}

#[derive(Clone, Copy)]
struct AsyncCrossLayerStream {
    stream: u64,
    fork_ev: u64,
    join_ev: u64,
}

fn async_cross_layer_stream(gpu: &dyn GpuBackend) -> Option<AsyncCrossLayerStream> {
    static S: OnceLock<Option<AsyncCrossLayerStream>> = OnceLock::new();
    *S.get_or_init(|| {
        let stream = gpu.create_stream().ok()?;
        let fork_ev = gpu.create_event().ok()?;
        let join_ev = gpu.create_event().ok()?;
        Some(AsyncCrossLayerStream {
            stream,
            fork_ev,
            join_ev,
        })
    })
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CrossLayerPrefetchMode>();
    assert_send_sync::<CrossLayerPrefetchError>();
    assert_send_sync::<CrossLayerPrefetchConfig>();
    assert_send_sync::<LayerGateState>();
    assert_send_sync::<LayerPrefetchStats>();
    assert_send_sync::<CrossLayerPrefetchPlan>();
    assert_send_sync::<CrossLayerPrefetchTargets>();
    assert_send_sync::<CrossLayerPrefetchToken>();
    assert_send_sync::<CrossLayerPrefetchController>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use spark_runtime::gpu::mock::MockGpuBackend;

    fn enabled_controller(num_layers: usize, probe_interval: u64) -> CrossLayerPrefetchController {
        let cfg = CrossLayerPrefetchConfig {
            mode: CrossLayerPrefetchMode::Enabled,
            num_layers,
            probe_interval,
            ..CrossLayerPrefetchConfig::default()
        };
        CrossLayerPrefetchController::try_new(cfg).expect("valid test config")
    }

    #[test]
    fn env_parsing_is_default_off_and_fail_closed() {
        assert_eq!(
            parse_cross_layer_prefetch_env(None),
            Ok(CrossLayerPrefetchMode::Disabled)
        );
        assert_eq!(
            parse_cross_layer_prefetch_env(Some("0")),
            Ok(CrossLayerPrefetchMode::Disabled)
        );
        assert_eq!(
            parse_cross_layer_prefetch_env(Some("1")),
            Ok(CrossLayerPrefetchMode::Enabled)
        );

        for invalid in [
            "", "true", "false", "on", "yes", "2", "-1", " 1 ", "enabled",
        ] {
            let parsed = parse_cross_layer_prefetch_env(Some(invalid));
            assert!(
                matches!(parsed, Err(CrossLayerPrefetchError::InvalidEnvValue(_))),
                "expected InvalidEnvValue for {invalid:?}"
            );
            assert_eq!(
                parsed.unwrap_or(CrossLayerPrefetchMode::Disabled),
                CrossLayerPrefetchMode::Disabled,
                "invalid value {invalid:?} must fail closed to Disabled"
            );
        }

        let default_ctrl = CrossLayerPrefetchController::try_new(CrossLayerPrefetchConfig {
            num_layers: 4,
            ..CrossLayerPrefetchConfig::default()
        })
        .expect("default config is valid");
        assert!(!default_ctrl.is_enabled());
    }

    #[test]
    fn expert_hit_rate_ema_converges_with_alpha_0_1() {
        let mut ctrl = enabled_controller(4, 32);

        // Seed initial experts at layer 1 (no prior prediction -> None).
        let seed = ctrl
            .record_actual_routing(1, &[0, 1, 2, 3])
            .expect("valid layer");
        assert_eq!(seed, None);
        assert_eq!(ctrl.last_experts(1), Some([0, 1, 2, 3].as_slice()));

        // Repeated 100% hits should converge EMA monotonically toward 1.0.
        let mut expected_ema = DEFAULT_INITIAL_HIT_RATE;
        for step in 0..25 {
            let hit = ctrl
                .record_actual_routing(1, &[0, 1, 2, 3])
                .expect("valid layer")
                .expect("prior routing exists");
            assert!((hit - 1.0).abs() < 1e-12, "step {step} expected hit=1.0");
            expected_ema = 0.9 * expected_ema + 0.1 * 1.0;
            let stats = ctrl.layer_stats(1).expect("layer 1 stats");
            assert!(
                (stats.ema_hit_rate - expected_ema).abs() < 1e-12,
                "step {step}: got {}, expected {expected_ema}",
                stats.ema_hit_rate
            );
        }
        assert!(
            ctrl.layer_stats(1).expect("stats").ema_hit_rate > 0.96,
            "EMA should converge above 0.96 after 25 full-hit steps"
        );

        // Partial 50% hit updates EMA cleanly.
        let half_hit = ctrl
            .record_actual_routing(1, &[0, 1, 10, 11])
            .expect("valid layer")
            .expect("prior routing exists");
        assert!((half_hit - 0.5).abs() < 1e-12);
        expected_ema = 0.9 * expected_ema + 0.1 * 0.5;
        assert!((ctrl.layer_stats(1).expect("stats").ema_hit_rate - expected_ema).abs() < 1e-12);
    }

    #[test]
    fn adaptive_pause_triggers_when_hit_rate_drops_below_0_35() {
        let mut ctrl = enabled_controller(4, 16);

        // Seed layer 1 with experts [0..4].
        ctrl.record_actual_routing(1, &[0, 1, 2, 3])
            .expect("seed routing");
        assert_eq!(
            ctrl.layer_stats(1).expect("stats").gate,
            LayerGateState::Active
        );

        // Feed completely disjoint expert sets (0% hit rate) until EMA drops below 0.35.
        // 0.5 * 0.9^4 = 0.32805 < 0.35, so 4 misses must trigger adaptive pause.
        for step in 1..=4 {
            let base = step * 10;
            let hit = ctrl
                .record_actual_routing(1, &[base, base + 1, base + 2, base + 3])
                .expect("miss routing")
                .expect("has prior");
            assert_eq!(hit, 0.0);
        }

        let stats = ctrl.layer_stats(1).expect("stats");
        assert!(
            stats.ema_hit_rate < DEFAULT_MIN_HIT_RATE,
            "expected ema {} < {}",
            stats.ema_hit_rate,
            DEFAULT_MIN_HIT_RATE
        );
        assert!(
            matches!(stats.gate, LayerGateState::Paused { .. }),
            "layer 1 must pause once hit-rate EMA drops below 0.35"
        );

        // Planning for layer 0 -> layer 1 must return Ok(None) while paused (zero wasted bandwidth).
        let plan = ctrl
            .plan_next_layer_prefetch(0, None, 1_048_576, None)
            .expect("planning succeeds");
        assert!(
            plan.is_none(),
            "paused layer must not emit speculative prefetch"
        );
    }

    #[test]
    fn periodic_reprobe_recovers_layer_when_locality_returns() {
        let probe_interval = 4;
        let mut ctrl = enabled_controller(4, probe_interval);

        // Drive layer 1 into Paused state.
        ctrl.record_actual_routing(1, &[0, 1, 2, 3]).expect("seed");
        for step in 1..=5 {
            let base = step * 10;
            ctrl.record_actual_routing(1, &[base, base + 1, base + 2, base + 3])
                .expect("miss");
        }
        assert!(matches!(
            ctrl.layer_stats(1).expect("stats").gate,
            LayerGateState::Paused { .. }
        ));

        // First `probe_interval - 1` plans are skipped (no bandwidth wasted).
        for skip in 0..(probe_interval - 1) {
            let plan = ctrl
                .plan_next_layer_prefetch(0, None, 1_048_576, None)
                .expect("plan");
            assert!(plan.is_none(), "skip {skip} should remain paused");
        }

        // The `probe_interval`-th plan emits a periodic probe.
        let probe1 = ctrl
            .plan_next_layer_prefetch(0, None, 1_048_576, None)
            .expect("probe plan")
            .expect("probe should fire at probe_interval");
        assert!(probe1.is_probe);
        assert_eq!(ctrl.layer_stats(1).expect("stats").probe_count, 1);

        // If the probe still misses (0% hit), the layer remains Paused.
        ctrl.record_actual_routing(1, &[100, 101, 102, 103])
            .expect("probe miss");
        assert!(
            matches!(
                ctrl.layer_stats(1).expect("stats").gate,
                LayerGateState::Paused { .. }
            ),
            "layer must stay paused after a failed probe"
        );

        // Wait another `probe_interval` steps for the next probe.
        for _ in 0..(probe_interval - 1) {
            assert!(
                ctrl.plan_next_layer_prefetch(0, None, 1_048_576, None)
                    .expect("plan")
                    .is_none()
            );
        }
        let probe2 = ctrl
            .plan_next_layer_prefetch(0, None, 1_048_576, None)
            .expect("probe2 plan")
            .expect("second probe should fire");
        assert!(probe2.is_probe);
        assert_eq!(ctrl.layer_stats(1).expect("stats").probe_count, 2);

        // Locality returns: the actual routed experts match the predicted experts (100% hit).
        let hit = ctrl
            .record_actual_routing(1, &[100, 101, 102, 103])
            .expect("probe hit")
            .expect("has prior");
        assert!((hit - 1.0).abs() < 1e-12);
        assert_eq!(
            ctrl.layer_stats(1).expect("stats").gate,
            LayerGateState::Active,
            "layer must re-enable after a successful probe"
        );

        // Subsequent normal plans succeed without probe flag.
        let normal = ctrl
            .plan_next_layer_prefetch(0, None, 1_048_576, None)
            .expect("normal plan")
            .expect("recovered layer emits normal plan");
        assert!(!normal.is_probe);
    }

    #[test]
    fn l2_budget_cap_enforces_12_mib_default_and_custom_limits() {
        let mut ctrl = enabled_controller(4, 32);
        let predicted = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        // 2 MiB per expert -> 10 experts would be 20 MiB, must cap to 6 experts (12 MiB).
        let bpe = 2 * 1024 * 1024;
        let plan = ctrl
            .plan_next_layer_prefetch(0, Some(&predicted), bpe, None)
            .expect("valid plan")
            .expect("plan emitted");

        assert_eq!(plan.source_layer, 0);
        assert_eq!(plan.target_layer, 1);
        assert_eq!(plan.l2_budget_bytes, DEFAULT_CROSS_LAYER_L2_BUDGET_BYTES);
        assert_eq!(plan.expert_ids, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(plan.total_bytes, 12 * 1024 * 1024);
        assert!(plan.total_bytes <= DEFAULT_CROSS_LAYER_L2_BUDGET_BYTES);

        // Custom tighter budget (5 MiB) caps to 2 experts (4 MiB).
        let tight = ctrl
            .plan_next_layer_prefetch(0, Some(&predicted), bpe, Some(5 * 1024 * 1024))
            .expect("valid tight plan")
            .expect("tight plan emitted");
        assert_eq!(tight.expert_ids, vec![0, 1]);
        assert_eq!(tight.total_bytes, 4 * 1024 * 1024);

        // If a single expert exceeds the L2 budget, return Ok(None) rather than evicting L2.
        let oversized = ctrl
            .plan_next_layer_prefetch(0, Some(&predicted), 16 * 1024 * 1024, None)
            .expect("oversized expert safely skipped");
        assert!(oversized.is_none());

        // Final layer has no `l+1`, so planning returns Ok(None).
        let last_layer = ctrl
            .plan_next_layer_prefetch(3, Some(&predicted), bpe, None)
            .expect("final layer is a clean no-op");
        assert!(last_layer.is_none());
    }

    #[test]
    fn send_and_sync_compile_time_assertion() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CrossLayerPrefetchMode>();
        assert_send_sync::<CrossLayerPrefetchError>();
        assert_send_sync::<CrossLayerPrefetchConfig>();
        assert_send_sync::<LayerGateState>();
        assert_send_sync::<LayerPrefetchStats>();
        assert_send_sync::<CrossLayerPrefetchPlan>();
        assert_send_sync::<CrossLayerPrefetchTargets>();
        assert_send_sync::<CrossLayerPrefetchToken>();
        assert_send_sync::<CrossLayerPrefetchController>();
    }

    #[test]
    fn try_launch_and_join_on_mock_gpu_backend() {
        let gpu = MockGpuBackend::new();
        let targets = CrossLayerPrefetchTargets {
            gate_ptrs: DevicePtr(0x1000),
            up_ptrs: DevicePtr(0x2000),
            down_ptrs: DevicePtr(0x3000),
            expert_ids_dev: DevicePtr(0x4000),
            gate_up_bytes: 512 * 1024,
            down_bytes: 512 * 1024,
        };

        // Disabled controller is a zero-overhead no-op.
        let mut disabled = CrossLayerPrefetchController::try_new(CrossLayerPrefetchConfig {
            num_layers: 4,
            ..CrossLayerPrefetchConfig::default()
        })
        .expect("valid disabled config");
        let no_tok = disabled
            .try_launch_cross_layer_prefetch(&gpu, 0, Some(&[0, 1, 2, 3]), targets, 0)
            .expect("disabled launch cannot fail");
        assert!(no_tok.is_none());

        // Enabled controller launches on the async side-stream and joins cleanly.
        let mut enabled = enabled_controller(4, 32);
        let tok = enabled
            .try_launch_cross_layer_prefetch(&gpu, 0, Some(&[0, 1, 2, 3]), targets, 0)
            .expect("enabled launch succeeds");
        assert!(tok.is_some());
        join_cross_layer_prefetch(&gpu, tok, 0).expect("join succeeds");
    }
}
