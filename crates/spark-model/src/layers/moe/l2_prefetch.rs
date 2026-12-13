// SPDX-License-Identifier: AGPL-3.0-only

//! Safe host-side planner and dispatch wrapper for Blackwell (`sm_121a`/`sm_120a`)
//! speculative TMA / L2 MoE expert weight prefetching (`tma_moe_l2_prefetch.cu`).
//! Opt-in via `ATLAS_MOE_L2_PREFETCH=1` (default OFF, fail-closed on invalid values).

use std::fmt;
use std::sync::{Once, OnceLock};

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// Opt-in environment variable enabling speculative MoE L2 expert prefetching (`"1"`).
pub const ATLAS_MOE_L2_PREFETCH_ENV: &str = "ATLAS_MOE_L2_PREFETCH";
/// CUDA kernel module name for `tma_moe_l2_prefetch.cu`.
pub const TMA_MOE_L2_PREFETCH_MODULE: &str = "tma_moe_l2_prefetch";
/// Generic contiguous-table L2 prefetch kernel symbol.
pub const KERNEL_PREFETCH_EXPERTS_U8: &str = "moe_l2_prefetch_experts_u8";
/// Specialized QTIP `(w13_q, w13_rs, w2_q, w2_rs)` L2 prefetch kernel symbol.
pub const KERNEL_PREFETCH_QTIP_EXPERTS: &str = "moe_l2_prefetch_qtip_experts";
/// Pointer-table NVFP4/FP8 `(gate_ptrs, up_ptrs, down_ptrs)` L2 prefetch kernel symbol.
pub const KERNEL_PREFETCH_EXPERT_PTRS: &str = "moe_l2_prefetch_expert_ptrs";
/// Deduplicated worklist down-projection L2 prefetch kernel symbol.
pub const KERNEL_PREFETCH_WORKLIST_DOWN_PTRS: &str = "moe_l2_prefetch_worklist_down_ptrs";
/// Default threads per block (4 warps) matching `__launch_bounds__(128, 4)`.
pub const DEFAULT_PREFETCH_BLOCK_THREADS: u32 = 128;

/// L2 capacity budget (16 MiB out of GB10's 24 MiB L2) for async `down_proj` prefetching,
/// leaving ~8 MiB untouched for concurrent `gate_up` weights, scales, and activations.
pub const L2_DOWN_PREFETCH_BUDGET_BYTES: u32 = 16 * 1024 * 1024;

const TMA_CHUNK_BYTES: u32 = 65_536;
const MAX_BLOCKS_PER_EXPERT: u32 = 4;

/// Runtime activation state for speculative MoE L2 prefetching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PrefetchMode {
    /// Disabled (default): prefetch calls are zero-overhead no-ops.
    #[default]
    Disabled,
    /// Enabled (`ATLAS_MOE_L2_PREFETCH=1`): validates bounds and emits launch plans.
    Enabled,
}

impl PrefetchMode {
    /// Reads [`ATLAS_MOE_L2_PREFETCH_ENV`], failing closed to [`Self::Disabled`] on invalid values.
    #[must_use]
    pub fn from_env() -> Self {
        let raw = std::env::var(ATLAS_MOE_L2_PREFETCH_ENV).ok();
        parse_prefetch_env_value(raw.as_deref()).unwrap_or(Self::Disabled)
    }

    /// Returns `true` if prefetching is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Errors returned when validating MoE L2 prefetch configurations or table bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum L2PrefetchError {
    /// Unrecognized value for `ATLAS_MOE_L2_PREFETCH` (only `"0"` and `"1"` are valid).
    InvalidEnvValue(String),
    /// A required dimension (`num_experts`, `top_k`, `bytes_per_expert`, or stride) is invalid.
    InvalidDimension(&'static str),
    /// `top_k` exceeds `num_experts`: `(top_k, num_experts)`.
    TopKExceedsExperts(u32, u32),
    /// `bytes_per_expert` exceeds `expert_stride_bytes`: `(bytes_per_expert, stride)`.
    PayloadExceedsStride(u32, u64),
    /// Expert table footprint exceeds `total_table_bytes`: `(required_bytes, total_table_bytes)`.
    TableOutOfBounds(u64, u64),
    /// Byte size calculation overflowed `u64`.
    SizeOverflow,
    /// Predicted expert ID is outside `[0, num_experts)`: `(expert_id, num_experts)`.
    ExpertIdOutOfRange(i32, u32),
    /// Length of `expert_ids` slice does not match `top_k`: `(provided, expected_top_k)`.
    ExpertIdCountMismatch(usize, u32),
}

impl fmt::Display for L2PrefetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEnvValue(v) => write!(f, "invalid {ATLAS_MOE_L2_PREFETCH_ENV}='{v}'"),
            Self::InvalidDimension(m) => write!(f, "invalid L2 prefetch dimension: {m}"),
            Self::TopKExceedsExperts(k, e) => write!(f, "top_k ({k}) exceeds num_experts ({e})"),
            Self::PayloadExceedsStride(b, s) => {
                write!(f, "bytes_per_expert ({b}) exceeds stride ({s})")
            }
            Self::TableOutOfBounds(r, t) => write!(f, "table requires {r} B > allocation {t} B"),
            Self::SizeOverflow => write!(f, "expert table byte size overflowed u64"),
            Self::ExpertIdOutOfRange(id, e) => write!(f, "expert_id {id} out of range [0, {e})"),
            Self::ExpertIdCountMismatch(n, k) => write!(f, "provided {n} expert IDs, expected {k}"),
        }
    }
}

impl std::error::Error for L2PrefetchError {}

/// Strictly parses an optional `ATLAS_MOE_L2_PREFETCH` value (`None`/`"0"` -> off, `"1"` -> on).
///
/// # Errors
/// Returns [`L2PrefetchError::InvalidEnvValue`] for any string other than `"0"` or `"1"`.
pub fn parse_prefetch_env_value(raw: Option<&str>) -> Result<PrefetchMode, L2PrefetchError> {
    match raw {
        None | Some("0") => Ok(PrefetchMode::Disabled),
        Some("1") => Ok(PrefetchMode::Enabled),
        Some(other) => Err(L2PrefetchError::InvalidEnvValue(other.to_owned())),
    }
}

/// Geometry of a contiguous `[num_experts, expert_stride_bytes]` expert weight table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertTableSpec {
    /// Total routed experts in the table.
    pub num_experts: u32,
    /// Byte stride between consecutive experts.
    pub expert_stride_bytes: u64,
    /// Active payload bytes to prefetch per expert (`<= expert_stride_bytes`).
    pub bytes_per_expert: u32,
    /// Total backing allocation size in bytes.
    pub total_table_bytes: u64,
}

/// Validated launch configuration for `moe_l2_prefetch_experts_u8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[must_use]
pub struct PrefetchPlan {
    /// Grid dimensions `(blocks_per_expert, top_k, 1)`.
    pub grid: [u32; 3],
    /// Block dimensions `(128, 1, 1)`.
    pub block: [u32; 3],
    /// Byte stride between consecutive experts.
    pub expert_stride_bytes: u64,
    /// Active payload bytes prefetched per expert.
    pub bytes_per_expert: u32,
    /// Active expert count.
    pub top_k: u32,
    /// Combined active bytes targeted for L2 residency (`top_k * bytes_per_expert`).
    pub total_active_bytes: u64,
}

/// Validated launch configuration for `moe_l2_prefetch_qtip_experts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[must_use]
pub struct QtipPrefetchPlan {
    /// Grid dimensions `(blocks_per_expert, top_k, 1)`.
    pub grid: [u32; 3],
    /// Block dimensions `(128, 1, 1)`.
    pub block: [u32; 3],
    /// Validated `w13_q`, `w13_rs`, `w2_q`, `w2_rs` table specifications.
    pub tables: [ExpertTableSpec; 4],
    /// Active expert count.
    pub top_k: u32,
    /// Combined active bytes across all four QTIP tables for `top_k` experts.
    pub total_active_bytes: u64,
}

/// Validates that prefetching `top_k` experts from `table` stays within `table.total_table_bytes`
/// and optionally verifies every host-side `expert_id` is in `[0, num_experts)`.
///
/// # Errors
/// Returns [`L2PrefetchError`] on zero dimensions, `top_k > num_experts`, payload exceeding
/// stride, allocation overflow/underflow, or out-of-range expert IDs.
pub fn validate_prefetch_bounds(
    table: ExpertTableSpec,
    top_k: u32,
    expert_ids: Option<&[i32]>,
) -> Result<(), L2PrefetchError> {
    if table.num_experts == 0
        || top_k == 0
        || table.bytes_per_expert == 0
        || table.expert_stride_bytes == 0
    {
        return Err(L2PrefetchError::InvalidDimension(
            "num_experts, top_k, bytes_per_expert, and stride must be > 0",
        ));
    }
    if top_k > table.num_experts {
        return Err(L2PrefetchError::TopKExceedsExperts(
            top_k,
            table.num_experts,
        ));
    }
    if u64::from(table.bytes_per_expert) > table.expert_stride_bytes {
        return Err(L2PrefetchError::PayloadExceedsStride(
            table.bytes_per_expert,
            table.expert_stride_bytes,
        ));
    }
    let required_bytes = u64::from(table.num_experts)
        .checked_mul(table.expert_stride_bytes)
        .ok_or(L2PrefetchError::SizeOverflow)?;
    if required_bytes > table.total_table_bytes {
        return Err(L2PrefetchError::TableOutOfBounds(
            required_bytes,
            table.total_table_bytes,
        ));
    }
    if let Some(ids) = expert_ids {
        if ids.len() != top_k as usize {
            return Err(L2PrefetchError::ExpertIdCountMismatch(ids.len(), top_k));
        }
        let limit = i64::from(table.num_experts);
        for &expert_id in ids {
            if expert_id < 0 || i64::from(expert_id) >= limit {
                return Err(L2PrefetchError::ExpertIdOutOfRange(
                    expert_id,
                    table.num_experts,
                ));
            }
        }
    }
    Ok(())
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

/// Safe, zero-overhead-when-disabled controller for speculative MoE L2 prefetching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeL2Prefetcher {
    mode: PrefetchMode,
}

impl MoeL2Prefetcher {
    /// Creates a prefetcher from [`ATLAS_MOE_L2_PREFETCH_ENV`] (default OFF, fail-closed).
    #[must_use]
    pub fn from_env() -> Self {
        Self {
            mode: PrefetchMode::from_env(),
        }
    }

    /// Creates a prefetcher with an explicit [`PrefetchMode`].
    #[must_use]
    pub const fn new(mode: PrefetchMode) -> Self {
        Self { mode }
    }

    /// Returns the active [`PrefetchMode`].
    #[must_use]
    pub const fn mode(self) -> PrefetchMode {
        self.mode
    }

    /// Returns `true` when prefetching is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.mode.is_enabled()
    }

    /// Builds a validated [`PrefetchPlan`], or `Ok(None)` immediately when disabled.
    ///
    /// # Errors
    /// Returns [`L2PrefetchError`] if enabled and [`validate_prefetch_bounds`] fails.
    pub fn plan_table(
        self,
        table: ExpertTableSpec,
        top_k: u32,
        expert_ids: Option<&[i32]>,
    ) -> Result<Option<PrefetchPlan>, L2PrefetchError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        validate_prefetch_bounds(table, top_k, expert_ids)?;
        let total_active_bytes = u64::from(top_k)
            .checked_mul(u64::from(table.bytes_per_expert))
            .ok_or(L2PrefetchError::SizeOverflow)?;
        Ok(Some(PrefetchPlan {
            grid: [blocks_for_bytes(table.bytes_per_expert), top_k, 1],
            block: [DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1],
            expert_stride_bytes: table.expert_stride_bytes,
            bytes_per_expert: table.bytes_per_expert,
            top_k,
            total_active_bytes,
        }))
    }

    /// Builds a validated [`QtipPrefetchPlan`] across `[w13_q, w13_rs, w2_q, w2_rs]`, or
    /// `Ok(None)` immediately when disabled.
    ///
    /// # Errors
    /// Returns [`L2PrefetchError`] if enabled and any table fails validation or disagrees on
    /// `num_experts`.
    pub fn plan_qtip(
        self,
        tables: [ExpertTableSpec; 4],
        top_k: u32,
        expert_ids: Option<&[i32]>,
    ) -> Result<Option<QtipPrefetchPlan>, L2PrefetchError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let n = tables[0].num_experts;
        if tables.iter().any(|t| t.num_experts != n) {
            return Err(L2PrefetchError::InvalidDimension(
                "QTIP tables must share identical num_experts",
            ));
        }
        validate_prefetch_bounds(tables[0], top_k, expert_ids)?;
        for &t in &tables[1..] {
            validate_prefetch_bounds(t, top_k, None)?;
        }
        let mut per_expert = 0u64;
        let mut max_bytes = 0u32;
        for t in tables {
            per_expert = per_expert
                .checked_add(u64::from(t.bytes_per_expert))
                .ok_or(L2PrefetchError::SizeOverflow)?;
            max_bytes = max_bytes.max(t.bytes_per_expert);
        }
        let total_active_bytes = u64::from(top_k)
            .checked_mul(per_expert)
            .ok_or(L2PrefetchError::SizeOverflow)?;
        Ok(Some(QtipPrefetchPlan {
            grid: [blocks_for_bytes(max_bytes), top_k, 1],
            block: [DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1],
            tables,
            top_k,
            total_active_bytes,
        }))
    }

    /// Plans a single-table prefetch and invokes `launch` only when enabled and valid.
    ///
    /// # Errors
    /// Returns [`L2PrefetchError`] if bounds validation fails when enabled.
    pub fn dispatch_table_with<F>(
        self,
        table: ExpertTableSpec,
        top_k: u32,
        expert_ids: Option<&[i32]>,
        launch: F,
    ) -> Result<bool, L2PrefetchError>
    where
        F: FnOnce(PrefetchPlan),
    {
        let Some(plan) = self.plan_table(table, top_k, expert_ids)? else {
            return Ok(false);
        };
        launch(plan);
        Ok(true)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MoeL2Prefetcher>();
    assert_send_sync::<PrefetchPlan>();
    assert_send_sync::<QtipPrefetchPlan>();
    assert_send_sync::<L2PrefetchError>();
};

/// Cached process-wide check for `ATLAS_MOE_L2_PREFETCH=1` (zero overhead when off).
#[inline]
#[must_use]
pub fn env_enabled_cached() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| PrefetchMode::from_env().is_enabled())
}

fn kernel_expert_ptrs(gpu: &dyn GpuBackend) -> Option<KernelHandle> {
    static K: OnceLock<Option<KernelHandle>> = OnceLock::new();
    *K.get_or_init(|| {
        gpu.kernel(TMA_MOE_L2_PREFETCH_MODULE, KERNEL_PREFETCH_EXPERT_PTRS)
            .ok()
    })
}

fn kernel_qtip_experts(gpu: &dyn GpuBackend) -> Option<KernelHandle> {
    static K: OnceLock<Option<KernelHandle>> = OnceLock::new();
    *K.get_or_init(|| {
        gpu.kernel(TMA_MOE_L2_PREFETCH_MODULE, KERNEL_PREFETCH_QTIP_EXPERTS)
            .ok()
    })
}

fn kernel_worklist_down_ptrs(gpu: &dyn GpuBackend) -> Option<KernelHandle> {
    static K: OnceLock<Option<KernelHandle>> = OnceLock::new();
    *K.get_or_init(|| {
        gpu.kernel(
            TMA_MOE_L2_PREFETCH_MODULE,
            KERNEL_PREFETCH_WORKLIST_DOWN_PTRS,
        )
        .ok()
    })
}

#[derive(Clone, Copy)]
struct AsyncPrefetchStream {
    stream: u64,
    fork_ev: u64,
    join_ev: u64,
}

fn async_prefetch_stream(gpu: &dyn GpuBackend) -> Option<AsyncPrefetchStream> {
    static S: OnceLock<Option<AsyncPrefetchStream>> = OnceLock::new();
    *S.get_or_init(|| {
        let stream = gpu.create_stream().ok()?;
        let fork_ev = gpu.create_event().ok()?;
        let join_ev = gpu.create_event().ok()?;
        Some(AsyncPrefetchStream {
            stream,
            fork_ev,
            join_ev,
        })
    })
}

/// Token returned by `begin_async_*_down_prefetch`; must be joined before `silu_down`.
#[derive(Clone, Copy, Debug)]
pub struct AsyncDownPrefetchToken {
    prefetch_stream: u64,
    join_ev: u64,
}

/// Forks onto the dedicated async prefetch stream and prefetches ONLY `down_ptrs`
/// for `total_picks` experts (capped to [`L2_DOWN_PREFETCH_BUDGET_BYTES`]) while
/// `gate_up` computes concurrently on `main_stream`.
///
/// Safe inside CUDA graph capture (creates a parallel DAG branch joined by
/// [`join_async_down_prefetch`]). Zero-overhead no-op (`Ok(None)`) when disabled.
pub fn begin_async_down_prefetch_ptrs(
    gpu: &dyn GpuBackend,
    down_ptrs: DevicePtr,
    expert_ids: DevicePtr,
    down_bytes: u32,
    total_picks: u32,
    main_stream: u64,
) -> Result<Option<AsyncDownPrefetchToken>> {
    if !env_enabled_cached()
        || total_picks == 0
        || down_bytes == 0
        || down_ptrs.is_null()
        || expert_ids.is_null()
    {
        return Ok(None);
    }
    let (Some(k), Some(ps)) = (kernel_expert_ptrs(gpu), async_prefetch_stream(gpu)) else {
        return Ok(None);
    };
    let budget_experts = (L2_DOWN_PREFETCH_BUDGET_BYTES / down_bytes).max(1);
    let capped_picks = total_picks.min(budget_experts);
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "ENGAGED {ATLAS_MOE_L2_PREFETCH_ENV}=1: async side-stream down_proj TMA L2 prefetch (down={down_bytes}B, picks={capped_picks}/{total_picks}, budget=16MiB)"
        );
    });
    gpu.record_event(ps.fork_ev, main_stream)?;
    gpu.stream_wait_event(ps.stream, ps.fork_ev)?;
    KernelLaunch::new(gpu, k)
        .grid([blocks_for_bytes(down_bytes), capped_picks.min(32), 1])
        .block([DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1])
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(down_ptrs)
        .arg_ptr(expert_ids)
        .arg_u32(0)
        .arg_u32(down_bytes)
        .arg_u32(capped_picks)
        .launch(ps.stream)?;
    Ok(Some(AsyncDownPrefetchToken {
        prefetch_stream: ps.stream,
        join_ev: ps.join_ev,
    }))
}

/// Forks onto the dedicated async prefetch stream and prefetches ONLY deduplicated
/// `down_ptrs` from `unique_first_slot[0..max_worklist_ctas]` (capped to
/// [`L2_DOWN_PREFETCH_BUDGET_BYTES`]) while worklist `gate_up` runs on `main_stream`.
///
/// Safe inside CUDA graph capture; join via [`join_async_down_prefetch`] before `silu_down`.
#[allow(clippy::too_many_arguments)]
pub fn begin_async_worklist_down_prefetch(
    gpu: &dyn GpuBackend,
    down_ptrs: DevicePtr,
    expert_ids: DevicePtr,
    unique_first_slot: DevicePtr,
    max_worklist_ctas: u32,
    down_bytes: u32,
    main_stream: u64,
) -> Result<Option<AsyncDownPrefetchToken>> {
    if !env_enabled_cached()
        || max_worklist_ctas == 0
        || down_bytes == 0
        || down_ptrs.is_null()
        || expert_ids.is_null()
        || unique_first_slot.is_null()
    {
        return Ok(None);
    }
    let (Some(k), Some(ps)) = (kernel_worklist_down_ptrs(gpu), async_prefetch_stream(gpu)) else {
        return Ok(None);
    };
    let max_unique = (L2_DOWN_PREFETCH_BUDGET_BYTES / down_bytes).max(1);
    let grid_y = max_worklist_ctas.min(max_unique).min(32);
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "ENGAGED {ATLAS_MOE_L2_PREFETCH_ENV}=1: async side-stream worklist down_proj TMA L2 prefetch (down={down_bytes}B, max_unique={max_unique}, ctas={max_worklist_ctas}, budget=16MiB)"
        );
    });
    gpu.record_event(ps.fork_ev, main_stream)?;
    gpu.stream_wait_event(ps.stream, ps.fork_ev)?;
    KernelLaunch::new(gpu, k)
        .grid([blocks_for_bytes(down_bytes), grid_y, 1])
        .block([DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1])
        .arg_ptr(down_ptrs)
        .arg_ptr(expert_ids)
        .arg_ptr(unique_first_slot)
        .arg_u32(max_worklist_ctas)
        .arg_u32(down_bytes)
        .arg_u32(max_unique)
        .launch(ps.stream)?;
    Ok(Some(AsyncDownPrefetchToken {
        prefetch_stream: ps.stream,
        join_ev: ps.join_ev,
    }))
}

/// Joins an in-flight async `down_proj` prefetch branch back onto `main_stream`.
#[inline]
pub fn join_async_down_prefetch(
    gpu: &dyn GpuBackend,
    token: Option<AsyncDownPrefetchToken>,
    main_stream: u64,
) -> Result<()> {
    let Some(t) = token else {
        return Ok(());
    };
    gpu.record_event(t.join_ev, t.prefetch_stream)?;
    gpu.stream_wait_event(main_stream, t.join_ev)
}

/// Launches `moe_l2_prefetch_expert_ptrs` when `ATLAS_MOE_L2_PREFETCH=1`.
///
/// No-op (`Ok(false)`) when disabled or when `total_picks == 0` or the kernel is unavailable.
#[allow(clippy::too_many_arguments)]
pub fn try_prefetch_expert_ptrs(
    gpu: &dyn GpuBackend,
    gate_ptrs: DevicePtr,
    up_ptrs: DevicePtr,
    down_ptrs: DevicePtr,
    expert_ids: DevicePtr,
    gate_up_bytes: u32,
    down_bytes: u32,
    total_picks: u32,
    stream: u64,
) -> Result<bool> {
    if !env_enabled_cached() || total_picks == 0 || expert_ids.is_null() {
        return Ok(false);
    }
    let Some(k) = kernel_expert_ptrs(gpu) else {
        return Ok(false);
    };
    let max_bytes = gate_up_bytes.max(down_bytes);
    if max_bytes == 0 {
        return Ok(false);
    }
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "ENGAGED {ATLAS_MOE_L2_PREFETCH_ENV}=1: TMA L2 prefetch ({KERNEL_PREFETCH_EXPERT_PTRS}, gate_up={gate_up_bytes}B, down={down_bytes}B, picks={total_picks})"
        );
    });
    let grid_y = total_picks.min(64);
    KernelLaunch::new(gpu, k)
        .grid([blocks_for_bytes(max_bytes), grid_y, 1])
        .block([DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1])
        .arg_ptr(gate_ptrs)
        .arg_ptr(up_ptrs)
        .arg_ptr(down_ptrs)
        .arg_ptr(expert_ids)
        .arg_u32(gate_up_bytes)
        .arg_u32(down_bytes)
        .arg_u32(total_picks)
        .launch(stream)?;
    Ok(true)
}

/// Launches `moe_l2_prefetch_qtip_experts` when `ATLAS_MOE_L2_PREFETCH=1`.
///
/// No-op (`Ok(false)`) when disabled or when `total_picks == 0` or the kernel is unavailable.
#[allow(clippy::too_many_arguments)]
pub fn try_prefetch_qtip_experts(
    gpu: &dyn GpuBackend,
    w13_q: DevicePtr,
    w13_rs: DevicePtr,
    w2_q: DevicePtr,
    w2_rs: DevicePtr,
    expert_ids: DevicePtr,
    w13_q_stride_bytes: u64,
    w13_q_bytes: u32,
    w13_rs_stride_bytes: u64,
    w13_rs_bytes: u32,
    w2_q_stride_bytes: u64,
    w2_q_bytes: u32,
    w2_rs_stride_bytes: u64,
    w2_rs_bytes: u32,
    total_picks: u32,
    stream: u64,
) -> Result<bool> {
    if !env_enabled_cached() || total_picks == 0 || expert_ids.is_null() {
        return Ok(false);
    }
    let Some(k) = kernel_qtip_experts(gpu) else {
        return Ok(false);
    };
    let max_bytes = w13_q_bytes
        .max(w13_rs_bytes)
        .max(w2_q_bytes)
        .max(w2_rs_bytes);
    if max_bytes == 0 {
        return Ok(false);
    }
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "ENGAGED {ATLAS_MOE_L2_PREFETCH_ENV}=1: TMA L2 prefetch ({KERNEL_PREFETCH_QTIP_EXPERTS}, w13_q={w13_q_bytes}B, w2_q={w2_q_bytes}B, picks={total_picks})"
        );
    });
    let grid_y = total_picks.min(64);
    KernelLaunch::new(gpu, k)
        .grid([blocks_for_bytes(max_bytes), grid_y, 1])
        .block([DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1])
        .arg_ptr(w13_q)
        .arg_ptr(w13_rs)
        .arg_ptr(w2_q)
        .arg_ptr(w2_rs)
        .arg_ptr(expert_ids)
        .arg_u64(w13_q_stride_bytes)
        .arg_u32(w13_q_bytes)
        .arg_u64(w13_rs_stride_bytes)
        .arg_u32(w13_rs_bytes)
        .arg_u64(w2_q_stride_bytes)
        .arg_u32(w2_q_bytes)
        .arg_u64(w2_rs_stride_bytes)
        .arg_u32(w2_rs_bytes)
        .arg_u32(total_picks)
        .launch(stream)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(num_experts: u32, bpe: u32) -> ExpertTableSpec {
        ExpertTableSpec {
            num_experts,
            expert_stride_bytes: u64::from(bpe),
            bytes_per_expert: bpe,
            total_table_bytes: u64::from(num_experts) * u64::from(bpe),
        }
    }

    #[test]
    fn env_parsing_is_opt_in_and_fail_closed() {
        assert_eq!(parse_prefetch_env_value(None), Ok(PrefetchMode::Disabled));
        assert_eq!(
            parse_prefetch_env_value(Some("0")),
            Ok(PrefetchMode::Disabled)
        );
        assert_eq!(
            parse_prefetch_env_value(Some("1")),
            Ok(PrefetchMode::Enabled)
        );
        for bad in ["", "true", "on", "yes", "2", "-1", " 1 ", "enabled"] {
            let parsed = parse_prefetch_env_value(Some(bad));
            assert!(matches!(parsed, Err(L2PrefetchError::InvalidEnvValue(_))));
            assert_eq!(
                parsed.unwrap_or(PrefetchMode::Disabled),
                PrefetchMode::Disabled
            );
        }
    }

    #[test]
    fn bounds_validation_rejects_invalid_tables_and_expert_ids() {
        let valid = table(256, 1_277_952);
        let ids = [0, 1, 7, 31, 64, 127, 200, 255];
        assert!(validate_prefetch_bounds(valid, 8, Some(&ids)).is_ok());

        let cases = [
            (
                ExpertTableSpec {
                    num_experts: 0,
                    ..valid
                },
                8,
            ),
            (valid, 0),
            (
                ExpertTableSpec {
                    bytes_per_expert: 0,
                    ..valid
                },
                8,
            ),
            (valid, 257),
            (
                ExpertTableSpec {
                    expert_stride_bytes: 1024,
                    ..valid
                },
                8,
            ),
            (
                ExpertTableSpec {
                    total_table_bytes: valid.total_table_bytes - 1,
                    ..valid
                },
                8,
            ),
            (
                ExpertTableSpec {
                    num_experts: 256,
                    expert_stride_bytes: u64::MAX,
                    bytes_per_expert: 128,
                    total_table_bytes: u64::MAX,
                },
                8,
            ),
        ];
        for (spec, top_k) in cases {
            assert!(validate_prefetch_bounds(spec, top_k, None).is_err());
        }
        assert_eq!(
            validate_prefetch_bounds(valid, 8, Some(&[0, 1, 2])),
            Err(L2PrefetchError::ExpertIdCountMismatch(3, 8))
        );
        assert_eq!(
            validate_prefetch_bounds(valid, 2, Some(&[0, 256])),
            Err(L2PrefetchError::ExpertIdOutOfRange(256, 256))
        );
        assert_eq!(
            validate_prefetch_bounds(valid, 2, Some(&[-1, 5])),
            Err(L2PrefetchError::ExpertIdOutOfRange(-1, 256))
        );
    }

    #[test]
    fn disabled_path_is_zero_overhead_and_never_dispatches() {
        let prefetcher = MoeL2Prefetcher::default();
        assert!(!prefetcher.is_enabled());
        let bogus = table(0, 0);
        assert_eq!(prefetcher.plan_table(bogus, 0, None), Ok(None));
        assert_eq!(prefetcher.plan_qtip([bogus; 4], 0, None), Ok(None));
        let mut launched = false;
        let ran = prefetcher
            .dispatch_table_with(bogus, 0, None, |_| launched = true)
            .expect("disabled dispatch cannot fail");
        assert!(!ran && !launched);
    }

    #[test]
    fn enabled_plans_match_qwen4_and_flash_next_geometries() {
        let prefetcher = MoeL2Prefetcher::new(PrefetchMode::Enabled);
        let qtip_tables = [
            table(256, 786_432),
            table(256, 65_536),
            table(256, 393_216),
            table(256, 32_768),
        ];
        let ids = [0, 3, 7, 15, 31, 63, 127, 255];
        let qtip = prefetcher
            .plan_qtip(qtip_tables, 8, Some(&ids))
            .expect("valid Qwen4 QTIP plan")
            .expect("enabled prefetcher returns Some");
        assert_eq!(qtip.grid[1], 8);
        assert_eq!(qtip.block, [DEFAULT_PREFETCH_BLOCK_THREADS, 1, 1]);
        assert_eq!(qtip.total_active_bytes, 8 * 1_277_952);

        let flash_next = table(512, 1_996_800);
        let mut seen = None;
        let dispatched = prefetcher
            .dispatch_table_with(flash_next, 10, None, |p| seen = Some(p))
            .expect("valid Flash-Next dispatch");
        assert!(dispatched);
        let plan = seen.expect("callback invoked");
        assert_eq!(plan.grid[1], 10);
        assert_eq!(plan.total_active_bytes, 10 * 1_996_800);
    }
}
