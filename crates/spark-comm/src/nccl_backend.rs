// SPDX-License-Identifier: AGPL-3.0-only

//! NCCL-based communication backend for expert parallelism.
//!
//! Uses TCP bootstrap: rank 0 generates a unique ID and sends it to
//! all other ranks via a TCP listener. Then all ranks call
//! `ncclCommInitRankConfig` (non-blocking with bounded async-error poll,
//! falling back to `ncclCommInitRank` only on `NcclConfig` ABI mismatch)
//! with the shared ID.
//!
//! Optimizations for 2-rank EP with small messages (4 KB):
//! - Pre-registers buffers with NCCL (`ncclCommRegister`) to cache IB memory registration
//! - Uses paired `ncclSend`/`ncclRecv` + local BF16 add instead of `ncclAllReduce`
//!
//! Health monitoring and recovery:
//! - Checks `ncclCommGetAsyncError` after each collective
//! - Detects broadcast timeouts (`>=30s` on root rank) via stream sync + wall-clock check
//! - Aborts dead communicators via `ncclCommAbort` and reconnects
//!
//! ## Safety contract
//!
//! All `unsafe` blocks in this module carry per-site `// SAFETY:` comments and
//! wrap FFI calls into NCCL (`nccl*`, baseline NCCL 2.24+, `ncclConfig_v22800` /
//! symmetric memory on NCCL 2.28+) or the CUDA Driver API (`cu*`):
//!
//! - **NCCL handles**: `NcclComm` is wrapped in the non-`Copy` [`OwnedNcclComm`]
//!   type stored inside `Mutex<Option<OwnedNcclComm>>`. Every NCCL operation
//!   holds the mutex guard across the full FFI call so the raw handle never
//!   escapes the lock and cannot race with `ncclCommAbort` or `Drop`.
//! - **CUDA buffers** passed to NCCL come from valid device allocations on the
//!   device that owns the comm, with sizes matching the allocation.
//! - **Streams** referenced via `u64` are owned by this backend or the caller
//!   and remain live for the duration of the FFI call.

use anyhow::{Context, Result};
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::nccl::{self, NcclComm, NcclDataType, NcclResult, NcclUniqueId};

static NEXT_NCCL_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

/// Deferred P2P operation queued between `group_start()` and `group_end()` on the
/// calling thread so `ncclGroupStart`..`ncclGroupEnd` executes atomically while
/// holding `self.comm.lock()`.
pub(super) enum PendingNcclP2pOp {
    Send {
        ptr: u64,
        bytes: usize,
        peer: i32,
        stream: u64,
    },
    Recv {
        ptr: u64,
        bytes: usize,
        peer: i32,
        stream: u64,
    },
}

pub(super) struct NcclThreadGroupState {
    pub(super) depth: usize,
    pub(super) ops: Vec<PendingNcclP2pOp>,
}

thread_local! {
    /// Per-thread, per-`NcclBackend`-instance deferred group state.
    pub(super) static NCCL_GROUP_STATE: RefCell<HashMap<u64, NcclThreadGroupState>> =
        RefCell::new(HashMap::new());
}

// CUDA driver API for recv/barrier buffer allocation, async D2D copy, and kernel launch.
// SAFETY: External symbol signatures match the 64-bit CUDA Driver API C ABI in `cuda.h`.
unsafe extern "C" {
    fn cuMemAlloc_v2(dptr: *mut u64, bytesize: usize) -> i32;
    fn cuMemFree_v2(dptr: u64) -> i32;
    fn cuMemcpyDtoDAsync_v2(
        dst_device: u64,
        src_device: u64,
        byte_count: usize,
        h_stream: u64,
    ) -> i32;
    fn cuLaunchKernel(
        f: u64,
        gridDimX: u32,
        gridDimY: u32,
        gridDimZ: u32,
        blockDimX: u32,
        blockDimY: u32,
        blockDimZ: u32,
        sharedMemBytes: u32,
        hStream: u64,
        kernelParams: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
}

/// Enqueue an asynchronous device-to-device copy on `stream`.
///
/// No-op when `bytes == 0` or `dst == src` (in-place buffer).
///
/// # Safety
/// `dst` and `src` must each point to at least `bytes` valid device bytes in
/// the active CUDA context, and `stream` must be `0` or a valid live `CUstream`.
pub(super) unsafe fn memcpy_d2d_async(dst: u64, src: u64, bytes: usize, stream: u64) -> Result<()> {
    if bytes == 0 || dst == src {
        return Ok(());
    }
    // SAFETY: Caller guarantees `dst`, `src`, and `stream` are valid live CUDA
    // device pointers/stream covering at least `bytes` bytes.
    let status = unsafe { cuMemcpyDtoDAsync_v2(dst, src, bytes, stream) };
    if status != 0 {
        anyhow::bail!("cuMemcpyDtoDAsync_v2 failed: status {status}");
    }
    Ok(())
}

/// Maximum recv buffer size (covers hidden_size * max_batch_tokens * 2 bytes).
/// Recv buffer for multi-rank collectives (e.g. 2-rank send/recv all-reduce).
/// Must cover the largest all-reduce payload: prefill chunk output.
/// For 122B (hidden=6144) at max_prefill_tokens=4096:
///   4096 * 6144 * 2 = 48 MB.
/// Allocate 64 MB to cover all models with headroom.
pub(crate) const RECV_BUFFER_SIZE: usize = 64 * 1024 * 1024;

/// Per-rank FP8 E4M3 wire send staging buffer size (`32 MiB`, covering up to `~62 MiB` BF16).
pub(crate) const FP8_SEND_BUFFER_SIZE: usize = RECV_BUFFER_SIZE / 2;

/// Compute the FP8 E4M3 wire receive staging buffer size for `world_size` ranks.
///
/// Allocates `world_size.max(2) * FP8_SEND_BUFFER_SIZE` (`64 MiB` for `TP=2`,
/// `128 MiB` for `TP=4`) so `TP=4` handles up to `~62 MiB` BF16 prefill chunks
/// (e.g. `4096 × 6144 × 2 = 48 MiB`) on the FP8 wire without falling back to BF16.
#[must_use]
pub(crate) const fn fp8_recv_buffer_size(world_size: usize) -> usize {
    let slots = if world_size > 2 { world_size } else { 2 };
    slots * FP8_SEND_BUFFER_SIZE
}

/// Timeout threshold for a single synchronous collective operation.
/// If a broadcast + stream sync takes longer than this, mark the communicator unhealthy.
pub(super) const COLLECTIVE_TIMEOUT_SECS: u64 = 30;

/// Bounded wait timeout for non-blocking `ncclCommInitRankConfig` completion.
pub(super) const COMM_INIT_TIMEOUT_SECS: u64 = 60;

/// Bounded wait timeout for `ncclCommFinalize` during healthy `Drop`.
const COMM_FINALIZE_TIMEOUT_SECS: u64 = 10;

/// Bounded wait timeout for rank 0's initial TCP bootstrap accept loop (matches
/// `receive_id`'s 10-minute large-model loading window).
const BOOTSTRAP_ACCEPT_TIMEOUT_SECS: u64 = 600;

/// Bounded wait timeout for rank 0's reconnect TCP accept loop so `self.comm.lock()`
/// is never held indefinitely if a peer crashes during reconnect.
const RECONNECT_ACCEPT_TIMEOUT_SECS: u64 = 60;

/// Poll interval while waiting on `NcclResult::InProgress` during communicator init or ops.
const COMM_INIT_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1);

/// Poll interval for non-blocking TCP bootstrap accept loops.
const ACCEPT_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(25);

/// Bootstrap wire protocol framing for agreeing topology and feature flags across all ranks.
const BOOTSTRAP_WORKER_MAGIC: [u8; 4] = *b"ANW1";
const BOOTSTRAP_REPLY_MAGIC: [u8; 4] = *b"ANR1";
const BOOTSTRAP_FLAG_FP8_WIRE: u8 = 1 << 0;
const BOOTSTRAP_FLAG_FP8_P2P: u8 = 1 << 1;
const BOOTSTRAP_FLAG_FORCE_P2P: u8 = 1 << 2;
const BOOTSTRAP_FLAG_EXPLICIT_MULTI_HOST: u8 = 1 << 3;

/// Compute the TCP port used for reconnect bootstrap from `master_port`.
///
/// Maps `u16::MAX` (`65535`) to `1024` rather than wrapping to `0` (ephemeral OS port).
#[must_use]
pub(crate) const fn next_reconnect_port(master_port: u16) -> u16 {
    if master_port == u16::MAX {
        1024
    } else {
        master_port + 1
    }
}

/// Validate `(rank, world_size)` bounds before any subtraction or `i32` FFI cast.
pub(crate) fn validate_rank_and_world_size(rank: usize, world_size: usize) -> Result<(i32, i32)> {
    anyhow::ensure!(
        world_size >= 1,
        "NcclBackend: world_size must be >= 1 (got {world_size})"
    );
    let nranks = i32::try_from(world_size)
        .map_err(|_| anyhow::anyhow!("NcclBackend: world_size {world_size} exceeds i32::MAX"))?;
    anyhow::ensure!(
        rank < world_size,
        "NcclBackend: invalid rank {rank} for world_size {world_size}"
    );
    let rank_i32 = i32::try_from(rank)
        .map_err(|_| anyhow::anyhow!("NcclBackend: rank {rank} exceeds i32::MAX"))?;
    Ok((rank_i32, nranks))
}

/// Per-rank local capabilities gathered from environment and `master_addr` prior to bootstrap.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct LocalBootstrapCaps {
    pub(crate) locality: HostLocality,
    pub(crate) override_mode: LocalityOverride,
    pub(crate) p2p_override: P2pAllReduceOverride,
    pub(crate) fp8_wire_enabled: bool,
    pub(crate) fp8_p2p_mode: Fp8P2pWireMode,
}

impl LocalBootstrapCaps {
    #[must_use]
    pub(crate) const fn to_worker_flags(self) -> u8 {
        let mut flags = 0u8;
        if self.fp8_wire_enabled {
            flags |= BOOTSTRAP_FLAG_FP8_WIRE;
        }
        if matches!(self.fp8_p2p_mode, Fp8P2pWireMode::Enabled) {
            flags |= BOOTSTRAP_FLAG_FP8_P2P;
        }
        if matches!(self.p2p_override, P2pAllReduceOverride::ForceP2p) {
            flags |= BOOTSTRAP_FLAG_FORCE_P2P;
        }
        if matches!(
            self.override_mode,
            LocalityOverride::Explicit(HostLocality::MultiHost)
        ) {
            flags |= BOOTSTRAP_FLAG_EXPLICIT_MULTI_HOST;
        }
        flags
    }
}

/// Cluster-wide agreed transport and feature flags broadcast by rank 0 during TCP bootstrap
/// so every rank deterministically executes the exact same NCCL collective path.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct AgreedBootstrapConfig {
    pub(crate) locality: HostLocality,
    pub(crate) p2p_override: P2pAllReduceOverride,
    pub(crate) fp8_wire_enabled: bool,
    pub(crate) fp8_p2p_mode: Fp8P2pWireMode,
}

impl AgreedBootstrapConfig {
    #[must_use]
    pub(crate) fn agree(
        rank0_refined_locality: HostLocality,
        rank0_caps: LocalBootstrapCaps,
        worker_flags: &[u8],
    ) -> Self {
        let any_worker_explicit_multi = worker_flags
            .iter()
            .any(|&f| (f & BOOTSTRAP_FLAG_EXPLICIT_MULTI_HOST) != 0);
        let locality = match rank0_caps.override_mode {
            LocalityOverride::Explicit(explicit) => explicit,
            LocalityOverride::Auto => {
                if any_worker_explicit_multi {
                    HostLocality::MultiHost
                } else {
                    rank0_refined_locality
                }
            }
        };
        let fp8_wire_enabled = rank0_caps.fp8_wire_enabled
            && worker_flags
                .iter()
                .all(|&f| (f & BOOTSTRAP_FLAG_FP8_WIRE) != 0);
        let fp8_p2p_all = matches!(rank0_caps.fp8_p2p_mode, Fp8P2pWireMode::Enabled)
            && worker_flags
                .iter()
                .all(|&f| (f & BOOTSTRAP_FLAG_FP8_P2P) != 0);
        let force_p2p_all = matches!(rank0_caps.p2p_override, P2pAllReduceOverride::ForceP2p)
            && worker_flags
                .iter()
                .all(|&f| (f & BOOTSTRAP_FLAG_FORCE_P2P) != 0);
        Self {
            locality,
            p2p_override: if force_p2p_all {
                P2pAllReduceOverride::ForceP2p
            } else {
                P2pAllReduceOverride::Auto
            },
            fp8_wire_enabled,
            fp8_p2p_mode: if fp8_p2p_all {
                Fp8P2pWireMode::Enabled
            } else {
                Fp8P2pWireMode::Auto
            },
        }
    }

    #[must_use]
    const fn to_wire_bytes(self) -> [u8; 2] {
        let loc_byte = match self.locality {
            HostLocality::SingleHost => 0u8,
            HostLocality::MultiHost => 1u8,
        };
        let mut flags = 0u8;
        if self.fp8_wire_enabled {
            flags |= BOOTSTRAP_FLAG_FP8_WIRE;
        }
        if matches!(self.fp8_p2p_mode, Fp8P2pWireMode::Enabled) {
            flags |= BOOTSTRAP_FLAG_FP8_P2P;
        }
        if matches!(self.p2p_override, P2pAllReduceOverride::ForceP2p) {
            flags |= BOOTSTRAP_FLAG_FORCE_P2P;
        }
        [loc_byte, flags]
    }

    fn from_wire_bytes(loc_byte: u8, flags: u8) -> Result<Self> {
        let locality = match loc_byte {
            0 => HostLocality::SingleHost,
            1 => HostLocality::MultiHost,
            other => anyhow::bail!("invalid NCCL bootstrap locality byte: {other}"),
        };
        Ok(Self {
            locality,
            p2p_override: if (flags & BOOTSTRAP_FLAG_FORCE_P2P) != 0 {
                P2pAllReduceOverride::ForceP2p
            } else {
                P2pAllReduceOverride::Auto
            },
            fp8_wire_enabled: (flags & BOOTSTRAP_FLAG_FP8_WIRE) != 0,
            fp8_p2p_mode: if (flags & BOOTSTRAP_FLAG_FP8_P2P) != 0 {
                Fp8P2pWireMode::Enabled
            } else {
                Fp8P2pWireMode::Auto
            },
        })
    }
}

/// Non-blocking timed `TcpListener::accept` retrying `EINTR` until `deadline`.
fn accept_with_timeout(
    listener: &TcpListener,
    deadline: Instant,
    context: &str,
) -> Result<(TcpStream, SocketAddr)> {
    loop {
        match listener.accept() {
            Ok((stream, addr)) => {
                stream
                    .set_nonblocking(false)
                    .with_context(|| format!("{context}: failed to clear nonblocking on {addr}"))?;
                return Ok((stream, addr));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                let now = Instant::now();
                if now >= deadline {
                    anyhow::bail!("{context}: timed out waiting for TCP peer connection");
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(ACCEPT_POLL_INTERVAL.min(remaining));
            }
            Err(e) => return Err(e).with_context(|| format!("{context}: accept failed")),
        }
    }
}

/// Connect to `target` trying every resolved `SocketAddr` (IPv4 + IPv6) with bounded retries.
fn connect_tcp_with_retry(
    target: &str,
    timeout: Duration,
    attempt_timeout: Duration,
    retry_interval: Duration,
    context: &str,
) -> Result<TcpStream> {
    let deadline = Instant::now() + timeout;
    let mut attempt = 0u32;
    loop {
        let mut last_err: Option<std::io::Error> = None;
        match target.to_socket_addrs() {
            Ok(addrs) => {
                let addr_list: Vec<SocketAddr> = addrs.collect();
                if addr_list.is_empty() {
                    last_err = Some(std::io::Error::new(
                        ErrorKind::AddrNotAvailable,
                        format!("no addresses resolved for {target}"),
                    ));
                } else {
                    for sa in addr_list {
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        match TcpStream::connect_timeout(&sa, remaining.min(attempt_timeout)) {
                            Ok(s) => return Ok(s),
                            Err(e) => last_err = Some(e),
                        }
                    }
                }
            }
            Err(e) => last_err = Some(e),
        }
        attempt = attempt.saturating_add(1);
        let now = Instant::now();
        if now >= deadline {
            let reason = last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "deadline expired".to_owned());
            anyhow::bail!(
                "{context}: failed to connect to {target} after {}s ({attempt} attempts): {reason}",
                timeout.as_secs()
            );
        }
        if (attempt <= 30 || attempt.is_multiple_of(30))
            && let Some(ref e) = last_err
        {
            tracing::info!(
                "{context}: connect attempt {attempt} to {target} failed ({e}), retrying..."
            );
        }
        let remaining = deadline.saturating_duration_since(now);
        std::thread::sleep(retry_interval.min(remaining));
    }
}

/// Default ConnectX-7 RoCE NCCL tuning variables applied only when unset by the user.
pub(crate) const CX7_ROCE_DEFAULT_ENVS: [(&str, &str); 3] = [
    ("NCCL_IB_QPS_PER_CONNECTION", "4"),
    ("NCCL_IB_SPLIT_DATA_ON_QPS", "0"),
    ("NCCL_PROTO", "LL,Simple"),
];

/// Environment keys that explicitly declare single-host vs multi-host communicator locality.
const SINGLE_HOST_ENV_KEYS: &[&str] = &[
    "FLUX_SINGLE_HOST",
    "FLUX_COMM_SINGLE_HOST",
    "ATLAS_SINGLE_HOST",
    "ATLAS_COMM_SINGLE_HOST",
];

/// Environment keys that explicitly enable or suppress ConnectX-7 RoCE defaults/mode.
const CX7_ROCE_ENV_KEYS: &[&str] = &["FLUX_CX7_ROCE", "ATLAS_CX7_ROCE"];

/// Environment keys that force the 2-rank P2P `send/recv + bf16_add_inplace` path
/// even on single-host intra-node runs.
const FORCE_P2P_ALLREDUCE_ENV_KEYS: &[&str] =
    &["FLUX_FORCE_P2P_ALLREDUCE", "ATLAS_FORCE_P2P_ALLREDUCE"];

/// Host locality of the NCCL communicator clique.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum HostLocality {
    /// All ranks run on a single host (PCIe P2P / NVLink / SHM).
    SingleHost,
    /// Ranks span multiple hosts over a network fabric (e.g. ConnectX-7 RoCE).
    MultiHost,
}

impl HostLocality {
    /// Returns `true` when all ranks reside on the same physical host.
    #[must_use]
    pub(crate) const fn is_single_host(self) -> bool {
        matches!(self, Self::SingleHost)
    }
}

/// Source of communicator locality resolution.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum LocalityOverride {
    /// No explicit locality override set in the environment; auto-detect from
    /// `master_addr` (and accepted TCP peer addresses on rank 0).
    Auto,
    /// Explicitly forced via `FLUX_SINGLE_HOST` / `FLUX_COMM_SINGLE_HOST` / `FLUX_CX7_ROCE`.
    Explicit(HostLocality),
}

/// Override mode for the 2-rank P2P `send/recv + bf16_add_inplace` all-reduce path.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum P2pAllReduceOverride {
    /// Select automatically from [`HostLocality`]: RoCE send/recv on multi-host,
    /// native `ncclAllReduce` on single-host.
    Auto,
    /// Force the 2-rank send/recv + `bf16_add_inplace` path (`FLUX_FORCE_P2P_ALLREDUCE=1`).
    ForceP2p,
}

/// Opt-in mode for direct 4-rank P2P FP8 wire AllReduce (`ATLAS_TP_FP8_P2P` / `FLUX_TP_FP8_P2P`).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Fp8P2pWireMode {
    /// Default: use `ncclAllGather` for `world_size > 2` unless `P2pAllReduceOverride::ForceP2p` is active.
    Auto,
    /// Opt-in direct 4-rank P2P `ncclSend`/`ncclRecv` exchange on single-host PCIe/NVLink topologies.
    Enabled,
}

impl Fp8P2pWireMode {
    /// Resolve [`Fp8P2pWireMode`] from `ATLAS_TP_FP8_P2P` / `FLUX_TP_FP8_P2P`.
    #[must_use]
    pub(crate) fn from_env() -> Self {
        if crate::fp8_wire::fp8_p2p_wire_enabled() {
            Self::Enabled
        } else {
            Self::Auto
        }
    }
}

/// Wire packet exchange transport selected inside [`NcclBackend::all_reduce_fp8_wire_locked`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Fp8WireExchangeMode {
    /// 2-rank paired `ncclSend`/`ncclRecv` into slot 0 of `fp8_recv_buf`.
    TwoRankP2p,
    /// 4-rank single-group direct 3-peer P2P `ncclSend`/`ncclRecv` into slots `0..3` of `fp8_recv_buf`.
    FourRankP2p,
    /// General multi-rank `ncclAllGather` into rank-indexed slots `0..world_size`.
    AllGather,
}

/// Returns `true` when 4-rank FP8 wire AllReduce should use direct single-group P2P
/// `ncclSend`/`ncclRecv` across all 3 peers instead of `ncclAllGather`.
///
/// Active on `world_size == 4` single-host topologies when either `ForceP2p` or
/// `ATLAS_TP_FP8_P2P=1` / `FLUX_TP_FP8_P2P=1` ([`Fp8P2pWireMode::Enabled`]) is set.
#[must_use]
pub(crate) const fn should_use_fp8_p2p_ring(
    world_size: usize,
    locality: HostLocality,
    p2p_override: P2pAllReduceOverride,
    fp8_p2p_mode: Fp8P2pWireMode,
) -> bool {
    if world_size != 4 || !locality.is_single_host() {
        return false;
    }
    matches!(p2p_override, P2pAllReduceOverride::ForceP2p)
        || matches!(fp8_p2p_mode, Fp8P2pWireMode::Enabled)
}

/// Select the FP8 wire packet exchange transport for the given communicator topology.
#[must_use]
pub(crate) const fn select_fp8_wire_exchange_mode(
    world_size: usize,
    locality: HostLocality,
    p2p_override: P2pAllReduceOverride,
    fp8_p2p_mode: Fp8P2pWireMode,
) -> Fp8WireExchangeMode {
    if world_size == 2 {
        Fp8WireExchangeMode::TwoRankP2p
    } else if should_use_fp8_p2p_ring(world_size, locality, p2p_override, fp8_p2p_mode) {
        Fp8WireExchangeMode::FourRankP2p
    } else {
        Fp8WireExchangeMode::AllGather
    }
}

/// Check whether `bf16_bytes` fits in the allocated FP8 send/recv staging buffers for `mode`.
#[must_use]
pub(crate) fn fp8_wire_fits_staging(
    world_size: usize,
    bf16_bytes: usize,
    send_cap: usize,
    recv_cap: usize,
    mode: Fp8WireExchangeMode,
) -> bool {
    if world_size < 2 || bf16_bytes == 0 || !bf16_bytes.is_multiple_of(2) {
        return false;
    }
    let Ok(layout) = crate::fp8_wire::Fp8WirePacketLayout::for_bf16_bytes(bf16_bytes) else {
        return false;
    };
    let recv_slots = match mode {
        Fp8WireExchangeMode::TwoRankP2p => 1,
        Fp8WireExchangeMode::FourRankP2p => 3,
        Fp8WireExchangeMode::AllGather => world_size,
    };
    layout.total_wire_bytes <= send_cap
        && layout
            .total_wire_bytes
            .checked_mul(recv_slots)
            .is_some_and(|total| total <= recv_cap)
}

/// Deterministic 3-peer P2P exchange schedule for `world_size == 4`.
///
/// Returns `[(slot_idx, send_peer, recv_peer); 3]` for steps `1..=3`:
/// - Step 1 (`slot 0`): send to `(rank + 1) % 4`, recv from `(rank + 3) % 4`
/// - Step 2 (`slot 1`): send to `(rank + 2) % 4`, recv from `(rank + 2) % 4`
/// - Step 3 (`slot 2`): send to `(rank + 3) % 4`, recv from `(rank + 1) % 4`
///
/// Each step forms a perfect bijective matching across the 4 ranks with zero self-sends,
/// placing all 3 remote packets into contiguous slots `0..3` of `fp8_recv_buf`.
pub(crate) fn fp8_p2p_4rank_exchange_plan(rank: usize) -> Result<[(usize, usize, usize); 3]> {
    anyhow::ensure!(
        rank < 4,
        "fp8_p2p_4rank_exchange_plan: rank {rank} out of bounds for world_size=4"
    );
    Ok([
        (0, (rank + 1) % 4, (rank + 3) % 4),
        (1, (rank + 2) % 4, (rank + 2) % 4),
        (2, (rank + 3) % 4, (rank + 1) % 4),
    ])
}

trait Fp8P2pTransport {
    fn group_start(&mut self) -> Result<()>;
    fn group_end(&mut self) -> Result<()>;
    fn send(&mut self, ptr: u64, bytes: usize, peer: usize, stream: u64) -> Result<()>;
    fn recv(&mut self, ptr: u64, bytes: usize, peer: usize, stream: u64) -> Result<()>;
}

struct NcclFp8P2pTransport<'a> {
    backend: &'a NcclBackend,
    comm: &'a OwnedNcclComm,
}

impl Fp8P2pTransport for NcclFp8P2pTransport<'_> {
    fn group_start(&mut self) -> Result<()> {
        // SAFETY: Begins a thread-local NCCL group closed unconditionally by `execute_fp8_p2p_4rank_exchange`.
        nccl::check_nccl(unsafe { nccl::ncclGroupStart() }, "ncclGroupStart")
    }

    fn group_end(&mut self) -> Result<()> {
        // SAFETY: Balances the `ncclGroupStart` opened by `execute_fp8_p2p_4rank_exchange`.
        let res = unsafe { nccl::ncclGroupEnd() };
        self.backend
            .finish_nccl_op(self.comm, res, "ncclGroupEnd (fp8_wire_p2p4)")
    }

    fn send(&mut self, ptr: u64, bytes: usize, peer: usize, stream: u64) -> Result<()> {
        let peer_i32 = comm_impl::validate_peer_rank(
            peer,
            self.backend.rank,
            self.backend.world_size,
            "ncclSend (fp8_wire_p2p4)",
        )?;
        // SAFETY: `self.comm` is locked, `ptr` spans `bytes` readable device bytes, and `stream` is live.
        let res = unsafe {
            nccl::ncclSend(
                ptr as *const c_void,
                bytes,
                NcclDataType::Uint8,
                peer_i32,
                self.comm.as_raw(),
                stream,
            )
        };
        let _ = nccl::check_nccl_nonblocking(res, "ncclSend (fp8_wire_p2p4)")?;
        Ok(())
    }

    fn recv(&mut self, ptr: u64, bytes: usize, peer: usize, stream: u64) -> Result<()> {
        let peer_i32 = comm_impl::validate_peer_rank(
            peer,
            self.backend.rank,
            self.backend.world_size,
            "ncclRecv (fp8_wire_p2p4)",
        )?;
        // SAFETY: `self.comm` is locked, `ptr` spans `bytes` writable device bytes, and `stream` is live.
        let res = unsafe {
            nccl::ncclRecv(
                ptr as *mut c_void,
                bytes,
                NcclDataType::Uint8,
                peer_i32,
                self.comm.as_raw(),
                stream,
            )
        };
        let _ = nccl::check_nccl_nonblocking(res, "ncclRecv (fp8_wire_p2p4)")?;
        Ok(())
    }
}

/// Execute the 4-rank single-group P2P FP8 wire exchange across all 3 peers into slots `0..3`
/// of `recv_buf`, guaranteeing `group_end` always balances `group_start`.
fn execute_fp8_p2p_4rank_exchange<T: Fp8P2pTransport>(
    transport: &mut T,
    rank: usize,
    send_buf: u64,
    recv_buf: u64,
    packet_bytes: usize,
    stream: u64,
) -> Result<()> {
    let plan = fp8_p2p_4rank_exchange_plan(rank)?;
    let mut recv_slots = [0u64; 3];
    for (slot_idx, _, _) in plan {
        let offset = slot_idx
            .checked_mul(packet_bytes)
            .ok_or_else(|| anyhow::anyhow!("fp8_wire_p2p4: recv slot offset overflow"))?;
        let offset_u64 = u64::try_from(offset)
            .map_err(|_| anyhow::anyhow!("fp8_wire_p2p4: recv slot offset exceeds u64"))?;
        recv_slots[slot_idx] = recv_buf
            .checked_add(offset_u64)
            .ok_or_else(|| anyhow::anyhow!("fp8_wire_p2p4: recv slot pointer overflow"))?;
    }

    transport.group_start()?;
    let body_res = (|| -> Result<()> {
        for (slot_idx, send_peer, recv_peer) in plan {
            transport.send(send_buf, packet_bytes, send_peer, stream)?;
            transport.recv(recv_slots[slot_idx], packet_bytes, recv_peer, stream)?;
        }
        Ok(())
    })();
    let end_res = transport.group_end();
    body_res.and(end_res)
}

/// Inputs to the 2-rank RoCE `send/recv + bf16_add_inplace` vs native `ncclAllReduce`
/// dispatch decision.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct AllReduceDispatchCtx {
    pub(crate) world_size: usize,
    pub(crate) locality: HostLocality,
    pub(crate) p2p_override: P2pAllReduceOverride,
    pub(crate) bytes: usize,
    pub(crate) recv_buffer: u64,
    pub(crate) add_kernel: u64,
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn lookup_env_bool<F>(lookup: &F, keys: &[&str]) -> Option<bool>
where
    F: Fn(&str) -> Option<String>,
{
    for key in keys {
        if let Some(val) = lookup(key)
            && let Some(parsed) = parse_env_bool(&val)
        {
            return Some(parsed);
        }
    }
    None
}

fn is_loopback_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_loopback(),
        std::net::IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

/// Returns `true` when `master_addr` explicitly addresses the local loopback interface
/// (`127.0.0.0/8`, `localhost`, `::1`, or `[::1]`).
///
/// Wildcard bind addresses (`0.0.0.0`, `::`) and routable LAN IPs return `false` so
/// multi-node rank 0 deployments are never misclassified as single-host.
#[must_use]
pub(crate) fn is_single_host_addr(master_addr: &str) -> bool {
    let trimmed = master_addr.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = trimmed.parse::<std::net::IpAddr>() {
        return is_loopback_ip(ip);
    }
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        && let Ok(ip) = inner.parse::<std::net::Ipv6Addr>()
    {
        return is_loopback_ip(std::net::IpAddr::V6(ip));
    }
    false
}

/// Resolve any explicit single-host / CX-7 RoCE override from environment variables.
#[must_use]
pub(crate) fn resolve_locality_override<F>(lookup: F) -> LocalityOverride
where
    F: Fn(&str) -> Option<String>,
{
    if lookup_env_bool(&lookup, CX7_ROCE_ENV_KEYS) == Some(true) {
        return LocalityOverride::Explicit(HostLocality::MultiHost);
    }
    if let Some(single_host) = lookup_env_bool(&lookup, SINGLE_HOST_ENV_KEYS) {
        return LocalityOverride::Explicit(if single_host {
            HostLocality::SingleHost
        } else {
            HostLocality::MultiHost
        });
    }
    LocalityOverride::Auto
}

/// Resolve initial communicator [`HostLocality`] from environment overrides and `master_addr`.
#[must_use]
pub(crate) fn resolve_host_locality<F>(master_addr: &str, lookup: F) -> HostLocality
where
    F: Fn(&str) -> Option<String>,
{
    match resolve_locality_override(lookup) {
        LocalityOverride::Explicit(locality) => locality,
        LocalityOverride::Auto => {
            if is_single_host_addr(master_addr) {
                HostLocality::SingleHost
            } else {
                HostLocality::MultiHost
            }
        }
    }
}

/// Refine rank 0's auto-detected locality using an accepted worker TCP peer address.
///
/// When rank 0 uses the CLI default `--master-addr 127.0.0.1` on a multi-node cluster
/// while workers connect over LAN/RoCE, observing a non-loopback peer IP downgrades
/// rank 0 to [`HostLocality::MultiHost`] so all ranks agree on transport and collective paths.
#[must_use]
pub(crate) fn refine_rank0_locality(
    current: HostLocality,
    override_mode: LocalityOverride,
    peer_ip: std::net::IpAddr,
) -> HostLocality {
    match override_mode {
        LocalityOverride::Explicit(locality) => locality,
        LocalityOverride::Auto => {
            if current.is_single_host() && !is_loopback_ip(peer_ip) {
                HostLocality::MultiHost
            } else {
                current
            }
        }
    }
}

/// Resolve [`P2pAllReduceOverride`] from `FLUX_FORCE_P2P_ALLREDUCE` / `ATLAS_FORCE_P2P_ALLREDUCE`.
#[must_use]
pub(crate) fn resolve_p2p_allreduce_override<F>(lookup: F) -> P2pAllReduceOverride
where
    F: Fn(&str) -> Option<String>,
{
    if lookup_env_bool(&lookup, FORCE_P2P_ALLREDUCE_ENV_KEYS) == Some(true) {
        P2pAllReduceOverride::ForceP2p
    } else {
        P2pAllReduceOverride::Auto
    }
}

/// Returns `true` when ConnectX-7 RoCE default NCCL tuning variables
/// ([`CX7_ROCE_DEFAULT_ENVS`]) should be applied for any unset keys.
///
/// - Explicit `FLUX_CX7_ROCE` / `ATLAS_CX7_ROCE` overrides win (`1` enables, `0` disables).
/// - Otherwise defaults apply only on [`HostLocality::MultiHost`]; single-host PCIe P2P /
///   NVLink runs skip them so NCCL retains `LL128`.
#[must_use]
pub(crate) fn should_apply_cx7_roce_defaults<F>(locality: HostLocality, lookup: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(explicit) = lookup_env_bool(&lookup, CX7_ROCE_ENV_KEYS) {
        return explicit;
    }
    matches!(locality, HostLocality::MultiHost)
}

/// Returns `true` when the communicator requires a pre-allocated & registered 64 MiB `recv_buffer`.
///
/// Multi-host clusters retain allocation for all multi-rank worlds (`world_size >= 2`).
/// Single-host intra-node runs skip the 64 MiB staging buffer unless `world_size == 2`
/// and `FLUX_FORCE_P2P_ALLREDUCE=1` (`P2pAllReduceOverride::ForceP2p`).
#[must_use]
pub(crate) const fn should_allocate_recv_buffer(
    world_size: usize,
    locality: HostLocality,
    p2p_override: P2pAllReduceOverride,
) -> bool {
    if world_size < 2 {
        return false;
    }
    match locality {
        HostLocality::MultiHost => true,
        HostLocality::SingleHost => {
            world_size == 2 && matches!(p2p_override, P2pAllReduceOverride::ForceP2p)
        }
    }
}

/// Returns `true` when BF16 `all_reduce` should use the 2-rank RoCE
/// `ncclSend`/`ncclRecv` + `bf16_add_inplace` path instead of native `ncclAllReduce`.
///
/// Single-host `world_size == 2` routes directly through native `ncclAllReduce` (fusing
/// PCIe P2P / NVLink reduction with zero extra kernel launch) unless forced via
/// `FLUX_FORCE_P2P_ALLREDUCE=1`. Multi-host `world_size == 2` keeps the RoCE fast path.
#[must_use]
pub(crate) const fn should_use_roce_send_recv_allreduce(ctx: AllReduceDispatchCtx) -> bool {
    if ctx.world_size != 2 || ctx.bytes == 0 || ctx.bytes > RECV_BUFFER_SIZE {
        return false;
    }
    if ctx.recv_buffer == 0 || ctx.add_kernel == 0 {
        return false;
    }
    match (ctx.locality, ctx.p2p_override) {
        (HostLocality::MultiHost, _) => true,
        (HostLocality::SingleHost, P2pAllReduceOverride::ForceP2p) => true,
        (HostLocality::SingleHost, P2pAllReduceOverride::Auto) => false,
    }
}

/// Pure decision helper: returns the `(key, value)` pairs from [`CX7_ROCE_DEFAULT_ENVS`]
/// that are currently unset according to `lookup`.
#[must_use]
pub(crate) fn resolve_cx7_roce_defaults<F>(lookup: F) -> Vec<(&'static str, &'static str)>
where
    F: Fn(&str) -> Option<String>,
{
    CX7_ROCE_DEFAULT_ENVS
        .into_iter()
        .filter(|(key, _)| lookup(key).is_none())
        .collect()
}

/// Populate ConnectX-7 RoCE NCCL defaults for any unset environment variables when
/// running on a multi-host fabric (or when explicitly enabled via `FLUX_CX7_ROCE=1`).
///
/// Skipped on single-host intra-node multi-GPU runs so NCCL retains `LL128` and
/// PCIe P2P / NVLink fast paths automatically.
///
/// # Safety
/// Must only be called during single-threaded process startup before spawning any
/// background threads (including Tokio workers, rayon pools, or CUDA/NCCL driver
/// threads) because mutating the process environment (`std::env::set_var`) is
/// undefined behavior if any other thread concurrently reads environment variables.
pub unsafe fn apply_cx7_roce_env_defaults(master_addr: &str) {
    let lookup = |k: &str| std::env::var(k).ok();
    let locality = resolve_host_locality(master_addr, lookup);
    if !should_apply_cx7_roce_defaults(locality, lookup) {
        tracing::info!(
            "NCCL single-host/non-RoCE mode ({locality:?}): skipping CX-7 RoCE defaults \
             (preserving LL128 / PCIe P2P / NVLink)"
        );
        return;
    }
    for (key, value) in resolve_cx7_roce_defaults(lookup) {
        // SAFETY: Caller upholds the `# Safety` contract that this process is still
        // single-threaded with no concurrent `getenv`/env readers.
        unsafe { std::env::set_var(key, value) };
        tracing::info!("NCCL CX-7 RoCE default applied: {key}={value}");
    }
}

/// Log ConnectX-7 RoCE NCCL default tuning status without mutating process environment
/// variables from multi-threaded library code.
fn log_cx7_roce_defaults_status(locality: HostLocality) {
    let lookup = |k: &str| std::env::var(k).ok();
    if !should_apply_cx7_roce_defaults(locality, lookup) {
        tracing::info!(
            "NCCL single-host/non-RoCE mode ({locality:?}): skipping CX-7 RoCE defaults \
             (preserving LL128 / PCIe P2P / NVLink)"
        );
        return;
    }
    let unset = resolve_cx7_roce_defaults(lookup);
    if !unset.is_empty() {
        let recommended: Vec<String> = unset.into_iter().map(|(k, v)| format!("{k}={v}")).collect();
        tracing::info!(
            "NCCL multi-host CX-7 RoCE tuning env vars unset ({}); set them in the launcher \
             or call `spark_comm::nccl_backend::apply_cx7_roce_env_defaults` during \
             single-threaded startup before spawning threads",
            recommended.join(", ")
        );
    }
}

/// Classification of a `ncclCommGetAsyncError` probe on a non-blocking communicator.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum AsyncErrorState {
    /// Communicator is quiescent and healthy (`ncclSuccess`).
    Ready,
    /// Non-blocking operation is still progressing normally (`ncclInProgress`).
    InProgress,
    /// Fatal transport or API error.
    Fault(NcclResult),
}

#[must_use]
pub(crate) fn classify_async_error(query: NcclResult, async_err: NcclResult) -> AsyncErrorState {
    if query != NcclResult::Success {
        return AsyncErrorState::Fault(query);
    }
    match async_err {
        NcclResult::Success => AsyncErrorState::Ready,
        NcclResult::InProgress => AsyncErrorState::InProgress,
        other => AsyncErrorState::Fault(other),
    }
}

/// Bounded poll loop draining `NcclResult::InProgress` after a non-blocking NCCL
/// collective, group, or registration call before dependent kernels enqueue.
///
/// Unlike `poll_comm_init_until_ready`, this does NOT destroy/abort the live
/// communicator on error; instead it invokes `on_unhealthy` and returns `Err`
/// so the caller can propagate the failure and trigger `attempt_reconnect()`.
pub(crate) fn poll_comm_op_until_ready<FPoll, FUnhealthy>(
    initial: NcclResult,
    timeout: Duration,
    poll_interval: Duration,
    context: &str,
    mut poll_async_error: FPoll,
    mut on_unhealthy: FUnhealthy,
) -> Result<()>
where
    FPoll: FnMut() -> AsyncErrorState,
    FUnhealthy: FnMut(),
{
    match initial {
        NcclResult::Success | NcclResult::InProgress => {}
        other => {
            on_unhealthy();
            return nccl::check_nccl(other, context);
        }
    }

    let deadline = Instant::now() + timeout;
    loop {
        match poll_async_error() {
            AsyncErrorState::Ready => return Ok(()),
            AsyncErrorState::InProgress => {
                if Instant::now() >= deadline {
                    on_unhealthy();
                    anyhow::bail!(
                        "NCCL timeout in {context}: non-blocking op remained InProgress after {}s",
                        timeout.as_secs()
                    );
                }
                if !poll_interval.is_zero() {
                    std::thread::sleep(poll_interval);
                }
            }
            AsyncErrorState::Fault(err_res) => {
                on_unhealthy();
                return nccl::check_nccl(err_res, context);
            }
        }
    }
}

/// Bounded poll loop for non-blocking `ncclCommInitRankConfig` completion.
///
/// Aborts the communicator if initialization reports an error or exceeds `timeout`.
fn poll_comm_init_until_ready<FPoll, FAbort>(
    initial: NcclResult,
    timeout: std::time::Duration,
    poll_interval: std::time::Duration,
    context: &str,
    mut poll_async_error: FPoll,
    mut abort_comm: FAbort,
) -> Result<()>
where
    FPoll: FnMut() -> std::result::Result<NcclResult, NcclResult>,
    FAbort: FnMut(),
{
    match initial {
        NcclResult::Success => return Ok(()),
        NcclResult::InProgress => {}
        other => {
            abort_comm();
            return nccl::check_nccl(other, context);
        }
    }

    let deadline = std::time::Instant::now() + timeout;
    loop {
        match poll_async_error() {
            Ok(NcclResult::Success) => return Ok(()),
            Ok(NcclResult::InProgress) => {
                if std::time::Instant::now() >= deadline {
                    abort_comm();
                    anyhow::bail!(
                        "NCCL timeout in {context}: communicator remained InProgress after {}s",
                        timeout.as_secs()
                    );
                }
                if !poll_interval.is_zero() {
                    std::thread::sleep(poll_interval);
                }
            }
            Ok(err_res) => {
                abort_comm();
                return nccl::check_nccl(err_res, context);
            }
            Err(query_err) => {
                abort_comm();
                return nccl::check_nccl(query_err, "ncclCommGetAsyncError (init poll)");
            }
        }
    }
}

/// Non-`Copy` owning wrapper around a live non-null `NcclComm` handle.
///
/// Stored inside `Mutex<Option<OwnedNcclComm>>` on [`NcclBackend`] so no caller
/// can copy the raw pointer out and drop the `MutexGuard` before invoking NCCL
/// FFI. All collectives borrow `&OwnedNcclComm` while holding the mutex guard,
/// preventing concurrent NCCL calls and `ncclCommAbort` use-after-free.
pub(super) struct OwnedNcclComm(NcclComm);

// SAFETY: `OwnedNcclComm` exclusively owns a live non-null `NcclComm` handle
// and is non-`Copy` and `!Sync`. Storing it in `Mutex<Option<OwnedNcclComm>>`
// serializes all NCCL operations on the communicator across threads and ensures
// `ncclCommAbort` / `ncclCommDestroy` can never race with active collectives.
unsafe impl Send for OwnedNcclComm {}

impl OwnedNcclComm {
    /// Wrap a non-null `NcclComm` returned by `ncclCommInitRankConfig` / `ncclCommInitRank`.
    fn new(raw: NcclComm) -> Result<Self> {
        anyhow::ensure!(!raw.is_null(), "NCCL returned a null communicator handle");
        Ok(Self(raw))
    }

    /// Borrow the underlying raw handle while the enclosing `MutexGuard` is held.
    pub(super) fn as_raw(&self) -> NcclComm {
        self.0
    }

    /// Finalize (draining `InProgress` with bounded timeout) and destroy this
    /// communicator cleanly, falling back to `ncclCommAbort` if finalize fails or times out.
    fn finalize_and_destroy(self, timeout: Duration) -> NcclResult {
        // SAFETY: `self` exclusively owns a live non-null `NcclComm`.
        let fin = unsafe { nccl::ncclCommFinalize(self.0) };
        let drained = poll_comm_op_until_ready(
            fin,
            timeout,
            COMM_INIT_POLL_INTERVAL,
            "ncclCommFinalize",
            || {
                let mut async_err = NcclResult::Success;
                // SAFETY: `self.0` is live until `ncclCommDestroy`/`ncclCommAbort` below.
                let q = unsafe { nccl::ncclCommGetAsyncError(self.0, &mut async_err) };
                classify_async_error(q, async_err)
            },
            || {},
        );
        if drained.is_ok() {
            self.destroy()
        } else {
            self.abort()
        }
    }

    /// Destroy this communicator via `ncclCommDestroy`, consuming ownership.
    fn destroy(self) -> NcclResult {
        // SAFETY: `self` exclusively owns a live non-null `NcclComm`; consuming
        // `self` guarantees it is destroyed at most once.
        unsafe { nccl::ncclCommDestroy(self.0) }
    }

    /// Abort this communicator via `ncclCommAbort`, consuming ownership.
    fn abort(self) -> NcclResult {
        // SAFETY: `self` exclusively owns a live non-null `NcclComm`; consuming
        // `self` guarantees it is aborted at most once.
        unsafe { nccl::ncclCommAbort(self.0) }
    }
}

/// Increment the reference count of a tracked NCCL registration handle.
pub(super) fn insert_refcounted_handle(registry: &Mutex<HashMap<u64, usize>>, handle: u64) {
    if handle != 0 {
        let mut map = registry.lock();
        *map.entry(handle).or_insert(0) += 1;
    }
}

/// Validate and decrement a refcounted handle in `registry` before `ncclCommDeregister`.
pub(super) fn take_refcounted_handle(
    registry: &Mutex<HashMap<u64, usize>>,
    handle: u64,
    label: &str,
) -> Result<()> {
    anyhow::ensure!(handle != 0, "{label}: null handle");
    let mut map = registry.lock();
    let Some(count) = map.get_mut(&handle) else {
        anyhow::bail!("{label}: handle {handle:#x} is not a live tracked registration");
    };
    if *count <= 1 {
        map.remove(&handle);
    } else {
        *count -= 1;
    }
    Ok(())
}

/// Validate and remove a tracked handle/pointer from `registry` before passing
/// it to FFI teardown (`ncclMemFree`).
pub(super) fn take_tracked_handle(
    registry: &Mutex<HashSet<u64>>,
    handle: u64,
    label: &str,
) -> Result<()> {
    anyhow::ensure!(handle != 0, "{label}: null handle");
    let removed = registry.lock().remove(&handle);
    anyhow::ensure!(
        removed,
        "{label}: handle {handle:#x} is not a live tracked allocation/registration"
    );
    Ok(())
}

/// Size in bytes of the 1-element `Int32` device scratch word used by `barrier()`.
const BARRIER_BUF_BYTES: usize = std::mem::size_of::<i32>();

/// NCCL communication backend for multi-GPU / multi-node EP.
pub struct NcclBackend {
    /// Unique per-instance ID keying thread-local deferred group state.
    instance_id: u64,
    /// Protected for serialized NCCL access and abort-and-reconnect.
    /// Every NCCL FFI call holds this mutex guard for its entire duration.
    comm: Mutex<Option<OwnedNcclComm>>,
    /// Dedicated mutex serializing `barrier()` scratch usage without holding `self.comm`
    /// across blocking `sync_stream`.
    barrier_lock: Mutex<()>,
    rank: usize,
    world_size: usize,
    /// Dedicated stream for NCCL collectives (separate from compute).
    comm_stream: u64,
    /// Event: signals "MoE compute done" on the compute stream.
    compute_done_event: u64,
    /// Event: signals "all_reduce done" on the comm stream.
    comm_done_event: u64,
    /// Guards against overlapping `all_reduce_begin` calls overwriting `comm_done_event`.
    split_ar_in_flight: AtomicBool,
    /// Legacy compute stream for synchronous barrier/broadcast.
    legacy_stream: u64,
    /// Persistent 4-byte zeroed device scratch word for blocking 1-element `barrier()`.
    barrier_buf: u64,
    /// Persistent receive buffer for 2-rank send/recv all-reduce.
    recv_buffer: u64,
    /// Internal `ncclCommRegister` handle for `recv_buffer` (deregistered on abort/Drop).
    recv_buffer_handle: Mutex<Option<u64>>,
    /// Refcounted live handles returned by `register_buffer` (validated before `deregister_buffer` and cleaned up on Drop).
    registered_handles: Mutex<HashMap<u64, usize>>,
    /// Live device pointers returned by `symmetric_alloc` (validated before `symmetric_free` and cleaned up on Drop).
    symmetric_allocs: Mutex<HashSet<u64>>,
    /// Kernel handle for bf16_add_inplace (set via set_add_kernel).
    add_kernel: AtomicU64,
    /// Opt-in FP8 E4M3 wire compression toggle (`ATLAS_TP_FP8_WIRE=1`).
    fp8_wire_enabled: bool,
    /// Opt-in 4-rank P2P FP8 wire exchange mode (`ATLAS_TP_FP8_P2P=1` / `FLUX_TP_FP8_P2P=1`).
    fp8_p2p_mode: Fp8P2pWireMode,
    /// Persistent FP8 E4M3 send staging buffer (`FP8_SEND_BUFFER_SIZE`, allocated only when enabled).
    fp8_send_buf: u64,
    /// Persistent FP8 E4M3 receive/allgather staging buffer (`fp8_recv_buffer_size(world_size)`).
    fp8_recv_buf: u64,
    /// Allocated byte capacity of `fp8_recv_buf` (`0` when FP8 wire staging is not allocated).
    fp8_recv_buf_bytes: usize,
    /// Internal `ncclCommRegister` handle for `fp8_send_buf` (deregistered on abort/Drop).
    fp8_send_buf_handle: Mutex<Option<u64>>,
    /// Internal `ncclCommRegister` handle for `fp8_recv_buf` (deregistered on abort/Drop).
    fp8_recv_buf_handle: Mutex<Option<u64>>,
    /// CUDA kernel handle for `fp8_wire_quant_bf16_to_e4m3`.
    fp8_quant_kernel: AtomicU64,
    /// CUDA kernel handle for `fp8_wire_dequant_add_e4m3_to_bf16`.
    fp8_dequant_add_kernel: AtomicU64,
    /// Whether the communicator is in a degraded/unhealthy state.
    unhealthy: AtomicBool,
    /// Number of successful reconnections (for diagnostics).
    reconnect_count: AtomicU64,
    /// Bootstrap parameters stored for reconnection.
    master_addr: String,
    master_port: u16,
    /// Resolved host locality (`SingleHost` vs `MultiHost`).
    locality: HostLocality,
    /// Override mode for 2-rank P2P `send/recv + bf16_add_inplace` all-reduce.
    p2p_override: P2pAllReduceOverride,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NcclBackend>();
};

impl NcclBackend {
    /// Borrow the live [`OwnedNcclComm`] from an already-acquired `self.comm` mutex guard,
    /// failing fast if the communicator was aborted and has not been reconnected.
    pub(super) fn require_comm<'a>(
        guard: &'a Option<OwnedNcclComm>,
        context: &str,
    ) -> Result<&'a OwnedNcclComm> {
        guard.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "NCCL communicator is not initialized (aborted or awaiting reconnect) in {context}"
            )
        })
    }

    /// Fail fast if the communicator has been flagged unhealthy (requiring `attempt_reconnect`).
    pub(super) fn ensure_healthy(&self, context: &str) -> Result<()> {
        anyhow::ensure!(
            !self.unhealthy.load(Ordering::Acquire),
            "NCCL communicator is unhealthy in {context}; call attempt_reconnect() before issuing new collectives"
        );
        Ok(())
    }

    /// Drain `NcclResult::InProgress` on a non-blocking communicator and fail on any
    /// synchronous or asynchronous NCCL error, marking `self.unhealthy = true`.
    pub(super) fn finish_nccl_op(
        &self,
        comm: &OwnedNcclComm,
        initial: NcclResult,
        context: &str,
    ) -> Result<()> {
        poll_comm_op_until_ready(
            initial,
            Duration::from_secs(COLLECTIVE_TIMEOUT_SECS),
            COMM_INIT_POLL_INTERVAL,
            context,
            || {
                let mut async_err = NcclResult::Success;
                // SAFETY: `comm` is borrowed under `self.comm.lock()` and `&mut async_err`
                // is a valid aligned `NcclResult` out-pointer.
                let q = unsafe { nccl::ncclCommGetAsyncError(comm.as_raw(), &mut async_err) };
                classify_async_error(q, async_err)
            },
            || {
                self.unhealthy.store(true, Ordering::Release);
            },
        )
    }

    /// Initialize a communicator using `ncclCommInitRankConfig` with `NcclConfig::non_blocking()`
    /// and a bounded async-error poll loop.
    ///
    /// Falls back cleanly to blocking `ncclCommInitRank` only if the linked `libnccl` rejects
    /// the `NcclConfig` struct ABI (`InvalidArgument`).
    fn init_comm_nonblocking(
        world_size: usize,
        unique_id: NcclUniqueId,
        rank: usize,
        context: &str,
    ) -> Result<OwnedNcclComm> {
        let (rank_i32, nranks_i32) = validate_rank_and_world_size(rank, world_size)?;
        let mut comm: NcclComm = ptr::null_mut();
        let config = nccl::NcclConfig::non_blocking();
        tracing::debug!(
            "{context}: ncclCommInitRankConfig (size={}, version={})",
            config.size,
            config.version
        );
        // SAFETY: `&mut comm` and `&config` are valid aligned pointers matching
        // `ncclConfig_v22800` ABI; `unique_id` was generated by `ncclGetUniqueId`.
        let result = unsafe {
            nccl::ncclCommInitRankConfig(&mut comm, nranks_i32, unique_id, rank_i32, &config)
        };
        if result == NcclResult::InvalidArgument {
            tracing::warn!(
                "{context}: ncclCommInitRankConfig returned InvalidArgument \
                 (NcclConfig ABI mismatch with linked libnccl; size={}, version={}); \
                 falling back to ncclCommInitRank",
                config.size,
                config.version
            );
            if !comm.is_null() {
                // SAFETY: `comm` was partially initialized by `ncclCommInitRankConfig`
                // and is immediately nulled so it is never reused.
                unsafe { nccl::ncclCommAbort(comm) };
                comm = ptr::null_mut();
            }
            // SAFETY: `&mut comm` is a valid out-pointer and `unique_id` is a valid NCCL unique ID.
            let fallback =
                unsafe { nccl::ncclCommInitRank(&mut comm, nranks_i32, unique_id, rank_i32) };
            nccl::check_nccl(fallback, context)?;
            return OwnedNcclComm::new(comm);
        }
        if result == NcclResult::InProgress && comm.is_null() {
            anyhow::bail!("{context}: ncclCommInitRankConfig returned InProgress with null comm");
        }
        poll_comm_init_until_ready(
            result,
            std::time::Duration::from_secs(COMM_INIT_TIMEOUT_SECS),
            COMM_INIT_POLL_INTERVAL,
            context,
            || {
                let mut async_err = NcclResult::Success;
                // SAFETY: `comm` is a live handle being polled on this thread before publication,
                // and `&mut async_err` is a valid aligned `NcclResult` out-pointer.
                let query = unsafe { nccl::ncclCommGetAsyncError(comm, &mut async_err) };
                if query != NcclResult::Success {
                    Err(query)
                } else {
                    Ok(async_err)
                }
            },
            || {
                if !comm.is_null() {
                    // SAFETY: `comm` is exclusively owned locally and aborted once on error/timeout.
                    unsafe { nccl::ncclCommAbort(comm) };
                }
            },
        )?;
        OwnedNcclComm::new(comm)
    }

    /// Initialize NCCL with TCP bootstrap.
    ///
    /// Rank 0 listens on `master_addr:master_port`, generates a unique ID,
    /// and sends it to all connecting ranks. All ranks then call
    /// `ncclCommInitRankConfig` (non-blocking with bounded poll) which
    /// internally synchronizes.
    pub fn new(
        rank: usize,
        world_size: usize,
        master_addr: &str,
        master_port: u16,
        stream: u64,
    ) -> Result<Self> {
        let _ = validate_rank_and_world_size(rank, world_size)?;
        let env_lookup = |k: &str| std::env::var(k).ok();
        let local_caps = LocalBootstrapCaps {
            locality: resolve_host_locality(master_addr, env_lookup),
            override_mode: resolve_locality_override(env_lookup),
            p2p_override: resolve_p2p_allreduce_override(env_lookup),
            fp8_wire_enabled: crate::fp8_wire::fp8_wire_enabled(),
            fp8_p2p_mode: Fp8P2pWireMode::from_env(),
        };

        let (unique_id, agreed) = if world_size == 1 {
            log_cx7_roce_defaults_status(local_caps.locality);
            Self::log_nccl_env_vars();
            let id = Self::generate_unique_id()?;
            let cfg = AgreedBootstrapConfig::agree(local_caps.locality, local_caps, &[]);
            (id, cfg)
        } else if rank == 0 {
            Self::bootstrap_rank0(
                master_addr,
                master_port,
                world_size,
                local_caps,
                Duration::from_secs(BOOTSTRAP_ACCEPT_TIMEOUT_SECS),
            )?
        } else {
            Self::receive_bootstrap(
                master_addr,
                master_port,
                local_caps,
                Duration::from_secs(BOOTSTRAP_ACCEPT_TIMEOUT_SECS),
            )?
        };
        let locality = agreed.locality;
        let p2p_override = agreed.p2p_override;
        let fp8_wire_enabled = agreed.fp8_wire_enabled;
        let fp8_p2p_mode = agreed.fp8_p2p_mode;

        if rank != 0 {
            log_cx7_roce_defaults_status(locality);
            Self::log_nccl_env_vars();
        }

        tracing::info!(
            "NCCL communicator topology: rank={rank}/{world_size}, master={master_addr}:{master_port}, \
             locality={locality:?}, p2p_override={p2p_override:?}, fp8_wire={fp8_wire_enabled}, \
             fp8_p2p={fp8_p2p_mode:?}"
        );

        let comm =
            Self::init_comm_nonblocking(world_size, unique_id, rank, "ncclCommInitRankConfig")?;

        let comm_stream = match nccl::create_stream() {
            Ok(s) => s,
            Err(err) => {
                comm.abort();
                return Err(err);
            }
        };
        let compute_done_event = match nccl::create_event() {
            Ok(ev) => ev,
            Err(err) => {
                // SAFETY: `comm_stream` was just created above and is not shared.
                unsafe { nccl::destroy_stream(comm_stream) };
                comm.abort();
                return Err(err);
            }
        };
        let comm_done_event = match nccl::create_event() {
            Ok(ev) => ev,
            Err(err) => {
                // SAFETY: `compute_done_event` and `comm_stream` were just created
                // above and have no remaining uses.
                unsafe {
                    nccl::destroy_event(compute_done_event);
                    nccl::destroy_stream(comm_stream);
                }
                comm.abort();
                return Err(err);
            }
        };

        // Allocate and zero-initialize the 4-byte device scratch word used by `barrier()`.
        let mut barrier_buf: u64 = 0;
        // SAFETY: `&mut barrier_buf` is a valid aligned out-pointer in the active CUDA context.
        let barrier_alloc_status = unsafe { cuMemAlloc_v2(&mut barrier_buf, BARRIER_BUF_BYTES) };
        if barrier_alloc_status != 0 {
            // SAFETY: Handles were created above and are exclusively owned here.
            unsafe {
                nccl::destroy_event(compute_done_event);
                nccl::destroy_event(comm_done_event);
                nccl::destroy_stream(comm_stream);
            }
            comm.abort();
            anyhow::bail!("cuMemAlloc_v2 for barrier_buf failed: status {barrier_alloc_status}");
        }
        // SAFETY: `barrier_buf` was just allocated with `BARRIER_BUF_BYTES` (4) bytes.
        if let Err(err) = unsafe { nccl::memcpy_h2d(barrier_buf, &0i32.to_ne_bytes()) } {
            // SAFETY: `barrier_buf` and CUDA handles are exclusively owned locally.
            unsafe {
                cuMemFree_v2(barrier_buf);
                nccl::destroy_event(compute_done_event);
                nccl::destroy_event(comm_done_event);
                nccl::destroy_stream(comm_stream);
            }
            comm.abort();
            return Err(err.context("failed to zero-initialize NCCL barrier scratch buffer"));
        }

        // Allocate and register persistent recv buffer only when the RoCE / forced P2P
        // staging path is active; single-host runs use native `ncclAllReduce` directly.
        let mut recv_buffer: u64 = 0;
        let mut recv_buffer_handle: Option<u64> = None;
        if should_allocate_recv_buffer(world_size, locality, p2p_override) {
            // SAFETY: `&mut recv_buffer` is a valid aligned out-pointer in the active CUDA context.
            let status = unsafe { cuMemAlloc_v2(&mut recv_buffer, RECV_BUFFER_SIZE) };
            if status != 0 {
                // SAFETY: Handles and `barrier_buf` were created above and are exclusively owned here.
                unsafe {
                    cuMemFree_v2(barrier_buf);
                    nccl::destroy_event(compute_done_event);
                    nccl::destroy_event(comm_done_event);
                    nccl::destroy_stream(comm_stream);
                }
                comm.abort();
                anyhow::bail!("cuMemAlloc_v2 for recv_buffer failed: status {status}");
            }
            recv_buffer_handle =
                Self::register_internal_buffer(&comm, recv_buffer, RECV_BUFFER_SIZE, "recv_buffer");
        } else if world_size >= 2 {
            tracing::info!(
                "Skipping 64 MiB recv_buffer allocation on single-host world_size={world_size} \
                 (native ncclAllReduce active)"
            );
        }

        let mut fp8_send_buf: u64 = 0;
        let mut fp8_recv_buf: u64 = 0;
        let mut fp8_recv_buf_bytes: usize = 0;
        let mut fp8_send_buf_handle: Option<u64> = None;
        let mut fp8_recv_buf_handle: Option<u64> = None;
        if fp8_wire_enabled && world_size >= 2 {
            let send_bytes = FP8_SEND_BUFFER_SIZE;
            let recv_bytes = fp8_recv_buffer_size(world_size);
            // SAFETY: `&mut fp8_send_buf` is a valid aligned out-pointer in the active CUDA context.
            let s1 = unsafe { cuMemAlloc_v2(&mut fp8_send_buf, send_bytes) };
            // SAFETY: `&mut fp8_recv_buf` is a valid aligned out-pointer in the active CUDA context.
            let s2 = if s1 == 0 {
                unsafe { cuMemAlloc_v2(&mut fp8_recv_buf, recv_bytes) }
            } else {
                s1
            };
            if s1 != 0 || s2 != 0 {
                // Fail startup cleanly rather than silently falling back to BF16 on
                // just this rank (which would deadlock against peers running FP8 wire).
                comm.abort();
                // SAFETY: All device pointers and handles were created above and are owned locally.
                unsafe {
                    if fp8_send_buf != 0 {
                        cuMemFree_v2(fp8_send_buf);
                    }
                    if fp8_recv_buf != 0 {
                        cuMemFree_v2(fp8_recv_buf);
                    }
                    if recv_buffer != 0 {
                        cuMemFree_v2(recv_buffer);
                    }
                    cuMemFree_v2(barrier_buf);
                    nccl::destroy_event(compute_done_event);
                    nccl::destroy_event(comm_done_event);
                    nccl::destroy_stream(comm_stream);
                }
                anyhow::bail!(
                    "ATLAS_TP_FP8_WIRE=1 staging allocation failed (s1={s1}, s2={s2}); \
                     aborting startup to prevent asymmetric rank fallback deadlock"
                );
            }
            fp8_recv_buf_bytes = recv_bytes;
            fp8_send_buf_handle =
                Self::register_internal_buffer(&comm, fp8_send_buf, send_bytes, "fp8_send_buf");
            fp8_recv_buf_handle =
                Self::register_internal_buffer(&comm, fp8_recv_buf, recv_bytes, "fp8_recv_buf");
            let exchange_mode =
                select_fp8_wire_exchange_mode(world_size, locality, p2p_override, fp8_p2p_mode);
            tracing::info!(
                "ATLAS_TP_FP8_WIRE=1 enabled: allocated FP8 E4M3 wire staging \
                 ({} MiB send, {} MiB recv, world_size={world_size}, exchange_mode={exchange_mode:?})",
                send_bytes / (1024 * 1024),
                recv_bytes / (1024 * 1024),
            );
        }

        Ok(Self {
            instance_id: NEXT_NCCL_BACKEND_ID.fetch_add(1, Ordering::Relaxed),
            comm: Mutex::new(Some(comm)),
            barrier_lock: Mutex::new(()),
            rank,
            world_size,
            comm_stream,
            compute_done_event,
            comm_done_event,
            split_ar_in_flight: AtomicBool::new(false),
            legacy_stream: stream,
            barrier_buf,
            recv_buffer,
            recv_buffer_handle: Mutex::new(recv_buffer_handle),
            registered_handles: Mutex::new(HashMap::new()),
            symmetric_allocs: Mutex::new(HashSet::new()),
            add_kernel: AtomicU64::new(0),
            fp8_wire_enabled,
            fp8_p2p_mode,
            fp8_send_buf,
            fp8_recv_buf,
            fp8_recv_buf_bytes,
            fp8_send_buf_handle: Mutex::new(fp8_send_buf_handle),
            fp8_recv_buf_handle: Mutex::new(fp8_recv_buf_handle),
            fp8_quant_kernel: AtomicU64::new(0),
            fp8_dequant_add_kernel: AtomicU64::new(0),
            unhealthy: AtomicBool::new(false),
            reconnect_count: AtomicU64::new(0),
            master_addr: master_addr.to_owned(),
            master_port,
            locality,
            p2p_override,
        })
    }

    /// Best-effort `ncclCommRegister` for an internal persistent device staging buffer.
    fn register_internal_buffer(
        comm: &OwnedNcclComm,
        ptr: u64,
        bytes: usize,
        label: &str,
    ) -> Option<u64> {
        let mut handle: *mut c_void = ptr::null_mut();
        // SAFETY: `comm` is live, `ptr` is a valid `bytes`-byte device allocation on this rank,
        // and `&mut handle` is a valid aligned out-pointer.
        let result = unsafe {
            nccl::ncclCommRegister(comm.as_raw(), ptr as *mut c_void, bytes, &mut handle)
        };
        let drained = poll_comm_op_until_ready(
            result,
            Duration::from_secs(COLLECTIVE_TIMEOUT_SECS),
            COMM_INIT_POLL_INTERVAL,
            label,
            || {
                let mut async_err = NcclResult::Success;
                // SAFETY: `comm` is live and `&mut async_err` is a valid out-pointer.
                let q = unsafe { nccl::ncclCommGetAsyncError(comm.as_raw(), &mut async_err) };
                classify_async_error(q, async_err)
            },
            || {},
        );
        if let Err(err) = drained {
            tracing::warn!("ncclCommRegister for {label} failed (non-fatal): {err}");
            None
        } else {
            let tracked = (!handle.is_null()).then_some(handle as u64);
            tracing::info!("Registered {label} ({} KB) with NCCL", bytes / 1024);
            tracked
        }
    }

    /// Exchange transport mode for the FP8 E4M3 activation wire on this communicator.
    pub(super) const fn fp8_wire_exchange_mode(&self) -> Fp8WireExchangeMode {
        select_fp8_wire_exchange_mode(
            self.world_size,
            self.locality,
            self.p2p_override,
            self.fp8_p2p_mode,
        )
    }

    /// Returns `true` when BF16 `all_reduce` should use the opt-in FP8 E4M3 block-scaled wire.
    pub(super) fn use_fp8_wire_allreduce(&self, bytes: usize) -> bool {
        if !self.fp8_wire_enabled
            || self.fp8_send_buf == 0
            || self.fp8_recv_buf == 0
            || self.fp8_quant_kernel.load(Ordering::Relaxed) == 0
            || self.fp8_dequant_add_kernel.load(Ordering::Relaxed) == 0
        {
            return false;
        }
        fp8_wire_fits_staging(
            self.world_size,
            bytes,
            FP8_SEND_BUFFER_SIZE,
            self.fp8_recv_buf_bytes,
            self.fp8_wire_exchange_mode(),
        )
    }

    /// Multi-rank all-reduce over an FP8 E4M3 block-scaled wire while holding `self.comm.lock()`.
    pub(super) fn all_reduce_fp8_wire_locked(
        &self,
        comm: &OwnedNcclComm,
        ptr: u64,
        bytes: usize,
        stream: u64,
    ) -> Result<()> {
        let layout = crate::fp8_wire::Fp8WirePacketLayout::for_bf16_bytes(bytes)?;
        let quant_kernel = self.fp8_quant_kernel.load(Ordering::Relaxed);
        let dequant_kernel = self.fp8_dequant_add_kernel.load(Ordering::Relaxed);
        anyhow::ensure!(
            quant_kernel != 0 && dequant_kernel != 0,
            "all_reduce_fp8_wire_locked called without FP8 wire kernels"
        );

        // 1. Quantize local BF16 activations into FP8 E4M3 + FP32 block scales in `fp8_send_buf`.
        let mut p_src = ptr;
        let mut p_pkt = self.fp8_send_buf;
        let mut p_count = i32::try_from(layout.elem_count)?;
        let mut p_payload_off = i32::try_from(layout.payload_offset)?;
        let mut quant_params: [*mut c_void; 4] = [
            &mut p_src as *mut u64 as *mut c_void,
            &mut p_pkt as *mut u64 as *mut c_void,
            &mut p_count as *mut i32 as *mut c_void,
            &mut p_payload_off as *mut i32 as *mut c_void,
        ];
        // SAFETY: `quant_kernel` is `fp8_wire_quant_bf16_to_e4m3`, `quant_params` matches
        // `(u64, u64, i32, i32)`, and `self.fp8_send_buf` is serialized by `self.comm`.
        let q_status = unsafe {
            cuLaunchKernel(
                quant_kernel,
                u32::try_from(layout.num_blocks)?,
                1,
                1,
                crate::fp8_wire::FP8_WIRE_BLOCK_ELEMS as u32,
                1,
                1,
                0,
                stream,
                quant_params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if q_status != 0 {
            anyhow::bail!("cuLaunchKernel (fp8_wire_quant_bf16_to_e4m3) failed: status {q_status}");
        }

        // 2. Exchange quantized wire packets across ranks (~1.94x smaller than BF16).
        let (num_packets, skip_idx): (i32, i32) = match self.fp8_wire_exchange_mode() {
            Fp8WireExchangeMode::TwoRankP2p => {
                anyhow::ensure!(
                    self.world_size == 2 && self.rank < 2,
                    "fp8_wire TwoRankP2p invalid rank {} for world_size {}",
                    self.rank,
                    self.world_size
                );
                let partner = (1 - self.rank) as i32;
                // SAFETY: Thread-local NCCL group closed unconditionally below.
                nccl::check_nccl(unsafe { nccl::ncclGroupStart() }, "ncclGroupStart")?;
                let sr = (|| -> Result<()> {
                    let _ = nccl::check_nccl_nonblocking(
                        // SAFETY: `comm` is locked, `fp8_send_buf` covers `total_wire_bytes`, `stream` is live.
                        unsafe {
                            nccl::ncclSend(
                                self.fp8_send_buf as *const c_void,
                                layout.total_wire_bytes,
                                NcclDataType::Uint8,
                                partner,
                                comm.as_raw(),
                                stream,
                            )
                        },
                        "ncclSend (fp8_wire)",
                    )?;
                    let _ = nccl::check_nccl_nonblocking(
                        // SAFETY: `comm` is locked, `fp8_recv_buf` covers `total_wire_bytes`, `stream` is live.
                        unsafe {
                            nccl::ncclRecv(
                                self.fp8_recv_buf as *mut c_void,
                                layout.total_wire_bytes,
                                NcclDataType::Uint8,
                                partner,
                                comm.as_raw(),
                                stream,
                            )
                        },
                        "ncclRecv (fp8_wire)",
                    )?;
                    Ok(())
                })();
                // SAFETY: Balances `ncclGroupStart()`.
                let end_raw = unsafe { nccl::ncclGroupEnd() };
                let end_res = self.finish_nccl_op(comm, end_raw, "ncclGroupEnd (fp8_wire)");
                sr.and(end_res)?;
                (1, -1)
            }
            Fp8WireExchangeMode::FourRankP2p => {
                // Direct 1-hop all-to-all P2P across 4 PCIe Gen5 / NVLink GPUs in one
                // ncclGroupStart/End: 3 concurrent sends + 3 recvs into slots 0..3 of
                // `fp8_recv_buf`, eliminating AllGather synchronization overhead.
                let mut transport = NcclFp8P2pTransport {
                    backend: self,
                    comm,
                };
                execute_fp8_p2p_4rank_exchange(
                    &mut transport,
                    self.rank,
                    self.fp8_send_buf,
                    self.fp8_recv_buf,
                    layout.total_wire_bytes,
                    stream,
                )?;
                (3, -1)
            }
            Fp8WireExchangeMode::AllGather => {
                // SAFETY: `comm` is locked, `fp8_send_buf` holds `total_wire_bytes`,
                // `fp8_recv_buf` holds `world_size * total_wire_bytes`, and `stream` is live.
                let res = unsafe {
                    nccl::ncclAllGather(
                        self.fp8_send_buf as *const c_void,
                        self.fp8_recv_buf as *mut c_void,
                        layout.total_wire_bytes,
                        NcclDataType::Uint8,
                        comm.as_raw(),
                        stream,
                    )
                };
                self.finish_nccl_op(comm, res, "ncclAllGather (fp8_wire)")?;
                (i32::try_from(self.world_size)?, i32::try_from(self.rank)?)
            }
        };

        // 3. Dequantize peer packet(s) and accumulate into local BF16 `ptr` in FP32.
        let threads: u32 = 256;
        let blocks: u32 = u32::try_from(layout.elem_count)?.div_ceil(threads);
        let mut p_dst = ptr;
        let mut p_pkts = self.fp8_recv_buf;
        let mut p_cnt = i32::try_from(layout.elem_count)?;
        let mut p_off = i32::try_from(layout.payload_offset)?;
        let mut p_stride = i32::try_from(layout.total_wire_bytes)?;
        let mut p_npkt = num_packets;
        let mut p_skip = skip_idx;
        let mut dq_params: [*mut c_void; 7] = [
            &mut p_dst as *mut u64 as *mut c_void,
            &mut p_pkts as *mut u64 as *mut c_void,
            &mut p_cnt as *mut i32 as *mut c_void,
            &mut p_off as *mut i32 as *mut c_void,
            &mut p_stride as *mut i32 as *mut c_void,
            &mut p_npkt as *mut i32 as *mut c_void,
            &mut p_skip as *mut i32 as *mut c_void,
        ];
        // SAFETY: `dequant_kernel` is `fp8_wire_dequant_add_e4m3_to_bf16`, `dq_params` matches
        // `(u64, u64, i32, i32, i32, i32, i32)`, and `self.fp8_recv_buf` is serialized by `self.comm`.
        let d_status = unsafe {
            cuLaunchKernel(
                dequant_kernel,
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                dq_params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if d_status != 0 {
            anyhow::bail!(
                "cuLaunchKernel (fp8_wire_dequant_add_e4m3_to_bf16) failed: status {d_status}"
            );
        }
        Ok(())
    }

    /// Returns `true` when BF16 `all_reduce` should take the 2-rank RoCE `send/recv`
    /// + `bf16_add_inplace` path instead of native `ncclAllReduce`.
    pub(super) fn use_roce_send_recv_allreduce(&self, bytes: usize) -> bool {
        should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            world_size: self.world_size,
            locality: self.locality,
            p2p_override: self.p2p_override,
            bytes,
            recv_buffer: self.recv_buffer,
            add_kernel: self.add_kernel.load(Ordering::Relaxed),
        })
    }

    /// Log NCCL-related environment variables at init time for diagnostics.
    fn log_nccl_env_vars() {
        let vars = [
            "FLUX_SINGLE_HOST",
            "FLUX_COMM_SINGLE_HOST",
            "FLUX_CX7_ROCE",
            "FLUX_FORCE_P2P_ALLREDUCE",
            "ATLAS_TP_FP8_WIRE",
            "FLUX_TP_FP8_WIRE",
            "ATLAS_TP_FP8_P2P",
            "FLUX_TP_FP8_P2P",
            "NCCL_TIMEOUT",
            "NCCL_WATCHDOG_TIMEOUT",
            "NCCL_IB_DISABLE",
            "NCCL_IB_HCA",
            "NCCL_IB_GID_INDEX",
            "NCCL_IB_TIMEOUT",
            "NCCL_IB_RETRY_CNT",
            "NCCL_IB_QPS_PER_CONNECTION",
            "NCCL_IB_SPLIT_DATA_ON_QPS",
            "NCCL_CROSS_NIC",
            "NCCL_NET_GDR_LEVEL",
            "NCCL_SOCKET_IFNAME",
            "NCCL_ALGO",
            "NCCL_PROTO",
            "NCCL_MIN_NCHANNELS",
            "NCCL_MAX_NCHANNELS",
            "NCCL_DEBUG",
        ];
        for var in &vars {
            match std::env::var(var) {
                Ok(val) => tracing::info!("NCCL env: {var}={val}"),
                Err(_) => tracing::debug!("NCCL env: {var} not set"),
            }
        }
    }

    /// Check the NCCL communicator for asynchronous errors.
    ///
    /// Returns `true` if the communicator is healthy (`ncclSuccess` or normal non-blocking
    /// `ncclInProgress`). If a real async error is detected, sets the unhealthy flag and
    /// returns `false`.
    pub(super) fn check_async_error(&self, comm: &OwnedNcclComm) -> bool {
        let mut async_err = NcclResult::Success;
        // SAFETY: `comm` is borrowed while the caller holds `self.comm.lock()`,
        // guaranteeing a live non-null `NcclComm` with serialized access, and
        // `&mut async_err` is a valid aligned `NcclResult` out-pointer.
        let result = unsafe { nccl::ncclCommGetAsyncError(comm.as_raw(), &mut async_err) };
        match classify_async_error(result, async_err) {
            AsyncErrorState::Ready | AsyncErrorState::InProgress => true,
            AsyncErrorState::Fault(err) => {
                tracing::error!("NCCL async error detected: {err:?} — marking unhealthy");
                self.unhealthy.store(true, Ordering::Release);
                false
            }
        }
    }

    /// Abort the current communicator and re-initialize via TCP bootstrap.
    ///
    /// Both ranks must call this concurrently (the reconnect protocol
    /// mirrors the initial bootstrap). After reconnect, the recv_buffer
    /// is re-registered with the new communicator.
    fn reconnect_inner(&self) -> Result<()> {
        let mut comm_guard = self.comm.lock();

        // Double-check: another thread may have already reconnected.
        if comm_guard.is_some() && !self.unhealthy.load(Ordering::Acquire) {
            tracing::info!("NCCL communicator already recovered by another thread");
            return Ok(());
        }

        let attempt = self.reconnect_count.load(Ordering::Relaxed) + 1;
        tracing::warn!(
            "NCCL reconnect: aborting old communicator \
             (rank={}, reconnect #{})",
            self.rank,
            attempt,
        );

        // Immediately mark unhealthy, clear stale registration handles, and take
        // ownership of the dead communicator *before* any fallible step (`?`) so
        // an error during re-bootstrap never leaves a dangling `NcclComm` or stale
        // registration handles for subsequent retries or `Drop`.
        self.unhealthy.store(true, Ordering::Release);
        {
            let mut handles = self.registered_handles.lock();
            if !handles.is_empty() {
                tracing::warn!(
                    "Clearing {} stale registered buffer handles before reconnect",
                    handles.len()
                );
                handles.clear();
            }
        }
        *self.recv_buffer_handle.lock() = None;
        *self.fp8_send_buf_handle.lock() = None;
        *self.fp8_recv_buf_handle.lock() = None;

        if let Some(old_comm) = comm_guard.take() {
            let result = old_comm.abort();
            if result != NcclResult::Success {
                tracing::warn!("ncclCommAbort returned {result:?} (proceeding anyway)");
            }
        }

        // Re-bootstrap: rank 0 distributes a new unique ID.
        // Use next_reconnect_port (maps 65535 -> 1024, never 0) and a bounded timeout.
        let reconnect_port = next_reconnect_port(self.master_port);
        let reconnect_timeout = Duration::from_secs(RECONNECT_ACCEPT_TIMEOUT_SECS);
        let unique_id = if self.world_size <= 1 {
            Self::generate_unique_id()?
        } else if self.rank == 0 {
            let id = Self::generate_unique_id()?;
            Self::distribute_id(
                &id,
                &self.master_addr,
                reconnect_port,
                self.world_size,
                reconnect_timeout,
            )?;
            id
        } else {
            Self::receive_id(&self.master_addr, reconnect_port, reconnect_timeout)?
        };

        let new_comm = Self::init_comm_nonblocking(
            self.world_size,
            unique_id,
            self.rank,
            "ncclCommInitRankConfig (reconnect)",
        )?;

        // Re-register recv buffer with the new communicator and track handle for Drop.
        if should_allocate_recv_buffer(self.world_size, self.locality, self.p2p_override)
            && self.recv_buffer != 0
        {
            *self.recv_buffer_handle.lock() = Self::register_internal_buffer(
                &new_comm,
                self.recv_buffer,
                RECV_BUFFER_SIZE,
                "recv_buffer (reconnect)",
            );
        }

        if self.fp8_send_buf != 0 {
            *self.fp8_send_buf_handle.lock() = Self::register_internal_buffer(
                &new_comm,
                self.fp8_send_buf,
                FP8_SEND_BUFFER_SIZE,
                "fp8_send_buf (reconnect)",
            );
        }
        if self.fp8_recv_buf != 0 && self.fp8_recv_buf_bytes > 0 {
            *self.fp8_recv_buf_handle.lock() = Self::register_internal_buffer(
                &new_comm,
                self.fp8_recv_buf,
                self.fp8_recv_buf_bytes,
                "fp8_recv_buf (reconnect)",
            );
        }

        *comm_guard = Some(new_comm);
        self.split_ar_in_flight.store(false, Ordering::Release);
        self.unhealthy.store(false, Ordering::Release);
        self.reconnect_count.fetch_add(1, Ordering::Relaxed);

        tracing::info!(
            "NCCL reconnect successful (rank={}, total reconnects={})",
            self.rank,
            self.reconnect_count.load(Ordering::Relaxed),
        );

        Ok(())
    }

    /// 2-rank all-reduce using send/recv + local BF16 add while holding `self.comm.lock()`.
    ///
    /// For world_size == 2:
    ///   1. Group send+recv (one RDMA write each direction)
    ///   2. Local BF16 add: `ptr[i] += recv_buffer[i]`
    pub(super) fn all_reduce_2rank_locked(
        &self,
        comm: &OwnedNcclComm,
        ptr: u64,
        bytes: usize,
        stream: u64,
    ) -> Result<()> {
        anyhow::ensure!(
            bytes.is_multiple_of(2),
            "all_reduce_2rank: BF16 byte count {bytes} must be even"
        );
        anyhow::ensure!(
            bytes <= RECV_BUFFER_SIZE,
            "all_reduce_2rank: payload {bytes} exceeds RECV_BUFFER_SIZE ({RECV_BUFFER_SIZE})"
        );
        anyhow::ensure!(
            self.recv_buffer != 0,
            "all_reduce_2rank: recv_buffer is not allocated (locality={:?})",
            self.locality
        );
        anyhow::ensure!(
            self.world_size == 2 && self.rank < 2,
            "all_reduce_2rank: invalid rank {} for world_size {}",
            self.rank,
            self.world_size
        );
        let count = bytes / 2; // BF16 element count
        let partner = (1 - self.rank) as i32;

        // Paired send/recv in a group (single NCCL launch) with guaranteed ncclGroupEnd
        // and non-blocking InProgress drain BEFORE launching bf16_add_inplace.
        // SAFETY: `ncclGroupStart` begins a thread-local NCCL group closed below by `ncclGroupEnd`.
        nccl::check_nccl(unsafe { nccl::ncclGroupStart() }, "ncclGroupStart")?;
        let send_recv_res = (|| -> Result<()> {
            let _ = nccl::check_nccl_nonblocking(
                // SAFETY: `comm` is borrowed under `self.comm.lock()`, `ptr` is a caller-provided
                // device buffer of at least `bytes` (`count` BF16 elements), and `stream` is live.
                unsafe {
                    nccl::ncclSend(
                        ptr as *const c_void,
                        count,
                        NcclDataType::Bfloat16,
                        partner,
                        comm.as_raw(),
                        stream,
                    )
                },
                "ncclSend",
            )?;
            let _ = nccl::check_nccl_nonblocking(
                // SAFETY: `comm` is borrowed under `self.comm.lock()`, `self.recv_buffer` is an
                // owned `RECV_BUFFER_SIZE`-byte device buffer (`bytes <= RECV_BUFFER_SIZE`)
                // serialized by `self.comm.lock()`, and `stream` is live.
                unsafe {
                    nccl::ncclRecv(
                        self.recv_buffer as *mut c_void,
                        count,
                        NcclDataType::Bfloat16,
                        partner,
                        comm.as_raw(),
                        stream,
                    )
                },
                "ncclRecv",
            )?;
            Ok(())
        })();
        // SAFETY: Balances the `ncclGroupStart()` called unconditionally above.
        let end_raw = unsafe { nccl::ncclGroupEnd() };
        let end_res = self.finish_nccl_op(comm, end_raw, "ncclGroupEnd (all_reduce_2rank)");
        send_recv_res.and(end_res)?;

        // Local BF16 addition: ptr[i] += recv_buffer[i]
        let kernel = self.add_kernel.load(Ordering::Relaxed);
        if kernel != 0 {
            let threads: u32 = 256;
            let blocks: u32 = (count as u32).div_ceil(threads);
            let mut p_dst = ptr;
            let mut p_src = self.recv_buffer;
            let mut p_n = count as i32;
            let mut params: [*mut c_void; 3] = [
                &mut p_dst as *mut u64 as *mut c_void,
                &mut p_src as *mut u64 as *mut c_void,
                &mut p_n as *mut i32 as *mut c_void,
            ];
            // SAFETY: `kernel` was registered via `set_add_kernel` as the `bf16_add_inplace`
            // `CUfunction`, `params` points to live stack locals matching `(u64, u64, i32)` for
            // the duration of the launch call, and `self.recv_buffer` is serialized by `self.comm`.
            let status = unsafe {
                cuLaunchKernel(
                    kernel,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            if status != 0 {
                anyhow::bail!("cuLaunchKernel (bf16_add_inplace) failed: status {status}");
            }
        } else {
            anyhow::bail!("bf16_add_inplace kernel not set — call set_add_kernel() first");
        }

        Ok(())
    }

    fn generate_unique_id() -> Result<NcclUniqueId> {
        let mut id = NcclUniqueId {
            internal: [0u8; 128],
        };
        // SAFETY: `&mut id` is a valid aligned writable `NcclUniqueId` out-pointer.
        let result = unsafe { nccl::ncclGetUniqueId(&mut id) };
        nccl::check_nccl(result, "ncclGetUniqueId")?;
        Ok(id)
    }

    fn rank0_bind_addr(master_addr: &str, port: u16) -> String {
        let trimmed = master_addr.trim();
        let inner = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        if inner.parse::<std::net::Ipv6Addr>().is_ok() {
            format!("[::]:{port}")
        } else {
            format!("0.0.0.0:{port}")
        }
    }

    fn format_bootstrap_target(addr: &str, port: u16) -> String {
        let trimmed = addr.trim();
        if trimmed.parse::<std::net::Ipv6Addr>().is_ok() {
            format!("[{trimmed}]:{port}")
        } else {
            format!("{trimmed}:{port}")
        }
    }

    /// Bootstrap rank 0: bind TCP listener, accept all `world_size - 1` workers with
    /// bounded timeout and capability handshake, agree cluster-wide `(locality, fp8_wire,
    /// p2p_override, fp8_p2p_mode)`, generate `NcclUniqueId`, and broadcast the agreed
    /// config + unique ID to every worker.
    fn bootstrap_rank0(
        master_addr: &str,
        master_port: u16,
        world_size: usize,
        local_caps: LocalBootstrapCaps,
        accept_timeout: Duration,
    ) -> Result<(NcclUniqueId, AgreedBootstrapConfig)> {
        if world_size <= 1 {
            log_cx7_roce_defaults_status(local_caps.locality);
            Self::log_nccl_env_vars();
            let id = Self::generate_unique_id()?;
            let agreed = AgreedBootstrapConfig::agree(local_caps.locality, local_caps, &[]);
            return Ok((id, agreed));
        }

        let bind_addr = Self::rank0_bind_addr(master_addr, master_port);
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("Rank 0: failed to bind {bind_addr}"))?;
        listener
            .set_nonblocking(true)
            .context("Rank 0: failed to set bootstrap listener nonblocking")?;
        Self::bootstrap_rank0_with_listener(
            &listener,
            master_addr,
            world_size,
            local_caps,
            accept_timeout,
            Self::generate_unique_id,
        )
    }

    fn bootstrap_rank0_with_listener<FId>(
        listener: &TcpListener,
        master_addr: &str,
        world_size: usize,
        local_caps: LocalBootstrapCaps,
        accept_timeout: Duration,
        gen_id: FId,
    ) -> Result<(NcclUniqueId, AgreedBootstrapConfig)>
    where
        FId: FnOnce() -> Result<NcclUniqueId>,
    {
        let expected_workers = world_size.saturating_sub(1);
        let local_addr = listener.local_addr()?;
        tracing::info!("Rank 0: waiting for {expected_workers} worker(s) on {local_addr}");

        let deadline = Instant::now() + accept_timeout;
        let mut accepted_streams: Vec<(TcpStream, SocketAddr)> =
            Vec::with_capacity(expected_workers);
        let mut worker_flags: Vec<u8> = Vec::with_capacity(expected_workers);
        let mut refined_locality = local_caps.locality;

        while accepted_streams.len() < expected_workers {
            let (mut stream, peer_addr) =
                accept_with_timeout(listener, deadline, "Rank 0 bootstrap")?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                anyhow::bail!("Rank 0 bootstrap: timed out during worker handshake");
            }
            let hs_timeout = remaining.min(Duration::from_secs(10));
            if let Err(e) = stream
                .set_nodelay(true)
                .and_then(|()| stream.set_read_timeout(Some(hs_timeout)))
                .and_then(|()| stream.set_write_timeout(Some(Duration::from_secs(30))))
            {
                tracing::warn!("Rank 0 bootstrap: dropping probe from {peer_addr}: {e}");
                continue;
            }
            let mut hello = [0u8; 8];
            if let Err(e) = stream.read_exact(&mut hello) {
                tracing::warn!(
                    "Rank 0 bootstrap: dropping stray/timed-out probe from {peer_addr}: {e}"
                );
                continue;
            }
            if hello[0..4] != BOOTSTRAP_WORKER_MAGIC {
                tracing::warn!(
                    "Rank 0 bootstrap: dropping probe from {peer_addr} with invalid magic"
                );
                continue;
            }
            let updated =
                refine_rank0_locality(refined_locality, local_caps.override_mode, peer_addr.ip());
            if updated != refined_locality {
                refined_locality = updated;
                tracing::info!(
                    "Rank 0: remote peer {peer_addr} connected on worker {} despite loopback \
                     master_addr={master_addr}; switching to multi-host mode",
                    accepted_streams.len() + 1
                );
            }
            worker_flags.push(hello[4]);
            accepted_streams.push((stream, peer_addr));
        }

        let agreed = AgreedBootstrapConfig::agree(refined_locality, local_caps, &worker_flags);
        log_cx7_roce_defaults_status(agreed.locality);
        Self::log_nccl_env_vars();
        let id = gen_id()?;

        let wire_cfg = agreed.to_wire_bytes();
        let mut reply = [0u8; 136];
        reply[0..4].copy_from_slice(&BOOTSTRAP_REPLY_MAGIC);
        reply[4] = wire_cfg[0];
        reply[5] = wire_cfg[1];
        reply[8..136].copy_from_slice(&id.internal);

        for (i, (mut stream, peer_addr)) in accepted_streams.into_iter().enumerate() {
            stream
                .write_all(&reply)
                .context("Rank 0: failed to send bootstrap reply")?;
            tracing::info!(
                "Rank 0: sent agreed bootstrap config + unique ID to worker {} ({peer_addr})",
                i + 1
            );
        }
        Ok((id, agreed))
    }

    /// Non-zero rank: connect to rank 0, send local capability flags, and receive
    /// the cluster-agreed config + `NcclUniqueId`.
    fn receive_bootstrap(
        addr: &str,
        port: u16,
        local_caps: LocalBootstrapCaps,
        timeout: Duration,
    ) -> Result<(NcclUniqueId, AgreedBootstrapConfig)> {
        let target = Self::format_bootstrap_target(addr, port);
        tracing::info!("Rank N: connecting to master bootstrap at {target}");
        let mut connected = connect_tcp_with_retry(
            &target,
            timeout,
            Duration::from_secs(3),
            Duration::from_secs(1),
            "Rank N bootstrap",
        )?;
        let _ = connected.set_nodelay(true);
        let _ = connected.set_write_timeout(Some(Duration::from_secs(30)));
        let _ = connected.set_read_timeout(Some(Duration::from_secs(120)));

        let mut hello = [0u8; 8];
        hello[0..4].copy_from_slice(&BOOTSTRAP_WORKER_MAGIC);
        hello[4] = local_caps.to_worker_flags();
        connected
            .write_all(&hello)
            .context("Failed to send worker capability hello to rank 0")?;

        let mut reply = [0u8; 136];
        connected
            .read_exact(&mut reply)
            .context("Failed to receive bootstrap reply from rank 0")?;
        anyhow::ensure!(
            reply[0..4] == BOOTSTRAP_REPLY_MAGIC,
            "Invalid bootstrap reply magic from rank 0"
        );
        let agreed = AgreedBootstrapConfig::from_wire_bytes(reply[4], reply[5])?;
        let mut id = NcclUniqueId {
            internal: [0u8; 128],
        };
        id.internal.copy_from_slice(&reply[8..136]);
        tracing::info!("Received agreed NCCL config ({agreed:?}) + unique ID from master");
        Ok((id, agreed))
    }

    /// Rank 0 (reconnect): listen with bounded timeout, accept `(world_size - 1)`
    /// connections, and send the new unique ID.
    fn distribute_id(
        id: &NcclUniqueId,
        addr: &str,
        port: u16,
        world_size: usize,
        accept_timeout: Duration,
    ) -> Result<()> {
        if world_size <= 1 {
            return Ok(());
        }
        let bind_addr = Self::rank0_bind_addr(addr, port);
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("Rank 0: failed to bind {bind_addr}"))?;
        listener
            .set_nonblocking(true)
            .context("Rank 0: failed to set reconnect listener nonblocking")?;
        let expected_workers = world_size - 1;
        tracing::info!("Rank 0: waiting for {expected_workers} worker(s) on {bind_addr}");
        let deadline = Instant::now() + accept_timeout;

        for i in 0..expected_workers {
            let (mut stream, peer_addr) =
                accept_with_timeout(&listener, deadline, "Rank 0 distribute_id")?;
            let _ = stream.set_nodelay(true);
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            stream
                .write_all(&id.internal)
                .context("Rank 0: failed to send unique ID")?;
            tracing::info!("Rank 0: sent unique ID to worker {} ({})", i + 1, peer_addr);
        }
        Ok(())
    }

    /// Non-zero rank (reconnect): connect to rank 0, receive the new unique ID.
    fn receive_id(addr: &str, port: u16, timeout: Duration) -> Result<NcclUniqueId> {
        let target = Self::format_bootstrap_target(addr, port);
        tracing::info!("Rank N: connecting to master at {target}");
        let mut connected = connect_tcp_with_retry(
            &target,
            timeout,
            Duration::from_secs(3),
            Duration::from_secs(1),
            "Rank N receive_id",
        )?;

        let mut id = NcclUniqueId {
            internal: [0u8; 128],
        };
        let _ = connected.set_nodelay(true);
        let _ = connected.set_read_timeout(Some(Duration::from_secs(120)));
        connected
            .read_exact(&mut id.internal)
            .context("Failed to receive unique ID from rank 0")?;
        tracing::info!("Received NCCL unique ID from master");
        Ok(id)
    }
}

/// Abstract teardown operations so `NcclBackend::drop`'s safety-critical ordering
/// (unhealthy -> abort first; healthy -> sync streams -> deregister MRs ->
/// finalize/destroy comm -> free buffers -> destroy events & streams) is unit-tested.
trait DropSequenceOps {
    fn sync_streams(&mut self) -> bool;
    fn deregister_mrs(&mut self);
    fn clear_mrs(&mut self);
    fn finalize_and_destroy_comm(&mut self);
    fn abort_comm(&mut self);
    fn free_buffers(&mut self);
    fn destroy_events_and_stream(&mut self);
}

fn execute_nccl_drop_sequence<D: DropSequenceOps>(has_comm: bool, unhealthy: bool, ops: &mut D) {
    if has_comm {
        if unhealthy {
            // Unhealthy comm: ncclCommDestroy may hang indefinitely; abort FIRST so
            // in-flight RDMA/kernel ops are torn down before freeing GPU memory.
            ops.abort_comm();
            ops.clear_mrs();
        } else if ops.sync_streams() {
            // Healthy comm: wait for all in-flight GPU work BEFORE deregistering MRs,
            // then finalize+destroy comm BEFORE freeing device buffers/streams.
            ops.deregister_mrs();
            ops.finalize_and_destroy_comm();
        } else {
            // Stream sync failed: abort comm instead of blocking in destroy.
            ops.abort_comm();
            ops.clear_mrs();
        }
    } else {
        ops.clear_mrs();
    }
    ops.free_buffers();
    ops.destroy_events_and_stream();
}

impl Drop for NcclBackend {
    fn drop(&mut self) {
        let instance_id = self.instance_id;
        let _ = NCCL_GROUP_STATE.try_with(|cell| {
            cell.borrow_mut().remove(&instance_id);
        });

        let mut comm = self.comm.get_mut().take();
        let unhealthy = self.unhealthy.load(Ordering::Acquire);
        let has_comm = comm.is_some();

        struct LiveDropOps<'a> {
            backend: &'a mut NcclBackend,
            comm: &'a mut Option<OwnedNcclComm>,
        }

        impl DropSequenceOps for LiveDropOps<'_> {
            fn sync_streams(&mut self) -> bool {
                let mut ok = true;
                if self.backend.comm_stream != 0 {
                    // SAFETY: `comm_stream` is owned by `self.backend` and still live.
                    if unsafe { nccl::sync_stream(self.backend.comm_stream) }.is_err() {
                        ok = false;
                    }
                }
                // SAFETY: `legacy_stream` is `0` or a live stream from backend construction.
                if unsafe { nccl::sync_stream(self.backend.legacy_stream) }.is_err() {
                    ok = false;
                }
                ok
            }

            fn deregister_mrs(&mut self) {
                let Some(ref live_comm) = *self.comm else {
                    self.clear_mrs();
                    return;
                };
                let dereg = |h: u64| {
                    // SAFETY: `live_comm` is still live and `h` was returned by `ncclCommRegister`
                    // on this communicator and streams have already been synced.
                    let res =
                        unsafe { nccl::ncclCommDeregister(live_comm.as_raw(), h as *mut c_void) };
                    let _ = poll_comm_op_until_ready(
                        res,
                        Duration::from_secs(COMM_FINALIZE_TIMEOUT_SECS),
                        COMM_INIT_POLL_INTERVAL,
                        "ncclCommDeregister (drop)",
                        || {
                            let mut async_err = NcclResult::Success;
                            // SAFETY: `live_comm` is live and `&mut async_err` is valid.
                            let q = unsafe {
                                nccl::ncclCommGetAsyncError(live_comm.as_raw(), &mut async_err)
                            };
                            classify_async_error(q, async_err)
                        },
                        || {},
                    );
                };
                if let Some(h) = self.backend.recv_buffer_handle.lock().take() {
                    dereg(h);
                }
                if let Some(h) = self.backend.fp8_send_buf_handle.lock().take() {
                    dereg(h);
                }
                if let Some(h) = self.backend.fp8_recv_buf_handle.lock().take() {
                    dereg(h);
                }
                let mut handles = self.backend.registered_handles.lock();
                for (handle, count) in handles.drain() {
                    for _ in 0..count {
                        dereg(handle);
                    }
                }
            }

            fn clear_mrs(&mut self) {
                *self.backend.recv_buffer_handle.lock() = None;
                *self.backend.fp8_send_buf_handle.lock() = None;
                *self.backend.fp8_recv_buf_handle.lock() = None;
                self.backend.registered_handles.lock().clear();
            }

            fn finalize_and_destroy_comm(&mut self) {
                if let Some(live_comm) = self.comm.take() {
                    let _ = live_comm
                        .finalize_and_destroy(Duration::from_secs(COMM_FINALIZE_TIMEOUT_SECS));
                }
            }

            fn abort_comm(&mut self) {
                if let Some(live_comm) = self.comm.take() {
                    let _ = live_comm.abort();
                }
            }

            fn free_buffers(&mut self) {
                let mut sym = self.backend.symmetric_allocs.lock();
                if !sym.is_empty() {
                    tracing::warn!(
                        "NcclBackend::drop freeing {} unfreed symmetric_alloc buffer(s)",
                        sym.len()
                    );
                    for ptr in sym.drain() {
                        // SAFETY: Each pointer in `symmetric_allocs` came from `nccl_mem_alloc`
                        // and has not yet been freed via `symmetric_free`.
                        let _ = unsafe { nccl::nccl_mem_free(ptr as *mut c_void) };
                    }
                }
                drop(sym);

                if self.backend.barrier_buf != 0 {
                    // SAFETY: Allocated via `cuMemAlloc_v2` in `NcclBackend::new`; comm is destroyed.
                    unsafe { cuMemFree_v2(self.backend.barrier_buf) };
                }
                if self.backend.recv_buffer != 0 {
                    // SAFETY: Allocated via `cuMemAlloc_v2` in `NcclBackend::new`; comm is destroyed.
                    unsafe { cuMemFree_v2(self.backend.recv_buffer) };
                }
                if self.backend.fp8_send_buf != 0 {
                    // SAFETY: Allocated via `cuMemAlloc_v2` in `NcclBackend::new`; comm is destroyed.
                    unsafe { cuMemFree_v2(self.backend.fp8_send_buf) };
                }
                if self.backend.fp8_recv_buf != 0 {
                    // SAFETY: Allocated via `cuMemAlloc_v2` in `NcclBackend::new`; comm is destroyed.
                    unsafe { cuMemFree_v2(self.backend.fp8_recv_buf) };
                }
            }

            fn destroy_events_and_stream(&mut self) {
                // SAFETY: `NcclBackend` owns `compute_done_event`, `comm_done_event`,
                // and `comm_stream` and destroys each once after comm teardown.
                unsafe {
                    nccl::destroy_event(self.backend.compute_done_event);
                    nccl::destroy_event(self.backend.comm_done_event);
                    nccl::destroy_stream(self.backend.comm_stream);
                }
            }
        }

        let mut ops = LiveDropOps {
            backend: self,
            comm: &mut comm,
        };
        execute_nccl_drop_sequence(has_comm, unhealthy, &mut ops);
    }
}

mod comm_impl;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_resolve_cx7_roce_defaults_sets_only_unset_vars() {
        let all_missing = resolve_cx7_roce_defaults(|_| None);
        assert_eq!(
            all_missing,
            vec![
                ("NCCL_IB_QPS_PER_CONNECTION", "4"),
                ("NCCL_IB_SPLIT_DATA_ON_QPS", "0"),
                ("NCCL_PROTO", "LL,Simple"),
            ]
        );

        let partial = resolve_cx7_roce_defaults(|key| match key {
            "NCCL_PROTO" => Some("Simple".to_string()),
            "NCCL_IB_QPS_PER_CONNECTION" => Some("8".to_string()),
            _ => None,
        });
        assert_eq!(partial, vec![("NCCL_IB_SPLIT_DATA_ON_QPS", "0")]);

        let all_set = resolve_cx7_roce_defaults(|_| Some("custom".to_string()));
        assert!(all_set.is_empty());
    }

    #[test]
    fn test_is_single_host_addr_loopback_vs_routable_and_wildcard() {
        for addr in [
            "127.0.0.1",
            " 127.0.0.1 ",
            "127.0.1.1",
            "localhost",
            "LOCALHOST",
            "::1",
            "[::1]",
            "::ffff:127.0.0.1",
            "[::ffff:127.0.0.1]",
        ] {
            assert!(
                is_single_host_addr(addr),
                "expected loopback addr {addr:?} to be single-host"
            );
        }

        for addr in [
            "",
            "   ",
            "0.0.0.0",
            "::",
            "[::]",
            "10.0.0.1",
            "192.168.1.10",
            "172.16.0.5",
            "spark-node-0",
            "[127.0.0.1]",
            "[localhost]",
        ] {
            assert!(
                !is_single_host_addr(addr),
                "expected non-loopback/wildcard addr {addr:?} NOT to be single-host"
            );
        }
    }

    #[test]
    fn test_resolve_host_locality_and_rank0_peer_refinement() {
        let empty = |_: &str| None;
        assert_eq!(
            resolve_host_locality("127.0.0.1", empty),
            HostLocality::SingleHost
        );
        assert_eq!(
            resolve_host_locality("localhost", empty),
            HostLocality::SingleHost
        );
        assert_eq!(
            resolve_host_locality("0.0.0.0", empty),
            HostLocality::MultiHost
        );
        assert_eq!(
            resolve_host_locality("10.0.0.1", empty),
            HostLocality::MultiHost
        );

        // Explicit FLUX_SINGLE_HOST / FLUX_COMM_SINGLE_HOST overrides non-loopback addr.
        assert_eq!(
            resolve_host_locality("0.0.0.0", |k| {
                (k == "FLUX_SINGLE_HOST").then(|| "1".to_string())
            }),
            HostLocality::SingleHost
        );
        assert_eq!(
            resolve_host_locality("192.168.1.20", |k| {
                (k == "FLUX_COMM_SINGLE_HOST").then(|| "true".to_string())
            }),
            HostLocality::SingleHost
        );
        // Explicit FLUX_SINGLE_HOST=0 or FLUX_CX7_ROCE=1 forces MultiHost even on loopback.
        assert_eq!(
            resolve_host_locality("127.0.0.1", |k| {
                (k == "FLUX_SINGLE_HOST").then(|| "0".to_string())
            }),
            HostLocality::MultiHost
        );
        assert_eq!(
            resolve_host_locality("127.0.0.1", |k| {
                (k == "FLUX_CX7_ROCE").then(|| "1".to_string())
            }),
            HostLocality::MultiHost
        );

        // Rank 0 peer refinement: auto-detected loopback downgrades when remote peer connects.
        let loopback_v4: std::net::IpAddr = "127.0.0.1".parse().expect("valid v4");
        let loopback_v6: std::net::IpAddr = "::1".parse().expect("valid v6");
        let remote_lan: std::net::IpAddr = "10.0.0.2".parse().expect("valid lan");
        assert_eq!(
            refine_rank0_locality(
                HostLocality::SingleHost,
                LocalityOverride::Auto,
                loopback_v4
            ),
            HostLocality::SingleHost
        );
        assert_eq!(
            refine_rank0_locality(
                HostLocality::SingleHost,
                LocalityOverride::Auto,
                loopback_v6
            ),
            HostLocality::SingleHost
        );
        assert_eq!(
            refine_rank0_locality(HostLocality::SingleHost, LocalityOverride::Auto, remote_lan),
            HostLocality::MultiHost
        );
        // Explicit override is preserved even if peer IP is non-loopback.
        assert_eq!(
            refine_rank0_locality(
                HostLocality::SingleHost,
                LocalityOverride::Explicit(HostLocality::SingleHost),
                remote_lan,
            ),
            HostLocality::SingleHost
        );
    }

    #[test]
    fn test_should_apply_cx7_roce_defaults_respects_locality_and_overrides() {
        let empty = |_: &str| None;
        // Single-host skips CX-7 RoCE defaults so NCCL retains LL128 + P2P/NVLink.
        assert!(!should_apply_cx7_roce_defaults(
            HostLocality::SingleHost,
            empty
        ));
        // Multi-host applies CX-7 RoCE defaults for unset keys.
        assert!(should_apply_cx7_roce_defaults(
            HostLocality::MultiHost,
            empty
        ));
        // Explicit FLUX_CX7_ROCE=1 enables defaults even on single-host.
        assert!(should_apply_cx7_roce_defaults(
            HostLocality::SingleHost,
            |k| (k == "FLUX_CX7_ROCE").then(|| "1".to_string())
        ));
        // Explicit FLUX_CX7_ROCE=0 suppresses defaults even on multi-host.
        assert!(!should_apply_cx7_roce_defaults(
            HostLocality::MultiHost,
            |k| (k == "FLUX_CX7_ROCE").then(|| "0".to_string())
        ));
    }

    #[test]
    fn test_should_allocate_recv_buffer_multi_rank() {
        // Multi-host keeps 64 MiB recv_buffer for all multi-rank worlds (world_size >= 2).
        assert!(!should_allocate_recv_buffer(
            0,
            HostLocality::MultiHost,
            P2pAllReduceOverride::Auto
        ));
        assert!(!should_allocate_recv_buffer(
            1,
            HostLocality::MultiHost,
            P2pAllReduceOverride::Auto
        ));
        for world_size in [2usize, 3, 4, 8] {
            assert!(
                should_allocate_recv_buffer(
                    world_size,
                    HostLocality::MultiHost,
                    P2pAllReduceOverride::Auto
                ),
                "multi-host world_size={world_size} must allocate recv_buffer"
            );
        }

        // Single-host skips 64 MiB recv_buffer unless world_size == 2 + ForceP2p.
        for world_size in [0usize, 1, 2, 3, 4, 8] {
            assert!(
                !should_allocate_recv_buffer(
                    world_size,
                    HostLocality::SingleHost,
                    P2pAllReduceOverride::Auto
                ),
                "single-host auto world_size={world_size} must skip recv_buffer"
            );
        }
        assert!(should_allocate_recv_buffer(
            2,
            HostLocality::SingleHost,
            P2pAllReduceOverride::ForceP2p
        ));
        assert!(!should_allocate_recv_buffer(
            4,
            HostLocality::SingleHost,
            P2pAllReduceOverride::ForceP2p
        ));
    }

    #[test]
    fn test_should_use_roce_send_recv_allreduce_dispatch() {
        let base = AllReduceDispatchCtx {
            world_size: 2,
            locality: HostLocality::MultiHost,
            p2p_override: P2pAllReduceOverride::Auto,
            bytes: 12_288,
            recv_buffer: 0x1000,
            add_kernel: 0x2000,
        };
        // Multi-host 2-rank uses RoCE send/recv + bf16_add_inplace fast path.
        assert!(should_use_roce_send_recv_allreduce(base));
        assert!(should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            bytes: RECV_BUFFER_SIZE,
            ..base
        }));
        // Oversized, zero-byte, missing buffer/kernel, or non-2-rank falls back to ncclAllReduce.
        assert!(!should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            bytes: RECV_BUFFER_SIZE + 2,
            ..base
        }));
        assert!(!should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            bytes: 0,
            ..base
        }));
        assert!(!should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            recv_buffer: 0,
            ..base
        }));
        assert!(!should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            add_kernel: 0,
            ..base
        }));
        assert!(!should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            world_size: 4,
            ..base
        }));

        // Single-host 2-rank routes directly to native ncclAllReduce by default.
        assert!(!should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            locality: HostLocality::SingleHost,
            ..base
        }));
        // Single-host 2-rank with FLUX_FORCE_P2P_ALLREDUCE=1 re-enables send/recv path.
        assert!(should_use_roce_send_recv_allreduce(AllReduceDispatchCtx {
            locality: HostLocality::SingleHost,
            p2p_override: P2pAllReduceOverride::ForceP2p,
            ..base
        }));
    }

    #[test]
    fn test_resolve_p2p_allreduce_override_env_keys() {
        assert_eq!(
            resolve_p2p_allreduce_override(|_| None),
            P2pAllReduceOverride::Auto
        );
        assert_eq!(
            resolve_p2p_allreduce_override(
                |k| (k == "FLUX_FORCE_P2P_ALLREDUCE").then(|| "0".to_string())
            ),
            P2pAllReduceOverride::Auto
        );
        assert_eq!(
            resolve_p2p_allreduce_override(
                |k| (k == "FLUX_FORCE_P2P_ALLREDUCE").then(|| "1".to_string())
            ),
            P2pAllReduceOverride::ForceP2p
        );
        assert_eq!(
            resolve_p2p_allreduce_override(
                |k| (k == "ATLAS_FORCE_P2P_ALLREDUCE").then(|| "true".to_string())
            ),
            P2pAllReduceOverride::ForceP2p
        );
        assert_eq!(
            resolve_p2p_allreduce_override(
                |k| (k == "FLUX_FORCE_P2P_ALLREDUCE").then(|| "invalid".to_string())
            ),
            P2pAllReduceOverride::Auto
        );
    }

    #[test]
    fn test_bootstrap_addr_formatting_handles_ipv4_and_ipv6() {
        assert_eq!(
            NcclBackend::rank0_bind_addr("127.0.0.1", 29500),
            "0.0.0.0:29500"
        );
        assert_eq!(
            NcclBackend::rank0_bind_addr("localhost", 29500),
            "0.0.0.0:29500"
        );
        assert_eq!(
            NcclBackend::rank0_bind_addr("10.0.0.1", 29500),
            "0.0.0.0:29500"
        );
        assert_eq!(NcclBackend::rank0_bind_addr("::1", 29500), "[::]:29500");
        assert_eq!(NcclBackend::rank0_bind_addr("[::1]", 29500), "[::]:29500");

        assert_eq!(
            NcclBackend::format_bootstrap_target("127.0.0.1", 29500),
            "127.0.0.1:29500"
        );
        assert_eq!(
            NcclBackend::format_bootstrap_target("::1", 29500),
            "[::1]:29500"
        );
        assert_eq!(
            NcclBackend::format_bootstrap_target("[::1]", 29500),
            "[::1]:29500"
        );
    }

    #[test]
    fn test_poll_comm_init_success_and_in_progress() {
        let mut aborted = false;
        poll_comm_init_until_ready(
            NcclResult::Success,
            Duration::from_millis(50),
            Duration::ZERO,
            "test_immediate",
            || Ok(NcclResult::Success),
            || aborted = true,
        )
        .expect("immediate Success must return Ok");
        assert!(!aborted);

        let mut polls = 0usize;
        let mut aborted2 = false;
        poll_comm_init_until_ready(
            NcclResult::InProgress,
            Duration::from_millis(50),
            Duration::ZERO,
            "test_in_progress",
            || {
                polls += 1;
                if polls < 4 {
                    Ok(NcclResult::InProgress)
                } else {
                    Ok(NcclResult::Success)
                }
            },
            || aborted2 = true,
        )
        .expect("InProgress resolving to Success must return Ok");
        assert_eq!(polls, 4);
        assert!(!aborted2);
    }

    #[test]
    fn test_poll_comm_init_aborts_on_error_and_timeout() {
        let mut aborted_err = false;
        let err = poll_comm_init_until_ready(
            NcclResult::InProgress,
            Duration::from_millis(50),
            Duration::ZERO,
            "test_async_err",
            || Ok(NcclResult::RemoteError),
            || aborted_err = true,
        );
        assert!(err.is_err());
        assert!(aborted_err, "async error during init must abort comm");

        let mut aborted_timeout = false;
        let timeout_res = poll_comm_init_until_ready(
            NcclResult::InProgress,
            Duration::ZERO,
            Duration::ZERO,
            "test_timeout",
            || Ok(NcclResult::InProgress),
            || aborted_timeout = true,
        );
        assert!(timeout_res.is_err());
        assert!(aborted_timeout, "init timeout must abort comm");
    }

    #[test]
    fn test_tracked_handle_validation_rejects_null_unknown_and_double_free() {
        let reg = Mutex::new(HashSet::new());
        assert!(take_tracked_handle(&reg, 0, "symmetric_free").is_err());
        assert!(take_tracked_handle(&reg, 0x1000, "symmetric_free").is_err());

        reg.lock().insert(0x2000);
        take_tracked_handle(&reg, 0x2000, "symmetric_free")
            .expect("live handle must be removed once");
        assert!(
            take_tracked_handle(&reg, 0x2000, "symmetric_free").is_err(),
            "second removal (double-free) must fail"
        );
    }

    #[test]
    fn test_owned_nccl_comm_rejects_null_and_none() {
        assert!(OwnedNcclComm::new(ptr::null_mut()).is_err());
        assert!(NcclBackend::require_comm(&None, "unit_test").is_err());
    }

    #[test]
    fn test_should_use_fp8_p2p_ring_topology_and_overrides() {
        // World sizes other than 4 never select the 4-rank P2P ring.
        for ws in [0usize, 1, 2, 3, 8] {
            assert!(!should_use_fp8_p2p_ring(
                ws,
                HostLocality::SingleHost,
                P2pAllReduceOverride::ForceP2p,
                Fp8P2pWireMode::Enabled,
            ));
        }

        // Single-host world_size == 4 requires either ForceP2p or ATLAS_TP_FP8_P2P=1.
        assert!(!should_use_fp8_p2p_ring(
            4,
            HostLocality::SingleHost,
            P2pAllReduceOverride::Auto,
            Fp8P2pWireMode::Auto,
        ));
        assert!(should_use_fp8_p2p_ring(
            4,
            HostLocality::SingleHost,
            P2pAllReduceOverride::ForceP2p,
            Fp8P2pWireMode::Auto,
        ));
        assert!(should_use_fp8_p2p_ring(
            4,
            HostLocality::SingleHost,
            P2pAllReduceOverride::Auto,
            Fp8P2pWireMode::Enabled,
        ));
        assert!(should_use_fp8_p2p_ring(
            4,
            HostLocality::SingleHost,
            P2pAllReduceOverride::ForceP2p,
            Fp8P2pWireMode::Enabled,
        ));

        // Multi-host 4-rank stays on ncclAllGather.
        assert!(!should_use_fp8_p2p_ring(
            4,
            HostLocality::MultiHost,
            P2pAllReduceOverride::ForceP2p,
            Fp8P2pWireMode::Enabled,
        ));

        // Mode selection covers TwoRankP2p, FourRankP2p, and AllGather.
        assert_eq!(
            select_fp8_wire_exchange_mode(
                2,
                HostLocality::SingleHost,
                P2pAllReduceOverride::Auto,
                Fp8P2pWireMode::Auto,
            ),
            Fp8WireExchangeMode::TwoRankP2p
        );
        assert_eq!(
            select_fp8_wire_exchange_mode(
                4,
                HostLocality::SingleHost,
                P2pAllReduceOverride::Auto,
                Fp8P2pWireMode::Enabled,
            ),
            Fp8WireExchangeMode::FourRankP2p
        );
        assert_eq!(
            select_fp8_wire_exchange_mode(
                4,
                HostLocality::SingleHost,
                P2pAllReduceOverride::Auto,
                Fp8P2pWireMode::Auto,
            ),
            Fp8WireExchangeMode::AllGather
        );
    }

    #[test]
    fn test_tp4_fp8_wire_staging_capacity_covers_48mib_bf16_prefill() {
        assert_eq!(FP8_SEND_BUFFER_SIZE, 32 * 1024 * 1024);
        assert_eq!(fp8_recv_buffer_size(1), 64 * 1024 * 1024);
        assert_eq!(fp8_recv_buffer_size(2), 64 * 1024 * 1024);
        assert_eq!(fp8_recv_buffer_size(4), 128 * 1024 * 1024);
        assert_eq!(fp8_recv_buffer_size(8), 256 * 1024 * 1024);

        let prefill_48mib_bf16 = 4096 * 6144 * 2;
        assert_eq!(prefill_48mib_bf16, 48 * 1024 * 1024);

        // With scaled 128 MiB recv staging, 48 MiB BF16 fits on TP=4 for both P2P and AllGather.
        assert!(fp8_wire_fits_staging(
            4,
            prefill_48mib_bf16,
            FP8_SEND_BUFFER_SIZE,
            fp8_recv_buffer_size(4),
            Fp8WireExchangeMode::FourRankP2p,
        ));
        assert!(fp8_wire_fits_staging(
            4,
            prefill_48mib_bf16,
            FP8_SEND_BUFFER_SIZE,
            fp8_recv_buffer_size(4),
            Fp8WireExchangeMode::AllGather,
        ));
        // Previously hardcoded 64 MiB recv staging could NOT fit 48 MiB BF16 on TP=4!
        assert!(!fp8_wire_fits_staging(
            4,
            prefill_48mib_bf16,
            FP8_SEND_BUFFER_SIZE,
            RECV_BUFFER_SIZE,
            Fp8WireExchangeMode::AllGather,
        ));
        assert!(!fp8_wire_fits_staging(
            4,
            prefill_48mib_bf16,
            FP8_SEND_BUFFER_SIZE,
            RECV_BUFFER_SIZE,
            Fp8WireExchangeMode::FourRankP2p,
        ));

        // 64 MiB BF16 exceeds the 32 MiB send staging buffer (~33 MiB wire with FP32 scales).
        assert!(!fp8_wire_fits_staging(
            4,
            64 * 1024 * 1024,
            FP8_SEND_BUFFER_SIZE,
            fp8_recv_buffer_size(4),
            Fp8WireExchangeMode::FourRankP2p,
        ));
    }

    #[test]
    fn test_tp4_fp8_p2p_peer_ordering_byte_exact_and_group_balance() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        enum P2pOp {
            GroupStart,
            GroupEnd,
            Send {
                ptr: u64,
                bytes: usize,
                peer: usize,
                stream: u64,
            },
            Recv {
                ptr: u64,
                bytes: usize,
                peer: usize,
                stream: u64,
            },
        }

        struct MockFp8P2p {
            ops: Vec<P2pOp>,
            group_depth: isize,
            fail_on_op: Option<usize>,
            p2p_ops: usize,
        }

        impl MockFp8P2p {
            fn new(fail_on_op: Option<usize>) -> Self {
                Self {
                    ops: Vec::new(),
                    group_depth: 0,
                    fail_on_op,
                    p2p_ops: 0,
                }
            }
        }

        impl Fp8P2pTransport for MockFp8P2p {
            fn group_start(&mut self) -> Result<()> {
                self.group_depth += 1;
                self.ops.push(P2pOp::GroupStart);
                Ok(())
            }

            fn group_end(&mut self) -> Result<()> {
                self.group_depth -= 1;
                self.ops.push(P2pOp::GroupEnd);
                Ok(())
            }

            fn send(&mut self, ptr: u64, bytes: usize, peer: usize, stream: u64) -> Result<()> {
                let idx = self.p2p_ops;
                self.p2p_ops += 1;
                if self.fail_on_op == Some(idx) {
                    anyhow::bail!("injected fp8 p2p send failure at {idx}");
                }
                self.ops.push(P2pOp::Send {
                    ptr,
                    bytes,
                    peer,
                    stream,
                });
                Ok(())
            }

            fn recv(&mut self, ptr: u64, bytes: usize, peer: usize, stream: u64) -> Result<()> {
                let idx = self.p2p_ops;
                self.p2p_ops += 1;
                if self.fail_on_op == Some(idx) {
                    anyhow::bail!("injected fp8 p2p recv failure at {idx}");
                }
                self.ops.push(P2pOp::Recv {
                    ptr,
                    bytes,
                    peer,
                    stream,
                });
                Ok(())
            }
        }

        assert!(fp8_p2p_4rank_exchange_plan(4).is_err());

        let packet_bytes = 5280usize;
        let send_base = 0u64;
        let recv_base = packet_bytes as u64;
        let mut mem: Vec<Vec<u8>> = (0..4)
            .map(|r| {
                let mut buf = vec![0u8; packet_bytes * 4];
                for (i, b) in buf[..packet_bytes].iter_mut().enumerate() {
                    *b = ((r * 53 + i * 17 + 11) & 0xFF) as u8;
                }
                buf
            })
            .collect();

        let mut all_ops = Vec::new();
        for rank in 0..4 {
            let mut tr = MockFp8P2p::new(None);
            execute_fp8_p2p_4rank_exchange(&mut tr, rank, send_base, recv_base, packet_bytes, 42)
                .expect("4-rank FP8 P2P exchange must succeed");
            assert_eq!(tr.group_depth, 0);
            assert_eq!(tr.ops.first(), Some(&P2pOp::GroupStart));
            assert_eq!(tr.ops.last(), Some(&P2pOp::GroupEnd));
            // 1 GroupStart + 3*(Send + Recv) + 1 GroupEnd = 8 ops.
            assert_eq!(tr.ops.len(), 8);
            all_ops.push(tr.ops);
        }

        // Snapshot all in-flight sends and match against recvs across all 4 ranks.
        let mut in_flight: Vec<(usize, usize, Vec<u8>)> = Vec::new();
        for (rank, ops) in all_ops.iter().enumerate() {
            for op in ops {
                if let P2pOp::Send {
                    ptr, bytes, peer, ..
                } = op
                {
                    assert_ne!(*peer, rank, "self-send forbidden");
                    let p = *ptr as usize;
                    in_flight.push((rank, *peer, mem[rank][p..p + *bytes].to_vec()));
                }
            }
        }
        assert_eq!(in_flight.len(), 12, "4 ranks x 3 peers = 12 P2P sends");

        for (rank, ops) in all_ops.iter().enumerate() {
            let mut seen_peers = HashSet::new();
            let mut seen_slots = HashSet::new();
            for op in ops {
                if let P2pOp::Recv {
                    ptr, bytes, peer, ..
                } = op
                {
                    assert_ne!(*peer, rank, "self-recv forbidden");
                    assert!(seen_peers.insert(*peer), "duplicate recv from peer {peer}");
                    let slot_idx = (*ptr - recv_base) as usize / packet_bytes;
                    assert!(slot_idx < 3, "recv slot {slot_idx} must be in 0..3");
                    assert!(
                        seen_slots.insert(slot_idx),
                        "duplicate recv slot {slot_idx}"
                    );

                    let pos = in_flight
                        .iter()
                        .position(|(src, dst, data)| {
                            *src == *peer && *dst == rank && data.len() == *bytes
                        })
                        .expect("every recv must match a unique in-flight send");
                    let (_, _, payload) = in_flight.remove(pos);
                    let p = *ptr as usize;
                    mem[rank][p..p + *bytes].copy_from_slice(&payload);
                }
            }
            assert_eq!(seen_peers.len(), 3);
            assert_eq!(seen_slots.len(), 3);
        }
        assert!(in_flight.is_empty(), "all 12 sends must be consumed");

        // Verify each rank's 3 recv slots contain the exact expected peer packets.
        for rank in 0..4 {
            let plan = fp8_p2p_4rank_exchange_plan(rank).unwrap();
            for (slot_idx, _, recv_peer) in plan {
                let dst_off = recv_base as usize + slot_idx * packet_bytes;
                assert_eq!(
                    &mem[rank][dst_off..dst_off + packet_bytes],
                    &mem[recv_peer][..packet_bytes],
                    "rank {rank} slot {slot_idx} must hold exact packet from peer {recv_peer}"
                );
            }
        }

        // Verify group_end always balances group_start when any P2P call fails mid-group.
        for fail_idx in 0..6 {
            let mut tr = MockFp8P2p::new(Some(fail_idx));
            let res =
                execute_fp8_p2p_4rank_exchange(&mut tr, 0, send_base, recv_base, packet_bytes, 42);
            assert!(res.is_err());
            assert_eq!(
                tr.group_depth, 0,
                "group_end must balance group_start when op {fail_idx} fails"
            );
        }
    }

    #[test]
    fn test_validate_rank_and_world_size_and_reconnect_port() {
        assert!(validate_rank_and_world_size(0, 0).is_err());
        assert!(validate_rank_and_world_size(1, 1).is_err());
        assert!(validate_rank_and_world_size(2, 2).is_err());
        assert!(validate_rank_and_world_size(0, (i32::MAX as usize) + 1).is_err());
        assert_eq!(validate_rank_and_world_size(0, 1).unwrap(), (0, 1));
        assert_eq!(validate_rank_and_world_size(1, 2).unwrap(), (1, 2));

        // Port 65535 must map to 1024, never 0.
        assert_eq!(next_reconnect_port(u16::MAX), 1024);
        assert_eq!(next_reconnect_port(29500), 29501);
        assert_ne!(next_reconnect_port(u16::MAX), 0);
    }

    #[test]
    fn test_nonblocking_in_progress_poll_and_async_error_classification() {
        // InProgress during active health probe is NOT a fault.
        assert_eq!(
            classify_async_error(NcclResult::Success, NcclResult::InProgress),
            AsyncErrorState::InProgress
        );
        assert_eq!(
            classify_async_error(NcclResult::Success, NcclResult::Success),
            AsyncErrorState::Ready
        );
        assert_eq!(
            classify_async_error(NcclResult::Success, NcclResult::RemoteError),
            AsyncErrorState::Fault(NcclResult::RemoteError)
        );
        assert_eq!(
            classify_async_error(NcclResult::SystemError, NcclResult::Success),
            AsyncErrorState::Fault(NcclResult::SystemError)
        );

        // InProgress resolving to Success completes cleanly without flagging unhealthy.
        let mut polls = 0usize;
        let mut unhealthy = false;
        poll_comm_op_until_ready(
            NcclResult::InProgress,
            Duration::from_millis(50),
            Duration::ZERO,
            "unit_op",
            || {
                polls += 1;
                if polls < 3 {
                    AsyncErrorState::InProgress
                } else {
                    AsyncErrorState::Ready
                }
            },
            || unhealthy = true,
        )
        .expect("InProgress -> Ready must succeed");
        assert_eq!(polls, 3);
        assert!(!unhealthy);

        // Async RemoteError or timeout marks unhealthy and returns Err.
        let mut unhealthy_err = false;
        assert!(
            poll_comm_op_until_ready(
                NcclResult::InProgress,
                Duration::from_millis(50),
                Duration::ZERO,
                "unit_fault",
                || AsyncErrorState::Fault(NcclResult::RemoteError),
                || unhealthy_err = true,
            )
            .is_err()
        );
        assert!(unhealthy_err);

        let mut unhealthy_to = false;
        assert!(
            poll_comm_op_until_ready(
                NcclResult::InProgress,
                Duration::ZERO,
                Duration::ZERO,
                "unit_timeout",
                || AsyncErrorState::InProgress,
                || unhealthy_to = true,
            )
            .is_err()
        );
        assert!(unhealthy_to);
    }

    #[test]
    fn test_nccl_drop_order_healthy_vs_unhealthy() {
        #[derive(Debug, PartialEq, Eq)]
        enum Step {
            SyncStreams,
            DeregisterMrs,
            ClearMrs,
            FinalizeAndDestroy,
            AbortComm,
            FreeBuffers,
            DestroyEventsAndStream,
        }
        struct RecDrop {
            steps: Vec<Step>,
            sync_ok: bool,
        }
        impl DropSequenceOps for RecDrop {
            fn sync_streams(&mut self) -> bool {
                self.steps.push(Step::SyncStreams);
                self.sync_ok
            }
            fn deregister_mrs(&mut self) {
                self.steps.push(Step::DeregisterMrs);
            }
            fn clear_mrs(&mut self) {
                self.steps.push(Step::ClearMrs);
            }
            fn finalize_and_destroy_comm(&mut self) {
                self.steps.push(Step::FinalizeAndDestroy);
            }
            fn abort_comm(&mut self) {
                self.steps.push(Step::AbortComm);
            }
            fn free_buffers(&mut self) {
                self.steps.push(Step::FreeBuffers);
            }
            fn destroy_events_and_stream(&mut self) {
                self.steps.push(Step::DestroyEventsAndStream);
            }
        }

        // Healthy teardown: sync streams -> deregister MRs -> finalize+destroy -> free buffers -> destroy events/stream.
        let mut healthy = RecDrop {
            steps: Vec::new(),
            sync_ok: true,
        };
        execute_nccl_drop_sequence(true, false, &mut healthy);
        assert_eq!(
            healthy.steps,
            vec![
                Step::SyncStreams,
                Step::DeregisterMrs,
                Step::FinalizeAndDestroy,
                Step::FreeBuffers,
                Step::DestroyEventsAndStream,
            ]
        );

        // Unhealthy teardown: abort FIRST (never destroy or deregister), then free buffers & streams.
        let mut unhealthy = RecDrop {
            steps: Vec::new(),
            sync_ok: true,
        };
        execute_nccl_drop_sequence(true, true, &mut unhealthy);
        assert_eq!(
            unhealthy.steps,
            vec![
                Step::AbortComm,
                Step::ClearMrs,
                Step::FreeBuffers,
                Step::DestroyEventsAndStream,
            ]
        );

        // Healthy comm whose stream sync fails must abort instead of hanging in destroy.
        let mut sync_fail = RecDrop {
            steps: Vec::new(),
            sync_ok: false,
        };
        execute_nccl_drop_sequence(true, false, &mut sync_fail);
        assert_eq!(
            sync_fail.steps,
            vec![
                Step::SyncStreams,
                Step::AbortComm,
                Step::ClearMrs,
                Step::FreeBuffers,
                Step::DestroyEventsAndStream,
            ]
        );
    }

    #[test]
    fn test_bootstrap_agrees_locality_and_fp8_wire_and_handles_stray_probes_and_timeout() {
        // 1. Timeout when no workers connect.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let rank0_caps = LocalBootstrapCaps {
            locality: HostLocality::MultiHost,
            override_mode: LocalityOverride::Auto,
            p2p_override: P2pAllReduceOverride::Auto,
            fp8_wire_enabled: true,
            fp8_p2p_mode: Fp8P2pWireMode::Enabled,
        };
        assert!(
            NcclBackend::bootstrap_rank0_with_listener(
                &listener,
                "0.0.0.0",
                2,
                rank0_caps,
                Duration::from_millis(80),
                || Ok(NcclUniqueId {
                    internal: [7u8; 128]
                }),
            )
            .is_err(),
            "bootstrap must time out when worker never connects"
        );

        // 2. Rank 0 (0.0.0.0 -> MultiHost, fp8_wire=true) vs Rank 1 (127.0.0.1 -> SingleHost, fp8_wire=false)
        //    must agree on identical (MultiHost, fp8_wire=false), surviving a stray probe.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        listener2.set_nonblocking(true).unwrap();
        let port = listener2.local_addr().unwrap().port();
        let worker_caps = LocalBootstrapCaps {
            locality: HostLocality::SingleHost,
            override_mode: LocalityOverride::Auto,
            p2p_override: P2pAllReduceOverride::Auto,
            fp8_wire_enabled: false,
            fp8_p2p_mode: Fp8P2pWireMode::Auto,
        };
        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                NcclBackend::bootstrap_rank0_with_listener(
                    &listener2,
                    "0.0.0.0",
                    2,
                    rank0_caps,
                    Duration::from_secs(5),
                    || {
                        Ok(NcclUniqueId {
                            internal: [0x5Au8; 128],
                        })
                    },
                )
            });
            // Send a stray probe with garbage bytes before real worker connects.
            let mut probe = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
            let _ = probe.write_all(b"GARBAGE!");
            drop(probe);

            let (id1, cfg1) = NcclBackend::receive_bootstrap(
                "127.0.0.1",
                port,
                worker_caps,
                Duration::from_secs(5),
            )
            .expect("worker bootstrap must succeed");
            let (id0, cfg0) = h0.join().unwrap().expect("rank 0 bootstrap must succeed");
            assert_eq!(id0.internal, id1.internal);
            assert_eq!(
                cfg0, cfg1,
                "all ranks must agree identical bootstrap config"
            );
            assert_eq!(cfg0.locality, HostLocality::MultiHost);
            assert!(!cfg0.fp8_wire_enabled, "fp8_wire must be AND across ranks");
        });
    }

    #[test]
    fn test_refcounted_registered_handle_duplicates() {
        let reg = Mutex::new(HashMap::new());
        assert!(take_refcounted_handle(&reg, 0, "deregister_buffer").is_err());
        assert!(take_refcounted_handle(&reg, 0x1000, "deregister_buffer").is_err());

        insert_refcounted_handle(&reg, 0x3000);
        insert_refcounted_handle(&reg, 0x3000);
        take_refcounted_handle(&reg, 0x3000, "deregister_buffer")
            .expect("first deregister decrements refcount 2 -> 1");
        take_refcounted_handle(&reg, 0x3000, "deregister_buffer")
            .expect("second deregister removes handle");
        assert!(
            take_refcounted_handle(&reg, 0x3000, "deregister_buffer").is_err(),
            "third deregister must fail"
        );
    }
}
