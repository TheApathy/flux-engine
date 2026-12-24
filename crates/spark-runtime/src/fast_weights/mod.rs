// SPDX-License-Identifier: AGPL-3.0-only

//! Fast safetensors loader (InstantTensor-style) — pure Rust.
//!
//! Two wins over the mmap-based loader in [`crate::weights`]:
//!
//! 1. **`O_DIRECT`** reads. Bypasses the OS page cache, so the bytes never
//!    compete with GPU allocations on GB10 unified memory. The mmap path
//!    already works around this with `POSIX_FADV_DONTNEED` post-load; here
//!    we avoid the pollution in the first place.
//! 2. **Pipelined read/copy**. One background reader thread fetches the
//!    next tensor while the main thread does `copy_h2d` for the current
//!    one. Overlaps disk I/O with the host→device memcpy.
//!
//! Behavioural parity with [`crate::weights::SafetensorsLoader`] is
//! preserved — same EP filtering, same OOM pre-flight, same UVM fallback
//! on GPU allocation failure, same extra-weights handling.

use crate::gpu::GpuBackend;
use crate::weights::{
    WeightDtype, WeightLoader, WeightStore, WeightTensor, check_oom_guard, parse_expert_index,
};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

mod bounce_copy;
mod direct_io;
mod header;
mod routed_groups;
mod zerocopy_ring;

use routed_groups::RoutedBackingLoad;
pub use routed_groups::{
    ROUTED_GROUPS_EAGER_ENV, ROUTED_GROUPS_ENV, routed_grouping_eager_requested,
    routed_grouping_requested,
};

use bounce_copy::PinnedBounceCopier;

use header::{parse_header, resolve_shards};

/// Pure-Rust InstantTensor-style loader. Same public shape as
/// [`crate::weights::SafetensorsLoader`].
pub struct FastSafetensorsLoader {
    pub ep_rank: usize,
    pub ep_world_size: usize,
    pub num_experts: usize,
    pub peak_memory_multiplier: Option<f64>,
    /// Absolute bytes the *model builder* will retain on top of the weight
    /// store, added to the pre-flight peak. See the field of the same name
    /// on [`crate::weights::SafetensorsLoader`].
    pub construction_overhead_bytes: usize,
    /// When true (default), attempt `O_DIRECT`; fall back to buffered reads if
    /// the filesystem rejects it (tmpfs, overlayfs, some FUSE backends).
    pub try_direct_io: bool,
    /// Per-shard heuristic cap: if a shard's tensor count exceeds this,
    /// we skip `O_DIRECT` for that shard and fall back to buffered +
    /// pipelined reads even when [`Self::try_direct_io`] is `true`.
    ///
    /// Motivation: `O_DIRECT`'s 4 KiB-aligned per-tensor `pread` has a
    /// fixed syscall + copy overhead that kernel readahead amortises for
    /// free on the buffered path. Benchmarks on GB10 showed buffered wins
    /// above ~5k tensors/shard; O_DIRECT wins below. Set to [`usize::MAX`]
    /// to disable.
    pub direct_io_tensor_cap: usize,
    /// Optional tensor-name prefixes. When non-empty, indexed checkpoints
    /// load only matching tensors and skip unrelated/missing shard files.
    pub name_prefixes: Vec<String>,
    /// Extra "don't load this tensor" predicate, ORed with the EP rule; same contract as
    /// [`crate::weights::SafetensorsLoader::extra_skip`]. DeepSeek-V4.1 uses it to keep its two
    /// ~95 GB engram tables (row-gathered from NVMe, never resident) out of the store.
    pub extra_skip: Option<crate::weights::TensorSkipFn>,
    /// Strict canonical target-only NVFP4 groups. OFF by default. Serving
    /// validates architecture/geometry before enabling this diagnostic path.
    pub grouped_routed_originals: bool,
    /// `ATLAS_FAST_LOAD_ROUTED_GROUPS_EAGER=1`: allocate every planned group
    /// base before the first shard read. OFF by default; requires
    /// [`Self::grouped_routed_originals`].
    pub grouped_routed_originals_eager: bool,
    /// Optional measured resident-over-requested multiplier for Flash-Next
    /// (`48×512`) grouped routed NVFP4 payload bytes when
    /// [`Self::grouped_routed_originals`] is enabled. `None` (default) applies
    /// [`Self::peak_memory_multiplier`] uniformly to every weight byte.
    /// Ungrouped bytes, ungrouped loads, FP8, EP>1, and 35B (`40×256`) grouped
    /// loads always retain `peak_memory_multiplier`.
    pub grouped_routed_payload_multiplier: Option<f64>,
}

/// Default tensor-count cap for per-shard `O_DIRECT`.
///
/// Zero-copy `8 MiB` `O_DIRECT` reads directly into pre-allocated page-locked
/// CUDA buffers bound syscall counts regardless of tensor count and saturate
/// PCIe Gen5 NVMe (~13.2 GB/s on PM9E1) without polluting the OS page cache.
/// Set `ATLAS_FAST_LOAD_DIRECT_IO_TENSOR_CAP` to re-impose a lower cap.
pub const DEFAULT_DIRECT_IO_TENSOR_CAP: usize = usize::MAX;

/// Max worker threads for parallel safetensors JSON header parsing.
const MAX_HEADER_PARSE_THREADS: usize = 8;

const DIRECT_IO_TENSOR_CAP_ENV: &str = "ATLAS_FAST_LOAD_DIRECT_IO_TENSOR_CAP";
const ALLOC_AHEAD_ENV: &str = "ATLAS_FAST_LOAD_ALLOC_AHEAD";

fn alloc_ahead_enabled() -> bool {
    std::env::var(ALLOC_AHEAD_ENV).ok().as_deref() == Some("1")
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FastLoadAdmission {
    peak: usize,
    required: usize,
    grouped_split: Option<(usize, f64)>,
}

/// Resolve pre-flight `(peak, required)` bytes and whether Flash-Next grouped
/// split admission `(grouped_payload_bytes, grouped_multiplier)` engaged.
///
/// Validates `grouped_routed_payload_multiplier` unconditionally (fail closed)
/// and applies it ONLY when `routed_load` is a canonical Flash-Next `48×512`
/// grouped plan; ungrouped loads and 35B (`40×256`) grouped plans retain
/// `ungrouped_mult` across every weight byte.
fn resolve_fast_load_admission(
    estimated: usize,
    ungrouped_mult: f64,
    grouped_routed_payload_multiplier: Option<f64>,
    routed_load: Option<&RoutedBackingLoad>,
    construction: usize,
    oom_reserve_bytes: usize,
) -> Result<FastLoadAdmission> {
    if let Some(grouped_mult) = grouped_routed_payload_multiplier
        && (!grouped_mult.is_finite() || grouped_mult < 1.0)
    {
        bail!("OOM pre-flight: invalid grouped-routed payload multiplier {grouped_mult}");
    }
    let grouped_overhead = routed_load.map_or(0, RoutedBackingLoad::overhead_bytes);
    let total_construction = construction
        .checked_add(grouped_overhead)
        .context("fast-load construction + grouped overhead overflow")?;
    let flash_next_grouped = routed_load
        .filter(|load| load.is_flash_next_48x512())
        .and_then(|load| grouped_routed_payload_multiplier.map(|gm| (load.payload_bytes(), gm)));
    if let Some((grouped_payload, grouped_mult)) = flash_next_grouped {
        let (peak, required) = crate::weights::loader::combined_grouped_admission_bytes(
            estimated,
            ungrouped_mult,
            grouped_payload,
            grouped_mult,
            total_construction,
            oom_reserve_bytes,
        )?;
        Ok(FastLoadAdmission {
            peak,
            required,
            grouped_split: Some((grouped_payload, grouped_mult)),
        })
    } else {
        let (peak, required) = crate::weights::loader::combined_admission_bytes(
            estimated,
            ungrouped_mult,
            total_construction,
            oom_reserve_bytes,
        )?;
        Ok(FastLoadAdmission {
            peak,
            required,
            grouped_split: None,
        })
    }
}

fn effective_direct_io_tensor_cap(
    configured_cap: usize,
    override_value: Option<&std::ffi::OsStr>,
) -> Result<usize> {
    let Some(value) = override_value else {
        return Ok(configured_cap);
    };
    let invalid = || {
        anyhow::anyhow!(
            "{DIRECT_IO_TENSOR_CAP_ENV} must be a nonempty ASCII decimal positive usize"
        )
    };
    let value = value.to_str().ok_or_else(invalid)?;
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid());
    }
    let cap = value.parse::<usize>().map_err(|_| invalid())?;
    if cap == 0 {
        return Err(invalid());
    }
    Ok(cap)
}

/// Diagnostic model for the per-allocation cost suspected on GB10. This is
/// deliberately not used to size or align allocations: only a runtime receipt
/// can establish the allocator's real granularity.
const HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES: usize = 64 * 1024;

/// CUDA allocations are at least 256-byte aligned, and several weight kernels
/// rely on that alignment even for tiny metadata tensors. Preserve the same
/// alignment when scalar expert metadata is sub-allocated from one slab.
const EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES: usize = 256;

/// Layout for immutable four-byte target-model expert metadata. These tensors
/// are read as scalar calibration values during model construction and are not
/// passed to `GpuBackend::free` individually. MTP tensors are deliberately
/// excluded because the plain MTP release path frees aliases by name. Keeping
/// only target-model metadata in a backend-owned slab therefore preserves the
/// old lifetime while avoiding hundreds of thousands of CUDA allocator calls.
#[derive(Debug)]
struct ExpertScalarSlabLayout {
    offsets: Vec<Option<usize>>,
    allocation_bytes: usize,
    tensor_count: usize,
    payload_bytes: usize,
}

fn is_expert_scalar_slab_candidate(meta: &header::TensorMeta) -> bool {
    meta.name.starts_with("model.language_model.layers.")
        && !meta.name.starts_with("mtp.")
        && meta.dtype == WeightDtype::FP32
        && meta.shape.is_empty()
        && meta.len == std::mem::size_of::<f32>()
        && meta.name.contains(".mlp.experts.")
        && (meta.name.ends_with(".weight_scale_2") || meta.name.ends_with(".input_scale"))
}

fn checked_align_up(bytes: usize, alignment: usize) -> Result<usize> {
    debug_assert!(alignment.is_power_of_two());
    bytes
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or_else(|| anyhow::anyhow!("fast-loader scalar slab layout overflow"))
}

fn build_expert_scalar_slab_layout(
    tensors: &[header::TensorMeta],
) -> Result<ExpertScalarSlabLayout> {
    let mut offsets = Vec::with_capacity(tensors.len());
    // Leave the allocation base unexposed. All WeightTensor pointers are
    // interior views, while the backend exclusively owns/frees the base.
    let mut cursor = EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES;
    let mut tensor_count = 0usize;
    let mut payload_bytes = 0usize;

    for meta in tensors {
        if !is_expert_scalar_slab_candidate(meta) {
            offsets.push(None);
            continue;
        }
        let offset = checked_align_up(cursor, EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES)?;
        cursor = offset
            .checked_add(meta.len)
            .ok_or_else(|| anyhow::anyhow!("fast-loader scalar slab payload overflow"))?;
        offsets.push(Some(offset));
        tensor_count = tensor_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("fast-loader scalar slab tensor-count overflow"))?;
        payload_bytes = payload_bytes
            .checked_add(meta.len)
            .ok_or_else(|| anyhow::anyhow!("fast-loader scalar slab byte-count overflow"))?;
    }

    let allocation_bytes = if tensor_count == 0 {
        0
    } else {
        checked_align_up(cursor, EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES)?
    };
    Ok(ExpertScalarSlabLayout {
        offsets,
        allocation_bytes,
        tensor_count,
        payload_bytes,
    })
}

/// Coalesce scalar runs separated by small gaps (`<= 64 KiB`) into one bounded
/// `pread` instead of multiple small syscalls/buffers per shard.
const SCALAR_SLAB_MAX_GAP_BYTES: u64 = 64 * 1024;

/// Read contiguous (or nearly contiguous) runs of candidate scalars once, then
/// scatter their exact four-byte payloads into the aligned host image that will
/// be copied to the device slab. QAD5500 stores each shard's thousands of
/// scalar entries contiguously (or separated by 8-byte scalars), so this
/// replaces thousands of four-byte `pread` calls with a single bounded read.
fn read_expert_scalar_slab(
    raw_fd: std::os::unix::io::RawFd,
    using_direct: bool,
    tensors: &[header::TensorMeta],
    layout: &ExpertScalarSlabLayout,
) -> Result<Vec<u8>> {
    /// Upper bound on one coalesced scalar-slab host read run (8 MiB) so a crafted
    /// header with sparse scalar entries cannot force an unbounded host allocation.
    const SCALAR_SLAB_MAX_RUN_BYTES: u64 = 8 * 1024 * 1024;
    anyhow::ensure!(
        tensors.len() == layout.offsets.len(),
        "fast-loader scalar slab layout does not match tensor list"
    );
    let mut host = vec![0u8; layout.allocation_bytes];
    let mut idx = 0usize;
    while idx < tensors.len() {
        if layout.offsets[idx].is_none() {
            idx += 1;
            continue;
        }

        let run_start_idx = idx;
        let run_file_start = tensors[idx].abs_offset;
        let mut run_file_end = run_file_start
            .checked_add(tensors[idx].len as u64)
            .ok_or_else(|| anyhow::anyhow!("fast-loader scalar slab file range overflow"))?;
        anyhow::ensure!(
            run_file_end - run_file_start <= SCALAR_SLAB_MAX_RUN_BYTES,
            "fast-loader scalar slab entry exceeds maximum run length ({SCALAR_SLAB_MAX_RUN_BYTES} bytes)"
        );
        let mut last_candidate_end = idx + 1;
        idx += 1;
        while idx < tensors.len() {
            if layout.offsets[idx].is_none() {
                // Allow skipping small non-candidate gaps if another candidate follows soon
                // and keeps the total coalesced read within `SCALAR_SLAB_MAX_RUN_BYTES`.
                let mut lookahead = idx + 1;
                while lookahead < tensors.len() && layout.offsets[lookahead].is_none() {
                    lookahead += 1;
                }
                if lookahead < tensors.len()
                    && tensors[lookahead].abs_offset >= run_file_end
                    && tensors[lookahead].abs_offset - run_file_end <= SCALAR_SLAB_MAX_GAP_BYTES
                    && let Some(lookahead_end) = tensors[lookahead]
                        .abs_offset
                        .checked_add(tensors[lookahead].len as u64)
                    && lookahead_end - run_file_start <= SCALAR_SLAB_MAX_RUN_BYTES
                {
                    idx = lookahead;
                    continue;
                }
                break;
            }
            if tensors[idx].abs_offset < run_file_end
                || tensors[idx].abs_offset - run_file_end > SCALAR_SLAB_MAX_GAP_BYTES
            {
                break;
            }
            let candidate_end = tensors[idx]
                .abs_offset
                .checked_add(tensors[idx].len as u64)
                .ok_or_else(|| anyhow::anyhow!("fast-loader scalar slab file range overflow"))?;
            if candidate_end - run_file_start > SCALAR_SLAB_MAX_RUN_BYTES {
                break;
            }
            run_file_end = candidate_end;
            idx += 1;
            last_candidate_end = idx;
        }
        idx = last_candidate_end;

        let run_len = usize::try_from(run_file_end - run_file_start)
            .context("fast-loader scalar slab run is too large to address")?;
        let (buf, slice_start) =
            direct_io::read_tensor_aligned(raw_fd, run_file_start, run_len, using_direct)?;
        let run = &buf.as_slice()[slice_start..slice_start + run_len];
        for (tensor_idx, meta) in (run_start_idx..idx).zip(&tensors[run_start_idx..idx]) {
            let Some(dst_offset) = layout.offsets[tensor_idx] else {
                continue;
            };
            let src_offset = usize::try_from(meta.abs_offset - run_file_start)
                .context("fast-loader scalar slab source offset is too large")?;
            host[dst_offset..dst_offset + meta.len]
                .copy_from_slice(&run[src_offset..src_offset + meta.len]);
        }
    }
    Ok(host)
}

#[derive(Debug, Default)]
struct FastLoadAllocationAudit {
    allocation_count: usize,
    requested_bytes: usize,
    hypothetical_64k_rounded_bytes: usize,
    managed_allocation_count: usize,
    managed_requested_bytes: usize,
    expert_scalar_slab_count: usize,
    expert_scalar_slab_tensor_count: usize,
    expert_scalar_slab_payload_bytes: usize,
    expert_scalar_slab_allocation_bytes: usize,
}

impl FastLoadAllocationAudit {
    fn record(&mut self, requested_bytes: usize, managed: bool) {
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.requested_bytes = self.requested_bytes.saturating_add(requested_bytes);
        self.hypothetical_64k_rounded_bytes = self
            .hypothetical_64k_rounded_bytes
            .saturating_add(hypothetical_64k_round_up(requested_bytes));
        if managed {
            self.managed_allocation_count = self.managed_allocation_count.saturating_add(1);
            self.managed_requested_bytes =
                self.managed_requested_bytes.saturating_add(requested_bytes);
        }
    }

    fn record_expert_scalar_slab(
        &mut self,
        tensor_count: usize,
        payload_bytes: usize,
        allocation_bytes: usize,
        managed: bool,
    ) {
        self.record(allocation_bytes, managed);
        self.expert_scalar_slab_count = self.expert_scalar_slab_count.saturating_add(1);
        self.expert_scalar_slab_tensor_count = self
            .expert_scalar_slab_tensor_count
            .saturating_add(tensor_count);
        self.expert_scalar_slab_payload_bytes = self
            .expert_scalar_slab_payload_bytes
            .saturating_add(payload_bytes);
        self.expert_scalar_slab_allocation_bytes = self
            .expert_scalar_slab_allocation_bytes
            .saturating_add(allocation_bytes);
    }

    fn emit(
        &self,
        retained_tensor_count: usize,
        logical_store_bytes: usize,
        backend_free_before_bytes: usize,
        backend_free_after_bytes: Option<usize>,
    ) {
        let backend_available_delta_bytes =
            backend_free_after_bytes.map(|after| backend_free_before_bytes.saturating_sub(after));
        let backend_delta_over_requested_bytes =
            backend_available_delta_bytes.map(|delta| delta.saturating_sub(self.requested_bytes));
        let requested_over_backend_delta_bytes =
            backend_available_delta_bytes.map(|delta| self.requested_bytes.saturating_sub(delta));
        let hypothetical_64k_overhead_bytes = self
            .hypothetical_64k_rounded_bytes
            .saturating_sub(self.requested_bytes);

        tracing::info!(
            target: "atlas_weight_allocation_audit",
            allocation_count = self.allocation_count,
            retained_tensor_count = retained_tensor_count,
            requested_bytes = self.requested_bytes,
            logical_store_bytes = logical_store_bytes,
            managed_allocation_count = self.managed_allocation_count,
            managed_requested_bytes = self.managed_requested_bytes,
            expert_scalar_slab_count = self.expert_scalar_slab_count,
            expert_scalar_slab_tensor_count = self.expert_scalar_slab_tensor_count,
            expert_scalar_slab_payload_bytes = self.expert_scalar_slab_payload_bytes,
            expert_scalar_slab_allocation_bytes = self.expert_scalar_slab_allocation_bytes,
            backend_free_before_bytes = backend_free_before_bytes,
            backend_free_after_bytes = ?backend_free_after_bytes,
            backend_available_delta_bytes = ?backend_available_delta_bytes,
            backend_delta_over_requested_bytes = ?backend_delta_over_requested_bytes,
            requested_over_backend_delta_bytes = ?requested_over_backend_delta_bytes,
            hypothetical_64k_rounded_bytes = self.hypothetical_64k_rounded_bytes,
            hypothetical_64k_overhead_bytes = hypothetical_64k_overhead_bytes,
            "FAST_WEIGHT_ALLOCATION_AUDIT: hypothetical_64k_* models per-allocation \
             rounding only; it is not a measured allocator quantum. backend_free_* and \
             backend_available_delta_* use backend-specific availability accounting and \
             must not be interpreted as device-resident bytes without a matched receipt"
        );
    }
}

fn hypothetical_64k_round_up(bytes: usize) -> usize {
    if bytes == 0 {
        return 0;
    }
    bytes
        .checked_add(HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES - 1)
        .map(|rounded| {
            rounded / HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES * HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES
        })
        .unwrap_or(usize::MAX)
}

impl Default for FastSafetensorsLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl FastSafetensorsLoader {
    pub fn new() -> Self {
        Self {
            ep_rank: 0,
            ep_world_size: 1,
            num_experts: 0,
            peak_memory_multiplier: None,
            construction_overhead_bytes: 0,
            try_direct_io: true,
            direct_io_tensor_cap: DEFAULT_DIRECT_IO_TENSOR_CAP,
            name_prefixes: Vec::new(),
            extra_skip: None,
            grouped_routed_originals: false,
            grouped_routed_originals_eager: false,
            grouped_routed_payload_multiplier: None,
        }
    }

    pub fn with_ep(ep_rank: usize, ep_world_size: usize, num_experts: usize) -> Self {
        Self {
            ep_rank,
            ep_world_size,
            num_experts,
            peak_memory_multiplier: None,
            construction_overhead_bytes: 0,
            try_direct_io: true,
            direct_io_tensor_cap: DEFAULT_DIRECT_IO_TENSOR_CAP,
            name_prefixes: Vec::new(),
            extra_skip: None,
            grouped_routed_originals: false,
            grouped_routed_originals_eager: false,
            grouped_routed_payload_multiplier: None,
        }
    }

    pub fn with_name_prefixes(mut self, prefixes: impl IntoIterator<Item = String>) -> Self {
        self.name_prefixes = prefixes.into_iter().collect();
        self
    }

    fn should_skip_tensor(&self, name: &str) -> bool {
        if let Some(ref extra) = self.extra_skip
            && extra(name)
        {
            return true;
        }
        if !self.name_prefixes.is_empty()
            && !self
                .name_prefixes
                .iter()
                .any(|prefix| name.starts_with(prefix))
        {
            return true;
        }
        if self.ep_world_size <= 1 {
            return false;
        }
        if name.starts_with("mtp.") {
            return false;
        }
        if let Some(idx) = parse_expert_index(name) {
            let per_rank = self.num_experts / self.ep_world_size;
            let local_start = self.ep_rank * per_rank;
            let local_end = if self.ep_rank == self.ep_world_size - 1 {
                self.num_experts
            } else {
                local_start + per_rank
            };
            idx < local_start || idx >= local_end
        } else {
            false
        }
    }
}

impl WeightLoader for FastSafetensorsLoader {
    fn load(
        &self,
        model_dir: &Path,
        gpu: &dyn GpuBackend,
        oom_reserve_bytes: usize,
    ) -> Result<WeightStore> {
        let direct_io_override = std::env::var_os(DIRECT_IO_TENSOR_CAP_ENV);
        let direct_io_tensor_cap = effective_direct_io_tensor_cap(
            self.direct_io_tensor_cap,
            direct_io_override.as_deref(),
        )?;
        if direct_io_override.is_some() {
            tracing::info!(
                "Fast loader: diagnostic {DIRECT_IO_TENSOR_CAP_ENV}={direct_io_tensor_cap} \
                 (configured cap {}, try_direct_io {}); selection only, \
                 O_DIRECT open may still fall back to buffered reads",
                self.direct_io_tensor_cap,
                self.try_direct_io,
            );
        }
        let skip_fn = |name: &str| self.should_skip_tensor(name);

        // Resolve shard list (sharded index, single file, or unindexed shards).
        let (mut shard_files, mut tensor_to_shard): (
            Vec<PathBuf>,
            Option<HashMap<String, String>>,
        ) = resolve_shards(model_dir)?;
        if !self.name_prefixes.is_empty() {
            let Some(ref mut map) = tensor_to_shard else {
                bail!("Prefix-filtered fast loading requires a safetensors index");
            };
            map.retain(|name, _| !self.should_skip_tensor(name));
            let wanted_shards: std::collections::HashSet<&str> =
                map.values().map(String::as_str).collect();
            shard_files.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| wanted_shards.contains(name))
            });
            if map.is_empty() || shard_files.is_empty() {
                bail!(
                    "No tensors matched fast-loader prefixes {:?}",
                    self.name_prefixes
                );
            }
        }
        for path in &mut shard_files {
            let shard_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .context("invalid safetensors shard filename")?;
            *path = crate::weights::loader::resolve_shard_path(model_dir, shard_name)?;
        }

        let shards_to_tensors: Option<HashMap<String, HashSet<String>>> =
            tensor_to_shard.map(|map| {
                let mut grouped: HashMap<String, HashSet<String>> =
                    HashMap::with_capacity(shard_files.len());
                for (tensor_name, shard_file) in map {
                    grouped.entry(shard_file).or_default().insert(tensor_name);
                }
                grouped
            });

        // Parse every shard header once in parallel and apply index + skip
        // filters up front. Pre-flight sizing, routed-group planning, and
        // shard loading all reuse this single parsed inventory instead of
        // reopening and re-parsing 40 JSON headers four separate times.
        let parsed_shards =
            parse_shards_parallel(&shard_files, shards_to_tensors.as_ref(), &skip_fn)?;

        let extra_raw = model_dir.join("extra_weights.safetensors");
        let extra_path = if extra_raw.exists() {
            Some(crate::weights::loader::resolve_shard_path(
                model_dir,
                "extra_weights.safetensors",
            )?)
        } else {
            None
        };
        // Parse and filter `extra_weights.safetensors` with `skip_fn` BEFORE pre-flight
        // so its bytes and FP8 fraction are accounted for in OOM admission.
        let extra_shards = if let Some(ref extra) = extra_path {
            parse_shards_parallel(std::slice::from_ref(extra), None, &skip_fn)?
        } else {
            Vec::new()
        };
        let mut routed_load = if self.grouped_routed_originals {
            anyhow::ensure!(
                gpu.supports_grouped_backing(),
                "backend does not support explicit grouped backing ownership"
            );
            anyhow::ensure!(
                self.ep_rank == 0 && self.ep_world_size == 1 && self.name_prefixes.is_empty(),
                "routed grouping requires an unfiltered EP1 target loader"
            );
            Some(RoutedBackingLoad::plan_from_parsed(
                &parsed_shards,
                extra_path.as_deref(),
            )?)
        } else {
            None
        };

        // Pre-flight OOM estimate (identical to SafetensorsLoader, computed
        // from the already-parsed headers without re-reading disk, including
        // `extra_weights.safetensors` and validating `peak_memory_multiplier`).
        {
            let (estimated, has_fp8) =
                estimate_load_and_fp8_from_parsed_pair(&parsed_shards, &extra_shards)?;
            let mult = self
                .peak_memory_multiplier
                .unwrap_or(if has_fp8 { 1.5 } else { 1.3 });
            // The multiplier covers the store + its transient staging;
            // buffers the model builder retains afterwards are
            // architecture-dependent and come in as absolute bytes.
            let construction = self.construction_overhead_bytes;
            let grouped_overhead = routed_load
                .as_ref()
                .map_or(0, RoutedBackingLoad::overhead_bytes);
            let FastLoadAdmission {
                peak,
                required,
                grouped_split,
            } = resolve_fast_load_admission(
                estimated,
                mult,
                self.grouped_routed_payload_multiplier,
                routed_load.as_ref(),
                construction,
                oom_reserve_bytes,
            )?;
            let free = gpu.free_memory()?;
            let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
            if let Some((grouped_payload, grouped_mult)) = grouped_split {
                let ungrouped_bytes = estimated.saturating_sub(grouped_payload);
                tracing::info!(
                    "Fast-load pre-flight: {:.2} GB on-disk ({:.2} GB grouped × {:.2}x \
                     + {:.2} GB ungrouped × {:.3}x) \
                     + {:.2} GB model-construction + {:.2} GB grouped-routed overhead \
                     = {:.2} GB peak, {:.2} GB free, {:.1} GB reserve (FP8: {})",
                    gib(estimated),
                    gib(grouped_payload),
                    grouped_mult,
                    gib(ungrouped_bytes),
                    mult,
                    gib(construction),
                    gib(grouped_overhead),
                    gib(peak),
                    gib(free),
                    gib(oom_reserve_bytes),
                    has_fp8,
                );
            } else {
                tracing::info!(
                    "Fast-load pre-flight: {:.2} GB on-disk, {:.1}x overhead \
                     + {:.2} GB model-construction + {:.2} GB grouped-routed overhead \
                     = {:.2} GB peak, {:.2} GB free, {:.1} GB reserve (FP8: {})",
                    gib(estimated),
                    mult,
                    gib(construction),
                    gib(grouped_overhead),
                    gib(peak),
                    gib(free),
                    gib(oom_reserve_bytes),
                    has_fp8,
                );
            }
            crate::progress::preflight(gib(estimated), gib(free));
            if required > free {
                if let Some((grouped_payload, grouped_mult)) = grouped_split {
                    let ungrouped_bytes = estimated.saturating_sub(grouped_payload);
                    bail!(
                        "OOM pre-flight: peak {:.2} GB ({:.2} GB grouped × {:.2}x \
                         + {:.2} GB ungrouped × {:.3}x \
                         + {:.2} GB retained model-construction buffers \
                         + {:.2} GB grouped-routed overhead) \
                         + {:.2} GB reserve exceeds {:.2} GB free. \
                         Use a smaller quantization or add more GPUs for EP.",
                        gib(peak),
                        gib(grouped_payload),
                        grouped_mult,
                        gib(ungrouped_bytes),
                        mult,
                        gib(construction),
                        gib(grouped_overhead),
                        gib(oom_reserve_bytes),
                        gib(free),
                    );
                }
                bail!(
                    "OOM pre-flight: peak {:.2} GB ({:.2} GB weights × {:.1}x \
                     + {:.2} GB retained model-construction buffers \
                     + {:.2} GB grouped-routed overhead) \
                     + {:.2} GB reserve exceeds {:.2} GB free. \
                     Use a smaller quantization or add more GPUs for EP.",
                    gib(peak),
                    gib(estimated),
                    mult,
                    gib(construction),
                    gib(grouped_overhead),
                    gib(oom_reserve_bytes),
                    gib(free),
                );
            }
        }

        // Load each shard. Reserve from the filtered parsed inventory up front:
        // Flash-Next has roughly 300k expert tensors, and growing the map at the
        // ~200k boundary while 50+ GiB of UVM is resident can turn a sub-second
        // rehash into minutes of unified-memory pressure.
        let expected_tensors: usize = parsed_shards
            .iter()
            .chain(extra_shards.iter())
            .map(|(_, _, t)| t.len())
            .sum();
        let mut weights: HashMap<String, WeightTensor> = HashMap::with_capacity(expected_tensors);
        let mut host_scalars: HashMap<String, f32> = HashMap::new();
        if expected_tensors > 0 {
            tracing::info!("Fast loader: reserved weight index for {expected_tensors} tensors");
        }
        let initial_free = gpu.free_memory()?;
        let mut offload_logged = false;
        let mut allocation_audit = FastLoadAllocationAudit::default();
        if self.grouped_routed_originals_eager {
            // Every planned base exists before the first shard read; the
            // pre-flight above already counts their bytes, so admission and
            // peak are unchanged. Per-shard first views then find their base.
            let load = routed_load
                .as_mut()
                .context("eager routed groups require ATLAS_FAST_LOAD_ROUTED_GROUPS=1")?;
            let sizes = load.allocate_all(gpu)?;
            for &bytes in &sizes {
                allocation_audit.record(bytes, false);
            }
            tracing::info!(target: "atlas_weight_allocation_audit",
                bases = sizes.len(), bytes = sizes.iter().sum::<usize>(),
                "FAST_WEIGHT_ROUTED_GROUPS_EAGER: every planned base allocated before the first shard read");
        }

        load_shards_zerocopy(
            &parsed_shards,
            gpu,
            self.try_direct_io,
            direct_io_tensor_cap,
            initial_free,
            oom_reserve_bytes,
            &mut weights,
            &mut host_scalars,
            &mut offload_logged,
            &mut allocation_audit,
            routed_load.as_mut(),
        )?;

        // Extra weights (e.g. MTP grafted from another quantization), reusing the
        // pre-flight-filtered header inventory and real `oom_reserve_bytes`.
        if !extra_shards.is_empty() {
            tracing::info!("Fast-loading extra_weights.safetensors");
            let mut extra_offload = false;
            load_shards_zerocopy(
                &extra_shards,
                gpu,
                self.try_direct_io,
                direct_io_tensor_cap,
                initial_free,
                oom_reserve_bytes,
                &mut weights,
                &mut host_scalars,
                &mut extra_offload,
                &mut allocation_audit,
                None,
            )?;
        }

        let logical_store_bytes = weights
            .values()
            .map(WeightTensor::byte_size)
            .fold(0usize, usize::saturating_add);
        allocation_audit.emit(
            weights.len(),
            logical_store_bytes,
            initial_free,
            gpu.free_memory().ok(),
        );
        tracing::info!("Fast-loaded {} weight tensors", weights.len());
        if let Some(routed_load) = routed_load {
            WeightStore::with_routed_groups_and_scalars(
                weights,
                host_scalars,
                routed_load.finish()?,
            )
        } else {
            Ok(WeightStore::from_map_with_scalars(weights, host_scalars))
        }
    }
}

/// `ATLAS_LOAD_TRACE=1`: one line per step and per tensor in
/// `load_shard_fast` (filter, skip_fn, reader, alloc, H2D) with elapsed
/// times, so a stalled load names the tensor and the step it stopped in.
fn load_trace_enabled() -> bool {
    static GATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GATE.get_or_init(|| std::env::var("ATLAS_LOAD_TRACE").ok().as_deref() == Some("1"))
}

macro_rules! load_trace {
    ($($arg:tt)*) => {
        if load_trace_enabled() {
            tracing::info!(target: "atlas_load_trace", $($arg)*);
        }
    };
}

type ParsedShard = (PathBuf, u64, Vec<header::TensorMeta>);

/// Parse every shard's safetensors header once in parallel, applying the index
/// allow-list and skip predicate up front so pre-flight sizing, routed-group
/// planning, and shard reads share one header pass.
fn parse_shards_parallel(
    shard_files: &[PathBuf],
    shards_to_tensors: Option<&HashMap<String, HashSet<String>>>,
    skip_fn: &(dyn Fn(&str) -> bool + Sync),
) -> Result<Vec<ParsedShard>> {
    if shard_files.is_empty() {
        return Ok(Vec::new());
    }
    let parse_one = |shard_path: &PathBuf| -> Result<ParsedShard> {
        let mut meta_file = File::open(shard_path)
            .with_context(|| format!("Failed to open {}", shard_path.display()))?;
        let file_size = meta_file.metadata()?.len();
        let mut tensors = parse_header(&mut meta_file)?;
        if let Some(grouped) = shards_to_tensors {
            let shard_name = shard_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if let Some(allow_set) = grouped.get(shard_name) {
                tensors.retain(|t| allow_set.contains(t.name.as_str()));
            } else {
                tensors.clear();
            }
        }
        tensors.retain(|t| !skip_fn(&t.name));
        Ok((shard_path.clone(), file_size, tensors))
    };

    if shard_files.len() == 1 {
        return Ok(vec![parse_one(&shard_files[0])?]);
    }

    let worker_count = shard_files.len().min(MAX_HEADER_PARSE_THREADS);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut results: Vec<Mutex<Option<Result<ParsedShard>>>> =
        (0..shard_files.len()).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        let results_ref = &results;
        let next_ref = &next_idx;
        for _ in 0..worker_count {
            scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= shard_files.len() {
                        break;
                    }
                    let res = parse_one(&shard_files[idx]);
                    *results_ref[idx]
                        .lock()
                        .expect("header parser mutex poisoned") = Some(res);
                }
            });
        }
    });

    let mut out = Vec::with_capacity(shard_files.len());
    for slot in &mut results {
        let res = slot
            .get_mut()
            .expect("header parser mutex poisoned")
            .take()
            .context("parallel shard header parser missed a shard")?;
        out.push(res?);
    }
    Ok(out)
}

/// Compute total estimated weight bytes and whether >50% of bytes are FP8
/// across primary + optional extra shard inventories.
fn estimate_load_and_fp8_from_parsed_pair(
    parsed_shards: &[(PathBuf, u64, Vec<header::TensorMeta>)],
    extra_shards: &[(PathBuf, u64, Vec<header::TensorMeta>)],
) -> Result<(usize, bool)> {
    let mut total_bytes = 0usize;
    let mut fp8_bytes = 0usize;
    for (_, _, tensors) in parsed_shards.iter().chain(extra_shards.iter()) {
        for meta in tensors {
            total_bytes = total_bytes
                .checked_add(meta.len)
                .context("OOM pre-flight: total weight bytes overflow usize")?;
            if meta.dtype == WeightDtype::FP8E4M3 {
                fp8_bytes = fp8_bytes
                    .checked_add(meta.len)
                    .context("OOM pre-flight: FP8 weight bytes overflow usize")?;
            }
        }
    }
    let fp8_frac = if total_bytes > 0 {
        fp8_bytes as f64 / total_bytes as f64
    } else {
        0.0
    };
    Ok((total_bytes, fp8_frac > 0.5))
}

/// Upload one shard's tiny FP32 expert scalar calibration slab (if present),
/// reusing a bounded pinned bounce copier across shards and capturing every
/// 4-byte `FP32` scalar into `host_scalars` so downstream model construction
/// avoids tens of thousands of synchronous 4-byte `D2H` round-trips.
#[allow(clippy::too_many_arguments)]
fn load_shard_expert_scalar_slab<'a>(
    shard_path: &Path,
    tensors: &[header::TensorMeta],
    layout: &ExpertScalarSlabLayout,
    gpu: &'a dyn GpuBackend,
    out: &mut HashMap<String, WeightTensor>,
    host_scalars: &mut HashMap<String, f32>,
    scalar_bounce: &mut Option<PinnedBounceCopier<'a>>,
    offload_logged: &mut bool,
    allocation_audit: &mut FastLoadAllocationAudit,
) -> Result<()> {
    if layout.tensor_count == 0 {
        return Ok(());
    }
    let (base, managed) = match gpu.alloc(layout.allocation_bytes) {
        Ok(ptr) => (ptr, false),
        Err(error) => {
            if !*offload_logged {
                tracing::warn!(
                    "GPU alloc failed for expert scalar slab ({} bytes; {error:#}) — \
                     switching to managed (UVM) memory",
                    layout.allocation_bytes
                );
                *offload_logged = true;
            }
            (gpu.alloc_managed(layout.allocation_bytes)?, true)
        }
    };
    let file = File::open(shard_path)
        .with_context(|| format!("Failed to open {} for scalar slab", shard_path.display()))?;
    let raw_fd = {
        use std::os::unix::io::AsRawFd;
        file.as_raw_fd()
    };
    let host = read_expert_scalar_slab(raw_fd, false, tensors, layout)?;
    allocation_audit.record_expert_scalar_slab(
        layout.tensor_count,
        layout.payload_bytes,
        layout.allocation_bytes,
        managed,
    );
    tracing::info!(
        target: "atlas_weight_allocation_audit",
        tensor_count = layout.tensor_count,
        payload_bytes = layout.payload_bytes,
        allocation_bytes = layout.allocation_bytes,
        alignment_bytes = EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES,
        managed = managed,
        "FAST_WEIGHT_EXPERT_SCALAR_SLAB"
    );
    if managed {
        gpu.copy_h2d_managed(&host, base)?;
    } else {
        let reuse = scalar_bounce
            .as_ref()
            .is_some_and(|b| b.can_reuse_scalar_slab(layout.allocation_bytes));
        if !reuse {
            // Drop the previous pool first so we never hold two pools at once.
            *scalar_bounce = None;
            *scalar_bounce = Some(PinnedBounceCopier::new(gpu, 0, layout.allocation_bytes)?);
        }
        let bounce = scalar_bounce
            .as_mut()
            .expect("scalar bounce copier initialized above");
        bounce.copy(&host, base)?;
        bounce.drain()?;
        // Release unusually large scalar-slab bounce buffers (> 16 MiB, e.g.
        // Shard 23's 18.8 MiB 73k-scalar slab) immediately after draining.
        // Smaller slabs (e.g. 6.2-7.7 MiB on Qwen4-35B) stay pooled across
        // scalar shards and drop as soon as the scalar shards finish.
        if layout.allocation_bytes > 16 * 1024 * 1024 {
            *scalar_bounce = None;
        }
    }
    host_scalars.reserve(layout.tensor_count);
    for (idx, offset) in layout.offsets.iter().enumerate() {
        let Some(offset) = *offset else { continue };
        let meta = &tensors[idx];
        if meta.dtype == WeightDtype::FP32 && meta.len == 4 && offset + 4 <= host.len() {
            let val = f32::from_le_bytes([
                host[offset],
                host[offset + 1],
                host[offset + 2],
                host[offset + 3],
            ]);
            host_scalars.insert(meta.name.clone(), val);
        }
        out.insert(
            meta.name.clone(),
            WeightTensor {
                ptr: base.offset(offset),
                shape: meta.shape.clone(),
                dtype: meta.dtype,
            },
        );
    }
    Ok(())
}

/// Active multi-chunk tensor spanning consecutive `8 MiB` read jobs.
struct ActiveTensor {
    tensor_idx: usize,
    owning_base: crate::gpu::DevicePtr,
    base_offset: usize,
    managed: bool,
}

/// Cross-shard zero-copy `O_DIRECT` → `PinnedHostBuffer` → GPU DMA loader.
///
/// Allocates one bounded `~112 MiB` (`14 × 8 MiB`) page-locked ring for the
/// entire checkpoint, runs 4 persistent `O_DIRECT` worker threads across all
/// shards with zero per-chunk `mmap`/page-faults and zero host→pinned `memcpy`,
/// and submits all tensors inside each `8 MiB` run under a single CUDA event.
#[allow(clippy::too_many_arguments)]
fn load_shards_zerocopy<'a>(
    parsed_shards: &[ParsedShard],
    gpu: &'a dyn GpuBackend,
    try_direct_io: bool,
    direct_io_tensor_cap: usize,
    initial_free: usize,
    oom_reserve_bytes: usize,
    out: &mut HashMap<String, WeightTensor>,
    host_scalars: &mut HashMap<String, f32>,
    offload_logged: &mut bool,
    allocation_audit: &mut FastLoadAllocationAudit,
    mut routed_load: Option<&mut RoutedBackingLoad>,
) -> Result<()> {
    use zerocopy_ring::{
        AllocAheadPool, AllocRequest, CancelAllocAheadOnDrop, CancelPoolOnDrop, PlannedCopy,
        ReadJob, ShardFdSlot, ZERO_COPY_READ_WORKERS, ZeroCopyReaderPool, ZeroCopySubmitter,
        allocate_pinned_ring_seed, build_shard_jobs,
    };

    struct ReleaseAllocAheadOnDrop<'r>(&'r AllocAheadPool, &'r dyn GpuBackend);
    impl Drop for ReleaseAllocAheadOnDrop<'_> {
        fn drop(&mut self) {
            self.0.release_unconsumed(self.1);
        }
    }

    let total_shards = parsed_shards.len();
    if total_shards == 0 {
        return Ok(());
    }

    let mut scalar_layouts: Vec<ExpertScalarSlabLayout> = Vec::with_capacity(total_shards);
    let mut shard_fds: Vec<ShardFdSlot> = Vec::with_capacity(total_shards);
    let mut jobs: Vec<ReadJob> = Vec::new();
    let mut shard_has_jobs: Vec<bool> = vec![false; total_shards];
    let mut alloc_requests: Vec<AllocRequest> = Vec::new();
    let mut total_scalar_tensors = 0usize;
    let mut last_scalar_shard: Option<usize> = None;

    for (shard_idx, (shard_path, _file_size, tensors)) in parsed_shards.iter().enumerate() {
        let layout = build_expert_scalar_slab_layout(tensors)?;
        total_scalar_tensors = total_scalar_tensors.saturating_add(layout.tensor_count);
        if layout.tensor_count > 0 {
            last_scalar_shard = Some(shard_idx);
        }
        let tensors_for_reader: Vec<(usize, u64, usize)> = tensors
            .iter()
            .enumerate()
            .filter(|(idx, _)| layout.offsets[*idx].is_none())
            .map(|(idx, tensor)| (idx, tensor.abs_offset, tensor.len))
            .collect();
        let use_alloc_ahead = alloc_ahead_enabled();
        if use_alloc_ahead {
            for &(idx, _, len) in &tensors_for_reader {
                if !routed_load
                    .as_deref()
                    .is_some_and(|load| load.contains_name(&tensors[idx].name))
                {
                    alloc_requests.push(AllocRequest {
                        shard_idx,
                        tensor_idx: idx,
                        bytes: len,
                    });
                }
            }
        }
        let wants_direct = try_direct_io && tensors.len() <= direct_io_tensor_cap;
        if try_direct_io && !wants_direct {
            tracing::info!(
                "  Shard {} has {} tensors (> {} cap) — using buffered+zerocopy path",
                shard_idx + 1,
                tensors.len(),
                direct_io_tensor_cap
            );
        }
        let shard_jobs = build_shard_jobs(shard_idx, &tensors_for_reader)?;
        shard_has_jobs[shard_idx] = !shard_jobs.is_empty();
        shard_fds.push(ShardFdSlot::new(
            shard_path.clone(),
            wants_direct,
            shard_jobs.len(),
        ));
        jobs.extend(shard_jobs);
        scalar_layouts.push(layout);
    }
    host_scalars.reserve(total_scalar_tensors);

    // Handle shards that have zero reader jobs (e.g., empty or scalar-only).
    let finish_shard_progress = |shard_idx: usize, offload_logged: bool| -> Result<()> {
        let free_now = gpu.free_memory().unwrap_or(0);
        let used = initial_free.saturating_sub(free_now);
        tracing::info!(
            "  Shard {}/{} done — GPU memory: {:.2} GB used, {:.2} GB free",
            shard_idx + 1,
            total_shards,
            used as f64 / (1024.0 * 1024.0 * 1024.0),
            free_now as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        crate::progress::shard_done(
            shard_idx + 1,
            total_shards,
            used as f64 / (1024.0 * 1024.0 * 1024.0),
            free_now as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        if !offload_logged && oom_reserve_bytes > 0 {
            check_oom_guard(
                gpu,
                oom_reserve_bytes,
                &format!(
                    "fast weight loading (shard {}/{})",
                    shard_idx + 1,
                    total_shards
                ),
            )?;
        }
        Ok(())
    };

    let mut scalar_bounce: Option<PinnedBounceCopier<'_>> = None;
    if jobs.is_empty() {
        for (shard_idx, (shard_path, _, tensors)) in parsed_shards.iter().enumerate() {
            let shard_name = shard_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            tracing::info!(
                "Fast-loading shard {}/{}: {} ({} tensors)",
                shard_idx + 1,
                total_shards,
                shard_name,
                tensors.len(),
            );
            crate::progress::shard_start(shard_idx + 1, total_shards, shard_name);
            load_shard_expert_scalar_slab(
                shard_path,
                tensors,
                &scalar_layouts[shard_idx],
                gpu,
                out,
                host_scalars,
                &mut scalar_bounce,
                offload_logged,
                allocation_audit,
            )?;
            finish_shard_progress(shard_idx, *offload_logged)?;
        }
        return Ok(());
    }

    let max_run_bytes = jobs.iter().map(|j| j.run_len).max().unwrap_or(1).max(1);
    let desired_ring_slots = if routed_load.is_some() && jobs.len() >= 128 {
        zerocopy_ring::ZERO_COPY_ROUTED_RING_SLOTS
    } else {
        zerocopy_ring::ZERO_COPY_RING_SLOTS
    };
    let (pinned_seed, remaining_ring_slots, ring_slot_bytes) =
        allocate_pinned_ring_seed(gpu, jobs.len(), max_run_bytes, desired_ring_slots)?;
    let total_ring_slots = pinned_seed.len().saturating_add(remaining_ring_slots);
    let pool = ZeroCopyReaderPool::new(pinned_seed, total_ring_slots);
    let alloc_ahead = AllocAheadPool::new(alloc_requests);
    let mut submitter = ZeroCopySubmitter::new(gpu)?;
    let num_workers = jobs.len().min(ZERO_COPY_READ_WORKERS);
    let num_alloc_workers = alloc_ahead.worker_count();

    let jobs_ref = &jobs;
    let shard_fds_ref = &shard_fds;
    let pool_ref = &pool;
    let alloc_ahead_ref = &alloc_ahead;
    let release_alloc_on_err = ReleaseAllocAheadOnDrop(alloc_ahead_ref, gpu);

    let run_result: Result<()> = std::thread::scope(|scope| {
        for _ in 0..num_workers {
            scope.spawn(move || {
                pool_ref.worker_loop(jobs_ref, shard_fds_ref);
            });
        }
        for _ in 0..num_alloc_workers {
            scope.spawn(move || {
                alloc_ahead_ref.worker_loop(gpu);
            });
        }
        if remaining_ring_slots > 0 {
            scope.spawn(move || {
                struct GrowerPanicGuard<'r>(&'r ZeroCopyReaderPool);
                impl Drop for GrowerPanicGuard<'_> {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            self.0.record_worker_panic("pinned ring grower worker");
                        }
                    }
                }
                let _panic_guard = GrowerPanicGuard(pool_ref);
                if let Err(err) = gpu.bind_to_thread() {
                    pool_ref.record_error(err);
                    return;
                }
                for _ in 0..remaining_ring_slots {
                    if pool_ref.is_cancelled() {
                        return;
                    }
                    match gpu.alloc_host_pinned(ring_slot_bytes) {
                        Ok(buf) => pool_ref.return_one(buf),
                        Err(err) => {
                            pool_ref.record_error(err);
                            return;
                        }
                    }
                }
            });
        }

        let _cancel_on_drop = CancelPoolOnDrop(pool_ref);
        let _cancel_alloc_on_drop = CancelAllocAheadOnDrop(alloc_ahead_ref);
        let mut reclaimed = Vec::with_capacity(desired_ring_slots);
        let mut planned_copies: Vec<PlannedCopy> = Vec::with_capacity(64);
        let mut active_tensor: Option<ActiveTensor> = None;
        let mut next_shard_to_announce = 0usize;

        let announce_shards_up_to = |target_shard: usize,
                                     next_shard: &mut usize,
                                     out: &mut HashMap<String, WeightTensor>,
                                     host_scalars: &mut HashMap<String, f32>,
                                     scalar_bounce: &mut Option<PinnedBounceCopier<'a>>,
                                     offload_logged: &mut bool,
                                     allocation_audit: &mut FastLoadAllocationAudit|
         -> Result<()> {
            while *next_shard <= target_shard {
                let idx = *next_shard;
                let (shard_path, _, tensors) = &parsed_shards[idx];
                let shard_name = shard_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default();
                tracing::info!(
                    "Fast-loading shard {}/{}: {} ({} tensors)",
                    idx + 1,
                    total_shards,
                    shard_name,
                    tensors.len(),
                );
                crate::progress::shard_start(idx + 1, total_shards, shard_name);
                load_shard_expert_scalar_slab(
                    shard_path,
                    tensors,
                    &scalar_layouts[idx],
                    gpu,
                    out,
                    host_scalars,
                    scalar_bounce,
                    offload_logged,
                    allocation_audit,
                )?;
                if last_scalar_shard == Some(idx) {
                    *scalar_bounce = None;
                }
                if !shard_has_jobs[idx] {
                    finish_shard_progress(idx, *offload_logged)?;
                }
                *next_shard += 1;
            }
            Ok(())
        };

        for (job_idx, job) in jobs_ref.iter().enumerate() {
            announce_shards_up_to(
                job.shard_idx,
                &mut next_shard_to_announce,
                out,
                host_scalars,
                &mut scalar_bounce,
                offload_logged,
                allocation_audit,
            )?;

            let (buf, base_slice_off) =
                pool_ref.take_ready(job_idx, &mut submitter, &mut reclaimed)?;
            load_trace!(
                "copier: job #{job_idx} shard {} ({} slices, {} bytes) ready",
                job.shard_idx + 1,
                job.slices.len(),
                job.run_len
            );
            let (shard_path, _, tensors) = &parsed_shards[job.shard_idx];
            planned_copies.clear();

            for slice in &job.slices {
                let meta = &tensors[slice.tensor_idx];
                let src_off = base_slice_off + slice.rel_offset_in_run;

                let (owning_base, base_offset, managed) = if slice.is_first {
                    let grouped_destination = routed_load
                        .as_deref_mut()
                        .map(|load| load.destination(shard_path, meta, gpu))
                        .transpose()?
                        .flatten();
                    let resolved = if let Some((base, offset, allocated_bytes)) =
                        grouped_destination
                    {
                        if let Some(bytes) = allocated_bytes {
                            allocation_audit.record(bytes, false);
                        }
                        (base, offset, false)
                    } else if let Some(prefetched) =
                        alloc_ahead_ref.take_if_scheduled(job.shard_idx, slice.tensor_idx)?
                    {
                        if prefetched.managed && !*offload_logged {
                            tracing::warn!(
                                "GPU alloc failed for {} ({} bytes) — switching to managed (UVM) memory",
                                meta.name,
                                meta.len
                            );
                            *offload_logged = true;
                        }
                        allocation_audit.record(meta.len, prefetched.managed);
                        (prefetched.ptr, 0usize, prefetched.managed)
                    } else {
                        let (p, is_managed) = match gpu.alloc(meta.len) {
                            Ok(p) => (p, false),
                            Err(_) => {
                                if !*offload_logged {
                                    tracing::warn!(
                                        "GPU alloc failed for {} ({} bytes) — switching to managed (UVM) memory",
                                        meta.name,
                                        meta.len
                                    );
                                    *offload_logged = true;
                                }
                                (gpu.alloc_managed(meta.len)?, true)
                            }
                        };
                        allocation_audit.record(meta.len, is_managed);
                        (p, 0usize, is_managed)
                    };
                    if !slice.is_last {
                        active_tensor = Some(ActiveTensor {
                            tensor_idx: slice.tensor_idx,
                            owning_base: resolved.0,
                            base_offset: resolved.1,
                            managed: resolved.2,
                        });
                    }
                    resolved
                } else {
                    let active = if slice.is_last {
                        active_tensor
                            .take()
                            .context("missing active multi-chunk tensor on final slice")?
                    } else {
                        let a = active_tensor
                            .as_ref()
                            .context("missing active multi-chunk tensor on middle slice")?;
                        ActiveTensor {
                            tensor_idx: a.tensor_idx,
                            owning_base: a.owning_base,
                            base_offset: a.base_offset,
                            managed: a.managed,
                        }
                    };
                    anyhow::ensure!(
                        active.tensor_idx == slice.tensor_idx,
                        "multi-chunk tensor index mismatch"
                    );
                    (active.owning_base, active.base_offset, active.managed)
                };

                let view_offset = base_offset
                    .checked_add(slice.tensor_offset)
                    .ok_or_else(|| anyhow::anyhow!("zero-copy view offset overflow"))?;
                if managed {
                    if slice.len > 0 {
                        let bytes = buf.pinned_slice_range(src_off, slice.len)?;
                        gpu.copy_h2d_managed(bytes.as_bytes(), owning_base.offset(view_offset))?;
                    }
                } else if slice.len > 0 {
                    planned_copies.push(PlannedCopy {
                        src_offset: src_off,
                        len: slice.len,
                        owning_base,
                        view_offset,
                    });
                }

                if slice.is_last {
                    if slice.is_first && meta.dtype == WeightDtype::FP32 && meta.len == 4 {
                        let bytes = buf.pinned_slice_range(src_off, 4)?;
                        let b = bytes.as_bytes();
                        host_scalars.insert(
                            meta.name.clone(),
                            f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        );
                    }
                    out.insert(
                        meta.name.clone(),
                        WeightTensor {
                            ptr: owning_base.offset(base_offset),
                            shape: meta.shape.clone(),
                            dtype: meta.dtype,
                        },
                    );
                }
            }

            if let Some(unused_buf) = submitter.submit_batch(buf, &planned_copies)? {
                pool_ref.return_one(unused_buf);
            }
            submitter.reclaim_ready(&mut reclaimed)?;
            pool_ref.return_buffers(&mut reclaimed);

            if job.is_last_in_shard {
                finish_shard_progress(job.shard_idx, *offload_logged)?;
            }
        }

        // Announce any trailing shards that had zero reader jobs.
        if total_shards > 0 && next_shard_to_announce < total_shards {
            announce_shards_up_to(
                total_shards - 1,
                &mut next_shard_to_announce,
                out,
                host_scalars,
                &mut scalar_bounce,
                offload_logged,
                allocation_audit,
            )?;
        }
        Ok(())
    });

    run_result?;
    std::mem::forget(release_alloc_on_err);
    submitter.drain()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_io_cap_unset_preserves_configured_values() -> Result<()> {
        for configured in [0, 1, DEFAULT_DIRECT_IO_TENSOR_CAP, usize::MAX] {
            assert_eq!(
                effective_direct_io_tensor_cap(configured, None)?,
                configured
            );
        }
        Ok(())
    }

    #[test]
    fn direct_io_cap_accepts_only_positive_ascii_decimal_usize() -> Result<()> {
        for (value, expected) in [("1", 1), ("20000", 20_000), ("00020000", 20_000)] {
            assert_eq!(
                effective_direct_io_tensor_cap(5000, Some(std::ffi::OsStr::new(value)))?,
                expected,
            );
        }
        assert_eq!(
            effective_direct_io_tensor_cap(
                5000,
                Some(std::ffi::OsStr::new(&usize::MAX.to_string())),
            )?,
            usize::MAX,
        );
        Ok(())
    }

    #[test]
    fn direct_io_cap_rejects_zero_whitespace_signs_unicode_and_overflow() {
        for value in [
            "",
            "0",
            "0000",
            " 20000",
            "20000 ",
            "20\n000",
            "\t20000",
            "+20000",
            "-1",
            "20_000",
            "2e4",
            "0x5000",
            "\u{ff12}0000",
            "\u{0662}0000",
            "20000\0",
        ] {
            assert!(
                effective_direct_io_tensor_cap(5000, Some(std::ffi::OsStr::new(value))).is_err(),
                "accepted invalid cap {value:?}",
            );
        }
        let overflow = format!("{}0", usize::MAX);
        assert!(
            effective_direct_io_tensor_cap(5000, Some(std::ffi::OsStr::new(&overflow))).is_err()
        );
    }

    #[test]
    fn direct_io_cap_rejects_non_unicode_environment_bytes() {
        use std::os::unix::ffi::OsStrExt;

        let value = std::ffi::OsStr::from_bytes(&[b'2', 0xff, b'0']);
        assert!(effective_direct_io_tensor_cap(5000, Some(value)).is_err());
    }

    #[test]
    fn reader_owned_clone_survives_parent_drop_and_path_removal() -> Result<()> {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "spark-fast-reader-fd-{}-{unique}.bin",
            std::process::id()
        ));
        let mut parent_file = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        parent_file.write_all(&[1, 2, 3, 4])?;
        let reader_file = parent_file.try_clone()?;
        // The worker cannot reopen this path, and the parent closes its fd
        // before releasing the worker to read from its independent owner.
        std::fs::remove_file(&path)?;
        let (ready, wait) = std::sync::mpsc::sync_channel::<()>(0);
        let reader = std::thread::spawn(move || -> Result<Vec<u8>> {
            let raw_fd = reader_file.as_raw_fd();
            wait.recv_timeout(std::time::Duration::from_secs(2))?;
            let (buffer, start) = direct_io::read_tensor_aligned(raw_fd, 0, 4, false)?;
            Ok(buffer.as_slice()[start..start + 4].to_vec())
        });
        drop(parent_file);
        ready.send(())?;
        let bytes = reader
            .join()
            .map_err(|_| anyhow::anyhow!("reader ownership regression panicked"))??;
        assert_eq!(bytes, [1, 2, 3, 4]);
        Ok(())
    }

    fn meta(
        name: &str,
        dtype: WeightDtype,
        shape: Vec<usize>,
        abs_offset: u64,
        len: usize,
    ) -> header::TensorMeta {
        header::TensorMeta {
            name: name.to_string(),
            dtype,
            shape,
            abs_offset,
            len,
        }
    }

    #[test]
    fn allocation_audit_models_rounding_per_allocation() {
        let quantum = HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES;
        let mut audit = FastLoadAllocationAudit::default();

        audit.record(1, false);
        audit.record(quantum - 1, true);
        audit.record(quantum, false);
        audit.record(quantum + 1, true);

        assert_eq!(audit.allocation_count, 4);
        assert_eq!(audit.requested_bytes, 3 * quantum + 1);
        assert_eq!(audit.hypothetical_64k_rounded_bytes, 5 * quantum);
        assert_eq!(audit.managed_allocation_count, 2);
        assert_eq!(audit.managed_requested_bytes, 2 * quantum);
    }

    #[test]
    fn expert_scalar_slab_is_narrow_and_preserves_device_alignment() {
        let tensors = vec![
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                WeightDtype::FP32,
                vec![],
                100,
                4,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                WeightDtype::UInt8,
                vec![2, 8],
                104,
                16,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale",
                WeightDtype::FP32,
                vec![],
                120,
                4,
            ),
            meta(
                "model.language_model.layers.0.self_attn.q_proj.input_scale",
                WeightDtype::FP32,
                vec![],
                124,
                4,
            ),
        ];

        let layout = build_expert_scalar_slab_layout(&tensors).unwrap();
        assert_eq!(
            layout.offsets,
            vec![
                Some(EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES),
                None,
                Some(2 * EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES),
                None,
            ]
        );
        assert_eq!(layout.tensor_count, 2);
        assert_eq!(layout.payload_bytes, 8);
        assert_eq!(
            layout.allocation_bytes,
            3 * EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES
        );
        assert!(
            layout
                .offsets
                .iter()
                .flatten()
                .all(|offset| offset % EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES == 0)
        );
    }

    #[test]
    fn expert_scalar_slab_rejects_near_miss_metadata() {
        for tensor in [
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                WeightDtype::BF16,
                vec![],
                0,
                4,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                WeightDtype::FP32,
                vec![1],
                0,
                4,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                WeightDtype::FP32,
                vec![],
                0,
                8,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
                WeightDtype::FP32,
                vec![],
                0,
                4,
            ),
        ] {
            assert!(!is_expert_scalar_slab_candidate(&tensor));
        }
    }

    #[test]
    fn expert_scalar_slab_keeps_mtp_release_aliases_independent() {
        for suffix in ["weight_scale_2", "input_scale"] {
            let mtp = meta(
                &format!("mtp.layers.0.mlp.experts.0.gate_proj.{suffix}"),
                WeightDtype::FP32,
                vec![],
                0,
                4,
            );
            assert!(
                !is_expert_scalar_slab_candidate(&mtp),
                "plain MTP release must receive an independently allocated pointer"
            );

            let target = meta(
                &format!("model.language_model.layers.0.mlp.experts.0.gate_proj.{suffix}"),
                WeightDtype::FP32,
                vec![],
                0,
                4,
            );
            assert!(is_expert_scalar_slab_candidate(&target));
        }
    }

    #[test]
    fn expert_scalar_slab_reads_contiguous_and_split_runs_exactly() -> Result<()> {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "spark-fast-weight-scalar-slab-{}-{unique}.bin",
            std::process::id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let mut file_bytes = vec![0xA5; 32];
        file_bytes[8..12].copy_from_slice(&[1, 2, 3, 4]);
        file_bytes[12..16].copy_from_slice(&[5, 6, 7, 8]);
        file_bytes[24..28].copy_from_slice(&[9, 10, 11, 12]);
        file.write_all(&file_bytes)?;

        let tensors = vec![
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                WeightDtype::FP32,
                vec![],
                8,
                4,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale",
                WeightDtype::FP32,
                vec![],
                12,
                4,
            ),
            meta(
                "model.language_model.layers.0.self_attn.q_proj.input_scale",
                WeightDtype::FP32,
                vec![],
                16,
                4,
            ),
            meta(
                "model.language_model.layers.0.mlp.experts.1.down_proj.weight_scale_2",
                WeightDtype::FP32,
                vec![],
                24,
                4,
            ),
        ];
        let layout = build_expert_scalar_slab_layout(&tensors)?;
        let host = read_expert_scalar_slab(file.as_raw_fd(), false, &tensors, &layout)?;

        let scalar_bytes: Vec<&[u8]> = layout
            .offsets
            .iter()
            .flatten()
            .map(|offset| &host[*offset..*offset + std::mem::size_of::<f32>()])
            .collect();
        assert_eq!(
            scalar_bytes,
            vec![&[1, 2, 3, 4][..], &[5, 6, 7, 8][..], &[9, 10, 11, 12][..]]
        );
        assert_eq!(layout.tensor_count, 3);
        assert_eq!(layout.payload_bytes, 12);
        assert_eq!(
            layout.allocation_bytes,
            4 * EXPERT_SCALAR_SLAB_ALIGNMENT_BYTES
        );
        drop(file);
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn allocation_audit_counts_one_backend_allocation_per_scalar_slab() {
        let mut audit = FastLoadAllocationAudit::default();
        audit.record_expert_scalar_slab(4_608, 18_432, 1_179_904, false);

        assert_eq!(audit.allocation_count, 1);
        assert_eq!(audit.requested_bytes, 1_179_904);
        assert_eq!(audit.expert_scalar_slab_count, 1);
        assert_eq!(audit.expert_scalar_slab_tensor_count, 4_608);
        assert_eq!(audit.expert_scalar_slab_payload_bytes, 18_432);
        assert_eq!(audit.expert_scalar_slab_allocation_bytes, 1_179_904);
    }

    #[test]
    fn hypothetical_rounding_is_zero_safe_and_saturating() {
        assert_eq!(hypothetical_64k_round_up(0), 0);
        assert_eq!(
            hypothetical_64k_round_up(HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES),
            HYPOTHETICAL_ALLOCATION_QUANTUM_BYTES
        );
        assert_eq!(hypothetical_64k_round_up(usize::MAX), usize::MAX);
    }

    fn write_test_shard(dir: &Path, filename: &str, tensors: &[(&str, usize)]) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, bytes) in tensors {
            let start = data.len();
            data.resize(start + bytes, name.as_bytes()[0]);
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "U8",
                    "shape": [bytes],
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(dir.join(filename)).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&data).unwrap();
    }

    #[test]
    fn fast_loader_rejects_invalid_peak_memory_multiplier() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("spark-fast-mult-{}-{unique}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        write_test_shard(&dir, "model.safetensors", &[("a", 64)]);

        let gpu = crate::gpu::mock::MockGpuBackend::new();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0, 0.5] {
            let mut loader = FastSafetensorsLoader::new();
            loader.try_direct_io = false;
            loader.peak_memory_multiplier = Some(bad);
            assert!(
                loader.load(&dir, &gpu, 0).is_err(),
                "invalid peak_memory_multiplier {bad} must be rejected"
            );
        }
        assert_eq!(gpu.alloc_count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fast_loader_includes_extra_weights_in_preflight_skip_and_oom_reserve() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("spark-fast-extra-{}-{unique}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        write_test_shard(&dir, "model.safetensors", &[("a", 64)]);
        write_test_shard(
            &dir,
            "extra_weights.safetensors",
            &[("mtp.keep", 36), ("mtp.drop", 100)],
        );

        let gpu = crate::gpu::mock::MockGpuBackend::new();
        let mock_free = gpu.free_memory().unwrap();
        // Combined bytes = 64 + 36 + 100 = 200; budget = 100 -> must fail pre-flight with 0 allocs.
        let mut loader = FastSafetensorsLoader::new();
        loader.try_direct_io = false;
        loader.peak_memory_multiplier = Some(1.0);
        let err = loader.load(&dir, &gpu, mock_free - 100).err().unwrap();
        assert!(format!("{err:#}").contains("OOM pre-flight"), "{err:#}");
        assert_eq!(gpu.alloc_count(), 0);

        // With extra_skip dropping `mtp.drop` (100 B), remaining 64 + 36 = 100 B fits exactly,
        // and `mtp.drop` is not loaded into the store.
        loader.extra_skip = Some(std::sync::Arc::new(|name| name == "mtp.drop"));
        let store = loader.load(&dir, &gpu, mock_free - 100).unwrap();
        assert!(store.contains("a"));
        assert!(store.contains("mtp.keep"));
        assert!(!store.contains("mtp.drop"));
        assert_eq!(store.len(), 2);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fast_loader_rejects_invalid_grouped_routed_payload_multiplier() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "spark-fast-grouped-mult-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir(&dir).unwrap();
        write_test_shard(&dir, "model.safetensors", &[("a", 64)]);

        let gpu = crate::gpu::mock::MockGpuBackend::new();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0, 0.5] {
            let mut loader = FastSafetensorsLoader::new();
            loader.try_direct_io = false;
            loader.peak_memory_multiplier = Some(1.165);
            loader.grouped_routed_payload_multiplier = Some(bad);
            assert!(
                loader.load(&dir, &gpu, 0).is_err(),
                "invalid grouped_routed_payload_multiplier {bad} must be rejected"
            );
        }
        assert_eq!(gpu.alloc_count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn resolve_fast_load_admission_splits_only_flash_next_48x512_grouped_payload() {
        const FN_PAYLOAD: usize = 67_947_724_800;
        const FN_RESIDENT: usize = 77_493_858_300;
        const FN_OVERHEAD: usize = 1_152 * 256;
        const CONSTRUCTION: usize = 4_391_604_224;
        const RESERVE: usize = 12 * 1024 * 1024 * 1024;
        const MEASURED_MAX_STORE_BYTES: usize = 80_487 * 1024 * 1024;

        let fn_load = RoutedBackingLoad::stub_for_admission_test(true, FN_PAYLOAD, FN_OVERHEAD);
        let fn_store =
            resolve_fast_load_admission(FN_RESIDENT, 1.165, Some(1.10), Some(&fn_load), 0, 0)
                .unwrap();
        assert_eq!(fn_store.grouped_split, Some((FN_PAYLOAD, 1.10)));
        assert!(
            fn_store.peak >= MEASURED_MAX_STORE_BYTES,
            "Flash-Next grouped store estimate ({} MiB) must be >= 80,487 MiB",
            fn_store.peak / (1024 * 1024),
        );

        let fn_full = resolve_fast_load_admission(
            FN_RESIDENT,
            1.165,
            Some(1.10),
            Some(&fn_load),
            CONSTRUCTION,
            RESERVE,
        )
        .unwrap();
        let ungrouped = resolve_fast_load_admission(
            FN_RESIDENT,
            1.165,
            Some(1.10),
            None,
            CONSTRUCTION,
            RESERVE,
        )
        .unwrap();
        assert_eq!(ungrouped.grouped_split, None);
        assert!(fn_full.peak < ungrouped.peak);
        assert!(fn_full.required < ungrouped.required);

        // 35B (40x256) grouped plan must NOT use the Flash-Next 1.10 multiplier.
        const Q35B_PAYLOAD: usize = 18_119_393_280;
        const Q35B_RESIDENT: usize = 21_500_000_000;
        const Q35B_OVERHEAD: usize = 480 * 256;
        let q35b_load =
            RoutedBackingLoad::stub_for_admission_test(false, Q35B_PAYLOAD, Q35B_OVERHEAD);
        let q35b = resolve_fast_load_admission(
            Q35B_RESIDENT,
            1.165,
            Some(1.10),
            Some(&q35b_load),
            CONSTRUCTION,
            RESERVE,
        )
        .unwrap();
        assert_eq!(q35b.grouped_split, None);
        let (expected_q35b_peak, expected_q35b_req) =
            crate::weights::loader::combined_admission_bytes(
                Q35B_RESIDENT,
                1.165,
                CONSTRUCTION + Q35B_OVERHEAD,
                RESERVE,
            )
            .unwrap();
        assert_eq!(
            (q35b.peak, q35b.required),
            (expected_q35b_peak, expected_q35b_req)
        );
    }
}
