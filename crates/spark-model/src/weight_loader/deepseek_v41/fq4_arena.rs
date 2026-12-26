// SPDX-License-Identifier: AGPL-3.0-only

//! Tiered **UMA + Page-Aligned NVMe Matrix-Gauge `DFloat4` (`fq4-k384`)** expert arena for
//! **DeepSeek-V4.1-Flash** (`384 / 384` routed experts active = `0%` pruning).
//!
//! Architecture:
//!   1. **100% UMA-Resident Metadata (`~2.80 GB` across 40 layers):**
//!      All 384 experts' `e2m1_lut`, `scale_lut`, `expert_delta_scale2`, `expert_row_bases`,
//!      `expert_tile_headers`, `q_in_signs_u32`, and `q_out_signs_u32` stay permanently pinned
//!      in unified GB10 device memory.
//!   2. **Static Hot Tier + Dynamic GPU-UMA LRU Tier (`~62 GB` across 40 layers):**
//!      Top-ranked experts per layer (ranked by router `gate.bias`) are uploaded once at load
//!      time; an additional `K_lru >= 48` full-sized expert bundle slots per layer serve as a
//!      live GPU-UMA LRU cache so topic-coherent experts hit `0`-I/O GPU memory across tokens.
//!   3. **Zero-Page-Cache 4096B-Aligned NVMe Streaming (`pread` + `POSIX_FADV_DONTNEED`):**
//!      Each expert's `[w1 | w3 | w2]` `DFloat4` bitstreams are packed contiguously on a 4096-byte
//!      physical page boundary. Cold misses issue one parallel `pread` per expert and immediately
//!      advise `POSIX_FADV_DONTNEED`, guaranteeing **zero Linux page-cache growth** on UMA hosts.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::thread;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::cb3_arena::ARENA_BUDGET_GB_ENV;
use super::device_allocs::{DeviceAllocs, SharedGpu};

/// Subdirectory inside the DeepSeek-V4.1 checkpoint holding the 384-expert `DFloat4` pack.
pub const FQ4_PACK_SUBDIR: &str = "fq4-k384";

/// Expected `manifest.json` format identifier for `DFloat4` `384/384`-expert packs.
pub const FQ4_FORMAT_ID: &str = "dsv41-fq4-df4-k384";

/// Expected `manifest.json` format identifier for Gosset `E8-16` / adaptive `w2-E8-24`
/// `384/384`-expert DeepSeek-V4.1 packs.
pub const FQ4_E8F16_FORMAT_ID: &str = "dsv41-fq4-e8f16-k384";

/// Model-agnostic override for total GPU-resident FQ4 expert slots (`pinned + lru`) per layer.
pub const FQ4_GENERIC_RESIDENT_EXPERTS_ENV: &str = "ATLAS_FQ4_RESIDENT_EXPERTS";

/// Legacy DeepSeek-V4.1 alias for [`FQ4_GENERIC_RESIDENT_EXPERTS_ENV`].
pub const FQ4_RESIDENT_EXPERTS_ENV: &str = "ATLAS_DSV41_FQ4_RESIDENT_EXPERTS";

/// Explicit escape hatch (`=1`) bypassing the UMA budget cap on
/// `ATLAS_FQ4_RESIDENT_EXPERTS` / `ATLAS_DSV41_FQ4_RESIDENT_EXPERTS`.
pub const FQ4_FORCE_RESIDENT_EXPERTS_ENV: &str = "ATLAS_FQ4_FORCE_RESIDENT_EXPERTS";

/// Returns `true` when a `manifest.json` format tag denotes a fixed-rate Gosset `E8-16`
/// (with optional per-expert adaptive `w2-E8-24` residual bitplane) pack.
#[must_use]
pub fn is_e8f16_format(format: &str) -> bool {
    format.contains("-fq4-e8f16-")
}

/// Lightweight summary parsed from `<pack_dir>/manifest.json` for startup logging and fit checks.
#[derive(Debug, Clone)]
pub struct Fq4PackSummary {
    pub format: String,
    pub layers_present: usize,
    pub experts_per_layer: usize,
    pub total_pack_bytes: u64,
    pub is_e8f16: bool,
}

/// Parse `<pack_dir>/manifest.json` without allocating any GPU memory or opening layer shards.
pub fn read_fq4_pack_summary(pack_dir: &Path) -> Result<Fq4PackSummary> {
    let manifest_path = pack_dir.join("manifest.json");
    let raw = std::fs::read_to_string(&manifest_path).with_context(|| {
        format!(
            "reading FluxQuant-4 manifest at {}",
            manifest_path.display()
        )
    })?;
    let manifest: Fq4Manifest = serde_json::from_str(&raw)
        .with_context(|| format!("parsing {}", manifest_path.display()))?;
    let is_e8f16 = is_e8f16_format(&manifest.format);
    Ok(Fq4PackSummary {
        format: manifest.format,
        layers_present: manifest.layers_present,
        experts_per_layer: manifest.experts_per_layer,
        total_pack_bytes: manifest.total_pack_bytes,
        is_e8f16,
    })
}

/// Optional override for minimum free-UMA headroom in decimal GB (default `16.0`).
pub const FQ4_MIN_HEADROOM_GB_ENV: &str = "ATLAS_FQ4_MIN_HEADROOM_GB";

/// Optional multi-width bitplane profile (`EXLR8`-style dynamic load-time bpw selection):
/// - `full` (default): retain all on-disk `w2-E8-24` residual bitplanes.
/// - `e8-16` / `k2`: trim all `w2-E8-24` residuals at load time (`2.0625 bpw`, zero re-quantization).
/// - `auto`: retain all `w2-E8-24` residuals when the pack fits within UMA headroom, otherwise
///   greedily trim lowest-priority interior-layer `w2-E8-24` residuals so `100%` of experts stay
///   UMA-resident (`0` NVMe I/O) while preserving headroom.
/// - `<name>`: select a named profile from `manifest.json`'s optional `width_profiles` map.
pub const FQ4_WIDTH_PROFILE_ENV: &str = "ATLAS_FQ4_WIDTH_PROFILE";

const AUTO_PROFILE_FLOOR_MARGIN_MIB: u64 = 1536;
const FQ4_MIB: u64 = 1024 * 1024;

/// Resolve the host `MemAvailable` watch floor (`FLUX_MEM_FLOOR_MIB` / `ATLAS_MEM_FLOOR_MIB`)
/// in bytes, defaulting to `startup_ledger::DEFAULT_SERVE_WATCH_FLOOR_MIB` (`12,288 MiB`).
/// Explicit `"0"` or `"off"` disables the watch floor (`0` bytes).
#[must_use]
pub(super) fn resolve_fq4_watch_floor_bytes(mut lookup: impl FnMut(&str) -> Option<String>) -> u64 {
    for key in ["FLUX_MEM_FLOOR_MIB", "ATLAS_MEM_FLOOR_MIB"] {
        if let Some(raw) = lookup(key) {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
                return 0;
            }
            if let Ok(mib) = trimmed.parse::<u64>() {
                return mib.saturating_mul(FQ4_MIB);
            }
        }
    }
    (spark_runtime::startup_ledger::DEFAULT_SERVE_WATCH_FLOOR_MIB as u64).saturating_mul(FQ4_MIB)
}

/// Compute the safe UMA headroom floor for `Fq4ExpertArena` (mirroring `fq15_moe.rs`).
///
/// Always reserves at least `max(default_headroom, watch_floor, eff_startup_floor) + 1536 MiB`
/// unless `ATLAS_FQ4_MIN_HEADROOM_GB` is explicitly exported (which still respects the
/// qualification startup floor unless `ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1` is set).
#[must_use]
pub(super) fn effective_fq4_uma_headroom_bytes(
    default_headroom_bytes: u64,
    watch_floor_bytes: u64,
    startup_floor_bytes: u64,
    floor_override_selected: bool,
    explicit_min_headroom_bytes: Option<u64>,
) -> u64 {
    let eff_startup_floor = if floor_override_selected {
        0
    } else {
        startup_floor_bytes
    };
    let margin_bytes = AUTO_PROFILE_FLOOR_MARGIN_MIB.saturating_mul(FQ4_MIB);
    if let Some(explicit) = explicit_min_headroom_bytes {
        return if floor_override_selected {
            explicit
        } else {
            explicit.max(eff_startup_floor.saturating_add(margin_bytes))
        };
    }
    default_headroom_bytes
        .max(watch_floor_bytes)
        .max(eff_startup_floor)
        .saturating_add(margin_bytes)
}

/// Resolve total resident expert slots per layer, capping `ATLAS_FQ4_RESIDENT_EXPERTS`
/// against `auto_slots_per_layer` unless `force_bypass` (`ATLAS_FQ4_FORCE_RESIDENT_EXPERTS=1`)
/// is explicitly set.
fn resolve_fq4_resident_slots(
    requested_env_slots: Option<usize>,
    auto_slots_per_layer: usize,
    experts_per_layer: usize,
    force_bypass: bool,
) -> Result<(usize, bool)> {
    let Some(requested) = requested_env_slots else {
        return Ok((auto_slots_per_layer, false));
    };
    ensure!(
        (1..=experts_per_layer).contains(&requested),
        "{FQ4_GENERIC_RESIDENT_EXPERTS_ENV}/{FQ4_RESIDENT_EXPERTS_ENV}={requested} must be in 1..={experts_per_layer}"
    );
    if !force_bypass && requested > auto_slots_per_layer {
        return Ok((auto_slots_per_layer, true));
    }
    Ok((requested, false))
}

/// Load-time bit-width selection policy for nested `E8-16` + `w2-E8-24` FluxQuant-4 packs.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Fq4WidthProfileMode {
    Full,
    BaseE8,
    AutoFit,
    Named(String),
}

impl Fq4WidthProfileMode {
    fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "" | "full" | "default" => Self::Full,
            "e8-16" | "e8_16" | "k2" | "base" => Self::BaseE8,
            "auto" => Self::AutoFit,
            _ => Self::Named(trimmed.to_string()),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct Fq4WidthProfileSpec {
    #[serde(default)]
    default_w2_res_per_layer: Option<usize>,
    #[serde(default)]
    layer_w2_res_counts: HashMap<usize, usize>,
    #[serde(default)]
    max_bundle_bytes: Option<u64>,
}

#[must_use]
const fn e8f16_proj_base_bytes(n: usize, k: usize, scale_group: u32) -> usize {
    let n_tiles = n.div_ceil(16);
    let k_steps = k / 64;
    let d4_groups = if scale_group == 64 {
        k_steps.div_ceil(16)
    } else {
        k_steps.div_ceil(4)
    };
    (n_tiles * k_steps * 64 + n_tiles * d4_groups * 32) * 4
}

#[must_use]
const fn e8f16_proj_res_bytes(n: usize, k: usize) -> usize {
    let n_tiles = n.div_ceil(16);
    let k_steps = k / 64;
    n_tiles * k_steps * 32 * 4
}

struct TrimCandidate {
    layer_idx: usize,
    eid: usize,
    edge_dist: usize,
    router_bias: f32,
    trimmed_len: usize,
    reclaim_bytes: u64,
}

/// Deterministically selects the lowest-priority `w2-E8-24` residual experts to trim until
/// `reclaim_target_bytes` is met (preferring interior layers and lowest router-bias experts).
fn select_w2_trims_for_budget(
    mut candidates: Vec<TrimCandidate>,
    reclaim_target_bytes: u64,
) -> Vec<(usize, usize, usize, u64)> {
    if reclaim_target_bytes == 0 {
        return Vec::new();
    }
    candidates.sort_by(|a, b| {
        b.edge_dist
            .cmp(&a.edge_dist)
            .then_with(|| a.router_bias.total_cmp(&b.router_bias))
            .then_with(|| b.eid.cmp(&a.eid))
            .then_with(|| a.layer_idx.cmp(&b.layer_idx))
    });
    let mut selected = Vec::new();
    let mut reclaimed = 0u64;
    for c in candidates {
        if reclaimed >= reclaim_target_bytes {
            break;
        }
        reclaimed = reclaimed.saturating_add(c.reclaim_bytes);
        selected.push((c.layer_idx, c.eid, c.trimmed_len, c.reclaim_bytes));
    }
    selected
}

/// Minimum device-memory headroom (`16.0 GB` decimal / `14.9 GiB`) left AFTER all layers'
/// metadata, static hot experts, and GPU-UMA LRU slots are allocated on unified-memory GB10.
const MIN_FQ4_HEADROOM_BYTES: u64 = 16_000_000_000;

/// Minimum dynamic GPU-UMA LRU slots per layer when tiered (`48` covers `T <= 8` × `top-6 = 48`
/// simultaneously active picks in a single pass with zero sub-batching).
const MIN_LRU_SLOTS: usize = 48;

#[derive(Debug, Clone, Deserialize)]
struct Fq4ShardEntry {
    layer: usize,
    file: String,
    file_bytes: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct Fq4Manifest {
    format: String,
    layers_present: usize,
    experts_per_layer: usize,
    tile_k: usize,
    total_pack_bytes: u64,
    shards: Vec<Fq4ShardEntry>,
    #[serde(default)]
    width_profiles: HashMap<String, Fq4WidthProfileSpec>,
}

/// Permanently UMA-resident metadata pointers for one `[E=384, N, K]` projection (`w1`, `w3`, `w2`).
#[derive(Debug, Clone, Copy)]
pub struct Fq4ProjMetaDevice {
    pub n: u32,
    pub k: u32,
    pub tile_k: u32,
    pub eora_rank: u32,
    pub scale_group: u32,
    pub e2m1_lut: DevicePtr,
    pub scale_lut: DevicePtr,
    pub expert_delta_scale2: DevicePtr,
    pub expert_res_beta: DevicePtr,
    pub expert_row_bases: DevicePtr,
    pub expert_tile_headers: DevicePtr,
    pub q_in_signs_u32: DevicePtr,
    pub q_out_signs_u32: DevicePtr,
    pub eora_l_fp8: DevicePtr,
    pub eora_l_scales: DevicePtr,
    pub eora_r_fp8: DevicePtr,
    pub eora_r_scales: DevicePtr,
}

struct LayerLruState {
    lru_slot_ptrs: Vec<DevicePtr>,
    lru_occupant: Vec<Option<usize>>,
    expert_to_lru: Vec<Option<usize>>,
    lru_stamp: Vec<u64>,
    lru_protected_epoch: Vec<u64>,
    clock: u64,
    batch_epoch: u64,
    hits: u64,
    misses: u64,
}

/// Per-layer metadata, static hot pointers, dynamic GPU-UMA LRU cache, and NVMe shard handle.
pub struct Fq4LayerResidency {
    pub layer: usize,
    pub w1: Fq4ProjMetaDevice,
    pub w3: Fq4ProjMetaDevice,
    pub w2: Fq4ProjMetaDevice,
    shard_file: File,
    bundle_file_offsets: Vec<u64>,
    bundle_byte_lens: Vec<usize>,
    w3_byte_offs: Vec<u64>,
    w2_byte_offs: Vec<u64>,
    pinned_ptrs: Vec<Option<DevicePtr>>,
    resident_device_ptrs: Option<(DevicePtr, DevicePtr, DevicePtr)>,
    lru_capacity: usize,
    lru: Mutex<LayerLruState>,
}

/// Resident/Tiered `DFloat4` or Fixed-Rate Gosset `E8-16` expert arena (`freed on drop`).
pub struct Fq4ExpertArena {
    layers: Vec<Fq4LayerResidency>,
    experts_per_layer: usize,
    pinned_per_layer: usize,
    lru_per_layer: usize,
    tile_k: usize,
    is_e8f16: bool,
    resident_bytes: u64,
    _allocs: DeviceAllocs,
}

#[derive(Debug, Clone)]
struct StMeta {
    dtype: String,
    shape: Vec<usize>,
    offsets: (u64, u64),
}

struct StreamingSafetensors {
    file: File,
    data_base: u64,
    tensors: HashMap<String, StMeta>,
}

struct MetaSlabAllocator {
    cur_slab: DevicePtr,
    cur_used: usize,
    cur_cap: usize,
    slab_count: usize,
    total_allocated: usize,
}

impl MetaSlabAllocator {
    const SLAB_BYTES: usize = 32 * 1024 * 1024;
    const ALIGN: usize = 256;

    const fn new() -> Self {
        Self {
            cur_slab: DevicePtr::NULL,
            cur_used: 0,
            cur_cap: 0,
            slab_count: 0,
            total_allocated: 0,
        }
    }

    fn suballoc(
        &mut self,
        gpu: &dyn GpuBackend,
        bytes: usize,
        allocs: &mut DeviceAllocs,
    ) -> Result<DevicePtr> {
        let aligned = bytes.max(Self::ALIGN).next_multiple_of(Self::ALIGN);
        if self.cur_slab.is_null() || self.cur_used + aligned > self.cur_cap {
            let cap = Self::SLAB_BYTES.max(aligned.next_multiple_of(4096));
            self.cur_slab = allocs.alloc(gpu, cap)?;
            self.cur_used = 0;
            self.cur_cap = cap;
            self.slab_count += 1;
            self.total_allocated += cap;
        }
        let ptr = DevicePtr(self.cur_slab.0 + self.cur_used as u64);
        self.cur_used += aligned;
        Ok(ptr)
    }
}

impl StreamingSafetensors {
    fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("opening FQ4 shard {}", path.display()))?;
        let mut lb = [0u8; 8];
        file.read_exact(&mut lb)?;
        let hlen = usize::try_from(u64::from_le_bytes(lb)).context("header length overflow")?;
        let mut hb = vec![0u8; hlen];
        file.read_exact(&mut hb)?;
        let root: Value = serde_json::from_slice(&hb)?;
        let obj = root
            .as_object()
            .context("safetensors header is not a JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val["dtype"]
                .as_str()
                .with_context(|| format!("{name}: missing dtype"))?
                .to_string();
            let shape = val["shape"]
                .as_array()
                .with_context(|| format!("{name}: missing shape"))?
                .iter()
                .map(|v| {
                    let dim = v.as_u64().with_context(|| format!("{name}: non-u64 dim"))?;
                    usize::try_from(dim).context("dim overflow")
                })
                .collect::<Result<Vec<usize>>>()?;
            let offs = val["data_offsets"]
                .as_array()
                .with_context(|| format!("{name}: missing data_offsets"))?;
            ensure!(offs.len() == 2, "{name}: invalid data_offsets");
            let s = offs[0].as_u64().context("start offset")?;
            let e = offs[1].as_u64().context("end offset")?;
            ensure!(e >= s, "{name}: end < start");
            tensors.insert(
                name.clone(),
                StMeta {
                    dtype,
                    shape,
                    offsets: (s, e),
                },
            );
        }
        Ok(Self {
            file,
            data_base: 8 + hlen as u64,
            tensors,
        })
    }

    fn read_host_bytes(
        &mut self,
        name: &str,
        expected_dtype: &str,
        expected_shape: Option<&[usize]>,
    ) -> Result<Vec<u8>> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("missing FQ4 tensor `{name}`"))?;
        ensure!(
            meta.dtype == expected_dtype,
            "FQ4 tensor `{name}`: expected dtype {expected_dtype}, got {}",
            meta.dtype
        );
        if let Some(exp_shape) = expected_shape {
            ensure!(
                meta.shape == exp_shape,
                "FQ4 tensor `{name}`: expected shape {exp_shape:?}, got {:?}",
                meta.shape
            );
        }
        let byte_len =
            usize::try_from(meta.offsets.1 - meta.offsets.0).context("tensor byte_len overflow")?;
        let mut out = vec![0u8; byte_len];
        self.file
            .seek(SeekFrom::Start(self.data_base + meta.offsets.0))?;
        self.file.read_exact(&mut out)?;
        Ok(out)
    }

    fn upload_checked(
        &mut self,
        name: &str,
        expected_dtype: &str,
        expected_shape: Option<&[usize]>,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        meta_slab: &mut MetaSlabAllocator,
        allocs: &mut DeviceAllocs,
    ) -> Result<(DevicePtr, u64)> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("missing FQ4 tensor `{name}`"))?;
        ensure!(
            meta.dtype == expected_dtype,
            "FQ4 tensor `{name}`: expected dtype {expected_dtype}, got {}",
            meta.dtype
        );
        if let Some(exp_shape) = expected_shape {
            ensure!(
                meta.shape == exp_shape,
                "FQ4 tensor `{name}`: expected shape {exp_shape:?}, got {:?}",
                meta.shape
            );
        }
        let byte_len =
            usize::try_from(meta.offsets.1 - meta.offsets.0).context("tensor byte_len overflow")?;
        buf.resize(byte_len, 0);
        self.file
            .seek(SeekFrom::Start(self.data_base + meta.offsets.0))?;
        self.file.read_exact(buf)?;

        let ptr = meta_slab.suballoc(gpu, byte_len.max(16), allocs)?;
        if byte_len > 0 {
            gpu.copy_h2d(buf, ptr)?;
        }
        Ok((ptr, byte_len as u64))
    }
}

#[cfg(target_os = "linux")]
mod linux_fadvise {
    pub const POSIX_FADV_RANDOM: i32 = 1;
    pub const POSIX_FADV_DONTNEED: i32 = 4;
    // SAFETY: Standard Linux glibc `posix_fadvise` C ABI (`<fcntl.h>`).
    unsafe extern "C" {
        pub fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
}

fn advise_random(file: &File) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `file.as_raw_fd()` is a valid open descriptor; `POSIX_FADV_RANDOM` is advisory.
        unsafe {
            let _ = linux_fadvise::posix_fadvise(
                file.as_raw_fd(),
                0,
                0,
                linux_fadvise::POSIX_FADV_RANDOM,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

fn drop_file_pages(file: &File, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    if let (Ok(off_i64), Ok(len_i64)) = (i64::try_from(offset), i64::try_from(len)) {
        // SAFETY: `file.as_raw_fd()` is a valid open descriptor; 4096B-aligned `DONTNEED` drops
        // clean page-cache pages immediately so cold NVMe reads never bloat unified memory.
        unsafe {
            let _ = linux_fadvise::posix_fadvise(
                file.as_raw_fd(),
                off_i64,
                len_i64,
                linux_fadvise::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

impl Fq4LayerResidency {
    #[inline]
    pub fn is_pinned(&self, expert_id: usize) -> bool {
        self.pinned_ptrs.get(expert_id).and_then(|x| *x).is_some()
    }

    #[inline]
    pub const fn lru_capacity(&self) -> usize {
        self.lru_capacity
    }

    /// Returns permanent `[E]` `(w1_ptrs, w3_ptrs, w2_ptrs)` device pointer tables when `100%` of
    /// experts in this layer are resident in UMA (`lru_capacity == 0`).
    #[inline]
    pub const fn resident_device_ptrs(&self) -> Option<(DevicePtr, DevicePtr, DevicePtr)> {
        self.resident_device_ptrs
    }

    /// Resolves `expert_ids` to `(w1_ptrs, w3_ptrs, w2_ptrs)` 64-bit device pointers.
    ///
    /// Any cold misses not currently in `pinned_ptrs` or `lru` are fetched in parallel via
    /// single-call 4096B-aligned `pread` + `POSIX_FADV_DONTNEED` and promoted into `lru`.
    /// Caller guarantees the number of distinct unpinned experts in `expert_ids` is `<= lru_capacity`.
    pub fn resolve_experts(
        &self,
        expert_ids: &[u32],
        gpu: &dyn GpuBackend,
        w1_ptrs: &mut Vec<u64>,
        w3_ptrs: &mut Vec<u64>,
        w2_ptrs: &mut Vec<u64>,
    ) -> Result<()> {
        w1_ptrs.clear();
        w3_ptrs.clear();
        w2_ptrs.clear();
        w1_ptrs.reserve(expert_ids.len());
        w3_ptrs.reserve(expert_ids.len());
        w2_ptrs.reserve(expert_ids.len());

        // Fast lock-free path when all experts are pinned in GPU UMA!
        if self.lru_capacity == 0 {
            for &eid_u32 in expert_ids {
                let eid = eid_u32 as usize;
                let base = self
                    .pinned_ptrs
                    .get(eid)
                    .and_then(|p| *p)
                    .with_context(|| {
                        format!("layer {}: unpinned expert {eid} with lru=0", self.layer)
                    })?;
                w1_ptrs.push(base.0);
                w3_ptrs.push(base.0 + self.w3_byte_offs[eid]);
                w2_ptrs.push(base.0 + self.w2_byte_offs[eid]);
            }
            return Ok(());
        }

        let mut state = self.lru.lock().expect("Fq4LayerResidency LRU poisoned");
        state.batch_epoch = state.batch_epoch.wrapping_add(1);
        let epoch = state.batch_epoch;

        let mut misses: Vec<usize> = Vec::new();
        for &eid_u32 in expert_ids {
            let eid = eid_u32 as usize;
            ensure!(
                eid < self.pinned_ptrs.len(),
                "layer {}: expert_id {eid} out of range",
                self.layer
            );
            if self.pinned_ptrs[eid].is_some() {
                state.hits += 1;
                continue;
            }
            if let Some(slot) = state.expert_to_lru[eid] {
                state.clock = state.clock.wrapping_add(1);
                state.lru_stamp[slot] = state.clock;
                state.lru_protected_epoch[slot] = epoch;
                state.hits += 1;
            } else if !misses.contains(&eid) {
                misses.push(eid);
                state.misses += 1;
            }
        }

        if !misses.is_empty() {
            let host_bundles: Vec<(usize, Vec<u8>)> = thread::scope(|s| -> Result<Vec<_>> {
                let mut handles = Vec::with_capacity(misses.len());
                for &eid in &misses {
                    let f = &self.shard_file;
                    let off = self.bundle_file_offsets[eid];
                    let len = self.bundle_byte_lens[eid];
                    handles.push(s.spawn(move || -> Result<(usize, Vec<u8>)> {
                        let mut buf = vec![0u8; len];
                        f.read_exact_at(&mut buf, off).with_context(|| {
                            format!("pread cold expert {eid} at off={off} len={len}")
                        })?;
                        drop_file_pages(f, off, len);
                        Ok((eid, buf))
                    }));
                }
                let mut loaded = Vec::with_capacity(handles.len());
                for h in handles {
                    loaded.push(h.join().expect("cold expert pread thread panicked")?);
                }
                Ok(loaded)
            })?;

            for (eid, bytes) in host_bundles {
                let mut best_slot: Option<usize> = None;
                let mut best_stamp = u64::MAX;
                for slot in 0..self.lru_capacity {
                    if state.lru_protected_epoch[slot] == epoch {
                        continue;
                    }
                    if state.lru_occupant[slot].is_none() {
                        best_slot = Some(slot);
                        break;
                    }
                    if state.lru_stamp[slot] < best_stamp {
                        best_stamp = state.lru_stamp[slot];
                        best_slot = Some(slot);
                    }
                }
                let victim = best_slot.with_context(|| {
                    format!(
                        "layer {}: LRU cache capacity {} exhausted in single sub-batch ({} misses)",
                        self.layer,
                        self.lru_capacity,
                        misses.len()
                    )
                })?;

                if let Some(old_eid) = state.lru_occupant[victim] {
                    state.expert_to_lru[old_eid] = None;
                }
                gpu.copy_h2d(&bytes, state.lru_slot_ptrs[victim])?;
                state.clock = state.clock.wrapping_add(1);
                state.lru_occupant[victim] = Some(eid);
                state.expert_to_lru[eid] = Some(victim);
                state.lru_stamp[victim] = state.clock;
                state.lru_protected_epoch[victim] = epoch;
            }
        }

        for &eid_u32 in expert_ids {
            let eid = eid_u32 as usize;
            let base = if let Some(pin) = self.pinned_ptrs[eid] {
                pin
            } else {
                let slot = state.expert_to_lru[eid]
                    .expect("resolved expert must be present in pinned or LRU tier");
                state.lru_slot_ptrs[slot]
            };
            w1_ptrs.push(base.0);
            w3_ptrs.push(base.0 + self.w3_byte_offs[eid]);
            w2_ptrs.push(base.0 + self.w2_byte_offs[eid]);
        }

        Ok(())
    }
}

impl Fq4ExpertArena {
    /// Loads all layers' compact metadata into GPU UMA and allocates the static hot + dynamic
    /// GPU-UMA LRU expert cache within the available unified-memory budget.
    pub fn load(
        pack_dir: &Path,
        expected_layers: usize,
        router_biases: Option<&[(usize, Vec<f32>)]>,
        shared: &SharedGpu,
    ) -> Result<Self> {
        Self::load_with_geometry(
            pack_dir,
            FQ4_FORMAT_ID,
            expected_layers,
            384,
            5120,
            2304,
            router_biases,
            shared,
        )
    }

    /// Loads any zero-pruning `DFloat4` `fq4_gauge_moe` expert pack (`DeepSeek-V4.1-Flash` `384/384`
    /// or `GLM-5.3-Flash` `288/288`) into the tiered GPU-UMA + zero-page-cache NVMe arena.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_geometry(
        pack_dir: &Path,
        expected_format: &str,
        expected_layers: usize,
        expected_experts: usize,
        hidden: usize,
        inter: usize,
        router_biases: Option<&[(usize, Vec<f32>)]>,
        shared: &SharedGpu,
    ) -> Result<Self> {
        Self::load_with_geometry_and_headroom(
            pack_dir,
            expected_format,
            expected_layers,
            expected_experts,
            hidden,
            inter,
            router_biases,
            MIN_FQ4_HEADROOM_BYTES,
            shared,
        )
    }

    /// Loads a zero-pruning `DFloat4` `fq4_gauge_moe` expert pack with a caller-specified default
    /// free-UMA headroom floor (used when KV cache, scratch, and drafter allocations are already
    /// materialized prior to arena load).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_geometry_and_headroom(
        pack_dir: &Path,
        expected_format: &str,
        expected_layers: usize,
        expected_experts: usize,
        hidden: usize,
        inter: usize,
        router_biases: Option<&[(usize, Vec<f32>)]>,
        default_headroom_bytes: u64,
        shared: &SharedGpu,
    ) -> Result<Self> {
        let gpu: &dyn GpuBackend = shared.as_ref();
        let manifest_path = pack_dir.join("manifest.json");
        let raw_manifest = std::fs::read_to_string(&manifest_path).with_context(|| {
            format!(
                "reading FluxQuant-4 manifest at {}",
                manifest_path.display()
            )
        })?;
        let manifest: Fq4Manifest = serde_json::from_str(&raw_manifest)
            .with_context(|| format!("parsing {}", manifest_path.display()))?;

        let is_e8f16 = is_e8f16_format(&manifest.format);
        let expected_e8f16 = expected_format.replace("-fq4-df4-", "-fq4-e8f16-");
        let format_ok =
            manifest.format == expected_format || (is_e8f16 && manifest.format == expected_e8f16);
        ensure!(
            format_ok,
            "unsupported FQ4 pack format `{}` (expected `{expected_format}`)",
            manifest.format
        );
        ensure!(
            manifest.layers_present == expected_layers && manifest.shards.len() == expected_layers,
            "FQ4 pack has {} layers, but model config expects {expected_layers}",
            manifest.layers_present
        );
        ensure!(
            manifest.experts_per_layer == expected_experts,
            "FQ4 pack experts_per_layer={} != {expected_experts}",
            manifest.experts_per_layer
        );

        let e = manifest.experts_per_layer;
        let tile_k = manifest.tile_k;

        let mut allocs = DeviceAllocs::owned(shared.clone());
        let mut meta_slab = MetaSlabAllocator::new();
        let mut uploaded_bytes: u64 = 0;
        let mut stage_buf = Vec::with_capacity(32 * 1024 * 1024);

        struct PendingLayer {
            layer: usize,
            w1: Fq4ProjMetaDevice,
            w3: Fq4ProjMetaDevice,
            w2: Fq4ProjMetaDevice,
            w2_res_betas: Option<Vec<f32>>,
            shard_file: File,
            bundle_file_offsets: Vec<u64>,
            bundle_byte_lens: Vec<usize>,
            w3_byte_offs: Vec<u64>,
            w2_byte_offs: Vec<u64>,
            max_bundle_bytes: usize,
        }

        // Pass 1: Upload 100% of compact metadata across all layers (`~2.80 GB` total for 40L)
        // and record exact 4096B-aligned per-expert NVMe bundle spans.
        let mut pending_layers = Vec::with_capacity(expected_layers);
        let mut max_layer_bundle_bytes = 0usize;

        for entry in &manifest.shards {
            let shard_path = pack_dir.join(&entry.file);
            if !shard_path.is_file() {
                bail!("missing FQ4 layer shard {}", shard_path.display());
            }
            let actual_bytes = std::fs::metadata(&shard_path)?.len();
            ensure!(
                actual_bytes == entry.file_bytes,
                "FQ4 shard {} size mismatch: manifest declares {} B, disk has {} B",
                shard_path.display(),
                entry.file_bytes,
                actual_bytes
            );

            let mut st = StreamingSafetensors::open(&shard_path)?;
            let w1 = Self::upload_proj_meta(
                &mut st,
                "w1",
                inter,
                hidden,
                e,
                tile_k,
                is_e8f16,
                &mut stage_buf,
                gpu,
                &mut meta_slab,
                &mut allocs,
                &mut uploaded_bytes,
            )?;
            let w3 = Self::upload_proj_meta(
                &mut st,
                "w3",
                inter,
                hidden,
                e,
                tile_k,
                is_e8f16,
                &mut stage_buf,
                gpu,
                &mut meta_slab,
                &mut allocs,
                &mut uploaded_bytes,
            )?;
            let w2 = Self::upload_proj_meta(
                &mut st,
                "w2",
                hidden,
                inter,
                e,
                tile_k,
                is_e8f16,
                &mut stage_buf,
                gpu,
                &mut meta_slab,
                &mut allocs,
                &mut uploaded_bytes,
            )?;

            let w2_res_betas = if is_e8f16 && st.tensors.contains_key("w2.expert_res_beta") {
                let raw = st.read_host_bytes("w2.expert_res_beta", "F32", Some(&[e]))?;
                let betas = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<f32>>();
                Some(betas)
            } else {
                None
            };

            let word_offs_raw =
                st.read_host_bytes("expert_bundle_word_offsets", "U64", Some(&[e]))?;
            let word_lens_raw = st.read_host_bytes("expert_bundle_word_lens", "U32", Some(&[e]))?;
            let w3_offs_raw = st.read_host_bytes("expert_w3_word_offs", "U32", Some(&[e]))?;
            let w2_offs_raw = st.read_host_bytes("expert_w2_word_offs", "U32", Some(&[e]))?;

            let bundles_meta = st
                .tensors
                .get("expert_bundles_u32")
                .context("missing `expert_bundles_u32`")?;
            let bundles_file_base = st.data_base + bundles_meta.offsets.0;
            ensure!(
                bundles_file_base.is_multiple_of(4096),
                "layer {}: expert_bundles_u32 file offset {} is not 4096B-aligned",
                entry.layer,
                bundles_file_base
            );

            let mut bundle_file_offsets = Vec::with_capacity(e);
            let mut bundle_byte_lens = Vec::with_capacity(e);
            let mut w3_byte_offs = Vec::with_capacity(e);
            let mut w2_byte_offs = Vec::with_capacity(e);
            let mut max_b = 0usize;

            for idx in 0..e {
                let wo = u64::from_le_bytes(
                    word_offs_raw[idx * 8..(idx + 1) * 8]
                        .try_into()
                        .expect("8B"),
                );
                let wl = u32::from_le_bytes(
                    word_lens_raw[idx * 4..(idx + 1) * 4]
                        .try_into()
                        .expect("4B"),
                ) as usize;
                let w3o =
                    u32::from_le_bytes(w3_offs_raw[idx * 4..(idx + 1) * 4].try_into().expect("4B"))
                        as u64;
                let w2o =
                    u32::from_le_bytes(w2_offs_raw[idx * 4..(idx + 1) * 4].try_into().expect("4B"))
                        as u64;

                let f_off = bundles_file_base + wo * 4;
                let b_len = wl * 4;
                ensure!(
                    f_off.is_multiple_of(4096) && b_len.is_multiple_of(4096),
                    "layer {} expert {idx}: bundle ({f_off}, {b_len}) not 4096B-aligned",
                    entry.layer
                );
                bundle_file_offsets.push(f_off);
                bundle_byte_lens.push(b_len);
                w3_byte_offs.push(w3o * 4);
                w2_byte_offs.push(w2o * 4);
                max_b = max_b.max(b_len);
            }
            max_layer_bundle_bytes = max_layer_bundle_bytes.max(max_b);

            let shard_file = st.file;
            advise_random(&shard_file);
            // Drop any header/metadata page-cache pages from opening the shard
            drop_file_pages(&shard_file, 0, actual_bytes as usize);

            pending_layers.push(PendingLayer {
                layer: entry.layer,
                w1,
                w3,
                w2,
                w2_res_betas,
                shard_file,
                bundle_file_offsets,
                bundle_byte_lens,
                w3_byte_offs,
                w2_byte_offs,
                max_bundle_bytes: max_b,
            });
        }

        // Pass 2: Compute safe GPU-UMA residency (`pinned_per_layer + lru_per_layer`) and apply
        // any `EXLR8`-style dynamic `w2-E8-24` width profile (`ATLAS_FQ4_WIDTH_PROFILE`).
        let width_profile_mode = std::env::var(FQ4_WIDTH_PROFILE_ENV)
            .ok()
            .map(|raw| Fq4WidthProfileMode::parse(&raw))
            .unwrap_or(Fq4WidthProfileMode::Full);

        let free_after_meta: u64 = if gpu.is_unified_memory() {
            match spark_runtime::startup_ledger::mem_available_bytes() {
                Some(avail) => avail as u64,
                None => gpu
                    .free_memory()
                    .context("Fq4ExpertArena: querying free device memory")?
                    as u64,
            }
        } else {
            gpu.free_memory()
                .context("Fq4ExpertArena: querying free device memory")? as u64
        };

        let explicit_min_headroom_bytes: Option<u64> =
            if let Ok(raw_h) = std::env::var(FQ4_MIN_HEADROOM_GB_ENV) {
                let gb: f64 = raw_h.trim().parse().with_context(|| {
                    format!("{FQ4_MIN_HEADROOM_GB_ENV}={raw_h:?} invalid float")
                })?;
                ensure!(
                    gb.is_finite() && gb >= 0.0,
                    "{FQ4_MIN_HEADROOM_GB_ENV}={raw_h:?} must be finite and >= 0"
                );
                Some((gb.max(2.0) * 1e9) as u64)
            } else {
                None
            };

        let min_headroom_bytes: u64 = if gpu.is_unified_memory() {
            let watch_floor_bytes = resolve_fq4_watch_floor_bytes(|k| std::env::var(k).ok());
            let floor_override = spark_runtime::startup_ledger::floor_override_selected();
            let startup_floor_bytes = if floor_override {
                0
            } else {
                spark_runtime::startup_ledger::memavailable_floor_bytes()? as u64
            };
            effective_fq4_uma_headroom_bytes(
                default_headroom_bytes,
                watch_floor_bytes,
                startup_floor_bytes,
                floor_override,
                explicit_min_headroom_bytes,
            )
        } else {
            explicit_min_headroom_bytes.unwrap_or(default_headroom_bytes)
        };

        let budget_bytes: u64 = if let Ok(raw_gb) = std::env::var(ARENA_BUDGET_GB_ENV) {
            let gb: f64 = raw_gb
                .trim()
                .parse()
                .with_context(|| format!("{ARENA_BUDGET_GB_ENV}={raw_gb:?} invalid float"))?;
            ((gb * 1e9) as u64).saturating_sub(uploaded_bytes)
        } else {
            free_after_meta.saturating_sub(min_headroom_bytes)
        };

        if is_e8f16 && width_profile_mode != Fq4WidthProfileMode::Full {
            let w2_res_bytes = e8f16_proj_res_bytes(hidden, inter);
            let min_layer = pending_layers.iter().map(|pl| pl.layer).min().unwrap_or(0);
            let max_layer = pending_layers.iter().map(|pl| pl.layer).max().unwrap_or(0);
            let bias_for = |layer_id: usize, eid: usize| -> f32 {
                router_biases
                    .and_then(|rb| rb.iter().find(|(l, _)| *l == layer_id))
                    .and_then(|(_, v)| v.get(eid).copied())
                    .unwrap_or(0.0)
            };
            let trimmed_len_for = |pl: &PendingLayer, eid: usize| -> Option<(usize, u64)> {
                let betas = pl.w2_res_betas.as_ref()?;
                if betas[eid] == 0.0 || pl.w2.expert_res_beta.is_null() {
                    return None;
                }
                let w2_base = e8f16_proj_base_bytes(hidden, inter, pl.w2.scale_group);
                let base_end = (pl.w2_byte_offs[eid] as usize)
                    .checked_add(w2_base)?
                    .next_multiple_of(4096);
                let full_len = pl.bundle_byte_lens[eid];
                if full_len >= base_end.saturating_add(w2_res_bytes) {
                    Some((base_end, (full_len - base_end) as u64))
                } else {
                    None
                }
            };

            let initial_total_bytes: u64 = pending_layers
                .iter()
                .map(|pl| pl.bundle_byte_lens.iter().map(|&b| b as u64).sum::<u64>())
                .sum();
            let initial_w2_res_active: usize = pending_layers
                .iter()
                .map(|pl| {
                    (0..e)
                        .filter(|&eid| trimmed_len_for(pl, eid).is_some())
                        .count()
                })
                .sum();

            let mut trim_plan: Vec<(usize, usize, usize, u64)> = Vec::new();
            match &width_profile_mode {
                Fq4WidthProfileMode::Full => {}
                Fq4WidthProfileMode::BaseE8 => {
                    for (li, pl) in pending_layers.iter().enumerate() {
                        for eid in 0..e {
                            if let Some((tlen, saved)) = trimmed_len_for(pl, eid) {
                                trim_plan.push((li, eid, tlen, saved));
                            }
                        }
                    }
                }
                Fq4WidthProfileMode::AutoFit => {
                    let reclaim_needed = initial_total_bytes.saturating_sub(budget_bytes);
                    if reclaim_needed > 0 {
                        let mut cands = Vec::with_capacity(initial_w2_res_active);
                        for (li, pl) in pending_layers.iter().enumerate() {
                            let edge_dist = (pl.layer - min_layer).min(max_layer - pl.layer);
                            for eid in 0..e {
                                if let Some((tlen, saved)) = trimmed_len_for(pl, eid) {
                                    cands.push(TrimCandidate {
                                        layer_idx: li,
                                        eid,
                                        edge_dist,
                                        router_bias: bias_for(pl.layer, eid),
                                        trimmed_len: tlen,
                                        reclaim_bytes: saved,
                                    });
                                }
                            }
                        }
                        trim_plan = select_w2_trims_for_budget(cands, reclaim_needed);
                    }
                }
                Fq4WidthProfileMode::Named(name) => {
                    let spec = manifest.width_profiles.get(name).with_context(|| {
                        format!(
                            "{FQ4_WIDTH_PROFILE_ENV}={name:?} not found in manifest `width_profiles` \
                             (available: {:?})",
                            manifest.width_profiles.keys().collect::<Vec<_>>()
                        )
                    })?;
                    let mut remaining_bytes = initial_total_bytes;
                    let mut trimmed_mask = vec![vec![false; e]; pending_layers.len()];
                    for (li, pl) in pending_layers.iter().enumerate() {
                        let target_keep = spec
                            .layer_w2_res_counts
                            .get(&pl.layer)
                            .copied()
                            .or(spec.default_w2_res_per_layer);
                        if let Some(keep) = target_keep {
                            let mut active: Vec<(usize, f32, usize, u64)> = (0..e)
                                .filter_map(|eid| {
                                    trimmed_len_for(pl, eid).map(|(tlen, saved)| {
                                        (eid, bias_for(pl.layer, eid), tlen, saved)
                                    })
                                })
                                .collect();
                            if active.len() > keep {
                                active.sort_by(|a, b| {
                                    a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0))
                                });
                                let drop_n = active.len() - keep;
                                for &(eid, _, tlen, saved) in active.iter().take(drop_n) {
                                    trimmed_mask[li][eid] = true;
                                    remaining_bytes = remaining_bytes.saturating_sub(saved);
                                    trim_plan.push((li, eid, tlen, saved));
                                }
                            }
                        }
                    }
                    if let Some(cap) = spec.max_bundle_bytes {
                        let extra_needed = remaining_bytes.saturating_sub(cap);
                        if extra_needed > 0 {
                            let mut cands = Vec::new();
                            for (li, pl) in pending_layers.iter().enumerate() {
                                let edge_dist = (pl.layer - min_layer).min(max_layer - pl.layer);
                                for eid in 0..e {
                                    if trimmed_mask[li][eid] {
                                        continue;
                                    }
                                    if let Some((tlen, saved)) = trimmed_len_for(pl, eid) {
                                        cands.push(TrimCandidate {
                                            layer_idx: li,
                                            eid,
                                            edge_dist,
                                            router_bias: bias_for(pl.layer, eid),
                                            trimmed_len: tlen,
                                            reclaim_bytes: saved,
                                        });
                                    }
                                }
                            }
                            trim_plan.extend(select_w2_trims_for_budget(cands, extra_needed));
                        }
                    }
                }
            }

            if !trim_plan.is_empty() {
                let mut dirty_layers = vec![false; pending_layers.len()];
                let mut total_saved = 0u64;
                for &(li, eid, trimmed_len, saved) in &trim_plan {
                    let pl = &mut pending_layers[li];
                    pl.bundle_byte_lens[eid] = trimmed_len;
                    if let Some(betas) = pl.w2_res_betas.as_mut() {
                        betas[eid] = 0.0;
                    }
                    dirty_layers[li] = true;
                    total_saved = total_saved.saturating_add(saved);
                }
                max_layer_bundle_bytes = 0;
                for (li, pl) in pending_layers.iter_mut().enumerate() {
                    if dirty_layers[li] {
                        pl.max_bundle_bytes =
                            pl.bundle_byte_lens.iter().copied().max().unwrap_or(0);
                        if let Some(betas) = pl.w2_res_betas.as_ref() {
                            let bytes: Vec<u8> =
                                betas.iter().flat_map(|v| v.to_le_bytes()).collect();
                            gpu.copy_h2d(&bytes, pl.w2.expert_res_beta)?;
                        }
                    }
                    max_layer_bundle_bytes = max_layer_bundle_bytes.max(pl.max_bundle_bytes);
                }
                tracing::info!(
                    "FluxQuant-4 width profile `{:?}` applied: trimmed {}/{} `w2-E8-24` residual \
                     bitplanes (reclaimed {:.2} GiB UMA, {:.2} GiB remaining bundle footprint)",
                    width_profile_mode,
                    trim_plan.len(),
                    initial_w2_res_active,
                    total_saved as f64 / (1024.0 * 1024.0 * 1024.0),
                    initial_total_bytes.saturating_sub(total_saved) as f64
                        / (1024.0 * 1024.0 * 1024.0),
                );
            }
        }

        let exact_full_bundles_bytes: u64 = pending_layers
            .iter()
            .map(|pl| pl.bundle_byte_lens.iter().map(|&b| b as u64).sum::<u64>())
            .sum();

        let slot_cost_across_layers =
            (expected_layers as u64).saturating_mul(max_layer_bundle_bytes as u64);
        let auto_slots_per_layer = if exact_full_bundles_bytes <= budget_bytes {
            e
        } else if slot_cost_across_layers > 0 {
            ((budget_bytes / slot_cost_across_layers) as usize).min(e)
        } else {
            e
        };

        let requested_env_slots: Option<usize> = if let Ok(raw_k) =
            std::env::var(FQ4_GENERIC_RESIDENT_EXPERTS_ENV)
                .or_else(|_| std::env::var(FQ4_RESIDENT_EXPERTS_ENV))
        {
            let k: usize = raw_k.trim().parse().with_context(|| {
                format!(
                    "{FQ4_GENERIC_RESIDENT_EXPERTS_ENV}/{FQ4_RESIDENT_EXPERTS_ENV}={raw_k:?} must be an integer"
                )
            })?;
            Some(k)
        } else {
            None
        };
        let force_bypass = std::env::var(FQ4_FORCE_RESIDENT_EXPERTS_ENV)
            .ok()
            .as_deref()
            == Some("1");
        let (total_slots_per_layer, capped_by_budget) =
            resolve_fq4_resident_slots(requested_env_slots, auto_slots_per_layer, e, force_bypass)?;
        if capped_by_budget {
            tracing::warn!(
                requested = requested_env_slots.unwrap_or(total_slots_per_layer),
                capped = total_slots_per_layer,
                avail_gib =
                    format_args!("{:.2}", free_after_meta as f64 / (1024.0 * 1024.0 * 1024.0)),
                headroom_gib = format_args!(
                    "{:.2}",
                    min_headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
                "FQ4_RESIDENT_EXPERTS_CAPPED_TO_UMA_BUDGET: clamped requested resident experts to fit \
                 UMA headroom floor (set {FQ4_FORCE_RESIDENT_EXPERTS_ENV}=1 only to force bypass)"
            );
        }

        let (pinned_per_layer, lru_per_layer) = if total_slots_per_layer >= e {
            (e, 0usize)
        } else {
            ensure!(
                total_slots_per_layer >= MIN_LRU_SLOTS,
                "FluxQuant-4 (`{}`) arena REFUSED: free UMA ({:.2} GB) only fits {} expert slots/layer \
                 (< {} minimum for decode/verify) while preserving {:.1} GB safety floor.",
                manifest.format,
                free_after_meta as f64 / 1e9,
                total_slots_per_layer,
                MIN_LRU_SLOTS,
                min_headroom_bytes as f64 / 1e9,
            );
            let lru = MIN_LRU_SLOTS.max(total_slots_per_layer / 3).min(e);
            let pinned = total_slots_per_layer.saturating_sub(lru);
            (pinned, lru)
        };

        // Pass 3: Upload static top-ranked hot experts (`pread` + `DONTNEED`) and pre-allocate
        // GPU-UMA LRU slots using a cross-layer rolling <= 512 MiB power-of-two slab packer
        // (`98.9%` occupancy across 12,096 experts, avoiding both 12,000+ 2 MiB per-expert
        // rounding slack and Tegra's 42 x 2 GiB per-layer huge-slab alignment slack).
        struct PreparedLayer {
            pl: PendingLayer,
            pinned_eids: Vec<usize>,
        }
        let mut prepared = Vec::with_capacity(expected_layers);
        for pl in pending_layers {
            let mut order: Vec<usize> = (0..e).collect();
            if let Some(biases) = router_biases
                && let Some((_, b)) = biases.iter().find(|(l, _)| *l == pl.layer)
                && b.len() == e
            {
                order.sort_by(|&a, &c| b[c].total_cmp(&b[a]).then_with(|| a.cmp(&c)));
            }
            let mut pinned_eids: Vec<usize> = order.into_iter().take(pinned_per_layer).collect();
            pinned_eids.sort_unstable_by_key(|&eid| pl.bundle_file_offsets[eid]);
            prepared.push(PreparedLayer { pl, pinned_eids });
        }

        let mut all_bundle_aligned: Vec<usize> = Vec::with_capacity(expected_layers * e);
        for item in &prepared {
            for &eid in &item.pinned_eids {
                all_bundle_aligned.push(item.pl.bundle_byte_lens[eid].next_multiple_of(4096));
            }
            for _ in 0..lru_per_layer {
                all_bundle_aligned.push(item.pl.max_bundle_bytes.next_multiple_of(4096));
            }
        }
        let mut bundle_cursor = 0usize;

        const COALESCE_MAX_BYTES: usize = 32 * 1024 * 1024;
        struct RollingSlabPacker {
            cur_slab: DevicePtr,
            cur_used: usize,
            cur_cap: usize,
        }
        impl RollingSlabPacker {
            fn can_fit_current(&self, aligned: usize) -> bool {
                !self.cur_slab.is_null() && self.cur_used + aligned <= self.cur_cap
            }
            fn suballoc(
                &mut self,
                gpu: &dyn GpuBackend,
                bytes: usize,
                upcoming_aligned: &[usize],
                allocs: &mut DeviceAllocs,
            ) -> Result<DevicePtr> {
                let aligned = bytes.next_multiple_of(4096);
                if !self.can_fit_current(aligned) {
                    // Sum exact upcoming aligned bundle sizes up to 88 MiB so mixed per-expert
                    // bundle sizes (`E8-g64` + `Nested E8-24`) pack with zero slab tail waste
                    // and stay <= 96 MiB for CUDA sub-allocator reuse.
                    let target_slab = 88 * 1024 * 1024usize;
                    let mut cap = 0usize;
                    for &next_sz in upcoming_aligned {
                        if cap > 0 && cap + next_sz > target_slab {
                            break;
                        }
                        cap += next_sz;
                        if cap >= target_slab {
                            break;
                        }
                    }
                    let cap = cap.max(aligned);
                    self.cur_slab = allocs.alloc(gpu, cap)?;
                    self.cur_used = 0;
                    self.cur_cap = cap;
                }
                let ptr = DevicePtr(self.cur_slab.0 + self.cur_used as u64);
                self.cur_used += aligned;
                Ok(ptr)
            }
        }
        let mut packer = RollingSlabPacker {
            cur_slab: DevicePtr::NULL,
            cur_used: 0,
            cur_cap: 0,
        };

        let mut layers = Vec::with_capacity(expected_layers);
        for item in prepared {
            let pl = item.pl;
            let pinned_eids = item.pinned_eids;
            let mut pinned_ptrs = vec![None; e];
            let mut idx = 0usize;
            while idx < pinned_eids.len() {
                let first_eid = pinned_eids[idx];
                let first_len = pl.bundle_byte_lens[first_eid];
                let run_file_off = pl.bundle_file_offsets[first_eid];
                let run_dst_ptr = packer.suballoc(
                    gpu,
                    first_len,
                    &all_bundle_aligned[bundle_cursor..],
                    &mut allocs,
                )?;
                bundle_cursor += 1;
                pinned_ptrs[first_eid] = Some(run_dst_ptr);
                let mut run_bytes = first_len;
                idx += 1;

                while idx < pinned_eids.len() {
                    let eid = pinned_eids[idx];
                    let f_off = pl.bundle_file_offsets[eid];
                    let b_len = pl.bundle_byte_lens[eid];
                    let aligned = b_len.next_multiple_of(4096);
                    if f_off != run_file_off + run_bytes as u64
                        || run_bytes + b_len > COALESCE_MAX_BYTES
                        || !packer.can_fit_current(aligned)
                    {
                        break;
                    }
                    let ptr = packer.suballoc(
                        gpu,
                        b_len,
                        &all_bundle_aligned[bundle_cursor..],
                        &mut allocs,
                    )?;
                    bundle_cursor += 1;
                    debug_assert_eq!(ptr.0, run_dst_ptr.0 + run_bytes as u64);
                    pinned_ptrs[eid] = Some(ptr);
                    run_bytes += b_len;
                    idx += 1;
                }

                stage_buf.resize(run_bytes, 0);
                pl.shard_file
                    .read_exact_at(&mut stage_buf, run_file_off)
                    .with_context(|| {
                        format!(
                            "uploading coalesced pinned experts ({run_bytes} B @ {run_file_off}) of layer {}",
                            pl.layer
                        )
                    })?;
                drop_file_pages(&pl.shard_file, run_file_off, run_bytes);

                gpu.copy_h2d(&stage_buf, run_dst_ptr)?;
                uploaded_bytes += run_bytes as u64;
            }

            let mut lru_slot_ptrs = Vec::with_capacity(lru_per_layer);
            for _ in 0..lru_per_layer {
                let d_ptr = packer.suballoc(
                    gpu,
                    pl.max_bundle_bytes,
                    &all_bundle_aligned[bundle_cursor..],
                    &mut allocs,
                )?;
                bundle_cursor += 1;
                gpu.memset(d_ptr, 0, 256)?;
                uploaded_bytes += pl.max_bundle_bytes as u64;
                lru_slot_ptrs.push(d_ptr);
            }

            let resident_device_ptrs = if lru_per_layer == 0 {
                let mut w1_u64 = Vec::with_capacity(e);
                let mut w3_u64 = Vec::with_capacity(e);
                let mut w2_u64 = Vec::with_capacity(e);
                for eid in 0..e {
                    let base = pinned_ptrs[eid]
                        .with_context(|| format!("layer {}: missing pinned ptr {eid}", pl.layer))?;
                    w1_u64.push(base.0);
                    w3_u64.push(base.0 + pl.w3_byte_offs[eid]);
                    w2_u64.push(base.0 + pl.w2_byte_offs[eid]);
                }
                let mut up_ptrs = |v: &[u64]| -> Result<DevicePtr> {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let d = meta_slab.suballoc(gpu, bytes.len().max(256), &mut allocs)?;
                    gpu.copy_h2d(&bytes, d)?;
                    Ok(d)
                };
                let dw1 = up_ptrs(&w1_u64)?;
                let dw3 = up_ptrs(&w3_u64)?;
                let dw2 = up_ptrs(&w2_u64)?;
                uploaded_bytes += (e * 8 * 3) as u64;
                Some((dw1, dw3, dw2))
            } else {
                None
            };

            layers.push(Fq4LayerResidency {
                layer: pl.layer,
                w1: pl.w1,
                w3: pl.w3,
                w2: pl.w2,
                shard_file: pl.shard_file,
                bundle_file_offsets: pl.bundle_file_offsets,
                bundle_byte_lens: pl.bundle_byte_lens,
                w3_byte_offs: pl.w3_byte_offs,
                w2_byte_offs: pl.w2_byte_offs,
                pinned_ptrs,
                resident_device_ptrs,
                lru_capacity: lru_per_layer,
                lru: Mutex::new(LayerLruState {
                    lru_slot_ptrs,
                    lru_occupant: vec![None; lru_per_layer],
                    expert_to_lru: vec![None; e],
                    lru_stamp: vec![0; lru_per_layer],
                    lru_protected_epoch: vec![0; lru_per_layer],
                    clock: 0,
                    batch_epoch: 0,
                    hits: 0,
                    misses: 0,
                }),
            });
        }

        gpu.synchronize(gpu.default_stream())?;
        tracing::info!(
            "FluxQuant-4 (`{}`) arena loaded: {} layers, {}/{} experts active (0% pruning), \
             UMA cache = {} pinned + {} LRU slots/layer ({:.2} GB resident, {:.2} GB total pack, \
             meta packed in {} slabs = {:.1} MiB)",
            if is_e8f16 {
                "fq4_e8f16_moe_sm121"
            } else {
                "fq4_dfloat4_moe_sm121"
            },
            layers.len(),
            e,
            e,
            pinned_per_layer,
            lru_per_layer,
            uploaded_bytes as f64 / 1e9,
            manifest.total_pack_bytes as f64 / 1e9,
            meta_slab.slab_count,
            meta_slab.total_allocated as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            layers,
            experts_per_layer: e,
            pinned_per_layer,
            lru_per_layer,
            tile_k,
            is_e8f16,
            resident_bytes: uploaded_bytes,
            _allocs: allocs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_proj_meta(
        st: &mut StreamingSafetensors,
        pfx: &str,
        n: usize,
        k: usize,
        e: usize,
        tile_k: usize,
        is_e8f16: bool,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        meta_slab: &mut MetaSlabAllocator,
        allocs: &mut DeviceAllocs,
        uploaded: &mut u64,
    ) -> Result<Fq4ProjMetaDevice> {
        let tiles_per_e = (n / 16) * k.div_ceil(tile_k);
        let delta_mult: Option<f32> = std::env::var("ATLAS_FQ4_DELTA_SCALE_MULT")
            .ok()
            .map(|raw| {
                raw.trim()
                    .parse::<f32>()
                    .with_context(|| format!("ATLAS_FQ4_DELTA_SCALE_MULT={raw:?} invalid f32"))
            })
            .transpose()?;
        let eora_l_key = format!("{pfx}.eora_l_fp8");
        let eora_meta = st.tensors.get(&eora_l_key).cloned();
        let has_res_beta = st.tensors.contains_key(&format!("{pfx}.expert_res_beta"));
        let scale_group_key = format!("{pfx}.scale_group");
        let scale_group = if st.tensors.contains_key(&scale_group_key) {
            let sg_buf = st.read_host_bytes(&scale_group_key, "U32", Some(&[1]))?;
            let sg = u32::from_le_bytes([sg_buf[0], sg_buf[1], sg_buf[2], sg_buf[3]]);
            ensure!(
                sg == 16 || sg == 64,
                "unsupported `{scale_group_key}` value {sg} (expected 16 or 64)"
            );
            sg
        } else {
            16
        };
        let mut up = |suf: &str, dt: &str, shape: Option<&[usize]>| -> Result<DevicePtr> {
            let key = format!("{pfx}.{suf}");
            let (ptr, bytes) = st.upload_checked(&key, dt, shape, buf, gpu, meta_slab, allocs)?;
            if suf == "expert_delta_scale2"
                && let Some(mult) = delta_mult
            {
                for chunk in buf[..e * 4].chunks_exact_mut(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * mult;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
                gpu.copy_h2d(&buf[..e * 4], ptr)?;
            }
            *uploaded += bytes;
            Ok(ptr)
        };

        let (e2m1_lut, scale_lut, expert_tile_headers) = if is_e8f16 {
            (DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL)
        } else {
            (
                up("e2m1_lut", "U16", Some(&[2048]))?,
                up("scale_lut", "U16", Some(&[1024]))?,
                up("expert_tile_headers", "U8", Some(&[e, tiles_per_e, 72]))?,
            )
        };
        let expert_delta_scale2 = up("expert_delta_scale2", "F32", Some(&[e]))?;
        let expert_res_beta = if has_res_beta {
            up("expert_res_beta", "F32", Some(&[e]))?
        } else {
            DevicePtr::NULL
        };
        let expert_row_bases = up("expert_row_bases", "U8", Some(&[e, n]))?;
        let q_in_signs_u32 = up("q_in_signs_u32", "U32", Some(&[k / 32]))?;
        let q_out_signs_u32 = up("q_out_signs_u32", "U32", Some(&[n / 32]))?;

        let (eora_rank, eora_l_fp8, eora_l_scales, eora_r_fp8, eora_r_scales) =
            if let Some(meta) = eora_meta {
                ensure!(
                    meta.shape.len() == 3
                        && meta.shape[0] == e
                        && meta.shape[1] == n
                        && (1..=64).contains(&meta.shape[2]),
                    "invalid `{eora_l_key}` shape {:?} (expected [{e}, {n}, 1..=64])",
                    meta.shape
                );
                let r = meta.shape[2];
                let l_fp8 = up("eora_l_fp8", "U8", Some(&[e, n, r]))?;
                let l_sc = up("eora_l_scales", "F32", Some(&[e, n]))?;
                let r_fp8 = up("eora_r_fp8", "U8", Some(&[e, r, k]))?;
                let r_sc = up("eora_r_scales", "F32", Some(&[e, r]))?;
                (r as u32, l_fp8, l_sc, r_fp8, r_sc)
            } else {
                (
                    0,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                )
            };

        Ok(Fq4ProjMetaDevice {
            n: n as u32,
            k: k as u32,
            tile_k: tile_k as u32,
            eora_rank,
            scale_group,
            e2m1_lut,
            scale_lut,
            expert_delta_scale2,
            expert_res_beta,
            expert_row_bases,
            expert_tile_headers,
            q_in_signs_u32,
            q_out_signs_u32,
            eora_l_fp8,
            eora_l_scales,
            eora_r_fp8,
            eora_r_scales,
        })
    }

    pub fn layer(&self, layer: usize) -> Result<&Fq4LayerResidency> {
        self.layers
            .iter()
            .find(|l| l.layer == layer)
            .with_context(|| format!("Fq4ExpertArena: layer {layer} not loaded"))
    }

    #[inline]
    pub const fn is_e8f16(&self) -> bool {
        self.is_e8f16
    }

    #[inline]
    pub const fn is_tiered(&self) -> bool {
        self.lru_per_layer > 0
    }

    #[inline]
    pub const fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }

    #[inline]
    pub const fn pinned_per_layer(&self) -> usize {
        self.pinned_per_layer
    }

    #[inline]
    pub const fn lru_per_layer(&self) -> usize {
        self.lru_per_layer
    }

    #[inline]
    pub const fn tile_k(&self) -> usize {
        self.tile_k
    }

    #[inline]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8f16_w2_residual_sizes_are_page_aligned_for_glm53_and_dsv41() {
        let glm_base = e8f16_proj_base_bytes(4096, 2048, 64);
        let glm_res = e8f16_proj_res_bytes(4096, 2048);
        assert_eq!(glm_base, 2_162_688);
        assert_eq!(glm_res, 1_048_576);
        assert_eq!(glm_base % 4096, 0);
        assert_eq!(glm_res % 4096, 0);

        let dsv_base = e8f16_proj_base_bytes(5120, 2304, 64);
        let dsv_res = e8f16_proj_res_bytes(5120, 2304);
        assert_eq!(dsv_res, 1_474_560);
        assert_eq!(dsv_res % 4096, 0);
        assert!(dsv_base > 0);
    }

    #[test]
    fn parse_width_profile_modes() {
        assert_eq!(Fq4WidthProfileMode::parse(""), Fq4WidthProfileMode::Full);
        assert_eq!(
            Fq4WidthProfileMode::parse("full"),
            Fq4WidthProfileMode::Full
        );
        assert_eq!(
            Fq4WidthProfileMode::parse("e8-16"),
            Fq4WidthProfileMode::BaseE8
        );
        assert_eq!(
            Fq4WidthProfileMode::parse("k2"),
            Fq4WidthProfileMode::BaseE8
        );
        assert_eq!(
            Fq4WidthProfileMode::parse("auto"),
            Fq4WidthProfileMode::AutoFit
        );
        assert_eq!(
            Fq4WidthProfileMode::parse("spark-1x-tight"),
            Fq4WidthProfileMode::Named("spark-1x-tight".to_string())
        );
    }

    #[test]
    fn auto_fit_trims_interior_low_bias_experts_first() {
        let cands = vec![
            TrimCandidate {
                layer_idx: 0,
                eid: 1,
                edge_dist: 0, // boundary layer (protect)
                router_bias: -5.0,
                trimmed_len: 6_488_064,
                reclaim_bytes: 1_048_576,
            },
            TrimCandidate {
                layer_idx: 1,
                eid: 2,
                edge_dist: 10, // deep interior, high bias
                router_bias: 2.0,
                trimmed_len: 6_488_064,
                reclaim_bytes: 1_048_576,
            },
            TrimCandidate {
                layer_idx: 1,
                eid: 3,
                edge_dist: 10, // deep interior, low bias -> trim 1st
                router_bias: -1.0,
                trimmed_len: 6_488_064,
                reclaim_bytes: 1_048_576,
            },
        ];
        let plan = select_w2_trims_for_budget(cands, 1_500_000);
        assert_eq!(plan.len(), 2);
        assert_eq!((plan[0].0, plan[0].1), (1, 3));
        assert_eq!((plan[1].0, plan[1].1), (1, 2));
    }

    #[test]
    fn fq4_uma_headroom_respects_watch_and_startup_floors_with_margin() {
        let default_h = 4_000_000_000u64;
        let startup_floor = spark_runtime::startup_ledger::QUALIFICATION_FLOOR_BYTES as u64;
        assert_eq!(startup_floor, 6_656 * FQ4_MIB);

        // Unconfigured watch floor defaults to 12,288 MiB -> 12,288 + 1,536 = 13,824 MiB.
        let default_watch = resolve_fq4_watch_floor_bytes(|_| None);
        assert_eq!(default_watch, 12_288 * FQ4_MIB);
        assert_eq!(
            effective_fq4_uma_headroom_bytes(default_h, default_watch, startup_floor, false, None),
            (12_288 + 1_536) * FQ4_MIB
        );

        // Watch floor 4,096 MiB without floor override clamps up to startup floor 6,656 + 1,536 = 8,192 MiB.
        let watch_4g =
            resolve_fq4_watch_floor_bytes(|k| (k == "FLUX_MEM_FLOOR_MIB").then(|| "4096".into()));
        assert_eq!(watch_4g, 4_096 * FQ4_MIB);
        assert_eq!(
            effective_fq4_uma_headroom_bytes(default_h, watch_4g, startup_floor, false, None),
            (6_656 + 1_536) * FQ4_MIB
        );

        // With ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1, 4,096 MiB watch floor yields 4,096 + 1,536 = 5,632 MiB.
        assert_eq!(
            effective_fq4_uma_headroom_bytes(default_h, watch_4g, startup_floor, true, None),
            (4_096 + 1_536) * FQ4_MIB
        );

        // Watch floor disabled ("0" / "off") falls back to default_headroom + 1,536 MiB under override.
        assert_eq!(
            resolve_fq4_watch_floor_bytes(|k| (k == "FLUX_MEM_FLOOR_MIB").then(|| "off".into())),
            0
        );
        assert_eq!(
            effective_fq4_uma_headroom_bytes(default_h, 0, startup_floor, true, None),
            default_h + 1_536 * FQ4_MIB
        );

        // Explicit min headroom honors startup floor unless override is enabled.
        assert_eq!(
            effective_fq4_uma_headroom_bytes(
                default_h,
                watch_4g,
                startup_floor,
                false,
                Some(4_000_000_000),
            ),
            (6_656 + 1_536) * FQ4_MIB
        );
        assert_eq!(
            effective_fq4_uma_headroom_bytes(
                default_h,
                watch_4g,
                startup_floor,
                true,
                Some(4_000_000_000),
            ),
            4_000_000_000
        );
    }

    #[test]
    fn fq4_resident_experts_env_is_capped_by_budget_unless_force_bypassed() {
        // Requesting 288 when UMA budget only fits 210 caps to 210.
        assert_eq!(
            resolve_fq4_resident_slots(Some(288), 210, 288, false).unwrap(),
            (210, true)
        );
        // Requesting 180 when UMA budget fits 210 keeps 180 uncapped.
        assert_eq!(
            resolve_fq4_resident_slots(Some(180), 210, 288, false).unwrap(),
            (180, false)
        );
        // Force bypass honors 288 verbatim.
        assert_eq!(
            resolve_fq4_resident_slots(Some(288), 210, 288, true).unwrap(),
            (288, false)
        );
        // Out-of-range values still fail closed.
        assert!(resolve_fq4_resident_slots(Some(0), 210, 288, false).is_err());
        assert!(resolve_fq4_resident_slots(Some(289), 210, 288, true).is_err());
        // Unset env delegates to auto_slots_per_layer.
        assert_eq!(
            resolve_fq4_resident_slots(None, 210, 288, false).unwrap(),
            (210, false)
        );
    }
}
