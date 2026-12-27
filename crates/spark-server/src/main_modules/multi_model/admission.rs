// SPDX-License-Identifier: AGPL-3.0-only

//! Coordinated single-host UMA memory admission, LIFO shedding, and page-cache
//! hygiene for native multi-model serving.
//!
//! Pure decision functions in this module (`effective_floor_mib`,
//! `admit_co_resident_load`, `select_shed_victim`) are formally verified by
//! Kraken Z3 theorem `K40` in `repro-kit/formal/verify_kraken_build_invariants.py`.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Default UMA safety floor (`12,288 MiB` = `12 GiB`) for multi-model hosting.
pub(crate) const DEFAULT_MULTI_MODEL_FLOOR_MIB: u64 = 12_288;

/// Non-overridable minimum UMA safety floor (`4,096 MiB` = `4 GiB`).
pub(crate) const HARD_MIN_FLOOR_MIB: u64 = 4_096;

/// Extra transient admission headroom (`1,024 MiB` = `1 GiB`) required on top
/// of the floor before starting another model load, covering CUDA primary
/// context init and loader ring spikes.
pub(crate) const UMA_ADMISSION_HEADROOM_MIB: u64 = 1_024;

/// Default weight-to-UMA multiplier (`1.25x` = `125 / 100`) when a slot does
/// not declare an explicit `estimated_footprint_mib`.
pub(crate) const WEIGHT_MULTIPLIER_NUM: u64 = 125;
pub(crate) const WEIGHT_MULTIPLIER_DEN: u64 = 100;

/// Non-bypassable effective UMA floor clamp (in MiB).
#[must_use]
pub(crate) const fn effective_floor_mib(requested_floor_mib: u64) -> u64 {
    if requested_floor_mib < HARD_MIN_FLOOR_MIB {
        HARD_MIN_FLOOR_MIB
    } else {
        requested_floor_mib
    }
}

/// Successful fail-closed admission receipt for loading one additional model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionReceipt {
    pub mem_available_mib: u64,
    pub projected_need_mib: u64,
    pub effective_floor_mib: u64,
    pub headroom_mib: u64,
    pub projected_post_load_avail_mib: u64,
}

/// Fail-closed refusal when loading an additional model would breach the UMA floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionError {
    pub mem_available_mib: u64,
    pub projected_need_mib: u64,
    pub effective_floor_mib: u64,
    pub required_avail_mib: u64,
    pub shortfall_mib: u64,
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "co-resident UMA admission refused: MemAvailable={} MiB < required {} MiB \
             (projected_need={} MiB + floor={} MiB + headroom={} MiB; shortfall={} MiB)",
            self.mem_available_mib,
            self.required_avail_mib,
            self.projected_need_mib,
            self.effective_floor_mib,
            UMA_ADMISSION_HEADROOM_MIB,
            self.shortfall_mib,
        )
    }
}

impl std::error::Error for AdmissionError {}

/// Decide fail-closed whether a new co-resident model requiring
/// `projected_need_mib` may start loading given live `mem_available_mib` and
/// operator `requested_floor_mib`.
///
/// Guarantees: whenever `Ok(receipt)` is returned,
/// `receipt.projected_post_load_avail_mib >= receipt.effective_floor_mib + UMA_ADMISSION_HEADROOM_MIB`
/// with zero integer overflow or underflow.
///
/// # Errors
/// Returns [`AdmissionError`] when `mem_available_mib` is insufficient or
/// arithmetic overflows `u64::MAX`.
pub(crate) fn admit_co_resident_load(
    mem_available_mib: u64,
    projected_need_mib: u64,
    requested_floor_mib: u64,
) -> Result<AdmissionReceipt, AdmissionError> {
    let floor = effective_floor_mib(requested_floor_mib);
    let required = projected_need_mib
        .checked_add(floor)
        .and_then(|v| v.checked_add(UMA_ADMISSION_HEADROOM_MIB));

    let Some(required_avail_mib) = required else {
        return Err(AdmissionError {
            mem_available_mib,
            projected_need_mib,
            effective_floor_mib: floor,
            required_avail_mib: u64::MAX,
            shortfall_mib: u64::MAX.saturating_sub(mem_available_mib),
        });
    };

    if mem_available_mib < required_avail_mib {
        return Err(AdmissionError {
            mem_available_mib,
            projected_need_mib,
            effective_floor_mib: floor,
            required_avail_mib,
            shortfall_mib: required_avail_mib - mem_available_mib,
        });
    }

    Ok(AdmissionReceipt {
        mem_available_mib,
        projected_need_mib,
        effective_floor_mib: floor,
        headroom_mib: UMA_ADMISSION_HEADROOM_MIB,
        projected_post_load_avail_mib: mem_available_mib - projected_need_mib,
    })
}

/// Candidate slot considered by graceful LIFO shedding under UMA floor breach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShedCandidate {
    /// Monotonic load sequence number (`0` = first loaded).
    pub load_order: u64,
    /// `true` for the designated primary/default slot (protected while any
    /// secondary resident slot exists).
    pub is_primary: bool,
}

/// Select which resident worker index to gracefully shed when live
/// `mem_available_mib` falls below `effective_floor_mib(requested_floor_mib)`.
///
/// Policy:
/// - Returns `None` if `mem_available_mib >= effective_floor_mib(requested_floor_mib)`
///   or if `candidates` is empty.
/// - While at least one non-primary slot exists, strictly selects the
///   highest-`load_order` non-primary slot (LIFO shedding preserving the primary).
/// - Only if every remaining slot is primary (single slot left) does it return
///   `None` so the primary worker's own `--oom-guard-mb` / `mem_watch` handles
///   request refusal rather than killing the last resident model unexpectedly.
#[must_use]
pub(crate) fn select_shed_victim(
    candidates: &[ShedCandidate],
    mem_available_mib: u64,
    requested_floor_mib: u64,
) -> Option<usize> {
    let floor = effective_floor_mib(requested_floor_mib);
    if mem_available_mib >= floor || candidates.len() < 2 {
        return None;
    }

    candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_primary)
        .max_by_key(|(_, c)| c.load_order)
        .map(|(idx, _)| idx)
}

/// Snapshot of host `/proc/meminfo` memory counters in MiB.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemSnapshot {
    pub mem_total_mib: u64,
    pub mem_free_mib: u64,
    pub mem_available_mib: u64,
    pub cached_mib: u64,
    pub swap_total_mib: u64,
    pub swap_free_mib: u64,
}

/// Parse `/proc/meminfo` text into MiB counters.
#[must_use]
pub(crate) fn parse_meminfo_mib(raw: &str) -> Option<HostMemSnapshot> {
    let mut snap = HostMemSnapshot::default();
    let mut saw_avail = false;
    for line in raw.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let kib = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
            .unwrap_or(0);
        let mib = kib / 1024;
        match key {
            "MemTotal" => snap.mem_total_mib = mib,
            "MemFree" => snap.mem_free_mib = mib,
            "MemAvailable" => {
                snap.mem_available_mib = mib;
                saw_avail = true;
            }
            "Cached" => snap.cached_mib = mib,
            "SwapTotal" => snap.swap_total_mib = mib,
            "SwapFree" => snap.swap_free_mib = mib,
            _ => {}
        }
    }
    saw_avail.then_some(snap)
}

/// Read live `/proc/meminfo` on Linux.
#[must_use]
pub(crate) fn read_host_meminfo() -> Option<HostMemSnapshot> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo_mib(&raw)
}

/// Estimate peak UMA footprint (MiB) for a model slot from its explicit
/// declaration or local `.safetensors` payload (`1.25x` + optional drafter).
///
/// Fails closed (`None`) when:
/// - `explicit_mib == Some(0)`,
/// - a local checkpoint directory has missing shards listed in
///   `model.safetensors.index.json` (half-downloaded folder, C6),
/// - an optional `draft_path` has unknown/missing local weights when
///   `explicit_mib` is omitted (C6), or
/// - total discovered local payload is 0 bytes (remote HF repo without
///   `estimated_footprint_mib`, A2).
#[must_use]
pub(crate) fn estimate_slot_footprint_mib(
    explicit_mib: Option<u64>,
    model_path: &str,
    draft_path: Option<&str>,
) -> Option<u64> {
    if let Some(mib) = explicit_mib {
        return (mib > 0).then_some(mib);
    }
    let model_bytes = sum_safetensors_bytes_verified(Path::new(model_path))?;
    let draft_bytes = match draft_path {
        Some(dp) => sum_safetensors_bytes_verified(Path::new(dp))?,
        None => 0,
    };
    let total_mib = (model_bytes.saturating_add(draft_bytes)) / (1024 * 1024);
    if total_mib == 0 {
        return None;
    }
    Some(
        total_mib
            .saturating_mul(WEIGHT_MULTIPLIER_NUM)
            .div_ceil(WEIGHT_MULTIPLIER_DEN),
    )
}

/// Compute verified local `.safetensors` bytes for `root` (C6).
///
/// If `model.safetensors.index.json` is present, verifies EVERY shard named in
/// `weight_map` exists on disk (returning `None` on half-downloaded folders)
/// and takes `max(disk_bytes, metadata.total_size)`.
fn sum_safetensors_bytes_verified(root: &Path) -> Option<u64> {
    if !root.exists() {
        return None;
    }
    if root.is_file() {
        let len = root.metadata().ok()?.len();
        return (len > 0).then_some(len);
    }

    let index_path = root.join("model.safetensors.index.json");
    let mut index_total_size: u64 = 0;
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path).ok()?;
        let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
        if let Some(ts) = val
            .get("metadata")
            .and_then(|m| m.get("total_size"))
            .and_then(serde_json::Value::as_u64)
        {
            index_total_size = ts;
        }
        if let Some(wmap) = val.get("weight_map").and_then(serde_json::Value::as_object) {
            let mut required_shards = std::collections::BTreeSet::new();
            for shard_val in wmap.values() {
                if let Some(fname) = shard_val.as_str() {
                    required_shards.insert(fname);
                }
            }
            if required_shards.is_empty() {
                return None;
            }
            for fname in required_shards {
                if !root.join(fname).is_file() {
                    return None;
                }
            }
        }
    }

    let mut total = 0u64;
    let entries = std::fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()) == Some("safetensors")
            && let Ok(meta) = p.metadata()
        {
            total = total.saturating_add(meta.len());
        }
    }
    let effective = total.max(index_total_size);
    (effective > 0).then_some(effective)
}

/// Best-effort `posix_fadvise(POSIX_FADV_DONTNEED)` across all `.safetensors`
/// shards in `root` so Linux page cache from prior loads or downloads does not
/// depress CUDA `cuMemGetInfo` free memory before loading the next worker.
pub(crate) fn drop_dir_safetensors_page_cache(root: &Path) -> usize {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;

        if !root.is_dir() {
            return 0;
        }
        let Ok(entries) = std::fs::read_dir(root) else {
            return 0;
        };
        let mut count = 0usize;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("safetensors")
                && let Ok(file) = std::fs::File::open(&p)
            {
                // SAFETY: `file.as_raw_fd()` is a valid open read-only file descriptor
                // for the duration of the syscall; `offset=0, len=0` advises the kernel
                // to release clean cached pages for the entire file without affecting
                // data integrity.
                let rc = unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
                };
                if rc == 0 {
                    count += 1;
                }
            }
        }
        count
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = root;
        0
    }
}
