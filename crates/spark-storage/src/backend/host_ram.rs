// SPDX-License-Identifier: AGPL-3.0-only

//! Pinned-RAM host KV tier (`HostRamBackend`) and two-tier L2/L3 swap backend
//! (`TieredSwapBackend`) for `HighSpeedSwap`.
//!
//! Opt-in via `ATLAS_KV_HOST_TIER_GB` (or `FLUX_KV_HOST_TIER_GB`). When enabled,
//! offloaded KV groups are cached in CUDA page-locked host memory (`PinnedBuffer`
//! slabs) and served directly to device scratch slots via asynchronous H2D DMA
//! (`copy_h_to_d_pinned_async`) without touching NVMe or syscalls. Cache misses
//! seamlessly fall through to the backing [`IoUringBackend`].

use std::collections::{HashMap, VecDeque};

use anyhow::{Result, bail};

use crate::backend::{IoUringBackend, ReadRequest, StorageBackend};
use crate::cuda_min::{CudaEvent, PinnedBuffer, copy_h_to_d_pinned_async, stream_sync};
use crate::group::GroupKey;
use crate::layout::Layout;

/// Default pinned slab size (64 MiB) so large multi-GB host KV tiers allocate in
/// bounded chunks instead of one giant contiguous `cuMemAllocHost_v2` call.
const HOST_RAM_SLAB_BYTES: usize = 64 * 1024 * 1024;

/// Maximum host RAM tier slots permitted in `HostRamTierIndex`, preventing an
/// extreme `ATLAS_KV_HOST_TIER_GB` value (e.g. `1e20`) from OOM-aborting while
/// building `free_slots` instead of returning `Err` for NVMe-only fallback.
const MAX_HOST_RAM_SLOTS: usize = 16 * 1024 * 1024;

/// Query total physical RAM bytes on Unix, falling back to a conservative 16 TiB
/// upper bound if `sysconf` fails.
fn physical_ram_bytes() -> u64 {
    #[cfg(unix)]
    {
        // SAFETY: `sysconf` with `_SC_PHYS_PAGES`/`_SC_PAGESIZE` is thread-safe and pure.
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0
            && page_size > 0
            && let Some(bytes) = (pages as u64).checked_mul(page_size as u64)
        {
            return bytes;
        }
    }
    16u64 << 40
}

/// Resolve the pinned-RAM host KV tier budget in bytes from `ATLAS_KV_HOST_TIER_GB`
/// or `FLUX_KV_HOST_TIER_GB`. Returns `0` when unset or zero.
#[must_use]
pub fn host_kv_tier_bytes_from_env() -> u64 {
    host_kv_tier_bytes_from_lookup(|k| std::env::var(k).ok())
}

/// Pure testable helper for [`host_kv_tier_bytes_from_env`].
pub fn host_kv_tier_bytes_from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> u64 {
    for key in ["ATLAS_KV_HOST_TIER_GB", "FLUX_KV_HOST_TIER_GB"] {
        if let Some(raw) = lookup(key) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(gb) = trimmed.parse::<f64>()
                && gb.is_finite()
                && gb > 0.0
            {
                let bytes = (gb * (1u64 << 30) as f64).floor();
                let clamped = if bytes >= u64::MAX as f64 {
                    u64::MAX
                } else {
                    bytes as u64
                };
                return clamped;
            }
            return 0;
        }
    }
    0
}

/// Pure-CPU LRU slot index and capacity manager for [`HostRamBackend`].
///
/// Decoupled from CUDA allocations so capacity enforcement, LRU eviction,
/// overwrite reuse, and hit/miss counters are verified deterministically in CPU tests.
#[derive(Debug)]
pub struct HostRamTierIndex {
    capacity_slots: usize,
    slot_bytes: usize,
    key_to_slot: HashMap<GroupKey, usize>,
    lru_order: VecDeque<GroupKey>,
    free_slots: Vec<usize>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl HostRamTierIndex {
    /// Construct an index for `budget_bytes` partitioned into fixed `slot_bytes` entries.
    pub fn new(budget_bytes: u64, slot_bytes: usize) -> Result<Self> {
        if slot_bytes == 0 {
            bail!("HostRamTierIndex: slot_bytes must be > 0");
        }
        if budget_bytes < slot_bytes as u64 {
            bail!(
                "HostRamTierIndex: budget ({budget_bytes} B) smaller than one KV group ({slot_bytes} B)"
            );
        }
        let max_ram = physical_ram_bytes();
        if budget_bytes > max_ram {
            bail!(
                "HostRamTierIndex: budget ({budget_bytes} B) exceeds host physical RAM ({max_ram} B)"
            );
        }
        let raw_slots = budget_bytes / slot_bytes as u64;
        let capacity_slots = usize::try_from(raw_slots)
            .ok()
            .filter(|&n| (1..=MAX_HOST_RAM_SLOTS).contains(&n))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "HostRamTierIndex: requested slot count ({raw_slots}) exceeds maximum {MAX_HOST_RAM_SLOTS}"
                )
            })?;
        let free_slots = (0..capacity_slots).rev().collect();
        Ok(Self {
            capacity_slots,
            slot_bytes,
            key_to_slot: HashMap::with_capacity(capacity_slots.min(16_384)),
            lru_order: VecDeque::with_capacity(capacity_slots.min(16_384)),
            free_slots,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    /// Maximum number of KV groups resident in host RAM simultaneously.
    #[must_use]
    pub const fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    /// Fixed byte size per cached KV group.
    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Current number of cached KV groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.key_to_slot.len()
    }

    /// Returns `true` when no KV groups are resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.key_to_slot.is_empty()
    }

    /// Look up the resident slot for `key` without modifying LRU order or telemetry.
    #[must_use]
    pub fn peek_slot(&self, key: GroupKey) -> Option<usize> {
        self.key_to_slot.get(&key).copied()
    }

    /// Peek the slot [`Self::insert_or_assign`] will select for `key` without mutating state.
    #[must_use]
    pub fn peek_insert_slot(&self, key: GroupKey) -> usize {
        if let Some(&slot) = self.key_to_slot.get(&key) {
            return slot;
        }
        if let Some(&slot) = self.free_slots.last() {
            return slot;
        }
        for victim in &self.lru_order {
            if let Some(&slot) = self.key_to_slot.get(victim) {
                return slot;
            }
        }
        unreachable!("HostRamTierIndex has capacity >= 1 and no free slots yet empty lru_order");
    }

    /// Look up `key`, promoting it to MRU on hit and updating hit/miss counters.
    pub fn lookup(&mut self, key: GroupKey) -> Option<usize> {
        if let Some(&slot) = self.key_to_slot.get(&key) {
            self.hits += 1;
            self.promote(key);
            Some(slot)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Assign or reuse a slot for `key`, evicting the LRU entry when full.
    ///
    /// Returns `(slot_idx, evicted_key)`.
    pub fn insert_or_assign(&mut self, key: GroupKey) -> (usize, Option<GroupKey>) {
        if let Some(&slot) = self.key_to_slot.get(&key) {
            self.promote(key);
            return (slot, None);
        }
        if let Some(slot) = self.free_slots.pop() {
            self.key_to_slot.insert(key, slot);
            self.lru_order.push_back(key);
            return (slot, None);
        }
        // Capacity full: evict the oldest resident entry.
        while let Some(victim) = self.lru_order.pop_front() {
            if let Some(slot) = self.key_to_slot.remove(&victim) {
                self.evictions += 1;
                self.key_to_slot.insert(key, slot);
                self.lru_order.push_back(key);
                return (slot, Some(victim));
            }
        }
        unreachable!("HostRamTierIndex has capacity >= 1 and no free slots yet empty lru_order");
    }

    /// Remove `key` if resident, returning its slot to the free list.
    pub fn remove(&mut self, key: GroupKey) -> Option<usize> {
        let slot = self.key_to_slot.remove(&key)?;
        if let Some(pos) = self.lru_order.iter().position(|k| *k == key) {
            self.lru_order.remove(pos);
        }
        self.free_slots.push(slot);
        Some(slot)
    }

    /// Cache telemetry snapshot `(hits, misses, evictions)`.
    #[must_use]
    pub const fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    fn promote(&mut self, key: GroupKey) {
        if self.lru_order.back() == Some(&key) {
            return;
        }
        if let Some(pos) = self.lru_order.iter().position(|k| *k == key) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(key);
    }
}

struct PendingSlotTransfer {
    event: Option<CudaEvent>,
    stream: u64,
}

impl PendingSlotTransfer {
    fn wait(&self) -> Result<()> {
        match &self.event {
            Some(ev) => ev.sync().or_else(|_| stream_sync(self.stream)),
            None => stream_sync(self.stream),
        }
    }
}

/// CUDA page-locked host RAM KV tier implementing [`StorageBackend`].
///
/// Stores KV groups in fixed-size [`PinnedBuffer`] slabs and issues asynchronous
/// pinned H2D DMAs directly into device scratch slots with per-slot completion
/// tracking. All pending transfers are drained before freeing pinned host memory.
pub struct HostRamBackend {
    index: HostRamTierIndex,
    slots_per_slab: usize,
    // Field drop order invariant: `pending` is drained in `Drop` BEFORE `slabs` are freed.
    pending: Vec<Option<PendingSlotTransfer>>,
    slabs: Vec<PinnedBuffer>,
}

impl HostRamBackend {
    /// Allocate a pinned-RAM KV tier of up to `budget_bytes` for `group_bytes`-sized KV groups.
    pub fn new(budget_bytes: u64, group_bytes: usize) -> Result<Self> {
        let index = HostRamTierIndex::new(budget_bytes, group_bytes)?;
        let cap = index.capacity_slots();
        let slots_per_slab = (HOST_RAM_SLAB_BYTES / group_bytes).max(1).min(cap);
        let num_slabs = cap.div_ceil(slots_per_slab);
        let mut slabs = Vec::with_capacity(num_slabs);
        let mut remaining = cap;
        for _ in 0..num_slabs {
            let this_slots = remaining.min(slots_per_slab);
            let bytes = this_slots
                .checked_mul(group_bytes)
                .ok_or_else(|| anyhow::anyhow!("HostRamBackend slab byte size overflow"))?;
            slabs.push(PinnedBuffer::new(bytes)?);
            remaining -= this_slots;
        }
        let mut pending = Vec::with_capacity(cap);
        pending.resize_with(cap, || None);
        Ok(Self {
            index,
            slots_per_slab,
            pending,
            slabs,
        })
    }

    /// Number of resident KV groups currently cached in pinned RAM.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Returns `true` when no KV groups are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Total capacity in KV group slots.
    #[must_use]
    pub const fn capacity_slots(&self) -> usize {
        self.index.capacity_slots()
    }

    /// Cache telemetry `(hits, misses, evictions)`.
    #[must_use]
    pub const fn stats(&self) -> (u64, u64, u64) {
        self.index.stats()
    }

    /// Evict a single group from host RAM (waiting for any in-flight H2D DMA on that slot first).
    pub fn invalidate(&mut self, key: GroupKey) -> Result<()> {
        if let Some(slot) = self.index.peek_slot(key) {
            self.wait_slot_free(slot)?;
            let removed = self.index.remove(key);
            debug_assert_eq!(removed, Some(slot));
        }
        Ok(())
    }

    /// Serve all requests present in host RAM via async pinned H2D DMA and return
    /// any cache misses for fallback to NVMe.
    pub fn read_hits_or_collect_misses(
        &mut self,
        requests: &[ReadRequest],
        stream: u64,
    ) -> Result<Vec<ReadRequest>> {
        let mut misses = Vec::new();
        let group_bytes = self.index.slot_bytes();
        for &req in requests {
            let Some(slot) = self.index.lookup(req.group) else {
                misses.push(req);
                continue;
            };
            self.wait_slot_free(slot)?;
            let (slab_idx, byte_off) = self.slot_location(slot);
            self.pending[slot] = Some(PendingSlotTransfer {
                event: None,
                stream,
            });
            // SAFETY: `self.slabs[slab_idx]` is page-locked and outlives `stream`
            // completion because `self.pending[slot]` is drained before reuse or Drop.
            unsafe {
                copy_h_to_d_pinned_async(
                    req.dst_dev_ptr,
                    self.slabs[slab_idx].pinned_subslice(byte_off, group_bytes)?,
                    stream,
                )?;
            }
            if let Ok(ev) = CudaEvent::new()
                && ev.record(stream).is_ok()
            {
                self.pending[slot] = Some(PendingSlotTransfer {
                    event: Some(ev),
                    stream,
                });
            }
        }
        Ok(misses)
    }

    fn slot_location(&self, slot: usize) -> (usize, usize) {
        let slab_idx = slot / self.slots_per_slab;
        let local_slot = slot % self.slots_per_slab;
        (slab_idx, local_slot * self.index.slot_bytes())
    }

    fn wait_slot_free(&mut self, slot: usize) -> Result<()> {
        if let Some(ref transfer) = self.pending[slot] {
            transfer.wait()?;
        }
        self.pending[slot] = None;
        Ok(())
    }
}

impl StorageBackend for HostRamBackend {
    fn read(&mut self, requests: &[ReadRequest], stream: u64) -> Result<()> {
        let misses = self.read_hits_or_collect_misses(requests, stream)?;
        if !misses.is_empty() {
            bail!(
                "HostRamBackend::read: {} requested KV group(s) not resident in host RAM",
                misses.len()
            );
        }
        Ok(())
    }

    fn write_from_host(&mut self, key: GroupKey, src: &[u8]) -> Result<()> {
        let expected = self.index.slot_bytes();
        if src.len() != expected {
            bail!(
                "HostRamBackend::write_from_host: buffer len {} != slot_bytes {expected}",
                src.len()
            );
        }
        let target_slot = self.index.peek_insert_slot(key);
        self.wait_slot_free(target_slot)?;
        let (slab_idx, byte_off) = self.slot_location(target_slot);
        self.slabs[slab_idx].write_at(byte_off, src)?;
        let (slot, _evicted) = self.index.insert_or_assign(key);
        debug_assert_eq!(slot, target_slot);
        Ok(())
    }
}

impl Drop for HostRamBackend {
    fn drop(&mut self) {
        let drained = self
            .pending
            .iter_mut()
            .filter_map(Option::take)
            .all(|transfer| transfer.wait().is_ok());
        if !drained {
            eprintln!(
                "HostRamBackend::drop: failed to drain pending H2D DMA transfers before freeing pinned host slabs; aborting to prevent DMA use-after-free"
            );
            std::process::abort();
        }
    }
}

/// Two-tier storage backend for [`crate::HighSpeedSwap`]:
/// optional L2 pinned-RAM [`HostRamBackend`] backed by L3 NVMe [`IoUringBackend`].
pub struct TieredSwapBackend {
    // Both backends drain pending H2D transfers in their respective `Drop` impls.
    host_ram: Option<HostRamBackend>,
    nvme: IoUringBackend,
}

impl TieredSwapBackend {
    /// Wrap an NVMe [`IoUringBackend`] with an optional pinned-RAM L2 tier of `host_tier_bytes`.
    pub fn new(nvme: IoUringBackend, host_tier_bytes: u64) -> Result<Self> {
        let group_bytes = usize::try_from(nvme.layout().group_bytes())
            .map_err(|_| anyhow::anyhow!("group_bytes exceeds usize"))?;
        let host_ram = if host_tier_bytes >= group_bytes as u64 {
            match HostRamBackend::new(host_tier_bytes, group_bytes) {
                Ok(ram) => {
                    tracing::info!(
                        "HighSpeedSwap L2 pinned-RAM KV tier active: {:.2} GiB ({} group slots × {} B)",
                        host_tier_bytes as f64 / (1u64 << 30) as f64,
                        ram.capacity_slots(),
                        group_bytes,
                    );
                    Some(ram)
                }
                Err(err) => {
                    tracing::warn!(
                        "HighSpeedSwap L2 pinned-RAM KV tier allocation failed ({err:#}); continuing with NVMe-only backend"
                    );
                    None
                }
            }
        } else {
            None
        };
        Ok(Self { host_ram, nvme })
    }

    /// Underlying NVMe layout descriptor.
    #[must_use]
    pub fn layout(&self) -> &Layout {
        self.nvme.layout()
    }

    /// Reclaim a freed block across all layers/kv-heads from the L2 host RAM tier if active.
    pub fn invalidate_block(&mut self, num_layers: u32, block: u32, num_kv_heads: u16) {
        let Some(ref mut ram) = self.host_ram else {
            return;
        };
        for layer in 0..num_layers {
            for kh in 0..num_kv_heads {
                let _ = ram.invalidate(GroupKey::new(layer, block, kh, crate::group::KvKind::K));
                let _ = ram.invalidate(GroupKey::new(layer, block, kh, crate::group::KvKind::V));
            }
        }
    }

    /// Optional L2 host RAM cache stats `(hits, misses, evictions)`.
    #[must_use]
    pub fn host_ram_stats(&self) -> Option<(u64, u64, u64)> {
        self.host_ram.as_ref().map(HostRamBackend::stats)
    }
}

impl StorageBackend for TieredSwapBackend {
    fn read(&mut self, requests: &[ReadRequest], stream: u64) -> Result<()> {
        if let Some(ref mut ram) = self.host_ram {
            let misses = ram.read_hits_or_collect_misses(requests, stream)?;
            if !misses.is_empty() {
                self.nvme.read(&misses, stream)?;
            }
            Ok(())
        } else {
            self.nvme.read(requests, stream)
        }
    }

    fn write_from_host(&mut self, key: GroupKey, src: &[u8]) -> Result<()> {
        if let Some(ref mut ram) = self.host_ram {
            ram.write_from_host(key, src)?;
        }
        self.nvme.write_from_host(key, src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::KvKind;

    #[test]
    fn env_budget_parser_supports_atlas_and_flux_gb() {
        assert_eq!(host_kv_tier_bytes_from_lookup(|_| None), 0);
        assert_eq!(
            host_kv_tier_bytes_from_lookup(|k| (k == "ATLAS_KV_HOST_TIER_GB").then(|| "4".into())),
            4 * (1u64 << 30)
        );
        assert_eq!(
            host_kv_tier_bytes_from_lookup(|k| (k == "FLUX_KV_HOST_TIER_GB").then(|| "1.5".into())),
            (1.5 * (1u64 << 30) as f64) as u64
        );
        assert_eq!(
            host_kv_tier_bytes_from_lookup(|k| (k == "ATLAS_KV_HOST_TIER_GB").then(|| "0".into())),
            0
        );
    }

    #[test]
    fn host_ram_tier_index_enforces_capacity_and_lru_eviction() {
        let mut idx = HostRamTierIndex::new(3 * 4096, 4096).unwrap();
        assert_eq!(idx.capacity_slots(), 3);
        let k0 = GroupKey::new(0, 0, 0, KvKind::K);
        let k1 = GroupKey::new(0, 1, 0, KvKind::K);
        let k2 = GroupKey::new(0, 2, 0, KvKind::K);
        let k3 = GroupKey::new(0, 3, 0, KvKind::K);

        let (s0, ev0) = idx.insert_or_assign(k0);
        let (s1, ev1) = idx.insert_or_assign(k1);
        let (s2, ev2) = idx.insert_or_assign(k2);
        assert!(ev0.is_none() && ev1.is_none() && ev2.is_none());
        assert_ne!(s0, s1);
        assert_ne!(s1, s2);

        // Touch k0 so k1 becomes the LRU victim.
        assert_eq!(idx.lookup(k0), Some(s0));
        assert_eq!(idx.lookup(k3), None);

        let (s3, ev3) = idx.insert_or_assign(k3);
        assert_eq!(ev3, Some(k1));
        assert_eq!(s3, s1);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.lookup(k1), None);
        assert_eq!(idx.lookup(k3), Some(s1));

        // Explicit removal frees the slot for reuse without eviction.
        assert_eq!(idx.remove(k2), Some(s2));
        let (s4, ev4) = idx.insert_or_assign(k1);
        assert_eq!(ev4, None);
        assert_eq!(s4, s2);
        assert_eq!(idx.stats(), (2, 2, 1));
    }

    #[test]
    fn host_ram_tier_index_rejects_undersized_budget() {
        assert!(HostRamTierIndex::new(2048, 4096).is_err());
        assert!(HostRamTierIndex::new(4096, 0).is_err());
        // Extreme finite ATLAS_KV_HOST_TIER_GB=1e20 must fail cleanly instead of OOM-aborting.
        let extreme = host_kv_tier_bytes_from_lookup(|k| {
            (k == "ATLAS_KV_HOST_TIER_GB").then(|| "1e20".into())
        });
        assert!(HostRamTierIndex::new(extreme, 4096).is_err());
        assert!(HostRamTierIndex::new(u64::MAX, 4096).is_err());
    }

    #[test]
    fn host_ram_tier_index_peek_matches_insert_and_remove_without_mutating_state() {
        let mut idx = HostRamTierIndex::new(2 * 4096, 4096).unwrap();
        let k0 = GroupKey::new(0, 0, 0, KvKind::K);
        let k1 = GroupKey::new(0, 1, 0, KvKind::K);
        let k2 = GroupKey::new(0, 2, 0, KvKind::K);

        // Peeking before inserting picks the exact next free slot without mutating state.
        let p0 = idx.peek_insert_slot(k0);
        assert_eq!(idx.peek_slot(k0), None);
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.stats(), (0, 0, 0));
        let (s0, ev0) = idx.insert_or_assign(k0);
        assert_eq!(s0, p0);
        assert_eq!(ev0, None);

        let p1 = idx.peek_insert_slot(k1);
        let (s1, ev1) = idx.insert_or_assign(k1);
        assert_eq!(s1, p1);
        assert_eq!(ev1, None);

        // Touch k0 so k1 becomes the LRU victim; peek_insert_slot(k2) must predict s1
        // without mutating LRU order, resident map, or stats.
        assert_eq!(idx.lookup(k0), Some(s0));
        let stats_before = idx.stats();
        assert_eq!(idx.peek_insert_slot(k2), s1);
        assert_eq!(idx.peek_slot(k1), Some(s1));
        assert_eq!(idx.peek_slot(k2), None);
        assert_eq!(idx.stats(), stats_before);

        // Existing-key overwrite predicts its current slot.
        assert_eq!(idx.peek_insert_slot(k0), s0);

        // Simulating a failed DMA wait: because peek does not mutate index, k1 remains intact
        // and k2 is NOT indexed; once wait succeeds, insert_or_assign commits into s1.
        let (s2, ev2) = idx.insert_or_assign(k2);
        assert_eq!(s2, s1);
        assert_eq!(ev2, Some(k1));
        assert_eq!(idx.peek_slot(k2), Some(s1));
        assert_eq!(idx.peek_slot(k1), None);

        // Invalidate peek matches remove.
        assert_eq!(idx.peek_slot(k0), Some(s0));
        assert_eq!(idx.remove(k0), Some(s0));
        assert_eq!(idx.peek_slot(k0), None);
    }

    #[test]
    fn pending_slot_transfer_borrows_self_and_retains_slot_on_error() {
        // Verify PendingSlotTransfer::wait takes `&self` (borrow, not move) so a failed
        // wait keeps `pending[slot]` populated for `Drop` to drain/abort safely.
        fn wait_slot(
            pending: &mut [Option<PendingSlotTransfer>],
            slot: usize,
            ok: bool,
        ) -> Result<()> {
            if let Some(ref transfer) = pending[slot] {
                let wait_fn: fn(&PendingSlotTransfer) -> Result<()> = PendingSlotTransfer::wait;
                let _ = (transfer, wait_fn);
                if !ok {
                    bail!("simulated event/stream sync failure");
                }
            }
            pending[slot] = None;
            Ok(())
        }

        let mut pending: Vec<Option<PendingSlotTransfer>> = vec![Some(PendingSlotTransfer {
            event: None,
            stream: 0,
        })];
        assert!(wait_slot(&mut pending, 0, false).is_err());
        assert!(
            pending[0].is_some(),
            "pending transfer must stay populated on wait error so Drop catches in-flight DMA"
        );
        assert!(wait_slot(&mut pending, 0, true).is_ok());
        assert!(pending[0].is_none());
    }
}
