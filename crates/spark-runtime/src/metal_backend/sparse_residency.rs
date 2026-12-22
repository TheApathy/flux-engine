// SPDX-License-Identifier: AGPL-3.0-only

//! Metal 4 sparse placement heap tracking, residency-set planning, and thermal throttle guard.
//!
//! Cross-platform state machines and policies modeled after Apple Metal 4 sparse
//! placement heaps (`16 KiB` / `64 KiB` page granules), `MTLResidencySet` batch
//! diffs (inspired by `uzu`), and `NSProcessInfoThermalState` cooldown pacing
//! (inspired by `keisoku`). Platform probe hooks activate under
//! `#[cfg(target_os = "macos")]`; all core state transitions compile and pass
//! unit tests on Linux as well as macOS.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Duration;

/// Apple Silicon standard sparse tile/page size (`16 KiB`, `MTLSparsePageSize::Size16`).
pub const METAL_SPARSE_PAGE_16K_BYTES: usize = 16 * 1024;

/// Metal 4 large sparse placement heap page size (`64 KiB`, `MTLSparsePageSize::Size64`).
pub const METAL_SPARSE_PAGE_64K_BYTES: usize = 64 * 1024;

/// Default maximum in-flight command buffers under [`ThermalState::Nominal`].
const DEFAULT_NOMINAL_INFLIGHT: usize = 4;

/// Default maximum in-flight command buffers under [`ThermalState::Fair`].
const DEFAULT_FAIR_INFLIGHT: usize = 2;

/// Default maximum in-flight command buffers under [`ThermalState::Serious`].
const DEFAULT_SERIOUS_INFLIGHT: usize = 1;

/// Default per-step pacing delay under [`ThermalState::Fair`] (5 ms).
const DEFAULT_FAIR_COOLDOWN_MS: u64 = 5;

/// Default per-step pacing delay under [`ThermalState::Serious`] (50 ms).
const DEFAULT_SERIOUS_COOLDOWN_MS: u64 = 50;

/// Default base cooldown pause under [`ThermalState::Critical`] (250 ms).
const DEFAULT_CRITICAL_COOLDOWN_MS: u64 = 250;

/// Default cap on exponential backoff under sustained [`ThermalState::Critical`] (2 s).
const DEFAULT_CRITICAL_BACKOFF_CAP_MS: u64 = 2_000;

/// Default consecutive cooler readings required before stepping down effective thermal state.
const DEFAULT_RECOVERY_HYSTERESIS_SAMPLES: u32 = 3;

/// Maximum exponent shift (`2^6 = 64x`) applied to `critical_cooldown` before clamping.
const MAX_CRITICAL_BACKOFF_SHIFT: u32 = 6;

// ── Errors ───────────────────────────────────────────────────────────────

/// Errors returned by Metal sparse page tracking, residency planning, and thermal validation.
#[must_use]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalSparsePageError {
    /// Virtual reservation byte size was zero.
    ZeroReservedBytes,
    /// Virtual reservation size was not a multiple of the selected sparse page size.
    UnalignedReservation {
        /// Requested virtual reservation size in bytes.
        reserved_bytes: usize,
        /// Required page alignment in bytes.
        page_size_bytes: usize,
    },
    /// Physical heap budget was zero pages or exceeded `u32::MAX`.
    InvalidPhysicalBudget {
        /// Supplied physical page budget.
        budget_pages: usize,
    },
    /// Byte request exceeded the buffer's immutable virtual reservation.
    RequestExceedsReservation {
        /// Requested logical byte extent.
        required_bytes: usize,
        /// Immutable virtual reservation size in bytes.
        reserved_bytes: usize,
    },
    /// Physical placement heap lacks enough free slots to satisfy the request atomically.
    OutOfHeapPages {
        /// Number of new physical pages required.
        requested: usize,
        /// Number of currently free physical heap slots.
        available: usize,
    },
    /// Page range falls outside `0..total_pages`.
    PageRangeOutOfBounds {
        /// Inclusive start page index.
        start_page: usize,
        /// Number of pages in the requested range.
        page_count: usize,
        /// Total virtual pages in the sparse buffer.
        total_pages: usize,
    },
    /// Residency-set byte budget was zero.
    ZeroResidencyBudget,
    /// Residency resource identifier already exists in the plan.
    DuplicateResidencyResource {
        /// Conflicting resource identifier.
        id: ResidencyResourceId,
    },
    /// Residency resource identifier was not found in the plan.
    UnknownResidencyResource {
        /// Missing resource identifier.
        id: ResidencyResourceId,
    },
    /// Adding or growing a resource would exceed the residency set's byte budget.
    ResidencyBudgetExceeded {
        /// Desired total bytes after the update.
        requested_bytes: usize,
        /// Configured residency budget in bytes.
        budget_bytes: usize,
    },
    /// A [`ThermalThrottlePolicy`] failed monotonicity or positivity validation.
    InvalidThermalPolicy {
        /// Concise reason describing the violated invariant.
        reason: &'static str,
    },
}

impl fmt::Display for MetalSparsePageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroReservedBytes => f.write_str("sparse reservation must be non-zero"),
            Self::UnalignedReservation {
                reserved_bytes,
                page_size_bytes,
            } => write!(
                f,
                "sparse reservation {reserved_bytes} is not aligned to {page_size_bytes}-byte page size"
            ),
            Self::InvalidPhysicalBudget { budget_pages } => write!(
                f,
                "invalid physical heap budget: {budget_pages} pages (must be in 1..={})",
                u32::MAX
            ),
            Self::RequestExceedsReservation {
                required_bytes,
                reserved_bytes,
            } => write!(
                f,
                "requested {required_bytes} bytes exceeds reservation of {reserved_bytes} bytes"
            ),
            Self::OutOfHeapPages {
                requested,
                available,
            } => write!(
                f,
                "out of sparse heap pages: need {requested}, only {available} available"
            ),
            Self::PageRangeOutOfBounds {
                start_page,
                page_count,
                total_pages,
            } => write!(
                f,
                "sparse page range {start_page}..+{page_count} exceeds total pages {total_pages}"
            ),
            Self::ZeroResidencyBudget => f.write_str("residency set budget must be non-zero"),
            Self::DuplicateResidencyResource { id } => {
                write!(f, "duplicate residency resource id {:#x}", id.0)
            }
            Self::UnknownResidencyResource { id } => {
                write!(f, "unknown residency resource id {:#x}", id.0)
            }
            Self::ResidencyBudgetExceeded {
                requested_bytes,
                budget_bytes,
            } => write!(
                f,
                "residency set budget exceeded: requested {requested_bytes} bytes, budget {budget_bytes} bytes"
            ),
            Self::InvalidThermalPolicy { reason } => {
                write!(f, "invalid thermal throttle policy: {reason}")
            }
        }
    }
}

impl std::error::Error for MetalSparsePageError {}

// ── Sparse page size & placement state machine ───────────────────────────

/// Supported Apple Metal sparse heap page granularities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MetalSparsePageSize {
    /// `16 KiB` sparse page (`MTLSparsePageSize::Size16`).
    Size16KiB,
    /// `64 KiB` sparse page (`MTLSparsePageSize::Size64`).
    Size64KiB,
}

impl MetalSparsePageSize {
    /// Returns the page granularity in bytes.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Size16KiB => METAL_SPARSE_PAGE_16K_BYTES,
            Self::Size64KiB => METAL_SPARSE_PAGE_64K_BYTES,
        }
    }

    /// Returns the number of pages needed to cover `byte_len` bytes (rounding up).
    #[must_use]
    pub const fn pages_for_bytes(self, byte_len: usize) -> usize {
        byte_len.div_ceil(self.bytes())
    }

    /// Rounds `byte_len` up to the next page boundary, returning `None` on overflow.
    #[must_use]
    pub const fn align_up(self, byte_len: usize) -> Option<usize> {
        let mask = self.bytes() - 1;
        match byte_len.checked_add(mask) {
            Some(sum) => Some(sum & !mask),
            None => None,
        }
    }
}

impl fmt::Display for MetalSparsePageSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Size16KiB => f.write_str("16 KiB"),
            Self::Size64KiB => f.write_str("64 KiB"),
        }
    }
}

/// Lifecycle state of a single virtual sparse page inside [`MetalSparsePageTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SparsePageState {
    /// Virtual address is reserved with no physical placement heap backing.
    Unmapped,
    /// Physical heap slot assigned and queued for the next mapping commit.
    PendingMap {
        /// Backing slot index inside the physical placement heap.
        heap_slot: u32,
    },
    /// Physically backed and resident in the GPU page tables.
    Resident {
        /// Backing slot index inside the physical placement heap.
        heap_slot: u32,
        /// Commit epoch when this page became resident.
        epoch: u64,
    },
    /// Scheduled for unmap once in-flight GPU work completes `release_after_epoch`.
    PendingUnmap {
        /// Backing slot retained until the GPU finishes reading `release_after_epoch`.
        heap_slot: u32,
        /// Minimum completed command-buffer epoch before the slot may be recycled.
        release_after_epoch: u64,
    },
}

/// Half-open virtual sparse page range `[start_page, start_page + page_count)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SparsePageRange {
    /// First page index in the range.
    pub start_page: usize,
    /// Number of contiguous virtual pages.
    pub page_count: usize,
}

impl SparsePageRange {
    /// Construct a new sparse page range.
    #[must_use]
    pub const fn new(start_page: usize, page_count: usize) -> Self {
        Self {
            start_page,
            page_count,
        }
    }

    /// Exclusive end page index (`start_page.saturating_add(page_count)`).
    #[must_use]
    pub const fn end_page(self) -> usize {
        self.start_page.saturating_add(self.page_count)
    }

    /// Returns `true` when `page_count == 0`.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.page_count == 0
    }

    /// Byte offset of `start_page` for the given page size (returns `None` on overflow).
    #[must_use]
    pub const fn byte_offset(self, page_size: MetalSparsePageSize) -> Option<usize> {
        self.start_page.checked_mul(page_size.bytes())
    }

    /// Byte length of the range for the given page size (returns `None` on overflow).
    #[must_use]
    pub const fn byte_len(self, page_size: MetalSparsePageSize) -> Option<usize> {
        self.page_count.checked_mul(page_size.bytes())
    }
}

/// Coalesced sparse page-table command emitted for Metal 4 sparse queue submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SparsePageOp {
    /// Bind virtual `range` to contiguous heap slots starting at `first_heap_slot`.
    Map {
        /// Contiguous virtual page range to map.
        range: SparsePageRange,
        /// Starting slot index in the physical placement heap (`first_heap_slot + i` for offset `i`).
        first_heap_slot: u32,
    },
    /// Unbind virtual `range` after its release epoch completes.
    Unmap {
        /// Contiguous virtual page range to unmap.
        range: SparsePageRange,
    },
}

/// Virtual-to-physical sparse page placement state machine for Metal 4 heaps.
///
/// Supports `16 KiB` and `64 KiB` sparse page granules, atomic pre-checked
/// mapping (zero partial leaks on heap exhaustion), deferred epoch-based unmap
/// reclamation so asynchronous command buffers never observe use-after-unmap,
/// and coalesced [`SparsePageOp`] batch generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalSparsePageTracker {
    page_size: MetalSparsePageSize,
    physical_budget_pages: usize,
    pages: Vec<SparsePageState>,
    next_fresh_slot: u32,
    recycled_slots: BTreeSet<u32>,
    resident_count: usize,
    pending_map_count: usize,
    pending_unmap_count: usize,
    epoch: u64,
}

impl MetalSparsePageTracker {
    /// Create a tracker for a virtual sparse buffer of `reserved_bytes` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::ZeroReservedBytes`] when `reserved_bytes == 0`,
    /// [`MetalSparsePageError::UnalignedReservation`] when `reserved_bytes` is not
    /// divisible by `page_size.bytes()`, or
    /// [`MetalSparsePageError::InvalidPhysicalBudget`] when `physical_budget_pages`
    /// is zero or exceeds `u32::MAX`.
    pub fn try_new(
        reserved_bytes: usize,
        page_size: MetalSparsePageSize,
        physical_budget_pages: usize,
    ) -> Result<Self, MetalSparsePageError> {
        if reserved_bytes == 0 {
            return Err(MetalSparsePageError::ZeroReservedBytes);
        }
        let granule = page_size.bytes();
        if !reserved_bytes.is_multiple_of(granule) {
            return Err(MetalSparsePageError::UnalignedReservation {
                reserved_bytes,
                page_size_bytes: granule,
            });
        }
        if physical_budget_pages == 0 || u32::try_from(physical_budget_pages).is_err() {
            return Err(MetalSparsePageError::InvalidPhysicalBudget {
                budget_pages: physical_budget_pages,
            });
        }

        let total_pages = reserved_bytes / granule;
        Ok(Self {
            page_size,
            physical_budget_pages,
            pages: vec![SparsePageState::Unmapped; total_pages],
            next_fresh_slot: 0,
            recycled_slots: BTreeSet::new(),
            resident_count: 0,
            pending_map_count: 0,
            pending_unmap_count: 0,
            epoch: 0,
        })
    }

    /// Configured sparse page granularity.
    #[must_use]
    pub const fn page_size(&self) -> MetalSparsePageSize {
        self.page_size
    }

    /// Total number of virtual pages in the reservation.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.pages.len()
    }

    /// Total reserved virtual address span in bytes.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        self.pages.len() * self.page_size.bytes()
    }

    /// Maximum number of simultaneously allocated physical placement heap pages.
    #[must_use]
    pub const fn physical_budget_pages(&self) -> usize {
        self.physical_budget_pages
    }

    /// Maximum physical placement heap budget in bytes.
    #[must_use]
    pub const fn physical_budget_bytes(&self) -> usize {
        self.physical_budget_pages * self.page_size.bytes()
    }

    /// Count of pages currently in [`SparsePageState::Resident`].
    #[must_use]
    pub const fn resident_pages(&self) -> usize {
        self.resident_count
    }

    /// Total byte span of currently resident pages.
    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        self.resident_count * self.page_size.bytes()
    }

    /// Count of pages currently queued in [`SparsePageState::PendingMap`].
    #[must_use]
    pub const fn pending_map_pages(&self) -> usize {
        self.pending_map_count
    }

    /// Count of pages awaiting GPU completion in [`SparsePageState::PendingUnmap`].
    #[must_use]
    pub const fn pending_unmap_pages(&self) -> usize {
        self.pending_unmap_count
    }

    /// Count of pages currently in [`SparsePageState::Unmapped`].
    #[must_use]
    pub fn unmapped_pages(&self) -> usize {
        self.pages.len() - self.allocated_heap_pages()
    }

    /// Total physical heap slots held (`resident + pending_map + pending_unmap`).
    #[must_use]
    pub const fn allocated_heap_pages(&self) -> usize {
        self.resident_count + self.pending_map_count + self.pending_unmap_count
    }

    /// Remaining free physical heap slots available for new mappings.
    #[must_use]
    pub const fn free_heap_pages(&self) -> usize {
        self.physical_budget_pages - self.allocated_heap_pages()
    }

    /// Monotonic commit epoch incremented on each non-empty [`Self::commit_staged_maps`].
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Inspect the current state of virtual `page`, or `None` if out of bounds.
    #[must_use]
    pub fn page_state(&self, page: usize) -> Option<SparsePageState> {
        self.pages.get(page).copied()
    }

    /// Byte offset immediately past the highest non-`Unmapped` virtual page.
    #[must_use]
    pub fn high_water_mapped_bytes(&self) -> usize {
        self.pages
            .iter()
            .rposition(|state| !matches!(state, SparsePageState::Unmapped))
            .map_or(0, |last| (last + 1) * self.page_size.bytes())
    }

    /// Stage mappings for the contiguous prefix covering `required_bytes`.
    ///
    /// Any `PendingUnmap` page within the target prefix is promoted back to
    /// `Resident` in place without consuming a fresh heap slot. On heap
    /// exhaustion no page states are modified. Returns the number of newly
    /// staged `PendingMap` pages (not counting resurrected `PendingUnmap` pages).
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::RequestExceedsReservation`] if
    /// `required_bytes > self.reserved_bytes()`, or
    /// [`MetalSparsePageError::OutOfHeapPages`] if free physical slots cannot
    /// cover every `Unmapped` page in `0..target_pages`.
    pub fn stage_map_until(
        &mut self,
        required_bytes: usize,
    ) -> Result<usize, MetalSparsePageError> {
        let reserved = self.reserved_bytes();
        if required_bytes > reserved {
            return Err(MetalSparsePageError::RequestExceedsReservation {
                required_bytes,
                reserved_bytes: reserved,
            });
        }
        let target_pages = self.page_size.pages_for_bytes(required_bytes);
        self.stage_map_range(SparsePageRange::new(0, target_pages))
    }

    /// Stage mappings for an explicit virtual page `range` atomically.
    ///
    /// `PendingUnmap` pages in `range` are promoted back to `Resident` at the
    /// current epoch without reallocating. Returns the number of pages moved
    /// from `Unmapped` to `PendingMap`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::PageRangeOutOfBounds`] when `range`
    /// extends past `total_pages`, or [`MetalSparsePageError::OutOfHeapPages`]
    /// when free heap pages are insufficient (leaving tracker state unchanged).
    pub fn stage_map_range(
        &mut self,
        range: SparsePageRange,
    ) -> Result<usize, MetalSparsePageError> {
        let Some(end) = range.start_page.checked_add(range.page_count) else {
            return Err(MetalSparsePageError::PageRangeOutOfBounds {
                start_page: range.start_page,
                page_count: range.page_count,
                total_pages: self.pages.len(),
            });
        };
        if end > self.pages.len() {
            return Err(MetalSparsePageError::PageRangeOutOfBounds {
                start_page: range.start_page,
                page_count: range.page_count,
                total_pages: self.pages.len(),
            });
        }

        let needed = self.pages[range.start_page..end]
            .iter()
            .filter(|state| matches!(state, SparsePageState::Unmapped))
            .count();
        let available = self.free_heap_pages();
        if needed > available {
            return Err(MetalSparsePageError::OutOfHeapPages {
                requested: needed,
                available,
            });
        }

        let mut newly_staged = 0usize;
        let current_epoch = self.epoch;
        for idx in range.start_page..end {
            match self.pages[idx] {
                SparsePageState::Unmapped => {
                    let heap_slot = self.alloc_slot();
                    self.pages[idx] = SparsePageState::PendingMap { heap_slot };
                    self.pending_map_count += 1;
                    newly_staged += 1;
                }
                SparsePageState::PendingUnmap { heap_slot, .. } => {
                    self.pages[idx] = SparsePageState::Resident {
                        heap_slot,
                        epoch: current_epoch,
                    };
                    self.pending_unmap_count -= 1;
                    self.resident_count += 1;
                }
                SparsePageState::PendingMap { .. } | SparsePageState::Resident { .. } => {}
            }
        }
        Ok(newly_staged)
    }

    /// Stage release of all pages starting at or past `keep_bytes`.
    ///
    /// `PendingMap` pages in the trimmed tail are cancelled immediately and
    /// their heap slots returned to the free pool. `Resident` pages transition
    /// to `PendingUnmap` gated on `release_after_epoch`. Returns the count of
    /// cancelled `PendingMap` pages plus newly transitioned `PendingUnmap` pages.
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::RequestExceedsReservation`] if
    /// `keep_bytes > self.reserved_bytes()`.
    pub fn stage_trim_to(
        &mut self,
        keep_bytes: usize,
        release_after_epoch: u64,
    ) -> Result<usize, MetalSparsePageError> {
        let reserved = self.reserved_bytes();
        if keep_bytes > reserved {
            return Err(MetalSparsePageError::RequestExceedsReservation {
                required_bytes: keep_bytes,
                reserved_bytes: reserved,
            });
        }
        let keep_pages = self.page_size.pages_for_bytes(keep_bytes);
        let mut trimmed = 0usize;
        for idx in keep_pages..self.pages.len() {
            match self.pages[idx] {
                SparsePageState::PendingMap { heap_slot } => {
                    self.pages[idx] = SparsePageState::Unmapped;
                    self.pending_map_count -= 1;
                    self.recycled_slots.insert(heap_slot);
                    trimmed += 1;
                }
                SparsePageState::Resident { heap_slot, .. } => {
                    self.pages[idx] = SparsePageState::PendingUnmap {
                        heap_slot,
                        release_after_epoch,
                    };
                    self.resident_count -= 1;
                    self.pending_unmap_count += 1;
                    trimmed += 1;
                }
                SparsePageState::PendingUnmap {
                    heap_slot,
                    release_after_epoch: prev,
                } => {
                    self.pages[idx] = SparsePageState::PendingUnmap {
                        heap_slot,
                        release_after_epoch: prev.max(release_after_epoch),
                    };
                }
                SparsePageState::Unmapped => {}
            }
        }
        Ok(trimmed)
    }

    /// Commit every staged `PendingMap` page to `Resident` and return coalesced map operations.
    ///
    /// Advances `epoch` by 1 only when at least one page transitioned. Adjacent
    /// virtual pages whose assigned `heap_slot`s are also consecutive merge into
    /// a single [`SparsePageOp::Map`].
    pub fn commit_staged_maps(&mut self) -> Vec<SparsePageOp> {
        if self.pending_map_count == 0 {
            return Vec::new();
        }
        self.epoch = self.epoch.saturating_add(1);
        let commit_epoch = self.epoch;
        let mut ops: Vec<SparsePageOp> = Vec::new();

        for (page_idx, state) in self.pages.iter_mut().enumerate() {
            if let SparsePageState::PendingMap { heap_slot } = *state {
                *state = SparsePageState::Resident {
                    heap_slot,
                    epoch: commit_epoch,
                };
                self.pending_map_count -= 1;
                self.resident_count += 1;

                if let Some(SparsePageOp::Map {
                    range,
                    first_heap_slot,
                }) = ops.last_mut()
                {
                    let expected_slot = first_heap_slot.checked_add(range.page_count as u32);
                    if range.end_page() == page_idx && expected_slot == Some(heap_slot) {
                        range.page_count += 1;
                        continue;
                    }
                }
                ops.push(SparsePageOp::Map {
                    range: SparsePageRange::new(page_idx, 1),
                    first_heap_slot: heap_slot,
                });
            }
        }
        ops
    }

    /// Reclaim `PendingUnmap` pages whose `release_after_epoch <= completed_epoch`.
    ///
    /// Transitions eligible pages to `Unmapped`, recycles their physical heap
    /// slots for future coalesced allocation, and returns coalesced
    /// [`SparsePageOp::Unmap`] commands.
    pub fn reclaim_completed(&mut self, completed_epoch: u64) -> Vec<SparsePageOp> {
        if self.pending_unmap_count == 0 {
            return Vec::new();
        }
        let mut ops: Vec<SparsePageOp> = Vec::new();

        for (page_idx, state) in self.pages.iter_mut().enumerate() {
            if let SparsePageState::PendingUnmap {
                heap_slot,
                release_after_epoch,
            } = *state
                && release_after_epoch <= completed_epoch
            {
                *state = SparsePageState::Unmapped;
                self.pending_unmap_count -= 1;
                self.recycled_slots.insert(heap_slot);

                if let Some(SparsePageOp::Unmap { range }) = ops.last_mut()
                    && range.end_page() == page_idx
                {
                    range.page_count += 1;
                    continue;
                }
                ops.push(SparsePageOp::Unmap {
                    range: SparsePageRange::new(page_idx, 1),
                });
            }
        }
        ops
    }

    fn alloc_slot(&mut self) -> u32 {
        if let Some(slot) = self.recycled_slots.pop_first() {
            return slot;
        }
        let slot = self.next_fresh_slot;
        self.next_fresh_slot = self
            .next_fresh_slot
            .checked_add(1)
            .expect("physical budget validated <= u32::MAX");
        slot
    }
}

// ── Residency Set Plan (Metal 3.2 / Metal 4 MTLResidencySet) ─────────────

/// Opaque resource identifier tracked inside a [`ResidencySetPlan`] (e.g. `MTLBuffer::gpuAddress`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ResidencyResourceId(pub u64);

/// Retention priority tier controlling eviction order under memory pressure.
///
/// Ordered from highest retention priority (`PinnedWeights`) to lowest (`ColdSparseHeap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResidencyTier {
    /// Static model weights pinned for the session lifetime.
    PinnedWeights,
    /// Hot KV cache pages actively read during decode/prefill.
    ActiveKvCache,
    /// Reusable layer scratch / activation workspaces.
    ScratchActivation,
    /// Cold or speculative sparse heap pages evicted first under pressure.
    ColdSparseHeap,
}

/// Strategy applied when adding an allocation would exceed a [`ResidencySetPlan`] budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidencyOverflowPolicy {
    /// Reject the addition atomically without disturbing existing entries.
    Reject,
    /// Evict strictly lower-priority entries (lowest tier, oldest generation first) if enough bytes can be freed.
    EvictLowerPriority,
}

/// Single desired allocation inside a [`ResidencySetPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencySetEntry {
    /// Unique resource handle / GPU base address.
    pub id: ResidencyResourceId,
    /// Human-readable debug label (e.g. `"kv_pool_layer_0"`).
    pub label: String,
    /// Physical resident byte footprint of this allocation.
    pub byte_len: usize,
    /// Eviction priority tier.
    pub tier: ResidencyTier,
    /// Plan generation at which this entry was added or updated.
    pub generation: u64,
}

/// Incremental diff to apply to a native Metal `MTLResidencySet` on commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyCommitDiff {
    /// Generation stamped on the residency set after applying this diff.
    pub generation: u64,
    /// Resource IDs newly added since the previous commit (sorted ascending).
    pub added: Vec<ResidencyResourceId>,
    /// Resource IDs removed since the previous commit (sorted ascending).
    pub removed: Vec<ResidencyResourceId>,
    /// Total desired resident bytes after applying this diff.
    pub total_resident_bytes: usize,
}

impl ResidencyCommitDiff {
    /// Returns `true` when neither additions nor removals are pending.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// Declarative residency-set planner producing deterministic incremental commit diffs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencySetPlan {
    label: String,
    budget_bytes: usize,
    desired_bytes: usize,
    desired: BTreeMap<ResidencyResourceId, ResidencySetEntry>,
    committed: BTreeSet<ResidencyResourceId>,
    generation: u64,
    insert_seq: u64,
}

impl ResidencySetPlan {
    /// Create a new residency-set plan bounded by `budget_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::ZeroResidencyBudget`] if `budget_bytes == 0`.
    pub fn try_new(
        label: impl Into<String>,
        budget_bytes: usize,
    ) -> Result<Self, MetalSparsePageError> {
        if budget_bytes == 0 {
            return Err(MetalSparsePageError::ZeroResidencyBudget);
        }
        Ok(Self {
            label: label.into(),
            budget_bytes,
            desired_bytes: 0,
            desired: BTreeMap::new(),
            committed: BTreeSet::new(),
            generation: 0,
            insert_seq: 0,
        })
    }

    /// Human-readable residency set label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Maximum allowed resident byte footprint.
    #[must_use]
    pub const fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Current sum of desired entry byte sizes.
    #[must_use]
    pub const fn desired_bytes(&self) -> usize {
        self.desired_bytes
    }

    /// Number of desired resources currently in the plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.desired.len()
    }

    /// Returns `true` when the plan tracks zero desired resources.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.desired.is_empty()
    }

    /// Current committed generation counter.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns `true` if `id` is part of the last committed snapshot.
    #[must_use]
    pub fn is_committed(&self, id: ResidencyResourceId) -> bool {
        self.committed.contains(&id)
    }

    /// Iterate over desired entries in deterministic [`ResidencyResourceId`] order.
    pub fn entries(&self) -> impl Iterator<Item = &ResidencySetEntry> {
        self.desired.values()
    }

    /// Add a new resource to the desired residency set, returning any evicted resource IDs.
    ///
    /// Under [`ResidencyOverflowPolicy::EvictLowerPriority`], candidates with
    /// strictly lower priority (`entry.tier > tier`) are ordered by
    /// `(Reverse(tier), generation, id)`. If evicting all eligible candidates is
    /// still insufficient, nothing is evicted and an error is returned.
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::DuplicateResidencyResource`] if `id` is
    /// already present, or [`MetalSparsePageError::ResidencyBudgetExceeded`] if
    /// the resource cannot fit within `budget_bytes`.
    pub fn add_resource(
        &mut self,
        id: ResidencyResourceId,
        label: impl Into<String>,
        byte_len: usize,
        tier: ResidencyTier,
        overflow: ResidencyOverflowPolicy,
    ) -> Result<Vec<ResidencyResourceId>, MetalSparsePageError> {
        if self.desired.contains_key(&id) {
            return Err(MetalSparsePageError::DuplicateResidencyResource { id });
        }
        let requested_u128 = u128::from(self.desired_bytes as u64) + u128::from(byte_len as u64);
        let budget_u128 = u128::from(self.budget_bytes as u64);
        let mut evicted = Vec::new();

        if requested_u128 > budget_u128 {
            match overflow {
                ResidencyOverflowPolicy::Reject => {
                    return Err(MetalSparsePageError::ResidencyBudgetExceeded {
                        requested_bytes: usize::try_from(requested_u128).unwrap_or(usize::MAX),
                        budget_bytes: self.budget_bytes,
                    });
                }
                ResidencyOverflowPolicy::EvictLowerPriority => {
                    if byte_len > self.budget_bytes {
                        return Err(MetalSparsePageError::ResidencyBudgetExceeded {
                            requested_bytes: byte_len,
                            budget_bytes: self.budget_bytes,
                        });
                    }
                    let deficit_u128 = requested_u128 - budget_u128;
                    let mut candidates: Vec<(ResidencyTier, u64, ResidencyResourceId, usize)> =
                        self.desired
                            .values()
                            .filter(|entry| entry.tier > tier)
                            .map(|entry| (entry.tier, entry.generation, entry.id, entry.byte_len))
                            .collect();
                    // Evict lowest priority tier first (largest enum discriminant),
                    // then oldest entry generation, tie-broken by lowest resource ID.
                    candidates.sort_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| a.2.cmp(&b.2))
                    });

                    let mut freed_u128 = 0u128;
                    let mut victims = Vec::new();
                    for (_, _, cand_id, cand_bytes) in candidates {
                        victims.push(cand_id);
                        freed_u128 += u128::from(cand_bytes as u64);
                        if freed_u128 >= deficit_u128 {
                            break;
                        }
                    }
                    if freed_u128 < deficit_u128 {
                        return Err(MetalSparsePageError::ResidencyBudgetExceeded {
                            requested_bytes: usize::try_from(
                                requested_u128.saturating_sub(freed_u128),
                            )
                            .unwrap_or(usize::MAX),
                            budget_bytes: self.budget_bytes,
                        });
                    }
                    for victim_id in victims {
                        if let Some(removed) = self.desired.remove(&victim_id) {
                            self.desired_bytes =
                                self.desired_bytes.saturating_sub(removed.byte_len);
                            evicted.push(victim_id);
                        }
                    }
                }
            }
        }

        let next_desired = self.desired_bytes.checked_add(byte_len).ok_or(
            MetalSparsePageError::ResidencyBudgetExceeded {
                requested_bytes: usize::MAX,
                budget_bytes: self.budget_bytes,
            },
        )?;
        if next_desired > self.budget_bytes {
            return Err(MetalSparsePageError::ResidencyBudgetExceeded {
                requested_bytes: next_desired,
                budget_bytes: self.budget_bytes,
            });
        }
        self.insert_seq = self.insert_seq.saturating_add(1);
        self.desired.insert(
            id,
            ResidencySetEntry {
                id,
                label: label.into(),
                byte_len,
                tier,
                generation: self.insert_seq,
            },
        );
        self.desired_bytes = next_desired;
        Ok(evicted)
    }

    /// Remove `id` from the desired residency set if present.
    pub fn remove_resource(&mut self, id: ResidencyResourceId) -> Option<ResidencySetEntry> {
        let removed = self.desired.remove(&id)?;
        self.desired_bytes = self.desired_bytes.saturating_sub(removed.byte_len);
        Some(removed)
    }

    /// Update the tracked byte footprint of an existing resource (e.g. sparse buffer grow/trim).
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::UnknownResidencyResource`] when `id` is
    /// absent, or [`MetalSparsePageError::ResidencyBudgetExceeded`] if the new
    /// total exceeds `budget_bytes`.
    pub fn update_byte_len(
        &mut self,
        id: ResidencyResourceId,
        new_byte_len: usize,
    ) -> Result<(), MetalSparsePageError> {
        let Some(existing) = self.desired.get(&id) else {
            return Err(MetalSparsePageError::UnknownResidencyResource { id });
        };
        let base_bytes = self.desired_bytes.saturating_sub(existing.byte_len);
        let next_total = base_bytes.checked_add(new_byte_len).ok_or(
            MetalSparsePageError::ResidencyBudgetExceeded {
                requested_bytes: usize::MAX,
                budget_bytes: self.budget_bytes,
            },
        )?;
        if next_total > self.budget_bytes {
            return Err(MetalSparsePageError::ResidencyBudgetExceeded {
                requested_bytes: next_total,
                budget_bytes: self.budget_bytes,
            });
        }
        self.desired_bytes = next_total;
        if let Some(entry) = self.desired.get_mut(&id) {
            entry.byte_len = new_byte_len;
        }
        Ok(())
    }

    /// Compute the incremental commit diff and advance the committed snapshot.
    ///
    /// No-op commits (no added or removed IDs) leave `generation` unchanged.
    pub fn plan_commit(&mut self) -> ResidencyCommitDiff {
        let added: Vec<ResidencyResourceId> = self
            .desired
            .keys()
            .copied()
            .filter(|id| !self.committed.contains(id))
            .collect();
        let removed: Vec<ResidencyResourceId> = self
            .committed
            .iter()
            .copied()
            .filter(|id| !self.desired.contains_key(id))
            .collect();

        if !added.is_empty() || !removed.is_empty() {
            for &id in &removed {
                self.committed.remove(&id);
            }
            for &id in &added {
                self.committed.insert(id);
            }
            self.generation = self.generation.saturating_add(1);
        }

        ResidencyCommitDiff {
            generation: self.generation,
            added,
            removed,
            total_resident_bytes: self.desired_bytes,
        }
    }
}

// ── Thermal Throttle Policy & Guard (keisoku-inspired) ───────────────────

/// Apple Silicon thermal pressure state matching `NSProcessInfoThermalState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThermalState {
    /// Normal operating temperature; full throughput permitted.
    Nominal,
    /// Slightly elevated temperature; light pacing keeps fans/clocks steady.
    Fair,
    /// High thermal pressure; disable speculative bursts and pace submissions.
    Serious,
    /// Critical thermal limit; halt new submissions and sleep with exponential backoff.
    Critical,
}

impl TryFrom<u8> for ThermalState {
    type Error = u8;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::Nominal),
            1 => Ok(Self::Fair),
            2 => Ok(Self::Serious),
            3 => Ok(Self::Critical),
            other => Err(other),
        }
    }
}

impl fmt::Display for ThermalState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nominal => f.write_str("nominal"),
            Self::Fair => f.write_str("fair"),
            Self::Serious => f.write_str("serious"),
            Self::Critical => f.write_str("critical"),
        }
    }
}

/// Recommended host scheduler action for the current [`ThermalState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThermalAction {
    /// Submit immediately with full concurrency.
    Proceed,
    /// Insert the returned `cooldown` between command-buffer commits and cap concurrency.
    Pace,
    /// Pause decoding/prefill submissions until the returned `cooldown` elapses.
    PauseAndCooldown,
}

/// Output of evaluating a [`ThermalThrottlePolicy`] for one sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ThermalDecision {
    /// Effective thermal state (after hysteresis when driven by [`ThermalGuard`]).
    pub state: ThermalState,
    /// Scheduling action to apply before the next GPU commit.
    pub action: ThermalAction,
    /// Cooldown duration to wait before issuing the next batch.
    pub cooldown: Duration,
    /// Maximum concurrent in-flight command buffers allowed (`0` while paused).
    pub max_concurrent_inflight: usize,
    /// Whether multi-token speculative verification bursts are permitted.
    pub allow_speculative_burst: bool,
    /// Whether opportunistic KV cache page prefetching is permitted.
    pub allow_kv_prefetch: bool,
}

/// Cooldown pacing policy across `Nominal` / `Fair` / `Serious` / `Critical` states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThermalThrottlePolicy {
    /// Max in-flight command buffers in [`ThermalState::Nominal`].
    pub nominal_inflight: usize,
    /// Max in-flight command buffers in [`ThermalState::Fair`].
    pub fair_inflight: usize,
    /// Max in-flight command buffers in [`ThermalState::Serious`].
    pub serious_inflight: usize,
    /// Per-step pacing delay in [`ThermalState::Fair`].
    pub fair_cooldown: Duration,
    /// Per-step pacing delay in [`ThermalState::Serious`].
    pub serious_cooldown: Duration,
    /// Base cooldown pause in [`ThermalState::Critical`].
    pub critical_cooldown: Duration,
    /// Maximum cooldown pause under sustained [`ThermalState::Critical`].
    pub critical_backoff_cap: Duration,
    /// Consecutive cooler observations required before de-escalating effective state.
    pub recovery_hysteresis_samples: u32,
}

impl ThermalThrottlePolicy {
    /// Return the default Apple Silicon thermal throttle policy.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nominal_inflight: DEFAULT_NOMINAL_INFLIGHT,
            fair_inflight: DEFAULT_FAIR_INFLIGHT,
            serious_inflight: DEFAULT_SERIOUS_INFLIGHT,
            fair_cooldown: Duration::from_millis(DEFAULT_FAIR_COOLDOWN_MS),
            serious_cooldown: Duration::from_millis(DEFAULT_SERIOUS_COOLDOWN_MS),
            critical_cooldown: Duration::from_millis(DEFAULT_CRITICAL_COOLDOWN_MS),
            critical_backoff_cap: Duration::from_millis(DEFAULT_CRITICAL_BACKOFF_CAP_MS),
            recovery_hysteresis_samples: DEFAULT_RECOVERY_HYSTERESIS_SAMPLES,
        }
    }

    /// Validate policy ordering and positivity invariants.
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::InvalidThermalPolicy`] when concurrency
    /// limits are zero or non-monotonic, cooldown delays decrease with higher
    /// thermal state, `critical_backoff_cap < critical_cooldown`, or
    /// `recovery_hysteresis_samples == 0`.
    pub fn validate(&self) -> Result<(), MetalSparsePageError> {
        if self.serious_inflight == 0 {
            return Err(MetalSparsePageError::InvalidThermalPolicy {
                reason: "serious_inflight must be at least 1",
            });
        }
        if self.fair_inflight < self.serious_inflight || self.nominal_inflight < self.fair_inflight
        {
            return Err(MetalSparsePageError::InvalidThermalPolicy {
                reason: "in-flight limits must satisfy nominal >= fair >= serious >= 1",
            });
        }
        if self.serious_cooldown < self.fair_cooldown
            || self.critical_cooldown < self.serious_cooldown
        {
            return Err(MetalSparsePageError::InvalidThermalPolicy {
                reason: "cooldowns must satisfy fair <= serious <= critical",
            });
        }
        if self.critical_cooldown.is_zero() {
            return Err(MetalSparsePageError::InvalidThermalPolicy {
                reason: "critical_cooldown must be non-zero",
            });
        }
        if self.critical_backoff_cap < self.critical_cooldown {
            return Err(MetalSparsePageError::InvalidThermalPolicy {
                reason: "critical_backoff_cap must be >= critical_cooldown",
            });
        }
        if self.recovery_hysteresis_samples == 0 {
            return Err(MetalSparsePageError::InvalidThermalPolicy {
                reason: "recovery_hysteresis_samples must be at least 1",
            });
        }
        Ok(())
    }

    /// Evaluate the scheduling decision for `state` and `consecutive_critical` count.
    ///
    /// `consecutive_critical == 0` yields `critical_cooldown`; each subsequent
    /// critical reading doubles the delay up to `critical_backoff_cap`.
    #[must_use]
    pub fn evaluate(&self, state: ThermalState, consecutive_critical: u32) -> ThermalDecision {
        match state {
            ThermalState::Nominal => ThermalDecision {
                state,
                action: ThermalAction::Proceed,
                cooldown: Duration::ZERO,
                max_concurrent_inflight: self.nominal_inflight,
                allow_speculative_burst: true,
                allow_kv_prefetch: true,
            },
            ThermalState::Fair => ThermalDecision {
                state,
                action: ThermalAction::Pace,
                cooldown: self.fair_cooldown,
                max_concurrent_inflight: self.fair_inflight,
                allow_speculative_burst: true,
                allow_kv_prefetch: true,
            },
            ThermalState::Serious => ThermalDecision {
                state,
                action: ThermalAction::Pace,
                cooldown: self.serious_cooldown,
                max_concurrent_inflight: self.serious_inflight,
                allow_speculative_burst: false,
                allow_kv_prefetch: false,
            },
            ThermalState::Critical => {
                let shift = consecutive_critical.min(MAX_CRITICAL_BACKOFF_SHIFT);
                let factor = 1u32 << shift;
                let scaled = self.critical_cooldown.saturating_mul(factor);
                let cooldown = scaled.min(self.critical_backoff_cap);
                ThermalDecision {
                    state,
                    action: ThermalAction::PauseAndCooldown,
                    cooldown,
                    max_concurrent_inflight: 0,
                    allow_speculative_burst: false,
                    allow_kv_prefetch: false,
                }
            }
        }
    }
}

impl Default for ThermalThrottlePolicy {
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful thermal guard adding fast escalation and hysteresis-gated recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThermalGuard {
    policy: ThermalThrottlePolicy,
    effective_state: ThermalState,
    cooler_streak: u32,
    cooler_peak: Option<ThermalState>,
    consecutive_critical: u32,
    total_cooldown: Duration,
    samples_observed: u64,
}

impl ThermalGuard {
    /// Construct a validated thermal guard starting in [`ThermalState::Nominal`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalSparsePageError::InvalidThermalPolicy`] if `policy` fails validation.
    pub fn try_new(policy: ThermalThrottlePolicy) -> Result<Self, MetalSparsePageError> {
        policy.validate()?;
        Ok(Self {
            policy,
            effective_state: ThermalState::Nominal,
            cooler_streak: 0,
            cooler_peak: None,
            consecutive_critical: 0,
            total_cooldown: Duration::ZERO,
            samples_observed: 0,
        })
    }

    /// Feed a new thermal reading and compute the resulting [`ThermalDecision`].
    ///
    /// Hotter readings escalate `effective_state` immediately. Cooler readings
    /// de-escalate only after `policy.recovery_hysteresis_samples` consecutive
    /// readings below `effective_state`, settling at the hottest reading seen
    /// during that recovery window to prevent boundary chatter.
    pub fn observe(&mut self, observed: ThermalState) -> ThermalDecision {
        self.samples_observed = self.samples_observed.saturating_add(1);

        if observed > self.effective_state {
            self.effective_state = observed;
            self.cooler_streak = 0;
            self.cooler_peak = None;
            if observed != ThermalState::Critical {
                self.consecutive_critical = 0;
            }
        } else if observed == self.effective_state {
            self.cooler_streak = 0;
            self.cooler_peak = None;
        } else {
            self.cooler_streak = self.cooler_streak.saturating_add(1);
            self.cooler_peak = Some(self.cooler_peak.map_or(observed, |peak| peak.max(observed)));
            if self.cooler_streak >= self.policy.recovery_hysteresis_samples {
                self.effective_state = self.cooler_peak.unwrap_or(observed);
                self.cooler_streak = 0;
                self.cooler_peak = None;
                self.consecutive_critical = 0;
            }
        }

        let decision = self
            .policy
            .evaluate(self.effective_state, self.consecutive_critical);
        if self.effective_state == ThermalState::Critical {
            self.consecutive_critical = self.consecutive_critical.saturating_add(1);
        }
        self.total_cooldown = self.total_cooldown.saturating_add(decision.cooldown);
        decision
    }

    /// Current effective thermal state after hysteresis.
    #[must_use]
    pub const fn effective_state(&self) -> ThermalState {
        self.effective_state
    }

    /// Cumulative cooldown time advised across all observed samples.
    #[must_use]
    pub const fn total_cooldown(&self) -> Duration {
        self.total_cooldown
    }

    /// Total number of thermal readings observed since construction or reset.
    #[must_use]
    pub const fn samples_observed(&self) -> u64 {
        self.samples_observed
    }

    /// Active throttle policy.
    #[must_use]
    pub const fn policy(&self) -> &ThermalThrottlePolicy {
        &self.policy
    }

    /// Reset dynamic state back to [`ThermalState::Nominal`].
    pub fn reset(&mut self) {
        self.effective_state = ThermalState::Nominal;
        self.cooler_streak = 0;
        self.cooler_peak = None;
        self.consecutive_critical = 0;
        self.total_cooldown = Duration::ZERO;
        self.samples_observed = 0;
    }
}

// ── macOS platform capability & thermal probe hooks ──────────────────────

/// Runtime probe report describing host Metal 4 sparse / residency / thermal support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalPlatformCapabilities {
    /// Whether the host OS advertises Metal 4 sparse placement heap support (macOS 26+).
    pub supports_metal4_sparse_heap: bool,
    /// Whether the host OS supports `MTLResidencySet` (macOS 15+).
    pub supports_residency_sets: bool,
    /// Recommended sparse page granule for this host.
    pub preferred_page_size: MetalSparsePageSize,
    /// Whether [`sample_host_thermal_state`] can read a live host thermal sensor.
    pub thermal_probe_available: bool,
}

/// Probe host capabilities for Metal 4 sparse heaps, residency sets, and thermal telemetry.
#[must_use]
pub fn query_platform_capabilities() -> MetalPlatformCapabilities {
    #[cfg(target_os = "macos")]
    {
        let major = macos_major_version().unwrap_or(0);
        let supports_residency_sets = major >= 15;
        let supports_metal4_sparse_heap = major >= 26;
        let preferred_page_size = if supports_metal4_sparse_heap {
            MetalSparsePageSize::Size64KiB
        } else {
            MetalSparsePageSize::Size16KiB
        };
        MetalPlatformCapabilities {
            supports_metal4_sparse_heap,
            supports_residency_sets,
            preferred_page_size,
            thermal_probe_available: true,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        MetalPlatformCapabilities {
            supports_metal4_sparse_heap: false,
            supports_residency_sets: false,
            preferred_page_size: MetalSparsePageSize::Size16KiB,
            thermal_probe_available: false,
        }
    }
}

/// Sample the host thermal state via macOS `sysctlbyname` when running on Apple platforms.
///
/// Returns `None` on non-macOS hosts or when the kernel thermal MIB is unavailable.
#[must_use]
pub fn sample_host_thermal_state() -> Option<ThermalState> {
    #[cfg(target_os = "macos")]
    {
        macos_sysctl_thermal_level().map(map_xcpm_thermal_level)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Map macOS `machdep.xcpm.cpu_thermal_level` (0..=100+) onto [`ThermalState`].
#[must_use]
pub const fn map_xcpm_thermal_level(level: u32) -> ThermalState {
    match level {
        0..=20 => ThermalState::Nominal,
        21..=50 => ThermalState::Fair,
        51..=80 => ThermalState::Serious,
        _ => ThermalState::Critical,
    }
}

/// Record a Metal `MTLResidencySet` commit diff through the macOS runtime hook.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn trace_residency_commit_hook(label: &str, diff: &ResidencyCommitDiff) {
    if diff.is_empty() {
        return;
    }
    tracing::debug!(
        residency_set = label,
        generation = diff.generation,
        added = diff.added.len(),
        removed = diff.removed.len(),
        resident_bytes = diff.total_resident_bytes,
        "staged Metal residency set diff for MTLResidencySet commit",
    );
}

#[cfg(target_os = "macos")]
fn macos_major_version() -> Option<u32> {
    use std::ffi::{CString, c_void};

    let key = CString::new("kern.osproductversion").ok()?;
    let mut buf = [0u8; 64];
    let mut size = buf.len();
    // SAFETY: `key` is NUL-terminated, `buf` points to `size` writable bytes,
    // and passing null `newp` with `newlen == 0` performs a read-only sysctl query.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 {
        return None;
    }
    let valid = &buf[..size.min(buf.len())];
    let trimmed = valid
        .split(|&b| b == 0)
        .next()
        .and_then(|s| std::str::from_utf8(s).ok())?;
    trimmed.split('.').next()?.parse::<u32>().ok()
}

#[cfg(target_os = "macos")]
fn macos_sysctl_thermal_level() -> Option<u32> {
    use std::ffi::{CString, c_void};

    let key = CString::new("machdep.xcpm.cpu_thermal_level").ok()?;
    let mut level: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    // SAFETY: `key` is NUL-terminated, `&mut level` points to `size_of::<u32>()`
    // writable bytes, and null `newp` with `newlen == 0` executes a read-only query.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            (&mut level as *mut u32).cast::<c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { Some(level) } else { None }
}

const _: () = {
    const fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<MetalSparsePageError>();
    assert_send_sync_static::<MetalSparsePageSize>();
    assert_send_sync_static::<SparsePageState>();
    assert_send_sync_static::<SparsePageRange>();
    assert_send_sync_static::<SparsePageOp>();
    assert_send_sync_static::<MetalSparsePageTracker>();
    assert_send_sync_static::<ResidencyResourceId>();
    assert_send_sync_static::<ResidencyTier>();
    assert_send_sync_static::<ResidencyOverflowPolicy>();
    assert_send_sync_static::<ResidencySetEntry>();
    assert_send_sync_static::<ResidencyCommitDiff>();
    assert_send_sync_static::<ResidencySetPlan>();
    assert_send_sync_static::<ThermalState>();
    assert_send_sync_static::<ThermalAction>();
    assert_send_sync_static::<ThermalDecision>();
    assert_send_sync_static::<ThermalThrottlePolicy>();
    assert_send_sync_static::<ThermalGuard>();
    assert_send_sync_static::<MetalPlatformCapabilities>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_size_rounding_and_alignment() {
        assert_eq!(MetalSparsePageSize::Size16KiB.bytes(), 16_384);
        assert_eq!(MetalSparsePageSize::Size64KiB.bytes(), 65_536);

        assert_eq!(MetalSparsePageSize::Size16KiB.pages_for_bytes(0), 0);
        assert_eq!(MetalSparsePageSize::Size16KiB.pages_for_bytes(1), 1);
        assert_eq!(MetalSparsePageSize::Size16KiB.pages_for_bytes(16_384), 1);
        assert_eq!(MetalSparsePageSize::Size16KiB.pages_for_bytes(16_385), 2);
        assert_eq!(MetalSparsePageSize::Size64KiB.align_up(0), Some(0));
        assert_eq!(MetalSparsePageSize::Size64KiB.align_up(1), Some(65_536));
        assert_eq!(MetalSparsePageSize::Size64KiB.align_up(usize::MAX), None);
    }

    #[test]
    fn tracker_rejects_invalid_construction() {
        assert_eq!(
            MetalSparsePageTracker::try_new(0, MetalSparsePageSize::Size16KiB, 4),
            Err(MetalSparsePageError::ZeroReservedBytes)
        );
        assert_eq!(
            MetalSparsePageTracker::try_new(20_000, MetalSparsePageSize::Size16KiB, 4),
            Err(MetalSparsePageError::UnalignedReservation {
                reserved_bytes: 20_000,
                page_size_bytes: 16_384,
            })
        );
        assert_eq!(
            MetalSparsePageTracker::try_new(65_536, MetalSparsePageSize::Size64KiB, 0),
            Err(MetalSparsePageError::InvalidPhysicalBudget { budget_pages: 0 })
        );
    }

    #[test]
    fn tracker_map_commit_trim_resurrect_and_reclaim_lifecycle() {
        let mut tracker = MetalSparsePageTracker::try_new(
            8 * METAL_SPARSE_PAGE_64K_BYTES,
            MetalSparsePageSize::Size64KiB,
            6,
        )
        .expect("valid tracker");

        // Stage first 3 pages (150 KiB -> rounds up to 3 x 64 KiB = 192 KiB).
        let staged = tracker.stage_map_until(150 * 1024).expect("stage 3 pages");
        assert_eq!(staged, 3);
        assert_eq!(tracker.pending_map_pages(), 3);
        assert_eq!(tracker.resident_pages(), 0);
        assert_eq!(tracker.free_heap_pages(), 3);

        // Idempotent repeat of smaller prefix allocates nothing new.
        assert_eq!(tracker.stage_map_until(64 * 1024).unwrap(), 0);

        // Commit coalesces contiguous virtual pages + contiguous heap slots.
        let ops = tracker.commit_staged_maps();
        assert_eq!(
            ops,
            vec![SparsePageOp::Map {
                range: SparsePageRange::new(0, 3),
                first_heap_slot: 0,
            }]
        );
        assert_eq!(tracker.epoch(), 1);
        assert_eq!(tracker.resident_pages(), 3);
        assert_eq!(tracker.resident_bytes(), 3 * METAL_SPARSE_PAGE_64K_BYTES);
        assert!(tracker.commit_staged_maps().is_empty());
        assert_eq!(tracker.epoch(), 1, "no-op commit must not advance epoch");

        // Stage one more page, then trim back to 1 page before committing:
        // page 3 (PendingMap) is cancelled immediately; pages 1..3 become PendingUnmap.
        assert_eq!(
            tracker
                .stage_map_until(4 * METAL_SPARSE_PAGE_64K_BYTES)
                .unwrap(),
            1
        );
        let trimmed = tracker
            .stage_trim_to(METAL_SPARSE_PAGE_64K_BYTES, 5)
            .expect("trim tail");
        assert_eq!(trimmed, 3);
        assert_eq!(tracker.pending_map_pages(), 0);
        assert_eq!(tracker.resident_pages(), 1);
        assert_eq!(tracker.pending_unmap_pages(), 2);
        assert_eq!(tracker.page_state(3), Some(SparsePageState::Unmapped));

        // Re-mapping up to 2 pages resurrects page 1 in place with zero new heap allocation.
        let free_before = tracker.free_heap_pages();
        assert_eq!(
            tracker
                .stage_map_until(2 * METAL_SPARSE_PAGE_64K_BYTES)
                .unwrap(),
            0
        );
        assert_eq!(tracker.free_heap_pages(), free_before);
        assert_eq!(tracker.resident_pages(), 2);
        assert_eq!(tracker.pending_unmap_pages(), 1);

        // GPU epoch 4 has not reached release_after_epoch=5 yet.
        assert!(tracker.reclaim_completed(4).is_empty());
        assert_eq!(tracker.pending_unmap_pages(), 1);

        // Epoch 5 frees page 2 and recycles its heap slot cleanly.
        let unmaps = tracker.reclaim_completed(5);
        assert_eq!(
            unmaps,
            vec![SparsePageOp::Unmap {
                range: SparsePageRange::new(2, 1),
            }]
        );
        assert_eq!(tracker.pending_unmap_pages(), 0);
        assert_eq!(tracker.unmapped_pages(), 6);
        assert_eq!(tracker.free_heap_pages(), 4);
        assert_eq!(
            tracker.high_water_mapped_bytes(),
            2 * METAL_SPARSE_PAGE_64K_BYTES
        );
    }

    #[test]
    fn tracker_oom_is_atomic_and_preserves_state() {
        let mut tracker = MetalSparsePageTracker::try_new(
            8 * METAL_SPARSE_PAGE_16K_BYTES,
            MetalSparsePageSize::Size16KiB,
            3,
        )
        .expect("valid tracker");
        tracker
            .stage_map_until(2 * METAL_SPARSE_PAGE_16K_BYTES)
            .unwrap();
        let snapshot = tracker.clone();

        let err = tracker
            .stage_map_until(4 * METAL_SPARSE_PAGE_16K_BYTES)
            .expect_err("must reject when needing 2 pages with only 1 free");
        assert_eq!(
            err,
            MetalSparsePageError::OutOfHeapPages {
                requested: 2,
                available: 1,
            }
        );
        assert_eq!(tracker, snapshot, "OOM failure must not mutate tracker");

        let bounds_err = tracker
            .stage_map_until(9 * METAL_SPARSE_PAGE_16K_BYTES)
            .expect_err("must reject request beyond reservation");
        assert_eq!(
            bounds_err,
            MetalSparsePageError::RequestExceedsReservation {
                required_bytes: 9 * METAL_SPARSE_PAGE_16K_BYTES,
                reserved_bytes: 8 * METAL_SPARSE_PAGE_16K_BYTES,
            }
        );
    }

    #[test]
    fn residency_set_plan_evicts_lowest_tier_and_emits_diffs() {
        let mut plan = ResidencySetPlan::try_new("decode-main", 1000).expect("valid plan");
        assert!(plan.is_empty());

        let w = ResidencyResourceId(0x1000);
        let kv = ResidencyResourceId(0x2000);
        let cold1 = ResidencyResourceId(0x3000);
        let cold2 = ResidencyResourceId(0x4000);
        let scratch = ResidencyResourceId(0x5000);

        plan.add_resource(
            w,
            "weights",
            400,
            ResidencyTier::PinnedWeights,
            ResidencyOverflowPolicy::Reject,
        )
        .unwrap();
        plan.add_resource(
            cold1,
            "cold_a",
            250,
            ResidencyTier::ColdSparseHeap,
            ResidencyOverflowPolicy::Reject,
        )
        .unwrap();
        plan.add_resource(
            cold2,
            "cold_b",
            250,
            ResidencyTier::ColdSparseHeap,
            ResidencyOverflowPolicy::Reject,
        )
        .unwrap();

        let first = plan.plan_commit();
        assert_eq!(first.generation, 1);
        assert_eq!(first.added, vec![w, cold1, cold2]);
        assert!(first.removed.is_empty());
        assert_eq!(first.total_resident_bytes, 900);

        // No-op commit leaves generation stable.
        let noop = plan.plan_commit();
        assert!(noop.is_empty());
        assert_eq!(noop.generation, 1);

        // Reject policy refuses overflow atomically.
        assert_eq!(
            plan.add_resource(
                kv,
                "kv_hot",
                300,
                ResidencyTier::ActiveKvCache,
                ResidencyOverflowPolicy::Reject,
            ),
            Err(MetalSparsePageError::ResidencyBudgetExceeded {
                requested_bytes: 1200,
                budget_bytes: 1000,
            })
        );

        // EvictLowerPriority evicts oldest cold entry first (`cold1`), keeping `cold2`.
        let evicted = plan
            .add_resource(
                kv,
                "kv_hot",
                300,
                ResidencyTier::ActiveKvCache,
                ResidencyOverflowPolicy::EvictLowerPriority,
            )
            .expect("evicting cold1 frees enough budget");
        assert_eq!(evicted, vec![cold1]);
        assert_eq!(plan.desired_bytes(), 950);

        // Cannot evict equal or higher priority entries when deficit exceeds lower tiers.
        let err = plan
            .add_resource(
                scratch,
                "huge_scratch",
                500,
                ResidencyTier::ScratchActivation,
                ResidencyOverflowPolicy::EvictLowerPriority,
            )
            .expect_err("cannot evict weights or hot kv for scratch");
        assert!(matches!(
            err,
            MetalSparsePageError::ResidencyBudgetExceeded { .. }
        ));
        assert_eq!(
            plan.desired_bytes(),
            950,
            "failed eviction must leave cold2 intact"
        );

        let second = plan.plan_commit();
        assert_eq!(second.generation, 2);
        assert_eq!(second.added, vec![kv]);
        assert_eq!(second.removed, vec![cold1]);
        assert!(plan.is_committed(kv));
        assert!(!plan.is_committed(cold1));

        // Dynamic byte-length updates enforce budget.
        plan.update_byte_len(kv, 350).expect("fits exact budget");
        assert_eq!(plan.desired_bytes(), 1000);
        assert!(plan.update_byte_len(kv, 351).is_err());
    }

    #[test]
    fn residency_set_plan_checked_budget_rejects_usize_max_overflow_and_exact_deficit() {
        // Witness 1: budget = usize::MAX, desired = usize::MAX, add 1 must reject without overflow.
        let mut max_plan = ResidencySetPlan::try_new("max-budget", usize::MAX).unwrap();
        let r0 = ResidencyResourceId(1);
        let r1 = ResidencyResourceId(2);
        max_plan
            .add_resource(
                r0,
                "huge",
                usize::MAX,
                ResidencyTier::PinnedWeights,
                ResidencyOverflowPolicy::Reject,
            )
            .unwrap();
        assert!(matches!(
            max_plan.add_resource(
                r1,
                "overflow",
                1,
                ResidencyTier::PinnedWeights,
                ResidencyOverflowPolicy::Reject,
            ),
            Err(MetalSparsePageError::ResidencyBudgetExceeded { .. })
        ));
        assert_eq!(max_plan.desired_bytes(), usize::MAX);

        // Witness 2: budget = usize::MAX - 2, desired = 2 (1 pinned + 1 evictable),
        // adding usize::MAX - 2 needs deficit 2 (cannot be satisfied by evicting 1).
        let mut evict_plan = ResidencySetPlan::try_new("evict-budget", usize::MAX - 2).unwrap();
        let core = ResidencyResourceId(10);
        let low = ResidencyResourceId(11);
        let incoming = ResidencyResourceId(12);
        evict_plan
            .add_resource(
                core,
                "core",
                1,
                ResidencyTier::PinnedWeights,
                ResidencyOverflowPolicy::Reject,
            )
            .unwrap();
        evict_plan
            .add_resource(
                low,
                "low",
                1,
                ResidencyTier::ColdSparseHeap,
                ResidencyOverflowPolicy::Reject,
            )
            .unwrap();
        assert!(matches!(
            evict_plan.add_resource(
                incoming,
                "big",
                usize::MAX - 2,
                ResidencyTier::PinnedWeights,
                ResidencyOverflowPolicy::EvictLowerPriority,
            ),
            Err(MetalSparsePageError::ResidencyBudgetExceeded { .. })
        ));
        assert_eq!(evict_plan.desired_bytes(), 2);

        // Witness 3: update_byte_len overflow must fail closed.
        assert!(matches!(
            evict_plan.update_byte_len(low, usize::MAX),
            Err(MetalSparsePageError::ResidencyBudgetExceeded { .. })
        ));
        assert_eq!(evict_plan.desired_bytes(), 2);
        assert!(evict_plan.remove_resource(low).is_some());
        assert_eq!(evict_plan.desired_bytes(), 1);
    }

    #[test]
    fn thermal_guard_escalates_immediately_and_recovers_with_hysteresis() {
        let policy = ThermalThrottlePolicy::default();
        policy.validate().expect("default policy is valid");

        let mut guard = ThermalGuard::try_new(policy).expect("valid guard");
        let d0 = guard.observe(ThermalState::Nominal);
        assert_eq!(d0.action, ThermalAction::Proceed);
        assert_eq!(d0.cooldown, Duration::ZERO);
        assert_eq!(d0.max_concurrent_inflight, 4);
        assert!(d0.allow_speculative_burst);

        // Immediate jump to Critical with exponential backoff capped at 2s.
        let c0 = guard.observe(ThermalState::Critical);
        let c1 = guard.observe(ThermalState::Critical);
        let c2 = guard.observe(ThermalState::Critical);
        let c3 = guard.observe(ThermalState::Critical);
        let c4 = guard.observe(ThermalState::Critical);
        assert_eq!(c0.action, ThermalAction::PauseAndCooldown);
        assert_eq!(c0.max_concurrent_inflight, 0);
        assert!(!c0.allow_speculative_burst);
        assert!(!c0.allow_kv_prefetch);
        assert_eq!(c0.cooldown, Duration::from_millis(250));
        assert_eq!(c1.cooldown, Duration::from_millis(500));
        assert_eq!(c2.cooldown, Duration::from_millis(1_000));
        assert_eq!(c3.cooldown, Duration::from_millis(2_000));
        assert_eq!(c4.cooldown, Duration::from_millis(2_000));

        // Recovery requires 3 consecutive cooler samples and settles on the
        // warmest state observed within the recovery window (`Fair`, not `Nominal`).
        let r1 = guard.observe(ThermalState::Nominal);
        assert_eq!(r1.state, ThermalState::Critical);
        let r2 = guard.observe(ThermalState::Fair);
        assert_eq!(r2.state, ThermalState::Critical);
        let r3 = guard.observe(ThermalState::Nominal);
        assert_eq!(r3.state, ThermalState::Fair);
        assert_eq!(r3.action, ThermalAction::Pace);
        assert_eq!(r3.cooldown, Duration::from_millis(5));
        assert_eq!(r3.max_concurrent_inflight, 2);

        // Full return to Nominal after 3 consecutive Nominal observations.
        assert_eq!(
            guard.observe(ThermalState::Nominal).state,
            ThermalState::Fair
        );
        assert_eq!(
            guard.observe(ThermalState::Nominal).state,
            ThermalState::Fair
        );
        let recovered = guard.observe(ThermalState::Nominal);
        assert_eq!(recovered.state, ThermalState::Nominal);
        assert_eq!(recovered.action, ThermalAction::Proceed);
        assert!(guard.total_cooldown() > Duration::from_secs(5));
        assert_eq!(guard.samples_observed(), 12);

        guard.reset();
        assert_eq!(guard.effective_state(), ThermalState::Nominal);
        assert_eq!(guard.samples_observed(), 0);
        assert_eq!(guard.total_cooldown(), Duration::ZERO);
    }

    #[test]
    fn thermal_policy_validation_and_conversions() {
        assert_eq!(ThermalState::try_from(0), Ok(ThermalState::Nominal));
        assert_eq!(ThermalState::try_from(1), Ok(ThermalState::Fair));
        assert_eq!(ThermalState::try_from(2), Ok(ThermalState::Serious));
        assert_eq!(ThermalState::try_from(3), Ok(ThermalState::Critical));
        assert_eq!(ThermalState::try_from(4), Err(4));

        assert_eq!(map_xcpm_thermal_level(0), ThermalState::Nominal);
        assert_eq!(map_xcpm_thermal_level(20), ThermalState::Nominal);
        assert_eq!(map_xcpm_thermal_level(35), ThermalState::Fair);
        assert_eq!(map_xcpm_thermal_level(75), ThermalState::Serious);
        assert_eq!(map_xcpm_thermal_level(95), ThermalState::Critical);

        let mut bad = ThermalThrottlePolicy::default();
        bad.fair_inflight = bad.nominal_inflight + 1;
        assert!(bad.validate().is_err());

        let bad_cooldown = ThermalThrottlePolicy {
            serious_cooldown: Duration::from_millis(1),
            ..Default::default()
        };
        assert!(bad_cooldown.validate().is_err());

        let bad_hysteresis = ThermalThrottlePolicy {
            recovery_hysteresis_samples: 0,
            ..Default::default()
        };
        assert!(bad_hysteresis.validate().is_err());

        // Cross-platform capability probe returns cleanly on Linux as well as macOS.
        let caps = query_platform_capabilities();
        #[cfg(not(target_os = "macos"))]
        {
            assert!(!caps.supports_metal4_sparse_heap);
            assert!(!caps.supports_residency_sets);
            assert!(!caps.thermal_probe_available);
            assert_eq!(sample_host_thermal_state(), None);
        }
        #[cfg(target_os = "macos")]
        {
            assert!(caps.thermal_probe_available);
        }
    }
}
