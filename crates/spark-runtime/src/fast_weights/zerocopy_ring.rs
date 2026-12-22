// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-copy `O_DIRECT` → `PinnedHostBuffer` → GPU DMA ring for
//! [`super::FastSafetensorsLoader`].
//!
//! Eliminates two major bottlenecks on PCIe Gen5 NVMe + GB10 unified memory:
//! 1. **Zero per-run `mmap`/`munmap` page faults** and **zero host→pinned
//!    `memcpy`**: reader workers `pread` directly into pre-allocated, 4 KiB-
//!    aligned page-locked [`PinnedHostBuffer`] slots (`cuMemAllocHost`), and
//!    the copier submits `copy_h2d_pinned_async` straight from those same slots.
//! 2. **Cross-shard pipelining & batched events**: 4 concurrent `8 MiB`
//!    `O_DIRECT` workers (~13.2 GB/s on PM9E1 Gen5 NVMe) stream continuously
//!    across all shards using a bounded `80 MiB` (`10 × 8 MiB`) pinned ring,
//!    recording **one** CUDA event per `8 MiB` run instead of one per tensor.
//!
//! Quarantine/retention invariants mirror [`super::bounce_copy`]: every
//! destination base is retained before submission, `SlotFlight::Untracked` is
//! armed before the first async H2D on a slot, and any failed/timed-out/
//! unwinding in-flight slot retains its pinned host buffer (`mem::forget`) and
//! device leases until process teardown.

use super::direct_io::{self, O_DIRECT_ALIGN};
use crate::gpu::{DevicePtr, GpuBackend, PinnedH2dCopy, PinnedHostBuffer};
use crate::weights::evict_page_cache;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Sweet-spot `O_DIRECT` chunk size for PCIe Gen5 ×4 NVMe with 4 workers
/// (`4 × 8 MiB = 32 MiB` active NVMe window -> ~13.2 GB/s measured on PM9E1).
pub(super) const ZERO_COPY_RUN_BYTES: usize = 8 * 1024 * 1024;
/// Number of `8 MiB` pinned slots (`~112 MiB`) for standard checkpoint loads.
pub(super) const ZERO_COPY_RING_SLOTS: usize = 14;
/// Deeper pinned lookahead (`36 × 8 MiB = 288 MiB`) for large lazy routed-group
/// MoE checkpoints (e.g. Qwen3.8-Flash-Next) so all 4 Gen5 NVMe workers stay
/// saturated across `~58 ms` bursts of lazy `29.5 MiB` `cuMemAlloc` calls.
pub(super) const ZERO_COPY_ROUTED_RING_SLOTS: usize = 36;
/// Maximum byte gap between two consecutive tensors coalesced into one `O_DIRECT`
/// read job (e.g. skipped scalar runs in Shards 1-2). Gap bytes are read into
/// the ring slot and ignored when submitting H2D slices.
const ZERO_COPY_MAX_GAP_BYTES: u64 = 64 * 1024;
/// Concurrent `O_DIRECT` reader threads.
pub(super) const ZERO_COPY_READ_WORKERS: usize = 4;
/// Concurrent context-bound workers that pre-allocate non-grouped GPU tensor
/// destinations ahead of the copy thread so `cuMemAlloc` latency overlaps I/O.
pub(super) const ALLOC_AHEAD_WORKERS: usize = 2;
const ALLOC_AHEAD_MAX_LOOKAHEAD_REQUESTS: usize = 128;
const ALLOC_AHEAD_MAX_LOOKAHEAD_BYTES: usize = 2 * 1024 * 1024 * 1024;

const EVENT_TIMEOUT: Duration = Duration::from_secs(30);
const POLL_INTERVAL: Duration = Duration::from_millis(2);

/// One tensor (or `<= 8 MiB` slice of a larger tensor) inside a [`ReadJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct JobSlice {
    pub(super) tensor_idx: usize,
    pub(super) rel_offset_in_run: usize,
    pub(super) tensor_offset: usize,
    pub(super) len: usize,
    pub(super) is_first: bool,
    pub(super) is_last: bool,
}

/// A single `<= 8 MiB` contiguous disk read targeting one shard.
#[derive(Debug)]
pub(super) struct ReadJob {
    pub(super) shard_idx: usize,
    pub(super) file_offset: u64,
    pub(super) run_len: usize,
    pub(super) slices: Vec<JobSlice>,
    pub(super) is_last_in_shard: bool,
}

/// Build `<= ZERO_COPY_RUN_BYTES` coalesced (and chunked, for giant tensors)
/// read jobs for one shard in exact sequential tensor order.
pub(super) fn build_shard_jobs(
    shard_idx: usize,
    tensors_for_reader: &[(usize, u64, usize)],
) -> Result<Vec<ReadJob>> {
    let mut jobs = Vec::new();
    let mut pos = 0usize;
    while pos < tensors_for_reader.len() {
        let (tensor_idx, abs_offset, len) = tensors_for_reader[pos];
        let len_u64 = u64::try_from(len)
            .with_context(|| format!("build_shard_jobs: tensor length {len} overflows u64"))?;
        let tensor_end = abs_offset.checked_add(len_u64).ok_or_else(|| {
            anyhow::anyhow!(
                "build_shard_jobs: tensor #{tensor_idx} range [{abs_offset} + {len_u64}) overflows u64"
            )
        })?;
        if len > ZERO_COPY_RUN_BYTES {
            let mut offset = 0usize;
            while offset < len {
                let chunk_len = (len - offset).min(ZERO_COPY_RUN_BYTES);
                let is_first = offset == 0;
                let is_last = offset + chunk_len == len;
                let off_u64 = u64::try_from(offset)
                    .context("build_shard_jobs: chunk offset overflows u64")?;
                let file_offset = abs_offset.checked_add(off_u64).ok_or_else(|| {
                    anyhow::anyhow!("build_shard_jobs: giant chunk file_offset overflows u64")
                })?;
                jobs.push(ReadJob {
                    shard_idx,
                    file_offset,
                    run_len: chunk_len,
                    slices: vec![JobSlice {
                        tensor_idx,
                        rel_offset_in_run: 0,
                        tensor_offset: offset,
                        len: chunk_len,
                        is_first,
                        is_last,
                    }],
                    is_last_in_shard: false,
                });
                offset += chunk_len;
            }
            pos += 1;
            continue;
        }

        let run_start = abs_offset;
        let mut run_end = tensor_end;
        let mut slices = vec![JobSlice {
            tensor_idx,
            rel_offset_in_run: 0,
            tensor_offset: 0,
            len,
            is_first: true,
            is_last: true,
        }];
        pos += 1;
        while pos < tensors_for_reader.len() {
            let (next_idx, next_off, next_len) = tensors_for_reader[pos];
            if next_len > ZERO_COPY_RUN_BYTES || next_off < run_end {
                break;
            }
            if next_off - run_end > ZERO_COPY_MAX_GAP_BYTES {
                break;
            }
            let Ok(next_len_u64) = u64::try_from(next_len) else {
                break;
            };
            let Some(candidate_end) = next_off.checked_add(next_len_u64) else {
                break;
            };
            if (candidate_end - run_start) > ZERO_COPY_RUN_BYTES as u64 {
                break;
            }
            slices.push(JobSlice {
                tensor_idx: next_idx,
                rel_offset_in_run: (next_off - run_start) as usize,
                tensor_offset: 0,
                len: next_len,
                is_first: true,
                is_last: true,
            });
            run_end = candidate_end;
            pos += 1;
        }
        let run_len = usize::try_from(run_end - run_start)
            .context("build_shard_jobs: coalesced run length overflows usize")?;
        jobs.push(ReadJob {
            shard_idx,
            file_offset: run_start,
            run_len,
            slices,
            is_last_in_shard: false,
        });
    }
    if let Some(last) = jobs.last_mut() {
        last.is_last_in_shard = true;
    }
    Ok(jobs)
}

enum ShardFdState {
    Unopened,
    Open(Arc<OpenedShard>),
    Closed,
}

/// Per-shard file handle opened lazily on first job and closed (with page-cache
/// eviction on the buffered fallback path) as soon as its last job finishes.
pub(super) struct ShardFdSlot {
    path: PathBuf,
    wants_direct: bool,
    remaining_jobs: AtomicUsize,
    state: Mutex<ShardFdState>,
}

struct OpenedShard {
    file: File,
    using_direct: bool,
}

impl Drop for OpenedShard {
    fn drop(&mut self) {
        if !self.using_direct {
            evict_page_cache(&self.file);
        }
    }
}

impl ShardFdSlot {
    pub(super) fn new(path: PathBuf, wants_direct: bool, job_count: usize) -> Self {
        Self {
            path,
            wants_direct,
            remaining_jobs: AtomicUsize::new(job_count),
            state: Mutex::new(ShardFdState::Unopened),
        }
    }

    fn acquire(&self, buffer_is_4k_aligned: bool) -> Result<Arc<OpenedShard>> {
        let mut guard = self.state.lock().expect("shard fd mutex poisoned");
        match &*guard {
            ShardFdState::Open(existing) => return Ok(Arc::clone(existing)),
            ShardFdState::Closed => {
                bail!("shard {} accessed after close", self.path.display())
            }
            ShardFdState::Unopened => {}
        }
        let try_direct = self.wants_direct && buffer_is_4k_aligned;
        let (file, using_direct) = if try_direct {
            match direct_io::open_direct(&self.path) {
                Ok(f) => (f, true),
                Err(e) => {
                    tracing::warn!(
                        "O_DIRECT open failed for {} ({e}); falling back to buffered reads",
                        self.path.display()
                    );
                    (
                        File::open(&self.path)
                            .with_context(|| format!("Failed to open {}", self.path.display()))?,
                        false,
                    )
                }
            }
        } else {
            (
                File::open(&self.path)
                    .with_context(|| format!("Failed to open {}", self.path.display()))?,
                false,
            )
        };
        let opened = Arc::new(OpenedShard { file, using_direct });
        *guard = ShardFdState::Open(Arc::clone(&opened));
        Ok(opened)
    }

    fn finish_job(&self) {
        if self.remaining_jobs.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut guard = self.state.lock().expect("shard fd mutex poisoned");
            *guard = ShardFdState::Closed;
        }
    }
}

#[derive(Debug, Default)]
enum SlotFlight {
    #[default]
    Idle,
    Untracked {
        event: u64,
        destinations: Vec<DevicePtr>,
    },
    Recorded {
        event: u64,
        destinations: Vec<DevicePtr>,
    },
}

/// An in-flight pinned slot with DMA quarantine on drop.
struct InFlightSlot {
    buffer: Option<PinnedHostBuffer>,
    flight: SlotFlight,
}

impl Drop for InFlightSlot {
    fn drop(&mut self) {
        if !matches!(self.flight, SlotFlight::Idle)
            && let Some(buffer) = self.buffer.take()
        {
            // Driver completion is uncertain; retain pinned host memory until
            // process/context teardown so CUDA DMA never writes/reads freed RAM.
            std::mem::forget(buffer);
        }
    }
}

enum PollOutcome {
    Pending,
    Idle,
    Completed {
        event: u64,
        destinations: Vec<DevicePtr>,
    },
}

impl InFlightSlot {
    fn poll_complete(&mut self, gpu: &dyn GpuBackend) -> Result<PollOutcome> {
        let event = match &self.flight {
            SlotFlight::Idle => return Ok(PollOutcome::Idle),
            SlotFlight::Untracked { event, .. } => bail!(
                "zero-copy H2D completion tracking uncertain for event {event:#x}; resources retained"
            ),
            SlotFlight::Recorded { event, .. } => *event,
        };
        if !gpu.poll_event(event)? {
            return Ok(PollOutcome::Pending);
        }
        let destinations = match std::mem::take(&mut self.flight) {
            SlotFlight::Recorded { destinations, .. } => destinations,
            _ => Vec::new(),
        };
        for destination in &destinations {
            gpu.release_h2d_destination(*destination)?;
        }
        Ok(PollOutcome::Completed {
            event,
            destinations,
        })
    }

    fn wait_bounded(
        &mut self,
        gpu: &dyn GpuBackend,
        deadline: Instant,
    ) -> Result<Option<(u64, Vec<DevicePtr>)>> {
        let mut polls = 0u32;
        loop {
            match self.poll_complete(gpu)? {
                PollOutcome::Idle => return Ok(None),
                PollOutcome::Completed {
                    event,
                    destinations,
                } => return Ok(Some((event, destinations))),
                PollOutcome::Pending => {}
            }
            if Instant::now() >= deadline {
                bail!("zero-copy H2D event timed out; source/event/destinations retained");
            }
            polls = polls.saturating_add(1);
            if polls <= 64 {
                std::hint::spin_loop();
            } else if polls <= 256 {
                std::thread::sleep(Duration::from_micros(25));
            } else {
                std::thread::sleep(POLL_INTERVAL);
            }
        }
    }
}

/// Bounded zero-copy submission state owned by the main thread.
pub(super) struct ZeroCopySubmitter<'a> {
    gpu: &'a dyn GpuBackend,
    stream: u64,
    in_flight: VecDeque<InFlightSlot>,
    free_events: Vec<u64>,
    free_dest_vecs: Vec<Vec<DevicePtr>>,
    coalesced_copies: Vec<PlannedCopy>,
    event_timeout: Duration,
    poisoned: bool,
}

/// One validated device copy inside a single `8 MiB` pinned slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlannedCopy {
    pub(super) src_offset: usize,
    pub(super) len: usize,
    pub(super) owning_base: DevicePtr,
    pub(super) view_offset: usize,
}

/// Merge adjacent [`PlannedCopy`] runs targeting the same owning base when both
/// the pinned source range and device destination range are byte-contiguous.
pub(super) fn coalesce_contiguous_copies(copies: &[PlannedCopy], out: &mut Vec<PlannedCopy>) {
    out.clear();
    for &copy in copies {
        if copy.len == 0 {
            continue;
        }
        if let Some(prev) = out.last_mut()
            && prev.owning_base == copy.owning_base
            && prev.src_offset.checked_add(prev.len) == Some(copy.src_offset)
            && prev.view_offset.checked_add(prev.len) == Some(copy.view_offset)
            && let Some(merged_len) = prev.len.checked_add(copy.len)
        {
            prev.len = merged_len;
            continue;
        }
        out.push(copy);
    }
}

impl<'a> ZeroCopySubmitter<'a> {
    pub(super) fn new(gpu: &'a dyn GpuBackend) -> Result<Self> {
        let stream = gpu.default_stream();
        ensure!(
            !gpu.stream_is_capturing(stream),
            "fast weight loading refuses CUDA graph capture"
        );
        Ok(Self {
            gpu,
            stream,
            in_flight: VecDeque::with_capacity(ZERO_COPY_RING_SLOTS),
            free_events: Vec::with_capacity(ZERO_COPY_RING_SLOTS),
            free_dest_vecs: Vec::with_capacity(ZERO_COPY_RING_SLOTS),
            coalesced_copies: Vec::with_capacity(64),
            event_timeout: EVENT_TIMEOUT,
            poisoned: false,
        })
    }

    fn acquire_event(&mut self) -> Result<u64> {
        match self.free_events.pop() {
            Some(event) => Ok(event),
            None => self.gpu.create_event(),
        }
    }

    fn recycle_completed(&mut self, completed: Option<(u64, Vec<DevicePtr>)>) {
        if let Some((event, mut destinations)) = completed {
            self.free_events.push(event);
            destinations.clear();
            self.free_dest_vecs.push(destinations);
        }
    }

    /// Reclaim any completed slots without blocking and return their buffers.
    pub(super) fn reclaim_ready(&mut self, out: &mut Vec<PinnedHostBuffer>) -> Result<()> {
        while let Some(front) = self.in_flight.front_mut() {
            let completed = match front.poll_complete(self.gpu)? {
                PollOutcome::Pending => break,
                PollOutcome::Idle => None,
                PollOutcome::Completed {
                    event,
                    destinations,
                } => Some((event, destinations)),
            };
            self.recycle_completed(completed);
            if let Some(mut done) = self.in_flight.pop_front()
                && let Some(buf) = done.buffer.take()
            {
                out.push(buf);
            }
        }
        Ok(())
    }

    /// Wait for the oldest in-flight slot to complete and return its buffer.
    pub(super) fn wait_oldest(&mut self) -> Result<Option<PinnedHostBuffer>> {
        let Some(mut front) = self.in_flight.pop_front() else {
            return Ok(None);
        };
        let deadline = Instant::now() + self.event_timeout;
        let completed = match front.wait_bounded(self.gpu, deadline) {
            Ok(completed) => completed,
            Err(err) => {
                self.poisoned = true;
                // Keep `front` quarantined on drop.
                drop(front);
                return Err(err);
            }
        };
        self.recycle_completed(completed);
        Ok(front.buffer.take())
    }

    /// Submit all device copies belonging to one `PinnedHostBuffer` under a
    /// single CUDA event. If `copies` is empty, returns the buffer immediately.
    pub(super) fn submit_batch(
        &mut self,
        buf: PinnedHostBuffer,
        copies: &[PlannedCopy],
    ) -> Result<Option<PinnedHostBuffer>> {
        ensure!(
            !self.poisoned,
            "zero-copy H2D submitter is poisoned; no retry is safe"
        );
        if copies.is_empty() {
            return Ok(Some(buf));
        }

        // Validate every source and destination range before submitting any prefix.
        for copy in copies {
            let src_end = copy
                .src_offset
                .checked_add(copy.len)
                .ok_or_else(|| anyhow::anyhow!("zero-copy source range overflow"))?;
            ensure!(
                src_end <= buf.len(),
                "zero-copy source range {src_end} exceeds pinned slot {}",
                buf.len()
            );
            let dst_end = copy
                .view_offset
                .checked_add(copy.len)
                .ok_or_else(|| anyhow::anyhow!("zero-copy destination range overflow"))?;
            copy.owning_base
                .0
                .checked_add(u64::try_from(dst_end)?)
                .ok_or_else(|| anyhow::anyhow!("zero-copy destination address overflow"))?;
        }

        coalesce_contiguous_copies(copies, &mut self.coalesced_copies);
        if self.coalesced_copies.is_empty() {
            return Ok(Some(buf));
        }

        self.poisoned = true;
        let event = self.acquire_event()?;
        let mut destinations = self.free_dest_vecs.pop().unwrap_or_default();
        destinations.clear();
        destinations.reserve(self.coalesced_copies.len());
        let mut slot = InFlightSlot {
            buffer: Some(buf),
            flight: SlotFlight::Untracked {
                event,
                destinations,
            },
        };
        let mut submitted_any = false;
        let result: Result<()> = (|| {
            let mut batch = Vec::with_capacity(self.coalesced_copies.len());
            for &copy in &self.coalesced_copies {
                let chunk_dst = DevicePtr(
                    copy.owning_base
                        .0
                        .checked_add(u64::try_from(copy.view_offset)?)
                        .ok_or_else(|| anyhow::anyhow!("zero-copy destination overflow"))?,
                );
                self.gpu
                    .retain_h2d_destination(copy.owning_base, copy.view_offset, copy.len)?;
                if let SlotFlight::Untracked { destinations, .. } = &mut slot.flight {
                    destinations.push(copy.owning_base);
                }
                let pinned = slot
                    .buffer
                    .as_ref()
                    .expect("live slot owns its pinned buffer")
                    .pinned_slice_range(copy.src_offset, copy.len)?;
                batch.push(PinnedH2dCopy {
                    src: pinned,
                    dst: chunk_dst,
                });
            }
            if !batch.is_empty() {
                submitted_any = true;
                // SAFETY: (1) `retain_h2d_destination` and `SlotFlight::Untracked`
                // precede submission so `owning_base` cannot be freed while DMA
                // runs; (2) every `PinnedHostSlice` borrows `slot.buffer`, which
                // stays alive until `poll_complete` observes positive event
                // completion, and `InFlightSlot::drop` calls
                // `std::mem::forget(buffer)` on any error, timeout, or unwind
                // while `flight != Idle`.
                unsafe {
                    self.gpu.copy_h2d_pinned_batch_async(&batch, self.stream)?;
                }
                self.gpu.record_event(event, self.stream)?;
                let destinations = match std::mem::take(&mut slot.flight) {
                    SlotFlight::Untracked { destinations, .. } => destinations,
                    _ => Vec::new(),
                };
                slot.flight = SlotFlight::Recorded {
                    event,
                    destinations,
                };
            }
            Ok(())
        })();

        match result {
            Ok(()) if submitted_any => {
                self.in_flight.push_back(slot);
                self.poisoned = false;
                Ok(None)
            }
            Ok(()) => {
                slot.flight = SlotFlight::Idle;
                self.free_events.push(event);
                self.poisoned = false;
                Ok(slot.buffer.take())
            }
            Err(err) => {
                if !submitted_any {
                    // No DMA was ever queued; release any retained leases? None
                    // can exist because retain happens immediately before submit
                    // and only the first retain could have failed here.
                    let empty = matches!(
                        &slot.flight,
                        SlotFlight::Untracked { destinations, .. } if destinations.is_empty()
                    );
                    if empty {
                        slot.flight = SlotFlight::Idle;
                        let _ = self.gpu.destroy_event(event);
                    }
                }
                drop(slot);
                Err(err)
            }
        }
    }

    /// Drain all remaining in-flight slots with one shared bounded deadline.
    pub(super) fn drain(&mut self) -> Result<()> {
        let was_poisoned = self.poisoned;
        self.poisoned = true;
        let deadline = Instant::now() + self.event_timeout;
        let mut first_error = None;
        while let Some(mut slot) = self.in_flight.pop_front() {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                slot.wait_bounded(self.gpu, deadline)
            }))
            .unwrap_or_else(|_| {
                Err(anyhow::anyhow!(
                    "backend panicked while draining zero-copy pinned H2D"
                ))
            });
            match result {
                Ok(completed) => self.recycle_completed(completed),
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_error {
            return Err(err);
        }
        self.poisoned = was_poisoned;
        Ok(())
    }
}

impl Drop for ZeroCopySubmitter<'_> {
    fn drop(&mut self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.drain()));
        for event in self.free_events.drain(..) {
            let _ = self.gpu.destroy_event(event);
        }
    }
}

struct RingPoolState {
    free_slots: VecDeque<PinnedHostBuffer>,
    ready: BTreeMap<usize, (PinnedHostBuffer, usize)>,
    next_job: usize,
    next_deliver: usize,
    first_error: Option<anyhow::Error>,
    cancelled: bool,
}

pub(super) struct ZeroCopyReaderPool {
    state: Mutex<RingPoolState>,
    max_lookahead: usize,
    can_read: Condvar,
    has_ready: Condvar,
}

impl ZeroCopyReaderPool {
    pub(super) fn new(slots: Vec<PinnedHostBuffer>, max_lookahead: usize) -> Self {
        let max_lookahead = max_lookahead.max(slots.len()).max(1);
        Self {
            state: Mutex::new(RingPoolState {
                free_slots: slots.into(),
                ready: BTreeMap::new(),
                next_job: 0,
                next_deliver: 0,
                first_error: None,
                cancelled: false,
            }),
            max_lookahead,
            can_read: Condvar::new(),
            has_ready: Condvar::new(),
        }
    }

    /// Record a worker panic so `take_ready` wakes immediately instead of
    /// hanging inside `thread::scope`.
    pub(super) fn record_worker_panic(&self, label: &str) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.first_error.is_none() {
            guard.first_error = Some(anyhow::anyhow!("{label} panicked unexpectedly"));
        }
        guard.cancelled = true;
        self.can_read.notify_all();
        self.has_ready.notify_all();
    }

    pub(super) fn cancel(&self) {
        let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
        guard.cancelled = true;
        self.can_read.notify_all();
        self.has_ready.notify_all();
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.state
            .lock()
            .expect("zero-copy pool mutex poisoned")
            .cancelled
    }

    pub(super) fn record_error(&self, err: anyhow::Error) {
        let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
        if guard.first_error.is_none() {
            guard.first_error = Some(err);
        }
        guard.cancelled = true;
        self.can_read.notify_all();
        self.has_ready.notify_all();
    }

    pub(super) fn return_buffers(&self, buffers: &mut Vec<PinnedHostBuffer>) {
        if buffers.is_empty() {
            return;
        }
        let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
        for buf in buffers.drain(..) {
            guard.free_slots.push_back(buf);
        }
        self.can_read.notify_all();
    }

    pub(super) fn return_one(&self, buf: PinnedHostBuffer) {
        let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
        guard.free_slots.push_back(buf);
        self.can_read.notify_one();
    }

    pub(super) fn worker_loop(&self, jobs: &[ReadJob], shards: &[ShardFdSlot]) {
        use std::os::unix::io::AsRawFd;
        struct PanicGuard<'a>(&'a ZeroCopyReaderPool);
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.record_worker_panic("zero-copy reader worker");
                }
            }
        }
        let _panic_guard = PanicGuard(self);
        loop {
            let (job_idx, mut buf) = {
                let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
                loop {
                    if guard.cancelled || guard.next_job >= jobs.len() {
                        return;
                    }
                    let lookahead = guard.next_job.saturating_sub(guard.next_deliver);
                    if lookahead < self.max_lookahead
                        && let Some(buf) = guard.free_slots.pop_front()
                    {
                        let idx = guard.next_job;
                        guard.next_job += 1;
                        break (idx, buf);
                    }
                    guard = self
                        .can_read
                        .wait(guard)
                        .expect("zero-copy pool condvar poisoned");
                }
            };

            let job = &jobs[job_idx];
            let shard = &shards[job.shard_idx];
            let aligned = (buf.as_ptr() as usize).is_multiple_of(O_DIRECT_ALIGN);
            let read_res = shard.acquire(aligned).and_then(|opened| {
                let slice_off = direct_io::read_into_slice(
                    opened.file.as_raw_fd(),
                    job.file_offset,
                    job.run_len,
                    opened.using_direct,
                    buf.as_mut_slice(),
                )?;
                Ok(slice_off)
            });
            shard.finish_job();

            let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
            match read_res {
                Ok(slice_off) => {
                    guard.ready.insert(job_idx, (buf, slice_off));
                }
                Err(err) => {
                    guard.free_slots.push_back(buf);
                    if guard.first_error.is_none() {
                        guard.first_error = Some(err);
                    }
                    guard.cancelled = true;
                    self.can_read.notify_all();
                }
            }
            self.has_ready.notify_one();
        }
    }

    /// Fetch the completed `(PinnedHostBuffer, slice_off)` for `job_idx`,
    /// reclaiming GPU slots whenever needed so workers can never starve.
    pub(super) fn take_ready(
        &self,
        job_idx: usize,
        submitter: &mut ZeroCopySubmitter<'_>,
        reclaimed: &mut Vec<PinnedHostBuffer>,
    ) -> Result<(PinnedHostBuffer, usize)> {
        loop {
            submitter.reclaim_ready(reclaimed)?;
            if !reclaimed.is_empty() {
                self.return_buffers(reclaimed);
            }
            let wait_for_gpu = {
                let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
                if let Some(err) = guard.first_error.take() {
                    return Err(err);
                }
                if let Some(item) = guard.ready.remove(&job_idx) {
                    guard.next_deliver = job_idx + 1;
                    if !guard.free_slots.is_empty() {
                        self.can_read.notify_all();
                    }
                    return Ok(item);
                }
                if guard.cancelled {
                    bail!("zero-copy reader pool cancelled before job #{job_idx}");
                }
                // If no worker has claimed `job_idx` yet, no free slots exist,
                // and at least one slot is currently in flight on GPU, reclaim
                // the oldest GPU slot so a reader worker can proceed immediately.
                if guard.next_job <= job_idx
                    && guard.free_slots.is_empty()
                    && !submitter.in_flight.is_empty()
                {
                    true
                } else {
                    let _guard = self
                        .has_ready
                        .wait_timeout(guard, Duration::from_millis(2))
                        .expect("zero-copy pool condvar poisoned");
                    false
                }
            };
            if wait_for_gpu && let Some(buf) = submitter.wait_oldest()? {
                self.return_one(buf);
            }
        }
    }
}

pub(super) struct CancelPoolOnDrop<'a>(pub(super) &'a ZeroCopyReaderPool);

impl Drop for CancelPoolOnDrop<'_> {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Allocate the initial seed pinned slots and return `(seed, remaining, slot_bytes)`
/// so reader workers can start immediately while remaining slots grow in parallel.
pub(super) fn allocate_pinned_ring_seed(
    gpu: &dyn GpuBackend,
    job_count: usize,
    max_run_bytes: usize,
    max_slots: usize,
) -> Result<(Vec<PinnedHostBuffer>, usize, usize)> {
    let slot_count = job_count.clamp(1, max_slots.max(1));
    let slot_bytes = max_run_bytes
        .min(ZERO_COPY_RUN_BYTES)
        .checked_add(2 * O_DIRECT_ALIGN)
        .ok_or_else(|| anyhow::anyhow!("zero-copy pinned slot size overflow"))?;
    let seed_count = slot_count.min(ZERO_COPY_READ_WORKERS);
    let mut slots = Vec::with_capacity(seed_count);
    for _ in 0..seed_count {
        slots.push(gpu.alloc_host_pinned(slot_bytes)?);
    }
    tracing::info!(
        target: "atlas_weight_allocation_audit",
        slot_count,
        seed_count,
        slot_bytes,
        requested_pool_bytes = slot_count * slot_bytes,
        "FAST_WEIGHT_ZEROCOPY_PINNED_RING"
    );
    Ok((slots, slot_count - seed_count, slot_bytes))
}

/// One non-grouped device allocation scheduled in copy order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct AllocRequest {
    pub(super) shard_idx: usize,
    pub(super) tensor_idx: usize,
    pub(super) bytes: usize,
}

/// Pre-allocated destination returned by [`AllocAheadPool`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PrefetchedAlloc {
    pub(super) ptr: DevicePtr,
    pub(super) managed: bool,
}

struct AllocAheadState {
    results: Vec<Option<Result<PrefetchedAlloc>>>,
    next_claim: usize,
    next_take: usize,
    claimed_bytes: usize,
    taken_bytes: usize,
    cancelled: bool,
}

/// Bounded lookahead device-allocation pool that overlaps `cuMemAlloc` with
/// `O_DIRECT` disk reads and H2D DMAs while preserving exact copy-order fallback
/// and cleanup on error.
pub(super) struct AllocAheadPool {
    requests: Vec<AllocRequest>,
    state: Mutex<AllocAheadState>,
    can_alloc: Condvar,
    has_ready: Condvar,
}

impl AllocAheadPool {
    pub(super) fn new(requests: Vec<AllocRequest>) -> Self {
        let mut results = Vec::with_capacity(requests.len());
        results.resize_with(requests.len(), || None);
        Self {
            requests,
            state: Mutex::new(AllocAheadState {
                results,
                next_claim: 0,
                next_take: 0,
                claimed_bytes: 0,
                taken_bytes: 0,
                cancelled: false,
            }),
            can_alloc: Condvar::new(),
            has_ready: Condvar::new(),
        }
    }

    pub(super) fn worker_count(&self) -> usize {
        self.requests.len().min(ALLOC_AHEAD_WORKERS)
    }

    pub(super) fn cancel(&self) {
        let mut guard = self.state.lock().expect("alloc-ahead mutex poisoned");
        guard.cancelled = true;
        self.can_alloc.notify_all();
        self.has_ready.notify_all();
    }

    pub(super) fn worker_loop(&self, gpu: &dyn GpuBackend) {
        struct WorkerPanicGuard<'a>(&'a AllocAheadPool);
        impl Drop for WorkerPanicGuard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let mut guard = self
                        .0
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.cancelled = true;
                    self.0.can_alloc.notify_all();
                    self.0.has_ready.notify_all();
                }
            }
        }
        struct ClaimGuard<'a> {
            pool: &'a AllocAheadPool,
            idx: usize,
            completed: bool,
        }
        impl Drop for ClaimGuard<'_> {
            fn drop(&mut self) {
                if !self.completed {
                    let mut guard = self
                        .pool
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if guard.results[self.idx].is_none() {
                        guard.results[self.idx] = Some(Err(anyhow::anyhow!(
                            "alloc-ahead worker unwound while allocating request {}",
                            self.idx
                        )));
                    }
                    guard.cancelled = true;
                    self.pool.can_alloc.notify_all();
                    self.pool.has_ready.notify_all();
                }
            }
        }
        let _worker_panic_guard = WorkerPanicGuard(self);
        let bound = gpu.bind_to_thread();
        loop {
            let (idx, bytes) = {
                let mut guard = self.state.lock().expect("alloc-ahead mutex poisoned");
                loop {
                    if guard.cancelled || guard.next_claim >= self.requests.len() {
                        return;
                    }
                    let idx = guard.next_claim;
                    let in_flight_reqs = idx.saturating_sub(guard.next_take);
                    let in_flight_bytes = guard.claimed_bytes.saturating_sub(guard.taken_bytes);
                    if in_flight_reqs == 0
                        || (in_flight_reqs < ALLOC_AHEAD_MAX_LOOKAHEAD_REQUESTS
                            && in_flight_bytes < ALLOC_AHEAD_MAX_LOOKAHEAD_BYTES)
                    {
                        let bytes = self.requests[idx].bytes;
                        guard.next_claim = idx + 1;
                        guard.claimed_bytes = guard.claimed_bytes.saturating_add(bytes);
                        break (idx, bytes);
                    }
                    guard = self
                        .can_alloc
                        .wait(guard)
                        .expect("alloc-ahead condvar poisoned");
                }
            };
            let mut claim_guard = ClaimGuard {
                pool: self,
                idx,
                completed: false,
            };

            let result = match &bound {
                Ok(()) => match gpu.alloc(bytes) {
                    Ok(ptr) => Ok(PrefetchedAlloc {
                        ptr,
                        managed: false,
                    }),
                    Err(_) => gpu
                        .alloc_managed(bytes)
                        .map(|ptr| PrefetchedAlloc { ptr, managed: true }),
                },
                Err(error) => Err(anyhow::anyhow!(
                    "alloc-ahead worker could not bind backend context: {error:#}"
                )),
            };

            let mut guard = self.state.lock().expect("alloc-ahead mutex poisoned");
            let failed = result.is_err();
            guard.results[idx] = Some(result);
            claim_guard.completed = true;
            if failed {
                guard.cancelled = true;
                self.can_alloc.notify_all();
            }
            self.has_ready.notify_all();
            if failed {
                return;
            }
        }
    }

    pub(super) fn take_if_scheduled(
        &self,
        shard_idx: usize,
        tensor_idx: usize,
    ) -> Result<Option<PrefetchedAlloc>> {
        if self.requests.is_empty() {
            return Ok(None);
        }
        self.take(shard_idx, tensor_idx).map(Some)
    }

    pub(super) fn take(&self, shard_idx: usize, tensor_idx: usize) -> Result<PrefetchedAlloc> {
        let mut guard = self.state.lock().expect("alloc-ahead mutex poisoned");
        let idx = guard.next_take;
        let request = self
            .requests
            .get(idx)
            .context("alloc-ahead schedule exhausted before copy order")?;
        ensure!(
            request.shard_idx == shard_idx && request.tensor_idx == tensor_idx,
            "alloc-ahead schedule diverged from copy order at request {idx}"
        );
        let req_bytes = request.bytes;
        loop {
            if let Some(res) = guard.results[idx].take() {
                guard.next_take = idx + 1;
                guard.taken_bytes = guard.taken_bytes.saturating_add(req_bytes);
                self.can_alloc.notify_all();
                return res;
            }
            ensure!(
                !(guard.cancelled && idx >= guard.next_claim),
                "alloc-ahead cancelled before request {idx}"
            );
            guard = self
                .has_ready
                .wait(guard)
                .expect("alloc-ahead condvar poisoned");
        }
    }

    /// Free any pre-allocated destinations never consumed by the copy thread
    /// (called after workers have joined on a failed load).
    pub(super) fn release_unconsumed(&self, gpu: &dyn GpuBackend) -> usize {
        let mut guard = self.state.lock().expect("alloc-ahead mutex poisoned");
        let mut freed = 0usize;
        for slot in &mut guard.results {
            if let Some(Ok(prefetched)) = slot.take() {
                match gpu.free(prefetched.ptr) {
                    Ok(()) => freed += 1,
                    Err(error) => tracing::warn!(
                        "failed to free unconsumed alloc-ahead destination {}: {error:#}",
                        prefetched.ptr
                    ),
                }
            }
        }
        freed
    }
}

pub(super) struct CancelAllocAheadOnDrop<'a>(pub(super) &'a AllocAheadPool);

impl Drop for CancelAllocAheadOnDrop<'_> {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::mock::MockGpuBackend;

    #[test]
    fn build_shard_jobs_coalesces_small_and_chunks_giant_tensors() {
        let giant = ZERO_COPY_RUN_BYTES * 2 + 123;
        let tensors = vec![
            (0, 100u64, 1024usize),
            (1, 1124, 2048),
            (2, 3172, giant),
            (3, 3172 + giant as u64, 512),
        ];
        let jobs = build_shard_jobs(7, &tensors).unwrap();
        assert_eq!(jobs.len(), 5);
        // Job 0 coalesces tensors 0 and 1.
        assert_eq!(jobs[0].slices.len(), 2);
        assert_eq!(jobs[0].run_len, 3072);
        assert!(!jobs[0].is_last_in_shard);
        // Jobs 1..=3 split the giant tensor into 3 chunks <= 8 MiB.
        assert!(jobs[1].slices[0].is_first && !jobs[1].slices[0].is_last);
        assert_eq!(jobs[1].run_len, ZERO_COPY_RUN_BYTES);
        assert!(!jobs[2].slices[0].is_first && !jobs[2].slices[0].is_last);
        assert_eq!(jobs[2].run_len, ZERO_COPY_RUN_BYTES);
        assert!(!jobs[3].slices[0].is_first && jobs[3].slices[0].is_last);
        assert_eq!(jobs[3].run_len, 123);
        assert_eq!(jobs[3].slices[0].tensor_offset, ZERO_COPY_RUN_BYTES * 2);
        // Job 4 is the trailing small tensor, marked last in shard.
        assert_eq!(jobs[4].slices[0].tensor_idx, 3);
        assert!(jobs[4].is_last_in_shard);
    }

    #[test]
    fn submitter_copies_multiple_disjoint_slices_under_one_event() -> Result<()> {
        let gpu = MockGpuBackend::new();
        let mut buf = gpu.alloc_host_pinned(64)?;
        for (i, b) in buf.as_mut_slice().iter_mut().enumerate() {
            *b = i as u8;
        }
        let dst_a = gpu.alloc(16)?;
        let dst_b = gpu.alloc(24)?;
        let mut submitter = ZeroCopySubmitter::new(&gpu)?;
        let returned = submitter.submit_batch(
            buf,
            &[
                PlannedCopy {
                    src_offset: 4,
                    len: 16,
                    owning_base: dst_a,
                    view_offset: 0,
                },
                PlannedCopy {
                    src_offset: 32,
                    len: 20,
                    owning_base: dst_b,
                    view_offset: 4,
                },
            ],
        )?;
        assert!(returned.is_none());
        submitter.drain()?;
        assert_eq!(
            gpu.read_alloc(dst_a).unwrap(),
            (4u8..20u8).collect::<Vec<_>>()
        );
        let b_bytes = gpu.read_alloc(dst_b).unwrap();
        assert_eq!(&b_bytes[0..4], &[0, 0, 0, 0]);
        assert_eq!(&b_bytes[4..24], &(32u8..52u8).collect::<Vec<_>>()[..]);
        Ok(())
    }

    #[test]
    fn build_shard_jobs_coalesces_small_gaps_without_copying_gap_bytes() {
        let tensors = vec![(0, 100u64, 512usize), (1, 100 + 512 + 4096, 1024usize)];
        let jobs = build_shard_jobs(0, &tensors).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].file_offset, 100);
        assert_eq!(jobs[0].run_len, 512 + 4096 + 1024);
        assert_eq!(jobs[0].slices.len(), 2);
        assert_eq!(jobs[0].slices[0].rel_offset_in_run, 0);
        assert_eq!(jobs[0].slices[1].rel_offset_in_run, 512 + 4096);
    }

    #[test]
    fn alloc_ahead_delivers_in_order_and_releases_unconsumed() -> Result<()> {
        let gpu = MockGpuBackend::new();
        let reqs = vec![
            AllocRequest {
                shard_idx: 0,
                tensor_idx: 0,
                bytes: 64,
            },
            AllocRequest {
                shard_idx: 0,
                tensor_idx: 1,
                bytes: 128,
            },
            AllocRequest {
                shard_idx: 1,
                tensor_idx: 0,
                bytes: 256,
            },
        ];
        let pool = AllocAheadPool::new(reqs);
        std::thread::scope(|scope| {
            scope.spawn(|| pool.worker_loop(&gpu));
            let first = pool.take(0, 0).expect("take first");
            assert!(!first.managed);
            assert_eq!(gpu.read_alloc(first.ptr).unwrap().len(), 64);
            // Wait deterministically for the worker to pre-allocate the
            // remaining two requests before cancelling so no thread-start race
            // can leave them unallocated.
            {
                let mut guard = pool.state.lock().expect("alloc-ahead mutex poisoned");
                while guard.results[1].is_none() || guard.results[2].is_none() {
                    guard = pool
                        .has_ready
                        .wait(guard)
                        .expect("alloc-ahead condvar poisoned");
                }
            }
            pool.cancel();
        });
        let released = pool.release_unconsumed(&gpu);
        assert_eq!(released, 2);
        Ok(())
    }

    #[test]
    fn coalesce_contiguous_copies_merges_adjacent_same_base_ranges() {
        let a = DevicePtr(0x1000);
        let b = DevicePtr(0x2000);
        let input = [
            PlannedCopy {
                src_offset: 0,
                len: 64,
                owning_base: a,
                view_offset: 256,
            },
            PlannedCopy {
                src_offset: 64,
                len: 0,
                owning_base: a,
                view_offset: 320,
            },
            PlannedCopy {
                src_offset: 64,
                len: 128,
                owning_base: a,
                view_offset: 320,
            },
            // Contiguous in src, different base -> must not merge.
            PlannedCopy {
                src_offset: 192,
                len: 64,
                owning_base: b,
                view_offset: 256,
            },
            // Same base, non-contiguous view_offset -> must not merge.
            PlannedCopy {
                src_offset: 256,
                len: 64,
                owning_base: b,
                view_offset: 512,
            },
        ];
        let mut out = Vec::new();
        coalesce_contiguous_copies(&input, &mut out);
        assert_eq!(
            out,
            vec![
                PlannedCopy {
                    src_offset: 0,
                    len: 192,
                    owning_base: a,
                    view_offset: 256,
                },
                PlannedCopy {
                    src_offset: 192,
                    len: 64,
                    owning_base: b,
                    view_offset: 256,
                },
                PlannedCopy {
                    src_offset: 256,
                    len: 64,
                    owning_base: b,
                    view_offset: 512,
                },
            ]
        );
    }

    #[test]
    fn build_shard_jobs_rejects_u64_offset_wrap_and_truncation() {
        // Z3 witness 1: giant tensor whose offset + len wraps u64.
        let giant_wrap = vec![(0usize, u64::MAX - 1024, ZERO_COPY_RUN_BYTES + 2048)];
        assert!(build_shard_jobs(0, &giant_wrap).is_err());

        // Z3 witness 2: normal tensor whose run_start + len overflows u64.
        let small_wrap = vec![(0usize, u64::MAX - 2, 1000)];
        assert!(build_shard_jobs(0, &small_wrap).is_err());
    }

    #[test]
    fn reader_pool_respects_total_desired_lookahead_beyond_seed_slots() {
        let gpu = MockGpuBackend::new();
        let seed = vec![gpu.alloc_host_pinned(64).unwrap()];
        let pool = ZeroCopyReaderPool::new(seed, 16);
        assert_eq!(pool.max_lookahead, 16);
    }
}
