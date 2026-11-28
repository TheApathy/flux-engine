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
use crate::gpu::{DevicePtr, GpuBackend, PinnedHostBuffer};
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
/// Concurrent `O_DIRECT` reader threads.
pub(super) const ZERO_COPY_READ_WORKERS: usize = 4;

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
) -> Vec<ReadJob> {
    let mut jobs = Vec::new();
    let mut pos = 0usize;
    while pos < tensors_for_reader.len() {
        let (tensor_idx, abs_offset, len) = tensors_for_reader[pos];
        if len > ZERO_COPY_RUN_BYTES {
            let mut offset = 0usize;
            while offset < len {
                let chunk_len = (len - offset).min(ZERO_COPY_RUN_BYTES);
                let is_first = offset == 0;
                let is_last = offset + chunk_len == len;
                jobs.push(ReadJob {
                    shard_idx,
                    file_offset: abs_offset + offset as u64,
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
        let mut run_end = run_start.saturating_add(len as u64);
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
            if next_len > ZERO_COPY_RUN_BYTES {
                break;
            }
            let Some(candidate_end) = run_end.checked_add(next_len as u64) else {
                break;
            };
            if next_off != run_end || (candidate_end - run_start) > ZERO_COPY_RUN_BYTES as u64 {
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
        jobs.push(ReadJob {
            shard_idx,
            file_offset: run_start,
            run_len: (run_end - run_start) as usize,
            slices,
            is_last_in_shard: false,
        });
    }
    if let Some(last) = jobs.last_mut() {
        last.is_last_in_shard = true;
    }
    jobs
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

impl InFlightSlot {
    fn poll_complete(&mut self, gpu: &dyn GpuBackend) -> Result<bool> {
        let event = match &self.flight {
            SlotFlight::Idle => return Ok(true),
            SlotFlight::Untracked { event, .. } => bail!(
                "zero-copy H2D completion tracking uncertain for event {event:#x}; resources retained"
            ),
            SlotFlight::Recorded { event, .. } => *event,
        };
        if !gpu.poll_event(event)? {
            return Ok(false);
        }
        let destinations = match std::mem::take(&mut self.flight) {
            SlotFlight::Recorded { destinations, .. } => destinations,
            _ => Vec::new(),
        };
        for destination in destinations {
            gpu.release_h2d_destination(destination)?;
        }
        gpu.destroy_event(event)?;
        Ok(true)
    }

    fn wait_bounded(&mut self, gpu: &dyn GpuBackend, deadline: Instant) -> Result<()> {
        let mut polls = 0u32;
        loop {
            if self.poll_complete(gpu)? {
                return Ok(());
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
    event_timeout: Duration,
    poisoned: bool,
}

/// One validated device copy inside a single `8 MiB` pinned slot.
pub(super) struct PlannedCopy {
    pub(super) src_offset: usize,
    pub(super) len: usize,
    pub(super) owning_base: DevicePtr,
    pub(super) view_offset: usize,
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
            event_timeout: EVENT_TIMEOUT,
            poisoned: false,
        })
    }

    /// Reclaim any completed slots without blocking and return their buffers.
    pub(super) fn reclaim_ready(&mut self, out: &mut Vec<PinnedHostBuffer>) -> Result<()> {
        while let Some(front) = self.in_flight.front_mut() {
            if !front.poll_complete(self.gpu)? {
                break;
            }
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
        if let Err(err) = front.wait_bounded(self.gpu, deadline) {
            self.poisoned = true;
            // Keep `front` quarantined on drop.
            drop(front);
            return Err(err);
        }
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

        self.poisoned = true;
        let event = self.gpu.create_event()?;
        let mut slot = InFlightSlot {
            buffer: Some(buf),
            flight: SlotFlight::Untracked {
                event,
                destinations: Vec::with_capacity(copies.len()),
            },
        };
        let mut submitted_any = false;
        let result: Result<()> = (|| {
            for copy in copies {
                if copy.len == 0 {
                    continue;
                }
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
                submitted_any = true;
                // SAFETY: (1) `retain_h2d_destination` and `SlotFlight::Untracked`
                // precede submission so `owning_base` cannot be freed while DMA
                // runs; (2) `pinned` borrows `slot.buffer`, which stays alive
                // until `poll_complete` observes positive event completion, and
                // `InFlightSlot::drop` calls `std::mem::forget(buffer)` on any
                // error, timeout, or unwind while `flight != Idle`.
                unsafe {
                    self.gpu
                        .copy_h2d_pinned_async(pinned, chunk_dst, self.stream)?;
                }
            }
            if submitted_any {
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
                let _ = self.gpu.destroy_event(event);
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
            if let Err(err) = result
                && first_error.is_none()
            {
                first_error = Some(err);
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
    pub(super) fn new(slots: Vec<PinnedHostBuffer>) -> Self {
        let max_lookahead = slots.len().max(1);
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

    pub(super) fn cancel(&self) {
        let mut guard = self.state.lock().expect("zero-copy pool mutex poisoned");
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
                    self.can_read.notify_all();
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

/// Allocate the bounded pinned ring once for the entire checkpoint load.
pub(super) fn allocate_pinned_ring(
    gpu: &dyn GpuBackend,
    job_count: usize,
    max_run_bytes: usize,
    max_slots: usize,
) -> Result<Vec<PinnedHostBuffer>> {
    let slot_count = job_count.clamp(1, max_slots.max(1));
    let slot_bytes = max_run_bytes
        .min(ZERO_COPY_RUN_BYTES)
        .checked_add(2 * O_DIRECT_ALIGN)
        .ok_or_else(|| anyhow::anyhow!("zero-copy pinned slot size overflow"))?;
    let mut slots = Vec::with_capacity(slot_count);
    for _ in 0..slot_count {
        slots.push(gpu.alloc_host_pinned(slot_bytes)?);
    }
    tracing::info!(
        target: "atlas_weight_allocation_audit",
        slot_count,
        slot_bytes,
        requested_pool_bytes = slot_count * slot_bytes,
        "FAST_WEIGHT_ZEROCOPY_PINNED_RING"
    );
    Ok(slots)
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
        let jobs = build_shard_jobs(7, &tensors);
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
}
