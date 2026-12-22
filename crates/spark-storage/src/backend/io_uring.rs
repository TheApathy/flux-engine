// SPDX-License-Identifier: AGPL-3.0-only
//
// Production storage backend: `io_uring` (IORING_SETUP_SQPOLL +
// IORING_REGISTER_BUFFERS) + per-buffer `CudaEvent` for safe reuse across
// async H→D DMAs. Per-buffer events let us keep QD≥8 in flight without the
// per-op `cuStreamSynchronize` that throttled the POSIX backend to QD=1.

use anyhow::{Context, Result, bail};
use io_uring::{IoUring, opcode, types};
use std::os::fd::RawFd;

use super::{ReadRequest, StorageBackend};
use crate::cuda_min::{CudaEvent, PinnedBuffer, copy_h_to_d_pinned_async, stream_sync};
use crate::group::GroupKey;
use crate::layout::Layout;

pub struct IoUringBackend {
    // Field drop order is safety-critical (Rust drops in declaration order):
    // 1. `ring` must close BEFORE `buffers` (registered via IORING_REGISTER_BUFFERS)
    //    and `layout` (owning the open file descriptors referenced by SQEs).
    // 2. `pending` holds CUDA events drained in `Drop::drop` before `buffers`
    //    are freed via `cuMemFreeHost`.
    // 3. `buffers` and `layout` drop last, after both kernel I/O and GPU DMA cease.
    ring: IoUring,
    pending: Vec<Option<PendingTransfer>>, // transfer per buffer, None = idle
    buffers: Vec<PinnedBuffer>,
    layout: Layout,
    qd: usize,
    in_flight_sqes: usize,
    poisoned: bool,
}

struct PendingTransfer {
    event: Option<CudaEvent>,
    stream: u64,
}

impl PendingTransfer {
    fn wait(&self) -> Result<()> {
        match &self.event {
            Some(event) => event.sync().or_else(|_| stream_sync(self.stream)),
            None => stream_sync(self.stream),
        }
    }
}

impl IoUringBackend {
    pub fn new(layout: Layout, qd: usize) -> Result<Self> {
        if qd == 0 || qd > u16::MAX as usize {
            bail!("queue depth must be in 1..={}", u16::MAX);
        }
        // SQPOLL: kernel polls SQ; idle 2s before parking.
        let ring = IoUring::builder()
            .setup_sqpoll(2_000)
            .build(qd as u32)
            .context("io_uring build")?;

        let group_bytes = layout.group_bytes() as usize;
        let mut buffers = Vec::with_capacity(qd);
        for _ in 0..qd {
            buffers.push(PinnedBuffer::new(group_bytes)?);
        }
        // Register the pinned host buffers with io_uring for zero-copy
        // direct-IO. After this, ReadFixed at index `i` lands in `buffers[i]`.
        let iovecs: Vec<libc::iovec> = buffers
            .iter_mut()
            .map(|b| libc::iovec {
                iov_base: b.as_mut_ptr(),
                iov_len: b.len(),
            })
            .collect();
        // SAFETY: Every `iovec` points to a page-locked allocation in `buffers`
        // that outlives `ring` (enforced by struct field order and `Drop::drop`
        // calling `unregister_buffers()` after draining in-flight SQEs).
        unsafe {
            ring.submitter()
                .register_buffers(&iovecs)
                .context("register_buffers")?;
        }
        let pending: Vec<Option<PendingTransfer>> = (0..qd).map(|_| None).collect();
        Ok(Self {
            ring,
            pending,
            buffers,
            layout,
            qd,
            in_flight_sqes: 0,
            poisoned: false,
        })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Test helper: drop the page cache for the layer files so subsequent
    /// reads actually hit NVMe.
    pub fn drop_pagecache(&self) {
        for layer in 0..self.layout.spec.num_layers {
            let fd = self.layout.fd(layer);
            // SAFETY: `fd` is a valid open file descriptor owned by `self.layout`.
            unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }

    /// Wait for the previous DMA out of `buf_idx` to complete (if any) so
    /// we can reuse the buffer for a new io_uring read.
    fn wait_buffer_free(&mut self, buf_idx: usize) -> Result<()> {
        if let Some(transfer) = &self.pending[buf_idx] {
            transfer.wait()?;
        }
        self.pending[buf_idx] = None;
        Ok(())
    }

    /// Submit one read request (full or remaining tail) into `buf_idx` at `buf_offset`.
    fn submit_read(
        &mut self,
        fd: RawFd,
        offset: u64,
        buf_offset: usize,
        bytes: u32,
        buf_idx: u16,
        user_data: u64,
    ) -> Result<()> {
        let buf_len = self.buffers[buf_idx as usize].len();
        anyhow::ensure!(
            buf_offset
                .checked_add(bytes as usize)
                .is_some_and(|end| end <= buf_len),
            "io_uring ReadFixed range {buf_offset}..+{bytes} exceeds registered buffer ({buf_len})"
        );
        // SAFETY: `buf_offset + bytes <= buf_len` was validated above.
        let buf_ptr = unsafe {
            self.buffers[buf_idx as usize]
                .as_mut_ptr()
                .cast::<u8>()
                .add(buf_offset)
        };
        let read_e = opcode::ReadFixed::new(types::Fd(fd), buf_ptr, bytes, buf_idx)
            .offset(offset)
            .build()
            .user_data(user_data);
        // SAFETY: `fd` belongs to `self.layout`, `buf_idx` selects a registered
        // pinned buffer of length `>= buf_offset + bytes` that is idle,
        // and `Drop` drains all in-flight SQEs before releasing buffers or FDs.
        loop {
            let push_res = unsafe { self.ring.submission().push(&read_e) };
            match push_res {
                Ok(()) => return Ok(()),
                Err(_) => {
                    // SQ full under SQPOLL: nudge kernel submission and retry.
                    loop {
                        match self.ring.submit() {
                            Ok(_) => break,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) => return Err(e).context("io_uring submit while flushing SQ"),
                        }
                    }
                }
            }
        }
    }

    fn read_chunk(&mut self, requests: &[ReadRequest], stream: u64) -> Result<()> {
        debug_assert!(requests.len() <= u16::MAX as usize);
        let bytes = self.layout.group_bytes() as u32;
        let mut next_submit = 0;
        let mut completed = 0;
        // Buffer ownership: free buffers form a stack; busy ones are claimed
        // by an in-flight read until its CQE completes all `bytes`.
        let mut free_bufs: Vec<u16> = (0..self.qd as u16).rev().collect();
        let mut buf_progress: Vec<u32> = vec![0u32; self.qd];

        while completed < requests.len() {
            // Submit while we have a free buffer and pending requests.
            while next_submit < requests.len() {
                let Some(&buf_idx) = free_bufs.last() else {
                    break;
                };
                self.wait_buffer_free(buf_idx as usize)?;
                free_bufs.pop();
                buf_progress[buf_idx as usize] = 0;
                let req = &requests[next_submit];
                let fd = self.layout.fd(req.group.layer);
                let off = self.layout.offset(req.group);
                let user = ((next_submit as u64) << 16) | (buf_idx as u64);
                self.submit_read(fd, off, 0, bytes, buf_idx, user)?;
                self.in_flight_sqes += 1;
                next_submit += 1;
            }
            // Submit and wait for at least one completion, retrying EINTR.
            loop {
                match self.ring.submit_and_wait(1) {
                    Ok(_) => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e).context("io_uring submit_and_wait"),
                }
            }
            // Snapshot ready CQEs before resubmitting retries or launching H2D.
            let ready: Vec<(u64, i32)> = self
                .ring
                .completion()
                .map(|cqe| (cqe.user_data(), cqe.result()))
                .collect();
            for (user, res) in ready {
                self.in_flight_sqes = self.in_flight_sqes.saturating_sub(1);
                let buf_idx = (user & 0xFFFF) as u16;
                let req_idx = (user >> 16) as usize;
                let req = &requests[req_idx];
                if res == -libc::EINTR {
                    let done = buf_progress[buf_idx as usize];
                    let fd = self.layout.fd(req.group.layer);
                    let off = self.layout.offset(req.group) + u64::from(done);
                    self.submit_read(fd, off, done as usize, bytes - done, buf_idx, user)?;
                    self.in_flight_sqes += 1;
                    continue;
                }
                if res < 0 {
                    bail!("io_uring read failed for req {req_idx}: errno {}", -res);
                }
                if res == 0 {
                    bail!(
                        "io_uring unexpected EOF: req {req_idx} at +{}/{bytes}",
                        buf_progress[buf_idx as usize]
                    );
                }
                let done = buf_progress[buf_idx as usize].saturating_add(res as u32);
                if done > bytes {
                    bail!("io_uring over-read: req {req_idx} got {done}, expected {bytes}");
                }
                if done < bytes {
                    buf_progress[buf_idx as usize] = done;
                    let fd = self.layout.fd(req.group.layer);
                    let off = self.layout.offset(req.group) + u64::from(done);
                    self.submit_read(fd, off, done as usize, bytes - done, buf_idx, user)?;
                    self.in_flight_sqes += 1;
                    continue;
                }
                let buf_idx_usize = buf_idx as usize;
                let ev = CudaEvent::new()?;
                // Install the stream-level fallback before submission. CUDA
                // may surface deferred work through an error return, so every
                // post-submission exit retains a completion path.
                self.pending[buf_idx_usize] = Some(PendingTransfer {
                    event: None,
                    stream,
                });
                let buf = &mut self.buffers[buf_idx_usize];
                // SAFETY: `self.buffers[buf_idx_usize]` stays allocated and is not
                // reused until the recorded event (or fallback stream drain)
                // completes; Drop drains every pending transfer as well.
                unsafe {
                    copy_h_to_d_pinned_async(
                        req.dst_dev_ptr,
                        buf.pinned_slice(bytes as usize)?,
                        stream,
                    )?;
                }
                if let Err(error) = ev.record(stream) {
                    // The copy was accepted but no event can prove completion.
                    return Err(error).context("record H2D completion event");
                }
                self.pending[buf_idx_usize] = Some(PendingTransfer {
                    event: Some(ev),
                    stream,
                });
                free_bufs.push(buf_idx);
                completed += 1;
            }
        }
        Ok(())
    }
}

impl StorageBackend for IoUringBackend {
    fn read(&mut self, requests: &[ReadRequest], stream: u64) -> Result<()> {
        if self.poisoned {
            bail!("io_uring backend is poisoned by an earlier incomplete batch");
        }
        // user_data encodes (req_idx << 16) | buf_idx, so chunk batches larger
        // than u16::MAX (e.g. resident_blocks=8192 * num_kv_heads=8 * 2 = 131072).
        let result = (|| {
            for chunk in requests.chunks(u16::MAX as usize) {
                self.read_chunk(chunk, stream)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn write_from_host(&mut self, key: GroupKey, src: &[u8]) -> Result<()> {
        if self.poisoned {
            bail!("io_uring backend is poisoned by an earlier incomplete batch");
        }
        let bytes = self.layout.group_bytes() as usize;
        if src.len() != bytes {
            bail!(
                "write_from_host: src len {} != group bytes {bytes}",
                src.len()
            );
        }
        // Stage through buffer 0 — pinned + page-aligned for O_DIRECT.
        // Poison if waiting on buffer 0's prior async H2D fails, but do NOT
        // poison the io_uring ring on synchronous pwrite errors.
        if let Err(err) = self.wait_buffer_free(0) {
            self.poisoned = true;
            return Err(err);
        }
        // SAFETY: `src.len() == bytes == self.buffers[0].len()`, buffer 0 is idle
        // after `wait_buffer_free(0)`, and `src` does not overlap the pinned buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.buffers[0].as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        let fd = self.layout.fd(key.layer);
        let off = i64::try_from(self.layout.offset(key))
            .context("write_from_host file offset exceeds i64::MAX")?;
        super::posix::pwrite_exact_retry(fd, self.buffers[0].as_mut_ptr().cast::<u8>(), bytes, off)
    }
}

impl Drop for IoUringBackend {
    fn drop(&mut self) {
        // 1. Cancel and drain any in-flight io_uring SQEs (e.g. after an early
        //    error poisoned the batch) so the kernel stops accessing registered
        //    buffers and open FDs before we unregister or drop them.
        if self.in_flight_sqes > 0 {
            let _ = self
                .ring
                .submitter()
                .register_sync_cancel(None, types::CancelBuilder::any());
            while self.in_flight_sqes > 0 {
                let popped = self.ring.completion().count();
                self.in_flight_sqes = self.in_flight_sqes.saturating_sub(popped);
                if self.in_flight_sqes == 0 {
                    break;
                }
                match self.ring.submit_and_wait(1) {
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        eprintln!(
                            "fatal: io_uring submit_and_wait failed during Drop with {} SQE(s) in flight: {e}",
                            self.in_flight_sqes
                        );
                        std::process::abort();
                    }
                }
            }
        }
        if self.in_flight_sqes > 0 {
            eprintln!(
                "fatal: io_uring Drop left {} SQE(s) in flight; aborting rather than freeing registered buffers",
                self.in_flight_sqes
            );
            std::process::abort();
        }
        // Unregister fixed buffers while `self.buffers` are still live.
        if let Err(e) = self.ring.submitter().unregister_buffers() {
            eprintln!(
                "fatal: io_uring unregister_buffers failed during Drop ({e}); aborting rather than freeing registered host memory"
            );
            std::process::abort();
        }

        // 2. Page-locked buffers are fields of `self`; drain every outstanding
        //    CUDA H2D DMA before Rust drops those owners. If CUDA cannot prove
        //    completion, abort rather than permit either host or device transfer
        //    endpoints to be destroyed while work may still target them.
        let drained = self
            .pending
            .iter()
            .flatten()
            .all(|transfer| transfer.wait().is_ok());
        if !drained {
            // Neither the event nor the owning stream could prove DMA
            // completion. Continuing would let external device destinations
            // be freed while a transfer may still target them.
            eprintln!("fatal: unable to prove io_uring CUDA H2D completion during Drop");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_min::{CudaCtx, DeviceBuffer, copy_d_to_h};
    use crate::group::{GroupKey, GroupLayout, KvKind};
    use std::path::PathBuf;

    fn tempdir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("atlas-iouring-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    #[ignore = "requires GPU"]
    fn write_then_read_round_trip() {
        let _ctx = CudaCtx::new(0).expect("cuda init");
        let dir = tempdir("rt");
        let spec = GroupLayout::new(1, 4, 1, 16, 128, 2, 4096);
        let layout = Layout::create(&dir, spec).unwrap();
        let mut backend = IoUringBackend::new(layout, 4).unwrap();
        let bytes = backend.layout().group_bytes() as usize;
        // Three different patterns at three different keys to exercise SQ depth.
        let patterns: Vec<(GroupKey, Vec<u8>)> = (0..4u32)
            .map(|b| {
                let k = GroupKey::new(0, b, 0, KvKind::K);
                let pat: Vec<u8> = (0..bytes)
                    .map(|i| ((i + b as usize) & 0xFF) as u8)
                    .collect();
                (k, pat)
            })
            .collect();
        for (k, p) in &patterns {
            backend.write_from_host(*k, p).unwrap();
        }
        backend.drop_pagecache();
        let dev: Vec<DeviceBuffer> = patterns
            .iter()
            .map(|_| DeviceBuffer::new(bytes).unwrap())
            .collect();
        let reqs: Vec<ReadRequest> = patterns
            .iter()
            .zip(&dev)
            .map(|((k, _), d)| ReadRequest {
                group: *k,
                dst_dev_ptr: d.ptr(),
            })
            .collect();
        backend.read(&reqs, _ctx.stream()).unwrap();
        for ((_, expected), d) in patterns.iter().zip(&dev) {
            let mut got = vec![0_u8; bytes];
            copy_d_to_h(&mut got, d.ptr(), _ctx.stream()).unwrap();
            assert_eq!(&got, expected);
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
