// SPDX-License-Identifier: AGPL-3.0-only

//! Direct reads from the checkpoint shards into page-locked memory the GPU reads in place.
//!
//! Reads bypass the page cache (`O_DIRECT`): on a unified-memory machine cached file pages compete
//! with the expert cache for the same DRAM. A filesystem that refuses `O_DIRECT` falls back to
//! buffered reads. Two queues: a read the current layer waits for always starts before a read-ahead.

use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};

/// `O_DIRECT` needs file offset, length and memory aligned to the logical block; 4096 covers
/// every NVMe format.
pub const PAGE: usize = 4096;
/// Bytes per read. On GB10's NVMe, 8 to 16 readers of 2 to 4 MiB saturate the drive.
const CHUNK: usize = 2 << 20;
const READERS: usize = 16;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Completion of one expert's reads.
#[derive(Default)]
pub struct Ticket {
    state: Mutex<(usize, Option<String>)>,
    ready: Condvar,
    dropped: AtomicBool,
}

impl Ticket {
    fn finish(&self, outcome: std::io::Result<()>) {
        let mut s = lock(&self.state);
        s.0 -= 1;
        if let Err(e) = outcome {
            s.1.get_or_insert_with(|| e.to_string());
        }
        if s.0 == 0 {
            self.ready.notify_all();
        }
    }

    /// The bytes are not wanted any more: reads not started yet are skipped. The destination may be
    /// reused once [`Self::is_done`].
    pub fn drop_reads(&self) {
        self.dropped.store(true, Ordering::Relaxed);
    }

    /// Whether every read finished (successfully or not).
    pub fn is_done(&self) -> bool {
        lock(&self.state).0 == 0
    }

    /// Whether every read finished and none failed.
    pub fn landed(&self) -> bool {
        let s = lock(&self.state);
        s.0 == 0 && s.1.is_none()
    }

    /// Block until every read finished; an error if any failed.
    pub fn wait(&self) -> Result<()> {
        let s = self
            .ready
            .wait_while(lock(&self.state), |s| s.0 > 0)
            .unwrap_or_else(PoisonError::into_inner);
        match &s.1 {
            None => Ok(()),
            Some(e) => Err(anyhow!("reading a routed expert from the checkpoint: {e}")),
        }
    }
}

/// `len` bytes from the page-aligned file offset `at` into page-aligned memory at `dst`. Only the
/// first `need` bytes must exist: the last page of a run may pass the end of the file.
#[derive(Clone, Copy)]
pub struct Span {
    pub at: u64,
    pub dst: *mut u8,
    pub len: usize,
    pub need: usize,
}

struct Job {
    file: Arc<File>,
    span: Span,
    ticket: Arc<Ticket>,
}

// SAFETY: `span.dst` points into page-locked memory owned by the arena, which joins the readers
// before releasing it, and no two live jobs cover overlapping bytes.
unsafe impl Send for Job {}

impl Job {
    fn run(&self) -> std::io::Result<()> {
        let Span { at, dst, len, need } = self.span;
        // SAFETY: the submitter of `read` guarantees `len` writable bytes at `dst` that nothing
        // else touches until the ticket completes, and jobs of one ticket are disjoint.
        let buf = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        let mut done = 0;
        while done < need {
            match self.file.read_at(&mut buf[done..], at + done as u64) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Queue {
    urgent: VecDeque<Job>,
    ahead: VecDeque<Job>,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    work: Condvar,
}

/// A fixed set of reader threads over the checkpoint's shards.
pub struct ReadPool {
    files: Vec<Arc<File>>,
    direct: bool,
    shared: Arc<Shared>,
    readers: Vec<JoinHandle<()>>,
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200_000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_DIRECT: i32 = 0o40_000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_: &Path) -> std::io::Result<File> {
    Err(std::io::ErrorKind::Unsupported.into())
}

impl ReadPool {
    pub fn open(paths: &[std::path::PathBuf]) -> Result<Self> {
        let direct = paths.first().is_some_and(|p| open_direct(p).is_ok());
        let files = paths
            .iter()
            .map(|p| {
                let file = if direct {
                    open_direct(p)
                } else {
                    File::open(p)
                };
                file.map(Arc::new)
                    .with_context(|| format!("opening {}", p.display()))
            })
            .collect::<Result<Vec<_>>>()?;
        let shared = Arc::new(Shared::default());
        let mut pool = Self {
            files,
            direct,
            shared,
            readers: Vec::with_capacity(READERS),
        };
        for i in 0..READERS {
            let shared = pool.shared.clone();
            pool.readers.push(
                std::thread::Builder::new()
                    .name(format!("expert-read-{i}"))
                    .spawn(move || read_loop(&shared))
                    .context("starting an expert reader thread")?,
            );
        }
        Ok(pool)
    }

    /// Whether reads bypass the page cache.
    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Queue `spans` of shard `file`; the ticket completes when all of them have.
    ///
    /// # Safety
    /// Until the ticket completes (or this pool is dropped), every span's `len` bytes at `dst`
    /// must stay allocated and must not be read, written or handed to another read.
    pub unsafe fn read(&self, file: u32, spans: &[Span], ahead: bool) -> Result<Arc<Ticket>> {
        let file = self
            .files
            .get(file as usize)
            .with_context(|| format!("shard {file} of {}", self.files.len()))?;
        let ticket = Arc::new(Ticket::default());
        let mut jobs = Vec::new();
        for span in spans {
            for at in (0..span.len).step_by(CHUNK) {
                let len = (span.len - at).min(CHUNK);
                jobs.push(Job {
                    file: file.clone(),
                    span: Span {
                        at: span.at + at as u64,
                        dst: span.dst.wrapping_add(at),
                        len,
                        need: span.need.saturating_sub(at).min(len),
                    },
                    ticket: ticket.clone(),
                });
            }
        }
        lock(&ticket.state).0 = jobs.len();
        let mut q = lock(&self.shared.queue);
        if ahead {
            q.ahead.extend(jobs);
        } else {
            q.urgent.extend(jobs);
        }
        drop(q);
        self.shared.work.notify_all();
        Ok(ticket)
    }

    /// Move read-aheads to the front: the layer they were for has started.
    pub fn promote_read_ahead(&self) {
        let mut q = lock(&self.shared.queue);
        let ahead = std::mem::take(&mut q.ahead);
        q.urgent.extend(ahead);
    }
}

fn read_loop(shared: &Shared) {
    loop {
        let job = {
            let mut q = shared
                .work
                .wait_while(lock(&shared.queue), |q| {
                    !q.stop && q.urgent.is_empty() && q.ahead.is_empty()
                })
                .unwrap_or_else(PoisonError::into_inner);
            if q.stop {
                return;
            }
            q.urgent.pop_front().or_else(|| q.ahead.pop_front())
        };
        if let Some(job) = job {
            let dropped = job.ticket.dropped.load(Ordering::Relaxed);
            job.ticket.finish(if dropped { Ok(()) } else { job.run() });
        }
    }
}

impl Drop for ReadPool {
    /// Joins the readers, so no read can land in memory the caller frees next.
    fn drop(&mut self) {
        lock(&self.shared.queue).stop = true;
        self.shared.work.notify_all();
        for r in self.readers.drain(..) {
            if r.join().is_err() {
                tracing::warn!("an expert reader thread panicked");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(4096))]
    struct Page([u8; PAGE]);

    #[test]
    fn reads_land_where_asked_and_failures_reach_the_waiter() {
        let path = std::env::temp_dir().join(format!("flux-native-io-{}", std::process::id()));
        let bytes: Vec<u8> = (0..PAGE * 3 + 100).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let pool = ReadPool::open(std::slice::from_ref(&path)).unwrap();
        let mut buf: Vec<Page> = (0..4).map(|_| Page([0; PAGE])).collect();
        let dst = buf.as_mut_ptr().cast::<u8>();
        // The tail page passes the end of the file: only `need` bytes have to exist.
        let tail = Span {
            at: PAGE as u64 * 2,
            dst,
            len: PAGE * 2,
            need: PAGE + 100,
        };
        // SAFETY: `buf` outlives the wait and nothing else touches it.
        let t = unsafe { pool.read(0, &[tail], false) }.unwrap();
        t.wait().unwrap();
        assert!(t.is_done());
        assert_eq!(buf[0].0[..], bytes[PAGE * 2..PAGE * 3]);
        assert_eq!(buf[1].0[..100], bytes[PAGE * 3..]);

        let past_end = Span {
            at: PAGE as u64 * 8,
            need: 1,
            ..tail
        };
        // SAFETY: as above; the previous ticket completed.
        let t = unsafe { pool.read(0, &[past_end], true) }.unwrap();
        assert!(t.wait().is_err());
        assert!(t.is_done() && !t.landed());
        // SAFETY: no read is queued for a shard that does not exist.
        assert!(unsafe { pool.read(1, &[tail], false) }.is_err());
        drop(pool);
        std::fs::remove_file(path).unwrap();
    }
}
