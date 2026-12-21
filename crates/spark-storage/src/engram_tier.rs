// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 engram tier: sparse row gather from the two 95 GB n-gram tables.
//!
//! The engram tables are `engram_num_embeddings = [384_006_168, 384_016_682]` rows
//! of 8 heads x 256 fp8 values, living in `model-000{47,48}-of-00048.safetensors`
//! at ~95 GB each. 190 GB against 119.7 GB of unified memory: they can never be
//! resident, so every token's rows come off NVMe.
//!
//! Shape of the problem, and why this is NOT `expert_tier`:
//!   * A record here is 264 B (256 B of fp8 weights + 8 B of ue8m0 scales), not an
//!     expert's 14.45 MB. The per-record residency bookkeeping would outweigh the
//!     payload.
//!   * Rows sit at `r * 256`, so 15 of every 16 are *not* 4 KiB-aligned and
//!     `O_DIRECT` — `UmaArenaTier`'s whole reason to exist — cannot be used.
//!     Aligning by hand just re-implements the page cache without the cache.
//!   * There is no resident tier to demote to, so there is no hot/cold state
//!     machine to run.
//!
//! What DOES carry over is the lesson from the Python reference: batch the reads
//! into few large calls and never loop per row across a lock boundary. Measured on
//! this box (cold, random rows, `/proc/diskstats` cross-checked at 4684 device
//! bytes per requested row, i.e. one 4 KiB page per 256 B row):
//!
//! ```text
//!   prefill, 2048-token chunk (98,304 rows), 256 threads: 104.3 ms -> 19,637 tok/s cap
//!   decode,  1 token (48 rows),               32 threads:   1.21 ms ->    827 tok/s cap
//!   decode,  1 token,                          1 thread:   20.3 ms ->     49 tok/s cap
//! ```
//!
//! So the thread count is the entire difference between "free" and "the
//! bottleneck", and engram I/O costs a ~30 ms decode step about 4%.

use std::collections::HashMap;
use std::fs::File;
use std::os::fd::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail};

/// 256 fp8_e4m3 weight bytes followed by 8 ue8m0 scale bytes, exactly the layout
/// the Python reference hands to the dequantizer.
pub const ENGRAM_ROW_BYTES: usize = 264;
/// Values per row (`engram_head_dim`).
pub const ENGRAM_HEAD_DIM: usize = 256;
/// Values covered by one ue8m0 scale.
pub const ENGRAM_SCALE_GROUP: usize = 32;

/// Default reader threads. This is the single most consequential knob in the
/// module: at the decode point (48 rows) one thread costs 20.3 ms against 1.21 ms
/// at 32, a 17x regression, and it is the only way to make engram a bottleneck.
/// 128 is a good compromise across the decode and prefill batch sizes — the reads
/// block in the kernel, so oversubscribing cores is the point.
pub const DEFAULT_ENGRAM_THREADS: usize = 128;

/// One engram layer's table: a whole safetensors shard holding exactly the
/// `embed.weight` / `embed.scale` pair for that layer.
pub struct EngramShard {
    path: PathBuf,
    file: File,
    w_off: i64,
    s_off: i64,
    n_rows: u64,
}

impl EngramShard {
    /// Parse the shard header and locate the two tensors for `layer`.
    pub fn open(path: &Path, layer: u32) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("open engram shard {}", path.display()))?;
        let (w_off, s_off, n_rows) = read_header(&file, path, layer)?;
        // Random access: kill readahead, which would otherwise pull 128 KiB per
        // 256 B row and turn a 4 KiB-per-row workload into a bandwidth problem.
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor borrowed from
        // `file`; `(0, 0, POSIX_FADV_RANDOM)` is a read-only advisory hint.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        if rc != 0 {
            // Advisory only — a failure costs speed, not correctness.
            tracing::warn!(path = %path.display(), rc, "posix_fadvise(RANDOM) failed on engram shard");
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            w_off,
            s_off,
            n_rows,
        })
    }

    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }
}

/// Locate `layers.{layer}.engram.embed.{weight,scale}` and return
/// `(weight byte offset, scale byte offset, rows)`.
fn read_header(file: &File, path: &Path, layer: u32) -> Result<(i64, i64, u64)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone().context("clone engram shard handle")?;
    let file_len = f.metadata().context("stat engram shard")?.len();
    f.seek(SeekFrom::Start(0))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)
        .context("read safetensors header length")?;
    let n_u64 = u64::from_le_bytes(len);
    if n_u64 == 0 || n_u64 > 64 << 20 {
        bail!(
            "{}: implausible safetensors header length {n_u64}",
            path.display()
        );
    }
    let base = 8u64
        .checked_add(n_u64)
        .context("safetensors header base offset overflow")?;
    if base > file_len {
        bail!(
            "{}: safetensors header ({base} bytes) exceeds file length ({file_len} bytes)",
            path.display()
        );
    }
    let n = n_u64 as usize;
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf).context("read safetensors header")?;
    let hdr: serde_json::Value =
        serde_json::from_slice(&buf).context("parse safetensors header")?;

    let get = |suffix: &str| -> Result<(i64, u64, Vec<u64>)> {
        let key = format!("layers.{layer}.engram.embed.{suffix}");
        let e = hdr
            .get(&key)
            .with_context(|| format!("{}: missing tensor {key}", path.display()))?;
        let offsets = e
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .with_context(|| format!("{key}: missing or non-array data_offsets"))?;
        if offsets.len() != 2 {
            bail!(
                "{}: {key}: expected 2 data_offsets, got {}",
                path.display(),
                offsets.len()
            );
        }
        let start = offsets[0]
            .as_u64()
            .with_context(|| format!("{key}: invalid data_offsets[0]"))?;
        let end = offsets[1]
            .as_u64()
            .with_context(|| format!("{key}: invalid data_offsets[1]"))?;
        if start > end {
            bail!(
                "{}: {key}: inverted data_offsets [{start}, {end}]",
                path.display()
            );
        }
        let abs_start = base
            .checked_add(start)
            .with_context(|| format!("{key}: start offset overflow"))?;
        let abs_end = base
            .checked_add(end)
            .with_context(|| format!("{key}: end offset overflow"))?;
        if abs_end > file_len {
            bail!(
                "{}: {key}: tensor extent [{abs_start}, {abs_end}) exceeds file length {file_len}",
                path.display()
            );
        }
        let abs_start_i64 = i64::try_from(abs_start)
            .with_context(|| format!("{key}: offset {abs_start} exceeds i64::MAX"))?;
        let _ = i64::try_from(abs_end)
            .with_context(|| format!("{key}: end offset {abs_end} exceeds i64::MAX"))?;
        let shape_arr = e
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .with_context(|| format!("{key}: missing or non-array shape"))?;
        let shape: Vec<u64> = shape_arr
            .iter()
            .enumerate()
            .map(|(dim, v)| {
                v.as_u64()
                    .with_context(|| format!("{key}: shape[{dim}] is not a non-negative integer"))
            })
            .collect::<Result<Vec<u64>>>()?;
        Ok((abs_start_i64, end - start, shape))
    };

    let (w_off, w_bytes, w_shape) = get("weight")?;
    let (s_off, s_bytes, s_shape) = get("scale")?;
    if w_shape.len() != 2 || w_shape[1] != ENGRAM_HEAD_DIM as u64 {
        bail!(
            "{}: engram weight shape {w_shape:?}, expected [rows, {ENGRAM_HEAD_DIM}]",
            path.display()
        );
    }
    let groups = (ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP) as u64;
    if s_shape.len() != 2 || s_shape[1] != groups {
        bail!(
            "{}: engram scale shape {s_shape:?}, expected [rows, {groups}]",
            path.display()
        );
    }
    if w_shape[0] != s_shape[0] {
        bail!(
            "{}: engram weight rows {} != scale rows {}",
            path.display(),
            w_shape[0],
            s_shape[0]
        );
    }
    let n_rows = w_shape[0];
    let expected_w_bytes = n_rows
        .checked_mul(ENGRAM_HEAD_DIM as u64)
        .context("engram weight byte count overflow")?;
    if w_bytes != expected_w_bytes {
        bail!(
            "{}: engram weight byte extent {w_bytes} != expected {expected_w_bytes} ({n_rows} × {ENGRAM_HEAD_DIM})",
            path.display()
        );
    }
    let expected_s_bytes = n_rows
        .checked_mul(groups)
        .context("engram scale byte count overflow")?;
    if s_bytes != expected_s_bytes {
        bail!(
            "{}: engram scale byte extent {s_bytes} != expected {expected_s_bytes} ({n_rows} × {groups})",
            path.display()
        );
    }
    Ok((w_off, s_off, n_rows))
}

/// Active gather job dispatched to the persistent [`EngramPool`] workers.
///
/// The raw pointers (`ids_ptr`, `out_ptr`) are valid strictly while the submitting call in
/// [`EngramPool::gather`] blocks on `done_cv` until `remaining == 0`.
struct GatherJob {
    fd: RawFd,
    w_off: i64,
    s_off: i64,
    ids_ptr: usize,
    out_ptr: usize,
    len: usize,
    next_idx: AtomicUsize,
}

struct PoolShared {
    mu: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct PoolState {
    generation: u64,
    shutdown: bool,
    active_workers: usize,
    remaining: usize,
    job: Option<Arc<GatherJob>>,
    first_err: Option<String>,
}

/// Persistent work-stealing I/O thread pool for [`EngramTier`].
///
/// Eliminates per-step `pthread_create` / `pthread_join` overhead (48–256 OS threads spawned
/// per decode/verify step previously) and balances NVMe page-cache hits vs flash misses across
/// threads via an atomic row cursor.
struct EngramPool {
    shared: Arc<PoolShared>,
    submit_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl EngramPool {
    fn new(n_threads: usize) -> Self {
        let shared = Arc::new(PoolShared {
            mu: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                active_workers: 0,
                remaining: 0,
                job: None,
                first_err: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads);
        for worker_id in 0..n_threads {
            let shared_cl = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut seen_gen = 0u64;
                loop {
                    let job = {
                        let mut st = shared_cl.mu.lock().expect("engram pool lock poisoned");
                        while st.generation == seen_gen && !st.shutdown {
                            st = shared_cl
                                .work_cv
                                .wait(st)
                                .expect("engram pool condvar poisoned");
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.generation;
                        if worker_id >= st.active_workers {
                            continue;
                        }
                        st.job.as_ref().map(Arc::clone)
                    };
                    let mut local_err: Option<String> = None;
                    if let Some(job) = job {
                        const SCALE_BYTES_PER_ROW: i64 =
                            (ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP) as i64;
                        // SAFETY: `ids_ptr` and `out_ptr` point to disjoint live slices owned by
                        // the thread blocked in `EngramPool::gather` until `remaining == 0`.
                        // Each atomic `idx` is claimed by at most one worker, so every output
                        // row slice `dst` is accessed exclusively.
                        let ids = unsafe {
                            std::slice::from_raw_parts(job.ids_ptr as *const u64, job.len)
                        };
                        let out_base = job.out_ptr as *mut u8;
                        loop {
                            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= job.len {
                                break;
                            }
                            let r = ids[idx];
                            // SAFETY: `idx < job.len` is uniquely owned by this worker, and
                            // `out` has length `job.len * ENGRAM_ROW_BYTES`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_base.add(idx * ENGRAM_ROW_BYTES),
                                    ENGRAM_ROW_BYTES,
                                )
                            };
                            let r_i64 = match i64::try_from(r) {
                                Ok(v) => v,
                                Err(_) => {
                                    local_err = Some(format!("row {r} exceeds i64::MAX"));
                                    break;
                                }
                            };
                            let w_pos = match r_i64
                                .checked_mul(ENGRAM_HEAD_DIM as i64)
                                .and_then(|d| job.w_off.checked_add(d))
                            {
                                Some(v) => v,
                                None => {
                                    local_err = Some(format!("weight offset overflow for row {r}"));
                                    break;
                                }
                            };
                            let s_pos = match r_i64
                                .checked_mul(SCALE_BYTES_PER_ROW)
                                .and_then(|d| job.s_off.checked_add(d))
                            {
                                Some(v) => v,
                                None => {
                                    local_err = Some(format!("scale offset overflow for row {r}"));
                                    break;
                                }
                            };
                            if let Err(e) = pread_exact(job.fd, &mut dst[..ENGRAM_HEAD_DIM], w_pos)
                            {
                                local_err = Some(format!("weight row {r}: {e}"));
                                break;
                            }
                            if let Err(e) = pread_exact(job.fd, &mut dst[ENGRAM_HEAD_DIM..], s_pos)
                            {
                                local_err = Some(format!("scale row {r}: {e}"));
                                break;
                            }
                        }
                    }
                    let mut st = shared_cl.mu.lock().expect("engram pool lock poisoned");
                    if let Some(e) = local_err {
                        st.first_err.get_or_insert(e);
                    }
                    st.remaining -= 1;
                    if st.remaining == 0 {
                        st.job = None;
                        shared_cl.done_cv.notify_one();
                    }
                }
            }));
        }
        Self {
            shared,
            submit_lock: Mutex::new(()),
            workers,
        }
    }

    fn gather(
        &self,
        fd: RawFd,
        w_off: i64,
        s_off: i64,
        row_ids: &[u64],
        out: &mut [u8],
    ) -> Result<(), String> {
        let n = row_ids.len();
        if n == 0 {
            return Ok(());
        }
        let nthreads = self.workers.len().clamp(1, n);
        if nthreads == 1 {
            return read_chunk(fd, w_off, s_off, row_ids, out);
        }
        let _submit = self
            .submit_lock
            .lock()
            .expect("engram submit lock poisoned");
        let job = Arc::new(GatherJob {
            fd,
            w_off,
            s_off,
            ids_ptr: row_ids.as_ptr() as usize,
            out_ptr: out.as_mut_ptr() as usize,
            len: n,
            next_idx: AtomicUsize::new(0),
        });
        let mut st = self.shared.mu.lock().expect("engram pool lock poisoned");
        st.job = Some(job);
        st.active_workers = nthreads;
        st.remaining = nthreads;
        st.first_err = None;
        st.generation = st.generation.wrapping_add(1);
        self.shared.work_cv.notify_all();
        while st.remaining > 0 {
            st = self
                .shared
                .done_cv
                .wait(st)
                .expect("engram done condvar poisoned");
        }
        match st.first_err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for EngramPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().expect("engram pool lock poisoned");
            st.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// The engram row-gather tier: one shard per engram layer, read with a persistent
/// work-stealing thread pool.
pub struct EngramTier {
    shards: Vec<EngramShard>,
    threads: usize,
    pool: EngramPool,
}

impl EngramTier {
    /// `shards[i]` must correspond to `layer_ids[i]`, in the model's order.
    ///
    /// Prefer [`DEFAULT_ENGRAM_THREADS`] unless you have measured something better
    /// — see the note on that constant before passing a small number.
    pub fn new(shards: Vec<EngramShard>, threads: usize) -> Result<Self> {
        if shards.is_empty() {
            bail!("EngramTier needs at least one shard");
        }
        if threads < 8 {
            // Not an error — a caller may genuinely want a serial read — but this
            // is worth a line in the log, because it is a 17x cliff and it shows
            // up as "the model is slow", never as "the reader is misconfigured".
            tracing::warn!(
                threads,
                "engram tier configured with < 8 reader threads; expect a large \
                 latency penalty (1 thread measures 20.3 ms/token vs 1.21 ms at 32)"
            );
        }
        let clamped = threads.clamp(1, 512);
        Ok(Self {
            shards,
            threads: clamped,
            pool: EngramPool::new(clamped),
        })
    }

    /// Open from a model directory and the safetensors weight map.
    pub fn open(
        model_dir: &Path,
        layer_ids: &[u32],
        weight_map: &HashMap<String, String>,
        threads: usize,
    ) -> Result<Self> {
        let mut shards = Vec::with_capacity(layer_ids.len());
        for &layer in layer_ids {
            let key = format!("layers.{layer}.engram.embed.weight");
            let file = weight_map
                .get(&key)
                .with_context(|| format!("weight map has no entry for {key}"))?;
            shards.push(EngramShard::open(&model_dir.join(file), layer)?);
        }
        Self::new(shards, threads)
    }

    pub fn n_layers(&self) -> usize {
        self.shards.len()
    }

    pub fn shard(&self, li: usize) -> Result<&EngramShard> {
        self.shards
            .get(li)
            .with_context(|| format!("engram layer index {li} out of range"))
    }

    /// Gather `row_ids` for engram layer index `li` into `[row_ids.len() * 264]` bytes.
    ///
    /// One batched call: the fan-out is over dedicated threads, so a caller holding
    /// any lock is never serialised against the per-row loop. Duplicate ids are
    /// read twice — call [`EngramTier::gather_dedup`] when duplicates are likely.
    pub fn gather(&self, li: usize, row_ids: &[u64]) -> Result<Vec<u8>> {
        let shard = self.shard(li)?;
        let mut out = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        self.gather_into(shard, row_ids, &mut out)?;
        Ok(out)
    }

    /// Gather only the distinct ids, plus the inverse index that rebuilds the
    /// original order (`unique[inverse[i]]` is the row for `row_ids[i]`).
    ///
    /// This mirrors the reference's `np.unique(..., return_inverse=True)`. Within a
    /// prefill chunk exact n-gram repeats are common, and a duplicate costs a full
    /// 4 KiB page fault, so the dedup is worth its hash map.
    pub fn gather_dedup(&self, li: usize, row_ids: &[u64]) -> Result<(Vec<u8>, Vec<u32>)> {
        let mut first: HashMap<u64, u32> = HashMap::with_capacity(row_ids.len());
        let mut unique: Vec<u64> = Vec::with_capacity(row_ids.len());
        let mut inverse: Vec<u32> = Vec::with_capacity(row_ids.len());
        for &r in row_ids {
            let slot = *first.entry(r).or_insert_with(|| {
                unique.push(r);
                (unique.len() - 1) as u32
            });
            inverse.push(slot);
        }
        let raw = self.gather(li, &unique)?;
        if unique.len() >= 1024
            && std::env::var("ATLAS_DSV41_ENGRAM_FADV_DONTNEED").as_deref() == Ok("1")
            && let Ok(shard) = self.shard(li)
        {
            // Optional advisory page-cache release after large prefill gathers when operating
            // under tight UMA page-cache pressure (`ATLAS_DSV41_ENGRAM_FADV_DONTNEED=1`).
            // SAFETY: `shard.fd()` is a live open descriptor owned by `self.shards`;
            // `(0, 0, POSIX_FADV_DONTNEED)` is a read-only kernel cache hint.
            let _ = unsafe { libc::posix_fadvise(shard.fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
        Ok((raw, inverse))
    }

    fn gather_into(&self, shard: &EngramShard, row_ids: &[u64], out: &mut [u8]) -> Result<()> {
        let n = row_ids.len();
        if n == 0 {
            return Ok(());
        }
        if out.len() != n * ENGRAM_ROW_BYTES {
            bail!(
                "engram gather: output is {} bytes, need {}",
                out.len(),
                n * ENGRAM_ROW_BYTES
            );
        }
        for (i, &r) in row_ids.iter().enumerate() {
            if r >= shard.n_rows {
                bail!(
                    "engram row {r} out of range (index {i}, table has {} rows)",
                    shard.n_rows
                );
            }
        }

        let _ = self.threads;
        self.pool
            .gather(shard.fd(), shard.w_off, shard.s_off, row_ids, out)
            .map_err(|e| anyhow::anyhow!("{}: {e}", shard.path.display()))
    }
}

/// One thread's share: `pread` each row's 256 weight bytes and 8 scale bytes.
///
/// The two regions are ~98 GB apart in the file, so they cannot be coalesced into
/// one call. Short reads are an error, never silently zero-filled — a zero row
/// dequantizes to a plausible-looking zero vector and would be invisible
/// downstream.
fn read_chunk(
    fd: RawFd,
    w_off: i64,
    s_off: i64,
    ids: &[u64],
    out: &mut [u8],
) -> Result<(), String> {
    const SCALE_BYTES_PER_ROW: i64 = (ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP) as i64;
    for (i, &r) in ids.iter().enumerate() {
        let dst = &mut out[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES];
        let r_i64 = i64::try_from(r).map_err(|_| format!("row {r} exceeds i64::MAX"))?;
        let w_pos = r_i64
            .checked_mul(ENGRAM_HEAD_DIM as i64)
            .and_then(|d| w_off.checked_add(d))
            .ok_or_else(|| format!("weight offset overflow for row {r}"))?;
        let s_pos = r_i64
            .checked_mul(SCALE_BYTES_PER_ROW)
            .and_then(|d| s_off.checked_add(d))
            .ok_or_else(|| format!("scale offset overflow for row {r}"))?;
        pread_exact(fd, &mut dst[..ENGRAM_HEAD_DIM], w_pos)
            .map_err(|e| format!("weight row {r}: {e}"))?;
        pread_exact(fd, &mut dst[ENGRAM_HEAD_DIM..], s_pos)
            .map_err(|e| format!("scale row {r}: {e}"))?;
    }
    Ok(())
}

fn pread_exact(fd: RawFd, buf: &mut [u8], off: i64) -> Result<(), String> {
    let mut done = 0usize;
    while done < buf.len() {
        let done_i64 =
            i64::try_from(done).map_err(|_| format!("read length {done} exceeds i64::MAX"))?;
        let cur_off = off
            .checked_add(done_i64)
            .ok_or_else(|| format!("pread offset overflow at {off} + {done}"))?;
        // SAFETY: `fd` is a live read-only handle owned by the shard for the whole
        // scope of the gather; the write stays inside `buf`.
        let n = unsafe {
            libc::pread(
                fd,
                buf[done..].as_mut_ptr() as *mut libc::c_void,
                buf.len() - done,
                cur_off,
            )
        };
        match n {
            -1 => {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e.to_string());
            }
            0 => return Err(format!("unexpected EOF at offset {cur_off}")),
            n => done += n as usize,
        }
    }
    Ok(())
}

/// fp8_e4m3fn -> f32, as a 256-entry table built once.
///
/// e4m3**fn**: no infinities, and the single NaN encoding is exponent 15 with
/// mantissa 7. Everything else is an ordinary value, so the max magnitude is 448.
fn build_e4m3_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for (b, slot) in t.iter_mut().enumerate() {
        let b = b as u8;
        let exp = ((b >> 3) & 0x0F) as i32;
        let man = (b & 0x07) as f32;
        let mag = if exp == 0 {
            // subnormal: mantissa * 2^-9
            man * (1.0 / 512.0)
        } else if exp == 0x0F && man == 7.0 {
            f32::NAN
        } else {
            (1.0 + man / 8.0) * exp2i(exp - 7)
        };
        *slot = if b & 0x80 != 0 { -mag } else { mag };
    }
    t
}

static E4M3_TABLE: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(build_e4m3_table);

/// Dequantize one 264-byte row into 256 f32 values.
///
/// `value[j] = fp8_e4m3(w[j]) * 2^(scale[j / 32] - 127)`. The scale is a power of
/// two and the mantissa is 3 bits, so this is exact in f32.
pub fn dequant_row(row: &[u8], out: &mut [f32]) -> Result<()> {
    if row.len() != ENGRAM_ROW_BYTES || out.len() != ENGRAM_HEAD_DIM {
        bail!(
            "dequant_row: row {} bytes, out {} values",
            row.len(),
            out.len()
        );
    }
    let table = &*E4M3_TABLE;
    for g in 0..ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP {
        let scale = exp2i(row[ENGRAM_HEAD_DIM + g] as i32 - 127);
        for j in g * ENGRAM_SCALE_GROUP..(g + 1) * ENGRAM_SCALE_GROUP {
            out[j] = table[row[j] as usize] * scale;
        }
    }
    Ok(())
}

/// `2^e` without touching libm, for the full ue8m0 range (e in -127..=128).
fn exp2i(e: i32) -> f32 {
    if (-126..=127).contains(&e) {
        f32::from_bits(((e + 127) as u32) << 23)
    } else if e < -126 {
        // subnormal tail: step down from the smallest normal
        let mut v = f32::from_bits(1u32 << 23);
        for _ in 0..(-126 - e).min(32) {
            v *= 0.5;
        }
        v
    } else {
        f32::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Build a synthetic engram shard: a real safetensors header plus `rows` rows,
    /// so the header parse, the gather and the dequantizer are all exercised
    /// without the 95 GB checkpoint.
    fn synth(dir: &Path, layer: u32, rows: usize) -> PathBuf {
        let w_bytes = rows * ENGRAM_HEAD_DIM;
        let s_bytes = rows * (ENGRAM_HEAD_DIM / ENGRAM_SCALE_GROUP);
        let hdr = format!(
            r#"{{"layers.{layer}.engram.embed.weight":{{"dtype":"F8_E4M3","shape":[{rows},256],"data_offsets":[0,{w_bytes}]}},"layers.{layer}.engram.embed.scale":{{"dtype":"F8_E8M0","shape":[{rows},8],"data_offsets":[{w_bytes},{}]}}}}"#,
            w_bytes + s_bytes
        );
        let path = dir.join(format!("synth-{layer}.safetensors"));
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        // Row r, value j: fp8 byte (r + j) as u8 — arbitrary but row-dependent, so a
        // gather that returns the wrong row is visible.
        for r in 0..rows {
            let w: Vec<u8> = (0..ENGRAM_HEAD_DIM).map(|j| (r + j) as u8).collect();
            f.write_all(&w).unwrap();
        }
        for r in 0..rows {
            // Scale exponent 127 + (group index), i.e. 2^0, 2^1, ... per group.
            let s: Vec<u8> = (0..8).map(|g| (127 + g + r % 3) as u8).collect();
            f.write_all(&s).unwrap();
        }
        path
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("engram-test-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn header_parse_gather_and_dequant_round_trip() {
        let d = tmpdir("rt");
        let p = synth(&d, 1, 64);
        let shard = EngramShard::open(&p, 1).unwrap();
        assert_eq!(shard.n_rows(), 64);

        let tier = EngramTier::new(vec![shard], 8).unwrap();
        let ids = [5u64, 0, 63, 5];
        let raw = tier.gather(0, &ids).unwrap();
        assert_eq!(raw.len(), 4 * ENGRAM_ROW_BYTES);

        for (k, &r) in ids.iter().enumerate() {
            let row = &raw[k * ENGRAM_ROW_BYTES..(k + 1) * ENGRAM_ROW_BYTES];
            for (j, &b) in row[..ENGRAM_HEAD_DIM].iter().enumerate() {
                assert_eq!(b, (r as usize + j) as u8, "row {r} byte {j}");
            }
            let mut out = [0f32; ENGRAM_HEAD_DIM];
            dequant_row(row, &mut out).unwrap();
            // Spot-check one value against the format by hand: byte 0x38 is
            // exponent 7, mantissa 0 -> 1.0, scaled by 2^(scale - 127).
            let j = (0x38usize).wrapping_sub(r as usize) % ENGRAM_HEAD_DIM;
            if row[j] == 0x38 {
                let sc = row[ENGRAM_HEAD_DIM + j / ENGRAM_SCALE_GROUP] as i32 - 127;
                assert_eq!(out[j], exp2i(sc), "row {r} value {j}");
            }
        }
        std::fs::remove_dir_all(&d).ok();
    }

    /// Duplicate ids must collapse to one read and still rebuild in order.
    #[test]
    fn dedup_preserves_order() {
        let d = tmpdir("dedup");
        let p = synth(&d, 1, 32);
        let tier = EngramTier::new(vec![EngramShard::open(&p, 1).unwrap()], 4).unwrap();
        let ids = [7u64, 3, 7, 3, 7, 11];
        let (rows, inv) = tier.gather_dedup(0, &ids).unwrap();
        assert_eq!(
            rows.len() / ENGRAM_ROW_BYTES,
            3,
            "7/3/11 should dedup to three rows"
        );
        assert_eq!(inv, vec![0, 1, 0, 1, 0, 2]);
        let plain = tier.gather(0, &ids).unwrap();
        for (k, &iv) in inv.iter().enumerate() {
            let a = &rows[iv as usize * ENGRAM_ROW_BYTES..(iv as usize + 1) * ENGRAM_ROW_BYTES];
            let b = &plain[k * ENGRAM_ROW_BYTES..(k + 1) * ENGRAM_ROW_BYTES];
            assert_eq!(a, b, "dedup rebuilt entry {k} wrongly");
        }
        std::fs::remove_dir_all(&d).ok();
    }

    /// An out-of-range row is refused rather than reading past the tensor into the
    /// neighbouring scale plane, which would dequantize to plausible garbage.
    #[test]
    fn out_of_range_row_is_refused() {
        let d = tmpdir("oor");
        let p = synth(&d, 1, 16);
        let tier = EngramTier::new(vec![EngramShard::open(&p, 1).unwrap()], 2).unwrap();
        assert!(
            tier.gather(0, &[16]).is_err(),
            "row 16 of a 16-row table must be refused"
        );
        assert!(tier.gather(0, &[15]).is_ok());
        std::fs::remove_dir_all(&d).ok();
    }

    /// The DeepSeek engram reader asks `pread` for exactly the row bytes rather
    /// than an aligned block beyond them. This does not exercise Qwen4 PLE,
    /// whose sidecar format requires complete, padded pages.
    #[test]
    fn exact_row_read_accepts_eof_after_required_bytes_only() {
        let d = tmpdir("eof-boundary");
        let p = d.join("tail.bin");
        let bytes: Vec<u8> = (0..100u8).collect();
        std::fs::write(&p, &bytes).unwrap();
        let file = File::open(&p).unwrap();

        let mut complete = [0u8; 16];
        pread_exact(file.as_raw_fd(), &mut complete, 84).unwrap();
        assert_eq!(complete, bytes[84..100]);

        let mut truncated = [0u8; 17];
        let error = pread_exact(file.as_raw_fd(), &mut truncated, 84).unwrap_err();
        assert!(error.contains("unexpected EOF"), "{error}");

        drop(file);
        std::fs::remove_dir_all(&d).ok();
    }

    /// The header parse must reject a shard that does not hold the asked-for layer,
    /// rather than silently returning offsets for whatever it does hold.
    #[test]
    fn header_rejects_the_wrong_layer() {
        let d = tmpdir("wrong");
        let p = synth(&d, 1, 8);
        assert!(
            EngramShard::open(&p, 14).is_err(),
            "layer 14 is not in a layer-1 shard"
        );
        assert!(EngramShard::open(&p, 1).is_ok());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn header_rejects_bad_shape_and_truncated_extent() {
        let d = tmpdir("bad-hdr");

        // 1. Non-integer shape entry must fail rather than coerce to 0.
        let p_shape = d.join("bad-shape.safetensors");
        let hdr = r#"{"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":["oops",256],"data_offsets":[0,0]},"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[0,8],"data_offsets":[0,0]}}"#;
        let mut f = File::create(&p_shape).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        assert!(EngramShard::open(&p_shape, 1).is_err());

        // 2. Truncated file whose data_offsets extend past EOF must fail at open.
        let p_trunc = d.join("trunc.safetensors");
        let hdr2 = r#"{"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[4,256],"data_offsets":[0,1024]},"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[4,8],"data_offsets":[1024,1056]}}"#;
        let mut f2 = File::create(&p_trunc).unwrap();
        f2.write_all(&(hdr2.len() as u64).to_le_bytes()).unwrap();
        f2.write_all(hdr2.as_bytes()).unwrap();
        f2.write_all(&[0u8; 512]).unwrap();
        assert!(EngramShard::open(&p_trunc, 1).is_err());

        std::fs::remove_dir_all(&d).ok();
    }

    /// fp8_e4m3fn corner cases, checked against the format by hand.
    #[test]
    fn e4m3_table_matches_the_format() {
        let t = &*E4M3_TABLE;
        assert_eq!(t[0x00], 0.0);
        assert_eq!(t[0x38], 1.0); // exp 7, man 0
        assert_eq!(t[0x40], 2.0); // exp 8, man 0
        assert_eq!(t[0xB8], -1.0); // sign set
        assert_eq!(t[0x3C], 1.5); // exp 7, man 4 -> 1 + 4/8
        assert_eq!(t[0x7E], 448.0); // largest finite: exp 15, man 6
        assert!(t[0x7F].is_nan()); // the single NaN encoding
        assert!(t[0xFF].is_nan());
        assert_eq!(t[0x01], 2f32.powi(-9)); // smallest subnormal
    }
}
