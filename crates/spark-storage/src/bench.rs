// SPDX-License-Identifier: AGPL-3.0-only
//
// Phase-0 micro-benchmarks for the storage layer. Three paths:
//   1. cuFile (compat or GDS, depending on nvidia-fs availability)
//   2. io_uring + pinned-host bounce + cuMemcpyHtoDAsync
//   3. POSIX pread + cuMemcpyHtoDAsync (floor for comparison)
//
// All benchmarks read from a pre-allocated test file with O_DIRECT, into a
// device or pinned-host buffer of `BUF_BYTES` size, with sequential 4 MiB and
// random 64 KiB workloads. Results in MiB/s.

use anyhow::{Context, Result, bail};
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::Instant;

use crate::cuda_min::{CudaCtx, DeviceBuffer, PinnedBuffer, copy_h_to_d_pinned};

pub const SEQ_IO_BYTES: usize = 4 * 1024 * 1024;
pub const RAND_IO_BYTES: usize = 64 * 1024;
pub const SEQ_ITERS: usize = 64;
pub const RAND_ITERS: usize = 1024;

#[derive(Debug, Clone, Copy)]
pub struct BenchResult {
    pub mib_per_sec: f64,
    pub iters: usize,
    pub bytes_per_io: usize,
}

fn open_o_direct(path: &Path) -> Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .with_context(|| format!("open O_DIRECT {}", path.display()))
}

fn drop_pagecache(fd: RawFd) {
    // SAFETY: `fd` is a valid open file descriptor borrowed from the caller's `File`.
    unsafe {
        libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

/// Validate benchmark buffer and file extents and return the number of sequential
/// `io_bytes`-sized slots that fit inside `file_bytes` (`>= 1`).
fn validate_bench_bounds(
    file_bytes: u64,
    dev_bytes: usize,
    pinned_bytes: Option<usize>,
    io_bytes: usize,
) -> Result<usize> {
    anyhow::ensure!(io_bytes > 0, "benchmark io_bytes must be > 0");
    anyhow::ensure!(
        io_bytes <= u32::MAX as usize,
        "benchmark io_bytes ({io_bytes}) exceeds u32::MAX"
    );
    anyhow::ensure!(
        io_bytes <= dev_bytes,
        "benchmark io_bytes ({io_bytes}) exceeds device buffer size ({dev_bytes})"
    );
    if let Some(pinned_len) = pinned_bytes {
        anyhow::ensure!(
            io_bytes <= pinned_len,
            "benchmark io_bytes ({io_bytes}) exceeds pinned host buffer size ({pinned_len})"
        );
    }
    anyhow::ensure!(
        file_bytes >= io_bytes as u64,
        "benchmark file size ({file_bytes}) is smaller than io_bytes ({io_bytes})"
    );
    let seq_slots = (file_bytes / io_bytes as u64).max(1) as usize;
    Ok(seq_slots)
}

fn seq_offset(seq_slots: usize, io_bytes: usize, i: usize) -> u64 {
    ((i % seq_slots) as u64) * (io_bytes as u64)
}

fn rand_offset(file_bytes: u64, io_bytes: usize, i: usize) -> u64 {
    let max = file_bytes.saturating_sub(io_bytes as u64) / RAND_IO_BYTES as u64;
    let pseudo = (i as u64).wrapping_mul(2_654_435_761) % max.max(1);
    pseudo * RAND_IO_BYTES as u64
}

/// RAII guard for `bench_cufile` handle & optional buffer registration.
struct CuFileBenchGuard<'a> {
    cufile: &'a cufile_sys::CuFile,
    handle: cufile_sys::CUfileHandle_t,
    buf_ptr: Option<*const c_void>,
}

impl Drop for CuFileBenchGuard<'_> {
    fn drop(&mut self) {
        if let Some(ptr) = self.buf_ptr {
            // SAFETY: `ptr` was successfully registered via `cufile.buf_register`
            // and is deregistered once here before handle deregistration.
            unsafe {
                let _ = self.cufile.buf_deregister(ptr);
            }
        }
        // SAFETY: `self.handle` was successfully registered via `cufile.handle_register`
        // and is deregistered once here.
        unsafe {
            self.cufile.handle_deregister(self.handle);
        }
    }
}

/// RAII guard ensuring any submitted SQPOLL `io_uring` read completes or is
/// synchronously drained before `&mut PinnedBuffer` is reused or dropped.
struct BenchRingGuard<'a> {
    ring: &'a mut io_uring::IoUring,
    in_flight: usize,
}

impl Drop for BenchRingGuard<'_> {
    fn drop(&mut self) {
        if self.in_flight == 0 {
            return;
        }
        let _ = self
            .ring
            .submitter()
            .register_sync_cancel(None, io_uring::types::CancelBuilder::any());
        while self.in_flight > 0 {
            let popped = self.ring.completion().count();
            self.in_flight = self.in_flight.saturating_sub(popped);
            if self.in_flight == 0 {
                return;
            }
            match self.ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    eprintln!(
                        "fatal: bench_io_uring failed to drain {} in-flight SQE(s) on exit ({e}); aborting before pinned buffer reuse/drop",
                        self.in_flight
                    );
                    std::process::abort();
                }
            }
        }
    }
}

pub fn bench_cufile(
    cufile: &cufile_sys::CuFile,
    fd: RawFd,
    file_bytes: u64,
    dev: &DeviceBuffer,
    io_bytes: usize,
    iters: usize,
    sequential: bool,
) -> Result<BenchResult> {
    use cufile_sys::*;
    let seq_slots = validate_bench_bounds(file_bytes, dev.bytes(), None, io_bytes)?;
    let mut descr = CUfileDescr_t {
        type_: CU_FILE_HANDLE_TYPE_OPAQUE_FD,
        handle: CUfileDescrHandle::from_fd(fd),
        fs_ops: std::ptr::null(),
    };
    let mut handle: CUfileHandle_t = std::ptr::null_mut();
    // SAFETY: `cufile` is a loaded `CuFile` table, `&mut handle` is a valid out-pointer,
    // and `&mut descr` is an initialized `CUfileDescr_t` wrapping open `fd`.
    let err = unsafe { cufile.handle_register(&mut handle, &mut descr) };
    if err.err != CU_FILE_SUCCESS {
        bail!(
            "cuFileHandleRegister failed: {} ({})",
            err.err,
            err_to_str(err.err)
        );
    }
    let mut guard = CuFileBenchGuard {
        cufile,
        handle,
        buf_ptr: None,
    };
    // SAFETY: `dev.ptr()` points to a valid CUDA device allocation of `dev.bytes()` bytes.
    let reg_err = unsafe { cufile.buf_register(dev.ptr() as *const c_void, dev.bytes(), 0) };
    if reg_err.err == CU_FILE_SUCCESS {
        guard.buf_ptr = Some(dev.ptr() as *const c_void);
    } else {
        tracing::warn!(
            "cuFileBufRegister failed ({} / {}); continuing without pre-registered device buffer",
            reg_err.err,
            err_to_str(reg_err.err)
        );
    }
    let t = Instant::now();
    for i in 0..iters {
        let base_off = if sequential {
            seq_offset(seq_slots, io_bytes, i) as i64
        } else {
            rand_offset(file_bytes, io_bytes, i) as i64
        };
        let mut done = 0usize;
        while done < io_bytes {
            let cur_off = base_off + done as i64;
            let rem = io_bytes - done;
            // SAFETY: `guard.handle` is registered above, `dev.ptr()` spans at least
            // `io_bytes` device bytes (validated above), and `cur_off + rem <= file_bytes`.
            let n = unsafe {
                cufile.read(
                    guard.handle,
                    dev.ptr() as *mut c_void,
                    rem,
                    cur_off as _,
                    done as _,
                )
            };
            if n < -CUFILEOP_BASE_ERR as isize {
                let cufile_err = (-n) as i32;
                bail!(
                    "cuFileRead failed with CUfileOpError {cufile_err} ({})",
                    err_to_str(cufile_err)
                );
            }
            if n == -1 {
                let os_err = std::io::Error::last_os_error();
                if os_err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                bail!("cuFileRead failed with POSIX errno: {os_err}");
            }
            if n <= 0 {
                bail!("cuFileRead returned {n} after {done}/{io_bytes} bytes");
            }
            done += n as usize;
        }
    }
    let dt = t.elapsed().as_secs_f64();
    drop(guard);
    let bytes = (io_bytes * iters) as f64;
    Ok(BenchResult {
        mib_per_sec: bytes / dt / (1024.0 * 1024.0),
        iters,
        bytes_per_io: io_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn bench_io_uring(
    ctx: &CudaCtx,
    fd: RawFd,
    file_bytes: u64,
    pinned: &mut PinnedBuffer,
    dev: &DeviceBuffer,
    io_bytes: usize,
    iters: usize,
    sequential: bool,
) -> Result<BenchResult> {
    use io_uring::{IoUring, opcode, types};
    let seq_slots = validate_bench_bounds(file_bytes, dev.bytes(), Some(pinned.len()), io_bytes)?;
    anyhow::ensure!(
        io_bytes <= i32::MAX as usize,
        "bench_io_uring io_bytes ({io_bytes}) exceeds i32::MAX"
    );
    let mut ring = IoUring::builder()
        .setup_sqpoll(2_000)
        .build(64)
        .context("io_uring setup_sqpoll")?;
    let mut guard = BenchRingGuard {
        ring: &mut ring,
        in_flight: 0,
    };
    let t = Instant::now();
    let chunk = io_bytes;
    let host_ptr = pinned.as_mut_ptr().cast::<u8>();
    for i in 0..iters {
        let base_off = if sequential {
            seq_offset(seq_slots, chunk, i)
        } else {
            rand_offset(file_bytes, chunk, i)
        };
        let mut done = 0usize;
        while done < chunk {
            let rem = (chunk - done) as u32;
            // SAFETY: `done < chunk <= pinned.len()` validated above.
            let dst = unsafe { host_ptr.add(done) };
            let read_e = opcode::Read::new(types::Fd(fd), dst, rem)
                .offset(base_off + done as u64)
                .build()
                .user_data(0);
            // SAFETY: `fd` is open, `dst..dst+rem` lies inside `pinned`, and
            // `BenchRingGuard` guarantees all submitted SQEs are drained before
            // `bench_io_uring` returns or drops `pinned`.
            unsafe {
                guard
                    .ring
                    .submission()
                    .push(&read_e)
                    .map_err(|_| anyhow::anyhow!("sq full"))?
            };
            guard.in_flight += 1;
            loop {
                match guard.ring.submit_and_wait(1) {
                    Ok(_) => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e).context("io_uring submit_and_wait"),
                }
            }
            let res = {
                let mut cq = guard.ring.completion();
                let entry: io_uring::cqueue::Entry = cq.next().expect("cqe");
                guard.in_flight = guard.in_flight.saturating_sub(1);
                entry.result()
            };
            if res == -libc::EINTR {
                continue;
            }
            if res <= 0 {
                bail!("io_uring read returned {res} after {done}/{chunk} bytes");
            }
            done += res as usize;
        }
        copy_h_to_d_pinned(dev.ptr(), pinned.pinned_slice(chunk)?, ctx.stream())?;
    }
    let dt = t.elapsed().as_secs_f64();
    let bytes = (io_bytes * iters) as f64;
    Ok(BenchResult {
        mib_per_sec: bytes / dt / (1024.0 * 1024.0),
        iters,
        bytes_per_io: io_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn bench_posix(
    ctx: &CudaCtx,
    fd: RawFd,
    file_bytes: u64,
    pinned: &mut PinnedBuffer,
    dev: &DeviceBuffer,
    io_bytes: usize,
    iters: usize,
    sequential: bool,
) -> Result<BenchResult> {
    let seq_slots = validate_bench_bounds(file_bytes, dev.bytes(), Some(pinned.len()), io_bytes)?;
    let host_ptr = pinned.as_mut_ptr().cast::<u8>();
    let t = Instant::now();
    for i in 0..iters {
        let off = if sequential {
            seq_offset(seq_slots, io_bytes, i) as i64
        } else {
            rand_offset(file_bytes, io_bytes, i) as i64
        };
        crate::backend::posix::pread_exact_retry(fd, host_ptr, io_bytes, off)?;
        copy_h_to_d_pinned(dev.ptr(), pinned.pinned_slice(io_bytes)?, ctx.stream())?;
    }
    let dt = t.elapsed().as_secs_f64();
    let bytes = (io_bytes * iters) as f64;
    Ok(BenchResult {
        mib_per_sec: bytes / dt / (1024.0 * 1024.0),
        iters,
        bytes_per_io: io_bytes,
    })
}

pub fn open_test_file(path: &Path) -> Result<(std::fs::File, u64)> {
    let f = open_o_direct(path)?;
    let len = f.metadata()?.len();
    drop_pagecache(f.as_raw_fd());
    Ok((f, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_bench_bounds_rejects_invalid_extents_and_wraps_seq_slots() {
        assert!(validate_bench_bounds(4096, 4096, Some(4096), 0).is_err());
        assert!(validate_bench_bounds(4096, 2048, Some(4096), 4096).is_err());
        assert!(validate_bench_bounds(4096, 4096, Some(2048), 4096).is_err());
        assert!(validate_bench_bounds(2048, 4096, Some(4096), 4096).is_err());

        let slots = validate_bench_bounds(12 * 1024, 4096, Some(4096), 4096).unwrap();
        assert_eq!(slots, 3);
        assert_eq!(seq_offset(slots, 4096, 0), 0);
        assert_eq!(seq_offset(slots, 4096, 2), 8192);
        assert_eq!(seq_offset(slots, 4096, 3), 0);
        assert_eq!(rand_offset(4096, 4096, 7), 0);
    }
}
