// SPDX-License-Identifier: AGPL-3.0-only
//
// Phase-2 POSIX reference backend. Single pinned bounce buffer, `pread` +
// synchronous `copy_h_to_d_pinned` (`stream_sync` + `cuMemcpyHtoD_v2`) so each
// H→D transfer completes before the next `pread` reuses the bounce buffer.
// Slow-but-deterministic; used by tests as the oracle the io_uring backend is
// compared against.

use super::{ReadRequest, StorageBackend};
use crate::cuda_min::{PinnedBuffer, copy_h_to_d_pinned};
use crate::group::GroupKey;
use crate::layout::Layout;
use anyhow::{Context, Result, bail};

pub struct PosixBackend {
    layout: Layout,
    bounce: PinnedBuffer,
}

impl PosixBackend {
    pub fn new(layout: Layout) -> Result<Self> {
        let bounce = PinnedBuffer::new(layout.group_bytes() as usize)
            .context("alloc pinned bounce buffer")?;
        Ok(Self { layout, bounce })
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

pub(crate) fn pread_exact_retry(
    fd: libc::c_int,
    buf: *mut u8,
    bytes: usize,
    off: i64,
) -> Result<()> {
    let mut filled = 0usize;
    while filled < bytes {
        let cur_off = off
            .checked_add(i64::try_from(filled)?)
            .ok_or_else(|| anyhow::anyhow!("pread offset overflow"))?;
        // SAFETY: Caller guarantees `fd` is open and `buf[..bytes]` is writable.
        let n = unsafe {
            libc::pread(
                fd,
                buf.add(filled).cast::<libc::c_void>(),
                bytes - filled,
                cur_off,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pread {bytes}@{off} failed at +{filled}: {err}");
        }
        if n == 0 {
            bail!("pread {bytes}@{off} hit unexpected EOF after {filled} bytes");
        }
        filled += n as usize;
    }
    Ok(())
}

pub(super) fn pwrite_exact_retry(
    fd: libc::c_int,
    buf: *const u8,
    bytes: usize,
    off: i64,
) -> Result<()> {
    let mut written = 0usize;
    while written < bytes {
        let cur_off = off
            .checked_add(i64::try_from(written)?)
            .ok_or_else(|| anyhow::anyhow!("pwrite offset overflow"))?;
        // SAFETY: Caller guarantees `fd` is open and `buf[..bytes]` is readable.
        let n = unsafe {
            libc::pwrite(
                fd,
                buf.add(written).cast::<libc::c_void>(),
                bytes - written,
                cur_off,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pwrite {bytes}@{off} failed at +{written}: {err}");
        }
        if n == 0 {
            bail!("pwrite {bytes}@{off} returned 0 after {written} bytes");
        }
        written += n as usize;
    }
    Ok(())
}

impl StorageBackend for PosixBackend {
    fn read(&mut self, requests: &[ReadRequest], stream: u64) -> Result<()> {
        let bytes = self.layout.group_bytes() as usize;
        let bounce_ptr = self.bounce.as_mut_ptr().cast::<u8>();
        for req in requests {
            let fd = self.layout.fd(req.group.layer);
            let off = self.layout.offset(req.group) as i64;
            pread_exact_retry(fd, bounce_ptr, bytes, off)?;
            // The pinned bounce buffer is shared across all requests in this
            // call; `copy_h_to_d_pinned` drains `stream` and runs synchronous
            // `cuMemcpyHtoD_v2` so the transfer finishes before the next `pread`
            // overwrites the buffer. Phase-3 io_uring backend uses multiple
            // registered buffers and avoids this serialization.
            copy_h_to_d_pinned(req.dst_dev_ptr, self.bounce.pinned_slice(bytes)?, stream)?;
        }
        Ok(())
    }

    fn write_from_host(&mut self, key: GroupKey, src: &[u8]) -> Result<()> {
        let bytes = self.layout.group_bytes() as usize;
        if src.len() != bytes {
            bail!(
                "write_from_host: src len {} != group bytes {bytes}",
                src.len()
            );
        }
        // O_DIRECT requires page-aligned source. Stage through the pinned
        // bounce buffer (which is page-aligned per cuMemAllocHost contract).
        // SAFETY: `src` has length `bytes`, `self.bounce` was allocated with `bytes`
        // bytes, and the host slice and pinned bounce buffer do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.bounce.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        let fd = self.layout.fd(key.layer);
        let off = self.layout.offset(key) as i64;
        pwrite_exact_retry(fd, self.bounce.as_mut_ptr().cast::<u8>(), bytes, off)?;
        // fsync would be needed for crash durability; skipped for the test
        // path where the file is single-process / single-run.
        Ok(())
    }
}

impl PosixBackend {
    /// Test helper: drop the page cache for the layer files so subsequent
    /// reads actually hit NVMe (otherwise small tests trivially read from RAM).
    pub fn drop_pagecache(&self) {
        for layer in 0..self.layout.spec.num_layers {
            let fd = self.layout.fd(layer);
            // SAFETY: `fd` is a valid open file descriptor owned by `self.layout`;
            // `(0, 0, POSIX_FADV_DONTNEED)` advises the kernel on the full file.
            unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::{GroupLayout, KvKind};

    fn tempdir(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("atlas-storage-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    #[ignore = "requires GPU"]
    fn write_then_read_round_trip() {
        // CUDA must be initialised before any pinned-host allocation.
        let _ctx = crate::cuda_min::CudaCtx::new(0).expect("cuda init");
        let dir = tempdir("rt");
        let spec = GroupLayout::new(1, 2, 1, 16, 128, 2, 4096);
        let layout = Layout::create(&dir, spec).unwrap();
        let mut backend = PosixBackend::new(layout).unwrap();
        let bytes = backend.layout().group_bytes() as usize;
        let pat: Vec<u8> = (0..bytes).map(|i| (i & 0xFF) as u8).collect();
        let key = GroupKey::new(0, 1, 0, KvKind::V);
        backend.write_from_host(key, &pat).unwrap();
        backend.drop_pagecache();

        let dev = crate::cuda_min::DeviceBuffer::new(bytes).unwrap();
        let req = ReadRequest {
            group: key,
            dst_dev_ptr: dev.ptr(),
        };
        // Construct a stream from the (already-existing) ctx to satisfy the
        // backend signature.
        backend.read(&[req], _ctx.stream()).unwrap();
        let mut host_back = vec![0_u8; bytes];
        crate::cuda_min::copy_d_to_h(&mut host_back, dev.ptr(), _ctx.stream()).unwrap();
        assert_eq!(host_back, pat);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pread_and_pwrite_exact_retry_roundtrip_regular_file() {
        use std::os::fd::AsRawFd;

        let dir = tempdir("posix-retry");
        let path = dir.join("blob.bin");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let fd = file.as_raw_fd();
        let payload: Vec<u8> = (0..4096usize)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        pwrite_exact_retry(fd, payload.as_ptr(), payload.len(), 0).unwrap();

        let mut got = vec![0u8; payload.len()];
        pread_exact_retry(fd, got.as_mut_ptr(), got.len(), 0).unwrap();
        assert_eq!(got, payload);

        // Reading past EOF fails closed.
        assert!(pread_exact_retry(fd, got.as_mut_ptr(), got.len(), 4096).is_err());
        drop(file);
        std::fs::remove_dir_all(&dir).ok();
    }
}
