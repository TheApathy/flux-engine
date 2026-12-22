// SPDX-License-Identifier: AGPL-3.0-only
//
// Minimal CUDA driver FFI for the Phase-0 probe. Intentionally separate from
// spark-runtime's `cuda_backend.rs` so the probe binary doesn't pull in the
// full Atlas runtime / kernel registry. Only the symbols the probe needs.

use anyhow::{Result, bail};

#[path = "cuda_host_copy.rs"]
mod cuda_host_copy;
pub use cuda_host_copy::*;

// Re-export the helpers that used to live here, keeping
// `cuda_min::{CudaModule, CudaEvent, launch_kernel}` paths working after the
// split into `cuda_module.rs`.
pub use crate::cuda_module::{CudaEvent, CudaModule, launch_kernel};

// SAFETY: External symbol signatures match the 64-bit CUDA Driver API C ABI in `cuda.h`.
unsafe extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    fn cuCtxCreate_v2(pctx: *mut u64, flags: u32, dev: i32) -> i32;
    fn cuCtxDestroy_v2(ctx: u64) -> i32;
    fn cuMemAlloc_v2(dptr: *mut u64, bytesize: usize) -> i32;
    fn cuMemFree_v2(dptr: u64) -> i32;
    fn cuMemsetD8Async(dst: u64, uc: u8, n: usize, stream: u64) -> i32;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuStreamCreate(phStream: *mut u64, flags: u32) -> i32;
    fn cuStreamDestroy_v2(stream: u64) -> i32;
    fn cuStreamSynchronize(stream: u64) -> i32;
}

/// Query the current context's free/total HBM in bytes. Used by HSS install
/// preflight to fail fast with an actionable error before a multi-GB
/// `cuMemAlloc` blows up cryptically. Phase-7 follow-up to PR #47.
pub fn mem_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: `&mut free` and `&mut total` are valid aligned `usize` out-pointers.
    let s = unsafe { cuMemGetInfo_v2(&mut free, &mut total) };
    if s != 0 {
        bail!("cuMemGetInfo_v2 failed: {s}");
    }
    Ok((free, total))
}

pub struct CudaCtx {
    ctx: u64,
    stream: u64,
}

impl CudaCtx {
    /// Raw `CUcontext` handle owned by this wrapper.
    #[must_use]
    pub const fn ctx(&self) -> u64 {
        self.ctx
    }

    /// Raw `CUstream` handle owned by this wrapper.
    #[must_use]
    pub const fn stream(&self) -> u64 {
        self.stream
    }

    pub fn new(ordinal: i32) -> Result<Self> {
        // SAFETY: All out-pointers (`&mut dev`, `&mut ctx`, `&mut stream`) are valid
        // aligned locals, and `ctx` is destroyed if `cuStreamCreate` fails.
        unsafe {
            let s = cuInit(0);
            if s != 0 {
                bail!("cuInit failed: {s}");
            }
            let mut dev = 0i32;
            let s = cuDeviceGet(&mut dev, ordinal);
            if s != 0 {
                bail!("cuDeviceGet({ordinal}) failed: {s}");
            }
            let mut ctx = 0u64;
            let s = cuCtxCreate_v2(&mut ctx, 0, dev);
            if s != 0 {
                bail!("cuCtxCreate failed: {s}");
            }
            let mut stream = 0u64;
            let s = cuStreamCreate(&mut stream, 0);
            if s != 0 {
                cuCtxDestroy_v2(ctx);
                bail!("cuStreamCreate failed: {s}");
            }
            Ok(Self { ctx, stream })
        }
    }
}

impl Drop for CudaCtx {
    fn drop(&mut self) {
        // SAFETY: `self` exclusively owns `self.stream` and `self.ctx` and destroys
        // the stream before its owning context exactly once during `Drop`.
        unsafe {
            let _ = cuStreamDestroy_v2(self.stream);
            let _ = cuCtxDestroy_v2(self.ctx);
        }
    }
}

pub struct DeviceBuffer {
    ptr: u64,
    bytes: usize,
}

impl DeviceBuffer {
    /// Raw `CUdeviceptr` owned by this allocation.
    #[must_use]
    pub const fn ptr(&self) -> u64 {
        self.ptr
    }

    /// Size of this device allocation in bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn new(bytes: usize) -> Result<Self> {
        let mut p = 0u64;
        // SAFETY: `&mut p` is a valid aligned `CUdeviceptr` out-pointer in the active context.
        let s = unsafe { cuMemAlloc_v2(&mut p, bytes) };
        if s != 0 {
            bail!("cuMemAlloc_v2({bytes}) failed: {s}");
        }
        Ok(Self { ptr: p, bytes })
    }

    /// Asynchronously zero-initialize the entire device allocation on `stream`.
    pub fn zero_on_stream(&self, stream: u64) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` is a live device allocation of `self.bytes` bytes owned by
        // `self`, and `stream` is `0` or a live `CUstream` in the active CUDA context.
        let s = unsafe { cuMemsetD8Async(self.ptr, 0, self.bytes, stream) };
        if s != 0 {
            bail!("cuMemsetD8Async({}) failed: {s}", self.bytes);
        }
        Ok(())
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated via `cuMemAlloc_v2` and is freed once during `Drop`.
        unsafe {
            let _ = cuMemFree_v2(self.ptr);
        }
    }
}

pub fn stream_sync(stream: u64) -> Result<()> {
    // SAFETY: `stream` is `0` or a live `CUstream` handle in the active CUDA context.
    let s = unsafe { cuStreamSynchronize(stream) };
    if s != 0 {
        bail!("cuStreamSynchronize failed: {s}");
    }
    Ok(())
}
