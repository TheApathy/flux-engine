// SPDX-License-Identifier: AGPL-3.0-only

//! CUDA Driver virtual memory management (VMM) backing for
//! [`SparseGpuBuffer`].
//!
//! [`CudaVmmSparseBuffer`] reserves a virtual address range with
//! `cuMemAddressReserve` and maps physical `cuMemCreate` slabs into it on
//! demand with `cuMemMap` + `cuMemSetAccess`. The VMM entry points are
//! resolved at run time from `libcuda.so.1` with `dlopen`/`dlsym`, so the crate
//! builds and links on hosts whose driver stub lacks them; on such hosts
//! [`CudaVmmSparseBuffer::new`] returns [`RuntimeError::Unavailable`].

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::sparse_buffer::{RuntimeError, SparseGpuBuffer, SparseLayout};

// ── CUDA driver ABI (mirrors `cuda.h`) ──

const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: u32 = 102;
const CU_MEM_ALLOCATION_TYPE_PINNED: u32 = 1;
const CU_MEM_HANDLE_TYPE_NONE: u32 = 0;
const CU_MEM_LOCATION_TYPE_DEVICE: u32 = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: u32 = 3;
const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: u32 = 1;

/// `CUmemLocation`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuMemLocation {
    kind: u32,
    id: i32,
}

/// Anonymous `allocFlags` member of `CUmemAllocationProp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuMemAllocFlags {
    compression_type: u8,
    gpu_direct_rdma_capable: u8,
    usage: u16,
    reserved: [u8; 4],
}

/// `CUmemAllocationProp`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuMemAllocationProp {
    kind: u32,
    requested_handle_types: u32,
    location: CuMemLocation,
    win32_handle_meta_data: *mut c_void,
    alloc_flags: CuMemAllocFlags,
}

/// `CUmemAccessDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuMemAccessDesc {
    location: CuMemLocation,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<CuMemAllocationProp>() == 32);
const _: () = assert!(std::mem::size_of::<CuMemAccessDesc>() == 12);

fn pinned_device_prop(device: i32) -> CuMemAllocationProp {
    CuMemAllocationProp {
        kind: CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
        location: CuMemLocation {
            kind: CU_MEM_LOCATION_TYPE_DEVICE,
            id: device,
        },
        win32_handle_meta_data: std::ptr::null_mut(),
        alloc_flags: CuMemAllocFlags::default(),
    }
}

type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut i32, u32, i32) -> i32;
type CuCtxGetDeviceFn = unsafe extern "C" fn(*mut i32) -> i32;
type CuMemGetAllocationGranularityFn =
    unsafe extern "C" fn(*mut usize, *const CuMemAllocationProp, u32) -> i32;
type CuMemAddressReserveFn = unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> i32;
type CuMemAddressFreeFn = unsafe extern "C" fn(u64, usize) -> i32;
type CuMemCreateFn = unsafe extern "C" fn(*mut u64, usize, *const CuMemAllocationProp, u64) -> i32;
type CuMemReleaseFn = unsafe extern "C" fn(u64) -> i32;
type CuMemMapFn = unsafe extern "C" fn(u64, usize, usize, u64, u64) -> i32;
type CuMemUnmapFn = unsafe extern "C" fn(u64, usize) -> i32;
type CuMemSetAccessFn = unsafe extern "C" fn(u64, usize, *const CuMemAccessDesc, usize) -> i32;

/// Driver VMM entry points resolved from `libcuda.so.1`.
struct CudaVmmApi {
    device_get_attribute: CuDeviceGetAttributeFn,
    ctx_get_device: CuCtxGetDeviceFn,
    mem_get_allocation_granularity: CuMemGetAllocationGranularityFn,
    mem_address_reserve: CuMemAddressReserveFn,
    mem_address_free: CuMemAddressFreeFn,
    mem_create: CuMemCreateFn,
    mem_release: CuMemReleaseFn,
    mem_map: CuMemMapFn,
    mem_unmap: CuMemUnmapFn,
    mem_set_access: CuMemSetAccessFn,
}

/// Opens `libcuda.so.1` for the life of the process.
///
/// The handle is intentionally never closed: the resolved function pointers in
/// [`CudaVmmApi`] live in a process-wide `OnceLock` and must stay valid.
fn open_libcuda() -> Result<*mut c_void, RuntimeError> {
    const LIB: &CStr = c"libcuda.so.1";
    // SAFETY: `LIB` is a valid NUL-terminated string. Loading libcuda runs its
    // initializers, which have no preconditions; the process already links it.
    let handle = unsafe { libc::dlopen(LIB.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(RuntimeError::Unavailable(
            "dlopen(libcuda.so.1) failed".into(),
        ));
    }
    Ok(handle)
}

/// Resolves `name` in `handle` and reinterprets it as the function pointer
/// type `F`.
///
/// # Safety
///
/// `handle` must be a live `dlopen` handle and `F` must be an
/// `unsafe extern "C" fn` type whose signature matches the C declaration of
/// `name` in `cuda.h`.
unsafe fn load_symbol<F: Copy>(handle: *mut c_void, name: &CStr) -> Result<F, RuntimeError> {
    // SAFETY: Caller guarantees `handle` is live; `name` is NUL-terminated.
    let sym = unsafe { libc::dlsym(handle, name.as_ptr()) };
    if sym.is_null() {
        return Err(RuntimeError::Unavailable(format!(
            "libcuda.so.1 lacks {}",
            name.to_string_lossy()
        )));
    }
    debug_assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
    // SAFETY: `sym` is a non-null code address of `name`, and the caller
    // guarantees `F` is a pointer-sized fn type with the matching C signature.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&sym) })
}

impl CudaVmmApi {
    fn load() -> Result<Self, RuntimeError> {
        let lib = open_libcuda()?;
        // SAFETY: `lib` is a live handle that is never closed, and each type
        // alias above matches the corresponding `cuda.h` prototype.
        unsafe {
            Ok(Self {
                device_get_attribute: load_symbol(lib, c"cuDeviceGetAttribute")?,
                ctx_get_device: load_symbol(lib, c"cuCtxGetDevice")?,
                mem_get_allocation_granularity: load_symbol(lib, c"cuMemGetAllocationGranularity")?,
                mem_address_reserve: load_symbol(lib, c"cuMemAddressReserve")?,
                mem_address_free: load_symbol(lib, c"cuMemAddressFree")?,
                mem_create: load_symbol(lib, c"cuMemCreate")?,
                mem_release: load_symbol(lib, c"cuMemRelease")?,
                mem_map: load_symbol(lib, c"cuMemMap")?,
                mem_unmap: load_symbol(lib, c"cuMemUnmap")?,
                mem_set_access: load_symbol(lib, c"cuMemSetAccess")?,
            })
        }
    }

    /// Process-wide, lazily loaded API table.
    fn get() -> Result<&'static Self, RuntimeError> {
        static API: OnceLock<Result<CudaVmmApi, RuntimeError>> = OnceLock::new();
        API.get_or_init(Self::load).as_ref().map_err(Clone::clone)
    }
}

fn check(call: &'static str, code: i32) -> Result<(), RuntimeError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(RuntimeError::Driver { call, code })
    }
}

/// Returns whether `device` supports CUDA virtual memory management.
///
/// # Errors
///
/// [`RuntimeError::Unavailable`] if the driver or its VMM symbols are missing,
/// or [`RuntimeError::Driver`] if the attribute query fails (for example
/// before `cuInit`).
pub fn vmm_supported(device: i32) -> Result<bool, RuntimeError> {
    let api = CudaVmmApi::get()?;
    let mut value = 0i32;
    // SAFETY: `value` is a valid out-pointer; the attribute id and device
    // ordinal are plain integers validated by the driver.
    let code = unsafe {
        (api.device_get_attribute)(
            &mut value,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            device,
        )
    };
    check("cuDeviceGetAttribute", code)?;
    Ok(value != 0)
}

/// Returns the device of the calling thread's current CUDA context.
///
/// # Errors
///
/// [`RuntimeError::Unavailable`] or [`RuntimeError::Driver`] (no current
/// context).
pub fn current_device() -> Result<i32, RuntimeError> {
    let api = CudaVmmApi::get()?;
    let mut device = 0i32;
    // SAFETY: `device` is a valid out-pointer.
    check("cuCtxGetDevice", unsafe {
        (api.ctx_get_device)(&mut device)
    })?;
    Ok(device)
}

/// A [`SparseGpuBuffer`] backed by the CUDA Driver VMM API.
///
/// Drop order is: unmap every chunk, release every physical handle, free the
/// virtual reservation.
#[derive(Debug)]
pub struct CudaVmmSparseBuffer {
    api: &'static CudaVmmApi,
    device: i32,
    base: u64,
    layout: SparseLayout,
    driver_granularity: usize,
    /// `handles[i]` is mapped at `base + i * chunk_bytes`.
    handles: Vec<u64>,
}

impl std::fmt::Debug for CudaVmmApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CudaVmmApi")
    }
}

impl CudaVmmSparseBuffer {
    /// Reserves `reserved_bytes` of virtual address space on `device` with
    /// physical chunks of `chunk_bytes` (rounded up to the driver's
    /// recommended granularity; `0` selects one granule). Nothing is
    /// physically committed until [`SparseGpuBuffer::map_until`].
    ///
    /// The driver must be initialized (`cuInit`) and a context for `device`
    /// should be current on the calling thread.
    ///
    /// # Errors
    ///
    /// [`RuntimeError::Unavailable`] if the driver lacks VMM or the device does
    /// not support it, [`RuntimeError::InvalidConfig`] for bad sizes, or
    /// [`RuntimeError::Driver`] if a driver call fails.
    pub fn new(
        device: i32,
        reserved_bytes: usize,
        chunk_bytes: usize,
    ) -> Result<Self, RuntimeError> {
        let api = CudaVmmApi::get()?;
        if !vmm_supported(device)? {
            return Err(RuntimeError::Unavailable(format!(
                "device {device} does not support virtual memory management"
            )));
        }
        let prop = pinned_device_prop(device);
        let mut granularity = 0usize;
        // SAFETY: `granularity` is a valid out-pointer and `prop` is a fully
        // initialized `CUmemAllocationProp` that outlives the call.
        let code = unsafe {
            (api.mem_get_allocation_granularity)(
                &mut granularity,
                &prop,
                CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        };
        check("cuMemGetAllocationGranularity", code)?;
        let layout = SparseLayout::new(reserved_bytes, chunk_bytes, granularity)?;

        let mut base = 0u64;
        // SAFETY: `base` is a valid out-pointer; size is a non-zero multiple of
        // the granularity, alignment is the chunk size (also a granularity
        // multiple), and a zero fixed address / zero flags let the driver
        // choose.
        let code = unsafe {
            (api.mem_address_reserve)(
                &mut base,
                layout.reserved_bytes(),
                layout.chunk_bytes(),
                0,
                0,
            )
        };
        check("cuMemAddressReserve", code)?;

        Ok(Self {
            api,
            device,
            base,
            layout,
            driver_granularity: granularity,
            handles: Vec::new(),
        })
    }

    /// Like [`new`](Self::new) on the current context's device.
    ///
    /// # Errors
    ///
    /// See [`current_device`] and [`new`](Self::new).
    pub fn on_current_device(
        reserved_bytes: usize,
        chunk_bytes: usize,
    ) -> Result<Self, RuntimeError> {
        Self::new(current_device()?, reserved_bytes, chunk_bytes)
    }

    /// Device ordinal backing the physical chunks.
    pub fn device(&self) -> i32 {
        self.device
    }

    /// Driver-recommended allocation granularity in bytes.
    pub fn driver_granularity(&self) -> usize {
        self.driver_granularity
    }

    /// Geometry of this buffer.
    pub fn layout(&self) -> SparseLayout {
        self.layout
    }

    fn chunk_ptr(&self, index: usize) -> u64 {
        self.base + self.layout.chunk_offset(index) as u64
    }

    /// Creates and maps physical chunk number `self.handles.len()`.
    fn map_next_chunk(&mut self, prop: &CuMemAllocationProp) -> Result<(), RuntimeError> {
        let chunk = self.layout.chunk_bytes();
        let mut handle = 0u64;
        // SAFETY: `handle` is a valid out-pointer, `chunk` is a granularity
        // multiple, `prop` is fully initialized, and flags must be zero.
        let code = unsafe { (self.api.mem_create)(&mut handle, chunk, prop, 0) };
        check("cuMemCreate", code)?;

        let ptr = self.chunk_ptr(self.handles.len());
        // SAFETY: `[ptr, ptr + chunk)` lies inside our reservation (callers
        // only map below `max_chunks`) and is currently unmapped; `handle` is
        // a live allocation of exactly `chunk` bytes; offset and flags are 0.
        let code = unsafe { (self.api.mem_map)(ptr, chunk, 0, handle, 0) };
        if let Err(err) = check("cuMemMap", code) {
            // SAFETY: `handle` was created above, is unmapped, and is not
            // stored anywhere else, so releasing it here is its only release.
            let _ = unsafe { (self.api.mem_release)(handle) };
            return Err(err);
        }
        self.handles.push(handle);
        Ok(())
    }

    /// Unmaps and releases chunks `[keep, handles.len())`, newest first.
    fn release_chunks_from(&mut self, keep: usize) -> Result<(), RuntimeError> {
        let chunk = self.layout.chunk_bytes();
        let mut first_err = None;
        while self.handles.len() > keep {
            let index = self.handles.len() - 1;
            let ptr = self.chunk_ptr(index);
            let handle = self.handles[index];
            // SAFETY: `[ptr, ptr + chunk)` is exactly the range `handle` was
            // mapped to in `map_next_chunk`; the trait contract requires the
            // caller to have retired device work touching it.
            let code = unsafe { (self.api.mem_unmap)(ptr, chunk) };
            if let Err(err) = check("cuMemUnmap", code) {
                // Leave the handle tracked so Drop retries; stop here to keep
                // the mapped region a dense prefix.
                return Err(first_err.unwrap_or(err));
            }
            self.handles.pop();
            // SAFETY: `handle` is now unmapped and removed from `handles`, so
            // this is its single release.
            let code = unsafe { (self.api.mem_release)(handle) };
            if let Err(err) = check("cuMemRelease", code) {
                first_err.get_or_insert(err);
            }
        }
        first_err.map_or(Ok(()), Err)
    }
}

impl SparseGpuBuffer for CudaVmmSparseBuffer {
    fn base_ptr(&self) -> u64 {
        self.base
    }

    fn reserved_bytes(&self) -> usize {
        self.layout.reserved_bytes()
    }

    fn chunk_bytes(&self) -> usize {
        self.layout.chunk_bytes()
    }

    fn mapped_bytes(&self) -> usize {
        self.layout.chunk_offset(self.handles.len())
    }

    fn map_until(&mut self, required_bytes: usize) -> Result<usize, RuntimeError> {
        let target = self.layout.chunks_for(required_bytes)?;
        let start = self.handles.len();
        if target <= start {
            return Ok(self.mapped_bytes());
        }
        let prop = pinned_device_prop(self.device);
        let mut result = Ok(());
        while self.handles.len() < target {
            result = self.map_next_chunk(&prop);
            if result.is_err() {
                break;
            }
        }
        if result.is_ok() {
            let access = CuMemAccessDesc {
                location: prop.location,
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            let new_ptr = self.chunk_ptr(start);
            let new_len = self.layout.chunk_offset(target - start);
            // SAFETY: `[new_ptr, new_ptr + new_len)` is fully mapped by the
            // loop above; `access` is one valid descriptor that outlives the
            // call.
            let code = unsafe { (self.api.mem_set_access)(new_ptr, new_len, &access, 1) };
            result = check("cuMemSetAccess", code);
        }
        match result {
            Ok(()) => Ok(self.mapped_bytes()),
            Err(err) => {
                // Roll back everything this call mapped; nothing has touched
                // the new chunks yet. A rollback failure is reported instead.
                self.release_chunks_from(start)?;
                Err(match err {
                    RuntimeError::Driver {
                        code: CUDA_ERROR_OUT_OF_MEMORY,
                        ..
                    } => RuntimeError::OutOfMemory {
                        requested: required_bytes,
                        mapped: self.mapped_bytes(),
                    },
                    other => other,
                })
            }
        }
    }

    fn trim_to(&mut self, keep_bytes: usize) -> Result<usize, RuntimeError> {
        let keep = keep_bytes
            .div_ceil(self.layout.chunk_bytes())
            .min(self.handles.len());
        self.release_chunks_from(keep)?;
        Ok(self.mapped_bytes())
    }
}

impl Drop for CudaVmmSparseBuffer {
    fn drop(&mut self) {
        // 1. cuMemUnmap + 2. cuMemRelease for every chunk, newest first.
        if let Err(err) = self.release_chunks_from(0) {
            tracing::warn!(%err, "CudaVmmSparseBuffer: failed to release physical chunks");
        }
        if !self.handles.is_empty() {
            // A chunk is still mapped; freeing the VA range under it is not
            // allowed, so leak the reservation rather than corrupt state.
            return;
        }
        // 3. cuMemAddressFree once nothing is mapped.
        // SAFETY: `base`/`reserved_bytes` are exactly the range returned by
        // `cuMemAddressReserve` in `new`, it is freed only here, and every
        // mapping inside it was removed above.
        let code = unsafe { (self.api.mem_address_free)(self.base, self.layout.reserved_bytes()) };
        if let Err(err) = check("cuMemAddressFree", code) {
            tracing::warn!(%err, "CudaVmmSparseBuffer: failed to free VA reservation");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    type CuInitFn = unsafe extern "C" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
    type CuPrimaryCtxRetainFn = unsafe extern "C" fn(*mut u64, i32) -> i32;
    type CuPrimaryCtxReleaseFn = unsafe extern "C" fn(i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "C" fn(u64) -> i32;
    type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
    type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;

    /// Test-only driver entry points for context setup and copies.
    struct TestDriver {
        init: CuInitFn,
        device_get: CuDeviceGetFn,
        primary_ctx_retain: CuPrimaryCtxRetainFn,
        primary_ctx_release: CuPrimaryCtxReleaseFn,
        ctx_set_current: CuCtxSetCurrentFn,
        memcpy_htod: CuMemcpyHtoDFn,
        memcpy_dtoh: CuMemcpyDtoHFn,
    }

    impl TestDriver {
        fn load() -> Result<Self, RuntimeError> {
            let lib = open_libcuda()?;
            // SAFETY: `lib` is live and never closed; aliases match `cuda.h`
            // (`_v2` names are what the header macros bind to).
            unsafe {
                Ok(Self {
                    init: load_symbol(lib, c"cuInit")?,
                    device_get: load_symbol(lib, c"cuDeviceGet")?,
                    primary_ctx_retain: load_symbol(lib, c"cuDevicePrimaryCtxRetain")?,
                    primary_ctx_release: load_symbol(lib, c"cuDevicePrimaryCtxRelease_v2")?,
                    ctx_set_current: load_symbol(lib, c"cuCtxSetCurrent")?,
                    memcpy_htod: load_symbol(lib, c"cuMemcpyHtoD_v2")?,
                    memcpy_dtoh: load_symbol(lib, c"cuMemcpyDtoH_v2")?,
                })
            }
        }
    }

    #[test]
    fn sparse_vmm_ffi_struct_layout_matches_cuda_h() {
        assert_eq!(std::mem::offset_of!(CuMemAllocationProp, location), 8);
        assert_eq!(
            std::mem::offset_of!(CuMemAllocationProp, win32_handle_meta_data),
            16
        );
        assert_eq!(std::mem::offset_of!(CuMemAllocationProp, alloc_flags), 24);
        assert_eq!(std::mem::offset_of!(CuMemAccessDesc, flags), 8);
    }

    /// Live GB10 check: reserve 64 MiB VA, map 4 MiB, round-trip a pattern,
    /// trim to zero, remap, and drop. Touches at most 4 MiB of device memory.
    /// Skips (passes) on hosts without a usable CUDA driver.
    #[test]
    fn sparse_vmm_live_map_copy_trim_drop() {
        let driver = match TestDriver::load() {
            Ok(driver) => driver,
            Err(err) => {
                eprintln!("[sparse_vmm_live] SKIP: {err}");
                return;
            }
        };
        // SAFETY: cuInit takes flags = 0 and is idempotent.
        if unsafe { (driver.init)(0) } != CUDA_SUCCESS {
            eprintln!("[sparse_vmm_live] SKIP: cuInit failed (no GPU?)");
            return;
        }
        let mut device = 0i32;
        // SAFETY: valid out-pointer, ordinal 0.
        assert_eq!(unsafe { (driver.device_get)(&mut device, 0) }, CUDA_SUCCESS);
        let mut ctx = 0u64;
        // SAFETY: valid out-pointer and device handle from cuDeviceGet.
        assert_eq!(
            unsafe { (driver.primary_ctx_retain)(&mut ctx, device) },
            CUDA_SUCCESS
        );
        // SAFETY: `ctx` is the primary context retained above.
        assert_eq!(unsafe { (driver.ctx_set_current)(ctx) }, CUDA_SUCCESS);

        if !vmm_supported(device).unwrap() {
            eprintln!("[sparse_vmm_live] SKIP: device {device} lacks VMM support");
            // SAFETY: balances the retain above.
            unsafe { (driver.primary_ctx_release)(device) };
            return;
        }

        {
            let mut buf = CudaVmmSparseBuffer::on_current_device(64 * MIB, 0).unwrap();
            let gran = buf.driver_granularity();
            let base = buf.base_ptr();
            assert_eq!(buf.reserved_bytes() % gran, 0);
            assert_eq!(buf.mapped_bytes(), 0);
            assert!(buf.chunk_bytes() <= 4 * MIB, "granularity {gran} too large");

            let mapped = buf.map_until(4 * MIB).unwrap();
            assert_eq!(mapped, 4 * MIB);
            let granules = mapped / gran;

            let pattern: Vec<u8> = (0..mapped).map(|i| (i * 31 + 7) as u8).collect();
            // SAFETY: `[base, base + mapped)` is mapped read/write on this
            // device and `pattern` holds `mapped` readable bytes.
            let code = unsafe { (driver.memcpy_htod)(base, pattern.as_ptr().cast(), mapped) };
            assert_eq!(code, CUDA_SUCCESS);
            let mut readback = vec![0u8; mapped];
            // SAFETY: same mapped range; `readback` holds `mapped` writable
            // bytes. The synchronous copy completes before returning.
            let code = unsafe { (driver.memcpy_dtoh)(readback.as_mut_ptr().cast(), base, mapped) };
            assert_eq!(code, CUDA_SUCCESS);
            assert_eq!(readback, pattern, "VMM HtoD/DtoH pattern mismatch");

            assert_eq!(buf.trim_to(0).unwrap(), 0);
            // Remap reuses the same virtual base.
            assert_eq!(buf.map_until(gran).unwrap(), buf.chunk_bytes());
            assert_eq!(buf.base_ptr(), base);
            assert_eq!(buf.trim_to(0).unwrap(), 0);
            assert!(matches!(
                buf.map_until(64 * MIB + 1),
                Err(RuntimeError::ExceedsReservation { .. })
            ));
            eprintln!(
                "[sparse_vmm_live] PASS device={device} base=0x{base:x} reserved={} MiB \
                 granularity={} KiB chunk={} KiB mapped={} MiB ({granules} granules) \
                 pattern round-trip OK, trim_to(0) OK",
                buf.reserved_bytes() / MIB,
                gran / 1024,
                buf.chunk_bytes() / 1024,
                mapped / MIB,
            );
        } // Drop: unmap, release, free VA.

        // SAFETY: balances the retain above; the buffer has been dropped.
        unsafe { (driver.primary_ctx_release)(device) };
    }
}
