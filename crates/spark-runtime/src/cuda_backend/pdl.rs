// SPDX-License-Identifier: AGPL-3.0-only

//! CUDA 12/13 Programmatic Dependent Launch (`PDL`) driver wrapper.
//!
//! Resolves `cuLaunchKernelEx` and companion CUDA Driver API entry points at
//! run time from `libcuda.so.1` via `dlopen`/`dlsym`, matching
//! [`super::vmm_sparse`]. When PDL is disabled ([`PdlMode::Off`]) or
//! unsupported by the active device or driver stub, [`launch_kernel_pdl`]
//! falls back cleanly to standard `cuLaunchKernel` dispatch.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::str::FromStr;
use std::sync::OnceLock;

use crate::gpu::KernelArg;

// ── CUDA driver ABI constants (mirrors `cuda.h`) ──

/// `CUDA_SUCCESS` (`cuda.h`).
const CUDA_SUCCESS: i32 = 0;
/// `CUDA_ERROR_INVALID_VALUE` (`cuda.h`), returned by `cuFuncGetParamInfo`
/// once `paramIndex` reaches the kernel's parameter count.
const CUDA_ERROR_INVALID_VALUE: i32 = 1;
/// `CUDA_ERROR_NOT_SUPPORTED` (`cuda.h`), returned if a driver rejects an
/// extended launch attribute on unsupported hardware.
const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` (`cuda.h`).
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: u32 = 75;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` (`cuda.h`).
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: u32 = 76;
/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` (`cuda.h`).
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
/// Default per-block dynamic shared memory ceiling (48 KiB) before explicit
/// `cuFuncSetAttribute` opt-in is required by CUDA.
const DEFAULT_MAX_DYNAMIC_SHARED_MEM_BYTES: u32 = 48 * 1024;
/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (`cuda.h`).
///
/// In `CUlaunchAttributeID` (`cuda.h`), `3` is
/// `CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY` (a stream attribute), whereas
/// `6` is `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`
/// (`cudaLaunchAttributeProgrammaticStreamSerialization`), whose union payload
/// `programmaticStreamSerializationAllowed` is a C `int` (`1` = enabled).
const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;
/// Minimum CUDA compute capability major version supporting PDL in hardware
/// (Hopper `9.0`, Blackwell `10.0` / `12.0`, GB10 `12.1`).
const PDL_MIN_COMPUTE_MAJOR: u32 = 9;
/// Maximum inline kernel argument count stored on the stack without allocation.
const INLINE_KERNEL_ARGS: usize = 32;
/// Maximum parameter count tracked inline by [`ParamSignature`].
const MAX_TRACKED_PARAMS: usize = 64;
/// Maximum byte width supported per scalar [`KernelArg::Bytes`] slot.
const MAX_SCALAR_SLOT_BYTES: usize = 8;

/// `CUlaunchAttribute` (`cuda.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuLaunchAttribute {
    id: u32,
    pad: [u8; 4],
    value_words: [u64; 8],
}

impl CuLaunchAttribute {
    const fn programmatic_stream_serialization() -> Self {
        let mut value_words = [0u64; 8];
        // `value.programmaticStreamSerializationAllowed = 1` (`int` in `CUlaunchAttributeValue`).
        value_words[0] = 1;
        Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0u8; 4],
            value_words,
        }
    }
}

/// `CUlaunchConfig` (`cuda.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuLaunchConfig {
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    h_stream: *mut c_void,
    attrs: *mut CuLaunchAttribute,
    num_attrs: u32,
}

const _: () = assert!(std::mem::size_of::<CuLaunchAttribute>() == 72);
const _: () = assert!(std::mem::size_of::<CuLaunchConfig>() == 56);

type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut i32, u32, i32) -> i32;
type CuCtxGetDeviceFn = unsafe extern "C" fn(*mut i32) -> i32;
type CuFuncSetAttributeFn = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;
type CuFuncGetParamInfoFn = unsafe extern "C" fn(*mut c_void, usize, *mut usize, *mut usize) -> i32;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type CuLaunchKernelExFn = unsafe extern "C" fn(
    *const CuLaunchConfig,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

/// Dynamically resolved CUDA Driver API table for PDL capability queries and launches.
struct CudaPdlApi {
    device_get_attribute: CuDeviceGetAttributeFn,
    ctx_get_device: CuCtxGetDeviceFn,
    func_set_attribute: CuFuncSetAttributeFn,
    func_get_param_info: Option<CuFuncGetParamInfoFn>,
    module_load_data: CuModuleLoadDataFn,
    module_unload: CuModuleUnloadFn,
    module_get_function: CuModuleGetFunctionFn,
    launch_kernel: CuLaunchKernelFn,
    launch_kernel_ex: Option<CuLaunchKernelExFn>,
}

impl fmt::Debug for CudaPdlApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaPdlApi")
            .field("has_launch_kernel_ex", &self.launch_kernel_ex.is_some())
            .field(
                "has_func_get_param_info",
                &self.func_get_param_info.is_some(),
            )
            .finish()
    }
}

/// Errors returned by CUDA PDL configuration, capability queries, and launches.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PdlError {
    /// `libcuda.so.1` or a required CUDA Driver symbol could not be loaded.
    Unavailable(String),
    /// `FLUX_CUDA_PDL` or `ATLAS_CUDA_PDL` contained an unrecognized value.
    InvalidMode(String),
    /// Invalid launch geometry, null handle, or mismatched kernel arguments.
    InvalidConfig(&'static str),
    /// A CUDA Driver API call failed with a non-zero `CUresult`.
    Driver {
        /// Driver entry point name.
        call: &'static str,
        /// Raw `CUresult` error code.
        code: i32,
    },
}

impl fmt::Display for PdlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(msg) => write!(f, "cuda pdl driver unavailable: {msg}"),
            Self::InvalidMode(raw) => write!(
                f,
                "invalid pdl mode '{raw}' (expected 0/off/false, 1/on/force, or auto)"
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid pdl launch configuration: {msg}"),
            Self::Driver { call, code } => write!(f, "{call} failed with cuda status {code}"),
        }
    }
}

impl std::error::Error for PdlError {}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<PdlError>();
};

/// Policy controlling CUDA Programmatic Dependent Launch (`PDL`) selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PdlMode {
    /// Disable PDL and always launch via `cuLaunchKernel`.
    Off,
    /// Enable PDL automatically on compute capability `>= 9.0` when
    /// `cuLaunchKernelEx` is available; fall back to `cuLaunchKernel` otherwise.
    #[default]
    Auto,
    /// Request `cuLaunchKernelEx` with programmatic stream serialization without
    /// gating on the compute-capability check, falling back to `cuLaunchKernel`
    /// only if the driver lacks `cuLaunchKernelEx` or reports `NOT_SUPPORTED`.
    Force,
}

impl PdlMode {
    /// Returns the default [`PdlMode::Auto`] policy.
    #[must_use]
    pub const fn new() -> Self {
        Self::Auto
    }

    /// Parses the active [`PdlMode`] from `FLUX_CUDA_PDL`, falling back to
    /// `ATLAS_CUDA_PDL`, and defaulting to [`PdlMode::Auto`] when neither is set.
    ///
    /// # Errors
    ///
    /// Returns [`PdlError::InvalidMode`] if the selected environment variable is
    /// set to an unrecognized non-empty value.
    pub fn from_env() -> Result<Self, PdlError> {
        let flux = std::env::var("FLUX_CUDA_PDL").ok();
        let atlas = std::env::var("ATLAS_CUDA_PDL").ok();
        Self::from_env_values(flux.as_deref(), atlas.as_deref())
    }

    /// Resolves [`PdlMode`] from explicit `FLUX_CUDA_PDL` and `ATLAS_CUDA_PDL`
    /// string values (`FLUX_CUDA_PDL` takes precedence when non-empty).
    ///
    /// # Errors
    ///
    /// Returns [`PdlError::InvalidMode`] if the effective value cannot be parsed.
    pub fn from_env_values(
        flux_cuda_pdl: Option<&str>,
        atlas_cuda_pdl: Option<&str>,
    ) -> Result<Self, PdlError> {
        if let Some(raw) = flux_cuda_pdl.map(str::trim).filter(|s| !s.is_empty()) {
            return raw.parse();
        }
        if let Some(raw) = atlas_cuda_pdl.map(str::trim).filter(|s| !s.is_empty()) {
            return raw.parse();
        }
        Ok(Self::Auto)
    }
}

impl FromStr for PdlMode {
    type Err = PdlError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed == "0"
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("no")
            || trimmed.eq_ignore_ascii_case("disable")
            || trimmed.eq_ignore_ascii_case("disabled")
        {
            return Ok(Self::Off);
        }
        if trimmed == "1"
            || trimmed.eq_ignore_ascii_case("on")
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("force")
        {
            return Ok(Self::Force);
        }
        Err(PdlError::InvalidMode(trimmed.to_owned()))
    }
}

impl fmt::Display for PdlMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Force => "force",
        };
        f.write_str(label)
    }
}

/// CUDA device compute capability `(major, minor)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeCapability {
    /// Major architecture revision (for example `9` on Hopper, `12` on GB10).
    pub major: u32,
    /// Minor architecture revision (for example `0` on SM90, `1` on SM121).
    pub minor: u32,
}

impl ComputeCapability {
    /// Constructs a compute capability pair `(major, minor)`.
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Returns `true` when the architecture supports hardware Programmatic
    /// Dependent Launch (`major >= 9`: Hopper `9.0`, Blackwell `10.0`/`12.0`,
    /// GB10 `12.1`).
    #[must_use]
    pub const fn supports_pdl(self) -> bool {
        self.major >= PDL_MIN_COMPUTE_MAJOR
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Dispatch mechanism used by [`launch_kernel_pdl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PdlLaunchOutcome {
    /// Launched via `cuLaunchKernelEx` with
    /// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1`.
    Programmatic,
    /// Launched via standard `cuLaunchKernel` fallback.
    Standard,
}

/// Grid, block, shared-memory, and stream configuration for [`launch_kernel_pdl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PdlLaunchConfig {
    /// Grid dimensions `[x, y, z]` in thread blocks (each must be non-zero).
    pub grid: [u32; 3],
    /// Block dimensions `[x, y, z]` in threads (each must be non-zero).
    pub block: [u32; 3],
    /// Dynamic shared memory per block in bytes.
    pub shared_mem_bytes: u32,
    /// Raw `CUstream` handle (`0` targets CUDA's legacy default stream).
    pub stream: u64,
}

impl PdlLaunchConfig {
    /// Creates a launch configuration on stream `0` with zero dynamic shared memory.
    #[must_use]
    pub const fn new(grid: [u32; 3], block: [u32; 3]) -> Self {
        Self {
            grid,
            block,
            shared_mem_bytes: 0,
            stream: 0,
        }
    }

    /// Sets dynamic shared memory in bytes per thread block.
    #[must_use]
    pub const fn with_shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }

    /// Sets the target `CUstream` handle (`0` for the legacy default stream).
    #[must_use]
    pub const fn with_stream(mut self, stream: u64) -> Self {
        self.stream = stream;
        self
    }

    fn validate(self) -> Result<(), PdlError> {
        if self.grid.contains(&0) {
            return Err(PdlError::InvalidConfig("grid dimensions must be non-zero"));
        }
        if self.block.contains(&0) {
            return Err(PdlError::InvalidConfig("block dimensions must be non-zero"));
        }
        if i32::try_from(self.shared_mem_bytes).is_err() {
            return Err(PdlError::InvalidConfig(
                "dynamic shared memory size exceeds i32::MAX",
            ));
        }
        Ok(())
    }
}

impl Default for PdlLaunchConfig {
    fn default() -> Self {
        Self::new([1, 1, 1], [1, 1, 1])
    }
}

/// Opens `libcuda.so.1` for the lifetime of the process.
///
/// The handle is intentionally kept open so function pointers cached in
/// [`CudaPdlApi`] remain valid for the life of the process.
fn open_libcuda() -> Result<*mut c_void, PdlError> {
    const LIB: &CStr = c"libcuda.so.1";
    // SAFETY: `LIB` is a valid NUL-terminated string literal; `dlopen` has no
    // further preconditions and `RTLD_LOCAL` avoids polluting global symbols.
    let handle = unsafe { libc::dlopen(LIB.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(PdlError::Unavailable("dlopen(libcuda.so.1) failed".into()));
    }
    Ok(handle)
}

/// Resolves a required entry point `name` from `handle`.
///
/// # Safety
///
/// `handle` must be a live `dlopen` handle that stays open for the lifetime of
/// `F`, and `F` must be an `unsafe extern "C" fn` pointer matching `name`'s ABI
/// in `cuda.h`.
unsafe fn load_symbol<F: Copy>(handle: *mut c_void, name: &CStr) -> Result<F, PdlError> {
    // SAFETY: Caller guarantees `handle` is live and `F` matches `name` in `cuda.h`.
    let opt = unsafe { load_optional_symbol::<F>(handle, name) };
    opt.ok_or_else(|| {
        PdlError::Unavailable(format!("libcuda.so.1 lacks {}", name.to_string_lossy()))
    })
}

/// Resolves an optional entry point `name` from `handle`, returning `None` when
/// absent on older CUDA driver stubs.
///
/// # Safety
///
/// `handle` must be a live `dlopen` handle that stays open for the lifetime of
/// `F`, and `F` must be an `unsafe extern "C" fn` pointer matching `name`'s ABI
/// in `cuda.h`.
unsafe fn load_optional_symbol<F: Copy>(handle: *mut c_void, name: &CStr) -> Option<F> {
    // SAFETY: Caller guarantees `handle` is live; `name` is NUL-terminated.
    let sym = unsafe { libc::dlsym(handle, name.as_ptr()) };
    if sym.is_null() {
        return None;
    }
    debug_assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
    // SAFETY: `sym` is a non-null symbol address for `name`, and the caller
    // guarantees `F` is a pointer-sized `extern "C" fn` matching `cuda.h`.
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&sym) })
}

impl CudaPdlApi {
    fn load() -> Result<Self, PdlError> {
        let lib = open_libcuda()?;
        // SAFETY: `lib` is a live `libcuda.so.1` handle kept open for the
        // lifetime of the process, and every `Fn` alias above matches `cuda.h`.
        unsafe {
            Ok(Self {
                device_get_attribute: load_symbol(lib, c"cuDeviceGetAttribute")?,
                ctx_get_device: load_symbol(lib, c"cuCtxGetDevice")?,
                func_set_attribute: load_symbol(lib, c"cuFuncSetAttribute")?,
                func_get_param_info: load_optional_symbol(lib, c"cuFuncGetParamInfo"),
                module_load_data: load_symbol(lib, c"cuModuleLoadData")?,
                module_unload: load_symbol(lib, c"cuModuleUnload")?,
                module_get_function: load_symbol(lib, c"cuModuleGetFunction")?,
                launch_kernel: load_symbol(lib, c"cuLaunchKernel")?,
                launch_kernel_ex: load_optional_symbol(lib, c"cuLaunchKernelEx"),
            })
        }
    }

    fn get() -> Result<&'static Self, PdlError> {
        static API: OnceLock<Result<CudaPdlApi, PdlError>> = OnceLock::new();
        API.get_or_init(Self::load).as_ref().map_err(Clone::clone)
    }
}

fn check(call: &'static str, code: i32) -> Result<(), PdlError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(PdlError::Driver { call, code })
    }
}

/// Returns the device ordinal bound to the calling thread's current CUDA context.
///
/// # Errors
///
/// Returns [`PdlError::Unavailable`] if `libcuda.so.1` cannot be loaded, or
/// [`PdlError::Driver`] if no CUDA context is current on the calling thread.
pub fn current_device() -> Result<i32, PdlError> {
    let api = CudaPdlApi::get()?;
    let mut device = 0i32;
    // SAFETY: `device` is a valid writable out-pointer.
    check("cuCtxGetDevice", unsafe {
        (api.ctx_get_device)(&mut device)
    })?;
    Ok(device)
}

/// Queries the [`ComputeCapability`] of `device` via `cuDeviceGetAttribute`.
///
/// # Errors
///
/// Returns [`PdlError::Unavailable`] if `libcuda.so.1` cannot be loaded, or
/// [`PdlError::Driver`] if `cuInit` has not run or `device` is invalid.
pub fn device_compute_capability(device: i32) -> Result<ComputeCapability, PdlError> {
    let api = CudaPdlApi::get()?;
    let mut major = 0i32;
    // SAFETY: `major` is a valid out-pointer; attribute and device are plain integers.
    check("cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)", unsafe {
        (api.device_get_attribute)(
            &mut major,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        )
    })?;
    let mut minor = 0i32;
    // SAFETY: `minor` is a valid out-pointer; attribute and device are plain integers.
    check("cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)", unsafe {
        (api.device_get_attribute)(
            &mut minor,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        )
    })?;
    let major = u32::try_from(major)
        .map_err(|_| PdlError::InvalidConfig("driver reported negative compute major"))?;
    let minor = u32::try_from(minor)
        .map_err(|_| PdlError::InvalidConfig("driver reported negative compute minor"))?;
    Ok(ComputeCapability::new(major, minor))
}

/// Returns whether `device` and the loaded `libcuda.so.1` support CUDA
/// Programmatic Dependent Launch (`ComputeCapability >= 9.0` and
/// `cuLaunchKernelEx` present).
///
/// # Errors
///
/// Returns [`PdlError::Unavailable`] if `libcuda.so.1` cannot be loaded, or
/// [`PdlError::Driver`] if querying `device` fails.
pub fn pdl_supported(device: i32) -> Result<bool, PdlError> {
    let api = CudaPdlApi::get()?;
    let cc = device_compute_capability(device)?;
    Ok(api.launch_kernel_ex.is_some() && cc.supports_pdl())
}

/// Returns whether the calling thread's current CUDA context device supports
/// CUDA Programmatic Dependent Launch.
///
/// # Errors
///
/// See [`current_device`] and [`pdl_supported`].
pub fn current_device_pdl_supported() -> Result<bool, PdlError> {
    pdl_supported(current_device()?)
}

/// Inline parameter byte-size metadata queried via `cuFuncGetParamInfo`.
#[derive(Clone, Copy, Debug)]
struct ParamSignature {
    count: u8,
    sizes: [u16; MAX_TRACKED_PARAMS],
}

impl ParamSignature {
    /// Queries `cuFuncGetParamInfo` for `func` when supported by the driver.
    ///
    /// # Safety
    ///
    /// `func` must be a valid `CUfunction` handle in an initialized CUDA context.
    unsafe fn query(api: &CudaPdlApi, func: NonNull<c_void>) -> Result<Option<Self>, PdlError> {
        let Some(get_param_info) = api.func_get_param_info else {
            return Ok(None);
        };
        let mut sizes = [0u16; MAX_TRACKED_PARAMS];
        let mut idx = 0usize;
        loop {
            let mut offset = 0usize;
            let mut size = 0usize;
            // SAFETY: Caller guarantees `func` is a live `CUfunction`; `offset`
            // and `size` are valid out-pointers.
            let code = unsafe { get_param_info(func.as_ptr(), idx, &mut offset, &mut size) };
            if code == CUDA_ERROR_INVALID_VALUE {
                break;
            }
            check("cuFuncGetParamInfo", code)?;
            if idx >= MAX_TRACKED_PARAMS {
                return Ok(None);
            }
            sizes[idx] = u16::try_from(size)
                .map_err(|_| PdlError::InvalidConfig("kernel parameter exceeds u16::MAX bytes"))?;
            idx += 1;
        }
        let count = u8::try_from(idx)
            .map_err(|_| PdlError::InvalidConfig("kernel parameter count exceeds u8::MAX"))?;
        Ok(Some(Self { count, sizes }))
    }

    fn len(self) -> usize {
        usize::from(self.count)
    }

    fn size_at(self, index: usize) -> usize {
        usize::from(self.sizes[index])
    }
}

/// RAII wrapper around a `CUmodule` loaded into the active CUDA context.
#[derive(Debug)]
pub struct PdlModule {
    api: &'static CudaPdlApi,
    raw: NonNull<c_void>,
}

// SAFETY: `CUmodule` handles in the CUDA Driver API are context-wide opaque
// handles safe to move and share across host threads bound to that context.
unsafe impl Send for PdlModule {}
// SAFETY: Concurrent read-only symbol lookups (`cuModuleGetFunction`) on a
// loaded `CUmodule` are thread-safe in the CUDA Driver API.
unsafe impl Sync for PdlModule {}

impl PdlModule {
    /// JIT-loads a NUL-terminated PTX module image into the calling thread's
    /// current CUDA context via `cuModuleLoadData`.
    ///
    /// # Errors
    ///
    /// Returns [`PdlError::Unavailable`] if `libcuda.so.1` is unavailable, or
    /// [`PdlError::Driver`] if PTX compilation or module loading fails.
    ///
    /// # Safety
    ///
    /// A valid CUDA context must be current on the calling thread, `ptx` must
    /// be a well-formed PTX image, and every kernel subsequently resolved from
    /// this module must only be launched with arguments satisfying its
    /// device-side memory safety invariants.
    pub unsafe fn from_ptx(ptx: &CStr) -> Result<Self, PdlError> {
        let api = CudaPdlApi::get()?;
        let mut raw_mod: *mut c_void = std::ptr::null_mut();
        // SAFETY: Caller guarantees an active CUDA context and valid PTX image;
        // `ptx` is NUL-terminated and outlives `cuModuleLoadData`.
        let code = unsafe { (api.module_load_data)(&mut raw_mod, ptx.as_ptr().cast()) };
        check("cuModuleLoadData", code)?;
        let raw = NonNull::new(raw_mod)
            .ok_or(PdlError::InvalidConfig("cuModuleLoadData returned null"))?;
        Ok(Self { api, raw })
    }

    /// Resolves `name` inside this module into a lifetime-bound [`PdlKernel`].
    ///
    /// # Errors
    ///
    /// Returns [`PdlError::Driver`] if `name` does not exist in the module or
    /// parameter introspection fails.
    pub fn kernel(&self, name: &CStr) -> Result<PdlKernel<'_>, PdlError> {
        let mut raw_func: *mut c_void = std::ptr::null_mut();
        // SAFETY: `self.raw` is a live `CUmodule` for `&self`'s lifetime,
        // `name` is NUL-terminated, and `raw_func` is a valid out-pointer.
        let code = unsafe {
            (self.api.module_get_function)(&mut raw_func, self.raw.as_ptr(), name.as_ptr())
        };
        check("cuModuleGetFunction", code)?;
        let raw = NonNull::new(raw_func)
            .ok_or(PdlError::InvalidConfig("cuModuleGetFunction returned null"))?;
        // SAFETY: `raw` was just returned by `cuModuleGetFunction` on `self.raw`.
        let param_sig = unsafe { ParamSignature::query(self.api, raw)? };
        Ok(PdlKernel {
            raw,
            param_sig,
            _lifetime: PhantomData,
        })
    }
}

impl Drop for PdlModule {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was loaded by `cuModuleLoadData` in `from_ptx` and
        // is unloaded exclusively here; all `PdlKernel<'_>` borrows have ended.
        let code = unsafe { (self.api.module_unload)(self.raw.as_ptr()) };
        if let Err(err) = check("cuModuleUnload", code) {
            tracing::warn!(%err, "PdlModule: failed to unload CUDA module");
        }
    }
}

/// Validated `CUfunction` handle accepted by [`launch_kernel_pdl`].
#[derive(Clone, Copy, Debug)]
pub struct PdlKernel<'a> {
    raw: NonNull<c_void>,
    param_sig: Option<ParamSignature>,
    _lifetime: PhantomData<&'a ()>,
}

// SAFETY: `CUfunction` is an immutable, context-scoped driver handle safe to
// pass and invoke across threads bound to the owning CUDA context.
unsafe impl Send for PdlKernel<'_> {}
// SAFETY: `CUfunction` handles support concurrent launches from multiple threads.
unsafe impl Sync for PdlKernel<'_> {}

impl PdlKernel<'static> {
    /// Wraps an externally managed raw `CUfunction` handle.
    ///
    /// # Errors
    ///
    /// Returns [`PdlError::InvalidConfig`] if `raw_func` is null,
    /// [`PdlError::Unavailable`] if `libcuda.so.1` cannot be loaded, or
    /// [`PdlError::Driver`] if `cuFuncGetParamInfo` fails.
    ///
    /// # Safety
    ///
    /// `raw_func` must be a valid `CUfunction` handle whose owning `CUmodule`
    /// remains loaded for the lifetime of the returned [`PdlKernel`], and every
    /// launch must pass arguments satisfying the kernel's device-side memory
    /// invariants (and matching the kernel ABI if `cuFuncGetParamInfo` is
    /// unavailable on the host driver).
    pub unsafe fn from_raw(raw_func: *mut c_void) -> Result<Self, PdlError> {
        let raw =
            NonNull::new(raw_func).ok_or(PdlError::InvalidConfig("null CUfunction pointer"))?;
        let api = CudaPdlApi::get()?;
        // SAFETY: Caller guarantees `raw` is a live `CUfunction` handle.
        let param_sig = unsafe { ParamSignature::query(api, raw)? };
        Ok(Self {
            raw,
            param_sig,
            _lifetime: PhantomData,
        })
    }
}

impl PdlKernel<'_> {
    /// Returns the number of parameters expected by this kernel when
    /// `cuFuncGetParamInfo` is supported by the loaded driver.
    #[must_use]
    pub fn param_count(&self) -> Option<usize> {
        self.param_sig.map(ParamSignature::len)
    }

    fn validate_args(&self, args: &[KernelArg<'_>]) -> Result<(), PdlError> {
        if let Some(sig) = self.param_sig {
            if args.len() != sig.len() {
                return Err(PdlError::InvalidConfig("kernel argument count mismatch"));
            }
            for (idx, arg) in args.iter().enumerate() {
                let actual = match arg {
                    KernelArg::Buffer(_) => std::mem::size_of::<u64>(),
                    KernelArg::Bytes(bytes) => bytes.len(),
                };
                let expected = sig.size_at(idx);
                if actual != expected {
                    return Err(PdlError::InvalidConfig(
                        "kernel argument byte-size mismatch",
                    ));
                }
            }
        }
        for arg in args {
            if let KernelArg::Bytes(bytes) = arg
                && (bytes.is_empty() || bytes.len() > MAX_SCALAR_SLOT_BYTES)
            {
                return Err(PdlError::InvalidConfig(
                    "scalar KernelArg::Bytes must be 1..=8 bytes",
                ));
            }
        }
        Ok(())
    }
}

fn pack_arg_slot(arg: KernelArg<'_>) -> u64 {
    match arg {
        KernelArg::Buffer(ptr) => ptr.0,
        KernelArg::Bytes(bytes) => {
            let mut slot = [0u8; MAX_SCALAR_SLOT_BYTES];
            slot[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(slot)
        }
    }
}

/// Launches `kernel` according to `mode`, using `cuLaunchKernelEx` with
/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1` when PDL is
/// active and falling back cleanly to `cuLaunchKernel` when PDL is disabled or
/// unsupported.
///
/// # Errors
///
/// Returns [`PdlError::InvalidConfig`] if `config` has zero dimensions or
/// `args` does not match `kernel`'s parameter layout, [`PdlError::Unavailable`]
/// if `libcuda.so.1` cannot be opened, or [`PdlError::Driver`] if the underlying
/// CUDA Driver launch fails.
pub fn launch_kernel_pdl(
    kernel: PdlKernel<'_>,
    config: PdlLaunchConfig,
    args: &[KernelArg<'_>],
    mode: PdlMode,
) -> Result<PdlLaunchOutcome, PdlError> {
    config.validate()?;
    kernel.validate_args(args)?;
    let api = CudaPdlApi::get()?;

    if config.shared_mem_bytes > DEFAULT_MAX_DYNAMIC_SHARED_MEM_BYTES {
        let max_smem = i32::try_from(config.shared_mem_bytes)
            .map_err(|_| PdlError::InvalidConfig("dynamic shared memory overflows i32"))?;
        // SAFETY: `kernel.raw` is a validated live `CUfunction` handle.
        let attr_code = unsafe {
            (api.func_set_attribute)(
                kernel.raw.as_ptr(),
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                max_smem,
            )
        };
        check(
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            attr_code,
        )?;
    }

    let want_pdl = match mode {
        PdlMode::Off => false,
        PdlMode::Auto => api.launch_kernel_ex.is_some() && current_device_pdl_supported()?,
        PdlMode::Force => api.launch_kernel_ex.is_some(),
    };

    if args.len() <= INLINE_KERNEL_ARGS {
        let mut slots = [0u64; INLINE_KERNEL_ARGS];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); INLINE_KERNEL_ARGS];
        for (dst, &arg) in slots.iter_mut().zip(args.iter()) {
            *dst = pack_arg_slot(arg);
        }
        for (ptr_slot, val_slot) in ptrs.iter_mut().zip(slots.iter()).take(args.len()) {
            *ptr_slot = (&raw const *val_slot).cast_mut().cast();
        }
        dispatch_with_params(
            api,
            kernel.raw,
            config,
            &mut ptrs[..args.len()],
            mode,
            want_pdl,
        )
    } else {
        let slots: Vec<u64> = args.iter().copied().map(pack_arg_slot).collect();
        let mut ptrs: Vec<*mut c_void> = slots
            .iter()
            .map(|slot| (&raw const *slot).cast_mut().cast())
            .collect();
        dispatch_with_params(api, kernel.raw, config, &mut ptrs, mode, want_pdl)
    }
}

fn dispatch_with_params(
    api: &CudaPdlApi,
    func: NonNull<c_void>,
    config: PdlLaunchConfig,
    params: &mut [*mut c_void],
    mode: PdlMode,
    want_pdl: bool,
) -> Result<PdlLaunchOutcome, PdlError> {
    let stream_ptr = config.stream as usize as *mut c_void;
    let params_ptr = if params.is_empty() {
        std::ptr::null_mut()
    } else {
        params.as_mut_ptr()
    };

    if want_pdl && let Some(launch_ex) = api.launch_kernel_ex {
        let mut attr = CuLaunchAttribute::programmatic_stream_serialization();
        let launch_cfg = CuLaunchConfig {
            grid_dim_x: config.grid[0],
            grid_dim_y: config.grid[1],
            grid_dim_z: config.grid[2],
            block_dim_x: config.block[0],
            block_dim_y: config.block[1],
            block_dim_z: config.block[2],
            shared_mem_bytes: config.shared_mem_bytes,
            h_stream: stream_ptr,
            attrs: &raw mut attr,
            num_attrs: 1,
        };
        // SAFETY: `launch_cfg` and `attr` match `cuda.h` layout (verified by
        // compile-time assertions) and outlive `cuLaunchKernelEx`; `func` is a
        // validated `CUfunction`, and `params_ptr` points to `params.len()`
        // 8-byte-aligned argument slots verified against `cuFuncGetParamInfo`.
        let code = unsafe {
            launch_ex(
                &raw const launch_cfg,
                func.as_ptr(),
                params_ptr,
                std::ptr::null_mut(),
            )
        };
        if code == CUDA_SUCCESS {
            return Ok(PdlLaunchOutcome::Programmatic);
        }
        if mode == PdlMode::Force && code == CUDA_ERROR_NOT_SUPPORTED {
            // Fall through to standard `cuLaunchKernel` when the device rejects
            // programmatic stream serialization as unsupported.
        } else {
            check("cuLaunchKernelEx", code)?;
        }
    }

    // SAFETY: `func` is a validated `CUfunction`, `config` has non-zero
    // dimensions, and `params_ptr` points to live aligned slots matching the
    // kernel parameter signature for the synchronous duration of the call.
    let code = unsafe {
        (api.launch_kernel)(
            func.as_ptr(),
            config.grid[0],
            config.grid[1],
            config.grid[2],
            config.block[0],
            config.block[1],
            config.block[2],
            config.shared_mem_bytes,
            stream_ptr,
            params_ptr,
            std::ptr::null_mut(),
        )
    };
    check("cuLaunchKernel", code)?;
    Ok(PdlLaunchOutcome::Standard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::DevicePtr;

    type CuInitFn = unsafe extern "C" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
    type CuPrimaryCtxRetainFn = unsafe extern "C" fn(*mut u64, i32) -> i32;
    type CuPrimaryCtxReleaseFn = unsafe extern "C" fn(i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "C" fn(u64) -> i32;
    type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> i32;
    type CuMemFreeFn = unsafe extern "C" fn(u64) -> i32;
    type CuMemsetD32AsyncFn = unsafe extern "C" fn(u64, u32, usize, u64) -> i32;
    type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
    type CuStreamCreateFn = unsafe extern "C" fn(*mut u64, u32) -> i32;
    type CuStreamDestroyFn = unsafe extern "C" fn(u64) -> i32;
    type CuStreamSynchronizeFn = unsafe extern "C" fn(u64) -> i32;

    struct TestDriver {
        init: CuInitFn,
        device_get: CuDeviceGetFn,
        primary_ctx_retain: CuPrimaryCtxRetainFn,
        primary_ctx_release: CuPrimaryCtxReleaseFn,
        ctx_set_current: CuCtxSetCurrentFn,
        mem_alloc: CuMemAllocFn,
        mem_free: CuMemFreeFn,
        memset_d32_async: CuMemsetD32AsyncFn,
        memcpy_dtoh: CuMemcpyDtoHFn,
        stream_create: CuStreamCreateFn,
        stream_destroy: CuStreamDestroyFn,
        stream_sync: CuStreamSynchronizeFn,
    }

    impl TestDriver {
        fn load() -> Result<Self, PdlError> {
            let lib = open_libcuda()?;
            // SAFETY: `lib` stays open for the life of the process and every
            // function pointer alias matches `cuda.h`.
            unsafe {
                Ok(Self {
                    init: load_symbol(lib, c"cuInit")?,
                    device_get: load_symbol(lib, c"cuDeviceGet")?,
                    primary_ctx_retain: load_symbol(lib, c"cuDevicePrimaryCtxRetain")?,
                    primary_ctx_release: load_symbol(lib, c"cuDevicePrimaryCtxRelease_v2")?,
                    ctx_set_current: load_symbol(lib, c"cuCtxSetCurrent")?,
                    mem_alloc: load_symbol(lib, c"cuMemAlloc_v2")?,
                    mem_free: load_symbol(lib, c"cuMemFree_v2")?,
                    memset_d32_async: load_symbol(lib, c"cuMemsetD32Async")?,
                    memcpy_dtoh: load_symbol(lib, c"cuMemcpyDtoH_v2")?,
                    stream_create: load_symbol(lib, c"cuStreamCreate")?,
                    stream_destroy: load_symbol(lib, c"cuStreamDestroy_v2")?,
                    stream_sync: load_symbol(lib, c"cuStreamSynchronize")?,
                })
            }
        }
    }

    struct PrimaryCtxGuard<'a> {
        driver: &'a TestDriver,
        device: i32,
    }

    impl Drop for PrimaryCtxGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: Balances `cuDevicePrimaryCtxRetain` for `self.device`.
            let _ = unsafe { (self.driver.primary_ctx_release)(self.device) };
        }
    }

    struct StreamGuard<'a> {
        driver: &'a TestDriver,
        raw: u64,
    }

    impl Drop for StreamGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: `self.raw` was created by `cuStreamCreate` and is destroyed once here.
            let _ = unsafe { (self.driver.stream_destroy)(self.raw) };
        }
    }

    struct DeviceBufGuard<'a> {
        driver: &'a TestDriver,
        ptr: DevicePtr,
    }

    impl DeviceBufGuard<'_> {
        fn alloc_u32(driver: &TestDriver, len: usize) -> DeviceBufGuard<'_> {
            let mut dptr = 0u64;
            // SAFETY: `dptr` is a valid out-pointer on the active CUDA context.
            let code = unsafe { (driver.mem_alloc)(&mut dptr, len * std::mem::size_of::<u32>()) };
            assert_eq!(code, CUDA_SUCCESS, "cuMemAlloc_v2 failed: {code}");
            DeviceBufGuard {
                driver,
                ptr: DevicePtr(dptr),
            }
        }
    }

    impl Drop for DeviceBufGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` and is freed once here.
            let _ = unsafe { (self.driver.mem_free)(self.ptr.0) };
        }
    }

    /// Two back-to-back dependent PTX kernels exercising both halves of CUDA
    /// Programmatic Dependent Launch (`griddepcontrol.launch_dependents` early
    /// overlap signal + post-trigger epilogue store synchronized by
    /// `griddepcontrol.wait` in the consumer).
    const PTX_PDL_PAIR: &CStr = c"\
.version 8.0
.target sm_90
.address_size 64

.visible .entry producer_pdl(
    .param .u64 param_mid,
    .param .u64 param_epilogue,
    .param .u32 param_n
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<8>;
    .reg .b64  %rd<8>;

    ld.param.u64 %rd1, [param_mid];
    ld.param.u64 %rd2, [param_epilogue];
    ld.param.u32 %r2,  [param_n];
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r1, %r4, %r3, %r5;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra $L_prod_trigger;

    cvta.to.global.u64 %rd3, %rd1;
    mad.lo.s32 %r6, %r1, 17, 5;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.global.u32 [%rd5], %r6;

$L_prod_trigger:
    griddepcontrol.launch_dependents;
    @%p1 bra $L_prod_done;

    xor.b32 %r7, %r1, 1515870810;
    cvta.to.global.u64 %rd6, %rd2;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd7, %rd6, %rd4;
    st.global.u32 [%rd7], %r7;

$L_prod_done:
    ret;
}

.visible .entry consumer_pdl(
    .param .u64 param_mid,
    .param .u64 param_epilogue,
    .param .u64 param_out,
    .param .u32 param_n
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<9>;
    .reg .b64  %rd<11>;

    ld.param.u64 %rd1, [param_mid];
    ld.param.u64 %rd2, [param_epilogue];
    ld.param.u64 %rd3, [param_out];
    ld.param.u32 %r2,  [param_n];
    griddepcontrol.wait;

    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r1, %r4, %r3, %r5;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra $L_cons_done;

    mul.wide.u32 %rd4, %r1, 4;
    cvta.to.global.u64 %rd5, %rd1;
    add.s64 %rd6, %rd5, %rd4;
    ld.global.u32 %r6, [%rd6];

    cvta.to.global.u64 %rd7, %rd2;
    add.s64 %rd8, %rd7, %rd4;
    ld.global.u32 %r7, [%rd8];

    mad.lo.s32 %r8, %r6, 3, %r7;
    cvta.to.global.u64 %rd9, %rd3;
    add.s64 %rd10, %rd9, %rd4;
    st.global.u32 [%rd10], %r8;

$L_cons_done:
    ret;
}
";

    #[test]
    fn pdl_ffi_struct_layout_matches_cuda_h() {
        assert_eq!(std::mem::offset_of!(CuLaunchAttribute, id), 0);
        assert_eq!(std::mem::offset_of!(CuLaunchAttribute, value_words), 8);
        assert_eq!(std::mem::offset_of!(CuLaunchConfig, h_stream), 32);
        assert_eq!(std::mem::offset_of!(CuLaunchConfig, attrs), 40);
        assert_eq!(std::mem::offset_of!(CuLaunchConfig, num_attrs), 48);

        let attr = CuLaunchAttribute::programmatic_stream_serialization();
        assert_eq!(
            attr.id,
            CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        );
        assert_eq!(attr.value_words[0], 1);
        assert!(attr.value_words[1..].iter().all(|&w| w == 0));
    }

    #[test]
    fn pdl_mode_parsing_and_env_precedence() {
        for off in ["0", "off", "OFF", "false", "False", "no", "disabled", " 0 "] {
            assert_eq!(off.parse::<PdlMode>(), Ok(PdlMode::Off), "input {off:?}");
        }
        for auto in ["", "auto", "AUTO", "  auto  "] {
            assert_eq!(auto.parse::<PdlMode>(), Ok(PdlMode::Auto), "input {auto:?}");
        }
        for force in ["1", "on", "ON", "true", "force", "FORCE", " 1 "] {
            assert_eq!(
                force.parse::<PdlMode>(),
                Ok(PdlMode::Force),
                "input {force:?}"
            );
        }
        assert!(matches!(
            "bogus".parse::<PdlMode>(),
            Err(PdlError::InvalidMode(_))
        ));

        for mode in [PdlMode::Off, PdlMode::Auto, PdlMode::Force] {
            assert_eq!(mode.to_string().parse::<PdlMode>(), Ok(mode));
        }
        assert_eq!(PdlMode::new(), PdlMode::default());
        assert_eq!(PdlMode::default(), PdlMode::Auto);

        // `FLUX_CUDA_PDL` takes precedence over `ATLAS_CUDA_PDL` when set.
        assert_eq!(
            PdlMode::from_env_values(Some("0"), Some("1")),
            Ok(PdlMode::Off)
        );
        assert_eq!(
            PdlMode::from_env_values(Some("1"), Some("0")),
            Ok(PdlMode::Force)
        );
        assert_eq!(
            PdlMode::from_env_values(None, Some("off")),
            Ok(PdlMode::Off)
        );
        assert_eq!(
            PdlMode::from_env_values(Some("  "), Some("on")),
            Ok(PdlMode::Force)
        );
        assert_eq!(PdlMode::from_env_values(None, None), Ok(PdlMode::Auto));
    }

    #[test]
    fn compute_capability_pdl_gate_covers_hopper_and_blackwell() {
        for (major, minor) in [(7, 5), (8, 0), (8, 6), (8, 9)] {
            let cc = ComputeCapability::new(major, minor);
            assert!(!cc.supports_pdl(), "CC {cc} should not advertise PDL");
        }
        for (major, minor) in [(9, 0), (10, 0), (12, 0), (12, 1)] {
            let cc = ComputeCapability::new(major, minor);
            assert!(cc.supports_pdl(), "CC {cc} must advertise PDL");
        }
    }

    #[test]
    fn pdl_live_gb10_dependent_launch_and_fallback() {
        const N: usize = 1024;
        const BLOCK: u32 = 128;
        const GRID: u32 = (N as u32).div_ceil(BLOCK);
        const CU_STREAM_NON_BLOCKING: u32 = 1;

        let driver = match TestDriver::load() {
            Ok(driver) => driver,
            Err(err) => {
                eprintln!("[pdl_live] SKIP: {err}");
                return;
            }
        };
        // SAFETY: `cuInit(0)` is idempotent and takes flags = 0.
        if unsafe { (driver.init)(0) } != CUDA_SUCCESS {
            eprintln!("[pdl_live] SKIP: cuInit failed (no GPU?)");
            return;
        }
        let mut device = 0i32;
        // SAFETY: `device` is a valid out-pointer for ordinal 0.
        assert_eq!(unsafe { (driver.device_get)(&mut device, 0) }, CUDA_SUCCESS);
        let mut ctx = 0u64;
        // SAFETY: `ctx` is a valid out-pointer for `device`.
        assert_eq!(
            unsafe { (driver.primary_ctx_retain)(&mut ctx, device) },
            CUDA_SUCCESS
        );
        let _ctx_guard = PrimaryCtxGuard {
            driver: &driver,
            device,
        };
        // SAFETY: `ctx` is the retained primary context for `device`.
        assert_eq!(unsafe { (driver.ctx_set_current)(ctx) }, CUDA_SUCCESS);

        assert_eq!(current_device(), Ok(device));
        let cc = device_compute_capability(device).expect("compute capability query must succeed");
        let supported = pdl_supported(device).expect("pdl_supported query must succeed");
        assert_eq!(
            current_device_pdl_supported(),
            Ok(supported),
            "current_device_pdl_supported must agree with pdl_supported({device})"
        );
        if !cc.supports_pdl() {
            eprintln!("[pdl_live] SKIP: device {device} CC {cc} < 9.0");
            return;
        }
        assert!(
            supported,
            "SM90+ device {device} (CC {cc}) on CUDA 12/13 must support cuLaunchKernelEx PDL"
        );

        let mut raw_stream = 0u64;
        // SAFETY: `raw_stream` is a valid out-pointer on the active context.
        assert_eq!(
            unsafe { (driver.stream_create)(&mut raw_stream, CU_STREAM_NON_BLOCKING) },
            CUDA_SUCCESS
        );
        let stream = StreamGuard {
            driver: &driver,
            raw: raw_stream,
        };

        // 3 * 4 KiB = 12 KiB total device memory.
        let mid = DeviceBufGuard::alloc_u32(&driver, N);
        let epilogue = DeviceBufGuard::alloc_u32(&driver, N);
        let out = DeviceBufGuard::alloc_u32(&driver, N);

        // SAFETY: Active CUDA context is bound, `PTX_PDL_PAIR` is valid SM90+
        // PTX, and every launch below passes live `N * 4`-byte buffers.
        let module = unsafe { PdlModule::from_ptx(PTX_PDL_PAIR) }
            .expect("PTX_PDL_PAIR must JIT-load on SM90+/GB10");
        let producer = module
            .kernel(c"producer_pdl")
            .expect("producer_pdl symbol must resolve");
        let consumer = module
            .kernel(c"consumer_pdl")
            .expect("consumer_pdl symbol must resolve");
        assert_eq!(producer.param_count(), Some(3));
        assert_eq!(consumer.param_count(), Some(4));

        let n_u32 = u32::try_from(N).expect("N fits in u32");
        let n_bytes = n_u32.to_le_bytes();
        let cfg = PdlLaunchConfig::new([GRID, 1, 1], [BLOCK, 1, 1]).with_stream(stream.raw);

        // Argument-count and grid-dimension validation reject bad calls safely.
        assert!(matches!(
            launch_kernel_pdl(producer, cfg, &[], PdlMode::Auto),
            Err(PdlError::InvalidConfig(_))
        ));
        assert!(matches!(
            launch_kernel_pdl(
                producer,
                PdlLaunchConfig::new([0, 1, 1], [BLOCK, 1, 1]),
                &[
                    KernelArg::Buffer(mid.ptr),
                    KernelArg::Buffer(epilogue.ptr),
                    KernelArg::Bytes(&n_bytes),
                ],
                PdlMode::Auto,
            ),
            Err(PdlError::InvalidConfig(_))
        ));

        let expected: Vec<u32> = (0..n_u32)
            .map(|i| {
                (i.wrapping_mul(17).wrapping_add(5))
                    .wrapping_mul(3)
                    .wrapping_add(i ^ 0x5a5a_5a5a)
            })
            .collect();

        for (mode, expected_outcome) in [
            (PdlMode::Auto, PdlLaunchOutcome::Programmatic),
            (PdlMode::Force, PdlLaunchOutcome::Programmatic),
            (PdlMode::Off, PdlLaunchOutcome::Standard),
        ] {
            // SAFETY: `mid`, `epilogue`, and `out` each hold `N` 32-bit words on `stream.raw`.
            unsafe {
                assert_eq!(
                    (driver.memset_d32_async)(mid.ptr.0, 0, N, stream.raw),
                    CUDA_SUCCESS
                );
                assert_eq!(
                    (driver.memset_d32_async)(epilogue.ptr.0, 0, N, stream.raw),
                    CUDA_SUCCESS
                );
                assert_eq!(
                    (driver.memset_d32_async)(out.ptr.0, 0xdead_beef, N, stream.raw),
                    CUDA_SUCCESS
                );
            }

            let prod_args = [
                KernelArg::Buffer(mid.ptr),
                KernelArg::Buffer(epilogue.ptr),
                KernelArg::Bytes(&n_bytes),
            ];
            let cons_args = [
                KernelArg::Buffer(mid.ptr),
                KernelArg::Buffer(epilogue.ptr),
                KernelArg::Buffer(out.ptr),
                KernelArg::Bytes(&n_bytes),
            ];

            let prod_outcome = launch_kernel_pdl(producer, cfg, &prod_args, mode)
                .expect("producer_pdl launch must succeed");
            let cons_outcome = launch_kernel_pdl(consumer, cfg, &cons_args, mode)
                .expect("consumer_pdl dependent launch must succeed");
            assert_eq!(prod_outcome, expected_outcome, "mode {mode}");
            assert_eq!(cons_outcome, expected_outcome, "mode {mode}");

            // SAFETY: `stream.raw` is a live stream on the active context.
            assert_eq!(unsafe { (driver.stream_sync)(stream.raw) }, CUDA_SUCCESS);

            let mut host_out = vec![0u32; N];
            // SAFETY: `out.ptr` holds `N * 4` readable device bytes and `host_out`
            // holds `N * 4` writable host bytes; stream work has synchronized.
            let copy_code = unsafe {
                (driver.memcpy_dtoh)(
                    host_out.as_mut_ptr().cast(),
                    out.ptr.0,
                    N * std::mem::size_of::<u32>(),
                )
            };
            assert_eq!(copy_code, CUDA_SUCCESS);
            assert_eq!(host_out, expected, "PDL output mismatch in mode {mode}");
        }

        eprintln!(
            "[pdl_live] PASS device={device} cc={cc} N={N} Auto/Force=Programmatic Off=Standard exact match"
        );
    }
}
