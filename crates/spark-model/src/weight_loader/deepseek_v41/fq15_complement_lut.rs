// SPDX-License-Identifier: AGPL-3.0-only

//! Safe, fail-closed GPU dispatch wrappers and opt-in policy for Blackwell (`sm_121a`)
//! FQ15 Complement-Quotient Subset-Tree LUT and Power-Set LUT kernels.
//!
//! Wraps all five zero-wire-format-change `FQ15` LUT kernels:
//! - Dense GEMV (`kernels/gb10/common/fq15_complement_lut_gemv.cu`):
//!   - `fq15_complement_base3_gemv_bf16`
//!   - `fq15_complement_base3_gemv_fp32out`
//!   - `fq15_powerset_1bit_gemv_bf16`
//! - Routed MoE (`kernels/gb10/common/fq15_complement_moe.cu`, drop-in ABI for `dsv41-fq15-k384`):
//!   - `fq15_complement_moe_gate_up_swiglu_sm121`
//!   - `fq15_complement_moe_down_combine_bf16_sm121`
//!
//! Opt-in only via `ATLAS_FQ15_COMPLEMENT_LUT=1` (default OFF). Invalid non-empty environment
//! tokens or missing compiled kernels when enabled fail closed with an explicit error.

use std::ffi::OsStr;
use std::fmt;

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

/// Environment variable opting into FQ15 Complement-Quotient LUT kernels (`default OFF`).
pub const FQ15_COMPLEMENT_LUT_ENV: &str = "ATLAS_FQ15_COMPLEMENT_LUT";

/// Compiled kernel module stem for dense FQ15 Complement-Quotient / Power-Set GEMV kernels
/// (`kernels/gb10/common/fq15_complement_lut_gemv.cu`).
pub const FQ15_COMPLEMENT_LUT_GEMV_MODULE: &str = "fq15_complement_lut_gemv";

/// Dense Base-3 Complement-Quotient LUT GEMV kernel writing BF16 outputs.
pub const FQ15_COMPLEMENT_BASE3_GEMV_BF16_FN: &str = "fq15_complement_base3_gemv_bf16";

/// Dense Base-3 Complement-Quotient LUT GEMV kernel writing FP32 outputs.
pub const FQ15_COMPLEMENT_BASE3_GEMV_FP32OUT_FN: &str = "fq15_complement_base3_gemv_fp32out";

/// Dense 1-Bit Sign Inclusion-Exclusion Power-Set LUT GEMV kernel writing BF16 outputs.
pub const FQ15_POWERSET_1BIT_GEMV_BF16_FN: &str = "fq15_powerset_1bit_gemv_bf16";

/// Compiled kernel module stem for routed-MoE FQ15 Complement-Quotient LUT kernels
/// (`kernels/gb10/common/fq15_complement_moe.cu`).
pub const FQ15_COMPLEMENT_MOE_MODULE: &str = "fq15_complement_moe";

/// Routed-MoE Complement-Quotient LUT Gate + Up + SwiGLU kernel (`Base-3` + `Sign-1b`).
pub const FQ15_COMPLEMENT_MOE_GATE_UP_SWIGLU_FN: &str = "fq15_complement_moe_gate_up_swiglu_sm121";

/// Routed-MoE Complement-Quotient LUT Down + Top-K BF16 Combine kernel (`Base-3` + `Sign-1b`).
pub const FQ15_COMPLEMENT_MOE_DOWN_COMBINE_BF16_FN: &str =
    "fq15_complement_moe_down_combine_bf16_sm121";

/// Hadamard-128 quantization block size required to divide every inner `K` dimension.
pub const FQ15_COMPLEMENT_BLOCK_K: u32 = 128;

/// Threads per CTA (`16` warps × `32` lanes) shared by all five complement-LUT kernels.
pub const FQ15_COMPLEMENT_BLOCK_THREADS: u32 = 512;

/// Output rows computed per CTA (`16` warps × `4` rows/warp) in all five complement-LUT kernels.
pub const FQ15_COMPLEMENT_ROWS_PER_CTA: u32 = 64;

/// Token batch tile size (`M_TILE = 4`) along `grid.y` for the three dense GEMV kernels.
pub const FQ15_COMPLEMENT_GEMV_M_TILE: u32 = 4;

/// Packed bytes per 128-weight Base-3 ternary block (`25 * 5 + 3 = 128` trits).
const FQ15_BASE3_BYTES_PER_BLOCK: u64 = 26;

/// Packed bytes per 128-weight 1-bit sign block (`128 / 8 = 16` bytes).
const FQ15_SIGN1B_BYTES_PER_BLOCK: u64 = 16;

/// Error returned when parsing `ATLAS_FQ15_COMPLEMENT_LUT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fq15ComplementLutConfigError {
    /// Environment value is not valid UTF-8.
    NonUtf8,
    /// Environment value is not a recognized boolean token.
    InvalidToken(String),
}

impl fmt::Display for Fq15ComplementLutConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUtf8 => {
                write!(f, "{FQ15_COMPLEMENT_LUT_ENV} must contain valid UTF-8")
            }
            Self::InvalidToken(raw) => write!(
                f,
                "{FQ15_COMPLEMENT_LUT_ENV} must be one of 0/1/false/true/off/on, got {raw:?}"
            ),
        }
    }
}

impl std::error::Error for Fq15ComplementLutConfigError {}

/// Opt-in runtime policy parsed from `ATLAS_FQ15_COMPLEMENT_LUT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fq15ComplementLutPolicy {
    /// Disabled (default): baseline scalar `fq15_ternary_moe` path runs unchanged.
    #[default]
    Disabled,
    /// Opt-in enabled: requires Complement-Quotient LUT kernels and fails closed if absent.
    Enabled,
}

impl Fq15ComplementLutPolicy {
    /// Parse `ATLAS_FQ15_COMPLEMENT_LUT` from the process environment.
    ///
    /// Returns [`Self::Disabled`] when unset or empty.
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized non-empty tokens.
    pub fn from_env() -> std::result::Result<Self, Fq15ComplementLutConfigError> {
        let raw = std::env::var_os(FQ15_COMPLEMENT_LUT_ENV);
        Self::parse_os(raw.as_deref())
    }

    /// Parse an optional OS string (used by [`Self::from_env`] and unit tests).
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or unrecognized non-empty tokens.
    pub fn parse_os(
        raw: Option<&OsStr>,
    ) -> std::result::Result<Self, Fq15ComplementLutConfigError> {
        let Some(os_val) = raw else {
            return Ok(Self::Disabled);
        };
        let utf8 = os_val
            .to_str()
            .ok_or(Fq15ComplementLutConfigError::NonUtf8)?;
        Self::parse_optional(Some(utf8))
    }

    /// Parse an optional UTF-8 string slice.
    ///
    /// # Errors
    /// Fails closed on unrecognized non-empty tokens.
    pub fn parse_optional(
        raw: Option<&str>,
    ) -> std::result::Result<Self, Fq15ComplementLutConfigError> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Disabled);
        };
        match trimmed.to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => Ok(Self::Disabled),
            "1" | "true" | "on" => Ok(Self::Enabled),
            _ => Err(Fq15ComplementLutConfigError::InvalidToken(
                trimmed.to_owned(),
            )),
        }
    }

    /// Returns `true` when the complement-LUT opt-in policy is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Loaded kernel handles for the three dense FQ15 Complement-Quotient / Power-Set GEMV kernels.
#[derive(Clone, Copy, Debug)]
pub struct Fq15ComplementGemvKernels {
    base3_bf16: KernelHandle,
    base3_fp32out: KernelHandle,
    powerset_1bit_bf16: KernelHandle,
}

impl Fq15ComplementGemvKernels {
    /// Attempt to load all three dense GEMV kernels from `fq15_complement_lut_gemv`.
    ///
    /// Returns `None` if any kernel is missing from the loaded PTX/cubin bundle.
    #[track_caller]
    #[must_use]
    pub fn try_load(gpu: &dyn GpuBackend) -> Option<Self> {
        let base3_bf16 = crate::layers::try_kernel(
            gpu,
            FQ15_COMPLEMENT_LUT_GEMV_MODULE,
            FQ15_COMPLEMENT_BASE3_GEMV_BF16_FN,
        );
        let base3_fp32out = crate::layers::try_kernel(
            gpu,
            FQ15_COMPLEMENT_LUT_GEMV_MODULE,
            FQ15_COMPLEMENT_BASE3_GEMV_FP32OUT_FN,
        );
        let powerset_1bit_bf16 = crate::layers::try_kernel(
            gpu,
            FQ15_COMPLEMENT_LUT_GEMV_MODULE,
            FQ15_POWERSET_1BIT_GEMV_BF16_FN,
        );
        if base3_bf16.0 == 0 || base3_fp32out.0 == 0 || powerset_1bit_bf16.0 == 0 {
            return None;
        }
        Some(Self {
            base3_bf16,
            base3_fp32out,
            powerset_1bit_bf16,
        })
    }

    /// Construct from explicit non-zero kernel handles.
    ///
    /// # Errors
    /// Returns an error if any kernel handle is zero.
    pub fn try_new(
        base3_bf16: KernelHandle,
        base3_fp32out: KernelHandle,
        powerset_1bit_bf16: KernelHandle,
    ) -> Result<Self> {
        ensure!(
            base3_bf16.0 != 0 && base3_fp32out.0 != 0 && powerset_1bit_bf16.0 != 0,
            "Fq15ComplementGemvKernels requires three non-zero kernel handles"
        );
        Ok(Self {
            base3_bf16,
            base3_fp32out,
            powerset_1bit_bf16,
        })
    }

    /// Handle for `fq15_complement_base3_gemv_bf16`.
    #[must_use]
    pub const fn base3_bf16(self) -> KernelHandle {
        self.base3_bf16
    }

    /// Handle for `fq15_complement_base3_gemv_fp32out`.
    #[must_use]
    pub const fn base3_fp32out(self) -> KernelHandle {
        self.base3_fp32out
    }

    /// Handle for `fq15_powerset_1bit_gemv_bf16`.
    #[must_use]
    pub const fn powerset_1bit_bf16(self) -> KernelHandle {
        self.powerset_1bit_bf16
    }
}

/// Loaded kernel handles for the two routed-MoE FQ15 Complement-Quotient LUT kernels.
#[derive(Clone, Copy, Debug)]
pub struct Fq15ComplementMoeKernels {
    gate_up_swiglu: KernelHandle,
    down_combine_bf16: KernelHandle,
}

impl Fq15ComplementMoeKernels {
    /// Attempt to load both routed-MoE complement-LUT kernels via `try_kernel`.
    ///
    /// Returns `None` if either kernel is missing from the loaded PTX/cubin bundle.
    #[track_caller]
    #[must_use]
    pub fn try_load(gpu: &dyn GpuBackend) -> Option<Self> {
        let gate_up_swiglu = crate::layers::try_kernel(
            gpu,
            FQ15_COMPLEMENT_MOE_MODULE,
            FQ15_COMPLEMENT_MOE_GATE_UP_SWIGLU_FN,
        );
        let down_combine_bf16 = crate::layers::try_kernel(
            gpu,
            FQ15_COMPLEMENT_MOE_MODULE,
            FQ15_COMPLEMENT_MOE_DOWN_COMBINE_BF16_FN,
        );
        if gate_up_swiglu.0 == 0 || down_combine_bf16.0 == 0 {
            return None;
        }
        Some(Self {
            gate_up_swiglu,
            down_combine_bf16,
        })
    }

    /// Construct from explicit non-zero kernel handles.
    ///
    /// # Errors
    /// Returns an error if either kernel handle is zero.
    pub fn try_new(gate_up_swiglu: KernelHandle, down_combine_bf16: KernelHandle) -> Result<Self> {
        ensure!(
            gate_up_swiglu.0 != 0 && down_combine_bf16.0 != 0,
            "Fq15ComplementMoeKernels requires two non-zero kernel handles"
        );
        Ok(Self {
            gate_up_swiglu,
            down_combine_bf16,
        })
    }

    /// Resolve active routed-MoE complement-LUT handles under `policy`.
    ///
    /// - [`Fq15ComplementLutPolicy::Disabled`]: returns `Ok(None)` without requiring kernels.
    /// - [`Fq15ComplementLutPolicy::Enabled`]: returns `Ok(Some(k))` when both handles are loaded,
    ///   or fails closed with an error if either handle is missing.
    ///
    /// # Errors
    /// Fails closed when `policy` is [`Fq15ComplementLutPolicy::Enabled`] and `loaded` is `None`.
    pub fn resolve_for_policy(
        policy: Fq15ComplementLutPolicy,
        loaded: Option<Self>,
    ) -> Result<Option<Self>> {
        match policy {
            Fq15ComplementLutPolicy::Disabled => Ok(None),
            Fq15ComplementLutPolicy::Enabled => match loaded {
                Some(kernels) => Ok(Some(kernels)),
                None => bail!(
                    "{FQ15_COMPLEMENT_LUT_ENV}=1 requested, but required CUDA kernels \
                     `{FQ15_COMPLEMENT_MOE_MODULE}::{FQ15_COMPLEMENT_MOE_GATE_UP_SWIGLU_FN}` and \
                     `{FQ15_COMPLEMENT_MOE_MODULE}::{FQ15_COMPLEMENT_MOE_DOWN_COMBINE_BF16_FN}` \
                     are not available in the loaded kernel bundle"
                ),
            },
        }
    }

    /// Handle for `fq15_complement_moe_gate_up_swiglu_sm121`.
    #[must_use]
    pub const fn gate_up_swiglu(self) -> KernelHandle {
        self.gate_up_swiglu
    }

    /// Handle for `fq15_complement_moe_down_combine_bf16_sm121`.
    #[must_use]
    pub const fn down_combine_bf16(self) -> KernelHandle {
        self.down_combine_bf16
    }
}

/// Validated device buffers and dimensions for the three dense FQ15 Complement-LUT GEMV kernels.
#[derive(Clone, Copy, Debug)]
pub struct Fq15ComplementGemvArgs {
    /// Input activations `[m, k]` in BF16 (`2`-byte aligned).
    pub x_bf16: DevicePtr,
    /// Packed weights: `[n, (k / 128) * 26]` (Base-3) or `[n, (k / 128) * 16]` (1-bit Sign).
    pub weights_packed: DevicePtr,
    /// Optional per-128-block FP32 scales `[n, k / 128]` (`4`-byte aligned; `None` implies `1.0`).
    pub group128_scales: Option<DevicePtr>,
    /// Output buffer `[m, n]` in BF16 (`2`-byte aligned) or FP32 (`4`-byte aligned).
    pub y_out: DevicePtr,
    /// Batch row count `M >= 1`.
    pub m: u32,
    /// Output feature count `N >= 1`.
    pub n: u32,
    /// Input feature count `K >= 128` (`K % 128 == 0`).
    pub k: u32,
}

/// Validated device buffers and dimensions for `fq15_complement_moe_gate_up_swiglu_sm121`.
#[derive(Clone, Copy, Debug)]
pub struct Fq15ComplementMoeGateUpArgs {
    /// Device table of `[num_experts]` raw device byte pointers (`8`-byte aligned).
    pub expert_ptrs: DevicePtr,
    /// Device table of `[num_experts]` tier flags (`1 = Base-3`, `0 = Sign-1b`).
    pub expert_is_b3: DevicePtr,
    /// Routed expert indices `[t * top_k]` in `i32` (`4`-byte aligned).
    pub route_idx: DevicePtr,
    /// Routed expert weights `[t * top_k]` in `f32` (`4`-byte aligned).
    pub route_w: DevicePtr,
    /// Hadamard-128 rotated token activations `[t, hidden]` in `f32` (`4`-byte aligned).
    pub x_rot: DevicePtr,
    /// Output SwiGLU buffer `[t * top_k, inter]` in `f32` (`4`-byte aligned).
    pub h_out: DevicePtr,
    /// Token count `t >= 1`.
    pub t: usize,
    /// Active experts per token `top_k >= 1`.
    pub top_k: usize,
    /// Model hidden dimension (`>= 128`, multiple of `128`).
    pub hidden: usize,
    /// Expert intermediate dimension (`>= 1`).
    pub inter: usize,
    /// Positive finite SwiGLU clamp limit (e.g. `10.0`).
    pub swiglu_limit: f32,
}

/// Validated device buffers and dimensions for `fq15_complement_moe_down_combine_bf16_sm121`.
#[derive(Clone, Copy, Debug)]
pub struct Fq15ComplementMoeDownArgs {
    /// Device table of `[num_experts]` raw device byte pointers (`8`-byte aligned).
    pub expert_ptrs: DevicePtr,
    /// Device table of `[num_experts]` tier flags (`1 = Base-3`, `0 = Sign-1b`).
    pub expert_is_b3: DevicePtr,
    /// Routed expert indices `[t * top_k]` in `i32` (`4`-byte aligned).
    pub route_idx: DevicePtr,
    /// Hadamard-128 rotated expert activations `[t * top_k, inter]` in `f32` (`4`-byte aligned).
    pub h_rot: DevicePtr,
    /// Combined BF16 output buffer `[t, hidden]` (`2`-byte aligned).
    pub out_bf16: DevicePtr,
    /// Token count `t >= 1`.
    pub t: usize,
    /// Active experts per token `top_k >= 1`.
    pub top_k: usize,
    /// Model hidden dimension (`>= 128`, multiple of `128`).
    pub hidden: usize,
    /// Expert intermediate dimension (`>= 128`, multiple of `128`).
    pub inter: usize,
}

fn validate_dense_gemv_args(
    name: &str,
    kernel: KernelHandle,
    args: &Fq15ComplementGemvArgs,
    bytes_per_block: u64,
    y_align: u64,
) -> Result<[u32; 3]> {
    ensure!(kernel.0 != 0, "{name}: requires a non-zero kernel handle");
    ensure!(
        args.m > 0 && args.n > 0 && args.k >= FQ15_COMPLEMENT_BLOCK_K,
        "{name}: invalid dims m={}, n={}, k={} (require m>0, n>0, k>={FQ15_COMPLEMENT_BLOCK_K})",
        args.m,
        args.n,
        args.k
    );
    ensure!(
        args.k.is_multiple_of(FQ15_COMPLEMENT_BLOCK_K),
        "{name}: k={} must be a multiple of {FQ15_COMPLEMENT_BLOCK_K}",
        args.k
    );
    ensure!(
        args.x_bf16 != DevicePtr::NULL
            && args.weights_packed != DevicePtr::NULL
            && args.y_out != DevicePtr::NULL,
        "{name}: required device pointer is NULL"
    );
    ensure!(
        args.x_bf16.0.is_multiple_of(2),
        "{name}: x_bf16 pointer {:#x} must be 2-byte aligned",
        args.x_bf16.0
    );
    ensure!(
        args.y_out.0.is_multiple_of(y_align),
        "{name}: y_out pointer {:#x} must be {y_align}-byte aligned",
        args.y_out.0
    );
    if let Some(scales) = args.group128_scales {
        ensure!(
            scales != DevicePtr::NULL && scales.0.is_multiple_of(4),
            "{name}: group128_scales pointer {:#x} must be non-NULL and 4-byte aligned",
            scales.0
        );
    }

    let m64 = u64::from(args.m);
    let n64 = u64::from(args.n);
    let k64 = u64::from(args.k);
    let blocks = k64 / u64::from(FQ15_COMPLEMENT_BLOCK_K);

    m64.checked_mul(k64)
        .and_then(|elems| elems.checked_mul(2))
        .with_context(|| {
            format!(
                "{name}: X byte extent overflow (m={}, k={})",
                args.m, args.k
            )
        })?;
    n64.checked_mul(blocks)
        .and_then(|blk_cnt| blk_cnt.checked_mul(bytes_per_block))
        .with_context(|| {
            format!(
                "{name}: weight byte extent overflow (n={}, k={})",
                args.n, args.k
            )
        })?;
    if args.group128_scales.is_some() {
        n64.checked_mul(blocks)
            .and_then(|blk_cnt| blk_cnt.checked_mul(4))
            .with_context(|| {
                format!(
                    "{name}: group128_scales byte extent overflow (n={}, k={})",
                    args.n, args.k
                )
            })?;
    }
    m64.checked_mul(n64)
        .and_then(|elems| elems.checked_mul(y_align))
        .with_context(|| {
            format!(
                "{name}: Y byte extent overflow (m={}, n={})",
                args.m, args.n
            )
        })?;

    Ok([
        div_ceil(args.n, FQ15_COMPLEMENT_ROWS_PER_CTA),
        div_ceil(args.m, FQ15_COMPLEMENT_GEMV_M_TILE),
        1,
    ])
}

/// Launch `fq15_complement_base3_gemv_bf16` (dense Base-3 Complement-Quotient LUT GEMV, BF16 out).
///
/// Grid: `(ceil(N / 64), ceil(M / 4), 1)`, Block: `(512, 1, 1)`, Dynamic SMEM: `0`.
///
/// # Errors
/// Fails closed before launch on null kernel handle/pointers, misaligned pointers, invalid
/// dimensions (`K % 128 != 0` or zero), or checked extent overflow.
pub fn launch_fq15_complement_base3_gemv_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Fq15ComplementGemvArgs,
    stream: u64,
) -> Result<()> {
    let grid = validate_dense_gemv_args(
        FQ15_COMPLEMENT_BASE3_GEMV_BF16_FN,
        kernel,
        args,
        FQ15_BASE3_BYTES_PER_BLOCK,
        2,
    )?;
    KernelLaunch::new(gpu, kernel)
        .grid(grid)
        .block([FQ15_COMPLEMENT_BLOCK_THREADS, 1, 1])
        .arg_ptr(args.x_bf16)
        .arg_ptr(args.weights_packed)
        .arg_ptr(args.group128_scales.unwrap_or(DevicePtr::NULL))
        .arg_ptr(args.y_out)
        .arg_u32(args.m)
        .arg_u32(args.n)
        .arg_u32(args.k)
        .launch(stream)
}

/// Launch `fq15_complement_base3_gemv_fp32out` (dense Base-3 Complement-Quotient LUT GEMV, FP32 out).
///
/// Grid: `(ceil(N / 64), ceil(M / 4), 1)`, Block: `(512, 1, 1)`, Dynamic SMEM: `0`.
///
/// # Errors
/// Fails closed before launch on null kernel handle/pointers, misaligned pointers, invalid
/// dimensions (`K % 128 != 0` or zero), or checked extent overflow.
pub fn launch_fq15_complement_base3_gemv_fp32out(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Fq15ComplementGemvArgs,
    stream: u64,
) -> Result<()> {
    let grid = validate_dense_gemv_args(
        FQ15_COMPLEMENT_BASE3_GEMV_FP32OUT_FN,
        kernel,
        args,
        FQ15_BASE3_BYTES_PER_BLOCK,
        4,
    )?;
    KernelLaunch::new(gpu, kernel)
        .grid(grid)
        .block([FQ15_COMPLEMENT_BLOCK_THREADS, 1, 1])
        .arg_ptr(args.x_bf16)
        .arg_ptr(args.weights_packed)
        .arg_ptr(args.group128_scales.unwrap_or(DevicePtr::NULL))
        .arg_ptr(args.y_out)
        .arg_u32(args.m)
        .arg_u32(args.n)
        .arg_u32(args.k)
        .launch(stream)
}

/// Launch `fq15_powerset_1bit_gemv_bf16` (dense 1-Bit Sign Power-Set LUT GEMV, BF16 out).
///
/// Grid: `(ceil(N / 64), ceil(M / 4), 1)`, Block: `(512, 1, 1)`, Dynamic SMEM: `0`.
///
/// # Errors
/// Fails closed before launch on null kernel handle/pointers, misaligned pointers, invalid
/// dimensions (`K % 128 != 0` or zero), or checked extent overflow.
pub fn launch_fq15_powerset_1bit_gemv_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Fq15ComplementGemvArgs,
    stream: u64,
) -> Result<()> {
    let grid = validate_dense_gemv_args(
        FQ15_POWERSET_1BIT_GEMV_BF16_FN,
        kernel,
        args,
        FQ15_SIGN1B_BYTES_PER_BLOCK,
        2,
    )?;
    KernelLaunch::new(gpu, kernel)
        .grid(grid)
        .block([FQ15_COMPLEMENT_BLOCK_THREADS, 1, 1])
        .arg_ptr(args.x_bf16)
        .arg_ptr(args.weights_packed)
        .arg_ptr(args.group128_scales.unwrap_or(DevicePtr::NULL))
        .arg_ptr(args.y_out)
        .arg_u32(args.m)
        .arg_u32(args.n)
        .arg_u32(args.k)
        .launch(stream)
}

/// Launch `fq15_complement_moe_gate_up_swiglu_sm121` (routed-MoE Gate + Up + SwiGLU).
///
/// Grid: `(ceil(inter / 64), t * top_k, 1)`, Block: `(512, 1, 1)`, Dynamic SMEM: `0`.
///
/// # Errors
/// Fails closed before launch on null kernel handle/pointers, misaligned pointers, invalid
/// dimensions (`t < 1`, `top_k < 1`, `hidden < 128`, `hidden % 128 != 0`, `inter < 1`),
/// non-finite/non-positive `swiglu_limit`, or `i32`/`u64` index overflow.
pub fn launch_fq15_complement_moe_gate_up_swiglu(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Fq15ComplementMoeGateUpArgs,
    stream: u64,
) -> Result<()> {
    const NAME: &str = FQ15_COMPLEMENT_MOE_GATE_UP_SWIGLU_FN;
    ensure!(kernel.0 != 0, "{NAME}: requires a non-zero kernel handle");
    ensure!(
        args.expert_ptrs != DevicePtr::NULL
            && args.expert_is_b3 != DevicePtr::NULL
            && args.route_idx != DevicePtr::NULL
            && args.route_w != DevicePtr::NULL
            && args.x_rot != DevicePtr::NULL
            && args.h_out != DevicePtr::NULL,
        "{NAME}: required device pointer is NULL"
    );
    ensure!(
        args.expert_ptrs.0.is_multiple_of(8)
            && args.route_idx.0.is_multiple_of(4)
            && args.route_w.0.is_multiple_of(4)
            && args.x_rot.0.is_multiple_of(4)
            && args.h_out.0.is_multiple_of(4),
        "{NAME}: misaligned device pointer"
    );
    ensure!(
        args.swiglu_limit.is_finite() && args.swiglu_limit > 0.0,
        "{NAME}: swiglu_limit={} must be finite and positive",
        args.swiglu_limit
    );

    let block_k = FQ15_COMPLEMENT_BLOCK_K as usize;
    ensure!(
        args.t >= 1
            && args.top_k >= 1
            && args.hidden >= block_k
            && args.hidden.is_multiple_of(block_k)
            && args.inter >= 1,
        "{NAME}: invalid dims t={}, top_k={}, hidden={}, inter={}",
        args.t,
        args.top_k,
        args.hidden,
        args.inter
    );

    let t_i32 = i32::try_from(args.t).with_context(|| format!("{NAME}: t overflows i32"))?;
    let top_k_i32 =
        i32::try_from(args.top_k).with_context(|| format!("{NAME}: top_k overflows i32"))?;
    let hidden_i32 =
        i32::try_from(args.hidden).with_context(|| format!("{NAME}: hidden overflows i32"))?;
    let inter_i32 =
        i32::try_from(args.inter).with_context(|| format!("{NAME}: inter overflows i32"))?;

    let picks = t_i32
        .checked_mul(top_k_i32)
        .with_context(|| format!("{NAME}: t * top_k overflow ({} * {})", args.t, args.top_k))?;
    let picks_u32 = u32::try_from(picks).with_context(|| format!("{NAME}: picks overflows u32"))?;
    let inter_u32 =
        u32::try_from(args.inter).with_context(|| format!("{NAME}: inter overflows u32"))?;

    let t64 = u64::try_from(args.t).with_context(|| format!("{NAME}: t overflows u64"))?;
    let hidden64 =
        u64::try_from(args.hidden).with_context(|| format!("{NAME}: hidden overflows u64"))?;
    let inter64 =
        u64::try_from(args.inter).with_context(|| format!("{NAME}: inter overflows u64"))?;
    let picks64 = u64::from(picks_u32);
    t64.checked_mul(hidden64)
        .and_then(|e| e.checked_mul(4))
        .with_context(|| format!("{NAME}: x_rot byte extent overflow"))?;
    picks64
        .checked_mul(inter64)
        .and_then(|e| e.checked_mul(4))
        .with_context(|| format!("{NAME}: h_out byte extent overflow"))?;

    KernelLaunch::new(gpu, kernel)
        .grid([
            div_ceil(inter_u32, FQ15_COMPLEMENT_ROWS_PER_CTA),
            picks_u32,
            1,
        ])
        .block([FQ15_COMPLEMENT_BLOCK_THREADS, 1, 1])
        .arg_ptr(args.expert_ptrs)
        .arg_ptr(args.expert_is_b3)
        .arg_ptr(args.route_idx)
        .arg_ptr(args.route_w)
        .arg_ptr(args.x_rot)
        .arg_ptr(args.h_out)
        .arg_i32(t_i32)
        .arg_i32(top_k_i32)
        .arg_i32(hidden_i32)
        .arg_i32(inter_i32)
        .arg_f32(args.swiglu_limit)
        .launch(stream)
}

/// Launch `fq15_complement_moe_down_combine_bf16_sm121` (routed-MoE Down + Top-K BF16 Combine).
///
/// Grid: `(ceil(hidden / 64), t, 1)`, Block: `(512, 1, 1)`, Dynamic SMEM: `0`.
///
/// # Errors
/// Fails closed before launch on null kernel handle/pointers, misaligned pointers, invalid
/// dimensions (`t < 1`, `top_k < 1`, `hidden`/`inter` `< 128` or not multiples of `128`),
/// or `i32`/`u64` index overflow.
pub fn launch_fq15_complement_moe_down_combine_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Fq15ComplementMoeDownArgs,
    stream: u64,
) -> Result<()> {
    const NAME: &str = FQ15_COMPLEMENT_MOE_DOWN_COMBINE_BF16_FN;
    ensure!(kernel.0 != 0, "{NAME}: requires a non-zero kernel handle");
    ensure!(
        args.expert_ptrs != DevicePtr::NULL
            && args.expert_is_b3 != DevicePtr::NULL
            && args.route_idx != DevicePtr::NULL
            && args.h_rot != DevicePtr::NULL
            && args.out_bf16 != DevicePtr::NULL,
        "{NAME}: required device pointer is NULL"
    );
    ensure!(
        args.expert_ptrs.0.is_multiple_of(8)
            && args.route_idx.0.is_multiple_of(4)
            && args.h_rot.0.is_multiple_of(4)
            && args.out_bf16.0.is_multiple_of(2),
        "{NAME}: misaligned device pointer"
    );

    let block_k = FQ15_COMPLEMENT_BLOCK_K as usize;
    ensure!(
        args.t >= 1
            && args.top_k >= 1
            && args.hidden >= block_k
            && args.hidden.is_multiple_of(block_k)
            && args.inter >= block_k
            && args.inter.is_multiple_of(block_k),
        "{NAME}: invalid dims t={}, top_k={}, hidden={}, inter={}",
        args.t,
        args.top_k,
        args.hidden,
        args.inter
    );

    let t_i32 = i32::try_from(args.t).with_context(|| format!("{NAME}: t overflows i32"))?;
    let top_k_i32 =
        i32::try_from(args.top_k).with_context(|| format!("{NAME}: top_k overflows i32"))?;
    let hidden_i32 =
        i32::try_from(args.hidden).with_context(|| format!("{NAME}: hidden overflows i32"))?;
    let inter_i32 =
        i32::try_from(args.inter).with_context(|| format!("{NAME}: inter overflows i32"))?;

    let picks = t_i32
        .checked_mul(top_k_i32)
        .with_context(|| format!("{NAME}: t * top_k overflow ({} * {})", args.t, args.top_k))?;
    let picks64 = u64::try_from(picks).with_context(|| format!("{NAME}: picks overflows u64"))?;
    let t_u32 = u32::try_from(args.t).with_context(|| format!("{NAME}: t overflows u32"))?;
    let hidden_u32 =
        u32::try_from(args.hidden).with_context(|| format!("{NAME}: hidden overflows u32"))?;
    let inter64 =
        u64::try_from(args.inter).with_context(|| format!("{NAME}: inter overflows u64"))?;

    picks64
        .checked_mul(inter64)
        .and_then(|e| e.checked_mul(4))
        .with_context(|| format!("{NAME}: h_rot byte extent overflow"))?;
    u64::from(t_u32)
        .checked_mul(u64::from(hidden_u32))
        .and_then(|e| e.checked_mul(2))
        .with_context(|| format!("{NAME}: out_bf16 byte extent overflow"))?;

    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(hidden_u32, FQ15_COMPLEMENT_ROWS_PER_CTA), t_u32, 1])
        .block([FQ15_COMPLEMENT_BLOCK_THREADS, 1, 1])
        .arg_ptr(args.expert_ptrs)
        .arg_ptr(args.expert_is_b3)
        .arg_ptr(args.route_idx)
        .arg_ptr(args.h_rot)
        .arg_ptr(args.out_bf16)
        .arg_i32(t_i32)
        .arg_i32(top_k_i32)
        .arg_i32(hidden_i32)
        .arg_i32(inter_i32)
        .launch(stream)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<Fq15ComplementLutConfigError>();
    assert_send_sync::<Fq15ComplementLutPolicy>();
    assert_send_sync::<Fq15ComplementGemvKernels>();
    assert_send_sync::<Fq15ComplementMoeKernels>();
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum RecordedArg {
        Buffer(u64),
        Bytes(Vec<u8>),
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RecordedLaunch {
        func: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: u64,
        args: Vec<RecordedArg>,
    }

    struct RecordingGpu {
        inner: MockGpuBackend,
        kernels: HashMap<(String, String), KernelHandle>,
        launches: Mutex<Vec<RecordedLaunch>>,
    }

    impl RecordingGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                kernels: HashMap::new(),
                launches: Mutex::new(Vec::new()),
            }
        }

        fn register(&mut self, module: &str, func: &str, handle: u64) {
            self.kernels
                .insert((module.to_owned(), func.to_owned()), KernelHandle(handle));
        }

        fn launches(&self) -> Vec<RecordedLaunch> {
            self.launches.lock().expect("lock poisoned").clone()
        }
    }

    impl GpuBackend for RecordingGpu {
        fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc(bytes)
        }
        fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc_managed(bytes)
        }
        fn free(&self, ptr: DevicePtr) -> Result<()> {
            self.inner.free(ptr)
        }
        fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
            self.inner.copy_h2d(src, dst)
        }
        fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
            self.inner.copy_d2h(src, dst)
        }
        fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
            self.inner.copy_d2d(src, dst, bytes)
        }
        fn launch(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            params: &mut [*mut std::ffi::c_void],
        ) -> Result<()> {
            self.inner
                .launch(func, grid, block, shared_mem, stream, params)
        }
        fn launch_typed_pdl(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            args: &[KernelArg<'_>],
            _pdl: bool,
        ) -> Result<()> {
            let captured = args
                .iter()
                .map(|a| match a {
                    KernelArg::Buffer(p) => RecordedArg::Buffer(p.0),
                    KernelArg::Bytes(b) => RecordedArg::Bytes(b.to_vec()),
                })
                .collect();
            self.launches
                .lock()
                .expect("lock poisoned")
                .push(RecordedLaunch {
                    func: func.0,
                    grid,
                    block,
                    shared_mem,
                    stream,
                    args: captured,
                });
            Ok(())
        }
        fn synchronize(&self, stream: u64) -> Result<()> {
            self.inner.synchronize(stream)
        }
        fn default_stream(&self) -> u64 {
            self.inner.default_stream()
        }
        #[track_caller]
        fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
            self.kernels
                .get(&(module.to_owned(), func_name.to_owned()))
                .copied()
                .ok_or_else(|| anyhow::anyhow!("missing kernel {module}::{func_name}"))
        }
        fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
            self.inner.memset(ptr, value, bytes)
        }
        fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, stream: u64) -> Result<()> {
            self.inner.memset_async(ptr, value, bytes, stream)
        }
        fn total_memory(&self) -> Result<usize> {
            self.inner.total_memory()
        }
        fn free_memory(&self) -> Result<usize> {
            self.inner.free_memory()
        }
    }

    #[test]
    fn policy_defaults_off_and_fails_closed_on_invalid_tokens() {
        assert_eq!(
            Fq15ComplementLutPolicy::default(),
            Fq15ComplementLutPolicy::Disabled
        );
        assert!(!Fq15ComplementLutPolicy::Disabled.is_enabled());
        assert!(Fq15ComplementLutPolicy::Enabled.is_enabled());

        for off in [
            None,
            Some(""),
            Some("   "),
            Some("0"),
            Some("false"),
            Some("OFF"),
            Some(" False "),
        ] {
            assert_eq!(
                Fq15ComplementLutPolicy::parse_optional(off).unwrap(),
                Fq15ComplementLutPolicy::Disabled,
                "token {off:?} should disable"
            );
        }
        for on in [Some("1"), Some("true"), Some("ON"), Some(" True ")] {
            assert_eq!(
                Fq15ComplementLutPolicy::parse_optional(on).unwrap(),
                Fq15ComplementLutPolicy::Enabled,
                "token {on:?} should enable"
            );
        }
        for bad in ["yes", "no", "2", "enabled", "auto"] {
            assert_eq!(
                Fq15ComplementLutPolicy::parse_optional(Some(bad)),
                Err(Fq15ComplementLutConfigError::InvalidToken(bad.to_owned())),
                "token {bad:?} must fail closed"
            );
        }

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let non_utf8 = OsStr::from_bytes(&[0xFF, 0xFE]);
            assert_eq!(
                Fq15ComplementLutPolicy::parse_os(Some(non_utf8)),
                Err(Fq15ComplementLutConfigError::NonUtf8)
            );
        }
    }

    #[test]
    fn moe_kernel_bundle_resolution_is_zero_overhead_when_off_and_fail_closed_when_on() {
        let mut gpu = RecordingGpu::new();
        // Missing both kernels
        assert!(Fq15ComplementMoeKernels::try_load(&gpu).is_none());
        assert!(
            Fq15ComplementMoeKernels::resolve_for_policy(
                Fq15ComplementLutPolicy::Disabled,
                Fq15ComplementMoeKernels::try_load(&gpu),
            )
            .unwrap()
            .is_none()
        );
        assert!(
            Fq15ComplementMoeKernels::resolve_for_policy(
                Fq15ComplementLutPolicy::Enabled,
                Fq15ComplementMoeKernels::try_load(&gpu),
            )
            .is_err()
        );

        // Only one kernel loaded -> still None and fails closed when Enabled
        gpu.register(
            FQ15_COMPLEMENT_MOE_MODULE,
            FQ15_COMPLEMENT_MOE_GATE_UP_SWIGLU_FN,
            101,
        );
        assert!(Fq15ComplementMoeKernels::try_load(&gpu).is_none());
        assert!(
            Fq15ComplementMoeKernels::resolve_for_policy(
                Fq15ComplementLutPolicy::Enabled,
                Fq15ComplementMoeKernels::try_load(&gpu),
            )
            .is_err()
        );

        // Both kernels loaded
        gpu.register(
            FQ15_COMPLEMENT_MOE_MODULE,
            FQ15_COMPLEMENT_MOE_DOWN_COMBINE_BF16_FN,
            102,
        );
        let loaded = Fq15ComplementMoeKernels::try_load(&gpu).expect("both kernels registered");
        assert_eq!(loaded.gate_up_swiglu().0, 101);
        assert_eq!(loaded.down_combine_bf16().0, 102);
        assert!(
            Fq15ComplementMoeKernels::resolve_for_policy(
                Fq15ComplementLutPolicy::Disabled,
                Some(loaded),
            )
            .unwrap()
            .is_none()
        );
        let resolved = Fq15ComplementMoeKernels::resolve_for_policy(
            Fq15ComplementLutPolicy::Enabled,
            Some(loaded),
        )
        .unwrap()
        .expect("enabled policy should resolve loaded kernels");
        assert_eq!(resolved.gate_up_swiglu().0, 101);
        assert_eq!(resolved.down_combine_bf16().0, 102);
    }

    #[test]
    fn dense_gemv_wrappers_verify_abi_grid_block_and_fail_closed_checks() {
        let mut gpu = RecordingGpu::new();
        gpu.register(
            FQ15_COMPLEMENT_LUT_GEMV_MODULE,
            FQ15_COMPLEMENT_BASE3_GEMV_BF16_FN,
            11,
        );
        gpu.register(
            FQ15_COMPLEMENT_LUT_GEMV_MODULE,
            FQ15_COMPLEMENT_BASE3_GEMV_FP32OUT_FN,
            12,
        );
        gpu.register(
            FQ15_COMPLEMENT_LUT_GEMV_MODULE,
            FQ15_POWERSET_1BIT_GEMV_BF16_FN,
            13,
        );
        let kernels = Fq15ComplementGemvKernels::try_load(&gpu).expect("all 3 dense kernels");

        let valid_bf16 = Fq15ComplementGemvArgs {
            x_bf16: DevicePtr(0x1000),
            weights_packed: DevicePtr(0x2000),
            group128_scales: Some(DevicePtr(0x3000)),
            y_out: DevicePtr(0x4002), // 2B-aligned BF16 ok
            m: 5,
            n: 130,
            k: 5120,
        };
        launch_fq15_complement_base3_gemv_bf16(&gpu, kernels.base3_bf16(), &valid_bf16, 7).unwrap();

        let valid_fp32 = Fq15ComplementGemvArgs {
            group128_scales: None,
            y_out: DevicePtr(0x4004), // 4B-aligned FP32 ok
            m: 1,
            n: 64,
            k: 128,
            ..valid_bf16
        };
        launch_fq15_complement_base3_gemv_fp32out(&gpu, kernels.base3_fp32out(), &valid_fp32, 8)
            .unwrap();
        launch_fq15_powerset_1bit_gemv_bf16(&gpu, kernels.powerset_1bit_bf16(), &valid_bf16, 9)
            .unwrap();

        let launches = gpu.launches();
        assert_eq!(launches.len(), 3);

        // Check Base-3 BF16 ABI & launch geometry
        assert_eq!(launches[0].func, 11);
        assert_eq!(launches[0].grid, [3, 2, 1]); // ceil(130/64)=3, ceil(5/4)=2
        assert_eq!(launches[0].block, [512, 1, 1]);
        assert_eq!(launches[0].shared_mem, 0);
        assert_eq!(launches[0].stream, 7);
        assert_eq!(
            launches[0].args,
            vec![
                RecordedArg::Buffer(0x1000),
                RecordedArg::Buffer(0x2000),
                RecordedArg::Buffer(0x3000),
                RecordedArg::Buffer(0x4002),
                RecordedArg::Bytes(5u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(130u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(5120u32.to_le_bytes().to_vec()),
            ]
        );

        // Check Base-3 FP32 out with None group128_scales -> NULL ptr
        assert_eq!(launches[1].func, 12);
        assert_eq!(launches[1].grid, [1, 1, 1]);
        assert_eq!(launches[1].block, [512, 1, 1]);
        assert_eq!(launches[1].shared_mem, 0);
        assert_eq!(launches[1].args[2], RecordedArg::Buffer(0));

        // Check 1-Bit Power-Set BF16
        assert_eq!(launches[2].func, 13);
        assert_eq!(launches[2].grid, [3, 2, 1]);
        assert_eq!(launches[2].block, [512, 1, 1]);
        assert_eq!(launches[2].shared_mem, 0);

        // Fail-closed error checks must not issue any launches
        let before = gpu.launches().len();
        assert!(
            launch_fq15_complement_base3_gemv_bf16(&gpu, KernelHandle(0), &valid_bf16, 0).is_err()
        );
        assert!(
            launch_fq15_complement_base3_gemv_fp32out(
                &gpu,
                kernels.base3_fp32out(),
                &Fq15ComplementGemvArgs {
                    y_out: DevicePtr(0x4002), // misaligned for f32!
                    ..valid_fp32
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_complement_base3_gemv_bf16(
                &gpu,
                kernels.base3_bf16(),
                &Fq15ComplementGemvArgs {
                    k: 192, // not multiple of 128
                    ..valid_bf16
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_powerset_1bit_gemv_bf16(
                &gpu,
                kernels.powerset_1bit_bf16(),
                &Fq15ComplementGemvArgs {
                    group128_scales: Some(DevicePtr::NULL),
                    ..valid_bf16
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_powerset_1bit_gemv_bf16(
                &gpu,
                kernels.powerset_1bit_bf16(),
                &Fq15ComplementGemvArgs { m: 0, ..valid_bf16 },
                0,
            )
            .is_err()
        );
        assert_eq!(gpu.launches().len(), before);
    }

    #[test]
    fn moe_wrappers_verify_exact_dsv41_abi_grid_block_and_fail_closed_checks() {
        let gpu = RecordingGpu::new();
        let gu_args = Fq15ComplementMoeGateUpArgs {
            expert_ptrs: DevicePtr(0x10_0000),
            expert_is_b3: DevicePtr(0x20_0001), // u8: 1B aligned ok
            route_idx: DevicePtr(0x30_0000),
            route_w: DevicePtr(0x40_0000),
            x_rot: DevicePtr(0x50_0000),
            h_out: DevicePtr(0x60_0000),
            t: 4,
            top_k: 8,
            hidden: 5120,
            inter: 2304,
            swiglu_limit: 10.0,
        };
        launch_fq15_complement_moe_gate_up_swiglu(&gpu, KernelHandle(201), &gu_args, 42).unwrap();

        let dn_args = Fq15ComplementMoeDownArgs {
            expert_ptrs: DevicePtr(0x10_0000),
            expert_is_b3: DevicePtr(0x20_0001),
            route_idx: DevicePtr(0x30_0000),
            h_rot: DevicePtr(0x60_0000),
            out_bf16: DevicePtr(0x70_0002), // bf16: 2B aligned ok
            t: 4,
            top_k: 8,
            hidden: 5120,
            inter: 2304,
        };
        launch_fq15_complement_moe_down_combine_bf16(&gpu, KernelHandle(202), &dn_args, 42)
            .unwrap();

        let launches = gpu.launches();
        assert_eq!(launches.len(), 2);

        // Gate+Up+SwiGLU: grid = (2304/64=36, 4*8=32, 1), block = (512, 1, 1), smem = 0
        assert_eq!(launches[0].func, 201);
        assert_eq!(launches[0].grid, [36, 32, 1]);
        assert_eq!(launches[0].block, [512, 1, 1]);
        assert_eq!(launches[0].shared_mem, 0);
        assert_eq!(launches[0].stream, 42);
        assert_eq!(
            launches[0].args,
            vec![
                RecordedArg::Buffer(0x10_0000),
                RecordedArg::Buffer(0x20_0001),
                RecordedArg::Buffer(0x30_0000),
                RecordedArg::Buffer(0x40_0000),
                RecordedArg::Buffer(0x50_0000),
                RecordedArg::Buffer(0x60_0000),
                RecordedArg::Bytes(4i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(8i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(5120i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(2304i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(10.0f32.to_le_bytes().to_vec()),
            ]
        );

        // Down+Combine BF16: grid = (5120/64=80, 4, 1), block = (512, 1, 1), smem = 0
        assert_eq!(launches[1].func, 202);
        assert_eq!(launches[1].grid, [80, 4, 1]);
        assert_eq!(launches[1].block, [512, 1, 1]);
        assert_eq!(launches[1].shared_mem, 0);
        assert_eq!(launches[1].stream, 42);
        assert_eq!(
            launches[1].args,
            vec![
                RecordedArg::Buffer(0x10_0000),
                RecordedArg::Buffer(0x20_0001),
                RecordedArg::Buffer(0x30_0000),
                RecordedArg::Buffer(0x60_0000),
                RecordedArg::Buffer(0x70_0002),
                RecordedArg::Bytes(4i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(8i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(5120i32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(2304i32.to_le_bytes().to_vec()),
            ]
        );

        // Fail-closed checks must not issue launches
        let before = gpu.launches().len();
        assert!(
            launch_fq15_complement_moe_gate_up_swiglu(&gpu, KernelHandle(0), &gu_args, 0).is_err()
        );
        assert!(
            launch_fq15_complement_moe_gate_up_swiglu(
                &gpu,
                KernelHandle(201),
                &Fq15ComplementMoeGateUpArgs {
                    swiglu_limit: f32::NAN,
                    ..gu_args
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_complement_moe_gate_up_swiglu(
                &gpu,
                KernelHandle(201),
                &Fq15ComplementMoeGateUpArgs {
                    hidden: 5100,
                    ..gu_args
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_complement_moe_gate_up_swiglu(
                &gpu,
                KernelHandle(201),
                &Fq15ComplementMoeGateUpArgs {
                    t: i32::MAX as usize,
                    top_k: 2,
                    ..gu_args
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_complement_moe_down_combine_bf16(
                &gpu,
                KernelHandle(202),
                &Fq15ComplementMoeDownArgs {
                    inter: 2300, // down_combine requires inter % 128 == 0
                    ..dn_args
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_complement_moe_down_combine_bf16(
                &gpu,
                KernelHandle(202),
                &Fq15ComplementMoeDownArgs {
                    expert_ptrs: DevicePtr(0x10_0004), // misaligned for u64*
                    ..dn_args
                },
                0,
            )
            .is_err()
        );
        assert!(
            launch_fq15_complement_moe_down_combine_bf16(
                &gpu,
                KernelHandle(202),
                &Fq15ComplementMoeDownArgs {
                    out_bf16: DevicePtr::NULL,
                    ..dn_args
                },
                0,
            )
            .is_err()
        );
        assert_eq!(gpu.launches().len(), before);
    }
}
