// SPDX-License-Identifier: AGPL-3.0-only

//! Opt-in Tensor-Core `m16n8k16` verify and concurrent-decode admission for
//! Bennett-LUT 3-bit and 4-bit QTIP weights on Blackwell (`sm_121a`/`sm_120a`).
//!
//! Activated exclusively when `ATLAS_QTIP_TC_VERIFY=1` is set in the process
//! environment (default OFF, fail-closed on invalid values). Admits small-batch
//! shapes (`M in 2..=16`, `K % 64 == 0`, `N % 8 == 0`) targeting `DSpark16`
//! verify and `C=8` concurrent decode.

use std::fmt;
use std::sync::{Once, OnceLock};

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// Opt-in environment variable enabling the Tensor-Core Bennett-LUT verify path.
pub const TC_VERIFY_ENV: &str = "ATLAS_QTIP_TC_VERIFY";
/// CUDA module name containing the `sm_121a` Bennett-LUT Tensor-Core kernels.
pub const TC_VERIFY_CUDA_MODULE: &str = "qtip_bennett_tc_gemm";
/// CUDA kernel symbol for 3-bit Bennett-LUT `m16n8k16` Tensor-Core GEMM.
pub const BENNETT3_TC_KERNEL_NAME: &str = "bennett3_tc_gemm_m16_bf16";
/// CUDA kernel symbol for 4-bit Bennett-LUT `m16n8k16` Tensor-Core GEMM.
pub const BENNETT4_TC_KERNEL_NAME: &str = "bennett4_tc_gemm_m16_bf16";
/// CUDA kernel symbol for worklist-grouped 3-bit Bennett-LUT `m16n8k16` MoE Tensor-Core GEMM.
pub const BENNETT3_MOE_TC_KERNEL_NAME: &str = "bennett3_moe_grouped_tc_gemm_m16_bf16";
/// CUDA kernel symbol for worklist-grouped 4-bit Bennett-LUT `m16n8k16` MoE Tensor-Core GEMM.
pub const BENNETT4_MOE_TC_KERNEL_NAME: &str = "bennett4_moe_grouped_tc_gemm_m16_bf16";
/// CUDA kernel symbol for fused SwiGLU worklist-grouped 3-bit Bennett-LUT `m16n8k16` MoE Stage-1.
pub const BENNETT3_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME: &str =
    "bennett3_moe_grouped_stage1_swiglu_tc_m16";
/// CUDA kernel symbol for fused SwiGLU worklist-grouped 4-bit Bennett-LUT `m16n8k16` MoE Stage-1.
pub const BENNETT4_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME: &str =
    "bennett4_moe_grouped_stage1_swiglu_tc_m16";
/// Minimum batch size `M` admitted to the Tensor-Core verify path (`M = 1` stays on GEMV).
pub const TC_VERIFY_MIN_M: usize = 2;
/// Maximum batch size `M` admitted to a single `m16n8k16` M-tile.
pub const TC_VERIFY_MAX_M: usize = 16;
/// Required `K` alignment (four `k=16` MMA tiles per K-step).
pub const TC_VERIFY_K_ALIGN: usize = 64;
/// Required `N` alignment (one `n=8` MMA tile per CTA).
pub const TC_VERIFY_N_ALIGN: usize = 8;
/// Minimum and alignment granularity for quantization `group_size`.
pub const TC_VERIFY_GROUP_ALIGN: usize = 8;
/// Threads per CTA (4 warps x 32 lanes, K-sliced across warps).
pub const TC_VERIFY_BLOCK_THREADS: u32 = 128;
/// Output columns computed by each CTA (`BN = 8`).
pub const TC_VERIFY_TILE_N: usize = 8;
/// Output rows computed by each CTA (`BM = 16`).
pub const TC_VERIFY_TILE_M: usize = 16;

/// Error returned when `ATLAS_QTIP_TC_VERIFY` contains an unrecognized value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcVerifyEnvError {
    raw: String,
}

impl TcVerifyEnvError {
    /// Returns the rejected raw environment variable string.
    #[must_use]
    pub fn raw_value(&self) -> &str {
        &self.raw
    }
}

impl fmt::Display for TcVerifyEnvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid {TC_VERIFY_ENV} value {:?}; expected 0/1/false/true/off/on",
            self.raw
        )
    }
}

impl std::error::Error for TcVerifyEnvError {}

/// Parses an optional `ATLAS_QTIP_TC_VERIFY` string with strict fail-closed semantics.
///
/// Unset (`None`), `"0"`, `"false"`, and `"off"` evaluate to `Ok(false)`.
/// `"1"`, `"true"`, and `"on"` evaluate to `Ok(true)`. Any other value returns
/// an error so callers fail closed.
///
/// # Errors
///
/// Returns [`TcVerifyEnvError`] if `raw` is `Some` and does not match one of the
/// recognized boolean tokens (case-insensitive, surrounding ASCII whitespace trimmed).
pub fn parse_tc_verify_env(raw: Option<&str>) -> Result<bool, TcVerifyEnvError> {
    let Some(value) = raw else {
        return Ok(false);
    };
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
    {
        Ok(true)
    } else if trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Ok(false)
    } else {
        Err(TcVerifyEnvError {
            raw: value.to_owned(),
        })
    }
}

/// Returns whether the Tensor-Core verify path is opted-in via `ATLAS_QTIP_TC_VERIFY`.
///
/// Defaults to `false` when unset and fails closed (`false`) on invalid or
/// non-UTF-8 environment values.
#[must_use]
pub fn is_tc_verify_enabled() -> bool {
    match std::env::var(TC_VERIFY_ENV) {
        Ok(val) => parse_tc_verify_env(Some(&val)).unwrap_or(false),
        Err(_) => false,
    }
}

/// Selected Blackwell `sm_121a` Tensor-Core Bennett-LUT kernel variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TcVerifyKernel {
    /// 3-bit Bennett LUT (`8`-entry codebook in 32-byte SMEM) `m16n8k16` GEMM.
    Bennett3M16Bf16,
    /// 4-bit Bennett LUT (`16`-entry codebook in 32-byte SMEM) `m16n8k16` GEMM.
    Bennett4M16Bf16,
}

impl TcVerifyKernel {
    /// CUDA entry-point symbol name inside [`TC_VERIFY_CUDA_MODULE`].
    #[must_use]
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::Bennett3M16Bf16 => BENNETT3_TC_KERNEL_NAME,
            Self::Bennett4M16Bf16 => BENNETT4_TC_KERNEL_NAME,
        }
    }

    /// CUDA entry-point symbol name for the worklist-grouped MoE kernel inside
    /// [`TC_VERIFY_CUDA_MODULE`].
    #[must_use]
    pub const fn grouped_symbol_name(self) -> &'static str {
        match self {
            Self::Bennett3M16Bf16 => BENNETT3_MOE_TC_KERNEL_NAME,
            Self::Bennett4M16Bf16 => BENNETT4_MOE_TC_KERNEL_NAME,
        }
    }

    /// CUDA entry-point symbol name for the fused SwiGLU worklist-grouped MoE
    /// Stage-1 kernel inside [`TC_VERIFY_CUDA_MODULE`].
    #[must_use]
    pub const fn grouped_stage1_swiglu_symbol_name(self) -> &'static str {
        match self {
            Self::Bennett3M16Bf16 => BENNETT3_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME,
            Self::Bennett4M16Bf16 => BENNETT4_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME,
        }
    }

    /// CUDA module name hosting this kernel.
    #[must_use]
    pub const fn module_name(self) -> &'static str {
        TC_VERIFY_CUDA_MODULE
    }

    /// Quantization bit-width handled by this kernel (`3` or `4`).
    #[must_use]
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bennett3M16Bf16 => 3,
            Self::Bennett4M16Bf16 => 4,
        }
    }
}

/// Selects the Tensor-Core Bennett-LUT kernel for a given batch size and bit-width.
///
/// Admits `m_rows` in `2..=16` and `bits` in `{3, 4}`. Returns `None` outside
/// these bounds so callers fall back to the SIMT GEMV or prefill GEMM path.
#[must_use]
pub fn select_tc_verify_kernel(m_rows: usize, bits: u8) -> Option<TcVerifyKernel> {
    if !(TC_VERIFY_MIN_M..=TC_VERIFY_MAX_M).contains(&m_rows) {
        return None;
    }
    match bits {
        3 => Some(TcVerifyKernel::Bennett3M16Bf16),
        4 => Some(TcVerifyKernel::Bennett4M16Bf16),
        _ => None,
    }
}

/// Reason a GEMM geometry or quantization configuration was rejected by [`TcVerifyPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TcVerifyRejectReason {
    /// Batch size `M` is outside `2..=16`.
    BatchOutOfRange { m_rows: usize },
    /// Bit-width is not `3` or `4`.
    UnsupportedBits { bits: u8 },
    /// Output width `N` is zero or not a multiple of `8`.
    InvalidN { n_cols: usize },
    /// Inner dimension `K` is zero or not a multiple of `64`.
    InvalidK { k_dim: usize },
    /// Quantization `group_size` is `< 8`, not a multiple of `8`, or does not divide `K`.
    InvalidGroupSize { group_size: usize, k_dim: usize },
    /// Launch grid dimension exceeds `u32::MAX`.
    GridOverflow { grid_x: usize },
    /// Grouped MoE `max_active_experts` is zero or exceeds `u32::MAX`.
    InvalidMaxActiveExperts { max_active_experts: usize },
    /// Per-expert weight stride (`W_q` bytes) is smaller than the minimum packed
    /// expert footprint or misaligned for 4-bit `uint32_t` loads.
    InvalidExpertQStride {
        expert_q_stride_bytes: u64,
        min_required_bytes: u64,
    },
    /// Per-expert scale stride (`W_scales` elements) is smaller than `N * (K / group_size)`.
    InvalidExpertScaleStride {
        expert_s_stride_elems: u64,
        min_required_elems: u64,
    },
}

impl fmt::Display for TcVerifyRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BatchOutOfRange { m_rows } => write!(
                f,
                "batch size M={m_rows} outside admitted range {TC_VERIFY_MIN_M}..={TC_VERIFY_MAX_M}"
            ),
            Self::UnsupportedBits { bits } => {
                write!(
                    f,
                    "unsupported Bennett-LUT bit-width {bits}; expected 3 or 4"
                )
            }
            Self::InvalidN { n_cols } => write!(
                f,
                "output dimension N={n_cols} must be non-zero and divisible by {TC_VERIFY_N_ALIGN}"
            ),
            Self::InvalidK { k_dim } => write!(
                f,
                "inner dimension K={k_dim} must be non-zero and divisible by {TC_VERIFY_K_ALIGN}"
            ),
            Self::InvalidGroupSize { group_size, k_dim } => write!(
                f,
                "group_size={group_size} must be >= {TC_VERIFY_GROUP_ALIGN}, divisible by {TC_VERIFY_GROUP_ALIGN}, and divide K={k_dim}"
            ),
            Self::GridOverflow { grid_x } => {
                write!(f, "computed grid_x={grid_x} exceeds u32::MAX")
            }
            Self::InvalidMaxActiveExperts { max_active_experts } => write!(
                f,
                "max_active_experts={max_active_experts} must be in 1..={}",
                u32::MAX
            ),
            Self::InvalidExpertQStride {
                expert_q_stride_bytes,
                min_required_bytes,
            } => write!(
                f,
                "expert_q_stride_bytes={expert_q_stride_bytes} must be >= {min_required_bytes} (and 4-byte aligned for 4-bit)"
            ),
            Self::InvalidExpertScaleStride {
                expert_s_stride_elems,
                min_required_elems,
            } => write!(
                f,
                "expert_s_stride_elems={expert_s_stride_elems} must be >= {min_required_elems}"
            ),
        }
    }
}

impl std::error::Error for TcVerifyRejectReason {}

/// Validated launch plan for the `m16n8k16` Tensor-Core Bennett-LUT verify kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TcVerifyPlan {
    kernel: TcVerifyKernel,
    m_rows: usize,
    n_cols: usize,
    k_dim: usize,
    group_size: usize,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
}

impl TcVerifyPlan {
    /// Validates shape and quantization constraints and constructs a launch plan.
    ///
    /// Admits `M in 2..=16`, `N > 0 && N % 8 == 0`, `K > 0 && K % 64 == 0`,
    /// `group_size >= 8 && group_size % 8 == 0 && K % group_size == 0`, and
    /// `bits in {3, 4}`.
    ///
    /// # Errors
    ///
    /// Returns [`TcVerifyRejectReason`] describing the first violated invariant.
    pub fn try_new(
        m_rows: usize,
        n_cols: usize,
        k_dim: usize,
        group_size: usize,
        bits: u8,
    ) -> Result<Self, TcVerifyRejectReason> {
        if !(TC_VERIFY_MIN_M..=TC_VERIFY_MAX_M).contains(&m_rows) {
            return Err(TcVerifyRejectReason::BatchOutOfRange { m_rows });
        }
        let Some(kernel) = select_tc_verify_kernel(m_rows, bits) else {
            return Err(TcVerifyRejectReason::UnsupportedBits { bits });
        };
        if n_cols == 0 || !n_cols.is_multiple_of(TC_VERIFY_N_ALIGN) {
            return Err(TcVerifyRejectReason::InvalidN { n_cols });
        }
        if k_dim == 0 || !k_dim.is_multiple_of(TC_VERIFY_K_ALIGN) {
            return Err(TcVerifyRejectReason::InvalidK { k_dim });
        }
        if group_size < TC_VERIFY_GROUP_ALIGN
            || !group_size.is_multiple_of(TC_VERIFY_GROUP_ALIGN)
            || !k_dim.is_multiple_of(group_size)
        {
            return Err(TcVerifyRejectReason::InvalidGroupSize { group_size, k_dim });
        }

        let grid_x_usize = n_cols / TC_VERIFY_TILE_N;
        let grid_x =
            u32::try_from(grid_x_usize).map_err(|_| TcVerifyRejectReason::GridOverflow {
                grid_x: grid_x_usize,
            })?;
        let grid_y = u32::try_from(m_rows.div_ceil(TC_VERIFY_TILE_M))
            .expect("m_rows is bounded to 2..=16 so grid_y is always 1");

        Ok(Self {
            kernel,
            m_rows,
            n_cols,
            k_dim,
            group_size,
            grid_dim: [grid_x, grid_y, 1],
            block_dim: [TC_VERIFY_BLOCK_THREADS, 1, 1],
        })
    }

    /// Selected Tensor-Core kernel variant.
    #[must_use]
    pub const fn kernel(&self) -> TcVerifyKernel {
        self.kernel
    }

    /// CUDA entry-point symbol name for this plan.
    #[must_use]
    pub const fn symbol_name(&self) -> &'static str {
        self.kernel.symbol_name()
    }

    /// CUDA module name for this plan.
    #[must_use]
    pub const fn module_name(&self) -> &'static str {
        self.kernel.module_name()
    }

    /// Admitted batch size `M`.
    #[must_use]
    pub const fn m_rows(&self) -> usize {
        self.m_rows
    }

    /// Admitted output width `N`.
    #[must_use]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Admitted inner dimension `K`.
    #[must_use]
    pub const fn k_dim(&self) -> usize {
        self.k_dim
    }

    /// Admitted quantization `group_size`.
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.group_size
    }

    /// CUDA launch grid dimensions `(grid_x, grid_y, grid_z)`.
    #[must_use]
    pub const fn grid_dim(&self) -> [u32; 3] {
        self.grid_dim
    }

    /// CUDA launch block dimensions `(block_x, block_y, block_z)`.
    #[must_use]
    pub const fn block_dim(&self) -> [u32; 3] {
        self.block_dim
    }
}

/// Validated launch plan for the worklist-grouped `m16n8k16` Bennett-LUT MoE
/// Tensor-Core kernel (`gridDim.z = max_active_experts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GroupedTcVerifyPlan {
    base: TcVerifyPlan,
    max_active_experts: usize,
    expert_q_stride_bytes: u64,
    expert_s_stride_elems: u64,
    grid_dim: [u32; 3],
}

impl GroupedTcVerifyPlan {
    /// Validates grouped MoE geometry, active-expert worklist bound, and per-expert
    /// weight/scale strides.
    ///
    /// # Errors
    ///
    /// Returns [`TcVerifyRejectReason`] describing the first violated invariant.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        max_m_rows: usize,
        max_active_experts: usize,
        n_cols: usize,
        k_dim: usize,
        group_size: usize,
        bits: u8,
        expert_q_stride_bytes: u64,
        expert_s_stride_elems: u64,
    ) -> Result<Self, TcVerifyRejectReason> {
        let base = TcVerifyPlan::try_new(max_m_rows, n_cols, k_dim, group_size, bits)?;
        if max_active_experts == 0 {
            return Err(TcVerifyRejectReason::InvalidMaxActiveExperts { max_active_experts });
        }
        let grid_z = u32::try_from(max_active_experts)
            .map_err(|_| TcVerifyRejectReason::InvalidMaxActiveExperts { max_active_experts })?;

        let n_u64 = n_cols as u64;
        let k_u64 = k_dim as u64;
        let min_q_bytes = n_u64.saturating_mul(k_u64).saturating_mul(u64::from(bits)) / 8;
        if expert_q_stride_bytes < min_q_bytes
            || (bits == 4 && !expert_q_stride_bytes.is_multiple_of(4))
        {
            return Err(TcVerifyRejectReason::InvalidExpertQStride {
                expert_q_stride_bytes,
                min_required_bytes: min_q_bytes,
            });
        }

        let num_groups = (k_dim / group_size) as u64;
        let min_s_elems = n_u64.saturating_mul(num_groups);
        if expert_s_stride_elems < min_s_elems {
            return Err(TcVerifyRejectReason::InvalidExpertScaleStride {
                expert_s_stride_elems,
                min_required_elems: min_s_elems,
            });
        }

        let base_grid = base.grid_dim();
        Ok(Self {
            base,
            max_active_experts,
            expert_q_stride_bytes,
            expert_s_stride_elems,
            grid_dim: [base_grid[0], base_grid[1], grid_z],
        })
    }

    /// Selected Tensor-Core kernel variant (`3`-bit or `4`-bit).
    #[must_use]
    pub const fn kernel(&self) -> TcVerifyKernel {
        self.base.kernel()
    }

    /// CUDA entry-point symbol name for this grouped MoE plan.
    #[must_use]
    pub const fn symbol_name(&self) -> &'static str {
        self.base.kernel().grouped_symbol_name()
    }

    /// CUDA module name for this plan.
    #[must_use]
    pub const fn module_name(&self) -> &'static str {
        self.base.module_name()
    }

    /// Admitted batch size upper bound `M` (`2..=16`).
    #[must_use]
    pub const fn max_m_rows(&self) -> usize {
        self.base.m_rows()
    }

    /// Upper bound on active experts dispatched along `gridDim.z`.
    #[must_use]
    pub const fn max_active_experts(&self) -> usize {
        self.max_active_experts
    }

    /// Admitted output width `N`.
    #[must_use]
    pub const fn n_cols(&self) -> usize {
        self.base.n_cols()
    }

    /// Admitted inner dimension `K`.
    #[must_use]
    pub const fn k_dim(&self) -> usize {
        self.base.k_dim()
    }

    /// Admitted quantization `group_size`.
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.base.group_size()
    }

    /// Byte stride between adjacent experts in `W_q`.
    #[must_use]
    pub const fn expert_q_stride_bytes(&self) -> u64 {
        self.expert_q_stride_bytes
    }

    /// Element stride (`__half` count) between adjacent experts in `W_scales`.
    #[must_use]
    pub const fn expert_s_stride_elems(&self) -> u64 {
        self.expert_s_stride_elems
    }

    /// CUDA launch grid dimensions `(grid_x, grid_y, max_active_experts)`.
    #[must_use]
    pub const fn grid_dim(&self) -> [u32; 3] {
        self.grid_dim
    }

    /// CUDA launch block dimensions `(128, 1, 1)`.
    #[must_use]
    pub const fn block_dim(&self) -> [u32; 3] {
        self.base.block_dim()
    }
}

/// Validated launch plan for the fused SwiGLU worklist-grouped `m16n8k16`
/// Bennett-LUT MoE Stage-1 kernel (`W13 [2 * inter, K]` -> FP32 `inter_f32` + `inter_amax`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GroupedStage1SwigluPlan {
    base: TcVerifyPlan,
    max_active_experts: usize,
    expert_q_stride_bytes: u64,
    expert_s_stride_elems: u64,
    grid_dim: [u32; 3],
}

impl GroupedStage1SwigluPlan {
    /// Validates fused Stage-1 SwiGLU geometry, active-expert worklist bound, and
    /// per-expert `W13` (`[2 * inter, K]`) weight/scale strides.
    ///
    /// # Errors
    ///
    /// Returns [`TcVerifyRejectReason`] describing the first violated invariant.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        max_m_rows: usize,
        max_active_experts: usize,
        inter: usize,
        k_dim: usize,
        group_size: usize,
        bits: u8,
        expert_q_stride_bytes: u64,
        expert_s_stride_elems: u64,
    ) -> Result<Self, TcVerifyRejectReason> {
        let base = TcVerifyPlan::try_new(max_m_rows, inter, k_dim, group_size, bits)?;
        if max_active_experts == 0 {
            return Err(TcVerifyRejectReason::InvalidMaxActiveExperts { max_active_experts });
        }
        let grid_z = u32::try_from(max_active_experts)
            .map_err(|_| TcVerifyRejectReason::InvalidMaxActiveExperts { max_active_experts })?;

        let w13_rows_u64 = (inter as u64).saturating_mul(2);
        let k_u64 = k_dim as u64;
        let min_q_bytes = w13_rows_u64
            .saturating_mul(k_u64)
            .saturating_mul(u64::from(bits))
            / 8;
        if expert_q_stride_bytes < min_q_bytes
            || (bits == 4 && !expert_q_stride_bytes.is_multiple_of(4))
        {
            return Err(TcVerifyRejectReason::InvalidExpertQStride {
                expert_q_stride_bytes,
                min_required_bytes: min_q_bytes,
            });
        }

        let num_groups = (k_dim / group_size) as u64;
        let min_s_elems = w13_rows_u64.saturating_mul(num_groups);
        if expert_s_stride_elems < min_s_elems {
            return Err(TcVerifyRejectReason::InvalidExpertScaleStride {
                expert_s_stride_elems,
                min_required_elems: min_s_elems,
            });
        }

        let base_grid = base.grid_dim();
        Ok(Self {
            base,
            max_active_experts,
            expert_q_stride_bytes,
            expert_s_stride_elems,
            grid_dim: [base_grid[0], base_grid[1], grid_z],
        })
    }

    /// Selected Tensor-Core kernel variant (`3`-bit or `4`-bit).
    #[must_use]
    pub const fn kernel(&self) -> TcVerifyKernel {
        self.base.kernel()
    }

    /// CUDA entry-point symbol name for this fused Stage-1 SwiGLU plan.
    #[must_use]
    pub const fn symbol_name(&self) -> &'static str {
        self.base.kernel().grouped_stage1_swiglu_symbol_name()
    }

    /// CUDA module name for this plan.
    #[must_use]
    pub const fn module_name(&self) -> &'static str {
        self.base.module_name()
    }

    /// Admitted batch size upper bound `M` (`2..=16`).
    #[must_use]
    pub const fn max_m_rows(&self) -> usize {
        self.base.m_rows()
    }

    /// Upper bound on active experts dispatched along `gridDim.z`.
    #[must_use]
    pub const fn max_active_experts(&self) -> usize {
        self.max_active_experts
    }

    /// Admitted intermediate width `inter` (output columns of `inter_f32`).
    #[must_use]
    pub const fn inter(&self) -> usize {
        self.base.n_cols()
    }

    /// Stacked `W13` row count (`2 * inter`, covering gate and up projections).
    #[must_use]
    pub const fn w13_rows(&self) -> usize {
        self.base.n_cols() * 2
    }

    /// Admitted inner dimension `K`.
    #[must_use]
    pub const fn k_dim(&self) -> usize {
        self.base.k_dim()
    }

    /// Admitted quantization `group_size`.
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.base.group_size()
    }

    /// Byte stride between adjacent experts in `W13_q`.
    #[must_use]
    pub const fn expert_q_stride_bytes(&self) -> u64 {
        self.expert_q_stride_bytes
    }

    /// Element stride (`__half` count) between adjacent experts in `W13_scales`.
    #[must_use]
    pub const fn expert_s_stride_elems(&self) -> u64 {
        self.expert_s_stride_elems
    }

    /// CUDA launch grid dimensions `(inter / 8, 1, max_active_experts)`.
    #[must_use]
    pub const fn grid_dim(&self) -> [u32; 3] {
        self.grid_dim
    }

    /// CUDA launch block dimensions `(128, 1, 1)`.
    #[must_use]
    pub const fn block_dim(&self) -> [u32; 3] {
        self.base.block_dim()
    }
}

/// Device pointers describing a compact grouped MoE worklist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedMoeWorklist {
    /// `[max_active_experts]` `int32_t` active expert IDs.
    pub active_exps: DevicePtr,
    /// `[max_active_experts]` `int32_t` token-slot base offsets in `exp_toks`/`y_bf16`.
    pub active_offsets: DevicePtr,
    /// `[1]` `int32_t` active expert count on device.
    pub num_active: DevicePtr,
    /// `[num_experts]` `int32_t` assigned token count per expert.
    pub exp_counts: DevicePtr,
    /// `[picks]` `int32_t` gathered token row indices into `x_bf16`.
    pub exp_toks: DevicePtr,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TcVerifyKernel>();
    assert_send_sync::<TcVerifyPlan>();
    assert_send_sync::<GroupedTcVerifyPlan>();
    assert_send_sync::<GroupedStage1SwigluPlan>();
    assert_send_sync::<GroupedMoeWorklist>();
    assert_send_sync::<TcVerifyRejectReason>();
    assert_send_sync::<TcVerifyEnvError>();
};

/// Cached process-wide check for `ATLAS_QTIP_TC_VERIFY=1` (zero overhead when off).
#[inline]
#[must_use]
pub fn env_enabled_cached() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(is_tc_verify_enabled)
}

#[derive(Clone, Copy)]
struct BennettTcHandles {
    b3: KernelHandle,
    b4: KernelHandle,
    b3_moe: KernelHandle,
    b4_moe: KernelHandle,
    b3_moe_swiglu: KernelHandle,
    b4_moe_swiglu: KernelHandle,
}

fn tc_handles(gpu: &dyn GpuBackend) -> Option<BennettTcHandles> {
    static K: OnceLock<Option<BennettTcHandles>> = OnceLock::new();
    *K.get_or_init(|| {
        let b3 = gpu
            .kernel(TC_VERIFY_CUDA_MODULE, BENNETT3_TC_KERNEL_NAME)
            .ok()?;
        let b4 = gpu
            .kernel(TC_VERIFY_CUDA_MODULE, BENNETT4_TC_KERNEL_NAME)
            .ok()?;
        let b3_moe = gpu
            .kernel(TC_VERIFY_CUDA_MODULE, BENNETT3_MOE_TC_KERNEL_NAME)
            .ok()?;
        let b4_moe = gpu
            .kernel(TC_VERIFY_CUDA_MODULE, BENNETT4_MOE_TC_KERNEL_NAME)
            .ok()?;
        let b3_moe_swiglu = gpu
            .kernel(
                TC_VERIFY_CUDA_MODULE,
                BENNETT3_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME,
            )
            .ok()?;
        let b4_moe_swiglu = gpu
            .kernel(
                TC_VERIFY_CUDA_MODULE,
                BENNETT4_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME,
            )
            .ok()?;
        Some(BennettTcHandles {
            b3,
            b4,
            b3_moe,
            b4_moe,
            b3_moe_swiglu,
            b4_moe_swiglu,
        })
    })
}

/// Preflights the `qtip_bennett_tc_gemm` dense and worklist-grouped MoE kernels
/// when `ATLAS_QTIP_TC_VERIFY=1`.
///
/// Returns `true` if enabled and all 3-bit and 4-bit Tensor-Core kernels loaded.
pub fn preflight_tc_verify(gpu: &dyn GpuBackend) -> bool {
    if !env_enabled_cached() {
        return false;
    }
    let ready = tc_handles(gpu).is_some();
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        if ready {
            tracing::info!(
                "ENGAGED {TC_VERIFY_ENV}=1: Blackwell Tensor-Core Bennett-LUT M<=16 dense + grouped MoE GEMM ({TC_VERIFY_CUDA_MODULE})"
            );
        } else {
            tracing::warn!(
                "{TC_VERIFY_ENV}=1 requested but {TC_VERIFY_CUDA_MODULE} kernels are unavailable on this GPU"
            );
        }
    });
    ready
}

/// Launches `bennett3_tc_gemm_m16_bf16` or `bennett4_tc_gemm_m16_bf16` for a validated [`TcVerifyPlan`].
///
/// No-op (`Ok(false)`) when `ATLAS_QTIP_TC_VERIFY` is disabled or the kernels are unavailable.
#[allow(clippy::too_many_arguments)]
pub fn try_launch_bennett_tc_gemm(
    gpu: &dyn GpuBackend,
    plan: &TcVerifyPlan,
    x_bf16: DevicePtr,
    w_q: DevicePtr,
    w_scales_fp16: DevicePtr,
    lut16_fp16: DevicePtr,
    y_bf16: DevicePtr,
    stream: u64,
) -> Result<bool> {
    if !env_enabled_cached() {
        return Ok(false);
    }
    let Some(handles) = tc_handles(gpu) else {
        return Ok(false);
    };
    let handle = match plan.kernel() {
        TcVerifyKernel::Bennett3M16Bf16 => handles.b3,
        TcVerifyKernel::Bennett4M16Bf16 => handles.b4,
    };
    KernelLaunch::new(gpu, handle)
        .grid(plan.grid_dim())
        .block(plan.block_dim())
        .arg_ptr(x_bf16)
        .arg_ptr(w_q)
        .arg_ptr(w_scales_fp16)
        .arg_ptr(lut16_fp16)
        .arg_ptr(y_bf16)
        .arg_u32(plan.m_rows() as u32)
        .arg_u32(plan.n_cols() as u32)
        .arg_u32(plan.k_dim() as u32)
        .arg_u32(plan.group_size() as u32)
        .launch(stream)?;
    Ok(true)
}

/// Launches `bennett3_moe_grouped_tc_gemm_m16_bf16` or
/// `bennett4_moe_grouped_tc_gemm_m16_bf16` for a validated [`GroupedTcVerifyPlan`].
///
/// Zero overhead (`Ok(false)`) when `ATLAS_QTIP_TC_VERIFY` is disabled or the
/// grouped kernels are unavailable.
///
/// # Errors
///
/// Propagates any CUDA kernel launch error from `gpu`.
#[allow(clippy::too_many_arguments)]
pub fn try_launch_grouped_bennett_tc_gemm(
    gpu: &dyn GpuBackend,
    plan: &GroupedTcVerifyPlan,
    worklist: GroupedMoeWorklist,
    w_q: DevicePtr,
    w_scales_fp16: DevicePtr,
    lut16_fp16: DevicePtr,
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    stream: u64,
) -> Result<bool> {
    if !env_enabled_cached() {
        return Ok(false);
    }
    let Some(handles) = tc_handles(gpu) else {
        return Ok(false);
    };
    let handle = match plan.kernel() {
        TcVerifyKernel::Bennett3M16Bf16 => handles.b3_moe,
        TcVerifyKernel::Bennett4M16Bf16 => handles.b4_moe,
    };
    KernelLaunch::new(gpu, handle)
        .grid(plan.grid_dim())
        .block(plan.block_dim())
        .arg_ptr(worklist.active_exps)
        .arg_ptr(worklist.active_offsets)
        .arg_ptr(worklist.num_active)
        .arg_ptr(worklist.exp_counts)
        .arg_ptr(worklist.exp_toks)
        .arg_ptr(w_q)
        .arg_ptr(w_scales_fp16)
        .arg_ptr(lut16_fp16)
        .arg_ptr(x_bf16)
        .arg_ptr(y_bf16)
        .arg_u32(plan.n_cols() as u32)
        .arg_u32(plan.k_dim() as u32)
        .arg_u32(plan.group_size() as u32)
        .arg_u64(plan.expert_q_stride_bytes())
        .arg_u64(plan.expert_s_stride_elems())
        .launch(stream)?;
    Ok(true)
}

/// Launches `bennett3_moe_grouped_stage1_swiglu_tc_m16` or
/// `bennett4_moe_grouped_stage1_swiglu_tc_m16` for a validated
/// [`GroupedStage1SwigluPlan`].
///
/// Fuses `W_gate` + `W_up` from the stacked `W13 [2 * inter, K]` expert slab
/// with `SiLU(gate) * up` in FP32 registers, writing `inter_f32 [picks, inter]`
/// and updating `inter_amax [picks]` via atomic max (matching QTIP's Stage-1 ABI).
///
/// Zero overhead (`Ok(false)`) when `ATLAS_QTIP_TC_VERIFY` is disabled or the
/// kernels are unavailable.
///
/// # Errors
///
/// Propagates any CUDA kernel launch error from `gpu`.
#[allow(clippy::too_many_arguments)]
pub fn try_launch_grouped_bennett_stage1_swiglu_tc(
    gpu: &dyn GpuBackend,
    plan: &GroupedStage1SwigluPlan,
    worklist: GroupedMoeWorklist,
    w13_q: DevicePtr,
    w13_scales_fp16: DevicePtr,
    lut16_fp16: DevicePtr,
    x_bf16: DevicePtr,
    inter_f32: DevicePtr,
    inter_amax: DevicePtr,
    stream: u64,
) -> Result<bool> {
    if !env_enabled_cached() {
        return Ok(false);
    }
    let Some(handles) = tc_handles(gpu) else {
        return Ok(false);
    };
    let handle = match plan.kernel() {
        TcVerifyKernel::Bennett3M16Bf16 => handles.b3_moe_swiglu,
        TcVerifyKernel::Bennett4M16Bf16 => handles.b4_moe_swiglu,
    };
    KernelLaunch::new(gpu, handle)
        .grid(plan.grid_dim())
        .block(plan.block_dim())
        .arg_ptr(worklist.active_exps)
        .arg_ptr(worklist.active_offsets)
        .arg_ptr(worklist.num_active)
        .arg_ptr(worklist.exp_counts)
        .arg_ptr(worklist.exp_toks)
        .arg_ptr(w13_q)
        .arg_ptr(w13_scales_fp16)
        .arg_ptr(lut16_fp16)
        .arg_ptr(x_bf16)
        .arg_ptr(inter_f32)
        .arg_ptr(inter_amax)
        .arg_u32(plan.inter() as u32)
        .arg_u32(plan.k_dim() as u32)
        .arg_u32(plan.group_size() as u32)
        .arg_u64(plan.expert_q_stride_bytes())
        .arg_u64(plan.expert_s_stride_elems())
        .launch(stream)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_selector_defaults_off_and_fails_closed() {
        assert_eq!(parse_tc_verify_env(None), Ok(false));
        for disabled in ["0", "false", "FALSE", "off", "Off", "  0  "] {
            assert_eq!(
                parse_tc_verify_env(Some(disabled)),
                Ok(false),
                "expected disabled for {disabled:?}"
            );
        }
        for enabled in ["1", "true", "TRUE", "on", "On", " 1 "] {
            assert_eq!(
                parse_tc_verify_env(Some(enabled)),
                Ok(true),
                "expected enabled for {enabled:?}"
            );
        }
        for invalid in ["", "   ", "2", "-1", "yes", "no", "enable", "10"] {
            let err = parse_tc_verify_env(Some(invalid))
                .expect_err(&format!("expected invalid error for {invalid:?}"));
            assert_eq!(err.raw_value(), invalid);
        }
    }

    #[test]
    fn select_kernel_admits_m2_to_16_for_3bit_and_4bit() {
        for m in 2..=16 {
            assert_eq!(
                select_tc_verify_kernel(m, 3),
                Some(TcVerifyKernel::Bennett3M16Bf16),
                "M={m}, bits=3"
            );
            assert_eq!(
                select_tc_verify_kernel(m, 4),
                Some(TcVerifyKernel::Bennett4M16Bf16),
                "M={m}, bits=4"
            );
        }
    }

    #[test]
    fn select_kernel_rejects_out_of_range_m_and_bits() {
        for m in [0, 1, 17, 24, 32, 64] {
            assert_eq!(select_tc_verify_kernel(m, 3), None, "M={m}, bits=3");
            assert_eq!(select_tc_verify_kernel(m, 4), None, "M={m}, bits=4");
        }
        for bits in [0, 1, 2, 5, 6, 8, 16] {
            assert_eq!(select_tc_verify_kernel(8, bits), None, "M=8, bits={bits}");
        }
    }

    #[test]
    fn plan_admits_qwen4_and_minimum_boundary_shapes() {
        let p_min = TcVerifyPlan::try_new(2, 8, 64, 64, 3).expect("minimum boundary valid");
        assert_eq!(p_min.kernel(), TcVerifyKernel::Bennett3M16Bf16);
        assert_eq!(p_min.symbol_name(), BENNETT3_TC_KERNEL_NAME);
        assert_eq!(p_min.module_name(), TC_VERIFY_CUDA_MODULE);
        assert_eq!(p_min.grid_dim(), [1, 1, 1]);
        assert_eq!(p_min.block_dim(), [128, 1, 1]);

        let p_2048 = TcVerifyPlan::try_new(16, 2048, 2048, 128, 4).expect("Qwen4 2048x2048 valid");
        assert_eq!(p_2048.kernel(), TcVerifyKernel::Bennett4M16Bf16);
        assert_eq!(p_2048.symbol_name(), BENNETT4_TC_KERNEL_NAME);
        assert_eq!(p_2048.grid_dim(), [256, 1, 1]);
        assert_eq!(p_2048.m_rows(), 16);
        assert_eq!(p_2048.n_cols(), 2048);
        assert_eq!(p_2048.k_dim(), 2048);
        assert_eq!(p_2048.group_size(), 128);

        let p_512 = TcVerifyPlan::try_new(8, 512, 2048, 2048, 3).expect("Qwen4 C=8 512x2048 valid");
        assert_eq!(p_512.grid_dim(), [64, 1, 1]);
    }

    #[test]
    fn plan_rejects_invalid_boundaries() {
        assert_eq!(
            TcVerifyPlan::try_new(0, 512, 2048, 128, 4),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 0 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(1, 512, 2048, 128, 4),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 1 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(17, 512, 2048, 128, 4),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 17 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 512, 2048, 128, 2),
            Err(TcVerifyRejectReason::UnsupportedBits { bits: 2 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 0, 2048, 128, 4),
            Err(TcVerifyRejectReason::InvalidN { n_cols: 0 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 12, 2048, 128, 4),
            Err(TcVerifyRejectReason::InvalidN { n_cols: 12 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 512, 0, 128, 4),
            Err(TcVerifyRejectReason::InvalidK { k_dim: 0 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 512, 96, 32, 4),
            Err(TcVerifyRejectReason::InvalidK { k_dim: 96 })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 512, 128, 0, 4),
            Err(TcVerifyRejectReason::InvalidGroupSize {
                group_size: 0,
                k_dim: 128
            })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 512, 128, 4, 4),
            Err(TcVerifyRejectReason::InvalidGroupSize {
                group_size: 4,
                k_dim: 128
            })
        );
        assert_eq!(
            TcVerifyPlan::try_new(8, 512, 128, 96, 4),
            Err(TcVerifyRejectReason::InvalidGroupSize {
                group_size: 96,
                k_dim: 128
            })
        );
    }

    #[test]
    fn grouped_plan_admits_valid_moe_shapes_and_strides() {
        // 3-bit Qwen4 W13-like slice: N=1024, K=2048, group_size=128, max_active=64
        let q3_stride = (1024u64 * 2048 * 3) / 8;
        let s3_stride = 1024u64 * (2048 / 128);
        let p3 = GroupedTcVerifyPlan::try_new(8, 64, 1024, 2048, 128, 3, q3_stride, s3_stride)
            .expect("valid 3-bit grouped MoE plan");
        assert_eq!(p3.kernel(), TcVerifyKernel::Bennett3M16Bf16);
        assert_eq!(p3.symbol_name(), BENNETT3_MOE_TC_KERNEL_NAME);
        assert_eq!(p3.module_name(), TC_VERIFY_CUDA_MODULE);
        assert_eq!(p3.max_m_rows(), 8);
        assert_eq!(p3.max_active_experts(), 64);
        assert_eq!(p3.n_cols(), 1024);
        assert_eq!(p3.k_dim(), 2048);
        assert_eq!(p3.group_size(), 128);
        assert_eq!(p3.expert_q_stride_bytes(), q3_stride);
        assert_eq!(p3.expert_s_stride_elems(), s3_stride);
        assert_eq!(p3.grid_dim(), [128, 1, 64]);
        assert_eq!(p3.block_dim(), [128, 1, 1]);

        // 4-bit Qwen4 W2-like slice: N=2048, K=512, per-row scale (group_size=512), M=16
        let q4_stride = (2048u64 * 512 * 4) / 8 + 256; // padded 256-byte aligned stride
        let s4_stride = 2048u64;
        let p4 = GroupedTcVerifyPlan::try_new(16, 128, 2048, 512, 512, 4, q4_stride, s4_stride)
            .expect("valid 4-bit grouped MoE plan");
        assert_eq!(p4.kernel(), TcVerifyKernel::Bennett4M16Bf16);
        assert_eq!(p4.symbol_name(), BENNETT4_MOE_TC_KERNEL_NAME);
        assert_eq!(p4.grid_dim(), [256, 1, 128]);
    }

    #[test]
    fn grouped_plan_rejects_invalid_experts_and_strides() {
        let min_q4 = (512u64 * 2048 * 4) / 8;
        let min_s = 512u64 * (2048 / 128);

        assert_eq!(
            GroupedTcVerifyPlan::try_new(1, 32, 512, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 1 })
        );
        assert_eq!(
            GroupedTcVerifyPlan::try_new(17, 32, 512, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 17 })
        );
        assert_eq!(
            GroupedTcVerifyPlan::try_new(8, 0, 512, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::InvalidMaxActiveExperts {
                max_active_experts: 0
            })
        );
        assert_eq!(
            GroupedTcVerifyPlan::try_new(8, 32, 512, 2048, 128, 4, min_q4 - 4, min_s),
            Err(TcVerifyRejectReason::InvalidExpertQStride {
                expert_q_stride_bytes: min_q4 - 4,
                min_required_bytes: min_q4,
            })
        );
        // 4-bit stride must be 4-byte aligned for uint32_t loads
        assert_eq!(
            GroupedTcVerifyPlan::try_new(8, 32, 512, 2048, 128, 4, min_q4 + 2, min_s),
            Err(TcVerifyRejectReason::InvalidExpertQStride {
                expert_q_stride_bytes: min_q4 + 2,
                min_required_bytes: min_q4,
            })
        );
        assert_eq!(
            GroupedTcVerifyPlan::try_new(8, 32, 512, 2048, 128, 4, min_q4, min_s - 1),
            Err(TcVerifyRejectReason::InvalidExpertScaleStride {
                expert_s_stride_elems: min_s - 1,
                min_required_elems: min_s,
            })
        );
    }

    #[test]
    fn grouped_stage1_swiglu_plan_admits_qwen4_35b_and_flash_next() {
        // Qwen4-35B Stage-1 W13: inter=512 (W13 has 2*512=1024 rows), K=2048, 4-bit, group_size=128
        let q4_stride_qwen4 = (2u64 * 512 * 2048 * 4) / 8;
        let s4_stride_qwen4 = (2u64 * 512) * (2048 / 128);
        let p_qwen4 = GroupedStage1SwigluPlan::try_new(
            16,
            64,
            512,
            2048,
            128,
            4,
            q4_stride_qwen4,
            s4_stride_qwen4,
        )
        .expect("Qwen4-35B Stage-1 SwiGLU 4-bit plan valid");
        assert_eq!(p_qwen4.kernel(), TcVerifyKernel::Bennett4M16Bf16);
        assert_eq!(
            p_qwen4.symbol_name(),
            BENNETT4_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME
        );
        assert_eq!(p_qwen4.module_name(), TC_VERIFY_CUDA_MODULE);
        assert_eq!(p_qwen4.max_m_rows(), 16);
        assert_eq!(p_qwen4.max_active_experts(), 64);
        assert_eq!(p_qwen4.inter(), 512);
        assert_eq!(p_qwen4.w13_rows(), 1024);
        assert_eq!(p_qwen4.k_dim(), 2048);
        assert_eq!(p_qwen4.group_size(), 128);
        assert_eq!(p_qwen4.expert_q_stride_bytes(), q4_stride_qwen4);
        assert_eq!(p_qwen4.expert_s_stride_elems(), s4_stride_qwen4);
        assert_eq!(p_qwen4.grid_dim(), [64, 1, 64]);
        assert_eq!(p_qwen4.block_dim(), [128, 1, 1]);

        // Flash-Next Stage-1 W13: inter=640 (W13 has 2*640=1280 rows), K=2560, 3-bit, per-row scale
        let q3_stride_flash = (2u64 * 640 * 2560 * 3) / 8;
        let s3_stride_flash = 2u64 * 640;
        let p_flash = GroupedStage1SwigluPlan::try_new(
            8,
            128,
            640,
            2560,
            2560,
            3,
            q3_stride_flash,
            s3_stride_flash,
        )
        .expect("Flash-Next Stage-1 SwiGLU 3-bit plan valid");
        assert_eq!(p_flash.kernel(), TcVerifyKernel::Bennett3M16Bf16);
        assert_eq!(
            p_flash.symbol_name(),
            BENNETT3_MOE_STAGE1_SWIGLU_TC_KERNEL_NAME
        );
        assert_eq!(p_flash.inter(), 640);
        assert_eq!(p_flash.w13_rows(), 1280);
        assert_eq!(p_flash.k_dim(), 2560);
        assert_eq!(p_flash.grid_dim(), [80, 1, 128]);
        assert_eq!(p_flash.block_dim(), [128, 1, 1]);
    }

    #[test]
    fn grouped_stage1_swiglu_plan_rejects_invalid_bounds_and_strides() {
        let min_q4 = (2u64 * 512 * 2048 * 4) / 8;
        let min_s = (2u64 * 512) * (2048 / 128);

        assert_eq!(
            GroupedStage1SwigluPlan::try_new(1, 64, 512, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 1 })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(17, 64, 512, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 17 })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 512, 2048, 128, 2, min_q4, min_s),
            Err(TcVerifyRejectReason::UnsupportedBits { bits: 2 })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 0, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::InvalidN { n_cols: 0 })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 516, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::InvalidN { n_cols: 516 })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 512, 2080, 32, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::InvalidK { k_dim: 2080 })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 512, 2048, 192, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::InvalidGroupSize {
                group_size: 192,
                k_dim: 2048,
            })
        );
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 0, 512, 2048, 128, 4, min_q4, min_s),
            Err(TcVerifyRejectReason::InvalidMaxActiveExperts {
                max_active_experts: 0,
            })
        );
        // Single-slab (non-stacked) stride is rejected because W13 requires 2 * inter rows
        let single_q4 = min_q4 / 2;
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 512, 2048, 128, 4, single_q4, min_s),
            Err(TcVerifyRejectReason::InvalidExpertQStride {
                expert_q_stride_bytes: single_q4,
                min_required_bytes: min_q4,
            })
        );
        // 4-bit stride must remain 4-byte aligned for uint32_t loads
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 512, 2048, 128, 4, min_q4 + 2, min_s),
            Err(TcVerifyRejectReason::InvalidExpertQStride {
                expert_q_stride_bytes: min_q4 + 2,
                min_required_bytes: min_q4,
            })
        );
        // Single-slab scale stride is rejected because W13_scales requires 2 * inter rows
        let single_s = min_s / 2;
        assert_eq!(
            GroupedStage1SwigluPlan::try_new(8, 64, 512, 2048, 128, 4, min_q4, single_s),
            Err(TcVerifyRejectReason::InvalidExpertScaleStride {
                expert_s_stride_elems: single_s,
                min_required_elems: min_s,
            })
        );
    }
}
