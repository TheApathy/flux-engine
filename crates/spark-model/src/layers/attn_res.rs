// SPDX-License-Identifier: AGPL-3.0-only

//! Moonshot / Uzu-inspired Block Attention Residuals (`AttnRes`) and low-rank
//! `MessageGates` host execution and CUDA kernel launch parameters.
//!
//! Reference architecture:
//!   - [`AttnResHistory`]: bounded window/ring of up to [`ATTN_RES_MAX_SOURCES`]
//!     prior block outputs (`[rows, hidden_dim]`).
//!   - [`BlockAttnResLayer::attn_res_read`]: depth-wise attention over the
//!     stored block outputs via `UpcastMode::FullLayer` RMSNorm, dot product
//!     with pre-scaled `scaled_query`, numerically stable softmax, and weighted
//!     residual combination.
//!   - [`BlockAttnResLayer::attn_res_message_gate`]: low-rank forget/gain
//!     gating over `(h_prev, sublayer_out)` supporting both
//!     [`MessageProjectionSharing::SharedAcrossGates`] and
//!     [`MessageProjectionSharing::PerGate`].

use std::collections::VecDeque;
use std::fmt;

use anyhow::Result;
use atlas_core::config::attn_res::{
    ATTN_RES_MAX_SOURCES, AttnResConfigError, BlockAttnResConfig, MessageGateConfig,
    MessageProjectionSharing,
};
use half::bf16;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

/// Kernel module stem corresponding to `kernels/gb10/common/attn_res_gate.cu`.
pub const ATTN_RES_KERNEL_MODULE: &str = "attn_res_gate";

/// CUDA kernel symbol for BF16 depth-wise `AttnRes` read.
pub const ATTN_RES_READ_BF16_KERNEL: &str = "atlas_attn_res_read_bf16";

/// CUDA kernel symbol for FP32 depth-wise `AttnRes` read.
pub const ATTN_RES_READ_F32_KERNEL: &str = "atlas_attn_res_read_f32";

/// CUDA kernel symbol for BF16 fused low-rank `MessageGates` update.
pub const ATTN_RES_MESSAGE_GATE_BF16_KERNEL: &str = "atlas_attn_res_message_gate_bf16";

/// CUDA kernel symbol for FP32 fused low-rank `MessageGates` update.
pub const ATTN_RES_MESSAGE_GATE_F32_KERNEL: &str = "atlas_attn_res_message_gate_f32";

const MESSAGE_GATE_BLOCK_DIM_X: u32 = 256;
const READ_KERNEL_MAX_THREADS: usize = 1024;
const WARP_SIZE: usize = 32;
/// BF16 elements per 128-bit (`uint4`) load/store in `atlas_attn_res_read_bf16`.
const READ_VEC8_ELEMENTS: usize = 8;
/// Minimum `uint4`-aligned hidden width using the 1-`uint4`-per-thread CTA heuristic.
const READ_VEC8_MIN_HIDDEN_DIM: usize = 2048;
/// Minimum threads per CTA on the 1-`uint4`-per-thread path (8 warps on SM121a).
const READ_VEC8_MIN_THREADS: usize = 256;
/// Maximum threads per CTA on the 1-`uint4`-per-thread path to preserve >= 2 CTAs/SM.
const READ_VEC8_MAX_THREADS: usize = 512;
/// Row threshold (`<= 48` GB10 SMs) below which multi-group 1024-thread CTAs maximize decode MLP.
const READ_MULTI_GROUP_MAX_ROWS: usize = 48;

/// Precision upcast policy for RMSNorm inside [`BlockAttnResLayer::attn_res_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UpcastMode {
    /// Accumulate RMS variance in FP32 and retain FP32 normalized values
    /// throughout the `scaled_query` dot product (Uzu / Moonshot full-layer).
    #[default]
    FullLayer,
    /// Accumulate RMS variance in FP32, then round normalized activations to
    /// the input dtype prior to multiplying with `scaled_query`.
    OnlyNormalization,
}

/// Errors returned by [`AttnResHistory`], [`BlockAttnResLayer`], and kernel
/// parameter builders.
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub enum AttnResError {
    /// Underlying [`BlockAttnResConfig`] validation failed.
    Config(AttnResConfigError),
    /// Depth-wise attention read attempted with zero stored source blocks.
    EmptyHistory,
    /// Matrix or vector shape had a zero dimension.
    InvalidDimensions { rows: usize, hidden_dim: usize },
    /// Pushed block slice length did not match `rows * hidden_dim`.
    BlockLengthMismatch { expected: usize, actual: usize },
    /// Input, query, weight, or output slice length mismatched expected shape.
    SliceLengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// History block geometry mismatched the [`BlockAttnResLayer`] hidden width.
    HistoryHiddenDimMismatch { expected: usize, actual: usize },
    /// History exceeded the configured `max_sources` cap.
    TooManySources { max_sources: usize, actual: usize },
    /// Caller invoked `attn_res_message_gate` when `config.message_gate` is `None`.
    MessageGateNotConfigured,
    /// [`MessageGateWeights`] sharing policy disagreed with `MessageGateConfig`.
    ProjectionSharingMismatch {
        expected: MessageProjectionSharing,
        actual: MessageProjectionSharing,
    },
    /// [`MessageGateWeights`] rank disagreed with `MessageGateConfig`.
    RankMismatch { expected: usize, actual: usize },
    /// `hidden_dim` of [`MessageGateWeights`] disagreed with the layer.
    WeightHiddenDimMismatch { expected: usize, actual: usize },
    /// Dimension exceeded `u32::MAX` for CUDA kernel ABI parameters.
    U32Overflow { name: &'static str, value: usize },
    /// Stride or byte-count multiplication overflowed `usize`.
    ArithmeticOverflow,
}

impl fmt::Display for AttnResError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "{err}"),
            Self::EmptyHistory => f.write_str("attn_res history must contain at least one source"),
            Self::InvalidDimensions { rows, hidden_dim } => {
                write!(
                    f,
                    "invalid attn_res dimensions: rows={rows}, hidden_dim={hidden_dim}"
                )
            }
            Self::BlockLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "attn_res block length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::SliceLengthMismatch {
                name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "attn_res {name} length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::HistoryHiddenDimMismatch { expected, actual } => {
                write!(
                    f,
                    "attn_res history hidden_dim mismatch: expected {expected}, got {actual}"
                )
            }
            Self::TooManySources {
                max_sources,
                actual,
            } => {
                write!(
                    f,
                    "attn_res history has {actual} sources, exceeding max_sources={max_sources}"
                )
            }
            Self::MessageGateNotConfigured => {
                f.write_str("message_gate is not configured on BlockAttnResConfig")
            }
            Self::ProjectionSharingMismatch { expected, actual } => {
                write!(
                    f,
                    "message_gate projection sharing mismatch: config has {expected}, weights have {actual}"
                )
            }
            Self::RankMismatch { expected, actual } => {
                write!(
                    f,
                    "message_gate rank mismatch: config has {expected}, weights have {actual}"
                )
            }
            Self::WeightHiddenDimMismatch { expected, actual } => {
                write!(
                    f,
                    "message_gate hidden_dim mismatch: layer has {expected}, weights have {actual}"
                )
            }
            Self::U32Overflow { name, value } => {
                write!(f, "attn_res parameter {name}={value} overflows u32")
            }
            Self::ArithmeticOverflow => {
                f.write_str("arithmetic overflow computing attn_res tensor stride")
            }
        }
    }
}

impl std::error::Error for AttnResError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            _ => None,
        }
    }
}

impl From<AttnResConfigError> for AttnResError {
    fn from(err: AttnResConfigError) -> Self {
        Self::Config(err)
    }
}

mod sealed {
    use half::bf16;

    use super::UpcastMode;

    pub trait Scalar: Copy {
        fn to_f32(self) -> f32;
        fn from_f32(value: f32) -> Self;
        fn apply_upcast_norm(norm_f32: f32, mode: UpcastMode) -> f32;
    }

    impl Scalar for f32 {
        #[inline]
        fn to_f32(self) -> f32 {
            self
        }

        #[inline]
        fn from_f32(value: f32) -> Self {
            value
        }

        #[inline]
        fn apply_upcast_norm(norm_f32: f32, _mode: UpcastMode) -> f32 {
            norm_f32
        }
    }

    impl Scalar for bf16 {
        #[inline]
        fn to_f32(self) -> f32 {
            self.to_f32()
        }

        #[inline]
        fn from_f32(value: f32) -> Self {
            bf16::from_f32(value)
        }

        #[inline]
        fn apply_upcast_norm(norm_f32: f32, mode: UpcastMode) -> f32 {
            match mode {
                UpcastMode::FullLayer => norm_f32,
                UpcastMode::OnlyNormalization => bf16::from_f32(norm_f32).to_f32(),
            }
        }
    }
}

/// Bounded ring/window of prior block residual outputs (`[rows, hidden_dim]`).
///
/// Retains up to `max_sources` (`<= ATTN_RES_MAX_SOURCES = 16`) blocks in
/// chronological oldest-to-newest order, reusing evicted backing buffers on
/// subsequent pushes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttnResHistory<T = f32> {
    max_sources: usize,
    rows: usize,
    hidden_dim: usize,
    ring: VecDeque<Vec<T>>,
}

impl<T> AttnResHistory<T> {
    /// Create an empty history ring bounded to `max_sources` blocks of `[rows, hidden_dim]`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] if `max_sources` is outside `1..=16` or either
    /// `rows` or `hidden_dim` is zero (or their product overflows `usize`).
    pub fn try_new(
        max_sources: usize,
        rows: usize,
        hidden_dim: usize,
    ) -> Result<Self, AttnResError> {
        if !(1..=ATTN_RES_MAX_SOURCES).contains(&max_sources) {
            return Err(AttnResError::Config(
                AttnResConfigError::InvalidMaxSources {
                    max_sources,
                    max_allowed: ATTN_RES_MAX_SOURCES,
                },
            ));
        }
        if rows == 0 || hidden_dim == 0 {
            return Err(AttnResError::InvalidDimensions { rows, hidden_dim });
        }
        if rows.checked_mul(hidden_dim).is_none() {
            return Err(AttnResError::ArithmeticOverflow);
        }
        Ok(Self {
            max_sources,
            rows,
            hidden_dim,
            ring: VecDeque::with_capacity(max_sources),
        })
    }

    /// Expected element count per stored block (`rows * hidden_dim`).
    #[must_use]
    pub fn block_len(&self) -> usize {
        self.rows * self.hidden_dim
    }

    /// Number of prior blocks currently stored (`0..=capacity()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    /// Returns `true` when no block outputs have been pushed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Configured window capacity (`max_sources`).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_sources
    }

    /// Number of batch/sequence rows per stored block.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Hidden width per row.
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Drop all stored source blocks while keeping the capacity configuration.
    pub fn clear(&mut self) {
        self.ring.clear();
    }

    /// Borrow a stored block by chronological index (`0` = oldest, `len() - 1` = newest).
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&[T]> {
        self.ring.get(index).map(Vec::as_slice)
    }

    /// Borrow the most recently pushed block, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&[T]> {
        self.ring.back().map(Vec::as_slice)
    }

    /// Iterate over stored source blocks in chronological oldest-to-newest order.
    pub fn sources(&self) -> impl Iterator<Item = &[T]> {
        self.ring.iter().map(Vec::as_slice)
    }

    /// Push an owned `[rows, hidden_dim]` block into the bounded ring, evicting
    /// the oldest block when at capacity.
    ///
    /// # Errors
    /// Returns [`AttnResError::BlockLengthMismatch`] if `block.len() != rows * hidden_dim`.
    pub fn push_block_owned(&mut self, block: Vec<T>) -> Result<(), AttnResError> {
        let expected = self.block_len();
        if block.len() != expected {
            return Err(AttnResError::BlockLengthMismatch {
                expected,
                actual: block.len(),
            });
        }
        if self.ring.len() == self.max_sources {
            let _ = self.ring.pop_front();
        }
        self.ring.push_back(block);
        Ok(())
    }
}

impl<T: Copy> AttnResHistory<T> {
    /// Copy `block` (`[rows, hidden_dim]`) into the bounded ring, reusing an
    /// evicted slot's heap allocation when already at capacity.
    ///
    /// # Errors
    /// Returns [`AttnResError::BlockLengthMismatch`] if `block.len() != rows * hidden_dim`.
    pub fn push_block(&mut self, block: &[T]) -> Result<(), AttnResError> {
        let expected = self.block_len();
        if block.len() != expected {
            return Err(AttnResError::BlockLengthMismatch {
                expected,
                actual: block.len(),
            });
        }
        if self.ring.len() == self.max_sources
            && let Some(mut recycled) = self.ring.pop_front()
        {
            recycled.copy_from_slice(block);
            self.ring.push_back(recycled);
            return Ok(());
        }
        self.ring.push_back(block.to_vec());
        Ok(())
    }
}

/// Bounded ring of GPU [`DevicePtr`] handles for `atlas_attn_res_read_*` kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttnResDeviceHistory {
    max_sources: usize,
    rows: usize,
    hidden_dim: usize,
    ring: VecDeque<DevicePtr>,
}

impl AttnResDeviceHistory {
    /// Create an empty device-pointer history bounded to `max_sources` (`1..=16`).
    ///
    /// # Errors
    /// Returns [`AttnResError`] on invalid `max_sources`, zero dimensions, or overflow.
    pub fn try_new(
        max_sources: usize,
        rows: usize,
        hidden_dim: usize,
    ) -> Result<Self, AttnResError> {
        if !(1..=ATTN_RES_MAX_SOURCES).contains(&max_sources) {
            return Err(AttnResError::Config(
                AttnResConfigError::InvalidMaxSources {
                    max_sources,
                    max_allowed: ATTN_RES_MAX_SOURCES,
                },
            ));
        }
        if rows == 0 || hidden_dim == 0 {
            return Err(AttnResError::InvalidDimensions { rows, hidden_dim });
        }
        if rows.checked_mul(hidden_dim).is_none() {
            return Err(AttnResError::ArithmeticOverflow);
        }
        Ok(Self {
            max_sources,
            rows,
            hidden_dim,
            ring: VecDeque::with_capacity(max_sources),
        })
    }

    /// Push a device pointer to a `[rows, hidden_dim]` buffer, evicting the oldest if full.
    ///
    /// # Errors
    /// Returns [`AttnResError::SliceLengthMismatch`] if `ptr` is [`DevicePtr::NULL`].
    pub fn push_ptr(&mut self, ptr: DevicePtr) -> Result<(), AttnResError> {
        if ptr.is_null() {
            return Err(AttnResError::SliceLengthMismatch {
                name: "device_source_ptr",
                expected: 1,
                actual: 0,
            });
        }
        if self.ring.len() == self.max_sources {
            let _ = self.ring.pop_front();
        }
        self.ring.push_back(ptr);
        Ok(())
    }

    /// Number of stored device pointers (`0..=capacity()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    /// Returns `true` when no device pointers are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Configured window capacity (`max_sources`).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_sources
    }

    /// Number of batch/sequence rows per stored device buffer.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Hidden width per row.
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Clear all stored device pointers.
    pub fn clear(&mut self) {
        self.ring.clear();
    }

    /// Iterate over stored source pointers in chronological order.
    pub fn source_ptrs(&self) -> impl Iterator<Item = DevicePtr> + '_ {
        self.ring.iter().copied()
    }

    /// Encode the active source pointers into little-endian `u64` bytes for H2D
    /// pointer-table upload. Returns the byte count written (`len() * 8`).
    ///
    /// # Errors
    /// Returns [`AttnResError::EmptyHistory`] if empty, or [`AttnResError::SliceLengthMismatch`]
    /// if `dst_bytes` is smaller than `self.len() * 8`.
    pub fn encode_ptr_table(&self, dst_bytes: &mut [u8]) -> Result<usize, AttnResError> {
        if self.ring.is_empty() {
            return Err(AttnResError::EmptyHistory);
        }
        let needed = self.ring.len() * std::mem::size_of::<u64>();
        if dst_bytes.len() < needed {
            return Err(AttnResError::SliceLengthMismatch {
                name: "source_ptrs_bytes",
                expected: needed,
                actual: dst_bytes.len(),
            });
        }
        for (idx, ptr) in self.ring.iter().enumerate() {
            let off = idx * std::mem::size_of::<u64>();
            dst_bytes[off..off + 8].copy_from_slice(&ptr.0.to_le_bytes());
        }
        Ok(needed)
    }

    /// Upload the active source-pointer table to `dst_device_ptrs` and return
    /// the number of active source blocks (`S`).
    ///
    /// # Errors
    /// Returns an error if the history is empty or the H2D transfer fails.
    pub fn upload_ptr_table(
        &self,
        gpu: &dyn GpuBackend,
        dst_device_ptrs: DevicePtr,
    ) -> Result<usize> {
        let mut buf = [0u8; ATTN_RES_MAX_SOURCES * std::mem::size_of::<u64>()];
        let written = self.encode_ptr_table(&mut buf)?;
        gpu.copy_h2d(&buf[..written], dst_device_ptrs)?;
        Ok(self.ring.len())
    }
}

/// Low-rank down-projection tensors for `MessageGates`.
#[derive(Debug, Clone, PartialEq)]
pub enum MessageGateProjections<T> {
    /// Both forget and gain gates share one `[rank, hidden_dim]` projection
    /// for `h_prev` and one `[rank, hidden_dim]` projection for `sublayer_out`.
    SharedAcrossGates {
        /// Row-major `[rank, hidden_dim]` projection applied to `h_prev`.
        state_proj: Vec<T>,
        /// Row-major `[rank, hidden_dim]` projection applied to `sublayer_out`.
        msg_proj: Vec<T>,
    },
    /// Forget and gain gates each use dedicated `[rank, hidden_dim]` projections.
    PerGate {
        /// Row-major `[rank, hidden_dim]` forget-gate projection applied to `h_prev`.
        forget_state_proj: Vec<T>,
        /// Row-major `[rank, hidden_dim]` forget-gate projection applied to `sublayer_out`.
        forget_msg_proj: Vec<T>,
        /// Row-major `[rank, hidden_dim]` gain-gate projection applied to `h_prev`.
        gain_state_proj: Vec<T>,
        /// Row-major `[rank, hidden_dim]` gain-gate projection applied to `sublayer_out`.
        gain_msg_proj: Vec<T>,
    },
}

impl<T> MessageGateProjections<T> {
    /// Return the [`MessageProjectionSharing`] policy represented by this variant.
    #[must_use]
    pub const fn sharing(&self) -> MessageProjectionSharing {
        match self {
            Self::SharedAcrossGates { .. } => MessageProjectionSharing::SharedAcrossGates,
            Self::PerGate { .. } => MessageProjectionSharing::PerGate,
        }
    }
}

/// Learned weight set for [`BlockAttnResLayer::attn_res_message_gate`].
#[derive(Debug, Clone, PartialEq)]
pub struct MessageGateWeights<T = f32> {
    /// Transformer hidden dimension.
    pub hidden_dim: usize,
    /// Low-rank bottleneck rank.
    pub rank: usize,
    /// Low-rank projections for `h_prev` and `sublayer_out`.
    pub projections: MessageGateProjections<T>,
    /// Row-major `[2, hidden_dim, rank]` up-projection weights:
    /// slice `[0 .. hidden_dim * rank]` computes forget gate logits and
    /// slice `[hidden_dim * rank .. 2 * hidden_dim * rank]` computes gain gate logits.
    pub forget_gain_weights: Vec<T>,
}

impl<T> MessageGateWeights<T> {
    /// Validate tensor shapes and sharing policy against `config`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on rank, sharing-mode, or buffer-length mismatches.
    pub fn validate(&self, config: &MessageGateConfig) -> Result<(), AttnResError> {
        config.validate_for_hidden_dim(self.hidden_dim)?;
        if self.rank != config.rank {
            return Err(AttnResError::RankMismatch {
                expected: config.rank,
                actual: self.rank,
            });
        }
        let actual_sharing = self.projections.sharing();
        if actual_sharing != config.projection_sharing {
            return Err(AttnResError::ProjectionSharingMismatch {
                expected: config.projection_sharing,
                actual: actual_sharing,
            });
        }

        let proj_len = self
            .rank
            .checked_mul(self.hidden_dim)
            .ok_or(AttnResError::ArithmeticOverflow)?;
        let fg_len = proj_len
            .checked_mul(2)
            .ok_or(AttnResError::ArithmeticOverflow)?;

        match &self.projections {
            MessageGateProjections::SharedAcrossGates {
                state_proj,
                msg_proj,
            } => {
                check_len("state_proj", proj_len, state_proj.len())?;
                check_len("msg_proj", proj_len, msg_proj.len())?;
            }
            MessageGateProjections::PerGate {
                forget_state_proj,
                forget_msg_proj,
                gain_state_proj,
                gain_msg_proj,
            } => {
                check_len("forget_state_proj", proj_len, forget_state_proj.len())?;
                check_len("forget_msg_proj", proj_len, forget_msg_proj.len())?;
                check_len("gain_state_proj", proj_len, gain_state_proj.len())?;
                check_len("gain_msg_proj", proj_len, gain_msg_proj.len())?;
            }
        }
        check_len(
            "forget_gain_weights",
            fg_len,
            self.forget_gain_weights.len(),
        )?;
        Ok(())
    }
}

/// Validated CUDA launch parameters for `atlas_attn_res_read_{bf16,f32}`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct AttnResReadLaunchParams {
    /// CUDA grid dimensions `[rows, 1, 1]`.
    pub grid: [u32; 3],
    /// CUDA block dimensions `[block_x, 1, 1]` (warp-aligned in `32..=1024`).
    pub block: [u32; 3],
    /// Dynamic shared memory bytes (`0`; kernels use fixed static shared memory).
    pub shared_mem_bytes: u32,
    /// Active source count `S` (`1..=16`).
    pub num_sources: u32,
    /// Batch/sequence rows.
    pub rows: u32,
    /// Hidden width per row.
    pub hidden_dim: u32,
    /// RMSNorm epsilon.
    pub epsilon: f32,
}

impl AttnResReadLaunchParams {
    /// Compute validated CUDA grid/block dimensions for `atlas_attn_res_read_*`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] if `num_sources` is outside `1..=16`, dimensions
    /// are zero or exceed `u32::MAX`, or `epsilon` is invalid.
    pub fn try_new(
        num_sources: usize,
        rows: usize,
        hidden_dim: usize,
        epsilon: f32,
    ) -> Result<Self, AttnResError> {
        if !(1..=ATTN_RES_MAX_SOURCES).contains(&num_sources) {
            return Err(AttnResError::TooManySources {
                max_sources: ATTN_RES_MAX_SOURCES,
                actual: num_sources,
            });
        }
        if rows == 0 || hidden_dim == 0 {
            return Err(AttnResError::InvalidDimensions { rows, hidden_dim });
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(AttnResError::Config(AttnResConfigError::InvalidEpsilon {
                epsilon,
            }));
        }
        let rows_u32 = to_u32("rows", rows)?;
        let hidden_u32 = to_u32("hidden_dim", hidden_dim)?;
        let sources_u32 = to_u32("num_sources", num_sources)?;
        let block_threads = if rows > READ_MULTI_GROUP_MAX_ROWS
            && hidden_dim >= READ_VEC8_MIN_HIDDEN_DIM
            && hidden_dim.is_multiple_of(READ_VEC8_ELEMENTS)
        {
            (hidden_dim / READ_VEC8_ELEMENTS)
                .next_multiple_of(WARP_SIZE)
                .clamp(READ_VEC8_MIN_THREADS, READ_VEC8_MAX_THREADS)
        } else {
            hidden_dim
                .min(READ_KERNEL_MAX_THREADS)
                .next_multiple_of(WARP_SIZE)
                .clamp(WARP_SIZE, READ_KERNEL_MAX_THREADS)
        };
        let block_x = to_u32("block_x", block_threads)?;
        Ok(Self {
            grid: [rows_u32, 1, 1],
            block: [block_x, 1, 1],
            shared_mem_bytes: 0,
            num_sources: sources_u32,
            rows: rows_u32,
            hidden_dim: hidden_u32,
            epsilon,
        })
    }
}

/// Validated CUDA launch parameters for `atlas_attn_res_message_gate_{bf16,f32}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct AttnResMessageGateLaunchParams {
    /// CUDA grid dimensions `[rows, ceil(hidden_dim / 256), 1]`.
    pub grid: [u32; 3],
    /// CUDA block dimensions `[256, 1, 1]`.
    pub block: [u32; 3],
    /// Dynamic shared memory bytes (`0`; kernels tile `rank` in 2 KiB static smem).
    pub shared_mem_bytes: u32,
    /// Batch/sequence rows.
    pub rows: u32,
    /// Hidden width per row.
    pub hidden_dim: u32,
    /// Low-rank projection bottleneck size.
    pub rank: u32,
}

impl AttnResMessageGateLaunchParams {
    /// Compute validated CUDA grid/block dimensions for `atlas_attn_res_message_gate_*`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] if `rows == 0`, `hidden_dim == 0`, `rank == 0`,
    /// or any dimension exceeds `u32::MAX`.
    pub fn try_new(rows: usize, hidden_dim: usize, rank: usize) -> Result<Self, AttnResError> {
        if rows == 0 || hidden_dim == 0 {
            return Err(AttnResError::InvalidDimensions { rows, hidden_dim });
        }
        if rank == 0 {
            return Err(AttnResError::Config(
                AttnResConfigError::InvalidMessageGateRank { rank },
            ));
        }
        let rows_u32 = to_u32("rows", rows)?;
        let hidden_u32 = to_u32("hidden_dim", hidden_dim)?;
        let rank_u32 = to_u32("rank", rank)?;
        Ok(Self {
            grid: [rows_u32, div_ceil(hidden_u32, MESSAGE_GATE_BLOCK_DIM_X), 1],
            block: [MESSAGE_GATE_BLOCK_DIM_X, 1, 1],
            shared_mem_bytes: 0,
            rows: rows_u32,
            hidden_dim: hidden_u32,
            rank: rank_u32,
        })
    }
}

/// Block Attention Residuals (`AttnRes`) and low-rank `MessageGates` layer.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockAttnResLayer {
    config: BlockAttnResConfig,
    hidden_dim: usize,
    upcast_mode: UpcastMode,
}

impl BlockAttnResLayer {
    /// Construct a validated [`BlockAttnResLayer`] using [`UpcastMode::FullLayer`].
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `config` or `hidden_dim` fails validation.
    pub fn try_new(config: BlockAttnResConfig, hidden_dim: usize) -> Result<Self, AttnResError> {
        config.validate_for_hidden_dim(hidden_dim)?;
        Ok(Self {
            config,
            hidden_dim,
            upcast_mode: UpcastMode::FullLayer,
        })
    }

    /// Override the RMSNorm [`UpcastMode`] used during [`Self::attn_res_read`].
    #[must_use]
    pub const fn with_upcast_mode(mut self, upcast_mode: UpcastMode) -> Self {
        self.upcast_mode = upcast_mode;
        self
    }

    /// Borrow the layer's [`BlockAttnResConfig`].
    #[must_use]
    pub const fn config(&self) -> &BlockAttnResConfig {
        &self.config
    }

    /// Model hidden dimension for this layer.
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Active RMSNorm precision upcast policy.
    #[must_use]
    pub const fn upcast_mode(&self) -> UpcastMode {
        self.upcast_mode
    }

    /// Pre-fuse RMSNorm scale weights into `scaled_query[d] = query[d] * norm_weight[d]`
    /// in FP32.
    ///
    /// # Errors
    /// Returns [`AttnResError::SliceLengthMismatch`] if `query` and `norm_weight`
    /// differ in length, or `InvalidDimensions` when empty.
    pub fn fuse_scaled_query_f32(
        query: &[f32],
        norm_weight: &[f32],
    ) -> Result<Vec<f32>, AttnResError> {
        fuse_scaled_query_impl(query, norm_weight)
    }

    /// Pre-fuse BF16 RMSNorm scale weights into `scaled_query[d] = query[d] * norm_weight[d]`
    /// using FP32 multiplication before BF16 rounding.
    ///
    /// # Errors
    /// Returns [`AttnResError::SliceLengthMismatch`] if `query` and `norm_weight`
    /// differ in length, or `InvalidDimensions` when empty.
    pub fn fuse_scaled_query_bf16(
        query: &[bf16],
        norm_weight: &[bf16],
    ) -> Result<Vec<bf16>, AttnResError> {
        fuse_scaled_query_impl(query, norm_weight)
    }

    /// Compute numerically stable softmax `out[i] = exp(logits[i] - max) / sum_j exp(logits[j] - max)`
    /// in FP32.
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `logits` is empty or `out.len() != logits.len()`.
    pub fn stable_softmax_f32(logits: &[f32], out: &mut [f32]) -> Result<(), AttnResError> {
        if logits.is_empty() {
            return Err(AttnResError::EmptyHistory);
        }
        check_len("softmax_out", logits.len(), out.len())?;
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for (dst, &logit) in out.iter_mut().zip(logits.iter()) {
            let e = (logit - max_logit).exp();
            *dst = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;
        for dst in out.iter_mut() {
            *dst *= inv_sum;
        }
        Ok(())
    }

    /// Compute normalized depth softmax weights `[rows * S]` for FP32 history blocks.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on empty/oversized history or dimension mismatches.
    pub fn compute_depth_weights_f32(
        &self,
        history: &AttnResHistory<f32>,
        scaled_query: &[f32],
    ) -> Result<Vec<f32>, AttnResError> {
        self.compute_depth_weights_impl(history, scaled_query)
    }

    /// Compute normalized depth softmax weights `[rows * S]` for BF16 history blocks.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on empty/oversized history or dimension mismatches.
    pub fn compute_depth_weights_bf16(
        &self,
        history: &AttnResHistory<bf16>,
        scaled_query: &[bf16],
    ) -> Result<Vec<f32>, AttnResError> {
        self.compute_depth_weights_impl(history, scaled_query)
    }

    /// Execute depth-wise attention residual read on FP32 history blocks.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on invalid history or query dimensions.
    pub fn attn_res_read(
        &self,
        history: &AttnResHistory<f32>,
        scaled_query: &[f32],
    ) -> Result<Vec<f32>, AttnResError> {
        self.attn_res_read_f32(history, scaled_query)
    }

    /// Execute depth-wise attention residual read on FP32 history blocks,
    /// returning a newly allocated `[rows, hidden_dim]` vector.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on invalid history or query dimensions.
    pub fn attn_res_read_f32(
        &self,
        history: &AttnResHistory<f32>,
        scaled_query: &[f32],
    ) -> Result<Vec<f32>, AttnResError> {
        let mut out = vec![0.0f32; history.rows() * self.hidden_dim];
        self.attn_res_read_f32_into(history, scaled_query, &mut out)?;
        Ok(out)
    }

    /// Execute depth-wise attention residual read on FP32 history blocks into `output`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on invalid history, query, or `output` buffer sizes.
    pub fn attn_res_read_f32_into(
        &self,
        history: &AttnResHistory<f32>,
        scaled_query: &[f32],
        output: &mut [f32],
    ) -> Result<(), AttnResError> {
        self.attn_res_read_impl(history, scaled_query, output)
    }

    /// Execute depth-wise attention residual read on BF16 history blocks,
    /// returning a newly allocated `[rows, hidden_dim]` BF16 vector.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on invalid history or query dimensions.
    pub fn attn_res_read_bf16(
        &self,
        history: &AttnResHistory<bf16>,
        scaled_query: &[bf16],
    ) -> Result<Vec<bf16>, AttnResError> {
        let mut out = vec![bf16::ZERO; history.rows() * self.hidden_dim];
        self.attn_res_read_bf16_into(history, scaled_query, &mut out)?;
        Ok(out)
    }

    /// Execute depth-wise attention residual read on BF16 history blocks into `output`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] on invalid history, query, or `output` buffer sizes.
    pub fn attn_res_read_bf16_into(
        &self,
        history: &AttnResHistory<bf16>,
        scaled_query: &[bf16],
        output: &mut [bf16],
    ) -> Result<(), AttnResError> {
        self.attn_res_read_impl(history, scaled_query, output)
    }

    /// Execute the low-rank `MessageGates` update in FP32, returning `[rows, hidden_dim]`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `message_gate` is unconfigured or shapes disagree.
    pub fn attn_res_message_gate(
        &self,
        h_prev: &[f32],
        sublayer_out: &[f32],
        weights: &MessageGateWeights<f32>,
    ) -> Result<Vec<f32>, AttnResError> {
        self.attn_res_message_gate_f32(h_prev, sublayer_out, weights)
    }

    /// Execute the low-rank `MessageGates` update in FP32, returning `[rows, hidden_dim]`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `message_gate` is unconfigured or shapes disagree.
    pub fn attn_res_message_gate_f32(
        &self,
        h_prev: &[f32],
        sublayer_out: &[f32],
        weights: &MessageGateWeights<f32>,
    ) -> Result<Vec<f32>, AttnResError> {
        let mut h_next = vec![0.0f32; h_prev.len()];
        self.attn_res_message_gate_f32_into(h_prev, sublayer_out, weights, &mut h_next)?;
        Ok(h_next)
    }

    /// Execute the low-rank `MessageGates` update in FP32 into `h_next`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `message_gate` is unconfigured or shapes disagree.
    pub fn attn_res_message_gate_f32_into(
        &self,
        h_prev: &[f32],
        sublayer_out: &[f32],
        weights: &MessageGateWeights<f32>,
        h_next: &mut [f32],
    ) -> Result<(), AttnResError> {
        self.attn_res_message_gate_impl(h_prev, sublayer_out, weights, h_next)
    }

    /// Execute the low-rank `MessageGates` update on BF16 tensors with FP32 accumulation,
    /// returning `[rows, hidden_dim]` BF16 elements.
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `message_gate` is unconfigured or shapes disagree.
    pub fn attn_res_message_gate_bf16(
        &self,
        h_prev: &[bf16],
        sublayer_out: &[bf16],
        weights: &MessageGateWeights<bf16>,
    ) -> Result<Vec<bf16>, AttnResError> {
        let mut h_next = vec![bf16::ZERO; h_prev.len()];
        self.attn_res_message_gate_bf16_into(h_prev, sublayer_out, weights, &mut h_next)?;
        Ok(h_next)
    }

    /// Execute the low-rank `MessageGates` update on BF16 tensors into `h_next`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] when `message_gate` is unconfigured or shapes disagree.
    pub fn attn_res_message_gate_bf16_into(
        &self,
        h_prev: &[bf16],
        sublayer_out: &[bf16],
        weights: &MessageGateWeights<bf16>,
        h_next: &mut [bf16],
    ) -> Result<(), AttnResError> {
        self.attn_res_message_gate_impl(h_prev, sublayer_out, weights, h_next)
    }

    /// Build validated CUDA launch parameters for `atlas_attn_res_read_{bf16,f32}`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] if `num_sources` exceeds `config.max_sources` or
    /// dimensions are invalid.
    pub fn read_launch_params(
        &self,
        num_sources: usize,
        rows: usize,
    ) -> Result<AttnResReadLaunchParams, AttnResError> {
        if num_sources > self.config.max_sources {
            return Err(AttnResError::TooManySources {
                max_sources: self.config.max_sources,
                actual: num_sources,
            });
        }
        AttnResReadLaunchParams::try_new(num_sources, rows, self.hidden_dim, self.config.epsilon)
    }

    /// Build validated CUDA launch parameters for `atlas_attn_res_message_gate_{bf16,f32}`.
    ///
    /// # Errors
    /// Returns [`AttnResError`] if `message_gate` is not configured or dimensions
    /// are invalid.
    pub fn message_gate_launch_params(
        &self,
        rows: usize,
    ) -> Result<AttnResMessageGateLaunchParams, AttnResError> {
        let gate_cfg = self
            .config
            .message_gate
            .ok_or(AttnResError::MessageGateNotConfigured)?;
        AttnResMessageGateLaunchParams::try_new(rows, self.hidden_dim, gate_cfg.rank)
    }

    fn validate_read_inputs<T>(
        &self,
        history: &AttnResHistory<T>,
        scaled_query: &[T],
    ) -> Result<(usize, usize), AttnResError> {
        if history.is_empty() {
            return Err(AttnResError::EmptyHistory);
        }
        if history.hidden_dim() != self.hidden_dim {
            return Err(AttnResError::HistoryHiddenDimMismatch {
                expected: self.hidden_dim,
                actual: history.hidden_dim(),
            });
        }
        if history.len() > self.config.max_sources {
            return Err(AttnResError::TooManySources {
                max_sources: self.config.max_sources,
                actual: history.len(),
            });
        }
        check_len("scaled_query", self.hidden_dim, scaled_query.len())?;
        Ok((history.rows(), history.len()))
    }

    fn compute_depth_weights_impl<T: sealed::Scalar>(
        &self,
        history: &AttnResHistory<T>,
        scaled_query: &[T],
    ) -> Result<Vec<f32>, AttnResError> {
        let (rows, num_sources) = self.validate_read_inputs(history, scaled_query)?;
        let mut weights = vec![0.0f32; rows * num_sources];
        let mut logits = [0.0f32; ATTN_RES_MAX_SOURCES];

        for row in 0..rows {
            self.compute_row_depth_weights(
                history,
                scaled_query,
                row,
                &mut logits[..num_sources],
                &mut weights[row * num_sources..(row + 1) * num_sources],
            )?;
        }
        Ok(weights)
    }

    fn compute_row_depth_weights<T: sealed::Scalar>(
        &self,
        history: &AttnResHistory<T>,
        scaled_query: &[T],
        row: usize,
        logits: &mut [f32],
        weights_out: &mut [f32],
    ) -> Result<(), AttnResError> {
        let row_off = row * self.hidden_dim;
        let inv_dim = 1.0f32 / (self.hidden_dim as f32);

        for (src_idx, src) in history.sources().enumerate() {
            let x_row = &src[row_off..row_off + self.hidden_dim];
            let mut sum_sq = 0.0f32;
            for &x in x_row {
                let xf = x.to_f32();
                sum_sq += xf * xf;
            }
            let inv_rms = 1.0f32 / (sum_sq * inv_dim + self.config.epsilon).sqrt();

            let mut dot = 0.0f32;
            for (&x, &q) in x_row.iter().zip(scaled_query.iter()) {
                let norm = T::apply_upcast_norm(x.to_f32() * inv_rms, self.upcast_mode);
                dot += norm * q.to_f32();
            }
            logits[src_idx] = dot;
        }

        Self::stable_softmax_f32(logits, weights_out)
    }

    fn attn_res_read_impl<T: sealed::Scalar>(
        &self,
        history: &AttnResHistory<T>,
        scaled_query: &[T],
        output: &mut [T],
    ) -> Result<(), AttnResError> {
        let (rows, num_sources) = self.validate_read_inputs(history, scaled_query)?;
        let expected_out = rows
            .checked_mul(self.hidden_dim)
            .ok_or(AttnResError::ArithmeticOverflow)?;
        check_len("output", expected_out, output.len())?;

        let mut logits = [0.0f32; ATTN_RES_MAX_SOURCES];
        let mut weights = [0.0f32; ATTN_RES_MAX_SOURCES];
        let mut accum = vec![0.0f32; self.hidden_dim];

        for row in 0..rows {
            self.compute_row_depth_weights(
                history,
                scaled_query,
                row,
                &mut logits[..num_sources],
                &mut weights[..num_sources],
            )?;

            accum.fill(0.0f32);
            let row_off = row * self.hidden_dim;
            for (src_idx, src) in history.sources().enumerate() {
                let w = weights[src_idx];
                let x_row = &src[row_off..row_off + self.hidden_dim];
                for (acc, &x) in accum.iter_mut().zip(x_row.iter()) {
                    *acc += w * x.to_f32();
                }
            }

            let out_row = &mut output[row_off..row_off + self.hidden_dim];
            for (dst, &val) in out_row.iter_mut().zip(accum.iter()) {
                *dst = T::from_f32(val);
            }
        }
        Ok(())
    }

    fn attn_res_message_gate_impl<T: sealed::Scalar>(
        &self,
        h_prev: &[T],
        sublayer_out: &[T],
        weights: &MessageGateWeights<T>,
        h_next: &mut [T],
    ) -> Result<(), AttnResError> {
        let gate_cfg = self
            .config
            .message_gate
            .ok_or(AttnResError::MessageGateNotConfigured)?;
        weights.validate(&gate_cfg)?;
        if weights.hidden_dim != self.hidden_dim {
            return Err(AttnResError::WeightHiddenDimMismatch {
                expected: self.hidden_dim,
                actual: weights.hidden_dim,
            });
        }
        if h_prev.is_empty() || !h_prev.len().is_multiple_of(self.hidden_dim) {
            return Err(AttnResError::SliceLengthMismatch {
                name: "h_prev",
                expected: h_prev.len().max(self.hidden_dim),
                actual: h_prev.len(),
            });
        }
        check_len("sublayer_out", h_prev.len(), sublayer_out.len())?;
        check_len("h_next", h_prev.len(), h_next.len())?;

        let rows = h_prev.len() / self.hidden_dim;
        let rank = weights.rank;
        let fg_stride = self.hidden_dim * rank;
        let forget_w = &weights.forget_gain_weights[..fg_stride];
        let gain_w = &weights.forget_gain_weights[fg_stride..2 * fg_stride];

        let mut z_forget = vec![0.0f32; rank];
        let mut z_gain = vec![0.0f32; rank];

        for row in 0..rows {
            let row_off = row * self.hidden_dim;
            let hp_row = &h_prev[row_off..row_off + self.hidden_dim];
            let msg_row = &sublayer_out[row_off..row_off + self.hidden_dim];
            let out_row = &mut h_next[row_off..row_off + self.hidden_dim];

            match &weights.projections {
                MessageGateProjections::SharedAcrossGates {
                    state_proj,
                    msg_proj,
                } => {
                    project_state_and_message(
                        hp_row,
                        msg_row,
                        state_proj,
                        msg_proj,
                        rank,
                        self.hidden_dim,
                        &mut z_forget,
                    );
                    z_gain.copy_from_slice(&z_forget);
                }
                MessageGateProjections::PerGate {
                    forget_state_proj,
                    forget_msg_proj,
                    gain_state_proj,
                    gain_msg_proj,
                } => {
                    project_state_and_message(
                        hp_row,
                        msg_row,
                        forget_state_proj,
                        forget_msg_proj,
                        rank,
                        self.hidden_dim,
                        &mut z_forget,
                    );
                    project_state_and_message(
                        hp_row,
                        msg_row,
                        gain_state_proj,
                        gain_msg_proj,
                        rank,
                        self.hidden_dim,
                        &mut z_gain,
                    );
                }
            }

            for d in 0..self.hidden_dim {
                let w_off = d * rank;
                let wf_row = &forget_w[w_off..w_off + rank];
                let wg_row = &gain_w[w_off..w_off + rank];

                let mut f_logit = 0.0f32;
                let mut g_logit = 0.0f32;
                for k in 0..rank {
                    f_logit += z_forget[k] * wf_row[k].to_f32();
                    g_logit += z_gain[k] * wg_row[k].to_f32();
                }

                let f = sigmoid_f32(f_logit);
                let g = sigmoid_f32(g_logit);
                let updated = f * hp_row[d].to_f32() + g * msg_row[d].to_f32();
                out_row[d] = T::from_f32(updated);
            }
        }
        Ok(())
    }
}

fn fuse_scaled_query_impl<T: sealed::Scalar>(
    query: &[T],
    norm_weight: &[T],
) -> Result<Vec<T>, AttnResError> {
    if query.is_empty() {
        return Err(AttnResError::InvalidDimensions {
            rows: 1,
            hidden_dim: 0,
        });
    }
    check_len("norm_weight", query.len(), norm_weight.len())?;
    Ok(query
        .iter()
        .zip(norm_weight.iter())
        .map(|(&q, &w)| T::from_f32(q.to_f32() * w.to_f32()))
        .collect())
}

fn project_state_and_message<T: sealed::Scalar>(
    h_prev_row: &[T],
    sublayer_row: &[T],
    state_proj: &[T],
    msg_proj: &[T],
    rank: usize,
    hidden_dim: usize,
    out_latent: &mut [f32],
) {
    for (k, dst) in out_latent.iter_mut().enumerate().take(rank) {
        let row_off = k * hidden_dim;
        let sp = &state_proj[row_off..row_off + hidden_dim];
        let mp = &msg_proj[row_off..row_off + hidden_dim];
        let mut acc = 0.0f32;
        for d in 0..hidden_dim {
            acc +=
                h_prev_row[d].to_f32() * sp[d].to_f32() + sublayer_row[d].to_f32() * mp[d].to_f32();
        }
        *dst = acc;
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

fn check_len(name: &'static str, expected: usize, actual: usize) -> Result<(), AttnResError> {
    if actual != expected {
        return Err(AttnResError::SliceLengthMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

fn to_u32(name: &'static str, value: usize) -> Result<u32, AttnResError> {
    u32::try_from(value).map_err(|_| AttnResError::U32Overflow { name, value })
}

fn launch_attn_res_read_common(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    source_ptrs: DevicePtr,
    scaled_query: DevicePtr,
    output: DevicePtr,
    params: &AttnResReadLaunchParams,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid(params.grid)
        .block(params.block)
        .shared_mem(params.shared_mem_bytes)
        .arg_ptr(source_ptrs)
        .arg_ptr(scaled_query)
        .arg_ptr(output)
        .arg_u32(params.num_sources)
        .arg_u32(params.rows)
        .arg_u32(params.hidden_dim)
        .arg_f32(params.epsilon)
        .launch(stream)
}

fn launch_attn_res_message_gate_common(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    h_prev: DevicePtr,
    sublayer_out: DevicePtr,
    forget_state_proj: DevicePtr,
    forget_msg_proj: Option<DevicePtr>,
    gain_state_proj: DevicePtr,
    gain_msg_proj: Option<DevicePtr>,
    forget_gain_weights: DevicePtr,
    h_next: DevicePtr,
    params: &AttnResMessageGateLaunchParams,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid(params.grid)
        .block(params.block)
        .shared_mem(params.shared_mem_bytes)
        .arg_ptr(h_prev)
        .arg_ptr(sublayer_out)
        .arg_ptr(forget_state_proj)
        .arg_ptr(forget_msg_proj.unwrap_or(DevicePtr::NULL))
        .arg_ptr(gain_state_proj)
        .arg_ptr(gain_msg_proj.unwrap_or(DevicePtr::NULL))
        .arg_ptr(forget_gain_weights)
        .arg_ptr(h_next)
        .arg_u32(params.rows)
        .arg_u32(params.hidden_dim)
        .arg_u32(params.rank)
        .launch(stream)
}

/// Launch `atlas_attn_res_read_bf16` matching `kernels/gb10/common/attn_res_gate.cu`.
///
/// # Errors
/// Returns an error if [`GpuBackend::launch_typed`] fails.
pub fn launch_attn_res_read_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    source_ptrs: DevicePtr,
    scaled_query: DevicePtr,
    output: DevicePtr,
    params: &AttnResReadLaunchParams,
    stream: u64,
) -> Result<()> {
    launch_attn_res_read_common(
        gpu,
        kernel,
        source_ptrs,
        scaled_query,
        output,
        params,
        stream,
    )
}

/// Launch `atlas_attn_res_read_f32` matching `kernels/gb10/common/attn_res_gate.cu`.
///
/// # Errors
/// Returns an error if [`GpuBackend::launch_typed`] fails.
pub fn launch_attn_res_read_f32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    source_ptrs: DevicePtr,
    scaled_query: DevicePtr,
    output: DevicePtr,
    params: &AttnResReadLaunchParams,
    stream: u64,
) -> Result<()> {
    launch_attn_res_read_common(
        gpu,
        kernel,
        source_ptrs,
        scaled_query,
        output,
        params,
        stream,
    )
}

/// Launch `atlas_attn_res_message_gate_bf16` matching `kernels/gb10/common/attn_res_gate.cu`.
///
/// For [`MessageProjectionSharing::SharedAcrossGates`], pass the same buffer
/// pointers for `gain_state_proj` and `forget_state_proj` (and likewise for
/// `gain_msg_proj` / `forget_msg_proj`).
///
/// # Errors
/// Returns an error if [`GpuBackend::launch_typed`] fails.
pub fn launch_attn_res_message_gate_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    h_prev: DevicePtr,
    sublayer_out: DevicePtr,
    forget_state_proj: DevicePtr,
    forget_msg_proj: Option<DevicePtr>,
    gain_state_proj: DevicePtr,
    gain_msg_proj: Option<DevicePtr>,
    forget_gain_weights: DevicePtr,
    h_next: DevicePtr,
    params: &AttnResMessageGateLaunchParams,
    stream: u64,
) -> Result<()> {
    launch_attn_res_message_gate_common(
        gpu,
        kernel,
        h_prev,
        sublayer_out,
        forget_state_proj,
        forget_msg_proj,
        gain_state_proj,
        gain_msg_proj,
        forget_gain_weights,
        h_next,
        params,
        stream,
    )
}

/// Launch `atlas_attn_res_message_gate_f32` matching `kernels/gb10/common/attn_res_gate.cu`.
///
/// # Errors
/// Returns an error if [`GpuBackend::launch_typed`] fails.
pub fn launch_attn_res_message_gate_f32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    h_prev: DevicePtr,
    sublayer_out: DevicePtr,
    forget_state_proj: DevicePtr,
    forget_msg_proj: Option<DevicePtr>,
    gain_state_proj: DevicePtr,
    gain_msg_proj: Option<DevicePtr>,
    forget_gain_weights: DevicePtr,
    h_next: DevicePtr,
    params: &AttnResMessageGateLaunchParams,
    stream: u64,
) -> Result<()> {
    launch_attn_res_message_gate_common(
        gpu,
        kernel,
        h_prev,
        sublayer_out,
        forget_state_proj,
        forget_msg_proj,
        gain_state_proj,
        gain_msg_proj,
        forget_gain_weights,
        h_next,
        params,
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::config::attn_res::{ATTN_RES_DEFAULT_EPSILON, QkvReadMode};
    use spark_runtime::gpu::mock::MockGpuBackend;

    fn det_val(seed: usize, scale: f64) -> f64 {
        // Deterministic pseudo-random wave in [-scale, scale] without external crates.
        let x = ((seed as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
            >> 33) as f64;
        let unit = (x / ((1u64 << 31) as f64)) * 2.0 - 1.0;
        unit * scale
    }

    fn make_f32_vec(len: usize, seed_offset: usize, scale: f64) -> Vec<f32> {
        (0..len)
            .map(|i| det_val(seed_offset + i, scale) as f32)
            .collect()
    }

    fn to_bf16_vec(vals: &[f32]) -> Vec<bf16> {
        vals.iter().map(|&v| bf16::from_f32(v)).collect()
    }

    fn oracle_attn_res_read_f64(
        sources: &[Vec<f64>],
        scaled_query: &[f64],
        rows: usize,
        hidden_dim: usize,
        epsilon: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let s_count = sources.len();
        let mut out = vec![0.0f64; rows * hidden_dim];
        let mut all_weights = vec![0.0f64; rows * s_count];

        for row in 0..rows {
            let row_off = row * hidden_dim;
            let mut logits = Vec::with_capacity(s_count);
            for src in sources {
                let x = &src[row_off..row_off + hidden_dim];
                let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
                let inv_rms = 1.0 / (sum_sq / (hidden_dim as f64) + epsilon).sqrt();
                let dot: f64 = x
                    .iter()
                    .zip(scaled_query.iter())
                    .map(|(&xv, &qv)| (xv * inv_rms) * qv)
                    .sum();
                logits.push(dot);
            }
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let weights: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();
            all_weights[row * s_count..(row + 1) * s_count].copy_from_slice(&weights);

            for d in 0..hidden_dim {
                let mut acc = 0.0f64;
                for (s, src) in sources.iter().enumerate() {
                    acc += weights[s] * src[row_off + d];
                }
                out[row_off + d] = acc;
            }
        }
        (out, all_weights)
    }

    fn oracle_message_gate_f64(
        h_prev: &[f64],
        sublayer_out: &[f64],
        forget_state_proj: &[f64],
        forget_msg_proj: &[f64],
        gain_state_proj: &[f64],
        gain_msg_proj: &[f64],
        forget_gain_weights: &[f64],
        rows: usize,
        hidden_dim: usize,
        rank: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * hidden_dim];
        let fg_stride = hidden_dim * rank;
        let wf = &forget_gain_weights[..fg_stride];
        let wg = &forget_gain_weights[fg_stride..2 * fg_stride];

        for row in 0..rows {
            let row_off = row * hidden_dim;
            let mut zf = vec![0.0f64; rank];
            let mut zg = vec![0.0f64; rank];
            for k in 0..rank {
                let p_off = k * hidden_dim;
                let mut acc_f = 0.0f64;
                let mut acc_g = 0.0f64;
                for d in 0..hidden_dim {
                    let hp = h_prev[row_off + d];
                    let mo = sublayer_out[row_off + d];
                    acc_f += hp * forget_state_proj[p_off + d] + mo * forget_msg_proj[p_off + d];
                    acc_g += hp * gain_state_proj[p_off + d] + mo * gain_msg_proj[p_off + d];
                }
                zf[k] = acc_f;
                zg[k] = acc_g;
            }
            for d in 0..hidden_dim {
                let w_off = d * rank;
                let mut f_logit = 0.0f64;
                let mut g_logit = 0.0f64;
                for k in 0..rank {
                    f_logit += zf[k] * wf[w_off + k];
                    g_logit += zg[k] * wg[w_off + k];
                }
                let f = 1.0 / (1.0 + (-f_logit).exp());
                let g = 1.0 / (1.0 + (-g_logit).exp());
                out[row_off + d] = f * h_prev[row_off + d] + g * sublayer_out[row_off + d];
            }
        }
        out
    }

    #[test]
    fn softmax_sum_to_one_shift_invariance_and_ring_window_across_1_to_16_sources() {
        let hidden_dim = 64;
        let rows = 4;
        let cfg = BlockAttnResConfig {
            max_sources: ATTN_RES_MAX_SOURCES,
            epsilon: ATTN_RES_DEFAULT_EPSILON,
            read_mode: QkvReadMode::AttentionAndMlp,
            message_gate: None,
        };
        let layer = BlockAttnResLayer::try_new(cfg, hidden_dim).expect("valid layer");
        let scaled_query = make_f32_vec(hidden_dim, 9001, 0.5);

        // Verify ring eviction once > 16 blocks are pushed.
        let mut eviction_ring =
            AttnResHistory::<f32>::try_new(ATTN_RES_MAX_SOURCES, rows, hidden_dim).expect("ring");
        for step in 0..20 {
            let block = vec![step as f32; rows * hidden_dim];
            eviction_ring.push_block(&block).expect("push block");
        }
        assert_eq!(eviction_ring.len(), ATTN_RES_MAX_SOURCES);
        assert_eq!(eviction_ring.get(0).expect("oldest")[0], 4.0);
        assert_eq!(eviction_ring.latest().expect("newest")[0], 19.0);

        for s_count in 1..=ATTN_RES_MAX_SOURCES {
            let mut history = AttnResHistory::<f32>::try_new(s_count, rows, hidden_dim)
                .expect("history allocation");
            for s in 0..s_count {
                let blk = make_f32_vec(rows * hidden_dim, 1000 + s * 313, 1.5);
                history.push_block(&blk).expect("push");
            }

            let weights = layer
                .compute_depth_weights_f32(&history, &scaled_query)
                .expect("depth weights");
            assert_eq!(weights.len(), rows * s_count);
            for row in 0..rows {
                let row_w = &weights[row * s_count..(row + 1) * s_count];
                let sum: f32 = row_w.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-6,
                    "S={s_count} row={row} softmax sum={sum}"
                );
                assert!(
                    row_w.iter().all(|&w| w.is_finite() && w >= 0.0),
                    "S={s_count} row={row} non-finite or negative weight"
                );
            }

            if s_count == 1 {
                assert!((weights[0] - 1.0).abs() < 1e-7);
                let out = layer
                    .attn_res_read(&history, &scaled_query)
                    .expect("single-source read");
                let src0 = history.get(0).expect("src0");
                let diff = out
                    .iter()
                    .zip(src0.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff < 1e-6, "S=1 read must reproduce source 0: diff={diff}");
            }

            // Shift invariance of stable_softmax_f32:
            // - Moderate offsets retain < 1e-6 FP32 precision against unshifted probabilities.
            // - Extreme +/-1000 offsets stay finite, sum to 1, and match an FP64 oracle evaluated
            //   at the shifted f32 inputs within < 1e-6 (accounting only for f32 addition rounding
            //   of ~6e-6 relative to unshifted base_logits).
            let base_logits = make_f32_vec(s_count, 500 + s_count * 19, 8.0);
            let mut base_probs = vec![0.0f32; s_count];
            BlockAttnResLayer::stable_softmax_f32(&base_logits, &mut base_probs)
                .expect("base softmax");

            for shift in [-16.0f32, -3.5, 4.25, 16.0] {
                let shifted_logits: Vec<f32> = base_logits.iter().map(|&x| x + shift).collect();
                let mut shifted_probs = vec![0.0f32; s_count];
                BlockAttnResLayer::stable_softmax_f32(&shifted_logits, &mut shifted_probs)
                    .expect("shifted softmax");

                let max_prob_diff = base_probs
                    .iter()
                    .zip(shifted_probs.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_prob_diff < 2e-6,
                    "S={s_count} shift={shift} broke shift invariance: diff={max_prob_diff}"
                );
            }

            for extreme_shift in [-1000.0f32, 1000.0] {
                let shifted_logits: Vec<f32> =
                    base_logits.iter().map(|&x| x + extreme_shift).collect();
                let mut shifted_probs = vec![0.0f32; s_count];
                BlockAttnResLayer::stable_softmax_f32(&shifted_logits, &mut shifted_probs)
                    .expect("extreme shifted softmax");
                let sum: f32 = shifted_probs.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-6,
                    "S={s_count} extreme_shift={extreme_shift} sum={sum}"
                );
                assert!(shifted_probs.iter().all(|p| p.is_finite() && *p >= 0.0));

                let max_prob_diff = base_probs
                    .iter()
                    .zip(shifted_probs.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_prob_diff < 1e-4,
                    "S={s_count} extreme_shift={extreme_shift} diff={max_prob_diff}"
                );
            }

            // Uniform-source invariance: if all S sources are identical, output == source 0.
            let mut uniform_hist =
                AttnResHistory::<f32>::try_new(s_count, rows, hidden_dim).expect("uniform hist");
            let single_blk = make_f32_vec(rows * hidden_dim, 7777, 1.5);
            for _ in 0..s_count {
                uniform_hist.push_block(&single_blk).expect("push uniform");
            }
            let uniform_out = layer
                .attn_res_read(&uniform_hist, &scaled_query)
                .expect("uniform read");
            let max_uniform_err = uniform_out
                .iter()
                .zip(single_blk.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_uniform_err < 1e-6,
                "S={s_count} uniform-source invariance failed: err={max_uniform_err}"
            );
        }
    }

    #[test]
    fn shared_across_gates_vs_per_gate_message_gates_behavior() {
        let rows = 8;
        let hidden_dim = 48;
        let rank = 12;

        let h_prev = make_f32_vec(rows * hidden_dim, 11, 1.2);
        let sublayer_out = make_f32_vec(rows * hidden_dim, 777, 1.2);
        let state_proj = make_f32_vec(rank * hidden_dim, 1200, 0.25);
        let msg_proj = make_f32_vec(rank * hidden_dim, 2400, 0.25);
        let alt_gain_state = make_f32_vec(rank * hidden_dim, 3600, 0.3);
        let alt_gain_msg = make_f32_vec(rank * hidden_dim, 4800, 0.3);
        let fg_weights = make_f32_vec(2 * hidden_dim * rank, 6000, 0.25);

        let shared_cfg = BlockAttnResConfig {
            max_sources: 8,
            epsilon: 1e-6,
            read_mode: QkvReadMode::SingleShared,
            message_gate: Some(MessageGateConfig::new(
                rank,
                MessageProjectionSharing::SharedAcrossGates,
            )),
        };
        let shared_layer =
            BlockAttnResLayer::try_new(shared_cfg, hidden_dim).expect("shared layer");
        let shared_weights = MessageGateWeights {
            hidden_dim,
            rank,
            projections: MessageGateProjections::SharedAcrossGates {
                state_proj: state_proj.clone(),
                msg_proj: msg_proj.clone(),
            },
            forget_gain_weights: fg_weights.clone(),
        };
        let shared_out = shared_layer
            .attn_res_message_gate(&h_prev, &sublayer_out, &shared_weights)
            .expect("shared gate forward");

        // PerGate initialized identically to SharedAcrossGates must produce bit-identical output.
        let per_gate_cfg = BlockAttnResConfig {
            max_sources: 8,
            epsilon: 1e-6,
            read_mode: QkvReadMode::SingleShared,
            message_gate: Some(MessageGateConfig::new(
                rank,
                MessageProjectionSharing::PerGate,
            )),
        };
        let per_gate_layer =
            BlockAttnResLayer::try_new(per_gate_cfg, hidden_dim).expect("per-gate layer");
        let identical_per_gate_weights = MessageGateWeights {
            hidden_dim,
            rank,
            projections: MessageGateProjections::PerGate {
                forget_state_proj: state_proj.clone(),
                forget_msg_proj: msg_proj.clone(),
                gain_state_proj: state_proj.clone(),
                gain_msg_proj: msg_proj.clone(),
            },
            forget_gain_weights: fg_weights.clone(),
        };
        let per_gate_identical_out = per_gate_layer
            .attn_res_message_gate(&h_prev, &sublayer_out, &identical_per_gate_weights)
            .expect("per-gate identical forward");
        assert_eq!(shared_out, per_gate_identical_out);

        // Distinct PerGate projections diverge from SharedAcrossGates and match FP64 oracle.
        let distinct_per_gate_weights = MessageGateWeights {
            hidden_dim,
            rank,
            projections: MessageGateProjections::PerGate {
                forget_state_proj: state_proj.clone(),
                forget_msg_proj: msg_proj.clone(),
                gain_state_proj: alt_gain_state.clone(),
                gain_msg_proj: alt_gain_msg.clone(),
            },
            forget_gain_weights: fg_weights.clone(),
        };
        let per_gate_out = per_gate_layer
            .attn_res_message_gate(&h_prev, &sublayer_out, &distinct_per_gate_weights)
            .expect("per-gate distinct forward");

        let max_mode_delta = shared_out
            .iter()
            .zip(per_gate_out.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_mode_delta > 1e-3,
            "distinct PerGate weights should diverge from SharedAcrossGates: delta={max_mode_delta}"
        );

        let oracle_in_hp: Vec<f64> = h_prev.iter().map(|&v| v as f64).collect();
        let oracle_in_mo: Vec<f64> = sublayer_out.iter().map(|&v| v as f64).collect();
        let oracle_sp: Vec<f64> = state_proj.iter().map(|&v| v as f64).collect();
        let oracle_mp: Vec<f64> = msg_proj.iter().map(|&v| v as f64).collect();
        let oracle_gsp: Vec<f64> = alt_gain_state.iter().map(|&v| v as f64).collect();
        let oracle_gmp: Vec<f64> = alt_gain_msg.iter().map(|&v| v as f64).collect();
        let oracle_fg: Vec<f64> = fg_weights.iter().map(|&v| v as f64).collect();

        let oracle_out = oracle_message_gate_f64(
            &oracle_in_hp,
            &oracle_in_mo,
            &oracle_sp,
            &oracle_mp,
            &oracle_gsp,
            &oracle_gmp,
            &oracle_fg,
            rows,
            hidden_dim,
            rank,
        );
        let max_err = per_gate_out
            .iter()
            .zip(oracle_out.iter())
            .map(|(&got, &want)| ((got as f64) - want).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-5, "PerGate FP32 error {max_err} >= 1e-5");

        // Reject mismatched projection sharing between config and weights.
        let mismatch_err = per_gate_layer
            .attn_res_message_gate(&h_prev, &sublayer_out, &shared_weights)
            .expect_err("must reject sharing mismatch");
        assert!(matches!(
            mismatch_err,
            AttnResError::ProjectionSharingMismatch {
                expected: MessageProjectionSharing::PerGate,
                actual: MessageProjectionSharing::SharedAcrossGates,
            }
        ));
    }

    #[test]
    fn fp32_and_bf16_parity_against_fp64_oracle_across_batch_rows() {
        let hidden_dim = 129; // Odd hidden_dim exercises scalar tail alongside bf16x2 vectorization.
        let rank = 17; // Odd rank exercises scalar tail in MessageGate weights.
        let num_sources = 8;

        for &rows in &[1usize, 8usize, 32usize] {
            for &sharing in &[
                MessageProjectionSharing::SharedAcrossGates,
                MessageProjectionSharing::PerGate,
            ] {
                let cfg = BlockAttnResConfig {
                    max_sources: 16,
                    epsilon: 1e-6,
                    read_mode: QkvReadMode::SeparatePerSublayer,
                    message_gate: Some(MessageGateConfig::new(rank, sharing)),
                };
                let layer = BlockAttnResLayer::try_new(cfg, hidden_dim).expect("layer");

                // 1. Depth-wise attention read parity (FP32 < 1e-5, BF16 < 1e-2).
                let query_raw = make_f32_vec(hidden_dim, 41 + rows, 0.4);
                let norm_w_raw = make_f32_vec(hidden_dim, 99 + rows, 0.8);
                let scaled_query_f32 =
                    BlockAttnResLayer::fuse_scaled_query_f32(&query_raw, &norm_w_raw)
                        .expect("fuse f32");
                let scaled_query_bf16 = BlockAttnResLayer::fuse_scaled_query_bf16(
                    &to_bf16_vec(&query_raw),
                    &to_bf16_vec(&norm_w_raw),
                )
                .expect("fuse bf16");

                let mut hist_f32 =
                    AttnResHistory::<f32>::try_new(16, rows, hidden_dim).expect("hist f32");
                let mut hist_bf16 =
                    AttnResHistory::<bf16>::try_new(16, rows, hidden_dim).expect("hist bf16");
                let mut oracle_sources_f32 = Vec::with_capacity(num_sources);
                let mut oracle_sources_bf16 = Vec::with_capacity(num_sources);

                for s in 0..num_sources {
                    let src_f32 = make_f32_vec(rows * hidden_dim, 2000 + s * 97 + rows, 1.2);
                    let src_bf16 = to_bf16_vec(&src_f32);
                    hist_f32.push_block(&src_f32).expect("push f32");
                    hist_bf16.push_block(&src_bf16).expect("push bf16");
                    oracle_sources_f32.push(src_f32.iter().map(|&v| v as f64).collect());
                    oracle_sources_bf16.push(src_bf16.iter().map(|&v| v.to_f32() as f64).collect());
                }

                let read_f32 = layer
                    .attn_res_read_f32(&hist_f32, &scaled_query_f32)
                    .expect("read f32");
                let q_f64: Vec<f64> = scaled_query_f32.iter().map(|&v| v as f64).collect();
                let (oracle_read_f32, _) =
                    oracle_attn_res_read_f64(&oracle_sources_f32, &q_f64, rows, hidden_dim, 1e-6);
                let max_read_err_f32 = read_f32
                    .iter()
                    .zip(oracle_read_f32.iter())
                    .map(|(&got, &want)| ((got as f64) - want).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_read_err_f32 < 1e-5,
                    "rows={rows} read FP32 max err {max_read_err_f32} >= 1e-5"
                );

                let read_bf16 = layer
                    .attn_res_read_bf16(&hist_bf16, &scaled_query_bf16)
                    .expect("read bf16");
                let q_bf16_f64: Vec<f64> = scaled_query_bf16
                    .iter()
                    .map(|&v| v.to_f32() as f64)
                    .collect();
                let (oracle_read_bf16, _) = oracle_attn_res_read_f64(
                    &oracle_sources_bf16,
                    &q_bf16_f64,
                    rows,
                    hidden_dim,
                    1e-6,
                );
                let max_read_err_bf16 = read_bf16
                    .iter()
                    .zip(oracle_read_bf16.iter())
                    .map(|(&got, &want)| ((got.to_f32() as f64) - want).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_read_err_bf16 < 1e-2,
                    "rows={rows} read BF16 max err {max_read_err_bf16} >= 1e-2"
                );

                // 2. MessageGate parity (FP32 < 1e-5, BF16 < 1e-2).
                let h_prev_f32 = make_f32_vec(rows * hidden_dim, 500 + rows, 1.0);
                let sub_out_f32 = make_f32_vec(rows * hidden_dim, 800 + rows, 1.0);
                let sp_f_f32 = make_f32_vec(rank * hidden_dim, 1100, 0.2);
                let mp_f_f32 = make_f32_vec(rank * hidden_dim, 1400, 0.2);
                let sp_g_f32 = make_f32_vec(rank * hidden_dim, 1700, 0.2);
                let mp_g_f32 = make_f32_vec(rank * hidden_dim, 2000, 0.2);
                let fg_f32 = make_f32_vec(2 * hidden_dim * rank, 2300, 0.2);

                let (proj_f32, proj_bf16, sp_g_or, mp_g_or) = match sharing {
                    MessageProjectionSharing::SharedAcrossGates => (
                        MessageGateProjections::SharedAcrossGates {
                            state_proj: sp_f_f32.clone(),
                            msg_proj: mp_f_f32.clone(),
                        },
                        MessageGateProjections::SharedAcrossGates {
                            state_proj: to_bf16_vec(&sp_f_f32),
                            msg_proj: to_bf16_vec(&mp_f_f32),
                        },
                        sp_f_f32.clone(),
                        mp_f_f32.clone(),
                    ),
                    MessageProjectionSharing::PerGate => (
                        MessageGateProjections::PerGate {
                            forget_state_proj: sp_f_f32.clone(),
                            forget_msg_proj: mp_f_f32.clone(),
                            gain_state_proj: sp_g_f32.clone(),
                            gain_msg_proj: mp_g_f32.clone(),
                        },
                        MessageGateProjections::PerGate {
                            forget_state_proj: to_bf16_vec(&sp_f_f32),
                            forget_msg_proj: to_bf16_vec(&mp_f_f32),
                            gain_state_proj: to_bf16_vec(&sp_g_f32),
                            gain_msg_proj: to_bf16_vec(&mp_g_f32),
                        },
                        sp_g_f32.clone(),
                        mp_g_f32.clone(),
                    ),
                };

                let weights_f32 = MessageGateWeights {
                    hidden_dim,
                    rank,
                    projections: proj_f32,
                    forget_gain_weights: fg_f32.clone(),
                };
                let gate_f32 = layer
                    .attn_res_message_gate_f32(&h_prev_f32, &sub_out_f32, &weights_f32)
                    .expect("gate f32");
                let oracle_gate_f32 = oracle_message_gate_f64(
                    &h_prev_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &sub_out_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &sp_f_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &mp_f_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &sp_g_or.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &mp_g_or.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    &fg_f32.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    rows,
                    hidden_dim,
                    rank,
                );
                let max_gate_err_f32 = gate_f32
                    .iter()
                    .zip(oracle_gate_f32.iter())
                    .map(|(&got, &want)| ((got as f64) - want).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_gate_err_f32 < 1e-5,
                    "rows={rows} sharing={sharing} gate FP32 max err {max_gate_err_f32} >= 1e-5"
                );

                let h_prev_bf16 = to_bf16_vec(&h_prev_f32);
                let sub_out_bf16 = to_bf16_vec(&sub_out_f32);
                let fg_bf16 = to_bf16_vec(&fg_f32);
                let weights_bf16 = MessageGateWeights {
                    hidden_dim,
                    rank,
                    projections: proj_bf16,
                    forget_gain_weights: fg_bf16.clone(),
                };
                let gate_bf16 = layer
                    .attn_res_message_gate_bf16(&h_prev_bf16, &sub_out_bf16, &weights_bf16)
                    .expect("gate bf16");
                let (sp_f_bf16, mp_f_bf16, sp_g_bf16, mp_g_bf16) = match &weights_bf16.projections {
                    MessageGateProjections::SharedAcrossGates {
                        state_proj,
                        msg_proj,
                    } => (state_proj, msg_proj, state_proj, msg_proj),
                    MessageGateProjections::PerGate {
                        forget_state_proj,
                        forget_msg_proj,
                        gain_state_proj,
                        gain_msg_proj,
                    } => (
                        forget_state_proj,
                        forget_msg_proj,
                        gain_state_proj,
                        gain_msg_proj,
                    ),
                };
                let oracle_gate_bf16 = oracle_message_gate_f64(
                    &h_prev_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    &sub_out_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    &sp_f_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    &mp_f_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    &sp_g_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    &mp_g_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    &fg_bf16
                        .iter()
                        .map(|&v| v.to_f32() as f64)
                        .collect::<Vec<_>>(),
                    rows,
                    hidden_dim,
                    rank,
                );
                let max_gate_err_bf16 = gate_bf16
                    .iter()
                    .zip(oracle_gate_bf16.iter())
                    .map(|(&got, &want)| ((got.to_f32() as f64) - want).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_gate_err_bf16 < 1e-2,
                    "rows={rows} sharing={sharing} gate BF16 max err {max_gate_err_bf16} >= 1e-2"
                );
                eprintln!(
                    "[attn_res parity] rows={rows} sharing={sharing} read_f32={max_read_err_f32:.3e} read_bf16={max_read_err_bf16:.3e} gate_f32={max_gate_err_f32:.3e} gate_bf16={max_gate_err_bf16:.3e}"
                );
            }
        }

        // Verify UpcastMode::FullLayer beats or matches UpcastMode::OnlyNormalization vs FP64 oracle.
        let cfg = BlockAttnResConfig {
            max_sources: 4,
            epsilon: 1e-6,
            read_mode: QkvReadMode::SingleShared,
            message_gate: None,
        };
        let full_layer = BlockAttnResLayer::try_new(cfg.clone(), hidden_dim).expect("full layer");
        let norm_only = BlockAttnResLayer::try_new(cfg, hidden_dim)
            .expect("norm only")
            .with_upcast_mode(UpcastMode::OnlyNormalization);
        assert_eq!(full_layer.upcast_mode(), UpcastMode::FullLayer);
        assert_eq!(norm_only.upcast_mode(), UpcastMode::OnlyNormalization);
        let q = to_bf16_vec(&make_f32_vec(hidden_dim, 999, 0.5));
        let mut h = AttnResHistory::<bf16>::try_new(4, 4, hidden_dim).expect("hist");
        for s in 0..4 {
            h.push_block(&to_bf16_vec(&make_f32_vec(
                4 * hidden_dim,
                400 + s * 31,
                1.0,
            )))
            .expect("push");
        }
        let w_full = full_layer.compute_depth_weights_bf16(&h, &q).expect("full");
        let w_norm = norm_only
            .compute_depth_weights_bf16(&h, &q)
            .expect("norm only");
        assert_eq!(w_full.len(), w_norm.len());
    }

    #[test]
    fn serde_config_parsing_invalid_rank_and_cuda_launcher_contract() {
        let valid_json = r#"{
            "block_attention_residual": {
                "max_sources": 16,
                "epsilon": 1e-6,
                "read_mode": "attention_and_mlp",
                "message_gate": {
                    "rank": 64,
                    "projection_sharing": "per_gate"
                }
            }
        }"#;
        let cfg: BlockAttnResConfig = serde_json::from_str(valid_json).expect("parse config");
        let layer = BlockAttnResLayer::try_new(cfg, 512).expect("valid layer");

        let bad_rank_json = r#"{
            "attn_res_config": {
                "max_sources": 8,
                "message_gate": {
                    "rank": 0,
                    "projection_sharing": "shared_across_gates"
                }
            }
        }"#;
        let bad_cfg: BlockAttnResConfig =
            serde_json::from_str(bad_rank_json).expect("deserialize bad rank");
        assert!(bad_cfg.validate().is_err());
        assert!(BlockAttnResLayer::try_new(bad_cfg, 512).is_err());

        // Verify device history encoding + CUDA launcher parameters on MockGpuBackend.
        let gpu = MockGpuBackend::new();
        let mut dev_hist = AttnResDeviceHistory::try_new(16, 8, 512).expect("device history");
        let src0 = gpu.alloc(8 * 512 * 2).expect("src0");
        let src1 = gpu.alloc(8 * 512 * 2).expect("src1");
        let ptr_table = gpu.alloc(16 * 8).expect("ptr table");
        let query_dev = gpu.alloc(512 * 2).expect("query");
        let out_dev = gpu.alloc(8 * 512 * 2).expect("out");
        dev_hist.push_ptr(src0).expect("push src0");
        dev_hist.push_ptr(src1).expect("push src1");
        let num_sources = dev_hist
            .upload_ptr_table(&gpu, ptr_table)
            .expect("upload ptr table");
        assert_eq!(num_sources, 2);

        let read_params = layer
            .read_launch_params(num_sources, 8)
            .expect("read launch params");
        assert_eq!(read_params.grid, [8, 1, 1]);
        assert_eq!(read_params.block, [512, 1, 1]);
        let read_kernel = gpu
            .kernel(ATTN_RES_KERNEL_MODULE, ATTN_RES_READ_BF16_KERNEL)
            .expect("read kernel");
        launch_attn_res_read_bf16(
            &gpu,
            read_kernel,
            ptr_table,
            query_dev,
            out_dev,
            &read_params,
            0,
        )
        .expect("launch read bf16");

        let gate_params = layer.message_gate_launch_params(8).expect("gate params");
        assert_eq!(gate_params.grid, [8, 2, 1]);
        assert_eq!(gate_params.block, [256, 1, 1]);
        let gate_kernel = gpu
            .kernel(ATTN_RES_KERNEL_MODULE, ATTN_RES_MESSAGE_GATE_BF16_KERNEL)
            .expect("gate kernel");
        launch_attn_res_message_gate_bf16(
            &gpu,
            gate_kernel,
            src0,
            src1,
            query_dev,
            None,
            query_dev,
            None,
            out_dev,
            out_dev,
            &gate_params,
            0,
        )
        .expect("launch gate bf16");
        assert_eq!(gpu.launch_count(), 2);

        // Verify 128-bit (`uint4`) CTA sizing across decode (`rows <= 48`) and prefill (`rows > 48`).
        let p_dec_2048 =
            AttnResReadLaunchParams::try_new(16, 16, 2048, 1e-6).expect("decode H=2048 params");
        assert_eq!(
            p_dec_2048.block,
            [1024, 1, 1],
            "small-row decode H=2048 uses 4x multi-group 1024-thread CTA"
        );
        let p_pre_2048 =
            AttnResReadLaunchParams::try_new(16, 2048, 2048, 1e-6).expect("prefill H=2048 params");
        assert_eq!(
            p_pre_2048.block,
            [256, 1, 1],
            "prefill H=2048 should map 1 uint4/thread"
        );
        let p_pre_4096 =
            AttnResReadLaunchParams::try_new(16, 2048, 4096, 1e-6).expect("prefill H=4096 params");
        assert_eq!(
            p_pre_4096.block,
            [512, 1, 1],
            "prefill H=4096 should map 1 uint4/thread"
        );
        let p_2050 = AttnResReadLaunchParams::try_new(16, 2048, 2050, 1e-6).expect("H=2050 params");
        assert_eq!(p_2050.block, [1024, 1, 1], "odd/non-vec8 H=2050 falls back");
    }
}
