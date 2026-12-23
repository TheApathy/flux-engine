// SPDX-License-Identifier: AGPL-3.0-only

//! Safe GPU runtime driver for 3-stage Anytime-BF16 (`DyadicSeriesBf16`) weights.
//!
//! Uploads [`DyadicSeriesGpuTileLayout`] planes to device memory and dispatches all four
//! zero-spill kernels in `kernels/gb10/common/dyadic_bf16_gemv.cu`:
//! - `dyadic_bf16_stage0_gemv_fp32`: Stage 0 (`exp_tANS + 3-bit sm0`, `~5.5–5.8 bpw`) GEMV with
//!   optional row-major `[N, K]` exponent cache write on `m == 0`.
//! - `dyadic_bf16_stage1_refine_fp32`: zero-`tANS` Stage 1 (`+2.00 bpw` `m1`) residual refinement
//!   accumulating `(w1 - w0) * A` into `Y_inout` (`r = 1/4` geometric contraction).
//! - `dyadic_bf16_stage2_exact_fp32`: zero-`tANS` Stage 2 (`+3.00 bpw` `m2`) exact refinement
//!   accumulating `(w2 - w1) * A` into `Y_inout` (bit-exact across all `65,536` BF16 patterns).
//! - `dyadic_bf16_reconstruct_exact`: bit-exact row-major `[N, K]` BF16 reconstruction, also
//!   plugged directly into [`LosslessPrefillScratch::stage_dyadic_bf16`] for Tensor Core prefill.

use std::borrow::Cow;
use std::mem::size_of;

use anyhow::{Context, Result, ensure};
use atlas_quant::proof_codecs::{DyadicSeriesBf16Matrix, DyadicSeriesGpuTileLayout};
use atlas_quant::tans::{TANS_TABLE_SIZE, TANS_TAIL_PAD_BYTES, TANS_WARP_LANES};
use atlas_quant::tans_bf16::{TANS_BF16_TILE_K, TANS_BF16_TILE_ROWS};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use crate::weight_map::DenseWeight;
use crate::weight_map::tans_prefill_bridge::LosslessPrefillScratch;
pub use crate::weight_map::tans_prefill_bridge::{
    DYADIC_BF16_KERNEL_MODULE, DYADIC_BF16_RECONSTRUCT_KERNEL,
};

/// Stage 0 `Dyadic-BF16` GEMV kernel (`exp_tANS + sm0_packed`, FP32 output, optional `exp_cache`).
pub const DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL: &str = "dyadic_bf16_stage0_gemv_fp32";
/// Stage 1 zero-`tANS` `Dyadic-BF16` refinement kernel (`m1_packed` delta accumulated into FP32 `Y_inout`).
pub const DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL: &str = "dyadic_bf16_stage1_refine_fp32";
/// Stage 2 zero-`tANS` `Dyadic-BF16` exact refinement kernel (`m2_packed` delta accumulated into FP32 `Y_inout`).
pub const DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL: &str = "dyadic_bf16_stage2_exact_fp32";

const DYADIC_TILE_ROWS_U32: u32 = TANS_BF16_TILE_ROWS as u32;
const DYADIC_TILE_K_U32: u32 = TANS_BF16_TILE_K as u32;
const STAGE0_WARPS_PER_BLOCK: u32 = 8;
const STAGE0_BLOCK_THREADS: u32 = 256;
const REFINE_WARPS_PER_BLOCK: u32 = 8;
const REFINE_BLOCK_THREADS: u32 = 256;
const RECON_WARPS_PER_BLOCK: u32 = 8;
const RECON_BLOCK_THREADS: u32 = 256;
const CUDA_MAX_GRID_Y: usize = 65_535;
const EXP_BLOB_UPLOAD_ALIGN: usize = 16;
const BF16_BYTES: usize = 2;
const F32_BYTES: usize = 4;

/// Progressive precision tier for 3-stage Anytime-BF16 (`DyadicSeriesBf16`) GPU evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DyadicDecodeStage {
    /// Stage 0 (`exp_tANS + 3-bit sm0`, `~5.5–5.8 bpw`, max relative error `<= 1/8 |w|`).
    Stage0Fast5p75Bpw,
    /// Stage 0 + Stage 1 (`+2.00 bpw` `m1`, geometric contraction `r = 1/4`, max relative error `<= 1/32 |w|`).
    Stage1Refined7p75Bpw,
    /// Stage 0 + Stage 1 + Stage 2 (`+3.00 bpw` `m2`, bit-exact across all `65,536` BF16 patterns).
    ExactBf16,
}

/// Resolved CUDA kernel handles for `kernels/gb10/common/dyadic_bf16_gemv.cu`.
#[derive(Debug, Clone, Copy)]
pub struct DyadicBf16Kernels {
    /// `dyadic_bf16_gemv::dyadic_bf16_stage0_gemv_fp32`
    pub stage0_gemv_fp32: KernelHandle,
    /// `dyadic_bf16_gemv::dyadic_bf16_stage1_refine_fp32`
    pub stage1_refine_fp32: KernelHandle,
    /// `dyadic_bf16_gemv::dyadic_bf16_stage2_exact_fp32`
    pub stage2_exact_fp32: KernelHandle,
    /// `dyadic_bf16_gemv::dyadic_bf16_reconstruct_exact`
    pub reconstruct_exact: KernelHandle,
}

impl PartialEq for DyadicBf16Kernels {
    fn eq(&self, other: &Self) -> bool {
        self.stage0_gemv_fp32.0 == other.stage0_gemv_fp32.0
            && self.stage1_refine_fp32.0 == other.stage1_refine_fp32.0
            && self.stage2_exact_fp32.0 == other.stage2_exact_fp32.0
            && self.reconstruct_exact.0 == other.reconstruct_exact.0
    }
}

impl Eq for DyadicBf16Kernels {}

impl DyadicBf16Kernels {
    /// Resolve all four `Dyadic-BF16` kernels strictly, failing closed if any symbol is missing.
    ///
    /// # Errors
    /// Returns an error if the backend cannot resolve any of the four symbols in
    /// [`DYADIC_BF16_KERNEL_MODULE`].
    pub fn resolve(gpu: &dyn GpuBackend) -> Result<Self> {
        let stage0_gemv_fp32 = gpu
            .kernel(
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL,
            )
            .with_context(|| {
                format!(
                    "resolving {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL}"
                )
            })?;
        let stage1_refine_fp32 = gpu
            .kernel(
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL,
            )
            .with_context(|| {
                format!(
                    "resolving {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL}"
                )
            })?;
        let stage2_exact_fp32 = gpu
            .kernel(
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL,
            )
            .with_context(|| {
                format!(
                    "resolving {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL}"
                )
            })?;
        let reconstruct_exact = gpu
            .kernel(DYADIC_BF16_KERNEL_MODULE, DYADIC_BF16_RECONSTRUCT_KERNEL)
            .with_context(|| {
                format!("resolving {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_RECONSTRUCT_KERNEL}")
            })?;
        ensure!(
            stage0_gemv_fp32.0 != 0
                && stage1_refine_fp32.0 != 0
                && stage2_exact_fp32.0 != 0
                && reconstruct_exact.0 != 0,
            "backend returned null KernelHandle(0) for {DYADIC_BF16_KERNEL_MODULE}"
        );
        Ok(Self {
            stage0_gemv_fp32,
            stage1_refine_fp32,
            stage2_exact_fp32,
            reconstruct_exact,
        })
    }

    /// Resolve available `Dyadic-BF16` kernels via `try_kernel`, leaving absent symbols at `KernelHandle(0)`.
    #[must_use]
    pub fn try_resolve(gpu: &dyn GpuBackend) -> Self {
        Self {
            stage0_gemv_fp32: crate::layers::try_kernel(
                gpu,
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL,
            ),
            stage1_refine_fp32: crate::layers::try_kernel(
                gpu,
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL,
            ),
            stage2_exact_fp32: crate::layers::try_kernel(
                gpu,
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL,
            ),
            reconstruct_exact: crate::layers::try_kernel(
                gpu,
                DYADIC_BF16_KERNEL_MODULE,
                DYADIC_BF16_RECONSTRUCT_KERNEL,
            ),
        }
    }

    /// True when all four kernel handles are non-zero.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.stage0_gemv_fp32.0 != 0
            && self.stage1_refine_fp32.0 != 0
            && self.stage2_exact_fp32.0 != 0
            && self.reconstruct_exact.0 != 0
    }
}

fn validate_dyadic_dims(rows: usize, cols: usize) -> Result<(u32, u32, usize, usize)> {
    ensure!(
        rows > 0 && cols >= TANS_WARP_LANES && cols.is_multiple_of(TANS_WARP_LANES),
        "invalid Dyadic-BF16 dimensions [N={rows}, K={cols}]: requires N >= 1, K >= {TANS_WARP_LANES}, and K % {TANS_WARP_LANES} == 0"
    );
    let n_u32 = u32::try_from(rows).context("Dyadic-BF16 rows exceeds u32")?;
    let k_u32 = u32::try_from(cols).context("Dyadic-BF16 cols exceeds u32")?;
    let elems = rows
        .checked_mul(cols)
        .context("Dyadic-BF16 element count rows * cols overflows usize")?;
    let raw_bf16_bytes = elems
        .checked_mul(BF16_BYTES)
        .context("Dyadic-BF16 raw byte size overflows usize")?;
    Ok((n_u32, k_u32, elems, raw_bf16_bytes))
}

fn validate_dyadic_layout(layout: &DyadicSeriesGpuTileLayout) -> Result<(u32, u32, usize, usize)> {
    let (n_u32, k_u32, elems, raw_bf16_bytes) = validate_dyadic_dims(layout.rows, layout.cols)?;
    atlas_quant::tans_bf16::validate_tans_table(&layout.tans_table)
        .map_err(|err| anyhow::anyhow!("corrupt Dyadic-BF16 tANS decode table: {err}"))?;

    let expected_3b = (elems / 8)
        .checked_mul(3)
        .context("Dyadic-BF16 3-bit plane byte size overflow")?;
    let expected_2b = elems / 4;

    ensure!(
        layout.sm0_packed.len() == expected_3b,
        "Dyadic-BF16 sm0_packed length mismatch: expected {expected_3b}, got {}",
        layout.sm0_packed.len()
    );
    ensure!(
        layout.m1_packed.len() == expected_2b,
        "Dyadic-BF16 m1_packed length mismatch: expected {expected_2b}, got {}",
        layout.m1_packed.len()
    );
    ensure!(
        layout.m2_packed.len() == expected_3b,
        "Dyadic-BF16 m2_packed length mismatch: expected {expected_3b}, got {}",
        layout.m2_packed.len()
    );
    ensure!(
        layout.exp_blob.len() >= TANS_TAIL_PAD_BYTES,
        "Dyadic-BF16 exp_blob shorter than mandatory {TANS_TAIL_PAD_BYTES}-byte tail pad ({} bytes)",
        layout.exp_blob.len()
    );

    let num_row_tiles = layout.rows.div_ceil(TANS_BF16_TILE_ROWS);
    let num_k_tiles = layout.cols.div_ceil(TANS_BF16_TILE_K);
    let expected_offsets = num_row_tiles
        .checked_mul(num_k_tiles)
        .and_then(|t| t.checked_add(1))
        .context("Dyadic-BF16 tile_offsets count overflow")?;
    ensure!(
        layout.tile_offsets.len() == expected_offsets,
        "Dyadic-BF16 tile_offsets length mismatch: expected {expected_offsets}, got {}",
        layout.tile_offsets.len()
    );
    ensure!(
        layout.tile_offsets[0] == 0,
        "Dyadic-BF16 tile_offsets[0] must be 0, got {}",
        layout.tile_offsets[0]
    );

    let payload_limit = (layout.exp_blob.len() - TANS_TAIL_PAD_BYTES) as u64;
    let mut prev = 0u64;
    for (idx, &off) in layout.tile_offsets.iter().enumerate() {
        ensure!(
            off >= prev && off <= payload_limit,
            "Dyadic-BF16 tile_offsets[{idx}]={off} invalid (prev={prev}, payload_limit={payload_limit})"
        );
        prev = off;
    }

    let max_nb = super::tans_lossless::tans_table_max_nb(&layout.tans_table);
    for rt in 0..num_row_tiles {
        let r_len = (layout.rows - rt * TANS_BF16_TILE_ROWS).min(TANS_BF16_TILE_ROWS);
        for kt in 0..num_k_tiles {
            let tile_idx = rt * num_k_tiles + kt;
            let start = usize::try_from(layout.tile_offsets[tile_idx])
                .context("Dyadic-BF16 tile start offset exceeds usize")?;
            let end = usize::try_from(layout.tile_offsets[tile_idx + 1])
                .context("Dyadic-BF16 tile end offset exceeds usize")?;
            let k_len = (layout.cols - kt * TANS_BF16_TILE_K).min(TANS_BF16_TILE_K);
            let lane_len = r_len * (k_len / TANS_WARP_LANES);
            super::tans_lossless::validate_tans_warp_tile_header_and_bounds(
                &layout.exp_blob[start..end],
                &layout.tans_table,
                max_nb,
                lane_len,
                TANS_TAIL_PAD_BYTES,
                "Dyadic-BF16",
                tile_idx,
            )?;
        }
    }

    Ok((n_u32, k_u32, elems, raw_bf16_bytes))
}

/// Device-resident 3-stage Anytime-BF16 (`DyadicSeriesBf16`) weight matrix (`[rows, cols]`).
///
/// Owns six GPU allocations matching [`DyadicSeriesGpuTileLayout`] and the exact wire layout of
/// `kernels/gb10/common/dyadic_bf16_gemv.cu`:
/// - Stage 0 planes: `sm0_packed`, `exp_blob`, `tile_offsets`, `decode_table` (`~5.5–5.8 bpw`)
/// - Stage 1 plane: `m1_packed` (`+2.00 bpw`, zero `tANS`)
/// - Stage 2 plane: `m2_packed` (`+3.00 bpw`, zero `tANS`, bit-exact BF16)
#[derive(Debug, PartialEq, Eq)]
pub struct DyadicBf16GpuWeight {
    /// Device pointer to row-major `[rows, cols]` 3-bit `(sign << 2) | m0` slab (`(cols / 8) * 3` B/row).
    pub sm0_packed: DevicePtr,
    /// Device pointer to row-major `[rows, cols]` 2-bit `m1` slab (`cols / 4` B/row).
    pub m1_packed: DevicePtr,
    /// Device pointer to row-major `[rows, cols]` 3-bit `m2` slab (`(cols / 8) * 3` B/row).
    pub m2_packed: DevicePtr,
    /// Device pointer to 16-byte-aligned concatenated `(4, 2048)` 32-lane `tANS` exponent tiles + tail pad.
    pub exp_blob: DevicePtr,
    /// Device pointer to `[num_row_tiles * num_k_tiles + 1]` `u64` byte offsets into `exp_blob`.
    pub tile_offsets: DevicePtr,
    /// Device pointer to `[2048]` `u32` (`8192` bytes) SMEM `tANS` decode LUT.
    pub decode_table: DevicePtr,
    /// Output row count (`N >= 1`).
    pub rows: usize,
    /// Input column count (`K >= 32`, `K % 32 == 0`).
    pub cols: usize,
    /// Uploaded (16-byte-aligned, zero-padded) byte length of `exp_blob` on device.
    pub exp_blob_len: usize,
    /// Stage 0 GPU byte footprint (`sm0_packed + exp_blob + tile_offsets + decode_table`).
    pub stage0_bytes: usize,
    /// Stage 1 GPU byte footprint (`m1_packed`).
    pub stage1_bytes: usize,
    /// Stage 2 GPU byte footprint (`m2_packed`).
    pub stage2_bytes: usize,
    /// Total GPU bytes allocated across all six device buffers.
    pub total_gpu_bytes: usize,
    /// Equivalent uncompressed row-major BF16 byte footprint (`rows * cols * 2`).
    pub raw_bf16_bytes: usize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DyadicBf16GpuWeight>();
};

impl DyadicBf16GpuWeight {
    /// Validate and upload a GPU-tiled [`DyadicSeriesGpuTileLayout`] to device memory.
    ///
    /// Rolls back and frees every already-allocated GPU buffer if any allocation or H2D copy fails.
    ///
    /// # Errors
    /// Fails closed if `layout` violates dimension, Kraft table, or offset invariants, or if any
    /// GPU allocation or H2D copy fails.
    pub fn upload_from_layout(
        gpu: &dyn GpuBackend,
        layout: &DyadicSeriesGpuTileLayout,
    ) -> Result<Self> {
        let (_n_u32, _k_u32, _elems, raw_bf16_bytes) = validate_dyadic_layout(layout)?;

        let lut_bytes_len = TANS_TABLE_SIZE * size_of::<u32>();
        let mut lut_bytes = Vec::with_capacity(lut_bytes_len);
        for &entry in &layout.tans_table {
            lut_bytes.extend_from_slice(&entry.to_le_bytes());
        }

        let offsets_bytes_len = layout
            .tile_offsets
            .len()
            .checked_mul(size_of::<u64>())
            .context("Dyadic-BF16 tile_offsets byte size overflow")?;
        let mut offset_bytes = Vec::with_capacity(offsets_bytes_len);
        for &off in &layout.tile_offsets {
            offset_bytes.extend_from_slice(&off.to_le_bytes());
        }

        let padded_exp_len = layout
            .exp_blob
            .len()
            .checked_next_multiple_of(EXP_BLOB_UPLOAD_ALIGN)
            .context("Dyadic-BF16 padded exp_blob length overflow")?;
        let exp_upload: Cow<'_, [u8]> = if padded_exp_len == layout.exp_blob.len() {
            Cow::Borrowed(&layout.exp_blob)
        } else {
            let mut padded = Vec::with_capacity(padded_exp_len);
            padded.extend_from_slice(&layout.exp_blob);
            padded.resize(padded_exp_len, 0);
            Cow::Owned(padded)
        };

        let stage0_bytes = layout
            .sm0_packed
            .len()
            .checked_add(padded_exp_len)
            .and_then(|b| b.checked_add(offsets_bytes_len))
            .and_then(|b| b.checked_add(lut_bytes_len))
            .context("Dyadic-BF16 stage0 byte count overflow")?;
        let stage1_bytes = layout.m1_packed.len();
        let stage2_bytes = layout.m2_packed.len();
        let total_gpu_bytes = stage0_bytes
            .checked_add(stage1_bytes)
            .and_then(|b| b.checked_add(stage2_bytes))
            .context("Dyadic-BF16 total GPU byte count overflow")?;

        let mut allocated: Vec<DevicePtr> = Vec::with_capacity(6);
        let alloc_copy =
            |allocated: &mut Vec<DevicePtr>, bytes: &[u8], label: &str| -> Result<DevicePtr> {
                let ptr = gpu.alloc(bytes.len()).with_context(|| {
                    format!(
                        "allocating GPU buffer for Dyadic-BF16 {label} ({} bytes)",
                        bytes.len()
                    )
                })?;
                ensure!(
                    !ptr.is_null(),
                    "GPU alloc returned NULL for Dyadic-BF16 {label} ({} bytes)",
                    bytes.len()
                );
                allocated.push(ptr);
                gpu.copy_h2d(bytes, ptr).with_context(|| {
                    format!("uploading Dyadic-BF16 {label} ({} bytes)", bytes.len())
                })?;
                Ok(ptr)
            };

        let uploaded: Result<(
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
        )> = (|| {
            let exp_blob = alloc_copy(&mut allocated, &exp_upload, "exp_blob")?;
            let tile_offsets = alloc_copy(&mut allocated, &offset_bytes, "tile_offsets")?;
            let sm0_packed = alloc_copy(&mut allocated, &layout.sm0_packed, "sm0_packed")?;
            let m1_packed = alloc_copy(&mut allocated, &layout.m1_packed, "m1_packed")?;
            let m2_packed = alloc_copy(&mut allocated, &layout.m2_packed, "m2_packed")?;
            let decode_table = alloc_copy(&mut allocated, &lut_bytes, "decode_table")?;
            Ok((
                sm0_packed,
                m1_packed,
                m2_packed,
                exp_blob,
                tile_offsets,
                decode_table,
            ))
        })();

        let (sm0_packed, m1_packed, m2_packed, exp_blob, tile_offsets, decode_table) =
            match uploaded {
                Ok(ptrs) => ptrs,
                Err(err) => {
                    for ptr in allocated.into_iter().rev() {
                        let _ = gpu.free(ptr);
                    }
                    return Err(err);
                }
            };

        Ok(Self {
            sm0_packed,
            m1_packed,
            m2_packed,
            exp_blob,
            tile_offsets,
            decode_table,
            rows: layout.rows,
            cols: layout.cols,
            exp_blob_len: padded_exp_len,
            stage0_bytes,
            stage1_bytes,
            stage2_bytes,
            total_gpu_bytes,
            raw_bf16_bytes,
        })
    }

    /// Export a [`DyadicSeriesBf16Matrix`] into `(4, 2048)` warp-tiled GPU layout and upload it.
    ///
    /// # Errors
    /// Fails closed if GPU tile export fails (e.g., `cols % 32 != 0`) or GPU upload fails.
    pub fn upload_from_matrix(
        gpu: &dyn GpuBackend,
        matrix: &DyadicSeriesBf16Matrix,
    ) -> Result<Self> {
        let layout = matrix.to_gpu_tile_layout().map_err(|err| {
            anyhow::anyhow!(
                "Dyadic-BF16 GPU tile export failed for [{}, {}]: {err}",
                matrix.rows(),
                matrix.cols()
            )
        })?;
        Self::upload_from_layout(gpu, &layout)
    }

    /// Encode host row-major `[rows, cols]` BF16 bit patterns into 3-stage `Dyadic-BF16` and upload.
    ///
    /// # Errors
    /// Fails closed on invalid dimensions (`rows == 0`, `cols < 32`, `cols % 32 != 0`), length
    /// mismatch, codec error, or GPU upload error.
    pub fn upload_from_bf16_host(
        gpu: &dyn GpuBackend,
        bf16_bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let (_n_u32, _k_u32, elems, _raw_bytes) = validate_dyadic_dims(rows, cols)?;
        ensure!(
            bf16_bits.len() == elems,
            "Dyadic-BF16 bf16_bits length mismatch: expected {elems}, got {}",
            bf16_bits.len()
        );
        let matrix = DyadicSeriesBf16Matrix::encode_bf16(bf16_bits, rows, cols).map_err(|err| {
            anyhow::anyhow!("Dyadic-BF16 encoding failed for [{rows}, {cols}]: {err}")
        })?;
        Self::upload_from_matrix(gpu, &matrix)
    }

    /// Download a device-resident row-major `[rows, cols]` BF16 matrix, encode it into 3-stage
    /// `Dyadic-BF16`, and upload the compact GPU planes.
    ///
    /// The caller retains ownership of `src` and may free it after this call succeeds.
    ///
    /// # Errors
    /// Fails closed if `src` is NULL, dimensions are invalid, D2H copy fails, encoding fails, or
    /// GPU upload fails.
    pub fn upload_from_bf16_device(
        gpu: &dyn GpuBackend,
        src: DevicePtr,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        ensure!(
            !src.is_null(),
            "Dyadic-BF16 source BF16 device pointer is NULL for [{rows}, {cols}]"
        );
        let (_n_u32, _k_u32, _elems, raw_bf16_bytes) = validate_dyadic_dims(rows, cols)?;
        let mut raw_bytes = vec![0u8; raw_bf16_bytes];
        gpu.copy_d2h(src, &mut raw_bytes).with_context(|| {
            format!(
                "downloading BF16 weight [{rows}, {cols}] ({raw_bf16_bytes} bytes) for Dyadic-BF16"
            )
        })?;
        let bf16_bits: Vec<u16> = raw_bytes
            .chunks_exact(BF16_BYTES)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        drop(raw_bytes);
        Self::upload_from_bf16_host(gpu, &bf16_bits, rows, cols)
    }

    /// Stage 0 GPU storage rate in bits per weight (`stage0_bytes * 8.0 / (rows * cols)`).
    #[must_use]
    pub fn stage0_bpw(&self) -> f64 {
        let total_weights = self.rows.saturating_mul(self.cols);
        if total_weights == 0 {
            return 0.0;
        }
        (self.stage0_bytes as f64 * 8.0) / (total_weights as f64)
    }

    /// Cumulative Stage 0 + Stage 1 GPU storage rate in bits per weight.
    #[must_use]
    pub fn stage1_cum_bpw(&self) -> f64 {
        let total_weights = self.rows.saturating_mul(self.cols);
        if total_weights == 0 {
            return 0.0;
        }
        let bytes = self.stage0_bytes.saturating_add(self.stage1_bytes);
        (bytes as f64 * 8.0) / (total_weights as f64)
    }

    /// Total lossless Stage 0 + Stage 1 + Stage 2 GPU storage rate in bits per weight.
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total_weights = self.rows.saturating_mul(self.cols);
        if total_weights == 0 {
            return 0.0;
        }
        (self.total_gpu_bytes as f64 * 8.0) / (total_weights as f64)
    }

    /// GPU bytes saved relative to uncompressed row-major BF16 (`raw_bf16_bytes - total_gpu_bytes`).
    #[must_use]
    pub fn saved_bytes(&self) -> usize {
        self.raw_bf16_bytes.saturating_sub(self.total_gpu_bytes)
    }

    /// Exact byte size required for a row-major `[rows, cols]` `u8` exponent cache buffer passed to
    /// Stage 0 when chaining Stage 1 / Stage 2 refinements.
    ///
    /// # Errors
    /// Fails closed if `rows == 0`, `cols == 0`, or `rows * cols` overflows `usize`.
    pub fn required_exp_cache_bytes(&self) -> Result<usize> {
        let (_n_u32, _k_u32, elems, _raw_bytes) = validate_dyadic_dims(self.rows, self.cols)?;
        Ok(elems)
    }

    /// Launch `dyadic_bf16_stage0_gemv_fp32` for single-token decode (`M = 1`):
    /// `output_fp32[0, n] = sum_k w0(n, k) * input[0, k]`.
    ///
    /// When `out_exp_cache` is `Some(ptr)`, writes decoded row-major `[rows, cols]` exponent bytes
    /// so Stage 1 / Stage 2 execute with zero `tANS` decoding.
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions are invalid, or the
    /// kernel launch fails.
    pub fn gemv_stage0_fp32(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output_fp32: DevicePtr,
        out_exp_cache: Option<DevicePtr>,
        stream: u64,
    ) -> Result<()> {
        self.gemv_stage0_fp32_batched(gpu, kernel, input, output_fp32, out_exp_cache, 1, stream)
    }

    /// Launch `dyadic_bf16_stage0_gemv_fp32` for `m` activation rows (`[m, cols]` BF16 -> `[m, rows]` FP32),
    /// chunking by `65_535` rows if `m` exceeds CUDA's `gridDim.y` limit.
    ///
    /// When `out_exp_cache` is `Some(ptr)`, only the first strip (`row_offset == 0`, `m == 0`)
    /// writes the decoded `[rows, cols]` exponent cache; subsequent strips pass `NULL`.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any required pointer is NULL,
    /// `out_exp_cache` is `Some(DevicePtr::NULL)`, dimensions are invalid, or any launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact CUDA launch arguments for dyadic_bf16_stage0_gemv_fp32"
    )]
    pub fn gemv_stage0_fp32_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output_fp32: DevicePtr,
        out_exp_cache: Option<DevicePtr>,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL} called with null KernelHandle(0)"
        );
        ensure!(
            m > 0,
            "{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL} batch size M must be > 0"
        );
        ensure!(
            !input.is_null() && input.0.is_multiple_of(16),
            "{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL} input pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !output_fp32.is_null() && output_fp32.0.is_multiple_of(F32_BYTES as u64),
            "{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL} output pointer must be non-null and 4-byte aligned"
        );
        if let Some(cache_ptr) = out_exp_cache {
            ensure!(
                !cache_ptr.is_null() && cache_ptr.0.is_multiple_of(8),
                "{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL} out_exp_cache must be non-null and 8-byte aligned; pass None to omit caching"
            );
        }
        let (n_u32, k_u32) = self.validate_device_state()?;

        let num_row_tiles = n_u32.div_ceil(DYADIC_TILE_ROWS_U32);
        let grid_x = num_row_tiles.div_ceil(STAGE0_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .cols
            .checked_mul(BF16_BYTES)
            .context("dyadic_bf16_stage0_gemv_fp32 input row stride overflow")?;
        let out_row_bytes = self
            .rows
            .checked_mul(F32_BYTES)
            .context("dyadic_bf16_stage0_gemv_fp32 output row stride overflow")?;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(CUDA_MAX_GRID_Y);
            let chunk_m_u32 =
                u32::try_from(chunk_m).context("dyadic_bf16_stage0_gemv_fp32 chunk M overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("dyadic_bf16_stage0_gemv_fp32 input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("dyadic_bf16_stage0_gemv_fp32 output strip byte offset overflow")?;
            let strip_exp_cache = if row_offset == 0 {
                out_exp_cache.unwrap_or(DevicePtr::NULL)
            } else {
                DevicePtr::NULL
            };

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, chunk_m_u32, 1])
                .block([STAGE0_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(self.sm0_packed)
                .arg_ptr(self.exp_blob)
                .arg_ptr(self.tile_offsets)
                .arg_ptr(self.decode_table)
                .arg_ptr(strip_exp_cache)
                .arg_ptr(output_fp32.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }

    /// Launch `dyadic_bf16_stage1_refine_fp32` for single-token decode (`M = 1`), accumulating
    /// `sum_k (w1 - w0) * input[0, k]` into `y_inout_fp32` with zero `tANS` decoding.
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions are invalid, or the
    /// kernel launch fails.
    pub fn refine_stage1_fp32(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        exp_cache: DevicePtr,
        y_inout_fp32: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.refine_stage1_fp32_batched(gpu, kernel, input, exp_cache, y_inout_fp32, 1, stream)
    }

    /// Launch `dyadic_bf16_stage1_refine_fp32` for `m` activation rows (`[m, cols]` BF16,
    /// accumulating into `[m, rows]` FP32 `y_inout_fp32`), chunking by `65_535` rows if needed.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL, dimensions are
    /// invalid, or any kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact CUDA launch arguments for dyadic_bf16_stage1_refine_fp32"
    )]
    pub fn refine_stage1_fp32_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        exp_cache: DevicePtr,
        y_inout_fp32: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL} called with null KernelHandle(0)"
        );
        ensure!(
            m > 0,
            "{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL} batch size M must be > 0"
        );
        ensure!(
            !input.is_null() && input.0.is_multiple_of(16),
            "{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL} input pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !exp_cache.is_null() && exp_cache.0.is_multiple_of(8),
            "{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL} exp_cache pointer must be non-null and 8-byte aligned"
        );
        ensure!(
            !y_inout_fp32.is_null() && y_inout_fp32.0.is_multiple_of(F32_BYTES as u64),
            "{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL} y_inout pointer must be non-null and 4-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;

        let grid_x = n_u32.div_ceil(REFINE_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .cols
            .checked_mul(BF16_BYTES)
            .context("dyadic_bf16_stage1_refine_fp32 input row stride overflow")?;
        let out_row_bytes = self
            .rows
            .checked_mul(F32_BYTES)
            .context("dyadic_bf16_stage1_refine_fp32 output row stride overflow")?;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(CUDA_MAX_GRID_Y);
            let chunk_m_u32 = u32::try_from(chunk_m)
                .context("dyadic_bf16_stage1_refine_fp32 chunk M overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("dyadic_bf16_stage1_refine_fp32 input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("dyadic_bf16_stage1_refine_fp32 output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, chunk_m_u32, 1])
                .block([REFINE_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(exp_cache)
                .arg_ptr(self.sm0_packed)
                .arg_ptr(self.m1_packed)
                .arg_ptr(y_inout_fp32.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }

    /// Launch `dyadic_bf16_stage2_exact_fp32` for single-token decode (`M = 1`), accumulating
    /// `sum_k (w2 - w1) * input[0, k]` into `y_inout_fp32` with zero `tANS` decoding.
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions are invalid, or the
    /// kernel launch fails.
    pub fn refine_stage2_exact_fp32(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        exp_cache: DevicePtr,
        y_inout_fp32: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.refine_stage2_exact_fp32_batched(
            gpu,
            kernel,
            input,
            exp_cache,
            y_inout_fp32,
            1,
            stream,
        )
    }

    /// Launch `dyadic_bf16_stage2_exact_fp32` for `m` activation rows (`[m, cols]` BF16,
    /// accumulating into `[m, rows]` FP32 `y_inout_fp32`), chunking by `65_535` rows if needed.
    ///
    /// Passes `self.m1_packed` so the kernel's SWAR `exp == 0xFF` branch remains exact on `±Inf`
    /// and `NaN` bit patterns while skipping `m1_packed` global loads on all finite chunks.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL, dimensions are
    /// invalid, or any kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact CUDA launch arguments for dyadic_bf16_stage2_exact_fp32"
    )]
    pub fn refine_stage2_exact_fp32_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        exp_cache: DevicePtr,
        y_inout_fp32: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL} called with null KernelHandle(0)"
        );
        ensure!(
            m > 0,
            "{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL} batch size M must be > 0"
        );
        ensure!(
            !input.is_null() && input.0.is_multiple_of(16),
            "{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL} input pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !exp_cache.is_null() && exp_cache.0.is_multiple_of(8),
            "{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL} exp_cache pointer must be non-null and 8-byte aligned"
        );
        ensure!(
            !y_inout_fp32.is_null() && y_inout_fp32.0.is_multiple_of(F32_BYTES as u64),
            "{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL} y_inout pointer must be non-null and 4-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;

        let grid_x = n_u32.div_ceil(REFINE_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .cols
            .checked_mul(BF16_BYTES)
            .context("dyadic_bf16_stage2_exact_fp32 input row stride overflow")?;
        let out_row_bytes = self
            .rows
            .checked_mul(F32_BYTES)
            .context("dyadic_bf16_stage2_exact_fp32 output row stride overflow")?;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(CUDA_MAX_GRID_Y);
            let chunk_m_u32 =
                u32::try_from(chunk_m).context("dyadic_bf16_stage2_exact_fp32 chunk M overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("dyadic_bf16_stage2_exact_fp32 input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("dyadic_bf16_stage2_exact_fp32 output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, chunk_m_u32, 1])
                .block([REFINE_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(exp_cache)
                .arg_ptr(self.sm0_packed)
                .arg_ptr(self.m1_packed)
                .arg_ptr(self.m2_packed)
                .arg_ptr(y_inout_fp32.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }

    /// Evaluate the `Dyadic-BF16` GEMV up to the requested progressive [`DyadicDecodeStage`].
    ///
    /// - [`DyadicDecodeStage::Stage0Fast5p75Bpw`]: launches Stage 0 only (`exp_cache` optional).
    /// - [`DyadicDecodeStage::Stage1Refined7p75Bpw`]: requires `exp_cache: Some(ptr)` and chains
    ///   Stage 0 -> Stage 1 (`r = 1/4` refinement) on the same stream.
    /// - [`DyadicDecodeStage::ExactBf16`]: requires `exp_cache: Some(ptr)` and chains Stage 0 ->
    ///   Stage 1 -> Stage 2 exact on the same stream.
    ///
    /// Validates all required kernel handles and pointers **before** enqueuing Stage 0 so failures
    /// never leave partial writes in `output_fp32`.
    ///
    /// # Errors
    /// Fails closed if any required kernel handle is `0`, `exp_cache` is missing or NULL for
    /// Stage 1 / Exact, any pointer or dimension is invalid, or any launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "staged progressive dispatch takes backend, kernel bundle, stage, I/O buffers, batch, and stream"
    )]
    pub fn gemv_fp32_to_stage(
        &self,
        gpu: &dyn GpuBackend,
        kernels: &DyadicBf16Kernels,
        stage: DyadicDecodeStage,
        input: DevicePtr,
        output_fp32: DevicePtr,
        exp_cache: Option<DevicePtr>,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernels.stage0_gemv_fp32.0 != 0,
            "Dyadic-BF16 {stage:?} requires {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL}"
        );
        match stage {
            DyadicDecodeStage::Stage0Fast5p75Bpw => self.gemv_stage0_fp32_batched(
                gpu,
                kernels.stage0_gemv_fp32,
                input,
                output_fp32,
                exp_cache,
                m,
                stream,
            ),
            DyadicDecodeStage::Stage1Refined7p75Bpw => {
                ensure!(
                    kernels.stage1_refine_fp32.0 != 0,
                    "Dyadic-BF16 Stage1Refined7p75Bpw requires {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL}"
                );
                let cache_ptr = exp_cache.ok_or_else(|| {
                    anyhow::anyhow!(
                        "Dyadic-BF16 Stage1Refined7p75Bpw requires a non-null [N, K] exp_cache buffer"
                    )
                })?;
                ensure!(
                    !cache_ptr.is_null(),
                    "Dyadic-BF16 Stage1Refined7p75Bpw exp_cache pointer is NULL"
                );
                self.gemv_stage0_fp32_batched(
                    gpu,
                    kernels.stage0_gemv_fp32,
                    input,
                    output_fp32,
                    Some(cache_ptr),
                    m,
                    stream,
                )?;
                self.refine_stage1_fp32_batched(
                    gpu,
                    kernels.stage1_refine_fp32,
                    input,
                    cache_ptr,
                    output_fp32,
                    m,
                    stream,
                )
            }
            DyadicDecodeStage::ExactBf16 => {
                ensure!(
                    kernels.stage1_refine_fp32.0 != 0,
                    "Dyadic-BF16 ExactBf16 requires {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL}"
                );
                ensure!(
                    kernels.stage2_exact_fp32.0 != 0,
                    "Dyadic-BF16 ExactBf16 requires {DYADIC_BF16_KERNEL_MODULE}::{DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL}"
                );
                let cache_ptr = exp_cache.ok_or_else(|| {
                    anyhow::anyhow!(
                        "Dyadic-BF16 ExactBf16 requires a non-null [N, K] exp_cache buffer"
                    )
                })?;
                ensure!(
                    !cache_ptr.is_null(),
                    "Dyadic-BF16 ExactBf16 exp_cache pointer is NULL"
                );
                self.gemv_stage0_fp32_batched(
                    gpu,
                    kernels.stage0_gemv_fp32,
                    input,
                    output_fp32,
                    Some(cache_ptr),
                    m,
                    stream,
                )?;
                self.refine_stage1_fp32_batched(
                    gpu,
                    kernels.stage1_refine_fp32,
                    input,
                    cache_ptr,
                    output_fp32,
                    m,
                    stream,
                )?;
                self.refine_stage2_exact_fp32_batched(
                    gpu,
                    kernels.stage2_exact_fp32,
                    input,
                    cache_ptr,
                    output_fp32,
                    m,
                    stream,
                )
            }
        }
    }

    /// Launch `dyadic_bf16_reconstruct_exact` to materialize bit-exact row-major `[rows, cols]`
    /// BF16 weights into a caller-owned device buffer `out_bf16`.
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions or grid bounds are
    /// invalid, or the kernel launch fails.
    pub fn reconstruct_exact_bf16(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        out_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "{DYADIC_BF16_RECONSTRUCT_KERNEL} called with null KernelHandle(0)"
        );
        ensure!(
            !out_bf16.is_null() && out_bf16.0.is_multiple_of(16),
            "{DYADIC_BF16_RECONSTRUCT_KERNEL} output pointer must be non-null and 16-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;
        let num_row_tiles = n_u32.div_ceil(DYADIC_TILE_ROWS_U32);
        let num_k_tiles = k_u32.div_ceil(DYADIC_TILE_K_U32);
        ensure!(
            (num_k_tiles as usize) <= CUDA_MAX_GRID_Y,
            "{DYADIC_BF16_RECONSTRUCT_KERNEL} num_k_tiles={num_k_tiles} exceeds CUDA gridDim.y limit {CUDA_MAX_GRID_Y}"
        );
        let grid_x = num_row_tiles.div_ceil(RECON_WARPS_PER_BLOCK);

        KernelLaunch::new(gpu, kernel)
            .grid([grid_x, num_k_tiles, 1])
            .block([RECON_BLOCK_THREADS, 1, 1])
            .arg_ptr(self.sm0_packed)
            .arg_ptr(self.m1_packed)
            .arg_ptr(self.m2_packed)
            .arg_ptr(self.exp_blob)
            .arg_ptr(self.tile_offsets)
            .arg_ptr(self.decode_table)
            .arg_ptr(out_bf16)
            .arg_u32(n_u32)
            .arg_u32(k_u32)
            .launch(stream)
    }

    /// Reconstruct this `Dyadic-BF16` matrix into a shared [`LosslessPrefillScratch`] slab as
    /// bit-exact row-major `[rows, cols]` BF16 for immediate Tensor Core prefill GEMM.
    ///
    /// Delegates directly to [`LosslessPrefillScratch::stage_dyadic_bf16`] so ABI and capacity
    /// checks have a single source of truth.
    ///
    /// # Errors
    /// Fails closed if internal device state is invalid or [`LosslessPrefillScratch::stage_dyadic_bf16`]
    /// rejects the call (missing kernel, undersized slab, NULL pointers, or launch failure).
    pub fn stage_exact_bf16_into(
        &self,
        gpu: &dyn GpuBackend,
        scratch: &LosslessPrefillScratch,
        stream: u64,
    ) -> Result<DenseWeight> {
        let (n_u32, k_u32) = self.validate_device_state()?;
        scratch.stage_dyadic_bf16(
            gpu,
            self.sm0_packed,
            self.m1_packed,
            self.m2_packed,
            self.exp_blob,
            self.tile_offsets,
            self.decode_table,
            n_u32,
            k_u32,
            stream,
        )
    }

    /// Free all six GPU buffers owned by this weight in reverse allocation order.
    ///
    /// Attempts to free every non-null buffer even if an earlier free returns an error, returning
    /// the first error encountered.
    ///
    /// # Errors
    /// Returns the first error reported by `gpu.free`.
    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for ptr in [
            self.decode_table,
            self.m2_packed,
            self.m1_packed,
            self.sm0_packed,
            self.tile_offsets,
            self.exp_blob,
        ] {
            if !ptr.is_null()
                && let Err(err) = gpu.free(ptr)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn validate_device_state(&self) -> Result<(u32, u32)> {
        let (n_u32, k_u32, _elems, _raw_bytes) = validate_dyadic_dims(self.rows, self.cols)?;
        ensure!(
            !self.sm0_packed.is_null(),
            "Dyadic-BF16 sm0_packed pointer is NULL"
        );
        ensure!(
            !self.m1_packed.is_null(),
            "Dyadic-BF16 m1_packed pointer is NULL"
        );
        ensure!(
            !self.m2_packed.is_null(),
            "Dyadic-BF16 m2_packed pointer is NULL"
        );
        ensure!(
            !self.exp_blob.is_null() && self.exp_blob.0.is_multiple_of(4),
            "Dyadic-BF16 exp_blob pointer must be non-null and 4-byte aligned"
        );
        ensure!(
            !self.tile_offsets.is_null() && self.tile_offsets.0.is_multiple_of(8),
            "Dyadic-BF16 tile_offsets pointer must be non-null and 8-byte aligned"
        );
        ensure!(
            !self.decode_table.is_null() && self.decode_table.0.is_multiple_of(4),
            "Dyadic-BF16 decode_table pointer must be non-null and 4-byte aligned"
        );
        Ok((n_u32, k_u32))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use anyhow::bail;
    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecordedArg {
        Buffer(DevicePtr),
        Bytes(Vec<u8>),
    }

    #[derive(Debug, Clone)]
    struct RecordedLaunch {
        module: String,
        func_name: String,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: u64,
        args: Vec<RecordedArg>,
    }

    struct RecordingGpu {
        inner: MockGpuBackend,
        kernel_ids: Mutex<HashMap<(String, String), u64>>,
        kernel_names: Mutex<HashMap<u64, (String, String)>>,
        next_kernel: AtomicU64,
        launches: Mutex<Vec<RecordedLaunch>>,
        missing_kernels: Mutex<HashSet<(String, String)>>,
        fail_alloc_on: Option<usize>,
        fail_h2d_on: Option<usize>,
        alloc_calls: AtomicUsize,
        h2d_calls: AtomicUsize,
    }

    impl RecordingGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                kernel_ids: Mutex::new(HashMap::new()),
                kernel_names: Mutex::new(HashMap::new()),
                next_kernel: AtomicU64::new(300),
                launches: Mutex::new(Vec::new()),
                missing_kernels: Mutex::new(HashSet::new()),
                fail_alloc_on: None,
                fail_h2d_on: None,
                alloc_calls: AtomicUsize::new(0),
                h2d_calls: AtomicUsize::new(0),
            }
        }

        fn failing_alloc_on(step: usize) -> Self {
            let mut gpu = Self::new();
            gpu.fail_alloc_on = Some(step);
            gpu
        }

        fn failing_h2d_on(step: usize) -> Self {
            let mut gpu = Self::new();
            gpu.fail_h2d_on = Some(step);
            gpu
        }

        fn hide_kernel(&self, module: &str, func: &str) {
            self.missing_kernels
                .lock()
                .expect("missing_kernels lock")
                .insert((module.to_owned(), func.to_owned()));
        }

        fn take_launches(&self) -> Vec<RecordedLaunch> {
            std::mem::take(&mut *self.launches.lock().expect("launches lock"))
        }
    }

    impl GpuBackend for RecordingGpu {
        fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
            let n = self.alloc_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_alloc_on == Some(n) {
                bail!("injected alloc failure on call #{n} ({bytes} bytes)");
            }
            self.inner.alloc(bytes)
        }
        fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
            self.inner.alloc_managed(bytes)
        }
        fn free(&self, ptr: DevicePtr) -> Result<()> {
            self.inner.free(ptr)
        }
        fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
            let n = self.h2d_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_h2d_on == Some(n) {
                bail!(
                    "injected copy_h2d failure on call #{n} ({} bytes)",
                    src.len()
                );
            }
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
            params: &mut [*mut c_void],
        ) -> Result<()> {
            self.inner
                .launch(func, grid, block, shared_mem, stream, params)
        }
        fn launch_typed(
            &self,
            func: KernelHandle,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
            stream: u64,
            args: &[KernelArg<'_>],
        ) -> Result<()> {
            let (module, func_name) = self
                .kernel_names
                .lock()
                .expect("kernel_names lock")
                .get(&func.0)
                .cloned()
                .unwrap_or_else(|| ("unknown".to_owned(), "unknown".to_owned()));
            let recorded_args = args
                .iter()
                .map(|arg| match arg {
                    KernelArg::Buffer(ptr) => RecordedArg::Buffer(*ptr),
                    KernelArg::Bytes(bytes) => RecordedArg::Bytes(bytes.to_vec()),
                })
                .collect();
            self.launches
                .lock()
                .expect("launches lock")
                .push(RecordedLaunch {
                    module,
                    func_name,
                    grid,
                    block,
                    shared_mem,
                    stream,
                    args: recorded_args,
                });
            self.inner
                .launch_typed(func, grid, block, shared_mem, stream, args)
        }
        fn synchronize(&self, stream: u64) -> Result<()> {
            self.inner.synchronize(stream)
        }
        fn default_stream(&self) -> u64 {
            self.inner.default_stream()
        }
        fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
            let key = (module.to_owned(), func_name.to_owned());
            if self
                .missing_kernels
                .lock()
                .expect("missing_kernels lock")
                .contains(&key)
            {
                bail!("mock missing kernel {module}::{func_name}");
            }
            let mut ids = self.kernel_ids.lock().expect("kernel_ids lock");
            let id = *ids.entry(key.clone()).or_insert_with(|| {
                let id = self.next_kernel.fetch_add(1, Ordering::Relaxed);
                self.kernel_names
                    .lock()
                    .expect("kernel_names lock")
                    .insert(id, key);
                id
            });
            Ok(KernelHandle(id))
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

    fn make_synthetic_bf16(seed: u64, len: usize) -> Vec<u16> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bucket = ((x >> 56) & 0x7) as u16;
            let exp: u16 = match bucket {
                0..=3 => 122,
                4..=5 => 123,
                6 => 121,
                _ => 124,
            };
            let sign = ((x >> 63) & 1) as u16;
            let mant = ((x >> 48) & 0x7F) as u16;
            out.push((sign << 15) | (exp << 7) | mant);
        }
        out
    }

    #[test]
    fn upload_tracks_exact_bytes_bpw_device_contents_and_frees_cleanly() {
        let gpu = RecordingGpu::new();
        let rows = 35usize;
        let cols = 2080usize;
        let bits = make_synthetic_bf16(0xD7AD_1C01, rows * cols);
        let matrix = DyadicSeriesBf16Matrix::encode_bf16(&bits, rows, cols).expect("encode");
        let layout = matrix.to_gpu_tile_layout().expect("gpu layout");

        let from_host = DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &bits, rows, cols)
            .expect("upload_from_bf16_host");
        let from_matrix =
            DyadicBf16GpuWeight::upload_from_matrix(&gpu, &matrix).expect("upload_from_matrix");

        // Also round-trip upload_from_bf16_device.
        let raw_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let raw_dev = gpu.alloc(raw_bytes.len()).expect("alloc raw");
        gpu.copy_h2d(&raw_bytes, raw_dev).expect("h2d raw");
        let from_dev = DyadicBf16GpuWeight::upload_from_bf16_device(&gpu, raw_dev, rows, cols)
            .expect("upload_from_bf16_device");
        gpu.free(raw_dev).expect("free raw");

        let expected_padded_exp = layout
            .exp_blob
            .len()
            .checked_next_multiple_of(EXP_BLOB_UPLOAD_ALIGN)
            .expect("aligned exp");
        let expected_stage0 = layout.sm0_packed.len()
            + expected_padded_exp
            + layout.tile_offsets.len() * size_of::<u64>()
            + TANS_TABLE_SIZE * size_of::<u32>();
        let expected_stage1 = rows * (cols / 4);
        let expected_stage2 = rows * (cols / 8) * 3;
        let expected_total = expected_stage0 + expected_stage1 + expected_stage2;

        for w in [&from_host, &from_matrix, &from_dev] {
            assert_eq!(w.rows, rows);
            assert_eq!(w.cols, cols);
            assert_eq!(w.exp_blob_len, expected_padded_exp);
            assert_eq!(w.stage0_bytes, expected_stage0);
            assert_eq!(w.stage1_bytes, expected_stage1);
            assert_eq!(w.stage2_bytes, expected_stage2);
            assert_eq!(w.total_gpu_bytes, expected_total);
            assert_eq!(w.raw_bf16_bytes, rows * cols * 2);
            assert_eq!(
                w.required_exp_cache_bytes().expect("exp cache bytes"),
                rows * cols
            );
            assert!((w.stage1_cum_bpw() - (w.stage0_bpw() + 2.0)).abs() < 1e-9);
            assert!((w.effective_bpw() - (w.stage1_cum_bpw() + 3.0)).abs() < 1e-9);
            assert!(
                w.effective_bpw() < 13.0,
                "expected significant compression, got {:.2} bpw",
                w.effective_bpw()
            );
            assert_eq!(w.saved_bytes(), (rows * cols * 2) - expected_total);

            assert_eq!(
                gpu.inner.read_alloc(w.sm0_packed).expect("sm0"),
                layout.sm0_packed
            );
            assert_eq!(
                gpu.inner.read_alloc(w.m1_packed).expect("m1"),
                layout.m1_packed
            );
            assert_eq!(
                gpu.inner.read_alloc(w.m2_packed).expect("m2"),
                layout.m2_packed
            );
            let dev_exp = gpu.inner.read_alloc(w.exp_blob).expect("exp_blob");
            assert_eq!(dev_exp.len(), expected_padded_exp);
            assert_eq!(
                &dev_exp[..layout.exp_blob.len()],
                layout.exp_blob.as_slice()
            );
            assert!(dev_exp[layout.exp_blob.len()..].iter().all(|&b| b == 0));
        }

        // 3 uploaded weights * 6 buffers each = 18 live allocations.
        assert_eq!(gpu.inner.alloc_count(), 18);
        from_host.free(&gpu).expect("free from_host");
        from_matrix.free(&gpu).expect("free from_matrix");
        from_dev.free(&gpu).expect("free from_dev");
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);
    }

    #[test]
    fn upload_rolls_back_all_prior_buffers_on_alloc_or_h2d_failure() {
        let bits = make_synthetic_bf16(0xB00B_0001, 12 * 64);
        let matrix = DyadicSeriesBf16Matrix::encode_bf16(&bits, 12, 64).expect("encode");
        let layout = matrix.to_gpu_tile_layout().expect("layout");

        for fail_step in 1..=6 {
            let gpu = RecordingGpu::failing_alloc_on(fail_step);
            assert!(
                DyadicBf16GpuWeight::upload_from_layout(&gpu, &layout).is_err(),
                "expected alloc failure on buffer #{fail_step}"
            );
            assert_eq!(
                gpu.inner.alloc_count(),
                0,
                "leaked GPU buffer after alloc failure on step #{fail_step}"
            );
            assert_eq!(gpu.inner.invalid_free_count(), 0);
        }

        for fail_step in 1..=6 {
            let gpu = RecordingGpu::failing_h2d_on(fail_step);
            assert!(
                DyadicBf16GpuWeight::upload_from_layout(&gpu, &layout).is_err(),
                "expected copy_h2d failure on buffer #{fail_step}"
            );
            assert_eq!(
                gpu.inner.alloc_count(),
                0,
                "leaked GPU buffer after copy_h2d failure on step #{fail_step}"
            );
            assert_eq!(gpu.inner.invalid_free_count(), 0);
        }
    }

    #[test]
    fn all_four_kernels_staged_dispatch_and_prefill_scratch_verify_exact_abi() {
        let gpu = RecordingGpu::new();
        // N = 35, K = 2080:
        //   num_row_tiles = ceil(35 / 4) = 9
        //   stage0 / reconstruct grid.x = ceil(9 / 8) = 2
        //   stage1 / stage2 grid.x = ceil(35 / 8) = 5
        //   reconstruct num_k_tiles = ceil(2080 / 2048) = 2
        let rows = 35usize;
        let cols = 2080usize;
        let bits = make_synthetic_bf16(0xCAFE_1234, rows * cols);
        let weight = DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &bits, rows, cols)
            .expect("upload dyadic");
        let kernels = DyadicBf16Kernels::resolve(&gpu).expect("resolve kernels");
        assert!(kernels.is_complete());

        let input = gpu.alloc(3 * cols * BF16_BYTES).expect("input");
        let out_fp32 = gpu.alloc(3 * rows * F32_BYTES).expect("out_fp32");
        let exp_cache = gpu
            .alloc(weight.required_exp_cache_bytes().expect("exp bytes"))
            .expect("exp_cache");
        let out_bf16 = gpu.alloc(rows * cols * BF16_BYTES).expect("out_bf16");

        // 1. Stage 0 standalone (no exp_cache, M = 3).
        weight
            .gemv_fp32_to_stage(
                &gpu,
                &kernels,
                DyadicDecodeStage::Stage0Fast5p75Bpw,
                input,
                out_fp32,
                None,
                3,
                11,
            )
            .expect("stage0");

        // 2. Stage 1 refined (Stage 0 + Stage 1, M = 2).
        weight
            .gemv_fp32_to_stage(
                &gpu,
                &kernels,
                DyadicDecodeStage::Stage1Refined7p75Bpw,
                input,
                out_fp32,
                Some(exp_cache),
                2,
                12,
            )
            .expect("stage1");

        // 3. Exact BF16 (Stage 0 + Stage 1 + Stage 2, M = 1).
        weight
            .gemv_fp32_to_stage(
                &gpu,
                &kernels,
                DyadicDecodeStage::ExactBf16,
                input,
                out_fp32,
                Some(exp_cache),
                1,
                13,
            )
            .expect("exact");

        // 4. Direct reconstruct_exact_bf16 into caller buffer.
        weight
            .reconstruct_exact_bf16(&gpu, kernels.reconstruct_exact, out_bf16, 14)
            .expect("reconstruct_exact_bf16");

        // 5. Prefill bridge via LosslessPrefillScratch::stage_dyadic_bf16.
        let scratch =
            LosslessPrefillScratch::for_max_bf16_shape(&gpu, rows, cols).expect("scratch");
        let staged = weight
            .stage_exact_bf16_into(&gpu, &scratch, 15)
            .expect("stage_exact_bf16_into");
        assert_eq!(staged.weight, scratch.scratch_ptr());

        let launches = gpu.take_launches();
        // 1 (stage0) + 2 (stage1) + 3 (exact) + 1 (reconstruct) + 1 (scratch stage) = 8 launches.
        assert_eq!(launches.len(), 8);

        let n_le = (rows as u32).to_le_bytes().to_vec();
        let k_le = (cols as u32).to_le_bytes().to_vec();

        // Launch 0: stage0 standalone (M=3, exp_cache=NULL)
        assert_eq!(launches[0].module, DYADIC_BF16_KERNEL_MODULE);
        assert_eq!(launches[0].func_name, DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL);
        assert_eq!(launches[0].grid, [2, 3, 1]);
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].shared_mem, 0);
        assert_eq!(launches[0].stream, 11);
        assert_eq!(
            launches[0].args,
            vec![
                RecordedArg::Buffer(input),
                RecordedArg::Buffer(weight.sm0_packed),
                RecordedArg::Buffer(weight.exp_blob),
                RecordedArg::Buffer(weight.tile_offsets),
                RecordedArg::Buffer(weight.decode_table),
                RecordedArg::Buffer(DevicePtr::NULL),
                RecordedArg::Buffer(out_fp32),
                RecordedArg::Bytes(3u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(n_le.clone()),
                RecordedArg::Bytes(k_le.clone()),
            ]
        );

        // Launch 1..2: Stage 1 refined (M=2, Stage 0 writes exp_cache, Stage 1 refines)
        assert_eq!(launches[1].func_name, DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL);
        assert_eq!(launches[1].grid, [2, 2, 1]);
        assert_eq!(launches[1].args[5], RecordedArg::Buffer(exp_cache));
        assert_eq!(launches[1].stream, 12);

        assert_eq!(launches[2].module, DYADIC_BF16_KERNEL_MODULE);
        assert_eq!(launches[2].func_name, DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL);
        assert_eq!(launches[2].grid, [5, 2, 1]);
        assert_eq!(launches[2].block, [256, 1, 1]);
        assert_eq!(launches[2].shared_mem, 0);
        assert_eq!(launches[2].stream, 12);
        assert_eq!(
            launches[2].args,
            vec![
                RecordedArg::Buffer(input),
                RecordedArg::Buffer(exp_cache),
                RecordedArg::Buffer(weight.sm0_packed),
                RecordedArg::Buffer(weight.m1_packed),
                RecordedArg::Buffer(out_fp32),
                RecordedArg::Bytes(2u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(n_le.clone()),
                RecordedArg::Bytes(k_le.clone()),
            ]
        );

        // Launch 3..5: Exact BF16 (M=1, Stage 0 -> Stage 1 -> Stage 2 exact)
        assert_eq!(launches[3].func_name, DYADIC_BF16_STAGE0_GEMV_FP32_KERNEL);
        assert_eq!(launches[4].func_name, DYADIC_BF16_STAGE1_REFINE_FP32_KERNEL);
        assert_eq!(launches[5].module, DYADIC_BF16_KERNEL_MODULE);
        assert_eq!(launches[5].func_name, DYADIC_BF16_STAGE2_EXACT_FP32_KERNEL);
        assert_eq!(launches[5].grid, [5, 1, 1]);
        assert_eq!(launches[5].block, [256, 1, 1]);
        assert_eq!(launches[5].shared_mem, 0);
        assert_eq!(launches[5].stream, 13);
        assert_eq!(
            launches[5].args,
            vec![
                RecordedArg::Buffer(input),
                RecordedArg::Buffer(exp_cache),
                RecordedArg::Buffer(weight.sm0_packed),
                RecordedArg::Buffer(weight.m1_packed),
                RecordedArg::Buffer(weight.m2_packed),
                RecordedArg::Buffer(out_fp32),
                RecordedArg::Bytes(1u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes(n_le.clone()),
                RecordedArg::Bytes(k_le.clone()),
            ]
        );

        // Launch 6: Direct reconstruct_exact_bf16
        assert_eq!(launches[6].module, DYADIC_BF16_KERNEL_MODULE);
        assert_eq!(launches[6].func_name, DYADIC_BF16_RECONSTRUCT_KERNEL);
        assert_eq!(launches[6].grid, [2, 2, 1]);
        assert_eq!(launches[6].block, [256, 1, 1]);
        assert_eq!(launches[6].shared_mem, 0);
        assert_eq!(launches[6].stream, 14);
        assert_eq!(
            launches[6].args,
            vec![
                RecordedArg::Buffer(weight.sm0_packed),
                RecordedArg::Buffer(weight.m1_packed),
                RecordedArg::Buffer(weight.m2_packed),
                RecordedArg::Buffer(weight.exp_blob),
                RecordedArg::Buffer(weight.tile_offsets),
                RecordedArg::Buffer(weight.decode_table),
                RecordedArg::Buffer(out_bf16),
                RecordedArg::Bytes(n_le.clone()),
                RecordedArg::Bytes(k_le.clone()),
            ]
        );

        // Launch 7: LosslessPrefillScratch::stage_dyadic_bf16
        assert_eq!(launches[7].module, DYADIC_BF16_KERNEL_MODULE);
        assert_eq!(launches[7].func_name, DYADIC_BF16_RECONSTRUCT_KERNEL);
        assert_eq!(launches[7].grid, [2, 2, 1]);
        assert_eq!(launches[7].block, [256, 1, 1]);
        assert_eq!(launches[7].stream, 15);
        assert_eq!(
            launches[7].args[6],
            RecordedArg::Buffer(scratch.scratch_ptr())
        );

        // 6. Verify strip chunking for M > 65_535 writes exp_cache ONLY on strip 0.
        weight
            .gemv_stage0_fp32_batched(
                &gpu,
                kernels.stage0_gemv_fp32,
                input,
                out_fp32,
                Some(exp_cache),
                CUDA_MAX_GRID_Y + 2,
                16,
            )
            .expect("chunked stage0");
        let chunk_launches = gpu.take_launches();
        assert_eq!(chunk_launches.len(), 2);
        assert_eq!(chunk_launches[0].grid, [2, CUDA_MAX_GRID_Y as u32, 1]);
        assert_eq!(chunk_launches[0].args[5], RecordedArg::Buffer(exp_cache));
        assert_eq!(chunk_launches[1].grid, [2, 2, 1]);
        assert_eq!(
            chunk_launches[1].args[0],
            RecordedArg::Buffer(input.offset(CUDA_MAX_GRID_Y * cols * BF16_BYTES))
        );
        assert_eq!(
            chunk_launches[1].args[5],
            RecordedArg::Buffer(DevicePtr::NULL)
        );
        assert_eq!(
            chunk_launches[1].args[6],
            RecordedArg::Buffer(out_fp32.offset(CUDA_MAX_GRID_Y * rows * F32_BYTES))
        );

        scratch.free(&gpu).expect("free scratch");
        weight.free(&gpu).expect("free weight");
        for ptr in [input, out_fp32, exp_cache, out_bf16] {
            gpu.free(ptr).expect("free io");
        }
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);
    }

    #[test]
    fn fail_closed_rejects_invalid_dims_null_ptrs_missing_kernels_and_undersized_scratch() {
        let gpu = RecordingGpu::new();

        // Invalid dimensions rejected before any GPU allocation.
        assert!(DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &[], 0, 32).is_err());
        assert!(DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &[0u16; 16], 1, 16).is_err());
        assert!(DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &[0u16; 48], 1, 48).is_err());
        assert!(DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &[0u16; 31], 1, 32).is_err());
        assert!(
            DyadicBf16GpuWeight::upload_from_bf16_device(&gpu, DevicePtr::NULL, 4, 32).is_err()
        );
        assert_eq!(gpu.inner.alloc_count(), 0);

        let bits = make_synthetic_bf16(0x9999, 8 * 64);
        let weight =
            DyadicBf16GpuWeight::upload_from_bf16_host(&gpu, &bits, 8, 64).expect("upload");
        let kernels = DyadicBf16Kernels::resolve(&gpu).expect("resolve");
        let input = gpu.alloc(64 * BF16_BYTES).expect("input");
        let out_fp32 = gpu.alloc(8 * F32_BYTES).expect("out_fp32");
        let exp_cache = gpu.alloc(8 * 64).expect("exp_cache");
        let out_bf16 = gpu.alloc(8 * 64 * BF16_BYTES).expect("out_bf16");

        // Null kernel handles, null I/O pointers, M=0, and missing exp_cache fail with 0 launches.
        assert!(
            weight
                .gemv_stage0_fp32(&gpu, KernelHandle(0), input, out_fp32, None, 0)
                .is_err()
        );
        assert!(
            weight
                .gemv_stage0_fp32_batched(
                    &gpu,
                    kernels.stage0_gemv_fp32,
                    input,
                    out_fp32,
                    None,
                    0,
                    0
                )
                .is_err()
        );
        assert!(
            weight
                .gemv_stage0_fp32(
                    &gpu,
                    kernels.stage0_gemv_fp32,
                    DevicePtr::NULL,
                    out_fp32,
                    None,
                    0
                )
                .is_err()
        );
        assert!(
            weight
                .gemv_stage0_fp32(
                    &gpu,
                    kernels.stage0_gemv_fp32,
                    input,
                    DevicePtr::NULL,
                    None,
                    0
                )
                .is_err()
        );
        assert!(
            weight
                .gemv_stage0_fp32(
                    &gpu,
                    kernels.stage0_gemv_fp32,
                    input,
                    out_fp32,
                    Some(DevicePtr::NULL),
                    0,
                )
                .is_err()
        );
        assert!(
            weight
                .refine_stage1_fp32(&gpu, KernelHandle(0), input, exp_cache, out_fp32, 0)
                .is_err()
        );
        assert!(
            weight
                .refine_stage1_fp32(
                    &gpu,
                    kernels.stage1_refine_fp32,
                    input,
                    DevicePtr::NULL,
                    out_fp32,
                    0,
                )
                .is_err()
        );
        assert!(
            weight
                .refine_stage2_exact_fp32(&gpu, KernelHandle(0), input, exp_cache, out_fp32, 0)
                .is_err()
        );
        assert!(
            weight
                .refine_stage2_exact_fp32(
                    &gpu,
                    kernels.stage2_exact_fp32,
                    input,
                    exp_cache,
                    DevicePtr::NULL,
                    0,
                )
                .is_err()
        );
        assert!(
            weight
                .reconstruct_exact_bf16(&gpu, KernelHandle(0), out_bf16, 0)
                .is_err()
        );
        assert!(
            weight
                .reconstruct_exact_bf16(&gpu, kernels.reconstruct_exact, DevicePtr::NULL, 0)
                .is_err()
        );

        // Stage 1 / Exact reject missing exp_cache or missing downstream kernel BEFORE launching Stage 0.
        assert!(
            weight
                .gemv_fp32_to_stage(
                    &gpu,
                    &kernels,
                    DyadicDecodeStage::Stage1Refined7p75Bpw,
                    input,
                    out_fp32,
                    None,
                    1,
                    0,
                )
                .is_err()
        );
        assert!(
            weight
                .gemv_fp32_to_stage(
                    &gpu,
                    &kernels,
                    DyadicDecodeStage::ExactBf16,
                    input,
                    out_fp32,
                    None,
                    1,
                    0,
                )
                .is_err()
        );
        let partial_kernels = DyadicBf16Kernels {
            stage2_exact_fp32: KernelHandle(0),
            ..kernels
        };
        assert!(!partial_kernels.is_complete());
        assert!(
            weight
                .gemv_fp32_to_stage(
                    &gpu,
                    &partial_kernels,
                    DyadicDecodeStage::ExactBf16,
                    input,
                    out_fp32,
                    Some(exp_cache),
                    1,
                    0,
                )
                .is_err()
        );

        // Undersized scratch fails closed with 0 launches.
        let tiny_scratch = LosslessPrefillScratch::new(&gpu, 8 * 64 * 2 - 1).expect("tiny scratch");
        assert!(
            weight
                .stage_exact_bf16_into(&gpu, &tiny_scratch, 0)
                .is_err()
        );
        tiny_scratch.free(&gpu).expect("free tiny");

        assert!(gpu.take_launches().is_empty());

        // Missing kernel symbols fail closed in DyadicBf16Kernels::resolve and stage_exact_bf16_into.
        let hidden_gpu = RecordingGpu::new();
        hidden_gpu.hide_kernel(DYADIC_BF16_KERNEL_MODULE, DYADIC_BF16_RECONSTRUCT_KERNEL);
        assert!(DyadicBf16Kernels::resolve(&hidden_gpu).is_err());
        let partial = DyadicBf16Kernels::try_resolve(&hidden_gpu);
        assert!(!partial.is_complete());
        assert_eq!(partial.reconstruct_exact.0, 0);
        assert_ne!(partial.stage0_gemv_fp32.0, 0);

        let h_weight =
            DyadicBf16GpuWeight::upload_from_bf16_host(&hidden_gpu, &bits, 8, 64).expect("h_w");
        let h_scratch =
            LosslessPrefillScratch::for_max_bf16_shape(&hidden_gpu, 8, 64).expect("h_scratch");
        assert!(
            h_weight
                .stage_exact_bf16_into(&hidden_gpu, &h_scratch, 0)
                .is_err()
        );
        assert!(hidden_gpu.take_launches().is_empty());
        h_scratch.free(&hidden_gpu).expect("free h_scratch");
        h_weight.free(&hidden_gpu).expect("free h_weight");
        assert_eq!(hidden_gpu.inner.alloc_count(), 0);

        weight.free(&gpu).expect("free weight");
        for ptr in [input, out_fp32, exp_cache, out_bf16] {
            gpu.free(ptr).expect("free io");
        }
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);
    }

    #[test]
    fn dyadic_rejects_crafted_tile_headers_and_misaligned_pointers() {
        let gpu = RecordingGpu::new();
        let bits = make_synthetic_bf16(0xD1AD, 4 * 2048);
        let valid = DyadicSeriesBf16Matrix::encode_bf16(&bits, 4, 2048)
            .expect("valid dyadic matrix")
            .to_gpu_tile_layout()
            .expect("valid dyadic layout");

        // 1. Tile shorter than 128-byte header (V8).
        let mut short_tile = valid.clone();
        short_tile.exp_blob = vec![0u8; 64 + TANS_TAIL_PAD_BYTES];
        short_tile.tile_offsets = vec![0, 64];
        assert!(
            DyadicBf16GpuWeight::upload_from_layout(&gpu, &short_tile).is_err(),
            "Dyadic tile shorter than 128B header must fail closed"
        );

        // 2. Out-of-bounds lane_offset=65535 (V8).
        let mut bad_off = valid.clone();
        bad_off.exp_blob[64 + 62..64 + 64].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(
            DyadicBf16GpuWeight::upload_from_layout(&gpu, &bad_off).is_err(),
            "Dyadic lane_offset=65535 must fail closed"
        );

        // 3. Adversarial lane-31 SMEM/tile overread (V8).
        let mut overread = valid.clone();
        let tile_end = overread.tile_offsets[1] as usize;
        let payload_len = u16::try_from(tile_end - 128).expect("payload_len u16");
        overread.exp_blob[64 + 62..64 + 64].copy_from_slice(&payload_len.to_le_bytes());
        assert!(
            DyadicBf16GpuWeight::upload_from_layout(&gpu, &overread).is_err(),
            "Dyadic adversarial lane-31 bitstream overrunning SMEM/tile limit must fail closed"
        );

        // 4. Misaligned input / exp_cache / output / out_bf16 pointers fail closed (V7).
        let w = DyadicBf16GpuWeight::upload_from_layout(&gpu, &valid).expect("upload valid dyadic");
        let kernels = DyadicBf16Kernels::resolve(&gpu).expect("resolve dyadic kernels");
        let input = gpu.alloc(2048 * BF16_BYTES + 16).expect("input");
        let out_fp32 = gpu.alloc(4 * F32_BYTES + 16).expect("out_fp32");
        let exp_cache = gpu.alloc(4 * 2048 + 16).expect("exp_cache");
        let out_bf16 = gpu.alloc(4 * 2048 * BF16_BYTES + 16).expect("out_bf16");

        assert!(
            w.gemv_stage0_fp32_batched(
                &gpu,
                kernels.stage0_gemv_fp32,
                input.offset(8),
                out_fp32,
                Some(exp_cache),
                1,
                0,
            )
            .is_err(),
            "unaligned uint4 input pointer on stage0 must fail closed"
        );
        assert!(
            w.gemv_stage0_fp32_batched(
                &gpu,
                kernels.stage0_gemv_fp32,
                input,
                out_fp32,
                Some(exp_cache.offset(4)),
                1,
                0,
            )
            .is_err(),
            "unaligned uint2 exp_cache pointer on stage0 must fail closed"
        );
        assert!(
            w.refine_stage1_fp32_batched(
                &gpu,
                kernels.stage1_refine_fp32,
                input,
                exp_cache,
                out_fp32.offset(2),
                1,
                0,
            )
            .is_err(),
            "unaligned fp32 output pointer on stage1 must fail closed"
        );
        assert!(
            w.reconstruct_exact_bf16(&gpu, kernels.reconstruct_exact, out_bf16.offset(8), 0)
                .is_err(),
            "unaligned uint4 out_bf16 pointer on reconstruct must fail closed"
        );
        assert!(gpu.take_launches().is_empty());

        w.free(&gpu).expect("free w");
        for ptr in [input, out_fp32, exp_cache, out_bf16] {
            gpu.free(ptr).expect("free io");
        }
    }
}
