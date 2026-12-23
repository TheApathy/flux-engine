// SPDX-License-Identifier: AGPL-3.0-only

//! Runtime lossless `tANS-BF16` GPU weight packing, `FLXL01` archive I/O, and fused `tans_bf16_gemv` dispatch.
//!
//! Opt-in via [`TANS_BF16_DENSE_ENV`] (`ATLAS_TANS_BF16_DENSE`, default OFF: zero
//! allocations, zero extra kernel launches, zero runtime overhead). Uploads
//! bit-exact [`TansBf16Matrix`] weights to GPU device memory, launches Flux's
//! `sm_121a` kernels (`tans_bf16_gemv::tans_bf16_gemv_bf16`,
//! `tans_bf16_gemv_fp32out`, `tans_bf16_dequant_bf16`), and reads/writes
//! SHA-256-authenticated `FLXL01` binary weight archives.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use atlas_quant::tans::{
    TANS_TABLE_SIZE, TANS_TAIL_PAD_BYTES, TANS_TILE_HEADER_BYTES, TANS_WARP_LANES, TansCodebook,
};
use atlas_quant::tans_bf16::{TANS_BF16_TILE_K, TANS_BF16_TILE_ROWS, TansBf16Matrix};
use atlas_quant::tans_fp8::{
    TANS_FP8_DEFAULT_SCALE_BLOCK, TANS_FP8_PAIR_VEC, TANS_FP8_RAW_TILE_FLAG,
    TANS_FP8_RAW_TILE_HEADER_BYTES, TANS_FP8_TAIL_PAD, TANS_FP8_TILE_K, TANS_FP8_TILE_ROWS,
    TANS_FP8_WARP_PAIRS, TansFp8Matrix,
};
use ring::digest::SHA256;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// Compiled CUDA module hosting the `tANS-BF16` kernels (`kernels/gb10/common/tans_bf16_gemv.cu`).
pub const TANS_BF16_KERNEL_MODULE: &str = "tans_bf16_gemv";
/// Fused `tANS-BF16` GEMV kernel with BF16 output and FP32 accumulation.
pub const TANS_BF16_GEMV_BF16_KERNEL: &str = "tans_bf16_gemv_bf16";
/// Weight-reusing `M_TILE=4` batched `tANS-BF16` GEMV kernel (BF16 output, exact `M=1` FP32 order).
pub const TANS_BF16_GEMV_BF16_MTILE4_KERNEL: &str = "tans_bf16_gemv_bf16_mtile4";
/// Fused dual `gate_proj + up_proj` `tANS-BF16` GEMV kernel (`blockIdx.z = 0/1`, `M_TILE=4` reuse).
pub const TANS_BF16_GEMV_DUAL_BF16_KERNEL: &str = "tans_bf16_gemv_dual_bf16";
/// Fused `silu(gate_out) * up_out` + `down_proj` `tANS-BF16` GEMV kernel (`M_TILE=4` reuse).
pub const TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL: &str = "tans_bf16_gemv_silu_input_bf16";
/// Fused `tANS-BF16` GEMV kernel with FP32 output and FP32 accumulation.
pub const TANS_BF16_GEMV_FP32OUT_KERNEL: &str = "tans_bf16_gemv_fp32out";
/// Bit-exact `tANS-BF16` -> row-major BF16 dequantization kernel.
pub const TANS_BF16_DEQUANT_KERNEL: &str = "tans_bf16_dequant_bf16";

/// Compiled CUDA module hosting the `tANS-FP8` kernels (`kernels/gb10/common/tans_fp8_gemv.cu`).
pub const TANS_FP8_KERNEL_MODULE: &str = "tans_fp8_gemv";
/// Fused `tANS-FP8` GEMV kernel with BF16 output and FP32 accumulation.
pub const TANS_FP8_GEMV_BF16_KERNEL: &str = "tans_fp8_gemv_bf16";
/// Fused `tANS-FP8` GEMV kernel with FP32 output and FP32 accumulation.
pub const TANS_FP8_GEMV_FP32OUT_KERNEL: &str = "tans_fp8_gemv_fp32out";
/// Bit-exact `tANS-FP8` -> row-major FP8 E4M3 dequantization kernel.
pub const TANS_FP8_DEQUANT_KERNEL: &str = "tans_fp8_dequant_fp8";

/// Environment variable enabling runtime `tANS-BF16` compression for dense BF16 weights.
pub const TANS_BF16_DENSE_ENV: &str = "ATLAS_TANS_BF16_DENSE";
/// Environment variable pointing to an optional pre-packed `FLXL01` lossless archive.
pub const TANS_BF16_PACK_ENV: &str = "ATLAS_TANS_BF16_PACK";
/// Environment variable enabling runtime `tANS-FP8` compression for FP8 E4M3 weights.
pub const TANS_FP8_WEIGHTS_ENV: &str = "ATLAS_TANS_FP8_WEIGHTS";

/// 8-byte magic header identifying a Flux Lossless (`FLXL01`) binary archive.
pub const FLXL_MAGIC: &[u8; 8] = b"FLXL01\0\0";
/// Binary format version for `FLXL01` archives.
pub const FLXL_VERSION: u32 = 1;
/// Hard upper bound on tensor entries admitted in a `FLXL01` archive.
pub const FLXL_MAX_TENSORS: usize = 65_536;
/// Hard upper bound on `FLXL01` directory/header bytes (`64 MiB`).
pub const FLXL_MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

const TANS_BF16_TILE_ROWS_U32: u32 = TANS_BF16_TILE_ROWS as u32;
const TANS_BF16_TILE_K_U32: u32 = TANS_BF16_TILE_K as u32;
const TANS_FP8_TILE_ROWS_U32: u32 = TANS_FP8_TILE_ROWS as u32;
const TANS_FP8_TILE_K_U32: u32 = TANS_FP8_TILE_K as u32;
const TANS_FP8_SCALE_BLOCK_U32: u32 = TANS_FP8_DEFAULT_SCALE_BLOCK as u32;
const GEMV_WARPS_PER_BLOCK: u32 = 2;
const GEMV_BLOCK_THREADS: u32 = 64;
/// Number of activation rows decoded per CTA in `tans_bf16_gemv_*_mtile4` / fused kernels.
const TANS_BF16_MTILE_ROWS: usize = 4;
const DEQUANT_WARPS_PER_BLOCK: u32 = 8;
const DEQUANT_BLOCK_THREADS: u32 = 256;
const CUDA_MAX_GRID_Y: usize = 65_535;
const EXP_BLOB_UPLOAD_ALIGN: usize = 16;
const BF16_BYTES: usize = 2;
const F32_BYTES: usize = 4;

const FLXL_PREAMBLE_BYTES: usize = 32;
const FLXL_PAYLOAD_ALIGN: usize = 16;
const FLXL_SHA256_BYTES: usize = 32;
const FLXL_MAX_NAME_BYTES: usize = 4096;
const FLXL_FIXED_ENTRY_BYTES: usize = 4 + 4 + 4 + 8 + 8 + FLXL_SHA256_BYTES;
const TANS_BF16_PAYLOAD_HEADER_BYTES: usize =
    TANS_TABLE_SIZE * size_of::<u32>() + 3 * size_of::<u64>();
const TANS_FP8_COUNTS_LEN: usize = 256;
const TANS_FP8_FLAG_HAS_BLOCK_SCALES: u32 = 1 << 0;
/// Fixed header bytes for canonical `FLXL01` `TensorCodecTag::TansFp8` payloads:
/// `counts[256] (u16 LE, 512 B) + flags (u32) + scale_block_n (u32) + scale_block_k (u32) +
/// reserved (u32) + num_tile_offsets (u64) + exp_blob_len (u64) + sm_bytes_len (u64) +
/// num_block_scales (u64)`.
const TANS_FP8_PAYLOAD_HEADER_BYTES: usize =
    TANS_FP8_COUNTS_LEN * size_of::<u16>() + 4 * size_of::<u32>() + 4 * size_of::<u64>();

/// Returns `true` when [`TANS_BF16_DENSE_ENV`] is set to `1`, `true`, or `yes` (case-insensitive).
///
/// Defaults to `false` so runtime `tANS-BF16` compression stays completely off unless opted in.
#[must_use]
pub fn tans_bf16_dense_enabled() -> bool {
    parse_env_bool(std::env::var(TANS_BF16_DENSE_ENV).ok().as_deref())
}

/// Returns `true` when [`TANS_FP8_WEIGHTS_ENV`] is set to `1`, `true`, or `yes` (case-insensitive).
///
/// Defaults to `false` so runtime `tANS-FP8` compression stays completely off unless opted in.
#[must_use]
pub fn tans_fp8_weights_enabled() -> bool {
    parse_env_bool(std::env::var(TANS_FP8_WEIGHTS_ENV).ok().as_deref())
}

fn parse_env_bool(raw: Option<&str>) -> bool {
    let Some(val) = raw else {
        return false;
    };
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

/// Reads [`TANS_BF16_PACK_ENV`] when set and non-empty.
///
/// Returns `Ok(None)` when unset or whitespace-only.
///
/// # Errors
/// Fails closed if the environment variable contains invalid UTF-8.
pub fn tans_bf16_pack_path() -> Result<Option<PathBuf>> {
    parse_env_pack_path(std::env::var_os(TANS_BF16_PACK_ENV))
}

fn parse_env_pack_path(raw: Option<OsString>) -> Result<Option<PathBuf>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let s = raw
        .into_string()
        .map_err(|_| anyhow::anyhow!("{TANS_BF16_PACK_ENV} contains invalid UTF-8"))?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(PathBuf::from(trimmed)))
}

fn validate_tans_bf16_dims(n: usize, k: usize) -> Result<(u32, u32, usize, usize)> {
    ensure!(
        n > 0 && k >= TANS_WARP_LANES && k.is_multiple_of(TANS_WARP_LANES),
        "invalid tANS-BF16 dimensions [N={n}, K={k}]: requires N >= 1, K >= {TANS_WARP_LANES}, and K % {TANS_WARP_LANES} == 0"
    );
    let n_u32 = u32::try_from(n).context("tANS-BF16 N exceeds u32")?;
    let k_u32 = u32::try_from(k).context("tANS-BF16 K exceeds u32")?;
    let elems = n
        .checked_mul(k)
        .context("tANS-BF16 element count N * K overflows usize")?;
    let raw_bf16_bytes = elems
        .checked_mul(BF16_BYTES)
        .context("tANS-BF16 raw byte size overflows usize")?;
    Ok((n_u32, k_u32, elems, raw_bf16_bytes))
}

fn validate_tans_table(table: &[u32; TANS_TABLE_SIZE]) -> Result<usize> {
    atlas_quant::tans_bf16::validate_tans_table(table)
        .map_err(|err| anyhow::anyhow!("corrupt tANS decode table: {err}"))?;
    Ok(tans_table_max_nb(table))
}

/// Maximum `nb` bit-width across all 2048 entries of a validated `tANS` decode table.
#[inline]
pub(crate) fn tans_table_max_nb(tans_table: &[u32; TANS_TABLE_SIZE]) -> usize {
    tans_table
        .iter()
        .map(|&e| usize::try_from((e >> 8) & 0xFF).unwrap_or(0))
        .max()
        .unwrap_or(0)
}

/// Read little-endian `u32` word `word_idx` from `tile_bytes` starting at byte offset `0`,
/// zero-padded past `tile_bytes.len()`. Used exclusively by the boundary-lane dry run, which
/// enforces that every consumed tANS bit stays strictly inside `[lane_offsets[lane], lane_end)`
/// (so zero-padding past `tile_bytes.len()` can never influence decoded states).
#[inline]
fn read_tile_word(tile_bytes: &[u8], word_idx: usize) -> u32 {
    let mut word = 0u32;
    let byte_base = word_idx * 4;
    for b in 0..4 {
        let pos = byte_base + b;
        if pos < tile_bytes.len() {
            word |= u32::from(tile_bytes[pos]) << (b * 8);
        }
    }
    word
}

/// Validate a 32-lane `tANS` warp tile header (`init_states[32]`, `lane_offsets[32]`) and prove
/// that decoding `lane_len` symbols per lane cannot read past either the tile's global window
/// (`tile_len + tail_pad_bytes`) or any staged SMEM copy (`copy_words = ((align + tile_len) >> 2) + 2`).
///
/// Uses an `O(1)` fast path per lane when worst-case `max_nb` bits fit unconditionally inside
/// the safe tile+pad read window for every `align_shift in 0..=3` (guarantees memory safety even
/// if a crafted non-encoder tile's early lane reads into a later lane's bytes within the same
/// tile; valid encoder output keeps every lane inside its own slice). For boundary lanes near
/// the end of the tile, runs a zero-allocation dry run enforcing that every consumed tANS bit
/// stays strictly inside `[lane_offsets[lane], lane_end)` (`<= payload_len`), which prevents
/// nonzero tail-pad or next-tile bytes from ever altering decoded states/refills on the GPU.
pub(crate) fn validate_tans_warp_tile_header_and_bounds(
    tile_bytes: &[u8],
    tans_table: &[u32; TANS_TABLE_SIZE],
    max_nb: usize,
    lane_len: usize,
    tail_pad_bytes: usize,
    label: &str,
    tile_idx: usize,
) -> Result<()> {
    ensure!(
        tile_bytes.len() >= TANS_TILE_HEADER_BYTES,
        "{label} tile[{tile_idx}] length {} < mandatory {TANS_TILE_HEADER_BYTES}-byte warp header",
        tile_bytes.len()
    );
    let payload_len = tile_bytes.len() - TANS_TILE_HEADER_BYTES;

    let mut init_states = [0u16; TANS_WARP_LANES];
    let mut lane_offsets = [0u16; TANS_WARP_LANES];
    for lane in 0..TANS_WARP_LANES {
        let init_st = u16::from_le_bytes([tile_bytes[lane * 2], tile_bytes[lane * 2 + 1]]);
        ensure!(
            usize::from(init_st) < TANS_TABLE_SIZE,
            "{label} tile[{tile_idx}] lane {lane} init_state={init_st} >= {TANS_TABLE_SIZE}"
        );
        init_states[lane] = init_st;

        let off_i = 64 + lane * 2;
        lane_offsets[lane] = u16::from_le_bytes([tile_bytes[off_i], tile_bytes[off_i + 1]]);
    }

    ensure!(
        lane_offsets[0] == 0,
        "{label} tile[{tile_idx}] lane_offsets[0]={} must be 0",
        lane_offsets[0]
    );
    let mut prev_off = 0usize;
    for (lane, &off_u16) in lane_offsets.iter().enumerate() {
        let off = usize::from(off_u16);
        ensure!(
            off >= prev_off && off <= payload_len,
            "{label} tile[{tile_idx}] lane_offsets[{lane}]={off} invalid (prev={prev_off}, payload_len={payload_len})"
        );
        prev_off = off;
    }

    // All CUDA tANS kernels stage `copy_words = ((align + tile_len) >> 2) + 2` words when staging
    // into SMEM (and require `tail_pad_bytes >= 8` in global `exp_blob`). Subtracting 3 bytes
    // guarantees the worst-case word bound holds uniformly for every `align_shift in 0..=3`.
    let safe_pad = tail_pad_bytes.min(8);
    let worst_lane_bytes = lane_len
        .saturating_mul(max_nb)
        .div_ceil(8)
        .saturating_add(8);
    let fast_limit_bytes = tile_bytes.len().saturating_add(safe_pad).saturating_sub(3);
    let dry_limit_words = (tile_bytes.len().saturating_add(safe_pad)) / 4;

    for lane in 0..TANS_WARP_LANES {
        let lane_off = usize::from(lane_offsets[lane]);
        let lane_start = TANS_TILE_HEADER_BYTES + lane_off;
        if lane_start.saturating_add(worst_lane_bytes) <= fast_limit_bytes {
            continue;
        }
        // Boundary lane: simulate exact tANS bit consumption and enforce that every consumed bit
        // stays strictly within `[lane_off, lane_end)` (never touching tail pad or next tile).
        let lane_end = if lane + 1 < TANS_WARP_LANES {
            usize::from(lane_offsets[lane + 1])
        } else {
            payload_len
        };
        let lane_budget_bits = (lane_end - lane_off) * 8;
        let widx = lane_start >> 2;
        ensure!(
            widx + 1 < dry_limit_words,
            "{label} tile[{tile_idx}] lane {lane} initial word load [{widx}..={}] exceeds dry_limit_words={dry_limit_words}",
            widx + 1
        );
        let mut cur_w = read_tile_word(tile_bytes, widx);
        let mut next_w = read_tile_word(tile_bytes, widx + 1);
        let mut word_idx = widx + 2;
        let mut bit_off = (lane_start & 3) << 3;
        let mut state = usize::from(init_states[lane]);
        let mut consumed_bits = 0usize;

        for step in 0..lane_len {
            let e = tans_table[state];
            let nb = ((e >> 8) & 0xFF) as usize;
            consumed_bits += nb;
            ensure!(
                consumed_bits <= lane_budget_bits,
                "{label} tile[{tile_idx}] lane {lane} step {step} consumed {consumed_bits} bits > lane slice budget {lane_budget_bits} bits"
            );
            let next_base = (e >> 16) as usize;
            let mask = (1u32 << nb) - 1u32;
            let combined = (u64::from(next_w) << 32) | u64::from(cur_w);
            let bits = ((combined >> bit_off) as u32) & mask;
            state = next_base + (bits as usize);
            ensure!(
                state < TANS_TABLE_SIZE,
                "{label} tile[{tile_idx}] lane {lane} step {step} transitioned to invalid state {state}"
            );
            bit_off += nb;
            if bit_off >= 32 {
                bit_off -= 32;
                cur_w = next_w;
                ensure!(
                    word_idx < dry_limit_words,
                    "{label} tile[{tile_idx}] lane {lane} step {step} bitstream overread word_idx={word_idx} >= dry_limit_words={dry_limit_words}"
                );
                next_w = read_tile_word(tile_bytes, word_idx);
                word_idx += 1;
            }
        }
    }

    Ok(())
}

fn validate_tans_matrix(matrix: &TansBf16Matrix) -> Result<(u32, u32, usize, usize)> {
    let (n_u32, k_u32, elems, raw_bf16_bytes) = validate_tans_bf16_dims(matrix.rows, matrix.cols)?;
    let max_nb = validate_tans_table(&matrix.tans_table)?;
    ensure!(
        matrix.sm_bytes.len() == elems,
        "tANS-BF16 sm_bytes length mismatch: expected {elems}, got {}",
        matrix.sm_bytes.len()
    );
    ensure!(
        matrix.exp_blob.len() >= TANS_TAIL_PAD_BYTES,
        "tANS-BF16 exp_blob shorter than mandatory {TANS_TAIL_PAD_BYTES}-byte tail pad ({} bytes)",
        matrix.exp_blob.len()
    );

    let num_row_tiles = matrix.rows.div_ceil(TANS_BF16_TILE_ROWS);
    let num_k_tiles = matrix.cols.div_ceil(TANS_BF16_TILE_K);
    let expected_offsets = num_row_tiles
        .checked_mul(num_k_tiles)
        .and_then(|t| t.checked_add(1))
        .context("tANS-BF16 tile_offsets count overflow")?;
    ensure!(
        matrix.tile_offsets.len() == expected_offsets,
        "tANS-BF16 tile_offsets length mismatch: expected {expected_offsets}, got {}",
        matrix.tile_offsets.len()
    );
    ensure!(
        matrix.tile_offsets[0] == 0,
        "tANS-BF16 tile_offsets[0] must be 0, got {}",
        matrix.tile_offsets[0]
    );

    let payload_limit = (matrix.exp_blob.len() - TANS_TAIL_PAD_BYTES) as u64;
    let mut prev = 0u64;
    for (idx, &off) in matrix.tile_offsets.iter().enumerate() {
        ensure!(
            off >= prev && off <= payload_limit,
            "tANS-BF16 tile_offsets[{idx}]={off} invalid (prev={prev}, payload_limit={payload_limit})"
        );
        prev = off;
    }

    for rt in 0..num_row_tiles {
        let r_len = (matrix.rows - rt * TANS_BF16_TILE_ROWS).min(TANS_BF16_TILE_ROWS);
        for kt in 0..num_k_tiles {
            let tile_idx = rt * num_k_tiles + kt;
            let start = usize::try_from(matrix.tile_offsets[tile_idx])
                .context("tANS-BF16 tile start offset exceeds usize")?;
            let end = usize::try_from(matrix.tile_offsets[tile_idx + 1])
                .context("tANS-BF16 tile end offset exceeds usize")?;
            let k_len = (matrix.cols - kt * TANS_BF16_TILE_K).min(TANS_BF16_TILE_K);
            let lane_len = r_len * (k_len / TANS_WARP_LANES);
            validate_tans_warp_tile_header_and_bounds(
                &matrix.exp_blob[start..end],
                &matrix.tans_table,
                max_nb,
                lane_len,
                TANS_TAIL_PAD_BYTES,
                "tANS-BF16",
                tile_idx,
            )?;
        }
    }

    Ok((n_u32, k_u32, elems, raw_bf16_bytes))
}

fn validate_tans_fp8_dims(n: usize, k: usize) -> Result<(u32, u32, usize, usize)> {
    ensure!(
        n > 0 && k > 0,
        "invalid tANS-FP8 dimensions [N={n}, K={k}]: requires N >= 1 and K >= 1"
    );
    let n_u32 = u32::try_from(n).context("tANS-FP8 N exceeds u32")?;
    let k_u32 = u32::try_from(k).context("tANS-FP8 K exceeds u32")?;
    let raw_fp8_bytes = n
        .checked_mul(k)
        .context("tANS-FP8 element count N * K overflows usize")?;
    let pairs_per_row = k.div_ceil(2);
    let expected_sm_bytes = n
        .checked_mul(pairs_per_row)
        .context("tANS-FP8 sm_bytes length N * ceil(K / 2) overflows usize")?;
    Ok((n_u32, k_u32, raw_fp8_bytes, expected_sm_bytes))
}

fn validate_tans_fp8_block_scales(
    n: usize,
    k: usize,
    scales: &[u16],
    scale_block_n: usize,
    scale_block_k: usize,
) -> Result<(u32, u32, usize)> {
    ensure!(
        scale_block_n > 0 && scale_block_k > 0,
        "invalid tANS-FP8 scale block [{scale_block_n}, {scale_block_k}]: dimensions must be >= 1"
    );
    let bn_u32 = u32::try_from(scale_block_n).context("tANS-FP8 scale_block_n exceeds u32")?;
    let bk_u32 = u32::try_from(scale_block_k).context("tANS-FP8 scale_block_k exceeds u32")?;
    let sn = n.div_ceil(scale_block_n);
    let sk = k.div_ceil(scale_block_k);
    let expected_scales = sn
        .checked_mul(sk)
        .context("tANS-FP8 block_scales count overflows usize")?;
    ensure!(
        scales.len() == expected_scales,
        "tANS-FP8 block_scales length mismatch: expected {expected_scales}, got {}",
        scales.len()
    );
    Ok((bn_u32, bk_u32, expected_scales))
}

fn validate_tans_fp8_matrix(matrix: &TansFp8Matrix) -> Result<(u32, u32, usize)> {
    let (n_u32, k_u32, raw_fp8_bytes, expected_sm_bytes) =
        validate_tans_fp8_dims(matrix.rows, matrix.cols)?;
    let max_nb = validate_tans_table(matrix.tans_table())?;
    ensure!(
        matrix.sm_bytes.len() == expected_sm_bytes,
        "tANS-FP8 sm_bytes length mismatch: expected {expected_sm_bytes}, got {}",
        matrix.sm_bytes.len()
    );
    ensure!(
        matrix.exp_blob.len() >= TANS_FP8_TAIL_PAD,
        "tANS-FP8 exp_blob shorter than mandatory {TANS_FP8_TAIL_PAD}-byte tail pad ({} bytes)",
        matrix.exp_blob.len()
    );

    let num_row_tiles = matrix.rows.div_ceil(TANS_FP8_TILE_ROWS);
    let num_k_tiles = matrix.cols.div_ceil(TANS_FP8_TILE_K);
    let expected_offsets = num_row_tiles
        .checked_mul(num_k_tiles)
        .and_then(|t| t.checked_add(1))
        .context("tANS-FP8 tile_offsets count overflow")?;
    ensure!(
        matrix.tile_offsets.len() == expected_offsets,
        "tANS-FP8 tile_offsets length mismatch: expected {expected_offsets}, got {}",
        matrix.tile_offsets.len()
    );
    ensure!(
        matrix.tile_offsets[0] == 0,
        "tANS-FP8 tile_offsets[0] must be 0, got {}",
        matrix.tile_offsets[0]
    );

    let payload_limit = (matrix.exp_blob.len() - TANS_FP8_TAIL_PAD) as u64;
    let mut prev = 0u64;
    for (idx, &off) in matrix.tile_offsets.iter().enumerate() {
        ensure!(
            off >= prev && off <= payload_limit,
            "tANS-FP8 tile_offsets[{idx}]={off} invalid (prev={prev}, payload_limit={payload_limit})"
        );
        prev = off;
    }

    let tans_table = matrix.tans_table();
    for rt in 0..num_row_tiles {
        let r_len = (matrix.rows - rt * TANS_FP8_TILE_ROWS).min(TANS_FP8_TILE_ROWS);
        for kt in 0..num_k_tiles {
            let tile_idx = rt * num_k_tiles + kt;
            let start = usize::try_from(matrix.tile_offsets[tile_idx])
                .context("tANS-FP8 tile start offset exceeds usize")?;
            let end = usize::try_from(matrix.tile_offsets[tile_idx + 1])
                .context("tANS-FP8 tile end offset exceeds usize")?;
            let tile_bytes = &matrix.exp_blob[start..end];
            let k_len = (matrix.cols - kt * TANS_FP8_TILE_K).min(TANS_FP8_TILE_K);
            let pairs_in_tile = k_len.div_ceil(2);
            let full_iters = pairs_in_tile / TANS_FP8_WARP_PAIRS;
            let tail_steps = (pairs_in_tile % TANS_FP8_WARP_PAIRS).div_ceil(TANS_WARP_LANES);

            let is_raw = tile_bytes.len() >= TANS_FP8_RAW_TILE_HEADER_BYTES
                && (u16::from_le_bytes([tile_bytes[0], tile_bytes[1]]) & TANS_FP8_RAW_TILE_FLAG)
                    != 0;
            if is_raw {
                let expected_raw = TANS_FP8_RAW_TILE_HEADER_BYTES
                    + r_len * (full_iters * TANS_FP8_WARP_PAIRS + tail_steps * TANS_WARP_LANES);
                ensure!(
                    tile_bytes.len() == expected_raw,
                    "tANS-FP8 raw fallback tile[{tile_idx}] length {} != expected {expected_raw}",
                    tile_bytes.len()
                );
            } else {
                let lane_len = r_len * (full_iters * TANS_FP8_PAIR_VEC + tail_steps);
                validate_tans_warp_tile_header_and_bounds(
                    tile_bytes,
                    tans_table,
                    max_nb,
                    lane_len,
                    TANS_FP8_TAIL_PAD,
                    "tANS-FP8",
                    tile_idx,
                )?;
            }
        }
    }

    match matrix.block_scales.as_deref() {
        Some(scales) => {
            let _ = validate_tans_fp8_block_scales(
                matrix.rows,
                matrix.cols,
                scales,
                matrix.scale_block_n,
                matrix.scale_block_k,
            )?;
        }
        None => {
            ensure!(
                matrix.scale_block_n == 0 && matrix.scale_block_k == 0,
                "tANS-FP8 unscaled matrix has non-zero scale block [{}, {}]",
                matrix.scale_block_n,
                matrix.scale_block_k
            );
        }
    }

    Ok((n_u32, k_u32, raw_fp8_bytes))
}

/// Device-resident lossless `tANS-BF16` compressed weight matrix (`[n, k]`).
///
/// Owns four GPU allocations matching the wire layout of `kernels/gb10/common/tans_bf16_gemv.cu`:
/// `exp_blob`, `tile_offsets`, `sm_bytes`, and the 8 KiB `decode_table` LUT.
#[derive(Debug, PartialEq, Eq)]
pub struct TansBf16GpuWeight {
    /// Device pointer to concatenated 32-lane `tANS` exponent tiles plus tail padding.
    pub exp_blob: DevicePtr,
    /// Device pointer to `[num_row_tiles * num_k_tiles + 1]` `u64` byte offsets into `exp_blob`.
    pub tile_offsets: DevicePtr,
    /// Device pointer to row-major `[n, k]` uncompressed `(sign << 7) | mantissa` bytes.
    pub sm_bytes: DevicePtr,
    /// Device pointer to `[2048]` `u32` (`8192` bytes) SMEM `tANS` decode LUT.
    pub decode_table: DevicePtr,
    /// Output row count (`N >= 1`).
    pub n: usize,
    /// Input column count (`K >= 32`, `K % 32 == 0`).
    pub k: usize,
    /// Total GPU bytes allocated across all four buffers.
    pub compressed_bytes: usize,
    /// Equivalent uncompressed row-major BF16 byte footprint (`n * k * 2`).
    pub raw_bf16_bytes: usize,
    /// Uploaded (16-byte-aligned, zero-padded) byte length of `exp_blob` on device.
    pub exp_blob_len: usize,
}

impl TansBf16GpuWeight {
    /// Validate and upload a host [`TansBf16Matrix`] to GPU device memory.
    ///
    /// Rolls back and frees any already-allocated GPU buffers if any allocation or H2D copy fails.
    ///
    /// # Errors
    /// Fails closed if `matrix` violates structural or dimension invariants, or if any GPU
    /// allocation or copy fails.
    pub fn upload(gpu: &dyn GpuBackend, matrix: &TansBf16Matrix) -> Result<Self> {
        let (_n_u32, _k_u32, _elems, raw_bf16_bytes) = validate_tans_matrix(matrix)?;

        let lut_bytes_len = TANS_TABLE_SIZE * size_of::<u32>();
        let mut lut_bytes = Vec::with_capacity(lut_bytes_len);
        for &entry in &matrix.tans_table {
            lut_bytes.extend_from_slice(&entry.to_le_bytes());
        }

        let offsets_bytes_len = matrix
            .tile_offsets
            .len()
            .checked_mul(size_of::<u64>())
            .context("tANS-BF16 tile_offsets byte size overflow")?;
        let mut offset_bytes = Vec::with_capacity(offsets_bytes_len);
        for &off in &matrix.tile_offsets {
            offset_bytes.extend_from_slice(&off.to_le_bytes());
        }

        let padded_exp_len = matrix
            .exp_blob
            .len()
            .checked_next_multiple_of(EXP_BLOB_UPLOAD_ALIGN)
            .context("tANS-BF16 padded exp_blob length overflow")?;
        let exp_upload: Cow<'_, [u8]> = if padded_exp_len == matrix.exp_blob.len() {
            Cow::Borrowed(&matrix.exp_blob)
        } else {
            let mut padded = Vec::with_capacity(padded_exp_len);
            padded.extend_from_slice(&matrix.exp_blob);
            padded.resize(padded_exp_len, 0);
            Cow::Owned(padded)
        };

        let compressed_bytes = matrix
            .sm_bytes
            .len()
            .checked_add(padded_exp_len)
            .and_then(|b| b.checked_add(offsets_bytes_len))
            .and_then(|b| b.checked_add(lut_bytes_len))
            .context("tANS-BF16 total compressed GPU byte count overflow")?;

        let mut allocated: Vec<DevicePtr> = Vec::with_capacity(4);
        let alloc_copy =
            |allocated: &mut Vec<DevicePtr>, bytes: &[u8], label: &str| -> Result<DevicePtr> {
                let ptr = gpu.alloc(bytes.len()).with_context(|| {
                    format!(
                        "allocating GPU buffer for tANS-BF16 {label} ({} bytes)",
                        bytes.len()
                    )
                })?;
                ensure!(
                    !ptr.is_null(),
                    "GPU alloc returned NULL for tANS-BF16 {label} ({} bytes)",
                    bytes.len()
                );
                allocated.push(ptr);
                gpu.copy_h2d(bytes, ptr).with_context(|| {
                    format!("uploading tANS-BF16 {label} ({} bytes)", bytes.len())
                })?;
                Ok(ptr)
            };

        let uploaded: Result<(DevicePtr, DevicePtr, DevicePtr, DevicePtr)> = (|| {
            let exp_blob = alloc_copy(&mut allocated, &exp_upload, "exp_blob")?;
            let tile_offsets = alloc_copy(&mut allocated, &offset_bytes, "tile_offsets")?;
            let sm_bytes = alloc_copy(&mut allocated, &matrix.sm_bytes, "sm_bytes")?;
            let decode_table = alloc_copy(&mut allocated, &lut_bytes, "decode_table")?;
            Ok((exp_blob, tile_offsets, sm_bytes, decode_table))
        })();

        let (exp_blob, tile_offsets, sm_bytes, decode_table) = match uploaded {
            Ok(ptrs) => ptrs,
            Err(err) => {
                for ptr in allocated.into_iter().rev() {
                    let _ = gpu.free(ptr);
                }
                return Err(err);
            }
        };

        Ok(Self {
            exp_blob,
            tile_offsets,
            sm_bytes,
            decode_table,
            n: matrix.rows,
            k: matrix.cols,
            compressed_bytes,
            raw_bf16_bytes,
            exp_blob_len: padded_exp_len,
        })
    }

    /// Compress host row-major `[n, k]` BF16 bit patterns on the fly and upload to GPU.
    ///
    /// # Errors
    /// Returns an error if compression or GPU upload fails.
    pub fn from_bf16_host(
        gpu: &dyn GpuBackend,
        bf16_bits: &[u16],
        n: usize,
        k: usize,
    ) -> Result<Self> {
        let matrix = TansBf16Matrix::compress_bf16_bits(bf16_bits, n, k)
            .map_err(|err| anyhow::anyhow!("tANS-BF16 compression failed for [{n}, {k}]: {err}"))?;
        Self::upload(gpu, &matrix)
    }

    /// Download a device-resident row-major `[n, k]` BF16 weight matrix, compress it losslessly
    /// with `tANS-BF16`, and upload the compact GPU weight representation.
    ///
    /// The caller retains ownership of `src` and may free it after this call succeeds.
    ///
    /// # Errors
    /// Fails closed if `src` is NULL, dimensions are invalid, D2H copy fails, compression fails,
    /// or GPU upload fails.
    pub fn from_bf16_device(
        gpu: &dyn GpuBackend,
        src: DevicePtr,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        ensure!(
            !src.is_null(),
            "tANS-BF16 source BF16 device pointer is NULL for [{n}, {k}]"
        );
        let (_n_u32, _k_u32, _elems, raw_bf16_bytes) = validate_tans_bf16_dims(n, k)?;
        let mut raw_bytes = vec![0u8; raw_bf16_bytes];
        gpu.copy_d2h(src, &mut raw_bytes).with_context(|| {
            format!("downloading BF16 weight [{n}, {k}] ({raw_bf16_bytes} bytes) for tANS-BF16")
        })?;
        let bf16_bits: Vec<u16> = raw_bytes
            .chunks_exact(BF16_BYTES)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        drop(raw_bytes);
        Self::from_bf16_host(gpu, &bf16_bits, n, k)
    }

    /// Launch `tans_bf16_gemv_bf16` for single-token decode (`M = 1`):
    /// `output[0, n] = dot(input[0, :], W[n, :])` (BF16 input/output, FP32 accumulation).
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions are invalid,
    /// or the kernel launch fails.
    pub fn gemv_bf16(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.gemv_bf16_batched(gpu, kernel, input, output, 1, stream)
    }

    /// Launch `tans_bf16_gemv_bf16` for `m` activation rows (`[m, k]` BF16 -> `[m, n]` BF16),
    /// chunking by `65_535` rows if `m` exceeds CUDA's `gridDim.y` limit.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL, dimensions are
    /// invalid, or any kernel launch fails.
    pub fn gemv_bf16_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        self.launch_gemv_impl(gpu, kernel, input, output, m, BF16_BYTES, stream)
    }

    /// Launch `tans_bf16_gemv_bf16_mtile4` for `m` activation rows (`[m, k]` BF16 -> `[m, n]` BF16),
    /// reusing each decoded weight across up to 4 tokens per CTA with bit-exact `M=1` FP32 order.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL, dimensions are
    /// invalid, or any kernel launch fails.
    pub fn gemv_bf16_mtile4(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_bf16_gemv_bf16_mtile4 called with null KernelHandle(0)"
        );
        ensure!(m > 0, "tans_bf16_gemv_bf16_mtile4 batch size M must be > 0");
        ensure!(
            !input.is_null() && input.0.is_multiple_of(16),
            "tans_bf16_gemv_bf16_mtile4 input pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !output.is_null() && output.0.is_multiple_of(BF16_BYTES as u64),
            "tans_bf16_gemv_bf16_mtile4 output pointer must be non-null and 2-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;

        let num_row_tiles = n_u32.div_ceil(TANS_BF16_TILE_ROWS_U32);
        let grid_x = num_row_tiles.div_ceil(GEMV_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .k
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv_bf16_mtile4 input row stride overflow")?;
        let out_row_bytes = self
            .n
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv_bf16_mtile4 output row stride overflow")?;
        let max_chunk_rows = CUDA_MAX_GRID_Y * TANS_BF16_MTILE_ROWS;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(max_chunk_rows);
            let chunk_m_u32 =
                u32::try_from(chunk_m).context("tans_bf16_gemv_bf16_mtile4 chunk M overflow")?;
            let grid_y = u32::try_from(chunk_m.div_ceil(TANS_BF16_MTILE_ROWS))
                .context("tans_bf16_gemv_bf16_mtile4 grid_y overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("tans_bf16_gemv_bf16_mtile4 input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("tans_bf16_gemv_bf16_mtile4 output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, grid_y, 1])
                .block([GEMV_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(self.sm_bytes)
                .arg_ptr(self.exp_blob)
                .arg_ptr(self.tile_offsets)
                .arg_ptr(self.decode_table)
                .arg_ptr(output.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }

    /// Launch `tans_bf16_gemv_silu_input_bf16` fusing `silu(gate_out) * up_out` with this
    /// compressed projection across `m` rows (`M_TILE=4` weight reuse).
    ///
    /// # Numerical & Dispatch Contract
    /// - Strictly for `SiLU` gated MLPs without an EYM spike sidecar (EYM requires materialized
    ///   `silu(gate) * up` activations).
    /// - Evaluates `g * (1.0f / (1.0f + __expf(-g))) * u` and rounds through BF16
    ///   (`__bfloat162float(__float2bfloat16(result))`) matching `moe_silu_mul.cu` bit-for-bit,
    ///   so fused dispatch is 0-ULP identical to `moe_silu_mul` + unfused `tans_bf16_gemv_bf16`.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL or misaligned,
    /// dimensions are invalid, or any kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact device-buffer arguments of tans_bf16_gemv_silu_input_bf16"
    )]
    pub fn gemv_silu_input_bf16(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        gate_out: DevicePtr,
        up_out: DevicePtr,
        output: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_bf16_gemv_silu_input_bf16 called with null KernelHandle(0)"
        );
        ensure!(
            m > 0,
            "tans_bf16_gemv_silu_input_bf16 batch size M must be > 0"
        );
        ensure!(
            !gate_out.is_null() && gate_out.0.is_multiple_of(16),
            "tans_bf16_gemv_silu_input_bf16 gate_out pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !up_out.is_null() && up_out.0.is_multiple_of(16),
            "tans_bf16_gemv_silu_input_bf16 up_out pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !output.is_null() && output.0.is_multiple_of(BF16_BYTES as u64),
            "tans_bf16_gemv_silu_input_bf16 output pointer must be non-null and 2-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;

        let num_row_tiles = n_u32.div_ceil(TANS_BF16_TILE_ROWS_U32);
        let grid_x = num_row_tiles.div_ceil(GEMV_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .k
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv_silu_input_bf16 input row stride overflow")?;
        let out_row_bytes = self
            .n
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv_silu_input_bf16 output row stride overflow")?;
        let max_chunk_rows = CUDA_MAX_GRID_Y * TANS_BF16_MTILE_ROWS;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(max_chunk_rows);
            let chunk_m_u32 = u32::try_from(chunk_m)
                .context("tans_bf16_gemv_silu_input_bf16 chunk M overflow")?;
            let grid_y = u32::try_from(chunk_m.div_ceil(TANS_BF16_MTILE_ROWS))
                .context("tans_bf16_gemv_silu_input_bf16 grid_y overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("tans_bf16_gemv_silu_input_bf16 input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("tans_bf16_gemv_silu_input_bf16 output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, grid_y, 1])
                .block([GEMV_BLOCK_THREADS, 1, 1])
                .arg_ptr(gate_out.offset(in_byte_off))
                .arg_ptr(up_out.offset(in_byte_off))
                .arg_ptr(self.sm_bytes)
                .arg_ptr(self.exp_blob)
                .arg_ptr(self.tile_offsets)
                .arg_ptr(self.decode_table)
                .arg_ptr(output.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }

    /// Launch `tans_bf16_gemv_fp32out` for single-token decode (`M = 1`):
    /// `output[0, n] = dot(input[0, :], W[n, :])` (BF16 input, FP32 output without BF16 downcast).
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions are invalid,
    /// or the kernel launch fails.
    pub fn gemv_fp32out(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.gemv_fp32out_batched(gpu, kernel, input, output, 1, stream)
    }

    /// Launch `tans_bf16_gemv_fp32out` for `m` activation rows (`[m, k]` BF16 -> `[m, n]` FP32),
    /// chunking by `65_535` rows if `m` exceeds CUDA's `gridDim.y` limit.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL, dimensions are
    /// invalid, or any kernel launch fails.
    pub fn gemv_fp32out_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        self.launch_gemv_impl(gpu, kernel, input, output, m, F32_BYTES, stream)
    }

    /// Launch `tans_bf16_dequant_bf16` to materialize exact row-major `[n, k]` BF16 weights on GPU.
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any pointer is NULL, dimensions or grid bounds are
    /// invalid, or the kernel launch fails.
    pub fn dequant_bf16(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        out_bf16: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_bf16_dequant_bf16 called with null KernelHandle(0)"
        );
        ensure!(
            !out_bf16.is_null() && out_bf16.0.is_multiple_of(16),
            "tans_bf16_dequant_bf16 output pointer must be non-null and 16-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;
        let num_row_tiles = n_u32.div_ceil(TANS_BF16_TILE_ROWS_U32);
        let num_k_tiles = k_u32.div_ceil(TANS_BF16_TILE_K_U32);
        ensure!(
            (num_k_tiles as usize) <= CUDA_MAX_GRID_Y,
            "tans_bf16_dequant_bf16 num_k_tiles={num_k_tiles} exceeds CUDA gridDim.y limit {CUDA_MAX_GRID_Y}"
        );
        let grid_x = num_row_tiles.div_ceil(DEQUANT_WARPS_PER_BLOCK);

        KernelLaunch::new(gpu, kernel)
            .grid([grid_x, num_k_tiles, 1])
            .block([DEQUANT_BLOCK_THREADS, 1, 1])
            .arg_ptr(self.sm_bytes)
            .arg_ptr(self.exp_blob)
            .arg_ptr(self.tile_offsets)
            .arg_ptr(self.decode_table)
            .arg_ptr(out_bf16)
            .arg_u32(n_u32)
            .arg_u32(k_u32)
            .launch(stream)
    }

    /// Free all four device allocations owned by this compressed weight.
    ///
    /// Attempts to free every non-null buffer even if an earlier free returns an error,
    /// returning the first error encountered.
    ///
    /// # Errors
    /// Returns the first error reported by `gpu.free`.
    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for ptr in [
            self.decode_table,
            self.sm_bytes,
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

    /// Effective GPU storage rate in bits per weight (`compressed_bytes * 8.0 / (n * k)`).
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total_weights = self.n.saturating_mul(self.k);
        if total_weights == 0 {
            return 0.0;
        }
        (self.compressed_bytes as f64 * 8.0) / (total_weights as f64)
    }

    /// GPU bytes saved relative to uncompressed row-major BF16 (`raw_bf16_bytes - compressed_bytes`).
    #[must_use]
    pub fn saved_bytes(&self) -> usize {
        self.raw_bf16_bytes.saturating_sub(self.compressed_bytes)
    }

    fn validate_device_state(&self) -> Result<(u32, u32)> {
        let (n_u32, k_u32, _elems, _raw_bytes) = validate_tans_bf16_dims(self.n, self.k)?;
        ensure!(
            !self.sm_bytes.is_null() && self.sm_bytes.0.is_multiple_of(8),
            "tANS-BF16 sm_bytes pointer must be non-null and 8-byte aligned"
        );
        ensure!(
            !self.exp_blob.is_null() && self.exp_blob.0.is_multiple_of(4),
            "tANS-BF16 exp_blob pointer must be non-null and 4-byte aligned"
        );
        ensure!(
            !self.tile_offsets.is_null() && self.tile_offsets.0.is_multiple_of(8),
            "tANS-BF16 tile_offsets pointer must be non-null and 8-byte aligned"
        );
        ensure!(
            !self.decode_table.is_null() && self.decode_table.0.is_multiple_of(4),
            "tANS-BF16 decode_table pointer must be non-null and 4-byte aligned"
        );
        Ok((n_u32, k_u32))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA strip launcher shared by BF16-output and FP32-output GEMV kernels"
    )]
    fn launch_gemv_impl(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        out_elem_bytes: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_bf16_gemv called with null KernelHandle(0)"
        );
        ensure!(m > 0, "tans_bf16_gemv batch size M must be > 0");
        ensure!(
            !input.is_null() && input.0.is_multiple_of(16),
            "tans_bf16_gemv input pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !output.is_null() && output.0.is_multiple_of(out_elem_bytes as u64),
            "tans_bf16_gemv output pointer must be non-null and {out_elem_bytes}-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;

        let num_row_tiles = n_u32.div_ceil(TANS_BF16_TILE_ROWS_U32);
        let grid_x = num_row_tiles.div_ceil(GEMV_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .k
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv input row stride overflow")?;
        let out_row_bytes = self
            .n
            .checked_mul(out_elem_bytes)
            .context("tans_bf16_gemv output row stride overflow")?;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(CUDA_MAX_GRID_Y);
            let chunk_m_u32 = u32::try_from(chunk_m).context("tans_bf16_gemv chunk M overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("tans_bf16_gemv input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("tans_bf16_gemv output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, chunk_m_u32, 1])
                .block([GEMV_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(self.sm_bytes)
                .arg_ptr(self.exp_blob)
                .arg_ptr(self.tile_offsets)
                .arg_ptr(self.decode_table)
                .arg_ptr(output.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }
}

/// Lossless `tANS-BF16` compressed dense FFN projection weights (`gate_proj`, `up_proj`, `down_proj`).
#[derive(Debug, PartialEq, Eq)]
pub struct DenseFfnWeightsTansBf16 {
    /// Compressed `gate_proj` weight (`[intermediate_size, hidden_size]`).
    pub gate_proj: TansBf16GpuWeight,
    /// Compressed `up_proj` weight (`[intermediate_size, hidden_size]`).
    pub up_proj: TansBf16GpuWeight,
    /// Compressed `down_proj` weight (`[hidden_size, intermediate_size]`).
    pub down_proj: TansBf16GpuWeight,
}

impl DenseFfnWeightsTansBf16 {
    /// Total GPU bytes allocated across all three compressed FFN projections.
    #[must_use]
    pub fn total_compressed_bytes(&self) -> usize {
        self.gate_proj
            .compressed_bytes
            .saturating_add(self.up_proj.compressed_bytes)
            .saturating_add(self.down_proj.compressed_bytes)
    }

    /// Total GPU bytes saved across all three projections relative to uncompressed BF16.
    #[must_use]
    pub fn total_saved_bytes(&self) -> usize {
        self.gate_proj
            .saved_bytes()
            .saturating_add(self.up_proj.saved_bytes())
            .saturating_add(self.down_proj.saved_bytes())
    }

    /// Launch fused dual `tans_bf16_gemv_dual_bf16` for `gate_proj` (`blockIdx.z == 0`) and
    /// `up_proj` (`blockIdx.z == 1`) with `M_TILE=4` weight reuse across `m` rows.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any pointer is NULL, `gate_proj` and
    /// `up_proj` shapes disagree, or any kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact dual gate/up device-buffer arguments of tans_bf16_gemv_dual_bf16"
    )]
    pub fn gemv_dual_gate_up_bf16(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        gate_out: DevicePtr,
        up_out: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_bf16_gemv_dual_bf16 called with null KernelHandle(0)"
        );
        ensure!(m > 0, "tans_bf16_gemv_dual_bf16 batch size M must be > 0");
        ensure!(
            !input.is_null() && input.0.is_multiple_of(16),
            "tans_bf16_gemv_dual_bf16 input pointer must be non-null and 16-byte aligned"
        );
        ensure!(
            !gate_out.is_null() && gate_out.0.is_multiple_of(BF16_BYTES as u64),
            "tans_bf16_gemv_dual_bf16 gate_out pointer must be non-null and 2-byte aligned"
        );
        ensure!(
            !up_out.is_null() && up_out.0.is_multiple_of(BF16_BYTES as u64),
            "tans_bf16_gemv_dual_bf16 up_out pointer must be non-null and 2-byte aligned"
        );
        let (n_u32, k_u32) = self.gate_proj.validate_device_state()?;
        let (up_n, up_k) = self.up_proj.validate_device_state()?;
        ensure!(
            n_u32 == up_n && k_u32 == up_k,
            "tans_bf16_gemv_dual_bf16 gate [{n_u32}, {k_u32}] != up [{up_n}, {up_k}]"
        );

        let num_row_tiles = n_u32.div_ceil(TANS_BF16_TILE_ROWS_U32);
        let grid_x = num_row_tiles.div_ceil(GEMV_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .gate_proj
            .k
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv_dual_bf16 input row stride overflow")?;
        let out_row_bytes = self
            .gate_proj
            .n
            .checked_mul(BF16_BYTES)
            .context("tans_bf16_gemv_dual_bf16 output row stride overflow")?;
        let max_chunk_rows = CUDA_MAX_GRID_Y * TANS_BF16_MTILE_ROWS;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(max_chunk_rows);
            let chunk_m_u32 =
                u32::try_from(chunk_m).context("tans_bf16_gemv_dual_bf16 chunk M overflow")?;
            let grid_y = u32::try_from(chunk_m.div_ceil(TANS_BF16_MTILE_ROWS))
                .context("tans_bf16_gemv_dual_bf16 grid_y overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("tans_bf16_gemv_dual_bf16 input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("tans_bf16_gemv_dual_bf16 output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, grid_y, 2])
                .block([GEMV_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(self.gate_proj.sm_bytes)
                .arg_ptr(self.gate_proj.exp_blob)
                .arg_ptr(self.gate_proj.tile_offsets)
                .arg_ptr(self.gate_proj.decode_table)
                .arg_ptr(gate_out.offset(out_byte_off))
                .arg_ptr(self.up_proj.sm_bytes)
                .arg_ptr(self.up_proj.exp_blob)
                .arg_ptr(self.up_proj.tile_offsets)
                .arg_ptr(self.up_proj.decode_table)
                .arg_ptr(up_out.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }

    /// Free all device buffers owned by `gate_proj`, `up_proj`, and `down_proj`.
    ///
    /// # Errors
    /// Returns the first GPU free error encountered while still attempting to free all buffers.
    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for w in [self.down_proj, self.up_proj, self.gate_proj] {
            if let Err(err) = w.free(gpu)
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
}

/// Device-resident lossless `tANS-FP8` ("DFloat6-tANS") compressed weight matrix (`[n, k]`).
///
/// Owns four GPU allocations (plus an optional fifth `block_scales` buffer for 2D BF16 block
/// scales) matching the exact wire layout and launch ABI of `kernels/gb10/common/tans_fp8_gemv.cu`.
#[derive(Debug, PartialEq, Eq)]
pub struct TansFp8GpuWeight {
    /// Device pointer to concatenated 32-lane `tANS` / raw-fallback paired-exponent tiles plus tail pad.
    pub exp_blob: DevicePtr,
    /// Device pointer to `[num_row_tiles * num_k_tiles + 1]` `u64` byte offsets into `exp_blob`.
    pub tile_offsets: DevicePtr,
    /// Device pointer to row-major `[n, ceil(k / 2)]` uncompressed paired sign+mantissa bytes.
    pub sm_bytes: DevicePtr,
    /// Device pointer to `[2048]` `u32` (`8192` bytes) SMEM `tANS` decode LUT.
    pub decode_table: DevicePtr,
    /// Optional device pointer to row-major `[ceil(n / scale_block_n), ceil(k / scale_block_k)]`
    /// `BF16` block scale factors (`None` passes `DevicePtr::NULL` to the fused GEMV kernels).
    pub block_scales: Option<DevicePtr>,
    /// Output row count (`N >= 1`).
    pub n: usize,
    /// Input column count (`K >= 1`; odd `K` and arbitrary tails supported).
    pub k: usize,
    /// Row block height for `block_scales` (`0` when unscaled, typically `128`).
    pub scale_block_n: usize,
    /// Column block width for `block_scales` (`0` when unscaled, typically `128`).
    pub scale_block_k: usize,
    /// Total GPU bytes allocated across all owned device buffers (including `block_scales` if present).
    pub compressed_bytes: usize,
    /// Equivalent uncompressed row-major FP8 E4M3 byte footprint (`n * k`).
    pub raw_fp8_bytes: usize,
    /// Uploaded (16-byte-aligned, zero-padded) byte length of `exp_blob` on device.
    pub exp_blob_len: usize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TansBf16GpuWeight>();
    assert_send_sync::<TansFp8GpuWeight>();
};

impl TansFp8GpuWeight {
    /// Validate and upload a host [`TansFp8Matrix`] to GPU device memory.
    ///
    /// Rolls back and frees any already-allocated GPU buffers if any allocation or H2D copy fails.
    ///
    /// # Errors
    /// Fails closed if `matrix` violates structural, dimension, or block-scale invariants, or if
    /// any GPU allocation or copy fails.
    pub fn upload(gpu: &dyn GpuBackend, matrix: &TansFp8Matrix) -> Result<Self> {
        let (_n_u32, _k_u32, raw_fp8_bytes) = validate_tans_fp8_matrix(matrix)?;

        let lut_bytes_len = TANS_TABLE_SIZE * size_of::<u32>();
        let mut lut_bytes = Vec::with_capacity(lut_bytes_len);
        for &entry in matrix.tans_table() {
            lut_bytes.extend_from_slice(&entry.to_le_bytes());
        }

        let offsets_bytes_len = matrix
            .tile_offsets
            .len()
            .checked_mul(size_of::<u64>())
            .context("tANS-FP8 tile_offsets byte size overflow")?;
        let mut offset_bytes = Vec::with_capacity(offsets_bytes_len);
        for &off in &matrix.tile_offsets {
            offset_bytes.extend_from_slice(&off.to_le_bytes());
        }

        let padded_exp_len = matrix
            .exp_blob
            .len()
            .checked_next_multiple_of(EXP_BLOB_UPLOAD_ALIGN)
            .context("tANS-FP8 padded exp_blob length overflow")?;
        let exp_upload: Cow<'_, [u8]> = if padded_exp_len == matrix.exp_blob.len() {
            Cow::Borrowed(&matrix.exp_blob)
        } else {
            let mut padded = Vec::with_capacity(padded_exp_len);
            padded.extend_from_slice(&matrix.exp_blob);
            padded.resize(padded_exp_len, 0);
            Cow::Owned(padded)
        };

        let scales_bytes: Option<Vec<u8>> = match matrix.block_scales.as_deref() {
            Some(scales) => {
                let len = scales
                    .len()
                    .checked_mul(BF16_BYTES)
                    .context("tANS-FP8 block_scales byte size overflow")?;
                let mut raw = Vec::with_capacity(len);
                for &bits in scales {
                    raw.extend_from_slice(&bits.to_le_bytes());
                }
                Some(raw)
            }
            None => None,
        };
        let scales_bytes_len = scales_bytes.as_ref().map_or(0, Vec::len);

        let compressed_bytes = matrix
            .sm_bytes
            .len()
            .checked_add(padded_exp_len)
            .and_then(|b| b.checked_add(offsets_bytes_len))
            .and_then(|b| b.checked_add(lut_bytes_len))
            .and_then(|b| b.checked_add(scales_bytes_len))
            .context("tANS-FP8 total compressed GPU byte count overflow")?;

        let mut allocated: Vec<DevicePtr> = Vec::with_capacity(5);
        let alloc_copy =
            |allocated: &mut Vec<DevicePtr>, bytes: &[u8], label: &str| -> Result<DevicePtr> {
                let ptr = gpu.alloc(bytes.len()).with_context(|| {
                    format!(
                        "allocating GPU buffer for tANS-FP8 {label} ({} bytes)",
                        bytes.len()
                    )
                })?;
                ensure!(
                    !ptr.is_null(),
                    "GPU alloc returned NULL for tANS-FP8 {label} ({} bytes)",
                    bytes.len()
                );
                allocated.push(ptr);
                gpu.copy_h2d(bytes, ptr).with_context(|| {
                    format!("uploading tANS-FP8 {label} ({} bytes)", bytes.len())
                })?;
                Ok(ptr)
            };

        let uploaded: Result<(
            DevicePtr,
            DevicePtr,
            DevicePtr,
            DevicePtr,
            Option<DevicePtr>,
        )> = (|| {
            let exp_blob = alloc_copy(&mut allocated, &exp_upload, "exp_blob")?;
            let tile_offsets = alloc_copy(&mut allocated, &offset_bytes, "tile_offsets")?;
            let sm_bytes = alloc_copy(&mut allocated, &matrix.sm_bytes, "sm_bytes")?;
            let decode_table = alloc_copy(&mut allocated, &lut_bytes, "decode_table")?;
            let block_scales = match scales_bytes.as_deref() {
                Some(raw) => Some(alloc_copy(&mut allocated, raw, "block_scales")?),
                None => None,
            };
            Ok((exp_blob, tile_offsets, sm_bytes, decode_table, block_scales))
        })();

        let (exp_blob, tile_offsets, sm_bytes, decode_table, block_scales) = match uploaded {
            Ok(ptrs) => ptrs,
            Err(err) => {
                for ptr in allocated.into_iter().rev() {
                    let _ = gpu.free(ptr);
                }
                return Err(err);
            }
        };

        Ok(Self {
            exp_blob,
            tile_offsets,
            sm_bytes,
            decode_table,
            block_scales,
            n: matrix.rows,
            k: matrix.cols,
            scale_block_n: matrix.scale_block_n,
            scale_block_k: matrix.scale_block_k,
            compressed_bytes,
            raw_fp8_bytes,
            exp_blob_len: padded_exp_len,
        })
    }

    /// Compress host row-major `[n, k]` `FP8 E4M3` weights on the fly (optionally with `128 x 128`
    /// `BF16` block scales) and upload to GPU device memory.
    ///
    /// # Errors
    /// Returns an error if compression, block-scale validation, or GPU upload fails.
    pub fn from_fp8_host(
        gpu: &dyn GpuBackend,
        fp8_bytes: &[u8],
        n: usize,
        k: usize,
        block_scales: Option<&[u16]>,
    ) -> Result<Self> {
        let matrix = match block_scales {
            Some(scales) => TansFp8Matrix::encode_fp8_blockscaled(
                fp8_bytes,
                n,
                k,
                scales,
                TANS_FP8_DEFAULT_SCALE_BLOCK,
                TANS_FP8_DEFAULT_SCALE_BLOCK,
            )
            .map_err(|err| {
                anyhow::anyhow!("tANS-FP8 block-scaled compression failed for [{n}, {k}]: {err}")
            })?,
            None => TansFp8Matrix::encode_fp8(fp8_bytes, n, k).map_err(|err| {
                anyhow::anyhow!("tANS-FP8 compression failed for [{n}, {k}]: {err}")
            })?,
        };
        Self::upload(gpu, &matrix)
    }

    /// Launch `tans_fp8_gemv_bf16` for single-token decode (`M = 1`):
    /// `output[0, n] = sum_k input[0, k] * E4M3(W[n, k]) * scale(n, k)` (BF16 output, FP32 accum).
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any required pointer is NULL, block scales are not
    /// `128 x 128`, dimensions are invalid, or the kernel launch fails.
    pub fn gemv_bf16(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.gemv_bf16_batched(gpu, kernel, input, output, 1, stream)
    }

    /// Launch `tans_fp8_gemv_bf16` for `m` activation rows (`[m, k]` BF16 -> `[m, n]` BF16),
    /// chunking by `65_535` rows if `m` exceeds CUDA's `gridDim.y` limit.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any required pointer is NULL, block
    /// scales are not `128 x 128`, dimensions are invalid, or any kernel launch fails.
    pub fn gemv_bf16_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        self.launch_gemv_impl(gpu, kernel, input, output, m, BF16_BYTES, stream)
    }

    /// Launch `tans_fp8_gemv_fp32out` for single-token decode (`M = 1`):
    /// `output[0, n] = sum_k input[0, k] * E4M3(W[n, k]) * scale(n, k)` (FP32 output, no downcast).
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any required pointer is NULL, block scales are not
    /// `128 x 128`, dimensions are invalid, or the kernel launch fails.
    pub fn gemv_fp32out(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.gemv_fp32out_batched(gpu, kernel, input, output, 1, stream)
    }

    /// Launch `tans_fp8_gemv_fp32out` for `m` activation rows (`[m, k]` BF16 -> `[m, n]` FP32),
    /// chunking by `65_535` rows if `m` exceeds CUDA's `gridDim.y` limit.
    ///
    /// # Errors
    /// Fails closed if `m == 0`, `kernel` is handle `0`, any required pointer is NULL, block
    /// scales are not `128 x 128`, dimensions are invalid, or any kernel launch fails.
    pub fn gemv_fp32out_batched(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        stream: u64,
    ) -> Result<()> {
        self.launch_gemv_impl(gpu, kernel, input, output, m, F32_BYTES, stream)
    }

    /// Launch `tans_fp8_dequant_fp8` to materialize bit-exact row-major `[n, k]` `FP8 E4M3` bytes.
    ///
    /// # Errors
    /// Fails closed if `kernel` is handle `0`, any required pointer is NULL, dimensions or grid
    /// bounds are invalid, or the kernel launch fails.
    pub fn dequant_fp8(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        out_fp8: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_fp8_dequant_fp8 called with null KernelHandle(0)"
        );
        ensure!(
            !out_fp8.is_null(),
            "tans_fp8_dequant_fp8 output pointer is NULL"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;
        let num_row_tiles = n_u32.div_ceil(TANS_FP8_TILE_ROWS_U32);
        let num_k_tiles = k_u32.div_ceil(TANS_FP8_TILE_K_U32);
        ensure!(
            (num_k_tiles as usize) <= CUDA_MAX_GRID_Y,
            "tans_fp8_dequant_fp8 num_k_tiles={num_k_tiles} exceeds CUDA gridDim.y limit {CUDA_MAX_GRID_Y}"
        );
        let grid_x = num_row_tiles.div_ceil(DEQUANT_WARPS_PER_BLOCK);

        KernelLaunch::new(gpu, kernel)
            .grid([grid_x, num_k_tiles, 1])
            .block([DEQUANT_BLOCK_THREADS, 1, 1])
            .arg_ptr(self.sm_bytes)
            .arg_ptr(self.exp_blob)
            .arg_ptr(self.tile_offsets)
            .arg_ptr(self.decode_table)
            .arg_ptr(out_fp8)
            .arg_u32(n_u32)
            .arg_u32(k_u32)
            .launch(stream)
    }

    /// Free all device allocations owned by this compressed FP8 weight (including optional scales).
    ///
    /// Attempts to free every non-null buffer even if an earlier free returns an error, returning
    /// the first error encountered.
    ///
    /// # Errors
    /// Returns the first error reported by `gpu.free`.
    pub fn free(self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        let ptrs = [
            self.block_scales.unwrap_or(DevicePtr::NULL),
            self.decode_table,
            self.sm_bytes,
            self.tile_offsets,
            self.exp_blob,
        ];
        for ptr in ptrs {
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

    /// Effective GPU storage rate in bits per weight (`compressed_bytes * 8.0 / (n * k)`).
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total_weights = self.n.saturating_mul(self.k);
        if total_weights == 0 {
            return 0.0;
        }
        (self.compressed_bytes as f64 * 8.0) / (total_weights as f64)
    }

    /// GPU bytes saved relative to uncompressed row-major FP8 (`raw_fp8_bytes - compressed_bytes`).
    #[must_use]
    pub fn saved_bytes(&self) -> usize {
        self.raw_fp8_bytes.saturating_sub(self.compressed_bytes)
    }

    fn validate_device_state(&self) -> Result<(u32, u32)> {
        let (n_u32, k_u32, _raw, _sm) = validate_tans_fp8_dims(self.n, self.k)?;
        ensure!(
            !self.sm_bytes.is_null(),
            "tANS-FP8 sm_bytes pointer is NULL"
        );
        ensure!(
            !self.exp_blob.is_null() && self.exp_blob.0.is_multiple_of(4),
            "tANS-FP8 exp_blob pointer must be non-null and 4-byte aligned"
        );
        ensure!(
            !self.tile_offsets.is_null() && self.tile_offsets.0.is_multiple_of(8),
            "tANS-FP8 tile_offsets pointer must be non-null and 8-byte aligned"
        );
        ensure!(
            !self.decode_table.is_null() && self.decode_table.0.is_multiple_of(4),
            "tANS-FP8 decode_table pointer must be non-null and 4-byte aligned"
        );
        if let Some(scales) = self.block_scales {
            ensure!(
                !scales.is_null() && scales.0.is_multiple_of(BF16_BYTES as u64),
                "tANS-FP8 block_scales pointer must be non-null and 2-byte aligned"
            );
        }
        Ok((n_u32, k_u32))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA strip launcher shared by BF16-output and FP32-output tANS-FP8 GEMV kernels"
    )]
    fn launch_gemv_impl(
        &self,
        gpu: &dyn GpuBackend,
        kernel: KernelHandle,
        input: DevicePtr,
        output: DevicePtr,
        m: usize,
        out_elem_bytes: usize,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            kernel.0 != 0,
            "tans_fp8_gemv called with null KernelHandle(0)"
        );
        ensure!(m > 0, "tans_fp8_gemv batch size M must be > 0");
        ensure!(
            !input.is_null() && input.0.is_multiple_of(BF16_BYTES as u64),
            "tans_fp8_gemv input pointer must be non-null and 2-byte aligned"
        );
        ensure!(
            !output.is_null() && output.0.is_multiple_of(out_elem_bytes as u64),
            "tans_fp8_gemv output pointer must be non-null and {out_elem_bytes}-byte aligned"
        );
        let (n_u32, k_u32) = self.validate_device_state()?;

        let (scales_ptr, scale_stride_u32) = match self.block_scales {
            Some(ptr) => {
                ensure!(
                    !ptr.is_null(),
                    "tANS-FP8 block_scales pointer is NULL despite Some(_)"
                );
                ensure!(
                    self.scale_block_n == TANS_FP8_DEFAULT_SCALE_BLOCK
                        && self.scale_block_k == TANS_FP8_DEFAULT_SCALE_BLOCK,
                    "tans_fp8_gemv CUDA kernel requires {0}x{0} block scales, got {1}x{2}",
                    TANS_FP8_DEFAULT_SCALE_BLOCK,
                    self.scale_block_n,
                    self.scale_block_k
                );
                (ptr, k_u32.div_ceil(TANS_FP8_SCALE_BLOCK_U32))
            }
            None => (DevicePtr::NULL, 0u32),
        };

        let num_row_tiles = n_u32.div_ceil(TANS_FP8_TILE_ROWS_U32);
        let grid_x = num_row_tiles.div_ceil(GEMV_WARPS_PER_BLOCK);
        let in_row_bytes = self
            .k
            .checked_mul(BF16_BYTES)
            .context("tans_fp8_gemv input row stride overflow")?;
        let out_row_bytes = self
            .n
            .checked_mul(out_elem_bytes)
            .context("tans_fp8_gemv output row stride overflow")?;

        let mut row_offset = 0usize;
        while row_offset < m {
            let chunk_m = (m - row_offset).min(CUDA_MAX_GRID_Y);
            let chunk_m_u32 = u32::try_from(chunk_m).context("tans_fp8_gemv chunk M overflow")?;
            let in_byte_off = row_offset
                .checked_mul(in_row_bytes)
                .context("tans_fp8_gemv input strip byte offset overflow")?;
            let out_byte_off = row_offset
                .checked_mul(out_row_bytes)
                .context("tans_fp8_gemv output strip byte offset overflow")?;

            KernelLaunch::new(gpu, kernel)
                .grid([grid_x, chunk_m_u32, 1])
                .block([GEMV_BLOCK_THREADS, 1, 1])
                .arg_ptr(input.offset(in_byte_off))
                .arg_ptr(self.sm_bytes)
                .arg_ptr(self.exp_blob)
                .arg_ptr(self.tile_offsets)
                .arg_ptr(self.decode_table)
                .arg_ptr(scales_ptr)
                .arg_ptr(output.offset(out_byte_off))
                .arg_u32(chunk_m_u32)
                .arg_u32(n_u32)
                .arg_u32(k_u32)
                .arg_u32(scale_stride_u32)
                .launch(stream)?;

            row_offset += chunk_m;
        }
        Ok(())
    }
}

/// Lossless tensor codec tag stored per entry in a `FLXL01` binary archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum TensorCodecTag {
    /// Lossless `tANS-BF16` (`atlas_quant::tans_bf16::TansBf16Matrix`).
    TansBf16 = 1,
    /// Lossless `tANS-FP8` (`atlas_quant::tans_fp8::TansFp8Matrix`).
    TansFp8 = 2,
}

impl TensorCodecTag {
    /// Wire byte representation of this codec tag.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for TensorCodecTag {
    type Error = anyhow::Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::TansBf16),
            2 => Ok(Self::TansFp8),
            other => bail!("unknown FLXL01 tensor codec tag: {other}"),
        }
    }
}

/// Validated directory record for one compressed tensor in a `FLXL01` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlxlTensorEntry {
    /// Unique UTF-8 tensor identifier.
    pub name: String,
    /// Codec tag describing the payload encoding.
    pub codec_tag: TensorCodecTag,
    /// Matrix output rows (`N`).
    pub rows: u32,
    /// Matrix input columns (`K`).
    pub cols: u32,
    /// Byte offset of the payload within the `FLXL01` archive.
    pub payload_offset: u64,
    /// Exact byte length of the payload.
    pub payload_len: u64,
    /// SHA-256 digest of the payload bytes.
    pub sha256: [u8; FLXL_SHA256_BYTES],
}

fn sha256_bytes(data: &[u8]) -> [u8; FLXL_SHA256_BYTES] {
    let digest = ring::digest::digest(&SHA256, data);
    let mut out = [0u8; FLXL_SHA256_BYTES];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Serialize a validated [`TansBf16Matrix`] into canonical little-endian `FLXL01` payload bytes.
///
/// # Errors
/// Fails closed if `matrix` fails structural validation or byte length arithmetic overflows.
pub fn encode_tans_bf16_payload(matrix: &TansBf16Matrix) -> Result<Vec<u8>> {
    let _ = validate_tans_matrix(matrix)?;
    let offsets_bytes = matrix
        .tile_offsets
        .len()
        .checked_mul(size_of::<u64>())
        .context("tANS-BF16 payload tile_offsets size overflow")?;
    let total_len = TANS_BF16_PAYLOAD_HEADER_BYTES
        .checked_add(offsets_bytes)
        .and_then(|b| b.checked_add(matrix.exp_blob.len()))
        .and_then(|b| b.checked_add(matrix.sm_bytes.len()))
        .context("tANS-BF16 payload total length overflow")?;

    let mut out = Vec::with_capacity(total_len);
    for &entry in &matrix.tans_table {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    out.extend_from_slice(&(matrix.tile_offsets.len() as u64).to_le_bytes());
    out.extend_from_slice(&(matrix.exp_blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&(matrix.sm_bytes.len() as u64).to_le_bytes());
    for &off in &matrix.tile_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&matrix.exp_blob);
    out.extend_from_slice(&matrix.sm_bytes);
    Ok(out)
}

/// Deserialize and structurally validate a [`TansBf16Matrix`] from canonical `FLXL01` payload bytes.
///
/// # Errors
/// Fails closed on truncated, trailing, overflowing, or structurally invalid payloads.
pub fn decode_tans_bf16_payload(rows: u32, cols: u32, payload: &[u8]) -> Result<TansBf16Matrix> {
    let rows_usize = usize::try_from(rows).context("tANS-BF16 rows exceeds usize")?;
    let cols_usize = usize::try_from(cols).context("tANS-BF16 cols exceeds usize")?;
    let _ = validate_tans_bf16_dims(rows_usize, cols_usize)?;

    ensure!(
        payload.len() >= TANS_BF16_PAYLOAD_HEADER_BYTES,
        "tANS-BF16 payload truncated: {} bytes < header {} bytes",
        payload.len(),
        TANS_BF16_PAYLOAD_HEADER_BYTES
    );

    let lut_bytes_len = TANS_TABLE_SIZE * size_of::<u32>();
    let mut tans_table = [0u32; TANS_TABLE_SIZE];
    for (slot, chunk) in tans_table
        .iter_mut()
        .zip(payload[..lut_bytes_len].chunks_exact(size_of::<u32>()))
    {
        *slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }

    let mut cursor = lut_bytes_len;
    let num_offsets_u64 = read_u64_le(payload, &mut cursor, "num_tile_offsets")?;
    let exp_len_u64 = read_u64_le(payload, &mut cursor, "exp_blob_len")?;
    let sm_len_u64 = read_u64_le(payload, &mut cursor, "sm_bytes_len")?;

    let num_offsets =
        usize::try_from(num_offsets_u64).context("tANS-BF16 num_tile_offsets exceeds usize")?;
    let exp_len = usize::try_from(exp_len_u64).context("tANS-BF16 exp_blob_len exceeds usize")?;
    let sm_len = usize::try_from(sm_len_u64).context("tANS-BF16 sm_bytes_len exceeds usize")?;

    let offsets_bytes = num_offsets
        .checked_mul(size_of::<u64>())
        .context("tANS-BF16 tile_offsets byte count overflow")?;
    let expected_total = cursor
        .checked_add(offsets_bytes)
        .and_then(|b| b.checked_add(exp_len))
        .and_then(|b| b.checked_add(sm_len))
        .context("tANS-BF16 payload section length overflow")?;
    ensure!(
        expected_total == payload.len(),
        "tANS-BF16 payload length mismatch: sections sum to {expected_total} bytes, got {} bytes",
        payload.len()
    );

    let offsets_slice = &payload[cursor..cursor + offsets_bytes];
    cursor += offsets_bytes;
    let mut tile_offsets = Vec::with_capacity(num_offsets);
    for chunk in offsets_slice.chunks_exact(size_of::<u64>()) {
        tile_offsets.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }

    let exp_blob = payload[cursor..cursor + exp_len].to_vec();
    cursor += exp_len;
    let sm_bytes = payload[cursor..cursor + sm_len].to_vec();

    let matrix = TansBf16Matrix {
        rows: rows_usize,
        cols: cols_usize,
        tans_table,
        sm_bytes,
        exp_blob,
        tile_offsets,
    };
    let _ = validate_tans_matrix(&matrix)?;
    Ok(matrix)
}

/// Serialize a validated [`TansFp8Matrix`] (including optional 2D `BF16` block scales) into
/// canonical little-endian `FLXL01` payload bytes.
///
/// # Errors
/// Fails closed if `matrix` fails structural validation or byte length arithmetic overflows.
pub fn encode_tans_fp8_payload(matrix: &TansFp8Matrix) -> Result<Vec<u8>> {
    let _ = validate_tans_fp8_matrix(matrix)?;
    let (flags, bn_u32, bk_u32, scales_slice) = match matrix.block_scales.as_deref() {
        Some(scales) => {
            let (bn_u32, bk_u32, _count) = validate_tans_fp8_block_scales(
                matrix.rows,
                matrix.cols,
                scales,
                matrix.scale_block_n,
                matrix.scale_block_k,
            )?;
            (TANS_FP8_FLAG_HAS_BLOCK_SCALES, bn_u32, bk_u32, scales)
        }
        None => (0u32, 0u32, 0u32, &[][..]),
    };

    let offsets_bytes = matrix
        .tile_offsets
        .len()
        .checked_mul(size_of::<u64>())
        .context("tANS-FP8 payload tile_offsets size overflow")?;
    let scales_bytes = scales_slice
        .len()
        .checked_mul(size_of::<u16>())
        .context("tANS-FP8 payload block_scales size overflow")?;
    let total_len = TANS_FP8_PAYLOAD_HEADER_BYTES
        .checked_add(offsets_bytes)
        .and_then(|b| b.checked_add(matrix.exp_blob.len()))
        .and_then(|b| b.checked_add(matrix.sm_bytes.len()))
        .and_then(|b| b.checked_add(scales_bytes))
        .context("tANS-FP8 payload total length overflow")?;

    let mut out = Vec::with_capacity(total_len);
    for &c in matrix.codebook.counts() {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&bn_u32.to_le_bytes());
    out.extend_from_slice(&bk_u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    out.extend_from_slice(&(matrix.tile_offsets.len() as u64).to_le_bytes());
    out.extend_from_slice(&(matrix.exp_blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&(matrix.sm_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&(scales_slice.len() as u64).to_le_bytes());
    for &off in &matrix.tile_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&matrix.exp_blob);
    out.extend_from_slice(&matrix.sm_bytes);
    for &bits in scales_slice {
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

/// Deserialize and structurally validate a [`TansFp8Matrix`] from canonical `FLXL01` payload bytes.
///
/// # Errors
/// Fails closed on truncated, trailing, overflowing, unknown-flag, bad-codebook, or structurally
/// invalid payloads.
pub fn decode_tans_fp8_payload(rows: u32, cols: u32, payload: &[u8]) -> Result<TansFp8Matrix> {
    let rows_usize = usize::try_from(rows).context("tANS-FP8 rows exceeds usize")?;
    let cols_usize = usize::try_from(cols).context("tANS-FP8 cols exceeds usize")?;
    let _ = validate_tans_fp8_dims(rows_usize, cols_usize)?;

    ensure!(
        payload.len() >= TANS_FP8_PAYLOAD_HEADER_BYTES,
        "tANS-FP8 payload truncated: {} bytes < header {} bytes",
        payload.len(),
        TANS_FP8_PAYLOAD_HEADER_BYTES
    );

    let counts_bytes_len = TANS_FP8_COUNTS_LEN * size_of::<u16>();
    let mut counts = [0u16; TANS_FP8_COUNTS_LEN];
    for (slot, chunk) in counts
        .iter_mut()
        .zip(payload[..counts_bytes_len].chunks_exact(size_of::<u16>()))
    {
        *slot = u16::from_le_bytes([chunk[0], chunk[1]]);
    }
    let codebook = TansCodebook::from_normalized_counts(&counts)
        .map_err(|err| anyhow::anyhow!("corrupt tANS-FP8 codebook counts: {err}"))?;

    let mut cursor = counts_bytes_len;
    let flags = read_u32_le(payload, &mut cursor, "tans_fp8.flags")?;
    ensure!(
        flags & !TANS_FP8_FLAG_HAS_BLOCK_SCALES == 0,
        "unsupported tANS-FP8 payload flags: 0x{flags:08x}"
    );
    let has_block_scales = (flags & TANS_FP8_FLAG_HAS_BLOCK_SCALES) != 0;
    let scale_block_n = read_u32_le(payload, &mut cursor, "tans_fp8.scale_block_n")? as usize;
    let scale_block_k = read_u32_le(payload, &mut cursor, "tans_fp8.scale_block_k")? as usize;
    let reserved = read_u32_le(payload, &mut cursor, "tans_fp8.reserved")?;
    ensure!(
        reserved == 0,
        "tANS-FP8 payload has non-zero reserved word 0x{reserved:08x}"
    );

    let num_offsets_u64 = read_u64_le(payload, &mut cursor, "tans_fp8.num_tile_offsets")?;
    let exp_len_u64 = read_u64_le(payload, &mut cursor, "tans_fp8.exp_blob_len")?;
    let sm_len_u64 = read_u64_le(payload, &mut cursor, "tans_fp8.sm_bytes_len")?;
    let num_scales_u64 = read_u64_le(payload, &mut cursor, "tans_fp8.num_block_scales")?;

    let num_offsets =
        usize::try_from(num_offsets_u64).context("tANS-FP8 num_tile_offsets exceeds usize")?;
    let exp_len = usize::try_from(exp_len_u64).context("tANS-FP8 exp_blob_len exceeds usize")?;
    let sm_len = usize::try_from(sm_len_u64).context("tANS-FP8 sm_bytes_len exceeds usize")?;
    let num_scales =
        usize::try_from(num_scales_u64).context("tANS-FP8 num_block_scales exceeds usize")?;

    if !has_block_scales {
        ensure!(
            num_scales == 0 && scale_block_n == 0 && scale_block_k == 0,
            "tANS-FP8 unscaled payload carries scale metadata (num_scales={num_scales}, block=[{scale_block_n}, {scale_block_k}])"
        );
    }

    let offsets_bytes = num_offsets
        .checked_mul(size_of::<u64>())
        .context("tANS-FP8 tile_offsets byte count overflow")?;
    let scales_bytes = num_scales
        .checked_mul(size_of::<u16>())
        .context("tANS-FP8 block_scales byte count overflow")?;
    let expected_total = cursor
        .checked_add(offsets_bytes)
        .and_then(|b| b.checked_add(exp_len))
        .and_then(|b| b.checked_add(sm_len))
        .and_then(|b| b.checked_add(scales_bytes))
        .context("tANS-FP8 payload section length overflow")?;
    ensure!(
        expected_total == payload.len(),
        "tANS-FP8 payload length mismatch: sections sum to {expected_total} bytes, got {} bytes",
        payload.len()
    );

    let offsets_slice = &payload[cursor..cursor + offsets_bytes];
    cursor += offsets_bytes;
    let mut tile_offsets = Vec::with_capacity(num_offsets);
    for chunk in offsets_slice.chunks_exact(size_of::<u64>()) {
        tile_offsets.push(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }

    let exp_blob = payload[cursor..cursor + exp_len].to_vec();
    cursor += exp_len;
    let sm_bytes = payload[cursor..cursor + sm_len].to_vec();
    cursor += sm_len;

    let block_scales = if has_block_scales {
        let mut scales = Vec::with_capacity(num_scales);
        for chunk in payload[cursor..cursor + scales_bytes].chunks_exact(size_of::<u16>()) {
            scales.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Some(scales)
    } else {
        None
    };

    let matrix = TansFp8Matrix {
        rows: rows_usize,
        cols: cols_usize,
        codebook,
        exp_blob,
        tile_offsets,
        sm_bytes,
        block_scales,
        scale_block_n,
        scale_block_k,
    };
    let _ = validate_tans_fp8_matrix(&matrix)?;
    Ok(matrix)
}

/// Streaming writer for SHA-256-authenticated `FLXL01` binary archives.
///
/// Writes a zeroed 32-byte preamble initially and only writes [`FLXL_MAGIC`] on [`Self::finish`],
/// ensuring partially written or aborted archives fail closed on read.
#[derive(Debug)]
pub struct TansLosslessPackWriter<W: Write + Seek> {
    writer: W,
    entries: Vec<FlxlTensorEntry>,
    seen_names: HashSet<String>,
    cursor: u64,
}

impl TansLosslessPackWriter<BufWriter<File>> {
    /// Create a new `FLXL01` archive file at `path`.
    ///
    /// # Errors
    /// Returns an error if creating the file or writing the initial placeholder preamble fails.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::create(path_ref)
            .with_context(|| format!("creating FLXL01 archive {}", path_ref.display()))?;
        Self::new(BufWriter::new(file))
    }
}

impl<W: Write + Seek> TansLosslessPackWriter<W> {
    /// Initialize a new `FLXL01` writer over any seekable byte sink.
    ///
    /// # Errors
    /// Returns an error if writing the placeholder preamble fails.
    pub fn new(mut writer: W) -> Result<Self> {
        writer
            .seek(SeekFrom::Start(0))
            .context("seeking FLXL01 writer to start")?;
        writer
            .write_all(&[0u8; FLXL_PREAMBLE_BYTES])
            .context("writing FLXL01 placeholder preamble")?;
        Ok(Self {
            writer,
            entries: Vec::new(),
            seen_names: HashSet::new(),
            cursor: FLXL_PREAMBLE_BYTES as u64,
        })
    }

    /// Number of tensors appended to this archive so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no tensors have been appended yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Append a named [`TansBf16Matrix`] tensor under [`TensorCodecTag::TansBf16`].
    ///
    /// # Errors
    /// Fails closed if the tensor name is empty/duplicate/too long, the archive exceeds
    /// [`FLXL_MAX_TENSORS`], `matrix` fails validation, or writing fails.
    pub fn add_tans_bf16(&mut self, name: &str, matrix: &TansBf16Matrix) -> Result<()> {
        let (rows_u32, cols_u32, _elems, _raw) = validate_tans_matrix(matrix)?;
        let payload = encode_tans_bf16_payload(matrix)?;
        self.add_raw_tensor(name, TensorCodecTag::TansBf16, rows_u32, cols_u32, &payload)
    }

    /// Append a named [`TansFp8Matrix`] tensor (with optional 2D `BF16` block scales) under
    /// [`TensorCodecTag::TansFp8`].
    ///
    /// # Errors
    /// Fails closed if the tensor name is empty/duplicate/too long, the archive exceeds
    /// [`FLXL_MAX_TENSORS`], `matrix` fails validation, or writing fails.
    pub fn add_tans_fp8_tensor(&mut self, name: &str, matrix: &TansFp8Matrix) -> Result<()> {
        let (rows_u32, cols_u32, _raw) = validate_tans_fp8_matrix(matrix)?;
        let payload = encode_tans_fp8_payload(matrix)?;
        self.add_raw_tensor(name, TensorCodecTag::TansFp8, rows_u32, cols_u32, &payload)
    }

    /// Append a named pre-encoded tensor payload with explicit codec tag and shape.
    ///
    /// Computes the payload's SHA-256 digest and aligns the payload offset to 16 bytes.
    ///
    /// # Errors
    /// Fails closed on empty/oversized/duplicate names, tensor count overflow, zero dimensions,
    /// or underlying I/O failure.
    pub fn add_raw_tensor(
        &mut self,
        name: &str,
        codec_tag: TensorCodecTag,
        rows: u32,
        cols: u32,
        payload: &[u8],
    ) -> Result<()> {
        ensure!(!name.is_empty(), "FLXL01 tensor name must not be empty");
        ensure!(
            name.len() <= FLXL_MAX_NAME_BYTES,
            "FLXL01 tensor name length {} exceeds limit {FLXL_MAX_NAME_BYTES}",
            name.len()
        );
        ensure!(
            self.entries.len() < FLXL_MAX_TENSORS,
            "FLXL01 archive tensor count exceeds maximum {FLXL_MAX_TENSORS}"
        );
        ensure!(
            !self.seen_names.contains(name),
            "duplicate FLXL01 tensor name {name:?}"
        );
        ensure!(
            rows > 0 && cols > 0,
            "FLXL01 tensor {name:?} must have non-zero shape, got [{rows}, {cols}]"
        );

        let aligned_cursor = align_up_u64(self.cursor, FLXL_PAYLOAD_ALIGN as u64)
            .context("FLXL01 payload offset alignment overflow")?;
        let pad_len = usize::try_from(aligned_cursor - self.cursor)
            .context("FLXL01 alignment pad length overflow")?;
        if pad_len > 0 {
            let zeros = [0u8; FLXL_PAYLOAD_ALIGN];
            self.writer
                .write_all(&zeros[..pad_len])
                .context("writing FLXL01 alignment padding")?;
            self.cursor = aligned_cursor;
        }

        let payload_offset = self.cursor;
        let payload_len = u64::try_from(payload.len()).context("FLXL01 payload length overflow")?;
        let next_cursor = payload_offset
            .checked_add(payload_len)
            .context("FLXL01 file offset overflow")?;
        let sha256 = sha256_bytes(payload);

        self.writer
            .write_all(payload)
            .with_context(|| format!("writing FLXL01 payload for {name:?}"))?;
        self.cursor = next_cursor;

        let owned_name = name.to_owned();
        self.seen_names.insert(owned_name.clone());
        self.entries.push(FlxlTensorEntry {
            name: owned_name,
            codec_tag,
            rows,
            cols,
            payload_offset,
            payload_len,
            sha256,
        });
        Ok(())
    }

    /// Finalize the archive by appending the SHA-256-authenticated directory, writing the
    /// [`FLXL_MAGIC`] preamble at offset 0, and flushing the sink.
    ///
    /// # Errors
    /// Fails closed if the serialized directory exceeds [`FLXL_MAX_HEADER_BYTES`] or any I/O
    /// operation fails.
    pub fn finish(mut self) -> Result<W> {
        let mut dir_bytes = Vec::new();
        for entry in &self.entries {
            let name_bytes = entry.name.as_bytes();
            let name_len =
                u32::try_from(name_bytes.len()).context("FLXL01 tensor name length exceeds u32")?;
            dir_bytes.extend_from_slice(&name_len.to_le_bytes());
            dir_bytes.extend_from_slice(name_bytes);
            dir_bytes.push(entry.codec_tag.as_u8());
            dir_bytes.extend_from_slice(&[0u8; 3]);
            dir_bytes.extend_from_slice(&entry.rows.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.cols.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.payload_offset.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.payload_len.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.sha256);
        }
        let dir_sha256 = sha256_bytes(&dir_bytes);
        dir_bytes.extend_from_slice(&dir_sha256);

        ensure!(
            dir_bytes.len() <= FLXL_MAX_HEADER_BYTES,
            "FLXL01 directory length {} exceeds maximum {FLXL_MAX_HEADER_BYTES} bytes",
            dir_bytes.len()
        );

        let directory_offset = self.cursor;
        let directory_len =
            u64::try_from(dir_bytes.len()).context("FLXL01 directory length overflow")?;
        let _end_offset = directory_offset
            .checked_add(directory_len)
            .context("FLXL01 archive end offset overflow")?;

        self.writer
            .write_all(&dir_bytes)
            .context("writing FLXL01 directory")?;

        let tensor_count =
            u32::try_from(self.entries.len()).context("FLXL01 tensor count exceeds u32")?;
        let mut preamble = [0u8; FLXL_PREAMBLE_BYTES];
        preamble[0..8].copy_from_slice(FLXL_MAGIC);
        preamble[8..12].copy_from_slice(&FLXL_VERSION.to_le_bytes());
        preamble[12..16].copy_from_slice(&tensor_count.to_le_bytes());
        preamble[16..24].copy_from_slice(&directory_offset.to_le_bytes());
        preamble[24..32].copy_from_slice(&directory_len.to_le_bytes());

        self.writer
            .seek(SeekFrom::Start(0))
            .context("seeking FLXL01 writer to preamble")?;
        self.writer
            .write_all(&preamble)
            .context("writing FLXL01 preamble")?;
        self.writer.flush().context("flushing FLXL01 archive")?;
        Ok(self.writer)
    }
}

/// Fail-closed reader for SHA-256-authenticated `FLXL01` binary archives.
#[derive(Debug)]
pub struct TansLosslessPackReader<R: Read + Seek> {
    reader: R,
    entries: Vec<FlxlTensorEntry>,
    index: HashMap<String, usize>,
}

impl TansLosslessPackReader<File> {
    /// Open and validate a `FLXL01` archive file from disk.
    ///
    /// # Errors
    /// Fails closed on I/O errors, bad magic/version, oversized/truncated/tampered headers,
    /// unknown codec tags, duplicate names, or out-of-bounds payload spans.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("opening FLXL01 archive {}", path_ref.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("reading metadata for FLXL01 archive {}", path_ref.display()))?
            .len();
        Self::from_reader(file, file_len)
            .with_context(|| format!("parsing FLXL01 archive {}", path_ref.display()))
    }
}

impl<'a> TansLosslessPackReader<Cursor<&'a [u8]>> {
    /// Parse and validate an in-memory `FLXL01` archive slice.
    ///
    /// # Errors
    /// Fails closed on malformed, truncated, or tampered archive bytes.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        let file_len = u64::try_from(bytes.len()).context("FLXL01 byte slice length overflow")?;
        Self::from_reader(Cursor::new(bytes), file_len)
    }
}

impl<R: Read + Seek> TansLosslessPackReader<R> {
    /// Parse and validate a `FLXL01` archive from any seekable reader with known `file_len`.
    ///
    /// # Errors
    /// Fails closed on bad magic/version, header bounds violations, directory SHA-256 mismatch,
    /// unknown codec tags, duplicate names, or invalid payload spans.
    pub fn from_reader(mut reader: R, file_len: u64) -> Result<Self> {
        ensure!(
            file_len >= FLXL_PREAMBLE_BYTES as u64,
            "FLXL01 archive too short ({file_len} bytes < {FLXL_PREAMBLE_BYTES})"
        );
        reader
            .seek(SeekFrom::Start(0))
            .context("seeking to FLXL01 preamble")?;
        let mut preamble = [0u8; FLXL_PREAMBLE_BYTES];
        reader
            .read_exact(&mut preamble)
            .context("reading FLXL01 preamble")?;

        ensure!(
            &preamble[0..8] == FLXL_MAGIC,
            "invalid FLXL01 magic bytes: {:?}",
            &preamble[0..8]
        );
        let version = u32::from_le_bytes([preamble[8], preamble[9], preamble[10], preamble[11]]);
        ensure!(
            version == FLXL_VERSION,
            "unsupported FLXL01 archive version {version} (expected {FLXL_VERSION})"
        );
        let tensor_count =
            u32::from_le_bytes([preamble[12], preamble[13], preamble[14], preamble[15]]) as usize;
        ensure!(
            tensor_count <= FLXL_MAX_TENSORS,
            "FLXL01 tensor count {tensor_count} exceeds maximum {FLXL_MAX_TENSORS}"
        );
        let directory_offset = u64::from_le_bytes([
            preamble[16],
            preamble[17],
            preamble[18],
            preamble[19],
            preamble[20],
            preamble[21],
            preamble[22],
            preamble[23],
        ]);
        let directory_len_u64 = u64::from_le_bytes([
            preamble[24],
            preamble[25],
            preamble[26],
            preamble[27],
            preamble[28],
            preamble[29],
            preamble[30],
            preamble[31],
        ]);

        ensure!(
            directory_offset >= FLXL_PREAMBLE_BYTES as u64,
            "FLXL01 directory_offset {directory_offset} overlaps preamble"
        );
        ensure!(
            directory_len_u64 >= FLXL_SHA256_BYTES as u64
                && directory_len_u64 <= FLXL_MAX_HEADER_BYTES as u64,
            "FLXL01 directory_len {directory_len_u64} out of bounds {FLXL_SHA256_BYTES}..={FLXL_MAX_HEADER_BYTES}"
        );
        let directory_end = directory_offset
            .checked_add(directory_len_u64)
            .context("FLXL01 directory end offset overflow")?;
        ensure!(
            directory_end == file_len,
            "FLXL01 directory span [{directory_offset}..{directory_end}) does not match file length {file_len}"
        );

        let directory_len =
            usize::try_from(directory_len_u64).context("FLXL01 directory_len exceeds usize")?;
        reader
            .seek(SeekFrom::Start(directory_offset))
            .context("seeking to FLXL01 directory")?;
        let mut dir_buf = vec![0u8; directory_len];
        reader
            .read_exact(&mut dir_buf)
            .context("reading FLXL01 directory")?;

        let dir_body_len = dir_buf.len() - FLXL_SHA256_BYTES;
        let dir_body = &dir_buf[..dir_body_len];
        let expected_dir_sha = &dir_buf[dir_body_len..];
        let actual_dir_sha = sha256_bytes(dir_body);
        ensure!(
            actual_dir_sha.as_slice() == expected_dir_sha,
            "FLXL01 directory SHA-256 verification failed"
        );

        let mut entries = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);
        let mut cursor = 0usize;

        for idx in 0..tensor_count {
            let name_len = read_u32_le(dir_body, &mut cursor, "entry.name_len")? as usize;
            ensure!(
                name_len > 0 && name_len <= FLXL_MAX_NAME_BYTES,
                "FLXL01 entry[{idx}] name_len={name_len} out of bounds 1..={FLXL_MAX_NAME_BYTES}"
            );
            let name_end = cursor
                .checked_add(name_len)
                .filter(|&end| end <= dir_body.len())
                .with_context(|| format!("FLXL01 entry[{idx}] name extends past directory"))?;
            let name = std::str::from_utf8(&dir_body[cursor..name_end])
                .with_context(|| format!("FLXL01 entry[{idx}] name is not valid UTF-8"))?
                .to_owned();
            cursor = name_end;

            let fixed_end = cursor
                .checked_add(FLXL_FIXED_ENTRY_BYTES)
                .filter(|&end| end <= dir_body.len())
                .with_context(|| {
                    format!("FLXL01 entry[{idx}] ({name:?}) truncated in fixed metadata")
                })?;
            let _ = fixed_end;

            let codec_byte = dir_body[cursor];
            let reserved = [
                dir_body[cursor + 1],
                dir_body[cursor + 2],
                dir_body[cursor + 3],
            ];
            cursor += 4;
            ensure!(
                reserved == [0, 0, 0],
                "FLXL01 entry[{idx}] ({name:?}) has non-zero reserved bytes {reserved:?}"
            );
            let codec_tag = TensorCodecTag::try_from(codec_byte)
                .with_context(|| format!("FLXL01 entry[{idx}] ({name:?})"))?;

            let rows = read_u32_le(dir_body, &mut cursor, "entry.rows")?;
            let cols = read_u32_le(dir_body, &mut cursor, "entry.cols")?;
            let payload_offset = read_u64_le(dir_body, &mut cursor, "entry.payload_offset")?;
            let payload_len = read_u64_le(dir_body, &mut cursor, "entry.payload_len")?;
            let mut sha256 = [0u8; FLXL_SHA256_BYTES];
            sha256.copy_from_slice(&dir_body[cursor..cursor + FLXL_SHA256_BYTES]);
            cursor += FLXL_SHA256_BYTES;

            ensure!(
                rows > 0 && cols > 0,
                "FLXL01 entry[{idx}] ({name:?}) has zero dimension [{rows}, {cols}]"
            );
            ensure!(
                payload_offset >= FLXL_PREAMBLE_BYTES as u64,
                "FLXL01 entry[{idx}] ({name:?}) payload_offset {payload_offset} overlaps preamble"
            );
            let payload_end = payload_offset
                .checked_add(payload_len)
                .with_context(|| format!("FLXL01 entry[{idx}] ({name:?}) payload end overflow"))?;
            ensure!(
                payload_end <= directory_offset,
                "FLXL01 entry[{idx}] ({name:?}) payload [{payload_offset}..{payload_end}) exceeds directory_offset {directory_offset}"
            );
            let _ = usize::try_from(payload_len).with_context(|| {
                format!("FLXL01 entry[{idx}] ({name:?}) payload_len {payload_len} exceeds usize")
            })?;
            ensure!(
                !index.contains_key(&name),
                "duplicate tensor name {name:?} in FLXL01 directory"
            );

            index.insert(name.clone(), entries.len());
            entries.push(FlxlTensorEntry {
                name,
                codec_tag,
                rows,
                cols,
                payload_offset,
                payload_len,
                sha256,
            });
        }

        ensure!(
            cursor == dir_body.len(),
            "FLXL01 directory has {} unparsed trailing bytes",
            dir_body.len() - cursor
        );

        Ok(Self {
            reader,
            entries,
            index,
        })
    }

    /// Number of tensors recorded in this archive.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this archive contains zero tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All validated tensor entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[FlxlTensorEntry] {
        &self.entries
    }

    /// Look up metadata for tensor `name`.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&FlxlTensorEntry> {
        self.index.get(name).map(|&i| &self.entries[i])
    }

    /// Returns `true` if tensor `name` is present in this archive.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Read and SHA-256-verify the raw payload bytes for tensor `name`.
    ///
    /// # Errors
    /// Fails closed if `name` is absent, reading fails, or SHA-256 verification fails.
    pub fn read_raw_payload(&mut self, name: &str) -> Result<(FlxlTensorEntry, Vec<u8>)> {
        let entry = self
            .entry(name)
            .cloned()
            .with_context(|| format!("tensor {name:?} not found in FLXL01 archive"))?;
        let payload_len = usize::try_from(entry.payload_len)
            .with_context(|| format!("FLXL01 payload_len overflow for {name:?}"))?;
        self.reader
            .seek(SeekFrom::Start(entry.payload_offset))
            .with_context(|| format!("seeking to FLXL01 payload for {name:?}"))?;
        let mut payload = vec![0u8; payload_len];
        self.reader
            .read_exact(&mut payload)
            .with_context(|| format!("reading FLXL01 payload for {name:?}"))?;

        let actual_sha = sha256_bytes(&payload);
        ensure!(
            actual_sha == entry.sha256,
            "SHA-256 verification failed for FLXL01 tensor {name:?}"
        );
        Ok((entry, payload))
    }

    /// Read, SHA-256-verify, and decode a [`TansBf16Matrix`] tensor from this archive.
    ///
    /// # Errors
    /// Fails closed if `name` is absent, its codec tag is not [`TensorCodecTag::TansBf16`],
    /// SHA-256 verification fails, or the payload fails structural validation.
    pub fn read_tans_bf16(&mut self, name: &str) -> Result<TansBf16Matrix> {
        let (entry, payload) = self.read_raw_payload(name)?;
        ensure!(
            entry.codec_tag == TensorCodecTag::TansBf16,
            "FLXL01 tensor {name:?} has codec {:?}, expected {:?}",
            entry.codec_tag,
            TensorCodecTag::TansBf16
        );
        decode_tans_bf16_payload(entry.rows, entry.cols, &payload)
            .with_context(|| format!("decoding tANS-BF16 tensor {name:?}"))
    }

    /// Read, SHA-256-verify, decode, and upload a [`TansBf16GpuWeight`] directly to GPU memory.
    ///
    /// # Errors
    /// Propagates archive read, SHA-256, decode, or GPU upload failures.
    pub fn load_tans_bf16_gpu(
        &mut self,
        name: &str,
        gpu: &dyn GpuBackend,
    ) -> Result<TansBf16GpuWeight> {
        let matrix = self.read_tans_bf16(name)?;
        TansBf16GpuWeight::upload(gpu, &matrix)
            .with_context(|| format!("uploading FLXL01 tensor {name:?} to GPU"))
    }

    /// Read, SHA-256-verify, and decode a [`TansFp8Matrix`] tensor (including optional 2D `BF16`
    /// block scales) from this archive.
    ///
    /// # Errors
    /// Fails closed if `name` is absent, its codec tag is not [`TensorCodecTag::TansFp8`],
    /// SHA-256 verification fails, or the payload fails structural validation.
    pub fn read_tans_fp8_tensor(&mut self, name: &str) -> Result<TansFp8Matrix> {
        let (entry, payload) = self.read_raw_payload(name)?;
        ensure!(
            entry.codec_tag == TensorCodecTag::TansFp8,
            "FLXL01 tensor {name:?} has codec {:?}, expected {:?}",
            entry.codec_tag,
            TensorCodecTag::TansFp8
        );
        decode_tans_fp8_payload(entry.rows, entry.cols, &payload)
            .with_context(|| format!("decoding tANS-FP8 tensor {name:?}"))
    }

    /// Read, SHA-256-verify, decode, and upload a [`TansFp8GpuWeight`] directly to GPU memory.
    ///
    /// # Errors
    /// Propagates archive read, SHA-256, decode, or GPU upload failures.
    pub fn load_tans_fp8_gpu(
        &mut self,
        name: &str,
        gpu: &dyn GpuBackend,
    ) -> Result<TansFp8GpuWeight> {
        let matrix = self.read_tans_fp8_tensor(name)?;
        TansFp8GpuWeight::upload(gpu, &matrix)
            .with_context(|| format!("uploading FLXL01 tANS-FP8 tensor {name:?} to GPU"))
    }
}

fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

fn read_u32_le(buf: &[u8], cursor: &mut usize, field: &str) -> Result<u32> {
    let end = cursor
        .checked_add(4)
        .filter(|&e| e <= buf.len())
        .with_context(|| format!("truncated FLXL01 field {field}"))?;
    let val = u32::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_u64_le(buf: &[u8], cursor: &mut usize, field: &str) -> Result<u64> {
    let end = cursor
        .checked_add(8)
        .filter(|&e| e <= buf.len())
        .with_context(|| format!("truncated FLXL01 field {field}"))?;
    let val = u64::from_le_bytes([
        buf[*cursor],
        buf[*cursor + 1],
        buf[*cursor + 2],
        buf[*cursor + 3],
        buf[*cursor + 4],
        buf[*cursor + 5],
        buf[*cursor + 6],
        buf[*cursor + 7],
    ]);
    *cursor = end;
    Ok(val)
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use atlas_core::config::ModelConfig;
    use spark_runtime::buffers::BufferArena;
    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;
    use crate::layer::ForwardContext;
    use crate::layers::dense_ffn::{DenseFfnLayer, DenseFfnWeights, FfnActivation};
    use crate::weight_map::eym_sidecar::{
        EYM_SPIKE_KERNEL_MODULE, EYM_SPIKE_U_ADD_KERNEL, EYM_SPIKE_VT_PROJ_KERNEL, EymSpikeScratch,
        EymSpikeWeights,
    };
    use crate::weight_map::{DenseWeight, QuantizedWeight};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_synthetic_bf16(seed: u64, len: usize) -> Vec<u16> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Realistic trained-LLM-like narrow exponent distribution around BF16 2^-6..2^-2.
            let bucket = ((x >> 56) & 0x7) as u16;
            let exp: u16 = match bucket {
                0..=3 => 121,
                4..=5 => 122,
                6 => 120,
                _ => 123,
            };
            let sign = ((x >> 63) & 1) as u16;
            let mant = ((x >> 48) & 0x7F) as u16;
            out.push((sign << 15) | (exp << 7) | mant);
        }
        out
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecordedArg {
        Buffer(DevicePtr),
        Bytes(Vec<u8>),
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedLaunch {
        module: String,
        func_name: String,
        func: u64,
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
    }

    impl RecordingGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                kernel_ids: Mutex::new(HashMap::new()),
                kernel_names: Mutex::new(HashMap::new()),
                next_kernel: AtomicU64::new(100),
                launches: Mutex::new(Vec::new()),
                missing_kernels: Mutex::new(HashSet::new()),
            }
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
                    func: func.0,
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

    fn temp_archive_path(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "flux_flxl01_{tag}_{}_{}.flxl",
            std::process::id(),
            id
        ))
    }

    #[test]
    fn env_helpers_parse_expected_values() {
        assert!(!parse_env_bool(None));
        assert!(!parse_env_bool(Some("")));
        assert!(!parse_env_bool(Some("0")));
        assert!(!parse_env_bool(Some("false")));
        assert!(!parse_env_bool(Some("no")));
        assert!(parse_env_bool(Some("1")));
        assert!(parse_env_bool(Some("true")));
        assert!(parse_env_bool(Some("YES")));
        assert!(parse_env_bool(Some("  True  ")));

        assert_eq!(parse_env_pack_path(None).expect("none"), None);
        assert_eq!(
            parse_env_pack_path(Some(OsString::from("  \t "))).expect("empty"),
            None
        );
        assert_eq!(
            parse_env_pack_path(Some(OsString::from(" /tmp/model.flxl "))).expect("path"),
            Some(PathBuf::from("/tmp/model.flxl"))
        );
    }

    #[test]
    fn flxl01_roundtrip_multiple_tensors_and_fp8_tag_on_disk() {
        let w0_bits = make_synthetic_bf16(0x1111, 13 * 288);
        let w1_bits = make_synthetic_bf16(0x2222, 64 * 256);
        let mat0 = TansBf16Matrix::compress_bf16_bits(&w0_bits, 13, 288).expect("compress mat0");
        let mat1 = TansBf16Matrix::compress_bf16_bits(&w1_bits, 64, 256).expect("compress mat1");
        let fp8_stub = vec![0xA5u8; 48];

        let path = temp_archive_path("roundtrip");
        {
            let mut writer = TansLosslessPackWriter::create(&path).expect("create flxl");
            assert!(writer.is_empty());
            writer
                .add_tans_bf16("model.layers.0.mlp.gate_proj.weight", &mat0)
                .expect("add mat0");
            writer
                .add_tans_bf16("model.layers.0.mlp.down_proj.weight", &mat1)
                .expect("add mat1");
            writer
                .add_raw_tensor(
                    "model.layers.0.mlp.fp8_reserved",
                    TensorCodecTag::TansFp8,
                    4,
                    32,
                    &fp8_stub,
                )
                .expect("add fp8 stub");
            assert_eq!(writer.len(), 3);
            let _ = writer.finish().expect("finish flxl");
        }

        let mut reader = TansLosslessPackReader::open(&path).expect("open flxl");
        assert_eq!(reader.len(), 3);
        assert!(!reader.is_empty());
        assert!(reader.contains("model.layers.0.mlp.gate_proj.weight"));
        assert!(!reader.contains("missing.weight"));

        let e0 = reader
            .entry("model.layers.0.mlp.gate_proj.weight")
            .expect("entry 0");
        assert_eq!(e0.codec_tag, TensorCodecTag::TansBf16);
        assert_eq!((e0.rows, e0.cols), (13, 288));
        assert_eq!(e0.payload_offset % (FLXL_PAYLOAD_ALIGN as u64), 0);

        let dec0 = reader
            .read_tans_bf16("model.layers.0.mlp.gate_proj.weight")
            .expect("read mat0");
        assert_eq!(dec0, mat0);
        assert_eq!(dec0.decompress_bf16_bits().expect("decompress 0"), w0_bits);

        let dec1 = reader
            .read_tans_bf16("model.layers.0.mlp.down_proj.weight")
            .expect("read mat1");
        assert_eq!(dec1, mat1);
        assert_eq!(dec1.decompress_bf16_bits().expect("decompress 1"), w1_bits);

        let (fp8_entry, fp8_bytes) = reader
            .read_raw_payload("model.layers.0.mlp.fp8_reserved")
            .expect("read fp8 raw");
        assert_eq!(fp8_entry.codec_tag, TensorCodecTag::TansFp8);
        assert_eq!(fp8_bytes, fp8_stub);

        // Requesting TansBf16 decode on a TansFp8 tensor fails closed.
        assert!(
            reader
                .read_tans_bf16("model.layers.0.mlp.fp8_reserved")
                .is_err()
        );

        // Direct GPU upload from archive works and frees cleanly.
        let gpu = MockGpuBackend::new();
        let gpu_w = reader
            .load_tans_bf16_gpu("model.layers.0.mlp.down_proj.weight", &gpu)
            .expect("load gpu");
        assert_eq!(gpu.alloc_count(), 4);
        gpu_w.free(&gpu).expect("free gpu");
        assert_eq!(gpu.alloc_count(), 0);
        assert_eq!(gpu.invalid_free_count(), 0);

        let _ = std::fs::remove_file(&path);
    }

    fn build_valid_archive_bytes() -> Vec<u8> {
        let bits = make_synthetic_bf16(0xCAFE_BABE, 8 * 64);
        let mat = TansBf16Matrix::compress_bf16_bits(&bits, 8, 64).expect("compress");
        let mut writer = TansLosslessPackWriter::new(Cursor::new(Vec::new())).expect("new writer");
        writer.add_tans_bf16("w0", &mat).expect("add w0");
        writer.finish().expect("finish").into_inner()
    }

    #[test]
    fn flxl01_detects_sha256_tampering_in_payload_and_directory() {
        let valid = build_valid_archive_bytes();

        // 1. Flip one byte inside the tensor payload -> open succeeds (directory intact),
        //    but read_tans_bf16 MUST fail SHA-256 verification.
        let mut tampered_payload = valid.clone();
        tampered_payload[FLXL_PREAMBLE_BYTES + 17] ^= 0x01;
        let mut reader = TansLosslessPackReader::from_bytes(&tampered_payload).expect("dir ok");
        let err = reader.read_tans_bf16("w0").unwrap_err();
        assert!(
            format!("{err:#}").contains("SHA-256"),
            "expected SHA-256 error, got: {err:#}"
        );

        // 2. Flip one byte inside the directory metadata -> open MUST fail directory SHA-256.
        let dir_offset = u64::from_le_bytes(valid[16..24].try_into().expect("8 bytes")) as usize;
        let mut tampered_dir = valid.clone();
        tampered_dir[dir_offset + 2] ^= 0x80;
        let err = TansLosslessPackReader::from_bytes(&tampered_dir).unwrap_err();
        assert!(
            format!("{err:#}").contains("directory SHA-256"),
            "expected directory SHA-256 error, got: {err:#}"
        );
    }

    #[test]
    fn flxl01_rejects_malformed_truncated_oversized_and_unknown_codec_archives() {
        let valid = build_valid_archive_bytes();

        // Truncated preamble.
        assert!(TansLosslessPackReader::from_bytes(&valid[..12]).is_err());

        // Truncated payload / directory.
        assert!(TansLosslessPackReader::from_bytes(&valid[..valid.len() - 5]).is_err());

        // Trailing garbage past directory.
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(TansLosslessPackReader::from_bytes(&trailing).is_err());

        // Unknown magic.
        let mut bad_magic = valid.clone();
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        assert!(TansLosslessPackReader::from_bytes(&bad_magic).is_err());

        // Unsupported version.
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(TansLosslessPackReader::from_bytes(&bad_ver).is_err());

        // Excessive tensor count (> FLXL_MAX_TENSORS).
        let mut too_many = valid.clone();
        too_many[12..16].copy_from_slice(&((FLXL_MAX_TENSORS as u32) + 1).to_le_bytes());
        assert!(TansLosslessPackReader::from_bytes(&too_many).is_err());

        // Oversized header (> FLXL_MAX_HEADER_BYTES).
        let mut huge_dir = valid.clone();
        huge_dir[24..32].copy_from_slice(&((FLXL_MAX_HEADER_BYTES as u64) + 1).to_le_bytes());
        assert!(TansLosslessPackReader::from_bytes(&huge_dir).is_err());

        // Unknown codec tag with re-signed directory SHA-256 so we specifically hit codec validation.
        let dir_offset = u64::from_le_bytes(valid[16..24].try_into().expect("8 bytes")) as usize;
        let dir_len = u64::from_le_bytes(valid[24..32].try_into().expect("8 bytes")) as usize;
        let mut bad_codec = valid.clone();
        // Entry "w0" layout in dir_body: name_len(4) + "w0"(2) + codec_tag(1).
        bad_codec[dir_offset + 6] = 99u8;
        let new_sha = sha256_bytes(&bad_codec[dir_offset..dir_offset + dir_len - 32]);
        bad_codec[dir_offset + dir_len - 32..dir_offset + dir_len].copy_from_slice(&new_sha);
        let err = TansLosslessPackReader::from_bytes(&bad_codec).unwrap_err();
        assert!(
            format!("{err:#}").contains("unknown FLXL01 tensor codec tag"),
            "expected unknown codec error, got: {err:#}"
        );

        // Unfinished writer (dropped before finish) has zeroed magic and fails closed.
        let mut unfinished_buf = Cursor::new(Vec::new());
        {
            let mut w = TansLosslessPackWriter::new(&mut unfinished_buf).expect("init writer");
            w.add_raw_tensor("t0", TensorCodecTag::TansFp8, 4, 32, &[1, 2, 3, 4])
                .expect("add");
        }
        assert!(TansLosslessPackReader::from_bytes(unfinished_buf.get_ref()).is_err());

        // Duplicate name rejected at write time.
        let mut dup_writer =
            TansLosslessPackWriter::new(Cursor::new(Vec::new())).expect("new writer");
        dup_writer
            .add_raw_tensor("dup", TensorCodecTag::TansFp8, 4, 32, &[1, 2])
            .expect("first");
        assert!(
            dup_writer
                .add_raw_tensor("dup", TensorCodecTag::TansFp8, 4, 32, &[3, 4])
                .is_err()
        );
    }

    #[test]
    fn gpu_upload_launch_abi_and_oom_rollback() {
        // Non-multiple-of-4 rows (13) and multi-K-tile cols (2304 = 2048 + 256) to exercise
        // exact grid rounding across all three CUDA kernels.
        let n = 13usize;
        let k = 2304usize;
        let bf16_bits = make_synthetic_bf16(0x5A5A_1234, n * k);
        let mat = TansBf16Matrix::compress_bf16_bits(&bf16_bits, n, k).expect("compress");

        let gpu = RecordingGpu::new();
        let weight = TansBf16GpuWeight::upload(&gpu, &mat).expect("upload");
        assert_eq!(gpu.inner.alloc_count(), 4);
        assert_eq!(weight.n, n);
        assert_eq!(weight.k, k);
        assert_eq!(weight.raw_bf16_bytes, n * k * 2);
        assert!(weight.exp_blob_len >= mat.exp_blob.len());
        assert_eq!(weight.exp_blob_len % EXP_BLOB_UPLOAD_ALIGN, 0);
        assert!(weight.effective_bpw() > 8.0 && weight.effective_bpw() < 15.0);
        assert!(weight.saved_bytes() > 0);

        // Verify uploaded device buffer contents match host wire layout exactly.
        assert_eq!(
            gpu.inner.read_alloc(weight.sm_bytes).as_deref(),
            Some(mat.sm_bytes.as_slice())
        );
        let dev_exp = gpu.inner.read_alloc(weight.exp_blob).expect("dev exp_blob");
        assert_eq!(&dev_exp[..mat.exp_blob.len()], mat.exp_blob.as_slice());
        assert!(dev_exp[mat.exp_blob.len()..].iter().all(|&b| b == 0));
        let dev_lut = gpu
            .inner
            .read_alloc(weight.decode_table)
            .expect("dev decode_table");
        assert_eq!(dev_lut.len(), TANS_TABLE_SIZE * 4);
        assert_eq!(
            u32::from_le_bytes(dev_lut[0..4].try_into().expect("4 bytes")),
            mat.tans_table[0]
        );
        let dev_offs = gpu
            .inner
            .read_alloc(weight.tile_offsets)
            .expect("dev tile_offsets");
        assert_eq!(dev_offs.len(), mat.tile_offsets.len() * 8);
        assert_eq!(
            u64::from_le_bytes(dev_offs[8..16].try_into().expect("8 bytes")),
            mat.tile_offsets[1]
        );

        let gemv_bf16_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_KERNEL)
            .expect("gemv_bf16 kernel");
        let gemv_fp32_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_FP32OUT_KERNEL)
            .expect("gemv_fp32 kernel");
        let dequant_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_DEQUANT_KERNEL)
            .expect("dequant kernel");

        let input = gpu.alloc(3 * k * 2).expect("input");
        let out_bf16 = gpu.alloc(3 * n * 2).expect("out_bf16");
        let out_f32 = gpu.alloc(n * 4).expect("out_f32");
        let dequant_out = gpu.alloc(n * k * 2).expect("dequant_out");

        // 1. M=1 BF16 GEMV
        weight
            .gemv_bf16(&gpu, gemv_bf16_k, input, out_bf16, 11)
            .expect("gemv_bf16");
        // 2. M=3 batched BF16 GEMV
        weight
            .gemv_bf16_batched(&gpu, gemv_bf16_k, input, out_bf16, 3, 12)
            .expect("gemv_bf16_batched");
        // 3. M=1 FP32-out GEMV
        weight
            .gemv_fp32out(&gpu, gemv_fp32_k, input, out_f32, 13)
            .expect("gemv_fp32out");
        // 4. Dequant BF16
        weight
            .dequant_bf16(&gpu, dequant_k, dequant_out, 14)
            .expect("dequant_bf16");

        let launches = gpu.take_launches();
        assert_eq!(launches.len(), 4);

        // num_row_tiles = ceil(13 / 4) = 4; GEMV grid.x = ceil(4 / 2) = 2; block = (64, 1, 1).
        let l0 = &launches[0];
        assert_eq!(l0.module, TANS_BF16_KERNEL_MODULE);
        assert_eq!(l0.func_name, TANS_BF16_GEMV_BF16_KERNEL);
        assert_eq!(l0.grid, [2, 1, 1]);
        assert_eq!(l0.block, [64, 1, 1]);
        assert_eq!(l0.shared_mem, 0);
        assert_eq!(l0.stream, 11);
        assert_eq!(
            l0.args,
            vec![
                RecordedArg::Buffer(input),
                RecordedArg::Buffer(weight.sm_bytes),
                RecordedArg::Buffer(weight.exp_blob),
                RecordedArg::Buffer(weight.tile_offsets),
                RecordedArg::Buffer(weight.decode_table),
                RecordedArg::Buffer(out_bf16),
                RecordedArg::Bytes(1u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes((n as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes((k as u32).to_le_bytes().to_vec()),
            ]
        );

        let l1 = &launches[1];
        assert_eq!(l1.func_name, TANS_BF16_GEMV_BF16_KERNEL);
        assert_eq!(l1.grid, [2, 3, 1]);
        assert_eq!(l1.block, [64, 1, 1]);
        assert_eq!(l1.args[6], RecordedArg::Bytes(3u32.to_le_bytes().to_vec()));

        let l2 = &launches[2];
        assert_eq!(l2.func_name, TANS_BF16_GEMV_FP32OUT_KERNEL);
        assert_eq!(l2.grid, [2, 1, 1]);
        assert_eq!(l2.block, [64, 1, 1]);
        assert_eq!(l2.args[5], RecordedArg::Buffer(out_f32));

        // Dequant: num_row_tiles = 4, grid.x = ceil(4 / 8) = 1, num_k_tiles = ceil(2304 / 2048) = 2,
        // block = (256, 1, 1), 7 arguments (no A, no M).
        let l3 = &launches[3];
        assert_eq!(l3.module, TANS_BF16_KERNEL_MODULE);
        assert_eq!(l3.func_name, TANS_BF16_DEQUANT_KERNEL);
        assert_eq!(l3.grid, [1, 2, 1]);
        assert_eq!(l3.block, [256, 1, 1]);
        assert_eq!(l3.shared_mem, 0);
        assert_eq!(l3.stream, 14);
        assert_eq!(
            l3.args,
            vec![
                RecordedArg::Buffer(weight.sm_bytes),
                RecordedArg::Buffer(weight.exp_blob),
                RecordedArg::Buffer(weight.tile_offsets),
                RecordedArg::Buffer(weight.decode_table),
                RecordedArg::Buffer(dequant_out),
                RecordedArg::Bytes((n as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes((k as u32).to_le_bytes().to_vec()),
            ]
        );

        // Fail-closed checks on null handle / null pointers.
        assert!(
            weight
                .gemv_bf16(&gpu, KernelHandle(0), input, out_bf16, 0)
                .is_err()
        );
        assert!(
            weight
                .gemv_bf16(&gpu, gemv_bf16_k, DevicePtr::NULL, out_bf16, 0)
                .is_err()
        );
        assert!(
            weight
                .dequant_bf16(&gpu, dequant_k, DevicePtr::NULL, 0)
                .is_err()
        );

        // Free all 4 weight buffers cleanly.
        weight.free(&gpu).expect("free weight");
        gpu.free(input).expect("free input");
        gpu.free(out_bf16).expect("free out_bf16");
        gpu.free(out_f32).expect("free out_f32");
        gpu.free(dequant_out).expect("free dequant_out");
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);

        // Partial allocation OOM rollback at every single buffer boundary (0, 1, 2, 3).
        for fail_after in 0..4 {
            let oom_gpu = MockGpuBackend::new();
            oom_gpu.fail_alloc_after(fail_after);
            let res = TansBf16GpuWeight::upload(&oom_gpu, &mat);
            assert!(res.is_err(), "expected OOM failure at alloc #{fail_after}");
            assert_eq!(
                oom_gpu.alloc_count(),
                0,
                "OOM at alloc #{fail_after} leaked GPU buffers"
            );
            assert_eq!(oom_gpu.invalid_free_count(), 0);
        }

        // Device-to-tANS round-trip (`from_bf16_device`).
        let dev_gpu = MockGpuBackend::new();
        let raw_bytes: Vec<u8> = bf16_bits
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();
        let src_ptr = dev_gpu.alloc(raw_bytes.len()).expect("alloc src");
        dev_gpu.copy_h2d(&raw_bytes, src_ptr).expect("copy src");
        let from_dev =
            TansBf16GpuWeight::from_bf16_device(&dev_gpu, src_ptr, n, k).expect("from_bf16_device");
        assert_eq!(from_dev.n, n);
        assert_eq!(from_dev.k, k);
        assert_eq!(dev_gpu.alloc_count(), 5);
        from_dev.free(&dev_gpu).expect("free from_dev");
        dev_gpu.free(src_ptr).expect("free src");
        assert_eq!(dev_gpu.alloc_count(), 0);
    }

    #[test]
    fn dense_ffn_tans_bf16_routing_compression_fallback_and_eym() {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 32;
        cfg.num_experts = 0;

        let mk_quant = |gpu: &dyn GpuBackend| QuantizedWeight {
            weight: gpu.alloc(1024).expect("qw"),
            weight_scale: gpu.alloc(256).expect("qs"),
            weight_scale_2: 1.0,
            input_scale: DevicePtr::NULL,
        };
        let upload_bf16 = |gpu: &dyn GpuBackend, seed: u64, rows: usize, cols: usize| {
            let bits = make_synthetic_bf16(seed, rows * cols);
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            let ptr = gpu.alloc(bytes.len()).expect("bf16 alloc");
            gpu.copy_h2d(&bytes, ptr).expect("bf16 h2d");
            DenseWeight { weight: ptr }
        };

        // Case 1: Missing `tans_bf16_gemv_bf16` kernel -> compress is a safe no-op returning 0,
        //         keeps BF16 weights intact, and decode falls back cleanly to `dense_gemv_bf16`.
        {
            let gpu = RecordingGpu::new();
            gpu.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_KERNEL);
            let buffers = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu).expect("arena");
            let ctx = ForwardContext {
                buffers: &buffers,
                gpu: &gpu,
                config: &cfg,
                attn_metadata: None,
                profile: false,
                comm: None,
                graph_capture: false,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            };
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("layer");
            layer.set_bf16_weights(
                upload_bf16(&gpu, 1, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 2, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 3, cfg.hidden_size, cfg.intermediate_size),
            );
            let saved = layer
                .compress_bf16_weights_to_tans(&gpu, cfg.hidden_size, cfg.intermediate_size)
                .expect("skip when kernel missing");
            assert_eq!(saved, 0);
            assert!(!layer.has_tans_bf16());

            let input = gpu.alloc(cfg.hidden_size * 2).expect("input");
            let _ = layer.forward(input, &ctx, 0).expect("bf16 fallback");
            let launches = gpu.take_launches();
            assert_eq!(launches.len(), 4);
            assert_eq!(launches[0].func_name, "dense_gemv_bf16");
            assert_eq!(launches[1].func_name, "dense_gemv_bf16");
            assert_eq!(launches[2].func_name, "moe_silu_mul");
            assert_eq!(launches[3].func_name, "dense_gemv_bf16");
        }

        // Case 2: Kernel present -> default OFF preserves NVFP4 path; compressing BF16 weights
        //         engages `tans_bf16_gemv_bf16` on M=1/K=2/K=3 decode + optional EYM spike!
        {
            let gpu = RecordingGpu::new();
            let buffers = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu).expect("arena");
            let ctx = ForwardContext {
                buffers: &buffers,
                gpu: &gpu,
                config: &cfg,
                attn_metadata: None,
                profile: false,
                comm: None,
                graph_capture: false,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            };
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::GeLU,
                &gpu,
            )
            .expect("layer");
            let input = gpu.alloc(4 * cfg.hidden_size * 2).expect("input");

            // Default OFF: unchanged NVFP4 GeLU 3-launch decode path.
            assert!(!layer.has_tans_bf16());
            let _ = layer.forward(input, &ctx, 0).expect("default nvfp4");
            let default_launches = gpu.take_launches();
            assert_eq!(default_launches.len(), 3);
            assert!(
                !default_launches
                    .iter()
                    .any(|l| l.module == TANS_BF16_KERNEL_MODULE)
            );

            // Install BF16 weights and compress to tANS-BF16.
            // Use larger shapes for compression savings check in a separate assertion; here
            // verify compress_bf16_weights_to_tans succeeds and activates tANS-BF16 routing.
            layer.set_bf16_weights(
                upload_bf16(&gpu, 10, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 20, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu, 30, cfg.hidden_size, cfg.intermediate_size),
            );
            let _saved = layer
                .compress_bf16_weights_to_tans(&gpu, cfg.hidden_size, cfg.intermediate_size)
                .expect("compress bf16 -> tans");
            assert!(layer.has_tans_bf16());

            // Attach down_proj EYM spike to verify EYM composes cleanly with tANS-BF16 decode.
            let scratch = Arc::new(EymSpikeScratch::new(&gpu, 4, 4).expect("eym scratch"));
            let spike = EymSpikeWeights {
                u: gpu.alloc(cfg.hidden_size * 4 * 2).expect("u"),
                vt: gpu.alloc(4 * cfg.intermediate_size * 2).expect("vt"),
                n: cfg.hidden_size,
                k: cfg.intermediate_size,
                rank: 4,
            };
            layer.set_down_proj_eym(spike, scratch);

            let out = layer.forward(input, &ctx, 5).expect("tans decode m1");
            assert_eq!(out, buffers.moe_output());
            let m1_launches = gpu.take_launches();
            // GeLU + EYM: fused dual gate+up + gelu_mul + down gemv + 2 EYM = 5 launches.
            assert_eq!(m1_launches.len(), 5);
            assert_eq!(m1_launches[0].module, TANS_BF16_KERNEL_MODULE);
            assert_eq!(m1_launches[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
            assert_eq!(m1_launches[0].grid, [16, 1, 2]); // N=128 -> 32 row tiles / 2 = 16, z=2
            assert_eq!(m1_launches[0].args[0], RecordedArg::Buffer(input));
            assert_eq!(
                m1_launches[0].args[5],
                RecordedArg::Buffer(buffers.expert_gate_out())
            );
            assert_eq!(
                m1_launches[0].args[10],
                RecordedArg::Buffer(buffers.expert_up_out())
            );
            assert_eq!(m1_launches[1].func_name, "gelu_mul");
            assert_eq!(m1_launches[2].func_name, TANS_BF16_GEMV_BF16_KERNEL);
            assert_eq!(m1_launches[2].grid, [8, 1, 1]); // N=64 -> 16 row tiles / 2 = 8
            assert_eq!(
                m1_launches[2].args[0],
                RecordedArg::Buffer(buffers.expert_gate_out())
            );
            assert_eq!(
                m1_launches[2].args[5],
                RecordedArg::Buffer(buffers.moe_output())
            );
            assert_eq!(m1_launches[3].module, EYM_SPIKE_KERNEL_MODULE);
            assert_eq!(m1_launches[3].func_name, EYM_SPIKE_VT_PROJ_KERNEL);
            assert_eq!(m1_launches[4].module, EYM_SPIKE_KERNEL_MODULE);
            assert_eq!(m1_launches[4].func_name, EYM_SPIKE_U_ADD_KERNEL);

            // K=2 and K=3 small-batch decode dispatch through fused dual + mtile4 (grid.y = 1).
            layer.forward_k2(input, &ctx, 6).expect("tans decode k2");
            let k2_launches = gpu.take_launches();
            assert_eq!(k2_launches.len(), 5);
            assert_eq!(k2_launches[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
            assert_eq!(k2_launches[0].grid, [16, 1, 2]);
            assert_eq!(k2_launches[2].func_name, TANS_BF16_GEMV_BF16_MTILE4_KERNEL);
            assert_eq!(k2_launches[2].grid, [8, 1, 1]);

            layer.forward_k3(input, &ctx, 7).expect("tans decode k3");
            let k3_launches = gpu.take_launches();
            assert_eq!(k3_launches.len(), 5);
            assert_eq!(k3_launches[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
            assert_eq!(k3_launches[0].grid, [16, 1, 2]);
            assert_eq!(k3_launches[2].func_name, TANS_BF16_GEMV_BF16_MTILE4_KERNEL);
            assert_eq!(k3_launches[2].grid, [8, 1, 1]);
        }

        // Case 2b: SiLU (no EYM) fuses into 2 launches (`dual` + `silu_input`) for M=1 and
        // `forward_kgamma(M=4, 8)` with NULL NVFP4 placeholders (L4), falls back cleanly when
        // fused symbols are hidden, and fails closed when base kernel or prefill scratch is absent (L5).
        {
            let gpu = RecordingGpu::new();
            let buffers = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu).expect("arena");
            let ctx = ForwardContext {
                buffers: &buffers,
                gpu: &gpu,
                config: &cfg,
                attn_metadata: None,
                profile: false,
                comm: None,
                graph_capture: false,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            };
            let input = gpu.alloc(8 * cfg.hidden_size * BF16_BYTES).expect("input");
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: QuantizedWeight::null(),
                    up_proj: QuantizedWeight::null(),
                    down_proj: QuantizedWeight::null(),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("silu layer");
            let gate_w = upload_bf16(&gpu, 41, cfg.intermediate_size, cfg.hidden_size);
            let up_w = upload_bf16(&gpu, 42, cfg.intermediate_size, cfg.hidden_size);
            let down_w = upload_bf16(&gpu, 43, cfg.hidden_size, cfg.intermediate_size);
            layer.set_bf16_weights(gate_w, up_w, down_w);
            let _ = layer
                .compress_bf16_weights_to_tans(&gpu, cfg.hidden_size, cfg.intermediate_size)
                .expect("compress silu");
            assert!(layer.can_forward_kgamma());
            assert!(layer.exact_kgamma_applicable(4));
            assert!(!layer.decode_tc_parity_route());

            // M=1 -> 2 launches: dual + silu_input (zero standalone moe_silu_mul).
            // Verify ALL 14 arguments of `tans_bf16_gemv_dual_bf16` (M2 c).
            let _ = layer.forward(input, &ctx, 11).expect("silu m1");
            let m1 = gpu.take_launches();
            assert_eq!(m1.len(), 2);
            assert_eq!(m1[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
            assert_eq!(m1[0].grid, [16, 1, 2]);
            assert_eq!(m1[0].args.len(), 14);
            assert_eq!(m1[0].args[0], RecordedArg::Buffer(input));
            let tans_w = layer.tans_bf16_weights.as_ref().expect("tans weights");
            assert_eq!(
                m1[0].args[1],
                RecordedArg::Buffer(tans_w.gate_proj.sm_bytes)
            );
            assert_eq!(
                m1[0].args[2],
                RecordedArg::Buffer(tans_w.gate_proj.exp_blob)
            );
            assert_eq!(
                m1[0].args[3],
                RecordedArg::Buffer(tans_w.gate_proj.tile_offsets)
            );
            assert_eq!(
                m1[0].args[4],
                RecordedArg::Buffer(tans_w.gate_proj.decode_table)
            );
            assert_eq!(
                m1[0].args[5],
                RecordedArg::Buffer(buffers.expert_gate_out())
            );
            assert_eq!(m1[0].args[6], RecordedArg::Buffer(tans_w.up_proj.sm_bytes));
            assert_eq!(m1[0].args[7], RecordedArg::Buffer(tans_w.up_proj.exp_blob));
            assert_eq!(
                m1[0].args[8],
                RecordedArg::Buffer(tans_w.up_proj.tile_offsets)
            );
            assert_eq!(
                m1[0].args[9],
                RecordedArg::Buffer(tans_w.up_proj.decode_table)
            );
            assert_eq!(m1[0].args[10], RecordedArg::Buffer(buffers.expert_up_out()));
            assert_eq!(
                m1[0].args[11],
                RecordedArg::Bytes(1u32.to_le_bytes().to_vec())
            );
            assert_eq!(
                m1[0].args[12],
                RecordedArg::Bytes((cfg.intermediate_size as u32).to_le_bytes().to_vec())
            );
            assert_eq!(
                m1[0].args[13],
                RecordedArg::Bytes((cfg.hidden_size as u32).to_le_bytes().to_vec())
            );
            assert_eq!(m1[1].func_name, TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL);
            assert_eq!(m1[1].grid, [8, 1, 1]);

            // M=8 via forward_kgamma -> 2 launches with grid.y = ceil(8 / 4) = 2, never NULL NVFP4.
            layer.forward_kgamma(input, &ctx, 8, 12).expect("silu m8");
            let m8 = gpu.take_launches();
            assert_eq!(m8.len(), 2);
            assert_eq!(m8[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
            assert_eq!(m8[0].grid, [16, 2, 2]);
            assert_eq!(m8[1].func_name, TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL);
            assert_eq!(m8[1].grid, [8, 2, 1]);

            // M2 (a): With ATLAS_DETERMINISTIC_BATCH=1, M=8 tANS prefill (raw BF16 released +
            // prefill scratch installed) MUST stay on direct tANS GEMV (2 fused launches, 0
            // dequant/GEMM launches) so B=1 == B=8 stays bit-exact.
            {
                use crate::layers::qwen4_verify_lanes::{ScopedEnvVar, test_env_lock};
                use crate::weight_map::tans_prefill_bridge::LosslessPrefillScratch;

                let mut det_layer = DenseFfnLayer::new_with_activation(
                    DenseFfnWeights {
                        gate_proj: QuantizedWeight::null(),
                        up_proj: QuantizedWeight::null(),
                        down_proj: QuantizedWeight::null(),
                    },
                    FfnActivation::SiLU,
                    &gpu,
                )
                .expect("det silu layer");
                det_layer.set_bf16_weights(
                    upload_bf16(&gpu, 44, cfg.intermediate_size, cfg.hidden_size),
                    upload_bf16(&gpu, 45, cfg.intermediate_size, cfg.hidden_size),
                    upload_bf16(&gpu, 46, cfg.hidden_size, cfg.intermediate_size),
                );
                let det_scratch = Arc::new(
                    LosslessPrefillScratch::for_max_bf16_shape(
                        &gpu,
                        cfg.intermediate_size,
                        cfg.hidden_size,
                    )
                    .expect("det scratch"),
                );
                let _ = det_layer
                    .compress_bf16_weights_to_tans_releasing_raw(
                        &gpu,
                        cfg.hidden_size,
                        cfg.intermediate_size,
                        det_scratch,
                    )
                    .expect("compress det releasing raw");

                let _env_lock = test_env_lock();
                let _det_guard = ScopedEnvVar::set("ATLAS_DETERMINISTIC_BATCH", "1");
                det_layer
                    .forward_prefill(input, 8, &ctx, 14)
                    .expect("det batch tans prefill m8");
                let det_launches = gpu.take_launches();
                assert_eq!(
                    det_launches.len(),
                    2,
                    "ATLAS_DETERMINISTIC_BATCH=1 must keep M=8 tANS prefill on fused GEMV, not scratch dequant+GEMM"
                );
                assert_eq!(det_launches[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
                assert_eq!(det_launches[0].grid, [16, 2, 2]);
                assert_eq!(
                    det_launches[1].func_name,
                    TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL
                );
                assert_eq!(det_launches[1].grid, [8, 2, 1]);
            }

            // M2 (b): SiLU + EYM MUST NOT fuse SiLU into `tans_bf16_gemv_silu_input_bf16` (which
            // would silently drop EYM's materialized `silu(gate)*up` activation). Must emit
            // dual -> moe_silu_mul -> down (gemv / mtile4) -> 2 EYM launches.
            {
                let eym_scratch =
                    Arc::new(EymSpikeScratch::new(&gpu, 8, 4).expect("silu eym scratch"));
                let spike = EymSpikeWeights {
                    u: gpu.alloc(cfg.hidden_size * 4 * 2).expect("u"),
                    vt: gpu.alloc(4 * cfg.intermediate_size * 2).expect("vt"),
                    n: cfg.hidden_size,
                    k: cfg.intermediate_size,
                    rank: 4,
                };
                layer.set_down_proj_eym(spike, eym_scratch);

                let _ = layer.forward(input, &ctx, 15).expect("silu eym m1");
                let eym_m1 = gpu.take_launches();
                assert_eq!(eym_m1.len(), 5);
                assert_eq!(eym_m1[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
                assert_eq!(eym_m1[1].func_name, "moe_silu_mul");
                assert_eq!(eym_m1[2].func_name, TANS_BF16_GEMV_BF16_KERNEL);
                assert_eq!(eym_m1[3].func_name, EYM_SPIKE_VT_PROJ_KERNEL);
                assert_eq!(eym_m1[4].func_name, EYM_SPIKE_U_ADD_KERNEL);
                assert!(
                    !eym_m1
                        .iter()
                        .any(|l| l.func_name == TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL),
                    "SiLU + EYM must never dispatch fused silu_input kernel"
                );

                layer
                    .forward_kgamma(input, &ctx, 4, 16)
                    .expect("silu eym kgamma m4");
                let eym_m4 = gpu.take_launches();
                assert_eq!(eym_m4.len(), 5);
                assert_eq!(eym_m4[0].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
                assert_eq!(eym_m4[1].func_name, "moe_silu_mul");
                assert_eq!(eym_m4[2].func_name, TANS_BF16_GEMV_BF16_MTILE4_KERNEL);
                assert_eq!(eym_m4[3].func_name, EYM_SPIKE_VT_PROJ_KERNEL);
                assert_eq!(eym_m4[4].func_name, EYM_SPIKE_U_ADD_KERNEL);
            }

            // Hidden fused kernels fall back cleanly to base `tans_bf16_gemv_bf16`.
            let gpu_fb = RecordingGpu::new();
            gpu_fb.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
            gpu_fb.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_MTILE4_KERNEL);
            gpu_fb.hide_kernel(
                TANS_BF16_KERNEL_MODULE,
                TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL,
            );
            let buffers_fb = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu_fb).expect("arena fb");
            let ctx_fb = ForwardContext {
                buffers: &buffers_fb,
                gpu: &gpu_fb,
                config: &cfg,
                attn_metadata: None,
                profile: false,
                comm: None,
                graph_capture: false,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            };
            let input_fb = gpu_fb.alloc(8 * cfg.hidden_size * BF16_BYTES).expect("in");
            let mut layer_fb = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: QuantizedWeight::null(),
                    up_proj: QuantizedWeight::null(),
                    down_proj: QuantizedWeight::null(),
                },
                FfnActivation::SiLU,
                &gpu_fb,
            )
            .expect("layer fb");
            layer_fb.set_bf16_weights(
                upload_bf16(&gpu_fb, 51, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu_fb, 52, cfg.intermediate_size, cfg.hidden_size),
                upload_bf16(&gpu_fb, 53, cfg.hidden_size, cfg.intermediate_size),
            );
            let _ = layer_fb
                .compress_bf16_weights_to_tans(&gpu_fb, cfg.hidden_size, cfg.intermediate_size)
                .expect("compress fb");
            layer_fb
                .forward_kgamma(input_fb, &ctx_fb, 4, 13)
                .expect("fallback kgamma");
            let fb = gpu_fb.take_launches();
            assert_eq!(fb.len(), 4);
            assert_eq!(fb[0].func_name, TANS_BF16_GEMV_BF16_KERNEL);
            assert_eq!(fb[0].grid, [16, 4, 1]);
            assert_eq!(fb[1].func_name, TANS_BF16_GEMV_BF16_KERNEL);
            assert_eq!(fb[2].func_name, "moe_silu_mul");
            assert_eq!(fb[3].func_name, TANS_BF16_GEMV_BF16_KERNEL);

            // L5 fail-closed: tANS installed with no raw BF16 and missing base kernel or scratch
            // must return Err with 0 launches instead of dereferencing NULL NVFP4 placeholders.
            let gpu_l5 = RecordingGpu::new();
            gpu_l5.hide_kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_KERNEL);
            let buffers_l5 = BufferArena::new(&cfg, 8, 64, 16, 1, &gpu_l5).expect("arena l5");
            let ctx_l5 = ForwardContext {
                buffers: &buffers_l5,
                gpu: &gpu_l5,
                config: &cfg,
                attn_metadata: None,
                profile: false,
                comm: None,
                graph_capture: false,
                ddtree_parent_ids_dev: None,
                tree_aware_attn: None,
                ssm_multi_seq_ptr_table_override: None,
                self_spec_sparse_draft: None,
                ffn_defer: None,
            };
            let input_l5 = gpu_l5.alloc(8 * cfg.hidden_size * BF16_BYTES).expect("in");
            let mut layer_l5 = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: QuantizedWeight::null(),
                    up_proj: QuantizedWeight::null(),
                    down_proj: QuantizedWeight::null(),
                },
                FfnActivation::SiLU,
                &gpu_l5,
            )
            .expect("layer l5");
            let g_m = TansBf16Matrix::compress_bf16_bits(
                &make_synthetic_bf16(61, cfg.intermediate_size * cfg.hidden_size),
                cfg.intermediate_size,
                cfg.hidden_size,
            )
            .expect("g");
            let u_m = TansBf16Matrix::compress_bf16_bits(
                &make_synthetic_bf16(62, cfg.intermediate_size * cfg.hidden_size),
                cfg.intermediate_size,
                cfg.hidden_size,
            )
            .expect("u");
            let d_m = TansBf16Matrix::compress_bf16_bits(
                &make_synthetic_bf16(63, cfg.hidden_size * cfg.intermediate_size),
                cfg.hidden_size,
                cfg.intermediate_size,
            )
            .expect("d");
            layer_l5.set_tans_bf16_weights(DenseFfnWeightsTansBf16 {
                gate_proj: TansBf16GpuWeight::upload(&gpu_l5, &g_m).expect("ug"),
                up_proj: TansBf16GpuWeight::upload(&gpu_l5, &u_m).expect("uu"),
                down_proj: TansBf16GpuWeight::upload(&gpu_l5, &d_m).expect("ud"),
            });
            assert!(!layer_l5.can_forward_kgamma());
            assert!(layer_l5.forward(input_l5, &ctx_l5, 0).is_err());
            assert!(layer_l5.forward_k2(input_l5, &ctx_l5, 0).is_err());
            assert!(layer_l5.forward_k3(input_l5, &ctx_l5, 0).is_err());
            assert!(layer_l5.forward_kgamma(input_l5, &ctx_l5, 4, 0).is_err());
            assert!(layer_l5.forward_prefill(input_l5, 8, &ctx_l5, 0).is_err());
            assert!(gpu_l5.take_launches().is_empty());
        }

        // Case 3: Verify realistic-sized layer saves > 25% VRAM when compressing BF16 -> tANS-BF16.
        {
            let gpu = RecordingGpu::new();
            let h = 256usize;
            let inter = 512usize;
            let mut layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj: mk_quant(&gpu),
                    up_proj: mk_quant(&gpu),
                    down_proj: mk_quant(&gpu),
                },
                FfnActivation::SiLU,
                &gpu,
            )
            .expect("layer");
            layer.set_bf16_weights(
                upload_bf16(&gpu, 101, inter, h),
                upload_bf16(&gpu, 102, inter, h),
                upload_bf16(&gpu, 103, h, inter),
            );
            let saved = layer
                .compress_bf16_weights_to_tans(&gpu, h, inter)
                .expect("compress realistic");
            let raw_total = 3 * h * inter * 2;
            assert!(
                saved * 4 > raw_total,
                "expected >25% savings on realistic BF16 FFN, saved {saved} / {raw_total}"
            );
        }
    }

    fn make_synthetic_fp8(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Realistic LLM FP8 E4M3FN distribution concentrated around exponents 5..8 (avoiding 0x7F/0xFF NaN).
            let bucket = ((x >> 56) & 0x7) as u8;
            let exp4: u8 = match bucket {
                0..=3 => 6,
                4..=5 => 7,
                6 => 5,
                _ => 8,
            };
            let sign = ((x >> 63) & 1) as u8;
            let mant = ((x >> 48) & 0x7) as u8;
            out.push((sign << 7) | (exp4 << 3) | mant);
        }
        out
    }

    #[test]
    fn tans_fp8_gpu_upload_launch_abi_unscaled_scaled_and_oom_rollback() {
        // 1. Unscaled odd-K multi-K-tile shape [13, 2051]:
        //    num_row_tiles = ceil(13 / 4) = 4; GEMV grid.x = ceil(4 / 2) = 2;
        //    num_k_tiles = ceil(2051 / 2048) = 2; dequant grid = [ceil(4 / 8) = 1, 2, 1].
        let n = 13usize;
        let k = 2051usize;
        let fp8_bytes = make_synthetic_fp8(0xF800_1234, n * k);
        let mat = TansFp8Matrix::encode_fp8(&fp8_bytes, n, k).expect("encode unscaled fp8");

        let gpu = RecordingGpu::new();
        let weight = TansFp8GpuWeight::upload(&gpu, &mat).expect("upload unscaled fp8");
        assert_eq!(gpu.inner.alloc_count(), 4);
        assert_eq!(weight.n, n);
        assert_eq!(weight.k, k);
        assert_eq!(weight.block_scales, None);
        assert_eq!(weight.scale_block_n, 0);
        assert_eq!(weight.scale_block_k, 0);
        assert_eq!(weight.raw_fp8_bytes, n * k);
        assert!(weight.exp_blob_len >= mat.exp_blob.len());
        assert_eq!(weight.exp_blob_len % EXP_BLOB_UPLOAD_ALIGN, 0);

        // Verify uploaded device buffer contents match host wire layout bit-for-bit.
        assert_eq!(
            gpu.inner.read_alloc(weight.sm_bytes).as_deref(),
            Some(mat.sm_bytes.as_slice())
        );
        let dev_exp = gpu.inner.read_alloc(weight.exp_blob).expect("dev exp_blob");
        assert_eq!(&dev_exp[..mat.exp_blob.len()], mat.exp_blob.as_slice());
        assert!(dev_exp[mat.exp_blob.len()..].iter().all(|&b| b == 0));
        let dev_lut = gpu
            .inner
            .read_alloc(weight.decode_table)
            .expect("dev decode_table");
        assert_eq!(dev_lut.len(), TANS_TABLE_SIZE * 4);
        assert_eq!(
            u32::from_le_bytes(dev_lut[0..4].try_into().expect("4 bytes")),
            mat.tans_table()[0]
        );
        let dev_offs = gpu
            .inner
            .read_alloc(weight.tile_offsets)
            .expect("dev tile_offsets");
        assert_eq!(dev_offs.len(), mat.tile_offsets.len() * 8);
        assert_eq!(
            u64::from_le_bytes(dev_offs[8..16].try_into().expect("8 bytes")),
            mat.tile_offsets[1]
        );

        let gemv_bf16_k = gpu
            .kernel(TANS_FP8_KERNEL_MODULE, TANS_FP8_GEMV_BF16_KERNEL)
            .expect("fp8 gemv_bf16 kernel");
        let gemv_fp32_k = gpu
            .kernel(TANS_FP8_KERNEL_MODULE, TANS_FP8_GEMV_FP32OUT_KERNEL)
            .expect("fp8 gemv_fp32out kernel");
        let dequant_k = gpu
            .kernel(TANS_FP8_KERNEL_MODULE, TANS_FP8_DEQUANT_KERNEL)
            .expect("fp8 dequant kernel");

        let input = gpu.alloc(3 * k * 2).expect("input");
        let out_bf16 = gpu.alloc(3 * n * 2).expect("out_bf16");
        let out_f32 = gpu.alloc(2 * n * 4).expect("out_f32");
        let dequant_out = gpu.alloc(n * k).expect("dequant_out");

        weight
            .gemv_bf16(&gpu, gemv_bf16_k, input, out_bf16, 21)
            .expect("gemv_bf16");
        weight
            .gemv_bf16_batched(&gpu, gemv_bf16_k, input, out_bf16, 3, 22)
            .expect("gemv_bf16_batched");
        weight
            .gemv_fp32out(&gpu, gemv_fp32_k, input, out_f32, 23)
            .expect("gemv_fp32out");
        weight
            .dequant_fp8(&gpu, dequant_k, dequant_out, 24)
            .expect("dequant_fp8");

        let launches = gpu.take_launches();
        assert_eq!(launches.len(), 4);

        // Unscaled GEMV: 11 args with block_scales = DevicePtr(0) and scale_stride = 0.
        let l0 = &launches[0];
        assert_eq!(l0.module, TANS_FP8_KERNEL_MODULE);
        assert_eq!(l0.func_name, TANS_FP8_GEMV_BF16_KERNEL);
        assert_eq!(l0.grid, [2, 1, 1]);
        assert_eq!(l0.block, [64, 1, 1]);
        assert_eq!(l0.shared_mem, 0);
        assert_eq!(l0.stream, 21);
        assert_eq!(
            l0.args,
            vec![
                RecordedArg::Buffer(input),
                RecordedArg::Buffer(weight.sm_bytes),
                RecordedArg::Buffer(weight.exp_blob),
                RecordedArg::Buffer(weight.tile_offsets),
                RecordedArg::Buffer(weight.decode_table),
                RecordedArg::Buffer(DevicePtr::NULL),
                RecordedArg::Buffer(out_bf16),
                RecordedArg::Bytes(1u32.to_le_bytes().to_vec()),
                RecordedArg::Bytes((n as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes((k as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes(0u32.to_le_bytes().to_vec()),
            ]
        );

        let l1 = &launches[1];
        assert_eq!(l1.grid, [2, 3, 1]);
        assert_eq!(l1.args[7], RecordedArg::Bytes(3u32.to_le_bytes().to_vec()));

        let l2 = &launches[2];
        assert_eq!(l2.func_name, TANS_FP8_GEMV_FP32OUT_KERNEL);
        assert_eq!(l2.grid, [2, 1, 1]);
        assert_eq!(l2.args[5], RecordedArg::Buffer(DevicePtr::NULL));
        assert_eq!(l2.args[6], RecordedArg::Buffer(out_f32));

        let l3 = &launches[3];
        assert_eq!(l3.module, TANS_FP8_KERNEL_MODULE);
        assert_eq!(l3.func_name, TANS_FP8_DEQUANT_KERNEL);
        assert_eq!(l3.grid, [1, 2, 1]);
        assert_eq!(l3.block, [256, 1, 1]);
        assert_eq!(l3.stream, 24);
        assert_eq!(
            l3.args,
            vec![
                RecordedArg::Buffer(weight.sm_bytes),
                RecordedArg::Buffer(weight.exp_blob),
                RecordedArg::Buffer(weight.tile_offsets),
                RecordedArg::Buffer(weight.decode_table),
                RecordedArg::Buffer(dequant_out),
                RecordedArg::Bytes((n as u32).to_le_bytes().to_vec()),
                RecordedArg::Bytes((k as u32).to_le_bytes().to_vec()),
            ]
        );

        // Fail-closed checks on null handle, null pointers, and M=0.
        assert!(
            weight
                .gemv_bf16(&gpu, KernelHandle(0), input, out_bf16, 0)
                .is_err()
        );
        assert!(
            weight
                .gemv_bf16(&gpu, gemv_bf16_k, DevicePtr::NULL, out_bf16, 0)
                .is_err()
        );
        assert!(
            weight
                .gemv_bf16_batched(&gpu, gemv_bf16_k, input, out_bf16, 0, 0)
                .is_err()
        );
        assert!(
            weight
                .dequant_fp8(&gpu, dequant_k, DevicePtr::NULL, 0)
                .is_err()
        );

        weight.free(&gpu).expect("free unscaled fp8");
        gpu.free(input).expect("free input");
        gpu.free(out_bf16).expect("free out_bf16");
        gpu.free(out_f32).expect("free out_f32");
        gpu.free(dequant_out).expect("free dequant_out");
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);

        // 2. 128x128 block-scaled upload via `from_fp8_host` on realistic [512, 2048] matrix.
        let sn_rows = 512usize;
        let sk_cols = 2048usize;
        let big_fp8 = make_synthetic_fp8(0xF800_5678, sn_rows * sk_cols);
        let scale_grid_n = sn_rows.div_ceil(TANS_FP8_DEFAULT_SCALE_BLOCK);
        let scale_grid_k = sk_cols.div_ceil(TANS_FP8_DEFAULT_SCALE_BLOCK);
        let scales: Vec<u16> = (0..scale_grid_n * scale_grid_k)
            .map(|i| 0x3F80u16.wrapping_add((i & 0xF) as u16))
            .collect();

        let scaled_w =
            TansFp8GpuWeight::from_fp8_host(&gpu, &big_fp8, sn_rows, sk_cols, Some(&scales))
                .expect("from_fp8_host scaled");
        assert_eq!(gpu.inner.alloc_count(), 5);
        let scales_ptr = scaled_w.block_scales.expect("block_scales allocated");
        assert_eq!(scaled_w.scale_block_n, 128);
        assert_eq!(scaled_w.scale_block_k, 128);
        assert!(
            scaled_w.effective_bpw() < 6.8,
            "expected realistic tANS-FP8 < 6.8 bpw, got {:.3}",
            scaled_w.effective_bpw()
        );
        assert!(scaled_w.saved_bytes() > 0);
        let dev_scales = gpu
            .inner
            .read_alloc(scales_ptr)
            .expect("read device block_scales");
        assert_eq!(dev_scales.len(), scales.len() * 2);
        assert_eq!(
            u16::from_le_bytes([dev_scales[0], dev_scales[1]]),
            scales[0]
        );

        let big_in = gpu.alloc(sk_cols * 2).expect("big_in");
        let big_out = gpu.alloc(sn_rows * 4).expect("big_out");
        scaled_w
            .gemv_fp32out(&gpu, gemv_fp32_k, big_in, big_out, 31)
            .expect("scaled gemv_fp32out");
        let scaled_launches = gpu.take_launches();
        assert_eq!(scaled_launches.len(), 1);
        // N=512 -> 128 row tiles / 2 = 64 blocks; scale_stride = ceil(2048 / 128) = 16.
        assert_eq!(scaled_launches[0].grid, [64, 1, 1]);
        assert_eq!(scaled_launches[0].args[5], RecordedArg::Buffer(scales_ptr));
        assert_eq!(
            scaled_launches[0].args[10],
            RecordedArg::Bytes((scale_grid_k as u32).to_le_bytes().to_vec())
        );

        scaled_w.free(&gpu).expect("free scaled");
        gpu.free(big_in).expect("free big_in");
        gpu.free(big_out).expect("free big_out");
        assert_eq!(gpu.inner.alloc_count(), 0);
        assert_eq!(gpu.inner.invalid_free_count(), 0);

        // 3. Non-128x128 block scales: `dequant_fp8` succeeds, `gemv_*` fails closed.
        let non_std_scales = vec![0x3F80u16; 2 * 2];
        let non_std_mat = TansFp8Matrix::encode_fp8_blockscaled(
            &make_synthetic_fp8(9, 128 * 128),
            128,
            128,
            &non_std_scales,
            64,
            64,
        )
        .expect("encode 64x64 scaled");
        let non_std_w = TansFp8GpuWeight::upload(&gpu, &non_std_mat).expect("upload 64x64");
        let dq_buf = gpu.alloc(128 * 128).expect("dq_buf");
        let a_buf = gpu.alloc(128 * 2).expect("a_buf");
        let c_buf = gpu.alloc(128 * 2).expect("c_buf");
        non_std_w
            .dequant_fp8(&gpu, dequant_k, dq_buf, 0)
            .expect("dequant ignores block_scales");
        assert!(
            non_std_w
                .gemv_bf16(&gpu, gemv_bf16_k, a_buf, c_buf, 0)
                .is_err()
        );
        non_std_w.free(&gpu).expect("free non_std");
        gpu.free(dq_buf).expect("free dq");
        gpu.free(a_buf).expect("free a");
        gpu.free(c_buf).expect("free c");
        assert_eq!(gpu.inner.alloc_count(), 0);

        // 4. OOM rollback at every single allocation boundary (0..4 unscaled, 0..5 scaled).
        for fail_after in 0..4 {
            let oom_gpu = MockGpuBackend::new();
            oom_gpu.fail_alloc_after(fail_after);
            assert!(
                TansFp8GpuWeight::upload(&oom_gpu, &mat).is_err(),
                "expected unscaled OOM at alloc #{fail_after}"
            );
            assert_eq!(oom_gpu.alloc_count(), 0);
            assert_eq!(oom_gpu.invalid_free_count(), 0);
        }
        let scaled_mat = TansFp8Matrix::encode_fp8_blockscaled(
            &make_synthetic_fp8(42, 135 * 259),
            135,
            259,
            &[0x3F80u16; 2 * 3],
            128,
            128,
        )
        .expect("encode scaled for oom");
        for fail_after in 0..5 {
            let oom_gpu = MockGpuBackend::new();
            oom_gpu.fail_alloc_after(fail_after);
            assert!(
                TansFp8GpuWeight::upload(&oom_gpu, &scaled_mat).is_err(),
                "expected scaled OOM at alloc #{fail_after}"
            );
            assert_eq!(oom_gpu.alloc_count(), 0);
            assert_eq!(oom_gpu.invalid_free_count(), 0);
        }
    }

    #[test]
    fn flxl01_tans_fp8_roundtrip_unscaled_scaled_and_tamper_detection() {
        let fp8_unscaled_raw = make_synthetic_fp8(0xAA01, 9 * 513);
        let fp8_unscaled =
            TansFp8Matrix::encode_fp8(&fp8_unscaled_raw, 9, 513).expect("encode unscaled");

        let fp8_scaled_raw = make_synthetic_fp8(0xBB02, 135 * 259);
        let scales = vec![0x3F80u16, 0x3C00, 0x4000, 0x3E00, 0x3B80, 0x3F00];
        let fp8_scaled =
            TansFp8Matrix::encode_fp8_blockscaled(&fp8_scaled_raw, 135, 259, &scales, 128, 128)
                .expect("encode scaled");

        let bf16_raw = make_synthetic_bf16(0xCC03, 8 * 64);
        let bf16_mat = TansBf16Matrix::compress_bf16_bits(&bf16_raw, 8, 64).expect("encode bf16");

        let path = temp_archive_path("fp8_roundtrip");
        {
            let mut writer = TansLosslessPackWriter::create(&path).expect("create flxl");
            writer
                .add_tans_fp8_tensor("layers.0.self_attn.q_proj.weight", &fp8_unscaled)
                .expect("add unscaled fp8");
            writer
                .add_tans_fp8_tensor("layers.0.mlp.gate_proj.weight", &fp8_scaled)
                .expect("add scaled fp8");
            writer
                .add_tans_bf16("layers.0.mlp.down_proj.weight", &bf16_mat)
                .expect("add bf16");
            let _ = writer.finish().expect("finish flxl");
        }

        let mut reader = TansLosslessPackReader::open(&path).expect("open flxl");
        assert_eq!(reader.len(), 3);

        let dec_unscaled = reader
            .read_tans_fp8_tensor("layers.0.self_attn.q_proj.weight")
            .expect("read unscaled fp8");
        assert_eq!(dec_unscaled, fp8_unscaled);
        assert_eq!(dec_unscaled.decode_fp8().expect("decode"), fp8_unscaled_raw);

        let dec_scaled = reader
            .read_tans_fp8_tensor("layers.0.mlp.gate_proj.weight")
            .expect("read scaled fp8");
        assert_eq!(dec_scaled, fp8_scaled);
        assert_eq!(dec_scaled.block_scales.as_deref(), Some(scales.as_slice()));
        assert_eq!(dec_scaled.scale_block_n, 128);
        assert_eq!(dec_scaled.scale_block_k, 128);
        assert_eq!(dec_scaled.decode_fp8().expect("decode"), fp8_scaled_raw);

        // Cross-codec calls fail closed.
        assert!(
            reader
                .read_tans_bf16("layers.0.mlp.gate_proj.weight")
                .is_err()
        );
        assert!(
            reader
                .read_tans_fp8_tensor("layers.0.mlp.down_proj.weight")
                .is_err()
        );

        // Direct GPU loading from FLXL01 allocates 4 (unscaled) / 5 (scaled) buffers cleanly.
        let gpu = MockGpuBackend::new();
        let g0 = reader
            .load_tans_fp8_gpu("layers.0.self_attn.q_proj.weight", &gpu)
            .expect("load unscaled gpu");
        assert_eq!(gpu.alloc_count(), 4);
        assert!(g0.block_scales.is_none());
        let g1 = reader
            .load_tans_fp8_gpu("layers.0.mlp.gate_proj.weight", &gpu)
            .expect("load scaled gpu");
        assert_eq!(gpu.alloc_count(), 9);
        assert!(g1.block_scales.is_some());
        g0.free(&gpu).expect("free g0");
        g1.free(&gpu).expect("free g1");
        assert_eq!(gpu.alloc_count(), 0);
        assert_eq!(gpu.invalid_free_count(), 0);

        // Tampering 1 byte in FP8 payload fails SHA-256 verification.
        let mut archive_bytes = std::fs::read(&path).expect("read archive");
        let entry = reader
            .entry("layers.0.mlp.gate_proj.weight")
            .expect("entry")
            .clone();
        archive_bytes[entry.payload_offset as usize + 5] ^= 0x40;
        let mut tampered_reader =
            TansLosslessPackReader::from_bytes(&archive_bytes).expect("dir still valid");
        let err = tampered_reader
            .read_tans_fp8_tensor("layers.0.mlp.gate_proj.weight")
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("SHA-256"),
            "expected SHA-256 error, got: {err:#}"
        );

        // Structural validation rejects corrupted FP8 payloads.
        let valid_payload = encode_tans_fp8_payload(&fp8_scaled).expect("encode payload");
        let mut bad_flags = valid_payload.clone();
        bad_flags[512] |= 0x02; // unknown flag bit
        assert!(decode_tans_fp8_payload(135, 259, &bad_flags).is_err());

        let mut bad_reserved = valid_payload.clone();
        bad_reserved[524] = 1; // non-zero reserved word
        assert!(decode_tans_fp8_payload(135, 259, &bad_reserved).is_err());

        let mut bad_counts = valid_payload.clone();
        bad_counts[0] ^= 0x01; // counts no longer sum to 2048
        assert!(decode_tans_fp8_payload(135, 259, &bad_counts).is_err());

        let mut trailing = valid_payload.clone();
        trailing.push(0);
        assert!(decode_tans_fp8_payload(135, 259, &trailing).is_err());
        assert!(decode_tans_fp8_payload(135, 259, &valid_payload[..100]).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tans_bf16_mtile4_dual_and_silu_input_launch_contracts() {
        let gpu = RecordingGpu::new();
        let h = 64usize;
        let inter = 128usize;

        let mk_weight = |seed: u64, n: usize, k: usize| {
            let bits = make_synthetic_bf16(seed, n * k);
            TansBf16GpuWeight::from_bf16_host(&gpu, &bits, n, k).expect("upload tans bf16")
        };
        let ffn = DenseFfnWeightsTansBf16 {
            gate_proj: mk_weight(101, inter, h),
            up_proj: mk_weight(202, inter, h),
            down_proj: mk_weight(303, h, inter),
        };

        let mtile_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_MTILE4_KERNEL)
            .expect("mtile4 kernel");
        let dual_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_DUAL_BF16_KERNEL)
            .expect("dual kernel");
        let silu_k = gpu
            .kernel(
                TANS_BF16_KERNEL_MODULE,
                TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL,
            )
            .expect("silu_input kernel");

        let input = gpu.alloc(5 * h * BF16_BYTES).expect("input");
        let gate_out = gpu.alloc(5 * inter * BF16_BYTES).expect("gate_out");
        let up_out = gpu.alloc(5 * inter * BF16_BYTES).expect("up_out");
        let output = gpu.alloc(5 * h * BF16_BYTES).expect("output");

        // M=4 fits in one y-tile (grid_y = 1); M=5 spans two y-tiles (grid_y = 2).
        ffn.gate_proj
            .gemv_bf16_mtile4(&gpu, mtile_k, input, gate_out, 4, 11)
            .expect("mtile4 m=4");
        ffn.gemv_dual_gate_up_bf16(&gpu, dual_k, input, gate_out, up_out, 5, 12)
            .expect("dual m=5");
        ffn.down_proj
            .gemv_silu_input_bf16(&gpu, silu_k, gate_out, up_out, output, 4, 13)
            .expect("silu_input m=4");

        let launches = gpu.take_launches();
        assert_eq!(launches.len(), 3);

        assert_eq!(launches[0].func_name, TANS_BF16_GEMV_BF16_MTILE4_KERNEL);
        assert_eq!(launches[0].grid, [16, 1, 1]);
        assert_eq!(launches[0].block, [GEMV_BLOCK_THREADS, 1, 1]);
        assert_eq!(launches[0].stream, 11);
        assert_eq!(launches[0].args[0], RecordedArg::Buffer(input));
        assert_eq!(launches[0].args[5], RecordedArg::Buffer(gate_out));

        assert_eq!(launches[1].func_name, TANS_BF16_GEMV_DUAL_BF16_KERNEL);
        assert_eq!(launches[1].grid, [16, 2, 2]);
        assert_eq!(launches[1].block, [GEMV_BLOCK_THREADS, 1, 1]);
        assert_eq!(launches[1].stream, 12);
        assert_eq!(launches[1].args[0], RecordedArg::Buffer(input));
        assert_eq!(launches[1].args[5], RecordedArg::Buffer(gate_out));
        assert_eq!(launches[1].args[10], RecordedArg::Buffer(up_out));

        assert_eq!(launches[2].func_name, TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL);
        assert_eq!(launches[2].grid, [8, 1, 1]);
        assert_eq!(launches[2].block, [GEMV_BLOCK_THREADS, 1, 1]);
        assert_eq!(launches[2].stream, 13);
        assert_eq!(launches[2].args[0], RecordedArg::Buffer(gate_out));
        assert_eq!(launches[2].args[1], RecordedArg::Buffer(up_out));
        assert_eq!(launches[2].args[6], RecordedArg::Buffer(output));

        // Fail-closed validation checks.
        assert!(
            ffn.gate_proj
                .gemv_bf16_mtile4(&gpu, KernelHandle(0), input, gate_out, 4, 0)
                .is_err()
        );
        assert!(
            ffn.gate_proj
                .gemv_bf16_mtile4(&gpu, mtile_k, input, gate_out, 0, 0)
                .is_err()
        );
        assert!(
            ffn.gemv_dual_gate_up_bf16(&gpu, dual_k, input, DevicePtr::NULL, up_out, 4, 0)
                .is_err()
        );
        assert!(
            ffn.down_proj
                .gemv_silu_input_bf16(&gpu, silu_k, gate_out, DevicePtr::NULL, output, 4, 0)
                .is_err()
        );

        ffn.free(&gpu).expect("free ffn");
    }

    #[test]
    fn tans_bf16_and_fp8_reject_crafted_tile_headers_and_misaligned_pointers() {
        let gpu = RecordingGpu::new();
        let bits = make_synthetic_bf16(0xA11CE, 4 * 64);
        let valid = TansBf16Matrix::compress_bf16_bits(&bits, 4, 64).expect("valid bf16 matrix");

        // 1. Tile shorter than 128-byte header (L3).
        let mut short_tile = valid.clone();
        short_tile.exp_blob = vec![0u8; 64 + TANS_TAIL_PAD_BYTES];
        short_tile.tile_offsets = vec![0, 64];
        assert!(
            TansBf16GpuWeight::upload(&gpu, &short_tile).is_err(),
            "BF16 tile shorter than 128B header must fail closed"
        );

        // 2. Out-of-range init_state >= 2048 (L3).
        let mut bad_state = valid.clone();
        bad_state.exp_blob[0..2].copy_from_slice(&2048u16.to_le_bytes());
        assert!(
            TansBf16GpuWeight::upload(&gpu, &bad_state).is_err(),
            "BF16 init_state >= 2048 must fail closed"
        );

        // 3. Out-of-bounds lane_offset exceeding tile payload (L3).
        let mut bad_off = valid.clone();
        bad_off.exp_blob[64 + 62..64 + 64].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(
            TansBf16GpuWeight::upload(&gpu, &bad_off).is_err(),
            "BF16 lane_offset=65535 exceeding tile payload must fail closed"
        );

        // 4. Adversarial lane-31 bitstream that overruns tile/SMEM read window (L3).
        let big_bits = make_synthetic_bf16(0xBEEF, 4 * 2048);
        let mut big_overread =
            TansBf16Matrix::compress_bf16_bits(&big_bits, 4, 2048).expect("valid 4x2048");
        let big_tile_end = big_overread.tile_offsets[1] as usize;
        let big_payload_len = u16::try_from(big_tile_end - 128).expect("u16");
        big_overread.exp_blob[64 + 62..64 + 64].copy_from_slice(&big_payload_len.to_le_bytes());
        assert!(
            TansBf16GpuWeight::upload(&gpu, &big_overread).is_err(),
            "BF16 adversarial lane-31 bitstream overrunning tile/SMEM limit must fail closed"
        );

        // 4b. Exact #0231 reviewer counterexample: dry-run vs GPU nonzero tail-pad divergence.
        // K=2048, N=8; counts sym0=1920, sym1..128=1; two 3828-byte tiles; states and payload
        // all 0; every lane offset 0 except tile 1 lane 31 = 3692 (64-bit slice); tail pad 0xFF.
        {
            let mut counts = [0u16; 256];
            counts[0] = 1920;
            for c in counts.iter_mut().take(129).skip(1) {
                *c = 1;
            }
            let cb = TansCodebook::from_normalized_counts(&counts).expect("valid codebook");
            let tile_len = 3828usize;
            let mut exp_blob = vec![0u8; 2 * tile_len + TANS_TAIL_PAD_BYTES];
            // Tile 1 lane 31 offset = 3692 -> slice budget is (3700 - 3692) * 8 = 64 bits.
            let t1_l31_off = tile_len + 64 + 31 * 2;
            exp_blob[t1_l31_off..t1_l31_off + 2].copy_from_slice(&3692u16.to_le_bytes());
            // Tail pad 8x 0xFF (would drive GPU into nb=11 past SMEM[960] if dry-run zero-filled).
            for b in &mut exp_blob[2 * tile_len..] {
                *b = 0xFF;
            }
            let crafted = TansBf16Matrix {
                rows: 8,
                cols: 2048,
                tans_table: *cb.decode_table(),
                exp_blob,
                tile_offsets: vec![0, tile_len as u64, (2 * tile_len) as u64],
                sm_bytes: vec![0u8; 8 * 2048],
            };
            let err = TansBf16GpuWeight::upload(&gpu, &crafted)
                .expect_err("#0231 tail-pad divergence counterexample MUST be rejected");
            assert!(
                err.to_string().contains("slice budget"),
                "expected per-lane slice budget rejection, got: {err}"
            );
        }

        // 4c. Non-zero lane_offsets[0] and non-monotonic lane_offsets must fail closed.
        {
            let mut bad_l0 = valid.clone();
            bad_l0.exp_blob[64..66].copy_from_slice(&1u16.to_le_bytes());
            assert!(
                TansBf16GpuWeight::upload(&gpu, &bad_l0).is_err(),
                "lane_offsets[0] != 0 must fail closed"
            );

            let mut non_mono = valid.clone();
            non_mono.exp_blob[64 + 2..64 + 4].copy_from_slice(&2u16.to_le_bytes());
            non_mono.exp_blob[64 + 4..64 + 6].copy_from_slice(&1u16.to_le_bytes());
            assert!(
                TansBf16GpuWeight::upload(&gpu, &non_mono).is_err(),
                "non-monotonic lane_offsets must fail closed"
            );
        }

        // 5. Crafted short tANS-FP8 compressed tile (< 128B) and bad raw-tile length (L3).
        let fp8_bytes: Vec<u8> = (0..(4 * 64)).map(|i| ((i * 37) & 0x7E) as u8).collect();
        let fp8_valid = TansFp8Matrix::encode_fp8(&fp8_bytes, 4, 64).expect("valid fp8");
        let mut fp8_short = fp8_valid.clone();
        fp8_short.exp_blob = vec![0u8; 32 + TANS_FP8_TAIL_PAD];
        fp8_short.tile_offsets = vec![0, 32];
        assert!(
            TansFp8GpuWeight::upload(&gpu, &fp8_short).is_err(),
            "FP8 compressed tile shorter than 128B header must fail closed"
        );
        {
            // Crafted raw FP8 tile (`0x8000` flag) with mismatched byte length must fail closed.
            let mut fp8_bad_raw = fp8_valid.clone();
            let mut raw_blob = vec![0u8; 16 + TANS_FP8_TAIL_PAD];
            raw_blob[0..2].copy_from_slice(&TANS_FP8_RAW_TILE_FLAG.to_le_bytes());
            fp8_bad_raw.exp_blob = raw_blob;
            fp8_bad_raw.tile_offsets = vec![0, 16];
            assert!(
                TansFp8GpuWeight::upload(&gpu, &fp8_bad_raw).is_err(),
                "FP8 raw tile with mismatched length must fail closed"
            );
        }

        // 5b. Encoder edge cases remain accepted (single-symbol table, K=32, odd K FP8, raw FP8).
        {
            let one_sym_bits = vec![0x3F80u16; 4 * 32];
            let one_sym = TansBf16Matrix::compress_bf16_bits(&one_sym_bits, 4, 32)
                .expect("one-symbol K=32 BF16");
            let w_one = TansBf16GpuWeight::upload(&gpu, &one_sym)
                .expect("one-symbol K=32 BF16 must upload cleanly");
            w_one.free(&gpu).expect("free w_one");

            let odd_fp8_bytes: Vec<u8> =
                (0..(4 * 33)).map(|i| ((i * 19 + 7) & 0x7E) as u8).collect();
            let odd_fp8 = TansFp8Matrix::encode_fp8(&odd_fp8_bytes, 4, 33).expect("odd K=33 FP8");
            let w_odd =
                TansFp8GpuWeight::upload(&gpu, &odd_fp8).expect("odd K FP8 must upload cleanly");
            w_odd.free(&gpu).expect("free w_odd");

            // High-entropy FP8 bytes across a full 4x2048 tile trigger raw-fallback (`0x8000`).
            let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
            let raw_fp8_bytes: Vec<u8> = (0..(4 * 2048))
                .map(|_| {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let b = (rng >> 56) as u8;
                    if (b & 0x7F) == 0x7F { b & !1 } else { b }
                })
                .collect();
            let raw_fp8 = TansFp8Matrix::encode_fp8(&raw_fp8_bytes, 4, 2048).expect("raw-tile FP8");
            let w_raw = TansFp8GpuWeight::upload(&gpu, &raw_fp8)
                .expect("valid raw-fallback FP8 tile must upload cleanly");
            w_raw.free(&gpu).expect("free w_raw");
        }

        // 5c. Misaligned FP8 GEMV input/output pointers fail closed (including output+2 on fp32out).
        {
            let w_fp8 = TansFp8GpuWeight::upload(&gpu, &fp8_valid).expect("upload fp8");
            let fp8_bf16_k = gpu
                .kernel(TANS_FP8_KERNEL_MODULE, TANS_FP8_GEMV_BF16_KERNEL)
                .expect("fp8 bf16 k");
            let fp8_f32_k = gpu
                .kernel(TANS_FP8_KERNEL_MODULE, TANS_FP8_GEMV_FP32OUT_KERNEL)
                .expect("fp8 f32 k");
            let in_buf = gpu.alloc(64 * BF16_BYTES + 16).expect("fp8 in");
            let out_buf = gpu.alloc(4 * F32_BYTES + 16).expect("fp8 out");
            assert!(
                w_fp8
                    .gemv_bf16(&gpu, fp8_bf16_k, in_buf.offset(1), out_buf, 0)
                    .is_err(),
                "unaligned 1B FP8 input pointer must fail closed"
            );
            assert!(
                w_fp8
                    .gemv_bf16(&gpu, fp8_bf16_k, in_buf, out_buf.offset(1), 0)
                    .is_err(),
                "unaligned 1B FP8 BF16 output pointer must fail closed"
            );
            assert!(
                w_fp8
                    .gemv_fp32out(&gpu, fp8_f32_k, in_buf, out_buf.offset(2), 0)
                    .is_err(),
                "2-byte misaligned FP8 FP32 output pointer must fail closed"
            );
            assert!(gpu.take_launches().is_empty());
            w_fp8.free(&gpu).expect("free w_fp8");
            gpu.free(in_buf).expect("free fp8 in");
            gpu.free(out_buf).expect("free fp8 out");
        }

        // 6. Misaligned activation / output pointers fail closed before launch (L8).
        let w = TansBf16GpuWeight::upload(&gpu, &valid).expect("upload valid");
        let gemv_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_KERNEL)
            .expect("gemv_k");
        let mtile_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_GEMV_BF16_MTILE4_KERNEL)
            .expect("mtile_k");
        let silu_k = gpu
            .kernel(
                TANS_BF16_KERNEL_MODULE,
                TANS_BF16_GEMV_SILU_INPUT_BF16_KERNEL,
            )
            .expect("silu_k");
        let dequant_k = gpu
            .kernel(TANS_BF16_KERNEL_MODULE, TANS_BF16_DEQUANT_KERNEL)
            .expect("dequant_k");
        let input = gpu.alloc(64 * BF16_BYTES + 16).expect("input");
        let output = gpu.alloc(4 * 64 * BF16_BYTES + 16).expect("output");
        assert!(
            w.gemv_bf16(&gpu, gemv_k, input.offset(2), output, 0)
                .is_err(),
            "unaligned uint4 input pointer must fail closed"
        );
        assert!(
            w.gemv_bf16_mtile4(&gpu, mtile_k, input.offset(8), output, 1, 0)
                .is_err(),
            "unaligned uint4 input pointer on mtile4 must fail closed"
        );
        assert!(
            w.gemv_silu_input_bf16(&gpu, silu_k, input, input.offset(4), output, 1, 0)
                .is_err(),
            "unaligned uint4 up_out pointer on silu_input must fail closed"
        );
        assert!(
            w.dequant_bf16(&gpu, dequant_k, output.offset(8), 0)
                .is_err(),
            "unaligned uint4 out_bf16 pointer on dequant must fail closed"
        );
        assert!(gpu.take_launches().is_empty());

        w.free(&gpu).expect("free w");
        gpu.free(input).expect("free input");
        gpu.free(output).expect("free output");
    }
}
