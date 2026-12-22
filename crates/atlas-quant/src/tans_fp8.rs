// SPDX-License-Identifier: AGPL-3.0-only

//! Bit-exact lossless GPU `tANS-FP8` ("DFloat6-tANS") weight compression and reference GEMV.
//!
//! Splits each IEEE/OCP `FP8 E4M3FN` weight byte `b = [sign(1) | exp(4) | mant(3)]` into a
//! 4-bit exponent (`exp4`) and a 4-bit `(sign << 3) | mantissa` nibble (`sm4`) via an exact
//! 256-state bijection, then packs two adjacent weights `(w0, w1)` along `K` into two bytes:
//! - `sm_pair` (`[sm1:4 | sm0:4]`): stored uncompressed in row-major `[rows, ceil(cols / 2)]`
//!   (`4.0 bpw` for even `cols`) for coalesced `uint2` GPU reads (`16` FP8 weights per lane step).
//! - `exp_pair` (`[exp1:4 | exp0:4]`, `256` states): entropy-coded with 32-lane warp-parallel
//!   `tANS` (`L = 2048, R = 11`, `8 KiB` SMEM LUT) into `(4, 2048)` warp tiles matching
//!   `kernels/gb10/common/tans_fp8_gemv.cu` bit-for-bit.
//!
//! Pairing two exponents per `tANS` symbol doubles GPU decode throughput (2 weights per LUT
//! lookup) and captures adjacent-weight exponent correlation, yielding `~6.1–6.8 bpw` on
//! trained LLM `FP8` weights with **0 differing bits** across all `65,536` `(w0, w1)` byte pairs
//! (including `±0.0`, all subnormals, normals, and `0x7F`/`0xFF` `NaN` bit patterns).
//! Incompressible or tiny tiles automatically fall back to a 4-byte-header raw coalesced layout
//! flagged by [`TANS_FP8_RAW_TILE_FLAG`] so adversarial data never blows up SMEM or storage.

use std::mem::size_of;

use thiserror::Error;

use crate::fp8::fp8_e4m3_to_f32;
use crate::tans::{
    TANS_LOG2_TABLE, TANS_TABLE_SIZE, TANS_TAIL_PAD_BYTES, TANS_TILE_HEADER_BYTES, TANS_WARP_LANES,
    TansCodebook, TansError, decode_warp_tile_with_table,
};
use crate::tans_bf16::bf16_bits_to_f32;

/// Number of output rows covered by one `tANS-FP8` warp tile (`4`).
pub const TANS_FP8_TILE_ROWS: usize = 4;

/// Number of input columns (`K` weights) covered by one `tANS-FP8` warp tile (`2048`).
///
/// Each full tile covers `4 * 2048 = 8,192` FP8 weights (`4,096` paired symbols = `128` symbols
/// per warp lane), keeping the 128-byte warp header at `0.125 bpw` and bounding compressed tiles
/// well within GPU SMEM staging and `u16` lane offsets.
pub const TANS_FP8_TILE_K: usize = 2048;

/// Number of adjacent weight pairs per row in one `tANS-FP8` warp tile (`1024`).
pub const TANS_FP8_TILE_PAIRS: usize = TANS_FP8_TILE_K / 2;

/// Number of contiguous pairs processed per warp lane in each vectorized step (`8` pairs = `16` weights).
pub const TANS_FP8_PAIR_VEC: usize = 8;

/// Number of weight pairs covered by one vectorized 32-lane warp step (`32 * 8 = 256` pairs = `512` weights).
pub const TANS_FP8_WARP_PAIRS: usize = TANS_WARP_LANES * TANS_FP8_PAIR_VEC;

/// Number of FP8 weights covered by one vectorized 32-lane warp step (`512`).
pub const TANS_FP8_WARP_WEIGHTS: usize = TANS_FP8_WARP_PAIRS * 2;

/// Mandatory trailing zero pad bytes appended to `exp_blob` for safe 32-bit `SHF.R` funnel reads.
pub const TANS_FP8_TAIL_PAD: usize = TANS_TAIL_PAD_BYTES;

/// High-bit tile header flag marking an uncompressed raw fallback tile (`0x8000`).
///
/// Valid `tANS` tiles store `init_state[0]` in `0..2048` (`0x0000..=0x07FF`), so bit 15 of the
/// first little-endian `u16` is always `0` on compressed tiles and `1` on raw fallback tiles.
pub const TANS_FP8_RAW_TILE_FLAG: u16 = 0x8000;

/// Byte length of the raw fallback tile header (`[0x00, 0x80, 0x00, 0x00]`).
pub const TANS_FP8_RAW_TILE_HEADER_BYTES: usize = 4;

/// Default 2D FP8 block-scale tile size along `N` and `K` (`128`).
pub const TANS_FP8_DEFAULT_SCALE_BLOCK: usize = 128;

/// Errors returned by `tANS-FP8` compression, decompression, or reference GEMV.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum TansFp8Error {
    /// Matrix dimensions are zero or overflow `usize`.
    #[error("invalid tANS-FP8 dimensions [{rows}, {cols}]: {reason}")]
    InvalidDimensions {
        /// Matrix row count (`N`).
        rows: usize,
        /// Matrix column count (`K`).
        cols: usize,
        /// Explanation of the violated invariant.
        reason: &'static str,
    },

    /// Block-scale granularity is zero when `block_scales` is present.
    #[error("invalid FP8 scale block [{scale_block_n}, {scale_block_k}]: dimensions must be >= 1")]
    InvalidScaleBlock {
        /// Row block height.
        scale_block_n: usize,
        /// Column block width.
        scale_block_k: usize,
    },

    /// Input or internal buffer length does not match expected shape.
    #[error("{field} length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Buffer identifier.
        field: &'static str,
        /// Expected element or byte count.
        expected: usize,
        /// Actual element or byte count.
        actual: usize,
    },

    /// Underlying 32-lane `tANS` codebook or bitstream error.
    #[error(transparent)]
    Tans(#[from] TansError),

    /// Compressed matrix metadata, tile header, or tile offsets failed structural validation.
    #[error("corrupt tANS-FP8 matrix: {0}")]
    CorruptMatrix(&'static str),

    /// `tANS` decode table violated the Ch. 6.1 Kraft-partition bijectivity invariant.
    #[error(
        "corrupt tANS table for symbol {symbol}: witness {witness} != {expected_table_size} ({reason})"
    )]
    CorruptTansTable {
        /// Symbol whose state intervals failed to partition `[0, 2048)`.
        symbol: u8,
        /// Failing Kraft width sum or overlapping/uncovered state slot witness.
        witness: usize,
        /// Expected table size (`2048`).
        expected_table_size: usize,
        /// Explanation of the violated Kraft-partition invariant.
        reason: &'static str,
    },
}

/// Split an `FP8 E4M3` byte `b = [sign(1):7 | exp(4):6..3 | mant(3):2..0]` into `(exp4, sm4)`.
///
/// - `exp4 = (b >> 3) & 0x0F` (4-bit exponent in `0..=15`).
/// - `sm4  = ((b & 0x80) >> 4) | (b & 0x07)` (bit 3 = sign, bits 2..0 = mantissa).
///
/// Exact 256-state bijection with [`fp8_join_exp_sm`].
#[inline]
#[must_use]
pub const fn fp8_split_exp_sm(b: u8) -> (u8, u8) {
    let exp4 = (b >> 3) & 0x0F;
    let sm4 = ((b & 0x80) >> 4) | (b & 0x07);
    (exp4, sm4)
}

/// Reconstruct an `FP8 E4M3` byte from `(exp4, sm4)` produced by [`fp8_split_exp_sm`].
///
/// Exact 256-state inverse of [`fp8_split_exp_sm`].
#[inline]
#[must_use]
pub const fn fp8_join_exp_sm(exp4: u8, sm4: u8) -> u8 {
    ((sm4 & 0x08) << 4) | ((exp4 & 0x0F) << 3) | (sm4 & 0x07)
}

/// Split two adjacent `FP8 E4M3` weights `(w0, w1)` into `(exp_pair, sm_pair)`.
///
/// - `exp_pair = (exp0 & 0x0F) | ((exp1 & 0x0F) << 4)` (1-byte symbol in `0..=255`).
/// - `sm_pair  = (sm0 & 0x0F) | ((sm1 & 0x0F) << 4)` (1 raw byte = `4.0 bpw`).
///
/// Exact 65,536-state bijection with [`fp8_pair_join`].
#[inline]
#[must_use]
pub const fn fp8_pair_split(w0: u8, w1: u8) -> (u8, u8) {
    let (exp0, sm0) = fp8_split_exp_sm(w0);
    let (exp1, sm1) = fp8_split_exp_sm(w1);
    let exp_pair = (exp0 & 0x0F) | ((exp1 & 0x0F) << 4);
    let sm_pair = (sm0 & 0x0F) | ((sm1 & 0x0F) << 4);
    (exp_pair, sm_pair)
}

/// Reconstruct two adjacent `FP8 E4M3` weights `(w0, w1)` from `(exp_pair, sm_pair)`.
///
/// Exact 65,536-state inverse of [`fp8_pair_split`] with zero differing bits across all
/// `65,536` byte pairs (including `±0.0`, subnormals, and `0x7F`/`0xFF` `NaN`).
#[inline]
#[must_use]
pub const fn fp8_pair_join(exp_pair: u8, sm_pair: u8) -> (u8, u8) {
    let w0 = fp8_join_exp_sm(exp_pair & 0x0F, sm_pair & 0x0F);
    let w1 = fp8_join_exp_sm(exp_pair >> 4, sm_pair >> 4);
    (w0, w1)
}

/// Bit-exact lossless GPU `tANS-FP8` compressed `[rows, cols]` weight matrix.
///
/// Wire layout matches `kernels/gb10/common/tans_fp8_gemv.cu` bit-for-bit:
/// - `sm_bytes`: row-major `[rows, ceil(cols / 2)]` packed sign+mantissa pair bytes (`4.0 bpw`
///   for even `cols`; odd `cols` zero-pads the high nibble of the final pair in each row).
/// - `codebook`: `R = 11` (`L = 2048`) paired-exponent `tANS` codebook (`8 KiB` GPU SMEM LUT
///   via [`TansCodebook::decode_table`]).
/// - `exp_blob`: concatenated `(4, 2048)` warp tiles (either `128 B`-header 32-lane `tANS` or
///   `4 B`-header raw fallback flagged by [`TANS_FP8_RAW_TILE_FLAG`]), terminated with
///   [`TANS_FP8_TAIL_PAD`] (`8`) zero bytes.
/// - `tile_offsets`: `u64` byte offsets into `exp_blob` of length `num_row_tiles * num_k_tiles + 1`.
/// - `block_scales`: optional row-major `[ceil(rows / scale_block_n), ceil(cols / scale_block_k)]`
///   `BF16` (`u16` bits) per-block scale factors (typically `128 × 128`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TansFp8Matrix {
    /// Number of output rows (`N >= 1`).
    pub rows: usize,
    /// Number of input columns (`K >= 1`).
    pub cols: usize,
    /// Paired-exponent `R = 11` (`L = 2048`) `tANS` codebook.
    pub codebook: TansCodebook,
    /// Concatenated 32-lane warp tiles plus `8` trailing zero pad bytes.
    pub exp_blob: Vec<u8>,
    /// `u64` byte offsets into `exp_blob` (`len == num_row_tiles * num_k_tiles + 1`).
    pub tile_offsets: Vec<u64>,
    /// Uncompressed row-major `[rows, ceil(cols / 2)]` packed sign+mantissa pair bytes.
    pub sm_bytes: Vec<u8>,
    /// Optional row-major `BF16` (`u16` bits) 2D block scales.
    pub block_scales: Option<Vec<u16>>,
    /// Row block height for `block_scales` (`0` when unscaled).
    pub scale_block_n: usize,
    /// Column block width for `block_scales` (`0` when unscaled).
    pub scale_block_k: usize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<TansFp8Matrix>();
    assert_send_sync::<TansFp8Error>();
};

fn validate_dims(rows: usize, cols: usize) -> Result<usize, TansFp8Error> {
    if rows == 0 || cols == 0 {
        return Err(TansFp8Error::InvalidDimensions {
            rows,
            cols,
            reason: "requires rows >= 1 and cols >= 1",
        });
    }
    rows.checked_mul(cols)
        .ok_or(TansFp8Error::InvalidDimensions {
            rows,
            cols,
            reason: "rows * cols overflows usize",
        })
}

/// Validate a `U32 [2048]` `tANS` decode table for state bounds and exact per-symbol `[0, 2048)`
/// Kraft-partition bijectivity (*Book of Proof* Ch. 6.1 contradiction refuter) in `O(2048)` time.
///
/// Every symbol `sym` appearing in `table` must have interval widths summing to `2048` and
/// half-open transition intervals `[next_base, next_base + 2^nb)` that are pairwise disjoint
/// and cover `[0, 2048)` completely.
///
/// # Errors
/// Returns [`TansFp8Error::Tans`] if any slot has `nb > 11` or out-of-bounds `next_base`, or
/// [`TansFp8Error::CorruptTansTable`] with an exact witness `(symbol, witness, 2048)` if any
/// symbol fails the Kraft sum or disjoint `[0, 2048)` coverage check.
pub fn validate_tans_table(table: &[u32; TANS_TABLE_SIZE]) -> Result<(), TansFp8Error> {
    const NONE: u16 = u16::MAX;
    let mut head = [NONE; 256];
    let mut next_slot = [NONE; TANS_TABLE_SIZE];
    let mut kraft_sum = [0usize; 256];

    for (state, &entry) in table.iter().enumerate() {
        let sym = (entry & 0xFF) as usize;
        let nb = ((entry >> 8) & 0xFF) as usize;
        let next_base = (entry >> 16) as usize;
        if nb > TANS_LOG2_TABLE {
            return Err(TansFp8Error::Tans(TansError::CorruptStream(
                "tANS table entry exceeds state bounds",
            )));
        }
        let width = 1usize << nb;
        if next_base.saturating_add(width - 1) >= TANS_TABLE_SIZE {
            return Err(TansFp8Error::Tans(TansError::CorruptStream(
                "tANS table entry exceeds state bounds",
            )));
        }
        kraft_sum[sym] += width;
        next_slot[state] = head[sym];
        head[sym] = state as u16;
    }

    // Exact O(2048) interval-partition check via discrete coverage derivative:
    // `cov(x) == 1` for all `x in 0..L` iff `diff[0] == +1`, `diff[L] == -1`, and `diff[1..L] == 0`.
    let mut diff = [0i32; TANS_TABLE_SIZE + 1];
    for sym in 0..256 {
        let first = head[sym];
        if first == NONE {
            continue;
        }
        let sym_u8 = sym as u8;
        if kraft_sum[sym] != TANS_TABLE_SIZE {
            return Err(TansFp8Error::CorruptTansTable {
                symbol: sym_u8,
                witness: kraft_sum[sym],
                expected_table_size: TANS_TABLE_SIZE,
                reason: "Kraft interval width sum mismatch",
            });
        }

        let mut cur = first;
        while cur != NONE {
            let entry = table[usize::from(cur)];
            let nb = ((entry >> 8) & 0xFF) as usize;
            let start = (entry >> 16) as usize;
            let end = start + (1usize << nb);
            diff[start] += 1;
            diff[end] -= 1;
            cur = next_slot[usize::from(cur)];
        }
        diff[0] -= 1;
        diff[TANS_TABLE_SIZE] += 1;

        if diff[0] != 0 {
            return Err(TansFp8Error::CorruptTansTable {
                symbol: sym_u8,
                witness: 0,
                expected_table_size: TANS_TABLE_SIZE,
                reason: "overlapping or uncovered state interval at 0",
            });
        }
        if diff[TANS_TABLE_SIZE] != 0 {
            return Err(TansFp8Error::CorruptTansTable {
                symbol: sym_u8,
                witness: TANS_TABLE_SIZE - 1,
                expected_table_size: TANS_TABLE_SIZE,
                reason: "overlapping or uncovered state interval at upper boundary",
            });
        }

        let mut cur = first;
        while cur != NONE {
            let entry = table[usize::from(cur)];
            let nb = ((entry >> 8) & 0xFF) as usize;
            let start = (entry >> 16) as usize;
            let end = start + (1usize << nb);
            if diff[start] != 0 {
                return Err(TansFp8Error::CorruptTansTable {
                    symbol: sym_u8,
                    witness: start,
                    expected_table_size: TANS_TABLE_SIZE,
                    reason: "overlapping or uncovered state interval",
                });
            }
            if diff[end] != 0 {
                return Err(TansFp8Error::CorruptTansTable {
                    symbol: sym_u8,
                    witness: end,
                    expected_table_size: TANS_TABLE_SIZE,
                    reason: "overlapping or uncovered state interval",
                });
            }
            cur = next_slot[usize::from(cur)];
        }
    }
    Ok(())
}

fn validate_block_scales(
    rows: usize,
    cols: usize,
    scales: &[u16],
    scale_block_n: usize,
    scale_block_k: usize,
) -> Result<(usize, usize), TansFp8Error> {
    if scale_block_n == 0 || scale_block_k == 0 {
        return Err(TansFp8Error::InvalidScaleBlock {
            scale_block_n,
            scale_block_k,
        });
    }
    let sn = rows.div_ceil(scale_block_n);
    let sk = cols.div_ceil(scale_block_k);
    let expected = sn.checked_mul(sk).ok_or(TansFp8Error::InvalidDimensions {
        rows,
        cols,
        reason: "block scale grid overflows usize",
    })?;
    if scales.len() != expected {
        return Err(TansFp8Error::LengthMismatch {
            field: "block_scales",
            expected,
            actual: scales.len(),
        });
    }
    Ok((sn, sk))
}

#[inline]
const fn tile_geometry(k_len: usize) -> (usize, usize) {
    let p_len = k_len.div_ceil(2);
    let full_iters = k_len / TANS_FP8_WARP_WEIGHTS;
    let rem_pairs = p_len - full_iters * TANS_FP8_WARP_PAIRS;
    let tail_steps = rem_pairs.div_ceil(TANS_WARP_LANES);
    (full_iters, tail_steps)
}

#[inline]
const fn raw_tile_payload_bytes(r_len: usize, full_iters: usize, tail_steps: usize) -> usize {
    r_len * (full_iters * TANS_FP8_WARP_PAIRS + tail_steps * TANS_WARP_LANES)
}

#[inline]
const fn is_raw_tile(tile_bytes: &[u8]) -> bool {
    tile_bytes.len() >= 2 && (tile_bytes[1] & 0x80) != 0
}

impl TansFp8Matrix {
    /// Compress a row-major `[rows, cols]` `FP8 E4M3` weight matrix into bit-exact `tANS-FP8`.
    ///
    /// Supports arbitrary `rows >= 1, cols >= 1`; odd `cols` and tail lanes are zero-padded with
    /// `0x00` during tile encoding and masked cleanly during decoding and GEMV.
    ///
    /// # Errors
    /// Returns [`TansFp8Error::InvalidDimensions`] if `rows == 0`, `cols == 0`, or dimensions
    /// overflow; [`TansFp8Error::LengthMismatch`] if `fp8_weights.len() != rows * cols`; or
    /// [`TansFp8Error::Tans`] if codebook construction fails.
    pub fn encode_fp8(fp8_weights: &[u8], rows: usize, cols: usize) -> Result<Self, TansFp8Error> {
        Self::encode_inner(fp8_weights, rows, cols, None, 0, 0)
    }

    /// Compress a row-major `[rows, cols]` `FP8 E4M3` weight matrix together with 2D `BF16` block scales.
    ///
    /// `block_scales` has row-major shape `[ceil(rows / scale_block_n), ceil(cols / scale_block_k)]`
    /// encoded as raw `BF16` `u16` bit patterns (matching `128 × 128` checkpoint scale grids).
    ///
    /// # Errors
    /// Returns [`TansFp8Error::InvalidScaleBlock`] if either scale block dimension is zero,
    /// [`TansFp8Error::LengthMismatch`] if `fp8_weights` or `block_scales` lengths do not match,
    /// or propagates encoding errors from [`Self::encode_fp8`].
    pub fn encode_fp8_blockscaled(
        fp8_weights: &[u8],
        rows: usize,
        cols: usize,
        block_scales: &[u16],
        scale_block_n: usize,
        scale_block_k: usize,
    ) -> Result<Self, TansFp8Error> {
        let _ = validate_dims(rows, cols)?;
        let _ = validate_block_scales(rows, cols, block_scales, scale_block_n, scale_block_k)?;
        Self::encode_inner(
            fp8_weights,
            rows,
            cols,
            Some(block_scales.to_vec()),
            scale_block_n,
            scale_block_k,
        )
    }

    fn encode_inner(
        fp8_weights: &[u8],
        rows: usize,
        cols: usize,
        block_scales: Option<Vec<u16>>,
        scale_block_n: usize,
        scale_block_k: usize,
    ) -> Result<Self, TansFp8Error> {
        let total = validate_dims(rows, cols)?;
        if fp8_weights.len() != total {
            return Err(TansFp8Error::LengthMismatch {
                field: "fp8_weights",
                expected: total,
                actual: fp8_weights.len(),
            });
        }

        let pairs_per_row = cols.div_ceil(2);
        let sm_total = rows
            .checked_mul(pairs_per_row)
            .ok_or(TansFp8Error::InvalidDimensions {
                rows,
                cols,
                reason: "rows * ceil(cols / 2) overflows usize",
            })?;

        // Pass 1: extract row-major `sm_bytes` and build the empirical paired-exponent histogram.
        let mut exp_freqs = [0u64; 256];
        let mut sm_bytes = Vec::with_capacity(sm_total);
        for r in 0..rows {
            let row = &fp8_weights[r * cols..(r + 1) * cols];
            for p in 0..pairs_per_row {
                let k0 = p * 2;
                let w0 = row[k0];
                let w1 = if k0 + 1 < cols { row[k0 + 1] } else { 0x00 };
                let (exp_pair, sm_pair) = fp8_pair_split(w0, w1);
                exp_freqs[usize::from(exp_pair)] += 1;
                sm_bytes.push(sm_pair);
            }
        }

        let num_row_tiles = rows.div_ceil(TANS_FP8_TILE_ROWS);
        let num_k_tiles = cols.div_ceil(TANS_FP8_TILE_K);
        let total_tiles =
            num_row_tiles
                .checked_mul(num_k_tiles)
                .ok_or(TansFp8Error::InvalidDimensions {
                    rows,
                    cols,
                    reason: "tile count overflows usize",
                })?;

        // Account for 0x00 padding lanes in the final K-tile when its tail pairs are not a multiple of 32.
        let last_k_start = (num_k_tiles - 1) * TANS_FP8_TILE_K;
        let last_k_len = cols - last_k_start;
        let last_p_len = last_k_len.div_ceil(2);
        let (last_full_iters, last_tail_steps) = tile_geometry(last_k_len);
        let covered_pairs =
            last_full_iters * TANS_FP8_WARP_PAIRS + last_tail_steps * TANS_WARP_LANES;
        let pad_pairs_per_row = covered_pairs.saturating_sub(last_p_len);
        if pad_pairs_per_row > 0 {
            exp_freqs[0] = exp_freqs[0].saturating_add((pad_pairs_per_row * rows) as u64);
        }

        let codebook = TansCodebook::from_frequencies(&exp_freqs)?;

        let mut tile_offsets = Vec::with_capacity(total_tiles + 1);
        tile_offsets.push(0u64);

        // Estimate ~0.35 B/weight for paired exponents plus 128 B per tile header.
        let est_blob = (total / 3)
            .saturating_add(total_tiles.saturating_mul(TANS_TILE_HEADER_BYTES))
            .saturating_add(TANS_FP8_TAIL_PAD);
        let mut exp_blob = Vec::with_capacity(est_blob);

        let max_lane_syms = TANS_FP8_TILE_ROWS * (TANS_FP8_TILE_PAIRS / TANS_WARP_LANES);
        let mut lane_bufs: Vec<Vec<u8>> = (0..TANS_WARP_LANES)
            .map(|_| Vec::with_capacity(max_lane_syms))
            .collect();

        // Pass 2: encode each (r_len <= 4, k_len <= 2048) tile in GPU warp-lane order,
        // falling back to raw coalesced storage whenever compressed size >= raw size.
        for rt in 0..num_row_tiles {
            let r_start = rt * TANS_FP8_TILE_ROWS;
            let r_len = (rows - r_start).min(TANS_FP8_TILE_ROWS);

            for kt in 0..num_k_tiles {
                let k_start = kt * TANS_FP8_TILE_K;
                let k_len = (cols - k_start).min(TANS_FP8_TILE_K);
                let p_start = kt * TANS_FP8_TILE_PAIRS;
                let (full_iters, tail_steps) = tile_geometry(k_len);

                for (lane, buf) in lane_bufs.iter_mut().enumerate() {
                    buf.clear();
                    for iter in 0..full_iters {
                        let p_base =
                            p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                        for r in 0..r_len {
                            let row = &fp8_weights[(r_start + r) * cols..(r_start + r + 1) * cols];
                            for j in 0..TANS_FP8_PAIR_VEC {
                                let k0 = (p_base + j) * 2;
                                buf.push(fp8_pair_split(row[k0], row[k0 + 1]).0);
                            }
                        }
                    }

                    let tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                    for ts in 0..tail_steps {
                        let p_idx = tail_p_start + ts * TANS_WARP_LANES + lane;
                        for r in 0..r_len {
                            if p_idx < pairs_per_row {
                                let row =
                                    &fp8_weights[(r_start + r) * cols..(r_start + r + 1) * cols];
                                let k0 = p_idx * 2;
                                let w0 = row[k0];
                                let w1 = if k0 + 1 < cols { row[k0 + 1] } else { 0x00 };
                                buf.push(fp8_pair_split(w0, w1).0);
                            } else {
                                buf.push(0x00);
                            }
                        }
                    }
                }

                let raw_payload_len = raw_tile_payload_bytes(r_len, full_iters, tail_steps);
                let raw_total_len = TANS_FP8_RAW_TILE_HEADER_BYTES + raw_payload_len;

                let lane_slices: [&[u8]; TANS_WARP_LANES] =
                    std::array::from_fn(|lane| lane_bufs[lane].as_slice());
                let compressed = match codebook.encode_warp_tile(&lane_slices) {
                    Ok(tile) if tile.len() < raw_total_len => Some(tile),
                    Ok(_) | Err(TansError::CorruptStream(_)) => None,
                    Err(err) => return Err(TansFp8Error::Tans(err)),
                };

                if let Some(tile) = compressed {
                    exp_blob.extend_from_slice(&tile);
                } else {
                    // Emit 4-byte raw fallback header (flag 0x8000 LE + 2 reserved zero bytes)
                    // followed by coalesced warp-step exp_pair bytes.
                    let [flag_lo, flag_hi] = TANS_FP8_RAW_TILE_FLAG.to_le_bytes();
                    exp_blob.extend_from_slice(&[flag_lo, flag_hi, 0x00, 0x00]);
                    for iter in 0..full_iters {
                        let iter_base = iter * r_len * TANS_FP8_PAIR_VEC;
                        for r in 0..r_len {
                            let row_off = iter_base + r * TANS_FP8_PAIR_VEC;
                            for buf in &lane_bufs {
                                exp_blob
                                    .extend_from_slice(&buf[row_off..row_off + TANS_FP8_PAIR_VEC]);
                            }
                        }
                    }
                    let tail_base = full_iters * r_len * TANS_FP8_PAIR_VEC;
                    for ts in 0..tail_steps {
                        let ts_base = tail_base + ts * r_len;
                        for r in 0..r_len {
                            let idx = ts_base + r;
                            for buf in &lane_bufs {
                                exp_blob.push(buf[idx]);
                            }
                        }
                    }
                }

                tile_offsets.push(exp_blob.len() as u64);
            }
        }

        exp_blob.extend_from_slice(&[0u8; TANS_FP8_TAIL_PAD]);

        Ok(Self {
            rows,
            cols,
            codebook,
            exp_blob,
            tile_offsets,
            sm_bytes,
            block_scales,
            scale_block_n,
            scale_block_k,
        })
    }

    /// Decompress back to exact row-major `[rows, cols]` `FP8 E4M3` bytes (`0` differing bits).
    ///
    /// Validates all structural invariants (dimensions, buffer lengths, monotonic tile offsets,
    /// tail padding, raw fallback lengths, and `tANS` state transitions) and fails closed on
    /// any corruption.
    ///
    /// # Errors
    /// Returns [`TansFp8Error`] if dimensions, buffer lengths, tile offsets, or any tile stream
    /// is malformed or truncated.
    pub fn decode_fp8(&self) -> Result<Vec<u8>, TansFp8Error> {
        let total = validate_dims(self.rows, self.cols)?;
        let table = self.codebook.decode_table();
        validate_tans_table(table)?;

        let pairs_per_row = self.cols.div_ceil(2);
        let expected_sm =
            self.rows
                .checked_mul(pairs_per_row)
                .ok_or(TansFp8Error::InvalidDimensions {
                    rows: self.rows,
                    cols: self.cols,
                    reason: "rows * ceil(cols / 2) overflows usize",
                })?;
        if self.sm_bytes.len() != expected_sm {
            return Err(TansFp8Error::LengthMismatch {
                field: "sm_bytes",
                expected: expected_sm,
                actual: self.sm_bytes.len(),
            });
        }
        if self.exp_blob.len() < TANS_FP8_TAIL_PAD {
            return Err(TansFp8Error::CorruptMatrix(
                "exp_blob shorter than mandatory 8-byte tail pad",
            ));
        }
        let payload_limit = self.exp_blob.len() - TANS_FP8_TAIL_PAD;

        let num_row_tiles = self.rows.div_ceil(TANS_FP8_TILE_ROWS);
        let num_k_tiles = self.cols.div_ceil(TANS_FP8_TILE_K);
        let total_tiles =
            num_row_tiles
                .checked_mul(num_k_tiles)
                .ok_or(TansFp8Error::InvalidDimensions {
                    rows: self.rows,
                    cols: self.cols,
                    reason: "tile count overflows usize",
                })?;

        let expected_offsets = total_tiles
            .checked_add(1)
            .ok_or(TansFp8Error::CorruptMatrix("tile_offsets length overflow"))?;
        if self.tile_offsets.len() != expected_offsets {
            return Err(TansFp8Error::LengthMismatch {
                field: "tile_offsets",
                expected: expected_offsets,
                actual: self.tile_offsets.len(),
            });
        }
        if self.tile_offsets[0] != 0 {
            return Err(TansFp8Error::CorruptMatrix("tile_offsets[0] must be 0"));
        }

        let mut out = vec![0u8; total];

        for rt in 0..num_row_tiles {
            let r_start = rt * TANS_FP8_TILE_ROWS;
            let r_len = (self.rows - r_start).min(TANS_FP8_TILE_ROWS);

            for kt in 0..num_k_tiles {
                let tile_idx = rt * num_k_tiles + kt;
                let start = usize::try_from(self.tile_offsets[tile_idx])
                    .map_err(|_| TansFp8Error::CorruptMatrix("tile start offset exceeds usize"))?;
                let end = usize::try_from(self.tile_offsets[tile_idx + 1])
                    .map_err(|_| TansFp8Error::CorruptMatrix("tile end offset exceeds usize"))?;
                if start > end || end > payload_limit {
                    return Err(TansFp8Error::CorruptMatrix(
                        "tile byte offsets out of bounds or non-monotonic",
                    ));
                }

                let tile_bytes = &self.exp_blob[start..end];
                let k_start = kt * TANS_FP8_TILE_K;
                let k_len = (self.cols - k_start).min(TANS_FP8_TILE_K);
                let p_start = kt * TANS_FP8_TILE_PAIRS;
                let (full_iters, tail_steps) = tile_geometry(k_len);

                if is_raw_tile(tile_bytes) {
                    let expected_raw = TANS_FP8_RAW_TILE_HEADER_BYTES
                        + raw_tile_payload_bytes(r_len, full_iters, tail_steps);
                    if tile_bytes.len() != expected_raw {
                        return Err(TansFp8Error::CorruptMatrix(
                            "raw fallback tile length mismatch",
                        ));
                    }
                    let raw = &tile_bytes[TANS_FP8_RAW_TILE_HEADER_BYTES..];
                    let mut cursor = 0usize;

                    for iter in 0..full_iters {
                        let iter_p = p_start + iter * TANS_FP8_WARP_PAIRS;
                        for r in 0..r_len {
                            let row_idx = r_start + r;
                            let sm_row = row_idx * pairs_per_row + iter_p;
                            let out_row = row_idx * self.cols + iter_p * 2;
                            for p in 0..TANS_FP8_WARP_PAIRS {
                                let exp_pair = raw[cursor];
                                cursor += 1;
                                let sm_pair = self.sm_bytes[sm_row + p];
                                let (w0, w1) = fp8_pair_join(exp_pair, sm_pair);
                                out[out_row + p * 2] = w0;
                                out[out_row + p * 2 + 1] = w1;
                            }
                        }
                    }

                    let tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                    for ts in 0..tail_steps {
                        let ts_p = tail_p_start + ts * TANS_WARP_LANES;
                        for r in 0..r_len {
                            let row_idx = r_start + r;
                            for lane in 0..TANS_WARP_LANES {
                                let exp_pair = raw[cursor];
                                cursor += 1;
                                let p_idx = ts_p + lane;
                                if p_idx < pairs_per_row {
                                    let sm_pair = self.sm_bytes[row_idx * pairs_per_row + p_idx];
                                    let (w0, w1) = fp8_pair_join(exp_pair, sm_pair);
                                    let k0 = p_idx * 2;
                                    out[row_idx * self.cols + k0] = w0;
                                    if k0 + 1 < self.cols {
                                        out[row_idx * self.cols + k0 + 1] = w1;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let lane_len = r_len * (full_iters * TANS_FP8_PAIR_VEC + tail_steps);
                    let dec_lanes = decode_warp_tile_with_table(table, tile_bytes, lane_len)?;
                    if dec_lanes.len() != TANS_WARP_LANES {
                        return Err(TansFp8Error::CorruptMatrix(
                            "decoded warp tile lane count mismatch",
                        ));
                    }

                    for (lane, lane_exps) in dec_lanes.iter().enumerate() {
                        if lane_exps.len() != lane_len {
                            return Err(TansFp8Error::CorruptMatrix(
                                "decoded warp lane length mismatch",
                            ));
                        }
                        let mut cursor = 0usize;
                        for iter in 0..full_iters {
                            let p_base =
                                p_start + iter * TANS_FP8_WARP_PAIRS + lane * TANS_FP8_PAIR_VEC;
                            for r in 0..r_len {
                                let row_idx = r_start + r;
                                let sm_row = row_idx * pairs_per_row + p_base;
                                let out_row = row_idx * self.cols + p_base * 2;
                                for j in 0..TANS_FP8_PAIR_VEC {
                                    let exp_pair = lane_exps[cursor];
                                    cursor += 1;
                                    let sm_pair = self.sm_bytes[sm_row + j];
                                    let (w0, w1) = fp8_pair_join(exp_pair, sm_pair);
                                    out[out_row + j * 2] = w0;
                                    out[out_row + j * 2 + 1] = w1;
                                }
                            }
                        }

                        let tail_p_start = p_start + full_iters * TANS_FP8_WARP_PAIRS;
                        for ts in 0..tail_steps {
                            let p_idx = tail_p_start + ts * TANS_WARP_LANES + lane;
                            for r in 0..r_len {
                                let exp_pair = lane_exps[cursor];
                                cursor += 1;
                                if p_idx < pairs_per_row {
                                    let row_idx = r_start + r;
                                    let sm_pair = self.sm_bytes[row_idx * pairs_per_row + p_idx];
                                    let (w0, w1) = fp8_pair_join(exp_pair, sm_pair);
                                    let k0 = p_idx * 2;
                                    out[row_idx * self.cols + k0] = w0;
                                    if k0 + 1 < self.cols {
                                        out[row_idx * self.cols + k0 + 1] = w1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    /// Reference `FP32`-accumulated matrix-vector product `y = W * x` matching GPU
    /// `tans_fp8_gemv_fp32out` (including optional 2D `BF16` block scales).
    ///
    /// # Errors
    /// Returns [`TansFp8Error::LengthMismatch`] if `x_bf16.len() != self.cols` or `block_scales`
    /// has an invalid length, [`TansFp8Error::InvalidScaleBlock`] if `block_scales` is `Some`
    /// with a zero block dimension, or propagates decompression errors.
    pub fn gemv_ref_f32(&self, x_bf16: &[u16]) -> Result<Vec<f32>, TansFp8Error> {
        let _ = validate_dims(self.rows, self.cols)?;
        if x_bf16.len() != self.cols {
            return Err(TansFp8Error::LengthMismatch {
                field: "x_bf16",
                expected: self.cols,
                actual: x_bf16.len(),
            });
        }

        let scale_grid = match self.block_scales.as_deref() {
            Some(scales) => {
                let (_, sk) = validate_block_scales(
                    self.rows,
                    self.cols,
                    scales,
                    self.scale_block_n,
                    self.scale_block_k,
                )?;
                Some((scales, sk, self.scale_block_n, self.scale_block_k))
            }
            None => None,
        };

        let weights = self.decode_fp8()?;
        let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mut y = Vec::with_capacity(self.rows);

        for r in 0..self.rows {
            let row = &weights[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0_f32;
            match scale_grid {
                Some((scales, sk, bn, bk)) => {
                    let sr = r / bn;
                    let mut c = 0usize;
                    while c < self.cols {
                        let sc = c / bk;
                        let scale = bf16_bits_to_f32(scales[sr * sk + sc]);
                        let c_end = (c + bk).min(self.cols);
                        let mut block_dot = 0.0_f32;
                        for k in c..c_end {
                            block_dot += fp8_e4m3_to_f32(row[k]) * x_f32[k];
                        }
                        acc += block_dot * scale;
                        c = c_end;
                    }
                }
                None => {
                    for (&wb, &xv) in row.iter().zip(&x_f32) {
                        acc += fp8_e4m3_to_f32(wb) * xv;
                    }
                }
            }
            y.push(acc);
        }
        Ok(y)
    }

    /// Borrow the `U32 [2048]` (`8 KiB`) GPU SMEM `tANS` decode lookup table.
    #[must_use]
    pub fn tans_table(&self) -> &[u32; TANS_TABLE_SIZE] {
        self.codebook.decode_table()
    }

    /// Number of paired-weight bytes stored per row in `sm_bytes` (`ceil(cols / 2)`).
    #[must_use]
    pub const fn pairs_per_row(&self) -> usize {
        self.cols.div_ceil(2)
    }

    /// Count how many warp tiles fell back to uncompressed raw storage.
    #[must_use]
    pub fn raw_tile_count(&self) -> usize {
        let mut count = 0usize;
        let payload_limit = self.exp_blob.len().saturating_sub(TANS_FP8_TAIL_PAD);
        for window in self.tile_offsets.windows(2) {
            let Ok(start) = usize::try_from(window[0]) else {
                continue;
            };
            let Ok(end) = usize::try_from(window[1]) else {
                continue;
            };
            if start < end && end <= payload_limit && is_raw_tile(&self.exp_blob[start..end]) {
                count += 1;
            }
        }
        count
    }

    /// Exact compressed weight storage in bytes:
    /// `sm_bytes.len() + exp_blob.len() + tile_offsets.len() * 8 + TANS_TABLE_SIZE * 4`.
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.sm_bytes
            .len()
            .saturating_add(self.exp_blob.len())
            .saturating_add(self.tile_offsets.len().saturating_mul(size_of::<u64>()))
            .saturating_add(TANS_TABLE_SIZE * size_of::<u32>())
    }

    /// Effective storage rate in bits per weight (`compressed_bytes * 8.0 / (rows * cols)`).
    #[must_use]
    pub fn effective_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        (self.compressed_bytes() as f64 * 8.0) / (total as f64)
    }

    /// Compression ratio relative to uncompressed `8.0 bpw` `FP8` (`(rows * cols) / compressed_bytes`).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        let bytes = self.compressed_bytes();
        if bytes == 0 {
            return 0.0;
        }
        (self.rows.saturating_mul(self.cols) as f64) / (bytes as f64)
    }

    /// Empirical Shannon entropy (in bits per weight) of paired `FP8` exponents (`H(exp_pair) / 2`).
    #[must_use]
    pub fn paired_exponent_entropy_bits(fp8_weights: &[u8], rows: usize, cols: usize) -> f64 {
        let Some(total) = rows.checked_mul(cols) else {
            return 0.0;
        };
        if total == 0 || fp8_weights.len() != total {
            return 0.0;
        }
        let pairs_per_row = cols.div_ceil(2);
        let mut freqs = [0u64; 256];
        let mut total_pairs = 0u64;
        for r in 0..rows {
            let row = &fp8_weights[r * cols..(r + 1) * cols];
            for p in 0..pairs_per_row {
                let k0 = p * 2;
                let w0 = row[k0];
                let w1 = if k0 + 1 < cols { row[k0 + 1] } else { 0x00 };
                let (exp_pair, _) = fp8_pair_split(w0, w1);
                freqs[usize::from(exp_pair)] += 1;
                total_pairs += 1;
            }
        }
        if total_pairs == 0 {
            return 0.0;
        }
        let denom = total_pairs as f64;
        let mut pair_entropy = 0.0_f64;
        for &f in &freqs {
            if f > 0 {
                let p = (f as f64) / denom;
                pair_entropy -= p * p.log2();
            }
        }
        pair_entropy * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    fn f32_to_bf16_rne(val: f32) -> u16 {
        let bits = val.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }

    fn f32_to_fp8_e4m3_nearest(val: f32) -> u8 {
        let sign = u8::from(val.is_sign_negative()) << 7;
        let abs = val.abs().min(448.0);
        // Binary search over monotonic positive E4M3FN codes `0x00..=0x7E`.
        let mut lo = 0u8;
        let mut hi = 0x7Eu8;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if fp8_e4m3_to_f32(mid) < abs {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let best = if lo > 0
            && (abs - fp8_e4m3_to_f32(lo - 1)).abs() <= (fp8_e4m3_to_f32(lo) - abs).abs()
        {
            lo - 1
        } else {
            lo
        };
        sign | best
    }

    fn make_gaussian_fp8(seed: u64, len: usize, std_dev: f64) -> Vec<u8> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| f32_to_fp8_e4m3_nearest((rng.next_normal_f64() * std_dev) as f32))
            .collect()
    }

    #[test]
    fn fp8_split_join_is_exhaustive_256_bijection() {
        let mut seen = [false; 256];
        for raw in 0u16..=255 {
            let b = raw as u8;
            let (exp4, sm4) = fp8_split_exp_sm(b);
            assert!(exp4 < 16, "exp4 out of range for 0x{b:02X}");
            assert!(sm4 < 16, "sm4 out of range for 0x{b:02X}");
            assert_eq!(
                fp8_join_exp_sm(exp4, sm4),
                b,
                "roundtrip failed for FP8 0x{b:02X}"
            );
            let idx = (usize::from(exp4) << 4) | usize::from(sm4);
            assert!(!seen[idx], "duplicate (exp4, sm4) for 0x{b:02X}");
            seen[idx] = true;
        }
        for &pat in &[0x00u8, 0x80, 0x01, 0x07, 0x81, 0x87, 0x38, 0x7E, 0x7F, 0xFF] {
            let (e, sm) = fp8_split_exp_sm(pat);
            assert_eq!(fp8_join_exp_sm(e, sm), pat);
        }
    }

    #[test]
    fn fp8_pair_split_join_is_exhaustive_65536_bijection() {
        let mut seen = vec![false; 65_536];
        for raw in 0u32..=65_535 {
            let w0 = (raw & 0xFF) as u8;
            let w1 = (raw >> 8) as u8;
            let (exp_pair, sm_pair) = fp8_pair_split(w0, w1);
            let (r0, r1) = fp8_pair_join(exp_pair, sm_pair);
            assert_eq!(
                (r0, r1),
                (w0, w1),
                "pair roundtrip failed for (0x{w0:02X}, 0x{w1:02X})"
            );
            let idx = (usize::from(exp_pair) << 8) | usize::from(sm_pair);
            assert!(!seen[idx], "duplicate pair for (0x{w0:02X}, 0x{w1:02X})");
            seen[idx] = true;
        }
    }

    #[test]
    fn exhaustive_65536_pairs_matrix_roundtrip_zero_bit_diffs() {
        let mut weights = Vec::with_capacity(65_536 * 2);
        for raw in 0u32..=65_535 {
            weights.push((raw & 0xFF) as u8);
            weights.push((raw >> 8) as u8);
        }
        // Shape [64, 2048] covers all 65,536 pairs across 16 full warp tiles.
        let mat = TansFp8Matrix::encode_fp8(&weights, 64, 2048).expect("encode exhaustive matrix");
        let decoded = mat.decode_fp8().expect("decode exhaustive matrix");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn gaussian_fp8_compresses_below_6p8_bpw_with_zero_bit_diffs() {
        // Real expert-sized [512, 2048] matrix (1,048,576 FP8 weights) with LLM-like scale (~64).
        let rows = 512;
        let cols = 2048;
        let weights = make_gaussian_fp8(0x7A45_F800_0001, rows * cols, 64.0);
        let exp_h = TansFp8Matrix::paired_exponent_entropy_bits(&weights, rows, cols);
        assert!(
            exp_h < 2.6,
            "Gaussian FP8 paired exponent entropy too high: {exp_h:.4}"
        );

        let mat = TansFp8Matrix::encode_fp8(&weights, rows, cols).expect("encode gaussian FP8");
        let bpw = mat.effective_bpw();
        assert!(
            bpw < 6.8,
            "expected Gaussian tANS-FP8 < 6.8 bpw, got {bpw:.4} (exp_H={exp_h:.4})"
        );
        assert!(
            bpw - (4.0 + exp_h) < 0.25,
            "tANS overhead exceeded 0.25 bpw: bpw={bpw:.4}, 4+H={:.4}",
            4.0 + exp_h
        );
        assert!(mat.compression_ratio() > 1.17);
        assert_eq!(mat.raw_tile_count(), 0);

        let decoded = mat.decode_fp8().expect("decode gaussian FP8");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn odd_k_tail_columns_and_non_multiple_rows_roundtrip_bit_exact() {
        // Test odd K, tiny K, partial tail steps, non-multiple-of-4 rows, and multi-K-tile shapes.
        let shapes = [
            (1usize, 1usize),
            (1, 2),
            (3, 17),
            (5, 63),
            (7, 129),
            (4, 511),
            (4, 512),
            (5, 513),
            (7, 577),
            (9, 2047),
            (9, 2049),
            (6, 4101),
        ];
        for (idx, &(rows, cols)) in shapes.iter().enumerate() {
            let weights = make_gaussian_fp8(0x7A45_ED6E_0000 + idx as u64, rows * cols, 0.75);
            let mat = TansFp8Matrix::encode_fp8(&weights, rows, cols)
                .unwrap_or_else(|e| panic!("encode failed for [{rows}, {cols}]: {e}"));
            let decoded = mat
                .decode_fp8()
                .unwrap_or_else(|e| panic!("decode failed for [{rows}, {cols}]: {e}"));
            assert_eq!(decoded, weights, "mismatch for shape [{rows}, {cols}]");
        }
    }

    #[test]
    fn odd_k_without_zero_symbol_pads_safely() {
        // Every weight is 0x38 (1.0, exp4=7 -> exp_pair=0x77); padding injects 0x00 into tail lanes.
        let weights = vec![0x38u8; 5 * 513];
        let mat =
            TansFp8Matrix::encode_fp8(&weights, 5, 513).expect("encode constant odd-K matrix");
        let decoded = mat.decode_fp8().expect("decode constant odd-K matrix");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn incompressible_random_tiles_trigger_raw_fallback_and_roundtrip_exact() {
        let rows = 8;
        let cols = 2048;
        let mut rng = SplitMix64::new(0xBAD5_EED0_1234);
        let weights: Vec<u8> = (0..rows * cols)
            .map(|_| (rng.next_u64() & 0xFF) as u8)
            .collect();

        let mat = TansFp8Matrix::encode_fp8(&weights, rows, cols).expect("encode random FP8");
        assert_eq!(
            mat.raw_tile_count(),
            2,
            "uniform random tiles should fall back to raw storage"
        );
        // Worst-case blob per tile is 4 + 4096 = 4100 B -> raw + sm stays ~8.004 bpw (plus table).
        let tile0_len = mat.tile_offsets[1] - mat.tile_offsets[0];
        assert_eq!(tile0_len, (TANS_FP8_RAW_TILE_HEADER_BYTES + 4096) as u64);

        let decoded = mat.decode_fp8().expect("decode random fallback FP8");
        assert_eq!(decoded, weights);
    }

    #[test]
    fn block_scaled_and_unscaled_gemv_ref_f32_match_direct_dot_product() {
        let rows = 135;
        let cols = 577;
        let weights = make_gaussian_fp8(0x7A45_6E37_0100, rows * cols, 1.5);
        let mut rng = SplitMix64::new(0x7A45_6E37_0200);
        let x_bf16: Vec<u16> = (0..cols)
            .map(|_| f32_to_bf16_rne((rng.next_normal_f64() * 0.5) as f32))
            .collect();

        // 1) Unscaled GEMV parity.
        let mat_unscaled =
            TansFp8Matrix::encode_fp8(&weights, rows, cols).expect("encode unscaled");
        let got_unscaled = mat_unscaled.gemv_ref_f32(&x_bf16).expect("unscaled gemv");
        for r in 0..rows {
            let mut want = 0.0_f32;
            for c in 0..cols {
                want += fp8_e4m3_to_f32(weights[r * cols + c]) * bf16_bits_to_f32(x_bf16[c]);
            }
            assert_eq!(
                got_unscaled[r].to_bits(),
                want.to_bits(),
                "unscaled row {r}: got {}, want {want}",
                got_unscaled[r]
            );
        }

        // 2) 128x128 BF16 block-scaled GEMV parity.
        let bn = TANS_FP8_DEFAULT_SCALE_BLOCK;
        let bk = TANS_FP8_DEFAULT_SCALE_BLOCK;
        let sn = rows.div_ceil(bn);
        let sk = cols.div_ceil(bk);
        let scales: Vec<u16> = (0..sn * sk)
            .map(|i| f32_to_bf16_rne(0.05 + 0.03 * (i as f32)))
            .collect();

        let mat_scaled =
            TansFp8Matrix::encode_fp8_blockscaled(&weights, rows, cols, &scales, bn, bk)
                .expect("encode block-scaled");
        let got_scaled = mat_scaled.gemv_ref_f32(&x_bf16).expect("scaled gemv");
        for r in 0..rows {
            let mut want = 0.0_f32;
            let mut c = 0usize;
            while c < cols {
                let s = bf16_bits_to_f32(scales[(r / bn) * sk + (c / bk)]);
                let c_end = (c + bk).min(cols);
                let mut block_dot = 0.0_f32;
                for k in c..c_end {
                    block_dot +=
                        fp8_e4m3_to_f32(weights[r * cols + k]) * bf16_bits_to_f32(x_bf16[k]);
                }
                want += block_dot * s;
                c = c_end;
            }
            assert_eq!(
                got_scaled[r].to_bits(),
                want.to_bits(),
                "scaled row {r}: got {}, want {want}",
                got_scaled[r]
            );
        }
    }

    #[test]
    fn fail_closed_on_invalid_shapes_scales_and_corrupt_streams() {
        assert!(matches!(
            TansFp8Matrix::encode_fp8(&[], 0, 16),
            Err(TansFp8Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            TansFp8Matrix::encode_fp8(&[], 4, 0),
            Err(TansFp8Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            TansFp8Matrix::encode_fp8(&[0u8; 15], 1, 16),
            Err(TansFp8Error::LengthMismatch { .. })
        ));
        assert!(matches!(
            TansFp8Matrix::encode_fp8_blockscaled(&[0u8; 16], 4, 4, &[0x3F80], 0, 128),
            Err(TansFp8Error::InvalidScaleBlock { .. })
        ));
        assert!(matches!(
            TansFp8Matrix::encode_fp8_blockscaled(&[0u8; 16], 4, 4, &[0x3F80, 0x3F80], 128, 128),
            Err(TansFp8Error::LengthMismatch { .. })
        ));

        let weights = make_gaussian_fp8(0xDEAD_BEEF_00F8, 4 * 2048, 1.0);
        let valid = TansFp8Matrix::encode_fp8(&weights, 4, 2048).expect("encode valid");

        // Truncated exp_blob (missing 8-byte tail pad).
        let mut trunc = valid.clone();
        trunc.exp_blob.truncate(4);
        assert!(matches!(
            trunc.decode_fp8(),
            Err(TansFp8Error::CorruptMatrix(_))
        ));

        // Non-zero tile_offsets[0].
        let mut bad_off0 = valid.clone();
        bad_off0.tile_offsets[0] = 2;
        assert!(matches!(
            bad_off0.decode_fp8(),
            Err(TansFp8Error::CorruptMatrix(_))
        ));

        // Out-of-bounds tile end offset.
        let mut oob = valid.clone();
        oob.tile_offsets[1] = (oob.exp_blob.len() as u64) + 1;
        assert!(matches!(
            oob.decode_fp8(),
            Err(TansFp8Error::CorruptMatrix(_))
        ));

        // Corrupt raw-tile length mismatch.
        let mut bad_raw = valid.clone();
        bad_raw.exp_blob[0] = 0x00;
        bad_raw.exp_blob[1] = 0x80;
        assert!(matches!(
            bad_raw.decode_fp8(),
            Err(TansFp8Error::CorruptMatrix(_))
        ));

        // Wrong input vector length for GEMV.
        assert!(matches!(
            valid.gemv_ref_f32(&[0u16; 128]),
            Err(TansFp8Error::LengthMismatch { .. })
        ));
    }

    #[test]
    fn kraft_partition_validator_rejects_all_zero_and_duplicated_range_tables() {
        // 1) All-zero corrupted table `[0u32; 2048]` satisfies naive per-slot bounds AND Kraft sum
        //    (2048 * 2^0 == 2048), but overlaps 2048x at state 0 and misses 1..2048.
        let zero_table = [0u32; TANS_TABLE_SIZE];
        let err = validate_tans_table(&zero_table).expect_err("all-zero table must be rejected");
        assert!(matches!(
            err,
            TansFp8Error::CorruptTansTable {
                symbol: 0,
                witness: 0,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            }
        ));
        let msg = err.to_string();
        assert!(msg.contains("symbol 0") && msg.contains("2048"), "{msg}");

        // 2) Duplicated-range table with intact Kraft sum == 2048.
        let weights = make_gaussian_fp8(0x6FAF_F801, 4 * 2048, 1.0);
        let valid = TansFp8Matrix::encode_fp8(&weights, 4, 2048).expect("encode valid FP8");
        let mut dup_table = *valid.tans_table();
        let mut target_pair = None;
        for i in 0..TANS_TABLE_SIZE {
            let e_i = dup_table[i];
            let sym_i = (e_i & 0xFF) as u8;
            let nb_i = (e_i >> 8) & 0xFF;
            for (j, &e_j) in dup_table.iter().enumerate().skip(i + 1) {
                if (e_j & 0xFF) as u8 == sym_i && ((e_j >> 8) & 0xFF) == nb_i && e_i != e_j {
                    target_pair = Some((sym_i, i, j));
                    break;
                }
            }
            if target_pair.is_some() {
                break;
            }
        }
        let (dup_sym, slot_a, slot_b) =
            target_pair.expect("expected symbol with >= 2 same-nb slots");
        dup_table[slot_b] = dup_table[slot_a];
        let dup_err = validate_tans_table(&dup_table).expect_err("duplicated range must fail");
        assert!(matches!(
            dup_err,
            TansFp8Error::CorruptTansTable {
                symbol,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            } if symbol == dup_sym
        ));

        // 3) Kraft width-sum mismatch: reduce one slot's nb_bits by 1 (`nb >= 1`).
        let mut sum_table = *valid.tans_table();
        let (bad_slot, bad_sym, old_nb) = sum_table
            .iter()
            .enumerate()
            .find_map(|(idx, &e)| {
                let nb = ((e >> 8) & 0xFF) as usize;
                (nb >= 1).then_some((idx, (e & 0xFF) as u8, nb))
            })
            .expect("expected slot with nb >= 1");
        let old_base = sum_table[bad_slot] >> 16;
        sum_table[bad_slot] = u32::from(bad_sym) | (((old_nb - 1) as u32) << 8) | (old_base << 16);
        let expected_bad_sum = TANS_TABLE_SIZE - (1usize << (old_nb - 1));
        let sum_err = validate_tans_table(&sum_table).expect_err("Kraft sum mismatch must fail");
        assert!(matches!(
            sum_err,
            TansFp8Error::CorruptTansTable {
                symbol,
                witness,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            } if symbol == bad_sym && witness == expected_bad_sum
        ));

        // 4) Valid TansCodebook tables pass across degenerate, skewed, non-power-of-2, and uniform histograms.
        let mut single = [0u64; 256];
        single[0x77] = 500;
        let cb_single = TansCodebook::from_frequencies(&single).unwrap();
        validate_tans_table(cb_single.decode_table()).unwrap();

        let mut two_skewed = [0u64; 256];
        two_skewed[11] = 17;
        two_skewed[240] = 2031;
        let cb_two = TansCodebook::from_frequencies(&two_skewed).unwrap();
        validate_tans_table(cb_two.decode_table()).unwrap();

        let uniform = [1u64; 256];
        let cb_uniform = TansCodebook::from_frequencies(&uniform).unwrap();
        validate_tans_table(cb_uniform.decode_table()).unwrap();

        validate_tans_table(valid.tans_table()).unwrap();
    }
}
