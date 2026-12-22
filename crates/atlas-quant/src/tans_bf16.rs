// SPDX-License-Identifier: AGPL-3.0-only

//! Lossless GPU `tANS-BF16` ("DFloat11-tANS") weight compression and reference GEMV.
//!
//! Splits each `BF16` weight bit pattern into an 8-bit exponent (`exp`) and an 8-bit
//! `(sign << 7) | mantissa` byte (`sm`) via an exact 65,536-state bijection:
//! - `sm_bytes` (`[N, K]` row-major `u8`, `8.0 bpw`) stays uncompressed for coalesced
//!   `uint2` GPU reads with zero repacking.
//! - `exp` bytes (typically `~2.4–3.2` bits Shannon entropy on trained LLM weights) are
//!   entropy-coded with 32-lane warp-parallel `tANS` (`L = 2048, R = 11`, `8 KB` SMEM LUT)
//!   into `(4, 2048)` warp tiles matching `kernels/gb10/common/tans_bf16_gemv.cu` bit-for-bit.
//!
//! Total storage is typically `~10.5–11.5 bpw` (`~1.4–1.5x` compression over `16.0 bpw` BF16)
//! with **0 differing bits** across all `65,536` BF16 patterns (including `±0.0`, subnormals,
//! normals, `±Inf`, and every `NaN` payload).

use std::mem::size_of;

use thiserror::Error;

use crate::tans::{
    TANS_LOG2_TABLE, TANS_TABLE_SIZE, TANS_TAIL_PAD_BYTES, TANS_TILE_HEADER_BYTES, TANS_WARP_LANES,
    TansCodebook, TansError, decode_warp_tile_with_table,
};

/// Number of output rows covered by one `tANS-BF16` warp tile (`4`).
pub const TANS_BF16_TILE_ROWS: usize = 4;

/// Number of input columns (`K`) covered by one `tANS-BF16` warp tile (`2048`).
///
/// Each full tile covers `4 * 2048 = 8,192` weights (`256` exponent symbols per warp lane),
/// keeping header overhead at `128 B / 8192 = 0.125 bpw` and worst-case 11-bit lane payloads
/// at `352 B/lane` (`11,264 B/tile << u16::MAX`), making `u16` lane-offset overflow impossible.
pub const TANS_BF16_TILE_K: usize = 2048;

/// Number of contiguous `K` elements processed per lane in each vectorized inner step (`uint2` = 8 bytes).
pub const TANS_BF16_VEC: usize = 8;

/// Number of `K` elements covered by one vectorized 32-lane warp iteration (`32 * 8 = 256`).
pub const TANS_BF16_WARP_STEP: usize = TANS_WARP_LANES * TANS_BF16_VEC;

/// Errors returned by `tANS-BF16` compression, decompression, or reference GEMV.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum TansBf16Error {
    /// Matrix dimensions violate `rows >= 1`, `cols >= 32`, `cols % 32 == 0`, or overflow `usize`.
    #[error("invalid tANS-BF16 dimensions [{rows}, {cols}]: {reason}")]
    InvalidDimensions {
        /// Matrix row count (`N`).
        rows: usize,
        /// Matrix column count (`K`).
        cols: usize,
        /// Explanation of the violated invariant.
        reason: &'static str,
    },

    /// Input or internal buffer length does not match expected shape.
    #[error("{field} length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Buffer identifier.
        field: &'static str,
        /// Expected element/byte count.
        expected: usize,
        /// Actual element/byte count.
        actual: usize,
    },

    /// Underlying 32-lane `tANS` codebook or bitstream error.
    #[error(transparent)]
    Tans(#[from] TansError),

    /// Compressed matrix metadata or tile offsets failed structural validation.
    #[error("corrupt tANS-BF16 matrix: {0}")]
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

/// Split a `BF16` bit pattern into `(exp, sm)` where `exp` is the 8-bit exponent and
/// `sm` packs `(sign << 7) | mantissa`.
///
/// Exact bijection with [`bf16_join_exp_sm`] over all `65,536` `u16` bit patterns.
#[inline]
#[must_use]
pub const fn bf16_split_exp_sm(bits: u16) -> (u8, u8) {
    let exp = ((bits >> 7) & 0xFF) as u8;
    let sm = (((bits >> 8) & 0x80) | (bits & 0x7F)) as u8;
    (exp, sm)
}

/// Reconstruct a `BF16` bit pattern from `(exp, sm)` produced by [`bf16_split_exp_sm`].
///
/// Exact inverse of [`bf16_split_exp_sm`] over all `65,536` `u16` bit patterns.
#[inline]
#[must_use]
pub const fn bf16_join_exp_sm(exp: u8, sm: u8) -> u16 {
    (((sm as u16) & 0x0080) << 8) | ((exp as u16) << 7) | ((sm as u16) & 0x007F)
}

/// Convert raw `BF16` bits to `f32` via exact zero-extension of the low 16 bits.
#[inline]
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Bit-exact lossless GPU `tANS-BF16` compressed `[rows, cols]` weight matrix.
///
/// Wire layout matches `kernels/gb10/common/tans_bf16_gemv.cu` bit-for-bit:
/// - `sm_bytes`: row-major `[rows, cols]` `(sign << 7) | mantissa` bytes (`8.0 bpw`).
/// - `tans_table`: `2048 × u32` (`8 KB`) GPU SMEM decode LUT from [`TansCodebook::decode_table`].
/// - `exp_blob`: concatenated 128B-header 32-lane warp tiles for `(4, 2048)` tiles, terminated
///   with [`TANS_TAIL_PAD_BYTES`] (`8`) zero bytes for safe GPU 32-bit `SHF.R` funnel reads.
/// - `tile_offsets`: `u64` byte offsets into `exp_blob` of length `num_row_tiles * num_k_tiles + 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TansBf16Matrix {
    /// Number of output rows (`N >= 1`).
    pub rows: usize,
    /// Number of input columns (`K >= 32`, `K % 32 == 0`).
    pub cols: usize,
    /// `8 KB` GPU SMEM decode LUT (`U32 [2048]`).
    pub tans_table: [u32; TANS_TABLE_SIZE],
    /// Uncompressed row-major `[rows, cols]` `(sign << 7) | mantissa` bytes (`8.0 bpw`).
    pub sm_bytes: Vec<u8>,
    /// Concatenated 32-lane `tANS` exponent tiles plus `8` trailing zero pad bytes.
    pub exp_blob: Vec<u8>,
    /// `u64` byte offsets into `exp_blob` (`len == num_row_tiles * num_k_tiles + 1`).
    pub tile_offsets: Vec<u64>,
}

/// Validate a `U32 [2048]` `tANS` decode table for state bounds and exact per-symbol `[0, 2048)`
/// Kraft-partition bijectivity (*Book of Proof* Ch. 6.1 contradiction refuter) in `O(2048)` time.
///
/// Every symbol `sym` appearing in `table` must have interval widths summing to `2048` and
/// half-open transition intervals `[next_base, next_base + 2^nb)` that are pairwise disjoint
/// and cover `[0, 2048)` completely.
///
/// # Errors
/// Returns [`TansBf16Error::Tans`] if any slot has `nb > 11` or out-of-bounds `next_base`, or
/// [`TansBf16Error::CorruptTansTable`] with an exact witness `(symbol, witness, 2048)` if any
/// symbol fails the Kraft sum or disjoint `[0, 2048)` coverage check.
pub fn validate_tans_table(table: &[u32; TANS_TABLE_SIZE]) -> Result<(), TansBf16Error> {
    const NONE: u16 = u16::MAX;
    let mut head = [NONE; 256];
    let mut next_slot = [NONE; TANS_TABLE_SIZE];
    let mut kraft_sum = [0usize; 256];

    for (state, &entry) in table.iter().enumerate() {
        let sym = (entry & 0xFF) as usize;
        let nb = ((entry >> 8) & 0xFF) as usize;
        let next_base = (entry >> 16) as usize;
        if nb > TANS_LOG2_TABLE {
            return Err(TansBf16Error::Tans(TansError::CorruptStream(
                "tANS table entry exceeds state bounds",
            )));
        }
        let width = 1usize << nb;
        if next_base.saturating_add(width - 1) >= TANS_TABLE_SIZE {
            return Err(TansBf16Error::Tans(TansError::CorruptStream(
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
            return Err(TansBf16Error::CorruptTansTable {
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
            return Err(TansBf16Error::CorruptTansTable {
                symbol: sym_u8,
                witness: 0,
                expected_table_size: TANS_TABLE_SIZE,
                reason: "overlapping or uncovered state interval at 0",
            });
        }
        if diff[TANS_TABLE_SIZE] != 0 {
            return Err(TansBf16Error::CorruptTansTable {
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
                return Err(TansBf16Error::CorruptTansTable {
                    symbol: sym_u8,
                    witness: start,
                    expected_table_size: TANS_TABLE_SIZE,
                    reason: "overlapping or uncovered state interval",
                });
            }
            if diff[end] != 0 {
                return Err(TansBf16Error::CorruptTansTable {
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

fn validate_dims(rows: usize, cols: usize) -> Result<usize, TansBf16Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(TANS_WARP_LANES) {
        return Err(TansBf16Error::InvalidDimensions {
            rows,
            cols,
            reason: "requires rows >= 1, cols >= 32, and cols % 32 == 0",
        });
    }
    rows.checked_mul(cols)
        .ok_or(TansBf16Error::InvalidDimensions {
            rows,
            cols,
            reason: "rows * cols overflows usize",
        })
}

impl TansBf16Matrix {
    /// Compress a row-major `[rows, cols]` `BF16` matrix into bit-exact `tANS-BF16` wire layout.
    ///
    /// # Errors
    /// Returns [`TansBf16Error::InvalidDimensions`] if `rows == 0`, `cols == 0`, `cols % 32 != 0`,
    /// or `rows * cols` overflows; [`TansBf16Error::LengthMismatch`] if `bf16_bits.len() != rows * cols`;
    /// or [`TansBf16Error::Tans`] if codebook/tile encoding fails.
    pub fn compress_bf16_bits(
        bf16_bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Self, TansBf16Error> {
        let total = validate_dims(rows, cols)?;
        if bf16_bits.len() != total {
            return Err(TansBf16Error::LengthMismatch {
                field: "bf16_bits",
                expected: total,
                actual: bf16_bits.len(),
            });
        }

        // Pass 1: build the empirical exponent histogram and extract row-major `sm_bytes`.
        let mut exp_freqs = [0u64; 256];
        let mut sm_bytes = Vec::with_capacity(total);
        for &bits in bf16_bits {
            let (exp, sm) = bf16_split_exp_sm(bits);
            exp_freqs[usize::from(exp)] += 1;
            sm_bytes.push(sm);
        }

        let codebook = TansCodebook::from_frequencies(&exp_freqs)?;
        let tans_table = *codebook.decode_table();

        let num_row_tiles = rows.div_ceil(TANS_BF16_TILE_ROWS);
        let num_k_tiles = cols.div_ceil(TANS_BF16_TILE_K);
        let total_tiles =
            num_row_tiles
                .checked_mul(num_k_tiles)
                .ok_or(TansBf16Error::InvalidDimensions {
                    rows,
                    cols,
                    reason: "tile count overflows usize",
                })?;

        let mut tile_offsets = Vec::with_capacity(total_tiles + 1);
        tile_offsets.push(0u64);

        // Estimate ~0.5 bytes/weight for exponents plus 128B per tile header.
        let est_blob = (total / 2)
            .saturating_add(total_tiles.saturating_mul(TANS_TILE_HEADER_BYTES))
            .saturating_add(TANS_TAIL_PAD_BYTES);
        let mut exp_blob = Vec::with_capacity(est_blob);

        let max_lane_syms = TANS_BF16_TILE_ROWS * (TANS_BF16_TILE_K / TANS_WARP_LANES);
        let mut lane_bufs: Vec<Vec<u8>> = (0..TANS_WARP_LANES)
            .map(|_| Vec::with_capacity(max_lane_syms))
            .collect();

        // Pass 2: encode each (r_len <= 4, k_len <= 2048) tile in exact GPU warp-lane order.
        for rt in 0..num_row_tiles {
            let r_start = rt * TANS_BF16_TILE_ROWS;
            let r_len = (rows - r_start).min(TANS_BF16_TILE_ROWS);

            for kt in 0..num_k_tiles {
                let k_start = kt * TANS_BF16_TILE_K;
                let k_len = (cols - k_start).min(TANS_BF16_TILE_K);
                let full_iters = k_len / TANS_BF16_WARP_STEP;
                let tail_steps = (k_len % TANS_BF16_WARP_STEP) / TANS_WARP_LANES;

                for (lane, buf) in lane_bufs.iter_mut().enumerate() {
                    buf.clear();
                    for iter in 0..full_iters {
                        let k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                        for r in 0..r_len {
                            let row_off = (r_start + r) * cols + k_base;
                            for j in 0..TANS_BF16_VEC {
                                buf.push(bf16_split_exp_sm(bf16_bits[row_off + j]).0);
                            }
                        }
                    }
                    let tail_k_start = k_start + full_iters * TANS_BF16_WARP_STEP;
                    for ts in 0..tail_steps {
                        let k_idx = tail_k_start + ts * TANS_WARP_LANES + lane;
                        for r in 0..r_len {
                            let idx = (r_start + r) * cols + k_idx;
                            buf.push(bf16_split_exp_sm(bf16_bits[idx]).0);
                        }
                    }
                }

                let lane_slices: [&[u8]; TANS_WARP_LANES] =
                    std::array::from_fn(|lane| lane_bufs[lane].as_slice());
                let tile = codebook.encode_warp_tile(&lane_slices)?;
                exp_blob.extend_from_slice(&tile);
                tile_offsets.push(exp_blob.len() as u64);
            }
        }

        exp_blob.extend_from_slice(&[0u8; TANS_TAIL_PAD_BYTES]);

        Ok(Self {
            rows,
            cols,
            tans_table,
            sm_bytes,
            exp_blob,
            tile_offsets,
        })
    }

    /// Decompress back to exact row-major `[rows, cols]` `BF16` bit patterns (`0` differing bits).
    ///
    /// Validates all structural invariants (dimensions, buffer lengths, monotonic tile offsets,
    /// tail padding, and `tANS` state transitions) and fails closed on any corruption.
    ///
    /// # Errors
    /// Returns [`TansBf16Error`] if dimensions, buffer lengths, tile offsets, or any `tANS` tile
    /// stream is malformed or truncated.
    pub fn decompress_bf16_bits(&self) -> Result<Vec<u16>, TansBf16Error> {
        let total = validate_dims(self.rows, self.cols)?;
        validate_tans_table(&self.tans_table)?;
        if self.sm_bytes.len() != total {
            return Err(TansBf16Error::LengthMismatch {
                field: "sm_bytes",
                expected: total,
                actual: self.sm_bytes.len(),
            });
        }
        if self.exp_blob.len() < TANS_TAIL_PAD_BYTES {
            return Err(TansBf16Error::CorruptMatrix(
                "exp_blob shorter than mandatory 8-byte tail pad",
            ));
        }
        let payload_limit = self.exp_blob.len() - TANS_TAIL_PAD_BYTES;

        let num_row_tiles = self.rows.div_ceil(TANS_BF16_TILE_ROWS);
        let num_k_tiles = self.cols.div_ceil(TANS_BF16_TILE_K);
        let total_tiles =
            num_row_tiles
                .checked_mul(num_k_tiles)
                .ok_or(TansBf16Error::InvalidDimensions {
                    rows: self.rows,
                    cols: self.cols,
                    reason: "tile count overflows usize",
                })?;

        let expected_offsets = total_tiles
            .checked_add(1)
            .ok_or(TansBf16Error::CorruptMatrix("tile_offsets length overflow"))?;
        if self.tile_offsets.len() != expected_offsets {
            return Err(TansBf16Error::LengthMismatch {
                field: "tile_offsets",
                expected: expected_offsets,
                actual: self.tile_offsets.len(),
            });
        }
        if self.tile_offsets[0] != 0 {
            return Err(TansBf16Error::CorruptMatrix("tile_offsets[0] must be 0"));
        }

        let mut out = vec![0u16; total];

        for rt in 0..num_row_tiles {
            let r_start = rt * TANS_BF16_TILE_ROWS;
            let r_len = (self.rows - r_start).min(TANS_BF16_TILE_ROWS);

            for kt in 0..num_k_tiles {
                let tile_idx = rt * num_k_tiles + kt;
                let start = usize::try_from(self.tile_offsets[tile_idx])
                    .map_err(|_| TansBf16Error::CorruptMatrix("tile start offset exceeds usize"))?;
                let end = usize::try_from(self.tile_offsets[tile_idx + 1])
                    .map_err(|_| TansBf16Error::CorruptMatrix("tile end offset exceeds usize"))?;
                if start > end || end > payload_limit {
                    return Err(TansBf16Error::CorruptMatrix(
                        "tile byte offsets out of bounds or non-monotonic",
                    ));
                }

                let k_start = kt * TANS_BF16_TILE_K;
                let k_len = (self.cols - k_start).min(TANS_BF16_TILE_K);
                let full_iters = k_len / TANS_BF16_WARP_STEP;
                let tail_steps = (k_len % TANS_BF16_WARP_STEP) / TANS_WARP_LANES;
                let lane_len = r_len * (k_len / TANS_WARP_LANES);

                let dec_lanes = decode_warp_tile_with_table(
                    &self.tans_table,
                    &self.exp_blob[start..end],
                    lane_len,
                )?;
                if dec_lanes.len() != TANS_WARP_LANES {
                    return Err(TansBf16Error::CorruptMatrix(
                        "decoded warp tile lane count mismatch",
                    ));
                }

                for (lane, lane_exps) in dec_lanes.iter().enumerate() {
                    if lane_exps.len() != lane_len {
                        return Err(TansBf16Error::CorruptMatrix(
                            "decoded warp lane length mismatch",
                        ));
                    }
                    let mut cursor = 0usize;
                    for iter in 0..full_iters {
                        let k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                        for r in 0..r_len {
                            let row_off = (r_start + r) * self.cols + k_base;
                            for j in 0..TANS_BF16_VEC {
                                let idx = row_off + j;
                                out[idx] = bf16_join_exp_sm(lane_exps[cursor], self.sm_bytes[idx]);
                                cursor += 1;
                            }
                        }
                    }
                    let tail_k_start = k_start + full_iters * TANS_BF16_WARP_STEP;
                    for ts in 0..tail_steps {
                        let k_idx = tail_k_start + ts * TANS_WARP_LANES + lane;
                        for r in 0..r_len {
                            let idx = (r_start + r) * self.cols + k_idx;
                            out[idx] = bf16_join_exp_sm(lane_exps[cursor], self.sm_bytes[idx]);
                            cursor += 1;
                        }
                    }
                }
            }
        }

        Ok(out)
    }

    /// Exact total compressed storage in bytes:
    /// `sm_bytes.len() + exp_blob.len() + tile_offsets.len() * 8 + TANS_TABLE_SIZE * 4`.
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.sm_bytes
            .len()
            .saturating_add(self.exp_blob.len())
            .saturating_add(self.tile_offsets.len().saturating_mul(size_of::<u64>()))
            .saturating_add(TANS_TABLE_SIZE * size_of::<u32>())
    }

    /// Exact compressed storage rate in bits per weight (`compressed_bytes * 8.0 / (rows * cols)`).
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        (self.compressed_bytes() as f64 * 8.0) / (total as f64)
    }

    /// Compute the exact empirical Shannon entropy (in bits/weight) of the `BF16` exponent byte.
    #[must_use]
    pub fn exponent_entropy_bits(bf16_bits: &[u16]) -> f64 {
        if bf16_bits.is_empty() {
            return 0.0;
        }
        let mut freqs = [0u64; 256];
        for &bits in bf16_bits {
            let (exp, _) = bf16_split_exp_sm(bits);
            freqs[usize::from(exp)] += 1;
        }
        let total = bf16_bits.len() as f64;
        let mut entropy = 0.0_f64;
        for &f in &freqs {
            if f > 0 {
                let p = (f as f64) / total;
                entropy -= p * p.log2();
            }
        }
        entropy
    }

    /// Reference `FP32`-accumulated matrix-vector product `y = W * x` matching GPU `tans_bf16_gemv_fp32out`.
    ///
    /// # Errors
    /// Returns [`TansBf16Error::LengthMismatch`] if `x_bf16.len() != self.cols`, or propagates
    /// decompression errors if the matrix metadata or `tANS` streams are corrupt.
    pub fn gemv_reference_f32(&self, x_bf16: &[u16]) -> Result<Vec<f32>, TansBf16Error> {
        let _ = validate_dims(self.rows, self.cols)?;
        if x_bf16.len() != self.cols {
            return Err(TansBf16Error::LengthMismatch {
                field: "x_bf16",
                expected: self.cols,
                actual: x_bf16.len(),
            });
        }
        let w_bits = self.decompress_bf16_bits()?;
        let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mut y = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = &w_bits[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0_f32;
            for (&wb, &xv) in row.iter().zip(&x_f32) {
                acc += bf16_bits_to_f32(wb) * xv;
            }
            y.push(acc);
        }
        Ok(y)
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

    fn make_gaussian_bf16(seed: u64, len: usize, std_dev: f64) -> Vec<u16> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| f32_to_bf16_rne((rng.next_normal_f64() * std_dev) as f32))
            .collect()
    }

    #[test]
    fn bf16_split_join_is_exhaustive_65536_bijection() {
        let mut seen = vec![false; 65_536];
        for raw in 0u32..=65_535 {
            let bits = raw as u16;
            let (exp, sm) = bf16_split_exp_sm(bits);
            let joined = bf16_join_exp_sm(exp, sm);
            assert_eq!(joined, bits, "roundtrip failed for BF16 0x{bits:04X}");
            let pair_idx = (usize::from(exp) << 8) | usize::from(sm);
            assert!(!seen[pair_idx], "duplicate (exp, sm) for 0x{bits:04X}");
            seen[pair_idx] = true;
        }
        // Spot-check special IEEE/BF16 patterns: +0.0, -0.0, subnormals, +Inf, -Inf, sNaN, qNaN.
        for &pat in &[
            0x0000u16, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7F81, 0x7FC0, 0xFFFF,
        ] {
            let (e, sm) = bf16_split_exp_sm(pat);
            assert_eq!(bf16_join_exp_sm(e, sm), pat);
        }
    }

    #[test]
    fn exhaustive_65536_patterns_matrix_roundtrip_zero_bit_diffs() {
        let all_bits: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let mat = TansBf16Matrix::compress_bf16_bits(&all_bits, 256, 256).unwrap();
        let decoded = mat.decompress_bf16_bits().unwrap();
        assert_eq!(decoded, all_bits);
    }

    #[test]
    fn gaussian_bf16_compresses_below_11p8_bpw_with_zero_bit_diffs() {
        let rows = 512;
        let cols = 512;
        let bits = make_gaussian_bf16(0x7A45_BF16_0001, rows * cols, 0.02);
        let exp_h = TansBf16Matrix::exponent_entropy_bits(&bits);
        assert!(
            exp_h < 3.5,
            "Gaussian BF16 exponent entropy too high: {exp_h:.3}"
        );

        let mat = TansBf16Matrix::compress_bf16_bits(&bits, rows, cols).unwrap();
        let bpw = mat.bits_per_weight();
        assert!(
            bpw < 11.8,
            "expected Gaussian tANS-BF16 < 11.8 bpw, got {bpw:.4} (exp_H={exp_h:.4})"
        );

        let decoded = mat.decompress_bf16_bits().unwrap();
        assert_eq!(decoded, bits);
    }

    #[test]
    fn tail_k288_and_non_multiple_of_4_rows_roundtrip_bit_exact() {
        // K = 288 = 1 full 256-step iter + 1 tail step of 32 lanes; rows = 7 -> tiles of 4 and 3 rows.
        let rows = 7;
        let cols = 288;
        let bits = make_gaussian_bf16(0x7A45_BF16_0288, rows * cols, 0.05);
        let mat = TansBf16Matrix::compress_bf16_bits(&bits, rows, cols).unwrap();
        assert_eq!(mat.tile_offsets.len(), 2 + 1);
        let decoded = mat.decompress_bf16_bits().unwrap();
        assert_eq!(decoded, bits);
    }

    #[test]
    fn multi_tile_k4096_roundtrip_bit_exact() {
        // K = 4096 spans 2 K-tiles (2048 each); rows = 9 spans 3 row tiles (4 + 4 + 1).
        let rows = 9;
        let cols = 4096;
        let bits = make_gaussian_bf16(0x7A45_BF16_4096, rows * cols, 0.03);
        let mat = TansBf16Matrix::compress_bf16_bits(&bits, rows, cols).unwrap();
        assert_eq!(mat.tile_offsets.len(), 3 * 2 + 1);
        let decoded = mat.decompress_bf16_bits().unwrap();
        assert_eq!(decoded, bits);
    }

    #[test]
    fn degenerate_constant_exponent_all_zeros_roundtrip() {
        let bits = vec![0x0000u16; 4 * 256];
        let mat = TansBf16Matrix::compress_bf16_bits(&bits, 4, 256).unwrap();
        assert_eq!(TansBf16Matrix::exponent_entropy_bits(&bits), 0.0);
        let decoded = mat.decompress_bf16_bits().unwrap();
        assert_eq!(decoded, bits);
    }

    #[test]
    fn gemv_reference_f32_matches_direct_bf16_dot_product() {
        let rows = 13;
        let cols = 288;
        let w_bits = make_gaussian_bf16(0x7A45_6E37_0001, rows * cols, 0.1);
        let x_bits = make_gaussian_bf16(0x7A45_6E37_0002, cols, 0.5);
        let mat = TansBf16Matrix::compress_bf16_bits(&w_bits, rows, cols).unwrap();

        let got = mat.gemv_reference_f32(&x_bits).unwrap();
        let mut want = vec![0.0_f32; rows];
        for r in 0..rows {
            let mut acc = 0.0_f32;
            for c in 0..cols {
                acc += bf16_bits_to_f32(w_bits[r * cols + c]) * bf16_bits_to_f32(x_bits[c]);
            }
            want[r] = acc;
        }
        assert_eq!(got.len(), want.len());
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "row {idx} mismatch: {g} vs {w}");
        }
    }

    #[test]
    fn fail_closed_on_invalid_shapes_and_corrupt_streams() {
        assert!(matches!(
            TansBf16Matrix::compress_bf16_bits(&[], 0, 32),
            Err(TansBf16Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            TansBf16Matrix::compress_bf16_bits(&[0u16; 16], 1, 16),
            Err(TansBf16Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            TansBf16Matrix::compress_bf16_bits(&[0u16; 31], 1, 32),
            Err(TansBf16Error::LengthMismatch { .. })
        ));

        let bits = make_gaussian_bf16(0xDEAD_BEEF, 4 * 256, 0.04);
        let valid = TansBf16Matrix::compress_bf16_bits(&bits, 4, 256).unwrap();

        // Corrupt exp_blob truncation (missing tail pad).
        let mut trunc = valid.clone();
        trunc.exp_blob.truncate(4);
        assert!(matches!(
            trunc.decompress_bf16_bits(),
            Err(TansBf16Error::CorruptMatrix(_))
        ));

        // Non-zero tile_offsets[0].
        let mut bad_off0 = valid.clone();
        bad_off0.tile_offsets[0] = 4;
        assert!(matches!(
            bad_off0.decompress_bf16_bits(),
            Err(TansBf16Error::CorruptMatrix(_))
        ));

        // Out-of-bounds tile end offset.
        let mut oob_off = valid.clone();
        oob_off.tile_offsets[1] = (oob_off.exp_blob.len() as u64) + 1;
        assert!(matches!(
            oob_off.decompress_bf16_bits(),
            Err(TansBf16Error::CorruptMatrix(_))
        ));

        // Corrupt tANS table entry (`nb_bits = 15 > 11`).
        let mut bad_lut = valid.clone();
        bad_lut.tans_table[0] = 15u32 << 8;
        assert!(matches!(
            bad_lut.decompress_bf16_bits(),
            Err(TansBf16Error::Tans(TansError::CorruptStream(_)))
        ));

        // Wrong input vector length to gemv_reference_f32.
        assert!(matches!(
            valid.gemv_reference_f32(&[0u16; 128]),
            Err(TansBf16Error::LengthMismatch { .. })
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
            TansBf16Error::CorruptTansTable {
                symbol: 0,
                witness: 0,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            }
        ));
        let msg = err.to_string();
        assert!(msg.contains("symbol 0") && msg.contains("2048"), "{msg}");

        // End-to-end rejection through `TansBf16Matrix::decompress_bf16_bits`.
        let bits = make_gaussian_bf16(0x6FAF_7001, 4 * 256, 0.04);
        let valid = TansBf16Matrix::compress_bf16_bits(&bits, 4, 256).unwrap();
        let mut zero_mat = valid.clone();
        zero_mat.tans_table = zero_table;
        assert!(matches!(
            zero_mat.decompress_bf16_bits(),
            Err(TansBf16Error::CorruptTansTable {
                symbol: 0,
                witness: 0,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            })
        ));

        // 2) Duplicated-range table with intact Kraft sum == 2048: copy one slot of a multi-slot
        //    symbol onto another same-nb slot of that symbol.
        let mut dup_table = valid.tans_table;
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
            TansBf16Error::CorruptTansTable {
                symbol,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            } if symbol == dup_sym
        ));

        // 3) Kraft width-sum mismatch: reduce one slot's nb_bits by 1 (`nb >= 1`).
        let mut sum_table = valid.tans_table;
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
            TansBf16Error::CorruptTansTable {
                symbol,
                witness,
                expected_table_size: TANS_TABLE_SIZE,
                ..
            } if symbol == bad_sym && witness == expected_bad_sum
        ));

        // 4) Valid TansCodebook tables across degenerate, skewed, non-power-of-2, and uniform histograms pass.
        let mut single = [0u64; 256];
        single[42] = 100;
        let cb_single = TansCodebook::from_frequencies(&single).unwrap();
        validate_tans_table(cb_single.decode_table()).unwrap();

        let mut two_skewed = [0u64; 256];
        two_skewed[7] = 3;
        two_skewed[200] = 2045;
        let cb_two = TansCodebook::from_frequencies(&two_skewed).unwrap();
        validate_tans_table(cb_two.decode_table()).unwrap();

        let uniform = [1u64; 256];
        let cb_uniform = TansCodebook::from_frequencies(&uniform).unwrap();
        validate_tans_table(cb_uniform.decode_table()).unwrap();

        validate_tans_table(&valid.tans_table).unwrap();
    }
}
