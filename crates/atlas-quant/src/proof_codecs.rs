// SPDX-License-Identifier: AGPL-3.0-only

//! Formally clean *Book of Proof* lossless and spherical-VQ weight codecs.
//!
//! Provides four self-contained, zero-`unwrap` production codecs built from elementary
//! combinatorics, modular arithmetic, convergent dyadic series, and Voronoi set partitions:
//! 1. [`VoronoiProgressiveBf16Matrix`] (Ch. 1.1/1.2/1.8/1.9/3.2): two-plane Anytime-BF16 with
//!    hardware `NVFP4` Plane 0 (`4.5 bpw`) and zero-`tANS`, `0 KB` SMEM truncated-binary Voronoi
//!    Plane 1 with `O(1)` per-row random-access decoding.
//! 2. [`DyadicSeriesBf16Matrix`] & [`DyadicSeriesGpuTileLayout`] (Ch. 13.8 + Ch. 12.2–12.5):
//!    3-stage convergent dyadic BF16 split (`exp_tANS + s_m0(3b)`, `+m1(2b)`, `+m2(3b)`) with
//!    geometric error contraction `r = 1/4`, `(4, 2048)` GPU warp-tile export matching
//!    `dyadic_bf16_gemv.cu`, and bit-exact 65,536-pattern reconstruction at zero VRAM overhead.
//! 3. [`ModularVariantDelta`] (Ch. 11.5 $\mathbb{Z}_{2^b}$ + Ch. 12.2–12.5 + Ch. 14.1):
//!    order-preserving float-to-$\mathbb{Z}_{2^b}$ bijections (`u4`, `u8`, `bf16`) with
//!    `0`-bit-error modular subtraction + ZigZag + `tANS` multi-variant delta compression.
//! 4. [`PascalShell16`] & [`PascalShell16_24Bit`] (Ch. 3.3/3.5/3.6/3.8): `E2M1`-exact 40-bit
//!    (`2.50 bpw`, 3-shell) and 24-bit (`1.50 bpw` / `1.5625 bpw` per-128, 5-shell) spherical
//!    vector quantizers with `O(16 log 16)` Rearrangement Inequality encoding and exact Pascal
//!    combinadic unranking.

use std::mem::size_of;

use thiserror::Error;

use crate::dfloat4::{
    NVFP4_GROUP_SIZE, e2m1_to_f32, f32_to_canonical_e2m1_rn, f32_to_ue4m3_rn, ue4m3_to_f32,
};
use crate::progressive_bf16::{f32_to_bf16_rne, zigzag_decode_u16, zigzag_encode_i16};
use crate::tans::{
    TANS_TABLE_SIZE, TANS_TAIL_PAD_BYTES, TANS_TILE_HEADER_BYTES, TANS_WARP_LANES, TansCodebook,
    TansError, decode_warp_tile_with_table,
};
use crate::tans_bf16::{
    TANS_BF16_TILE_K, TANS_BF16_TILE_ROWS, TANS_BF16_VEC, TANS_BF16_WARP_STEP, bf16_bits_to_f32,
    validate_tans_table,
};

/// Maximum elements per 32-lane `tANS` exponent warp tile in [`DyadicSeriesBf16Matrix`] (`32,768`).
///
/// Matches 1,024 symbols/lane (`<= 1,408 B/lane`, `<= 45,056 B/tile << u16::MAX`), keeping the
/// 128-byte warp tile header overhead at `0.03125 bpw`.
pub const DYADIC_TANS_TILE_ELEMS: usize = 32_768;

/// Unary escape threshold for zero-nibble relative exponents in [`VoronoiProgressiveBf16Matrix`].
///
/// Relative exponent deltas `0..8` use `delta + 1` unary bits; `8` consecutive zero bits signal
/// a raw 16-bit escape covering `±0.0`, extreme subnormals, `±Inf`, and all `NaN` payloads.
const VORONOI_ZERO_UNARY_ESC: usize = 8;

/// Errors returned by *Book of Proof* codecs in this module.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum ProofCodecError {
    /// Matrix dimensions violate alignment, positivity, or `usize` overflow constraints.
    #[error("invalid dimensions [{rows}, {cols}]: {reason}")]
    InvalidDimensions {
        /// Matrix row count.
        rows: usize,
        /// Matrix column count.
        cols: usize,
        /// Explanation of the violated invariant.
        reason: &'static str,
    },

    /// Input or internal buffer length does not match expected element or byte count.
    #[error("{field} length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Buffer identifier.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// Row index requested from random-access decoder exceeds matrix height.
    #[error("row index {row} out of bounds for matrix with {rows} rows")]
    RowOutOfBounds {
        /// Requested row index.
        row: usize,
        /// Total rows in matrix.
        rows: usize,
    },

    /// Underlying `tANS` codebook or bitstream error.
    #[error(transparent)]
    Tans(#[from] TansError),

    /// Encoded payload, offset table, or metadata failed structural validation.
    #[error("corrupt proof-codec data: {0}")]
    CorruptData(&'static str),
}

// ============================================================================
// Codec 1: VoronoiProgressiveBf16Matrix (Ch. 1.1/1.2/1.8/1.9/3.2)
// ============================================================================

/// MSB-first bit writer with zero-division truncated binary coding.
struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        let mask = (1u64 << n) - 1;
        self.acc = (self.acc << n) | (u64::from(val) & mask);
        self.bits += n;
        while self.bits >= 8 {
            self.bits -= 8;
            self.buf.push(((self.acc >> self.bits) & 0xFF) as u8);
            self.acc &= (1u64 << self.bits) - 1;
        }
    }

    #[inline]
    fn write_truncated_binary(&mut self, val: usize, alphabet: usize) {
        if alphabet <= 1 {
            return;
        }
        let k = usize::BITS - 1 - alphabet.leading_zeros();
        let threshold = (1usize << (k + 1)) - alphabet;
        if val < threshold {
            self.write_bits(val as u32, k);
        } else {
            self.write_bits((val + threshold) as u32, k + 1);
        }
    }

    #[inline]
    fn flush_to_byte(&mut self) {
        if self.bits > 0 {
            self.buf.push(((self.acc << (8 - self.bits)) & 0xFF) as u8);
            self.acc = 0;
            self.bits = 0;
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.buf.len()
    }

    fn into_bytes(mut self) -> Vec<u8> {
        self.flush_to_byte();
        self.buf
    }
}

/// MSB-first bit reader matching [`BitWriter`] bit-for-bit.
struct BitReader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, ProofCodecError> {
        if n == 0 {
            return Ok(0);
        }
        while self.bits < n {
            if self.byte_pos >= self.bytes.len() {
                return Err(ProofCodecError::CorruptData(
                    "unexpected end of Voronoi Plane 1 bitstream",
                ));
            }
            self.acc = (self.acc << 8) | u64::from(self.bytes[self.byte_pos]);
            self.byte_pos += 1;
            self.bits += 8;
        }
        self.bits -= n;
        let out = ((self.acc >> self.bits) & ((1u64 << n) - 1)) as u32;
        self.acc &= (1u64 << self.bits) - 1;
        Ok(out)
    }

    #[inline]
    fn read_truncated_binary(&mut self, alphabet: usize) -> Result<usize, ProofCodecError> {
        if alphabet <= 1 {
            return Ok(0);
        }
        let k = usize::BITS - 1 - alphabet.leading_zeros();
        let threshold = (1usize << (k + 1)) - alphabet;
        let x = self.read_bits(k)? as usize;
        if x < threshold {
            return Ok(x);
        }
        let extra = self.read_bits(1)? as usize;
        let val = ((x << 1) | extra) - threshold;
        if val >= alphabet {
            return Err(ProofCodecError::CorruptData(
                "truncated binary symbol out of alphabet bounds",
            ));
        }
        Ok(val)
    }
}

/// Maximum finite positive BF16 magnitude bit pattern (`0x7F7F`).
const BF16_MAX_FINITE_MAG: u16 = 0x7F7F;

#[inline]
fn f64_nonneg_to_bf16_mag(val: f64) -> u16 {
    if !val.is_finite() || val >= f64::from(bf16_bits_to_f32(BF16_MAX_FINITE_MAG)) {
        return BF16_MAX_FINITE_MAG;
    }
    if val <= 0.0 {
        return 0;
    }
    f32_to_bf16_rne(val as f32).min(BF16_MAX_FINITE_MAG)
}

/// Deterministically compute the BF16 magnitude interval `[lo_u, hi_u]` (with `±1` ULP margin)
/// for a non-zero `E2M1` nibble magnitude `mag_nib in 1..=7` under block scale `(sb, scale2)`.
#[inline]
fn voronoi_mag_bounds(mag_nib: u8, sb: u8, scale2: f32) -> (u16, u16) {
    let sb_f64 = f64::from(ue4m3_to_f32(sb));
    let s2_f64 = f64::from(scale2);
    let eff = sb_f64 * s2_f64;

    let (lo_val, hi_val) = match mag_nib {
        1 => (0.25 * eff, 0.75 * eff),
        2 => (0.75 * eff, 1.25 * eff),
        3 => (1.25 * eff, 1.75 * eff),
        4 => (1.75 * eff, 2.50 * eff),
        5 => (2.50 * eff, 3.50 * eff),
        6 => (3.50 * eff, 5.00 * eff),
        _ => {
            // For `mag_nib == 7` (`q = 6.0`), `sb` was rounded to nearest UE4M3 of
            // `g_amax / (6 * scale2)`, so `|v|` is bounded by `6 * midpoint(sb, sb+1) * scale2`.
            let hi = if sb < 0x7E {
                let next_sb = f64::from(ue4m3_to_f32(sb + 1));
                6.0 * (0.5 * (sb_f64 + next_sb)) * s2_f64
            } else {
                6.0 * eff
            };
            (5.00 * eff, hi)
        }
    };

    let lo_u = f64_nonneg_to_bf16_mag(lo_val).saturating_sub(1);
    let hi_u = f64_nonneg_to_bf16_mag(hi_val)
        .saturating_add(1)
        .min(BF16_MAX_FINITE_MAG);
    (lo_u, hi_u.max(lo_u))
}

/// Deterministically compute the upper BF16 magnitude bound (with `+1` ULP margin) for zero
/// nibbles (`|q| == 0`, i.e., `|v| <= 0.25 * eff_scale`).
#[inline]
fn voronoi_zero_max_bf16(sb: u8, scale2: f32) -> u16 {
    let eff = f64::from(ue4m3_to_f32(sb)) * f64::from(scale2);
    if eff <= 0.0 || !eff.is_finite() {
        return 0;
    }
    f64_nonneg_to_bf16_mag(0.25 * eff)
        .saturating_add(1)
        .min(BF16_MAX_FINITE_MAG)
}

/// Zero-`tANS`, `O(1)` per-row random-access two-plane Anytime-BF16 matrix.
///
/// Combines hardware-native `NVFP4` Plane 0 (`4.5 bpw`, per-16 `UE4M3` scales + packed `E2M1`
/// nibbles + global `scale2`) with a `0 KB`-SMEM Plane 1 residual stream encoded using exact
/// Voronoi magnitude intervals, zero-division truncated binary coding, and per-row `u32` byte
/// offsets. Reconstructs every one of the `65,536` `BF16` bit patterns with **0 differing bits**.
#[derive(Debug, Clone, PartialEq)]
pub struct VoronoiProgressiveBf16Matrix {
    /// Number of output rows (`>= 1`).
    pub rows: usize,
    /// Number of input columns (`>= 16`, `cols % 16 == 0`).
    pub cols: usize,
    /// Plane 0 packed `E2M1` nibble pairs (`[rows, cols / 2]`, low = even col, high = odd col).
    pub w_packed: Vec<u8>,
    /// Plane 0 unsigned `UE4M3` per-16 block scales (`[rows, cols / 16]`).
    pub block_scales: Vec<u8>,
    /// Plane 0 per-tensor `f32` global scale (`weight_scale_2`).
    pub scale2: f32,
    /// Plane 1 concatenated byte-aligned per-row Voronoi residual bitstreams (zero `tANS` LUTs).
    pub plane1_bytes: Vec<u8>,
    /// Per-row `u32` byte offsets into `plane1_bytes` (`len == rows + 1`) for `O(1)` random access.
    pub row_offsets: Vec<u32>,
}

fn validate_voronoi_dims(rows: usize, cols: usize) -> Result<usize, ProofCodecError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(ProofCodecError::InvalidDimensions {
            rows,
            cols,
            reason: "requires rows >= 1, cols >= 16, and cols % 16 == 0",
        });
    }
    rows.checked_mul(cols)
        .ok_or(ProofCodecError::InvalidDimensions {
            rows,
            cols,
            reason: "rows * cols overflows usize",
        })
}

impl VoronoiProgressiveBf16Matrix {
    /// Encode a row-major `[rows, cols]` `BF16` matrix into Plane 0 (`NVFP4`) + Plane 1
    /// (zero-`tANS` Voronoi truncated-binary residuals with `O(1)` per-row byte offsets).
    ///
    /// # Errors
    /// Returns [`ProofCodecError::InvalidDimensions`] if `rows == 0`, `cols == 0`,
    /// `cols % 16 != 0`, or `rows * cols` overflows; [`ProofCodecError::LengthMismatch`] if
    /// `bf16_bits.len() != rows * cols`; or [`ProofCodecError::CorruptData`] if Plane 1 exceeds
    /// `u32::MAX` bytes.
    pub fn encode_bf16(
        bf16_bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Self, ProofCodecError> {
        let total = validate_voronoi_dims(rows, cols)?;
        if bf16_bits.len() != total {
            return Err(ProofCodecError::LengthMismatch {
                field: "bf16_bits",
                expected: total,
                actual: bf16_bits.len(),
            });
        }

        let mut max_abs = 0.0_f32;
        for &bits in bf16_bits {
            let v = bf16_bits_to_f32(bits);
            if v.is_finite() {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        let scale2 = if max_abs == 0.0 {
            1.0_f32
        } else {
            ((f64::from(max_abs) / (448.0 * 6.0)) as f32).max(f32::MIN_POSITIVE)
        };

        let half_k = cols / 2;
        let groups_per_row = cols / NVFP4_GROUP_SIZE;
        let mut w_packed = vec![0u8; rows * half_k];
        let mut block_scales = vec![0u8; rows * groups_per_row];
        let mut row_offsets = Vec::with_capacity(rows + 1);
        row_offsets.push(0u32);

        // Estimate ~0.85 bytes/weight (~6.8 bpw) for Plane 1.
        let mut writer = BitWriter::with_capacity(total);

        for r in 0..rows {
            let row_bits = &bf16_bits[r * cols..(r + 1) * cols];
            let row_packed = &mut w_packed[r * half_k..(r + 1) * half_k];
            let row_scales = &mut block_scales[r * groups_per_row..(r + 1) * groups_per_row];

            for g in 0..groups_per_row {
                let g_bits = &row_bits[g * 16..(g + 1) * 16];
                let mut g_amax = 0.0_f32;
                for &b in g_bits {
                    let v = bf16_bits_to_f32(b);
                    if v.is_finite() {
                        let a = v.abs();
                        if a > g_amax {
                            g_amax = a;
                        }
                    }
                }

                let sb = if g_amax == 0.0 || max_abs == 0.0 {
                    0u8
                } else {
                    let raw_scale = (f64::from(g_amax) / (6.0 * f64::from(scale2))) as f32;
                    f32_to_ue4m3_rn(raw_scale)
                };
                row_scales[g] = sb;

                let eff_scale_f64 = f64::from(ue4m3_to_f32(sb)) * f64::from(scale2);
                let g_packed = &mut row_packed[g * 8..(g + 1) * 8];
                let zero_max = voronoi_zero_max_bf16(sb, scale2);
                let zero_max_exp = ((zero_max >> 7) & 0xFF) as u8;
                let zero_max_mant = usize::from(zero_max & 0x7F);

                for j in 0..8 {
                    let pair_bits = [g_bits[2 * j], g_bits[2 * j + 1]];
                    let mut pair_nibs = [0u8; 2];

                    for slot in 0..2 {
                        let b = pair_bits[slot];
                        let v = bf16_bits_to_f32(b);
                        let nib =
                            if eff_scale_f64 > 0.0 && eff_scale_f64.is_finite() && v.is_finite() {
                                f32_to_canonical_e2m1_rn((f64::from(v) / eff_scale_f64) as f32)
                            } else {
                                0u8
                            };
                        pair_nibs[slot] = nib;

                        let mag_nib = nib & 0x07;
                        let mag_u = b & 0x7FFF;
                        let sign = (b >> 15) as u8;

                        if mag_nib > 0 {
                            let expected_sign = (nib >> 3) & 1;
                            let (lo_u, hi_u) = voronoi_mag_bounds(mag_nib, sb, scale2);
                            let width = usize::from(hi_u - lo_u) + 1;
                            let alphabet = width + 1;
                            if sign == expected_sign && mag_u >= lo_u && mag_u <= hi_u {
                                writer.write_truncated_binary(usize::from(mag_u - lo_u), alphabet);
                            } else {
                                // Sentinel escape for non-normal/adversarial patterns.
                                writer.write_truncated_binary(width, alphabet);
                                writer.write_bits(u32::from(b), 16);
                            }
                        } else {
                            let exp = ((b >> 7) & 0xFF) as u8;
                            let mant = usize::from(b & 0x7F);
                            let exp_delta = zero_max_exp.checked_sub(exp).map(usize::from);
                            if mag_u <= zero_max
                                && let Some(delta) = exp_delta
                                && delta < VORONOI_ZERO_UNARY_ESC
                            {
                                // Unary relative exponent `0^delta 1`, sign bit, and bounded mantissa.
                                writer.write_bits(1, (delta as u32) + 1);
                                writer.write_bits(u32::from(sign), 1);
                                if delta == 0 {
                                    writer.write_truncated_binary(mant, zero_max_mant + 1);
                                } else {
                                    writer.write_bits(mant as u32, 7);
                                }
                            } else {
                                // Escape `0^VORONOI_ZERO_UNARY_ESC` + raw 16-bit BF16 pattern.
                                writer.write_bits(0, VORONOI_ZERO_UNARY_ESC as u32);
                                writer.write_bits(u32::from(b), 16);
                            }
                        }
                    }

                    g_packed[j] = pair_nibs[0] | (pair_nibs[1] << 4);
                }
            }

            writer.flush_to_byte();
            let off = u32::try_from(writer.byte_len())
                .map_err(|_| ProofCodecError::CorruptData("Plane 1 offset exceeds u32::MAX"))?;
            row_offsets.push(off);
        }

        let plane1_bytes = writer.into_bytes();
        Ok(Self {
            rows,
            cols,
            w_packed,
            block_scales,
            scale2,
            plane1_bytes,
            row_offsets,
        })
    }

    fn validate_structure(&self) -> Result<usize, ProofCodecError> {
        let total = validate_voronoi_dims(self.rows, self.cols)?;
        let expected_packed = self.rows * (self.cols / 2);
        if self.w_packed.len() != expected_packed {
            return Err(ProofCodecError::LengthMismatch {
                field: "w_packed",
                expected: expected_packed,
                actual: self.w_packed.len(),
            });
        }
        let expected_scales = self.rows * (self.cols / NVFP4_GROUP_SIZE);
        if self.block_scales.len() != expected_scales {
            return Err(ProofCodecError::LengthMismatch {
                field: "block_scales",
                expected: expected_scales,
                actual: self.block_scales.len(),
            });
        }
        if !self.scale2.is_finite() {
            return Err(ProofCodecError::CorruptData("plane0 scale2 must be finite"));
        }
        let expected_offsets = self.rows + 1;
        if self.row_offsets.len() != expected_offsets {
            return Err(ProofCodecError::LengthMismatch {
                field: "row_offsets",
                expected: expected_offsets,
                actual: self.row_offsets.len(),
            });
        }
        if self.row_offsets[0] != 0 {
            return Err(ProofCodecError::CorruptData("row_offsets[0] must be 0"));
        }
        Ok(total)
    }

    fn decode_row_unchecked_dims(&self, row: usize) -> Result<Vec<u16>, ProofCodecError> {
        let start = self.row_offsets[row] as usize;
        let end = self.row_offsets[row + 1] as usize;
        if start > end || end > self.plane1_bytes.len() {
            return Err(ProofCodecError::CorruptData(
                "row byte offsets out of bounds or non-monotonic",
            ));
        }

        let half_k = self.cols / 2;
        let groups_per_row = self.cols / NVFP4_GROUP_SIZE;
        let row_packed = &self.w_packed[row * half_k..(row + 1) * half_k];
        let row_scales = &self.block_scales[row * groups_per_row..(row + 1) * groups_per_row];
        let mut reader = BitReader::new(&self.plane1_bytes[start..end]);
        let mut out = Vec::with_capacity(self.cols);

        for (g, &sb) in row_scales.iter().enumerate() {
            let g_packed = &row_packed[g * 8..(g + 1) * 8];
            let zero_max = voronoi_zero_max_bf16(sb, self.scale2);
            let zero_max_exp = ((zero_max >> 7) & 0xFF) as u8;
            let zero_max_mant = usize::from(zero_max & 0x7F);

            for &packed_byte in g_packed {
                let pair_nibs = [packed_byte & 0x0F, (packed_byte >> 4) & 0x0F];
                for nib in pair_nibs {
                    let mag_nib = nib & 0x07;
                    let bits = if mag_nib > 0 {
                        let expected_sign = u16::from((nib >> 3) & 1);
                        let (lo_u, hi_u) = voronoi_mag_bounds(mag_nib, sb, self.scale2);
                        let width = usize::from(hi_u - lo_u) + 1;
                        let r = reader.read_truncated_binary(width + 1)?;
                        if r == width {
                            reader.read_bits(16)? as u16
                        } else {
                            (expected_sign << 15) | (lo_u + r as u16)
                        }
                    } else {
                        let mut delta = 0usize;
                        while delta < VORONOI_ZERO_UNARY_ESC {
                            if reader.read_bits(1)? == 1 {
                                break;
                            }
                            delta += 1;
                        }
                        if delta == VORONOI_ZERO_UNARY_ESC {
                            reader.read_bits(16)? as u16
                        } else {
                            let sign = reader.read_bits(1)? as u16;
                            let exp = zero_max_exp.checked_sub(delta as u8).ok_or(
                                ProofCodecError::CorruptData(
                                    "voronoi zero-nibble relative exponent underflow",
                                ),
                            )?;
                            let mant = if delta == 0 {
                                reader.read_truncated_binary(zero_max_mant + 1)? as u16
                            } else {
                                reader.read_bits(7)? as u16
                            };
                            (sign << 15) | (u16::from(exp) << 7) | mant
                        }
                    };
                    out.push(bits);
                }
            }
        }

        Ok(out)
    }

    /// Reconstruct a single exact `BF16` row in `O(1)` random-access seek + `O(cols)` decode time.
    ///
    /// # Errors
    /// Returns [`ProofCodecError::RowOutOfBounds`] if `row >= self.rows`, or fails closed if
    /// matrix metadata, row offsets, or the Plane 1 bitstream are corrupt.
    pub fn decode_row(&self, row: usize) -> Result<Vec<u16>, ProofCodecError> {
        let _ = self.validate_structure()?;
        if row >= self.rows {
            return Err(ProofCodecError::RowOutOfBounds {
                row,
                rows: self.rows,
            });
        }
        self.decode_row_unchecked_dims(row)
    }

    /// Reconstruct the entire row-major `[rows, cols]` `BF16` matrix with **0 differing bits**.
    ///
    /// # Errors
    /// Returns [`ProofCodecError`] if metadata, row offsets, or any Plane 1 row stream is corrupt.
    pub fn decode_bf16(&self) -> Result<Vec<u16>, ProofCodecError> {
        let total = self.validate_structure()?;
        let mut out = Vec::with_capacity(total);
        for r in 0..self.rows {
            let row = self.decode_row_unchecked_dims(r)?;
            out.extend_from_slice(&row);
        }
        Ok(out)
    }

    /// Plane 0 (`NVFP4`) storage rate in bits per weight (`~4.5 bpw`).
    #[must_use]
    pub fn plane0_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .w_packed
            .len()
            .saturating_add(self.block_scales.len())
            .saturating_add(size_of::<f32>());
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Plane 1 (zero-`tANS` Voronoi bitstream + `u32` row offset table) rate in bits per weight.
    #[must_use]
    pub fn plane1_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .plane1_bytes
            .len()
            .saturating_add(self.row_offsets.len().saturating_mul(size_of::<u32>()));
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Combined lossless Plane 0 + Plane 1 storage rate in bits per weight.
    #[must_use]
    pub fn total_bpw(&self) -> f64 {
        self.plane0_bpw() + self.plane1_bpw()
    }
}

// ============================================================================
// Codec 2: DyadicSeriesBf16Matrix (Ch. 13.8 Convergent Series + Ch. 12.2-12.5)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct DyadicTansStream {
    tans_table: [u32; TANS_TABLE_SIZE],
    blob: Vec<u8>,
    tile_offsets: Vec<u64>,
}

impl DyadicTansStream {
    fn encode(data: &[u8]) -> Result<Self, ProofCodecError> {
        if data.is_empty() {
            return Err(ProofCodecError::CorruptData(
                "cannot encode empty dyadic exponent stream",
            ));
        }
        let mut freqs = [0u64; 256];
        for &b in data {
            freqs[usize::from(b)] += 1;
        }
        let pad_sym = data[0];
        let codebook = TansCodebook::from_frequencies(&freqs)?;
        let tans_table = *codebook.decode_table();

        let num_tiles = data.len().div_ceil(DYADIC_TANS_TILE_ELEMS);
        let mut tile_offsets = Vec::with_capacity(num_tiles + 1);
        tile_offsets.push(0u64);

        let mut blob = Vec::with_capacity(
            (data.len() / 2)
                .saturating_add(num_tiles.saturating_mul(TANS_TILE_HEADER_BYTES))
                .saturating_add(TANS_TAIL_PAD_BYTES),
        );
        let max_lane_len = DYADIC_TANS_TILE_ELEMS / TANS_WARP_LANES;
        let mut lane_bufs: Vec<Vec<u8>> = (0..TANS_WARP_LANES)
            .map(|_| Vec::with_capacity(max_lane_len))
            .collect();

        for tile_i in 0..num_tiles {
            let tile_start = tile_i * DYADIC_TANS_TILE_ELEMS;
            let tile_end = (tile_start + DYADIC_TANS_TILE_ELEMS).min(data.len());
            let tile_slice = &data[tile_start..tile_end];
            let tile_len = tile_slice.len();
            let lane_len = tile_len.div_ceil(TANS_WARP_LANES);

            for (lane, buf) in lane_bufs.iter_mut().enumerate() {
                buf.clear();
                for step in 0..lane_len {
                    let idx = step * TANS_WARP_LANES + lane;
                    buf.push(if idx < tile_len {
                        tile_slice[idx]
                    } else {
                        pad_sym
                    });
                }
            }

            let lane_slices: [&[u8]; TANS_WARP_LANES] =
                std::array::from_fn(|lane| lane_bufs[lane].as_slice());
            let tile_bytes = codebook.encode_warp_tile(&lane_slices)?;
            blob.extend_from_slice(&tile_bytes);
            tile_offsets.push(blob.len() as u64);
        }

        blob.extend_from_slice(&[0u8; TANS_TAIL_PAD_BYTES]);
        Ok(Self {
            tans_table,
            blob,
            tile_offsets,
        })
    }

    fn decode_validated(&self, total_len: usize) -> Vec<u8> {
        let num_tiles = total_len.div_ceil(DYADIC_TANS_TILE_ELEMS);
        let mut out = vec![0u8; total_len];
        for tile_i in 0..num_tiles {
            let start = self.tile_offsets[tile_i] as usize;
            let end = self.tile_offsets[tile_i + 1] as usize;
            let tile_start = tile_i * DYADIC_TANS_TILE_ELEMS;
            let tile_len = (total_len - tile_start).min(DYADIC_TANS_TILE_ELEMS);
            let lane_len = tile_len.div_ceil(TANS_WARP_LANES);

            let dec_lanes =
                decode_warp_tile_with_table(&self.tans_table, &self.blob[start..end], lane_len)
                    .expect("internal DyadicSeriesBf16Matrix tANS tile verified at encode time");
            for (lane, lane_syms) in dec_lanes.iter().enumerate() {
                for (step, &sym) in lane_syms.iter().enumerate() {
                    let idx = step * TANS_WARP_LANES + lane;
                    if idx < tile_len {
                        out[tile_start + idx] = sym;
                    }
                }
            }
        }
        out
    }

    fn compressed_bytes(&self) -> usize {
        self.blob
            .len()
            .saturating_add(self.tile_offsets.len().saturating_mul(size_of::<u64>()))
            .saturating_add(TANS_TABLE_SIZE * size_of::<u32>())
    }
}

/// Tightly pack `n` 3-bit symbols (`0..8`) into `ceil(3 * n / 8)` bytes (`3.00 bpw`).
fn pack_3bit(vals: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((vals.len() * 3).div_ceil(8));
    let mut chunks = vals.chunks_exact(8);
    for c in &mut chunks {
        let w: u32 = u32::from(c[0] & 7)
            | (u32::from(c[1] & 7) << 3)
            | (u32::from(c[2] & 7) << 6)
            | (u32::from(c[3] & 7) << 9)
            | (u32::from(c[4] & 7) << 12)
            | (u32::from(c[5] & 7) << 15)
            | (u32::from(c[6] & 7) << 18)
            | (u32::from(c[7] & 7) << 21);
        out.push((w & 0xFF) as u8);
        out.push(((w >> 8) & 0xFF) as u8);
        out.push(((w >> 16) & 0xFF) as u8);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut w = 0u32;
        for (i, &v) in rem.iter().enumerate() {
            w |= u32::from(v & 7) << (3 * i);
        }
        let n_bytes = (rem.len() * 3).div_ceil(8);
        for b in 0..n_bytes {
            out.push(((w >> (8 * b)) & 0xFF) as u8);
        }
    }
    out
}

/// Unpack `n` 3-bit symbols packed by [`pack_3bit`].
fn unpack_3bit(packed: &[u8], n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let full_groups = n / 8;
    for g in 0..full_groups {
        let base = g * 3;
        let w = u32::from(packed[base])
            | (u32::from(packed[base + 1]) << 8)
            | (u32::from(packed[base + 2]) << 16);
        for i in 0..8 {
            out.push(((w >> (3 * i)) & 7) as u8);
        }
    }
    let rem = n % 8;
    if rem > 0 {
        let base = full_groups * 3;
        let n_bytes = (rem * 3).div_ceil(8);
        let mut w = 0u32;
        for b in 0..n_bytes {
            w |= u32::from(packed[base + b]) << (8 * b);
        }
        for i in 0..rem {
            out.push(((w >> (3 * i)) & 7) as u8);
        }
    }
    out
}

/// Tightly pack `n` 2-bit symbols (`0..4`) into `ceil(n / 4)` bytes (`2.00 bpw`).
fn pack_2bit(vals: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().div_ceil(4));
    for chunk in vals.chunks(4) {
        let mut byte = 0u8;
        for (i, &v) in chunk.iter().enumerate() {
            byte |= (v & 3) << (2 * i);
        }
        out.push(byte);
    }
    out
}

/// Unpack `n` 2-bit symbols packed by [`pack_2bit`].
fn unpack_2bit(packed: &[u8], n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    for (idx, &byte) in packed.iter().enumerate() {
        let base = idx * 4;
        let count = (n - base).min(4);
        for i in 0..count {
            out.push((byte >> (2 * i)) & 3);
        }
    }
    out
}

/// Zero-VRAM-overhead 3-stage Anytime-BF16 matrix via convergent dyadic mantissa decomposition.
///
/// Bijectively partitions each BF16 `u16` (`sign(1) | exp(8) | m0(2) | m1(2) | m2(3)`) into:
/// - **Stage 0 (`p0`):** `tANS`-compressed `exp` + tightly packed 3-bit `(sign, m0)` slab,
///   reconstructing midpoint-centered `(u & 0xFFE0) | 0x0010` for normal finite values while
///   preserving `±0.0`, subnormals, `±Inf`, and quiet `NaN`.
/// - **Stage 1 (`p1`, `+2.00 bpw`, zero `tANS`):** raw 2-bit `m1` slab refining normals to
///   `(u & 0xFFF8) | 0x0004`, contracting error geometrically by `r = 1/4` (`<= 1/32 |w|`).
/// - **Stage 2 (`p2`, `+3.00 bpw`, zero `tANS`):** raw 3-bit `m2` slab restoring exact `u16`
///   with **0 differing bits** across all `65,536` `BF16` bit patterns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DyadicSeriesBf16Matrix {
    rows: usize,
    cols: usize,
    exp_tans: DyadicTansStream,
    s_m0_packed: Vec<u8>,
    m1_packed: Vec<u8>,
    m2_packed: Vec<u8>,
}

impl DyadicSeriesBf16Matrix {
    /// Encode a row-major `[rows, cols]` `BF16` matrix into a 3-stage convergent dyadic series.
    ///
    /// # Errors
    /// Returns [`ProofCodecError::InvalidDimensions`] if `rows == 0`, `cols == 0`, or `rows * cols`
    /// overflows; [`ProofCodecError::LengthMismatch`] if `bf16_bits.len() != rows * cols`; or
    /// [`ProofCodecError::Tans`] on exponent stream encoding failure.
    pub fn encode_bf16(
        bf16_bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Self, ProofCodecError> {
        if rows == 0 || cols == 0 {
            return Err(ProofCodecError::InvalidDimensions {
                rows,
                cols,
                reason: "requires rows >= 1 and cols >= 1",
            });
        }
        let total = rows
            .checked_mul(cols)
            .ok_or(ProofCodecError::InvalidDimensions {
                rows,
                cols,
                reason: "rows * cols overflows usize",
            })?;
        if bf16_bits.len() != total {
            return Err(ProofCodecError::LengthMismatch {
                field: "bf16_bits",
                expected: total,
                actual: bf16_bits.len(),
            });
        }

        let mut exps = Vec::with_capacity(total);
        let mut s_m0 = Vec::with_capacity(total);
        let mut m1 = Vec::with_capacity(total);
        let mut m2 = Vec::with_capacity(total);

        for &u in bf16_bits {
            let sign = ((u >> 15) & 1) as u8;
            let exp = ((u >> 7) & 0xFF) as u8;
            let top2 = ((u >> 5) & 0x03) as u8;
            let mid2 = ((u >> 3) & 0x03) as u8;
            let bot3 = (u & 0x07) as u8;

            exps.push(exp);
            s_m0.push((sign << 2) | top2);
            m1.push(mid2);
            m2.push(bot3);
        }

        let exp_tans = DyadicTansStream::encode(&exps)?;
        let s_m0_packed = pack_3bit(&s_m0);
        let m1_packed = pack_2bit(&m1);
        let m2_packed = pack_3bit(&m2);

        Ok(Self {
            rows,
            cols,
            exp_tans,
            s_m0_packed,
            m1_packed,
            m2_packed,
        })
    }

    /// Number of matrix rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of matrix columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Reconstruct Stage 0 midpoint-centered `BF16` weights (`(u & 0xFFE0) | 0x0010` for normals).
    #[must_use]
    pub fn reconstruct_stage0(&self) -> Vec<u16> {
        let total = self.rows * self.cols;
        let exps = self.exp_tans.decode_validated(total);
        let s_m0 = unpack_3bit(&self.s_m0_packed, total);
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let exp = exps[i];
            let sm0 = s_m0[i];
            let sign = u16::from((sm0 >> 2) & 1);
            let m0 = u16::from(sm0 & 3);
            let base = (sign << 15) | (u16::from(exp) << 7) | (m0 << 5);
            let val = if exp != 0 && exp != 0xFF {
                base | 0x0010
            } else {
                base
            };
            out.push(val);
        }
        out
    }

    /// Reconstruct Stage 1 refined `BF16` weights (`(u & 0xFFF8) | 0x0004` for normals, `r = 1/4`).
    #[must_use]
    pub fn reconstruct_stage1(&self) -> Vec<u16> {
        let total = self.rows * self.cols;
        let exps = self.exp_tans.decode_validated(total);
        let s_m0 = unpack_3bit(&self.s_m0_packed, total);
        let m1 = unpack_2bit(&self.m1_packed, total);
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let exp = exps[i];
            let sm0 = s_m0[i];
            let sign = u16::from((sm0 >> 2) & 1);
            let m0 = u16::from(sm0 & 3);
            let mid = u16::from(m1[i]);
            let base = (sign << 15) | (u16::from(exp) << 7) | (m0 << 5) | (mid << 3);
            let val = if exp != 0 && exp != 0xFF {
                base | 0x0004
            } else {
                base
            };
            out.push(val);
        }
        out
    }

    /// Reconstruct exact original `BF16` bit patterns across all `65,536` patterns (`0` bit diffs).
    #[must_use]
    pub fn reconstruct_exact(&self) -> Vec<u16> {
        let total = self.rows * self.cols;
        let exps = self.exp_tans.decode_validated(total);
        let s_m0 = unpack_3bit(&self.s_m0_packed, total);
        let m1 = unpack_2bit(&self.m1_packed, total);
        let m2 = unpack_3bit(&self.m2_packed, total);
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let sm0 = s_m0[i];
            let sign = u16::from((sm0 >> 2) & 1);
            let m0 = u16::from(sm0 & 3);
            let bits = (sign << 15)
                | (u16::from(exps[i]) << 7)
                | (m0 << 5)
                | (u16::from(m1[i]) << 3)
                | u16::from(m2[i]);
            out.push(bits);
        }
        out
    }

    /// Stage 0 (`exp_tANS + 3-bit s_m0`) storage rate in bits per weight.
    #[must_use]
    pub fn stage0_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .exp_tans
            .compressed_bytes()
            .saturating_add(self.s_m0_packed.len());
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Cumulative Stage 0 + Stage 1 storage rate in bits per weight (`stage0_bpw + 2.00`).
    #[must_use]
    pub fn stage1_cum_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .exp_tans
            .compressed_bytes()
            .saturating_add(self.s_m0_packed.len())
            .saturating_add(self.m1_packed.len());
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Total lossless Stage 0 + Stage 1 + Stage 2 storage rate in bits per weight.
    #[must_use]
    pub fn total_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .exp_tans
            .compressed_bytes()
            .saturating_add(self.s_m0_packed.len())
            .saturating_add(self.m1_packed.len())
            .saturating_add(self.m2_packed.len());
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Export this matrix into a GPU-ready `(4, 2048)` warp-tiled layout matching
    /// `kernels/gb10/common/dyadic_bf16_gemv.cu` bit-for-bit.
    ///
    /// # Errors
    /// Returns [`ProofCodecError::InvalidDimensions`] if `rows == 0`, `cols < 32`,
    /// `cols % 32 != 0`, or dimensions/tile counts overflow `usize`; or [`ProofCodecError::Tans`]
    /// on exponent codebook/tile encoding failure.
    pub fn to_gpu_tile_layout(&self) -> Result<DyadicSeriesGpuTileLayout, ProofCodecError> {
        let total = validate_dyadic_gpu_dims(self.rows, self.cols)?;
        let exps = self.exp_tans.decode_validated(total);

        let mut exp_freqs = [0u64; 256];
        for &e in &exps {
            exp_freqs[usize::from(e)] += 1;
        }
        let codebook = TansCodebook::from_frequencies(&exp_freqs)?;
        let tans_table = *codebook.decode_table();

        let num_row_tiles = self.rows.div_ceil(TANS_BF16_TILE_ROWS);
        let num_k_tiles = self.cols.div_ceil(TANS_BF16_TILE_K);
        let total_tiles =
            num_row_tiles
                .checked_mul(num_k_tiles)
                .ok_or(ProofCodecError::InvalidDimensions {
                    rows: self.rows,
                    cols: self.cols,
                    reason: "GPU tile count overflows usize",
                })?;

        let mut tile_offsets = Vec::with_capacity(total_tiles + 1);
        tile_offsets.push(0u64);

        let est_blob = (total / 2)
            .saturating_add(total_tiles.saturating_mul(TANS_TILE_HEADER_BYTES))
            .saturating_add(TANS_TAIL_PAD_BYTES);
        let mut exp_blob = Vec::with_capacity(est_blob);

        let max_lane_syms = TANS_BF16_TILE_ROWS * (TANS_BF16_TILE_K / TANS_WARP_LANES);
        let mut lane_bufs: Vec<Vec<u8>> = (0..TANS_WARP_LANES)
            .map(|_| Vec::with_capacity(max_lane_syms))
            .collect();

        for rt in 0..num_row_tiles {
            let r_start = rt * TANS_BF16_TILE_ROWS;
            let r_len = (self.rows - r_start).min(TANS_BF16_TILE_ROWS);

            for kt in 0..num_k_tiles {
                let k_start = kt * TANS_BF16_TILE_K;
                let k_len = (self.cols - k_start).min(TANS_BF16_TILE_K);
                let full_iters = k_len / TANS_BF16_WARP_STEP;
                let tail_steps = (k_len % TANS_BF16_WARP_STEP) / TANS_WARP_LANES;

                for (lane, buf) in lane_bufs.iter_mut().enumerate() {
                    buf.clear();
                    for iter in 0..full_iters {
                        let k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                        for r in 0..r_len {
                            let row_off = (r_start + r) * self.cols + k_base;
                            buf.extend_from_slice(&exps[row_off..row_off + TANS_BF16_VEC]);
                        }
                    }
                    let tail_k_start = k_start + full_iters * TANS_BF16_WARP_STEP;
                    for ts in 0..tail_steps {
                        let k_idx = tail_k_start + ts * TANS_WARP_LANES + lane;
                        for r in 0..r_len {
                            buf.push(exps[(r_start + r) * self.cols + k_idx]);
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

        // Because `cols % 32 == 0` implies `cols % 8 == 0` and `cols % 4 == 0`,
        // flat row-major packed slabs align each row to exact byte boundaries with zero repacking.
        Ok(DyadicSeriesGpuTileLayout {
            rows: self.rows,
            cols: self.cols,
            tans_table,
            exp_blob,
            tile_offsets,
            sm0_packed: self.s_m0_packed.clone(),
            m1_packed: self.m1_packed.clone(),
            m2_packed: self.m2_packed.clone(),
        })
    }

    /// Reconstruct exact original row-major `BF16` bits from a [`DyadicSeriesGpuTileLayout`].
    ///
    /// # Errors
    /// Returns [`ProofCodecError`] if the GPU tile layout fails structural or `tANS` validation.
    pub fn reconstruct_exact_from_gpu_layout(
        layout: &DyadicSeriesGpuTileLayout,
    ) -> Result<Vec<u16>, ProofCodecError> {
        layout.reconstruct_exact()
    }
}

fn validate_dyadic_gpu_dims(rows: usize, cols: usize) -> Result<usize, ProofCodecError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(TANS_WARP_LANES) {
        return Err(ProofCodecError::InvalidDimensions {
            rows,
            cols,
            reason: "GPU tile layout requires rows >= 1, cols >= 32, and cols % 32 == 0",
        });
    }
    rows.checked_mul(cols)
        .ok_or(ProofCodecError::InvalidDimensions {
            rows,
            cols,
            reason: "rows * cols overflows usize",
        })
}

/// GPU-ready `(4, 2048)` warp-tiled layout for [`DyadicSeriesBf16Matrix`], matching
/// `kernels/gb10/common/dyadic_bf16_gemv.cu` bit-for-bit.
///
/// Requires `rows >= 1`, `cols >= 32`, and `cols % 32 == 0`, guaranteeing byte-aligned row
/// strides for `sm0_packed` (`(cols / 8) * 3` bytes), `m1_packed` (`cols / 4` bytes), and
/// `m2_packed` (`(cols / 8) * 3` bytes) alongside `(4, 2048)` 32-lane `tANS` exponent warp tiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DyadicSeriesGpuTileLayout {
    /// Number of matrix rows (`N >= 1`).
    pub rows: usize,
    /// Number of matrix columns (`K >= 32`, `K % 32 == 0`).
    pub cols: usize,
    /// `8 KB` GPU SMEM decode LUT (`U32 [2048]`).
    pub tans_table: [u32; TANS_TABLE_SIZE],
    /// Concatenated `(4, 2048)` 32-lane `tANS` exponent warp tiles plus `8` zero tail-pad bytes.
    pub exp_blob: Vec<u8>,
    /// `u64` byte offsets into `exp_blob` (`len == num_row_tiles * num_k_tiles + 1`).
    pub tile_offsets: Vec<u64>,
    /// Row-major `[rows, cols]` 3-bit `(sign << 2) | m0` slab (`3.0 bpw`).
    pub sm0_packed: Vec<u8>,
    /// Row-major `[rows, cols]` 2-bit `m1` slab (`2.0 bpw`).
    pub m1_packed: Vec<u8>,
    /// Row-major `[rows, cols]` 3-bit `m2` slab (`3.0 bpw`).
    pub m2_packed: Vec<u8>,
}

impl DyadicSeriesGpuTileLayout {
    /// Validate and decode all `(4, 2048)` `tANS` warp tiles back into row-major `[rows, cols]`
    /// exponent bytes.
    ///
    /// # Errors
    /// Returns [`ProofCodecError`] on invalid dimensions, malformed decode table, non-monotonic
    /// tile offsets, missing tail padding, or corrupted `tANS` streams.
    pub fn decode_exps(&self) -> Result<Vec<u8>, ProofCodecError> {
        let total = validate_dyadic_gpu_dims(self.rows, self.cols)?;
        validate_tans_table(&self.tans_table).map_err(|_| {
            ProofCodecError::CorruptData("GPU dyadic tANS decode table failed Kraft validation")
        })?;
        if self.exp_blob.len() < TANS_TAIL_PAD_BYTES {
            return Err(ProofCodecError::CorruptData(
                "exp_blob shorter than mandatory 8-byte tail pad",
            ));
        }
        let payload_limit = self.exp_blob.len() - TANS_TAIL_PAD_BYTES;

        let num_row_tiles = self.rows.div_ceil(TANS_BF16_TILE_ROWS);
        let num_k_tiles = self.cols.div_ceil(TANS_BF16_TILE_K);
        let total_tiles =
            num_row_tiles
                .checked_mul(num_k_tiles)
                .ok_or(ProofCodecError::InvalidDimensions {
                    rows: self.rows,
                    cols: self.cols,
                    reason: "GPU tile count overflows usize",
                })?;
        let expected_offsets = total_tiles
            .checked_add(1)
            .ok_or(ProofCodecError::CorruptData("tile_offsets length overflow"))?;
        if self.tile_offsets.len() != expected_offsets {
            return Err(ProofCodecError::LengthMismatch {
                field: "tile_offsets",
                expected: expected_offsets,
                actual: self.tile_offsets.len(),
            });
        }
        if self.tile_offsets[0] != 0 {
            return Err(ProofCodecError::CorruptData("tile_offsets[0] must be 0"));
        }

        let mut exps = vec![0u8; total];
        for rt in 0..num_row_tiles {
            let r_start = rt * TANS_BF16_TILE_ROWS;
            let r_len = (self.rows - r_start).min(TANS_BF16_TILE_ROWS);

            for kt in 0..num_k_tiles {
                let tile_idx = rt * num_k_tiles + kt;
                let start = usize::try_from(self.tile_offsets[tile_idx])
                    .map_err(|_| ProofCodecError::CorruptData("tile start offset exceeds usize"))?;
                let end = usize::try_from(self.tile_offsets[tile_idx + 1])
                    .map_err(|_| ProofCodecError::CorruptData("tile end offset exceeds usize"))?;
                if start > end || end > payload_limit {
                    return Err(ProofCodecError::CorruptData(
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
                for (lane, lane_exps) in dec_lanes.iter().enumerate() {
                    let mut cursor = 0usize;
                    for iter in 0..full_iters {
                        let k_base = k_start + iter * TANS_BF16_WARP_STEP + lane * TANS_BF16_VEC;
                        for r in 0..r_len {
                            let row_off = (r_start + r) * self.cols + k_base;
                            exps[row_off..row_off + TANS_BF16_VEC]
                                .copy_from_slice(&lane_exps[cursor..cursor + TANS_BF16_VEC]);
                            cursor += TANS_BF16_VEC;
                        }
                    }
                    let tail_k_start = k_start + full_iters * TANS_BF16_WARP_STEP;
                    for ts in 0..tail_steps {
                        let k_idx = tail_k_start + ts * TANS_WARP_LANES + lane;
                        for r in 0..r_len {
                            exps[(r_start + r) * self.cols + k_idx] = lane_exps[cursor];
                            cursor += 1;
                        }
                    }
                }
            }
        }
        Ok(exps)
    }

    /// Reconstruct Stage 0 midpoint-centered `BF16` weights from the GPU tile layout.
    ///
    /// # Errors
    /// Returns [`ProofCodecError`] on structural or `tANS` validation failure.
    pub fn reconstruct_stage0(&self) -> Result<Vec<u16>, ProofCodecError> {
        let total = validate_dyadic_gpu_dims(self.rows, self.cols)?;
        let expected_3b = (total / 8) * 3;
        if self.sm0_packed.len() != expected_3b {
            return Err(ProofCodecError::LengthMismatch {
                field: "sm0_packed",
                expected: expected_3b,
                actual: self.sm0_packed.len(),
            });
        }
        let exps = self.decode_exps()?;
        let s_m0 = unpack_3bit(&self.sm0_packed, total);
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let exp = exps[i];
            let sm0 = s_m0[i];
            let sign = u16::from((sm0 >> 2) & 1);
            let m0 = u16::from(sm0 & 3);
            let base = (sign << 15) | (u16::from(exp) << 7) | (m0 << 5);
            out.push(if exp != 0 && exp != 0xFF {
                base | 0x0010
            } else {
                base
            });
        }
        Ok(out)
    }

    /// Reconstruct Stage 1 refined `BF16` weights from the GPU tile layout.
    ///
    /// # Errors
    /// Returns [`ProofCodecError`] on structural or `tANS` validation failure.
    pub fn reconstruct_stage1(&self) -> Result<Vec<u16>, ProofCodecError> {
        let total = validate_dyadic_gpu_dims(self.rows, self.cols)?;
        let expected_3b = (total / 8) * 3;
        let expected_2b = total / 4;
        if self.sm0_packed.len() != expected_3b {
            return Err(ProofCodecError::LengthMismatch {
                field: "sm0_packed",
                expected: expected_3b,
                actual: self.sm0_packed.len(),
            });
        }
        if self.m1_packed.len() != expected_2b {
            return Err(ProofCodecError::LengthMismatch {
                field: "m1_packed",
                expected: expected_2b,
                actual: self.m1_packed.len(),
            });
        }
        let exps = self.decode_exps()?;
        let s_m0 = unpack_3bit(&self.sm0_packed, total);
        let m1 = unpack_2bit(&self.m1_packed, total);
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let exp = exps[i];
            let sm0 = s_m0[i];
            let sign = u16::from((sm0 >> 2) & 1);
            let m0 = u16::from(sm0 & 3);
            let base = (sign << 15) | (u16::from(exp) << 7) | (m0 << 5) | (u16::from(m1[i]) << 3);
            out.push(if exp != 0 && exp != 0xFF {
                base | 0x0004
            } else {
                base
            });
        }
        Ok(out)
    }

    /// Reconstruct exact original row-major `[rows, cols]` `BF16` bits (`0` differing bits
    /// across all `65,536` `BF16` bit patterns).
    ///
    /// # Errors
    /// Returns [`ProofCodecError`] on structural or `tANS` validation failure.
    pub fn reconstruct_exact(&self) -> Result<Vec<u16>, ProofCodecError> {
        let total = validate_dyadic_gpu_dims(self.rows, self.cols)?;
        let expected_3b = (total / 8) * 3;
        let expected_2b = total / 4;
        if self.sm0_packed.len() != expected_3b {
            return Err(ProofCodecError::LengthMismatch {
                field: "sm0_packed",
                expected: expected_3b,
                actual: self.sm0_packed.len(),
            });
        }
        if self.m1_packed.len() != expected_2b {
            return Err(ProofCodecError::LengthMismatch {
                field: "m1_packed",
                expected: expected_2b,
                actual: self.m1_packed.len(),
            });
        }
        if self.m2_packed.len() != expected_3b {
            return Err(ProofCodecError::LengthMismatch {
                field: "m2_packed",
                expected: expected_3b,
                actual: self.m2_packed.len(),
            });
        }

        let exps = self.decode_exps()?;
        let s_m0 = unpack_3bit(&self.sm0_packed, total);
        let m1 = unpack_2bit(&self.m1_packed, total);
        let m2 = unpack_3bit(&self.m2_packed, total);
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let sm0 = s_m0[i];
            let sign = u16::from((sm0 >> 2) & 1);
            let m0 = u16::from(sm0 & 3);
            out.push(
                (sign << 15)
                    | (u16::from(exps[i]) << 7)
                    | (m0 << 5)
                    | (u16::from(m1[i]) << 3)
                    | u16::from(m2[i]),
            );
        }
        Ok(out)
    }

    fn exp_tans_bytes(&self) -> usize {
        self.exp_blob
            .len()
            .saturating_add(self.tile_offsets.len().saturating_mul(size_of::<u64>()))
            .saturating_add(TANS_TABLE_SIZE * size_of::<u32>())
    }

    /// Stage 0 (`exp_blob + tile_offsets + tans_table + sm0_packed`) storage rate in bpw.
    #[must_use]
    pub fn stage0_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self.exp_tans_bytes().saturating_add(self.sm0_packed.len());
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Cumulative Stage 0 + Stage 1 storage rate in bpw (`stage0_bpw + 2.00`).
    #[must_use]
    pub fn stage1_cum_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .exp_tans_bytes()
            .saturating_add(self.sm0_packed.len())
            .saturating_add(self.m1_packed.len());
        (bytes as f64 * 8.0) / (total as f64)
    }

    /// Total lossless Stage 0 + Stage 1 + Stage 2 GPU tile storage rate in bpw.
    #[must_use]
    pub fn total_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        let bytes = self
            .exp_tans_bytes()
            .saturating_add(self.sm0_packed.len())
            .saturating_add(self.m1_packed.len())
            .saturating_add(self.m2_packed.len());
        (bytes as f64 * 8.0) / (total as f64)
    }
}

// ============================================================================
// Codec 3: ModularVariantDelta (Ch. 11.5 Z_{2^b} + Ch. 12.2-12.5 + Ch. 14.1)
// ============================================================================

/// Order-preserving bijection mapping a 4-bit sign-magnitude `E2M1` nibble (`0x0..=0xF`) to
/// $\mathbb{Z}_{16}$ (`-6.0 (0xF) -> 0`, ..., `-0.0 (0x8) -> 7`, `+0.0 (0x0) -> 8`, ..., `+6.0 (0x7) -> 15`).
#[inline]
#[must_use]
pub const fn ord_u4(nibble: u8) -> u8 {
    let n = nibble & 0x0F;
    if (n & 0x08) != 0 {
        (!n) & 0x0F
    } else {
        n ^ 0x08
    }
}

/// Exact inverse of [`ord_u4`] over all 16 4-bit patterns.
#[inline]
#[must_use]
pub const fn unord_u4(ord: u8) -> u8 {
    let o = ord & 0x0F;
    if (o & 0x08) != 0 {
        o ^ 0x08
    } else {
        (!o) & 0x0F
    }
}

/// Order-preserving bijection mapping an 8-bit sign-magnitude `FP8` byte (`0x00..=0xFF`) to
/// $\mathbb{Z}_{256}$ (`-NaN (0xFF) -> 0`, `-448.0 (0xFE) -> 1`, ..., `-0.0 -> 127`, `+0.0 -> 128`, ..., `+NaN -> 255`).
#[inline]
#[must_use]
pub const fn ord_u8(fp8: u8) -> u8 {
    if (fp8 & 0x80) != 0 { !fp8 } else { fp8 ^ 0x80 }
}

/// Exact inverse of [`ord_u8`] over all 256 byte patterns.
#[inline]
#[must_use]
pub const fn unord_u8(ord: u8) -> u8 {
    if (ord & 0x80) != 0 { ord ^ 0x80 } else { !ord }
}

/// Order-preserving bijection mapping a 16-bit sign-magnitude `BF16` bit pattern (`0x0000..=0xFFFF`)
/// to $\mathbb{Z}_{65536}$ (`-0.0 (0x8000) -> 0x7FFF`, `+0.0 (0x0000) -> 0x8000`).
#[inline]
#[must_use]
pub const fn ord_bf16(bits: u16) -> u16 {
    if (bits & 0x8000) != 0 {
        !bits
    } else {
        bits ^ 0x8000
    }
}

/// Exact inverse of [`ord_bf16`] over all `65,536` `u16` bit patterns.
#[inline]
#[must_use]
pub const fn unord_bf16(ord: u16) -> u16 {
    if (ord & 0x8000) != 0 {
        ord ^ 0x8000
    } else {
        !ord
    }
}

#[inline]
const fn zigzag_encode_u4(diff_mod16: u8) -> u8 {
    let signed = ((diff_mod16 << 4) as i8) >> 4;
    (((signed << 1) ^ (signed >> 7)) as u8) & 0x0F
}

#[inline]
const fn zigzag_decode_u4(zz: u8) -> u8 {
    let z = zz & 0x0F;
    let signed = ((z >> 1) as i8) ^ -((z & 1) as i8);
    (signed as u8) & 0x0F
}

#[inline]
const fn zigzag_encode_i8(diff: i8) -> u8 {
    ((diff << 1) ^ (diff >> 7)) as u8
}

#[inline]
const fn zigzag_decode_u8(zz: u8) -> i8 {
    ((zz >> 1) as i8) ^ -((zz & 1) as i8)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VariantDeltaKind {
    U4,
    U8,
    Bf16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DeltaTansStream {
    counts: [u16; 256],
    init_state: u16,
    bitstream: Vec<u8>,
}

impl DeltaTansStream {
    fn encode(symbols: &[u8]) -> Result<Self, ProofCodecError> {
        let mut freqs = [0u64; 256];
        for &s in symbols {
            freqs[usize::from(s)] += 1;
        }
        let codebook = TansCodebook::from_frequencies(&freqs)?;
        let (init_state, bitstream) = codebook.encode_stream(symbols)?;
        Ok(Self {
            counts: *codebook.counts(),
            init_state,
            bitstream,
        })
    }

    fn decode(&self, len: usize) -> Result<Vec<u8>, ProofCodecError> {
        let codebook = TansCodebook::from_normalized_counts(&self.counts)?;
        Ok(codebook.decode_stream(self.init_state, &self.bitstream, len)?)
    }

    fn compressed_bytes(&self) -> usize {
        // Normalized count table (`256 * 2 B`) + `init_state` (`2 B`) + compressed bitstream.
        (self.counts.len() * size_of::<u16>())
            .saturating_add(size_of::<u16>())
            .saturating_add(self.bitstream.len())
    }
}

/// Bit-exact `0`-error multi-variant weight delta compressed in $\mathbb{Z}_{2^b}$ with ZigZag + `tANS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModularVariantDelta {
    kind: VariantDeltaKind,
    len: usize,
    streams: Vec<DeltaTansStream>,
}

impl ModularVariantDelta {
    /// Total compressed delta storage in bytes (normalized `tANS` count tables, headers, and bitstreams).
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.streams
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.compressed_bytes()))
    }

    /// Number of logical weights represented (`2 * len` for packed `u4`, `len` for `u8` and `bf16`).
    #[must_use]
    pub const fn num_weights(&self) -> usize {
        match self.kind {
            VariantDeltaKind::U4 => self.len.saturating_mul(2),
            VariantDeltaKind::U8 | VariantDeltaKind::Bf16 => self.len,
        }
    }

    /// Effective delta storage rate in bits per weight.
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        let weights = self.num_weights();
        if weights == 0 {
            return 0.0;
        }
        (self.compressed_bytes() as f64 * 8.0) / (weights as f64)
    }
}

/// Encode the exact modular $\mathbb{Z}_{16}$ delta from packed `NVFP4` (`u4`, 2 nibbles/byte)
/// `base` to `target`.
///
/// Each byte packs two 4-bit weights (low nibble = even weight, high nibble = odd weight).
///
/// # Errors
/// Returns [`ProofCodecError::LengthMismatch`] if `base.len() != target.len()`, or propagates
/// [`ProofCodecError::Tans`] on encoding failure.
pub fn encode_variant_delta_u4(
    base: &[u8],
    target: &[u8],
) -> Result<ModularVariantDelta, ProofCodecError> {
    if base.len() != target.len() {
        return Err(ProofCodecError::LengthMismatch {
            field: "target",
            expected: base.len(),
            actual: target.len(),
        });
    }
    if base.is_empty() {
        return Ok(ModularVariantDelta {
            kind: VariantDeltaKind::U4,
            len: 0,
            streams: Vec::new(),
        });
    }
    let mut syms = Vec::with_capacity(base.len());
    for (&b, &t) in base.iter().zip(target) {
        let d_lo = ord_u4(t & 0x0F).wrapping_sub(ord_u4(b & 0x0F)) & 0x0F;
        let d_hi = ord_u4(t >> 4).wrapping_sub(ord_u4(b >> 4)) & 0x0F;
        syms.push(zigzag_encode_u4(d_lo) | (zigzag_encode_u4(d_hi) << 4));
    }
    let stream = DeltaTansStream::encode(&syms)?;
    Ok(ModularVariantDelta {
        kind: VariantDeltaKind::U4,
        len: base.len(),
        streams: vec![stream],
    })
}

/// Decode a packed `u4` target slice from `base` and `delta` with **0 differing bits**.
///
/// # Errors
/// Returns [`ProofCodecError::CorruptData`] if `delta` is not a `u4` delta or stream count is
/// wrong, [`ProofCodecError::LengthMismatch`] if `base.len() != delta.len`, or [`ProofCodecError::Tans`].
pub fn decode_variant_delta_u4(
    base: &[u8],
    delta: &ModularVariantDelta,
) -> Result<Vec<u8>, ProofCodecError> {
    if delta.kind != VariantDeltaKind::U4 {
        return Err(ProofCodecError::CorruptData(
            "expected u4 ModularVariantDelta",
        ));
    }
    if base.len() != delta.len {
        return Err(ProofCodecError::LengthMismatch {
            field: "base",
            expected: delta.len,
            actual: base.len(),
        });
    }
    if delta.len == 0 {
        return Ok(Vec::new());
    }
    if delta.streams.len() != 1 {
        return Err(ProofCodecError::CorruptData(
            "u4 ModularVariantDelta must contain 1 stream",
        ));
    }
    let syms = delta.streams[0].decode(delta.len)?;
    let mut out = Vec::with_capacity(delta.len);
    for (&b, &sym) in base.iter().zip(&syms) {
        let d_lo = zigzag_decode_u4(sym & 0x0F);
        let d_hi = zigzag_decode_u4(sym >> 4);
        let t_lo = unord_u4(ord_u4(b & 0x0F).wrapping_add(d_lo) & 0x0F);
        let t_hi = unord_u4(ord_u4(b >> 4).wrapping_add(d_hi) & 0x0F);
        out.push(t_lo | (t_hi << 4));
    }
    Ok(out)
}

/// Encode the exact modular $\mathbb{Z}_{256}$ delta from `FP8` (`u8`) `base` to `target`.
///
/// # Errors
/// Returns [`ProofCodecError::LengthMismatch`] if `base.len() != target.len()`, or propagates
/// [`ProofCodecError::Tans`] on encoding failure.
pub fn encode_variant_delta_u8(
    base: &[u8],
    target: &[u8],
) -> Result<ModularVariantDelta, ProofCodecError> {
    if base.len() != target.len() {
        return Err(ProofCodecError::LengthMismatch {
            field: "target",
            expected: base.len(),
            actual: target.len(),
        });
    }
    if base.is_empty() {
        return Ok(ModularVariantDelta {
            kind: VariantDeltaKind::U8,
            len: 0,
            streams: Vec::new(),
        });
    }
    let mut syms = Vec::with_capacity(base.len());
    for (&b, &t) in base.iter().zip(target) {
        let diff = ord_u8(t).wrapping_sub(ord_u8(b)) as i8;
        syms.push(zigzag_encode_i8(diff));
    }
    let stream = DeltaTansStream::encode(&syms)?;
    Ok(ModularVariantDelta {
        kind: VariantDeltaKind::U8,
        len: base.len(),
        streams: vec![stream],
    })
}

/// Decode an `FP8` (`u8`) target slice from `base` and `delta` with **0 differing bits**.
///
/// # Errors
/// Returns [`ProofCodecError::CorruptData`] if `delta` is not a `u8` delta or stream count is
/// wrong, [`ProofCodecError::LengthMismatch`] if `base.len() != delta.len`, or [`ProofCodecError::Tans`].
pub fn decode_variant_delta_u8(
    base: &[u8],
    delta: &ModularVariantDelta,
) -> Result<Vec<u8>, ProofCodecError> {
    if delta.kind != VariantDeltaKind::U8 {
        return Err(ProofCodecError::CorruptData(
            "expected u8 ModularVariantDelta",
        ));
    }
    if base.len() != delta.len {
        return Err(ProofCodecError::LengthMismatch {
            field: "base",
            expected: delta.len,
            actual: base.len(),
        });
    }
    if delta.len == 0 {
        return Ok(Vec::new());
    }
    if delta.streams.len() != 1 {
        return Err(ProofCodecError::CorruptData(
            "u8 ModularVariantDelta must contain 1 stream",
        ));
    }
    let syms = delta.streams[0].decode(delta.len)?;
    let mut out = Vec::with_capacity(delta.len);
    for (&b, &zz) in base.iter().zip(&syms) {
        let diff = zigzag_decode_u8(zz) as u8;
        out.push(unord_u8(ord_u8(b).wrapping_add(diff)));
    }
    Ok(out)
}

/// Encode the exact modular $\mathbb{Z}_{65536}$ delta from `BF16` (`u16`) `base` to `target`.
///
/// # Errors
/// Returns [`ProofCodecError::LengthMismatch`] if `base.len() != target.len()`, or propagates
/// [`ProofCodecError::Tans`] on encoding failure.
pub fn encode_variant_delta_bf16(
    base: &[u16],
    target: &[u16],
) -> Result<ModularVariantDelta, ProofCodecError> {
    if base.len() != target.len() {
        return Err(ProofCodecError::LengthMismatch {
            field: "target",
            expected: base.len(),
            actual: target.len(),
        });
    }
    if base.is_empty() {
        return Ok(ModularVariantDelta {
            kind: VariantDeltaKind::Bf16,
            len: 0,
            streams: Vec::new(),
        });
    }
    let mut zz_lo = Vec::with_capacity(base.len());
    let mut zz_hi = Vec::with_capacity(base.len());
    for (&b, &t) in base.iter().zip(target) {
        let diff = ord_bf16(t).wrapping_sub(ord_bf16(b)) as i16;
        let zz = zigzag_encode_i16(diff);
        zz_lo.push((zz & 0xFF) as u8);
        zz_hi.push((zz >> 8) as u8);
    }
    let s_lo = DeltaTansStream::encode(&zz_lo)?;
    let s_hi = DeltaTansStream::encode(&zz_hi)?;
    Ok(ModularVariantDelta {
        kind: VariantDeltaKind::Bf16,
        len: base.len(),
        streams: vec![s_lo, s_hi],
    })
}

/// Decode a `BF16` (`u16`) target slice from `base` and `delta` with **0 differing bits**.
///
/// # Errors
/// Returns [`ProofCodecError::CorruptData`] if `delta` is not a `bf16` delta or stream count is
/// wrong, [`ProofCodecError::LengthMismatch`] if `base.len() != delta.len`, or [`ProofCodecError::Tans`].
pub fn decode_variant_delta_bf16(
    base: &[u16],
    delta: &ModularVariantDelta,
) -> Result<Vec<u16>, ProofCodecError> {
    if delta.kind != VariantDeltaKind::Bf16 {
        return Err(ProofCodecError::CorruptData(
            "expected bf16 ModularVariantDelta",
        ));
    }
    if base.len() != delta.len {
        return Err(ProofCodecError::LengthMismatch {
            field: "base",
            expected: delta.len,
            actual: base.len(),
        });
    }
    if delta.len == 0 {
        return Ok(Vec::new());
    }
    if delta.streams.len() != 2 {
        return Err(ProofCodecError::CorruptData(
            "bf16 ModularVariantDelta must contain 2 streams",
        ));
    }
    let zz_lo = delta.streams[0].decode(delta.len)?;
    let zz_hi = delta.streams[1].decode(delta.len)?;
    let mut out = Vec::with_capacity(delta.len);
    for i in 0..delta.len {
        let zz = u16::from(zz_lo[i]) | (u16::from(zz_hi[i]) << 8);
        let diff = zigzag_decode_u16(zz) as u16;
        out.push(unord_bf16(ord_bf16(base[i]).wrapping_add(diff)));
    }
    Ok(out)
}

// ============================================================================
// Codec 4: PascalShell16 (Ch. 3.3/3.5/3.6/3.8 E2M1-Exact 40-bit Spherical VQ)
// ============================================================================

/// Compile-time Pascal's triangle `C(n, k)` for `0 <= n, k <= 16`.
const PASCAL: [[u64; 17]; 17] = {
    let mut table = [[0u64; 17]; 17];
    let mut n = 0usize;
    while n <= 16 {
        table[n][0] = 1;
        let mut k = 1usize;
        while k <= n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
};

struct ShellSpec {
    counts: [usize; 5],
    e2m1_mags: [u8; 5],
    sorted_mags: [f32; 16],
    sorted_classes: [u8; 16],
    norm_sq: f64,
    nz_count: u32,
    m1: u64,
    m2: u64,
    m3: u64,
    num_states: u64,
}

const fn build_shell(counts: [usize; 5], e2m1_mags: [u8; 5], level_vals: [f32; 5]) -> ShellSpec {
    let n1 = 16 - counts[0];
    let n2 = n1 - counts[1];
    let n3 = n2 - counts[2];
    let m0 = PASCAL[16][counts[0]];
    let m1 = PASCAL[n1][counts[1]];
    let m2 = PASCAL[n2][counts[2]];
    let m3 = PASCAL[n3][counts[3]];
    let nz_count = n1 as u32;
    let num_states = m0 * m1 * m2 * m3 * (1u64 << nz_count);

    let mut sorted_mags = [0.0f32; 16];
    let mut sorted_classes = [0u8; 16];
    let mut norm_sq = 0.0f64;
    let mut idx = 0usize;
    let mut cls = 0usize;
    while cls < 5 {
        let mut j = 0usize;
        while j < counts[cls] {
            sorted_mags[idx] = level_vals[cls];
            sorted_classes[idx] = cls as u8;
            norm_sq += (level_vals[cls] as f64) * (level_vals[cls] as f64);
            idx += 1;
            j += 1;
        }
        cls += 1;
    }

    ShellSpec {
        counts,
        e2m1_mags,
        sorted_mags,
        sorted_classes,
        norm_sq,
        nz_count,
        m1,
        m2,
        m3,
        num_states,
    }
}

/// Three `E2M1`-exact spherical VQ shells whose disjoint union fits in 40 bits (`2.50 bpw`).
const PASCAL_SHELLS: [ShellSpec; 3] = [
    // Shell 0: c=(3,6,4,2,1) on (0.0, 0.5, 1.0, 1.5, 2.0) -> 826,579,353,600 states.
    build_shell([3, 6, 4, 2, 1], [0, 1, 2, 3, 4], [0.0, 0.5, 1.0, 1.5, 2.0]),
    // Shell 1: c=(4,6,4,1,1) on (0.0, 0.5, 1.0, 1.5, 3.0) -> 206,644,838,400 states.
    build_shell([4, 6, 4, 1, 1], [0, 1, 2, 3, 5], [0.0, 0.5, 1.0, 1.5, 3.0]),
    // Shell 2: c=(6,6,2,1,1) on (0.0, 0.5, 1.0, 2.0, 3.0) -> 20,664,483,840 states.
    build_shell([6, 6, 2, 1, 1], [0, 1, 2, 4, 5], [0.0, 0.5, 1.0, 2.0, 3.0]),
];

const SHELL_OFFSETS: [u64; 3] = [
    0,
    PASCAL_SHELLS[0].num_states,
    PASCAL_SHELLS[0].num_states + PASCAL_SHELLS[1].num_states,
];

/// Compile-time proof that the 3 shells match exact multinomial counts and fit inside `2^40`.
const _: () = {
    assert!(PASCAL_SHELLS[0].num_states == 826_579_353_600);
    assert!(PASCAL_SHELLS[1].num_states == 206_644_838_400);
    assert!(PASCAL_SHELLS[2].num_states == 20_664_483_840);
    assert!(PascalShell16::TOTAL_STATES == 1_053_888_675_840);
    assert!(PascalShell16::TOTAL_STATES < (1u64 << 40));
};

#[inline]
fn rank_subset(
    active: &[usize],
    cls: &[u8; 16],
    target_cls: u8,
    k: usize,
    next_active: &mut [usize],
) -> u64 {
    let n = active.len();
    let mut rank = 0u64;
    let mut rem_k = k;
    let mut next_len = 0usize;
    for (pos, &coord) in active.iter().enumerate() {
        if cls[coord] == target_cls {
            rem_k -= 1;
        } else {
            if rem_k > 0 {
                rank += PASCAL[n - 1 - pos][rem_k - 1];
            }
            next_active[next_len] = coord;
            next_len += 1;
        }
    }
    rank
}

#[inline]
fn unrank_subset(
    active: &[usize],
    rank: u64,
    target_cls: u8,
    k: usize,
    cls: &mut [u8; 16],
    next_active: &mut [usize],
) {
    let n = active.len();
    let mut rem_rank = rank;
    let mut rem_k = k;
    let mut next_len = 0usize;
    for (pos, &coord) in active.iter().enumerate() {
        if rem_k > 0 {
            let choose_here = PASCAL[n - 1 - pos][rem_k - 1];
            if rem_rank < choose_here {
                cls[coord] = target_cls;
                rem_k -= 1;
                continue;
            }
            rem_rank -= choose_here;
        }
        next_active[next_len] = coord;
        next_len += 1;
    }
}

/// `E2M1`-exact 40-bit (`2.50 bpw`) 3-shell spherical vector quantizer over 16-weight blocks.
///
/// Packs any signed permutation from the 3-shell union (`1,053,888,675,840 < 2^40` codewords)
/// into the low 40 bits of a `u64` (5 bytes = `2.50 bpw`), unpacking directly to exact hardware
/// `E2M1` nibbles via Pascal combinadic unranking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PascalShell16 {
    /// 40-bit combinadic codeword index in `0..1_053_888_675_840` (`< 2^40`).
    pub code40: u64,
    /// Optimal non-negative block scale factor.
    pub scale: f32,
}

impl PascalShell16 {
    /// Exact signed codeword counts for Shells 0, 1, and 2.
    pub const SHELL_STATES: [u64; 3] = [
        PASCAL_SHELLS[0].num_states,
        PASCAL_SHELLS[1].num_states,
        PASCAL_SHELLS[2].num_states,
    ];

    /// Total codewords in the 3-shell disjoint union (`1,053,888,675,840 < 2^40`).
    pub const TOTAL_STATES: u64 =
        PASCAL_SHELLS[0].num_states + PASCAL_SHELLS[1].num_states + PASCAL_SHELLS[2].num_states;

    /// Number of payload bits per 16-weight block (`40` bits = `5` bytes = `2.50 bpw`).
    pub const CODE_BITS: u32 = 40;

    /// Quantize a 16-weight block to its exact globally nearest 40-bit shell codeword and scale.
    #[must_use]
    pub fn encode(w: &[f32; 16]) -> Self {
        let (code40, scale) = Self::quantize_block16_40bit(w);
        Self { code40, scale }
    }

    /// Dequantize this block to 16 `f32` values (`e2m1(nibble) * scale`).
    #[must_use]
    pub fn dequantize(&self) -> [f32; 16] {
        Self::dequantize_block16_40bit(self.code40, self.scale)
    }

    /// Unpack this block's 40-bit code directly to 16 exact hardware `E2M1` 4-bit nibbles.
    #[must_use]
    pub fn unpack_e2m1(&self) -> [u8; 16] {
        Self::unpack_block16_e2m1(self.code40)
    }

    /// Serialize `code40` to its exact 5-byte little-endian payload (`2.50 bpw`).
    #[must_use]
    pub const fn to_code_bytes(&self) -> [u8; 5] {
        let le = self.code40.to_le_bytes();
        [le[0], le[1], le[2], le[3], le[4]]
    }

    /// Exact `O(16 log 16)` Rearrangement-Inequality nearest-shell encoder returning `(code40, scale)`.
    ///
    /// Globally minimizes `||w - scale * q||_2^2` over all `1,053,888,675,840` signed codewords
    /// across the 3 `E2M1` shells and all `scale >= 0`. Non-finite entries are sanitized to `0.0`.
    #[must_use]
    pub fn quantize_block16_40bit(w: &[f32; 16]) -> (u64, f32) {
        let mut clean = [0.0f32; 16];
        let mut any_nonzero = false;
        for i in 0..16 {
            let v = w[i];
            if v.is_finite() && v != 0.0 {
                clean[i] = v;
                any_nonzero = true;
            }
        }
        if !any_nonzero {
            return (0, 0.0);
        }

        let mut order: [(f32, usize); 16] = std::array::from_fn(|i| (clean[i].abs(), i));
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut best_sh = 0usize;
        let mut best_score = -1.0f64;
        let mut best_dot = 0.0f64;
        for (sh, spec) in PASCAL_SHELLS.iter().enumerate() {
            let mut dot = 0.0f64;
            for (&(abs_v, _), &mag) in order.iter().zip(&spec.sorted_mags) {
                dot += f64::from(abs_v) * f64::from(mag);
            }
            let score = (dot * dot) / spec.norm_sq;
            if score > best_score {
                best_score = score;
                best_sh = sh;
                best_dot = dot;
            }
        }

        let spec = &PASCAL_SHELLS[best_sh];
        let scale = (best_dot / spec.norm_sq) as f32;

        let mut cls = [0u8; 16];
        for (&(_, idx), &c) in order.iter().zip(&spec.sorted_classes) {
            cls[idx] = c;
        }

        let mut sign_bits = 0u64;
        let mut nz_idx = 0u32;
        for (&c, &v) in cls.iter().zip(&clean) {
            if c != 0 {
                if v < 0.0 {
                    sign_bits |= 1u64 << nz_idx;
                }
                nz_idx += 1;
            }
        }

        let all_slots: [usize; 16] = std::array::from_fn(|i| i);
        let n1 = 16 - spec.counts[0];
        let n2 = n1 - spec.counts[1];
        let n3 = n2 - spec.counts[2];
        let mut buf1 = [0usize; 16];
        let mut buf2 = [0usize; 16];
        let mut buf3 = [0usize; 16];
        let mut buf4 = [0usize; 16];

        let r0 = rank_subset(&all_slots, &cls, 0, spec.counts[0], &mut buf1[..n1]);
        let r1 = rank_subset(&buf1[..n1], &cls, 1, spec.counts[1], &mut buf2[..n2]);
        let r2 = rank_subset(&buf2[..n2], &cls, 2, spec.counts[2], &mut buf3[..n3]);
        let r3 = rank_subset(
            &buf3[..n3],
            &cls,
            3,
            spec.counts[3],
            &mut buf4[..(n3 - spec.counts[3])],
        );

        let perm_idx = ((r0 * spec.m1 + r1) * spec.m2 + r2) * spec.m3 + r3;
        let local_idx = (perm_idx << spec.nz_count) | sign_bits;
        let code40 = SHELL_OFFSETS[best_sh] + local_idx;
        (code40, scale)
    }

    /// Exact Pascal combinadic unranker extracting 16 hardware-native `E2M1` 4-bit nibbles.
    ///
    /// Every returned nibble lies in `{0x0..=0x5, 0x9..=0xD}` (canonical `E2M1`, `-0.0` excluded).
    /// Out-of-range codes `>= TOTAL_STATES` fail safely to `[0u8; 16]`.
    #[must_use]
    pub fn unpack_block16_e2m1(code40: u64) -> [u8; 16] {
        if code40 >= Self::TOTAL_STATES {
            return [0u8; 16];
        }
        let (sh, local_idx) = if code40 < SHELL_OFFSETS[1] {
            (0usize, code40)
        } else if code40 < SHELL_OFFSETS[2] {
            (1usize, code40 - SHELL_OFFSETS[1])
        } else {
            (2usize, code40 - SHELL_OFFSETS[2])
        };

        let spec = &PASCAL_SHELLS[sh];
        let sign_mask = (1u64 << spec.nz_count) - 1;
        let sign_bits = local_idx & sign_mask;
        let perm_idx = local_idx >> spec.nz_count;

        let r3 = perm_idx % spec.m3;
        let rem = perm_idx / spec.m3;
        let r2 = rem % spec.m2;
        let rem = rem / spec.m2;
        let r1 = rem % spec.m1;
        let r0 = rem / spec.m1;

        let all_slots: [usize; 16] = std::array::from_fn(|i| i);
        let n1 = 16 - spec.counts[0];
        let n2 = n1 - spec.counts[1];
        let n3 = n2 - spec.counts[2];
        let n4 = n3 - spec.counts[3];
        let mut buf1 = [0usize; 16];
        let mut buf2 = [0usize; 16];
        let mut buf3 = [0usize; 16];
        let mut buf4 = [0usize; 16];
        let mut cls = [0u8; 16];

        unrank_subset(&all_slots, r0, 0, spec.counts[0], &mut cls, &mut buf1[..n1]);
        unrank_subset(
            &buf1[..n1],
            r1,
            1,
            spec.counts[1],
            &mut cls,
            &mut buf2[..n2],
        );
        unrank_subset(
            &buf2[..n2],
            r2,
            2,
            spec.counts[2],
            &mut cls,
            &mut buf3[..n3],
        );
        unrank_subset(
            &buf3[..n3],
            r3,
            3,
            spec.counts[3],
            &mut cls,
            &mut buf4[..n4],
        );
        for &coord in &buf4[..n4] {
            cls[coord] = 4;
        }

        let mut nibbles = [0u8; 16];
        let mut nz_idx = 0u32;
        for i in 0..16 {
            let c = usize::from(cls[i]);
            if c == 0 {
                nibbles[i] = 0x00;
            } else {
                let mag_nib = spec.e2m1_mags[c];
                let neg = ((sign_bits >> nz_idx) & 1) as u8;
                nibbles[i] = mag_nib | (neg << 3);
                nz_idx += 1;
            }
        }
        nibbles
    }

    /// Exact Pascal combinadic unranker dequantizing `(code40, scale)` to `[f32; 16]`.
    #[must_use]
    pub fn dequantize_block16_40bit(code40: u64, scale: f32) -> [f32; 16] {
        let nibbles = Self::unpack_block16_e2m1(code40);
        std::array::from_fn(|i| {
            let q = e2m1_to_f32(nibbles[i]);
            if q == 0.0 { 0.0 } else { q * scale }
        })
    }
}

// ============================================================================
// Codec 5: PascalShell16_24Bit (1.50 bpw Payload / 1.5625 bpw Per-128, 5-Shell E2M1)
// ============================================================================

struct Shell24Spec {
    counts: [usize; 3],
    e2m1_mags: [u8; 3],
    sorted_mags: [f32; 16],
    sorted_classes: [u8; 16],
    norm_sq: f64,
    nz_count: u32,
    m1: u32,
    num_states: u32,
}

const fn build_shell24(
    counts: [usize; 3],
    e2m1_mags: [u8; 3],
    level_vals: [f32; 3],
) -> Shell24Spec {
    let n1 = 16 - counts[0];
    let m0 = PASCAL[16][counts[0]] as u32;
    let m1 = PASCAL[n1][counts[1]] as u32;
    let nz_count = n1 as u32;
    let num_states = m0 * m1 * (1u32 << nz_count);

    let mut sorted_mags = [0.0f32; 16];
    let mut sorted_classes = [0u8; 16];
    let mut norm_sq = 0.0f64;
    let mut idx = 0usize;
    let mut cls = 0usize;
    while cls < 3 {
        let mut j = 0usize;
        while j < counts[cls] {
            sorted_mags[idx] = level_vals[cls];
            sorted_classes[idx] = cls as u8;
            norm_sq += (level_vals[cls] as f64) * (level_vals[cls] as f64);
            idx += 1;
            j += 1;
        }
        cls += 1;
    }

    Shell24Spec {
        counts,
        e2m1_mags,
        sorted_mags,
        sorted_classes,
        norm_sq,
        nz_count,
        m1,
        num_states,
    }
}

/// Five `E2M1`-exact spherical VQ shells whose disjoint union fits in 24 bits (`1.50 bpw`).
const PASCAL_SHELLS_24: [Shell24Spec; 5] = [
    // Shell 0: c=(10, 4, 2) on (0.0, 1.0, 2.0) -> 7,687,680 states.
    build_shell24([10, 4, 2], [0, 2, 4], [0.0, 1.0, 2.0]),
    // Shell 1: c=(7, 9, 0) on (0.0, 1.0) -> 5,857,280 states.
    build_shell24([7, 9, 0], [0, 2, 0], [0.0, 1.0, 0.0]),
    // Shell 2: c=(10, 5, 1) on (0.0, 1.0, 2.0) -> 3,075,072 states.
    build_shell24([10, 5, 1], [0, 2, 4], [0.0, 1.0, 2.0]),
    // Shell 3: c=(12, 3, 1) on (0.0, 1.5, 3.0) -> 116,480 states.
    build_shell24([12, 3, 1], [0, 3, 5], [0.0, 1.5, 3.0]),
    // Shell 4: c=(12, 4, 0) on (0.0, 0.5) -> 29,120 states.
    build_shell24([12, 4, 0], [0, 1, 0], [0.0, 0.5, 0.0]),
];

const SHELL24_OFFSETS: [u32; 5] = [
    0,
    PASCAL_SHELLS_24[0].num_states,
    PASCAL_SHELLS_24[0].num_states + PASCAL_SHELLS_24[1].num_states,
    PASCAL_SHELLS_24[0].num_states
        + PASCAL_SHELLS_24[1].num_states
        + PASCAL_SHELLS_24[2].num_states,
    PASCAL_SHELLS_24[0].num_states
        + PASCAL_SHELLS_24[1].num_states
        + PASCAL_SHELLS_24[2].num_states
        + PASCAL_SHELLS_24[3].num_states,
];

/// Compile-time proof that all 5 shells match exact multinomial counts, offsets, and fit in `2^24`.
const _: () = {
    assert!(PASCAL_SHELLS_24[0].num_states == 7_687_680);
    assert!(PASCAL_SHELLS_24[1].num_states == 5_857_280);
    assert!(PASCAL_SHELLS_24[2].num_states == 3_075_072);
    assert!(PASCAL_SHELLS_24[3].num_states == 116_480);
    assert!(PASCAL_SHELLS_24[4].num_states == 29_120);
    assert!(SHELL24_OFFSETS[0] == 0);
    assert!(SHELL24_OFFSETS[1] == 7_687_680);
    assert!(SHELL24_OFFSETS[2] == 13_544_960);
    assert!(SHELL24_OFFSETS[3] == 16_620_032);
    assert!(SHELL24_OFFSETS[4] == 16_736_512);
    assert!(PascalShell16_24Bit::TOTAL_STATES == 16_765_632);
    assert!(PascalShell16_24Bit::TOTAL_STATES < (1u32 << 24));
};

#[inline]
fn encode_block16_in_shell24(clean: &[f32; 16], order: &[(f32, usize); 16], sh: usize) -> u32 {
    let spec = &PASCAL_SHELLS_24[sh];
    let mut cls = [0u8; 16];
    for (&(_, idx), &c) in order.iter().zip(&spec.sorted_classes) {
        cls[idx] = c;
    }

    let mut sign_bits = 0u32;
    let mut nz_idx = 0u32;
    for (&c, &v) in cls.iter().zip(clean) {
        if c != 0 {
            if v < 0.0 {
                sign_bits |= 1u32 << nz_idx;
            }
            nz_idx += 1;
        }
    }

    let all_slots: [usize; 16] = std::array::from_fn(|i| i);
    let n1 = 16 - spec.counts[0];
    let n2 = n1 - spec.counts[1];
    let mut buf1 = [0usize; 16];
    let mut buf2 = [0usize; 16];

    let r0 = rank_subset(&all_slots, &cls, 0, spec.counts[0], &mut buf1[..n1]) as u32;
    let r1 = rank_subset(&buf1[..n1], &cls, 1, spec.counts[1], &mut buf2[..n2]) as u32;

    let perm_idx = r0 * spec.m1 + r1;
    let local_idx = (perm_idx << spec.nz_count) | sign_bits;
    SHELL24_OFFSETS[sh] + local_idx
}

/// `E2M1`-exact 24-bit (`1.50 bpw` payload / `1.5625 bpw` with per-128 scale) 5-shell spherical
/// vector quantizer over 16-weight blocks (and 8-block / 128-weight shared-scale groups).
///
/// Packs any signed permutation from the 5-shell disjoint union (`16,765,632 < 2^24` codewords)
/// into the low 24 bits of a `u32` (3 bytes = `1.50 bpw`), matching `pascal_shell16_24bit_gemv_bf16`
/// bit-for-bit using the same Pascal combinadic ranking and low-`nz`-bit sign convention as
/// [`PascalShell16`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PascalShell16_24Bit {
    /// 24-bit combinadic codeword index in `0..16_765_632` (`< 2^24`).
    pub code24: u32,
    /// Optimal non-negative scale factor.
    pub scale: f32,
}

impl PascalShell16_24Bit {
    /// Exact signed codeword counts for Shells 0..=4.
    pub const SHELL_STATES: [u32; 5] = [
        PASCAL_SHELLS_24[0].num_states,
        PASCAL_SHELLS_24[1].num_states,
        PASCAL_SHELLS_24[2].num_states,
        PASCAL_SHELLS_24[3].num_states,
        PASCAL_SHELLS_24[4].num_states,
    ];

    /// Cumulative disjoint-union start offsets for Shells 0..=4.
    pub const SHELL_OFFSETS: [u32; 5] = SHELL24_OFFSETS;

    /// Total codewords in the 5-shell disjoint union (`16,765,632 < 2^24`).
    pub const TOTAL_STATES: u32 = PASCAL_SHELLS_24[0].num_states
        + PASCAL_SHELLS_24[1].num_states
        + PASCAL_SHELLS_24[2].num_states
        + PASCAL_SHELLS_24[3].num_states
        + PASCAL_SHELLS_24[4].num_states;

    /// Number of payload bits per 16-weight block (`24` bits = `3` bytes = `1.50 bpw`).
    pub const CODE_BITS: u32 = 24;

    /// Quantize a 16-weight block to its exact globally nearest 24-bit shell codeword and scale.
    #[must_use]
    pub fn encode(w: &[f32; 16]) -> Self {
        let (code24, scale) = Self::quantize_block16_24bit(w);
        Self { code24, scale }
    }

    /// Dequantize this block to 16 `f32` values (`e2m1(nibble) * scale`).
    #[must_use]
    pub fn dequantize(&self) -> [f32; 16] {
        Self::dequantize_block16_24bit(self.code24, self.scale)
    }

    /// Unpack this block's 24-bit code directly to 16 exact hardware `E2M1` 4-bit nibbles.
    #[must_use]
    pub fn unpack_e2m1(&self) -> [u8; 16] {
        Self::unpack_block16_e2m1_24bit(self.code24)
    }

    /// Serialize `code24` to its exact 3-byte little-endian payload (`1.50 bpw`).
    #[must_use]
    pub const fn to_code_bytes(&self) -> [u8; 3] {
        let le = self.code24.to_le_bytes();
        [le[0], le[1], le[2]]
    }

    /// Exact `O(16 log 16)` Rearrangement-Inequality nearest-shell encoder returning `(code24, scale)`.
    ///
    /// Globally minimizes `||w - scale * q||_2^2` over all `16,765,632` signed codewords across
    /// the 5 `E2M1` shells and all `scale >= 0`. Non-finite entries are sanitized to `0.0`.
    #[must_use]
    pub fn quantize_block16_24bit(w: &[f32; 16]) -> (u32, f32) {
        let mut clean = [0.0f32; 16];
        let mut any_nonzero = false;
        for i in 0..16 {
            let v = w[i];
            if v.is_finite() && v != 0.0 {
                clean[i] = v;
                any_nonzero = true;
            }
        }
        if !any_nonzero {
            return (0, 0.0);
        }

        let mut order: [(f32, usize); 16] = std::array::from_fn(|i| (clean[i].abs(), i));
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut best_sh = 0usize;
        let mut best_score = -1.0f64;
        let mut best_dot = 0.0f64;
        for (sh, spec) in PASCAL_SHELLS_24.iter().enumerate() {
            let mut dot = 0.0f64;
            for (&(abs_v, _), &mag) in order.iter().zip(&spec.sorted_mags) {
                dot += f64::from(abs_v) * f64::from(mag);
            }
            let score = (dot * dot) / spec.norm_sq;
            if score > best_score {
                best_score = score;
                best_sh = sh;
                best_dot = dot;
            }
        }

        let scale = (best_dot / PASCAL_SHELLS_24[best_sh].norm_sq) as f32;
        let code24 = encode_block16_in_shell24(&clean, &order, best_sh);
        (code24, scale)
    }

    /// Exact Pascal combinadic unranker extracting 16 hardware-native `E2M1` 4-bit nibbles.
    ///
    /// Every returned nibble lies in `{0x0..=0x5, 0x9..=0xD}` (canonical `E2M1`, `-0.0` excluded).
    /// Out-of-range codes `>= TOTAL_STATES` fail safely to `[0u8; 16]`.
    #[must_use]
    pub fn unpack_block16_e2m1_24bit(code24: u32) -> [u8; 16] {
        if code24 >= Self::TOTAL_STATES {
            return [0u8; 16];
        }
        let (sh, local_idx) = if code24 < SHELL24_OFFSETS[1] {
            (0usize, code24)
        } else if code24 < SHELL24_OFFSETS[2] {
            (1usize, code24 - SHELL24_OFFSETS[1])
        } else if code24 < SHELL24_OFFSETS[3] {
            (2usize, code24 - SHELL24_OFFSETS[2])
        } else if code24 < SHELL24_OFFSETS[4] {
            (3usize, code24 - SHELL24_OFFSETS[3])
        } else {
            (4usize, code24 - SHELL24_OFFSETS[4])
        };

        let spec = &PASCAL_SHELLS_24[sh];
        let sign_mask = (1u32 << spec.nz_count) - 1;
        let sign_bits = local_idx & sign_mask;
        let perm_idx = local_idx >> spec.nz_count;

        let r1 = u64::from(perm_idx % spec.m1);
        let r0 = u64::from(perm_idx / spec.m1);

        let all_slots: [usize; 16] = std::array::from_fn(|i| i);
        let n1 = 16 - spec.counts[0];
        let n2 = n1 - spec.counts[1];
        let mut buf1 = [0usize; 16];
        let mut buf2 = [0usize; 16];
        let mut cls = [0u8; 16];

        unrank_subset(&all_slots, r0, 0, spec.counts[0], &mut cls, &mut buf1[..n1]);
        unrank_subset(
            &buf1[..n1],
            r1,
            1,
            spec.counts[1],
            &mut cls,
            &mut buf2[..n2],
        );
        for &coord in &buf2[..n2] {
            cls[coord] = 2;
        }

        let mut nibbles = [0u8; 16];
        let mut nz_idx = 0u32;
        for i in 0..16 {
            let c = usize::from(cls[i]);
            if c == 0 {
                nibbles[i] = 0x00;
            } else {
                let mag_nib = spec.e2m1_mags[c];
                let neg = ((sign_bits >> nz_idx) & 1) as u8;
                nibbles[i] = mag_nib | (neg << 3);
                nz_idx += 1;
            }
        }
        nibbles
    }

    /// Exact Pascal combinadic unranker dequantizing `(code24, scale)` to `[f32; 16]`.
    #[must_use]
    pub fn dequantize_block16_24bit(code24: u32, scale: f32) -> [f32; 16] {
        let nibbles = Self::unpack_block16_e2m1_24bit(code24);
        std::array::from_fn(|i| {
            let q = e2m1_to_f32(nibbles[i]);
            if q == 0.0 { 0.0 } else { q * scale }
        })
    }

    /// Quantize a 128-weight group (8 consecutive 16-weight sub-blocks) with a shared optimal
    /// scale `alpha` (`1.5625 bpw` with 8-bit group scale) via 3-iteration alternating
    /// shell/scale optimization.
    ///
    /// Because the 5 shells span distinct Euclidean radii (`||q||^2 in {1.0, 9.0, 12.0, 15.75}`),
    /// each 16-weight sub-block adapts its effective local magnitude under the single shared
    /// `alpha` without extra scale bits. Non-finite entries are sanitized to `0.0`.
    #[must_use]
    pub fn quantize_group128_24bit(w: &[f32; 128]) -> ([u32; 8], f32) {
        let mut clean = [[0.0f32; 16]; 8];
        let mut any_nonzero = false;
        for (b, block) in clean.iter_mut().enumerate() {
            let base = b * 16;
            for (dst, &v) in block.iter_mut().zip(&w[base..base + 16]) {
                if v.is_finite() && v != 0.0 {
                    *dst = v;
                    any_nonzero = true;
                }
            }
        }
        if !any_nonzero {
            return ([0u32; 8], 0.0);
        }

        let mut orders = [[(0.0f32, 0usize); 16]; 8];
        let mut dots = [[0.0f64; 5]; 8];
        let mut shells = [0usize; 8];
        let mut init_num = 0.0f64;
        let mut init_den = 0.0f64;

        for b in 0..8 {
            orders[b] = std::array::from_fn(|i| (clean[b][i].abs(), i));
            orders[b].sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut best_sh = 0usize;
            let mut best_score = -1.0f64;
            for (sh, spec) in PASCAL_SHELLS_24.iter().enumerate() {
                let mut dot = 0.0f64;
                for (&(abs_v, _), &mag) in orders[b].iter().zip(&spec.sorted_mags) {
                    dot += f64::from(abs_v) * f64::from(mag);
                }
                dots[b][sh] = dot;
                let score = (dot * dot) / spec.norm_sq;
                if score > best_score {
                    best_score = score;
                    best_sh = sh;
                }
            }
            shells[b] = best_sh;
            init_num += dots[b][best_sh];
            init_den += PASCAL_SHELLS_24[best_sh].norm_sq;
        }

        let mut alpha = init_num / init_den;
        for _ in 0..3 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for b in 0..8 {
                let mut best_sh = 0usize;
                let mut best_obj = f64::NEG_INFINITY;
                for (sh, spec) in PASCAL_SHELLS_24.iter().enumerate() {
                    let obj = 2.0 * dots[b][sh] - alpha * spec.norm_sq;
                    if obj > best_obj {
                        best_obj = obj;
                        best_sh = sh;
                    }
                }
                shells[b] = best_sh;
                num += dots[b][best_sh];
                den += PASCAL_SHELLS_24[best_sh].norm_sq;
            }
            alpha = num / den;
        }

        let codes: [u32; 8] =
            std::array::from_fn(|b| encode_block16_in_shell24(&clean[b], &orders[b], shells[b]));
        (codes, alpha as f32)
    }

    /// Dequantize a 128-weight group encoded by [`Self::quantize_group128_24bit`] back to `[f32; 128]`.
    #[must_use]
    pub fn dequantize_group128_24bit(codes: &[u32; 8], scale: f32) -> [f32; 128] {
        let mut out = [0.0f32; 128];
        for (b, &code24) in codes.iter().enumerate() {
            let blk = Self::dequantize_block16_24bit(code24, scale);
            out[b * 16..(b + 1) * 16].copy_from_slice(&blk);
        }
        out
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<ProofCodecError>();
    assert_send_sync::<VoronoiProgressiveBf16Matrix>();
    assert_send_sync::<DyadicSeriesBf16Matrix>();
    assert_send_sync::<DyadicSeriesGpuTileLayout>();
    assert_send_sync::<ModularVariantDelta>();
    assert_send_sync::<PascalShell16>();
    assert_send_sync::<PascalShell16_24Bit>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;
    use crate::tans_bf16::TansBf16Matrix;

    fn next_unit(rng: &mut SplitMix64) -> f64 {
        ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn make_gaussian_bf16(seed: u64, len: usize, std_dev: f64) -> Vec<u16> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| f32_to_bf16_rne((rng.next_normal_f64() * std_dev) as f32))
            .collect()
    }

    // ------------------------------------------------------------------------
    // Tests for Codec 1: VoronoiProgressiveBf16Matrix
    // ------------------------------------------------------------------------

    #[test]
    fn voronoi_exhaustive_65536_bf16_patterns_and_random_access_row_parity() {
        let all_bits: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let mat = VoronoiProgressiveBf16Matrix::encode_bf16(&all_bits, 256, 256)
            .expect("encode exhaustive 65536 BF16 matrix");
        let full = mat.decode_bf16().expect("decode full matrix");
        assert_eq!(full, all_bits, "must recover all 65,536 BF16 bits exactly");

        // Verify O(1) random-access `decode_row` on every row (including NaN/Inf/subnormal rows).
        for row in [0usize, 1, 127, 128, 254, 255] {
            let got = mat.decode_row(row).expect("decode_row");
            let want = &all_bits[row * 256..(row + 1) * 256];
            assert_eq!(got, want, "decode_row mismatch on row {row}");
        }
        assert!(matches!(
            mat.decode_row(256),
            Err(ProofCodecError::RowOutOfBounds {
                row: 256,
                rows: 256
            })
        ));
    }

    #[test]
    fn voronoi_gaussian_plane1_beats_7p0_bpw_with_zero_bit_diffs() {
        let rows = 512;
        let cols = 1024;
        let bits = make_gaussian_bf16(0x7050_A011_0001, rows * cols, 0.02);
        let mat = VoronoiProgressiveBf16Matrix::encode_bf16(&bits, rows, cols)
            .expect("encode Gaussian Voronoi matrix");

        let p0 = mat.plane0_bpw();
        let p1 = mat.plane1_bpw();
        let total = mat.total_bpw();

        assert!(
            (p0 - 4.5).abs() < 0.01,
            "expected Plane 0 ~ 4.5 bpw, got {p0:.4}"
        );
        assert!(
            p1 < 7.0,
            "expected zero-tANS Voronoi Plane 1 < 7.0 bpw, got {p1:.4} (total={total:.4})"
        );
        assert!(
            total < 11.5,
            "expected total < 11.5 bpw, got {total:.4} (p0={p0:.4}, p1={p1:.4})"
        );

        let recon = mat.decode_bf16().expect("decode Gaussian Voronoi matrix");
        assert_eq!(recon, bits);

        // Spot-check random-access rows out of order.
        for row in [511usize, 0, 257, 13] {
            let got = mat.decode_row(row).expect("decode random-access row");
            assert_eq!(got, &bits[row * cols..(row + 1) * cols]);
        }
    }

    // ------------------------------------------------------------------------
    // Tests for Codec 2: DyadicSeriesBf16Matrix
    // ------------------------------------------------------------------------

    #[test]
    fn dyadic_series_exhaustive_65536_exactness_and_special_values() {
        let all_bits: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let mat = DyadicSeriesBf16Matrix::encode_bf16(&all_bits, 256, 256)
            .expect("encode exhaustive 65536 dyadic matrix");
        let exact = mat.reconstruct_exact();
        assert_eq!(
            exact, all_bits,
            "Stage 2 must be bit-exact over all 65,536 patterns"
        );

        // Verify Stage 0 and Stage 1 preserve ±0.0, ±Inf, and qNaN cleanly.
        let s0 = mat.reconstruct_stage0();
        let s1 = mat.reconstruct_stage1();
        for &pat in &[0x0000u16, 0x8000, 0x7F80, 0xFF80, 0x7FC0] {
            let idx = usize::from(pat);
            assert_eq!(s0[idx], pat, "Stage 0 altered special BF16 0x{pat:04X}");
            assert_eq!(s1[idx], pat, "Stage 1 altered special BF16 0x{pat:04X}");
        }
    }

    #[test]
    fn dyadic_series_geometric_contraction_and_zero_overhead_vs_tans_bf16() {
        let rows = 512;
        let cols = 512;
        let bits = make_gaussian_bf16(0xD1AD_1C00_0002, rows * cols, 0.02);

        let dyadic = DyadicSeriesBf16Matrix::encode_bf16(&bits, rows, cols)
            .expect("encode Gaussian dyadic matrix");
        let tans = TansBf16Matrix::compress_bf16_bits(&bits, rows, cols)
            .expect("encode baseline TansBf16Matrix");

        let s0 = dyadic.reconstruct_stage0();
        let s1 = dyadic.reconstruct_stage1();
        let exact = dyadic.reconstruct_exact();
        assert_eq!(exact, bits);

        let mut sse0 = 0.0_f64;
        let mut sse1 = 0.0_f64;
        let mut sse_exact = 0.0_f64;
        for i in 0..bits.len() {
            let orig = f64::from(bf16_bits_to_f32(bits[i]));
            let d0 = orig - f64::from(bf16_bits_to_f32(s0[i]));
            let d1 = orig - f64::from(bf16_bits_to_f32(s1[i]));
            let d2 = orig - f64::from(bf16_bits_to_f32(exact[i]));
            sse0 += d0 * d0;
            sse1 += d1 * d1;
            sse_exact += d2 * d2;
        }
        let err0 = sse0.sqrt();
        let err1 = sse1.sqrt();
        let ratio = err1 / err0;
        assert!(
            ratio <= 0.28,
            "expected geometric contraction err_stage1/err_stage0 <= 0.28, got {ratio:.4}"
        );
        assert_eq!(sse_exact, 0.0, "exact stage must have 0.0 error");

        // Verify progressive bpw increments (+2.00 for Stage 1, +3.00 for Stage 2).
        let b0 = dyadic.stage0_bpw();
        let b1 = dyadic.stage1_cum_bpw();
        let b2 = dyadic.total_bpw();
        assert!(
            (b1 - b0 - 2.0).abs() < 1e-3,
            "Stage 1 should add 2.00 bpw: {b0:.4} -> {b1:.4}"
        );
        assert!(
            (b2 - b1 - 3.0).abs() < 1e-3,
            "Stage 2 should add 3.00 bpw: {b1:.4} -> {b2:.4}"
        );

        let tans_bpw = tans.bits_per_weight();
        let overhead = b2 - tans_bpw;
        assert!(
            overhead <= 0.15,
            "expected DyadicSeries total_bpw ({b2:.4}) within +0.15 bpw of TansBf16Matrix ({tans_bpw:.4}), diff={overhead:+.4}"
        );
    }

    // ------------------------------------------------------------------------
    // Tests for Codec 3: ModularVariantDelta
    // ------------------------------------------------------------------------

    #[test]
    fn ord_unord_bijections_are_exhaustive_and_order_preserving() {
        // u4: all 16 patterns.
        let mut seen4 = [false; 16];
        for n in 0u8..16 {
            let o = ord_u4(n);
            assert!(o < 16);
            assert_eq!(unord_u4(o), n, "ord_u4 roundtrip failed for 0x{n:X}");
            assert!(!seen4[usize::from(o)], "duplicate ord_u4 for 0x{n:X}");
            seen4[usize::from(o)] = true;
        }
        assert!(ord_u4(0xF) < ord_u4(0x9)); // -6.0 < -0.5
        assert!(ord_u4(0x8) < ord_u4(0x0)); // -0.0 < +0.0
        assert!(ord_u4(0x0) < ord_u4(0x7)); // +0.0 < +6.0

        // u8: all 256 patterns.
        let mut seen8 = [false; 256];
        for b in 0u16..=255 {
            let byte = b as u8;
            let o = ord_u8(byte);
            assert_eq!(
                unord_u8(o),
                byte,
                "ord_u8 roundtrip failed for 0x{byte:02X}"
            );
            assert!(!seen8[usize::from(o)], "duplicate ord_u8 for 0x{byte:02X}");
            seen8[usize::from(o)] = true;
        }
        assert!(ord_u8(0xFE) < ord_u8(0x80)); // -448.0 < -0.0
        assert!(ord_u8(0x80) < ord_u8(0x00)); // -0.0 < +0.0
        assert!(ord_u8(0x00) < ord_u8(0x7E)); // +0.0 < +448.0

        // bf16: all 65,536 patterns.
        let mut seen16 = vec![false; 65_536];
        for raw in 0u32..=65_535 {
            let bits = raw as u16;
            let o = ord_bf16(bits);
            assert_eq!(
                unord_bf16(o),
                bits,
                "ord_bf16 roundtrip failed for 0x{bits:04X}"
            );
            assert!(
                !seen16[usize::from(o)],
                "duplicate ord_bf16 for 0x{bits:04X}"
            );
            seen16[usize::from(o)] = true;
        }
        assert!(ord_bf16(0xFF80) < ord_bf16(0xBF80)); // -Inf < -1.0
        assert!(ord_bf16(0x8000) < ord_bf16(0x0000)); // -0.0 < +0.0
        assert!(ord_bf16(0x3F80) < ord_bf16(0x7F80)); // +1.0 < +Inf
    }

    #[test]
    fn modular_variant_delta_zero_bit_error_and_compression_targets() {
        let mut rng = SplitMix64::new(0xDE17_A000_0001);

        // 1) 94%-matching NVFP4 (u4) variant pair (262,144 weights = 131,072 packed bytes).
        let packed_len = 131_072;
        let mut base_u4 = Vec::with_capacity(packed_len);
        let mut target_u4 = Vec::with_capacity(packed_len);
        for _ in 0..packed_len {
            let mut b_nibs = [0u8; 2];
            let mut t_nibs = [0u8; 2];
            for slot in 0..2 {
                let nib = f32_to_canonical_e2m1_rn((rng.next_normal_f64() * 1.5) as f32);
                b_nibs[slot] = nib;
                let u = next_unit(&mut rng);
                t_nibs[slot] = if u < 0.94 {
                    nib
                } else {
                    let step: u8 = if u < 0.97 { 1 } else { 15 }; // +1 or -1 mod 16
                    unord_u4(ord_u4(nib).wrapping_add(step) & 0x0F)
                };
            }
            base_u4.push(b_nibs[0] | (b_nibs[1] << 4));
            target_u4.push(t_nibs[0] | (t_nibs[1] << 4));
        }
        let delta_u4 = encode_variant_delta_u4(&base_u4, &target_u4).expect("encode u4 delta");
        let recon_u4 = decode_variant_delta_u4(&base_u4, &delta_u4).expect("decode u4 delta");
        assert_eq!(recon_u4, target_u4, "u4 delta must be bit-exact");
        let bpw_u4 = delta_u4.bits_per_weight();
        assert!(
            bpw_u4 < 1.0,
            "expected 94%-matching NVFP4 delta < 1.0 bpw, got {bpw_u4:.4}"
        );

        // 2) FP8 (u8) variant pair including wrap-around & NaN edge bytes.
        let fp8_len = 65_536;
        let mut base_u8 = Vec::with_capacity(fp8_len);
        let mut target_u8 = Vec::with_capacity(fp8_len);
        for i in 0..fp8_len {
            let b = (i & 0xFF) as u8;
            let u = next_unit(&mut rng);
            let t = if u < 0.85 {
                b
            } else {
                let step: u8 = if u < 0.925 { 1 } else { 255 };
                unord_u8(ord_u8(b).wrapping_add(step))
            };
            base_u8.push(b);
            target_u8.push(t);
        }
        let delta_u8 = encode_variant_delta_u8(&base_u8, &target_u8).expect("encode u8 delta");
        let recon_u8 = decode_variant_delta_u8(&base_u8, &delta_u8).expect("decode u8 delta");
        assert_eq!(recon_u8, target_u8, "u8 delta must be bit-exact");
        assert!(delta_u8.bits_per_weight() < 2.0);

        // 3) 60%-matching BF16 variant pair (262,144 weights) with small fine-tune ULP shifts.
        let bf16_len = 262_144;
        let base_bf16 = make_gaussian_bf16(0xDE17_BF16_0001, bf16_len, 0.02);
        let mut target_bf16 = Vec::with_capacity(bf16_len);
        for &b in &base_bf16 {
            let u = next_unit(&mut rng);
            if u < 0.60 {
                target_bf16.push(b);
            } else {
                // Fine-tuning perturbation of ±1..±4 BF16 ULPs around base.
                let step = (rng.next_normal_f64() * 1.8).round().clamp(-8.0, 8.0) as i16;
                let step = if step == 0 { 1 } else { step };
                target_bf16.push(unord_bf16(ord_bf16(b).wrapping_add(step as u16)));
            }
        }
        let delta_bf16 =
            encode_variant_delta_bf16(&base_bf16, &target_bf16).expect("encode bf16 delta");
        let recon_bf16 =
            decode_variant_delta_bf16(&base_bf16, &delta_bf16).expect("decode bf16 delta");
        assert_eq!(recon_bf16, target_bf16, "bf16 delta must be bit-exact");
        let bpw_bf16 = delta_bf16.bits_per_weight();
        assert!(
            bpw_bf16 < 3.5,
            "expected 60%-matching BF16 delta < 3.5 bpw, got {bpw_bf16:.4}"
        );

        // Verify cross-kind rejection.
        assert!(matches!(
            decode_variant_delta_u8(&base_u8, &delta_u4),
            Err(ProofCodecError::CorruptData(_))
        ));
    }

    // ------------------------------------------------------------------------
    // Tests for Codec 4: PascalShell16
    // ------------------------------------------------------------------------

    #[test]
    fn pascal_shell16_exact_rank_unrank_all_3_shells_and_e2m1_levels() {
        // Test boundary codes (first, middle, last) of every shell plus random codes.
        let mut rng = SplitMix64::new(0xFA5C_A116_0001);
        for sh in 0..3 {
            let off = SHELL_OFFSETS[sh];
            let n = PascalShell16::SHELL_STATES[sh];
            let spec = &PASCAL_SHELLS[sh];
            let mut probe_codes = vec![off, off + 1, off + n / 2, off + n - 1];
            for _ in 0..256 {
                probe_codes.push(off + (rng.next_u64() % n));
            }
            for &code in &probe_codes {
                assert!(code < (1u64 << 40), "code {code} must fit in 40 bits");
                let nibs = PascalShell16::unpack_block16_e2m1(code);
                let mut counts = [0usize; 5];
                for &nib in &nibs {
                    assert_ne!(nib, 0x08, "canonical E2M1 excludes -0.0 (0x8)");
                    assert!(nib < 16, "nibble out of 4-bit range");
                    let mag = nib & 0x07;
                    let cls = spec
                        .e2m1_mags
                        .iter()
                        .position(|&m| m == mag)
                        .expect("unpacked nibble must belong to shell's E2M1 levels");
                    counts[cls] += 1;
                }
                assert_eq!(counts, spec.counts, "shell {sh} count histogram mismatch");

                // Re-quantizing an exact shell vector must recover the exact same code and unit scale!
                let deq = PascalShell16::dequantize_block16_40bit(code, 1.0);
                let (re_code, re_scale) = PascalShell16::quantize_block16_40bit(&deq);
                assert_eq!(
                    re_code, code,
                    "rank/unrank roundtrip failed for shell {sh} code {code}"
                );
                assert!(
                    (re_scale - 1.0).abs() < 1e-6,
                    "expected unit scale on exact codeword, got {re_scale}"
                );
            }
        }
    }

    #[test]
    fn pascal_shell16_gaussian_sqnr_exceeds_13p4_db() {
        let mut rng = SplitMix64::new(0xFA5C_A116_5002);
        let num_blocks = 8_192;
        let mut signal_energy = 0.0_f64;
        let mut noise_energy = 0.0_f64;
        let mut shell_hits = [0usize; 3];

        for _ in 0..num_blocks {
            let block: [f32; 16] = std::array::from_fn(|_| rng.next_normal_f64() as f32);
            let (code40, scale) = PascalShell16::quantize_block16_40bit(&block);
            assert!(code40 < PascalShell16::TOTAL_STATES);
            if code40 < SHELL_OFFSETS[1] {
                shell_hits[0] += 1;
            } else if code40 < SHELL_OFFSETS[2] {
                shell_hits[1] += 1;
            } else {
                shell_hits[2] += 1;
            }
            let recon = PascalShell16::dequantize_block16_40bit(code40, scale);
            for i in 0..16 {
                let x = f64::from(block[i]);
                let e = x - f64::from(recon[i]);
                signal_energy += x * x;
                noise_energy += e * e;
            }
        }

        let sqnr_db = 10.0 * (signal_energy / noise_energy).log10();
        assert!(
            sqnr_db >= 13.4,
            "expected PascalShell16 Gaussian SQNR >= 13.4 dB, got {sqnr_db:.3} dB (shell_hits={shell_hits:?})"
        );
        // Verify all 3 shells actively contribute on Gaussian blocks.
        assert!(shell_hits[0] > 0 && shell_hits[1] > 0 && shell_hits[2] > 0);
    }

    #[test]
    fn edge_cases_and_fail_closed_validation() {
        // 1) Voronoi invalid dims, all-zero matrix, and corrupt row offsets.
        assert!(matches!(
            VoronoiProgressiveBf16Matrix::encode_bf16(&[], 0, 16),
            Err(ProofCodecError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            VoronoiProgressiveBf16Matrix::encode_bf16(&[0u16; 8], 1, 8),
            Err(ProofCodecError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            VoronoiProgressiveBf16Matrix::encode_bf16(&[0u16; 15], 1, 16),
            Err(ProofCodecError::LengthMismatch { .. })
        ));
        let zeros = [0x0000u16, 0x8000, 0x0000, 0x8000].repeat(8);
        let zmat = VoronoiProgressiveBf16Matrix::encode_bf16(&zeros, 2, 16).expect("encode zeros");
        assert_eq!(zmat.decode_bf16().expect("decode zeros"), zeros);
        let mut bad_voronoi = zmat.clone();
        bad_voronoi.row_offsets[0] = 1;
        assert!(matches!(
            bad_voronoi.decode_row(0),
            Err(ProofCodecError::CorruptData(_))
        ));

        // 2) DyadicSeries odd non-multiple-of-8/32 dimensions (7 x 13 = 91) exercise pack remainders.
        let odd_bits = make_gaussian_bf16(0x0DD7_0013, 7 * 13, 0.05);
        let odd_dyadic =
            DyadicSeriesBf16Matrix::encode_bf16(&odd_bits, 7, 13).expect("encode 7x13 dyadic");
        assert_eq!(odd_dyadic.rows(), 7);
        assert_eq!(odd_dyadic.cols(), 13);
        assert_eq!(odd_dyadic.reconstruct_exact(), odd_bits);
        assert!(matches!(
            DyadicSeriesBf16Matrix::encode_bf16(&[], 0, 1),
            Err(ProofCodecError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            DyadicSeriesBf16Matrix::encode_bf16(&[0u16; 3], 2, 2),
            Err(ProofCodecError::LengthMismatch { .. })
        ));

        // 3) ModularVariantDelta empty slices, length mismatches, and exhaustive all-65536 BF16 delta.
        let empty_u4 = encode_variant_delta_u4(&[], &[]).expect("empty u4");
        assert_eq!(
            decode_variant_delta_u4(&[], &empty_u4).expect("dec empty u4"),
            Vec::<u8>::new()
        );
        assert_eq!(empty_u4.bits_per_weight(), 0.0);
        let empty_u8 = encode_variant_delta_u8(&[], &[]).expect("empty u8");
        assert_eq!(
            decode_variant_delta_u8(&[], &empty_u8).expect("dec empty u8"),
            Vec::<u8>::new()
        );
        let empty_bf16 = encode_variant_delta_bf16(&[], &[]).expect("empty bf16");
        assert_eq!(
            decode_variant_delta_bf16(&[], &empty_bf16).expect("dec empty bf16"),
            Vec::<u16>::new()
        );
        assert!(matches!(
            encode_variant_delta_u4(&[0u8; 2], &[0u8; 3]),
            Err(ProofCodecError::LengthMismatch { .. })
        ));
        let all_bf16: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let rev_bf16: Vec<u16> = all_bf16.iter().copied().rev().collect();
        let full_delta =
            encode_variant_delta_bf16(&all_bf16, &rev_bf16).expect("encode exhaustive bf16 delta");
        assert_eq!(
            decode_variant_delta_bf16(&all_bf16, &full_delta)
                .expect("decode exhaustive bf16 delta"),
            rev_bf16
        );

        // 4) PascalShell16 all-zero, non-finite, struct methods, 5-byte packing, and OOB code safety.
        let zero_block = PascalShell16::encode(&[0.0f32; 16]);
        assert_eq!(zero_block.scale, 0.0);
        assert_eq!(zero_block.dequantize(), [0.0f32; 16]);
        let nan_block = PascalShell16::encode(&[f32::NAN; 16]);
        assert_eq!(nan_block.dequantize(), [0.0f32; 16]);
        assert_eq!(
            PascalShell16::unpack_block16_e2m1(PascalShell16::TOTAL_STATES),
            [0u8; 16]
        );
        let sample: [f32; 16] = std::array::from_fn(|i| (i as f32 - 7.5) * 0.2);
        let blk = PascalShell16::encode(&sample);
        let bytes5 = blk.to_code_bytes();
        let rebuilt = u64::from_le_bytes([
            bytes5[0], bytes5[1], bytes5[2], bytes5[3], bytes5[4], 0, 0, 0,
        ]);
        assert_eq!(rebuilt, blk.code40);
        assert_eq!(
            blk.unpack_e2m1(),
            PascalShell16::unpack_block16_e2m1(blk.code40)
        );
        assert_eq!(
            blk.dequantize(),
            PascalShell16::dequantize_block16_40bit(blk.code40, blk.scale)
        );
    }

    // ------------------------------------------------------------------------
    // Tests for DyadicSeriesGpuTileLayout + Codec 5: PascalShell16_24Bit
    // ------------------------------------------------------------------------

    #[test]
    fn reconstruct_exact_from_gpu_layout_all_65536_and_tail_shapes() {
        // 1) Exhaustive all 65,536 BF16 bit patterns (256 x 256).
        let all_bits: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let mat = DyadicSeriesBf16Matrix::encode_bf16(&all_bits, 256, 256)
            .expect("encode exhaustive 65536 dyadic matrix");
        let gpu = mat
            .to_gpu_tile_layout()
            .expect("export 256x256 GPU tile layout");

        let exact = DyadicSeriesBf16Matrix::reconstruct_exact_from_gpu_layout(&gpu)
            .expect("reconstruct_exact from GPU tile layout");
        assert_eq!(
            exact, all_bits,
            "GPU tile layout must recover all 65,536 BF16 bit patterns with 0 differing bits"
        );
        assert_eq!(
            gpu.reconstruct_stage0().expect("stage0 from GPU layout"),
            mat.reconstruct_stage0(),
            "GPU layout Stage 0 must match DyadicSeriesBf16Matrix bit-for-bit"
        );
        assert_eq!(
            gpu.reconstruct_stage1().expect("stage1 from GPU layout"),
            mat.reconstruct_stage1(),
            "GPU layout Stage 1 must match DyadicSeriesBf16Matrix bit-for-bit"
        );

        // 2) Exercise tail row-tile (r_len < 4), multi-K-tile (K > 2048), and tail_steps (K % 256 != 0).
        let rows = 7;
        let cols = 2112; // 2048 + 64 -> num_k_tiles=2, tail_steps=2, r_len=3 on final row-tile
        let tail_bits = make_gaussian_bf16(0xD1AD_9F00_0007, rows * cols, 0.03);
        let tail_mat = DyadicSeriesBf16Matrix::encode_bf16(&tail_bits, rows, cols)
            .expect("encode 7x2112 dyadic matrix");
        let tail_gpu = tail_mat
            .to_gpu_tile_layout()
            .expect("export 7x2112 GPU tile layout");
        assert_eq!(
            tail_gpu.reconstruct_exact().expect("reconstruct 7x2112"),
            tail_bits
        );
        assert!((tail_gpu.stage1_cum_bpw() - tail_gpu.stage0_bpw() - 2.0).abs() < 1e-3);
        assert!((tail_gpu.total_bpw() - tail_gpu.stage1_cum_bpw() - 3.0).abs() < 1e-3);

        // 2b) Realistic 256x2048 Gaussian matrix (full K=2048 warp tiles) verifies Stage-0 < 6.0 bpw.
        let g_bits = make_gaussian_bf16(0xD1AD_9F00_2048, 256 * 2048, 0.02);
        let g_mat = DyadicSeriesBf16Matrix::encode_bf16(&g_bits, 256, 2048)
            .expect("encode 256x2048 Gaussian dyadic matrix");
        let g_gpu = g_mat
            .to_gpu_tile_layout()
            .expect("export 256x2048 GPU tile layout");
        assert_eq!(
            g_gpu.reconstruct_exact().expect("reconstruct 256x2048"),
            g_bits
        );
        assert!(
            g_gpu.stage0_bpw() < 6.0,
            "expected 256x2048 GPU Stage-0 < 6.0 bpw, got {:.4}",
            g_gpu.stage0_bpw()
        );

        // 3) Fail-closed on cols % 32 != 0 and corrupted buffers.
        let bad_cols_mat = DyadicSeriesBf16Matrix::encode_bf16(&[0u16; 16], 1, 16)
            .expect("encode 1x16 host dyadic matrix");
        assert!(matches!(
            bad_cols_mat.to_gpu_tile_layout(),
            Err(ProofCodecError::InvalidDimensions { .. })
        ));
        let mut bad_gpu = gpu.clone();
        bad_gpu.sm0_packed.pop();
        assert!(matches!(
            bad_gpu.reconstruct_exact(),
            Err(ProofCodecError::LengthMismatch {
                field: "sm0_packed",
                ..
            })
        ));
    }

    #[test]
    fn pascal_shell16_24bit_exact_rank_unrank_all_5_shells_and_e2m1_levels() {
        let mut rng = SplitMix64::new(0xFA5C_2416_0001);
        for (sh, spec) in PASCAL_SHELLS_24.iter().enumerate() {
            let off = PascalShell16_24Bit::SHELL_OFFSETS[sh];
            let n = PascalShell16_24Bit::SHELL_STATES[sh];
            let mut probe_codes = vec![off, off + 1, off + n / 2, off + n - 1];
            for _ in 0..256 {
                probe_codes.push(off + ((rng.next_u64() as u32) % n));
            }
            for &code in &probe_codes {
                assert!(code < (1u32 << 24), "code {code} must fit in 24 bits");
                let nibs = PascalShell16_24Bit::unpack_block16_e2m1_24bit(code);
                let mut counts = [0usize; 3];
                for &nib in &nibs {
                    assert_ne!(nib, 0x08, "canonical E2M1 excludes -0.0 (0x8)");
                    assert!(nib < 16, "nibble out of 4-bit range");
                    let mag = nib & 0x07;
                    let cls = (0..3)
                        .find(|&c| spec.counts[c] > 0 && spec.e2m1_mags[c] == mag)
                        .expect("unpacked nibble must belong to shell's E2M1 levels");
                    counts[cls] += 1;
                }
                assert_eq!(counts, spec.counts, "shell {sh} count histogram mismatch");

                let deq = PascalShell16_24Bit::dequantize_block16_24bit(code, 1.0);
                let (re_code, re_scale) = PascalShell16_24Bit::quantize_block16_24bit(&deq);
                assert_eq!(
                    re_code, code,
                    "rank/unrank roundtrip failed for 24-bit shell {sh} code {code}"
                );
                assert!(
                    (re_scale - 1.0).abs() < 1e-6,
                    "expected unit scale on exact 24-bit codeword, got {re_scale}"
                );
            }
        }

        // Edge cases: all-zero, non-finite, 3-byte packing, OOB safety.
        assert_eq!(PascalShell16_24Bit::encode(&[0.0f32; 16]).scale, 0.0);
        assert_eq!(
            PascalShell16_24Bit::encode(&[f32::NAN; 16]).dequantize(),
            [0.0f32; 16]
        );
        assert_eq!(
            PascalShell16_24Bit::unpack_block16_e2m1_24bit(PascalShell16_24Bit::TOTAL_STATES),
            [0u8; 16]
        );
        let sample: [f32; 16] = std::array::from_fn(|i| (i as f32 - 7.5) * 0.25);
        let blk = PascalShell16_24Bit::encode(&sample);
        let bytes3 = blk.to_code_bytes();
        let rebuilt = u32::from_le_bytes([bytes3[0], bytes3[1], bytes3[2], 0]);
        assert_eq!(rebuilt, blk.code24);
        assert_eq!(
            blk.unpack_e2m1(),
            PascalShell16_24Bit::unpack_block16_e2m1_24bit(blk.code24)
        );
        assert_eq!(
            blk.dequantize(),
            PascalShell16_24Bit::dequantize_block16_24bit(blk.code24, blk.scale)
        );
    }

    #[test]
    fn pascal_shell16_24bit_gaussian_group128_sqnr_exceeds_7p45_db() {
        let mut rng = SplitMix64::new(0xFA5C_2416_5002);
        let num_groups = 2_048;
        let mut signal_energy = 0.0_f64;
        let mut noise_energy = 0.0_f64;
        let mut shell_hits = [0usize; 5];

        for _ in 0..num_groups {
            let group: [f32; 128] = std::array::from_fn(|_| rng.next_normal_f64() as f32);
            let (codes, scale) = PascalShell16_24Bit::quantize_group128_24bit(&group);
            for &code24 in &codes {
                assert!(code24 < PascalShell16_24Bit::TOTAL_STATES);
                let sh = if code24 < SHELL24_OFFSETS[1] {
                    0
                } else if code24 < SHELL24_OFFSETS[2] {
                    1
                } else if code24 < SHELL24_OFFSETS[3] {
                    2
                } else if code24 < SHELL24_OFFSETS[4] {
                    3
                } else {
                    4
                };
                shell_hits[sh] += 1;
            }
            let recon = PascalShell16_24Bit::dequantize_group128_24bit(&codes, scale);
            for i in 0..128 {
                let x = f64::from(group[i]);
                let e = x - f64::from(recon[i]);
                signal_energy += x * x;
                noise_energy += e * e;
            }
        }

        let sqnr_db = 10.0 * (signal_energy / noise_energy).log10();
        assert!(
            sqnr_db >= 7.45,
            "expected PascalShell16_24Bit Gaussian group-128 SQNR >= 7.45 dB, got {sqnr_db:.3} dB (shell_hits={shell_hits:?})"
        );
        // Verify all 5 shells actively contribute on Gaussian group-128 weights.
        for (sh, &hits) in shell_hits.iter().enumerate() {
            assert!(
                hits > 0,
                "expected shell {sh} to contribute on Gaussian group-128 blocks (hits={shell_hits:?})"
            );
        }

        // Verify all-zero and single-block-nonzero group-128 edge cases.
        let (z_codes, z_scale) = PascalShell16_24Bit::quantize_group128_24bit(&[0.0f32; 128]);
        assert_eq!(z_scale, 0.0);
        assert_eq!(
            PascalShell16_24Bit::dequantize_group128_24bit(&z_codes, z_scale),
            [0.0f32; 128]
        );
        let mut sparse = [0.0f32; 128];
        sparse[0] = 1.0;
        sparse[1] = -2.0;
        let (s_codes, s_scale) = PascalShell16_24Bit::quantize_group128_24bit(&sparse);
        assert!(s_scale.is_finite() && s_scale > 0.0);
        assert!(
            s_codes
                .iter()
                .all(|&c| c < PascalShell16_24Bit::TOTAL_STATES)
        );
    }
}
