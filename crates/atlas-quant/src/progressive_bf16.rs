// SPDX-License-Identifier: AGPL-3.0-only

//! Progressive Exactness ("Anytime BF16"): two-plane lossless `NVFP4 + tANS-Residual` representation.
//!
//! Decomposes any `[N, K]` (`K % 16 == 0`) `BF16` weight matrix into two independently usable planes:
//! - **Plane 0 (`~4.5 bpw` ModelOpt `NVFP4`):** hardware-native `E2M1` packed nibbles (`[N, K / 2]`),
//!   per-16 `UE4M3` (`FP8 E4M3FN` non-negative) block scales (`[N, K / 16]`), and an `f32` global
//!   tensor scale (`scale2`), usable directly on Blackwell Tensor Cores at full 4-bit speed.
//! - **Plane 1 (Bit-Exact Lossless Residual via Ordered-BF16 ZigZag + `tANS`):**
//!   computes the exact wrapping 16-bit signed delta between original and Plane-0 `BF16` bit patterns
//!   in monotone ordered-`i16` space (`delta = ord(orig).wrapping_sub(ord(plane0))`), ZigZag-encodes
//!   `delta` into `u16`, splits into `(zz_lo, zz_hi)` byte streams, and compresses both streams with
//!   32-lane warp-parallel `tANS` (`L = 2048, R = 11`).
//!
//! Recombining Plane 0 + Plane 1 recovers the exact original `BF16` bits with **0 differing bits**
//! across all `65,536` `BF16` patterns (including `±0.0`, subnormals, normals, `±Inf`, and every
//! `NaN` payload). Plane 0 drift can also be formally certified via
//! [`crate::weight_cert::certify_matrix_drift`] to supply sound spectral bounds
//! `||W_bf16 - W_plane0||_2` for runtime margin certification.

use std::mem::size_of;

use thiserror::Error;

use crate::dfloat4::{
    NVFP4_GROUP_SIZE, e2m1_to_f32, f32_to_canonical_e2m1_rn, f32_to_ue4m3_rn, ue4m3_to_f32,
};
use crate::tans::{
    TANS_TABLE_SIZE, TANS_TAIL_PAD_BYTES, TANS_TILE_HEADER_BYTES, TANS_WARP_LANES, TansCodebook,
    TansError, decode_warp_tile_with_table,
};
use crate::tans_bf16::bf16_bits_to_f32;
use crate::weight_cert::{CertifiedDriftBounds, WeightCertError, certify_matrix_drift};

/// Elements per `NVFP4` block scale along `K` (`16`).
pub const PROGRESSIVE_NVFP4_GROUP_SIZE: usize = NVFP4_GROUP_SIZE;

/// Maximum elements per 32-lane `tANS` residual warp tile (`32,768` = `1024` symbols/lane × `32` lanes).
///
/// Worst-case 11-bit lane stream is `1,408 B/lane` (`45,056 B/tile << u16::MAX`), while tile header
/// overhead stays at `128 B / 32,768 = 0.03125 bpw` per byte stream.
pub const PROGRESSIVE_TANS_TILE_ELEMS: usize = 32_768;

/// Errors returned by Progressive Exactness (`Anytime BF16`) encoding, decoding, or drift certification.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum ProgressiveBf16Error {
    /// Matrix dimensions violate `rows >= 1`, `cols >= 16`, `cols % 16 == 0`, or overflow `usize`.
    #[error("invalid progressive-BF16 dimensions [{rows}, {cols}]: {reason}")]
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

    /// Underlying `tANS` codebook or bitstream error.
    #[error(transparent)]
    Tans(#[from] TansError),

    /// Directed-rounding drift certification error (e.g. non-finite values in Plane 0 or exact matrix).
    #[error(transparent)]
    WeightCert(#[from] WeightCertError),

    /// Compressed matrix metadata or tile offsets failed structural validation.
    #[error("corrupt progressive-BF16 matrix: {0}")]
    CorruptMatrix(&'static str),
}

/// Map a `BF16` bit pattern bijectively to a monotone-ordered `i16`.
///
/// Adjacent finite `BF16` values differ by exactly `±1`, including across signed zero:
/// `-min_subnormal -> -2`, `-0.0 -> -1`, `+0.0 -> 0`, `+min_subnormal -> +1`.
/// Forms a strict bijection with [`ordered_i16_to_bf16`] over all `65,536` `u16` bit patterns.
#[inline]
#[must_use]
pub const fn bf16_to_ordered_i16(bits: u16) -> i16 {
    let ordered_u16 = if (bits & 0x8000) != 0 {
        bits ^ 0x7FFF
    } else {
        bits
    };
    ordered_u16 as i16
}

/// Exact inverse of [`bf16_to_ordered_i16`] over all `65,536` `i16` values.
#[inline]
#[must_use]
pub const fn ordered_i16_to_bf16(ord: i16) -> u16 {
    let u = ord as u16;
    if (u & 0x8000) != 0 { u ^ 0x7FFF } else { u }
}

/// ZigZag-encode a signed 16-bit integer to `u16` (`0 -> 0, -1 -> 1, +1 -> 2, -2 -> 3, ...`).
///
/// Exact bijection with [`zigzag_decode_u16`] over all `65,536` values including `i16::MIN`.
#[inline]
#[must_use]
pub const fn zigzag_encode_i16(delta: i16) -> u16 {
    ((delta << 1) ^ (delta >> 15)) as u16
}

/// Inverse of [`zigzag_encode_i16`] over all `65,536` `u16` values.
#[inline]
#[must_use]
pub const fn zigzag_decode_u16(zz: u16) -> i16 {
    ((zz >> 1) as i16) ^ -((zz & 1) as i16)
}

/// Convert `f32` to `BF16` bits using IEEE-754 round-to-nearest-even (preserving `NaN` as quiet `NaN`).
#[inline]
#[must_use]
pub const fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// 32-lane warp-parallel `tANS`-compressed byte stream with `8 KB` SMEM LUT and `u64` tile offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TansByteStream {
    /// `8 KB` GPU SMEM decode LUT (`U32 [2048]`).
    pub tans_table: [u32; TANS_TABLE_SIZE],
    /// Concatenated 128B-header 32-lane `tANS` tiles plus `8` zero tail pad bytes.
    pub blob: Vec<u8>,
    /// `u64` byte offsets into `blob` (`len == num_tiles + 1`).
    pub tile_offsets: Vec<u64>,
}

impl TansByteStream {
    /// Exact compressed storage in bytes (`blob + tile_offsets + 8 KB decode table`).
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.blob
            .len()
            .saturating_add(self.tile_offsets.len().saturating_mul(size_of::<u64>()))
            .saturating_add(TANS_TABLE_SIZE * size_of::<u32>())
    }
}

/// Two-plane Progressive Exactness ("Anytime BF16") matrix: `NVFP4` Plane 0 + `tANS` residual Plane 1.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgressiveBf16Matrix {
    /// Number of output rows (`N >= 1`).
    pub rows: usize,
    /// Number of input columns (`K >= 16`, `K % 16 == 0`).
    pub cols: usize,
    /// Plane 0 packed `E2M1` nibble pairs (`[rows, cols / 2]`, low nibble = even col, high = odd).
    pub w_packed: Vec<u8>,
    /// Plane 0 unsigned `UE4M3` (`FP8 E4M3FN`) per-16 block scales (`[rows, cols / 16]`).
    pub block_scales: Vec<u8>,
    /// Plane 0 per-tensor `f32` global scale (`weight_scale_2`).
    pub scale2: f32,
    /// Plane 1 low-byte ZigZag residual stream (`zz & 0xFF`).
    pub zz_lo: TansByteStream,
    /// Plane 1 high-byte ZigZag escape stream (`zz >> 8`).
    pub zz_hi: TansByteStream,
}

fn validate_dims(rows: usize, cols: usize) -> Result<usize, ProgressiveBf16Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(PROGRESSIVE_NVFP4_GROUP_SIZE) {
        return Err(ProgressiveBf16Error::InvalidDimensions {
            rows,
            cols,
            reason: "requires rows >= 1, cols >= 16, and cols % 16 == 0",
        });
    }
    rows.checked_mul(cols)
        .ok_or(ProgressiveBf16Error::InvalidDimensions {
            rows,
            cols,
            reason: "rows * cols overflows usize",
        })
}

fn encode_byte_stream(data: &[u8]) -> Result<TansByteStream, ProgressiveBf16Error> {
    if data.is_empty() {
        return Err(ProgressiveBf16Error::CorruptMatrix(
            "cannot encode empty residual stream",
        ));
    }
    let mut freqs = [0u64; 256];
    for &b in data {
        freqs[usize::from(b)] += 1;
    }
    // Use the first occurring symbol for optional tail-lane padding when `data.len() % 32 != 0`.
    let pad_sym = data[0];
    let codebook = TansCodebook::from_frequencies(&freqs)?;
    let tans_table = *codebook.decode_table();

    let num_tiles = data.len().div_ceil(PROGRESSIVE_TANS_TILE_ELEMS);
    let mut tile_offsets = Vec::with_capacity(num_tiles + 1);
    tile_offsets.push(0u64);

    let mut blob = Vec::with_capacity(
        (data.len() / 2)
            .saturating_add(num_tiles.saturating_mul(TANS_TILE_HEADER_BYTES))
            .saturating_add(TANS_TAIL_PAD_BYTES),
    );
    let max_lane_len = PROGRESSIVE_TANS_TILE_ELEMS / TANS_WARP_LANES;
    let mut lane_bufs: Vec<Vec<u8>> = (0..TANS_WARP_LANES)
        .map(|_| Vec::with_capacity(max_lane_len))
        .collect();

    for tile_i in 0..num_tiles {
        let tile_start = tile_i * PROGRESSIVE_TANS_TILE_ELEMS;
        let tile_end = (tile_start + PROGRESSIVE_TANS_TILE_ELEMS).min(data.len());
        let tile_slice = &data[tile_start..tile_end];
        let tile_len = tile_slice.len();
        let lane_len = tile_len.div_ceil(TANS_WARP_LANES);

        for (lane, buf) in lane_bufs.iter_mut().enumerate() {
            buf.clear();
            for step in 0..lane_len {
                let idx = step * TANS_WARP_LANES + lane;
                let sym = if idx < tile_len {
                    tile_slice[idx]
                } else {
                    pad_sym
                };
                buf.push(sym);
            }
        }

        let lane_slices: [&[u8]; TANS_WARP_LANES] =
            std::array::from_fn(|lane| lane_bufs[lane].as_slice());
        let tile_bytes = codebook.encode_warp_tile(&lane_slices)?;
        blob.extend_from_slice(&tile_bytes);
        tile_offsets.push(blob.len() as u64);
    }

    blob.extend_from_slice(&[0u8; TANS_TAIL_PAD_BYTES]);
    Ok(TansByteStream {
        tans_table,
        blob,
        tile_offsets,
    })
}

fn validate_tans_table(table: &[u32; TANS_TABLE_SIZE]) -> Result<(), ProgressiveBf16Error> {
    crate::tans_bf16::validate_tans_table(table).map_err(|err| match err {
        crate::tans_bf16::TansBf16Error::Tans(t) => ProgressiveBf16Error::Tans(t),
        crate::tans_bf16::TansBf16Error::CorruptTansTable { .. } => ProgressiveBf16Error::Tans(
            TansError::CorruptStream("tANS table violates Kraft-partition bijectivity"),
        ),
        _ => ProgressiveBf16Error::Tans(TansError::CorruptStream(
            "tANS table entry exceeds state bounds",
        )),
    })
}

fn decode_byte_stream(
    stream: &TansByteStream,
    total_len: usize,
) -> Result<Vec<u8>, ProgressiveBf16Error> {
    if total_len == 0 {
        return Err(ProgressiveBf16Error::CorruptMatrix(
            "cannot decode zero-length residual stream",
        ));
    }
    validate_tans_table(&stream.tans_table)?;
    if stream.blob.len() < TANS_TAIL_PAD_BYTES {
        return Err(ProgressiveBf16Error::CorruptMatrix(
            "residual tANS blob shorter than 8-byte tail pad",
        ));
    }
    let payload_limit = stream.blob.len() - TANS_TAIL_PAD_BYTES;
    let num_tiles = total_len.div_ceil(PROGRESSIVE_TANS_TILE_ELEMS);
    let expected_offsets = num_tiles + 1;
    if stream.tile_offsets.len() != expected_offsets {
        return Err(ProgressiveBf16Error::LengthMismatch {
            field: "tile_offsets",
            expected: expected_offsets,
            actual: stream.tile_offsets.len(),
        });
    }
    if stream.tile_offsets[0] != 0 {
        return Err(ProgressiveBf16Error::CorruptMatrix(
            "residual tile_offsets[0] must be 0",
        ));
    }

    let mut out = vec![0u8; total_len];
    for tile_i in 0..num_tiles {
        let start = usize::try_from(stream.tile_offsets[tile_i])
            .map_err(|_| ProgressiveBf16Error::CorruptMatrix("tile start offset exceeds usize"))?;
        let end = usize::try_from(stream.tile_offsets[tile_i + 1])
            .map_err(|_| ProgressiveBf16Error::CorruptMatrix("tile end offset exceeds usize"))?;
        if start > end || end > payload_limit {
            return Err(ProgressiveBf16Error::CorruptMatrix(
                "residual tile byte offsets out of bounds or non-monotonic",
            ));
        }

        let tile_start = tile_i * PROGRESSIVE_TANS_TILE_ELEMS;
        let tile_len = (total_len - tile_start).min(PROGRESSIVE_TANS_TILE_ELEMS);
        let lane_len = tile_len.div_ceil(TANS_WARP_LANES);

        let dec_lanes =
            decode_warp_tile_with_table(&stream.tans_table, &stream.blob[start..end], lane_len)?;
        if dec_lanes.len() != TANS_WARP_LANES {
            return Err(ProgressiveBf16Error::CorruptMatrix(
                "decoded residual warp tile lane count mismatch",
            ));
        }
        for (lane, lane_syms) in dec_lanes.iter().enumerate() {
            if lane_syms.len() != lane_len {
                return Err(ProgressiveBf16Error::CorruptMatrix(
                    "decoded residual warp lane length mismatch",
                ));
            }
            for (step, &sym) in lane_syms.iter().enumerate() {
                let idx = step * TANS_WARP_LANES + lane;
                if idx < tile_len {
                    out[tile_start + idx] = sym;
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn dequant_plane0_nibble(nibble: u8, eff_scale: f32) -> f32 {
    let q = e2m1_to_f32(nibble);
    if q == 0.0 { 0.0 } else { q * eff_scale }
}

impl ProgressiveBf16Matrix {
    /// Encode a row-major `[rows, cols]` `BF16` matrix into a bit-exact two-plane
    /// `NVFP4` (Plane 0) + `tANS` ZigZag residual (Plane 1) representation.
    ///
    /// Plane 0 always produces valid, finite hardware `NVFP4` weights (any non-finite
    /// `BF16` sentinel is mapped to `0.0` in Plane 0 and preserved bit-for-bit in Plane 1).
    ///
    /// # Errors
    /// Returns [`ProgressiveBf16Error::InvalidDimensions`] if `rows == 0`, `cols == 0`,
    /// `cols % 16 != 0`, or `rows * cols` overflows; [`ProgressiveBf16Error::LengthMismatch`]
    /// if `bf16_bits.len() != rows * cols`; or [`ProgressiveBf16Error::Tans`] on encoding failure.
    pub fn encode_bf16_bits(
        bf16_bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<Self, ProgressiveBf16Error> {
        let total = validate_dims(rows, cols)?;
        if bf16_bits.len() != total {
            return Err(ProgressiveBf16Error::LengthMismatch {
                field: "bf16_bits",
                expected: total,
                actual: bf16_bits.len(),
            });
        }

        // Compute global finite max_abs for ModelOpt NVFP4 scale2 (`max_abs / (448 * 6)`).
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

        let half_k = cols / 2;
        let groups_per_row = cols / PROGRESSIVE_NVFP4_GROUP_SIZE;
        let mut w_packed = vec![0u8; rows * half_k];
        let mut block_scales = vec![0u8; rows * groups_per_row];
        let scale2 = if max_abs == 0.0 {
            1.0_f32
        } else {
            ((f64::from(max_abs) / (448.0 * 6.0)) as f32).max(f32::MIN_POSITIVE)
        };

        let mut zz_lo_raw = Vec::with_capacity(total);
        let mut zz_hi_raw = Vec::with_capacity(total);

        // Quantize Plane 0 per 16-element NVFP4 group and emit exact ordered-BF16 ZigZag residuals.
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
                let eff_scale_f32 = ue4m3_to_f32(sb) * scale2;
                let g_packed = &mut row_packed[g * 8..(g + 1) * 8];

                for j in 0..8 {
                    let b0 = g_bits[2 * j];
                    let b1 = g_bits[2 * j + 1];
                    let v0 = bf16_bits_to_f32(b0);
                    let v1 = bf16_bits_to_f32(b1);

                    let (n0, n1) = if eff_scale_f64 > 0.0 && eff_scale_f64.is_finite() {
                        let q0 = if v0.is_finite() {
                            f32_to_canonical_e2m1_rn((f64::from(v0) / eff_scale_f64) as f32)
                        } else {
                            0u8
                        };
                        let q1 = if v1.is_finite() {
                            f32_to_canonical_e2m1_rn((f64::from(v1) / eff_scale_f64) as f32)
                        } else {
                            0u8
                        };
                        (q0, q1)
                    } else {
                        (0u8, 0u8)
                    };
                    g_packed[j] = n0 | (n1 << 4);

                    let p0_bf16 = f32_to_bf16_rne(dequant_plane0_nibble(n0, eff_scale_f32));
                    let p1_bf16 = f32_to_bf16_rne(dequant_plane0_nibble(n1, eff_scale_f32));

                    let d0 = bf16_to_ordered_i16(b0).wrapping_sub(bf16_to_ordered_i16(p0_bf16));
                    let d1 = bf16_to_ordered_i16(b1).wrapping_sub(bf16_to_ordered_i16(p1_bf16));
                    let z0 = zigzag_encode_i16(d0);
                    let z1 = zigzag_encode_i16(d1);
                    zz_lo_raw.push((z0 & 0xFF) as u8);
                    zz_hi_raw.push((z0 >> 8) as u8);
                    zz_lo_raw.push((z1 & 0xFF) as u8);
                    zz_hi_raw.push((z1 >> 8) as u8);
                }
            }
        }

        let zz_lo = encode_byte_stream(&zz_lo_raw)?;
        let zz_hi = encode_byte_stream(&zz_hi_raw)?;

        Ok(Self {
            rows,
            cols,
            w_packed,
            block_scales,
            scale2,
            zz_lo,
            zz_hi,
        })
    }

    fn validate_plane0(&self) -> Result<usize, ProgressiveBf16Error> {
        let total = validate_dims(self.rows, self.cols)?;
        let expected_packed = self.rows * (self.cols / 2);
        if self.w_packed.len() != expected_packed {
            return Err(ProgressiveBf16Error::LengthMismatch {
                field: "w_packed",
                expected: expected_packed,
                actual: self.w_packed.len(),
            });
        }
        let expected_scales = self.rows * (self.cols / PROGRESSIVE_NVFP4_GROUP_SIZE);
        if self.block_scales.len() != expected_scales {
            return Err(ProgressiveBf16Error::LengthMismatch {
                field: "block_scales",
                expected: expected_scales,
                actual: self.block_scales.len(),
            });
        }
        if !self.scale2.is_finite() {
            return Err(ProgressiveBf16Error::CorruptMatrix(
                "plane0 scale2 must be finite",
            ));
        }
        Ok(total)
    }

    /// Dequantize Plane 0 (`NVFP4`) to row-major `[rows, cols]` `f32` values matching Blackwell hardware.
    ///
    /// # Errors
    /// Returns [`ProgressiveBf16Error`] if Plane 0 dimensions, buffers, or `scale2` are invalid.
    pub fn dequantize_plane0_f32(&self) -> Result<Vec<f32>, ProgressiveBf16Error> {
        let total = self.validate_plane0()?;
        let half_k = self.cols / 2;
        let groups_per_row = self.cols / PROGRESSIVE_NVFP4_GROUP_SIZE;
        let mut out = vec![0.0_f32; total];

        for r in 0..self.rows {
            let row_packed = &self.w_packed[r * half_k..(r + 1) * half_k];
            let row_scales = &self.block_scales[r * groups_per_row..(r + 1) * groups_per_row];
            let out_row = &mut out[r * self.cols..(r + 1) * self.cols];
            for (g, &sb) in row_scales.iter().enumerate() {
                let eff_scale = ue4m3_to_f32(sb) * self.scale2;
                let g_packed = &row_packed[g * 8..(g + 1) * 8];
                let g_out = &mut out_row[g * 16..(g + 1) * 16];
                for (j, &byte) in g_packed.iter().enumerate() {
                    g_out[2 * j] = dequant_plane0_nibble(byte & 0x0F, eff_scale);
                    g_out[2 * j + 1] = dequant_plane0_nibble((byte >> 4) & 0x0F, eff_scale);
                }
            }
        }
        Ok(out)
    }

    /// Dequantize Plane 0 (`NVFP4`) and round each element to `BF16` RNE bits.
    ///
    /// # Errors
    /// Returns [`ProgressiveBf16Error`] if Plane 0 metadata or buffers are invalid.
    pub fn dequantize_plane0_bf16_bits(&self) -> Result<Vec<u16>, ProgressiveBf16Error> {
        let p0_f32 = self.dequantize_plane0_f32()?;
        Ok(p0_f32.into_iter().map(f32_to_bf16_rne).collect())
    }

    /// Reconstruct the exact original `[rows, cols]` `BF16` bit patterns from Plane 0 + Plane 1.
    ///
    /// Mathematically guaranteed to match the input `BF16` slice with **0 differing bits** across
    /// all `65,536` `BF16` patterns (including `±0.0`, subnormals, `±Inf`, and all `NaN` payloads).
    ///
    /// # Errors
    /// Returns [`ProgressiveBf16Error`] if Plane 0 or either Plane 1 `tANS` stream is corrupt.
    pub fn reconstruct_exact_bf16_bits(&self) -> Result<Vec<u16>, ProgressiveBf16Error> {
        let total = self.validate_plane0()?;
        let p0_bits = self.dequantize_plane0_bf16_bits()?;
        let zz_lo = decode_byte_stream(&self.zz_lo, total)?;
        let zz_hi = decode_byte_stream(&self.zz_hi, total)?;

        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let zz = u16::from(zz_lo[i]) | (u16::from(zz_hi[i]) << 8);
            let delta = zigzag_decode_u16(zz);
            let ord = bf16_to_ordered_i16(p0_bits[i]).wrapping_add(delta);
            out.push(ordered_i16_to_bf16(ord));
        }
        Ok(out)
    }

    /// Compute mathematically sound directed-rounding drift bounds on `W_bf16 - W_plane0`
    /// via [`crate::weight_cert::certify_matrix_drift`].
    ///
    /// The returned `weyl_spectral_upper` supplies the sound `||W_bf16 - W_plane0||_2` bound
    /// for runtime margin certification (`margin_cert.rs`).
    ///
    /// # Errors
    /// Returns [`ProgressiveBf16Error`] if reconstruction fails or any element is non-finite.
    pub fn certify_plane0_drift(
        &self,
        deflate_rank: usize,
    ) -> Result<CertifiedDriftBounds, ProgressiveBf16Error> {
        let exact_bits = self.reconstruct_exact_bf16_bits()?;
        let exact_f32: Vec<f32> = exact_bits.into_iter().map(bf16_bits_to_f32).collect();
        let plane0_f32 = self.dequantize_plane0_f32()?;
        Ok(certify_matrix_drift(
            &exact_f32,
            &plane0_f32,
            self.rows,
            self.cols,
            deflate_rank,
        )?)
    }

    /// Exact Plane 0 (`NVFP4`) storage in bytes (`w_packed + block_scales + f32 scale2`).
    #[must_use]
    pub fn plane0_bytes(&self) -> usize {
        self.w_packed
            .len()
            .saturating_add(self.block_scales.len())
            .saturating_add(size_of::<f32>())
    }

    /// Exact Plane 1 (`tANS` residual) storage in bytes (`zz_lo + zz_hi` including 8 KB LUTs & offsets).
    #[must_use]
    pub fn plane1_bytes(&self) -> usize {
        self.zz_lo
            .compressed_bytes()
            .saturating_add(self.zz_hi.compressed_bytes())
    }

    /// Combined Plane 0 + Plane 1 lossless storage in bytes.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.plane0_bytes().saturating_add(self.plane1_bytes())
    }

    /// Plane 0 (`NVFP4`) storage rate in bits per weight (`~4.5 bpw`).
    #[must_use]
    pub fn plane0_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        (self.plane0_bytes() as f64 * 8.0) / (total as f64)
    }

    /// Plane 1 (`tANS` residual) storage rate in bits per weight.
    #[must_use]
    pub fn plane1_bpw(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            return 0.0;
        }
        (self.plane1_bytes() as f64 * 8.0) / (total as f64)
    }

    /// Combined lossless storage rate in bits per weight (`plane0_bpw() + plane1_bpw()`).
    #[must_use]
    pub fn total_bpw(&self) -> f64 {
        self.plane0_bpw() + self.plane1_bpw()
    }

    /// Expected memory-bandwidth bits per weight at a given Plane-1 escalation fraction
    /// (`plane0_bpw() + escalation_rate.clamp(0.0, 1.0) * plane1_bpw()`).
    #[must_use]
    pub fn effective_bpw(&self, escalation_rate: f64) -> f64 {
        let rate = if escalation_rate.is_nan() {
            0.0
        } else {
            escalation_rate.clamp(0.0, 1.0)
        };
        self.plane0_bpw() + rate * self.plane1_bpw()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    fn make_gaussian_bf16(seed: u64, len: usize, std_dev: f64) -> Vec<u16> {
        let mut rng = SplitMix64::new(seed);
        (0..len)
            .map(|_| f32_to_bf16_rne((rng.next_normal_f64() * std_dev) as f32))
            .collect()
    }

    #[test]
    fn ordered_i16_and_zigzag_are_exhaustive_65536_bijections() {
        let mut seen_ord = vec![false; 65_536];
        let mut seen_zz = vec![false; 65_536];

        for raw in 0u32..=65_535 {
            let bits = raw as u16;
            let ord = bf16_to_ordered_i16(bits);
            assert_eq!(
                ordered_i16_to_bf16(ord),
                bits,
                "ordered_i16 roundtrip failed for 0x{bits:04X}"
            );
            let ord_idx = (ord as i32 - i32::from(i16::MIN)) as usize;
            assert!(!seen_ord[ord_idx], "duplicate ord for 0x{bits:04X}");
            seen_ord[ord_idx] = true;

            let zz = zigzag_encode_i16(ord);
            assert_eq!(
                zigzag_decode_u16(zz),
                ord,
                "zigzag roundtrip failed for {ord}"
            );
            assert!(!seen_zz[usize::from(zz)], "duplicate zigzag for {ord}");
            seen_zz[usize::from(zz)] = true;
        }

        // Verify strict monotonicity across finite BF16 values and distinct ±0.0.
        assert_eq!(bf16_to_ordered_i16(0x8001), -2); // -min_subnormal
        assert_eq!(bf16_to_ordered_i16(0x8000), -1); // -0.0
        assert_eq!(bf16_to_ordered_i16(0x0000), 0); // +0.0
        assert_eq!(bf16_to_ordered_i16(0x0001), 1); // +min_subnormal
        assert!(bf16_to_ordered_i16(0xFF80) < bf16_to_ordered_i16(0xBF80)); // -Inf < -1.0
        assert!(bf16_to_ordered_i16(0xBF80) < bf16_to_ordered_i16(0x8000)); // -1.0 < -0.0
        assert!(bf16_to_ordered_i16(0x0000) < bf16_to_ordered_i16(0x3F80)); // +0.0 < +1.0
        assert!(bf16_to_ordered_i16(0x3F80) < bf16_to_ordered_i16(0x7F80)); // +1.0 < +Inf
        assert_eq!(zigzag_encode_i16(0), 0);
        assert_eq!(zigzag_encode_i16(-1), 1);
        assert_eq!(zigzag_encode_i16(1), 2);
        assert_eq!(zigzag_encode_i16(i16::MIN), u16::MAX);
    }

    #[test]
    fn exhaustive_65536_patterns_progressive_roundtrip_zero_bit_diffs() {
        let all_bits: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let prog = ProgressiveBf16Matrix::encode_bf16_bits(&all_bits, 256, 256).unwrap();
        let recon = prog.reconstruct_exact_bf16_bits().unwrap();
        assert_eq!(recon, all_bits);
    }

    #[test]
    fn gaussian_bf16_two_plane_roundtrip_bpw_and_certified_drift() {
        let rows = 512;
        let cols = 1024;
        let bits = make_gaussian_bf16(0xA417_BF16_0001, rows * cols, 0.02);
        let prog = ProgressiveBf16Matrix::encode_bf16_bits(&bits, rows, cols).unwrap();

        let p0 = prog.plane0_bpw();
        let p1 = prog.plane1_bpw();
        let total = prog.total_bpw();
        let eff10 = prog.effective_bpw(0.10);

        assert!(
            (p0 - 4.5).abs() < 0.05,
            "expected Plane 0 ~ 4.5 bpw, got {p0:.4}"
        );
        assert!(
            total < 12.5,
            "expected total < 12.5 bpw, got {total:.4} (p0={p0:.4}, p1={p1:.4})"
        );
        assert!(
            eff10 < 5.5,
            "expected effective_bpw(0.10) < 5.5 bpw, got {eff10:.4}"
        );
        assert!((prog.effective_bpw(0.0) - p0).abs() < 1e-12);
        assert!((prog.effective_bpw(1.0) - total).abs() < 1e-12);

        let recon = prog.reconstruct_exact_bf16_bits().unwrap();
        assert_eq!(recon, bits);

        // Verify Plane 0 drift certification returns sound spectral & Frobenius upper bounds.
        let mat_bits = make_gaussian_bf16(0xA417_BF16_0003, 32 * 32, 0.02);
        let small_prog = ProgressiveBf16Matrix::encode_bf16_bits(&mat_bits, 32, 32).unwrap();
        let bounds = small_prog.certify_plane0_drift(4).unwrap();
        assert!(bounds.frobenius_upper.is_finite() && bounds.frobenius_upper > 0.0);
        assert!(bounds.weyl_spectral_upper.is_finite());
        assert!(bounds.weyl_spectral_upper <= bounds.schur_spectral_upper);
        assert!(bounds.weyl_spectral_upper <= bounds.frobenius_upper);

        // Independently check actual Frobenius & max-abs error are <= certified upper bounds.
        let p0_f32 = small_prog.dequantize_plane0_f32().unwrap();
        let mut frob_sq = 0.0_f64;
        let mut max_err = 0.0_f64;
        for (&wb, &q) in mat_bits.iter().zip(&p0_f32) {
            let err = (f64::from(bf16_bits_to_f32(wb)) - f64::from(q)).abs();
            frob_sq += err * err;
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            frob_sq.sqrt() <= bounds.frobenius_upper,
            "soundness violation: actual Frob {} > certified {}",
            frob_sq.sqrt(),
            bounds.frobenius_upper
        );
        assert!(
            max_err <= bounds.max_abs_error,
            "soundness violation: actual max_err {} > certified {}",
            max_err,
            bounds.max_abs_error
        );
    }

    #[test]
    fn non_multiple_of_32_elements_1x16_roundtrip_bit_exact() {
        let bits = make_gaussian_bf16(0x1616_1616, 16, 0.1);
        let prog = ProgressiveBf16Matrix::encode_bf16_bits(&bits, 1, 16).unwrap();
        let recon = prog.reconstruct_exact_bf16_bits().unwrap();
        assert_eq!(recon, bits);
    }

    #[test]
    fn fail_closed_on_invalid_shapes_and_corrupt_streams() {
        assert!(matches!(
            ProgressiveBf16Matrix::encode_bf16_bits(&[], 0, 16),
            Err(ProgressiveBf16Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            ProgressiveBf16Matrix::encode_bf16_bits(&[0u16; 8], 1, 8),
            Err(ProgressiveBf16Error::InvalidDimensions { .. })
        ));
        assert!(matches!(
            ProgressiveBf16Matrix::encode_bf16_bits(&[0u16; 15], 1, 16),
            Err(ProgressiveBf16Error::LengthMismatch { .. })
        ));

        let bits = make_gaussian_bf16(0xCAFE_BABE, 4 * 32, 0.05);
        let valid = ProgressiveBf16Matrix::encode_bf16_bits(&bits, 4, 32).unwrap();

        let mut bad_scale2 = valid.clone();
        bad_scale2.scale2 = f32::NAN;
        assert!(matches!(
            bad_scale2.reconstruct_exact_bf16_bits(),
            Err(ProgressiveBf16Error::CorruptMatrix(_))
        ));

        let mut bad_zz_hi = valid.clone();
        bad_zz_hi.zz_hi.blob.truncate(4);
        assert!(matches!(
            bad_zz_hi.reconstruct_exact_bf16_bits(),
            Err(ProgressiveBf16Error::CorruptMatrix(_))
        ));
    }
}
