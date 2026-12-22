// SPDX-License-Identifier: AGPL-3.0-only

//! Bit-exact lossless `DFloat4` SRAM-LUT entropy codec and linear-space
//! cross-expert `NVFP4` cluster-delta engine (`W_e = B_c + ΔW_e`).
//!
//! Inspired by `DFloat11` (arXiv:2504.11651), `DFloat4` exploits two structural
//! redundancies in NVIDIA Blackwell `NVFP4` (`E2M1` + `UE4M3` per-16 block scales)
//! with **zero precision loss** (100% bit-exact dequantized `NVFP4` tensors):
//!
//! 1. **15-state `E2M1` pair packing (`15 × 15 = 225 < 256`):** Canonicalizing
//!    `-0.0 (0x8) -> +0.0 (0x0)` reduces each 4-bit `E2M1` nibble to 15 exact states,
//!    mapping every packed byte (2 nibbles) into a `225`-symbol alphabet encoded via
//!    an optimal Package-Merge bounded-length canonical Huffman code (`L_max <= 11`),
//!    decoded in a single `2048 × u16` (`4 KB`) GPU Shared Memory (`smem`) LUT.
//! 2. **Modal-base delta-coded `UE4M3` block scales:** Each row's per-16 `UE4M3`
//!    scales are delta-coded modulo 256 relative to the row's modal `UE4M3` base
//!    (`L_max <= 10`, `1024 × u16` = `2 KB` `smem` LUT), eliminating horizontal
//!    prefix-sum dependencies while capturing row-level exponent concentration.
//! 3. **32-lane warp-striped independent bitstreams:** Each `(16, tile_k)` warp-tile
//!    stores 32 independent byte-aligned bitstreams pre-arranged in the exact
//!    `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` lane
//!    register layout (`group_id = lane >> 2`, `tid = lane & 3`), enabling every
//!    warp lane to decode `8 × E2M1` nibbles in parallel with zero inter-thread
//!    prefix-sum stalls and `O(tile)` SRAM workspace (`0` bytes global DRAM buffer).

use std::cmp::Ordering;

use thiserror::Error;

/// `NVFP4` hardware scale block size along the K dimension (`16` `E2M1` elements per `UE4M3` scale).
pub const NVFP4_GROUP_SIZE: usize = 16;

/// Number of canonical `E2M1` states after mapping `-0.0 (0x8) -> +0.0 (0x0)`.
pub const DFLOAT4_E2M1_SYMBOLS: usize = 15;

/// Number of canonical `E2M1` nibble-pair states (`15 * 15 = 225 < 256`).
pub const DFLOAT4_PAIR_SYMBOLS: usize = DFLOAT4_E2M1_SYMBOLS * DFLOAT4_E2M1_SYMBOLS;

/// Number of wrapping `u8` delta symbols for `UE4M3` per-16 scales.
pub const DFLOAT4_SCALE_SYMBOLS: usize = 256;

/// Maximum codeword length for `E2M1` nibble-pair symbols (`2^11 = 2048` LUT entries = `4 KB` `smem`).
pub const DFLOAT4_MAX_E2M1_CODE_BITS: u8 = 11;

/// Size of the `smem` lookup table for `E2M1` nibble-pair decoding (`2048` `u16` entries = `4096` bytes).
pub const DFLOAT4_E2M1_LUT_LEN: usize = 1 << DFLOAT4_MAX_E2M1_CODE_BITS;

/// Maximum codeword length for delta-coded `UE4M3` scale symbols (`2^10 = 1024` LUT entries = `2 KB` `smem`).
pub const DFLOAT4_MAX_SCALE_CODE_BITS: u8 = 10;

/// Size of the `smem` lookup table for `UE4M3` scale-delta decoding (`1024` `u16` entries = `2048` bytes).
pub const DFLOAT4_SCALE_LUT_LEN: usize = 1 << DFLOAT4_MAX_SCALE_CODE_BITS;

/// Number of lanes per GPU warp.
pub const DFLOAT4_WARP_LANES: usize = 32;

/// Number of output rows covered by one warp-tile (`2 × m16n8k64` N-subtiles = `16` rows).
pub const DFLOAT4_TILE_N: usize = 16;

/// Hardware Tensor Core K-step for `mma.sync.aligned.kind::mxf4nvf4.m16n8k64`.
pub const DFLOAT4_MMA_K: usize = 64;

/// Default K-dimension tile width (`1024` weights -> `16 × 1024 = 16,384` weights/warp-tile, `< 12.3 KB` max `smem`).
pub const DFLOAT4_DEFAULT_TILE_K: usize = 1024;

/// Maximum supported `tile_k` so `lane_byte_offsets` and `smem` buffer stay compact (`<= 12.3 KB`/warp).
pub const DFLOAT4_MAX_TILE_K: usize = 1024;

/// Binary magic header (`"DFL4"`).
const DFLOAT4_MAGIC: [u8; 4] = *b"DFL4";

/// Binary format version.
const DFLOAT4_VERSION: u32 = 1;

/// Exact IEEE/NVIDIA `E2M1` lookup table indexed by raw 4-bit nibble `0x0..=0xF`.
///
/// Note that both `0x0` (`+0.0`) and `0x8` (`-0.0`) map to `+0.0f32` (`0x0000_0000`)
/// matching Blackwell Tensor Core canonicalization (`w4sk_canon_e2m1_u32`).
pub static E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Canonical 15-state `E2M1` values indexed by compact symbol `0..15`.
pub static E2M1_CANON15_VALS: [f32; DFLOAT4_E2M1_SYMBOLS] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Canonical 4-bit `E2M1` nibble bit patterns indexed by compact symbol `0..15`.
pub static E2M1_CANON15_NIBBLES: [u8; DFLOAT4_E2M1_SYMBOLS] = [
    0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x9, 0xA, 0xB, 0xC, 0xD, 0xE, 0xF,
];

/// Unsigned `UE4M3` (`F8_E4M3FN` with sign bit masked or preserved) to `f32` LUT.
///
/// In `NVFP4` (`mma.sync...ue4m3`), per-16 scale factors are unsigned `UE4M3`
/// (`bits & 0x7F`, `0x7F` = NaN -> `0.0`, max finite `0x7E` = `448.0`).
static UE4M3_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i: usize = 0;
    while i < 256 {
        let mag = (i as u8) & 0x7F;
        let exp = (mag >> 3) & 0x0F;
        let mant = mag & 0x07;
        table[i] = if (exp == 0 && mant == 0) || (exp == 0x0F && mant == 0x07) {
            0.0
        } else if exp == 0 {
            (mant as f32) * (0.015625f32 / 8.0)
        } else {
            let f32_bits = ((exp as u32 + 120) << 23) | ((mant as u32) << 20);
            f32::from_bits(f32_bits)
        };
        i += 1;
    }
    table
};

/// Errors produced by `DFloat4` encoding, decoding, quantization, or cluster-delta compression.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum DFloat4Error {
    /// Matrix dimensions violate `NVFP4` or `DFloat4` alignment invariants.
    #[error("invalid dimensions [{n}, {k}]: {reason}")]
    InvalidDimensions {
        /// Number of matrix rows.
        n: usize,
        /// Number of matrix columns.
        k: usize,
        /// Explanation of the violated invariant.
        reason: &'static str,
    },

    /// Provided byte or element slice length does not match `[n, k]`.
    #[error("{field} buffer length mismatch: expected {expected}, got {actual}")]
    BufferLengthMismatch {
        /// Buffer identifier.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },

    /// Invalid cluster count or empty expert slice in cross-expert cluster-delta compression.
    #[error("invalid cluster config: {num_experts} experts with {num_clusters} clusters")]
    InvalidClusterConfig {
        /// Number of experts provided.
        num_experts: usize,
        /// Number of shared clusters requested.
        num_clusters: usize,
    },

    /// Input FP32 weight slice contains `NaN` or `Inf`.
    #[error("non-finite weight encountered at flat index {index}")]
    NonFiniteWeight {
        /// Flat element index of the non-finite value.
        index: usize,
    },

    /// Serialized `DFloat4` bitstream or codebook failed structural validation.
    #[error("corrupt dfloat4 bitstream: {reason}")]
    CorruptBitstream {
        /// Validation failure reason.
        reason: &'static str,
    },
}

/// Converts a raw 4-bit `E2M1` nibble (`0x0..=0xF`) to `f32` (`-0.0` maps to `+0.0`).
#[inline]
#[must_use]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[usize::from(nibble & 0x0F)]
}

/// Canonicalizes a single 4-bit `E2M1` nibble by mapping `-0.0 (0x8)` to `+0.0 (0x0)`.
#[inline]
#[must_use]
pub const fn canonicalize_e2m1_nibble(nibble: u8) -> u8 {
    let nib = nibble & 0x0F;
    if nib == 0x08 { 0x00 } else { nib }
}

/// Branchless SWAR canonicalization of `-0.0 (0x8) -> +0.0 (0x0)` across 2 packed `E2M1` nibbles.
#[inline]
#[must_use]
pub const fn canonicalize_e2m1_byte(byte: u8) -> u8 {
    let m = byte & 0x77;
    byte & (m.wrapping_add(0x77) | 0x77)
}

/// Branchless SWAR canonicalization across 8 packed `E2M1` nibbles in a `u32` word.
#[inline]
#[must_use]
pub const fn canonicalize_e2m1_u32(word: u32) -> u32 {
    let m = word & 0x7777_7777;
    word & (m.wrapping_add(0x7777_7777) | 0x7777_7777)
}

/// Converts a `UE4M3` byte to `f32` via table lookup (`NaN` `0x7F` maps to `0.0`).
#[inline]
#[must_use]
pub fn ue4m3_to_f32(byte: u8) -> f32 {
    UE4M3_LUT[usize::from(byte)]
}

/// Converts a non-negative `f32` scale factor to the nearest finite `UE4M3` byte (`0x00..=0x7E`).
#[inline]
#[must_use]
pub fn f32_to_ue4m3_rn(val: f32) -> u8 {
    if val.is_nan() || val <= 0.0 {
        return 0x00;
    }
    if val >= 448.0 {
        return 0x7E;
    }
    // Binary search over the monotonically increasing 127 finite UE4M3 entries `0x00..=0x7E`.
    let mut lo: usize = 0;
    let mut hi: usize = 0x7E;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if UE4M3_LUT[mid] < val {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return 0;
    }
    let prev = lo - 1;
    let diff_prev = val - UE4M3_LUT[prev];
    let diff_curr = UE4M3_LUT[lo] - val;
    if diff_prev < diff_curr || (diff_prev == diff_curr && (prev & 1) == 0) {
        prev as u8
    } else {
        lo as u8
    }
}

/// Quantizes a single scaled float `x` to its nearest canonical 4-bit `E2M1` nibble (`0x8` excluded).
#[inline]
#[must_use]
pub fn f32_to_canonical_e2m1_rn(x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    let abs_x = x.abs();
    // Exact round-to-nearest-even thresholds on `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`:
    //   midpoints: 0.25 (even=0), 0.75 (even=2 -> 1.0), 1.25 (even=2 -> 1.0),
    //              1.75 (even=4 -> 2.0), 2.5 (even=4 -> 2.0), 3.5 (even=6 -> 4.0), 5.0 (even=6 -> 4.0).
    let mag: u8 = if abs_x <= 0.25 {
        0
    } else if abs_x < 0.75 {
        1
    } else if abs_x <= 1.25 {
        2
    } else if abs_x < 1.75 {
        3
    } else if abs_x <= 2.5 {
        4
    } else if abs_x < 3.5 {
        5
    } else if abs_x <= 5.0 {
        6
    } else {
        7
    };
    if mag == 0 {
        0
    } else if x.is_sign_negative() {
        mag | 0x08
    } else {
        mag
    }
}

/// Maps a packed `E2M1x2` byte into its compact `0..225` symbol index after `-0.0 -> +0.0` canonicalization.
#[inline]
#[must_use]
pub const fn pack_e2m1_pair_symbol(byte: u8) -> u8 {
    let canon = canonicalize_e2m1_byte(byte);
    let lo = canon & 0x0F;
    let hi = (canon >> 4) & 0x0F;
    let lo_sym = if lo > 8 { lo - 1 } else { lo };
    let hi_sym = if hi > 8 { hi - 1 } else { hi };
    lo_sym + 15 * hi_sym
}

/// Unpacks a `0..225` nibble-pair symbol directly to its canonical packed `E2M1x2` byte.
#[inline]
#[must_use]
pub const fn unpack_e2m1_pair_symbol(sym: u8) -> u8 {
    let lo_sym = sym % 15;
    let hi_sym = sym / 15;
    let lo = if lo_sym >= 8 { lo_sym + 1 } else { lo_sym };
    let hi = if hi_sym >= 8 { hi_sym + 1 } else { hi_sym };
    lo | (hi << 4)
}

/// Host representation of a hardware `NVFP4` weight matrix (`[N, K]`).
#[derive(Debug, Clone, PartialEq)]
pub struct NvFp4Tensor {
    n: usize,
    k: usize,
    packed_e2m1: Vec<u8>,
    scales_ue4m3: Vec<u8>,
    weight_scale_2: f32,
}

impl NvFp4Tensor {
    /// Validates and constructs an [`NvFp4Tensor`] from raw packed `E2M1` bytes and `UE4M3` block scales.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error::InvalidDimensions`] if `n == 0`, `k == 0`, or `k % 16 != 0`,
    /// or [`DFloat4Error::BufferLengthMismatch`] if buffer lengths do not match `[n, k]`.
    pub fn try_new(
        n: usize,
        k: usize,
        packed_e2m1: Vec<u8>,
        scales_ue4m3: Vec<u8>,
        weight_scale_2: f32,
    ) -> Result<Self, DFloat4Error> {
        if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(DFloat4Error::InvalidDimensions {
                n,
                k,
                reason: "NVFP4 requires n > 0, k > 0, and k % 16 == 0",
            });
        }
        let expected_packed = n
            .checked_mul(k / 2)
            .ok_or(DFloat4Error::InvalidDimensions {
                n,
                k,
                reason: "packed byte count overflow",
            })?;
        if packed_e2m1.len() != expected_packed {
            return Err(DFloat4Error::BufferLengthMismatch {
                field: "packed_e2m1",
                expected: expected_packed,
                actual: packed_e2m1.len(),
            });
        }
        let expected_scales =
            n.checked_mul(k / NVFP4_GROUP_SIZE)
                .ok_or(DFloat4Error::InvalidDimensions {
                    n,
                    k,
                    reason: "scale byte count overflow",
                })?;
        if scales_ue4m3.len() != expected_scales {
            return Err(DFloat4Error::BufferLengthMismatch {
                field: "scales_ue4m3",
                expected: expected_scales,
                actual: scales_ue4m3.len(),
            });
        }
        if !weight_scale_2.is_finite() {
            return Err(DFloat4Error::NonFiniteWeight { index: 0 });
        }
        Ok(Self {
            n,
            k,
            packed_e2m1,
            scales_ue4m3,
            weight_scale_2,
        })
    }

    /// Number of rows (`N`).
    #[inline]
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Number of columns (`K`).
    #[inline]
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Total logical scalar weight count (`N * K`).
    #[inline]
    #[must_use]
    pub const fn num_weights(&self) -> usize {
        self.n * self.k
    }

    /// Packed `E2M1x2` payload bytes (`[N, K / 2]`).
    #[inline]
    #[must_use]
    pub fn packed_e2m1(&self) -> &[u8] {
        &self.packed_e2m1
    }

    /// Per-16-element `UE4M3` scale bytes (`[N, K / 16]`).
    #[inline]
    #[must_use]
    pub fn scales_ue4m3(&self) -> &[u8] {
        &self.scales_ue4m3
    }

    /// Per-tensor FP32 global multiplier (`weight_scale_2`).
    #[inline]
    #[must_use]
    pub const fn weight_scale_2(&self) -> f32 {
        self.weight_scale_2
    }

    /// Returns a copy with all `-0.0 (0x8)` `E2M1` nibbles canonicalized to `+0.0 (0x0)`.
    #[must_use]
    pub fn canonicalize(&self) -> Self {
        let packed_e2m1 = self
            .packed_e2m1
            .iter()
            .map(|&b| canonicalize_e2m1_byte(b))
            .collect();
        Self {
            n: self.n,
            k: self.k,
            packed_e2m1,
            scales_ue4m3: self.scales_ue4m3.clone(),
            weight_scale_2: self.weight_scale_2,
        }
    }

    /// Raw uncompressed bits per weight (`4.50` + `32 / (N*K)` for `weight_scale_2`).
    #[inline]
    #[must_use]
    pub fn raw_bits_per_weight(&self) -> f64 {
        let total_bytes = self.packed_e2m1.len() + self.scales_ue4m3.len() + 4;
        (total_bytes as f64 * 8.0) / (self.num_weights() as f64)
    }

    /// Computes exact `Atlas-TS4E-128` compressed bits per weight (4-bit modal offset + 16-bit exceptions).
    ///
    /// Matches Flux Engine's `ts4e128_encode_host` (`K % 32 == 0` and `N % 128 == 0`), returning
    /// `None` if dimensions do not satisfy `TS4E-128` tile alignment.
    #[must_use]
    pub fn ts4e128_bits_per_weight(&self) -> Option<f64> {
        if !self.k.is_multiple_of(32) || !self.n.is_multiple_of(128) {
            return None;
        }
        let k16 = self.k / NVFP4_GROUP_SIZE;
        let num_k32 = self.k / 32;
        let n_tiles = self.n / 128;
        let num_bkts = num_k32 * n_tiles;
        let nibbles_bytes = num_k32 * self.n;
        let page_bases_len = ((num_bkts >> 7) + 4) & !3;
        let bkt_off_bytes_aligned = ((num_bkts + 1) * 2 + 15) & !15;
        let header_and_nibbles =
            nibbles_bytes + self.n + page_bases_len * 4 + bkt_off_bytes_aligned;

        let mut total_exc = 0usize;
        for row in 0..self.n {
            let mut hist = [0u32; 256];
            let slice = &self.scales_ue4m3[row * k16..(row + 1) * k16];
            for &val in slice {
                hist[usize::from(val)] += 1;
            }
            let mut win: u32 = hist[..15].iter().sum();
            let mut best_cnt = win;
            for b in 1usize..=241 {
                win = win + hist[b + 14] - hist[b - 1];
                if win > best_cnt {
                    best_cnt = win;
                }
            }
            total_exc += k16 - best_cnt as usize;
        }
        let exc_bytes_aligned = (total_exc * 2 + 15) & !15;
        let scale_blob_bytes = header_and_nibbles + exc_bytes_aligned;
        let total_bytes = self.packed_e2m1.len() + scale_blob_bytes + 4;
        Some((total_bytes as f64 * 8.0) / (self.num_weights() as f64))
    }

    /// Dequantizes the `NVFP4` tensor to row-major FP32 (`[N, K]`).
    ///
    /// Zero nibbles (`+0.0` and `-0.0`) always produce exact `+0.0f32` (`0x0000_0000`).
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n * self.k];
        let half_k = self.k / 2;
        let num_groups = self.k / NVFP4_GROUP_SIZE;
        let s2 = self.weight_scale_2;

        for r in 0..self.n {
            let row_packed = &self.packed_e2m1[r * half_k..(r + 1) * half_k];
            let row_scales = &self.scales_ue4m3[r * num_groups..(r + 1) * num_groups];
            let out_row = &mut out[r * self.k..(r + 1) * self.k];
            for (g, &sb) in row_scales.iter().enumerate() {
                let eff_scale = ue4m3_to_f32(sb) * s2;
                let p_slice = &row_packed[g * 8..(g + 1) * 8];
                let o_slice = &mut out_row[g * 16..(g + 1) * 16];
                for (j, &byte) in p_slice.iter().enumerate() {
                    let lo = e2m1_to_f32(byte & 0x0F);
                    let hi = e2m1_to_f32((byte >> 4) & 0x0F);
                    o_slice[j * 2] = if lo == 0.0 { 0.0 } else { lo * eff_scale };
                    o_slice[j * 2 + 1] = if hi == 0.0 { 0.0 } else { hi * eff_scale };
                }
            }
        }
        out
    }

    /// Quantizes row-major FP32 weights (`[N, K]`) to canonical `NVFP4` (`E2M1` + `UE4M3` + `weight_scale_2`)
    /// with per-group local `UE4M3` MSE search and closed-form Rayleigh `weight_scale_2` refinement.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if dimensions are invalid, `weights.len() != n * k`, or any entry is non-finite.
    pub fn quantize_f32(weights: &[f32], n: usize, k: usize) -> Result<Self, DFloat4Error> {
        Self::quantize_f32_entropy_constrained(weights, n, k, 0.0)
    }

    /// Quantizes row-major FP32 weights (`[N, K]`) to hardware-native `NVFP4` (`E2M1` + `UE4M3`)
    /// using Lagrangian Entropy-Constrained Scalar Quantization (`min ||w - s*q||_2^2 + lambda * R(q, s)`).
    ///
    /// When `lambda_rate == 0.0`, performs unconstrained minimum-MSE `NVFP4` quantization.
    /// When `lambda_rate > 0.0` (relative rate penalty scaled by weight mean-square $\sigma_w^2$),
    /// exploits `UE4M3 × E2M1` multiplicative overcompleteness and deadzone shrinkage plus
    /// closed-form Rayleigh `weight_scale_2` de-biasing to smoothly trade `DFloat4` bitrate
    /// (`4.15 bpw -> 2.0 bpw`) against SQNR while keeping 100% native `NVFP4` Tensor Core format.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if dimensions are invalid, `weights.len() != n * k`, or any entry is non-finite.
    pub fn quantize_f32_entropy_constrained(
        weights: &[f32],
        n: usize,
        k: usize,
        lambda_rate: f32,
    ) -> Result<Self, DFloat4Error> {
        if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(DFloat4Error::InvalidDimensions {
                n,
                k,
                reason: "NVFP4 quantization requires n > 0, k > 0, and k % 16 == 0",
            });
        }
        let total = n.checked_mul(k).ok_or(DFloat4Error::InvalidDimensions {
            n,
            k,
            reason: "element count overflow",
        })?;
        if weights.len() != total {
            return Err(DFloat4Error::BufferLengthMismatch {
                field: "weights",
                expected: total,
                actual: weights.len(),
            });
        }

        let mut max_abs = 0.0f32;
        let mut sum_sq = 0.0f64;
        for (idx, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(DFloat4Error::NonFiniteWeight { index: idx });
            }
            let a = w.abs();
            if a > max_abs {
                max_abs = a;
            }
            sum_sq += f64::from(w) * f64::from(w);
        }

        let half_k = k / 2;
        let num_groups = k / NVFP4_GROUP_SIZE;
        if max_abs == 0.0 {
            return Ok(Self {
                n,
                k,
                packed_e2m1: vec![0u8; n * half_k],
                scales_ue4m3: vec![0u8; n * num_groups],
                weight_scale_2: 1.0,
            });
        }

        let use_ec = lambda_rate > 0.0;
        // Modest 2x headroom avoids clipping UE4M3 at 448.0 when testing +1..+6 scale steps,
        // while preserving full upper-mantissa E2M1 resolution (`{2, 3, 4, 6}`) on large weights.
        let headroom = if use_ec { 2.0f64 } else { 1.0f64 };
        let mut scale2 =
            (((headroom * f64::from(max_abs)) / (448.0 * 6.0)) as f32).max(f32::MIN_POSITIVE);
        let sigma2 = sum_sq / (total as f64);
        let lam = f64::from(lambda_rate.max(0.0)) * sigma2;

        let mut s_init = vec![0u8; n * num_groups];
        let mut row_modes = vec![0u8; n];
        for r in 0..n {
            let mut hist = [0u32; 256];
            for g in 0..num_groups {
                let grp = &weights[(r * k + g * 16)..(r * k + (g + 1) * 16)];
                let mut g_amax = 0.0f32;
                for &v in grp {
                    let av = v.abs();
                    if av > g_amax {
                        g_amax = av;
                    }
                }
                let sb = f32_to_ue4m3_rn((f64::from(g_amax) / (6.0 * f64::from(scale2))) as f32);
                s_init[r * num_groups + g] = sb;
                hist[usize::from(sb)] += 1;
            }
            row_modes[r] = argmax_u32_256(&hist);
        }

        let mut q_syms = vec![0u8; total];
        let mut scales = s_init.clone();

        if !use_ec {
            // Unconstrained MSE-optimal NVFP4: test local UE4M3 neighborhood [-1, 0, +1, +2] around amax/6.
            for r in 0..n {
                let mode_sb = row_modes[r];
                for g in 0..num_groups {
                    let grp = &weights[(r * k + g * 16)..(r * k + (g + 1) * 16)];
                    let base_sb = s_init[r * num_groups + g];
                    if base_sb == 0 {
                        scales[r * num_groups + g] = mode_sb;
                        continue;
                    }
                    let mut best_err = f64::INFINITY;
                    let mut best_sb = base_sb;
                    let mut best_q = [0u8; 16];
                    let lo_sb = base_sb.saturating_sub(1).max(1);
                    let hi_sb = (base_sb + 2).min(0x7E);
                    for cand_sb in lo_sb..=hi_sb {
                        let es = f64::from(ue4m3_to_f32(cand_sb)) * f64::from(scale2);
                        let mut err = 0.0f64;
                        let mut cq = [0u8; 16];
                        for i in 0..16 {
                            let gi = f64::from(grp[i]);
                            let nib = f32_to_canonical_e2m1_rn((gi / es) as f32);
                            let sym = if nib > 8 { nib - 1 } else { nib };
                            cq[i] = sym;
                            let diff = gi - es * f64::from(E2M1_CANON15_VALS[usize::from(sym)]);
                            err += diff * diff;
                        }
                        if err < best_err {
                            best_err = err;
                            best_sb = cand_sb;
                            best_q = cq;
                        }
                    }
                    if best_q.iter().all(|&q| q == 0) {
                        best_sb = mode_sb;
                    }
                    scales[r * num_groups + g] = best_sb;
                    q_syms[(r * k + g * 16)..(r * k + (g + 1) * 16)].copy_from_slice(&best_q);
                }
            }
        } else {
            // Exact 2D `225`-symbol nibble-pair Lagrangian ECSQ:
            // Minimizes `(v0 - es*q0)^2 + (v1 - es*q1)^2 + lam * pair_bits[s0 + 15*s1]`
            // so `(0, 0)` nibble pairs converge to their true 1-bit (`0.50 bpw`) Huffman cost
            // while large weights retain full 15-level E2M1 precision!
            let mut pair_bits = [8.0f64; DFLOAT4_PAIR_SYMBOLS];
            pair_bits[0] = 1.0;
            let mut s_bits = [5.0f64; DFLOAT4_SCALE_SYMBOLS];
            s_bits[0] = 0.5;
            const CAND_OFFSETS: [i16; 7] = [-2, -1, 0, 1, 2, 4, 6];

            let candidate_syms_for = |v: f32, es: f64| -> ([u8; 4], usize) {
                let nib = f32_to_canonical_e2m1_rn((f64::from(v) / es) as f32);
                let nearest = if nib > 8 { nib - 1 } else { nib };
                let unit_sym = if v >= 0.0 { 1u8 } else { 8u8 };
                if nearest == 0 {
                    ([0, 0, 0, 0], 1)
                } else if nearest == unit_sym {
                    ([0, nearest, 0, 0], 2)
                } else if nearest == unit_sym + 1 {
                    ([0, unit_sym, nearest, 0], 3)
                } else {
                    ([0, unit_sym, nearest - 1, nearest], 4)
                }
            };

            for _iter in 0..3 {
                let mut pair_counts = [1u64; DFLOAT4_PAIR_SYMBOLS];
                for r in 0..n {
                    let mode_sb = row_modes[r];
                    for g in 0..num_groups {
                        let grp = &weights[(r * k + g * 16)..(r * k + (g + 1) * 16)];
                        let init_sb = s_init[r * num_groups + g];

                        // Candidate 0: all-zero 16-element block (`8` `(0,0)` pairs + `delta_scale == 0`).
                        let mut best_j = grp
                            .iter()
                            .map(|&v| {
                                let vf = f64::from(v);
                                vf * vf
                            })
                            .sum::<f64>()
                            + lam * (s_bits[0] + 8.0 * pair_bits[0]);
                        let mut best_sb = mode_sb;
                        let mut best_q = [0u8; 16];

                        let mut cands = [0u8; 8];
                        let mut n_cands = 0usize;
                        if mode_sb > 0 {
                            cands[n_cands] = mode_sb;
                            n_cands += 1;
                        }
                        if init_sb > 0 {
                            for &doff in &CAND_OFFSETS {
                                let cs = (i16::from(init_sb) + doff).clamp(1, 0x7E) as u8;
                                if !cands[..n_cands].contains(&cs) {
                                    cands[n_cands] = cs;
                                    n_cands += 1;
                                }
                            }
                        }

                        for &cand_sb in &cands[..n_cands] {
                            let es = f64::from(ue4m3_to_f32(cand_sb)) * f64::from(scale2);
                            let ds = cand_sb.wrapping_sub(mode_sb);
                            let mut j_cost = lam * s_bits[usize::from(ds)];
                            let mut cq = [0u8; 16];

                            for p_idx in 0..8 {
                                let v0 = grp[p_idx * 2];
                                let v1 = grp[p_idx * 2 + 1];
                                let v0_f64 = f64::from(v0);
                                let v1_f64 = f64::from(v1);
                                let (c0s, n0) = candidate_syms_for(v0, es);
                                let (c1s, n1) = candidate_syms_for(v1, es);

                                let mut best_pair_cost = f64::INFINITY;
                                let mut bs0 = 0u8;
                                let mut bs1 = 0u8;
                                for &s0 in &c0s[..n0] {
                                    let d0 =
                                        v0_f64 - es * f64::from(E2M1_CANON15_VALS[usize::from(s0)]);
                                    let e0 = d0 * d0;
                                    for &s1 in &c1s[..n1] {
                                        let d1 = v1_f64
                                            - es * f64::from(E2M1_CANON15_VALS[usize::from(s1)]);
                                        let p_sym = usize::from(s0) + 15 * usize::from(s1);
                                        let cost = e0 + d1 * d1 + lam * pair_bits[p_sym];
                                        if cost < best_pair_cost {
                                            best_pair_cost = cost;
                                            bs0 = s0;
                                            bs1 = s1;
                                        }
                                    }
                                }
                                cq[p_idx * 2] = bs0;
                                cq[p_idx * 2 + 1] = bs1;
                                j_cost += best_pair_cost;
                            }

                            if j_cost < best_j {
                                best_j = j_cost;
                                best_sb = if cq.iter().all(|&q| q == 0) {
                                    mode_sb
                                } else {
                                    cand_sb
                                };
                                best_q = cq;
                            }
                        }

                        scales[r * num_groups + g] = best_sb;
                        let dst = &mut q_syms[(r * k + g * 16)..(r * k + (g + 1) * 16)];
                        dst.copy_from_slice(&best_q);
                        for p_idx in 0..8 {
                            let p_sym = usize::from(best_q[p_idx * 2])
                                + 15 * usize::from(best_q[p_idx * 2 + 1]);
                            pair_counts[p_sym] += 1;
                        }
                    }
                }

                // Update empirical 2D nibble-pair & scale-delta self-information bit estimates (clamped >= 1.0 bit).
                let p_total = pair_counts.iter().sum::<u64>() as f64;
                for (ps, &cnt) in pair_counts.iter().enumerate() {
                    pair_bits[ps] = (-((cnt as f64) / p_total).log2()).max(1.0);
                }
                let mut s_counts = [1u64; DFLOAT4_SCALE_SYMBOLS];
                for r in 0..n {
                    let mut hist = [0u32; 256];
                    let row_sc = &scales[r * num_groups..(r + 1) * num_groups];
                    for &sb in row_sc {
                        hist[usize::from(sb)] += 1;
                    }
                    let mode_sb = argmax_u32_256(&hist);
                    row_modes[r] = mode_sb;
                    for &sb in row_sc {
                        s_counts[usize::from(sb.wrapping_sub(mode_sb))] += 1;
                    }
                }
                let s_total = s_counts.iter().sum::<u64>() as f64;
                for (ds, &cnt) in s_counts.iter().enumerate() {
                    s_bits[ds] = (-((cnt as f64) / s_total).log2()).max(1.0);
                }
            }
        }

        // Pack canonical 15-state symbols into E2M1x2 bytes and apply closed-form Rayleigh `scale2` update
        // (`min_{s2} ||W - s2 * Q||_F^2 => s2* = <W, Q> / ||Q||_F^2`), removing shrinkage bias at 0 extra bits!
        let mut packed_e2m1 = vec![0u8; n * half_k];
        let mut dot_wq = 0.0f64;
        let mut dot_qq = 0.0f64;
        for r in 0..n {
            for g in 0..num_groups {
                let sb_val = f64::from(ue4m3_to_f32(scales[r * num_groups + g]));
                for j in 0..8 {
                    let idx0 = r * k + g * 16 + j * 2;
                    let s0 = usize::from(q_syms[idx0]);
                    let s1 = usize::from(q_syms[idx0 + 1]);
                    let nib0 = E2M1_CANON15_NIBBLES[s0];
                    let nib1 = E2M1_CANON15_NIBBLES[s1];
                    packed_e2m1[r * half_k + g * 8 + j] = nib0 | (nib1 << 4);

                    let q0 = sb_val * f64::from(E2M1_CANON15_VALS[s0]);
                    let q1 = sb_val * f64::from(E2M1_CANON15_VALS[s1]);
                    dot_wq += f64::from(weights[idx0]) * q0 + f64::from(weights[idx0 + 1]) * q1;
                    dot_qq += q0 * q0 + q1 * q1;
                }
            }
        }
        if dot_qq > 1e-30 && dot_wq > 0.0 {
            let s2 = (dot_wq / dot_qq) as f32;
            if s2.is_finite() && s2 > 0.0 {
                scale2 = s2;
            }
        }

        Ok(Self {
            n,
            k,
            packed_e2m1,
            scales_ue4m3: scales,
            weight_scale_2: scale2,
        })
    }
}

#[inline]
fn argmax_u32_256(hist: &[u32; 256]) -> u8 {
    let mut best_idx = 0u8;
    let mut best_cnt = hist[0];
    for (i, &cnt) in hist.iter().enumerate().skip(1) {
        if cnt > best_cnt {
            best_cnt = cnt;
            best_idx = i as u8;
        }
    }
    best_idx
}

// ── Package-Merge Bounded-Length Canonical Huffman & SRAM LUTs ──

#[derive(Clone, Copy)]
struct PmNode {
    weight: u64,
    is_pkg: bool,
    leaf_sym: u16,
    left: u32,
    right: u32,
}

/// Computes exact optimal prefix codeword lengths subject to `1 <= L_i <= max_bits`
/// using the Larmore-Przytycka Package-Merge algorithm (`O(A * max_bits)`).
///
/// Symbols with `freqs[i] == 0` receive length `0`.
/// Guarantees Kraft's equality $\sum_{i: L_i > 0} 2^{-L_i} = 1$ whenever at least 2 symbols are active.
#[must_use]
pub fn build_bounded_huffman_lengths(freqs: &[u64], max_bits: u8) -> Vec<u8> {
    assert!(
        (1..=15).contains(&max_bits),
        "max_bits must be in 1..=15, got {max_bits}"
    );
    assert!(
        freqs.len() <= (1usize << max_bits),
        "alphabet size {} exceeds 2^{max_bits}",
        freqs.len()
    );

    let mut lengths = vec![0u8; freqs.len()];
    let mut active: Vec<(u64, u16)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(sym, &f)| (f > 0).then_some((f, sym as u16)))
        .collect();

    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        lengths[usize::from(active[0].1)] = 1;
        return lengths;
    }

    active.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let m = active.len();

    // Arena of previous level nodes so packages can expand exact leaf multiplicities cleanly.
    // Worst-case node count for `m <= 32768, max_bits <= 15` is `<= 29 * 32768 < 1_000_000`,
    // which overflows `u16` (65_535) but fits comfortably in `u32`.
    let mut arena: Vec<PmNode> = Vec::with_capacity(m * usize::from(max_bits) * 2);
    let mut curr_level: Vec<u32> = Vec::with_capacity(2 * m);

    for &(w, sym) in &active {
        let id = u32::try_from(arena.len()).expect("Package-Merge arena index fits u32");
        arena.push(PmNode {
            weight: w,
            is_pkg: false,
            leaf_sym: sym,
            left: 0,
            right: 0,
        });
        curr_level.push(id);
    }

    for _depth in 2..=max_bits {
        let num_pkgs = curr_level.len() / 2;
        let mut pkgs: Vec<u32> = Vec::with_capacity(num_pkgs);
        for p in 0..num_pkgs {
            let l = curr_level[2 * p];
            let r = curr_level[2 * p + 1];
            let w = arena[l as usize]
                .weight
                .saturating_add(arena[r as usize].weight);
            let id = u32::try_from(arena.len()).expect("Package-Merge arena index fits u32");
            arena.push(PmNode {
                weight: w,
                is_pkg: true,
                leaf_sym: 0,
                left: l,
                right: r,
            });
            pkgs.push(id);
        }

        // Merge sorted `active` leaves with sorted `pkgs` (leaves win ties for shallower worst-case depth).
        let mut next_level: Vec<u32> = Vec::with_capacity(m + num_pkgs);
        let mut li = 0usize;
        let mut pi = 0usize;
        while li < m && pi < pkgs.len() {
            let (lw, lsym) = active[li];
            let pw = arena[pkgs[pi] as usize].weight;
            if lw <= pw {
                let id = u32::try_from(arena.len()).expect("Package-Merge arena index fits u32");
                arena.push(PmNode {
                    weight: lw,
                    is_pkg: false,
                    leaf_sym: lsym,
                    left: 0,
                    right: 0,
                });
                next_level.push(id);
                li += 1;
            } else {
                next_level.push(pkgs[pi]);
                pi += 1;
            }
        }
        while li < m {
            let (lw, lsym) = active[li];
            let id = u32::try_from(arena.len()).expect("Package-Merge arena index fits u32");
            arena.push(PmNode {
                weight: lw,
                is_pkg: false,
                leaf_sym: lsym,
                left: 0,
                right: 0,
            });
            next_level.push(id);
            li += 1;
        }
        while pi < pkgs.len() {
            next_level.push(pkgs[pi]);
            pi += 1;
        }
        curr_level = next_level;
    }

    // Select the minimum-weight `2*m - 2` items at `max_bits` and count leaf occurrences.
    let take_count = 2 * m - 2;
    let mut stack: Vec<u32> = curr_level[..take_count].to_vec();
    while let Some(node_id) = stack.pop() {
        let node = arena[node_id as usize];
        if node.is_pkg {
            stack.push(node.left);
            stack.push(node.right);
        } else {
            lengths[usize::from(node.leaf_sym)] += 1;
        }
    }

    debug_assert_eq!(
        lengths
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u32 << (max_bits - l))
            .sum::<u32>(),
        1u32 << max_bits,
        "Package-Merge Kraft completeness violated"
    );

    lengths
}

/// LSB-first canonical codeword entry `(lsb_code, bit_len)` for encoder bit-packing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CanonicalCode {
    /// Reversed LSB-first canonical codeword bits (`0 .. (1 << len)`).
    pub lsb_code: u16,
    /// Codeword bit length (`0` if symbol unused, else `1..=max_bits`).
    pub len: u8,
}

fn build_canonical_codes_and_lut<F>(
    code_lens: &[u8],
    max_bits: u8,
    lut_out: &mut [u16],
    payload_fn: F,
) -> Result<Vec<CanonicalCode>, DFloat4Error>
where
    F: Fn(usize) -> u8,
{
    let lut_size = 1usize << max_bits;
    assert_eq!(lut_out.len(), lut_size, "LUT slice size mismatch");

    let mut active: Vec<(u8, usize)> = Vec::new();
    for (sym, &len) in code_lens.iter().enumerate() {
        if len > max_bits {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "huffman codeword length exceeds max_bits",
            });
        }
        if len > 0 {
            active.push((len, sym));
        }
    }

    let mut codes = vec![CanonicalCode::default(); code_lens.len()];
    if active.is_empty() {
        lut_out.fill(0x0100);
        return Ok(codes);
    }
    if active.len() == 1 {
        let (len, sym) = active[0];
        if len != 1 {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "single-symbol canonical tree must have code length 1",
            });
        }
        codes[sym] = CanonicalCode {
            lsb_code: 0,
            len: 1,
        };
        let entry = (1u16 << 8) | u16::from(payload_fn(sym));
        lut_out.fill(entry);
        return Ok(codes);
    }

    active.sort_by(|a, b| match a.0.cmp(&b.0) {
        Ordering::Equal => a.1.cmp(&b.1),
        ord => ord,
    });

    let mut kraft: u32 = 0;
    for &(len, _) in &active {
        kraft += 1u32 << (max_bits - len);
    }
    if kraft != (1u32 << max_bits) {
        return Err(DFloat4Error::CorruptBitstream {
            reason: "huffman code lengths violate Kraft completeness",
        });
    }

    let mut msb_code: u32 = 0;
    let mut prev_len: u8 = 0;
    for &(len, sym) in &active {
        msb_code <<= len - prev_len;
        let lsb_code = (msb_code as u16).reverse_bits() >> (16 - len);
        codes[sym] = CanonicalCode { lsb_code, len };

        let entry = (u16::from(len) << 8) | u16::from(payload_fn(sym));
        let suffix_count = 1usize << (max_bits - len);
        let step = 1usize << len;
        let base = usize::from(lsb_code);
        for s in 0..suffix_count {
            lut_out[base + s * step] = entry;
        }

        msb_code += 1;
        prev_len = len;
    }

    Ok(codes)
}

/// Compact `481`-byte canonical Huffman codebook for `DFloat4` (`225` `E2M1` pairs + `256` `UE4M3` deltas).
///
/// Expands deterministically into a `4 KB` `E2M1` SRAM LUT (`[u16; 2048]`) and a `2 KB`
/// `UE4M3` scale-delta SRAM LUT (`[u16; 1024]`) on both CPU and GPU (`smem`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFloat4Codebook {
    e2m1_code_lens: [u8; DFLOAT4_PAIR_SYMBOLS],
    scale_code_lens: [u8; DFLOAT4_SCALE_SYMBOLS],
}

impl DFloat4Codebook {
    /// Serialized size of a [`DFloat4Codebook`] in bytes (`225 + 256 = 481` bytes).
    pub const SERIALIZED_BYTES: usize = DFLOAT4_PAIR_SYMBOLS + DFLOAT4_SCALE_SYMBOLS;

    /// Constructs a [`DFloat4Codebook`] from empirical symbol frequency histograms.
    #[must_use]
    pub fn from_frequencies(
        pair_freqs: &[u64; DFLOAT4_PAIR_SYMBOLS],
        scale_delta_freqs: &[u64; DFLOAT4_SCALE_SYMBOLS],
    ) -> Self {
        let e2m1_vec = build_bounded_huffman_lengths(pair_freqs, DFLOAT4_MAX_E2M1_CODE_BITS);
        let scale_vec =
            build_bounded_huffman_lengths(scale_delta_freqs, DFLOAT4_MAX_SCALE_CODE_BITS);
        let mut e2m1_code_lens = [0u8; DFLOAT4_PAIR_SYMBOLS];
        let mut scale_code_lens = [0u8; DFLOAT4_SCALE_SYMBOLS];
        e2m1_code_lens.copy_from_slice(&e2m1_vec);
        scale_code_lens.copy_from_slice(&scale_vec);
        Self {
            e2m1_code_lens,
            scale_code_lens,
        }
    }

    /// Validates and constructs a [`DFloat4Codebook`] from serialized codeword length arrays.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error::CorruptBitstream`] if codeword lengths fail Kraft validation.
    pub fn try_from_code_lens(
        e2m1_code_lens: [u8; DFLOAT4_PAIR_SYMBOLS],
        scale_code_lens: [u8; DFLOAT4_SCALE_SYMBOLS],
    ) -> Result<Self, DFloat4Error> {
        let cb = Self {
            e2m1_code_lens,
            scale_code_lens,
        };
        let _ = cb.build_e2m1_sram_lut()?;
        let _ = cb.build_scale_sram_lut()?;
        Ok(cb)
    }

    /// Codeword lengths (`0..=11`) for the 225 canonical `E2M1x2` nibble-pair symbols.
    #[inline]
    #[must_use]
    pub const fn e2m1_code_lens(&self) -> &[u8; DFLOAT4_PAIR_SYMBOLS] {
        &self.e2m1_code_lens
    }

    /// Codeword lengths (`0..=10`) for the 256 `UE4M3` modal-base delta symbols.
    #[inline]
    #[must_use]
    pub const fn scale_code_lens(&self) -> &[u8; DFLOAT4_SCALE_SYMBOLS] {
        &self.scale_code_lens
    }

    /// Expands the `2048`-entry `u16` (`4 KB`) GPU `smem` lookup table for `E2M1x2` decoding.
    ///
    /// Each entry packs `(code_len << 8) | canonical_packed_e2m1_byte`.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error::CorruptBitstream`] if `e2m1_code_lens` is invalid.
    pub fn build_e2m1_sram_lut(&self) -> Result<[u16; DFLOAT4_E2M1_LUT_LEN], DFloat4Error> {
        let mut lut = [0u16; DFLOAT4_E2M1_LUT_LEN];
        let _ = build_canonical_codes_and_lut(
            &self.e2m1_code_lens,
            DFLOAT4_MAX_E2M1_CODE_BITS,
            &mut lut,
            |sym| unpack_e2m1_pair_symbol(sym as u8),
        )?;
        Ok(lut)
    }

    /// Expands the `1024`-entry `u16` (`2 KB`) GPU `smem` lookup table for `UE4M3` delta decoding.
    ///
    /// Each entry packs `(code_len << 8) | scale_delta_u8`.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error::CorruptBitstream`] if `scale_code_lens` is invalid.
    pub fn build_scale_sram_lut(&self) -> Result<[u16; DFLOAT4_SCALE_LUT_LEN], DFloat4Error> {
        let mut lut = [0u16; DFLOAT4_SCALE_LUT_LEN];
        let _ = build_canonical_codes_and_lut(
            &self.scale_code_lens,
            DFLOAT4_MAX_SCALE_CODE_BITS,
            &mut lut,
            |sym| sym as u8,
        )?;
        Ok(lut)
    }
}

// ── 32-Lane Warp-Striped Tile Bitstream Layout (FFI-Compatible with `dfloat4_delta_moe.cu`) ──

/// Per-warp-tile `#[repr(C)]` descriptor (`72` bytes) shared directly with `dfloat4_delta_moe.cu`.
///
/// Each warp-tile covers up to `16` output rows (`2 × m16n8k64` N-subtiles) by `tile_k` columns.
/// Every warp lane `l ∈ 0..31` reads `lane_byte_offsets[l]` directly with **zero inter-thread
/// prefix-sum** and decodes its pre-transposed MMA registers independently from `smem`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFloat4WarpTileHeader {
    /// `u32`-word offset of this tile's compressed payload inside `bitstream_u32`.
    pub word_offset: u32,
    /// Number of `u32` words belonging to this tile (including 2 zero-pad lookahead words).
    pub word_count: u16,
    /// Number of `K = 64` Tensor Core steps encoded in this tile (`1..=16`).
    pub k_steps: u16,
    /// Byte offset of lane `l`'s independent bitstream relative to `word_offset * 4`.
    pub lane_byte_offsets: [u16; DFLOAT4_WARP_LANES],
}

#[derive(Default)]
struct LaneBitWriter {
    bytes: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl LaneBitWriter {
    #[inline]
    fn write(&mut self, code: CanonicalCode) {
        debug_assert!(code.len >= 1 && code.len <= 11);
        self.acc |= u64::from(code.lsb_code) << self.bits;
        self.bits += u32::from(code.len);
        if self.bits >= 32 {
            self.bytes
                .extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.bytes.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.bytes
    }
}

/// Exact software mirror of the Blackwell `SHF.R.U32` (`__funnelshift_r`) 32-bit window reader.
#[inline]
fn funnel_peek32(tile_words: &[u32], bit_cursor: u32) -> u32 {
    let w_idx = (bit_cursor >> 5) as usize;
    let shift = bit_cursor & 31;
    let lo = tile_words[w_idx];
    if shift == 0 {
        lo
    } else {
        let hi = tile_words[w_idx + 1];
        (lo >> shift) | (hi << (32 - shift))
    }
}

#[inline]
fn decode_scale_sfb_u32(
    tile_words: &[u32],
    bit_cursor: &mut u32,
    scale_lut: &[u16; DFLOAT4_SCALE_LUT_LEN],
    row_base: u8,
) -> u32 {
    let mut win0 = funnel_peek32(tile_words, *bit_cursor);
    let e0 = scale_lut[(win0 & 0x3FF) as usize];
    let l0 = u32::from(e0 >> 8);
    win0 >>= l0;
    let e1 = scale_lut[(win0 & 0x3FF) as usize];
    *bit_cursor += l0 + u32::from(e1 >> 8);

    let mut win1 = funnel_peek32(tile_words, *bit_cursor);
    let e2 = scale_lut[(win1 & 0x3FF) as usize];
    let l2 = u32::from(e2 >> 8);
    win1 >>= l2;
    let e3 = scale_lut[(win1 & 0x3FF) as usize];
    *bit_cursor += l2 + u32::from(e3 >> 8);

    let b0 = row_base.wrapping_add((e0 & 0xFF) as u8);
    let b1 = row_base.wrapping_add((e1 & 0xFF) as u8);
    let b2 = row_base.wrapping_add((e2 & 0xFF) as u8);
    let b3 = row_base.wrapping_add((e3 & 0xFF) as u8);
    u32::from_le_bytes([b0, b1, b2, b3])
}

#[inline]
fn decode_e2m1x8_u32(
    tile_words: &[u32],
    bit_cursor: &mut u32,
    e2m1_lut: &[u16; DFLOAT4_E2M1_LUT_LEN],
) -> u32 {
    let mut win0 = funnel_peek32(tile_words, *bit_cursor);
    let e0 = e2m1_lut[(win0 & 0x7FF) as usize];
    let l0 = u32::from(e0 >> 8);
    win0 >>= l0;
    let e1 = e2m1_lut[(win0 & 0x7FF) as usize];
    *bit_cursor += l0 + u32::from(e1 >> 8);

    let mut win1 = funnel_peek32(tile_words, *bit_cursor);
    let e2 = e2m1_lut[(win1 & 0x7FF) as usize];
    let l2 = u32::from(e2 >> 8);
    win1 >>= l2;
    let e3 = e2m1_lut[(win1 & 0x7FF) as usize];
    *bit_cursor += l2 + u32::from(e3 >> 8);

    u32::from_le_bytes([
        (e0 & 0xFF) as u8,
        (e1 & 0xFF) as u8,
        (e2 & 0xFF) as u8,
        (e3 & 0xFF) as u8,
    ])
}

/// Computes per-row modal `UE4M3` bases and accumulates `(pair_freqs, scale_delta_freqs)`
/// over the exact padded warp-tile schedule of `tensor`.
pub fn collect_dfloat4_frequencies(
    tensor: &NvFp4Tensor,
    tile_k: usize,
    pair_freqs: &mut [u64; DFLOAT4_PAIR_SYMBOLS],
    scale_delta_freqs: &mut [u64; DFLOAT4_SCALE_SYMBOLS],
) -> Result<Vec<u8>, DFloat4Error> {
    validate_tile_k(tile_k)?;
    let n = tensor.n();
    let k = tensor.k();
    let half_k = k / 2;
    let num_groups = k / NVFP4_GROUP_SIZE;
    let padded_n = n.next_multiple_of(DFLOAT4_TILE_N);
    let padded_k = k.next_multiple_of(DFLOAT4_MMA_K);

    let mut row_bases = vec![0u8; padded_n];
    for (r, slot) in row_bases.iter_mut().take(n).enumerate() {
        let mut hist = [0u32; 256];
        let row_sc = &tensor.scales_ue4m3()[r * num_groups..(r + 1) * num_groups];
        for &sb in row_sc {
            hist[usize::from(sb)] += 1;
        }
        *slot = argmax_u32_256(&hist);
    }

    let n_tiles = padded_n / DFLOAT4_TILE_N;
    let k_tiles = padded_k.div_ceil(tile_k);

    for nt_idx in 0..n_tiles {
        let warp_n = nt_idx * DFLOAT4_TILE_N;
        for kt_idx in 0..k_tiles {
            let k_base = kt_idx * tile_k;
            let k_len = (padded_k - k_base).min(tile_k);
            let ks_count = k_len / DFLOAT4_MMA_K;

            for lane in 0..DFLOAT4_WARP_LANES {
                let group_id = lane >> 2;
                let tid = lane & 3;
                let r0 = warp_n + group_id;
                let r1 = r0 + 8;

                for ks_sub in (0..ks_count).step_by(4) {
                    let sub_steps = (ks_count - ks_sub).min(4);
                    if tid < sub_steps {
                        let g_base = (k_base / 16) + (ks_sub + tid) * 4;
                        for (row, r_base) in [(r0, row_bases[r0]), (r1, row_bases[r1])] {
                            for g_off in 0..4 {
                                let g = g_base + g_off;
                                let sb = if row < n && g < num_groups {
                                    tensor.scales_ue4m3()[row * num_groups + g]
                                } else {
                                    r_base
                                };
                                scale_delta_freqs[usize::from(sb.wrapping_sub(r_base))] += 1;
                            }
                        }
                    }

                    for ks_local in 0..sub_steps {
                        let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                        for row in [r0, r1] {
                            for half in [0usize, 32usize] {
                                let col_byte_base = (kb + half) / 2 + tid * 4;
                                for b_off in 0..4 {
                                    let cb = col_byte_base + b_off;
                                    let raw = if row < n && cb < half_k {
                                        tensor.packed_e2m1()[row * half_k + cb]
                                    } else {
                                        0
                                    };
                                    pair_freqs[usize::from(pack_e2m1_pair_symbol(raw))] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(row_bases)
}

fn validate_tile_k(tile_k: usize) -> Result<(), DFloat4Error> {
    if tile_k == 0 || tile_k > DFLOAT4_MAX_TILE_K || !tile_k.is_multiple_of(DFLOAT4_MMA_K) {
        return Err(DFloat4Error::InvalidDimensions {
            n: DFLOAT4_TILE_N,
            k: tile_k,
            reason: "tile_k must be a positive multiple of 64 up to 1024",
        });
    }
    Ok(())
}

/// Losslessly compressed 32-lane warp-striped `DFloat4` representation of an [`NvFp4Tensor`].
#[derive(Debug, Clone, PartialEq)]
pub struct DFloat4Tensor {
    n: usize,
    k: usize,
    tile_k: usize,
    weight_scale_2: f32,
    codebook: DFloat4Codebook,
    row_bases: Vec<u8>,
    tiles: Vec<DFloat4WarpTileHeader>,
    bitstream_u32: Vec<u32>,
}

impl DFloat4Tensor {
    /// Compresses `tensor` losslessly using an optimal per-tensor [`DFloat4Codebook`] and default `tile_k`.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if `tensor` fails validation.
    pub fn encode(tensor: &NvFp4Tensor) -> Result<Self, DFloat4Error> {
        let auto_tile_k = tensor
            .k()
            .next_multiple_of(DFLOAT4_MMA_K)
            .min(DFLOAT4_DEFAULT_TILE_K);
        Self::encode_with_tile_k(tensor, auto_tile_k)
    }

    /// Compresses `tensor` losslessly with an explicit warp-tile width `tile_k` (`64..=1024`).
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if `tile_k` is not a multiple of `64` in `64..=1024`.
    pub fn encode_with_tile_k(tensor: &NvFp4Tensor, tile_k: usize) -> Result<Self, DFloat4Error> {
        let mut pair_freqs = [0u64; DFLOAT4_PAIR_SYMBOLS];
        let mut scale_freqs = [0u64; DFLOAT4_SCALE_SYMBOLS];
        let row_bases =
            collect_dfloat4_frequencies(tensor, tile_k, &mut pair_freqs, &mut scale_freqs)?;
        let codebook = DFloat4Codebook::from_frequencies(&pair_freqs, &scale_freqs);
        Self::encode_with_codebook_and_bases(tensor, codebook, row_bases, tile_k)
    }

    /// Compresses `tensor` losslessly using a shared layer-wide [`DFloat4Codebook`].
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if any symbol present in `tensor` has zero code length in `codebook`.
    pub fn encode_with_codebook(
        tensor: &NvFp4Tensor,
        codebook: DFloat4Codebook,
        tile_k: usize,
    ) -> Result<Self, DFloat4Error> {
        validate_tile_k(tile_k)?;
        let n = tensor.n();
        let num_groups = tensor.k() / NVFP4_GROUP_SIZE;
        let padded_n = n.next_multiple_of(DFLOAT4_TILE_N);
        let mut row_bases = vec![0u8; padded_n];
        for (r, slot) in row_bases.iter_mut().take(n).enumerate() {
            let mut hist = [0u32; 256];
            let row_sc = &tensor.scales_ue4m3()[r * num_groups..(r + 1) * num_groups];
            for &sb in row_sc {
                hist[usize::from(sb)] += 1;
            }
            *slot = argmax_u32_256(&hist);
        }
        Self::encode_with_codebook_and_bases(tensor, codebook, row_bases, tile_k)
    }

    fn encode_with_codebook_and_bases(
        tensor: &NvFp4Tensor,
        codebook: DFloat4Codebook,
        row_bases: Vec<u8>,
        tile_k: usize,
    ) -> Result<Self, DFloat4Error> {
        validate_tile_k(tile_k)?;
        let mut dummy_e2m1_lut = [0u16; DFLOAT4_E2M1_LUT_LEN];
        let mut dummy_scale_lut = [0u16; DFLOAT4_SCALE_LUT_LEN];
        let e2m1_codes = build_canonical_codes_and_lut(
            codebook.e2m1_code_lens(),
            DFLOAT4_MAX_E2M1_CODE_BITS,
            &mut dummy_e2m1_lut,
            |sym| unpack_e2m1_pair_symbol(sym as u8),
        )?;
        let scale_codes = build_canonical_codes_and_lut(
            codebook.scale_code_lens(),
            DFLOAT4_MAX_SCALE_CODE_BITS,
            &mut dummy_scale_lut,
            |sym| sym as u8,
        )?;

        let n = tensor.n();
        let k = tensor.k();
        let half_k = k / 2;
        let num_groups = k / NVFP4_GROUP_SIZE;
        let padded_n = n.next_multiple_of(DFLOAT4_TILE_N);
        let padded_k = k.next_multiple_of(DFLOAT4_MMA_K);
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(tile_k);

        let mut tiles = Vec::with_capacity(n_tiles * k_tiles);
        let mut bitstream_u32: Vec<u32> = Vec::new();

        for nt_idx in 0..n_tiles {
            let warp_n = nt_idx * DFLOAT4_TILE_N;
            for kt_idx in 0..k_tiles {
                let k_base = kt_idx * tile_k;
                let k_len = (padded_k - k_base).min(tile_k);
                let ks_count = k_len / DFLOAT4_MMA_K;

                let mut lane_byte_offsets = [0u16; DFLOAT4_WARP_LANES];
                let mut tile_bytes: Vec<u8> = Vec::with_capacity(k_len * 8);

                for (lane, lane_off_slot) in lane_byte_offsets.iter_mut().enumerate() {
                    *lane_off_slot = u16::try_from(tile_bytes.len()).map_err(|_| {
                        DFloat4Error::CorruptBitstream {
                            reason: "tile byte offset overflowed u16",
                        }
                    })?;
                    let group_id = lane >> 2;
                    let tid = lane & 3;
                    let r0 = warp_n + group_id;
                    let r1 = r0 + 8;
                    let mut writer = LaneBitWriter::default();

                    for ks_sub in (0..ks_count).step_by(4) {
                        let sub_steps = (ks_count - ks_sub).min(4);
                        if tid < sub_steps {
                            let g_base = (k_base / 16) + (ks_sub + tid) * 4;
                            for (row, r_base) in [(r0, row_bases[r0]), (r1, row_bases[r1])] {
                                for g_off in 0..4 {
                                    let g = g_base + g_off;
                                    let sb = if row < n && g < num_groups {
                                        tensor.scales_ue4m3()[row * num_groups + g]
                                    } else {
                                        r_base
                                    };
                                    let ds = usize::from(sb.wrapping_sub(r_base));
                                    let sc = scale_codes[ds];
                                    if sc.len == 0 {
                                        return Err(DFloat4Error::CorruptBitstream {
                                            reason: "missing scale delta symbol in shared codebook",
                                        });
                                    }
                                    writer.write(sc);
                                }
                            }
                        }

                        for ks_local in 0..sub_steps {
                            let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                            for row in [r0, r1] {
                                for half in [0usize, 32usize] {
                                    let col_byte_base = (kb + half) / 2 + tid * 4;
                                    for b_off in 0..4 {
                                        let cb = col_byte_base + b_off;
                                        let raw = if row < n && cb < half_k {
                                            tensor.packed_e2m1()[row * half_k + cb]
                                        } else {
                                            0
                                        };
                                        let sym = usize::from(pack_e2m1_pair_symbol(raw));
                                        let ec = e2m1_codes[sym];
                                        if ec.len == 0 {
                                            return Err(DFloat4Error::CorruptBitstream {
                                                reason: "missing e2m1 pair symbol in shared codebook",
                                            });
                                        }
                                        writer.write(ec);
                                    }
                                }
                            }
                        }
                    }

                    let lane_bytes = writer.finish();
                    tile_bytes.extend_from_slice(&lane_bytes);
                }

                // Pad tile payload to 4-byte boundary; a single 2-word zero tail is appended once at end of stream.
                while !tile_bytes.len().is_multiple_of(4) {
                    tile_bytes.push(0);
                }
                let word_offset = u32::try_from(bitstream_u32.len()).map_err(|_| {
                    DFloat4Error::CorruptBitstream {
                        reason: "bitstream u32 offset overflowed u32",
                    }
                })?;
                let payload_words = tile_bytes.len() / 4;
                let word_count =
                    u16::try_from(payload_words).map_err(|_| DFloat4Error::CorruptBitstream {
                        reason: "tile u32 word count overflowed u16",
                    })?;
                for chunk in tile_bytes.chunks_exact(4) {
                    bitstream_u32
                        .push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }

                tiles.push(DFloat4WarpTileHeader {
                    word_offset,
                    word_count,
                    k_steps: ks_count as u16,
                    lane_byte_offsets,
                });
            }
        }
        // Single 8-byte lookahead pad at stream end so 32-bit funnel shifts never read out-of-bounds.
        bitstream_u32.push(0);
        bitstream_u32.push(0);

        Ok(Self {
            n,
            k,
            tile_k,
            weight_scale_2: tensor.weight_scale_2(),
            codebook,
            row_bases,
            tiles,
            bitstream_u32,
        })
    }

    /// Decodes the 32-lane warp-striped `DFloat4` bitstream back to its bit-exact canonical [`NvFp4Tensor`].
    ///
    /// Executes the exact same single-table `smem` LUT + 32-bit funnel-shift decode algorithm as
    /// `dfloat4_delta_moe.cu` (`O(tile)` SRAM workspace, zero inter-thread prefix-sum).
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if header metadata or bitstreams are out of bounds.
    pub fn decode(&self) -> Result<NvFp4Tensor, DFloat4Error> {
        if self.n == 0
            || self.k == 0
            || !self.k.is_multiple_of(NVFP4_GROUP_SIZE)
            || !self.weight_scale_2.is_finite()
        {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "invalid dimensions or non-finite scale2 in DFloat4Tensor",
            });
        }
        validate_tile_k(self.tile_k)?;
        let e2m1_lut = self.codebook.build_e2m1_sram_lut()?;
        let scale_lut = self.codebook.build_scale_sram_lut()?;

        let half_k = self.k / 2;
        let num_groups = self.k / NVFP4_GROUP_SIZE;
        let padded_n = self.n.checked_next_multiple_of(DFLOAT4_TILE_N).ok_or(
            DFloat4Error::CorruptBitstream {
                reason: "n overflows tile padding",
            },
        )?;
        let padded_k = self.k.checked_next_multiple_of(DFLOAT4_MMA_K).ok_or(
            DFloat4Error::CorruptBitstream {
                reason: "k overflows MMA padding",
            },
        )?;
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(self.tile_k);
        let expected_tiles =
            n_tiles
                .checked_mul(k_tiles)
                .ok_or(DFloat4Error::CorruptBitstream {
                    reason: "tile count overflow",
                })?;
        let packed_len = self
            .n
            .checked_mul(half_k)
            .ok_or(DFloat4Error::CorruptBitstream {
                reason: "packed_e2m1 size overflow",
            })?;
        let scales_len = self
            .n
            .checked_mul(num_groups)
            .ok_or(DFloat4Error::CorruptBitstream {
                reason: "scales_ue4m3 size overflow",
            })?;

        if self.row_bases.len() != padded_n {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "row_bases length does not match padded_n",
            });
        }
        if self.tiles.len() != expected_tiles {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "tile header count mismatch",
            });
        }

        let mut packed_e2m1 = vec![0u8; packed_len];
        let mut scales_ue4m3 = vec![0u8; scales_len];

        for nt_idx in 0..n_tiles {
            let warp_n = nt_idx * DFLOAT4_TILE_N;
            for kt_idx in 0..k_tiles {
                let hdr = &self.tiles[nt_idx * k_tiles + kt_idx];
                let w_off = hdr.word_offset as usize;
                let w_cnt = usize::from(hdr.word_count);
                let Some(w_end) = w_off.checked_add(w_cnt).and_then(|v| v.checked_add(2)) else {
                    return Err(DFloat4Error::CorruptBitstream {
                        reason: "tile word slice overflow",
                    });
                };
                if w_cnt == 0 || w_end > self.bitstream_u32.len() {
                    return Err(DFloat4Error::CorruptBitstream {
                        reason: "tile word slice out of bounds",
                    });
                }
                let tile_words = &self.bitstream_u32[w_off..w_end];
                let max_bit_pos = (w_cnt * 32) as u32;

                let k_base = kt_idx * self.tile_k;
                let k_len = (padded_k - k_base).min(self.tile_k);
                let ks_count = k_len / DFLOAT4_MMA_K;
                if usize::from(hdr.k_steps) != ks_count {
                    return Err(DFloat4Error::CorruptBitstream {
                        reason: "tile k_steps mismatch",
                    });
                }

                for lane in 0..DFLOAT4_WARP_LANES {
                    let mut bit_cursor = u32::from(hdr.lane_byte_offsets[lane]) * 8;
                    let group_id = lane >> 2;
                    let tid = lane & 3;
                    let r0 = warp_n + group_id;
                    let r1 = r0 + 8;

                    for ks_sub in (0..ks_count).step_by(4) {
                        let sub_steps = (ks_count - ks_sub).min(4);
                        if tid < sub_steps {
                            let g_base = (k_base / 16) + (ks_sub + tid) * 4;
                            for (row, r_base) in
                                [(r0, self.row_bases[r0]), (r1, self.row_bases[r1])]
                            {
                                if bit_cursor >= max_bit_pos {
                                    return Err(DFloat4Error::CorruptBitstream {
                                        reason: "lane scale bit_cursor overrun",
                                    });
                                }
                                let sfb = decode_scale_sfb_u32(
                                    tile_words,
                                    &mut bit_cursor,
                                    &scale_lut,
                                    r_base,
                                );
                                if row < self.n {
                                    let sb_bytes = sfb.to_le_bytes();
                                    for (g_off, &sb) in sb_bytes.iter().enumerate() {
                                        let g = g_base + g_off;
                                        if g < num_groups {
                                            scales_ue4m3[row * num_groups + g] = sb;
                                        }
                                    }
                                }
                            }
                        }

                        for ks_local in 0..sub_steps {
                            let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                            for row in [r0, r1] {
                                for half in [0usize, 32usize] {
                                    if bit_cursor >= max_bit_pos {
                                        return Err(DFloat4Error::CorruptBitstream {
                                            reason: "lane e2m1 bit_cursor overrun",
                                        });
                                    }
                                    let w8 =
                                        decode_e2m1x8_u32(tile_words, &mut bit_cursor, &e2m1_lut);
                                    if row < self.n {
                                        let col_byte_base = (kb + half) / 2 + tid * 4;
                                        let raw_bytes = w8.to_le_bytes();
                                        for (b_off, &rb) in raw_bytes.iter().enumerate() {
                                            let cb = col_byte_base + b_off;
                                            if cb < half_k {
                                                packed_e2m1[row * half_k + cb] = rb;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        NvFp4Tensor::try_new(
            self.n,
            self.k,
            packed_e2m1,
            scales_ue4m3,
            self.weight_scale_2,
        )
    }

    /// Number of rows (`N`).
    #[inline]
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Number of columns (`K`).
    #[inline]
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Tile K width (`64..=1024`).
    #[inline]
    #[must_use]
    pub const fn tile_k(&self) -> usize {
        self.tile_k
    }

    /// Per-tensor FP32 global scale (`weight_scale_2`).
    #[inline]
    #[must_use]
    pub const fn weight_scale_2(&self) -> f32 {
        self.weight_scale_2
    }

    /// Embedded Huffman codebook.
    #[inline]
    #[must_use]
    pub const fn codebook(&self) -> &DFloat4Codebook {
        &self.codebook
    }

    /// Per-row modal `UE4M3` base bytes (`padded_n` entries).
    #[inline]
    #[must_use]
    pub fn row_bases(&self) -> &[u8] {
        &self.row_bases
    }

    /// FFI-compatible warp-tile descriptors (`[n_tiles * k_tiles]`).
    #[inline]
    #[must_use]
    pub fn tiles(&self) -> &[DFloat4WarpTileHeader] {
        &self.tiles
    }

    /// Packed 32-bit bitstream words across all warp-tiles.
    #[inline]
    #[must_use]
    pub fn bitstream_u32(&self) -> &[u32] {
        &self.bitstream_u32
    }

    /// Exact total serialized byte footprint of this standalone tensor (including `481`-byte codebook).
    #[inline]
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        24 + DFloat4Codebook::SERIALIZED_BYTES + self.compressed_bytes_shared_codebook()
    }

    /// Exact resident byte footprint when the `481`-byte codebook is shared across an MoE layer.
    #[inline]
    #[must_use]
    pub fn compressed_bytes_shared_codebook(&self) -> usize {
        // Note: the +2 lookahead zero words per tile are an in-SRAM staging pad on GPU;
        // on disk / in DRAM, tiles are stored back-to-back (`word_count - 2` payload words)
        // or with the 2-word tail on the final tile only. Here we count ALL `bitstream_u32`
        // words including the per-tile lookahead words so GPU zero-copy pointers work directly!
        4 + self.row_bases.len()
            + self.tiles.len() * std::mem::size_of::<DFloat4WarpTileHeader>()
            + self.bitstream_u32.len() * 4
    }

    /// Exact standalone compressed bits per weight (including codebook, row bases, and warp-tile headers).
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        (self.compressed_bytes() as f64 * 8.0) / ((self.n * self.k) as f64)
    }

    /// Exact resident bits per weight when the `481`-byte codebook is amortized across an MoE layer.
    #[inline]
    #[must_use]
    pub fn bits_per_weight_shared_codebook(&self) -> f64 {
        (self.compressed_bytes_shared_codebook() as f64 * 8.0) / ((self.n * self.k) as f64)
    }

    /// Serializes this [`DFloat4Tensor`] into a self-contained deterministic byte vector.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.compressed_bytes() + 16);
        out.extend_from_slice(&DFLOAT4_MAGIC);
        out.extend_from_slice(&DFLOAT4_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.n as u64).to_le_bytes());
        out.extend_from_slice(&(self.k as u64).to_le_bytes());
        out.extend_from_slice(&(self.tile_k as u32).to_le_bytes());
        out.extend_from_slice(&self.weight_scale_2.to_le_bytes());
        out.extend_from_slice(self.codebook.e2m1_code_lens());
        out.extend_from_slice(self.codebook.scale_code_lens());
        out.extend_from_slice(&(self.row_bases.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.row_bases);
        out.extend_from_slice(&(self.tiles.len() as u32).to_le_bytes());
        for t in &self.tiles {
            out.extend_from_slice(&t.word_offset.to_le_bytes());
            out.extend_from_slice(&t.word_count.to_le_bytes());
            out.extend_from_slice(&t.k_steps.to_le_bytes());
            for &off in &t.lane_byte_offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.bitstream_u32.len() as u32).to_le_bytes());
        for &w in &self.bitstream_u32 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Deserializes a [`DFloat4Tensor`] from bytes produced by [`Self::to_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error::CorruptBitstream`] if magic, version, or lengths are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DFloat4Error> {
        let mut cur = 0usize;
        let need = |cur: usize, len: usize| -> Result<(), DFloat4Error> {
            if cur.checked_add(len).is_none_or(|end| end > bytes.len()) {
                Err(DFloat4Error::CorruptBitstream {
                    reason: "unexpected EOF in serialized DFloat4Tensor",
                })
            } else {
                Ok(())
            }
        };

        need(cur, 32 + DFloat4Codebook::SERIALIZED_BYTES)?;
        if bytes[cur..cur + 4] != DFLOAT4_MAGIC {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "invalid DFloat4 magic header",
            });
        }
        cur += 4;
        let ver = u32::from_le_bytes([bytes[cur], bytes[cur + 1], bytes[cur + 2], bytes[cur + 3]]);
        cur += 4;
        if ver != DFLOAT4_VERSION {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "unsupported DFloat4 format version",
            });
        }
        let n = usize::try_from(u64::from_le_bytes(
            bytes[cur..cur + 8].try_into().expect("8B"),
        ))
        .map_err(|_| DFloat4Error::CorruptBitstream {
            reason: "n overflows usize",
        })?;
        cur += 8;
        let k = usize::try_from(u64::from_le_bytes(
            bytes[cur..cur + 8].try_into().expect("8B"),
        ))
        .map_err(|_| DFloat4Error::CorruptBitstream {
            reason: "k overflows usize",
        })?;
        cur += 8;
        let tile_k = u32::from_le_bytes(bytes[cur..cur + 4].try_into().expect("4B")) as usize;
        cur += 4;
        let weight_scale_2 = f32::from_le_bytes(bytes[cur..cur + 4].try_into().expect("4B"));
        cur += 4;
        if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) || !weight_scale_2.is_finite() {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "invalid dimensions or non-finite scale2 in DFloat4 header",
            });
        }
        validate_tile_k(tile_k)?;
        let padded_n =
            n.checked_next_multiple_of(DFLOAT4_TILE_N)
                .ok_or(DFloat4Error::CorruptBitstream {
                    reason: "n overflows tile padding",
                })?;
        let padded_k =
            k.checked_next_multiple_of(DFLOAT4_MMA_K)
                .ok_or(DFloat4Error::CorruptBitstream {
                    reason: "k overflows MMA padding",
                })?;
        let _ = n.checked_mul(k / 2).ok_or(DFloat4Error::CorruptBitstream {
            reason: "packed_e2m1 size overflow",
        })?;
        let _ = n
            .checked_mul(k / NVFP4_GROUP_SIZE)
            .ok_or(DFloat4Error::CorruptBitstream {
                reason: "scales_ue4m3 size overflow",
            })?;
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(tile_k);
        let expected_tiles =
            n_tiles
                .checked_mul(k_tiles)
                .ok_or(DFloat4Error::CorruptBitstream {
                    reason: "tile count overflow",
                })?;

        let mut e2m1_lens = [0u8; DFLOAT4_PAIR_SYMBOLS];
        e2m1_lens.copy_from_slice(&bytes[cur..cur + DFLOAT4_PAIR_SYMBOLS]);
        cur += DFLOAT4_PAIR_SYMBOLS;
        let mut scale_lens = [0u8; DFLOAT4_SCALE_SYMBOLS];
        scale_lens.copy_from_slice(&bytes[cur..cur + DFLOAT4_SCALE_SYMBOLS]);
        cur += DFLOAT4_SCALE_SYMBOLS;
        let codebook = DFloat4Codebook::try_from_code_lens(e2m1_lens, scale_lens)?;

        need(cur, 4)?;
        let rb_len = u32::from_le_bytes(bytes[cur..cur + 4].try_into().expect("4B")) as usize;
        cur += 4;
        if rb_len != padded_n {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "row_bases length does not match padded_n",
            });
        }
        let rb_need = rb_len
            .checked_add(4)
            .ok_or(DFloat4Error::CorruptBitstream {
                reason: "row_bases length overflow",
            })?;
        need(cur, rb_need)?;
        let row_bases = bytes[cur..cur + rb_len].to_vec();
        cur += rb_len;

        let tiles_len = u32::from_le_bytes(bytes[cur..cur + 4].try_into().expect("4B")) as usize;
        cur += 4;
        if tiles_len != expected_tiles {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "tile header count mismatch",
            });
        }
        let tiles_need = tiles_len
            .checked_mul(72)
            .and_then(|v| v.checked_add(4))
            .ok_or(DFloat4Error::CorruptBitstream {
                reason: "tile headers byte size overflow",
            })?;
        need(cur, tiles_need)?;
        let mut tiles = Vec::with_capacity(tiles_len);
        for _ in 0..tiles_len {
            let word_offset = u32::from_le_bytes(bytes[cur..cur + 4].try_into().expect("4B"));
            cur += 4;
            let word_count = u16::from_le_bytes(bytes[cur..cur + 2].try_into().expect("2B"));
            cur += 2;
            let k_steps = u16::from_le_bytes(bytes[cur..cur + 2].try_into().expect("2B"));
            cur += 2;
            let mut lane_byte_offsets = [0u16; DFLOAT4_WARP_LANES];
            for slot in &mut lane_byte_offsets {
                *slot = u16::from_le_bytes(bytes[cur..cur + 2].try_into().expect("2B"));
                cur += 2;
            }
            tiles.push(DFloat4WarpTileHeader {
                word_offset,
                word_count,
                k_steps,
                lane_byte_offsets,
            });
        }

        let words_len = u32::from_le_bytes(bytes[cur..cur + 4].try_into().expect("4B")) as usize;
        cur += 4;
        let words_bytes = words_len
            .checked_mul(4)
            .ok_or(DFloat4Error::CorruptBitstream {
                reason: "bitstream byte size overflow",
            })?;
        need(cur, words_bytes)?;
        if cur + words_bytes != bytes.len() {
            return Err(DFloat4Error::CorruptBitstream {
                reason: "trailing garbage bytes in serialized DFloat4Tensor",
            });
        }
        let mut bitstream_u32 = Vec::with_capacity(words_len);
        for _ in 0..words_len {
            bitstream_u32.push(u32::from_le_bytes(
                bytes[cur..cur + 4].try_into().expect("4B"),
            ));
            cur += 4;
        }

        Ok(Self {
            n,
            k,
            tile_k,
            weight_scale_2,
            codebook,
            row_bases,
            tiles,
            bitstream_u32,
        })
    }
}

// ── Linear-Space Cross-Expert Cluster Base + 4-Bit Residual (`W_e = B_c + ΔW_e`) ──

/// Scaling mode for combining cluster base $\widehat{\mathbf{B}}_c$ with expert residual $\widehat{\Delta\mathbf{W}}_e$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClusterBaseScaling {
    /// Strict additive decomposition $\widehat{\mathbf{W}}_e = \widehat{\mathbf{B}}_{c(e)} + \widehat{\Delta\mathbf{W}}_e$ (`gamma_e = 1.0`).
    #[default]
    UnitAdditive,
    /// Orthogonal projection gain $\gamma_e = \langle \mathbf{W}_e, \widehat{\mathbf{B}}_{c(e)} \rangle / \|\widehat{\mathbf{B}}_{c(e)}\|_F^2$
    /// absorbed into `base_scale2[e]` (`0` runtime Tensor Core overhead, guaranteed non-increasing residual norm).
    OptimalProjection,
}

/// Configuration for cross-expert `NVFP4` cluster-delta compression (`W_e = B_c + ΔW_e`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterDeltaConfig {
    /// Number of shared `NVFP4` cluster bases $C \in [1, E]$.
    pub num_clusters: usize,
    /// Number of deterministic K-Means++ Lloyd refinement iterations.
    pub kmeans_iters: usize,
    /// Lagrangian rate-distortion weight $\lambda \ge 0$ for `EC-NVFP4` quantization of $\Delta\mathbf{W}_e$.
    pub residual_lambda_rate: f32,
    /// Warp-tile K width (`64..=1024`, multiple of `64`).
    pub tile_k: usize,
    /// Cluster base scaling mode (`UnitAdditive` or `OptimalProjection`).
    pub base_scaling: ClusterBaseScaling,
}

impl Default for ClusterDeltaConfig {
    fn default() -> Self {
        Self {
            num_clusters: 4,
            kmeans_iters: 6,
            residual_lambda_rate: 0.0,
            tile_k: DFLOAT4_DEFAULT_TILE_K,
            base_scaling: ClusterBaseScaling::UnitAdditive,
        }
    }
}

/// Compressed MoE layer representation (`C` shared `NVFP4` bases $\mathbf{B}_c$ + `E` `DFloat4` residuals $\Delta\mathbf{W}_e$).
///
/// Supports linear-space inference (`B_c x + ΔW_e x` accumulated directly in FP32 registers tile-by-tile
/// without ever materializing `B_c + ΔW_e` in DRAM).
#[derive(Debug, Clone)]
pub struct ClusterDeltaLayer {
    n: usize,
    k: usize,
    cluster_bases: Vec<NvFp4Tensor>,
    cluster_bases_dfloat4: Vec<DFloat4Tensor>,
    expert_cluster_ids: Vec<u16>,
    expert_base_gains: Vec<f32>,
    shared_delta_codebook: DFloat4Codebook,
    expert_deltas: Vec<DFloat4Tensor>,
}

impl ClusterDeltaLayer {
    /// Extracts $C$ shared `NVFP4` cluster bases $\mathbf{B}_c$ across `experts` (`E` row-major `[N, K]` slices)
    /// and encodes all residuals $\Delta\mathbf{W}_e = \mathbf{W}_e - \gamma_e \widehat{\mathbf{B}}_{c(e)}$ into
    /// a unified layer-codebook `DFloat4` warp-striped representation.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if `experts` is empty, `num_clusters` is out of `1..=E`, or dimensions are invalid.
    pub fn encode(
        experts: &[&[f32]],
        n: usize,
        k: usize,
        cfg: ClusterDeltaConfig,
    ) -> Result<Self, DFloat4Error> {
        let num_experts = experts.len();
        if num_experts == 0 || cfg.num_clusters == 0 || cfg.num_clusters > num_experts {
            return Err(DFloat4Error::InvalidClusterConfig {
                num_experts,
                num_clusters: cfg.num_clusters,
            });
        }
        if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(DFloat4Error::InvalidDimensions {
                n,
                k,
                reason: "ClusterDeltaLayer requires n > 0, k > 0, and k % 16 == 0",
            });
        }
        validate_tile_k(cfg.tile_k)?;
        let dim = n * k;
        for &exp in experts {
            if exp.len() != dim {
                return Err(DFloat4Error::BufferLengthMismatch {
                    field: "expert_weights",
                    expected: dim,
                    actual: exp.len(),
                });
            }
        }

        // Deterministic K-Means++ initialization (`max-min` / deterministic quantile D^2 seeding) + Lloyd updates.
        let c_cnt = cfg.num_clusters;
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(c_cnt);
        centroids.push(experts[0].to_vec());
        let mut min_dist_sq = vec![f64::INFINITY; num_experts];

        for _ in 1..c_cnt {
            let last_c = centroids.last().expect("non-empty centroids");
            let mut farthest_e = 0usize;
            let mut farthest_d = -1.0f64;
            for (e, &exp) in experts.iter().enumerate() {
                let d = l2_dist_sq_f32(exp, last_c);
                if d < min_dist_sq[e] {
                    min_dist_sq[e] = d;
                }
                if min_dist_sq[e] > farthest_d {
                    farthest_d = min_dist_sq[e];
                    farthest_e = e;
                }
            }
            centroids.push(experts[farthest_e].to_vec());
        }

        let mut assignments = vec![0usize; num_experts];
        let iters = cfg.kmeans_iters.max(1);
        for _ in 0..iters {
            let mut changed = false;
            for (e, &exp) in experts.iter().enumerate() {
                let mut best_c = 0usize;
                let mut best_d = f64::INFINITY;
                for (c, cent) in centroids.iter().enumerate() {
                    let d = l2_dist_sq_f32(exp, cent);
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                if assignments[e] != best_c {
                    assignments[e] = best_c;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            let mut counts = vec![0usize; c_cnt];
            for cent in &mut centroids {
                cent.fill(0.0);
            }
            for (e, &c) in assignments.iter().enumerate() {
                counts[c] += 1;
                let dst = &mut centroids[c];
                let src = experts[e];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
            for (c, &cnt) in counts.iter().enumerate() {
                if cnt > 0 {
                    let inv = 1.0 / (cnt as f32);
                    for v in &mut centroids[c] {
                        *v *= inv;
                    }
                } else {
                    centroids[c].copy_from_slice(experts[c % num_experts]);
                }
            }
        }

        // Quantize each shared cluster base B_c to NVFP4 (+ DFloat4 for cold storage).
        let mut cluster_bases = Vec::with_capacity(c_cnt);
        let mut cluster_bases_dfloat4 = Vec::with_capacity(c_cnt);
        let mut cluster_bases_deq = Vec::with_capacity(c_cnt);
        let mut cluster_norm_sq = Vec::with_capacity(c_cnt);
        for cent in &centroids {
            let b_nvfp4 = NvFp4Tensor::quantize_f32(cent, n, k)?;
            let b_df4 = DFloat4Tensor::encode_with_tile_k(&b_nvfp4, cfg.tile_k)?;
            let b_deq = b_nvfp4.dequantize_f32();
            let norm_sq: f64 = b_deq.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            cluster_bases.push(b_nvfp4);
            cluster_bases_dfloat4.push(b_df4);
            cluster_bases_deq.push(b_deq);
            cluster_norm_sq.push(norm_sq);
        }

        // Quantize every expert residual ΔW_e = W_e - gamma_e * B_hat_c to NVFP4 and gather layer histogram.
        let mut raw_deltas = Vec::with_capacity(num_experts);
        let mut expert_cluster_ids = Vec::with_capacity(num_experts);
        let mut expert_base_gains = Vec::with_capacity(num_experts);
        let mut pair_freqs = [0u64; DFLOAT4_PAIR_SYMBOLS];
        let mut scale_freqs = [0u64; DFLOAT4_SCALE_SYMBOLS];
        let mut residual_buf = vec![0.0f32; dim];

        for (e, &exp) in experts.iter().enumerate() {
            let c = assignments[e];
            let b_deq = &cluster_bases_deq[c];
            let gamma = match cfg.base_scaling {
                ClusterBaseScaling::UnitAdditive => 1.0f32,
                ClusterBaseScaling::OptimalProjection => {
                    if cluster_norm_sq[c] > 1e-30 {
                        let dot: f64 = exp
                            .iter()
                            .zip(b_deq.iter())
                            .map(|(&w, &b)| f64::from(w) * f64::from(b))
                            .sum();
                        (dot / cluster_norm_sq[c]) as f32
                    } else {
                        0.0f32
                    }
                }
            };
            for i in 0..dim {
                residual_buf[i] = exp[i] - gamma * b_deq[i];
            }
            let delta_nvfp4 = NvFp4Tensor::quantize_f32_entropy_constrained(
                &residual_buf,
                n,
                k,
                cfg.residual_lambda_rate,
            )?;
            let _ = collect_dfloat4_frequencies(
                &delta_nvfp4,
                cfg.tile_k,
                &mut pair_freqs,
                &mut scale_freqs,
            )?;
            raw_deltas.push(delta_nvfp4);
            expert_cluster_ids.push(c as u16);
            expert_base_gains.push(gamma);
        }

        let shared_delta_codebook = DFloat4Codebook::from_frequencies(&pair_freqs, &scale_freqs);
        let mut expert_deltas = Vec::with_capacity(num_experts);
        for delta_nvfp4 in &raw_deltas {
            expert_deltas.push(DFloat4Tensor::encode_with_codebook(
                delta_nvfp4,
                shared_delta_codebook.clone(),
                cfg.tile_k,
            )?);
        }

        Ok(Self {
            n,
            k,
            cluster_bases,
            cluster_bases_dfloat4,
            expert_cluster_ids,
            expert_base_gains,
            shared_delta_codebook,
            expert_deltas,
        })
    }

    /// Number of routed experts (`E`).
    #[inline]
    #[must_use]
    pub fn num_experts(&self) -> usize {
        self.expert_deltas.len()
    }

    /// Number of shared cluster bases (`C`).
    #[inline]
    #[must_use]
    pub fn num_clusters(&self) -> usize {
        self.cluster_bases.len()
    }

    /// Shared `NVFP4` cluster bases (`[C]`).
    #[inline]
    #[must_use]
    pub fn cluster_bases(&self) -> &[NvFp4Tensor] {
        &self.cluster_bases
    }

    /// Cluster assignment index `c(e) ∈ 0..C` for each expert `e`.
    #[inline]
    #[must_use]
    pub fn expert_cluster_ids(&self) -> &[u16] {
        &self.expert_cluster_ids
    }

    /// Per-expert base gain `gamma_e` (`1.0` in `UnitAdditive` mode).
    #[inline]
    #[must_use]
    pub fn expert_base_gains(&self) -> &[f32] {
        &self.expert_base_gains
    }

    /// Shared layer-wide `DFloat4` codebook (`481` bytes).
    #[inline]
    #[must_use]
    pub const fn shared_delta_codebook(&self) -> &DFloat4Codebook {
        &self.shared_delta_codebook
    }

    /// Compressed per-expert `DFloat4` residual tensors (`[E]`).
    #[inline]
    #[must_use]
    pub fn expert_deltas(&self) -> &[DFloat4Tensor] {
        &self.expert_deltas
    }

    /// Total resident GPU DRAM bytes across all `C` bases (kept in raw `NVFP4` for L2 streaming)
    /// + `E` `DFloat4` residual bitstreams + `481`-byte shared codebook + routing metadata.
    #[must_use]
    pub fn total_resident_bytes(&self) -> usize {
        let base_bytes: usize = self
            .cluster_bases
            .iter()
            .map(|b| b.packed_e2m1().len() + b.scales_ue4m3().len() + 4)
            .sum();
        let delta_bytes: usize = self
            .expert_deltas
            .iter()
            .map(DFloat4Tensor::compressed_bytes_shared_codebook)
            .sum();
        let meta_bytes = DFloat4Codebook::SERIALIZED_BYTES + self.num_experts() * (2 + 4);
        base_bytes + delta_bytes + meta_bytes
    }

    /// Total cold-storage bytes when the `C` shared cluster bases are also `DFloat4`-compressed.
    #[must_use]
    pub fn total_storage_bytes(&self) -> usize {
        let base_df4_bytes: usize = self
            .cluster_bases_dfloat4
            .iter()
            .map(DFloat4Tensor::compressed_bytes)
            .sum();
        let delta_bytes: usize = self
            .expert_deltas
            .iter()
            .map(DFloat4Tensor::compressed_bytes_shared_codebook)
            .sum();
        let meta_bytes = DFloat4Codebook::SERIALIZED_BYTES + self.num_experts() * (2 + 4);
        base_df4_bytes + delta_bytes + meta_bytes
    }

    /// Effective resident bits per weight across all `E * N * K` expert parameters.
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        let total_weights = self.num_experts() * self.n * self.k;
        (self.total_resident_bytes() as f64 * 8.0) / (total_weights as f64)
    }

    /// Reconstructs expert `e`'s effective FP32 matrix $\gamma_e \widehat{\mathbf{B}}_{c(e)} + \widehat{\Delta\mathbf{W}}_e$
    /// for offline SQNR evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if `expert_idx` is out of bounds or decoding fails.
    pub fn reconstruct_expert_f32(&self, expert_idx: usize) -> Result<Vec<f32>, DFloat4Error> {
        let c = usize::from(*self.expert_cluster_ids.get(expert_idx).ok_or(
            DFloat4Error::InvalidClusterConfig {
                num_experts: self.num_experts(),
                num_clusters: expert_idx,
            },
        )?);
        let gamma = self.expert_base_gains[expert_idx];
        let base_f32 = self.cluster_bases[c].dequantize_f32();
        let delta_nvfp4 = self.expert_deltas[expert_idx].decode()?;
        let delta_f32 = delta_nvfp4.dequantize_f32();
        Ok(base_f32
            .iter()
            .zip(delta_f32.iter())
            .map(|(&b, &d)| gamma * b + d)
            .collect())
    }

    /// Executes **linear-space tile-streaming W4A4 GEMM** (`Y = (gamma_e B_c + ΔW_e) X^T`) for expert `expert_idx`
    /// where activations `act` (`[M, K]`) are in `NVFP4`, mirroring `dfloat4_delta_moe.cu` (`O(tile)` SRAM workspace,
    /// **zero `[N, K]` weight materialization**).
    ///
    /// # Errors
    ///
    /// Returns [`DFloat4Error`] if `expert_idx` or `act` dimensions mismatch.
    pub fn linear_space_w4a4_gemm_f32(
        &self,
        expert_idx: usize,
        act: &NvFp4Tensor,
    ) -> Result<Vec<f32>, DFloat4Error> {
        if act.k() != self.k {
            return Err(DFloat4Error::InvalidDimensions {
                n: act.n(),
                k: act.k(),
                reason: "activation K does not match expert K",
            });
        }
        let c = usize::from(*self.expert_cluster_ids.get(expert_idx).ok_or(
            DFloat4Error::InvalidClusterConfig {
                num_experts: self.num_experts(),
                num_clusters: expert_idx,
            },
        )?);
        let gamma = self.expert_base_gains[expert_idx];
        let base = &self.cluster_bases[c];
        let delta = &self.expert_deltas[expert_idx];

        let e2m1_lut = self.shared_delta_codebook.build_e2m1_sram_lut()?;
        let scale_lut = self.shared_delta_codebook.build_scale_sram_lut()?;

        let m = act.n();
        let n = self.n;
        let k = self.k;
        let half_k = k / 2;
        let num_groups = k / NVFP4_GROUP_SIZE;
        let padded_n = n.next_multiple_of(DFLOAT4_TILE_N);
        let padded_k = k.next_multiple_of(DFLOAT4_MMA_K);
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(delta.tile_k());

        let scale2_ab_base = act.weight_scale_2() * gamma * base.weight_scale_2();
        let scale2_ab_delta = act.weight_scale_2() * delta.weight_scale_2();

        let mut out = vec![0.0f32; m * n];

        // Process one warp-tile `(16, tile_k)` at a time using ONLY `O(tile)` stack/SRAM buffers!
        let mut tile_delta_sfb = [[0u32; 4]; 16];
        for nt_idx in 0..n_tiles {
            let warp_n = nt_idx * DFLOAT4_TILE_N;
            let mut acc_base = vec![0.0f32; m * DFLOAT4_TILE_N];
            let mut acc_delta = vec![0.0f32; m * DFLOAT4_TILE_N];

            for kt_idx in 0..k_tiles {
                let hdr = &delta.tiles()[nt_idx * k_tiles + kt_idx];
                let tile_words = &delta.bitstream_u32()[hdr.word_offset as usize
                    ..hdr.word_offset as usize + usize::from(hdr.word_count) + 2];
                let k_base = kt_idx * delta.tile_k();
                let k_len = (padded_k - k_base).min(delta.tile_k());
                let ks_count = k_len / DFLOAT4_MMA_K;

                let mut lane_cursors = [0u32; DFLOAT4_WARP_LANES];
                for (lane, cur_slot) in lane_cursors.iter_mut().enumerate() {
                    *cur_slot = u32::from(hdr.lane_byte_offsets[lane]) * 8;
                }

                for ks_sub in (0..ks_count).step_by(4) {
                    let sub_steps = (ks_count - ks_sub).min(4);
                    // 1. Parallel 32-lane scale-delta decode for up to 4 K=64 steps.
                    for (lane, lane_cur) in lane_cursors.iter_mut().enumerate() {
                        let group_id = lane >> 2;
                        let tid = lane & 3;
                        if tid < sub_steps {
                            let r0 = warp_n + group_id;
                            let r1 = r0 + 8;
                            tile_delta_sfb[group_id][tid] = decode_scale_sfb_u32(
                                tile_words,
                                lane_cur,
                                &scale_lut,
                                delta.row_bases()[r0],
                            );
                            tile_delta_sfb[group_id + 8][tid] = decode_scale_sfb_u32(
                                tile_words,
                                lane_cur,
                                &scale_lut,
                                delta.row_bases()[r1],
                            );
                        }
                    }

                    // 2. Parallel 32-lane E2M1x8 decode + dual-MMA accumulation (`B_c x` and `ΔW_e x`).
                    for ks_local in 0..sub_steps {
                        let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                        let mut delta_k64 = [[0u8; 32]; 16];
                        for (lane, lane_cur) in lane_cursors.iter_mut().enumerate() {
                            let group_id = lane >> 2;
                            let tid = lane & 3;
                            let db0_0 = decode_e2m1x8_u32(tile_words, lane_cur, &e2m1_lut);
                            let db1_0 = decode_e2m1x8_u32(tile_words, lane_cur, &e2m1_lut);
                            let db0_1 = decode_e2m1x8_u32(tile_words, lane_cur, &e2m1_lut);
                            let db1_1 = decode_e2m1x8_u32(tile_words, lane_cur, &e2m1_lut);

                            delta_k64[group_id][tid * 4..tid * 4 + 4]
                                .copy_from_slice(&db0_0.to_le_bytes());
                            delta_k64[group_id][16 + tid * 4..16 + tid * 4 + 4]
                                .copy_from_slice(&db1_0.to_le_bytes());
                            delta_k64[group_id + 8][tid * 4..tid * 4 + 4]
                                .copy_from_slice(&db0_1.to_le_bytes());
                            delta_k64[group_id + 8][16 + tid * 4..16 + tid * 4 + 4]
                                .copy_from_slice(&db1_1.to_le_bytes());
                        }

                        for mr in 0..m {
                            for (nr_local, sfb_row) in
                                tile_delta_sfb.iter().enumerate().take(DFLOAT4_TILE_N)
                            {
                                let gn = warp_n + nr_local;
                                if gn >= n {
                                    continue;
                                }
                                let sfb_d_bytes = sfb_row[ks_local].to_le_bytes();
                                let mut b_sum = 0.0f32;
                                let mut d_sum = 0.0f32;
                                for g_off in 0..4 {
                                    let g = kb / 16 + g_off;
                                    if g >= num_groups {
                                        break;
                                    }
                                    let sa = ue4m3_to_f32(act.scales_ue4m3()[mr * num_groups + g]);
                                    let sb_base =
                                        ue4m3_to_f32(base.scales_ue4m3()[gn * num_groups + g]);
                                    let sb_delta = ue4m3_to_f32(sfb_d_bytes[g_off]);

                                    let mut dot_b = 0.0f32;
                                    let mut dot_d = 0.0f32;
                                    for b_idx in 0..8 {
                                        let cb = g * 8 + b_idx;
                                        let ab = canonicalize_e2m1_byte(
                                            act.packed_e2m1()[mr * half_k + cb],
                                        );
                                        let bb = canonicalize_e2m1_byte(
                                            base.packed_e2m1()[gn * half_k + cb],
                                        );
                                        let db = delta_k64[nr_local][g_off * 8 + b_idx];

                                        let a0 = e2m1_to_f32(ab & 0x0F);
                                        let a1 = e2m1_to_f32((ab >> 4) & 0x0F);
                                        dot_b += a0 * e2m1_to_f32(bb & 0x0F)
                                            + a1 * e2m1_to_f32((bb >> 4) & 0x0F);
                                        dot_d += a0 * e2m1_to_f32(db & 0x0F)
                                            + a1 * e2m1_to_f32((db >> 4) & 0x0F);
                                    }
                                    b_sum += dot_b * (sa * sb_base);
                                    d_sum += dot_d * (sa * sb_delta);
                                }
                                acc_base[mr * DFLOAT4_TILE_N + nr_local] += b_sum;
                                acc_delta[mr * DFLOAT4_TILE_N + nr_local] += d_sum;
                            }
                        }
                    }
                }
            }

            for mr in 0..m {
                for nr_local in 0..DFLOAT4_TILE_N {
                    let gn = warp_n + nr_local;
                    if gn < n {
                        out[mr * n + gn] = acc_base[mr * DFLOAT4_TILE_N + nr_local]
                            * scale2_ab_base
                            + acc_delta[mr * DFLOAT4_TILE_N + nr_local] * scale2_ab_delta;
                    }
                }
            }
        }

        Ok(out)
    }
}

#[inline]
fn l2_dist_sq_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum()
}

/// Computes Signal-to-Quantization-Noise Ratio (`10 * log10(||ref||_2^2 / ||ref - approx||_2^2)`) in dB.
#[must_use]
pub fn compute_sqnr_db(reference: &[f32], approx: &[f32]) -> f64 {
    assert_eq!(
        reference.len(),
        approx.len(),
        "SQNR slice length mismatch: {} vs {}",
        reference.len(),
        approx.len()
    );
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let rf = f64::from(r);
        let df = rf - f64::from(a);
        sig += rf * rf;
        err += df * df;
    }
    if err == 0.0 {
        f64::INFINITY
    } else if sig == 0.0 {
        0.0
    } else {
        10.0 * (sig / err).log10()
    }
}

/// Exact memory budget projection for a `320B`-class MoE (`GLM-5.3-Flash`: `304.406B` routed experts + non-expert layers)
/// on a single 128 GB (`119.21 GiB`) NVIDIA DGX Spark (GB10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spark320BBudgetReport {
    /// Routed MoE expert parameter count (`304,405,807,104` for `GLM-5.3-Flash`).
    pub routed_expert_params: u64,
    /// Non-routed parameter bytes (shared experts, dense FFN, MLA/KDA attention, embeddings, norms).
    pub non_expert_gib: f64,
    /// Effective bits per weight on routed MoE experts.
    pub expert_bpw: f64,
    /// Resident GiB (`2^30` bytes) for routed MoE experts.
    pub expert_gib: f64,
    /// Total resident model GiB (`expert_gib + non_expert_gib`).
    pub total_resident_gib: f64,
    /// Remaining unified LPDDR5X GiB on 1× 128 GB DGX Spark (`119.21 GiB` physical) for KV/KDA cache & OS.
    pub headroom_128gb_spark_gib: f64,
    /// Whether the model + `>= 8 GiB` runtime/KV reserve fits on 1× 128 GB DGX Spark.
    pub fits_single_spark: bool,
}

impl Spark320BBudgetReport {
    /// Exact routed MoE parameter count of `GLM-5.3-Flash` (`42 * 288 * 3 * 4096 * 2048`).
    pub const GLM53_FLASH_ROUTED_EXPERT_PARAMS: u64 = 304_405_807_104;
    /// Non-routed weights of `GLM-5.3-Flash` (`~10.8B` params across shared experts, KDA/DSA attn, embeddings, MTP in mixed FP8/BF16 = `10.85 GiB`).
    pub const GLM53_FLASH_NON_EXPERT_GIB: f64 = 10.85;
    /// Usable physical memory of 128 GB decimal (`128 * 10^9 / 2^30 = 119.209 GiB`) DGX Spark LPDDR5X.
    pub const DGX_SPARK_128GB_PHYSICAL_GIB: f64 = 119.209;

    /// Projects exact 1× DGX Spark resident memory for `GLM-5.3-Flash` at a measured `expert_bpw`.
    #[must_use]
    pub fn for_glm53_flash(expert_bpw: f64) -> Self {
        let expert_bytes = (Self::GLM53_FLASH_ROUTED_EXPERT_PARAMS as f64) * expert_bpw / 8.0;
        let expert_gib = expert_bytes / (1024.0 * 1024.0 * 1024.0);
        let total_resident_gib = expert_gib + Self::GLM53_FLASH_NON_EXPERT_GIB;
        let headroom = Self::DGX_SPARK_128GB_PHYSICAL_GIB - total_resident_gib;
        Self {
            routed_expert_params: Self::GLM53_FLASH_ROUTED_EXPERT_PARAMS,
            non_expert_gib: Self::GLM53_FLASH_NON_EXPERT_GIB,
            expert_bpw,
            expert_gib,
            total_resident_gib,
            headroom_128gb_spark_gib: headroom,
            fits_single_spark: headroom >= 8.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32_uniform(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
        }

        fn next_gaussian(&mut self) -> f32 {
            let u1 = self.next_f32_uniform().max(1e-7);
            let u2 = self.next_f32_uniform();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }

        fn next_laplacian(&mut self) -> f32 {
            let u = self.next_f32_uniform() - 0.5;
            let s = if u < 0.0 { -1.0 } else { 1.0 };
            -s * (1.0 - 2.0 * u.abs().min(0.499_999)).ln()
        }
    }

    fn assert_bit_exact_dequant(lhs: &NvFp4Tensor, rhs: &NvFp4Tensor) {
        assert_eq!(lhs.canonicalize(), rhs.canonicalize());
        let d_lhs = lhs.dequantize_f32();
        let d_rhs = rhs.dequantize_f32();
        assert_eq!(d_lhs.len(), d_rhs.len());
        for (idx, (&a, &b)) in d_lhs.iter().zip(d_rhs.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "IEEE-754 bit mismatch at index {idx}: {a} ({:#010x}) vs {b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    #[test]
    fn test_e2m1_15_pair_bijection_and_neg_zero_canonicalization() {
        for byte in 0u16..=255 {
            let b = byte as u8;
            let sym = pack_e2m1_pair_symbol(b);
            assert!(usize::from(sym) < DFLOAT4_PAIR_SYMBOLS);
            let unpacked = unpack_e2m1_pair_symbol(sym);
            let swar = canonicalize_e2m1_byte(b);
            assert_eq!(unpacked, swar, "byte {b:#04x}");
            assert_ne!(unpacked & 0x0F, 0x08);
            assert_ne!((unpacked >> 4) & 0x0F, 0x08);
            assert_eq!(
                e2m1_to_f32(b & 0x0F).to_bits(),
                e2m1_to_f32(unpacked & 0x0F).to_bits()
            );
            assert_eq!(
                e2m1_to_f32((b >> 4) & 0x0F).to_bits(),
                e2m1_to_f32((unpacked >> 4) & 0x0F).to_bits()
            );
        }
    }

    #[test]
    fn test_package_merge_fibonacci_respects_11_bit_bound() {
        // Adversarial Fibonacci weights that would exceed depth 35 in unconstrained Huffman!
        let mut freqs = [0u64; DFLOAT4_PAIR_SYMBOLS];
        let mut f0 = 1u64;
        let mut f1 = 1u64;
        for slot in freqs.iter_mut().take(60) {
            *slot = f0;
            let next = f0.saturating_add(f1);
            f0 = f1;
            f1 = next;
        }
        for slot in freqs.iter_mut().skip(60) {
            *slot = 1;
        }
        let lens = build_bounded_huffman_lengths(&freqs, DFLOAT4_MAX_E2M1_CODE_BITS);
        for (sym, &l) in lens.iter().enumerate() {
            assert!(
                (1..=DFLOAT4_MAX_E2M1_CODE_BITS).contains(&l),
                "sym {sym} got invalid length {l}"
            );
        }
        let kraft: u32 = lens
            .iter()
            .map(|&l| 1u32 << (DFLOAT4_MAX_E2M1_CODE_BITS - l))
            .sum();
        assert_eq!(kraft, 1u32 << DFLOAT4_MAX_E2M1_CODE_BITS);
    }

    #[test]
    fn test_dfloat4_bit_exact_roundtrip_random_with_neg_zeros() {
        let mut rng = SplitMix64::new(0xD4F4_2026_0001);
        for &(n, k, tile_k) in &[
            (64usize, 256usize, 256usize),
            (128, 512, 256),
            (48, 1024, 512),
            (37, 176, 64), // non-multiple of 16 rows and non-multiple of 64 cols (`176 = 11 * 16`)!
        ] {
            let mut packed = vec![0u8; n * (k / 2)];
            for b in &mut packed {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
            // Explicitly inject lots of `-0.0 (0x8)` nibbles in both low and high positions!
            for i in (0..packed.len()).step_by(5) {
                packed[i] = (packed[i] & 0xF0) | 0x08;
            }
            for i in (1..packed.len()).step_by(7) {
                packed[i] = (packed[i] & 0x0F) | 0x80;
            }
            let mut scales = vec![0u8; n * (k / 16)];
            for s in &mut scales {
                *s = ((rng.next_u64() % 127) as u8) & 0x7F;
            }

            let raw = NvFp4Tensor::try_new(n, k, packed, scales, 0.03125).expect("valid tensor");
            let df4 = DFloat4Tensor::encode_with_tile_k(&raw, tile_k).expect("encode ok");
            let wire = df4.to_bytes();
            let df4_reloaded = DFloat4Tensor::from_bytes(&wire).expect("deserialize ok");
            let decoded = df4_reloaded.decode().expect("decode ok");

            assert_bit_exact_dequant(&raw, &decoded);
        }
    }

    #[test]
    fn test_dfloat4_bit_exact_roundtrip_gaussian_and_laplacian() {
        let mut rng = SplitMix64::new(0xBEEF_CAFE_4444);
        let n = 128usize;
        let k = 1024usize;

        let gauss: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.02).collect();
        let nv_gauss = NvFp4Tensor::quantize_f32(&gauss, n, k).expect("quantize gaussian");
        let df_gauss = DFloat4Tensor::encode(&nv_gauss).expect("encode gaussian");
        let dec_gauss = df_gauss.decode().expect("decode gaussian");
        assert_bit_exact_dequant(&nv_gauss, &dec_gauss);
        assert!(
            df_gauss.bits_per_weight() < nv_gauss.raw_bits_per_weight(),
            "Gaussian DFloat4 bpw {:.4} must beat raw {:.4}",
            df_gauss.bits_per_weight(),
            nv_gauss.raw_bits_per_weight()
        );

        let lap: Vec<f32> = (0..n * k).map(|_| rng.next_laplacian() * 0.015).collect();
        let nv_lap = NvFp4Tensor::quantize_f32(&lap, n, k).expect("quantize laplacian");
        let df_lap = DFloat4Tensor::encode(&nv_lap).expect("encode laplacian");
        let dec_lap = df_lap.decode().expect("decode laplacian");
        assert_bit_exact_dequant(&nv_lap, &dec_lap);
        assert!(
            df_lap.bits_per_weight() < df_gauss.bits_per_weight(),
            "Laplacian DFloat4 bpw {:.4} should compress tighter than Gaussian {:.4}",
            df_lap.bits_per_weight(),
            df_gauss.bits_per_weight()
        );

        // Edge case: all-zero tensor (single-symbol Huffman tree!).
        let zeros = vec![0.0f32; 64 * 256];
        let nv_zero = NvFp4Tensor::quantize_f32(&zeros, 64, 256).expect("quantize zeros");
        let df_zero = DFloat4Tensor::encode(&nv_zero).expect("encode zeros");
        let dec_zero = df_zero.decode().expect("decode zeros");
        assert_bit_exact_dequant(&nv_zero, &dec_zero);
        assert!(
            df_zero.bits_per_weight() < 1.0,
            "All-zero DFloat4 bpw {:.4} must be < 1.0 bpw",
            df_zero.bits_per_weight()
        );
    }

    #[test]
    fn test_cluster_delta_moe_linear_space_gemm_and_compression() {
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        let n = 64usize;
        let k = 256usize;
        let num_experts = 16usize;
        let num_clusters = 2usize;

        // Generate 2 correlated expert families + fine-grained Laplacian expert deltas.
        let base_a: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.04).collect();
        let base_b: Vec<f32> = (0..n * k).map(|_| rng.next_gaussian() * 0.04).collect();
        let mut expert_vecs = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let proto = if e < 8 { &base_a } else { &base_b };
            let w: Vec<f32> = proto
                .iter()
                .map(|&b| b + rng.next_laplacian() * 0.008)
                .collect();
            expert_vecs.push(w);
        }
        let expert_refs: Vec<&[f32]> = expert_vecs.iter().map(Vec::as_slice).collect();

        // 1. High-SQNR mode (`lambda = 0.0`)
        let layer_hi = ClusterDeltaLayer::encode(
            &expert_refs,
            n,
            k,
            ClusterDeltaConfig {
                num_clusters,
                kmeans_iters: 6,
                residual_lambda_rate: 0.0,
                tile_k: 256,
                base_scaling: ClusterBaseScaling::OptimalProjection,
            },
        )
        .expect("encode high-SQNR cluster-delta layer");

        let single_nvfp4 = NvFp4Tensor::quantize_f32(&expert_vecs[0], n, k).expect("single nvfp4");
        let sqnr_single = compute_sqnr_db(&expert_vecs[0], &single_nvfp4.dequantize_f32());
        let recon0 = layer_hi.reconstruct_expert_f32(0).expect("reconstruct 0");
        let sqnr_hi = compute_sqnr_db(&expert_vecs[0], &recon0);
        assert!(
            sqnr_hi > sqnr_single + 5.0,
            "Dual-stage Cluster-Delta SQNR ({sqnr_hi:.2} dB) must beat single NVFP4 ({sqnr_single:.2} dB) by > 5 dB"
        );

        // 2. Verify Linear-Space W4A4 GEMM (`B_c x + ΔW_e x` without materializing W_e) matches materialized W4A4!
        let m = 8usize;
        let act_f32: Vec<f32> = (0..m * k).map(|_| rng.next_gaussian() * 0.5).collect();
        let act_nvfp4 = NvFp4Tensor::quantize_f32(&act_f32, m, k).expect("quantize act");
        let act_deq = act_nvfp4.dequantize_f32();

        for exp_idx in [0usize, 7, 8, 15] {
            let y_linear = layer_hi
                .linear_space_w4a4_gemm_f32(exp_idx, &act_nvfp4)
                .expect("linear space gemm");
            let w_mat = layer_hi
                .reconstruct_expert_f32(exp_idx)
                .expect("materialized w");
            for mr in 0..m {
                for nr in 0..n {
                    let mut expected = 0.0f32;
                    for kk in 0..k {
                        expected += act_deq[mr * k + kk] * w_mat[nr * k + kk];
                    }
                    let got = y_linear[mr * n + nr];
                    let diff = (got - expected).abs();
                    assert!(
                        diff <= 1e-4 * expected.abs().max(1.0),
                        "exp {exp_idx} ({mr},{nr}): linear-space {got} vs materialized {expected} (diff {diff})"
                    );
                }
            }
        }

        // 3. Sub-3.2 bpw rate-distortion mode (`lambda = 0.16`)
        let layer_compact = ClusterDeltaLayer::encode(
            &expert_refs,
            n,
            k,
            ClusterDeltaConfig {
                num_clusters,
                kmeans_iters: 6,
                residual_lambda_rate: 0.16,
                tile_k: 256,
                base_scaling: ClusterBaseScaling::OptimalProjection,
            },
        )
        .expect("encode compact cluster-delta layer");
        assert!(
            layer_compact.bits_per_weight() < 3.2,
            "Compact Cluster-Delta bpw ({:.3}) should drop well below 4.50 bpw",
            layer_compact.bits_per_weight()
        );
        let sqnr_compact = compute_sqnr_db(
            &expert_vecs[0],
            &layer_compact.reconstruct_expert_f32(0).expect("recon"),
        );
        assert!(
            sqnr_compact > 18.0,
            "Compact Cluster-Delta SQNR ({sqnr_compact:.2} dB) must stay high"
        );
    }

    #[test]
    fn test_dfloat4_bit_exact_real_qwen4_nvfp4_checkpoint() {
        use std::fs::File;
        use std::io::{Read, Seek, SeekFrom};

        let path = "/models/Qwen4-35B-A3B-NVFP4/model-00001-of-00007.safetensors";
        let Ok(mut file) = File::open(path) else {
            return;
        };
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).expect("read header len");
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes).expect("read header json");
        let hdr_str = std::str::from_utf8(&hdr_bytes).expect("utf8 header");
        let base_off = (8 + hdr_len) as u64;

        // Parse data_offsets for expert 0 gate_proj.{weight, weight_scale, weight_scale_2}.
        let extract_slice = |file: &mut File, key: &str| -> Vec<u8> {
            let needle = format!("\"{key}\":");
            let start = hdr_str.find(&needle).expect("find tensor key");
            let sub = &hdr_str[start..];
            let do_pos = sub.find("\"data_offsets\":[").expect("find data_offsets") + 16;
            let end_pos = sub[do_pos..].find(']').expect("find closing bracket");
            let nums: Vec<u64> = sub[do_pos..do_pos + end_pos]
                .split(',')
                .map(|s| s.trim().parse::<u64>().expect("parse offset"))
                .collect();
            let byte_len = (nums[1] - nums[0]) as usize;
            let mut buf = vec![0u8; byte_len];
            file.seek(SeekFrom::Start(base_off + nums[0]))
                .expect("seek tensor");
            file.read_exact(&mut buf).expect("read tensor slice");
            buf
        };

        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let (n, k) = if proj == "down_proj" {
                (2048usize, 512usize)
            } else {
                (512usize, 2048usize)
            };
            let prefix = format!("model.language_model.layers.0.mlp.experts.0.{proj}");
            let w_bytes = extract_slice(&mut file, &format!("{prefix}.weight"));
            let s_bytes = extract_slice(&mut file, &format!("{prefix}.weight_scale"));
            let s2_bytes = extract_slice(&mut file, &format!("{prefix}.weight_scale_2"));
            let scale2 = f32::from_le_bytes(s2_bytes.try_into().expect("4B f32"));

            let raw = NvFp4Tensor::try_new(n, k, w_bytes, s_bytes, scale2).expect("real nvfp4");
            let df4 = DFloat4Tensor::encode(&raw).expect("encode real nvfp4");
            let decoded = df4.decode().expect("decode real nvfp4");
            assert_bit_exact_dequant(&raw, &decoded);
        }
    }

    #[test]
    fn test_bounded_huffman_lengths_large_alphabet_no_u16_wrap() {
        // m = 3000, max_bits = 12 => arena exceeds u16::MAX (65_535).
        let freqs = vec![1u64; 3000];
        let lengths = build_bounded_huffman_lengths(&freqs, 12);
        assert_eq!(lengths.len(), 3000);
        assert!(
            lengths.iter().all(|&l| (1..=12).contains(&l)),
            "all active symbols must receive valid lengths in 1..=12"
        );
        let kraft: u32 = lengths.iter().map(|&l| 1u32 << (12 - l)).sum();
        assert_eq!(kraft, 1u32 << 12, "Kraft equality must hold exactly");
    }

    #[test]
    fn test_canonical_e2m1_rn_nan_maps_to_zero() {
        assert_eq!(f32_to_canonical_e2m1_rn(f32::NAN), 0);
        assert_eq!(f32_to_canonical_e2m1_rn(-f32::NAN), 0);
        assert_eq!(f32_to_canonical_e2m1_rn(f32::from_bits(0x7F80_0001)), 0);
        assert_eq!(f32_to_canonical_e2m1_rn(6.0), 7);
        assert_eq!(f32_to_canonical_e2m1_rn(-6.0), 0x0F);
    }

    #[test]
    fn test_from_bytes_rejects_crafted_overflow_and_mismatched_headers() {
        let build_payload = |n_val: u64, k_val: u64| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&DFLOAT4_MAGIC);
            bytes.extend_from_slice(&DFLOAT4_VERSION.to_le_bytes());
            bytes.extend_from_slice(&n_val.to_le_bytes());
            bytes.extend_from_slice(&k_val.to_le_bytes());
            bytes.extend_from_slice(&64u32.to_le_bytes());
            bytes.extend_from_slice(&1.0f32.to_le_bytes());
            let mut e2m1_lens = [0u8; DFLOAT4_PAIR_SYMBOLS];
            e2m1_lens[0] = 1;
            e2m1_lens[1] = 1;
            bytes.extend_from_slice(&e2m1_lens);
            let mut scale_lens = [0u8; DFLOAT4_SCALE_SYMBOLS];
            scale_lens[0] = 1;
            scale_lens[1] = 1;
            bytes.extend_from_slice(&scale_lens);
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes
        };

        assert!(matches!(
            DFloat4Tensor::from_bytes(&build_payload(u64::MAX - 5, 16)),
            Err(DFloat4Error::CorruptBitstream { .. })
        ));
        assert!(matches!(
            DFloat4Tensor::from_bytes(&build_payload(16, 64)),
            Err(DFloat4Error::CorruptBitstream { .. })
        ));
    }

    #[test]
    fn test_entropy_constrained_quantize_large_finite_weights_no_overflow() {
        let w_big = vec![2.0e38_f32; 16];
        let t_big = NvFp4Tensor::quantize_f32_entropy_constrained(&w_big, 1, 16, 0.01)
            .expect("2e38 ec quantize");
        assert!(t_big.weight_scale_2().is_finite() && t_big.weight_scale_2() > 0.0);
        let deq_big = t_big.dequantize_f32();
        assert!(deq_big.iter().all(|v| v.is_finite() && *v > 1e38));
        let rt = DFloat4Tensor::encode(&t_big)
            .and_then(|df| DFloat4Tensor::from_bytes(&df.to_bytes()))
            .and_then(|df| df.decode())
            .expect("dfloat4 roundtrip on 2e38");
        assert_eq!(rt, t_big);

        let mut w_1e22 = vec![0.0_f32; 16];
        w_1e22[0] = 1.0e22;
        w_1e22[1] = 5.0e21;
        w_1e22[2] = 3.0e21;
        w_1e22[3] = 2.0e21;
        let t_1e22 = NvFp4Tensor::quantize_f32_entropy_constrained(&w_1e22, 1, 16, 0.0)
            .expect("1e22 quantize");
        let deq = t_1e22.dequantize_f32();
        assert!(
            (deq[0] - 1.0e22).abs() / 1.0e22 < 0.15,
            "deq[0..4]={:?}",
            &deq[..4]
        );
    }
}
