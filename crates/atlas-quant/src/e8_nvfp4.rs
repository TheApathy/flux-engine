// SPDX-License-Identifier: AGPL-3.0-only

//! Gosset `E8 ∩ E2M1^8` direct-to-`E2M1` hardware lattice quantizer (`E8-NVFP4`).
//!
//! Exploits the exact algebraic coincidence between the 8-dimensional Gosset lattice
//! `E_8 = D_8 ∪ (D_8 + 1/2 · 1_8)` and IEEE / NVIDIA 4-bit `E2M1` (`{0, ±0.5, ±1, ±1.5,
//! ±2, ±3, ±4, ±6}`):
//! - **100%** of `E_8` Shells 0, 1, 2, and 3 (`1 + 240 + 2,160 + 6,720 = 9,121` vectors)
//!   have coordinates that are exact `E2M1` values.
//! - **`87,665`** vectors up to `||v||^2 <= 12` lie in `E_8 ∩ E2M1^8`.
//! - Selecting the `65,536` (`16-bit`) lowest-norm vectors yields **`2.00 bpw`** lattice
//!   codes + **`0.50 bpw`** `UE4M3` per-16 scale = **`2.50 bpw`** total, unpacking each
//!   `u16` codeword directly into a single `u32` (`8 × E2M1` nibbles) in GPU integer
//!   registers with **zero FP16 expansion** before `OMMA.SF.16864`.

use std::sync::OnceLock;
use thiserror::Error;

use crate::fp8::fp8_e4m3_to_f32;

/// Number of coordinates per Gosset `E_8` lattice vector (`8 × E2M1` = `1 × u32`).
pub const E8_DIM: usize = 8;

/// Number of weights sharing a single `UE4M3` hardware block scale (`2 × E_8` vectors).
pub const NVFP4_BLOCK_SIZE: usize = 16;

/// Total codewords in the `16-bit` `E8-NVFP4` codebook (`2^16`).
pub const E8_CODEBOOK_SIZE: usize = 65_536;

/// Number of 16-codeword sign-bucket entries (`s >= 4` orbits) in the compact SRAM decoder.
pub const E8_NUM_BUCKETS: usize = 3_954;

/// Codeword threshold separating 16-way sign buckets (`< 63,264`) from direct entries.
pub const E8_DIRECT_OFFSET: u16 = (E8_NUM_BUCKETS * 16) as u16;

/// Number of direct `u32` entries (`s < 4` orbits + boundary tail) in the compact SRAM decoder.
pub const E8_NUM_DIRECT: usize = E8_CODEBOOK_SIZE - (E8_NUM_BUCKETS * 16);

/// Open-addressed hash table capacity (`2^17`) for `O(1)` `packed_e2m1x8 -> u16` lookup.
const HASH_CAP: usize = 131_072;
const HASH_EMPTY: u32 = u32::MAX;

/// Exact IEEE / NVIDIA 4-bit `E2M1` lookup table (`nib 0..16 -> f32`).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Full Coset-0 (`D_8`) sorted-magnitude leaders `(norm_sq, magnitudes_x1)` in `C_65536`.
const FULL_COS0_LEADERS: [(u8, [u8; 8]); 14] = [
    (0, [0, 0, 0, 0, 0, 0, 0, 0]),
    (2, [1, 1, 0, 0, 0, 0, 0, 0]),
    (4, [1, 1, 1, 1, 0, 0, 0, 0]),
    (4, [2, 0, 0, 0, 0, 0, 0, 0]),
    (6, [1, 1, 1, 1, 1, 1, 0, 0]),
    (6, [2, 1, 1, 0, 0, 0, 0, 0]),
    (8, [1, 1, 1, 1, 1, 1, 1, 1]),
    (8, [2, 1, 1, 1, 1, 0, 0, 0]),
    (8, [2, 2, 0, 0, 0, 0, 0, 0]),
    (10, [2, 1, 1, 1, 1, 1, 1, 0]),
    (10, [2, 2, 1, 1, 0, 0, 0, 0]),
    (10, [3, 1, 0, 0, 0, 0, 0, 0]),
    (12, [3, 1, 1, 1, 0, 0, 0, 0]),
    (12, [2, 2, 2, 0, 0, 0, 0, 0]),
];

/// Full Coset-1 (`D_8 + 1/2`) leaders `(norm_sq, num_three_halves)` in `C_65536`.
const FULL_COS1_LEADERS: [(u8, usize); 6] = [(2, 0), (4, 1), (6, 2), (8, 3), (10, 4), (12, 5)];

/// Errors returned by `E8-NVFP4` quantization and GEMM routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum E8Nvfp4Error {
    /// Matrix dimensions are empty or `k` is not a multiple of 16.
    #[error(
        "invalid matrix dimensions ({rows}, {cols}): rows > 0 and cols divisible by 16 required"
    )]
    InvalidDimensions { rows: usize, cols: usize },
    /// Slice length does not match expected matrix shape.
    #[error("buffer length mismatch for {name}: expected {expected}, got {actual}")]
    LengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Calibration Hessian is not positive-definite even after diagonal damping.
    #[error("calibration Hessian failed LDL decomposition at column {col}")]
    NonPositiveDefiniteHessian { col: usize },
}

/// Quantization solver mode for `E8-NVFP4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum E8QuantMode {
    /// Exact Conway-Sloane lattice search + local `UE4M3` multi-scale search + Rayleigh rescaling.
    #[default]
    RoundToNearest,
    /// Second-order 8-column Block-LDLQ error feedback + Hessian-weighted Rayleigh rescaling.
    BlockLdlq,
}

/// Configuration for `E8-NVFP4` matrix quantization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct E8QuantConfig {
    /// Solver mode (`RoundToNearest` vs `BlockLdlq`).
    pub mode: E8QuantMode,
    /// Number of neighboring `UE4M3` codes (`±scale_search_radius`) evaluated per 16-block.
    pub scale_search_radius: u8,
    /// Relative diagonal damping `λ` added to `H` (`λ * tr(H)/K`) during `BlockLdlq`.
    pub hessian_damp: f64,
}

impl Default for E8QuantConfig {
    fn default() -> Self {
        Self {
            mode: E8QuantMode::RoundToNearest,
            scale_search_radius: 6,
            hessian_damp: 1e-2,
        }
    }
}

impl E8QuantConfig {
    /// Default round-to-nearest lattice + multi-scale + Rayleigh configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Second-order Block-LDLQ configuration with default damping (`1e-2`).
    #[must_use]
    pub fn block_ldlq() -> Self {
        Self {
            mode: E8QuantMode::BlockLdlq,
            ..Self::default()
        }
    }
}

/// Exact shell enumeration summary proving the `E_8 ∩ E2M1^8` theorem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct E8E2m1ShellSummary {
    /// Exact counts in `E_8 ∩ E2M1^8` for even squared norms `2*m`, `m = 0..=6` (`||v||^2 <= 12`).
    pub shell_counts: [usize; 7],
    /// Exact true Gosset `E_8` theta-series counts `1 + 240 σ_3(m)` for `m = 0..=6`.
    pub true_e8_counts: [usize; 7],
    /// Cumulative `E_8 ∩ E2M1^8` vector count through Shell 3 (`||v||^2 <= 6`).
    pub cumulative_shell3: usize,
    /// Cumulative `E_8 ∩ E2M1^8` vector count through Shell 6 (`||v||^2 <= 12`).
    pub cumulative_norm12: usize,
}

/// Compact `E8-NVFP4` (`65,536`-codeword) encoder/decoder with GPU-identical SRAM tables.
#[derive(Debug, Clone)]
pub struct E8Nvfp4Codebook {
    bucket_base: Box<[u32; E8_NUM_BUCKETS]>,
    bucket_meta: Box<[u16; E8_NUM_BUCKETS]>,
    direct_words: Box<[u32; E8_NUM_DIRECT]>,
    hash_keys: Box<[u32; HASH_CAP]>,
    hash_codes: Box<[u16; HASH_CAP]>,
    l17_uperms: Vec<[u8; 8]>,
}

/// Quantized `[rows, cols]` weight matrix in `2.50 bpw` `E8-NVFP4` hardware format.
#[derive(Debug, Clone, PartialEq)]
pub struct E8Nvfp4QuantizedMatrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`, multiple of 16).
    pub cols: usize,
    /// `16-bit` Gosset `E_8 ∩ E2M1^8` codewords, row-major `[rows, cols / 8]`.
    pub codes: Vec<u16>,
    /// `8-bit` unsigned `UE4M3` block scales, row-major `[rows, cols / 16]`.
    pub block_scales_ue4m3: Vec<u8>,
    /// Closed-form Hessian Rayleigh post-scale `α*` (`f32` scalar, matching `weight_scale_2`).
    pub tensor_scale: f32,
}

/// Dense `4.50 bpw` `NVFP4` (`E2M1` + `UE4M3` per-16 + `F32` tensor scale) reference matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseNvfp4Matrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`, multiple of 16).
    pub cols: usize,
    /// Packed `E2M1` byte pairs (`lo = even col`, `hi = odd col`), `[rows, cols / 2]`.
    pub packed_e2m1: Vec<u8>,
    /// `UE4M3` per-16 block scales, `[rows, cols / 16]`.
    pub block_scales_ue4m3: Vec<u8>,
    /// Closed-form Rayleigh post-scale (`f32`).
    pub tensor_scale: f32,
}

/// Accuracy and bit-budget metrics for a quantized matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantMetrics {
    /// Unweighted Frobenius Signal-to-Quantization-Noise Ratio (`10 log10(||W||_F^2 / ||W - W_hat||_F^2)`).
    pub sqnr_db: f64,
    /// Hessian-weighted output SQNR (`10 log10(tr(W H W^T) / tr(E H E^T))`).
    pub hessian_sqnr_db: f64,
    /// Per-element Mean Squared Error (`||W - W_hat||_F^2 / (N * K)`).
    pub mse: f64,
    /// Cosine similarity between flattened `W` and `W_hat`.
    pub cosine: f64,
    /// Exact storage bits per weight including scales and metadata.
    pub bits_per_weight: f64,
}

/// Convert a 4-bit `E2M1` nibble (`0..16`) to `f32`.
#[inline]
#[must_use]
pub fn e2m1_nibble_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Convert `f32` to 4-bit IEEE/NVIDIA `E2M1` using round-to-nearest-even (`-0.0 -> 0x0`).
#[inline]
#[must_use]
pub fn f32_to_e2m1_nibble(x: f32) -> u8 {
    if !x.is_finite() || x == 0.0 {
        return 0;
    }
    let a = x.abs();
    let idx: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a <= 5.00 {
        6
    } else {
        7
    };
    if idx == 0 {
        0
    } else if x.is_sign_negative() {
        0x8 | idx
    } else {
        idx
    }
}

/// Pack 8 exact/rounded `f32` values into a `u32` holding `8 × E2M1` nibbles.
#[inline]
#[must_use]
pub fn pack_e2m1x8(vals: &[f32; 8]) -> u32 {
    let mut word = 0u32;
    for (j, &v) in vals.iter().enumerate() {
        word |= u32::from(f32_to_e2m1_nibble(v)) << (4 * j);
    }
    word
}

/// Unpack a `u32` holding `8 × E2M1` nibbles into `[f32; 8]`.
#[inline]
#[must_use]
pub fn unpack_e2m1x8(word: u32) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    for (j, slot) in out.iter_mut().enumerate() {
        let nib = ((word >> (4 * j)) & 0xF) as u8;
        *slot = e2m1_nibble_to_f32(nib);
    }
    out
}

/// Convert an unsigned 8-bit `UE4M3` scale byte (`0x00..=0x7E`, `0x7F -> 0.0`) to `f32`.
#[inline]
#[must_use]
pub fn ue4m3_to_f32(byte: u8) -> f32 {
    fp8_e4m3_to_f32(byte & 0x7F)
}

/// Convert a non-negative `f32` scale into the nearest unsigned `UE4M3` byte (`0x00..=0x7E`).
#[must_use]
pub fn f32_to_ue4m3(val: f32) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    if val >= 448.0 {
        return 0x7E;
    }
    let mut lo = 0u8;
    let mut hi = 0x7Eu8;
    while lo + 1 < hi {
        let mid = u8::midpoint(lo, hi);
        if ue4m3_to_f32(mid) <= val {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let vlo = ue4m3_to_f32(lo);
    let vhi = ue4m3_to_f32(hi);
    let dlo = (val - vlo).abs();
    let dhi = (vhi - val).abs();
    if dlo < dhi || (dlo == dhi && (lo & 1) == 0) {
        lo
    } else {
        hi
    }
}

/// Advance a slice of `u8` in reverse-lexicographic (descending-start) permutation order.
fn next_perm_desc(arr: &mut [u8]) -> bool {
    let n = arr.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && arr[i - 1] <= arr[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let pivot = i - 1;
    let mut j = n - 1;
    while arr[j] >= arr[pivot] {
        j -= 1;
    }
    arr.swap(pivot, j);
    arr[i..].reverse();
    true
}

/// Enumerate all unique unsigned permutations of `sorted_desc_mags` in descending lex order.
fn unique_unsigned_perms(sorted_desc_mags: [u8; 8]) -> Vec<[u8; 8]> {
    let mut cur = sorted_desc_mags;
    let mut out = vec![cur];
    while next_perm_desc(&mut cur) {
        out.push(cur);
    }
    out
}

/// Verify the `E_8 ∩ E2M1^8` shell theorem programmatically up to `||v||^2 <= 12`.
#[must_use]
pub fn verify_e8_e2m1_shells() -> E8E2m1ShellSummary {
    const TRUE_E8: [usize; 7] = [1, 240, 2_160, 6_720, 17_520, 30_240, 60_480];
    const INT_MAGS: [u8; 6] = [0, 1, 2, 3, 4, 6];
    let mut counts = [0usize; 7];

    // Coset 0: D_8 ∩ E2M1^8 (non-increasing 8-tuples from INT_MAGS with even sum and norm^2 <= 12)
    fn walk_d8(
        idx: usize,
        max_mag_idx: usize,
        cur: &mut [u8; 8],
        int_mags: &[u8; 6],
        counts: &mut [usize; 7],
    ) {
        if idx == 8 {
            let sum_m: u32 = cur.iter().map(|&x| u32::from(x)).sum();
            if !sum_m.is_multiple_of(2) {
                return;
            }
            let norm2: usize = cur.iter().map(|&x| usize::from(x) * usize::from(x)).sum();
            if norm2 <= 12 && norm2.is_multiple_of(2) {
                let nz = cur.iter().filter(|&&x| x > 0).count();
                let n_perms = unique_unsigned_perms(*cur).len();
                counts[norm2 / 2] += n_perms * (1usize << nz);
            }
            return;
        }
        for m_i in (0..=max_mag_idx).rev() {
            cur[idx] = int_mags[m_i];
            walk_d8(idx + 1, m_i, cur, int_mags, counts);
        }
    }

    let mut scratch = [0u8; 8];
    walk_d8(0, INT_MAGS.len() - 1, &mut scratch, &INT_MAGS, &mut counts);

    // Coset 1: (D_8 + 1/2) ∩ E2M1^8 -> coordinates in {±0.5, ±1.5}
    // With r coordinates of |v_i| = 1.5 and (8 - r) of |v_i| = 0.5, norm^2 = 9r/4 + (8-r)/4 = 2 + 2r.
    for r in 0..=5usize {
        let mut mags = [1u8; 8]; // 1 -> 0.5, 3 -> 1.5
        for slot in mags.iter_mut().take(r) {
            *slot = 3;
        }
        let n_perms = unique_unsigned_perms(mags).len();
        let norm2 = 2 + 2 * r;
        counts[norm2 / 2] += n_perms * 128;
    }

    let cumulative_shell3 = counts[0] + counts[1] + counts[2] + counts[3];
    let cumulative_norm12 = counts.iter().sum();

    E8E2m1ShellSummary {
        shell_counts: counts,
        true_e8_counts: TRUE_E8,
        cumulative_shell3,
        cumulative_norm12,
    }
}

#[inline]
fn hash_word32(mut x: u32) -> usize {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as usize) & (HASH_CAP - 1)
}

/// Global singleton for the `65,536`-entry `E8-NVFP4` codebook.
#[must_use]
pub fn global_e8_codebook() -> &'static E8Nvfp4Codebook {
    static CODEBOOK: OnceLock<E8Nvfp4Codebook> = OnceLock::new();
    CODEBOOK.get_or_init(E8Nvfp4Codebook::new)
}

impl Default for E8Nvfp4Codebook {
    fn default() -> Self {
        Self::new()
    }
}

impl E8Nvfp4Codebook {
    /// Construct the deterministic `65,536`-vector `E8 ∩ E2M1^8` codebook and `32 KiB` SRAM tables.
    #[must_use]
    pub fn new() -> Self {
        // Ordered leaders matching `e8_nvfp4_gemm.cu` compact SRAM decoder:
        // (coset, doubled_magnitudes) where doubled_magnitudes stores 2 * |v_j| in u8.
        let leader_specs: [(u8, [u8; 8]); 21] = [
            (0, [0, 0, 0, 0, 0, 0, 0, 0]),
            (0, [2, 2, 0, 0, 0, 0, 0, 0]),
            (1, [1, 1, 1, 1, 1, 1, 1, 1]),
            (0, [2, 2, 2, 2, 0, 0, 0, 0]),
            (0, [4, 0, 0, 0, 0, 0, 0, 0]),
            (1, [3, 1, 1, 1, 1, 1, 1, 1]),
            (0, [2, 2, 2, 2, 2, 2, 0, 0]),
            (0, [4, 2, 2, 0, 0, 0, 0, 0]),
            (1, [3, 3, 1, 1, 1, 1, 1, 1]),
            (0, [2, 2, 2, 2, 2, 2, 2, 2]),
            (0, [4, 2, 2, 2, 2, 0, 0, 0]),
            (0, [4, 4, 0, 0, 0, 0, 0, 0]),
            (1, [3, 3, 3, 1, 1, 1, 1, 1]),
            (0, [4, 2, 2, 2, 2, 2, 2, 0]),
            (0, [4, 4, 2, 2, 0, 0, 0, 0]),
            (0, [6, 2, 0, 0, 0, 0, 0, 0]),
            (1, [3, 3, 3, 3, 1, 1, 1, 1]),
            (1, [3, 3, 3, 3, 3, 1, 1, 1]),
            (0, [6, 2, 2, 2, 0, 0, 0, 0]),
            (0, [4, 4, 4, 0, 0, 0, 0, 0]),
            (0, [4, 4, 2, 2, 2, 2, 0, 0]),
        ];

        let mut bucket_base = Vec::with_capacity(E8_NUM_BUCKETS);
        let mut bucket_meta = Vec::with_capacity(E8_NUM_BUCKETS);
        let mut direct_words = Vec::with_capacity(E8_NUM_DIRECT);
        let mut l17_uperms = Vec::with_capacity(75);

        for (lid, &(coset, dmags)) in leader_specs.iter().enumerate() {
            let uperms = unique_unsigned_perms(dmags);
            for (uidx, &u) in uperms.iter().enumerate() {
                if coset == 0 {
                    let mut nz_pos = [0usize; 8];
                    let mut s = 0usize;
                    for (j, &dm) in u.iter().enumerate() {
                        if dm > 0 {
                            nz_pos[s] = j;
                            s += 1;
                        }
                    }

                    if lid == 20 {
                        if uidx < 75 {
                            let mut half_u = [0u8; 8];
                            for j in 0..8 {
                                half_u[j] = u[j] / 2;
                            }
                            l17_uperms.push(half_u);
                        }
                        if uidx >= 74 {
                            if uidx == 74 {
                                for mask in 0..15u32 {
                                    let mut v = [0.0f32; 8];
                                    for j in 0..8 {
                                        v[j] = f32::from(u[j]) * 0.5;
                                    }
                                    for (b_i, &pos) in nz_pos.iter().take(s).enumerate() {
                                        if ((mask >> b_i) & 1) != 0 {
                                            v[pos] = -v[pos];
                                        }
                                    }
                                    direct_words.push(pack_e2m1x8(&v));
                                }
                            }
                            break;
                        }
                    }

                    if s >= 4 {
                        let meta = (nz_pos[0] as u16)
                            | ((nz_pos[1] as u16) << 3)
                            | ((nz_pos[2] as u16) << 6)
                            | ((nz_pos[3] as u16) << 9);
                        let hi_count = 1u32 << (s - 4);
                        for hi in 0..hi_count {
                            let mut v = [0.0f32; 8];
                            for j in 0..8 {
                                v[j] = f32::from(u[j]) * 0.5;
                            }
                            for b_i in 4..s {
                                if ((hi >> (b_i - 4)) & 1) != 0 {
                                    v[nz_pos[b_i]] = -v[nz_pos[b_i]];
                                }
                            }
                            bucket_base.push(pack_e2m1x8(&v));
                            bucket_meta.push(meta);
                        }
                    } else {
                        let count = 1u32 << s;
                        for mask in 0..count {
                            let mut v = [0.0f32; 8];
                            for j in 0..8 {
                                v[j] = f32::from(u[j]) * 0.5;
                            }
                            for (b_i, &pos) in nz_pos.iter().take(s).enumerate() {
                                if ((mask >> b_i) & 1) != 0 {
                                    v[pos] = -v[pos];
                                }
                            }
                            direct_words.push(pack_e2m1x8(&v));
                        }
                    }
                } else {
                    // Coset 1: low 4 bits = signs of coords 0..3, bit 12 = parity enable on coord 7.
                    let meta: u16 = (1 << 3) | (2 << 6) | (3 << 9) | (1 << 12);
                    for hi in 0..8u32 {
                        let mut v = [0.0f32; 8];
                        let mut sum_twice = 0i32;
                        for j in 0..8 {
                            let mut dm = i32::from(u[j]);
                            if (4..7).contains(&j) && ((hi >> (j - 4)) & 1) != 0 {
                                dm = -dm;
                            }
                            if j < 7 {
                                sum_twice += dm;
                            } else {
                                // Enforce sum(v) % 2 == 0 <=> sum(2*v) % 4 == 0 when sub == 0.
                                if (sum_twice + dm).rem_euclid(4) != 0 {
                                    dm = -dm;
                                }
                                sum_twice += dm;
                            }
                            v[j] = (dm as f32) * 0.5;
                        }
                        debug_assert_eq!(sum_twice.rem_euclid(4), 0);
                        bucket_base.push(pack_e2m1x8(&v));
                        bucket_meta.push(meta);
                    }
                }
            }
        }

        assert_eq!(
            bucket_base.len(),
            E8_NUM_BUCKETS,
            "unexpected bucket count: {}",
            bucket_base.len()
        );
        assert_eq!(
            direct_words.len(),
            E8_NUM_DIRECT,
            "unexpected direct word count: {}",
            direct_words.len()
        );

        let bucket_base: Box<[u32; E8_NUM_BUCKETS]> = bucket_base
            .into_boxed_slice()
            .try_into()
            .expect("bucket_base length verified");
        let bucket_meta: Box<[u16; E8_NUM_BUCKETS]> = bucket_meta
            .into_boxed_slice()
            .try_into()
            .expect("bucket_meta length verified");
        let direct_words: Box<[u32; E8_NUM_DIRECT]> = direct_words
            .into_boxed_slice()
            .try_into()
            .expect("direct_words length verified");

        let hash_keys = vec![HASH_EMPTY; HASH_CAP]
            .into_boxed_slice()
            .try_into()
            .expect("HASH_CAP verified");
        let hash_codes = vec![0u16; HASH_CAP]
            .into_boxed_slice()
            .try_into()
            .expect("HASH_CAP verified");

        let mut tmp_cb = Self {
            bucket_base,
            bucket_meta,
            direct_words,
            hash_keys,
            hash_codes,
            l17_uperms,
        };

        for c in 0..=u16::MAX {
            let word = tmp_cb.decode_to_e2m1x8(c);
            let mut slot = hash_word32(word);
            while tmp_cb.hash_keys[slot] != HASH_EMPTY {
                slot = (slot + 1) & (HASH_CAP - 1);
            }
            tmp_cb.hash_keys[slot] = word;
            tmp_cb.hash_codes[slot] = c;
        }

        tmp_cb
    }

    /// Total GPU Shared Memory (`smem`) bytes required by the compact integer decoder (`32,812 B`).
    #[inline]
    #[must_use]
    pub const fn smem_table_bytes(&self) -> usize {
        E8_NUM_BUCKETS * 4 + E8_NUM_BUCKETS * 2 + E8_NUM_DIRECT * 4
    }

    /// Borrow the `[3954]` bucket base `E2M1x8` table for GPU `smem` / constant upload.
    #[inline]
    #[must_use]
    pub fn bucket_base_table(&self) -> &[u32; E8_NUM_BUCKETS] {
        &self.bucket_base
    }

    /// Borrow the `[3954]` bucket sign-position metadata table for GPU `smem` / constant upload.
    #[inline]
    #[must_use]
    pub fn bucket_meta_table(&self) -> &[u16; E8_NUM_BUCKETS] {
        &self.bucket_meta
    }

    /// Borrow the `[2272]` direct `E2M1x8` codeword table for GPU `smem` / constant upload.
    #[inline]
    #[must_use]
    pub fn direct_words_table(&self) -> &[u32; E8_NUM_DIRECT] {
        &self.direct_words
    }

    /// Borrow the `[131072]` open-addressed `packed_e2m1x8 -> slot` hash keys for GPU encoders.
    #[inline]
    #[must_use]
    pub fn hash_keys_table(&self) -> &[u32; HASH_CAP] {
        &self.hash_keys
    }

    /// Borrow the `[131072]` open-addressed `slot -> u16 codeword` hash values for GPU encoders.
    #[inline]
    #[must_use]
    pub fn hash_codes_table(&self) -> &[u16; HASH_CAP] {
        &self.hash_codes
    }

    /// Decode a `16-bit` codeword directly into packed `8 × E2M1` (`u32`) with **zero FP16 ops**.
    ///
    /// Bit-for-bit identical to `decode_e8_nvfp4_code()` in `e8_nvfp4_gemm.cu`.
    #[inline]
    #[must_use]
    pub fn decode_to_e2m1x8(&self, code: u16) -> u32 {
        if code >= E8_DIRECT_OFFSET {
            return self.direct_words[usize::from(code - E8_DIRECT_OFFSET)];
        }
        let b = usize::from(code >> 4);
        let sub = u32::from(code & 15);
        let base = self.bucket_base[b];
        let meta = u32::from(self.bucket_meta[b]);

        let mut flip = ((sub & 1) << 3) << ((meta & 7) << 2);
        flip |= ((sub & 2) << 2) << (((meta >> 3) & 7) << 2);
        flip |= ((sub & 4) << 1) << (((meta >> 6) & 7) << 2);
        flip |= (sub & 8) << (((meta >> 9) & 7) << 2);
        let par = (sub.count_ones() & (meta >> 12)) << 31;
        base ^ flip ^ par
    }

    /// Decode a `16-bit` codeword to `[f32; 8]`.
    #[inline]
    #[must_use]
    pub fn decode_to_f32x8(&self, code: u16) -> [f32; 8] {
        unpack_e2m1x8(self.decode_to_e2m1x8(code))
    }

    /// Look up the `u16` codeword of a canonical packed `E2M1x8` word in `O(1)`, if in `C_65536`.
    #[inline]
    #[must_use]
    pub fn lookup_packed_word(&self, word: u32) -> Option<u16> {
        let mut slot = hash_word32(word);
        loop {
            let k = self.hash_keys[slot];
            if k == word {
                return Some(self.hash_codes[slot]);
            }
            if k == HASH_EMPTY {
                return None;
            }
            slot = (slot + 1) & (HASH_CAP - 1);
        }
    }

    /// Exact `O(1)` Conway-Sloane nearest-neighbor encoder over all `65,536` `E8 ∩ E2M1^8` vectors.
    ///
    /// Minimizes `||x - v||_2^2` (maximizes `<x, v> - 1/2 ||v||_2^2`) with zero heuristic error.
    #[must_use]
    pub fn encode_conway_sloane_exact(&self, x: &[f32; 8]) -> (u16, [f32; 8]) {
        let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
        // Insertion sort 8 indices by descending |x[i]| (branch-predictable, zero alloc).
        for i in 1..8 {
            let key = order[i];
            let key_abs = x[key].abs();
            let mut j = i;
            while j > 0 && x[order[j - 1]].abs() < key_abs {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
        }

        let mut ax = [0.0f64; 8];
        let mut sx = [1.0f32; 8];
        for k in 0..8 {
            ax[k] = f64::from(x[order[k]].abs());
            sx[k] = if x[k] < 0.0 { -1.0 } else { 1.0 };
        }

        let mut best_score = f64::NEG_INFINITY;
        let mut best_word = 0u32;

        // 1. Evaluate all 14 complete Coset-0 (`D_8`) leader orbits in O(1) each.
        for &(n2, mags) in &FULL_COS0_LEADERS {
            let mut dot = 0.0f64;
            for k in 0..8 {
                if mags[k] > 0 {
                    dot += f64::from(mags[k]) * ax[k];
                }
            }
            let score = dot - 0.5 * f64::from(n2);
            if score > best_score {
                best_score = score;
                let mut v = [0.0f32; 8];
                for k in 0..8 {
                    let m = mags[k];
                    if m > 0 {
                        let idx = order[k];
                        v[idx] = sx[idx] * f32::from(m);
                    }
                }
                best_word = pack_e2m1x8(&v);
            }
        }

        // 2. Evaluate all 6 complete Coset-1 (`D_8 + 1/2`) leader orbits in O(1) each.
        let sum_ax: f64 = ax.iter().sum();
        let mut prefix_extra = 0.0f64;
        for &(n2, r) in &FULL_COS1_LEADERS {
            if r > 0 {
                prefix_extra += ax[r - 1];
            }
            let mut dot = 0.5 * sum_ax + prefix_extra;
            let mut v = [0.0f32; 8];
            let mut sum_twice = 0i32;
            for (k, &idx) in order.iter().enumerate() {
                let dm = if k < r { 3i32 } else { 1i32 };
                let signed_dm = if sx[idx] < 0.0 { -dm } else { dm };
                sum_twice += signed_dm;
                v[idx] = (signed_dm as f32) * 0.5;
            }
            if sum_twice.rem_euclid(4) != 0 {
                // Global optimum for r <= 5 flips the smallest-|x| coordinate (`order[7]`, |v|=0.5).
                dot -= ax[7];
                let last = order[7];
                v[last] = -v[last];
            }
            let score = dot - 0.5 * f64::from(n2);
            if score > best_score {
                best_score = score;
                best_word = pack_e2m1x8(&v);
            }
        }

        // 3. Exact boundary check for truncated leader L17 `(2, 2, 1, 1, 1, 1, 0, 0)` at norm^2 = 12.
        let ub17 = 2.0 * (ax[0] + ax[1]) + ax[2] + ax[3] + ax[4] + ax[5] - 6.0;
        if ub17 > best_score + 1e-12 {
            let mut v_greedy = [0.0f32; 8];
            v_greedy[order[0]] = sx[order[0]] * 2.0;
            v_greedy[order[1]] = sx[order[1]] * 2.0;
            for &idx in &order[2..6] {
                v_greedy[idx] = sx[idx];
            }
            let w_greedy = pack_e2m1x8(&v_greedy);
            if self.lookup_packed_word(w_greedy).is_some() {
                best_word = w_greedy;
            } else {
                for (uidx, u) in self.l17_uperms.iter().enumerate() {
                    if uidx < 74 {
                        let mut dot = 0.0f64;
                        for j in 0..8 {
                            if u[j] > 0 {
                                dot += f64::from(u[j]) * f64::from(x[j].abs());
                            }
                        }
                        let sc = dot - 6.0;
                        if sc > best_score {
                            best_score = sc;
                            let mut v = [0.0f32; 8];
                            for j in 0..8 {
                                if u[j] > 0 {
                                    v[j] = sx[j] * f32::from(u[j]);
                                }
                            }
                            best_word = pack_e2m1x8(&v);
                        }
                    } else {
                        let mut nz_pos = [0usize; 6];
                        let mut p = 0usize;
                        for (j, &uj) in u.iter().enumerate() {
                            if uj > 0 {
                                nz_pos[p] = j;
                                p += 1;
                            }
                        }
                        for mask in 0..15u32 {
                            let mut v = [0.0f32; 8];
                            let mut dot = 0.0f64;
                            for (b_i, &pos) in nz_pos.iter().enumerate() {
                                let mag = f32::from(u[pos]);
                                let val = if ((mask >> b_i) & 1) != 0 { -mag } else { mag };
                                v[pos] = val;
                                dot += f64::from(val) * f64::from(x[pos]);
                            }
                            let sc = dot - 6.0;
                            if sc > best_score {
                                best_score = sc;
                                best_word = pack_e2m1x8(&v);
                            }
                        }
                    }
                }
            }
        }

        let code = self
            .lookup_packed_word(best_word)
            .expect("all Conway-Sloane candidates belong to C_65536");
        (code, unpack_e2m1x8(best_word))
    }
}

/// Compute unit-upper-triangular `U` from `H = U D U^T` (reverse-order LDL factorization).
///
/// Used by QuIP#-style Block-LDLQ error feedback so column `j` compensates prior errors `i < j`.
pub(crate) fn compute_upper_ldl_u(
    hessian: &[f32],
    k: usize,
    rel_damp: f64,
) -> Result<Vec<f64>, E8Nvfp4Error> {
    if hessian.len() != k * k {
        return Err(E8Nvfp4Error::LengthMismatch {
            name: "hessian",
            expected: k * k,
            actual: hessian.len(),
        });
    }
    let mut a = vec![0.0f64; k * k];
    let mut trace = 0.0f64;
    for i in 0..k {
        for j in 0..k {
            a[i * k + j] = 0.5 * (f64::from(hessian[i * k + j]) + f64::from(hessian[j * k + i]));
        }
        trace += a[i * k + i].max(0.0);
    }
    let damp = (rel_damp * (trace / (k as f64))).max(1e-8);
    for i in 0..k {
        a[i * k + i] += damp;
    }

    // Reverse-pivot symmetric Gaussian elimination: A = U D U^T with U_{jj} = 1, U_{ij} = 0 (i > j).
    let mut u = vec![0.0f64; k * k];
    let mut d = vec![0.0f64; k];
    for j in (0..k).rev() {
        let mut dj = a[j * k + j];
        for m in (j + 1)..k {
            dj -= u[j * k + m] * u[j * k + m] * d[m];
        }
        if !dj.is_finite() || dj <= 1e-15 {
            return Err(E8Nvfp4Error::NonPositiveDefiniteHessian { col: j });
        }
        d[j] = dj;
        u[j * k + j] = 1.0;
        let inv_dj = 1.0 / dj;
        for i in 0..j {
            let mut s = a[i * k + j];
            for m in (j + 1)..k {
                s -= u[i * k + m] * u[j * k + m] * d[m];
            }
            u[i * k + j] = s * inv_dj;
        }
    }
    Ok(u)
}

/// Solve `delta * U_blk = rhs` in-place where `U_blk` is unit upper-triangular (`[blk, blk]`).
fn solve_right_unit_upper(rhs_and_out: &mut [f64], u_full: &[f64], cols: usize, c_base: usize) {
    let blk = rhs_and_out.len();
    for j in 0..blk {
        let mut v = rhs_and_out[j];
        for m in 0..j {
            v -= rhs_and_out[m] * u_full[(c_base + m) * cols + (c_base + j)];
        }
        rhs_and_out[j] = v;
    }
}

/// Closed-form Hessian Rayleigh rescaling scalar `α* = tr(W H W_tilde^T) / tr(W_tilde H W_tilde^T)`.
#[must_use]
pub fn compute_hessian_rayleigh_scale(
    w_true: &[f32],
    w_tilde: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
) -> f32 {
    let Some(expected) = rows.checked_mul(cols) else {
        return 1.0;
    };
    if expected == 0 || w_true.len() != expected || w_tilde.len() != expected {
        return 1.0;
    }
    if let Some(h) = hessian
        && cols.checked_mul(cols) != Some(h.len())
    {
        return 1.0;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut h_wq_buf = vec![0.0f64; cols];
    if let Some(h) = hessian {
        for r in 0..rows {
            let wt = &w_true[r * cols..(r + 1) * cols];
            let wq = &w_tilde[r * cols..(r + 1) * cols];
            h_wq_buf.fill(0.0);
            for (c1, &v) in wq.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let vf = f64::from(v);
                let h_row = &h[c1 * cols..(c1 + 1) * cols];
                for (dst, &hv) in h_wq_buf.iter_mut().zip(h_row.iter()) {
                    *dst += vf * f64::from(hv);
                }
            }
            for c2 in 0..cols {
                let hw = h_wq_buf[c2];
                num += f64::from(wt[c2]) * hw;
                den += f64::from(wq[c2]) * hw;
            }
        }
    } else {
        for (&wt, &wq) in w_true.iter().zip(w_tilde.iter()) {
            let wt64 = f64::from(wt);
            let wq64 = f64::from(wq);
            num += wt64 * wq64;
            den += wq64 * wq64;
        }
    }
    if den > 1e-30 && num > 0.0 {
        let ratio = (num / den) as f32;
        if ratio.is_finite() && ratio > 0.0 {
            ratio
        } else {
            1.0
        }
    } else {
        1.0
    }
}

/// Quantize a single 16-element group into `(ue4m3_byte, code0, code1, unscaled_hat16)`.
fn quantize_group16_e8(
    cb: &E8Nvfp4Codebook,
    w16: &[f32; 16],
    h_diag16: &[f32; 16],
    alpha_init: f32,
    radius: u8,
) -> (u8, u16, u16, [f32; 16]) {
    let mut g_amax = 0.0f32;
    let mut g_sq = 0.0f64;
    for &v in w16 {
        let a = v.abs();
        if a > g_amax {
            g_amax = a;
        }
        let vf = f64::from(v);
        g_sq += vf * vf;
    }
    if g_amax == 0.0 || alpha_init <= 0.0 {
        return (0, 0, 0, [0.0f32; 16]);
    }

    let est_scale =
        ((g_sq.sqrt() / 3.2).max(f64::from(g_amax) / 2.8) / f64::from(alpha_init)) as f32;
    let b_center = f32_to_ue4m3(est_scale).max(1);
    let b_lo = b_center.saturating_sub(radius).max(1);
    let b_hi = b_center.saturating_add(radius).min(0x7E);

    let mut best_err = f64::INFINITY;
    let mut best_b = b_center;
    let mut best_c0 = 0u16;
    let mut best_c1 = 0u16;
    let mut best_unscaled = [0.0f32; 16];

    for b in b_lo..=b_hi {
        let sb = ue4m3_to_f32(b);
        let eff_s = f64::from(alpha_init) * f64::from(sb);
        if eff_s <= 0.0 {
            continue;
        }
        let mut x0 = [0.0f32; 8];
        let mut x1 = [0.0f32; 8];
        for j in 0..8 {
            x0[j] = (f64::from(w16[j]) / eff_s) as f32;
            x1[j] = (f64::from(w16[8 + j]) / eff_s) as f32;
        }
        let (c0, u0) = cb.encode_conway_sloane_exact(&x0);
        let (c1, u1) = cb.encode_conway_sloane_exact(&x1);

        let mut err = 0.0f64;
        for j in 0..8 {
            let d0 = f64::from(w16[j]) - eff_s * f64::from(u0[j]);
            let d1 = f64::from(w16[8 + j]) - eff_s * f64::from(u1[j]);
            err += f64::from(h_diag16[j]) * d0 * d0 + f64::from(h_diag16[8 + j]) * d1 * d1;
        }
        if err < best_err {
            best_err = err;
            best_b = b;
            best_c0 = c0;
            best_c1 = c1;
            for j in 0..8 {
                best_unscaled[j] = sb * u0[j];
                best_unscaled[8 + j] = sb * u1[j];
            }
        }
    }

    (best_b, best_c0, best_c1, best_unscaled)
}

/// Precomputed layer-level Hessian factorizations (`LDL` + `Cholesky`) shared across all MoE experts.
#[derive(Debug, Clone)]
pub struct PrecomputedHessian {
    cols: usize,
    hessian: Vec<f32>,
    u_ldl: Vec<f64>,
    c_chol: Vec<f64>,
}

impl PrecomputedHessian {
    /// Factor `hessian` (`[cols, cols]`) once into unit-upper `U` (`U D U^T`) and lower `C` (`C C^T`).
    ///
    /// # Errors
    /// Returns [`E8Nvfp4Error`] if `hessian.len() != cols * cols` or damping fails.
    pub fn try_new(hessian: &[f32], cols: usize, rel_damp: f64) -> Result<Self, E8Nvfp4Error> {
        let u_ldl = compute_upper_ldl_u(hessian, cols, rel_damp)?;
        let mut c_chol = vec![0.0f64; cols * cols];
        let mut trace = 0.0f64;
        for i in 0..cols {
            trace += f64::from(hessian[i * cols + i]).max(0.0);
        }
        let damp = (rel_damp * (trace / (cols as f64))).max(1e-8);
        for i in 0..cols {
            for j in 0..=i {
                let mut sum =
                    0.5 * (f64::from(hessian[i * cols + j]) + f64::from(hessian[j * cols + i]));
                if i == j {
                    sum += damp;
                }
                let ri = i * cols;
                let rj = j * cols;
                for p in 0..j {
                    sum -= c_chol[ri + p] * c_chol[rj + p];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 1e-15 {
                        return Err(E8Nvfp4Error::NonPositiveDefiniteHessian { col: i });
                    }
                    c_chol[ri + i] = sum.sqrt();
                } else {
                    c_chol[ri + j] = sum / c_chol[rj + j];
                }
            }
        }
        Ok(Self {
            cols,
            hessian: hessian.to_vec(),
            u_ldl,
            c_chol,
        })
    }

    /// Matrix column dimension `K`.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Borrow original symmetric Hessian `[cols, cols]`.
    #[inline]
    #[must_use]
    pub fn hessian(&self) -> &[f32] {
        &self.hessian
    }

    #[inline]
    pub(crate) fn u_ldl(&self) -> &[f64] {
        &self.u_ldl
    }

    #[inline]
    pub(crate) fn c_chol(&self) -> &[f64] {
        &self.c_chol
    }
}

/// Quantize a row-major `[rows, cols]` matrix to `2.50 bpw` `E8-NVFP4` with Rayleigh rescaling.
///
/// # Errors
/// Returns [`E8Nvfp4Error`] if dimensions/lengths are invalid or if `hessian` fails LDL damping.
pub fn quantize_e8_nvfp4(
    weights: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
    cfg: &E8QuantConfig,
) -> Result<E8Nvfp4QuantizedMatrix, E8Nvfp4Error> {
    let pre = match (cfg.mode, hessian) {
        (E8QuantMode::BlockLdlq, Some(h)) => {
            Some(PrecomputedHessian::try_new(h, cols, cfg.hessian_damp)?)
        }
        _ => None,
    };
    quantize_e8_nvfp4_inner(
        weights,
        rows,
        cols,
        hessian,
        pre.as_ref().map(PrecomputedHessian::u_ldl),
        cfg,
    )
}

/// Quantize `[rows, cols]` to `E8-NVFP4` reusing layer-shared [`PrecomputedHessian`] factors.
///
/// # Errors
/// Returns [`E8Nvfp4Error`] if dimensions or buffer lengths mismatch.
pub fn quantize_e8_nvfp4_with_factors(
    weights: &[f32],
    rows: usize,
    cols: usize,
    factors: &PrecomputedHessian,
    cfg: &E8QuantConfig,
) -> Result<E8Nvfp4QuantizedMatrix, E8Nvfp4Error> {
    if factors.cols() != cols {
        return Err(E8Nvfp4Error::LengthMismatch {
            name: "hessian_factors",
            expected: cols,
            actual: factors.cols(),
        });
    }
    let u_opt = (cfg.mode == E8QuantMode::BlockLdlq).then(|| factors.u_ldl());
    quantize_e8_nvfp4_inner(weights, rows, cols, Some(factors.hessian()), u_opt, cfg)
}

fn quantize_e8_nvfp4_inner(
    weights: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
    u_ldl_opt: Option<&[f64]>,
    cfg: &E8QuantConfig,
) -> Result<E8Nvfp4QuantizedMatrix, E8Nvfp4Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(E8Nvfp4Error::InvalidDimensions { rows, cols });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(E8Nvfp4Error::InvalidDimensions { rows, cols })?;
    if weights.len() != expected {
        return Err(E8Nvfp4Error::LengthMismatch {
            name: "weights",
            expected,
            actual: weights.len(),
        });
    }
    if let Some(h) = hessian {
        let expected_h = cols
            .checked_mul(cols)
            .ok_or(E8Nvfp4Error::InvalidDimensions { rows: cols, cols })?;
        if h.len() != expected_h {
            return Err(E8Nvfp4Error::LengthMismatch {
                name: "hessian",
                expected: expected_h,
                actual: h.len(),
            });
        }
    }
    if let Some(h) = hessian
        && h.len() != cols * cols
    {
        return Err(E8Nvfp4Error::LengthMismatch {
            name: "hessian",
            expected: cols * cols,
            actual: h.len(),
        });
    }

    let cb = global_e8_codebook();
    let amax = weights.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if amax == 0.0 {
        return Ok(E8Nvfp4QuantizedMatrix {
            rows,
            cols,
            codes: vec![0u16; rows * (cols / 8)],
            block_scales_ue4m3: vec![0u8; rows * (cols / 16)],
            tensor_scale: 1.0,
        });
    }

    // Center largest 16-block near UE4M3 ~= 112.0 so ±radius search has 4x headroom below 448.0.
    let alpha_init = (amax / (112.0 * 2.8)).max(1e-30);

    let mut h_diag = vec![1.0f32; cols];
    if let Some(h) = hessian {
        for c in 0..cols {
            h_diag[c] = h[c * cols + c].max(1e-12);
        }
    }

    let n_groups16 = cols / 16;
    let n_blocks8 = cols / 8;
    let mut codes = vec![0u16; rows * n_blocks8];
    let mut block_scales_ue4m3 = vec![0u8; rows * n_groups16];
    let mut w_tilde = vec![0.0f32; rows * cols];

    match (cfg.mode, u_ldl_opt) {
        (E8QuantMode::BlockLdlq, Some(u)) => {
            let mut e_orig = vec![0.0f64; rows * cols];

            for g16 in 0..n_groups16 {
                let c_base = g16 * 16;
                let b8_first = g16 * 2;
                let b8_second = b8_first + 1;

                for r in 0..rows {
                    let w_row = &weights[r * cols..(r + 1) * cols];
                    let e_row = &e_orig[r * cols..r * cols + c_base];

                    let mut s0_base = [0.0f64; 8];
                    let mut s1_prior = [0.0f64; 8];
                    for (i, &ei) in e_row.iter().enumerate() {
                        if ei == 0.0 {
                            continue;
                        }
                        let u_row = &u[i * cols + c_base..i * cols + c_base + 16];
                        for j in 0..8 {
                            s0_base[j] += ei * u_row[j];
                            s1_prior[j] += ei * u_row[8 + j];
                        }
                    }
                    let mut delta0 = s0_base;
                    solve_right_unit_upper(&mut delta0, u, cols, c_base);

                    let mut target0 = [0.0f32; 8];
                    let mut g_amax = 0.0f32;
                    let mut g_sq = 0.0f64;
                    for j in 0..8 {
                        let t0 = (f64::from(w_row[c_base + j]) + delta0[j]) as f32;
                        target0[j] = t0;
                        g_amax = g_amax.max(t0.abs());
                        let t0_f64 = f64::from(t0);
                        g_sq += t0_f64 * t0_f64;
                        let t1_est = (f64::from(w_row[c_base + 8 + j]) + s1_prior[j]) as f32;
                        g_amax = g_amax.max(t1_est.abs());
                        let t1_f64 = f64::from(t1_est);
                        g_sq += t1_f64 * t1_f64;
                    }
                    if g_amax == 0.0 {
                        continue;
                    }

                    let est_scale = ((g_sq.sqrt() / 3.2).max(f64::from(g_amax) / 2.8)
                        / f64::from(alpha_init)) as f32;
                    let b_center = f32_to_ue4m3(est_scale).max(1);
                    let b_lo = b_center.saturating_sub(cfg.scale_search_radius).max(1);
                    let b_hi = b_center.saturating_add(cfg.scale_search_radius).min(0x7E);

                    let mut best_loss = f64::INFINITY;
                    let mut best_b = b_center;
                    let mut best_c0 = 0u16;
                    let mut best_c1 = 0u16;
                    let mut best_u0 = [0.0f32; 8];
                    let mut best_u1 = [0.0f32; 8];

                    for b in b_lo..=b_hi {
                        let sb = ue4m3_to_f32(b);
                        let eff_s = f64::from(alpha_init) * f64::from(sb);
                        if eff_s <= 0.0 {
                            continue;
                        }
                        let mut x0 = [0.0f32; 8];
                        for j in 0..8 {
                            x0[j] = (f64::from(target0[j]) / eff_s) as f32;
                        }
                        let (c0, u0) = cb.encode_conway_sloane_exact(&x0);

                        let mut e0_orig = [0.0f64; 8];
                        for j in 0..8 {
                            e0_orig[j] = f64::from(w_row[c_base + j]) - eff_s * f64::from(u0[j]);
                        }
                        let mut delta1 = s1_prior;
                        for (i, &ei) in e0_orig.iter().enumerate() {
                            let u_row = &u[(c_base + i) * cols + c_base + 8
                                ..(c_base + i) * cols + c_base + 16];
                            for j in 0..8 {
                                delta1[j] += ei * u_row[j];
                            }
                        }
                        solve_right_unit_upper(&mut delta1, u, cols, c_base + 8);

                        let mut target1 = [0.0f32; 8];
                        let mut x1 = [0.0f32; 8];
                        for j in 0..8 {
                            target1[j] = (f64::from(w_row[c_base + 8 + j]) + delta1[j]) as f32;
                            x1[j] = (f64::from(target1[j]) / eff_s) as f32;
                        }
                        let (c1, u1) = cb.encode_conway_sloane_exact(&x1);

                        let mut loss = 0.0f64;
                        for j in 0..8 {
                            let q0 = f64::from(target0[j]) - eff_s * f64::from(u0[j]);
                            let q1 = f64::from(target1[j]) - eff_s * f64::from(u1[j]);
                            loss += f64::from(h_diag[c_base + j]) * q0 * q0
                                + f64::from(h_diag[c_base + 8 + j]) * q1 * q1;
                        }
                        if loss < best_loss {
                            best_loss = loss;
                            best_b = b;
                            best_c0 = c0;
                            best_c1 = c1;
                            best_u0 = u0;
                            best_u1 = u1;
                        }
                    }

                    let sb = ue4m3_to_f32(best_b);
                    let eff_s = f64::from(alpha_init) * f64::from(sb);
                    block_scales_ue4m3[r * n_groups16 + g16] = best_b;
                    codes[r * n_blocks8 + b8_first] = best_c0;
                    codes[r * n_blocks8 + b8_second] = best_c1;
                    for j in 0..8 {
                        w_tilde[r * cols + c_base + j] = sb * best_u0[j];
                        w_tilde[r * cols + c_base + 8 + j] = sb * best_u1[j];
                        e_orig[r * cols + c_base + j] = f64::from(weights[r * cols + c_base + j])
                            - eff_s * f64::from(best_u0[j]);
                        e_orig[r * cols + c_base + 8 + j] =
                            f64::from(weights[r * cols + c_base + 8 + j])
                                - eff_s * f64::from(best_u1[j]);
                    }
                }
            }
        }
        _ => {
            for r in 0..rows {
                for g16 in 0..n_groups16 {
                    let c_base = g16 * 16;
                    let mut w16 = [0.0f32; 16];
                    let mut hd16 = [1.0f32; 16];
                    w16.copy_from_slice(&weights[r * cols + c_base..r * cols + c_base + 16]);
                    hd16.copy_from_slice(&h_diag[c_base..c_base + 16]);
                    let (b, c0, c1, unscaled) =
                        quantize_group16_e8(cb, &w16, &hd16, alpha_init, cfg.scale_search_radius);
                    block_scales_ue4m3[r * n_groups16 + g16] = b;
                    codes[r * n_blocks8 + g16 * 2] = c0;
                    codes[r * n_blocks8 + g16 * 2 + 1] = c1;
                    w_tilde[r * cols + c_base..r * cols + c_base + 16].copy_from_slice(&unscaled);
                }
            }
        }
    }

    let tensor_scale = compute_hessian_rayleigh_scale(weights, &w_tilde, rows, cols, hessian);

    Ok(E8Nvfp4QuantizedMatrix {
        rows,
        cols,
        codes,
        block_scales_ue4m3,
        tensor_scale,
    })
}

impl E8Nvfp4QuantizedMatrix {
    /// Total compressed payload bytes (`codes` + `UE4M3` scales + `4 B` scalar scale).
    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.codes.len() * 2 + self.block_scales_ue4m3.len() + 4
    }

    /// Exact effective bits per weight (`2.5000 bpw` asymptotically + `32 / (N*K)` scalar scale).
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    /// Asymptotic hardware payload bits per weight (`16/8 + 8/16 = 2.50 bpw`).
    #[inline]
    #[must_use]
    pub const fn asymptotic_bits_per_weight() -> f64 {
        2.50
    }

    /// Projected resident memory (`GiB`, `1024^3`) for `308B` (`308 * 2^30`-scale / `308e9`) experts.
    ///
    /// Returns `(decimal_gb_at_308e9, binary_gib_at_308_gib_params)` where `308 * 2.50 / 8 = 96.25`.
    #[inline]
    #[must_use]
    pub const fn spark_308b_expert_budget() -> (f64, f64) {
        let bytes_decimal = 308.0e9 * 2.50 / 8.0;
        let gib_from_308e9 = bytes_decimal / ((1u64 << 30) as f64);
        let nominal_308_x_bpw = 308.0 * 2.50 / 8.0; // 96.25
        (gib_from_308e9, nominal_308_x_bpw)
    }

    /// Dequantize to row-major `Vec<f32>` (`[rows, cols]`) via the GPU-identical `E2M1x8` unpacker.
    ///
    /// Returns an empty vector if dimensions or internal buffer lengths are inconsistent.
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(16) {
            return Vec::new();
        }
        let n_groups16 = self.cols / 16;
        let n_blocks8 = self.cols / 8;
        let (Some(total), Some(expected_scales), Some(expected_codes)) = (
            self.rows.checked_mul(self.cols),
            self.rows.checked_mul(n_groups16),
            self.rows.checked_mul(n_blocks8),
        ) else {
            return Vec::new();
        };
        if self.block_scales_ue4m3.len() != expected_scales || self.codes.len() != expected_codes {
            return Vec::new();
        }
        let cb = global_e8_codebook();
        let mut out = vec![0.0f32; total];
        for r in 0..self.rows {
            for g16 in 0..n_groups16 {
                let eff_s =
                    self.tensor_scale * ue4m3_to_f32(self.block_scales_ue4m3[r * n_groups16 + g16]);
                let w0 = cb.decode_to_e2m1x8(self.codes[r * n_blocks8 + g16 * 2]);
                let w1 = cb.decode_to_e2m1x8(self.codes[r * n_blocks8 + g16 * 2 + 1]);
                let v0 = unpack_e2m1x8(w0);
                let v1 = unpack_e2m1x8(w1);
                let base = r * self.cols + g16 * 16;
                for j in 0..8 {
                    out[base + j] = eff_s * v0[j];
                    out[base + 8 + j] = eff_s * v1[j];
                }
            }
        }
        out
    }

    /// Reference `OMMA.SF.16864` GEMM `Y[m, rows] = X[m, cols] @ W_hat[rows, cols]^T` with `NVFP4` `X`.
    ///
    /// Quantizes `X` per-16 to `E2M1 + UE4M3` exactly as `e8_nvfp4_gemm.cu` does before `OMMA.SF.16864`.
    ///
    /// # Errors
    /// Returns [`E8Nvfp4Error`] if `x.len() != m * self.cols`.
    pub fn gemm_w4a4_reference(&self, x: &[f32], m: usize) -> Result<Vec<f32>, E8Nvfp4Error> {
        if x.len() != m * self.cols {
            return Err(E8Nvfp4Error::LengthMismatch {
                name: "x",
                expected: m * self.cols,
                actual: x.len(),
            });
        }
        let x_q = quantize_dense_nvfp4_reference(x, m, self.cols, None)?;
        let x_hat = x_q.dequantize_f32();
        let w_hat = self.dequantize_f32();
        let mut y = vec![0.0f32; m * self.rows];
        for r_m in 0..m {
            let xr = &x_hat[r_m * self.cols..(r_m + 1) * self.cols];
            for r_n in 0..self.rows {
                let wr = &w_hat[r_n * self.cols..(r_n + 1) * self.cols];
                let mut acc = 0.0f32;
                for c in 0..self.cols {
                    acc += xr[c] * wr[c];
                }
                y[r_m * self.rows + r_n] = acc;
            }
        }
        Ok(y)
    }
}

/// Quantize a `[rows, cols]` matrix to standard `4.50 bpw` dense `NVFP4` (`E2M1` + `UE4M3` per-16).
///
/// # Errors
/// Returns [`E8Nvfp4Error`] if `cols` is not divisible by 16 or slice lengths mismatch.
pub fn quantize_dense_nvfp4_reference(
    weights: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
) -> Result<DenseNvfp4Matrix, E8Nvfp4Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK_SIZE) {
        return Err(E8Nvfp4Error::InvalidDimensions { rows, cols });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(E8Nvfp4Error::InvalidDimensions { rows, cols })?;
    if weights.len() != expected {
        return Err(E8Nvfp4Error::LengthMismatch {
            name: "weights",
            expected,
            actual: weights.len(),
        });
    }
    if let Some(h) = hessian {
        let expected_h = cols
            .checked_mul(cols)
            .ok_or(E8Nvfp4Error::InvalidDimensions { rows: cols, cols })?;
        if h.len() != expected_h {
            return Err(E8Nvfp4Error::LengthMismatch {
                name: "hessian",
                expected: expected_h,
                actual: h.len(),
            });
        }
    }
    let amax = weights.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let n_groups16 = cols / 16;
    if amax == 0.0 {
        return Ok(DenseNvfp4Matrix {
            rows,
            cols,
            packed_e2m1: vec![0u8; rows * (cols / 2)],
            block_scales_ue4m3: vec![0u8; rows * n_groups16],
            tensor_scale: 1.0,
        });
    }

    let alpha_init = (amax / (448.0 * 6.0)).max(1e-30);
    let mut packed_e2m1 = vec![0u8; rows * (cols / 2)];
    let mut block_scales_ue4m3 = vec![0u8; rows * n_groups16];
    let mut w_tilde = vec![0.0f32; rows * cols];

    for r in 0..rows {
        for g16 in 0..n_groups16 {
            let base = r * cols + g16 * 16;
            let grp = &weights[base..base + 16];
            let g_amax = grp.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let b = f32_to_ue4m3((g_amax / 6.0) / alpha_init);
            block_scales_ue4m3[r * n_groups16 + g16] = b;
            let sb = ue4m3_to_f32(b);
            let eff_s = alpha_init * sb;
            let inv_s = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
            for pair in 0..8 {
                let n0 = f32_to_e2m1_nibble(grp[pair * 2] * inv_s);
                let n1 = f32_to_e2m1_nibble(grp[pair * 2 + 1] * inv_s);
                packed_e2m1[r * (cols / 2) + g16 * 8 + pair] = n0 | (n1 << 4);
                w_tilde[base + pair * 2] = sb * e2m1_nibble_to_f32(n0);
                w_tilde[base + pair * 2 + 1] = sb * e2m1_nibble_to_f32(n1);
            }
        }
    }

    let tensor_scale = compute_hessian_rayleigh_scale(weights, &w_tilde, rows, cols, hessian);

    Ok(DenseNvfp4Matrix {
        rows,
        cols,
        packed_e2m1,
        block_scales_ue4m3,
        tensor_scale,
    })
}

impl DenseNvfp4Matrix {
    /// Dequantize dense `NVFP4` matrix to row-major `Vec<f32>`.
    ///
    /// Returns an empty vector if dimensions or internal buffer lengths are inconsistent.
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(16) {
            return Vec::new();
        }
        let n_groups16 = self.cols / 16;
        let half_cols = self.cols / 2;
        let (Some(total), Some(expected_scales), Some(expected_packed)) = (
            self.rows.checked_mul(self.cols),
            self.rows.checked_mul(n_groups16),
            self.rows.checked_mul(half_cols),
        ) else {
            return Vec::new();
        };
        if self.block_scales_ue4m3.len() != expected_scales
            || self.packed_e2m1.len() != expected_packed
        {
            return Vec::new();
        }
        let mut out = vec![0.0f32; total];
        for r in 0..self.rows {
            for g16 in 0..n_groups16 {
                let eff_s =
                    self.tensor_scale * ue4m3_to_f32(self.block_scales_ue4m3[r * n_groups16 + g16]);
                let base = r * self.cols + g16 * 16;
                for pair in 0..8 {
                    let byte = self.packed_e2m1[r * half_cols + g16 * 8 + pair];
                    out[base + pair * 2] = eff_s * e2m1_nibble_to_f32(byte & 0x0F);
                    out[base + pair * 2 + 1] = eff_s * e2m1_nibble_to_f32(byte >> 4);
                }
            }
        }
        out
    }

    /// Exact storage bits per weight (`4.5000 bpw` + negligible 32-bit tensor scale).
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        let total_bytes = self.packed_e2m1.len() + self.block_scales_ue4m3.len() + 4;
        (total_bytes as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }
}

/// Evaluate Frobenius SQNR, Hessian-weighted SQNR, MSE, and cosine similarity.
#[must_use]
pub fn evaluate_quant_metrics(
    w_true: &[f32],
    w_hat: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
    bits_per_weight: f64,
) -> QuantMetrics {
    let total = rows.checked_mul(cols).expect("rows * cols overflow");
    assert_eq!(w_true.len(), total, "w_true length mismatch");
    assert_eq!(w_hat.len(), total, "w_hat length mismatch");
    if total == 0 {
        return QuantMetrics {
            sqnr_db: 0.0,
            hessian_sqnr_db: 0.0,
            mse: 0.0,
            cosine: 1.0,
            bits_per_weight,
        };
    }

    let mut sig_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut hat_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (&wt, &wh) in w_true.iter().zip(w_hat.iter()) {
        let t = f64::from(wt);
        let h = f64::from(wh);
        let e = t - h;
        sig_sq += t * t;
        hat_sq += h * h;
        err_sq += e * e;
        dot += t * h;
    }

    let sqnr_db = if err_sq > 0.0 {
        10.0 * (sig_sq / err_sq).log10()
    } else {
        f64::INFINITY
    };
    let mse = err_sq / (total as f64);
    let denom = (sig_sq * hat_sq).sqrt();
    let cosine = if denom > 0.0 { dot / denom } else { 1.0 };

    let hessian_sqnr_db = if let Some(h_mat) = hessian
        && cols.checked_mul(cols) == Some(h_mat.len())
    {
        let mut h_sig = 0.0f64;
        let mut h_err = 0.0f64;
        let mut diff = vec![0.0f32; cols];
        let mut hw_buf = vec![0.0f32; cols];
        let mut he_buf = vec![0.0f32; cols];
        for r in 0..rows {
            let wt = &w_true[r * cols..(r + 1) * cols];
            let wh = &w_hat[r * cols..(r + 1) * cols];
            for c in 0..cols {
                diff[c] = wt[c] - wh[c];
            }
            hw_buf.fill(0.0);
            he_buf.fill(0.0);
            for c1 in 0..cols {
                let wv = wt[c1];
                let ev = diff[c1];
                let h_row = &h_mat[c1 * cols..(c1 + 1) * cols];
                for c2 in 0..cols {
                    let hij = h_row[c2];
                    hw_buf[c2] += wv * hij;
                    he_buf[c2] += ev * hij;
                }
            }
            for c2 in 0..cols {
                h_sig += f64::from(wt[c2]) * f64::from(hw_buf[c2]);
                h_err += f64::from(diff[c2]) * f64::from(he_buf[c2]);
            }
        }
        if h_err > 0.0 {
            10.0 * (h_sig / h_err).log10()
        } else {
            f64::INFINITY
        }
    } else {
        sqnr_db
    };

    QuantMetrics {
        sqnr_db,
        hessian_sqnr_db,
        mse,
        cosine,
        bits_per_weight,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e8_cap_e2m1_shell_theorem_exact() {
        let summary = verify_e8_e2m1_shells();
        // 100% of Shells 0, 1, 2, 3 lie inside E2M1^8: 1 + 240 + 2160 + 6720 = 9121
        assert_eq!(summary.shell_counts[0], 1);
        assert_eq!(summary.shell_counts[1], 240);
        assert_eq!(summary.shell_counts[2], 2_160);
        assert_eq!(summary.shell_counts[3], 6_720);
        assert_eq!(summary.cumulative_shell3, 9_121);
        assert_eq!(summary.shell_counts[4], 16_496);
        assert_eq!(summary.shell_counts[5], 23_072);
        assert_eq!(summary.shell_counts[6], 38_976);
        assert_eq!(summary.cumulative_norm12, 87_665);
    }

    #[test]
    fn test_codebook_all_65536_distinct_and_valid_e8() {
        let cb = global_e8_codebook();
        assert_eq!(cb.smem_table_bytes(), 32_812);

        let mut seen = std::collections::HashSet::with_capacity(E8_CODEBOOK_SIZE);
        for c in 0..=u16::MAX {
            let word = cb.decode_to_e2m1x8(c);
            assert!(seen.insert(word), "duplicate codeword at {c}");
            assert_eq!(cb.lookup_packed_word(word), Some(c));

            let v = unpack_e2m1x8(word);
            let norm2: f32 = v.iter().map(|&x| x * x).sum();
            assert!(norm2 <= 12.0 + 1e-6, "norm^2={norm2} > 12 at code {c}");
            let sum_twice: i32 = v.iter().map(|&x| (x * 2.0).round() as i32).sum();
            assert_eq!(
                sum_twice.rem_euclid(4),
                0,
                "sum(v) not even at code {c}: {v:?}"
            );
        }
        assert_eq!(seen.len(), 65_536);
    }

    #[test]
    fn test_conway_sloane_matches_bruteforce_65536_exact() {
        let cb = global_e8_codebook();
        let all_vecs: Vec<[f32; 8]> = (0..=u16::MAX).map(|c| cb.decode_to_f32x8(c)).collect();

        // Deterministic PRNG covering dense, sparse, and boundary vectors.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f32 = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 7.0
        };

        for trial in 0..64 {
            let mut x = [0.0f32; 8];
            for slot in &mut x {
                *slot = next_f32();
            }
            let (_c_fast, v_fast) = cb.encode_conway_sloane_exact(&x);
            let dist_fast: f64 = (0..8)
                .map(|i| {
                    let d = f64::from(x[i]) - f64::from(v_fast[i]);
                    d * d
                })
                .sum();

            let mut min_bf = f64::INFINITY;
            for v_cand in &all_vecs {
                let dist: f64 = (0..8)
                    .map(|i| {
                        let d = f64::from(x[i]) - f64::from(v_cand[i]);
                        d * d
                    })
                    .sum();
                if dist < min_bf {
                    min_bf = dist;
                }
            }
            assert!(
                (dist_fast - min_bf).abs() < 1e-9,
                "trial {trial}: fast dist {dist_fast} != brute-force {min_bf} on {x:?}"
            );
        }
    }

    #[test]
    fn test_block_ldlq_improves_correlated_hessian_sqnr() {
        let rows = 16;
        let cols = 64;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut rand_std = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = (((state >> 32) as f32) + 1.0) / (u32::MAX as f32 + 2.0);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = (((state >> 32) as f32) + 1.0) / (u32::MAX as f32 + 2.0);
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };

        let weights: Vec<f32> = (0..rows * cols).map(|_| rand_std() * 0.04).collect();

        // Build strongly correlated calibration activations X [256, cols]: x_j = 0.88 x_{j-1} + eps.
        let n_tok = 256;
        let mut x_cal = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            let mut prev = rand_std();
            for c in 0..cols {
                prev = 0.88 * prev + 0.47 * rand_std();
                x_cal[t * cols + c] = prev;
            }
        }
        let mut hessian = vec![0.0f32; cols * cols];
        for t in 0..n_tok {
            let xt = &x_cal[t * cols..(t + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    hessian[i * cols + j] += xt[i] * xt[j] / (n_tok as f32);
                }
            }
        }

        let q_rtn = quantize_e8_nvfp4(&weights, rows, cols, Some(&hessian), &E8QuantConfig::new())
            .expect("RTN quantize succeeds");
        let q_ldlq = quantize_e8_nvfp4(
            &weights,
            rows,
            cols,
            Some(&hessian),
            &E8QuantConfig::block_ldlq(),
        )
        .expect("Block-LDLQ quantize succeeds");

        let m_rtn = evaluate_quant_metrics(
            &weights,
            &q_rtn.dequantize_f32(),
            rows,
            cols,
            Some(&hessian),
            q_rtn.bits_per_weight(),
        );
        let m_ldlq = evaluate_quant_metrics(
            &weights,
            &q_ldlq.dequantize_f32(),
            rows,
            cols,
            Some(&hessian),
            q_ldlq.bits_per_weight(),
        );

        assert!(
            m_ldlq.hessian_sqnr_db > m_rtn.hessian_sqnr_db + 0.5,
            "expected Block-LDLQ H-SQNR ({:.2} dB) > RTN ({:.2} dB) + 0.5 dB",
            m_ldlq.hessian_sqnr_db,
            m_rtn.hessian_sqnr_db
        );
        let (_, budget_nominal) = E8Nvfp4QuantizedMatrix::spark_308b_expert_budget();
        assert!((budget_nominal - 96.25).abs() < 1e-6);
    }

    #[test]
    fn regression_e8_scale_inversion_validation_and_empty_metrics() {
        // P1: f64 g_sq prevents block-scale inversion on [1e20;16 | 1e18;16].
        let mut w = vec![1e18_f32; 32];
        w[..16].fill(1e20_f32);
        let mat = quantize_e8_nvfp4(&w, 1, 32, None, &E8QuantConfig::block_ldlq()).unwrap();
        let deq = mat.dequantize_f32();
        assert!(
            mat.block_scales_ue4m3[0] > mat.block_scales_ue4m3[1],
            "scales={:?}",
            mat.block_scales_ue4m3
        );
        assert!(
            deq[0] > 0.5e20 && deq[16] > 0.5e18,
            "deq[0]={}, deq[16]={}",
            deq[0],
            deq[16]
        );

        // P1: Short hessian / w_tilde must not panic OOB.
        assert!(matches!(
            quantize_dense_nvfp4_reference(&[1.0_f32; 16], 1, 16, Some(&[1.0_f32; 4])),
            Err(E8Nvfp4Error::LengthMismatch {
                name: "hessian",
                ..
            })
        ));
        assert_eq!(
            compute_hessian_rayleigh_scale(&[1.0; 16], &[1.0; 2], 1, 16, None),
            1.0
        );
        assert_eq!(
            compute_hessian_rayleigh_scale(&[1.0; 16], &[1.0; 16], 1, 16, Some(&[1.0; 4])),
            1.0
        );

        // P1: Truncated pub fields must not panic OOB in dequantize_f32.
        let bad_e8 = E8Nvfp4QuantizedMatrix {
            rows: 1,
            cols: 16,
            codes: vec![],
            block_scales_ue4m3: vec![],
            tensor_scale: 1.0,
        };
        assert!(bad_e8.dequantize_f32().is_empty());
        let bad_dense = DenseNvfp4Matrix {
            rows: 1,
            cols: 16,
            packed_e2m1: vec![],
            block_scales_ue4m3: vec![],
            tensor_scale: 1.0,
        };
        assert!(bad_dense.dequantize_f32().is_empty());

        // P1: Empty 0x0 metrics must return finite MSE = 0.0.
        let m = evaluate_quant_metrics(&[], &[], 0, 0, None, 4.0);
        assert!(m.mse.is_finite() && m.mse == 0.0 && m.sqnr_db.is_finite());
    }
}
