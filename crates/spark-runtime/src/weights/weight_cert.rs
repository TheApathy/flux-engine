// SPDX-License-Identifier: AGPL-3.0-only

//! Proof-carrying streaming checkpoint verifier, SWAR zero-poison scanners, and SHA-256 Merkle attestation.
//!
//! Covers three verification tiers:
//! - **Tier W1 (Format & Element Finiteness):** constant-memory (4 MiB chunk) streaming scan of
//!   indexed, single-file, unindexed-sharded, and `extra_weights.safetensors` checkpoints with
//!   Kani-friendly 64-bit SWAR scanners for `BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`,
//!   and `F8_E8M0`, plus BF16 FTZ-danger normal detection (`[0x0080..=0x04DF]`).
//! - **Tier W2 (Certified Drift Bounds):** optional directed-rounding Frobenius, Schur spectral,
//!   and rank-$r$ Weyl deflated spectral upper bounds against a reference `BF16`/`F16`/`F32` checkpoint.
//! - **Tier W3 (Merkle Attestation):** canonical domain-separated binary SHA-256 Merkle tree over
//!   sorted shard and tensor leaves, plus fail-closed offline certificate verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ring::digest::{Context as DigestContext, SHA256};
use safetensors::Dtype;
use safetensors::tensor::Metadata;
use serde::{Deserialize, Serialize};

use super::evict_page_cache;
use super::loader::resolve_shard_path;

/// Schema version tag emitted in `weights.cert.json`.
pub const WEIGHT_CERT_SCHEMA: &str = "flux.weight_cert.v1";

/// Schema version tag written to `__metadata__.schema` in CEGIS EYM sidecar `.safetensors` files.
pub const EYM_SIDECAR_SCHEMA: &str = "flux.eym_sidecar.v1";

/// Exact OCP FP4 E2M1 value lookup table indexed by 4-bit nibble (`0x0..=0xF`).
pub const NVFP4_E2M1_LUT: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Maximum accepted safetensors JSON header size (64 MiB), matching `SafetensorsLoader`.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Streaming verification chunk size (4 MiB; exact multiple of 8 bytes for SWAR word alignment).
const SCAN_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Cap on per-tensor FTZ diagnostic records embedded in JSON while always tracking exact counts.
const MAX_FTZ_TENSOR_RECORDS: usize = 256;

/// Domain-separation prefix for per-tensor Merkle leaf digests.
const TENSOR_LEAF_DOMAIN: &[u8] = b"flux.weight_cert.v1:tensor_leaf\0";

/// Domain-separation prefix for per-shard Merkle leaf digests.
const SHARD_LEAF_DOMAIN: &[u8] = b"flux.weight_cert.v1:shard_leaf\0";

/// Domain-separation prefix for internal binary Merkle tree nodes.
const MERKLE_NODE_DOMAIN: &[u8] = b"flux.weight_cert.v1:node\0";

/// Domain-separation prefix for an empty Merkle tree.
const MERKLE_EMPTY_DOMAIN: &[u8] = b"flux.weight_cert.v1:empty\0";

/// Default rank-$r$ Weyl deflation depth for Tier W2 reference drift certification.
pub const DEFAULT_DEFLATE_RANK: usize = 4;

/// Maximum implicit power-iteration steps per singular triplet proposal.
const MAX_POWER_ITERS: usize = 24;

/// Maximum implicit power-iteration steps for CEGIS EYM spike extraction.
const CEGIS_MAX_POWER_ITERS: usize = 40;

/// Relative convergence tolerance on the untrusted Rayleigh quotient proposal.
const POWER_ITER_REL_TOL: f64 = 1e-8;

/// Tighter convergence tolerance for CEGIS EYM singular triplet extraction.
const CEGIS_POWER_ITER_REL_TOL: f64 = 1e-10;

// ──────────────────────────────────────────────────────────────────────────────
// Tier W1: Kani-friendly 64-bit SWAR Zero-Poison Scanners
// ──────────────────────────────────────────────────────────────────────────────

/// SWAR finiteness check for 4 packed little-endian `BF16` lanes in `word`.
///
/// Returns `true` iff every 16-bit lane has exponent bits `0x7f80` not all set.
///
/// Proof: for each lane $x_k$, $e_k = (\neg x_k) \mathbin{\&} \text{0x7f80}$ has bit 15 clear
/// and lies in $\{0, \text{0x0080}, \dots, \text{0x7f80}\}$. Subtracting `0x0080` per lane
/// borrows into bit 15 (`0x8000`) at the lowest non-finite lane ($e_{k^*} = 0$) and produces
/// zero borrows when all four lanes are finite ($e_k \ge \text{0x0080}$).
#[inline]
#[must_use]
pub const fn bf16_quad_all_finite(word: u64) -> bool {
    const EXP_MASK: u64 = 0x7f80_7f80_7f80_7f80;
    const LSB_EXP: u64 = 0x0080_0080_0080_0080;
    const SIGN_MASK: u64 = 0x8000_8000_8000_8000;
    let inverted_exp = (!word) & EXP_MASK;
    (inverted_exp.wrapping_sub(LSB_EXP) & SIGN_MASK) == 0
}

/// Returns `true` iff a `BF16` bit pattern is a normal value in the FTZ-danger range
/// `[0x0080..=0x04DF]` (magnitude $2^{-126} \le |x| < 448 \cdot 2^{-126}$).
///
/// Under `--use_fast_math` flush-to-zero (FTZ), dividing such a normal BF16 scale by
/// FP8 E4M3 max (`448.0 = 1.75 * 2^8`, corresponding to BF16 `0x04E0`) underflows into
/// an FP32 subnormal that flushes to `0.0`, risking `0/0 = NaN` in scale normalization.
#[inline]
#[must_use]
pub const fn bf16_is_ftz_danger(bits: u16) -> bool {
    let mag = bits & 0x7fff;
    mag >= 0x0080 && mag <= 0x04df
}

/// Fast SWAR pre-filter returning `true` iff any of the 4 `BF16` lanes in `word` has
/// magnitude `< 0x0800` (a strict superset of [`bf16_is_ftz_danger`] `[0x0080..=0x04DF]`).
///
/// Proof: each lane's masked high exponent bits `hi_k = x_k & 0x7800` lie in
/// `{0x0000, 0x0800, ..., 0x7800}` with bit 15 clear. Subtracting `0x0800` per lane
/// borrows into bit 15 at the lowest lane with `hi_k == 0` and causes zero borrows iff
/// all lanes have `mag_k >= 0x0800 > 0x04DF`.
#[inline]
#[must_use]
pub const fn bf16_quad_has_low_magnitude(word: u64) -> bool {
    const HI_EXP_MASK: u64 = 0x7800_7800_7800_7800;
    const LSB_HI_EXP: u64 = 0x0800_0800_0800_0800;
    const SIGN_MASK: u64 = 0x8000_8000_8000_8000;
    let hi = word & HI_EXP_MASK;
    (hi.wrapping_sub(LSB_HI_EXP) & SIGN_MASK) != 0
}

/// SWAR finiteness check for 4 packed little-endian IEEE-754 `F16` lanes in `word`.
///
/// Returns `true` iff every 16-bit lane has exponent bits `0x7c00` not all set.
#[inline]
#[must_use]
pub const fn f16_quad_all_finite(word: u64) -> bool {
    const EXP_MASK: u64 = 0x7c00_7c00_7c00_7c00;
    const LSB_EXP: u64 = 0x0400_0400_0400_0400;
    const SIGN_MASK: u64 = 0x8000_8000_8000_8000;
    let inverted_exp = (!word) & EXP_MASK;
    (inverted_exp.wrapping_sub(LSB_EXP) & SIGN_MASK) == 0
}

/// SWAR finiteness check for 2 packed little-endian IEEE-754 `F32` lanes in `word`.
///
/// Returns `true` iff both 32-bit lanes have exponent bits `0x7f80_0000` not all set.
#[inline]
#[must_use]
pub const fn f32_pair_all_finite(word: u64) -> bool {
    const EXP_MASK: u64 = 0x7f80_0000_7f80_0000;
    const LSB_EXP: u64 = 0x0080_0000_0080_0000;
    const SIGN_MASK: u64 = 0x8000_0000_8000_0000;
    let inverted_exp = (!word) & EXP_MASK;
    (inverted_exp.wrapping_sub(LSB_EXP) & SIGN_MASK) == 0
}

/// SWAR finiteness check for 8 packed OCP `F8_E4M3` (E4M3FN) bytes in `word`.
///
/// E4M3FN has no infinities; its only NaN encodings are `0x7f` and `0xff` (`b & 0x7f == 0x7f`).
/// Returns `true` iff every byte satisfies `b & 0x7f != 0x7f`.
#[inline]
#[must_use]
pub const fn fp8_e4m3_oct_all_finite(word: u64) -> bool {
    const MAG_MASK: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    const LSB_BYTE: u64 = 0x0101_0101_0101_0101;
    const SIGN_MASK: u64 = 0x8080_8080_8080_8080;
    let inverted_mag = (!word) & MAG_MASK;
    (inverted_mag.wrapping_sub(LSB_BYTE) & SIGN_MASK) == 0
}

/// SWAR finiteness check for 8 packed IEEE/OCP `F8_E5M2` bytes in `word`.
///
/// Returns `true` iff every byte has exponent bits `0x7c` not all set.
#[inline]
#[must_use]
pub const fn fp8_e5m2_oct_all_finite(word: u64) -> bool {
    const EXP_MASK: u64 = 0x7c7c_7c7c_7c7c_7c7c;
    const LSB_EXP: u64 = 0x0404_0404_0404_0404;
    const SIGN_MASK: u64 = 0x8080_8080_8080_8080;
    let inverted_exp = (!word) & EXP_MASK;
    (inverted_exp.wrapping_sub(LSB_EXP) & SIGN_MASK) == 0
}

/// SWAR validity check for 8 packed OCP MX `F8_E8M0` scale bytes in `word`.
///
/// Every byte `0x00..=0xfe` is a valid exponent scale $2^{b - 127}$; only `0xff` is NaN.
/// Uses Mycroft's zero-byte test on `inv = !word`: `(inv - 0x01..01) & word & 0x80..80 == 0`
/// iff no byte of `inv` is `0x00` (i.e., no byte of `word` is `0xff`).
#[inline]
#[must_use]
pub const fn fp8_e8m0_oct_all_valid(word: u64) -> bool {
    const LSB_BYTE: u64 = 0x0101_0101_0101_0101;
    const SIGN_MASK: u64 = 0x8080_8080_8080_8080;
    let inv = !word;
    (inv.wrapping_sub(LSB_BYTE) & word & SIGN_MASK) == 0
}

/// Finiteness check for a 64-bit IEEE-754 `F64` bit pattern.
#[inline]
#[must_use]
pub const fn f64_bits_finite(bits: u64) -> bool {
    (bits & 0x7ff0_0000_0000_0000) != 0x7ff0_0000_0000_0000
}

// ──────────────────────────────────────────────────────────────────────────────
// Exact Native NVFP4 & MXFP8 Decoders (Matches kernels/gb10 & qat_quantization_spec)
// ──────────────────────────────────────────────────────────────────────────────

/// Decode an OCP FP8 E4M3FN byte to exact IEEE-754 `f64`.
///
/// `0x7F` and `0xFF` decode to `f64::NAN`. Subnormals (`exp == 0`) decode as
/// `(-1)^s * (m / 512.0)` (`2^-6 * m/8`); normals decode as `(-1)^s * (1 + m/8) * 2^(exp - 7)`.
#[inline]
#[must_use]
pub fn decode_fp8_e4m3_f64(byte: u8) -> f64 {
    let neg = (byte & 0x80) != 0;
    let exp = (byte >> 3) & 0x0f;
    let mant = byte & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f64::NAN;
    }
    let mag = if exp == 0 {
        f64::from(mant) / 512.0
    } else {
        (1.0 + f64::from(mant) / 8.0) * 2.0_f64.powi(i32::from(exp) - 7)
    };
    if neg { -mag } else { mag }
}

/// Decode an OCP MX `F8_E8M0` exponent-only scale byte to exact IEEE-754 `f64`.
///
/// `0xFF` decodes to `f64::NAN`; all other bytes `0x00..=0xFE` decode to `2^(byte - 127)`.
#[inline]
#[must_use]
pub fn decode_fp8_e8m0_f64(byte: u8) -> f64 {
    if byte == 0xff {
        return f64::NAN;
    }
    2.0_f64.powi(i32::from(byte) - 127)
}

/// Dequantize a ModelOpt NVFP4 2D tensor into exact row-major `[rows, cols]` `f64` values.
///
/// Layout:
/// - `packed`: `U8` bytes `[rows, cols / 2]`, low nibble = even column, high nibble = odd column.
/// - `block_scales`: `F8_E4M3` bytes `[rows, cols / 16]` (one E4M3FN scale per 16 weights).
/// - `scale2`: per-tensor `F32` global scale (`weight_scale_2`).
///
/// Formula: `val = NVFP4_E2M1_LUT[nib] * decode_fp8_e4m3_f64(scale) * f64::from(scale2)`.
///
/// # Errors
/// Fails closed on zero/misaligned shapes, length mismatches, or non-finite scales/outputs.
pub fn dequantize_nvfp4_to_f64(
    packed: &[u8],
    block_scales: &[u8],
    scale2: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>> {
    ensure!(
        rows > 0 && cols > 0 && cols.is_multiple_of(16),
        "invalid NVFP4 logical shape [{rows}, {cols}]: cols must be a positive multiple of 16"
    );
    ensure!(scale2.is_finite(), "non-finite NVFP4 weight_scale_2");
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    let expected_packed = rows
        .checked_mul(packed_cols)
        .context("NVFP4 packed size overflow")?;
    let expected_scales = rows
        .checked_mul(scale_cols)
        .context("NVFP4 scale size overflow")?;
    ensure!(
        packed.len() == expected_packed,
        "NVFP4 packed buffer length {} != expected {expected_packed}",
        packed.len()
    );
    ensure!(
        block_scales.len() == expected_scales,
        "NVFP4 scale buffer length {} != expected {expected_scales}",
        block_scales.len()
    );
    let total = rows
        .checked_mul(cols)
        .context("NVFP4 total size overflow")?;
    let mut out = Vec::with_capacity(total);
    let s2 = f64::from(scale2);

    for r in 0..rows {
        let p_row = &packed[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &block_scales[r * scale_cols..(r + 1) * scale_cols];
        for (blk, &s_byte) in s_row.iter().enumerate() {
            let bs = decode_fp8_e4m3_f64(s_byte);
            ensure!(
                bs.is_finite(),
                "non-finite NVFP4 FP8 E4M3 block scale 0x{s_byte:02x} at row {r} block {blk}"
            );
            let p_blk = &p_row[blk * 8..(blk + 1) * 8];
            for &byte in p_blk {
                let lo = usize::from(byte & 0x0f);
                let hi = usize::from(byte >> 4);
                let v_lo = NVFP4_E2M1_LUT[lo] * bs * s2;
                let v_hi = NVFP4_E2M1_LUT[hi] * bs * s2;
                ensure!(
                    v_lo.is_finite() && v_hi.is_finite(),
                    "non-finite NVFP4 dequantized value at row {r} block {blk}"
                );
                out.push(v_lo);
                out.push(v_hi);
            }
        }
    }
    Ok(out)
}

/// Dequantize an MXFP8 2D tensor into exact row-major `[rows, cols]` `f64` values.
///
/// Layout:
/// - `weights_e4m3`: `F8_E4M3` bytes `[rows, cols]`.
/// - `scales_e8m0`: `U8`/`F8_E8M0` bytes `[rows, cols / 32]` (one E8M0 scale per 32 weights).
///
/// Formula: `val = decode_fp8_e4m3_f64(weight) * decode_fp8_e8m0_f64(scale_inv)`.
///
/// # Errors
/// Fails closed on zero/misaligned shapes, length mismatches, or non-finite weights/scales/outputs.
pub fn dequantize_mxfp8_to_f64(
    weights_e4m3: &[u8],
    scales_e8m0: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f64>> {
    ensure!(
        rows > 0 && cols > 0 && cols.is_multiple_of(32),
        "invalid MXFP8 logical shape [{rows}, {cols}]: cols must be a positive multiple of 32"
    );
    let scale_cols = cols / 32;
    let expected_weights = rows
        .checked_mul(cols)
        .context("MXFP8 weight size overflow")?;
    let expected_scales = rows
        .checked_mul(scale_cols)
        .context("MXFP8 scale size overflow")?;
    ensure!(
        weights_e4m3.len() == expected_weights,
        "MXFP8 weight buffer length {} != expected {expected_weights}",
        weights_e4m3.len()
    );
    ensure!(
        scales_e8m0.len() == expected_scales,
        "MXFP8 scale buffer length {} != expected {expected_scales}",
        scales_e8m0.len()
    );
    let mut out = Vec::with_capacity(expected_weights);

    for r in 0..rows {
        let w_row = &weights_e4m3[r * cols..(r + 1) * cols];
        let s_row = &scales_e8m0[r * scale_cols..(r + 1) * scale_cols];
        for (blk, &s_byte) in s_row.iter().enumerate() {
            let scale = decode_fp8_e8m0_f64(s_byte);
            ensure!(
                scale.is_finite(),
                "non-finite MXFP8 E8M0 scale 0x{s_byte:02x} at row {r} block {blk}"
            );
            let w_blk = &w_row[blk * 32..(blk + 1) * 32];
            for &w_byte in w_blk {
                let w = decode_fp8_e4m3_f64(w_byte);
                ensure!(
                    w.is_finite(),
                    "non-finite MXFP8 E4M3 weight 0x{w_byte:02x} at row {r} block {blk}"
                );
                let val = w * scale;
                ensure!(
                    val.is_finite(),
                    "non-finite MXFP8 dequantized value at row {r} block {blk}"
                );
                out.push(val);
            }
        }
    }
    Ok(out)
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier W3: Certificate Types & Canonical SHA-256 Merkle Tree
// ──────────────────────────────────────────────────────────────────────────────

/// Options controlling [`verify_checkpoint_weights`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyWeightsOptions {
    /// Optional reference checkpoint directory (`BF16`/`F16`/`F32`) for Tier W2
    /// directed-rounding spectral and Frobenius drift certification.
    pub reference_dir: Option<PathBuf>,
    /// Rank-$r$ Weyl deflation depth when `reference_dir` is provided (default: `4`).
    pub deflate_rank: usize,
    /// When `true`, fail closed if any BF16 normal value lies in `[0x0080..=0x04DF]`.
    pub fail_on_ftz_risk: bool,
}

impl Default for VerifyWeightsOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyWeightsOptions {
    /// Create default verification options (no reference comparison, `deflate_rank = 4`,
    /// FTZ risk reported without failing).
    #[must_use]
    pub fn new() -> Self {
        Self {
            reference_dir: None,
            deflate_rank: DEFAULT_DEFLATE_RANK,
            fail_on_ftz_risk: false,
        }
    }
}

/// Zero-poison assertion counters recorded in [`WeightAttestationCertificate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoisonSummary {
    /// Count of IEEE NaN elements (`BF16`, `F16`, `F32`, `F64`).
    pub nan_count: u64,
    /// Count of IEEE ±Infinity elements (`BF16`, `F16`, `F32`, `F64`).
    pub inf_count: u64,
    /// Count of OCP FP8 E4M3FN NaN elements (`0x7f`, `0xff`).
    pub fp8_e4m3_nan_count: u64,
    /// Count of IEEE/OCP FP8 E5M2 non-finite elements (`b & 0x7c == 0x7c`).
    pub fp8_e5m2_non_finite_count: u64,
    /// Count of OCP MX E8M0 NaN scale bytes (`0xff`).
    pub fp8_e8m0_nan_count: u64,
}

impl PoisonSummary {
    /// Returns `true` iff every poison counter is zero.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.nan_count == 0
            && self.inf_count == 0
            && self.fp8_e4m3_nan_count == 0
            && self.fp8_e5m2_non_finite_count == 0
            && self.fp8_e8m0_nan_count == 0
    }
}

/// Diagnostic record for a BF16 tensor containing FTZ-danger normal elements (`[0x0080..=0x04DF]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FtzDangerTensor {
    /// Shard filename containing the tensor.
    pub shard_name: String,
    /// Tensor name in the safetensors header.
    pub tensor_name: String,
    /// Number of BF16 elements with `0x0080 <= (bits & 0x7fff) <= 0x04DF`.
    pub count: u64,
    /// Heuristic indicator whether the tensor name identifies a scale or norm tensor.
    pub is_scale_tensor: bool,
}

/// Per-shard attestation leaf in the checkpoint Merkle tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardAttestation {
    /// Canonical single-component shard filename inside `model_dir`.
    pub shard_name: String,
    /// Exact byte length of the shard file on disk.
    pub shard_bytes: u64,
    /// Lowercase hex SHA-256 digest of the entire shard file.
    pub shard_sha256: String,
    /// Number of tensors in the shard.
    pub tensor_count: usize,
    /// Total scalar elements across all tensors in the shard.
    pub element_count: u64,
    /// Lowercase hex binary SHA-256 Merkle root over sorted per-tensor leaves in this shard.
    pub tensor_merkle_root: String,
    /// Lowercase hex domain-separated leaf hash committed into the checkpoint `merkle_root`.
    pub shard_leaf_hash: String,
}

/// Directed-rounding certified quantization drift bounds $E = W - \hat{W}$ (Tier W2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CertifiedDriftBounds {
    /// Sound upper bound $\ge \|W - \hat{W}\|_F$.
    pub frobenius_upper: f64,
    /// Sound upper bound $\ge \sqrt{\|E\|_1 \|E\|_\infty} \ge \|E\|_2$.
    pub schur_spectral_upper: f64,
    /// Tight sound upper bound $\ge \|E\|_2$ via rank-$r$ Weyl deflation, clamped by
    /// `min(frobenius_upper, schur_spectral_upper, weyl_raw)`.
    pub weyl_spectral_upper: f64,
    /// Sound upper bound $\ge \max_{i,j} |W_{ij} - \hat{W}_{ij}|$.
    pub max_abs_error: f64,
    /// Sound upper bound $\ge \|W - \hat{W}\|_F / \|W\|_F$.
    pub relative_frobenius_upper: f64,
}

/// Per-tensor Tier W2 drift certification entry against a reference checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorDriftAttestation {
    /// Tensor name present in both candidate and reference checkpoints.
    pub tensor_name: String,
    /// Matrix row count (`shape[0]`).
    pub rows: usize,
    /// Matrix column count (`shape[1]`).
    pub cols: usize,
    /// Dtype string in the reference checkpoint.
    pub reference_dtype: String,
    /// Dtype string in the candidate checkpoint.
    pub candidate_dtype: String,
    /// Directed-rounding certified bounds for this 2D tensor.
    pub bounds: CertifiedDriftBounds,
}

/// Aggregate Tier W2 quantization drift certification report across matching 2D tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointDriftReport {
    /// Rank-$r$ Weyl deflation depth used.
    pub deflate_rank: usize,
    /// Number of matching 2D `BF16`/`F16`/`F32` tensors certified.
    pub tensors_compared: usize,
    /// Number of candidate tensors skipped (non-2D, missing in reference, shape mismatch, or packed dtype).
    pub tensors_skipped: usize,
    /// Worst-case certified `weyl_spectral_upper` across all compared 2D tensors.
    pub max_weyl_spectral_upper: f64,
    /// Worst-case certified `schur_spectral_upper` across all compared 2D tensors.
    pub max_schur_spectral_upper: f64,
    /// Worst-case certified `frobenius_upper` across all compared 2D tensors.
    pub max_frobenius_upper: f64,
    /// Worst-case certified `relative_frobenius_upper` across all compared 2D tensors.
    pub max_relative_frobenius_upper: f64,
    /// Worst-case certified `max_abs_error` across all compared 2D tensors.
    pub max_abs_error: f64,
    /// Per-tensor certified drift bounds sorted canonically by `tensor_name`.
    pub tensors: Vec<TensorDriftAttestation>,
}

/// NVFP4 block-scale dynamic-range and RMSNorm infinity-norm audit summary (Pillar 4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Nvfp4ScaleAuditSummary {
    /// Number of ModelOpt NVFP4 modules detected (`*.weight_scale_2` scalar `F32`).
    pub nvfp4_module_count: u64,
    /// Total FP8 E4M3 block scales scanned across NVFP4 `*.weight_scale` tensors.
    pub total_block_scales: u64,
    /// Count of exact zero (`0x00` / `0x80`) FP8 E4M3 block scales.
    pub zero_block_scales: u64,
    /// Count of minimum subnormal (`|x| == 2^-9`, `byte & 0x7F == 0x01`) block scales.
    pub min_subnormal_block_scales: u64,
    /// Count of saturated max (`|x| == 448.0`, `byte & 0x7F == 0x7E`) block scales.
    pub saturated_448_block_scales: u64,
    /// Minimum `weight_scale_2` scalar across all NVFP4 modules.
    pub min_weight_scale_2: Option<f64>,
    /// Maximum `weight_scale_2` scalar across all NVFP4 modules.
    pub max_weight_scale_2: Option<f64>,
    /// Maximum `|w|` across 1D floating-point RMSNorm/LayerNorm weight tensors
    /// (for zero-centered `1 + w` RMSNorm layers, `||1 + w||_inf <= 1 + max_norm_weight_inf`).
    pub max_norm_weight_inf: Option<f64>,
}

/// Configuration options for [`extract_eym_sidecar`].
#[derive(Debug, Clone, PartialEq)]
pub struct EymExtractOptions {
    /// Low-rank factor rank `R` to extract per drifted module.
    pub rank: usize,
    /// When `true`, construct exact orthogonal projection `W_ref + U Vt = (I - U_basis U_basis^T) W_ref`.
    pub orthogonal_project: bool,
    /// Minimum relative Frobenius drift `||W_target - W_ref||_F / ||W_ref||_F` required to extract a module.
    pub min_rel_frob: f64,
    /// Optional cap on the number of drifted modules extracted (canonical sorted order).
    pub max_modules: Option<usize>,
}

impl Default for EymExtractOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl EymExtractOptions {
    /// Create default CEGIS EYM sidecar extraction options (`rank = 1`, `orthogonal_project = false`,
    /// `min_rel_frob = 1e-4`, `max_modules = None`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            rank: 1,
            orthogonal_project: false,
            min_rel_frob: 1e-4,
            max_modules: None,
        }
    }
}

/// Per-module CEGIS EYM spike extraction certificate inside [`EymSidecarReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EymModuleReport {
    /// Logical module prefix (e.g. `model.language_model.layers.0.self_attn.o_proj`).
    pub module_prefix: String,
    /// Matrix row count `N`.
    pub rows: usize,
    /// Matrix column count `K`.
    pub cols: usize,
    /// Extracted low-rank factor rank `R`.
    pub rank: usize,
    /// Sound directed-rounding upper bound $\ge \|E\|_2$ before repair.
    pub raw_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E\|_F$ before repair.
    pub raw_frobenius_upper: f64,
    /// Relative Frobenius drift upper bound $\ge \|E\|_F / \|W_{\text{ref}}\|_F$.
    pub relative_frobenius_upper: f64,
    /// Signal-to-noise spectral gap $\sigma_1 / \sigma_2$ when $\sigma_2 > 0$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_gap_ratio: Option<f64>,
    /// Sound directed-rounding upper bound $\ge \|E - U V^T\|_2$ (`f64` factors).
    pub repaired_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E - U V^T\|_F$ (`f64` factors).
    pub repaired_frobenius_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E - U_{\mathrm{bf16}} V^T_{\mathrm{bf16}}\|_2$.
    pub bf16_repaired_spectral_upper: f64,
    /// Sound directed-rounding upper bound $\ge \|E - U_{\mathrm{bf16}} V^T_{\mathrm{bf16}}\|_F$.
    pub bf16_repaired_frobenius_upper: f64,
    /// When `orthogonal_project == true`: directed-rounding upper bound on
    /// $\|U_{\text{basis}}^T (W_{\text{ref}} + U V^T)\|_F$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orthogonal_complement_leak_upper: Option<f64>,
}

/// Summary report returned by [`extract_eym_sidecar`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EymSidecarReport {
    /// Sidecar metadata schema (`"flux.eym_sidecar.v1"`).
    pub schema: String,
    /// Output `.safetensors` path written.
    pub output_path: String,
    /// Output `.safetensors` file size in bytes.
    pub output_bytes: u64,
    /// Requested low-rank factor rank `R`.
    pub rank: usize,
    /// Whether orthogonal projection recovery mode was enabled.
    pub orthogonal_project: bool,
    /// Minimum relative Frobenius threshold applied.
    pub min_rel_frob: f64,
    /// Number of drifted modules written to the sidecar.
    pub modules_extracted: usize,
    /// Number of matching modules skipped via byte-identical fast-path.
    pub modules_unchanged: usize,
    /// Number of drifted modules skipped with `relative_frobenius_upper < min_rel_frob`.
    pub modules_below_threshold: usize,
    /// Number of non-matching or non-2D tensors skipped.
    pub modules_skipped: usize,
    /// Maximum raw spectral drift upper bound across extracted modules.
    pub max_raw_spectral_upper: f64,
    /// Mean raw spectral drift upper bound across extracted modules.
    pub mean_raw_spectral_upper: f64,
    /// Maximum repaired spectral drift upper bound (`f64`) across extracted modules.
    pub max_repaired_spectral_upper: f64,
    /// Mean repaired spectral drift upper bound (`f64`) across extracted modules.
    pub mean_repaired_spectral_upper: f64,
    /// Maximum BF16 repaired spectral drift upper bound across extracted modules.
    pub max_bf16_repaired_spectral_upper: f64,
    /// Mean BF16 repaired spectral drift upper bound across extracted modules.
    pub mean_bf16_repaired_spectral_upper: f64,
    /// Mean raw Frobenius drift upper bound across extracted modules.
    pub mean_raw_frobenius_upper: f64,
    /// Mean BF16 repaired Frobenius drift upper bound across extracted modules.
    pub mean_bf16_repaired_frobenius_upper: f64,
    /// Mean `sv1 / sv2` spectral gap across extracted modules with defined gap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_spectral_gap_ratio: Option<f64>,
    /// Maximum orthogonal complement leak upper bound across extracted modules (`orthogonal_project`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_orthogonal_complement_leak_upper: Option<f64>,
    /// Per-module extraction details sorted canonically by `module_prefix`.
    pub modules: Vec<EymModuleReport>,
}

/// Complete tamper-evident checkpoint verification certificate (`weights.cert.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightAttestationCertificate {
    /// Certificate schema identifier (`"flux.weight_cert.v1"`).
    pub schema: String,
    /// Lowercase hex canonical domain-separated binary SHA-256 Merkle root over `shards`.
    pub merkle_root: String,
    /// Number of verified safetensors shards.
    pub total_shards: usize,
    /// Total number of verified tensors across all shards.
    pub total_tensors: usize,
    /// Total number of verified scalar elements across all tensors.
    pub total_elements: u64,
    /// Total verified shard bytes on disk.
    pub total_bytes: u64,
    /// Exact verified element counts grouped by canonical dtype string.
    pub dtype_element_counts: BTreeMap<String, u64>,
    /// Exhaustive zero-poison proof counters (all zero on any valid certificate).
    pub poison_summary: PoisonSummary,
    /// Total count of BF16 normal elements in the FTZ-danger range `[0x0080..=0x04DF]`.
    pub bf16_ftz_danger_count: u64,
    /// Count of BF16 FTZ-danger elements appearing specifically on scale/norm tensors.
    pub bf16_ftz_danger_scale_count: u64,
    /// Whether `bf16_ftz_danger_tensors` was truncated at the JSON record cap.
    pub bf16_ftz_danger_tensors_truncated: bool,
    /// Diagnostic list of BF16 tensors with non-zero FTZ-danger counts.
    pub bf16_ftz_danger_tensors: Vec<FtzDangerTensor>,
    /// Canonically sorted per-shard attestation leaves.
    pub shards: Vec<ShardAttestation>,
    /// Optional Tier W2 drift report populated when `--reference` is supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_report: Option<CheckpointDriftReport>,
    /// Optional Pillar 4 NVFP4 scale-clipping & dynamic-range audit summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvfp4_scale_audit: Option<Nvfp4ScaleAuditSummary>,
}

/// Compute the canonical domain-separated SHA-256 leaf digest for a single tensor.
#[must_use]
pub fn hash_tensor_leaf(
    name: &str,
    dtype: &str,
    shape: &[usize],
    payload_sha256: &[u8; 32],
) -> [u8; 32] {
    let mut ctx = DigestContext::new(&SHA256);
    ctx.update(TENSOR_LEAF_DOMAIN);
    ctx.update(&(name.len() as u64).to_le_bytes());
    ctx.update(name.as_bytes());
    ctx.update(&(dtype.len() as u64).to_le_bytes());
    ctx.update(dtype.as_bytes());
    ctx.update(&(shape.len() as u64).to_le_bytes());
    for &dim in shape {
        ctx.update(&(dim as u64).to_le_bytes());
    }
    ctx.update(payload_sha256);
    digest_to_array(ctx.finish().as_ref())
}

/// Compute the canonical domain-separated SHA-256 leaf digest for a single shard record.
#[must_use]
pub fn hash_shard_leaf(
    shard_name: &str,
    shard_sha256: &[u8; 32],
    shard_bytes: u64,
    tensor_count: usize,
    element_count: u64,
    tensor_merkle_root: &[u8; 32],
) -> [u8; 32] {
    let mut ctx = DigestContext::new(&SHA256);
    ctx.update(SHARD_LEAF_DOMAIN);
    ctx.update(&(shard_name.len() as u64).to_le_bytes());
    ctx.update(shard_name.as_bytes());
    ctx.update(shard_sha256);
    ctx.update(&shard_bytes.to_le_bytes());
    ctx.update(&(tensor_count as u64).to_le_bytes());
    ctx.update(&element_count.to_le_bytes());
    ctx.update(tensor_merkle_root);
    digest_to_array(ctx.finish().as_ref())
}

/// Compute the canonical domain-separated binary SHA-256 Merkle root over `leaves`.
///
/// Unpaired odd nodes at any level are promoted directly without tail duplication,
/// eliminating CVE-2012-2459 tail-duplication ambiguity, while distinct leaf vs.
/// internal-node domain prefixes prevent second-preimage tree-shape collisions.
#[must_use]
pub fn compute_merkle_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    if leaves.is_empty() {
        let mut ctx = DigestContext::new(&SHA256);
        ctx.update(MERKLE_EMPTY_DOMAIN);
        return digest_to_array(ctx.finish().as_ref());
    }
    if leaves.len() == 1 {
        return leaves[0];
    }
    let mut level: Vec<[u8; 32]> = leaves.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut idx = 0;
        while idx + 1 < level.len() {
            let mut ctx = DigestContext::new(&SHA256);
            ctx.update(MERKLE_NODE_DOMAIN);
            ctx.update(&level[idx]);
            ctx.update(&level[idx + 1]);
            next.push(digest_to_array(ctx.finish().as_ref()));
            idx += 2;
        }
        if idx < level.len() {
            next.push(level[idx]);
        }
        level = next;
    }
    level[0]
}

// ──────────────────────────────────────────────────────────────────────────────
// Public Checkpoint Verification & Offline Certificate Check APIs
// ──────────────────────────────────────────────────────────────────────────────

/// Exhaustively verify every safetensors shard in `model_dir` in constant streaming memory
/// (~4 MiB buffer) and emit a tamper-evident [`WeightAttestationCertificate`].
///
/// Supports indexed checkpoints (`model.safetensors.index.json`,
/// `consolidated.safetensors.index.json`), single `model.safetensors`, unindexed shards
/// (`model.safetensors-*`, `consolidated-*`), and optional `extra_weights.safetensors`.
/// Every shard path is validated through `resolve_shard_path` to prevent path traversal.
/// Linked shards are followed, and the certificate covers the bytes they point to.
///
/// # Errors
/// Fails closed on missing/unreadable shards, path traversal, malformed
/// safetensors headers or overlapping/truncated data spans, duplicate tensor names, missing
/// indexed tensors, ANY non-finite/NaN element across supported dtypes, FTZ-danger BF16
/// values when `options.fail_on_ftz_risk` is `true`, or Tier W2 comparison errors.
pub fn verify_checkpoint_weights(
    model_dir: &Path,
    options: &VerifyWeightsOptions,
) -> Result<WeightAttestationCertificate> {
    let plan = discover_checkpoint_shards(model_dir)?;
    let scan = scan_checkpoint_plan(&plan)?;

    if options.fail_on_ftz_risk && scan.bf16_ftz_danger_count > 0 {
        let sample: Vec<String> = scan
            .bf16_ftz_danger_tensors
            .iter()
            .take(5)
            .map(|t| format!("{} ({} elems)", t.tensor_name, t.count))
            .collect();
        bail!(
            "BF16 FTZ-danger values [0x0080..=0x04DF] detected: {} total ({} on scale/norm tensors); sample: {}",
            scan.bf16_ftz_danger_count,
            scan.bf16_ftz_danger_scale_count,
            sample.join(", ")
        );
    }

    let drift_report = match &options.reference_dir {
        Some(ref_dir) => Some(certify_checkpoint_drift(
            model_dir,
            ref_dir,
            options.deflate_rank,
        )?),
        None => None,
    };

    Ok(WeightAttestationCertificate {
        schema: WEIGHT_CERT_SCHEMA.to_owned(),
        merkle_root: hex_digest(&scan.merkle_root),
        total_shards: scan.shards.len(),
        total_tensors: scan.total_tensors,
        total_elements: scan.total_elements,
        total_bytes: scan.total_bytes,
        dtype_element_counts: scan.dtype_element_counts,
        poison_summary: PoisonSummary::default(),
        bf16_ftz_danger_count: scan.bf16_ftz_danger_count,
        bf16_ftz_danger_scale_count: scan.bf16_ftz_danger_scale_count,
        bf16_ftz_danger_tensors_truncated: scan.bf16_ftz_danger_tensors_truncated,
        bf16_ftz_danger_tensors: scan.bf16_ftz_danger_tensors,
        shards: scan.shards,
        drift_report,
        nvfp4_scale_audit: scan.nvfp4_scale_audit,
    })
}

/// Fail-closed offline verification of `model_dir` against an existing
/// [`WeightAttestationCertificate`].
///
/// Verifies schema tag, zero-poison assertions, internal Merkle root consistency, exact
/// shard inventory match, full streaming SWAR finiteness re-verification, per-shard SHA-256,
/// per-shard tensor Merkle roots, element/tensor totals, and BF16 FTZ counts.
///
/// # Errors
/// Returns an error on any certificate tampering, shard addition/removal/modification,
/// Merkle root mismatch, or non-finite element.
pub fn verify_weight_certificate(
    model_dir: &Path,
    cert: &WeightAttestationCertificate,
) -> Result<()> {
    ensure!(
        cert.schema == WEIGHT_CERT_SCHEMA,
        "unsupported weight certificate schema {:?}; expected {:?}",
        cert.schema,
        WEIGHT_CERT_SCHEMA
    );
    ensure!(
        cert.poison_summary.is_clean(),
        "certificate does not attest zero poison: {:?}",
        cert.poison_summary
    );
    ensure!(!cert.shards.is_empty(), "certificate contains zero shards");
    ensure!(
        cert.total_shards == cert.shards.len(),
        "certificate total_shards ({}) != shards.len() ({})",
        cert.total_shards,
        cert.shards.len()
    );

    // 1. Verify internal Merkle integrity of the certificate JSON before trusting its claims.
    let mut cert_leaf_hashes = Vec::with_capacity(cert.shards.len());
    let mut prev_name: Option<&str> = None;
    for shard in &cert.shards {
        if let Some(prev) = prev_name {
            ensure!(
                prev < shard.shard_name.as_str(),
                "certificate shards are not strictly sorted/unique: {:?} followed by {:?}",
                prev,
                shard.shard_name
            );
        }
        prev_name = Some(&shard.shard_name);
        let shard_sha = parse_sha256_hex(&shard.shard_sha256)
            .with_context(|| format!("invalid shard_sha256 for {}", shard.shard_name))?;
        let tensor_root = parse_sha256_hex(&shard.tensor_merkle_root)
            .with_context(|| format!("invalid tensor_merkle_root for {}", shard.shard_name))?;
        let claimed_leaf = parse_sha256_hex(&shard.shard_leaf_hash)
            .with_context(|| format!("invalid shard_leaf_hash for {}", shard.shard_name))?;
        let recomputed_leaf = hash_shard_leaf(
            &shard.shard_name,
            &shard_sha,
            shard.shard_bytes,
            shard.tensor_count,
            shard.element_count,
            &tensor_root,
        );
        ensure!(
            recomputed_leaf == claimed_leaf,
            "certificate shard_leaf_hash mismatch for {}: claimed {}, recomputed {}",
            shard.shard_name,
            shard.shard_leaf_hash,
            hex_digest(&recomputed_leaf)
        );
        cert_leaf_hashes.push(recomputed_leaf);
    }

    let claimed_root =
        parse_sha256_hex(&cert.merkle_root).context("invalid certificate merkle_root hex")?;
    let cert_recomputed_root = compute_merkle_root(&cert_leaf_hashes);
    ensure!(
        cert_recomputed_root == claimed_root,
        "certificate merkle_root mismatch: claimed {}, recomputed from shards {}",
        cert.merkle_root,
        hex_digest(&cert_recomputed_root)
    );

    // 2. Re-discover live checkpoint shards and re-stream every byte through SWAR + SHA-256.
    let plan = discover_checkpoint_shards(model_dir)?;
    let live_names: Vec<&str> = plan.shards.iter().map(|s| s.shard_name.as_str()).collect();
    let cert_names: Vec<&str> = cert.shards.iter().map(|s| s.shard_name.as_str()).collect();
    ensure!(
        live_names == cert_names,
        "checkpoint shard inventory mismatch: live={live_names:?}, certificate={cert_names:?}"
    );

    let live = scan_checkpoint_plan(&plan)?;
    for (expected, actual) in cert.shards.iter().zip(live.shards.iter()) {
        ensure!(
            actual.shard_name == expected.shard_name,
            "shard order mismatch: {} vs {}",
            actual.shard_name,
            expected.shard_name
        );
        ensure!(
            actual.shard_bytes == expected.shard_bytes,
            "shard {} byte length mismatch: live={}, cert={}",
            expected.shard_name,
            actual.shard_bytes,
            expected.shard_bytes
        );
        ensure!(
            actual.shard_sha256 == expected.shard_sha256,
            "shard {} SHA-256 mismatch: live={}, cert={}",
            expected.shard_name,
            actual.shard_sha256,
            expected.shard_sha256
        );
        ensure!(
            actual.tensor_count == expected.tensor_count,
            "shard {} tensor count mismatch: live={}, cert={}",
            expected.shard_name,
            actual.tensor_count,
            expected.tensor_count
        );
        ensure!(
            actual.element_count == expected.element_count,
            "shard {} element count mismatch: live={}, cert={}",
            expected.shard_name,
            actual.element_count,
            expected.element_count
        );
        ensure!(
            actual.tensor_merkle_root == expected.tensor_merkle_root,
            "shard {} tensor_merkle_root mismatch: live={}, cert={}",
            expected.shard_name,
            actual.tensor_merkle_root,
            expected.tensor_merkle_root
        );
        ensure!(
            actual.shard_leaf_hash == expected.shard_leaf_hash,
            "shard {} shard_leaf_hash mismatch: live={}, cert={}",
            expected.shard_name,
            actual.shard_leaf_hash,
            expected.shard_leaf_hash
        );
    }

    ensure!(
        live.merkle_root == claimed_root,
        "live checkpoint Merkle root {} != certificate merkle_root {}",
        hex_digest(&live.merkle_root),
        cert.merkle_root
    );
    ensure!(
        live.total_tensors == cert.total_tensors,
        "total_tensors mismatch: live={}, cert={}",
        live.total_tensors,
        cert.total_tensors
    );
    ensure!(
        live.total_elements == cert.total_elements,
        "total_elements mismatch: live={}, cert={}",
        live.total_elements,
        cert.total_elements
    );
    ensure!(
        live.total_bytes == cert.total_bytes,
        "total_bytes mismatch: live={}, cert={}",
        live.total_bytes,
        cert.total_bytes
    );
    ensure!(
        live.dtype_element_counts == cert.dtype_element_counts,
        "dtype_element_counts mismatch: live={:?}, cert={:?}",
        live.dtype_element_counts,
        cert.dtype_element_counts
    );
    ensure!(
        live.bf16_ftz_danger_count == cert.bf16_ftz_danger_count,
        "bf16_ftz_danger_count mismatch: live={}, cert={}",
        live.bf16_ftz_danger_count,
        cert.bf16_ftz_danger_count
    );
    ensure!(
        live.bf16_ftz_danger_scale_count == cert.bf16_ftz_danger_scale_count,
        "bf16_ftz_danger_scale_count mismatch: live={}, cert={}",
        live.bf16_ftz_danger_scale_count,
        cert.bf16_ftz_danger_scale_count
    );
    if let Some(expected_audit) = cert.nvfp4_scale_audit {
        let actual_audit = live.nvfp4_scale_audit.context(
            "certificate includes nvfp4_scale_audit, but live checkpoint has no NVFP4 scales",
        )?;
        ensure!(
            actual_audit.nvfp4_module_count == expected_audit.nvfp4_module_count
                && actual_audit.total_block_scales == expected_audit.total_block_scales
                && actual_audit.zero_block_scales == expected_audit.zero_block_scales
                && actual_audit.min_subnormal_block_scales
                    == expected_audit.min_subnormal_block_scales
                && actual_audit.saturated_448_block_scales
                    == expected_audit.saturated_448_block_scales
                && opt_f64_matches(
                    actual_audit.min_weight_scale_2,
                    expected_audit.min_weight_scale_2,
                )
                && opt_f64_matches(
                    actual_audit.max_weight_scale_2,
                    expected_audit.max_weight_scale_2,
                )
                && opt_f64_matches(
                    actual_audit.max_norm_weight_inf,
                    expected_audit.max_norm_weight_inf,
                ),
            "nvfp4_scale_audit mismatch: live={actual_audit:?}, cert={expected_audit:?}"
        );
    }

    Ok(())
}

fn opt_f64_matches(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            let scale = x.abs().max(y.abs()).max(1.0);
            (x - y).abs() <= 1e-12 * scale
        }
        _ => false,
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Internal Checkpoint Discovery & Streaming Scanner
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct SafetensorsIndexFile {
    weight_map: BTreeMap<String, String>,
}

struct PlannedShard {
    shard_name: String,
    shard_path: PathBuf,
    expected_indexed_tensors: Option<BTreeSet<String>>,
}

struct CheckpointPlan {
    shards: Vec<PlannedShard>,
}

struct CheckpointScanResult {
    shards: Vec<ShardAttestation>,
    merkle_root: [u8; 32],
    total_tensors: usize,
    total_elements: u64,
    total_bytes: u64,
    dtype_element_counts: BTreeMap<String, u64>,
    bf16_ftz_danger_count: u64,
    bf16_ftz_danger_scale_count: u64,
    bf16_ftz_danger_tensors_truncated: bool,
    bf16_ftz_danger_tensors: Vec<FtzDangerTensor>,
    nvfp4_scale_audit: Option<Nvfp4ScaleAuditSummary>,
}

fn discover_checkpoint_shards(model_dir: &Path) -> Result<CheckpointPlan> {
    let dir_meta = std::fs::metadata(model_dir)
        .with_context(|| format!("failed to inspect model directory {}", model_dir.display()))?;
    ensure!(
        dir_meta.is_dir(),
        "model path is not a directory: {}",
        model_dir.display()
    );

    let index_candidates = [
        model_dir.join("model.safetensors.index.json"),
        model_dir.join("consolidated.safetensors.index.json"),
    ];
    let index_path = index_candidates
        .into_iter()
        .find(|p| std::fs::symlink_metadata(p).is_ok());

    let mut shard_map: BTreeMap<String, PlannedShard> = BTreeMap::new();

    if let Some(idx_path) = index_path {
        let raw = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("failed to read shard index {}", idx_path.display()))?;
        let parsed: SafetensorsIndexFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse shard index {}", idx_path.display()))?;
        ensure!(
            !parsed.weight_map.is_empty(),
            "safetensors index {} has an empty weight_map",
            idx_path.display()
        );
        let mut by_shard: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (tensor_name, shard_name) in parsed.weight_map {
            by_shard.entry(shard_name).or_default().insert(tensor_name);
        }
        for (shard_name, expected_tensors) in by_shard {
            let shard_path = resolve_shard_path(model_dir, &shard_name)?;
            shard_map.insert(
                shard_name.clone(),
                PlannedShard {
                    shard_name,
                    shard_path,
                    expected_indexed_tensors: Some(expected_tensors),
                },
            );
        }
    } else if std::fs::symlink_metadata(model_dir.join("model.safetensors")).is_ok() {
        let shard_name = "model.safetensors".to_owned();
        let shard_path = resolve_shard_path(model_dir, &shard_name)?;
        shard_map.insert(
            shard_name.clone(),
            PlannedShard {
                shard_name,
                shard_path,
                expected_indexed_tensors: None,
            },
        );
    } else {
        let mut unindexed_names = Vec::new();
        for entry in std::fs::read_dir(model_dir)
            .with_context(|| format!("failed to read directory {}", model_dir.display()))?
        {
            let entry = entry?;
            let os_name = entry.file_name();
            let Some(name) = os_name.to_str() else {
                continue;
            };
            if (name.starts_with("model.safetensors-") || name.starts_with("consolidated-"))
                && name.ends_with(".safetensors")
            {
                unindexed_names.push(name.to_owned());
            }
        }
        unindexed_names.sort();
        ensure!(
            !unindexed_names.is_empty(),
            "no safetensors files found in {}. Expected model.safetensors*, \
             consolidated.safetensors*, or consolidated-*-of-*.safetensors",
            model_dir.display()
        );
        for shard_name in unindexed_names {
            let shard_path = resolve_shard_path(model_dir, &shard_name)?;
            shard_map.insert(
                shard_name.clone(),
                PlannedShard {
                    shard_name,
                    shard_path,
                    expected_indexed_tensors: None,
                },
            );
        }
    }

    // Always include optional `extra_weights.safetensors` (validated via `resolve_shard_path`).
    if std::fs::symlink_metadata(model_dir.join("extra_weights.safetensors")).is_ok()
        && !shard_map.contains_key("extra_weights.safetensors")
    {
        let shard_name = "extra_weights.safetensors".to_owned();
        let shard_path = resolve_shard_path(model_dir, &shard_name)?;
        shard_map.insert(
            shard_name.clone(),
            PlannedShard {
                shard_name,
                shard_path,
                expected_indexed_tensors: None,
            },
        );
    }

    Ok(CheckpointPlan {
        shards: shard_map.into_values().collect(),
    })
}

fn scan_checkpoint_plan(plan: &CheckpointPlan) -> Result<CheckpointScanResult> {
    let mut buffer = vec![0u8; SCAN_CHUNK_BYTES];
    let mut shard_attestations = Vec::with_capacity(plan.shards.len());
    let mut shard_leaf_hashes = Vec::with_capacity(plan.shards.len());
    let mut seen_tensors: BTreeSet<String> = BTreeSet::new();
    let mut total_tensors = 0usize;
    let mut total_elements = 0u64;
    let mut total_bytes = 0u64;
    let mut dtype_element_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut bf16_ftz_danger_count = 0u64;
    let mut bf16_ftz_danger_scale_count = 0u64;
    let mut bf16_ftz_danger_tensors: Vec<FtzDangerTensor> = Vec::new();
    let mut bf16_ftz_danger_tensors_truncated = false;
    let mut audit_acc = Nvfp4ScaleAuditSummary::default();

    for planned in &plan.shards {
        let shard_scan = scan_single_shard(planned, &mut buffer, &mut seen_tensors)?;
        total_tensors = total_tensors
            .checked_add(shard_scan.attestation.tensor_count)
            .context("total tensor count overflows usize")?;
        total_elements = total_elements
            .checked_add(shard_scan.attestation.element_count)
            .context("total element count overflows u64")?;
        total_bytes = total_bytes
            .checked_add(shard_scan.attestation.shard_bytes)
            .context("total byte count overflows u64")?;
        for (dtype_name, count) in shard_scan.dtype_element_counts {
            let entry = dtype_element_counts.entry(dtype_name).or_insert(0);
            *entry = entry
                .checked_add(count)
                .context("dtype element count overflows u64")?;
        }
        bf16_ftz_danger_count = bf16_ftz_danger_count
            .checked_add(shard_scan.bf16_ftz_danger_count)
            .context("BF16 FTZ count overflows u64")?;
        bf16_ftz_danger_scale_count = bf16_ftz_danger_scale_count
            .checked_add(shard_scan.bf16_ftz_danger_scale_count)
            .context("BF16 FTZ scale count overflows u64")?;
        for record in shard_scan.bf16_ftz_danger_tensors {
            if bf16_ftz_danger_tensors.len() < MAX_FTZ_TENSOR_RECORDS {
                bf16_ftz_danger_tensors.push(record);
            } else {
                bf16_ftz_danger_tensors_truncated = true;
            }
        }
        merge_nvfp4_scale_audit(&mut audit_acc, &shard_scan.nvfp4_scale_audit)?;
        shard_leaf_hashes.push(shard_scan.leaf_hash);
        shard_attestations.push(shard_scan.attestation);
    }

    ensure!(total_tensors > 0, "checkpoint contains zero tensors");
    let merkle_root = compute_merkle_root(&shard_leaf_hashes);
    let nvfp4_scale_audit = if audit_acc.nvfp4_module_count > 0 || audit_acc.total_block_scales > 0
    {
        Some(audit_acc)
    } else {
        None
    };

    Ok(CheckpointScanResult {
        shards: shard_attestations,
        merkle_root,
        total_tensors,
        total_elements,
        total_bytes,
        dtype_element_counts,
        bf16_ftz_danger_count,
        bf16_ftz_danger_scale_count,
        bf16_ftz_danger_tensors_truncated,
        bf16_ftz_danger_tensors,
        nvfp4_scale_audit,
    })
}

fn merge_nvfp4_scale_audit(
    dst: &mut Nvfp4ScaleAuditSummary,
    src: &Nvfp4ScaleAuditSummary,
) -> Result<()> {
    dst.nvfp4_module_count = dst
        .nvfp4_module_count
        .checked_add(src.nvfp4_module_count)
        .context("nvfp4_module_count overflows u64")?;
    dst.total_block_scales = dst
        .total_block_scales
        .checked_add(src.total_block_scales)
        .context("total_block_scales overflows u64")?;
    dst.zero_block_scales = dst
        .zero_block_scales
        .checked_add(src.zero_block_scales)
        .context("zero_block_scales overflows u64")?;
    dst.min_subnormal_block_scales = dst
        .min_subnormal_block_scales
        .checked_add(src.min_subnormal_block_scales)
        .context("min_subnormal_block_scales overflows u64")?;
    dst.saturated_448_block_scales = dst
        .saturated_448_block_scales
        .checked_add(src.saturated_448_block_scales)
        .context("saturated_448_block_scales overflows u64")?;
    if let Some(v) = src.min_weight_scale_2 {
        dst.min_weight_scale_2 = Some(dst.min_weight_scale_2.map_or(v, |cur| cur.min(v)));
    }
    if let Some(v) = src.max_weight_scale_2 {
        dst.max_weight_scale_2 = Some(dst.max_weight_scale_2.map_or(v, |cur| cur.max(v)));
    }
    if let Some(v) = src.max_norm_weight_inf {
        dst.max_norm_weight_inf = Some(dst.max_norm_weight_inf.map_or(v, |cur| cur.max(v)));
    }
    Ok(())
}

struct SingleShardScan {
    attestation: ShardAttestation,
    leaf_hash: [u8; 32],
    dtype_element_counts: BTreeMap<String, u64>,
    bf16_ftz_danger_count: u64,
    bf16_ftz_danger_scale_count: u64,
    bf16_ftz_danger_tensors: Vec<FtzDangerTensor>,
    nvfp4_scale_audit: Nvfp4ScaleAuditSummary,
}

fn scan_single_shard(
    planned: &PlannedShard,
    buffer: &mut [u8],
    seen_tensors: &mut BTreeSet<String>,
) -> Result<SingleShardScan> {
    let file = File::open(&planned.shard_path)
        .with_context(|| format!("failed to open shard {}", planned.shard_path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to stat shard {}", planned.shard_path.display()))?;
    ensure!(
        meta.is_file(),
        "shard {} is not a regular file",
        planned.shard_name
    );
    let initial_len = meta.len();
    let mut reader = BufReader::new(file);
    let mut shard_digest = DigestContext::new(&SHA256);

    let mut header_len_bytes = [0u8; 8];
    reader.read_exact(&mut header_len_bytes).with_context(|| {
        format!(
            "failed to read 8-byte safetensors header length in {}",
            planned.shard_name
        )
    })?;
    shard_digest.update(&header_len_bytes);
    let header_len = u64::from_le_bytes(header_len_bytes);
    ensure!(
        header_len > 0 && header_len <= MAX_HEADER_BYTES,
        "shard {} header length {} out of bounds (1..={MAX_HEADER_BYTES})",
        planned.shard_name,
        header_len
    );
    let header_len_usize =
        usize::try_from(header_len).context("safetensors header length overflows usize")?;
    let mut header_buf = vec![0u8; header_len_usize];
    reader.read_exact(&mut header_buf).with_context(|| {
        format!(
            "failed to read {header_len}-byte safetensors header in {}",
            planned.shard_name
        )
    })?;
    shard_digest.update(&header_buf);

    let metadata: Metadata = serde_json::from_slice(&header_buf).with_context(|| {
        format!(
            "invalid safetensors metadata header in {}",
            planned.shard_name
        )
    })?;
    let infos = metadata.tensors();

    // Check every indexed tensor expected in this shard exists here.
    if let Some(expected_set) = &planned.expected_indexed_tensors {
        for expected_name in expected_set {
            ensure!(
                infos.contains_key(expected_name),
                "index maps tensor `{expected_name}` to shard {}, but it is missing from that shard",
                planned.shard_name
            );
        }
    }

    // Explicit checked validation of shapes, dtypes, byte lengths, and exact disjoint span coverage.
    let offset_keys = metadata.offset_keys();
    let mut expected_cursor = 0usize;
    let mut shard_elements = 0u64;
    let mut dtype_element_counts: BTreeMap<String, u64> = BTreeMap::new();

    for name in &offset_keys {
        ensure!(
            seen_tensors.insert(name.clone()),
            "duplicate tensor `{name}` encountered in shard {}",
            planned.shard_name
        );
        let info = infos.get(name).with_context(|| {
            format!(
                "metadata lost tensor `{name}` in shard {}",
                planned.shard_name
            )
        })?;
        let elem_bytes = dtype_byte_size(info.dtype).with_context(|| {
            format!(
                "unsupported dtype {:?} for tensor `{name}` in shard {}",
                info.dtype, planned.shard_name
            )
        })?;
        let numel_usize = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .with_context(|| {
                format!(
                    "tensor `{name}` shape {:?} element count overflows usize in {}",
                    info.shape, planned.shard_name
                )
            })?;
        let expected_byte_len = numel_usize.checked_mul(elem_bytes).with_context(|| {
            format!(
                "tensor `{name}` byte length overflows usize in {}",
                planned.shard_name
            )
        })?;
        let (start, end) = info.data_offsets;
        ensure!(
            start <= end,
            "tensor `{name}` in {} has inverted data_offsets [{start}, {end}]",
            planned.shard_name
        );
        ensure!(
            start == expected_cursor,
            "tensor `{name}` in {} has non-contiguous/overlapping span start={start} (expected {expected_cursor})",
            planned.shard_name
        );
        ensure!(
            end - start == expected_byte_len,
            "tensor `{name}` in {} has span length {} != shape*dtype ({expected_byte_len})",
            planned.shard_name,
            end - start
        );
        expected_cursor = end;
        let numel_u64 = u64::try_from(numel_usize).context("numel overflows u64")?;
        shard_elements = shard_elements
            .checked_add(numel_u64)
            .context("shard element count overflows u64")?;
        let dtype_label = canonical_dtype_name(info.dtype)?.to_owned();
        let dtype_entry = dtype_element_counts.entry(dtype_label).or_insert(0);
        *dtype_entry = dtype_entry
            .checked_add(numel_u64)
            .context("dtype element count overflows u64")?;
    }

    let data_start = 8u64
        .checked_add(header_len)
        .context("safetensors data_start overflows u64")?;
    let expected_file_len = data_start
        .checked_add(u64::try_from(expected_cursor).context("data span overflows u64")?)
        .context("safetensors expected file length overflows u64")?;
    ensure!(
        initial_len == expected_file_len,
        "shard {} file length is {initial_len}, but header + tensor spans require {expected_file_len}",
        planned.shard_name
    );

    // Stream payload sequentially in 4 MiB chunks, verifying 100% of elements via SWAR,
    // computing per-tensor + per-shard SHA-256 digests, and auditing NVFP4/RMSNorm dynamic ranges.
    let mut tensor_leaves: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    let mut bf16_ftz_danger_count = 0u64;
    let mut bf16_ftz_danger_scale_count = 0u64;
    let mut bf16_ftz_danger_tensors: Vec<FtzDangerTensor> = Vec::new();
    let mut nvfp4_scale_audit = Nvfp4ScaleAuditSummary::default();

    for name in &offset_keys {
        let info = infos.get(name).with_context(|| {
            format!(
                "metadata lost tensor `{name}` during streaming in {}",
                planned.shard_name
            )
        })?;
        let elem_bytes = dtype_byte_size(info.dtype)?;
        let dtype_label = canonical_dtype_name(info.dtype)?;
        let mut remaining = info.data_offsets.1 - info.data_offsets.0;
        let mut tensor_digest = DigestContext::new(&SHA256);
        let mut base_element = 0u64;
        let mut tensor_ftz_count = 0u64;

        let is_nvfp4_block_scale = name.ends_with(".weight_scale") && info.dtype == Dtype::F8_E4M3;
        let is_nvfp4_scale2 = name.ends_with(".weight_scale_2")
            && info.dtype == Dtype::F32
            && (info.shape.is_empty() || info.shape == [1]);
        let is_norm_weight = info.shape.len() == 1
            && is_norm_weight_tensor_name(name)
            && matches!(
                info.dtype,
                Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F64
            );

        while remaining > 0 {
            let take = remaining.min(buffer.len());
            let chunk = &mut buffer[..take];
            reader.read_exact(chunk).with_context(|| {
                format!(
                    "truncated read while streaming tensor `{name}` in shard {}",
                    planned.shard_name
                )
            })?;
            shard_digest.update(chunk);
            tensor_digest.update(chunk);

            let chunk_ftz =
                verify_chunk_elements(&planned.shard_name, name, info.dtype, chunk, base_element)?;
            tensor_ftz_count = tensor_ftz_count
                .checked_add(chunk_ftz)
                .context("tensor FTZ count overflows u64")?;

            if is_nvfp4_block_scale {
                audit_nvfp4_block_scale_chunk(chunk, &mut nvfp4_scale_audit)?;
            } else if is_nvfp4_scale2 && base_element == 0 && chunk.len() == 4 {
                let s2 = f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                nvfp4_scale_audit.nvfp4_module_count = nvfp4_scale_audit
                    .nvfp4_module_count
                    .checked_add(1)
                    .context("nvfp4_module_count overflow")?;
                nvfp4_scale_audit.min_weight_scale_2 = Some(
                    nvfp4_scale_audit
                        .min_weight_scale_2
                        .map_or(s2, |cur| cur.min(s2)),
                );
                nvfp4_scale_audit.max_weight_scale_2 = Some(
                    nvfp4_scale_audit
                        .max_weight_scale_2
                        .map_or(s2, |cur| cur.max(s2)),
                );
            } else if is_norm_weight {
                audit_norm_weight_chunk(info.dtype, chunk, &mut nvfp4_scale_audit);
            }

            base_element = base_element
                .checked_add(u64::try_from(take / elem_bytes).context("chunk elements overflow")?)
                .context("element index overflows u64")?;
            remaining -= take;
        }

        if tensor_ftz_count > 0 {
            let scale_flag = is_scale_tensor_name(name);
            bf16_ftz_danger_count = bf16_ftz_danger_count
                .checked_add(tensor_ftz_count)
                .context("shard FTZ count overflows u64")?;
            if scale_flag {
                bf16_ftz_danger_scale_count = bf16_ftz_danger_scale_count
                    .checked_add(tensor_ftz_count)
                    .context("shard scale FTZ count overflows u64")?;
            }
            bf16_ftz_danger_tensors.push(FtzDangerTensor {
                shard_name: planned.shard_name.clone(),
                tensor_name: name.clone(),
                count: tensor_ftz_count,
                is_scale_tensor: scale_flag,
            });
        }

        let payload_sha = digest_to_array(tensor_digest.finish().as_ref());
        let leaf = hash_tensor_leaf(name, dtype_label, &info.shape, &payload_sha);
        tensor_leaves.insert(name.clone(), leaf);
    }

    // Confirm EOF and guard against file mutation during scan.
    let mut eof_probe = [0u8; 1];
    ensure!(
        reader.read(&mut eof_probe)? == 0,
        "shard {} has unexpected trailing bytes past tensor spans",
        planned.shard_name
    );
    let final_len = reader.get_ref().metadata()?.len();
    ensure!(
        final_len == initial_len,
        "shard {} changed size during verification ({initial_len} -> {final_len})",
        planned.shard_name
    );

    // Release page-cache pages so streaming 30B-400B checkpoints keeps RSS and UMA pressure flat.
    evict_page_cache(reader.get_ref());

    let ordered_tensor_leaves: Vec<[u8; 32]> = tensor_leaves.into_values().collect();
    let tensor_merkle_root = compute_merkle_root(&ordered_tensor_leaves);
    let shard_sha256 = digest_to_array(shard_digest.finish().as_ref());
    let leaf_hash = hash_shard_leaf(
        &planned.shard_name,
        &shard_sha256,
        initial_len,
        offset_keys.len(),
        shard_elements,
        &tensor_merkle_root,
    );

    bf16_ftz_danger_tensors.sort_by(|a, b| a.tensor_name.cmp(&b.tensor_name));

    let attestation = ShardAttestation {
        shard_name: planned.shard_name.clone(),
        shard_bytes: initial_len,
        shard_sha256: hex_digest(&shard_sha256),
        tensor_count: offset_keys.len(),
        element_count: shard_elements,
        tensor_merkle_root: hex_digest(&tensor_merkle_root),
        shard_leaf_hash: hex_digest(&leaf_hash),
    };

    Ok(SingleShardScan {
        attestation,
        leaf_hash,
        dtype_element_counts,
        bf16_ftz_danger_count,
        bf16_ftz_danger_scale_count,
        bf16_ftz_danger_tensors,
        nvfp4_scale_audit,
    })
}

fn is_norm_weight_tensor_name(name: &str) -> bool {
    if !name.ends_with(".weight") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.contains("norm") || lower.contains(".ln_")
}

fn audit_nvfp4_block_scale_chunk(chunk: &[u8], audit: &mut Nvfp4ScaleAuditSummary) -> Result<()> {
    audit.total_block_scales = audit
        .total_block_scales
        .checked_add(u64::try_from(chunk.len()).context("block scale chunk length overflow")?)
        .context("total_block_scales overflow")?;
    let mut zeros = 0u64;
    let mut min_sub = 0u64;
    let mut sat_448 = 0u64;
    for &b in chunk {
        match b & 0x7f {
            0x00 => zeros += 1,
            0x01 => min_sub += 1,
            0x7e => sat_448 += 1,
            _ => {}
        }
    }
    audit.zero_block_scales = audit
        .zero_block_scales
        .checked_add(zeros)
        .context("zero_block_scales overflow")?;
    audit.min_subnormal_block_scales = audit
        .min_subnormal_block_scales
        .checked_add(min_sub)
        .context("min_subnormal_block_scales overflow")?;
    audit.saturated_448_block_scales = audit
        .saturated_448_block_scales
        .checked_add(sat_448)
        .context("saturated_448_block_scales overflow")?;
    Ok(())
}

fn audit_norm_weight_chunk(dtype: Dtype, chunk: &[u8], audit: &mut Nvfp4ScaleAuditSummary) {
    let mut max_abs = audit.max_norm_weight_inf.unwrap_or(0.0_f64);
    let mut saw_any = audit.max_norm_weight_inf.is_some();
    match dtype {
        Dtype::BF16 => {
            for pair in chunk.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                let v = f64::from(f32::from_bits(u32::from(bits) << 16)).abs();
                max_abs = max_abs.max(v);
                saw_any = true;
            }
        }
        Dtype::F16 => {
            for pair in chunk.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                let v = f64::from(half::f16::from_bits(bits).to_f32()).abs();
                max_abs = max_abs.max(v);
                saw_any = true;
            }
        }
        Dtype::F32 => {
            for quad in chunk.chunks_exact(4) {
                let v = f64::from(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]])).abs();
                max_abs = max_abs.max(v);
                saw_any = true;
            }
        }
        Dtype::F64 => {
            for oct in chunk.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    oct[0], oct[1], oct[2], oct[3], oct[4], oct[5], oct[6], oct[7],
                ])
                .abs();
                max_abs = max_abs.max(v);
                saw_any = true;
            }
        }
        _ => {}
    }
    if saw_any {
        audit.max_norm_weight_inf = Some(max_abs);
    }
}

/// Verify 100% of elements in `chunk` for `dtype` using SWAR scanners.
/// Returns the count of BF16 FTZ-danger normal elements (`[0x0080..=0x04DF]`) found in `chunk`.
fn verify_chunk_elements(
    shard_name: &str,
    tensor_name: &str,
    dtype: Dtype,
    chunk: &[u8],
    base_element: u64,
) -> Result<u64> {
    let elem_bytes = dtype_byte_size(dtype)?;
    ensure!(
        chunk.len().is_multiple_of(elem_bytes),
        "shard {shard_name} tensor `{tensor_name}` chunk size {} not divisible by {elem_bytes}",
        chunk.len()
    );

    match dtype {
        Dtype::BF16 => scan_bf16_chunk(shard_name, tensor_name, chunk, base_element),
        Dtype::F16 => {
            scan_f16_chunk(shard_name, tensor_name, chunk, base_element)?;
            Ok(0)
        }
        Dtype::F32 => {
            scan_f32_chunk(shard_name, tensor_name, chunk, base_element)?;
            Ok(0)
        }
        Dtype::F64 => {
            scan_f64_chunk(shard_name, tensor_name, chunk, base_element)?;
            Ok(0)
        }
        Dtype::F8_E4M3 => {
            scan_fp8_e4m3_chunk(shard_name, tensor_name, chunk, base_element)?;
            Ok(0)
        }
        Dtype::F8_E5M2 => {
            scan_fp8_e5m2_chunk(shard_name, tensor_name, chunk, base_element)?;
            Ok(0)
        }
        Dtype::F8_E8M0 => {
            scan_fp8_e8m0_chunk(shard_name, tensor_name, chunk, base_element)?;
            Ok(0)
        }
        Dtype::U8
        | Dtype::I8
        | Dtype::U16
        | Dtype::I16
        | Dtype::U32
        | Dtype::I32
        | Dtype::U64
        | Dtype::I64
        | Dtype::BOOL => Ok(0),
        other => bail!(
            "unsupported safetensors dtype {other:?} for tensor `{tensor_name}` in shard {shard_name}"
        ),
    }
}

fn scan_bf16_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<u64> {
    let mut ftz_count = 0u64;
    let mut chunks = bytes.chunks_exact(8);
    let mut elem = base_element;
    for quad in chunks.by_ref() {
        let word = u64::from_le_bytes([
            quad[0], quad[1], quad[2], quad[3], quad[4], quad[5], quad[6], quad[7],
        ]);
        if !bf16_quad_all_finite(word) {
            for (lane, pair) in quad.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                ensure!(
                    bits & 0x7f80 != 0x7f80,
                    "shard {shard_name} tensor `{tensor_name}` element {} is non-finite BF16 (0x{bits:04x})",
                    elem + lane as u64
                );
            }
        }
        if bf16_quad_has_low_magnitude(word) {
            for pair in quad.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                if bf16_is_ftz_danger(bits) {
                    ftz_count += 1;
                }
            }
        }
        elem += 4;
    }
    for pair in chunks.remainder().chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        ensure!(
            bits & 0x7f80 != 0x7f80,
            "shard {shard_name} tensor `{tensor_name}` element {elem} is non-finite BF16 (0x{bits:04x})"
        );
        if bf16_is_ftz_danger(bits) {
            ftz_count += 1;
        }
        elem += 1;
    }
    Ok(ftz_count)
}

fn scan_f16_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<()> {
    let mut chunks = bytes.chunks_exact(8);
    let mut elem = base_element;
    for quad in chunks.by_ref() {
        let word = u64::from_le_bytes([
            quad[0], quad[1], quad[2], quad[3], quad[4], quad[5], quad[6], quad[7],
        ]);
        if !f16_quad_all_finite(word) {
            for (lane, pair) in quad.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                ensure!(
                    bits & 0x7c00 != 0x7c00,
                    "shard {shard_name} tensor `{tensor_name}` element {} is non-finite F16 (0x{bits:04x})",
                    elem + lane as u64
                );
            }
        }
        elem += 4;
    }
    for pair in chunks.remainder().chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        ensure!(
            bits & 0x7c00 != 0x7c00,
            "shard {shard_name} tensor `{tensor_name}` element {elem} is non-finite F16 (0x{bits:04x})"
        );
        elem += 1;
    }
    Ok(())
}

fn scan_f32_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<()> {
    let mut chunks = bytes.chunks_exact(8);
    let mut elem = base_element;
    for pair_words in chunks.by_ref() {
        let word = u64::from_le_bytes([
            pair_words[0],
            pair_words[1],
            pair_words[2],
            pair_words[3],
            pair_words[4],
            pair_words[5],
            pair_words[6],
            pair_words[7],
        ]);
        if !f32_pair_all_finite(word) {
            for (lane, lane_bytes) in pair_words.chunks_exact(4).enumerate() {
                let bits = u32::from_le_bytes([
                    lane_bytes[0],
                    lane_bytes[1],
                    lane_bytes[2],
                    lane_bytes[3],
                ]);
                ensure!(
                    bits & 0x7f80_0000 != 0x7f80_0000,
                    "shard {shard_name} tensor `{tensor_name}` element {} is non-finite F32 (0x{bits:08x})",
                    elem + lane as u64
                );
            }
        }
        elem += 2;
    }
    for lane_bytes in chunks.remainder().chunks_exact(4) {
        let bits = u32::from_le_bytes([lane_bytes[0], lane_bytes[1], lane_bytes[2], lane_bytes[3]]);
        ensure!(
            bits & 0x7f80_0000 != 0x7f80_0000,
            "shard {shard_name} tensor `{tensor_name}` element {elem} is non-finite F32 (0x{bits:08x})"
        );
        elem += 1;
    }
    Ok(())
}

fn scan_f64_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<()> {
    for (idx, lane) in bytes.chunks_exact(8).enumerate() {
        let bits = u64::from_le_bytes([
            lane[0], lane[1], lane[2], lane[3], lane[4], lane[5], lane[6], lane[7],
        ]);
        ensure!(
            f64_bits_finite(bits),
            "shard {shard_name} tensor `{tensor_name}` element {} is non-finite F64 (0x{bits:016x})",
            base_element + idx as u64
        );
    }
    Ok(())
}

fn scan_fp8_e4m3_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<()> {
    let mut chunks = bytes.chunks_exact(8);
    let mut elem = base_element;
    for oct in chunks.by_ref() {
        let word = u64::from_le_bytes([
            oct[0], oct[1], oct[2], oct[3], oct[4], oct[5], oct[6], oct[7],
        ]);
        if !fp8_e4m3_oct_all_finite(word) {
            for (lane, &b) in oct.iter().enumerate() {
                ensure!(
                    b & 0x7f != 0x7f,
                    "shard {shard_name} tensor `{tensor_name}` element {} is FP8 E4M3 NaN (0x{b:02x})",
                    elem + lane as u64
                );
            }
        }
        elem += 8;
    }
    for &b in chunks.remainder() {
        ensure!(
            b & 0x7f != 0x7f,
            "shard {shard_name} tensor `{tensor_name}` element {elem} is FP8 E4M3 NaN (0x{b:02x})"
        );
        elem += 1;
    }
    Ok(())
}

fn scan_fp8_e5m2_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<()> {
    let mut chunks = bytes.chunks_exact(8);
    let mut elem = base_element;
    for oct in chunks.by_ref() {
        let word = u64::from_le_bytes([
            oct[0], oct[1], oct[2], oct[3], oct[4], oct[5], oct[6], oct[7],
        ]);
        if !fp8_e5m2_oct_all_finite(word) {
            for (lane, &b) in oct.iter().enumerate() {
                ensure!(
                    b & 0x7c != 0x7c,
                    "shard {shard_name} tensor `{tensor_name}` element {} is non-finite FP8 E5M2 (0x{b:02x})",
                    elem + lane as u64
                );
            }
        }
        elem += 8;
    }
    for &b in chunks.remainder() {
        ensure!(
            b & 0x7c != 0x7c,
            "shard {shard_name} tensor `{tensor_name}` element {elem} is non-finite FP8 E5M2 (0x{b:02x})"
        );
        elem += 1;
    }
    Ok(())
}

fn scan_fp8_e8m0_chunk(
    shard_name: &str,
    tensor_name: &str,
    bytes: &[u8],
    base_element: u64,
) -> Result<()> {
    let mut chunks = bytes.chunks_exact(8);
    let mut elem = base_element;
    for oct in chunks.by_ref() {
        let word = u64::from_le_bytes([
            oct[0], oct[1], oct[2], oct[3], oct[4], oct[5], oct[6], oct[7],
        ]);
        if !fp8_e8m0_oct_all_valid(word) {
            for (lane, &b) in oct.iter().enumerate() {
                ensure!(
                    b != 0xff,
                    "shard {shard_name} tensor `{tensor_name}` element {} is FP8 E8M0 NaN (0xff)",
                    elem + lane as u64
                );
            }
        }
        elem += 8;
    }
    for &b in chunks.remainder() {
        ensure!(
            b != 0xff,
            "shard {shard_name} tensor `{tensor_name}` element {elem} is FP8 E8M0 NaN (0xff)"
        );
        elem += 1;
    }
    Ok(())
}

fn dtype_byte_size(dtype: Dtype) -> Result<usize> {
    match dtype {
        Dtype::BOOL | Dtype::U8 | Dtype::I8 | Dtype::F8_E4M3 | Dtype::F8_E5M2 | Dtype::F8_E8M0 => {
            Ok(1)
        }
        Dtype::U16 | Dtype::I16 | Dtype::F16 | Dtype::BF16 => Ok(2),
        Dtype::U32 | Dtype::I32 | Dtype::F32 => Ok(4),
        Dtype::U64 | Dtype::I64 | Dtype::F64 => Ok(8),
        other => bail!("unsupported safetensors dtype: {other:?}"),
    }
}

fn canonical_dtype_name(dtype: Dtype) -> Result<&'static str> {
    match dtype {
        Dtype::BOOL => Ok("BOOL"),
        Dtype::U8 => Ok("U8"),
        Dtype::I8 => Ok("I8"),
        Dtype::U16 => Ok("U16"),
        Dtype::I16 => Ok("I16"),
        Dtype::F16 => Ok("F16"),
        Dtype::BF16 => Ok("BF16"),
        Dtype::U32 => Ok("U32"),
        Dtype::I32 => Ok("I32"),
        Dtype::F32 => Ok("F32"),
        Dtype::U64 => Ok("U64"),
        Dtype::I64 => Ok("I64"),
        Dtype::F64 => Ok("F64"),
        Dtype::F8_E4M3 => Ok("F8_E4M3"),
        Dtype::F8_E5M2 => Ok("F8_E5M2"),
        Dtype::F8_E8M0 => Ok("F8_E8M0"),
        other => bail!("unsupported safetensors dtype: {other:?}"),
    }
}

fn is_scale_tensor_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("scale") || lower.contains("norm")
}

// ──────────────────────────────────────────────────────────────────────────────
// Tier W2: Reference Checkpoint Drift Certification (Directed-Rounding Bounds)
// ──────────────────────────────────────────────────────────────────────────────

struct TensorLocation {
    shard_path: PathBuf,
    dtype: Dtype,
    shape: Vec<usize>,
    file_offset: u64,
    byte_len: usize,
}

fn index_checkpoint_tensors(dir: &Path) -> Result<BTreeMap<String, TensorLocation>> {
    let plan = discover_checkpoint_shards(dir)?;
    let mut map = BTreeMap::new();
    for planned in plan.shards {
        let mut file = File::open(&planned.shard_path)
            .with_context(|| format!("opening shard {}", planned.shard_path.display()))?;
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)?;
        let header_len = u64::from_le_bytes(len_bytes);
        ensure!(
            header_len > 0 && header_len <= MAX_HEADER_BYTES,
            "shard {} header length {} out of bounds",
            planned.shard_name,
            header_len
        );
        let mut header_buf = vec![0u8; usize::try_from(header_len)?];
        file.read_exact(&mut header_buf)?;
        let metadata: Metadata = serde_json::from_slice(&header_buf)?;
        let data_start = 8u64
            .checked_add(header_len)
            .context("data_start overflow")?;
        for (name, info) in metadata.tensors() {
            let start = u64::try_from(info.data_offsets.0)?;
            let file_offset = data_start
                .checked_add(start)
                .context("tensor file_offset overflow")?;
            let byte_len = info.data_offsets.1 - info.data_offsets.0;
            map.insert(
                name.clone(),
                TensorLocation {
                    shard_path: planned.shard_path.clone(),
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    file_offset,
                    byte_len,
                },
            );
        }
    }
    Ok(map)
}

fn is_float_certifiable_dtype(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32)
}

#[derive(Clone)]
enum LogicalMatrixSpec<'a> {
    Float {
        weight: &'a TensorLocation,
        rows: usize,
        cols: usize,
    },
    Nvfp4 {
        weight: &'a TensorLocation,
        scale: &'a TensorLocation,
        scale2: &'a TensorLocation,
        rows: usize,
        cols: usize,
    },
    Mxfp8 {
        weight: &'a TensorLocation,
        scale_inv: &'a TensorLocation,
        rows: usize,
        cols: usize,
    },
}

impl LogicalMatrixSpec<'_> {
    fn shape(&self) -> (usize, usize) {
        match *self {
            Self::Float { rows, cols, .. }
            | Self::Nvfp4 { rows, cols, .. }
            | Self::Mxfp8 { rows, cols, .. } => (rows, cols),
        }
    }

    fn dtype_label(&self) -> Result<&'static str> {
        match self {
            Self::Float { weight, .. } => canonical_dtype_name(weight.dtype),
            Self::Nvfp4 { .. } => Ok("NVFP4"),
            Self::Mxfp8 { .. } => Ok("MXFP8"),
        }
    }
}

fn discover_logical_2d_matrices(
    index: &BTreeMap<String, TensorLocation>,
) -> (BTreeMap<String, LogicalMatrixSpec<'_>>, BTreeSet<String>) {
    let mut matrices = BTreeMap::new();
    let mut companions = BTreeSet::new();

    // Pass 1: Detect packed quantized logical 2D weight matrices (ModelOpt NVFP4 and MXFP8)
    // and mark their companion scale tensors so they are never treated as standalone matrices.
    for (name, loc) in index {
        let Some(prefix) = name.strip_suffix(".weight") else {
            continue;
        };
        if loc.shape.len() != 2 || loc.shape[0] == 0 || loc.shape[1] == 0 {
            continue;
        }

        // ModelOpt NVFP4: weight (U8 [N, K/2]) + weight_scale (F8_E4M3 [N, K/16]) + weight_scale_2 (F32 [] or [1]).
        if loc.dtype == Dtype::U8 && loc.shape[1].is_multiple_of(8) {
            let scale_name = format!("{prefix}.weight_scale");
            let scale2_name = format!("{prefix}.weight_scale_2");
            if let (Some(scale), Some(scale2), Some(cols)) = (
                index.get(&scale_name),
                index.get(&scale2_name),
                loc.shape[1].checked_mul(2),
            ) && scale.dtype == Dtype::F8_E4M3
                && scale.shape == [loc.shape[0], loc.shape[1] / 8]
                && scale2.dtype == Dtype::F32
                && (scale2.shape.is_empty() || scale2.shape == [1])
            {
                matrices.insert(
                    name.clone(),
                    LogicalMatrixSpec::Nvfp4 {
                        weight: loc,
                        scale,
                        scale2,
                        rows: loc.shape[0],
                        cols,
                    },
                );
                companions.insert(scale_name);
                companions.insert(scale2_name);
                continue;
            }
        }

        // MXFP8: weight (F8_E4M3 [N, K]) + weight_scale_inv (U8|F8_E8M0 [N, K/32]).
        if loc.dtype == Dtype::F8_E4M3 && loc.shape[1].is_multiple_of(32) {
            let scale_inv_name = format!("{prefix}.weight_scale_inv");
            if let Some(scale_inv) = index.get(&scale_inv_name)
                && matches!(scale_inv.dtype, Dtype::U8 | Dtype::F8_E8M0)
                && scale_inv.shape == [loc.shape[0], loc.shape[1] / 32]
            {
                matrices.insert(
                    name.clone(),
                    LogicalMatrixSpec::Mxfp8 {
                        weight: loc,
                        scale_inv,
                        rows: loc.shape[0],
                        cols: loc.shape[1],
                    },
                );
                companions.insert(scale_inv_name);
            }
        }
    }

    // Pass 2: Register dense floating-point 2D matrices (BF16/F16/F32) not already claimed.
    for (name, loc) in index {
        if matrices.contains_key(name) || companions.contains(name) {
            continue;
        }
        if is_float_certifiable_dtype(loc.dtype)
            && loc.shape.len() == 2
            && loc.shape[0] > 0
            && loc.shape[1] > 0
        {
            matrices.insert(
                name.clone(),
                LogicalMatrixSpec::Float {
                    weight: loc,
                    rows: loc.shape[0],
                    cols: loc.shape[1],
                },
            );
        }
    }

    (matrices, companions)
}

fn read_raw_tensor_bytes(loc: &TensorLocation) -> Result<Vec<u8>> {
    let mut file = File::open(&loc.shard_path)
        .with_context(|| format!("opening shard {}", loc.shard_path.display()))?;
    file.seek(SeekFrom::Start(loc.file_offset))?;
    let mut raw = vec![0u8; loc.byte_len];
    file.read_exact(&mut raw)?;
    evict_page_cache(&file);
    Ok(raw)
}

fn tensor_locations_bytes_equal(a: &TensorLocation, b: &TensorLocation) -> Result<bool> {
    if a.byte_len != b.byte_len || a.dtype != b.dtype || a.shape != b.shape {
        return Ok(false);
    }
    if a.shard_path == b.shard_path && a.file_offset == b.file_offset {
        return Ok(true);
    }
    let mut fa = File::open(&a.shard_path)
        .with_context(|| format!("opening shard {}", a.shard_path.display()))?;
    let mut fb = File::open(&b.shard_path)
        .with_context(|| format!("opening shard {}", b.shard_path.display()))?;
    fa.seek(SeekFrom::Start(a.file_offset))?;
    fb.seek(SeekFrom::Start(b.file_offset))?;

    const CMP_CHUNK: usize = 64 * 1024;
    let mut buf_a = vec![0u8; a.byte_len.min(CMP_CHUNK)];
    let mut buf_b = vec![0u8; a.byte_len.min(CMP_CHUNK)];
    let mut remaining = a.byte_len;
    while remaining > 0 {
        let take = remaining.min(buf_a.len());
        fa.read_exact(&mut buf_a[..take])?;
        fb.read_exact(&mut buf_b[..take])?;
        if buf_a[..take] != buf_b[..take] {
            return Ok(false);
        }
        remaining -= take;
    }
    Ok(true)
}

fn logical_matrices_bytes_equal(
    cand: &LogicalMatrixSpec<'_>,
    reference: &LogicalMatrixSpec<'_>,
) -> Result<bool> {
    match (cand, reference) {
        (
            LogicalMatrixSpec::Float { weight: cw, .. },
            LogicalMatrixSpec::Float { weight: rw, .. },
        ) => tensor_locations_bytes_equal(cw, rw),
        (
            LogicalMatrixSpec::Nvfp4 {
                weight: cw,
                scale: cs,
                scale2: cs2,
                ..
            },
            LogicalMatrixSpec::Nvfp4 {
                weight: rw,
                scale: rs,
                scale2: rs2,
                ..
            },
        ) => Ok(tensor_locations_bytes_equal(cs2, rs2)?
            && tensor_locations_bytes_equal(cs, rs)?
            && tensor_locations_bytes_equal(cw, rw)?),
        (
            LogicalMatrixSpec::Mxfp8 {
                weight: cw,
                scale_inv: cs,
                ..
            },
            LogicalMatrixSpec::Mxfp8 {
                weight: rw,
                scale_inv: rs,
                ..
            },
        ) => Ok(tensor_locations_bytes_equal(cs, rs)? && tensor_locations_bytes_equal(cw, rw)?),
        _ => Ok(false),
    }
}

fn read_logical_matrix_as_f64(spec: &LogicalMatrixSpec<'_>, tensor_name: &str) -> Result<Vec<f64>> {
    match *spec {
        LogicalMatrixSpec::Float { weight, .. } => read_float_tensor_as_f64(weight, tensor_name),
        LogicalMatrixSpec::Nvfp4 {
            weight,
            scale,
            scale2,
            rows,
            cols,
        } => {
            let s2_raw = read_raw_tensor_bytes(scale2)?;
            ensure!(
                s2_raw.len() == 4,
                "NVFP4 `{tensor_name}` weight_scale_2 expected 4 bytes, got {}",
                s2_raw.len()
            );
            let s2 = f32::from_le_bytes([s2_raw[0], s2_raw[1], s2_raw[2], s2_raw[3]]);
            let packed = read_raw_tensor_bytes(weight)?;
            let block_scales = read_raw_tensor_bytes(scale)?;
            dequantize_nvfp4_to_f64(&packed, &block_scales, s2, rows, cols)
                .with_context(|| format!("NVFP4 dequantization failed for `{tensor_name}`"))
        }
        LogicalMatrixSpec::Mxfp8 {
            weight,
            scale_inv,
            rows,
            cols,
        } => {
            let weights_e4m3 = read_raw_tensor_bytes(weight)?;
            let scales_e8m0 = read_raw_tensor_bytes(scale_inv)?;
            dequantize_mxfp8_to_f64(&weights_e4m3, &scales_e8m0, rows, cols)
                .with_context(|| format!("MXFP8 dequantization failed for `{tensor_name}`"))
        }
    }
}

fn read_float_tensor_as_f64(loc: &TensorLocation, tensor_name: &str) -> Result<Vec<f64>> {
    let raw = read_raw_tensor_bytes(loc)?;
    let out = match loc.dtype {
        Dtype::BF16 => {
            ensure!(raw.len().is_multiple_of(2), "odd BF16 length");
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for pair in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                let v = f64::from(f32::from_bits(u32::from(bits) << 16));
                ensure!(
                    v.is_finite(),
                    "non-finite BF16 value in tensor `{tensor_name}` during W2 certification"
                );
                vals.push(v);
            }
            vals
        }
        Dtype::F16 => {
            ensure!(raw.len().is_multiple_of(2), "odd F16 length");
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for pair in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                let v = f64::from(half::f16::from_bits(bits).to_f32());
                ensure!(
                    v.is_finite(),
                    "non-finite F16 value in tensor `{tensor_name}` during W2 certification"
                );
                vals.push(v);
            }
            vals
        }
        Dtype::F32 => {
            ensure!(raw.len().is_multiple_of(4), "unaligned F32 length");
            let mut vals = Vec::with_capacity(raw.len() / 4);
            for quad in raw.chunks_exact(4) {
                let v = f64::from(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
                ensure!(
                    v.is_finite(),
                    "non-finite F32 value in tensor `{tensor_name}` during W2 certification"
                );
                vals.push(v);
            }
            vals
        }
        other => bail!("tensor `{tensor_name}` dtype {other:?} is not BF16/F16/F32"),
    };
    Ok(out)
}

fn certify_checkpoint_drift(
    model_dir: &Path,
    reference_dir: &Path,
    deflate_rank: usize,
) -> Result<CheckpointDriftReport> {
    let cand_index = index_checkpoint_tensors(model_dir)?;
    let ref_index = index_checkpoint_tensors(reference_dir)?;
    let (cand_matrices, cand_companions) = discover_logical_2d_matrices(&cand_index);
    let (ref_matrices, _) = discover_logical_2d_matrices(&ref_index);

    let mut tensors = Vec::new();
    let mut tensors_skipped = 0usize;
    let mut max_weyl = 0.0_f64;
    let mut max_schur = 0.0_f64;
    let mut max_frob = 0.0_f64;
    let mut max_rel_frob = 0.0_f64;
    let mut max_abs = 0.0_f64;

    for name in cand_index.keys() {
        if cand_companions.contains(name) {
            continue;
        }
        let (Some(cand_spec), Some(ref_spec)) = (cand_matrices.get(name), ref_matrices.get(name))
        else {
            tensors_skipped += 1;
            continue;
        };
        let (rows, cols) = cand_spec.shape();
        if (rows, cols) != ref_spec.shape() {
            tensors_skipped += 1;
            continue;
        }

        // Smart byte-identical fast-path: skip dequantization and SVD completely when raw bytes match.
        let bounds = if logical_matrices_bytes_equal(cand_spec, ref_spec)? {
            CertifiedDriftBounds {
                frobenius_upper: 0.0,
                schur_spectral_upper: 0.0,
                weyl_spectral_upper: 0.0,
                max_abs_error: 0.0,
                relative_frobenius_upper: 0.0,
            }
        } else {
            let ref_vals = read_logical_matrix_as_f64(ref_spec, name)?;
            let cand_vals = read_logical_matrix_as_f64(cand_spec, name)?;
            certify_matrix_drift_f64(&ref_vals, &cand_vals, rows, cols, deflate_rank)
                .with_context(|| format!("Tier W2 drift certification failed for `{name}`"))?
        };

        max_weyl = max_weyl.max(bounds.weyl_spectral_upper);
        max_schur = max_schur.max(bounds.schur_spectral_upper);
        max_frob = max_frob.max(bounds.frobenius_upper);
        if bounds.relative_frobenius_upper.is_finite() {
            max_rel_frob = max_rel_frob.max(bounds.relative_frobenius_upper);
        }
        max_abs = max_abs.max(bounds.max_abs_error);

        tensors.push(TensorDriftAttestation {
            tensor_name: name.clone(),
            rows,
            cols,
            reference_dtype: ref_spec.dtype_label()?.to_owned(),
            candidate_dtype: cand_spec.dtype_label()?.to_owned(),
            bounds,
        });
    }

    Ok(CheckpointDriftReport {
        deflate_rank,
        tensors_compared: tensors.len(),
        tensors_skipped,
        max_weyl_spectral_upper: max_weyl,
        max_schur_spectral_upper: max_schur,
        max_frobenius_upper: max_frob,
        max_relative_frobenius_upper: max_rel_frob,
        max_abs_error: max_abs,
        tensors,
    })
}

// ──────────────────────────────────────────────────────────────────────────────
// CEGIS EYM Low-Rank Sidecar Extraction
// ──────────────────────────────────────────────────────────────────────────────

/// Extract a BF16 CEGIS Eckart-Young-Mirsky low-rank repair sidecar `.safetensors`
/// comparing `target_dir` against `reference_dir` across all matching logical 2D weight
/// matrices (`NVFP4`, `MXFP8`, `BF16`, `F16`, `F32`).
///
/// Byte-identical modules are skipped instantaneously without dequantization or SVD.
/// Every drifted module with `relative_frobenius_upper >= opts.min_rel_frob` emits
/// `<prefix>.eym_u` (`[N, R]`, `BF16`) and `<prefix>.eym_vt` (`[R, K]`, `BF16`), plus
/// `__metadata__` recording schema `"flux.eym_sidecar.v1"`, rank, mode, module count,
/// raw vs repaired spectral upper bounds, and mean `sv1/sv2` spectral gap.
///
/// # Errors
/// Fails closed on invalid options, unreadable/malformed checkpoints, non-finite weights,
/// or filesystem write failures.
pub fn extract_eym_sidecar(
    reference_dir: &Path,
    target_dir: &Path,
    output_safetensors: &Path,
    opts: &EymExtractOptions,
) -> Result<EymSidecarReport> {
    ensure!(opts.rank > 0, "EYM extraction rank must be >= 1");
    ensure!(
        opts.min_rel_frob.is_finite() && opts.min_rel_frob >= 0.0,
        "min_rel_frob must be finite and >= 0"
    );

    let ref_index = index_checkpoint_tensors(reference_dir)?;
    let target_index = index_checkpoint_tensors(target_dir)?;
    let (ref_matrices, _) = discover_logical_2d_matrices(&ref_index);
    let (target_matrices, target_companions) = discover_logical_2d_matrices(&target_index);

    let mut modules = Vec::new();
    let mut sidecar_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut modules_unchanged = 0usize;
    let mut modules_below_threshold = 0usize;
    let mut modules_skipped = 0usize;

    for name in target_index.keys() {
        if target_companions.contains(name) {
            continue;
        }
        let (Some(target_spec), Some(ref_spec)) =
            (target_matrices.get(name), ref_matrices.get(name))
        else {
            modules_skipped += 1;
            continue;
        };
        let (rows, cols) = target_spec.shape();
        if (rows, cols) != ref_spec.shape() {
            modules_skipped += 1;
            continue;
        }
        if let Some(cap) = opts.max_modules
            && modules.len() >= cap
        {
            modules_skipped += 1;
            continue;
        }

        // Byte-identical fast-path: skip untouched modules instantaneously.
        if logical_matrices_bytes_equal(target_spec, ref_spec)? {
            modules_unchanged += 1;
            continue;
        }

        let ref_vals = read_logical_matrix_as_f64(ref_spec, name)?;
        let target_vals = read_logical_matrix_as_f64(target_spec, name)?;
        let (raw_frob_up, rel_frob_up, max_abs, best_row, raw_schur_up) =
            quick_diff_stats_f64(&ref_vals, &target_vals, rows, cols)?;
        if max_abs == 0.0 {
            modules_unchanged += 1;
            continue;
        }
        if rel_frob_up < opts.min_rel_frob {
            modules_below_threshold += 1;
            continue;
        }

        let eff_rank = opts.rank.min(rows).min(cols);
        let diff_view = MatrixDiffView {
            reference: &ref_vals,
            target: &target_vals,
            rows,
            cols,
        };
        let raw_stats = RawDiffStats {
            frobenius_upper: raw_frob_up,
            schur_upper: raw_schur_up,
            max_abs_error: max_abs,
            best_row,
        };
        let extracted =
            extract_cegis_eym_module_f64(&diff_view, eff_rank, opts.orthogonal_project, &raw_stats)
                .with_context(|| format!("CEGIS EYM spike extraction failed for `{name}`"))?;

        let prefix = name.strip_suffix(".weight").unwrap_or(name).to_owned();
        sidecar_tensors.push((
            format!("{prefix}.eym_u"),
            vec![rows, eff_rank],
            extracted.u_bf16_bytes,
        ));
        sidecar_tensors.push((
            format!("{prefix}.eym_vt"),
            vec![eff_rank, cols],
            extracted.vt_bf16_bytes,
        ));

        modules.push(EymModuleReport {
            module_prefix: prefix,
            rows,
            cols,
            rank: eff_rank,
            raw_spectral_upper: extracted.raw_spectral_upper,
            raw_frobenius_upper: extracted.raw_frobenius_upper,
            relative_frobenius_upper: rel_frob_up,
            spectral_gap_ratio: extracted.spectral_gap_ratio,
            repaired_spectral_upper: extracted.repaired_spectral_upper,
            repaired_frobenius_upper: extracted.repaired_frobenius_upper,
            bf16_repaired_spectral_upper: extracted.bf16_repaired_spectral_upper,
            bf16_repaired_frobenius_upper: extracted.bf16_repaired_frobenius_upper,
            orthogonal_complement_leak_upper: extracted.orthogonal_complement_leak_upper,
        });
    }

    // Aggregate summary statistics.
    let count = modules.len();
    let count_f = count as f64;
    let max_raw_spec = modules
        .iter()
        .map(|m| m.raw_spectral_upper)
        .fold(0.0_f64, f64::max);
    let mean_raw_spec = if count > 0 {
        modules.iter().map(|m| m.raw_spectral_upper).sum::<f64>() / count_f
    } else {
        0.0
    };
    let max_rep_spec = modules
        .iter()
        .map(|m| m.repaired_spectral_upper)
        .fold(0.0_f64, f64::max);
    let mean_rep_spec = if count > 0 {
        modules
            .iter()
            .map(|m| m.repaired_spectral_upper)
            .sum::<f64>()
            / count_f
    } else {
        0.0
    };
    let max_bf16_rep_spec = modules
        .iter()
        .map(|m| m.bf16_repaired_spectral_upper)
        .fold(0.0_f64, f64::max);
    let mean_bf16_rep_spec = if count > 0 {
        modules
            .iter()
            .map(|m| m.bf16_repaired_spectral_upper)
            .sum::<f64>()
            / count_f
    } else {
        0.0
    };
    let mean_raw_frob = if count > 0 {
        modules.iter().map(|m| m.raw_frobenius_upper).sum::<f64>() / count_f
    } else {
        0.0
    };
    let mean_bf16_rep_frob = if count > 0 {
        modules
            .iter()
            .map(|m| m.bf16_repaired_frobenius_upper)
            .sum::<f64>()
            / count_f
    } else {
        0.0
    };
    let mut gap_sum = 0.0_f64;
    let mut gap_count = 0usize;
    for m in &modules {
        if let Some(g) = m.spectral_gap_ratio {
            gap_sum += g;
            gap_count += 1;
        }
    }
    let mean_spectral_gap_ratio = (gap_count > 0).then(|| gap_sum / gap_count as f64);
    let max_orthogonal_complement_leak_upper = if opts.orthogonal_project && count > 0 {
        modules
            .iter()
            .filter_map(|m| m.orthogonal_complement_leak_upper)
            .reduce(f64::max)
    } else {
        None
    };

    // Build __metadata__ and write valid .safetensors sidecar.
    let mut meta = BTreeMap::new();
    meta.insert("schema".to_owned(), EYM_SIDECAR_SCHEMA.to_owned());
    meta.insert("rank".to_owned(), opts.rank.to_string());
    meta.insert(
        "orthogonal_project".to_owned(),
        opts.orthogonal_project.to_string(),
    );
    meta.insert("module_count".to_owned(), count.to_string());
    meta.insert(
        "max_raw_spectral_upper".to_owned(),
        format!("{max_raw_spec:.8e}"),
    );
    meta.insert(
        "mean_raw_spectral_upper".to_owned(),
        format!("{mean_raw_spec:.8e}"),
    );
    meta.insert(
        "max_repaired_spectral_upper".to_owned(),
        format!("{max_rep_spec:.8e}"),
    );
    meta.insert(
        "mean_repaired_spectral_upper".to_owned(),
        format!("{mean_rep_spec:.8e}"),
    );
    meta.insert(
        "max_bf16_repaired_spectral_upper".to_owned(),
        format!("{max_bf16_rep_spec:.8e}"),
    );
    meta.insert(
        "mean_bf16_repaired_spectral_upper".to_owned(),
        format!("{mean_bf16_rep_spec:.8e}"),
    );
    if let Some(gap) = mean_spectral_gap_ratio {
        meta.insert("mean_spectral_gap_ratio".to_owned(), format!("{gap:.6}"));
    }
    if let Some(leak) = max_orthogonal_complement_leak_upper {
        meta.insert(
            "max_orthogonal_complement_leak_upper".to_owned(),
            format!("{leak:.8e}"),
        );
    }

    let output_bytes = write_bf16_safetensors(output_safetensors, &meta, &sidecar_tensors)?;

    Ok(EymSidecarReport {
        schema: EYM_SIDECAR_SCHEMA.to_owned(),
        output_path: output_safetensors.display().to_string(),
        output_bytes,
        rank: opts.rank,
        orthogonal_project: opts.orthogonal_project,
        min_rel_frob: opts.min_rel_frob,
        modules_extracted: count,
        modules_unchanged,
        modules_below_threshold,
        modules_skipped,
        max_raw_spectral_upper: max_raw_spec,
        mean_raw_spectral_upper: mean_raw_spec,
        max_repaired_spectral_upper: max_rep_spec,
        mean_repaired_spectral_upper: mean_rep_spec,
        max_bf16_repaired_spectral_upper: max_bf16_rep_spec,
        mean_bf16_repaired_spectral_upper: mean_bf16_rep_spec,
        mean_raw_frobenius_upper: mean_raw_frob,
        mean_bf16_repaired_frobenius_upper: mean_bf16_rep_frob,
        mean_spectral_gap_ratio,
        max_orthogonal_complement_leak_upper,
        modules,
    })
}

fn write_bf16_safetensors(
    output_path: &Path,
    metadata: &BTreeMap<String, String>,
    tensors: &[(String, Vec<usize>, Vec<u8>)],
) -> Result<u64> {
    use std::io::Write as _;

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory for sidecar {}",
                output_path.display()
            )
        })?;
    }

    let mut header = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    for (k, v) in metadata {
        meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    header.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(meta_obj),
    );

    let mut offset = 0usize;
    for (name, shape, raw) in tensors {
        let end = offset
            .checked_add(raw.len())
            .context("sidecar payload length overflows usize")?;
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, end]
            }),
        );
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .context("failed to serialize sidecar safetensors header")?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let file = File::create(output_path)
        .with_context(|| format!("failed to create sidecar file {}", output_path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    let header_len_u64 = u64::try_from(header_bytes.len()).context("header len overflow")?;
    writer.write_all(&header_len_u64.to_le_bytes())?;
    writer.write_all(&header_bytes)?;
    for (_, _, raw) in tensors {
        writer.write_all(raw)?;
    }
    writer.flush()?;

    let total_bytes = 8u64
        .checked_add(header_len_u64)
        .and_then(|v| v.checked_add(u64::try_from(offset).ok()?))
        .context("sidecar total byte count overflows u64")?;
    Ok(total_bytes)
}

// ── Self-contained directed-rounding W2 primitives (mirrors `atlas_quant::weight_cert`) ──

#[inline]
fn add_up(a: f64, b: f64) -> Result<f64> {
    ensure!(a.is_finite() && b.is_finite(), "non-finite input in add_up");
    if a == 0.0 {
        return Ok(if b == 0.0 { 0.0 } else { b });
    }
    if b == 0.0 {
        return Ok(a);
    }
    if a == -b {
        return Ok(0.0);
    }
    let up = (a + b).next_up();
    ensure!(up.is_finite(), "overflow in add_up");
    Ok(up)
}

#[inline]
fn add_down(a: f64, b: f64) -> Result<f64> {
    ensure!(
        a.is_finite() && b.is_finite(),
        "non-finite input in add_down"
    );
    if a == 0.0 {
        return Ok(if b == 0.0 { 0.0 } else { b });
    }
    if b == 0.0 {
        return Ok(a);
    }
    if a == -b {
        return Ok(0.0);
    }
    let dn = (a + b).next_down();
    ensure!(dn.is_finite(), "overflow in add_down");
    Ok(dn)
}

#[inline]
fn mul_up(a: f64, b: f64) -> Result<f64> {
    ensure!(a.is_finite() && b.is_finite(), "non-finite input in mul_up");
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let up = (a * b).next_up();
    ensure!(up.is_finite(), "overflow in mul_up");
    Ok(up)
}

#[inline]
fn mul_down(a: f64, b: f64) -> Result<f64> {
    ensure!(
        a.is_finite() && b.is_finite(),
        "non-finite input in mul_down"
    );
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let dn = (a * b).next_down();
    ensure!(dn.is_finite(), "overflow in mul_down");
    Ok(dn)
}

#[inline]
fn div_up(a: f64, b: f64) -> Result<f64> {
    ensure!(
        a.is_finite() && b.is_finite() && b != 0.0,
        "invalid input in div_up"
    );
    if a == 0.0 {
        return Ok(0.0);
    }
    let up = (a / b).next_up();
    ensure!(up.is_finite(), "overflow in div_up");
    Ok(up)
}

#[inline]
fn sqrt_up(a: f64) -> Result<f64> {
    ensure!(a.is_finite() && a >= 0.0, "invalid input in sqrt_up");
    if a == 0.0 {
        return Ok(0.0);
    }
    let up = a.sqrt().next_up();
    ensure!(up.is_finite(), "overflow in sqrt_up");
    Ok(up)
}

#[inline]
fn sqrt_down(a: f64) -> Result<f64> {
    ensure!(a.is_finite() && a >= 0.0, "invalid input in sqrt_down");
    if a == 0.0 {
        return Ok(0.0);
    }
    Ok(a.sqrt().next_down().max(0.0))
}

#[inline]
fn abs_diff_up(a: f64, b: f64) -> Result<f64> {
    ensure!(
        a.is_finite() && b.is_finite(),
        "non-finite input in abs_diff_up"
    );
    if a == b {
        return Ok(0.0);
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    add_up(hi, -lo)
}

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    const ZERO: Self = Self { lo: 0.0, hi: 0.0 };
    const ONE: Self = Self { lo: 1.0, hi: 1.0 };

    #[inline]
    fn sub_points(a: f64, b: f64) -> Result<Self> {
        Ok(Self {
            lo: add_down(a, -b)?,
            hi: add_up(a, -b)?,
        })
    }

    #[inline]
    fn mul_points(a: f64, b: f64) -> Result<Self> {
        Ok(Self {
            lo: mul_down(a, b)?,
            hi: mul_up(a, b)?,
        })
    }

    #[inline]
    fn add(self, rhs: Self) -> Result<Self> {
        Ok(Self {
            lo: add_down(self.lo, rhs.lo)?,
            hi: add_up(self.hi, rhs.hi)?,
        })
    }

    #[inline]
    fn sub(self, rhs: Self) -> Result<Self> {
        Ok(Self {
            lo: add_down(self.lo, -rhs.hi)?,
            hi: add_up(self.hi, -rhs.lo)?,
        })
    }

    #[inline]
    fn mul_point(self, s: f64) -> Result<Self> {
        ensure!(s.is_finite(), "non-finite scalar in Interval::mul_point");
        if s == 0.0 {
            return Ok(Self::ZERO);
        }
        if s > 0.0 {
            Ok(Self {
                lo: mul_down(self.lo, s)?,
                hi: mul_up(self.hi, s)?,
            })
        } else {
            Ok(Self {
                lo: mul_down(self.hi, s)?,
                hi: mul_up(self.lo, s)?,
            })
        }
    }

    #[inline]
    fn abs_upper(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

fn certify_matrix_drift_f64(
    reference: &[f64],
    quantized: &[f64],
    rows: usize,
    cols: usize,
    deflate_rank: usize,
) -> Result<CertifiedDriftBounds> {
    let total = rows
        .checked_mul(cols)
        .context("W2 matrix dimensions overflow usize")?;
    ensure!(
        rows > 0 && cols > 0 && reference.len() == total && quantized.len() == total,
        "W2 shape mismatch: expected {rows}x{cols} ({total}), got ref={} quant={}",
        reference.len(),
        quantized.len()
    );

    let (frobenius_upper, relative_frobenius_upper, max_abs_error, best_row, schur_spectral_upper) =
        quick_diff_stats_f64(reference, quantized, rows, cols)?;

    let base_spectral_upper = frobenius_upper.min(schur_spectral_upper);
    let max_rank = deflate_rank.min(rows).min(cols);
    let weyl_spectral_upper = if max_rank == 0 || max_abs_error == 0.0 {
        base_spectral_upper
    } else {
        match certified_weyl_deflation_upper_f64(
            reference,
            quantized,
            rows,
            cols,
            max_rank,
            max_abs_error,
            best_row,
        )? {
            Some(weyl_raw) => base_spectral_upper.min(weyl_raw),
            None => base_spectral_upper,
        }
    };

    Ok(CertifiedDriftBounds {
        frobenius_upper,
        schur_spectral_upper,
        weyl_spectral_upper,
        max_abs_error,
        relative_frobenius_upper,
    })
}

fn quick_diff_stats_f64(
    reference: &[f64],
    target: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(f64, f64, f64, usize, f64)> {
    let mut frob_sq_up = 0.0_f64;
    let mut ref_sq_dn = 0.0_f64;
    let mut max_abs_error = 0.0_f64;
    let mut row_l1_up = vec![0.0_f64; rows];
    let mut col_l1_up = vec![0.0_f64; cols];
    let mut best_row = 0usize;
    let mut best_row_l1 = 0.0_f64;

    for (i, row_l1) in row_l1_up.iter_mut().enumerate() {
        let row_offset = i * cols;
        let mut r_sum = 0.0_f64;
        for (k, col_l1) in col_l1_up.iter_mut().enumerate() {
            let idx = row_offset + k;
            let r_val = reference[idx];
            let t_val = target[idx];
            ensure!(
                r_val.is_finite() && t_val.is_finite(),
                "non-finite weight encountered in W2 certification"
            );

            let ref_sq = mul_down(r_val, r_val)?.max(0.0);
            ref_sq_dn = add_down(ref_sq_dn, ref_sq)?.max(0.0);

            let e_up = abs_diff_up(t_val, r_val)?;
            max_abs_error = max_abs_error.max(e_up);
            frob_sq_up = add_up(frob_sq_up, mul_up(e_up, e_up)?)?;
            r_sum = add_up(r_sum, e_up)?;
            *col_l1 = add_up(*col_l1, e_up)?;
        }
        *row_l1 = r_sum;
        if r_sum > best_row_l1 {
            best_row_l1 = r_sum;
            best_row = i;
        }
    }

    let frobenius_upper = sqrt_up(frob_sq_up)?;
    let inf_norm_up = row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let one_norm_up = col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let schur_spectral_upper = sqrt_up(mul_up(one_norm_up, inf_norm_up)?)?;

    let relative_frobenius_upper = if frobenius_upper == 0.0 {
        0.0
    } else {
        let ref_frob_dn = sqrt_down(ref_sq_dn)?;
        if ref_frob_dn > 0.0 {
            div_up(frobenius_upper, ref_frob_dn)?
        } else {
            f64::INFINITY
        }
    };

    Ok((
        frobenius_upper,
        relative_frobenius_upper,
        max_abs_error,
        best_row,
        schur_spectral_upper,
    ))
}

fn certified_factor_spectral_upper(cols: &[Vec<f64>], dim_rows: usize) -> Result<f64> {
    let rank = cols.len();
    let mut gram_err_sq_up = 0.0_f64;
    let mut single_col_sq_up = 0.0_f64;

    for (a, col_a) in cols.iter().enumerate() {
        for (b, col_b) in cols.iter().enumerate().skip(a) {
            let mut acc = Interval::ZERO;
            for (&va, &vb) in col_a.iter().zip(col_b.iter()).take(dim_rows) {
                acc = acc.add(Interval::mul_points(va, vb)?)?;
            }
            if rank == 1 && a == 0 && b == 0 {
                single_col_sq_up = acc.hi.max(0.0);
            }
            if a == b {
                acc = acc.sub(Interval::ONE)?;
            }
            let mag = acc.abs_upper();
            let sq = mul_up(mag, mag)?;
            let contrib = if a == b { sq } else { add_up(sq, sq)? };
            gram_err_sq_up = add_up(gram_err_sq_up, contrib)?;
        }
    }

    let delta_frob_up = sqrt_up(gram_err_sq_up)?;
    let gram_bound = sqrt_up(add_up(1.0, delta_frob_up)?)?;
    if rank == 1 {
        Ok(gram_bound.min(sqrt_up(single_col_sq_up)?))
    } else {
        Ok(gram_bound)
    }
}

struct MatrixDiffView<'a> {
    reference: &'a [f64],
    target: &'a [f64],
    rows: usize,
    cols: usize,
}

struct PowerIterConfig {
    max_rank: usize,
    scale: f64,
    best_row: usize,
    max_iters: usize,
    rel_tol: f64,
}

struct RawDiffStats {
    frobenius_upper: f64,
    schur_upper: f64,
    max_abs_error: f64,
    best_row: usize,
}

struct ExtractedTriplets {
    u_cols: Vec<Vec<f64>>,
    v_cols: Vec<Vec<f64>>,
    sigmas: Vec<f64>,
}

fn extract_diff_triplets_f64(
    diff: &MatrixDiffView<'_>,
    cfg: &PowerIterConfig,
) -> ExtractedTriplets {
    let reference = diff.reference;
    let target = diff.target;
    let rows = diff.rows;
    let cols = diff.cols;
    let max_rank = cfg.max_rank;
    let scale = cfg.scale;
    let best_row = cfg.best_row;
    let max_iters = cfg.max_iters;
    let rel_tol = cfg.rel_tol;
    let inv_scale = 1.0 / scale;
    if !inv_scale.is_finite() || inv_scale <= 0.0 || max_rank == 0 {
        return ExtractedTriplets {
            u_cols: Vec::new(),
            v_cols: Vec::new(),
            sigmas: Vec::new(),
        };
    }

    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
    let mut sigmas_scaled: Vec<f64> = Vec::with_capacity(max_rank);
    let mut sigmas: Vec<f64> = Vec::with_capacity(max_rank);

    let mut u_buf = vec![0.0_f64; rows];
    let mut v_buf = vec![0.0_f64; cols];

    for comp in 0..max_rank {
        if comp == 0 {
            let row_start = best_row * cols;
            for k in 0..cols {
                let e = (target[row_start + k] - reference[row_start + k]) * inv_scale;
                v_buf[k] = e + 1e-3 * deterministic_seed(comp, k);
            }
        } else {
            for (k, slot) in v_buf.iter_mut().enumerate() {
                *slot = deterministic_seed(comp, k);
            }
        }
        orthogonalize_twice(&mut v_buf, &v_cols);
        if !normalize_in_place(&mut v_buf) {
            break;
        }

        let mut prev_sigma = 0.0_f64;
        let mut converged_sigma = 0.0_f64;

        for iter in 0..max_iters {
            for (i, u_slot) in u_buf.iter_mut().enumerate() {
                let row_start = i * cols;
                let mut acc = 0.0_f64;
                for (k, &vk) in v_buf.iter().enumerate() {
                    let e = (target[row_start + k] - reference[row_start + k]) * inv_scale;
                    acc += e * vk;
                }
                *u_slot = acc;
            }
            for t in 0..u_cols.len() {
                let dot: f64 = v_cols[t].iter().zip(&v_buf).map(|(&a, &b)| a * b).sum();
                let coeff = sigmas_scaled[t] * dot;
                for (u_slot, &ut) in u_buf.iter_mut().zip(&u_cols[t]) {
                    *u_slot -= coeff * ut;
                }
            }
            orthogonalize_twice(&mut u_buf, &u_cols);
            let u_norm = vec_l2_norm(&u_buf);
            if !u_norm.is_finite() || u_norm <= 1e-15 {
                converged_sigma = 0.0;
                break;
            }
            let inv_u = 1.0 / u_norm;
            for slot in &mut u_buf {
                *slot *= inv_u;
            }

            v_buf.fill(0.0);
            for (i, &ui) in u_buf.iter().enumerate() {
                if ui == 0.0 {
                    continue;
                }
                let row_start = i * cols;
                let ui_scaled = ui * inv_scale;
                for (k, v_slot) in v_buf.iter_mut().enumerate() {
                    *v_slot += (target[row_start + k] - reference[row_start + k]) * ui_scaled;
                }
            }
            for t in 0..u_cols.len() {
                let dot: f64 = u_cols[t].iter().zip(&u_buf).map(|(&a, &b)| a * b).sum();
                let coeff = sigmas_scaled[t] * dot;
                for (v_slot, &vt) in v_buf.iter_mut().zip(&v_cols[t]) {
                    *v_slot -= coeff * vt;
                }
            }
            orthogonalize_twice(&mut v_buf, &v_cols);
            let v_norm = vec_l2_norm(&v_buf);
            if !v_norm.is_finite() || v_norm <= 1e-15 {
                converged_sigma = 0.0;
                break;
            }
            let inv_v = 1.0 / v_norm;
            for slot in &mut v_buf {
                *slot *= inv_v;
            }
            converged_sigma = v_norm;

            if iter >= 1 && (converged_sigma - prev_sigma).abs() <= rel_tol * converged_sigma {
                break;
            }
            prev_sigma = converged_sigma;
        }

        let true_sigma = converged_sigma * scale;
        if !true_sigma.is_finite() || converged_sigma <= 1e-15 {
            break;
        }
        sigmas_scaled.push(converged_sigma);
        sigmas.push(true_sigma);
        u_cols.push(u_buf.clone());
        v_cols.push(v_buf.clone());
    }

    ExtractedTriplets {
        u_cols,
        v_cols,
        sigmas,
    }
}

fn certified_weyl_deflation_upper_f64(
    reference: &[f64],
    quantized: &[f64],
    rows: usize,
    cols: usize,
    max_rank: usize,
    scale: f64,
    best_row: usize,
) -> Result<Option<f64>> {
    let diff = MatrixDiffView {
        reference,
        target: quantized,
        rows,
        cols,
    };
    let cfg = PowerIterConfig {
        max_rank,
        scale,
        best_row,
        max_iters: MAX_POWER_ITERS,
        rel_tol: POWER_ITER_REL_TOL,
    };
    let triplets = extract_diff_triplets_f64(&diff, &cfg);
    if triplets.sigmas.is_empty() {
        return Ok(None);
    }

    let u_spec_up = certified_factor_spectral_upper(&triplets.u_cols, rows)?;
    let v_spec_up = certified_factor_spectral_upper(&triplets.v_cols, cols)?;
    let sigma_max = triplets.sigmas.iter().copied().fold(0.0_f64, f64::max);
    let er_spec_up = mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?;

    let mut su_row = vec![Interval::ZERO; triplets.sigmas.len()];
    let mut res_frob_sq_up = 0.0_f64;

    for (i, (ref_row, quant_row)) in reference
        .chunks_exact(cols)
        .zip(quantized.chunks_exact(cols))
        .enumerate()
    {
        for (su_slot, (&sigma_j, u_col)) in su_row
            .iter_mut()
            .zip(triplets.sigmas.iter().zip(&triplets.u_cols))
        {
            *su_slot = Interval::mul_points(sigma_j, u_col[i])?;
        }
        for (k, (&r_val, &q_val)) in ref_row.iter().zip(quant_row).enumerate() {
            let mut res = Interval::sub_points(q_val, r_val)?;
            for (su, v_col) in su_row.iter().zip(&triplets.v_cols) {
                res = res.sub(su.mul_point(v_col[k])?)?;
            }
            let mag = res.abs_upper();
            res_frob_sq_up = add_up(res_frob_sq_up, mul_up(mag, mag)?)?;
        }
    }

    let res_frob_up = sqrt_up(res_frob_sq_up)?;
    Ok(Some(add_up(er_spec_up, res_frob_up)?))
}

struct ExtractedEymModule {
    u_bf16_bytes: Vec<u8>,
    vt_bf16_bytes: Vec<u8>,
    raw_spectral_upper: f64,
    raw_frobenius_upper: f64,
    spectral_gap_ratio: Option<f64>,
    repaired_spectral_upper: f64,
    repaired_frobenius_upper: f64,
    bf16_repaired_spectral_upper: f64,
    bf16_repaired_frobenius_upper: f64,
    orthogonal_complement_leak_upper: Option<f64>,
}

fn extract_cegis_eym_module_f64(
    diff: &MatrixDiffView<'_>,
    rank: usize,
    orthogonal_project: bool,
    raw: &RawDiffStats,
) -> Result<ExtractedEymModule> {
    let reference = diff.reference;
    let target = diff.target;
    let rows = diff.rows;
    let cols = diff.cols;
    let raw_frobenius_upper = raw.frobenius_upper;
    let raw_schur_upper = raw.schur_upper;
    let max_dim_rank = rows.min(cols);
    let extract_count = rank.saturating_add(1).max(2).min(max_dim_rank);
    let cfg = PowerIterConfig {
        max_rank: extract_count,
        scale: raw.max_abs_error,
        best_row: raw.best_row,
        max_iters: CEGIS_MAX_POWER_ITERS,
        rel_tol: CEGIS_POWER_ITER_REL_TOL,
    };
    let triplets = extract_diff_triplets_f64(diff, &cfg);

    let effective_rank = triplets.sigmas.len().min(rank);
    let spectral_gap_ratio = if triplets.sigmas.len() >= 2 && triplets.sigmas[1] > 0.0 {
        let r = triplets.sigmas[0] / triplets.sigmas[1];
        r.is_finite().then_some(r)
    } else {
        None
    };

    let mut u = vec![0.0_f64; rows * rank];
    let mut vt = vec![0.0_f64; rank * cols];
    let mut u_basis_cols: Vec<Vec<f64>> = Vec::with_capacity(effective_rank);

    if orthogonal_project {
        for j in 0..effective_rank {
            let mut col = triplets.u_cols[j].clone();
            orthogonalize_twice(&mut col, &u_basis_cols);
            if !normalize_in_place(&mut col) {
                break;
            }
            u_basis_cols.push(col);
        }
        for (j, col) in u_basis_cols.iter().enumerate() {
            for (i, &val) in col.iter().enumerate() {
                u[i * rank + j] = val;
            }
            let vt_row = &mut vt[j * cols..(j + 1) * cols];
            for (i, &ui) in col.iter().enumerate() {
                if ui == 0.0 {
                    continue;
                }
                let ref_row = &reference[i * cols..(i + 1) * cols];
                for (dst, &rw) in vt_row.iter_mut().zip(ref_row) {
                    *dst -= ui * rw;
                }
            }
        }
    } else {
        for j in 0..effective_rank {
            let s_half = triplets.sigmas[j].max(0.0).sqrt();
            for i in 0..rows {
                u[i * rank + j] = s_half * triplets.u_cols[j][i];
            }
            for k in 0..cols {
                vt[j * cols + k] = s_half * triplets.v_cols[j][k];
            }
        }
    }

    let mut u_bf16_bytes = Vec::with_capacity(u.len() * 2);
    let mut u_bf16_f64 = Vec::with_capacity(u.len());
    for &val in &u {
        let bits = f64_to_bf16_rne(val);
        let decoded = f64::from(f32::from_bits(u32::from(bits) << 16));
        ensure!(decoded.is_finite(), "BF16 overflow in EYM U factor");
        u_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        u_bf16_f64.push(decoded);
    }

    let mut vt_bf16_bytes = Vec::with_capacity(vt.len() * 2);
    let mut vt_bf16_f64 = Vec::with_capacity(vt.len());
    for &val in &vt {
        let bits = f64_to_bf16_rne(val);
        let decoded = f64::from(f32::from_bits(u32::from(bits) << 16));
        ensure!(decoded.is_finite(), "BF16 overflow in EYM Vt factor");
        vt_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        vt_bf16_f64.push(decoded);
    }

    let raw_er_spec_up = if !triplets.sigmas.is_empty() {
        let u_spec_up = certified_factor_spectral_upper(&triplets.u_cols, rows)?;
        let v_spec_up = certified_factor_spectral_upper(&triplets.v_cols, cols)?;
        let sigma_max = triplets.sigmas.iter().copied().fold(0.0_f64, f64::max);
        Some(mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?)
    } else {
        None
    };

    let next_idx = (triplets.sigmas.len() > effective_rank).then_some(effective_rank);
    let next_er_spec_up = if let Some(idx) = next_idx {
        let u_spec =
            certified_factor_spectral_upper(std::slice::from_ref(&triplets.u_cols[idx]), rows)?;
        let v_spec =
            certified_factor_spectral_upper(std::slice::from_ref(&triplets.v_cols[idx]), cols)?;
        Some(mul_up(mul_up(u_spec, triplets.sigmas[idx])?, v_spec)?)
    } else {
        None
    };

    let mut raw_weyl_res_sq_up = 0.0_f64;
    let mut rep_frob_sq_up = 0.0_f64;
    let mut rep_weyl_res_sq_up = 0.0_f64;
    let mut rep_row_l1_up = vec![0.0_f64; rows];
    let mut rep_col_l1_up = vec![0.0_f64; cols];

    let mut bf16_frob_sq_up = 0.0_f64;
    let mut bf16_weyl_res_sq_up = 0.0_f64;
    let mut bf16_row_l1_up = vec![0.0_f64; rows];
    let mut bf16_col_l1_up = vec![0.0_f64; cols];
    let mut raw_su_row = vec![Interval::ZERO; triplets.sigmas.len()];

    for i in 0..rows {
        let row_off = i * cols;
        let u_row = &u[i * rank..(i + 1) * rank];
        let u_bf16_row = &u_bf16_f64[i * rank..(i + 1) * rank];

        for (su_slot, (&sigma_t, u_col)) in raw_su_row
            .iter_mut()
            .zip(triplets.sigmas.iter().zip(&triplets.u_cols))
        {
            *su_slot = Interval::mul_points(sigma_t, u_col[i])?;
        }
        let next_su = match next_idx {
            Some(idx) => Some(Interval::mul_points(
                triplets.sigmas[idx],
                triplets.u_cols[idx][i],
            )?),
            None => None,
        };

        let mut rep_r_sum = 0.0_f64;
        let mut bf16_r_sum = 0.0_f64;
        for k in 0..cols {
            let e_iv = Interval::sub_points(target[row_off + k], reference[row_off + k])?;

            if raw_er_spec_up.is_some() {
                let mut raw_res = e_iv;
                for (su, v_col) in raw_su_row.iter().zip(&triplets.v_cols) {
                    raw_res = raw_res.sub(su.mul_point(v_col[k])?)?;
                }
                let mag = raw_res.abs_upper();
                raw_weyl_res_sq_up = add_up(raw_weyl_res_sq_up, mul_up(mag, mag)?)?;
            }

            let mut rep_res = e_iv;
            for j in 0..effective_rank {
                rep_res = rep_res.sub(Interval::mul_points(u_row[j], vt[j * cols + k])?)?;
            }
            let rep_mag = rep_res.abs_upper();
            rep_frob_sq_up = add_up(rep_frob_sq_up, mul_up(rep_mag, rep_mag)?)?;
            rep_r_sum = add_up(rep_r_sum, rep_mag)?;
            rep_col_l1_up[k] = add_up(rep_col_l1_up[k], rep_mag)?;

            let mut bf16_res = e_iv;
            for j in 0..effective_rank {
                bf16_res = bf16_res.sub(Interval::mul_points(
                    u_bf16_row[j],
                    vt_bf16_f64[j * cols + k],
                )?)?;
            }
            let bf16_mag = bf16_res.abs_upper();
            bf16_frob_sq_up = add_up(bf16_frob_sq_up, mul_up(bf16_mag, bf16_mag)?)?;
            bf16_r_sum = add_up(bf16_r_sum, bf16_mag)?;
            bf16_col_l1_up[k] = add_up(bf16_col_l1_up[k], bf16_mag)?;

            if let (Some(idx), Some(nsu)) = (next_idx, next_su) {
                let term = nsu.mul_point(triplets.v_cols[idx][k])?;
                let rep_w = rep_res.sub(term)?.abs_upper();
                rep_weyl_res_sq_up = add_up(rep_weyl_res_sq_up, mul_up(rep_w, rep_w)?)?;
                let bf16_w = bf16_res.sub(term)?.abs_upper();
                bf16_weyl_res_sq_up = add_up(bf16_weyl_res_sq_up, mul_up(bf16_w, bf16_w)?)?;
            }
        }
        rep_row_l1_up[i] = rep_r_sum;
        bf16_row_l1_up[i] = bf16_r_sum;
    }

    let raw_base_spec = raw_frobenius_upper.min(raw_schur_upper);
    let raw_spectral_upper = match raw_er_spec_up {
        Some(er_spec) => raw_base_spec.min(add_up(er_spec, sqrt_up(raw_weyl_res_sq_up)?)?),
        None => raw_base_spec,
    };

    let repaired_frobenius_upper = sqrt_up(rep_frob_sq_up)?;
    let rep_inf = rep_row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let rep_one = rep_col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let rep_schur = sqrt_up(mul_up(rep_one, rep_inf)?)?;
    let mut repaired_spectral_upper = repaired_frobenius_upper.min(rep_schur);
    if let Some(next_er) = next_er_spec_up {
        repaired_spectral_upper =
            repaired_spectral_upper.min(add_up(next_er, sqrt_up(rep_weyl_res_sq_up)?)?);
    }

    let bf16_repaired_frobenius_upper = sqrt_up(bf16_frob_sq_up)?;
    let bf16_inf = bf16_row_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let bf16_one = bf16_col_l1_up.iter().copied().fold(0.0_f64, f64::max);
    let bf16_schur = sqrt_up(mul_up(bf16_one, bf16_inf)?)?;
    let mut bf16_repaired_spectral_upper = bf16_repaired_frobenius_upper.min(bf16_schur);
    if let Some(next_er) = next_er_spec_up {
        bf16_repaired_spectral_upper =
            bf16_repaired_spectral_upper.min(add_up(next_er, sqrt_up(bf16_weyl_res_sq_up)?)?);
    }

    let orthogonal_complement_leak_upper = if orthogonal_project {
        Some(certify_ortho_leak_f64(
            reference,
            &u_basis_cols,
            &u,
            &vt,
            rows,
            cols,
            rank,
        )?)
    } else {
        None
    };

    Ok(ExtractedEymModule {
        u_bf16_bytes,
        vt_bf16_bytes,
        raw_spectral_upper,
        raw_frobenius_upper,
        spectral_gap_ratio,
        repaired_spectral_upper,
        repaired_frobenius_upper,
        bf16_repaired_spectral_upper,
        bf16_repaired_frobenius_upper,
        orthogonal_complement_leak_upper,
    })
}

fn certify_ortho_leak_f64(
    reference: &[f64],
    u_basis_cols: &[Vec<f64>],
    u_f64: &[f64],
    vt_f64: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
) -> Result<f64> {
    let k = u_basis_cols.len();
    if k == 0 {
        return Ok(0.0);
    }
    let mut gram = vec![Interval::ZERO; k * k];
    for a in 0..k {
        for b in 0..k {
            let mut acc = Interval::ZERO;
            for i in 0..rows {
                acc = acc.add(Interval::mul_points(
                    u_basis_cols[a][i],
                    u_f64[i * rank + b],
                )?)?;
            }
            gram[a * k + b] = acc;
        }
    }
    let mut leak_sq_up = 0.0_f64;
    let mut p_row = vec![Interval::ZERO; cols];
    for a in 0..k {
        p_row.fill(Interval::ZERO);
        for (i, &ub) in u_basis_cols[a].iter().enumerate() {
            if ub == 0.0 {
                continue;
            }
            let ref_row = &reference[i * cols..(i + 1) * cols];
            for (p_slot, &rw) in p_row.iter_mut().zip(ref_row) {
                *p_slot = p_slot.add(Interval::mul_points(ub, rw)?)?;
            }
        }
        for c in 0..cols {
            let mut l_iv = p_row[c];
            for b in 0..k {
                l_iv = l_iv.add(gram[a * k + b].mul_point(vt_f64[b * cols + c])?)?;
            }
            let mag = l_iv.abs_upper();
            leak_sq_up = add_up(leak_sq_up, mul_up(mag, mag)?)?;
        }
    }
    sqrt_up(leak_sq_up)
}

#[inline]
fn deterministic_seed(comp: usize, idx: usize) -> f64 {
    let phase = ((comp.wrapping_add(1) as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        >> 11) as f64
        * (1.0 / ((1u64 << 53) as f64));
    phase - 0.5
}

fn f64_to_bf16_rne(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0x7ff {
        return if frac != 0 {
            sign | 0x7fc0
        } else {
            sign | 0x7f80
        };
    }
    if exp == 0 {
        return sign;
    }

    let bf16_exp = (exp - 1023) + 127;
    if bf16_exp >= 255 {
        return sign | 0x7f80;
    }
    if bf16_exp >= 1 {
        let mant = (frac >> 45) as u16;
        let round_bit = (frac >> 44) & 1;
        let sticky = (frac & ((1u64 << 44) - 1)) != 0;
        let round_up = round_bit == 1 && (sticky || (mant & 1) == 1);
        let combined = ((bf16_exp as u16) << 7) | mant;
        return sign | if round_up { combined + 1 } else { combined };
    }

    let shift = (1 - bf16_exp) as u32;
    if shift > 8 {
        return sign;
    }
    let sig = (1u64 << 52) | frac;
    let rshift = 45 + shift;
    let mant = (sig >> rshift) as u16;
    let round_bit = (sig >> (rshift - 1)) & 1;
    let sticky = (sig & ((1u64 << (rshift - 1)) - 1)) != 0;
    let round_up = round_bit == 1 && (sticky || (mant & 1) == 1);
    let rounded = if round_up { mant + 1 } else { mant };
    sign | rounded
}

fn vec_l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in v {
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let sq_sum: f64 = v
        .iter()
        .map(|&x| {
            let s = x * inv;
            s * s
        })
        .sum();
    max_abs * sq_sum.sqrt()
}

fn orthogonalize_twice(vec: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let dot: f64 = vec.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            for (slot, &bi) in vec.iter_mut().zip(b.iter()) {
                *slot -= dot * bi;
            }
        }
    }
}

fn normalize_in_place(v: &mut [f64]) -> bool {
    let norm = vec_l2_norm(v);
    if !norm.is_finite() || norm <= 1e-15 {
        return false;
    }
    let inv = 1.0 / norm;
    for slot in v {
        *slot *= inv;
    }
    true
}

// ──────────────────────────────────────────────────────────────────────────────
// Hex / Digest Utilities
// ──────────────────────────────────────────────────────────────────────────────

fn digest_to_array(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    out
}

fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0xf) as usize] as char);
    }
    output
}

fn parse_sha256_hex(hex: &str) -> Result<[u8; 32]> {
    let bytes = hex.as_bytes();
    ensure!(
        bytes.len() == 64,
        "expected 64-character lowercase SHA-256 hex string, got {} chars",
        bytes.len()
    );
    let mut out = [0u8; 32];
    for (idx, pair) in bytes.chunks_exact(2).enumerate() {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => bail!("invalid lowercase hex character 0x{b:02x}"),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Unit Tests
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, Value, json};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    struct TempCheckpointDir(PathBuf);

    impl TempCheckpointDir {
        fn new(label: &str) -> Self {
            let serial = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "flux-weight-cert-{label}-{}-{serial}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempCheckpointDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let start = data.len();
            data.extend_from_slice(raw);
            header.insert(
                name.to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(path, file_bytes).unwrap();
    }

    fn bf16_bytes(vals: &[u16]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn swar_scanners_match_scalar_truth_across_all_lanes() {
        // F16
        let f16_ok = [0x0000u16, 0x0001, 0x3c00, 0x7bff, 0x8000, 0xfbff];
        let f16_bad = [0x7c00u16, 0x7c01, 0x7e00, 0x7fff, 0xfc00, 0xfe00, 0xffff];
        for lane in 0..4 {
            for &ok in &f16_ok {
                let mut arr = [ok; 4];
                let good = u64::from(arr[0])
                    | (u64::from(arr[1]) << 16)
                    | (u64::from(arr[2]) << 32)
                    | (u64::from(arr[3]) << 48);
                assert!(f16_quad_all_finite(good));
                for &bad in &f16_bad {
                    arr[lane] = bad;
                    let w = u64::from(arr[0])
                        | (u64::from(arr[1]) << 16)
                        | (u64::from(arr[2]) << 32)
                        | (u64::from(arr[3]) << 48);
                    assert!(!f16_quad_all_finite(w), "F16 missed {bad:#06x} lane {lane}");
                }
            }
        }

        // F32
        let f32_ok = [0x0000_0000u32, 0x3f80_0000, 0x7f7f_ffff, 0xff7f_ffff];
        let f32_bad = [
            0x7f80_0000u32,
            0x7fc0_0000,
            0x7fff_ffff,
            0xff80_0000,
            0xffff_ffff,
        ];
        for &a in &f32_ok {
            for &b in &f32_ok {
                assert!(f32_pair_all_finite(u64::from(a) | (u64::from(b) << 32)));
            }
            for &bad in &f32_bad {
                assert!(!f32_pair_all_finite(u64::from(bad) | (u64::from(a) << 32)));
                assert!(!f32_pair_all_finite(u64::from(a) | (u64::from(bad) << 32)));
            }
        }

        // FP8 E4M3FN: only 0x7f and 0xff are NaN.
        for lane in 0..8 {
            for fill in [0x00u8, 0x38, 0x7e, 0x80, 0xfe] {
                let mut bytes = [fill; 8];
                assert!(fp8_e4m3_oct_all_finite(u64::from_le_bytes(bytes)));
                for bad in [0x7fu8, 0xff] {
                    bytes[lane] = bad;
                    assert!(
                        !fp8_e4m3_oct_all_finite(u64::from_le_bytes(bytes)),
                        "E4M3 missed {bad:#04x} lane {lane}"
                    );
                }
            }
        }

        // FP8 E5M2: b & 0x7c == 0x7c are non-finite (0x7c..=0x7f, 0xfc..=0xff).
        for lane in 0..8 {
            for fill in [0x00u8, 0x3c, 0x7b, 0x80, 0xfb] {
                let mut bytes = [fill; 8];
                assert!(fp8_e5m2_oct_all_finite(u64::from_le_bytes(bytes)));
                for bad in [0x7cu8, 0x7d, 0x7e, 0x7f, 0xfc, 0xfd, 0xfe, 0xff] {
                    bytes[lane] = bad;
                    assert!(
                        !fp8_e5m2_oct_all_finite(u64::from_le_bytes(bytes)),
                        "E5M2 missed {bad:#04x} lane {lane}"
                    );
                }
            }
        }

        // FP8 E8M0: only 0xff is NaN; 0x00..=0xfe are all valid.
        for lane in 0..8 {
            for fill in [0x00u8, 0x01, 0x7f, 0x80, 0xfe] {
                let mut bytes = [fill; 8];
                assert!(fp8_e8m0_oct_all_valid(u64::from_le_bytes(bytes)));
                bytes[lane] = 0xff;
                assert!(
                    !fp8_e8m0_oct_all_valid(u64::from_le_bytes(bytes)),
                    "E8M0 missed 0xff lane {lane} fill {fill:#04x}"
                );
            }
        }

        // BF16 FTZ-danger boundary check & pre-filter soundness.
        assert!(!bf16_is_ftz_danger(0x0000));
        assert!(!bf16_is_ftz_danger(0x007f));
        assert!(bf16_is_ftz_danger(0x0080));
        assert!(bf16_is_ftz_danger(0x04df));
        assert!(bf16_is_ftz_danger(0x8080)); // negative normal in danger range
        assert!(bf16_is_ftz_danger(0x84df));
        assert!(!bf16_is_ftz_danger(0x04e0));
        assert!(!bf16_is_ftz_danger(0x3f80));
        for lane in 0..4 {
            let mut lanes = [0x3f80u16; 4];
            let hi_word = u64::from(lanes[0])
                | (u64::from(lanes[1]) << 16)
                | (u64::from(lanes[2]) << 32)
                | (u64::from(lanes[3]) << 48);
            assert!(!bf16_quad_has_low_magnitude(hi_word));
            for danger in [0x0080u16, 0x04df, 0x8080, 0x84df] {
                lanes[lane] = danger;
                let w = u64::from(lanes[0])
                    | (u64::from(lanes[1]) << 16)
                    | (u64::from(lanes[2]) << 32)
                    | (u64::from(lanes[3]) << 48);
                assert!(bf16_quad_has_low_magnitude(w));
            }
        }
    }

    #[test]
    fn verifies_sharded_mixed_dtype_checkpoint_and_detects_tampering() {
        let dir = TempCheckpointDir::new("sharded");
        let s1 = "model-00001-of-00002.safetensors";
        let s2 = "model-00002-of-00002.safetensors";

        write_safetensors_file(
            &dir.path().join(s1),
            &[
                (
                    "w_bf16",
                    "BF16",
                    &[2, 2],
                    &bf16_bytes(&[0x3f80, 0x4000, 0xbf80, 0x0000]),
                ),
                (
                    "w_e4m3",
                    "F8_E4M3",
                    &[9],
                    &[0x00, 0x38, 0x7e, 0x80, 0xfe, 0x10, 0x20, 0x30, 0x40],
                ),
                (
                    "w_e8m0",
                    "F8_E8M0",
                    &[9],
                    &[0x00, 0x7f, 0x80, 0xfe, 0x01, 0x02, 0x03, 0x04, 0x05],
                ),
            ],
        );
        write_safetensors_file(
            &dir.path().join(s2),
            &[
                (
                    "w_f16",
                    "F16",
                    &[5],
                    &bf16_bytes(&[0x3c00, 0x7bff, 0x0000, 0xbc00, 0xfbff]),
                ),
                ("w_f32", "F32", &[3], &f32_bytes(&[1.0, -2.5, 0.0])),
                ("w_e5m2", "F8_E5M2", &[5], &[0x00, 0x3c, 0x7b, 0x80, 0xfb]),
                ("w_u8", "U8", &[4], &[0xde, 0xad, 0xbe, 0xef]),
            ],
        );
        write_safetensors_file(
            &dir.path().join("extra_weights.safetensors"),
            &[("mtp.scale", "BF16", &[2], &bf16_bytes(&[0x0100, 0x3f80]))],
        );
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "weight_map": {
                    "w_bf16": s1,
                    "w_e4m3": s1,
                    "w_e8m0": s1,
                    "w_f16": s2,
                    "w_f32": s2,
                    "w_e5m2": s2,
                    "w_u8": s2
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let cert = verify_checkpoint_weights(dir.path(), &VerifyWeightsOptions::new()).unwrap();
        assert_eq!(cert.schema, WEIGHT_CERT_SCHEMA);
        assert_eq!(cert.total_shards, 3);
        assert_eq!(cert.total_tensors, 8);
        assert_eq!(cert.total_elements, 4 + 9 + 9 + 5 + 3 + 5 + 4 + 2);
        assert!(cert.poison_summary.is_clean());
        assert_eq!(cert.bf16_ftz_danger_count, 1);
        assert_eq!(cert.bf16_ftz_danger_scale_count, 1);
        assert_eq!(cert.bf16_ftz_danger_tensors.len(), 1);
        assert_eq!(cert.bf16_ftz_danger_tensors[0].tensor_name, "mtp.scale");

        // Offline verification passes on unmodified checkpoint.
        verify_weight_certificate(dir.path(), &cert).unwrap();

        // --fail-on-ftz-risk rejects the FTZ-danger scale value.
        let strict = VerifyWeightsOptions {
            fail_on_ftz_risk: true,
            ..VerifyWeightsOptions::new()
        };
        assert!(verify_checkpoint_weights(dir.path(), &strict).is_err());

        // Tampering with JSON certificate fails closed.
        let mut tampered_cert = cert.clone();
        tampered_cert.total_elements += 1;
        assert!(verify_weight_certificate(dir.path(), &tampered_cert).is_err());

        let mut tampered_root = cert.clone();
        tampered_root.merkle_root = "0".repeat(64);
        assert!(verify_weight_certificate(dir.path(), &tampered_root).is_err());

        // Flipping 1 byte in a shard on disk fails closed!
        let mut raw = std::fs::read(dir.path().join(s2)).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        std::fs::write(dir.path().join(s2), raw).unwrap();
        let err = verify_weight_certificate(dir.path(), &cert).unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err:#}");
    }

    #[test]
    fn rejects_poisoned_elements_across_every_floating_and_scale_dtype() {
        let cases: &[(&str, &str, Vec<u8>)] = &[
            ("BF16-NaN", "BF16", bf16_bytes(&[0x3f80, 0x7fc0])),
            ("BF16-Inf", "BF16", bf16_bytes(&[0x3f80, 0xff80])),
            ("F16-NaN", "F16", bf16_bytes(&[0x3c00, 0x7e00])),
            ("F16-Inf", "F16", bf16_bytes(&[0x3c00, 0xfc00])),
            ("F32-NaN", "F32", f32_bytes(&[1.0, f32::NAN])),
            ("F32-Inf", "F32", f32_bytes(&[1.0, f32::NEG_INFINITY])),
            ("E4M3-NaN-pos", "F8_E4M3", vec![0x38, 0x7f]),
            ("E4M3-NaN-neg", "F8_E4M3", vec![0x38, 0xff]),
            ("E5M2-Inf", "F8_E5M2", vec![0x3c, 0x7c]),
            ("E5M2-NaN", "F8_E5M2", vec![0x3c, 0xff]),
            ("E8M0-NaN", "F8_E8M0", vec![0x7f, 0xff]),
        ];
        for (label, dtype, payload) in cases {
            let dir = TempCheckpointDir::new(label);
            write_safetensors_file(
                &dir.path().join("model.safetensors"),
                &[("poison", dtype, &[2], payload)],
            );
            let err = verify_checkpoint_weights(dir.path(), &VerifyWeightsOptions::new())
                .expect_err(&format!("expected failure for {label}"));
            assert!(
                err.to_string().contains("poison"),
                "missing tensor name for {label}: {err:#}"
            );
        }
    }

    #[test]
    fn rejects_path_traversal_in_shard_index() {
        let dir = TempCheckpointDir::new("traversal");
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "weight_map": {
                    "escape": "../outside.safetensors"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let err = verify_checkpoint_weights(dir.path(), &VerifyWeightsOptions::new()).unwrap_err();
        assert!(
            err.to_string().contains("single relative filename"),
            "{err:#}"
        );
    }

    #[test]
    fn computes_tier_w2_certified_drift_against_reference_checkpoint() {
        let ref_dir = TempCheckpointDir::new("w2-ref");
        let cand_dir = TempCheckpointDir::new("w2-cand");

        let ref_w = [1.0_f32, 2.0, -1.5, 0.5, 3.0, -2.0];
        let cand_w = [1.0625_f32, 1.98, -1.52, 0.49, 2.95, -2.01];
        let true_max_abs = ref_w
            .iter()
            .zip(&cand_w)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);

        write_safetensors_file(
            &ref_dir.path().join("model.safetensors"),
            &[("proj.weight", "F32", &[2, 3], &f32_bytes(&ref_w))],
        );
        write_safetensors_file(
            &cand_dir.path().join("model.safetensors"),
            &[("proj.weight", "F32", &[2, 3], &f32_bytes(&cand_w))],
        );

        let opts = VerifyWeightsOptions {
            reference_dir: Some(ref_dir.path().to_path_buf()),
            deflate_rank: 2,
            fail_on_ftz_risk: false,
        };
        let cert = verify_checkpoint_weights(cand_dir.path(), &opts).unwrap();
        let report = cert.drift_report.as_ref().expect("drift_report present");
        assert_eq!(report.tensors_compared, 1);
        assert_eq!(report.tensors_skipped, 0);
        let bounds = report.tensors[0].bounds;
        assert!(bounds.frobenius_upper >= bounds.weyl_spectral_upper);
        assert!(bounds.schur_spectral_upper >= bounds.weyl_spectral_upper);
        assert!(
            bounds.max_abs_error >= true_max_abs,
            "max_abs {} < true {}",
            bounds.max_abs_error,
            true_max_abs
        );
        assert!(bounds.weyl_spectral_upper > 0.0 && bounds.weyl_spectral_upper < 0.2);

        // JSON round-trip succeeds cleanly.
        let serialized = serde_json::to_string_pretty(&cert).unwrap();
        let decoded: WeightAttestationCertificate = serde_json::from_str(&serialized).unwrap();
        assert_eq!(decoded, cert);
    }

    #[test]
    fn supports_unindexed_and_linked_shards_and_rejects_truncation() {
        // 1. Unindexed consolidated shards.
        let unidx = TempCheckpointDir::new("unindexed");
        write_safetensors_file(
            &unidx.path().join("consolidated-00001-of-00002.safetensors"),
            &[("a", "BF16", &[2], &bf16_bytes(&[0x3f80, 0x4000]))],
        );
        write_safetensors_file(
            &unidx.path().join("consolidated-00002-of-00002.safetensors"),
            &[("b", "BF16", &[2], &bf16_bytes(&[0xbf80, 0x0000]))],
        );
        let cert = verify_checkpoint_weights(unidx.path(), &VerifyWeightsOptions::new()).unwrap();
        assert_eq!(cert.total_shards, 2);
        assert_eq!(cert.total_tensors, 2);
        verify_weight_certificate(unidx.path(), &cert).unwrap();

        // 2. Truncated shard fails closed.
        let shard1 = unidx.path().join("consolidated-00001-of-00002.safetensors");
        let mut raw = std::fs::read(&shard1).unwrap();
        raw.pop();
        std::fs::write(&shard1, raw).unwrap();
        assert!(verify_checkpoint_weights(unidx.path(), &VerifyWeightsOptions::new()).is_err());

        // 3. A linked shard is certified by the content it points to.
        #[cfg(unix)]
        {
            let outside = TempCheckpointDir::new("outside");
            let outside_shard = outside.path().join("shared.safetensors");
            write_safetensors_file(
                &outside_shard,
                &[("s", "BF16", &[2], &bf16_bytes(&[0x3f80, 0x3f80]))],
            );
            let linked = TempCheckpointDir::new("linked");
            std::os::unix::fs::symlink(&outside_shard, linked.path().join("model.safetensors"))
                .unwrap();
            let cert =
                verify_checkpoint_weights(linked.path(), &VerifyWeightsOptions::new()).unwrap();
            verify_weight_certificate(linked.path(), &cert).unwrap();
            write_safetensors_file(
                &outside_shard,
                &[("s", "BF16", &[2], &bf16_bytes(&[0x3f80, 0x4000]))],
            );
            assert!(verify_weight_certificate(linked.path(), &cert).is_err());
        }
    }

    #[test]
    fn merkle_tree_is_second_preimage_resistant_to_odd_tail_duplication() {
        let h0 = hash_tensor_leaf("a", "BF16", &[2], &[1u8; 32]);
        let h1 = hash_tensor_leaf("b", "BF16", &[2], &[2u8; 32]);
        let h2 = hash_tensor_leaf("c", "BF16", &[2], &[3u8; 32]);

        let root_three = compute_merkle_root(&[h0, h1, h2]);
        let root_four_dup = compute_merkle_root(&[h0, h1, h2, h2]);
        assert_ne!(root_three, root_four_dup);
    }

    #[test]
    fn nvfp4_and_mxfp8_decoders_are_bit_exact_and_fail_closed() {
        // FP8 E4M3FN reference checks + exhaustive agreement with exact dyadic formula.
        assert_eq!(decode_fp8_e4m3_f64(0x00), 0.0);
        assert!(decode_fp8_e4m3_f64(0x80).is_sign_negative() && decode_fp8_e4m3_f64(0x80) == 0.0);
        assert_eq!(decode_fp8_e4m3_f64(0x01), 1.0 / 512.0);
        assert_eq!(decode_fp8_e4m3_f64(0x07), 7.0 / 512.0);
        assert_eq!(decode_fp8_e4m3_f64(0x08), 8.0 / 512.0);
        assert_eq!(decode_fp8_e4m3_f64(0x38), 1.0);
        assert_eq!(decode_fp8_e4m3_f64(0xb8), -1.0);
        assert_eq!(decode_fp8_e4m3_f64(0x7e), 448.0);
        assert_eq!(decode_fp8_e4m3_f64(0xfe), -448.0);
        assert!(decode_fp8_e4m3_f64(0x7f).is_nan());
        assert!(decode_fp8_e4m3_f64(0xff).is_nan());

        // FP8 E8M0 checks.
        assert_eq!(decode_fp8_e8m0_f64(0x00), 2.0_f64.powi(-127));
        assert_eq!(decode_fp8_e8m0_f64(0x7f), 1.0);
        assert_eq!(decode_fp8_e8m0_f64(0x80), 2.0);
        assert_eq!(decode_fp8_e8m0_f64(0xfe), 2.0_f64.powi(127));
        assert!(decode_fp8_e8m0_f64(0xff).is_nan());

        // NVFP4 exact dequantization: 1 row x 16 cols (8 packed bytes, 1 block scale).
        // Pack all 16 E2M1 nibbles: byte j holds lo=2*j, hi=2*j+1.
        let packed: Vec<u8> = (0u8..8).map(|j| (2 * j) | ((2 * j + 1) << 4)).collect();
        let block_scales = [0x40u8]; // E4M3 2.0
        let scale2 = 0.25_f32;
        let deq = dequantize_nvfp4_to_f64(&packed, &block_scales, scale2, 1, 16).unwrap();
        assert_eq!(deq.len(), 16);
        for (idx, &val) in deq.iter().enumerate() {
            let expected = NVFP4_E2M1_LUT[idx] * 2.0 * 0.25;
            assert_eq!(val, expected, "NVFP4 mismatch at nibble {idx}");
        }
        // Fail closed on NaN block scale, NaN scale2, or invalid shape.
        assert!(dequantize_nvfp4_to_f64(&packed, &[0x7f], scale2, 1, 16).is_err());
        assert!(dequantize_nvfp4_to_f64(&packed, &block_scales, f32::NAN, 1, 16).is_err());
        assert!(dequantize_nvfp4_to_f64(&packed, &block_scales, scale2, 1, 12).is_err());

        // MXFP8 exact dequantization: 1 row x 32 cols (32 E4M3 weights, 1 E8M0 scale = 2^2 = 4.0).
        let mut weights = [0x38u8; 32]; // 1.0
        weights[0] = 0x3c; // 1.5
        weights[31] = 0xc0; // -2.0
        let scales = [129u8]; // 2^(129 - 127) = 4.0
        let mx = dequantize_mxfp8_to_f64(&weights, &scales, 1, 32).unwrap();
        assert_eq!(mx[0], 6.0);
        assert_eq!(mx[1], 4.0);
        assert_eq!(mx[31], -8.0);
        // Fail closed on E8M0 NaN (0xFF) or E4M3 NaN (0x7F).
        assert!(dequantize_mxfp8_to_f64(&weights, &[0xff], 1, 32).is_err());
        let mut bad_w = weights;
        bad_w[5] = 0x7f;
        assert!(dequantize_mxfp8_to_f64(&bad_w, &scales, 1, 32).is_err());
    }

    #[test]
    fn nvfp4_scale_audit_detects_saturation_subnormals_zeros_and_norm_inf() {
        let dir = TempCheckpointDir::new("nvfp4-audit");
        // Module 0: [2, 32] logical -> packed [2, 16], scales [2, 2] = 4 block scales.
        // Module 1: [2, 32] logical -> packed [2, 16], scales [2, 2] = 4 block scales.
        let packed_zero = vec![0x21u8; 2 * 16];
        // Scales for module 0: zero (+0, -0), min subnormal (+2^-9, -2^-9)
        let scales0 = [0x00u8, 0x80, 0x01, 0x81];
        // Scales for module 1: saturated (+448, -448), normal (1.0, 2.0)
        let scales1 = [0x7eu8, 0xfe, 0x38, 0x40];
        let s2_0 = 0.0025_f32.to_le_bytes();
        let s2_1 = 0.01_f32.to_le_bytes();
        // BF16 RMSNorm weight: [0.5, -3.5, 1.0, 2.0] -> max |w| = 3.5.
        let norm_bf16 = bf16_bytes(&[
            f64_to_bf16_rne(0.5),
            f64_to_bf16_rne(-3.5),
            f64_to_bf16_rne(1.0),
            f64_to_bf16_rne(2.0),
        ]);

        write_safetensors_file(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "layers.0.mlp.down_proj.weight",
                    "U8",
                    &[2, 16],
                    &packed_zero,
                ),
                (
                    "layers.0.mlp.down_proj.weight_scale",
                    "F8_E4M3",
                    &[2, 2],
                    &scales0,
                ),
                ("layers.0.mlp.down_proj.weight_scale_2", "F32", &[], &s2_0),
                (
                    "layers.1.mlp.down_proj.weight",
                    "U8",
                    &[2, 16],
                    &packed_zero,
                ),
                (
                    "layers.1.mlp.down_proj.weight_scale",
                    "F8_E4M3",
                    &[2, 2],
                    &scales1,
                ),
                ("layers.1.mlp.down_proj.weight_scale_2", "F32", &[1], &s2_1),
                ("layers.0.input_layernorm.weight", "BF16", &[4], &norm_bf16),
            ],
        );

        let cert = verify_checkpoint_weights(dir.path(), &VerifyWeightsOptions::new()).unwrap();
        let audit = cert
            .nvfp4_scale_audit
            .expect("nvfp4_scale_audit should be populated");
        assert_eq!(audit.nvfp4_module_count, 2);
        assert_eq!(audit.total_block_scales, 8);
        assert_eq!(audit.zero_block_scales, 2);
        assert_eq!(audit.min_subnormal_block_scales, 2);
        assert_eq!(audit.saturated_448_block_scales, 2);
        assert!((audit.min_weight_scale_2.unwrap() - f64::from(0.0025_f32)).abs() < 1e-12);
        assert!((audit.max_weight_scale_2.unwrap() - f64::from(0.01_f32)).abs() < 1e-12);
        assert_eq!(audit.max_norm_weight_inf, Some(3.5));

        // Offline verification passes and catches tampered audit counts.
        verify_weight_certificate(dir.path(), &cert).unwrap();
        let mut tampered = cert.clone();
        tampered
            .nvfp4_scale_audit
            .as_mut()
            .unwrap()
            .saturated_448_block_scales = 0;
        assert!(verify_weight_certificate(dir.path(), &tampered).is_err());

        // Legacy v1 JSON without `nvfp4_scale_audit` deserializes and verifies cleanly.
        let mut legacy = cert.clone();
        legacy.nvfp4_scale_audit = None;
        let legacy_json = serde_json::to_string(&legacy).unwrap();
        assert!(!legacy_json.contains("nvfp4_scale_audit"));
        let decoded_legacy: WeightAttestationCertificate =
            serde_json::from_str(&legacy_json).unwrap();
        verify_weight_certificate(dir.path(), &decoded_legacy).unwrap();
    }

    #[test]
    fn tier_w2_nvfp4_mxfp8_fast_skip_and_eym_sidecar_extraction() {
        let ref_dir = TempCheckpointDir::new("nvfp4-w2-ref");
        let cand_dir = TempCheckpointDir::new("nvfp4-w2-cand");
        let bf16_ref_dir = TempCheckpointDir::new("bf16-w2-ref");
        let sidecar_dir = TempCheckpointDir::new("eym-sidecar-out");

        // Shared byte-identical NVFP4 module: layers.0.self_attn.q_proj ([4, 32]).
        let q_packed = vec![0x32u8; 4 * 16];
        let q_scales = vec![0x38u8; 4 * 2]; // 1.0
        let s2_one = 1.0_f32.to_le_bytes();

        // Drifted NVFP4 module: layers.0.self_attn.o_proj ([4, 32]).
        // Reference has value 1.0 (nibble 2) everywhere; target perturbs row 0 to 4.0 (nibble 6)
        // and row 1 to 2.0 (nibble 4) -> clean rank-1/low-rank edit.
        let o_ref_packed = vec![0x22u8; 4 * 16];
        let mut o_cand_packed = o_ref_packed.clone();
        for slot in &mut o_cand_packed[0..16] {
            *slot = 0x66; // row 0 -> 4.0
        }
        let o_scales = vec![0x38u8; 4 * 2]; // 1.0

        // Drifted MXFP8 module: vision.layers.0.attn.proj ([2, 32]).
        let mx_ref_w = vec![0x38u8; 2 * 32]; // 1.0
        let mut mx_cand_w = mx_ref_w.clone();
        for slot in &mut mx_cand_w[0..32] {
            *slot = 0x40; // row 0 -> 2.0
        }
        let mx_scales = vec![127u8; 2]; // 2^0 = 1.0

        write_safetensors_file(
            &ref_dir.path().join("model.safetensors"),
            &[
                (
                    "layers.0.self_attn.q_proj.weight",
                    "U8",
                    &[4, 16],
                    &q_packed,
                ),
                (
                    "layers.0.self_attn.q_proj.weight_scale",
                    "F8_E4M3",
                    &[4, 2],
                    &q_scales,
                ),
                (
                    "layers.0.self_attn.q_proj.weight_scale_2",
                    "F32",
                    &[1],
                    &s2_one,
                ),
                (
                    "layers.0.self_attn.o_proj.weight",
                    "U8",
                    &[4, 16],
                    &o_ref_packed,
                ),
                (
                    "layers.0.self_attn.o_proj.weight_scale",
                    "F8_E4M3",
                    &[4, 2],
                    &o_scales,
                ),
                (
                    "layers.0.self_attn.o_proj.weight_scale_2",
                    "F32",
                    &[1],
                    &s2_one,
                ),
                (
                    "vision.layers.0.attn.proj.weight",
                    "F8_E4M3",
                    &[2, 32],
                    &mx_ref_w,
                ),
                (
                    "vision.layers.0.attn.proj.weight_scale_inv",
                    "U8",
                    &[2, 1],
                    &mx_scales,
                ),
            ],
        );
        write_safetensors_file(
            &cand_dir.path().join("model.safetensors"),
            &[
                (
                    "layers.0.self_attn.q_proj.weight",
                    "U8",
                    &[4, 16],
                    &q_packed,
                ),
                (
                    "layers.0.self_attn.q_proj.weight_scale",
                    "F8_E4M3",
                    &[4, 2],
                    &q_scales,
                ),
                (
                    "layers.0.self_attn.q_proj.weight_scale_2",
                    "F32",
                    &[1],
                    &s2_one,
                ),
                (
                    "layers.0.self_attn.o_proj.weight",
                    "U8",
                    &[4, 16],
                    &o_cand_packed,
                ),
                (
                    "layers.0.self_attn.o_proj.weight_scale",
                    "F8_E4M3",
                    &[4, 2],
                    &o_scales,
                ),
                (
                    "layers.0.self_attn.o_proj.weight_scale_2",
                    "F32",
                    &[1],
                    &s2_one,
                ),
                (
                    "vision.layers.0.attn.proj.weight",
                    "F8_E4M3",
                    &[2, 32],
                    &mx_cand_w,
                ),
                (
                    "vision.layers.0.attn.proj.weight_scale_inv",
                    "U8",
                    &[2, 1],
                    &mx_scales,
                ),
            ],
        );

        // 1. Tier W2 NVFP4-vs-NVFP4 + MXFP8-vs-MXFP8 with byte-identical fast-skip.
        let w2_opts = VerifyWeightsOptions {
            reference_dir: Some(ref_dir.path().to_path_buf()),
            deflate_rank: 2,
            fail_on_ftz_risk: false,
        };
        let cert = verify_checkpoint_weights(cand_dir.path(), &w2_opts).unwrap();
        let drift = cert.drift_report.as_ref().expect("drift_report present");
        assert_eq!(drift.tensors_compared, 3);
        assert_eq!(drift.tensors_skipped, 0);

        let by_name: BTreeMap<&str, &TensorDriftAttestation> = drift
            .tensors
            .iter()
            .map(|t| (t.tensor_name.as_str(), t))
            .collect();
        // Byte-identical q_proj gets exact zero drift.
        assert_eq!(
            by_name["layers.0.self_attn.q_proj.weight"].candidate_dtype,
            "NVFP4"
        );
        assert_eq!(
            by_name["layers.0.self_attn.q_proj.weight"]
                .bounds
                .weyl_spectral_upper,
            0.0
        );
        // Drifted o_proj: row 0 changed by +3.0 across 32 cols -> exact spectral/Frob = 3 * sqrt(32) = 16.97056...
        let o_bounds = by_name["layers.0.self_attn.o_proj.weight"].bounds;
        let expected_o = 3.0 * (32.0_f64).sqrt();
        assert!(o_bounds.weyl_spectral_upper >= expected_o);
        assert!(o_bounds.weyl_spectral_upper <= expected_o * 1.001);
        // Drifted MXFP8: row 0 changed by +1.0 across 32 cols -> exact spectral/Frob = sqrt(32) = 5.65685...
        assert_eq!(
            by_name["vision.layers.0.attn.proj.weight"].candidate_dtype,
            "MXFP8"
        );
        let mx_bounds = by_name["vision.layers.0.attn.proj.weight"].bounds;
        let expected_mx = (32.0_f64).sqrt();
        assert!(mx_bounds.weyl_spectral_upper >= expected_mx);
        assert!(mx_bounds.weyl_spectral_upper <= expected_mx * 1.001);

        // 2. Cross-format NVFP4 vs BF16 W2 comparison.
        let bf16_o_ref = bf16_bytes(&vec![f64_to_bf16_rne(1.0); 4 * 32]);
        write_safetensors_file(
            &bf16_ref_dir.path().join("model.safetensors"),
            &[(
                "layers.0.self_attn.o_proj.weight",
                "BF16",
                &[4, 32],
                &bf16_o_ref,
            )],
        );
        let cross_cert = verify_checkpoint_weights(
            cand_dir.path(),
            &VerifyWeightsOptions {
                reference_dir: Some(bf16_ref_dir.path().to_path_buf()),
                deflate_rank: 2,
                fail_on_ftz_risk: false,
            },
        )
        .unwrap();
        let cross_drift = cross_cert.drift_report.as_ref().unwrap();
        assert_eq!(cross_drift.tensors_compared, 1);
        assert_eq!(cross_drift.tensors[0].reference_dtype, "BF16");
        assert_eq!(cross_drift.tensors[0].candidate_dtype, "NVFP4");
        assert!(cross_drift.tensors[0].bounds.weyl_spectral_upper >= expected_o);

        // 3. Extract CEGIS EYM sidecar (standard mode + orthogonal_project mode) and parse with safetensors.
        let sidecar_std = sidecar_dir.path().join("eym_std.safetensors");
        let rep_std = extract_eym_sidecar(
            ref_dir.path(),
            cand_dir.path(),
            &sidecar_std,
            &EymExtractOptions {
                rank: 1,
                orthogonal_project: false,
                min_rel_frob: 1e-4,
                max_modules: None,
            },
        )
        .unwrap();
        assert_eq!(rep_std.schema, EYM_SIDECAR_SCHEMA);
        assert_eq!(rep_std.modules_unchanged, 1);
        assert_eq!(rep_std.modules_extracted, 2);
        assert!(rep_std.max_repaired_spectral_upper < 1e-10);
        assert!(rep_std.max_bf16_repaired_spectral_upper < 0.2);

        let raw_bytes = std::fs::read(&sidecar_std).unwrap();
        assert_eq!(raw_bytes.len() as u64, rep_std.output_bytes);
        let parsed = safetensors::SafeTensors::deserialize(&raw_bytes).unwrap();
        let (_, meta) = safetensors::SafeTensors::read_metadata(&raw_bytes).unwrap();
        let header_meta = meta.metadata().as_ref().expect("__metadata__ present");
        assert_eq!(
            header_meta.get("schema").map(String::as_str),
            Some(EYM_SIDECAR_SCHEMA)
        );
        assert_eq!(
            header_meta.get("module_count").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            parsed
                .tensor("layers.0.self_attn.o_proj.eym_u")
                .unwrap()
                .shape(),
            &[4, 1]
        );
        assert_eq!(
            parsed
                .tensor("layers.0.self_attn.o_proj.eym_vt")
                .unwrap()
                .shape(),
            &[1, 32]
        );
        assert_eq!(
            parsed
                .tensor("vision.layers.0.attn.proj.eym_u")
                .unwrap()
                .shape(),
            &[2, 1]
        );
        assert_eq!(
            parsed
                .tensor("vision.layers.0.attn.proj.eym_vt")
                .unwrap()
                .shape(),
            &[1, 32]
        );

        // Orthogonal-project mode certifies < 1e-6 complement leak.
        let sidecar_ortho = sidecar_dir.path().join("eym_ortho.safetensors");
        let rep_ortho = extract_eym_sidecar(
            ref_dir.path(),
            cand_dir.path(),
            &sidecar_ortho,
            &EymExtractOptions {
                rank: 1,
                orthogonal_project: true,
                min_rel_frob: 1e-4,
                max_modules: None,
            },
        )
        .unwrap();
        assert_eq!(rep_ortho.modules_extracted, 2);
        assert!(
            rep_ortho.max_orthogonal_complement_leak_upper.unwrap() < 1e-6,
            "leak={:?}",
            rep_ortho.max_orthogonal_complement_leak_upper
        );
        let ortho_bytes = std::fs::read(&sidecar_ortho).unwrap();
        let (_, ortho_meta) = safetensors::SafeTensors::read_metadata(&ortho_bytes).unwrap();
        assert_eq!(
            ortho_meta
                .metadata()
                .as_ref()
                .unwrap()
                .get("orthogonal_project")
                .map(String::as_str),
            Some("true")
        );
    }
}
