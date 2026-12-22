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

/// Relative convergence tolerance on the untrusted Rayleigh quotient proposal.
const POWER_ITER_REL_TOL: f64 = 1e-8;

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
/// Every shard path is validated through `resolve_shard_path` to prevent path traversal
/// and symlink escapes.
///
/// # Errors
/// Fails closed on missing/unreadable shards, path-traversal or symlink escapes, malformed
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

    Ok(())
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
        shard_leaf_hashes.push(shard_scan.leaf_hash);
        shard_attestations.push(shard_scan.attestation);
    }

    ensure!(total_tensors > 0, "checkpoint contains zero tensors");
    let merkle_root = compute_merkle_root(&shard_leaf_hashes);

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
    })
}

struct SingleShardScan {
    attestation: ShardAttestation,
    leaf_hash: [u8; 32],
    dtype_element_counts: BTreeMap<String, u64>,
    bf16_ftz_danger_count: u64,
    bf16_ftz_danger_scale_count: u64,
    bf16_ftz_danger_tensors: Vec<FtzDangerTensor>,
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

    // Stream payload sequentially in 4 MiB chunks, verifying 100% of elements via SWAR
    // and computing per-tensor + per-shard SHA-256 digests.
    let mut tensor_leaves: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    let mut bf16_ftz_danger_count = 0u64;
    let mut bf16_ftz_danger_scale_count = 0u64;
    let mut bf16_ftz_danger_tensors: Vec<FtzDangerTensor> = Vec::new();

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
    })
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

fn read_tensor_as_f32(loc: &TensorLocation, tensor_name: &str) -> Result<Vec<f32>> {
    let mut file = File::open(&loc.shard_path)
        .with_context(|| format!("opening shard {}", loc.shard_path.display()))?;
    file.seek(SeekFrom::Start(loc.file_offset))?;
    let mut raw = vec![0u8; loc.byte_len];
    file.read_exact(&mut raw)?;
    evict_page_cache(&file);

    let out = match loc.dtype {
        Dtype::BF16 => {
            ensure!(raw.len().is_multiple_of(2), "odd BF16 length");
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for pair in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([pair[0], pair[1]]);
                let v = f32::from_bits(u32::from(bits) << 16);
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
                let v = half::f16::from_bits(bits).to_f32();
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
                let v = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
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

    let mut tensors = Vec::new();
    let mut tensors_skipped = 0usize;
    let mut max_weyl = 0.0_f64;
    let mut max_schur = 0.0_f64;
    let mut max_frob = 0.0_f64;
    let mut max_rel_frob = 0.0_f64;
    let mut max_abs = 0.0_f64;

    for (name, cand_loc) in &cand_index {
        let Some(ref_loc) = ref_index.get(name) else {
            tensors_skipped += 1;
            continue;
        };
        if cand_loc.shape.len() != 2
            || cand_loc.shape != ref_loc.shape
            || cand_loc.shape[0] == 0
            || cand_loc.shape[1] == 0
            || !is_float_certifiable_dtype(cand_loc.dtype)
            || !is_float_certifiable_dtype(ref_loc.dtype)
        {
            tensors_skipped += 1;
            continue;
        }
        let rows = cand_loc.shape[0];
        let cols = cand_loc.shape[1];
        let ref_vals = read_tensor_as_f32(ref_loc, name)?;
        let cand_vals = read_tensor_as_f32(cand_loc, name)?;
        let bounds = certify_matrix_drift_f32(&ref_vals, &cand_vals, rows, cols, deflate_rank)
            .with_context(|| format!("Tier W2 drift certification failed for `{name}`"))?;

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
            reference_dtype: canonical_dtype_name(ref_loc.dtype)?.to_owned(),
            candidate_dtype: canonical_dtype_name(cand_loc.dtype)?.to_owned(),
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

fn certify_matrix_drift_f32(
    reference: &[f32],
    quantized: &[f32],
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
            let r_val = f64::from(reference[idx]);
            let q_val = f64::from(quantized[idx]);
            ensure!(
                r_val.is_finite() && q_val.is_finite(),
                "non-finite weight encountered in W2 certification"
            );

            let ref_sq = mul_down(r_val, r_val)?.max(0.0);
            ref_sq_dn = add_down(ref_sq_dn, ref_sq)?.max(0.0);

            let e_up = abs_diff_up(r_val, q_val)?;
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

    let base_spectral_upper = frobenius_upper.min(schur_spectral_upper);
    let max_rank = deflate_rank.min(rows).min(cols);
    let weyl_spectral_upper = if max_rank == 0 || max_abs_error == 0.0 {
        base_spectral_upper
    } else {
        match certified_weyl_deflation_upper(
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

fn certified_weyl_deflation_upper(
    reference: &[f32],
    quantized: &[f32],
    rows: usize,
    cols: usize,
    max_rank: usize,
    scale: f64,
    best_row: usize,
) -> Result<Option<f64>> {
    let inv_scale = 1.0 / scale;
    if !inv_scale.is_finite() || inv_scale <= 0.0 {
        return Ok(None);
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
                v_buf[k] = (f64::from(reference[row_start + k])
                    - f64::from(quantized[row_start + k]))
                    * inv_scale;
            }
        } else {
            for (k, slot) in v_buf.iter_mut().enumerate() {
                let phase = ((comp.wrapping_add(1) as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 11) as f64
                    * (1.0 / ((1u64 << 53) as f64));
                *slot = phase - 0.5;
            }
        }
        orthogonalize_twice(&mut v_buf, &v_cols);
        if !normalize_in_place(&mut v_buf) {
            break;
        }

        let mut prev_sigma = 0.0_f64;
        let mut converged_sigma = 0.0_f64;

        for iter in 0..MAX_POWER_ITERS {
            for (i, u_slot) in u_buf.iter_mut().enumerate() {
                let row_start = i * cols;
                let mut acc = 0.0_f64;
                for (k, &vk) in v_buf.iter().enumerate() {
                    let e = (f64::from(reference[row_start + k])
                        - f64::from(quantized[row_start + k]))
                        * inv_scale;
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
                for (k, v_slot) in v_buf.iter_mut().enumerate() {
                    let e = (f64::from(reference[row_start + k])
                        - f64::from(quantized[row_start + k]))
                        * inv_scale;
                    *v_slot += e * ui;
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

            if iter >= 1
                && (converged_sigma - prev_sigma).abs() <= POWER_ITER_REL_TOL * converged_sigma
            {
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

    if sigmas.is_empty() {
        return Ok(None);
    }

    let u_spec_up = certified_factor_spectral_upper(&u_cols, rows)?;
    let v_spec_up = certified_factor_spectral_upper(&v_cols, cols)?;
    let sigma_max = sigmas.iter().copied().fold(0.0_f64, f64::max);
    let er_spec_up = mul_up(mul_up(u_spec_up, sigma_max)?, v_spec_up)?;

    let rank = sigmas.len();
    let mut su_row = vec![Interval::ZERO; rank];
    let mut res_frob_sq_up = 0.0_f64;

    for (i, (ref_row, quant_row)) in reference
        .chunks_exact(cols)
        .zip(quantized.chunks_exact(cols))
        .enumerate()
    {
        for (su_slot, (&sigma_j, u_col)) in su_row.iter_mut().zip(sigmas.iter().zip(&u_cols)) {
            *su_slot = Interval::mul_points(sigma_j, u_col[i])?;
        }
        for (k, (&r_val, &q_val)) in ref_row.iter().zip(quant_row).enumerate() {
            let mut res = Interval::sub_points(f64::from(r_val), f64::from(q_val))?;
            for (su, v_col) in su_row.iter().zip(&v_cols) {
                res = res.sub(su.mul_point(v_col[k])?)?;
            }
            let mag = res.abs_upper();
            res_frob_sq_up = add_up(res_frob_sq_up, mul_up(mag, mag)?)?;
        }
    }

    let res_frob_up = sqrt_up(res_frob_sq_up)?;
    Ok(Some(add_up(er_spec_up, res_frob_up)?))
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
    fn supports_unindexed_shards_and_rejects_truncation_and_symlink_escape() {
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

        // 3. Symlink escaping model_dir fails closed on Unix.
        #[cfg(unix)]
        {
            let outside = TempCheckpointDir::new("outside");
            let outside_shard = outside.path().join("secret.safetensors");
            write_safetensors_file(
                &outside_shard,
                &[("s", "BF16", &[2], &bf16_bytes(&[0x3f80, 0x3f80]))],
            );
            let linked = TempCheckpointDir::new("symlink-escape");
            std::os::unix::fs::symlink(&outside_shard, linked.path().join("model.safetensors"))
                .unwrap();
            let err =
                verify_checkpoint_weights(linked.path(), &VerifyWeightsOptions::new()).unwrap_err();
            assert!(
                err.to_string().contains("resolves outside model directory"),
                "{err:#}"
            );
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
}
