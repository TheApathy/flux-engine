// SPDX-License-Identifier: AGPL-3.0-only

//! Live Progressive-BF16 (`FLXP01`) runtime weight store and exactness oracle bridge.
//!
//! Stores two-plane lossless weights per tensor:
//! - **Plane 0** (quantized fast-path payload, e.g. `~4.5 bpw` ModelOpt `NVFP4`): always kept
//!   resident in host RAM for zero-I/O fast-path inference.
//! - **Plane 1** (lossless BF16 residual payload, e.g. ordered-BF16 ZigZag / `tANS` streams):
//!   backed by either [`ProgressiveBacking::InRam`] (zero disk I/O during escalation, ideal for
//!   `27B-35B` models on a 128 GiB Spark) or [`ProgressiveBacking::NvmeSparseMoE`] (thread-safe
//!   positional `pread` streaming into a bounded deterministic LRU cache with per-read SHA-256
//!   verification, ideal for `130B-320B` sparse MoE models on a single Spark).
//!
//! [`ProgressiveStoreOracle`] bridges [`ProgressiveWeightStore`] directly into
//! [`crate::sampler::progressive_exact::ProgressiveExactnessController`] via [`Plane1ExactOracle`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
#[cfg(not(unix))]
use parking_lot::Mutex;
use ring::digest::{Context as DigestContext, SHA256};
use serde::{Deserialize, Serialize};

use crate::sampler::progressive_exact::Plane1ExactOracle;

/// Magic header identifying a `FLXP01` Progressive-BF16 binary archive.
pub const FLXP_MAGIC: &[u8; 8] = b"FLXP01\0\0";

/// Supported `FLXP01` wire format version.
pub const FLXP_FORMAT_VERSION: u32 = 1;

/// Maximum number of tensor entries admitted in a single `FLXP01` archive.
pub const MAX_FLXP_TENSORS: usize = 65_536;

/// Maximum serialized manifest byte length admitted in a `FLXP01` archive (`64 MiB`).
pub const MAX_FLXP_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Maximum UTF-8 byte length of a single tensor name inside a `FLXP01` manifest.
pub const MAX_FLXP_TENSOR_NAME_BYTES: usize = 4096;

/// Byte alignment applied to on-disk Plane-0, Plane-1, and manifest sections.
pub const FLXP_PAYLOAD_ALIGNMENT: u64 = 64;

/// Environment variable toggling Progressive-BF16 runtime exactness (`0`/`1`/`in_ram`/`nvme`).
pub const PROGRESSIVE_EXACT_ENV: &str = "ATLAS_PROGRESSIVE_EXACT";

/// Environment variable pointing to the `FLXP01` Progressive-BF16 archive path.
pub const PROGRESSIVE_PACK_ENV: &str = "ATLAS_PROGRESSIVE_PACK";

/// Environment variable setting the `NvmeSparseMoE` Plane-1 LRU cache budget in MiB.
pub const PROGRESSIVE_CACHE_MIB_ENV: &str = "ATLAS_PROGRESSIVE_CACHE_MIB";

/// Fixed byte length of the `FLXP01` preamble at file offset `0`:
/// `magic(8) + version(4) + flags(4) + tensor_count(8) + manifest_offset(8) + manifest_len(8) + manifest_sha256(32)`.
const FLXP_PREAMBLE_BYTES: usize = 72;

/// Streaming read/write chunk size for SHA-256 hashing and pack assembly (`64 KiB`).
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Largest buffer [`ProgressivePackManifest::verify_archive`] holds while re-reading payloads.
const VERIFY_CHUNK_BYTES: usize = 1024 * 1024;

/// Default NVMe Plane-1 LRU cache budget when `ATLAS_PROGRESSIVE_EXACT=nvme` omits cache size (`2 GiB`).
const DEFAULT_NVME_CACHE_MIB: usize = 2048;

/// Frame magic for self-contained raw ordered-BF16 ZigZag Plane-1 payloads.
const ORDERED_RESIDUAL_MAGIC: &[u8; 4] = b"OB16";

// ──────────────────────────────────────────────────────────────────────────────
// Self-Contained Exact Bit-Level Ordered-BF16 / ZigZag Residual Primitives
// ──────────────────────────────────────────────────────────────────────────────

/// Convert a `BF16` bit pattern to its exact `f32` value.
#[inline]
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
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

/// Map a `BF16` bit pattern bijectively to a monotone-ordered `i16`.
///
/// Adjacent finite `BF16` values differ by exactly `±1`, including across signed zero:
/// `-min_subnormal -> -2`, `-0.0 -> -1`, `+0.0 -> 0`, `+min_subnormal -> +1`.
/// Forms an exact bijection with [`ordered_i16_to_bf16`] over all `65,536` `u16` patterns.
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

/// Exact inverse of [`zigzag_encode_i16`] over all `65,536` `u16` values.
#[inline]
#[must_use]
pub const fn zigzag_decode_u16(zz: u16) -> i16 {
    ((zz >> 1) as i16) ^ -((zz & 1) as i16)
}

/// Encode a bit-exact split `(zz_lo, zz_hi)` Plane-1 residual frame between `exact_bf16` and `plane0_bf16`.
///
/// Layout: `b"OB16"` (4B) + `elem_count: u64 LE` (8B) + `zz_lo[elem_count]` + `zz_hi[elem_count]`.
///
/// # Errors
/// Returns an error if `exact_bf16` and `plane0_bf16` have different lengths or byte length overflows.
pub fn encode_ordered_bf16_residual_plane1(
    exact_bf16: &[u16],
    plane0_bf16: &[u16],
) -> Result<Vec<u8>> {
    ensure!(
        exact_bf16.len() == plane0_bf16.len(),
        "residual encoding length mismatch: exact={} vs plane0={}",
        exact_bf16.len(),
        plane0_bf16.len()
    );
    let n = exact_bf16.len();
    let payload_bytes = n
        .checked_mul(2)
        .and_then(|b| b.checked_add(12))
        .context("ordered BF16 residual byte length overflow")?;
    let mut out = Vec::with_capacity(payload_bytes);
    out.extend_from_slice(ORDERED_RESIDUAL_MAGIC);
    out.extend_from_slice(&(n as u64).to_le_bytes());

    let lo_start = out.len();
    out.resize(payload_bytes, 0);
    let (lo_plane, hi_plane) = out[lo_start..].split_at_mut(n);

    for i in 0..n {
        let delta =
            bf16_to_ordered_i16(exact_bf16[i]).wrapping_sub(bf16_to_ordered_i16(plane0_bf16[i]));
        let zz = zigzag_encode_i16(delta);
        lo_plane[i] = (zz & 0xFF) as u8;
        hi_plane[i] = (zz >> 8) as u8;
    }
    Ok(out)
}

/// Reconstruct exact original `BF16` bit patterns from `plane0_bf16` and a framed Plane-1 residual.
///
/// Guaranteed to reproduce `exact_bf16` with zero differing bits across all `65,536` `BF16` bit
/// patterns (including `±0.0`, subnormals, `±Inf`, and every `NaN` payload).
///
/// # Errors
/// Returns an error if `plane1_frame` has an invalid magic header, length mismatch, or truncation.
pub fn reconstruct_bf16_from_ordered_residual(
    plane0_bf16: &[u16],
    plane1_frame: &[u8],
) -> Result<Vec<u16>> {
    ensure!(
        plane1_frame.len() >= 12,
        "ordered BF16 residual frame truncated: {} bytes < 12",
        plane1_frame.len()
    );
    ensure!(
        &plane1_frame[..4] == ORDERED_RESIDUAL_MAGIC,
        "invalid ordered BF16 residual frame magic"
    );
    let count_u64 = u64::from_le_bytes(
        plane1_frame[4..12]
            .try_into()
            .expect("8-byte slice for elem_count"),
    );
    let n = usize::try_from(count_u64)
        .context("ordered BF16 residual element count overflows usize")?;
    ensure!(
        n == plane0_bf16.len(),
        "ordered BF16 residual element count {n} != plane0 length {}",
        plane0_bf16.len()
    );
    let expected_len = n
        .checked_mul(2)
        .and_then(|b| b.checked_add(12))
        .context("ordered BF16 residual expected length overflow")?;
    ensure!(
        plane1_frame.len() == expected_len,
        "ordered BF16 residual frame length {} != expected {expected_len}",
        plane1_frame.len()
    );

    let (lo_plane, hi_plane) = plane1_frame[12..].split_at(n);
    let mut exact = Vec::with_capacity(n);
    for i in 0..n {
        let zz = u16::from(lo_plane[i]) | (u16::from(hi_plane[i]) << 8);
        let delta = zigzag_decode_u16(zz);
        let ord = bf16_to_ordered_i16(plane0_bf16[i]).wrapping_add(delta);
        exact.push(ordered_i16_to_bf16(ord));
    }
    Ok(exact)
}

// ──────────────────────────────────────────────────────────────────────────────
// Environment Variable Configuration Helper
// ──────────────────────────────────────────────────────────────────────────────

/// Parsed runtime configuration from `ATLAS_PROGRESSIVE_*` environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressiveEnvConfig {
    /// Path to the `FLXP01` archive (`ATLAS_PROGRESSIVE_PACK`).
    pub pack_path: PathBuf,
    /// Selected Plane-1 residency mode (`InRam` or `NvmeSparseMoE`).
    pub backing: ProgressiveBacking,
}

impl ProgressiveEnvConfig {
    /// Read and validate `ATLAS_PROGRESSIVE_*` environment variables.
    ///
    /// Returns `Ok(None)` when [`PROGRESSIVE_EXACT_ENV`] is unset or explicitly disabled.
    ///
    /// # Errors
    /// Returns an error if progressive exactness is enabled with an unrecognized mode, missing
    /// [`PROGRESSIVE_PACK_ENV`], or invalid [`PROGRESSIVE_CACHE_MIB_ENV`].
    pub fn from_env() -> Result<Option<Self>> {
        let exact = std::env::var(PROGRESSIVE_EXACT_ENV).ok();
        let pack = std::env::var(PROGRESSIVE_PACK_ENV).ok();
        let cache_mib = std::env::var(PROGRESSIVE_CACHE_MIB_ENV).ok();
        parse_progressive_env(exact.as_deref(), pack.as_deref(), cache_mib.as_deref())
    }
}

/// Pure parser for `ATLAS_PROGRESSIVE_*` environment variable values.
///
/// # Errors
/// Fails closed on unknown mode strings, missing pack path when enabled, or invalid/overflowing
/// cache budget MiB values.
pub fn parse_progressive_env(
    exact_val: Option<&str>,
    pack_val: Option<&str>,
    cache_mib_val: Option<&str>,
) -> Result<Option<ProgressiveEnvConfig>> {
    let Some(raw_mode) = exact_val.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let mode_lower = raw_mode.to_ascii_lowercase();
    enum EnvMode {
        Disabled,
        Auto,
        InRam,
        Nvme,
    }
    let mode = match mode_lower.as_str() {
        "0" | "false" | "off" | "no" => EnvMode::Disabled,
        "1" | "true" | "on" | "yes" => EnvMode::Auto,
        "ram" | "in_ram" | "inram" => EnvMode::InRam,
        "nvme" | "nvme_sparse_moe" | "sparse_moe" | "ssd" => EnvMode::Nvme,
        _ => bail!(
            "unrecognized {PROGRESSIVE_EXACT_ENV} value '{raw_mode}' (expected 0/1/in_ram/nvme)"
        ),
    };
    if matches!(mode, EnvMode::Disabled) {
        return Ok(None);
    }

    let pack_str = pack_val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| {
            format!(
                "{PROGRESSIVE_EXACT_ENV} is enabled but {PROGRESSIVE_PACK_ENV} is unset or empty"
            )
        })?;

    let parsed_cache_bytes = match cache_mib_val.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw_mib) => {
            let mib: usize = raw_mib.parse().with_context(|| {
                format!("invalid {PROGRESSIVE_CACHE_MIB_ENV} value '{raw_mib}': expected non-negative integer MiB")
            })?;
            let bytes = mib.checked_mul(1024 * 1024).with_context(|| {
                format!("{PROGRESSIVE_CACHE_MIB_ENV}={mib} overflows usize bytes")
            })?;
            Some(bytes)
        }
        None => None,
    };

    let backing = match mode {
        EnvMode::Disabled => unreachable!("disabled mode returned early"),
        EnvMode::InRam => ProgressiveBacking::InRam,
        EnvMode::Nvme => ProgressiveBacking::NvmeSparseMoE {
            cache_budget_bytes: parsed_cache_bytes.unwrap_or(DEFAULT_NVME_CACHE_MIB * 1024 * 1024),
        },
        EnvMode::Auto => match parsed_cache_bytes {
            Some(cache_budget_bytes) => ProgressiveBacking::NvmeSparseMoE { cache_budget_bytes },
            None => ProgressiveBacking::InRam,
        },
    };

    Ok(Some(ProgressiveEnvConfig {
        pack_path: PathBuf::from(pack_str),
        backing,
    }))
}

// ──────────────────────────────────────────────────────────────────────────────
// FLXP01 Binary Format Structures, Writer, and Manifest Reader
// ──────────────────────────────────────────────────────────────────────────────

/// Metadata and on-disk location of one two-plane tensor inside a `FLXP01` archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressiveTensorEntry {
    /// Canonical tensor name (unique within an archive).
    pub name: String,
    /// Matrix row count (`N >= 1`).
    pub rows: u32,
    /// Matrix column count (`K >= 1`).
    pub cols: u32,
    /// Optional transformer layer index (`None` for global tensors like embeddings or LM head).
    pub layer_idx: Option<u32>,
    /// Optional routed MoE expert index within `layer_idx` (`None` for dense/shared tensors).
    pub expert_id: Option<u32>,
    /// Absolute byte offset of the Plane-0 payload in the `FLXP01` file.
    pub plane0_offset: u64,
    /// Byte length of the Plane-0 payload.
    pub plane0_len: u64,
    /// SHA-256 digest authenticating the Plane-0 payload bytes.
    pub plane0_sha256: [u8; 32],
    /// Absolute byte offset of the Plane-1 payload in the `FLXP01` file.
    pub plane1_offset: u64,
    /// Byte length of the Plane-1 payload.
    pub plane1_len: u64,
    /// SHA-256 digest authenticating the Plane-1 payload bytes.
    pub plane1_sha256: [u8; 32],
    /// Plane-0 storage rate in bits per weight.
    pub plane0_bpw: f32,
    /// Plane-1 storage rate in bits per weight.
    pub plane1_bpw: f32,
    /// Certified Plane-0 elementwise `l_inf` drift bound `||W - W_plane0||_inf` for `margin_cert.rs`.
    pub certified_delta_w_inf: f32,
    /// Certified Plane-0 Frobenius drift bound `||W - W_plane0||_F` for `margin_cert.rs`.
    pub certified_delta_w_frob: f32,
}

impl ProgressiveTensorEntry {
    /// Returns `true` iff this tensor belongs to a routed MoE expert (`layer_idx` and `expert_id` set).
    #[inline]
    #[must_use]
    pub const fn is_moe_expert(&self) -> bool {
        self.layer_idx.is_some() && self.expert_id.is_some()
    }

    /// Logical matrix element count (`u64::from(rows) * u64::from(cols)`).
    #[inline]
    #[must_use]
    pub const fn num_elements(&self) -> u64 {
        (self.rows as u64) * (self.cols as u64)
    }
}

/// Caller-supplied tensor metadata passed to [`ProgressivePackWriter`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProgressiveTensorSpec {
    /// Canonical tensor name (non-empty, unique within the archive).
    pub name: String,
    /// Matrix row count (`N >= 1`).
    pub rows: u32,
    /// Matrix column count (`K >= 1`).
    pub cols: u32,
    /// Optional transformer layer index (`None` for global tensors).
    pub layer_idx: Option<u32>,
    /// Optional MoE expert index within `layer_idx` (`None` for dense tensors).
    pub expert_id: Option<u32>,
    /// Plane-0 storage rate in bits per weight (finite, `>= 0.0`).
    pub plane0_bpw: f32,
    /// Plane-1 storage rate in bits per weight (finite, `>= 0.0`).
    pub plane1_bpw: f32,
    /// Certified Plane-0 `l_inf` weight error bound (finite, `>= 0.0`).
    pub certified_delta_w_inf: f32,
    /// Certified Plane-0 Frobenius weight error bound (finite, `>= 0.0`).
    pub certified_delta_w_frob: f32,
}

impl ProgressiveTensorSpec {
    /// Construct a spec for a dense or global tensor (`expert_id = None`).
    #[must_use]
    pub fn dense(name: impl Into<String>, rows: u32, cols: u32, layer_idx: Option<u32>) -> Self {
        Self {
            name: name.into(),
            rows,
            cols,
            layer_idx,
            expert_id: None,
            plane0_bpw: 0.0,
            plane1_bpw: 0.0,
            certified_delta_w_inf: 0.0,
            certified_delta_w_frob: 0.0,
        }
    }

    /// Construct a spec for a routed MoE expert tensor at `(layer_idx, expert_id)`.
    #[must_use]
    pub fn moe_expert(
        name: impl Into<String>,
        rows: u32,
        cols: u32,
        layer_idx: u32,
        expert_id: u32,
    ) -> Self {
        Self {
            name: name.into(),
            rows,
            cols,
            layer_idx: Some(layer_idx),
            expert_id: Some(expert_id),
            plane0_bpw: 0.0,
            plane1_bpw: 0.0,
            certified_delta_w_inf: 0.0,
            certified_delta_w_frob: 0.0,
        }
    }

    /// Attach Plane-0 and Plane-1 bits-per-weight figures.
    #[must_use]
    pub const fn with_bpw(mut self, plane0_bpw: f32, plane1_bpw: f32) -> Self {
        self.plane0_bpw = plane0_bpw;
        self.plane1_bpw = plane1_bpw;
        self
    }

    /// Attach certified Plane-0 drift bounds for `margin_cert.rs`.
    #[must_use]
    pub const fn with_certified_drift(
        mut self,
        certified_delta_w_inf: f32,
        certified_delta_w_frob: f32,
    ) -> Self {
        self.certified_delta_w_inf = certified_delta_w_inf;
        self.certified_delta_w_frob = certified_delta_w_frob;
        self
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.name.is_empty(),
            "FLXP01 tensor name must not be empty"
        );
        ensure!(
            self.name.len() <= MAX_FLXP_TENSOR_NAME_BYTES,
            "FLXP01 tensor name '{}' length {} exceeds {MAX_FLXP_TENSOR_NAME_BYTES}-byte limit",
            self.name,
            self.name.len()
        );
        ensure!(
            self.rows > 0 && self.cols > 0,
            "FLXP01 tensor '{}' has invalid zero dimension [{}, {}]",
            self.name,
            self.rows,
            self.cols
        );
        validate_non_negative_finite_f32(&self.name, "plane0_bpw", self.plane0_bpw)?;
        validate_non_negative_finite_f32(&self.name, "plane1_bpw", self.plane1_bpw)?;
        validate_non_negative_finite_f32(
            &self.name,
            "certified_delta_w_inf",
            self.certified_delta_w_inf,
        )?;
        validate_non_negative_finite_f32(
            &self.name,
            "certified_delta_w_frob",
            self.certified_delta_w_frob,
        )?;
        Ok(())
    }
}

fn validate_non_negative_finite_f32(tensor_name: &str, field: &str, value: f32) -> Result<()> {
    ensure!(
        value.is_finite() && value >= 0.0,
        "FLXP01 tensor '{tensor_name}' has invalid {field}={value} (must be finite and >= 0.0)"
    );
    Ok(())
}

/// Fast header-only manifest parsed from a `FLXP01` binary archive.
///
/// Validates the 72-byte preamble, manifest SHA-256 checksum, bounded tensor/header limits,
/// checked offset+length arithmetic, unique tensor names, and pairwise-disjoint payload ranges
/// without reading any Plane-0 or Plane-1 tensor payloads.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgressivePackManifest {
    version: u32,
    file_len: u64,
    manifest_offset: u64,
    manifest_len: u64,
    manifest_sha256: [u8; 32],
    entries: Vec<ProgressiveTensorEntry>,
    index_by_name: HashMap<String, usize>,
}

impl ProgressivePackManifest {
    /// Open `path` and parse only its `FLXP01` preamble and manifest table.
    ///
    /// # Errors
    /// Fails closed on I/O errors, non-regular files, bad magic/version/flags, oversized header
    /// or tensor counts, manifest SHA-256 mismatch, checked-arithmetic overflow, out-of-bounds
    /// or overlapping payload ranges, duplicate names, or invalid metadata floats.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open FLXP01 archive {}", path.display()))?;
        Self::from_file(&file)
            .with_context(|| format!("failed to parse FLXP01 manifest {}", path.display()))
    }

    /// Authenticate the whole archive (manifest plus every Plane-0 and Plane-1 payload)
    /// without keeping any payload in memory.
    ///
    /// Use this to check an archive. [`ProgressiveWeightStore::open`] is for serving from it and
    /// keeps the payloads resident, which on a unified-memory host costs the size of the archive.
    ///
    /// # Errors
    /// Fails for anything [`Self::open`] rejects, for an unreadable payload, and for a payload
    /// whose SHA-256 differs from the manifest.
    pub fn verify_archive(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open FLXP01 archive {}", path.display()))?;
        let manifest = Self::from_file(&file)
            .with_context(|| format!("failed to parse FLXP01 manifest {}", path.display()))?;
        let reader = PositionalFileReader::new(file);
        let mut buf = vec![0u8; VERIFY_CHUNK_BYTES];
        for entry in manifest.entries() {
            for (plane, offset, len, sha256) in [
                (
                    "plane0",
                    entry.plane0_offset,
                    entry.plane0_len,
                    &entry.plane0_sha256,
                ),
                (
                    "plane1",
                    entry.plane1_offset,
                    entry.plane1_len,
                    &entry.plane1_sha256,
                ),
            ] {
                let actual = hash_blob(&reader, &mut buf, offset, len).with_context(|| {
                    format!(
                        "failed to read FLXP01 tensor '{}' {plane} ({len} bytes at offset {offset})",
                        entry.name
                    )
                })?;
                ensure_blob_sha256(&entry.name, plane, &actual, sha256)?;
            }
        }
        Ok(manifest)
    }

    fn from_file(file: &File) -> Result<Self> {
        let metadata = file
            .metadata()
            .context("failed to stat FLXP01 archive file")?;
        ensure!(
            metadata.is_file(),
            "refusing to open non-regular FLXP01 archive path"
        );
        let file_len = metadata.len();
        ensure!(
            file_len >= FLXP_PREAMBLE_BYTES as u64,
            "FLXP01 archive truncated: {file_len} bytes < {FLXP_PREAMBLE_BYTES}-byte preamble"
        );

        let reader = PositionalFileReader::new(
            file.try_clone()
                .context("failed to clone FLXP01 file descriptor for manifest read")?,
        );
        let mut preamble = [0u8; FLXP_PREAMBLE_BYTES];
        reader
            .read_exact_at(&mut preamble, 0)
            .context("failed to read FLXP01 preamble")?;

        ensure!(
            &preamble[0..8] == FLXP_MAGIC,
            "invalid FLXP01 magic bytes: expected {FLXP_MAGIC:?}, got {:?}",
            &preamble[0..8]
        );
        let version = u32::from_le_bytes(preamble[8..12].try_into().expect("4 bytes"));
        ensure!(
            version == FLXP_FORMAT_VERSION,
            "unsupported FLXP01 version {version} (expected {FLXP_FORMAT_VERSION})"
        );
        let flags = u32::from_le_bytes(preamble[12..16].try_into().expect("4 bytes"));
        ensure!(
            flags == 0,
            "unsupported non-zero FLXP01 preamble flags: 0x{flags:08x}"
        );

        let tensor_count_u64 = u64::from_le_bytes(preamble[16..24].try_into().expect("8 bytes"));
        let tensor_count =
            usize::try_from(tensor_count_u64).context("FLXP01 tensor count overflows usize")?;
        ensure!(
            tensor_count <= MAX_FLXP_TENSORS,
            "FLXP01 tensor count {tensor_count} exceeds limit {MAX_FLXP_TENSORS}"
        );

        let manifest_offset = u64::from_le_bytes(preamble[24..32].try_into().expect("8 bytes"));
        let manifest_len_u64 = u64::from_le_bytes(preamble[32..40].try_into().expect("8 bytes"));
        let manifest_len =
            usize::try_from(manifest_len_u64).context("FLXP01 manifest length overflows usize")?;
        ensure!(
            manifest_len <= MAX_FLXP_HEADER_BYTES,
            "FLXP01 manifest length {manifest_len} exceeds {MAX_FLXP_HEADER_BYTES}-byte limit"
        );
        ensure!(
            manifest_offset >= FLXP_PREAMBLE_BYTES as u64,
            "FLXP01 manifest offset {manifest_offset} overlaps {FLXP_PREAMBLE_BYTES}-byte preamble"
        );
        let manifest_end = manifest_offset
            .checked_add(manifest_len_u64)
            .context("FLXP01 manifest offset + length overflows u64")?;
        ensure!(
            manifest_end <= file_len,
            "FLXP01 manifest [{manifest_offset}, {manifest_end}) runs past EOF ({file_len})"
        );
        ensure!(
            manifest_end == file_len,
            "FLXP01 archive has {} trailing bytes past manifest end {manifest_end}",
            file_len - manifest_end
        );

        let mut expected_manifest_sha256 = [0u8; 32];
        expected_manifest_sha256.copy_from_slice(&preamble[40..72]);

        let mut manifest_bytes = vec![0u8; manifest_len];
        reader
            .read_exact_at(&mut manifest_bytes, manifest_offset)
            .context("failed to read FLXP01 manifest table")?;
        let actual_manifest_sha256 = sha256_bytes(&manifest_bytes);
        ensure!(
            actual_manifest_sha256 == expected_manifest_sha256,
            "FLXP01 manifest SHA-256 mismatch"
        );

        let entries =
            parse_manifest_entries(&manifest_bytes, tensor_count, manifest_offset, file_len)?;
        Self::from_validated_parts(
            version,
            file_len,
            manifest_offset,
            manifest_len_u64,
            expected_manifest_sha256,
            entries,
        )
    }

    fn from_validated_parts(
        version: u32,
        file_len: u64,
        manifest_offset: u64,
        manifest_len: u64,
        manifest_sha256: [u8; 32],
        entries: Vec<ProgressiveTensorEntry>,
    ) -> Result<Self> {
        let mut index_by_name = HashMap::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            ensure!(
                index_by_name.insert(entry.name.clone(), idx).is_none(),
                "duplicate FLXP01 tensor entry '{}'",
                entry.name
            );
        }
        Ok(Self {
            version,
            file_len,
            manifest_offset,
            manifest_len,
            manifest_sha256,
            entries,
            index_by_name,
        })
    }

    /// Format version recorded in the preamble (`1`).
    #[inline]
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Exact total file length in bytes.
    #[inline]
    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// File offset where the serialized manifest table begins.
    #[inline]
    #[must_use]
    pub const fn manifest_offset(&self) -> u64 {
        self.manifest_offset
    }

    /// Byte length of the serialized manifest table.
    #[inline]
    #[must_use]
    pub const fn manifest_len(&self) -> u64 {
        self.manifest_len
    }

    /// SHA-256 digest authenticating the manifest table.
    #[inline]
    #[must_use]
    pub const fn manifest_sha256(&self) -> [u8; 32] {
        self.manifest_sha256
    }

    /// All tensor entries in archive declaration order.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[ProgressiveTensorEntry] {
        &self.entries
    }

    /// Number of tensors stored in the archive.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the archive contains zero tensors.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up a tensor entry by exact name.
    #[inline]
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ProgressiveTensorEntry> {
        let &idx = self.index_by_name.get(name)?;
        self.entries.get(idx)
    }

    /// Checked sum of all Plane-0 payload byte lengths.
    ///
    /// # Errors
    /// Returns an error if the sum overflows `u64`.
    pub fn total_plane0_bytes(&self) -> Result<u64> {
        self.entries
            .iter()
            .try_fold(0u64, |acc, e| acc.checked_add(e.plane0_len))
            .context("FLXP01 total Plane-0 byte count overflows u64")
    }

    /// Checked sum of all Plane-1 payload byte lengths.
    ///
    /// # Errors
    /// Returns an error if the sum overflows `u64`.
    pub fn total_plane1_bytes(&self) -> Result<u64> {
        self.entries
            .iter()
            .try_fold(0u64, |acc, e| acc.checked_add(e.plane1_len))
            .context("FLXP01 total Plane-1 byte count overflows u64")
    }

    /// Maximum certified Plane-0 `l_inf` drift across all tensors (`0.0` if empty).
    #[must_use]
    pub fn max_certified_delta_w_inf(&self) -> f32 {
        self.entries
            .iter()
            .map(|e| e.certified_delta_w_inf)
            .fold(0.0_f32, f32::max)
    }

    /// Maximum certified Plane-0 Frobenius drift across all tensors (`0.0` if empty).
    #[must_use]
    pub fn max_certified_delta_w_frob(&self) -> f32 {
        self.entries
            .iter()
            .map(|e| e.certified_delta_w_frob)
            .fold(0.0_f32, f32::max)
    }

    /// Iterator over all MoE expert entries matching `(layer_idx, expert_id)`.
    pub fn moe_expert_entries(
        &self,
        layer_idx: u32,
        expert_id: u32,
    ) -> impl Iterator<Item = &ProgressiveTensorEntry> {
        self.entries.iter().filter(move |entry| {
            entry.layer_idx == Some(layer_idx) && entry.expert_id == Some(expert_id)
        })
    }
}

/// Streaming single-pass writer for `FLXP01` Progressive-BF16 binary archives.
///
/// Writes a zeroed preamble placeholder, streams each tensor's Plane-0 and Plane-1 payloads to
/// disk while computing per-plane SHA-256 digests on the fly, writes the authenticated manifest
/// table at the tail, and finalizes the `FLXP01` preamble atomically on [`Self::finish`].
pub struct ProgressivePackWriter {
    writer: BufWriter<File>,
    cursor: u64,
    entries: Vec<ProgressiveTensorEntry>,
    seen_names: HashSet<String>,
}

impl fmt::Debug for ProgressivePackWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProgressivePackWriter")
            .field("cursor", &self.cursor)
            .field("entries_written", &self.entries.len())
            .finish()
    }
}

impl ProgressivePackWriter {
    /// Create a new `FLXP01` archive at `path`, truncating any existing file.
    ///
    /// # Errors
    /// Returns an error if creating the file or writing the preamble placeholder fails.
    pub fn create(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("failed to create FLXP01 archive {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&[0u8; FLXP_PREAMBLE_BYTES])
            .context("failed to write FLXP01 preamble placeholder")?;
        Ok(Self {
            writer,
            cursor: FLXP_PREAMBLE_BYTES as u64,
            entries: Vec::new(),
            seen_names: HashSet::new(),
        })
    }

    /// Append one tensor's Plane-0 and Plane-1 byte slices to the archive.
    ///
    /// Computes SHA-256 digests for both planes and validates all metadata before writing.
    ///
    /// # Errors
    /// Returns an error if `spec` is invalid, the tensor name is duplicated, tensor count exceeds
    /// [`MAX_FLXP_TENSORS`], offset arithmetic overflows, or an I/O write fails.
    pub fn append_tensor(
        &mut self,
        spec: ProgressiveTensorSpec,
        plane0: &[u8],
        plane1: &[u8],
    ) -> Result<&ProgressiveTensorEntry> {
        let mut p0 = plane0;
        let mut p1 = plane1;
        self.append_tensor_readers(spec, &mut p0, &mut p1)
    }

    /// Stream one tensor's Plane-0 and Plane-1 payloads from arbitrary [`Read`] sources.
    ///
    /// Uses a fixed 64 KiB buffer so multi-gigabyte tensors stream in constant host memory.
    ///
    /// # Errors
    /// Returns an error if `spec` is invalid, tensor count exceeds [`MAX_FLXP_TENSORS`], the
    /// name is duplicated, offset arithmetic overflows, or an I/O read/write fails.
    pub fn append_tensor_readers<R0: Read, R1: Read>(
        &mut self,
        spec: ProgressiveTensorSpec,
        mut plane0: R0,
        mut plane1: R1,
    ) -> Result<&ProgressiveTensorEntry> {
        ensure!(
            self.entries.len() < MAX_FLXP_TENSORS,
            "FLXP01 archive reached maximum tensor limit ({MAX_FLXP_TENSORS})"
        );
        spec.validate()?;
        ensure!(
            !self.seen_names.contains(&spec.name),
            "duplicate FLXP01 tensor name '{}'",
            spec.name
        );

        self.align_to(FLXP_PAYLOAD_ALIGNMENT)?;
        let plane0_offset = self.cursor;
        let (plane0_len, plane0_sha256) = self.stream_and_hash(&mut plane0)?;

        self.align_to(FLXP_PAYLOAD_ALIGNMENT)?;
        let plane1_offset = self.cursor;
        let (plane1_len, plane1_sha256) = self.stream_and_hash(&mut plane1)?;

        self.seen_names.insert(spec.name.clone());
        self.entries.push(ProgressiveTensorEntry {
            name: spec.name,
            rows: spec.rows,
            cols: spec.cols,
            layer_idx: spec.layer_idx,
            expert_id: spec.expert_id,
            plane0_offset,
            plane0_len,
            plane0_sha256,
            plane1_offset,
            plane1_len,
            plane1_sha256,
            plane0_bpw: spec.plane0_bpw,
            plane1_bpw: spec.plane1_bpw,
            certified_delta_w_inf: spec.certified_delta_w_inf,
            certified_delta_w_frob: spec.certified_delta_w_frob,
        });
        Ok(self.entries.last().expect("entry was just pushed"))
    }

    /// Write the authenticated manifest table, commit the `FLXP01` preamble, and flush to disk.
    ///
    /// # Errors
    /// Returns an error if the serialized manifest exceeds [`MAX_FLXP_HEADER_BYTES`], offset
    /// arithmetic overflows, or flushing/seeking fails.
    pub fn finish(mut self) -> Result<ProgressivePackManifest> {
        self.align_to(FLXP_PAYLOAD_ALIGNMENT)?;
        let manifest_offset = self.cursor;
        let manifest_bytes = serialize_manifest_entries(&self.entries)?;
        ensure!(
            manifest_bytes.len() <= MAX_FLXP_HEADER_BYTES,
            "FLXP01 manifest length {} exceeds {MAX_FLXP_HEADER_BYTES}-byte limit",
            manifest_bytes.len()
        );
        let manifest_len = manifest_bytes.len() as u64;
        let manifest_sha256 = sha256_bytes(&manifest_bytes);

        self.writer
            .write_all(&manifest_bytes)
            .context("failed to write FLXP01 manifest table")?;
        let file_len = manifest_offset
            .checked_add(manifest_len)
            .context("FLXP01 final file length overflows u64")?;
        self.cursor = file_len;
        self.writer
            .flush()
            .context("failed to flush FLXP01 archive before committing preamble")?;

        let mut file = self
            .writer
            .into_inner()
            .map_err(|err| err.into_error())
            .context("failed to recover FLXP01 file handle")?;

        let preamble = encode_preamble(
            self.entries.len() as u64,
            manifest_offset,
            manifest_len,
            &manifest_sha256,
        );
        file.seek(SeekFrom::Start(0))
            .context("failed to seek to FLXP01 preamble")?;
        file.write_all(&preamble)
            .context("failed to commit FLXP01 preamble")?;
        file.flush().context("failed to flush FLXP01 preamble")?;

        ProgressivePackManifest::from_validated_parts(
            FLXP_FORMAT_VERSION,
            file_len,
            manifest_offset,
            manifest_len,
            manifest_sha256,
            self.entries,
        )
    }

    fn align_to(&mut self, alignment: u64) -> Result<()> {
        let rem = self.cursor % alignment;
        if rem == 0 {
            return Ok(());
        }
        let pad = alignment - rem;
        let pad_usize = usize::try_from(pad).context("FLXP01 alignment pad overflows usize")?;
        const ZEROS: [u8; 64] = [0u8; 64];
        ensure!(
            pad_usize <= ZEROS.len(),
            "FLXP01 alignment pad {pad_usize} exceeds zero pad buffer"
        );
        self.writer
            .write_all(&ZEROS[..pad_usize])
            .context("failed to write FLXP01 alignment padding")?;
        self.cursor = self
            .cursor
            .checked_add(pad)
            .context("FLXP01 cursor overflow during alignment")?;
        Ok(())
    }

    fn stream_and_hash<R: Read>(&mut self, reader: &mut R) -> Result<(u64, [u8; 32])> {
        let mut ctx = DigestContext::new(&SHA256);
        let mut buf = [0u8; STREAM_CHUNK_BYTES];
        let mut total = 0u64;
        loop {
            let n = reader
                .read(&mut buf)
                .context("failed to read payload bytes for FLXP01 writer")?;
            if n == 0 {
                break;
            }
            let chunk = &buf[..n];
            ctx.update(chunk);
            self.writer
                .write_all(chunk)
                .context("failed to write payload bytes to FLXP01 archive")?;
            let n_u64 = n as u64;
            total = total
                .checked_add(n_u64)
                .context("FLXP01 tensor payload length overflows u64")?;
            self.cursor = self
                .cursor
                .checked_add(n_u64)
                .context("FLXP01 archive offset overflows u64")?;
        }
        Ok((total, digest_to_array(ctx.finish().as_ref())))
    }
}

fn encode_preamble(
    tensor_count: u64,
    manifest_offset: u64,
    manifest_len: u64,
    manifest_sha256: &[u8; 32],
) -> [u8; FLXP_PREAMBLE_BYTES] {
    let mut preamble = [0u8; FLXP_PREAMBLE_BYTES];
    preamble[0..8].copy_from_slice(FLXP_MAGIC);
    preamble[8..12].copy_from_slice(&FLXP_FORMAT_VERSION.to_le_bytes());
    preamble[12..16].copy_from_slice(&0u32.to_le_bytes());
    preamble[16..24].copy_from_slice(&tensor_count.to_le_bytes());
    preamble[24..32].copy_from_slice(&manifest_offset.to_le_bytes());
    preamble[32..40].copy_from_slice(&manifest_len.to_le_bytes());
    preamble[40..72].copy_from_slice(manifest_sha256);
    preamble
}

fn serialize_manifest_entries(entries: &[ProgressiveTensorEntry]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(entries.len().saturating_mul(160));
    for entry in entries {
        let name_bytes = entry.name.as_bytes();
        let name_len =
            u32::try_from(name_bytes.len()).context("FLXP01 tensor name length overflows u32")?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&entry.rows.to_le_bytes());
        out.extend_from_slice(&entry.cols.to_le_bytes());
        write_opt_u32(&mut out, entry.layer_idx);
        write_opt_u32(&mut out, entry.expert_id);
        out.extend_from_slice(&entry.plane0_offset.to_le_bytes());
        out.extend_from_slice(&entry.plane0_len.to_le_bytes());
        out.extend_from_slice(&entry.plane0_sha256);
        out.extend_from_slice(&entry.plane1_offset.to_le_bytes());
        out.extend_from_slice(&entry.plane1_len.to_le_bytes());
        out.extend_from_slice(&entry.plane1_sha256);
        out.extend_from_slice(&entry.plane0_bpw.to_bits().to_le_bytes());
        out.extend_from_slice(&entry.plane1_bpw.to_bits().to_le_bytes());
        out.extend_from_slice(&entry.certified_delta_w_inf.to_bits().to_le_bytes());
        out.extend_from_slice(&entry.certified_delta_w_frob.to_bits().to_le_bytes());
    }
    Ok(out)
}

fn write_opt_u32(out: &mut Vec<u8>, value: Option<u32>) {
    match value {
        Some(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("FLXP01 manifest cursor overflow")?;
        ensure!(
            end <= self.buf.len(),
            "FLXP01 manifest truncated at byte {}: need {len} bytes, only {} remain",
            self.pos,
            self.remaining()
        );
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_exact(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.read_exact(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_sha256(&mut self) -> Result<[u8; 32]> {
        let bytes = self.read_exact(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    fn read_opt_u32(&mut self, field: &str) -> Result<Option<u32>> {
        let tag = self.read_u8()?;
        let val = self.read_u32()?;
        match tag {
            0 => {
                ensure!(
                    val == 0,
                    "FLXP01 manifest field '{field}' has None tag with non-zero payload {val}"
                );
                Ok(None)
            }
            1 => Ok(Some(val)),
            other => bail!("FLXP01 manifest field '{field}' has invalid option tag {other}"),
        }
    }
}

fn parse_manifest_entries(
    manifest_bytes: &[u8],
    tensor_count: usize,
    manifest_offset: u64,
    file_len: u64,
) -> Result<Vec<ProgressiveTensorEntry>> {
    let mut cursor = ByteCursor::new(manifest_bytes);
    let mut entries = Vec::with_capacity(tensor_count);
    let mut seen_names = HashSet::with_capacity(tensor_count);
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(tensor_count.saturating_mul(2));

    for idx in 0..tensor_count {
        let name_len = usize::try_from(cursor.read_u32()?)
            .context("FLXP01 tensor name length overflows usize")?;
        ensure!(
            name_len > 0 && name_len <= MAX_FLXP_TENSOR_NAME_BYTES,
            "FLXP01 tensor #{idx} has invalid name length {name_len}"
        );
        let name_raw = cursor.read_exact(name_len)?;
        let name = std::str::from_utf8(name_raw)
            .with_context(|| format!("FLXP01 tensor #{idx} name is not valid UTF-8"))?
            .to_owned();
        ensure!(
            seen_names.insert(name.clone()),
            "FLXP01 manifest contains duplicate tensor name '{name}'"
        );

        let rows = cursor.read_u32()?;
        let cols = cursor.read_u32()?;
        ensure!(
            rows > 0 && cols > 0,
            "FLXP01 tensor '{name}' has invalid zero dimension [{rows}, {cols}]"
        );
        let layer_idx = cursor.read_opt_u32("layer_idx")?;
        let expert_id = cursor.read_opt_u32("expert_id")?;

        let plane0_offset = cursor.read_u64()?;
        let plane0_len = cursor.read_u64()?;
        let plane0_sha256 = cursor.read_sha256()?;

        let plane1_offset = cursor.read_u64()?;
        let plane1_len = cursor.read_u64()?;
        let plane1_sha256 = cursor.read_sha256()?;

        let plane0_bpw = cursor.read_f32()?;
        let plane1_bpw = cursor.read_f32()?;
        let certified_delta_w_inf = cursor.read_f32()?;
        let certified_delta_w_frob = cursor.read_f32()?;

        validate_non_negative_finite_f32(&name, "plane0_bpw", plane0_bpw)?;
        validate_non_negative_finite_f32(&name, "plane1_bpw", plane1_bpw)?;
        validate_non_negative_finite_f32(&name, "certified_delta_w_inf", certified_delta_w_inf)?;
        validate_non_negative_finite_f32(&name, "certified_delta_w_frob", certified_delta_w_frob)?;

        let p0_end = validate_payload_range(
            &name,
            "plane0",
            plane0_offset,
            plane0_len,
            manifest_offset,
            file_len,
        )?;
        let p1_end = validate_payload_range(
            &name,
            "plane1",
            plane1_offset,
            plane1_len,
            manifest_offset,
            file_len,
        )?;
        if plane0_len > 0 {
            intervals.push((plane0_offset, p0_end));
        }
        if plane1_len > 0 {
            intervals.push((plane1_offset, p1_end));
        }

        entries.push(ProgressiveTensorEntry {
            name,
            rows,
            cols,
            layer_idx,
            expert_id,
            plane0_offset,
            plane0_len,
            plane0_sha256,
            plane1_offset,
            plane1_len,
            plane1_sha256,
            plane0_bpw,
            plane1_bpw,
            certified_delta_w_inf,
            certified_delta_w_frob,
        });
    }

    ensure!(
        cursor.remaining() == 0,
        "FLXP01 manifest has {} unparsed trailing bytes",
        cursor.remaining()
    );

    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        let (prev_start, prev_end) = pair[0];
        let (next_start, next_end) = pair[1];
        ensure!(
            next_start >= prev_end,
            "FLXP01 payload range [{next_start}, {next_end}) overlaps [{prev_start}, {prev_end})"
        );
    }

    Ok(entries)
}

fn validate_payload_range(
    name: &str,
    plane: &str,
    offset: u64,
    len: u64,
    manifest_offset: u64,
    file_len: u64,
) -> Result<u64> {
    ensure!(
        offset >= FLXP_PREAMBLE_BYTES as u64,
        "FLXP01 tensor '{name}' {plane} offset {offset} overlaps preamble"
    );
    let end = offset
        .checked_add(len)
        .with_context(|| format!("FLXP01 tensor '{name}' {plane} offset + length overflows u64"))?;
    ensure!(
        end <= manifest_offset && end <= file_len,
        "FLXP01 tensor '{name}' {plane} range [{offset}, {end}) exceeds payload limit {manifest_offset} (file_len={file_len})"
    );
    usize::try_from(len)
        .with_context(|| format!("FLXP01 tensor '{name}' {plane} length {len} overflows usize"))?;
    Ok(end)
}

// ──────────────────────────────────────────────────────────────────────────────
// Positional File Reader & Bounded Deterministic LRU Cache
// ──────────────────────────────────────────────────────────────────────────────

struct PositionalFileReader {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
}

impl PositionalFileReader {
    fn new(file: File) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
        }
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(buf, offset)
        }
        #[cfg(not(unix))]
        {
            let mut file = self.file.lock();
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(buf)
        }
    }
}

struct CachedPlane1 {
    bytes: Arc<[u8]>,
    tick: u64,
}

/// Bounded deterministic LRU cache keyed by tensor index, ordered by monotonic access tick.
struct BoundedPlane1Lru {
    budget_bytes: usize,
    current_bytes: usize,
    next_tick: u64,
    entries: HashMap<usize, CachedPlane1>,
    lru_order: BTreeMap<u64, usize>,
}

impl BoundedPlane1Lru {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            current_bytes: 0,
            next_tick: 0,
            entries: HashMap::new(),
            lru_order: BTreeMap::new(),
        }
    }

    const fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    fn alloc_tick(&mut self) -> u64 {
        if self.next_tick == u64::MAX {
            self.renumber_ticks();
        }
        let tick = self.next_tick;
        self.next_tick += 1;
        tick
    }

    fn renumber_ticks(&mut self) {
        let old_order = std::mem::take(&mut self.lru_order);
        let mut new_tick = 0u64;
        for (_, entry_idx) in old_order {
            if let Some(cached) = self.entries.get_mut(&entry_idx) {
                cached.tick = new_tick;
                self.lru_order.insert(new_tick, entry_idx);
                new_tick += 1;
            }
        }
        self.next_tick = new_tick;
    }

    fn get(&mut self, entry_idx: usize) -> Option<Arc<[u8]>> {
        let old_tick = self.entries.get(&entry_idx)?.tick;
        // Remove before `alloc_tick()` so tick renumbering never leaves a stale order key.
        self.lru_order.remove(&old_tick);
        let new_tick = self.alloc_tick();
        self.lru_order.insert(new_tick, entry_idx);
        let entry = self
            .entries
            .get_mut(&entry_idx)
            .expect("entry checked present above");
        entry.tick = new_tick;
        Some(Arc::clone(&entry.bytes))
    }

    /// Insert `bytes` into the bounded cache if it fits within `budget_bytes`, returning the
    /// number of least-recently-used entries evicted to make room.
    fn insert(&mut self, entry_idx: usize, bytes: Arc<[u8]>) -> u64 {
        let len = bytes.len();
        if self.budget_bytes == 0 || len > self.budget_bytes {
            return 0;
        }
        if let Some(existing) = self.entries.remove(&entry_idx) {
            self.lru_order.remove(&existing.tick);
            self.current_bytes = self.current_bytes.saturating_sub(existing.bytes.len());
        }

        let mut evictions = 0u64;
        while self.current_bytes.saturating_add(len) > self.budget_bytes {
            let Some((_, victim_idx)) = self.lru_order.pop_first() else {
                break;
            };
            if let Some(victim) = self.entries.remove(&victim_idx) {
                self.current_bytes = self.current_bytes.saturating_sub(victim.bytes.len());
                evictions += 1;
            }
        }

        let tick = self.alloc_tick();
        self.lru_order.insert(tick, entry_idx);
        self.entries.insert(entry_idx, CachedPlane1 { bytes, tick });
        self.current_bytes += len;
        evictions
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Residency Modes, Telemetry, and Live ProgressiveWeightStore
// ──────────────────────────────────────────────────────────────────────────────

/// Plane-1 residency mode for [`ProgressiveWeightStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressiveBacking {
    /// Load all Plane-0 and Plane-1 payloads into host RAM at startup.
    ///
    /// Zero disk I/O occurs during Plane-1 escalation; ideal for `27B-35B` models on a 128 GiB Spark.
    InRam,
    /// Keep Plane-0 resident in RAM and stream Plane-1 blobs on demand from NVMe via positional
    /// reads (`pread`) into a bounded deterministic LRU cache, verifying SHA-256 on every read.
    ///
    /// Ideal for `130B-320B` sparse MoE models on a single 128 GiB Spark.
    NvmeSparseMoE {
        /// Maximum total Plane-1 bytes retained in the host LRU cache (`0` disables caching).
        cache_budget_bytes: usize,
    },
}

/// Cumulative I/O and residency statistics for [`ProgressiveWeightStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgressiveIoStats {
    /// Total successful Plane-1 tensor fetch requests.
    pub total_requests: u64,
    /// Requests satisfied directly from startup-resident RAM (`ProgressiveBacking::InRam`).
    pub ram_hits: u64,
    /// Requests satisfied from the bounded Plane-1 LRU cache (`ProgressiveBacking::NvmeSparseMoE`).
    pub lru_hits: u64,
    /// Positional NVMe reads executed on LRU cache miss.
    pub nvme_reads: u64,
    /// Total verified Plane-1 payload bytes read from NVMe across all cache misses.
    pub nvme_bytes_read: u64,
    /// Permanently resident RAM bytes (Plane-0 in all modes, plus Plane-1 in `InRam`).
    pub ram_bytes_resident: u64,
    /// Current Plane-1 bytes resident in the bounded LRU cache (`0` in `InRam` mode).
    pub cached_bytes_current: u64,
    /// Total LRU cache evictions caused by `cache_budget_bytes`.
    pub cache_evictions: u64,
}

enum Plane1Storage {
    InRam(Vec<Arc<[u8]>>),
    NvmeSparseMoE {
        reader: PositionalFileReader,
        cache: BoundedPlane1Lru,
    },
}

/// Live runtime store for `FLXP01` Progressive-BF16 weight archives.
///
/// Plane-0 payloads are always authenticated and resident in RAM. Plane-1 lossless BF16 residuals
/// are served either from RAM (`InRam`) or via SHA-256-verified positional NVMe reads into a
/// bounded LRU cache (`NvmeSparseMoE`).
pub struct ProgressiveWeightStore {
    manifest: ProgressivePackManifest,
    backing: ProgressiveBacking,
    plane0: Vec<Box<[u8]>>,
    plane1: Plane1Storage,
    moe_index: BTreeMap<(u32, u32), Vec<usize>>,
    layer_dense_index: BTreeMap<u32, Vec<usize>>,
    global_indices: Vec<usize>,
    stats: ProgressiveIoStats,
}

impl fmt::Debug for ProgressiveWeightStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProgressiveWeightStore")
            .field("tensors", &self.manifest.len())
            .field("backing", &self.backing)
            .field("stats", &self.stats)
            .finish()
    }
}

impl ProgressiveWeightStore {
    /// Open a `FLXP01` archive under the requested [`ProgressiveBacking`] residency policy.
    ///
    /// Authenticates the manifest and every Plane-0 payload against SHA-256 at startup. In
    /// [`ProgressiveBacking::InRam`] mode, also loads and authenticates every Plane-1 payload and
    /// releases the file handle. In [`ProgressiveBacking::NvmeSparseMoE`] mode, leaves Plane-1 on
    /// disk for on-demand SHA-256-verified positional reads.
    ///
    /// # Errors
    /// Fails closed on I/O errors, corrupt/tampered headers or Plane-0 payloads, or (in `InRam`
    /// mode) corrupt/tampered Plane-1 payloads.
    pub fn open(path: &Path, backing: ProgressiveBacking) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open FLXP01 weight store {}", path.display()))?;
        let manifest = ProgressivePackManifest::from_file(&file)
            .with_context(|| format!("failed to parse FLXP01 manifest {}", path.display()))?;
        let reader = PositionalFileReader::new(file);

        let mut plane0 = Vec::with_capacity(manifest.len());
        let mut ram_bytes_resident = 0u64;

        for entry in manifest.entries() {
            let p0 = read_and_verify_blob(
                &reader,
                &entry.name,
                "plane0",
                entry.plane0_offset,
                entry.plane0_len,
                &entry.plane0_sha256,
            )?;
            ram_bytes_resident = ram_bytes_resident
                .checked_add(entry.plane0_len)
                .context("resident Plane-0 RAM bytes overflow u64")?;
            plane0.push(p0.into_boxed_slice());
        }

        let plane1 = match backing {
            ProgressiveBacking::InRam => {
                let mut resident_p1 = Vec::with_capacity(manifest.len());
                for entry in manifest.entries() {
                    let p1 = read_and_verify_blob(
                        &reader,
                        &entry.name,
                        "plane1",
                        entry.plane1_offset,
                        entry.plane1_len,
                        &entry.plane1_sha256,
                    )?;
                    ram_bytes_resident = ram_bytes_resident
                        .checked_add(entry.plane1_len)
                        .context("resident Plane-0 + Plane-1 RAM bytes overflow u64")?;
                    resident_p1.push(Arc::from(p1.into_boxed_slice()));
                }
                Plane1Storage::InRam(resident_p1)
            }
            ProgressiveBacking::NvmeSparseMoE { cache_budget_bytes } => {
                Plane1Storage::NvmeSparseMoE {
                    reader,
                    cache: BoundedPlane1Lru::new(cache_budget_bytes),
                }
            }
        };

        let mut moe_index: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let mut layer_dense_index: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut global_indices = Vec::new();

        for (idx, entry) in manifest.entries().iter().enumerate() {
            match (entry.layer_idx, entry.expert_id) {
                (Some(layer), Some(expert)) => {
                    moe_index.entry((layer, expert)).or_default().push(idx);
                }
                (Some(layer), None) => {
                    layer_dense_index.entry(layer).or_default().push(idx);
                }
                (None, _) => {
                    global_indices.push(idx);
                }
            }
        }

        // Canonical deterministic ordering by tensor name within every bucket.
        let entries_ref = manifest.entries();
        for bucket in moe_index.values_mut() {
            bucket.sort_by(|&a, &b| entries_ref[a].name.cmp(&entries_ref[b].name));
        }
        for bucket in layer_dense_index.values_mut() {
            bucket.sort_by(|&a, &b| entries_ref[a].name.cmp(&entries_ref[b].name));
        }
        global_indices.sort_by(|&a, &b| entries_ref[a].name.cmp(&entries_ref[b].name));

        let stats = ProgressiveIoStats {
            ram_bytes_resident,
            ..ProgressiveIoStats::default()
        };

        Ok(Self {
            manifest,
            backing,
            plane0,
            plane1,
            moe_index,
            layer_dense_index,
            global_indices,
            stats,
        })
    }

    /// Underlying authenticated [`ProgressivePackManifest`].
    #[inline]
    #[must_use]
    pub const fn manifest(&self) -> &ProgressivePackManifest {
        &self.manifest
    }

    /// Active [`ProgressiveBacking`] residency mode.
    #[inline]
    #[must_use]
    pub const fn backing(&self) -> ProgressiveBacking {
        self.backing
    }

    /// Number of tensors managed by this store.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.manifest.len()
    }

    /// Returns `true` if the store contains zero tensors.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.manifest.is_empty()
    }

    /// Returns `true` if a tensor named `name` exists in the archive.
    #[inline]
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.manifest.index_by_name.contains_key(name)
    }

    /// Look up tensor metadata by exact name.
    #[inline]
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&ProgressiveTensorEntry> {
        self.manifest.get(name)
    }

    /// Borrow resident Plane-0 payload bytes for `name` (always zero disk I/O).
    ///
    /// # Errors
    /// Returns an error if `name` is not present in the archive.
    pub fn plane0_bytes(&self, name: &str) -> Result<&[u8]> {
        let idx = self.lookup_index(name)?;
        Ok(&self.plane0[idx])
    }

    /// Fetch Plane-1 lossless residual bytes for `name`.
    ///
    /// In [`ProgressiveBacking::InRam`] mode, returns an `Arc` clone from resident memory with
    /// zero disk I/O. In [`ProgressiveBacking::NvmeSparseMoE`] mode, checks the bounded LRU cache
    /// first and on miss performs a positional NVMe read (`pread`) + SHA-256 verification before
    /// admitting the payload into the cache.
    ///
    /// # Errors
    /// Returns an error if `name` is unknown, the NVMe read fails, or SHA-256 verification detects
    /// on-disk corruption/tampering. Tampered bytes are never inserted into the cache.
    pub fn fetch_plane1_bytes(&mut self, name: &str) -> Result<Arc<[u8]>> {
        let idx = self.lookup_index(name)?;
        self.fetch_plane1_by_index(idx)
    }

    /// Fetch ONLY the Plane-1 blobs for routed MoE experts `(layer_idx, expert_id)` where
    /// `expert_id` is in `active_experts`.
    ///
    /// `active_experts` is deduplicated and sorted deterministically by `(expert_id, tensor_name)`.
    /// Strictly guarantees that inactive experts' Plane-1 bytes are never read from NVMe.
    ///
    /// # Errors
    /// Propagates any NVMe read or SHA-256 verification error from [`Self::fetch_plane1_bytes`].
    pub fn fetch_active_moe_plane1(
        &mut self,
        layer_idx: u32,
        active_experts: &[u32],
    ) -> Result<Vec<(String, Arc<[u8]>)>> {
        if active_experts.is_empty() {
            return Ok(Vec::new());
        }
        let unique_experts: BTreeSet<u32> = active_experts.iter().copied().collect();
        let mut target_indices = Vec::new();
        for expert_id in unique_experts {
            if let Some(bucket) = self.moe_index.get(&(layer_idx, expert_id)) {
                target_indices.extend_from_slice(bucket);
            }
        }
        let mut fetched = Vec::with_capacity(target_indices.len());
        for idx in target_indices {
            let bytes = self.fetch_plane1_by_index(idx)?;
            let name = self.manifest.entries[idx].name.clone();
            fetched.push((name, bytes));
        }
        Ok(fetched)
    }

    /// Fetch all dense (non-expert) Plane-1 blobs belonging to `layer_idx` in canonical name order.
    ///
    /// # Errors
    /// Propagates any NVMe read or SHA-256 verification error.
    pub fn fetch_layer_dense_plane1(&mut self, layer_idx: u32) -> Result<Vec<(String, Arc<[u8]>)>> {
        let Some(indices) = self.layer_dense_index.get(&layer_idx).cloned() else {
            return Ok(Vec::new());
        };
        let mut fetched = Vec::with_capacity(indices.len());
        for idx in indices {
            let bytes = self.fetch_plane1_by_index(idx)?;
            let name = self.manifest.entries[idx].name.clone();
            fetched.push((name, bytes));
        }
        Ok(fetched)
    }

    /// Fetch all global (`layer_idx == None`) Plane-1 blobs in canonical name order.
    ///
    /// # Errors
    /// Propagates any NVMe read or SHA-256 verification error.
    pub fn fetch_global_plane1(&mut self) -> Result<Vec<(String, Arc<[u8]>)>> {
        let indices = self.global_indices.clone();
        let mut fetched = Vec::with_capacity(indices.len());
        for idx in indices {
            let bytes = self.fetch_plane1_by_index(idx)?;
            let name = self.manifest.entries[idx].name.clone();
            fetched.push((name, bytes));
        }
        Ok(fetched)
    }

    /// Snapshot of cumulative I/O, cache, and RAM residency telemetry.
    #[inline]
    #[must_use]
    pub const fn io_stats(&self) -> ProgressiveIoStats {
        self.stats
    }

    /// Reset per-query request, hit, NVMe read, and eviction counters while preserving residency
    /// and current cache occupancy metrics.
    pub fn reset_io_counters(&mut self) {
        self.stats.total_requests = 0;
        self.stats.ram_hits = 0;
        self.stats.lru_hits = 0;
        self.stats.nvme_reads = 0;
        self.stats.nvme_bytes_read = 0;
        self.stats.cache_evictions = 0;
    }

    /// Exact theoretical sparse-MoE Plane-1 I/O fraction `active_experts / total_experts`.
    ///
    /// Returns `0.0` when `total_experts == 0` and clamps `active_experts` to `total_experts`.
    #[inline]
    #[must_use]
    pub fn sparse_moe_io_fraction(&self, total_experts: usize, active_experts: usize) -> f64 {
        if total_experts == 0 {
            return 0.0;
        }
        (active_experts.min(total_experts) as f64) / (total_experts as f64)
    }

    fn lookup_index(&self, name: &str) -> Result<usize> {
        self.manifest
            .index_by_name
            .get(name)
            .copied()
            .with_context(|| format!("FLXP01 tensor '{name}' not found in store"))
    }

    fn fetch_plane1_by_index(&mut self, idx: usize) -> Result<Arc<[u8]>> {
        match &mut self.plane1 {
            Plane1Storage::InRam(resident) => {
                let bytes = Arc::clone(&resident[idx]);
                self.stats.total_requests = self.stats.total_requests.saturating_add(1);
                self.stats.ram_hits = self.stats.ram_hits.saturating_add(1);
                Ok(bytes)
            }
            Plane1Storage::NvmeSparseMoE { reader, cache } => {
                if let Some(hit) = cache.get(idx) {
                    self.stats.total_requests = self.stats.total_requests.saturating_add(1);
                    self.stats.lru_hits = self.stats.lru_hits.saturating_add(1);
                    return Ok(hit);
                }

                let entry = &self.manifest.entries[idx];
                let raw = read_and_verify_blob(
                    reader,
                    &entry.name,
                    "plane1",
                    entry.plane1_offset,
                    entry.plane1_len,
                    &entry.plane1_sha256,
                )?;
                let arc: Arc<[u8]> = Arc::from(raw.into_boxed_slice());
                let evictions = cache.insert(idx, Arc::clone(&arc));

                self.stats.total_requests = self.stats.total_requests.saturating_add(1);
                self.stats.nvme_reads = self.stats.nvme_reads.saturating_add(1);
                self.stats.nvme_bytes_read =
                    self.stats.nvme_bytes_read.saturating_add(entry.plane1_len);
                self.stats.cache_evictions = self.stats.cache_evictions.saturating_add(evictions);
                self.stats.cached_bytes_current = cache.current_bytes() as u64;
                Ok(arc)
            }
        }
    }
}

fn read_and_verify_blob(
    reader: &PositionalFileReader,
    tensor_name: &str,
    plane_name: &str,
    offset: u64,
    len_u64: u64,
    expected_sha256: &[u8; 32],
) -> Result<Vec<u8>> {
    let len = usize::try_from(len_u64).with_context(|| {
        format!("FLXP01 tensor '{tensor_name}' {plane_name} length {len_u64} overflows usize")
    })?;
    let mut buf = vec![0u8; len];
    reader.read_exact_at(&mut buf, offset).with_context(|| {
        format!(
            "failed to read FLXP01 tensor '{tensor_name}' {plane_name} ({len} bytes at offset {offset})"
        )
    })?;
    ensure_blob_sha256(
        tensor_name,
        plane_name,
        &sha256_bytes(&buf),
        expected_sha256,
    )?;
    Ok(buf)
}

fn ensure_blob_sha256(
    tensor_name: &str,
    plane_name: &str,
    actual: &[u8; 32],
    expected: &[u8; 32],
) -> Result<()> {
    ensure!(
        actual == expected,
        "FLXP01 tensor '{tensor_name}' {plane_name} SHA-256 mismatch (corrupt or tampered archive)"
    );
    Ok(())
}

/// SHA-256 of `len` bytes at `offset`, read through `buf` one piece at a time.
fn hash_blob(
    reader: &PositionalFileReader,
    buf: &mut [u8],
    offset: u64,
    len: u64,
) -> Result<[u8; 32]> {
    ensure!(!buf.is_empty(), "hash_blob needs a non-empty buffer");
    let mut ctx = DigestContext::new(&SHA256);
    let mut done = 0u64;
    while done < len {
        let piece = usize::try_from(len - done).map_or(buf.len(), |left| left.min(buf.len()));
        let at = offset
            .checked_add(done)
            .context("FLXP01 payload offset overflows u64")?;
        reader.read_exact_at(&mut buf[..piece], at)?;
        ctx.update(&buf[..piece]);
        done += piece as u64;
    }
    Ok(digest_to_array(ctx.finish().as_ref()))
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = ring::digest::digest(&SHA256, data);
    digest_to_array(digest.as_ref())
}

fn digest_to_array(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    out
}

// ──────────────────────────────────────────────────────────────────────────────
// Concrete Plane1ExactOracle Bridge for ProgressiveExactnessController
// ──────────────────────────────────────────────────────────────────────────────

/// Concrete [`Plane1ExactOracle`] wrapping a [`ProgressiveWeightStore`] and exact-logit callback.
///
/// Connects `FLXP01` archives (both [`ProgressiveBacking::InRam`] and
/// [`ProgressiveBacking::NvmeSparseMoE`]) directly into
/// [`crate::sampler::progressive_exact::ProgressiveExactnessController::decide_step`] and
/// [`crate::sampler::progressive_exact::ProgressiveExactnessController::decide_speculative_window`].
pub struct ProgressiveStoreOracle<F> {
    store: ProgressiveWeightStore,
    active_experts: Vec<u32>,
    per_step_active_experts: Option<Vec<Vec<u32>>>,
    compute_exact_logits: F,
    exact_recomputations: u64,
}

impl<F> fmt::Debug for ProgressiveStoreOracle<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProgressiveStoreOracle")
            .field("store", &self.store)
            .field("active_experts", &self.active_experts)
            .field(
                "per_step_slots",
                &self.per_step_active_experts.as_ref().map(Vec::len),
            )
            .field("exact_recomputations", &self.exact_recomputations)
            .finish()
    }
}

impl<F> ProgressiveStoreOracle<F> {
    /// Construct a new oracle wrapping `store` and caller-provided `compute_exact_logits`.
    ///
    /// On each escalated step, `compute_exact_logits(&mut store, active_experts)` is invoked to
    /// fetch any needed Plane-1 residuals and return exact unquantized BF16 logits.
    pub fn new(store: ProgressiveWeightStore, compute_exact_logits: F) -> Self
    where
        F: FnMut(&mut ProgressiveWeightStore, &[u32]) -> Result<Vec<f32>>,
    {
        Self {
            store,
            active_experts: Vec::new(),
            per_step_active_experts: None,
            compute_exact_logits,
            exact_recomputations: 0,
        }
    }

    /// Builder-style setter for default active routed MoE expert IDs.
    #[must_use]
    pub fn with_active_experts(mut self, active_experts: Vec<u32>) -> Self {
        self.active_experts = active_experts;
        self
    }

    /// Update the active routed MoE expert IDs for subsequent single-step escalations.
    pub fn set_active_experts(&mut self, active_experts: &[u32]) {
        self.active_experts.clear();
        self.active_experts.extend_from_slice(active_experts);
    }

    /// Configure per-step active routed MoE expert IDs indexed by `step_idx` (ideal for
    /// speculative draft windows where each position routes to a distinct expert subset).
    pub fn set_per_step_active_experts(&mut self, per_step: Vec<Vec<u32>>) {
        self.per_step_active_experts = Some(per_step);
    }

    /// Clear any per-step active expert schedule, reverting to `set_active_experts`.
    pub fn clear_per_step_active_experts(&mut self) {
        self.per_step_active_experts = None;
    }

    /// Active expert IDs that will be passed to the exact-logit evaluator for `step_idx`.
    #[must_use]
    pub fn active_experts_for_step(&self, step_idx: usize) -> &[u32] {
        self.per_step_active_experts
            .as_ref()
            .and_then(|table| table.get(step_idx))
            .map_or(self.active_experts.as_slice(), Vec::as_slice)
    }

    /// Borrow the underlying [`ProgressiveWeightStore`].
    #[inline]
    #[must_use]
    pub const fn store(&self) -> &ProgressiveWeightStore {
        &self.store
    }

    /// Mutably borrow the underlying [`ProgressiveWeightStore`].
    #[inline]
    #[must_use]
    pub fn store_mut(&mut self) -> &mut ProgressiveWeightStore {
        &mut self.store
    }

    /// Unwrap and return the underlying [`ProgressiveWeightStore`].
    #[inline]
    #[must_use]
    pub fn into_store(self) -> ProgressiveWeightStore {
        self.store
    }

    /// Snapshot of underlying weight-store I/O and cache statistics.
    #[inline]
    #[must_use]
    pub const fn io_stats(&self) -> ProgressiveIoStats {
        self.store.io_stats()
    }

    /// Total number of escalated steps recomputed through this oracle.
    #[inline]
    #[must_use]
    pub const fn exact_recomputations(&self) -> u64 {
        self.exact_recomputations
    }
}

impl<F> ProgressiveStoreOracle<F>
where
    F: FnMut(&mut ProgressiveWeightStore, &[u32]) -> Result<Vec<f32>>,
{
    /// Recompute exact BF16 logits for every uncertified position in a speculative window.
    ///
    /// Pass `|indices| oracle.recompute_exact_window(indices)` directly to
    /// [`crate::sampler::progressive_exact::ProgressiveExactnessController::decide_speculative_window`].
    ///
    /// # Errors
    /// Propagates any store or exact-logit evaluator error on the first failing window index.
    pub fn recompute_exact_window(
        &mut self,
        uncertified_indices: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let mut exact_rows = Vec::with_capacity(uncertified_indices.len());
        for &step_idx in uncertified_indices {
            exact_rows.push(self.recompute_exact_bf16_logits(step_idx)?);
        }
        Ok(exact_rows)
    }
}

impl<F> Plane1ExactOracle for ProgressiveStoreOracle<F>
where
    F: FnMut(&mut ProgressiveWeightStore, &[u32]) -> Result<Vec<f32>>,
{
    type Error = anyhow::Error;

    fn recompute_exact_bf16_logits(&mut self, step_idx: usize) -> Result<Vec<f32>> {
        let experts: &[u32] = self
            .per_step_active_experts
            .as_ref()
            .and_then(|table| table.get(step_idx))
            .map_or(self.active_experts.as_slice(), Vec::as_slice);
        let logits = (self.compute_exact_logits)(&mut self.store, experts)?;
        self.exact_recomputations = self.exact_recomputations.saturating_add(1);
        Ok(logits)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ProgressiveTensorEntry>();
    assert_send_sync::<ProgressiveTensorSpec>();
    assert_send_sync::<ProgressivePackManifest>();
    assert_send_sync::<ProgressiveBacking>();
    assert_send_sync::<ProgressiveIoStats>();
    assert_send_sync::<ProgressiveWeightStore>();
    assert_send_sync::<ProgressiveEnvConfig>();
};

// ──────────────────────────────────────────────────────────────────────────────
// Comprehensive Unit & Integration Tests
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::sampler::margin_cert::CertifiedMarginProfile;
    use crate::sampler::progressive_exact::{
        EscalationReason, ProgressiveExactnessConfig, ProgressiveExactnessController,
        ProgressiveStepOutcome,
    };

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempPackDir {
        dir: PathBuf,
    }

    impl TempPackDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let unique = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after UNIX_EPOCH")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "flux-flxp01-{tag}-{}-{seq}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp test directory");
            Self { dir }
        }

        fn path(&self, file: &str) -> PathBuf {
            self.dir.join(file)
        }
    }

    impl Drop for TempPackDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn deterministic_blob(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            out.push(((z ^ (z >> 31)) & 0xFF) as u8);
        }
        out
    }

    fn pack_u16_le(bits: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    fn unpack_u16_le(bytes: &[u8]) -> Vec<u16> {
        assert_eq!(bytes.len() % 2, 0);
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn write_archive_with_custom_manifest(
        path: &Path,
        payload_bytes: &[u8],
        manifest_bytes: &[u8],
        tensor_count: u64,
    ) {
        let manifest_offset = (FLXP_PREAMBLE_BYTES + payload_bytes.len()) as u64;
        let manifest_len = manifest_bytes.len() as u64;
        let manifest_sha256 = sha256_bytes(manifest_bytes);
        let preamble = encode_preamble(
            tensor_count,
            manifest_offset,
            manifest_len,
            &manifest_sha256,
        );
        let mut file = File::create(path).expect("create custom FLXP01 file");
        file.write_all(&preamble).unwrap();
        file.write_all(payload_bytes).unwrap();
        file.write_all(manifest_bytes).unwrap();
        file.flush().unwrap();
    }

    #[test]
    fn flxp01_roundtrip_in_ram_zero_nvme_reads_and_exact_fidelity() {
        let tmp = TempPackDir::new("inram");
        let pack_path = tmp.path("dense_model.flxp01");

        let p0_attn = deterministic_blob(1, 512);
        let p1_attn = deterministic_blob(2, 768);
        let p0_head = deterministic_blob(3, 1024);
        let p1_head = deterministic_blob(4, 1536);

        let mut writer = ProgressivePackWriter::create(&pack_path).unwrap();
        writer
            .append_tensor(
                ProgressiveTensorSpec::dense("model.layers.0.self_attn.q_proj", 32, 32, Some(0))
                    .with_bpw(4.5, 6.2)
                    .with_certified_drift(0.015, 0.24),
                &p0_attn,
                &p1_attn,
            )
            .unwrap();
        writer
            .append_tensor(
                ProgressiveTensorSpec::dense("lm_head.weight", 64, 32, None)
                    .with_bpw(4.5, 6.5)
                    .with_certified_drift(0.012, 0.31),
                &p0_head,
                &p1_head,
            )
            .unwrap();
        let written_manifest = writer.finish().unwrap();

        let disk_manifest = ProgressivePackManifest::open(&pack_path).unwrap();
        assert_eq!(disk_manifest.version(), FLXP_FORMAT_VERSION);
        assert_eq!(disk_manifest.len(), 2);
        assert_eq!(disk_manifest.entries(), written_manifest.entries());
        assert_eq!(
            disk_manifest.total_plane0_bytes().unwrap(),
            (p0_attn.len() + p0_head.len()) as u64
        );
        assert_eq!(
            disk_manifest.total_plane1_bytes().unwrap(),
            (p1_attn.len() + p1_head.len()) as u64
        );
        assert!((disk_manifest.max_certified_delta_w_inf() - 0.015).abs() < 1e-7);
        assert!((disk_manifest.max_certified_delta_w_frob() - 0.31).abs() < 1e-7);

        let mut store =
            ProgressiveWeightStore::open(&pack_path, ProgressiveBacking::InRam).unwrap();
        assert_eq!(store.backing(), ProgressiveBacking::InRam);
        assert_eq!(store.len(), 2);
        assert!(!store.is_empty());
        assert!(store.contains("lm_head.weight"));

        assert_eq!(
            store
                .plane0_bytes("model.layers.0.self_attn.q_proj")
                .unwrap(),
            p0_attn.as_slice()
        );
        assert_eq!(
            store.plane0_bytes("lm_head.weight").unwrap(),
            p0_head.as_slice()
        );

        let got_p1_attn = store
            .fetch_plane1_bytes("model.layers.0.self_attn.q_proj")
            .unwrap();
        let got_p1_head = store.fetch_plane1_bytes("lm_head.weight").unwrap();
        assert_eq!(got_p1_attn.as_ref(), p1_attn.as_slice());
        assert_eq!(got_p1_head.as_ref(), p1_head.as_slice());

        let stats = store.io_stats();
        assert_eq!(stats.total_requests, 2);
        assert_eq!(stats.ram_hits, 2);
        assert_eq!(stats.lru_hits, 0);
        assert_eq!(stats.nvme_reads, 0);
        assert_eq!(stats.nvme_bytes_read, 0);
        assert_eq!(stats.cached_bytes_current, 0);
        assert_eq!(stats.cache_evictions, 0);
        assert_eq!(
            stats.ram_bytes_resident,
            (p0_attn.len() + p1_attn.len() + p0_head.len() + p1_head.len()) as u64
        );

        assert!(store.plane0_bytes("missing.weight").is_err());
        assert!(store.fetch_plane1_bytes("missing.weight").is_err());
    }

    #[test]
    fn nvme_sparse_moe_4x16_reads_at_most_12_5_percent_and_hits_lru_cache() {
        let tmp = TempPackDir::new("nvme-moe-4x16");
        let pack_path = tmp.path("moe_4x16.flxp01");

        const LAYERS: u32 = 4;
        const EXPERTS: u32 = 16;
        const P0_LEN: usize = 256;
        const P1_LEN: usize = 1024;

        let mut writer = ProgressivePackWriter::create(&pack_path).unwrap();
        let mut expected_p1: HashMap<String, Vec<u8>> = HashMap::new();

        for layer in 0..LAYERS {
            // Also include a dense attention tensor per layer to verify sparse MoE fetch ignores it.
            let dense_name = format!("model.layers.{layer}.self_attn.o_proj");
            writer
                .append_tensor(
                    ProgressiveTensorSpec::dense(&dense_name, 16, 16, Some(layer))
                        .with_bpw(4.5, 6.0),
                    &deterministic_blob(10_000 + u64::from(layer), P0_LEN),
                    &deterministic_blob(20_000 + u64::from(layer), P1_LEN),
                )
                .unwrap();

            for expert in 0..EXPERTS {
                let name = format!("model.layers.{layer}.mlp.experts.{expert}.gate_up_down");
                let seed = u64::from(layer) * 100 + u64::from(expert);
                let p0 = deterministic_blob(1_000 + seed, P0_LEN);
                let p1 = deterministic_blob(5_000 + seed, P1_LEN);
                expected_p1.insert(name.clone(), p1.clone());
                writer
                    .append_tensor(
                        ProgressiveTensorSpec::moe_expert(&name, 32, 32, layer, expert)
                            .with_bpw(4.5, 6.5)
                            .with_certified_drift(0.01, 0.2),
                        &p0,
                        &p1,
                    )
                    .unwrap();
            }
        }
        writer.finish().unwrap();

        let total_expert_plane1_bytes = u64::from(LAYERS) * u64::from(EXPERTS) * (P1_LEN as u64);
        let cache_budget = 16 * P1_LEN; // Fits all 8 active expert blobs (2 per layer x 4 layers).

        let mut store = ProgressiveWeightStore::open(
            &pack_path,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: cache_budget,
            },
        )
        .unwrap();

        assert!(
            (store.sparse_moe_io_fraction(EXPERTS as usize, 2) - 0.125).abs() < 1e-12,
            "2/16 active experts must equal exact 12.5% I/O fraction"
        );
        assert_eq!(store.sparse_moe_io_fraction(0, 2), 0.0);

        // Startup must NOT read any Plane-1 bytes from NVMe.
        assert_eq!(store.io_stats().nvme_reads, 0);
        assert_eq!(store.io_stats().nvme_bytes_read, 0);

        // Pass unsorted + duplicate expert IDs &[9, 2, 9] to prove deduplication & deterministic ordering.
        for layer in 0..LAYERS {
            let fetched = store.fetch_active_moe_plane1(layer, &[9, 2, 9]).unwrap();
            assert_eq!(fetched.len(), 2, "must deduplicate to exactly 2 experts");
            assert_eq!(
                fetched[0].0,
                format!("model.layers.{layer}.mlp.experts.2.gate_up_down")
            );
            assert_eq!(
                fetched[1].0,
                format!("model.layers.{layer}.mlp.experts.9.gate_up_down")
            );
            for (name, bytes) in &fetched {
                assert_eq!(bytes.as_ref(), expected_p1[name].as_slice());
            }
        }

        let after_first = store.io_stats();
        assert_eq!(after_first.total_requests, 8);
        assert_eq!(after_first.ram_hits, 0);
        assert_eq!(after_first.lru_hits, 0);
        assert_eq!(after_first.nvme_reads, 8);
        assert_eq!(after_first.nvme_bytes_read, 8 * P1_LEN as u64);
        assert!(
            after_first.nvme_bytes_read * 8 <= total_expert_plane1_bytes,
            "sparse MoE NVMe bytes {} exceeded 12.5% of total {}",
            after_first.nvme_bytes_read,
            total_expert_plane1_bytes
        );
        assert_eq!(after_first.cached_bytes_current, 8 * P1_LEN as u64);
        assert_eq!(after_first.cache_evictions, 0);

        // Second pass over the same active experts MUST be 100% LRU cache hits with 0 new NVMe reads.
        for layer in 0..LAYERS {
            let fetched = store.fetch_active_moe_plane1(layer, &[2, 9]).unwrap();
            assert_eq!(fetched.len(), 2);
        }
        let after_second = store.io_stats();
        assert_eq!(after_second.total_requests, 16);
        assert_eq!(after_second.lru_hits, 8);
        assert_eq!(after_second.nvme_reads, 8);
        assert_eq!(after_second.nvme_bytes_read, after_first.nvme_bytes_read);
        assert_eq!(
            after_second.ram_hits + after_second.lru_hits + after_second.nvme_reads,
            after_second.total_requests
        );
    }

    #[test]
    fn nvme_sparse_moe_bounded_lru_eviction_and_zero_budget() {
        let tmp = TempPackDir::new("nvme-lru-evict");
        let pack_path = tmp.path("evict.flxp01");
        const P1_LEN: usize = 512;

        let mut writer = ProgressivePackWriter::create(&pack_path).unwrap();
        for e in 0..5u32 {
            writer
                .append_tensor(
                    ProgressiveTensorSpec::moe_expert(format!("e{e}"), 16, 16, 0, e),
                    &deterministic_blob(10 + u64::from(e), 64),
                    &deterministic_blob(100 + u64::from(e), P1_LEN),
                )
                .unwrap();
        }
        // Oversized tensor larger than cache budget.
        let big_p1 = deterministic_blob(999, P1_LEN * 4);
        writer
            .append_tensor(
                ProgressiveTensorSpec::dense("big_lm_head", 32, 32, None),
                &deterministic_blob(888, 64),
                &big_p1,
            )
            .unwrap();
        writer.finish().unwrap();

        // Budget fits strictly 2 regular expert blobs.
        let mut store = ProgressiveWeightStore::open(
            &pack_path,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 2 * P1_LEN,
            },
        )
        .unwrap();

        store.fetch_plane1_bytes("e0").unwrap();
        store.fetch_plane1_bytes("e1").unwrap();
        assert_eq!(store.io_stats().cached_bytes_current, (2 * P1_LEN) as u64);
        assert_eq!(store.io_stats().cache_evictions, 0);

        // Touch e0 so e1 becomes strictly LRU.
        store.fetch_plane1_bytes("e0").unwrap();
        assert_eq!(store.io_stats().lru_hits, 1);

        // Fetching e2 MUST evict e1 (not e0) and keep cached_bytes_current <= budget.
        store.fetch_plane1_bytes("e2").unwrap();
        let s = store.io_stats();
        assert_eq!(s.cache_evictions, 1);
        assert_eq!(s.cached_bytes_current, (2 * P1_LEN) as u64);
        assert_eq!(s.nvme_reads, 3);

        // e0 must still hit in cache.
        store.fetch_plane1_bytes("e0").unwrap();
        assert_eq!(store.io_stats().lru_hits, 2);
        assert_eq!(store.io_stats().nvme_reads, 3);

        // e1 must miss (confirming e1 was evicted), evicting e2.
        store.fetch_plane1_bytes("e1").unwrap();
        assert_eq!(store.io_stats().nvme_reads, 4);
        assert_eq!(store.io_stats().cache_evictions, 2);

        // Oversized blob > cache_budget_bytes succeeds without exceeding budget or evicting e0/e1.
        let got_big = store.fetch_plane1_bytes("big_lm_head").unwrap();
        assert_eq!(got_big.as_ref(), big_p1.as_slice());
        assert_eq!(store.io_stats().cached_bytes_current, (2 * P1_LEN) as u64);
        assert_eq!(store.io_stats().cache_evictions, 2);
        store.fetch_plane1_bytes("e0").unwrap();
        assert_eq!(store.io_stats().lru_hits, 3);

        // Zero-budget cache never caches entries and never panics.
        let mut uncached = ProgressiveWeightStore::open(
            &pack_path,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 0,
            },
        )
        .unwrap();
        uncached.fetch_plane1_bytes("e0").unwrap();
        uncached.fetch_plane1_bytes("e0").unwrap();
        let u = uncached.io_stats();
        assert_eq!(u.nvme_reads, 2);
        assert_eq!(u.lru_hits, 0);
        assert_eq!(u.cached_bytes_current, 0);
        assert_eq!(u.cache_evictions, 0);
    }

    fn flip_bit(path: &Path, offset: u64) {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let mut byte = [0u8; 1];
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.read_exact(&mut byte).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&[byte[0] ^ 0x01]).unwrap();
    }

    #[test]
    fn hash_blob_matches_whole_buffer_digest_for_any_piece_size() {
        let tmp = TempPackDir::new("hash-blob");
        let path = tmp.path("blob");
        let data = deterministic_blob(9, 1000);
        std::fs::write(&path, &data).unwrap();
        let reader = PositionalFileReader::new(File::open(&path).unwrap());
        for piece in [1, 7, 499, 500, 501, 4096] {
            let mut buf = vec![0u8; piece];
            for (offset, len) in [(0usize, 1000usize), (0, 500), (250, 750), (1000, 0)] {
                assert_eq!(
                    hash_blob(&reader, &mut buf, offset as u64, len as u64).unwrap(),
                    sha256_bytes(&data[offset..offset + len]),
                    "piece={piece} offset={offset} len={len}"
                );
            }
        }
        assert!(hash_blob(&reader, &mut [0u8; 64], 900, 101).is_err());
    }

    #[test]
    fn verify_archive_checks_every_byte_of_both_planes() {
        let tmp = TempPackDir::new("verify-archive");
        let path = tmp.path("verify.flxp01");
        // Plane-1 spans several read pieces, so a flip in the last one proves the loop finishes.
        let mut writer = ProgressivePackWriter::create(&path).unwrap();
        for (name, seed) in [("t_a", 1), ("t_b", 3)] {
            let p0 = deterministic_blob(seed, 128);
            let p1 = deterministic_blob(seed + 1, 2 * VERIFY_CHUNK_BYTES + 5);
            writer
                .append_tensor(ProgressiveTensorSpec::dense(name, 16, 16, None), &p0, &p1)
                .unwrap();
        }
        let written = writer.finish().unwrap();
        let verified = ProgressivePackManifest::verify_archive(&path).unwrap();
        assert_eq!(verified.manifest_sha256(), written.manifest_sha256());
        assert_eq!(verified.len(), 2);

        for name in ["t_a", "t_b"] {
            let entry = written.get(name).unwrap();
            for (plane, offset) in [
                ("plane0", entry.plane0_offset),
                ("plane0", entry.plane0_offset + entry.plane0_len - 1),
                ("plane1", entry.plane1_offset),
                ("plane1", entry.plane1_offset + VERIFY_CHUNK_BYTES as u64),
                ("plane1", entry.plane1_offset + entry.plane1_len - 1),
            ] {
                flip_bit(&path, offset);
                let err = ProgressivePackManifest::verify_archive(&path)
                    .expect_err("a flipped payload bit must be refused");
                let msg = format!("{err:#}");
                assert!(
                    msg.contains(&format!("'{name}' {plane} SHA-256 mismatch")),
                    "{msg}"
                );
                flip_bit(&path, offset);
            }
        }
        ProgressivePackManifest::verify_archive(&path).unwrap();
    }

    #[test]
    fn tampered_plane0_and_plane1_bytes_rejected_by_sha256() {
        let tmp = TempPackDir::new("tamper");
        let pack_path = tmp.path("tamper.flxp01");

        let p0_a = deterministic_blob(1, 128);
        let p1_a = deterministic_blob(2, 256);
        let p0_b = deterministic_blob(3, 128);
        let p1_b = deterministic_blob(4, 256);

        let mut writer = ProgressivePackWriter::create(&pack_path).unwrap();
        writer
            .append_tensor(
                ProgressiveTensorSpec::moe_expert("t_a", 16, 16, 0, 0),
                &p0_a,
                &p1_a,
            )
            .unwrap();
        writer
            .append_tensor(
                ProgressiveTensorSpec::moe_expert("t_b", 16, 16, 0, 1),
                &p0_b,
                &p1_b,
            )
            .unwrap();
        let manifest = writer.finish().unwrap();

        let entry_a = manifest.get("t_a").unwrap();

        // Open in NVMe mode BEFORE tampering, then flip 1 bit in t_a's Plane-1 payload on disk.
        let mut nvme_store = ProgressiveWeightStore::open(
            &pack_path,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 4096,
            },
        )
        .unwrap();

        {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&pack_path)
                .unwrap();
            let target_pos = entry_a.plane1_offset + 17;
            file.seek(SeekFrom::Start(target_pos)).unwrap();
            let mut byte = [0u8; 1];
            file.read_exact(&mut byte).unwrap();
            byte[0] ^= 0x01;
            file.seek(SeekFrom::Start(target_pos)).unwrap();
            file.write_all(&byte).unwrap();
            file.flush().unwrap();
        }

        // Tampered Plane-1 fetch MUST fail closed and NOT pollute the LRU cache.
        let err = nvme_store
            .fetch_plane1_bytes("t_a")
            .expect_err("1-bit flip in Plane-1 must fail SHA-256 verification");
        assert!(format!("{err:#}").contains("SHA-256"), "{err:#}");
        assert_eq!(nvme_store.io_stats().cached_bytes_current, 0);

        // Untampered sibling tensor still verifies cleanly.
        assert_eq!(
            nvme_store.fetch_plane1_bytes("t_b").unwrap().as_ref(),
            p1_b.as_slice()
        );

        // Opening the tampered archive in InRam mode MUST fail closed at startup.
        let inram_err = ProgressiveWeightStore::open(&pack_path, ProgressiveBacking::InRam)
            .expect_err("InRam open must reject tampered Plane-1");
        assert!(
            format!("{inram_err:#}").contains("SHA-256"),
            "{inram_err:#}"
        );

        // Now tamper 1 bit in t_b's Plane-0 payload: BOTH modes must reject at startup.
        let entry_b = manifest.get("t_b").unwrap();
        {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&pack_path)
                .unwrap();
            file.seek(SeekFrom::Start(entry_b.plane0_offset)).unwrap();
            let mut byte = [0u8; 1];
            file.read_exact(&mut byte).unwrap();
            byte[0] ^= 0x80;
            file.seek(SeekFrom::Start(entry_b.plane0_offset)).unwrap();
            file.write_all(&byte).unwrap();
            file.flush().unwrap();
        }
        let p0_err = ProgressiveWeightStore::open(
            &pack_path,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 1024,
            },
        )
        .expect_err("Plane-0 tamper must fail at open");
        assert!(format!("{p0_err:#}").contains("SHA-256"), "{p0_err:#}");
    }

    #[test]
    fn malformed_truncated_and_overflow_headers_fail_closed_without_panic() {
        let tmp = TempPackDir::new("malformed");

        // 1. Empty file.
        let empty = tmp.path("empty.flxp01");
        File::create(&empty).unwrap();
        assert!(ProgressivePackManifest::open(&empty).is_err());

        // 2. Truncated preamble (< 72 bytes).
        let short = tmp.path("short.flxp01");
        std::fs::write(&short, b"FLXP01\0\0short").unwrap();
        assert!(ProgressivePackManifest::open(&short).is_err());

        // 3. Wrong magic.
        let bad_magic = tmp.path("bad_magic.flxp01");
        let mut pre = encode_preamble(0, FLXP_PREAMBLE_BYTES as u64, 0, &sha256_bytes(&[]));
        pre[4] = b'9';
        std::fs::write(&bad_magic, pre).unwrap();
        assert!(ProgressivePackManifest::open(&bad_magic).is_err());

        // 4. Unsupported version & non-zero flags.
        let bad_ver = tmp.path("bad_ver.flxp01");
        let mut pre = encode_preamble(0, FLXP_PREAMBLE_BYTES as u64, 0, &sha256_bytes(&[]));
        pre[8..12].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(&bad_ver, pre).unwrap();
        assert!(ProgressivePackManifest::open(&bad_ver).is_err());

        let bad_flags = tmp.path("bad_flags.flxp01");
        let mut pre = encode_preamble(0, FLXP_PREAMBLE_BYTES as u64, 0, &sha256_bytes(&[]));
        pre[12..16].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(&bad_flags, pre).unwrap();
        assert!(ProgressivePackManifest::open(&bad_flags).is_err());

        // 5. Oversized tensor count (> MAX_FLXP_TENSORS) rejected without OOM.
        let too_many = tmp.path("too_many.flxp01");
        let pre = encode_preamble(
            (MAX_FLXP_TENSORS + 1) as u64,
            FLXP_PREAMBLE_BYTES as u64,
            0,
            &sha256_bytes(&[]),
        );
        std::fs::write(&too_many, pre).unwrap();
        assert!(ProgressivePackManifest::open(&too_many).is_err());

        // 6. Oversized header (> MAX_FLXP_HEADER_BYTES) rejected without OOM.
        let huge_hdr = tmp.path("huge_hdr.flxp01");
        let pre = encode_preamble(
            0,
            FLXP_PREAMBLE_BYTES as u64,
            (MAX_FLXP_HEADER_BYTES + 1) as u64,
            &sha256_bytes(&[]),
        );
        std::fs::write(&huge_hdr, pre).unwrap();
        assert!(ProgressivePackManifest::open(&huge_hdr).is_err());

        // 7. u64 overflow on manifest_offset + manifest_len.
        let overflow_hdr = tmp.path("overflow_hdr.flxp01");
        let pre = encode_preamble(0, u64::MAX - 8, 64, &sha256_bytes(&[]));
        std::fs::write(&overflow_hdr, pre).unwrap();
        assert!(ProgressivePackManifest::open(&overflow_hdr).is_err());

        // 8. Truncated manifest (EOF before manifest_end).
        let trunc_hdr = tmp.path("trunc_hdr.flxp01");
        let pre = encode_preamble(1, FLXP_PREAMBLE_BYTES as u64, 200, &sha256_bytes(&[]));
        std::fs::write(&trunc_hdr, pre).unwrap();
        assert!(ProgressivePackManifest::open(&trunc_hdr).is_err());

        // 9. Validly SHA-256-authenticated manifests carrying malicious record payloads:
        let base_entry = ProgressiveTensorEntry {
            name: "w0".to_string(),
            rows: 16,
            cols: 16,
            layer_idx: Some(0),
            expert_id: None,
            plane0_offset: FLXP_PREAMBLE_BYTES as u64,
            plane0_len: 16,
            plane0_sha256: sha256_bytes(&[0u8; 16]),
            plane1_offset: (FLXP_PREAMBLE_BYTES + 16) as u64,
            plane1_len: 16,
            plane1_sha256: sha256_bytes(&[0u8; 16]),
            plane0_bpw: 4.5,
            plane1_bpw: 6.0,
            certified_delta_w_inf: 0.01,
            certified_delta_w_frob: 0.1,
        };

        // 9a. Plane-1 offset + len u64 overflow.
        let p1_overflow = tmp.path("p1_overflow.flxp01");
        let mut bad = base_entry.clone();
        bad.plane1_offset = u64::MAX - 4;
        bad.plane1_len = 16;
        let mbytes = serialize_manifest_entries(&[bad]).unwrap();
        write_archive_with_custom_manifest(&p1_overflow, &[0u8; 32], &mbytes, 1);
        assert!(ProgressivePackManifest::open(&p1_overflow).is_err());

        // 9b. Overlapping Plane-0 and Plane-1 ranges.
        let overlap = tmp.path("overlap.flxp01");
        let mut bad = base_entry.clone();
        bad.plane1_offset = bad.plane0_offset + 8;
        let mbytes = serialize_manifest_entries(&[bad]).unwrap();
        write_archive_with_custom_manifest(&overlap, &[0u8; 32], &mbytes, 1);
        assert!(ProgressivePackManifest::open(&overlap).is_err());

        // 9c. Duplicate tensor names.
        let dup = tmp.path("dup.flxp01");
        let mut second = base_entry.clone();
        second.plane0_offset = (FLXP_PREAMBLE_BYTES + 32) as u64;
        second.plane1_offset = (FLXP_PREAMBLE_BYTES + 48) as u64;
        let mbytes = serialize_manifest_entries(&[base_entry.clone(), second]).unwrap();
        write_archive_with_custom_manifest(&dup, &[0u8; 64], &mbytes, 2);
        assert!(ProgressivePackManifest::open(&dup).is_err());

        // 9d. Non-finite / negative certified drift bound.
        let nan_drift = tmp.path("nan_drift.flxp01");
        let mut bad = base_entry.clone();
        bad.certified_delta_w_inf = f32::NAN;
        let mbytes = serialize_manifest_entries(&[bad]).unwrap();
        write_archive_with_custom_manifest(&nan_drift, &[0u8; 32], &mbytes, 1);
        assert!(ProgressivePackManifest::open(&nan_drift).is_err());

        let neg_drift = tmp.path("neg_drift.flxp01");
        let mut bad = base_entry.clone();
        bad.certified_delta_w_frob = -0.01;
        let mbytes = serialize_manifest_entries(&[bad]).unwrap();
        write_archive_with_custom_manifest(&neg_drift, &[0u8; 32], &mbytes, 1);
        assert!(ProgressivePackManifest::open(&neg_drift).is_err());

        // 9e. Invalid option tag in manifest.
        let bad_tag = tmp.path("bad_tag.flxp01");
        let mut mbytes = serialize_manifest_entries(std::slice::from_ref(&base_entry)).unwrap();
        // name_len(4) + "w0"(2) + rows(4) + cols(4) = byte 14 is layer_idx option tag.
        mbytes[14] = 2;
        write_archive_with_custom_manifest(&bad_tag, &[0u8; 32], &mbytes, 1);
        assert!(ProgressivePackManifest::open(&bad_tag).is_err());

        // 9f. Trailing unparsed bytes in manifest.
        let trailing = tmp.path("trailing.flxp01");
        let mut mbytes = serialize_manifest_entries(&[base_entry]).unwrap();
        mbytes.push(0xAA);
        write_archive_with_custom_manifest(&trailing, &[0u8; 32], &mbytes, 1);
        assert!(ProgressivePackManifest::open(&trailing).is_err());
    }

    #[test]
    fn progressive_exactness_controller_end_to_end_in_ram_and_nvme_sparse_moe() {
        let tmp = TempPackDir::new("e2e-controller");
        let pack_path = tmp.path("moe_exact.flxp01");

        // Build a synthetic 1-layer, 8-expert MoE where each expert outputs 4 vocab logits
        // from a 4-dim input x: W_exact (BF16) vs W_plane0 (slightly perturbed BF16).
        const NUM_EXPERTS: u32 = 8;
        const VOCAB: usize = 4;
        const HIDDEN: usize = 4;

        let mut writer = ProgressivePackWriter::create(&pack_path).unwrap();
        let mut max_delta_inf = 0.0_f32;

        for expert in 0..NUM_EXPERTS {
            let mut exact_f32 = [0.0_f32; VOCAB * HIDDEN];
            let mut p0_f32 = [0.0_f32; VOCAB * HIDDEN];
            for r in 0..VOCAB {
                for c in 0..HIDDEN {
                    let base = if r == c {
                        1.0 + 0.1 * (expert as f32)
                    } else {
                        0.05 * ((r + c + expert as usize) as f32)
                    };
                    // Expert 1 & 5 have a deliberate small Plane-0 perturbation on rows 0 & 1
                    // that flips a knife-edge logit ordering unless Plane-1 exactness runs!
                    let perturb = match (expert, r, c) {
                        (1 | 5, 0, 0) => 0.12,
                        (1 | 5, 1, 0) => -0.12,
                        _ => 0.01,
                    };
                    exact_f32[r * HIDDEN + c] = base;
                    p0_f32[r * HIDDEN + c] = base + perturb;
                }
            }
            let exact_bf16: Vec<u16> = exact_f32.iter().copied().map(f32_to_bf16_rne).collect();
            let p0_bf16: Vec<u16> = p0_f32.iter().copied().map(f32_to_bf16_rne).collect();

            let mut d_inf = 0.0_f32;
            let mut d_frob_sq = 0.0_f64;
            for (&eb, &pb) in exact_bf16.iter().zip(&p0_bf16) {
                let err = (bf16_bits_to_f32(eb) - bf16_bits_to_f32(pb)).abs();
                d_inf = d_inf.max(err);
                d_frob_sq += f64::from(err) * f64::from(err);
            }
            max_delta_inf = max_delta_inf.max(d_inf);

            let plane0_blob = pack_u16_le(&p0_bf16);
            let plane1_blob = encode_ordered_bf16_residual_plane1(&exact_bf16, &p0_bf16).unwrap();

            writer
                .append_tensor(
                    ProgressiveTensorSpec::moe_expert(
                        format!("layers.0.experts.{expert}.lm_proj"),
                        VOCAB as u32,
                        HIDDEN as u32,
                        0,
                        expert,
                    )
                    .with_bpw(4.5, 6.4)
                    .with_certified_drift(d_inf, d_frob_sq.sqrt() as f32),
                    &plane0_blob,
                    &plane1_blob,
                )
                .unwrap();
        }
        writer.finish().unwrap();

        // Certified logit error radius upper bound for ||x||_1 <= 1.0 across 2 active experts
        // (each expert averaged with weight 0.5): B_t <= max_delta_inf + safety epsilon.
        let logit_err_upper = f64::from(max_delta_inf) + 0.02;
        let profile = CertifiedMarginProfile::new(logit_err_upper, None).unwrap();
        let config = ProgressiveExactnessConfig::new(profile, 4.5, 6.4);

        // Helper computing Plane-0 logits for given input & active experts without touching Plane-1.
        let eval_plane0 =
            |store: &ProgressiveWeightStore, x: &[f32; HIDDEN], experts: &[u32]| -> Vec<f32> {
                let mut logits = vec![0.0_f32; VOCAB];
                let scale = 1.0 / (experts.len() as f32);
                for &e in experts {
                    let name = format!("layers.0.experts.{e}.lm_proj");
                    let p0_bits = unpack_u16_le(store.plane0_bytes(&name).unwrap());
                    for r in 0..VOCAB {
                        let mut acc = 0.0_f32;
                        for c in 0..HIDDEN {
                            acc += bf16_bits_to_f32(p0_bits[r * HIDDEN + c]) * x[c];
                        }
                        logits[r] += acc * scale;
                    }
                }
                logits
            };

        // 4 decode steps:
        // - Step 0: wide margin on token 2 -> certified directly at Plane-0 (0 Plane-1 reads!)
        // - Step 1: knife-edge between token 0 and token 1 on experts [1, 5] -> Plane-0 picks 0,
        //           exact BF16 picks 1 (argmax flip prevented!)
        // - Step 2: wide margin on token 3 -> certified at Plane-0 (0 Plane-1 reads!)
        // - Step 3: knife-edge repeat on experts [1, 5] -> hits LRU cache in NvmeSparseMoE!
        let step_inputs: [([f32; HIDDEN], Vec<u32>); 4] = [
            ([0.0, 0.0, 1.0, 0.0], vec![0, 2]),
            ([0.48, 0.52, 0.0, 0.0], vec![1, 5]),
            ([0.0, 0.0, 0.0, 1.0], vec![3, 7]),
            ([0.47, 0.53, 0.0, 0.0], vec![1, 5]),
        ];

        let run_with_backing = |backing: ProgressiveBacking| {
            let store = ProgressiveWeightStore::open(&pack_path, backing).unwrap();
            let p0_logits: Vec<Vec<f32>> = step_inputs
                .iter()
                .map(|(x, experts)| eval_plane0(&store, x, experts))
                .collect();

            // 1) Single-step decide_step loop
            let escalated_xs = [step_inputs[1].0, step_inputs[3].0];
            let mut esc_idx = 0usize;
            let mut oracle = ProgressiveStoreOracle::new(store, move |st, active| {
                let x = escalated_xs[esc_idx];
                esc_idx += 1;
                let fetched = st.fetch_active_moe_plane1(0, active)?;
                let mut logits = vec![0.0_f32; VOCAB];
                let scale = 1.0 / (fetched.len() as f32);
                for (name, p1_bytes) in fetched {
                    let p0_bits = unpack_u16_le(st.plane0_bytes(&name)?);
                    let exact_bits = reconstruct_bf16_from_ordered_residual(&p0_bits, &p1_bytes)?;
                    for r in 0..VOCAB {
                        let mut acc = 0.0_f32;
                        for c in 0..HIDDEN {
                            acc += bf16_bits_to_f32(exact_bits[r * HIDDEN + c]) * x[c];
                        }
                        logits[r] += acc * scale;
                    }
                }
                Ok(logits)
            });

            let mut ctrl = ProgressiveExactnessController::new(config).unwrap();
            let mut single_outcomes = Vec::new();
            for (step_idx, (_, experts)) in step_inputs.iter().enumerate() {
                oracle.set_active_experts(experts);
                let out = ctrl
                    .decide_step(step_idx, &p0_logits[step_idx], &mut oracle)
                    .unwrap();
                single_outcomes.push(out);
            }
            let single_stats = oracle.io_stats();
            let single_tel = ctrl.telemetry();
            assert_eq!(oracle.exact_recomputations(), 2);

            // 2) Batched speculative window via decide_speculative_window
            let store_win = ProgressiveWeightStore::open(&pack_path, backing).unwrap();
            let mut win_esc_idx = 0usize;
            let mut win_oracle = ProgressiveStoreOracle::new(store_win, move |st, active| {
                let x = escalated_xs[win_esc_idx];
                win_esc_idx += 1;
                let fetched = st.fetch_active_moe_plane1(0, active)?;
                let mut logits = vec![0.0_f32; VOCAB];
                let scale = 1.0 / (fetched.len() as f32);
                for (name, p1_bytes) in fetched {
                    let p0_bits = unpack_u16_le(st.plane0_bytes(&name)?);
                    let exact_bits = reconstruct_bf16_from_ordered_residual(&p0_bits, &p1_bytes)?;
                    for r in 0..VOCAB {
                        let mut acc = 0.0_f32;
                        for c in 0..HIDDEN {
                            acc += bf16_bits_to_f32(exact_bits[r * HIDDEN + c]) * x[c];
                        }
                        logits[r] += acc * scale;
                    }
                }
                Ok(logits)
            });
            win_oracle
                .set_per_step_active_experts(step_inputs.iter().map(|(_, e)| e.clone()).collect());

            let mut win_ctrl = ProgressiveExactnessController::new(config).unwrap();
            let refs: Vec<&[f32]> = p0_logits.iter().map(Vec::as_slice).collect();
            let win_outcomes = win_ctrl
                .decide_speculative_window(&refs, |uncertified| {
                    win_oracle.recompute_exact_window(uncertified)
                })
                .unwrap();

            assert_eq!(win_outcomes, single_outcomes);
            assert_eq!(win_ctrl.telemetry(), single_tel);
            assert_eq!(win_oracle.io_stats(), single_stats);

            (single_outcomes, single_tel, single_stats)
        };

        let (ram_outcomes, ram_tel, ram_stats) = run_with_backing(ProgressiveBacking::InRam);
        let (nvme_outcomes, nvme_tel, nvme_stats) =
            run_with_backing(ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 8192,
            });

        // Both backing modes MUST produce bit-identical outcomes and exact BF16 guarantees!
        assert_eq!(ram_outcomes, nvme_outcomes);
        assert_eq!(ram_tel, nvme_tel);
        assert!(ram_tel.exact_bf16_equivalence_guaranteed());
        assert_eq!(ram_tel.total_tokens, 4);
        assert_eq!(ram_tel.plane0_certified_exact_tokens, 2);
        assert_eq!(ram_tel.plane1_escalated_tokens, 2);
        assert_eq!(ram_tel.argmax_flips_prevented, 2);

        assert!(matches!(
            ram_outcomes[0],
            ProgressiveStepOutcome::CertifiedPlane0Exact { token_id: 2, .. }
        ));
        assert!(matches!(
            ram_outcomes[1],
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: Some(0),
                exact_token_id: 1,
                prevented_argmax_flip: true,
                reason: EscalationReason::MarginBelowCertifiedThreshold,
            }
        ));
        assert!(matches!(
            ram_outcomes[2],
            ProgressiveStepOutcome::CertifiedPlane0Exact { token_id: 3, .. }
        ));
        assert!(matches!(
            ram_outcomes[3],
            ProgressiveStepOutcome::EscalatedToPlane1Exact {
                plane0_token_id: Some(0),
                exact_token_id: 1,
                prevented_argmax_flip: true,
                reason: EscalationReason::MarginBelowCertifiedThreshold,
            }
        ));

        // InRam: 4 Plane-1 fetches (2 escalated steps x 2 active experts), 0 NVMe reads.
        assert_eq!(ram_stats.total_requests, 4);
        assert_eq!(ram_stats.ram_hits, 4);
        assert_eq!(ram_stats.nvme_reads, 0);
        assert_eq!(ram_stats.nvme_bytes_read, 0);

        // NvmeSparseMoE: 2 NVMe reads on step 1 (only experts 1 & 5!), 2 LRU hits on step 3!
        // Inactive experts (0, 2, 3, 4, 6, 7) were NEVER read from NVMe!
        assert_eq!(nvme_stats.total_requests, 4);
        assert_eq!(nvme_stats.nvme_reads, 2);
        assert_eq!(nvme_stats.lru_hits, 2);
        assert_eq!(nvme_stats.ram_hits, 0);
    }

    #[test]
    fn ordered_bf16_residual_exhaustive_65536_roundtrip_and_env_parsing() {
        let all_bf16: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
        let shifted_p0: Vec<u16> = all_bf16.iter().map(|&b| b.wrapping_add(37)).collect();

        for &bits in &all_bf16 {
            let ord = bf16_to_ordered_i16(bits);
            assert_eq!(ordered_i16_to_bf16(ord), bits);
            let zz = zigzag_encode_i16(ord);
            assert_eq!(zigzag_decode_u16(zz), ord);
        }

        let frame = encode_ordered_bf16_residual_plane1(&all_bf16, &shifted_p0).unwrap();
        let recon = reconstruct_bf16_from_ordered_residual(&shifted_p0, &frame).unwrap();
        assert_eq!(recon, all_bf16);

        // Corrupt frame fails closed.
        assert!(reconstruct_bf16_from_ordered_residual(&shifted_p0, &frame[..8]).is_err());

        // Environment variable parser checks.
        assert_eq!(parse_progressive_env(None, None, None).unwrap(), None);
        assert_eq!(parse_progressive_env(Some("0"), None, None).unwrap(), None);
        assert!(parse_progressive_env(Some("1"), None, None).is_err());
        assert!(parse_progressive_env(Some("bogus"), Some("model.flxp01"), None).is_err());

        let ram_cfg = parse_progressive_env(Some("1"), Some("model.flxp01"), None)
            .unwrap()
            .unwrap();
        assert_eq!(ram_cfg.pack_path, PathBuf::from("model.flxp01"));
        assert_eq!(ram_cfg.backing, ProgressiveBacking::InRam);

        let nvme_cfg = parse_progressive_env(Some("1"), Some("moe.flxp01"), Some("512"))
            .unwrap()
            .unwrap();
        assert_eq!(
            nvme_cfg.backing,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 512 * 1024 * 1024,
            }
        );

        let nvme_default = parse_progressive_env(Some("nvme"), Some("moe.flxp01"), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            nvme_default.backing,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: DEFAULT_NVME_CACHE_MIB * 1024 * 1024,
            }
        );
    }

    #[test]
    fn writer_validation_empty_archive_dense_global_fetches_and_tick_renumbering() {
        let tmp = TempPackDir::new("edge-cases");

        // 1. Empty FLXP01 archive (0 tensors) round-trips cleanly.
        let empty_pack = tmp.path("empty_valid.flxp01");
        let empty_manifest = ProgressivePackWriter::create(&empty_pack)
            .unwrap()
            .finish()
            .unwrap();
        assert!(empty_manifest.is_empty());
        assert_eq!(empty_manifest.len(), 0);
        assert_eq!(empty_manifest.total_plane0_bytes().unwrap(), 0);
        assert_eq!(empty_manifest.total_plane1_bytes().unwrap(), 0);
        let empty_store = ProgressiveWeightStore::open(
            &empty_pack,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 1024,
            },
        )
        .unwrap();
        assert!(empty_store.is_empty());

        // 2. Writer validation rejects invalid metadata cleanly.
        let pack_path = tmp.path("dense_global.flxp01");
        let mut writer = ProgressivePackWriter::create(&pack_path).unwrap();
        assert!(
            writer
                .append_tensor(ProgressiveTensorSpec::dense("", 4, 4, None), &[1], &[2])
                .is_err()
        );
        assert!(
            writer
                .append_tensor(ProgressiveTensorSpec::dense("z", 0, 4, None), &[1], &[2])
                .is_err()
        );
        assert!(
            writer
                .append_tensor(
                    ProgressiveTensorSpec::dense("nan", 4, 4, None).with_bpw(f32::NAN, 1.0),
                    &[1],
                    &[2]
                )
                .is_err()
        );
        assert!(
            writer
                .append_tensor(
                    ProgressiveTensorSpec::dense("neg", 4, 4, None).with_certified_drift(-0.1, 0.0),
                    &[1],
                    &[2]
                )
                .is_err()
        );

        writer
            .append_tensor(
                ProgressiveTensorSpec::dense("model.layers.0.attn.k_proj", 8, 8, Some(0)),
                &[1, 2, 3, 4],
                &[5, 6, 7, 8],
            )
            .unwrap();
        writer
            .append_tensor(
                ProgressiveTensorSpec::dense("model.layers.0.attn.q_proj", 8, 8, Some(0)),
                &[],
                &[],
            )
            .unwrap();
        writer
            .append_tensor(
                ProgressiveTensorSpec::dense("lm_head.weight", 8, 8, None),
                &[9, 10],
                &[11, 12, 13],
            )
            .unwrap();
        // Duplicate tensor name rejected.
        assert!(
            writer
                .append_tensor(
                    ProgressiveTensorSpec::dense("lm_head.weight", 8, 8, None),
                    &[1],
                    &[2]
                )
                .is_err()
        );
        writer.finish().unwrap();

        let mut store = ProgressiveWeightStore::open(
            &pack_path,
            ProgressiveBacking::NvmeSparseMoE {
                cache_budget_bytes: 1024,
            },
        )
        .unwrap();
        let dense = store.fetch_layer_dense_plane1(0).unwrap();
        assert_eq!(dense.len(), 2);
        assert_eq!(dense[0].0, "model.layers.0.attn.k_proj");
        assert_eq!(dense[0].1.as_ref(), &[5, 6, 7, 8]);
        assert_eq!(dense[1].0, "model.layers.0.attn.q_proj");
        assert!(dense[1].1.is_empty());

        let global = store.fetch_global_plane1().unwrap();
        assert_eq!(global.len(), 1);
        assert_eq!(global[0].0, "lm_head.weight");
        assert_eq!(global[0].1.as_ref(), &[11, 12, 13]);

        assert!(
            store
                .fetch_active_moe_plane1(0, &[0, 1])
                .unwrap()
                .is_empty()
        );
        assert!(store.fetch_layer_dense_plane1(99).unwrap().is_empty());

        store.reset_io_counters();
        let s = store.io_stats();
        assert_eq!(s.total_requests, 0);
        assert_eq!(s.nvme_reads, 0);
        assert!(s.ram_bytes_resident > 0);
        assert!(s.cached_bytes_current > 0);

        // 3. Direct BoundedPlane1Lru tick wraparound preserves strict LRU order.
        let mut lru = BoundedPlane1Lru::new(16);
        lru.next_tick = u64::MAX - 2;
        assert_eq!(lru.insert(10, Arc::from([1u8; 8])), 0);
        assert_eq!(lru.insert(20, Arc::from([2u8; 8])), 0);
        // Touch 10 so 20 is strictly oldest; this hits next_tick == u64::MAX and renumbers.
        assert!(lru.get(10).is_some());
        assert_eq!(lru.insert(30, Arc::from([3u8; 8])), 1);
        assert!(lru.get(10).is_some());
        assert!(lru.get(20).is_none());
        assert!(lru.get(30).is_some());
    }
}
