// SPDX-License-Identifier: AGPL-3.0-only

//! Bit-exact lossless multi-variant weight delta archive (`FLXD01`) and GPU hot-swapper.
//!
//! Stores zero-error deltas between a base checkpoint and a derived variant (fine-tune,
//! abliterated/uncensored variant, RLHF update, or domain adapter) using order-preserving
//! bijections in $\mathbb{Z}_{2^b}$ (`atlas_quant::proof_codecs::{ord_u4, ord_u8, ord_bf16}`),
//! ZigZag encoding, and `tANS` entropy coding (`L = 2048, R = 11`).
//!
//! Each tensor automatically selects the smallest lossless mode:
//! - [`VariantTensorMode::Identical`]: `0` payload bytes when `base == target` bit-for-bit.
//! - [`VariantTensorMode::ModularDelta`]: ZigZag + `tANS` modular delta when correlated
//!   ($\rho > 0.5$) and smaller than raw bytes; supports instant in-place GPU apply
//!   (`direction = +1`) and exact reversible rollback (`direction = -1`).
//! - [`VariantTensorMode::RawReplace`]: raw little-endian target fallback when uncorrelated.
//!
//! Every `FLXD01` archive cryptographically binds `base_merkle_root` and `target_merkle_root`
//! in both the preamble and the SHA-256-authenticated trailing directory, plus per-tensor
//! payload SHA-256 digests, failing closed on any truncation, corruption, tamper, or wrong base.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use atlas_quant::progressive_bf16::{zigzag_decode_u16, zigzag_encode_i16};
use atlas_quant::proof_codecs::{ord_bf16, ord_u4, ord_u8, unord_bf16, unord_u4, unord_u8};
use atlas_quant::tans::TansCodebook;
use ring::digest::SHA256;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// 8-byte magic header identifying a Flux Variant Delta (`FLXD01`) binary archive.
pub const FLXD_MAGIC: &[u8; 8] = b"FLXD01\0\0";
/// Binary format version for `FLXD01` archives.
pub const FLXD_VERSION: u32 = 1;
/// Hard upper bound on tensor entries admitted in a `FLXD01` archive.
pub const FLXD_MAX_TENSORS: usize = 65_536;
/// Hard upper bound on `FLXD01` authenticated directory bytes (`64 MiB`).
pub const FLXD_MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
/// Hard upper bound on a single tensor's uncompressed raw byte size (`4 GiB`)
/// to reject tiny compressed decompression bombs before allocating host/GPU buffers.
pub const FLXD_MAX_TENSOR_RAW_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Hard upper bound on cumulative uncompressed raw bytes across an entire `FLXD01` archive (`128 GiB`).
pub const FLXD_MAX_ARCHIVE_RAW_BYTES: u64 = 128 * 1024 * 1024 * 1024;
/// Hard upper bound on model or tensor UTF-8 name byte length.
pub const FLXD_MAX_NAME_BYTES: usize = 4096;
/// Byte width of SHA-256 digests and Merkle roots in `FLXD01`.
pub const FLXD_SHA256_BYTES: usize = 32;

/// Compiled CUDA module hosting the modular delta patching kernels
/// (`kernels/gb10/common/modular_delta_apply.cu`).
pub const MODULAR_DELTA_KERNEL_MODULE: &str = "modular_delta_apply";
/// Packed `NVFP4` (`u4`, 2 nibbles/byte) modular delta apply/undo GPU kernel.
pub const MODULAR_DELTA_U4_KERNEL: &str = "modular_delta_apply_u4";
/// `FP8` (`u8`) modular delta apply/undo GPU kernel.
pub const MODULAR_DELTA_U8_KERNEL: &str = "modular_delta_apply_u8";
/// `BF16` (`u16`) modular delta apply/undo GPU kernel.
pub const MODULAR_DELTA_BF16_KERNEL: &str = "modular_delta_apply_bf16";

// Fixed 96-byte preamble:
//   [0..8]   magic (`FLXD01\0\0`)
//   [8..12]  version (`u32` LE)
//   [12..16] tensor_count (`u32` LE)
//   [16..24] directory_offset (`u64` LE)
//   [24..32] directory_len (`u64` LE)
//   [32..64] base_merkle_root (`[u8; 32]`)
//   [64..96] target_merkle_root (`[u8; 32]`)
const FLXD_PREAMBLE_BYTES: usize = 96;
const FLXD_PAYLOAD_ALIGN: usize = 16;
// Per-entry fixed metadata after variable-length name:
//   dtype(1) + mode(1) + reserved(2) + num_elems(8) + payload_offset(8) +
//   payload_len(8) + payload_sha256(32) = 60 bytes.
const FLXD_FIXED_ENTRY_BYTES: usize = 4 + 8 + 8 + 8 + FLXD_SHA256_BYTES;
// ModularDelta payload preamble: num_streams(1) + reserved(3).
const MODULAR_PAYLOAD_HEADER_BYTES: usize = 4;
// Per-stream fixed header: counts[256] (512 B) + init_state (2 B) + reserved (2 B) + len (8 B).
const MODULAR_STREAM_HEADER_BYTES: usize = 256 * size_of::<u16>() + 2 + 2 + 8;

const KERNEL_BLOCK_THREADS: u32 = 256;
// Capped well below CUDA's 2^31 - 1 gridDim.x limit; kernels use grid-stride loops for larger spans.
const KERNEL_MAX_GRID_X: u64 = 1_048_576;

/// Supported weight element dtypes for `FLXD01` modular variant deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum VariantDeltaDtype {
    /// Packed 4-bit `NVFP4` (`E2M1`, 2 nibbles per byte, even `num_elems`).
    U4 = 1,
    /// 8-bit `FP8` weights (`1` byte per element).
    U8 = 2,
    /// 16-bit `BF16` weights (`2` bytes per element, little-endian).
    Bf16 = 3,
}

impl VariantDeltaDtype {
    /// Canonical wire byte representation.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Exact raw byte length for `num_elems` logical weights of this dtype.
    ///
    /// # Errors
    /// Fails closed if `num_elems == 0`, if `U4` has an odd element count, or on `u64` overflow.
    pub fn raw_byte_len(self, num_elems: u64) -> Result<u64> {
        ensure!(
            num_elems > 0,
            "FLXD01 tensor element count must be > 0 for {self}"
        );
        match self {
            Self::U4 => {
                ensure!(
                    num_elems.is_multiple_of(2),
                    "FLXD01 U4 tensor num_elems={num_elems} must be even (2 nibbles/byte)"
                );
                Ok(num_elems / 2)
            }
            Self::U8 => Ok(num_elems),
            Self::Bf16 => num_elems
                .checked_mul(2)
                .context("FLXD01 BF16 raw byte length overflows u64"),
        }
    }

    /// Name of the matching GPU kernel entry point in [`MODULAR_DELTA_KERNEL_MODULE`].
    #[must_use]
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::U4 => MODULAR_DELTA_U4_KERNEL,
            Self::U8 => MODULAR_DELTA_U8_KERNEL,
            Self::Bf16 => MODULAR_DELTA_BF16_KERNEL,
        }
    }
}

impl fmt::Display for VariantDeltaDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::U4 => f.write_str("u4"),
            Self::U8 => f.write_str("u8"),
            Self::Bf16 => f.write_str("bf16"),
        }
    }
}

impl TryFrom<u8> for VariantDeltaDtype {
    type Error = anyhow::Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::U4),
            2 => Ok(Self::U8),
            3 => Ok(Self::Bf16),
            other => bail!("unknown FLXD01 variant delta dtype tag: {other}"),
        }
    }
}

/// Per-tensor storage strategy selected automatically by [`VariantDeltaPackWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum VariantTensorMode {
    /// Base and target tensors are 100% bit-for-bit identical (`0` payload bytes stored).
    Identical = 0,
    /// Bit-exact modular $\mathbb{Z}_{2^b}$ ZigZag + `tANS` delta (strictly smaller than raw).
    ModularDelta = 1,
    /// Uncompressed little-endian target fallback when base and target are uncorrelated.
    RawReplace = 2,
}

impl VariantTensorMode {
    /// Canonical wire byte representation.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

impl fmt::Display for VariantTensorMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identical => f.write_str("identical"),
            Self::ModularDelta => f.write_str("modular_delta"),
            Self::RawReplace => f.write_str("raw_replace"),
        }
    }
}

impl TryFrom<u8> for VariantTensorMode {
    type Error = anyhow::Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Identical),
            1 => Ok(Self::ModularDelta),
            2 => Ok(Self::RawReplace),
            other => bail!("unknown FLXD01 tensor mode tag: {other}"),
        }
    }
}

/// Direction passed to `modular_delta_apply_{u4,u8,bf16}` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum DeltaDirection {
    /// Forward apply (`+1`): `target = unord((ord(base) + delta) mod 2^b)`.
    Apply = 1,
    /// Exact reversible rollback (`-1`): `base = unord((ord(target) - delta) mod 2^b)`.
    Undo = -1,
}

impl DeltaDirection {
    /// ABI integer passed to the CUDA kernel's `int32_t direction` parameter.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Cryptographically authenticated archive metadata parsed from a `FLXD01` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantDeltaHeader {
    /// Archive format version (`1`).
    pub version: u32,
    /// SHA-256 Merkle root of the required base checkpoint.
    pub base_merkle_root: [u8; FLXD_SHA256_BYTES],
    /// SHA-256 Merkle root of the reconstructed target variant checkpoint.
    pub target_merkle_root: [u8; FLXD_SHA256_BYTES],
    /// Human-readable base model identifier.
    pub base_model_name: String,
    /// Human-readable target variant identifier.
    pub target_model_name: String,
    /// Verified SHA-256 digest of the serialized directory body.
    pub directory_sha256: [u8; FLXD_SHA256_BYTES],
}

/// Validated directory record for one tensor inside a `FLXD01` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlxdTensorEntry {
    /// Unique UTF-8 tensor identifier.
    pub name: String,
    /// Logical element dtype (`U4`, `U8`, or `Bf16`).
    pub dtype: VariantDeltaDtype,
    /// Storage mode (`Identical`, `ModularDelta`, or `RawReplace`).
    pub mode: VariantTensorMode,
    /// Number of logical weight elements (`2 * packed_bytes` for `U4`, element count for `U8`/`Bf16`).
    pub num_elems: u64,
    /// Byte offset of payload inside the `FLXD01` archive.
    pub payload_offset: u64,
    /// Exact byte length of payload (`0` for [`VariantTensorMode::Identical`]).
    pub payload_len: u64,
    /// SHA-256 digest of the payload bytes.
    pub payload_sha256: [u8; FLXD_SHA256_BYTES],
}

impl FlxdTensorEntry {
    /// Uncompressed raw byte size of the represented tensor.
    ///
    /// # Errors
    /// Propagates dtype validation errors (e.g. odd `U4` count or `u64` overflow).
    pub fn raw_byte_len(&self) -> Result<u64> {
        self.dtype.raw_byte_len(self.num_elems)
    }
}

/// High-level summary of a validated `FLXD01` multi-variant delta archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantDeltaSummary {
    /// Human-readable base model name bound into the header.
    pub base_model_name: String,
    /// Human-readable target variant name bound into the header.
    pub target_model_name: String,
    /// Cryptographic base checkpoint Merkle root.
    pub base_merkle_root: [u8; FLXD_SHA256_BYTES],
    /// Cryptographic target variant Merkle root.
    pub target_merkle_root: [u8; FLXD_SHA256_BYTES],
    /// Total tensor entries in the archive.
    pub total_tensors: usize,
    /// Count of tensors stored with `0` bytes ([`VariantTensorMode::Identical`]).
    pub identical_tensors: usize,
    /// Count of tensors stored as compressed modular deltas ([`VariantTensorMode::ModularDelta`]).
    pub modular_delta_tensors: usize,
    /// Count of tensors stored as raw fallback replacements ([`VariantTensorMode::RawReplace`]).
    pub raw_replace_tensors: usize,
    /// Sum of uncompressed raw tensor bytes across all entries.
    pub total_raw_bytes: u64,
    /// Sum of compressed payload bytes across all entries.
    pub total_payload_bytes: u64,
    /// Total `FLXD01` archive file size in bytes (preamble + aligned payloads + directory).
    pub archive_bytes: u64,
}

impl VariantDeltaSummary {
    /// Ratio of uncompressed tensor bytes to stored payload bytes (`total_raw / total_payload`).
    ///
    /// When every tensor is identical (`total_payload_bytes == 0`), falls back to
    /// `total_raw_bytes / archive_bytes.max(1)` (or `1.0` for an empty archive).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.total_raw_bytes == 0 {
            return 1.0;
        }
        let denom = if self.total_payload_bytes > 0 {
            self.total_payload_bytes
        } else {
            self.archive_bytes.max(1)
        };
        self.total_raw_bytes as f64 / denom as f64
    }

    /// End-to-end archive compression ratio (`total_raw_bytes / archive_bytes`).
    #[must_use]
    pub fn archive_compression_ratio(&self) -> f64 {
        if self.total_raw_bytes == 0 {
            return 1.0;
        }
        self.total_raw_bytes as f64 / self.archive_bytes.max(1) as f64
    }

    /// Lowercase 64-character hexadecimal string for `base_merkle_root`.
    #[must_use]
    pub fn base_merkle_hex(&self) -> String {
        format_sha256_hex(&self.base_merkle_root)
    }

    /// Lowercase 64-character hexadecimal string for `target_merkle_root`.
    #[must_use]
    pub fn target_merkle_hex(&self) -> String {
        format_sha256_hex(&self.target_merkle_root)
    }
}

/// Decoded per-tensor delta ready for CPU reconstruction or GPU hot-swap dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodedTensorDelta {
    /// Tensor is identical between base and variant (`0` work required).
    Identical {
        /// Logical element dtype.
        dtype: VariantDeltaDtype,
        /// Logical element count.
        num_elems: u64,
    },
    /// Decoded ZigZag modular delta bytes in exact GPU kernel input layout:
    /// - `U4`: packed nibbles (`num_elems / 2` bytes)
    /// - `U8`: FP8 ZigZag delta bytes (`num_elems` bytes)
    /// - `Bf16`: little-endian `u16` ZigZag deltas (`num_elems * 2` bytes)
    ModularDelta {
        /// Logical element dtype.
        dtype: VariantDeltaDtype,
        /// Logical element count.
        num_elems: u64,
        /// Uncompressed ZigZag delta buffer matching `modular_delta_apply_{u4,u8,bf16}`.
        zz_delta_bytes: Vec<u8>,
    },
    /// Raw little-endian target weight bytes for uncorrelated tensors.
    RawReplace {
        /// Logical element dtype.
        dtype: VariantDeltaDtype,
        /// Logical element count.
        num_elems: u64,
        /// Exact raw target tensor bytes.
        raw_target_bytes: Vec<u8>,
    },
}

impl DecodedTensorDelta {
    /// Logical element dtype of this tensor.
    #[must_use]
    pub const fn dtype(&self) -> VariantDeltaDtype {
        match self {
            Self::Identical { dtype, .. }
            | Self::ModularDelta { dtype, .. }
            | Self::RawReplace { dtype, .. } => *dtype,
        }
    }

    /// Storage mode of this tensor.
    #[must_use]
    pub const fn mode(&self) -> VariantTensorMode {
        match self {
            Self::Identical { .. } => VariantTensorMode::Identical,
            Self::ModularDelta { .. } => VariantTensorMode::ModularDelta,
            Self::RawReplace { .. } => VariantTensorMode::RawReplace,
        }
    }

    /// Logical element count of this tensor.
    #[must_use]
    pub const fn num_elems(&self) -> u64 {
        match self {
            Self::Identical { num_elems, .. }
            | Self::ModularDelta { num_elems, .. }
            | Self::RawReplace { num_elems, .. } => *num_elems,
        }
    }

    /// Apply this delta on CPU to `base_bytes`, reconstructing the bit-exact target bytes.
    ///
    /// # Errors
    /// Fails closed if `base_bytes.len()` does not match the tensor's raw byte length.
    pub fn apply_cpu(&self, base_bytes: &[u8]) -> Result<Vec<u8>> {
        let expected_len = usize::try_from(self.dtype().raw_byte_len(self.num_elems())?)
            .context("tensor raw byte length exceeds usize")?;
        ensure!(
            base_bytes.len() == expected_len,
            "base tensor byte length mismatch: expected {expected_len}, got {}",
            base_bytes.len()
        );
        match self {
            Self::Identical { .. } => Ok(base_bytes.to_vec()),
            Self::RawReplace {
                raw_target_bytes, ..
            } => Ok(raw_target_bytes.clone()),
            Self::ModularDelta {
                dtype,
                zz_delta_bytes,
                ..
            } => apply_modular_cpu(*dtype, base_bytes, zz_delta_bytes, DeltaDirection::Apply),
        }
    }

    /// Reverse a modular or identical delta on CPU from `target_bytes`, reconstructing `base_bytes`.
    ///
    /// # Errors
    /// Fails closed on length mismatch or if mode is [`VariantTensorMode::RawReplace`]
    /// (which overwrites base weights and cannot be undone without a base copy).
    pub fn undo_cpu(&self, target_bytes: &[u8]) -> Result<Vec<u8>> {
        let expected_len = usize::try_from(self.dtype().raw_byte_len(self.num_elems())?)
            .context("tensor raw byte length exceeds usize")?;
        ensure!(
            target_bytes.len() == expected_len,
            "target tensor byte length mismatch: expected {expected_len}, got {}",
            target_bytes.len()
        );
        match self {
            Self::Identical { .. } => Ok(target_bytes.to_vec()),
            Self::ModularDelta {
                dtype,
                zz_delta_bytes,
                ..
            } => apply_modular_cpu(*dtype, target_bytes, zz_delta_bytes, DeltaDirection::Undo),
            Self::RawReplace { .. } => {
                bail!("cannot undo RawReplace tensor in-place without base checkpoint bytes")
            }
        }
    }
}

/// Format a 32-byte SHA-256 digest as a 64-character lowercase hexadecimal string.
#[must_use]
pub fn format_sha256_hex(digest: &[u8; FLXD_SHA256_BYTES]) -> String {
    let mut out = String::with_capacity(FLXD_SHA256_BYTES * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Compute a deterministic SHA-256 checkpoint Merkle root over `(tensor_name, tensor_sha256)` pairs.
///
/// Entries are sorted by UTF-8 tensor name before hashing with length-prefixed domain separation
/// so checkpoint order on disk never changes the root.
#[must_use]
pub fn compute_checkpoint_merkle_root(
    tensor_hashes: &[(&str, [u8; FLXD_SHA256_BYTES])],
) -> [u8; FLXD_SHA256_BYTES] {
    let mut sorted: Vec<(&str, [u8; FLXD_SHA256_BYTES])> = tensor_hashes.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));

    let mut ctx = ring::digest::Context::new(&SHA256);
    ctx.update(b"FLXD01-MERKLE-V1\0");
    ctx.update(&(sorted.len() as u64).to_le_bytes());
    for (name, hash) in sorted {
        ctx.update(&(name.len() as u64).to_le_bytes());
        ctx.update(name.as_bytes());
        ctx.update(&hash);
    }
    let digest = ctx.finish();
    let mut out = [0u8; FLXD_SHA256_BYTES];
    out.copy_from_slice(digest.as_ref());
    out
}

fn sha256_bytes(data: &[u8]) -> [u8; FLXD_SHA256_BYTES] {
    let digest = ring::digest::digest(&SHA256, data);
    let mut out = [0u8; FLXD_SHA256_BYTES];
    out.copy_from_slice(digest.as_ref());
    out
}

fn digests_equal(a: &[u8; FLXD_SHA256_BYTES], b: &[u8; FLXD_SHA256_BYTES]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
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
const fn zigzag_decode_u8(zz: u8) -> u8 {
    (((zz >> 1) as i8) ^ -((zz & 1) as i8)) as u8
}

fn apply_modular_cpu(
    dtype: VariantDeltaDtype,
    input_bytes: &[u8],
    zz_delta_bytes: &[u8],
    direction: DeltaDirection,
) -> Result<Vec<u8>> {
    ensure!(
        input_bytes.len() == zz_delta_bytes.len(),
        "modular delta buffer length mismatch: input={} bytes, delta={} bytes",
        input_bytes.len(),
        zz_delta_bytes.len()
    );
    let forward = matches!(direction, DeltaDirection::Apply);
    match dtype {
        VariantDeltaDtype::U4 => {
            let mut out = Vec::with_capacity(input_bytes.len());
            for (&b, &zz) in input_bytes.iter().zip(zz_delta_bytes) {
                let o_lo = ord_u4(b & 0x0F);
                let o_hi = ord_u4(b >> 4);
                let d_lo = zigzag_decode_u4(zz & 0x0F);
                let d_hi = zigzag_decode_u4(zz >> 4);
                let (r_lo, r_hi) = if forward {
                    (
                        o_lo.wrapping_add(d_lo) & 0x0F,
                        o_hi.wrapping_add(d_hi) & 0x0F,
                    )
                } else {
                    (
                        o_lo.wrapping_sub(d_lo) & 0x0F,
                        o_hi.wrapping_sub(d_hi) & 0x0F,
                    )
                };
                out.push(unord_u4(r_lo) | (unord_u4(r_hi) << 4));
            }
            Ok(out)
        }
        VariantDeltaDtype::U8 => {
            let mut out = Vec::with_capacity(input_bytes.len());
            for (&b, &zz) in input_bytes.iter().zip(zz_delta_bytes) {
                let o = ord_u8(b);
                let d = zigzag_decode_u8(zz);
                let r = if forward {
                    o.wrapping_add(d)
                } else {
                    o.wrapping_sub(d)
                };
                out.push(unord_u8(r));
            }
            Ok(out)
        }
        VariantDeltaDtype::Bf16 => {
            ensure!(
                input_bytes.len().is_multiple_of(2),
                "BF16 byte slice length {} must be even",
                input_bytes.len()
            );
            let mut out = Vec::with_capacity(input_bytes.len());
            for (bc, zc) in input_bytes
                .chunks_exact(2)
                .zip(zz_delta_bytes.chunks_exact(2))
            {
                let b = u16::from_le_bytes([bc[0], bc[1]]);
                let zz = u16::from_le_bytes([zc[0], zc[1]]);
                let o = ord_bf16(b);
                let d = zigzag_decode_u16(zz) as u16;
                let r = if forward {
                    o.wrapping_add(d)
                } else {
                    o.wrapping_sub(d)
                };
                out.extend_from_slice(&unord_bf16(r).to_le_bytes());
            }
            Ok(out)
        }
    }
}

fn encode_tans_stream_wire(symbols: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let mut freqs = [0u64; 256];
    for &s in symbols {
        freqs[usize::from(s)] += 1;
    }
    let codebook = TansCodebook::from_frequencies(&freqs)
        .map_err(|err| anyhow::anyhow!("building tANS codebook for variant delta: {err}"))?;
    let (init_state, bitstream) = codebook
        .encode_stream(symbols)
        .map_err(|err| anyhow::anyhow!("encoding tANS stream for variant delta: {err}"))?;

    for &c in codebook.counts() {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&init_state.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    let bs_len =
        u64::try_from(bitstream.len()).context("tANS variant delta bitstream length overflow")?;
    out.extend_from_slice(&bs_len.to_le_bytes());
    out.extend_from_slice(&bitstream);
    Ok(())
}

fn decode_tans_stream_wire(
    payload: &[u8],
    cursor: &mut usize,
    expected_len: usize,
) -> Result<Vec<u8>> {
    let header_end = cursor
        .checked_add(MODULAR_STREAM_HEADER_BYTES)
        .filter(|&e| e <= payload.len())
        .context("truncated FLXD01 tANS stream header")?;
    let _ = header_end;

    let counts_bytes = 256 * size_of::<u16>();
    let mut counts = [0u16; 256];
    for (slot, chunk) in counts
        .iter_mut()
        .zip(payload[*cursor..*cursor + counts_bytes].chunks_exact(2))
    {
        *slot = u16::from_le_bytes([chunk[0], chunk[1]]);
    }
    *cursor += counts_bytes;

    let init_state = read_u16_le(payload, cursor, "tans.init_state")?;
    let reserved = read_u16_le(payload, cursor, "tans.reserved")?;
    ensure!(
        reserved == 0,
        "FLXD01 tANS stream has non-zero reserved field 0x{reserved:04x}"
    );
    let bs_len_u64 = read_u64_le(payload, cursor, "tans.bitstream_len")?;
    let bs_len = usize::try_from(bs_len_u64).context("FLXD01 tANS bitstream_len exceeds usize")?;
    let bs_end = cursor
        .checked_add(bs_len)
        .filter(|&e| e <= payload.len())
        .context("FLXD01 tANS bitstream extends past payload")?;
    let bitstream = &payload[*cursor..bs_end];
    *cursor = bs_end;

    let codebook = TansCodebook::from_normalized_counts(&counts)
        .map_err(|err| anyhow::anyhow!("corrupt FLXD01 tANS codebook: {err}"))?;
    codebook
        .decode_stream(init_state, bitstream, expected_len)
        .map_err(|err| anyhow::anyhow!("corrupt FLXD01 tANS bitstream: {err}"))
}

fn encode_modular_delta_u4_payload(base_packed: &[u8], target_packed: &[u8]) -> Result<Vec<u8>> {
    let mut syms = Vec::with_capacity(base_packed.len());
    for (&b, &t) in base_packed.iter().zip(target_packed) {
        let d_lo = ord_u4(t & 0x0F).wrapping_sub(ord_u4(b & 0x0F)) & 0x0F;
        let d_hi = ord_u4(t >> 4).wrapping_sub(ord_u4(b >> 4)) & 0x0F;
        syms.push(zigzag_encode_u4(d_lo) | (zigzag_encode_u4(d_hi) << 4));
    }
    let mut out =
        Vec::with_capacity(MODULAR_PAYLOAD_HEADER_BYTES + MODULAR_STREAM_HEADER_BYTES + syms.len());
    out.extend_from_slice(&[1u8, 0, 0, 0]);
    encode_tans_stream_wire(&syms, &mut out)?;
    Ok(out)
}

fn encode_modular_delta_u8_payload(base_u8: &[u8], target_u8: &[u8]) -> Result<Vec<u8>> {
    let mut syms = Vec::with_capacity(base_u8.len());
    for (&b, &t) in base_u8.iter().zip(target_u8) {
        let diff = ord_u8(t).wrapping_sub(ord_u8(b)) as i8;
        syms.push(zigzag_encode_i8(diff));
    }
    let mut out =
        Vec::with_capacity(MODULAR_PAYLOAD_HEADER_BYTES + MODULAR_STREAM_HEADER_BYTES + syms.len());
    out.extend_from_slice(&[1u8, 0, 0, 0]);
    encode_tans_stream_wire(&syms, &mut out)?;
    Ok(out)
}

fn encode_modular_delta_bf16_payload(base_bf16: &[u16], target_bf16: &[u16]) -> Result<Vec<u8>> {
    let mut zz_lo = Vec::with_capacity(base_bf16.len());
    let mut zz_hi = Vec::with_capacity(base_bf16.len());
    for (&b, &t) in base_bf16.iter().zip(target_bf16) {
        let diff = ord_bf16(t).wrapping_sub(ord_bf16(b)) as i16;
        let zz = zigzag_encode_i16(diff);
        zz_lo.push((zz & 0xFF) as u8);
        zz_hi.push((zz >> 8) as u8);
    }
    let mut out = Vec::with_capacity(
        MODULAR_PAYLOAD_HEADER_BYTES + 2 * MODULAR_STREAM_HEADER_BYTES + base_bf16.len(),
    );
    out.extend_from_slice(&[2u8, 0, 0, 0]);
    encode_tans_stream_wire(&zz_lo, &mut out)?;
    encode_tans_stream_wire(&zz_hi, &mut out)?;
    Ok(out)
}

fn decode_modular_delta_payload(
    dtype: VariantDeltaDtype,
    num_elems: u64,
    payload: &[u8],
) -> Result<Vec<u8>> {
    let raw_bytes_u64 = dtype.raw_byte_len(num_elems)?;
    ensure!(
        raw_bytes_u64 <= FLXD_MAX_TENSOR_RAW_BYTES,
        "FLXD01 ModularDelta raw byte length {raw_bytes_u64} exceeds maximum {FLXD_MAX_TENSOR_RAW_BYTES}"
    );
    let raw_bytes =
        usize::try_from(raw_bytes_u64).context("FLXD01 tensor byte length exceeds usize")?;
    ensure!(
        payload.len() >= MODULAR_PAYLOAD_HEADER_BYTES,
        "FLXD01 ModularDelta payload truncated ({} bytes)",
        payload.len()
    );
    let num_streams = payload[0];
    let reserved = [payload[1], payload[2], payload[3]];
    ensure!(
        reserved == [0, 0, 0],
        "FLXD01 ModularDelta payload has non-zero reserved bytes {reserved:?}"
    );
    let mut cursor = MODULAR_PAYLOAD_HEADER_BYTES;

    let zz_delta_bytes = match dtype {
        VariantDeltaDtype::U4 | VariantDeltaDtype::U8 => {
            ensure!(
                num_streams == 1,
                "FLXD01 {dtype} ModularDelta expects 1 tANS stream, got {num_streams}"
            );
            decode_tans_stream_wire(payload, &mut cursor, raw_bytes)?
        }
        VariantDeltaDtype::Bf16 => {
            ensure!(
                num_streams == 2,
                "FLXD01 bf16 ModularDelta expects 2 tANS streams, got {num_streams}"
            );
            let elem_count =
                usize::try_from(num_elems).context("FLXD01 BF16 element count exceeds usize")?;
            let zz_lo = decode_tans_stream_wire(payload, &mut cursor, elem_count)?;
            let zz_hi = decode_tans_stream_wire(payload, &mut cursor, elem_count)?;
            let mut interleaved = Vec::with_capacity(raw_bytes);
            for (&lo, &hi) in zz_lo.iter().zip(&zz_hi) {
                interleaved.push(lo);
                interleaved.push(hi);
            }
            interleaved
        }
    };

    ensure!(
        cursor == payload.len(),
        "FLXD01 ModularDelta payload has {} trailing bytes",
        payload.len() - cursor
    );
    Ok(zz_delta_bytes)
}

fn validate_model_name(field: &str, name: &str) -> Result<()> {
    ensure!(!name.is_empty(), "FLXD01 {field} must not be empty");
    ensure!(
        name.len() <= FLXD_MAX_NAME_BYTES,
        "FLXD01 {field} length {} exceeds limit {FLXD_MAX_NAME_BYTES}",
        name.len()
    );
    Ok(())
}

/// Streaming writer for SHA-256-authenticated `FLXD01` multi-variant delta archives.
///
/// Writes a zeroed 96-byte placeholder preamble initially and commits [`FLXD_MAGIC`] only inside
/// [`Self::finish`], ensuring truncated or aborted writes always fail closed on open.
#[derive(Debug)]
pub struct VariantDeltaPackWriter<W: Write + Seek> {
    writer: W,
    base_model_name: String,
    target_model_name: String,
    base_merkle_root: [u8; FLXD_SHA256_BYTES],
    target_merkle_root: [u8; FLXD_SHA256_BYTES],
    entries: Vec<FlxdTensorEntry>,
    seen_names: HashSet<String>,
    cursor: u64,
}

impl VariantDeltaPackWriter<BufWriter<File>> {
    /// Create a new `FLXD01` archive file at `path`.
    ///
    /// # Errors
    /// Fails closed if model names are invalid, creating the file fails, or writing the
    /// placeholder preamble fails.
    pub fn create(
        path: impl AsRef<Path>,
        base_model_name: impl Into<String>,
        target_model_name: impl Into<String>,
        base_merkle_root: [u8; FLXD_SHA256_BYTES],
        target_merkle_root: [u8; FLXD_SHA256_BYTES],
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::create(path_ref)
            .with_context(|| format!("creating FLXD01 archive {}", path_ref.display()))?;
        Self::new(
            BufWriter::new(file),
            base_model_name,
            target_model_name,
            base_merkle_root,
            target_merkle_root,
        )
    }
}

impl<W: Write + Seek> VariantDeltaPackWriter<W> {
    /// Initialize a `FLXD01` writer over any seekable byte sink.
    ///
    /// # Errors
    /// Fails closed if model names are empty or oversized, or if writing the placeholder fails.
    pub fn new(
        mut writer: W,
        base_model_name: impl Into<String>,
        target_model_name: impl Into<String>,
        base_merkle_root: [u8; FLXD_SHA256_BYTES],
        target_merkle_root: [u8; FLXD_SHA256_BYTES],
    ) -> Result<Self> {
        let base_model_name = base_model_name.into();
        let target_model_name = target_model_name.into();
        validate_model_name("base_model_name", &base_model_name)?;
        validate_model_name("target_model_name", &target_model_name)?;

        writer
            .seek(SeekFrom::Start(0))
            .context("seeking FLXD01 writer to start")?;
        writer
            .write_all(&[0u8; FLXD_PREAMBLE_BYTES])
            .context("writing FLXD01 placeholder preamble")?;

        Ok(Self {
            writer,
            base_model_name,
            target_model_name,
            base_merkle_root,
            target_merkle_root,
            entries: Vec::new(),
            seen_names: HashSet::new(),
            cursor: FLXD_PREAMBLE_BYTES as u64,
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

    /// Append a packed `NVFP4` (`u4`, 2 nibbles/byte) tensor delta, automatically choosing
    /// `Identical` (`0` bytes), `ModularDelta`, or `RawReplace`.
    ///
    /// # Errors
    /// Fails closed on length mismatch, empty input, invalid/duplicate name, or I/O failure.
    pub fn add_u4_tensor(
        &mut self,
        name: &str,
        base_packed: &[u8],
        target_packed: &[u8],
    ) -> Result<VariantTensorMode> {
        ensure!(
            base_packed.len() == target_packed.len(),
            "FLXD01 u4 tensor {name:?} length mismatch: base={} bytes, target={} bytes",
            base_packed.len(),
            target_packed.len()
        );
        ensure!(
            !base_packed.is_empty(),
            "FLXD01 u4 tensor {name:?} must not be empty"
        );
        let num_elems = u64::try_from(base_packed.len())
            .context("FLXD01 u4 byte length exceeds u64")?
            .checked_mul(2)
            .context("FLXD01 u4 element count overflows u64")?;

        if base_packed == target_packed {
            self.write_entry(
                name,
                VariantDeltaDtype::U4,
                VariantTensorMode::Identical,
                num_elems,
                &[],
            )?;
            return Ok(VariantTensorMode::Identical);
        }

        let modular = encode_modular_delta_u4_payload(base_packed, target_packed)?;
        if modular.len() < target_packed.len() {
            self.write_entry(
                name,
                VariantDeltaDtype::U4,
                VariantTensorMode::ModularDelta,
                num_elems,
                &modular,
            )?;
            Ok(VariantTensorMode::ModularDelta)
        } else {
            self.write_entry(
                name,
                VariantDeltaDtype::U4,
                VariantTensorMode::RawReplace,
                num_elems,
                target_packed,
            )?;
            Ok(VariantTensorMode::RawReplace)
        }
    }

    /// Append an `FP8` (`u8`) tensor delta, automatically choosing `Identical`, `ModularDelta`,
    /// or `RawReplace`.
    ///
    /// # Errors
    /// Fails closed on length mismatch, empty input, invalid/duplicate name, or I/O failure.
    pub fn add_u8_tensor(
        &mut self,
        name: &str,
        base_u8: &[u8],
        target_u8: &[u8],
    ) -> Result<VariantTensorMode> {
        ensure!(
            base_u8.len() == target_u8.len(),
            "FLXD01 u8 tensor {name:?} length mismatch: base={} elems, target={} elems",
            base_u8.len(),
            target_u8.len()
        );
        ensure!(
            !base_u8.is_empty(),
            "FLXD01 u8 tensor {name:?} must not be empty"
        );
        let num_elems = u64::try_from(base_u8.len()).context("FLXD01 u8 length exceeds u64")?;

        if base_u8 == target_u8 {
            self.write_entry(
                name,
                VariantDeltaDtype::U8,
                VariantTensorMode::Identical,
                num_elems,
                &[],
            )?;
            return Ok(VariantTensorMode::Identical);
        }

        let modular = encode_modular_delta_u8_payload(base_u8, target_u8)?;
        if modular.len() < target_u8.len() {
            self.write_entry(
                name,
                VariantDeltaDtype::U8,
                VariantTensorMode::ModularDelta,
                num_elems,
                &modular,
            )?;
            Ok(VariantTensorMode::ModularDelta)
        } else {
            self.write_entry(
                name,
                VariantDeltaDtype::U8,
                VariantTensorMode::RawReplace,
                num_elems,
                target_u8,
            )?;
            Ok(VariantTensorMode::RawReplace)
        }
    }

    /// Append a `BF16` (`u16`) tensor delta, automatically choosing `Identical`, `ModularDelta`,
    /// or `RawReplace`.
    ///
    /// # Errors
    /// Fails closed on length mismatch, empty input, invalid/duplicate name, or I/O failure.
    pub fn add_bf16_tensor(
        &mut self,
        name: &str,
        base_bf16: &[u16],
        target_bf16: &[u16],
    ) -> Result<VariantTensorMode> {
        ensure!(
            base_bf16.len() == target_bf16.len(),
            "FLXD01 bf16 tensor {name:?} length mismatch: base={} elems, target={} elems",
            base_bf16.len(),
            target_bf16.len()
        );
        ensure!(
            !base_bf16.is_empty(),
            "FLXD01 bf16 tensor {name:?} must not be empty"
        );
        let num_elems = u64::try_from(base_bf16.len()).context("FLXD01 bf16 length exceeds u64")?;
        let raw_byte_len = base_bf16
            .len()
            .checked_mul(size_of::<u16>())
            .context("FLXD01 bf16 raw byte size overflow")?;

        if base_bf16 == target_bf16 {
            self.write_entry(
                name,
                VariantDeltaDtype::Bf16,
                VariantTensorMode::Identical,
                num_elems,
                &[],
            )?;
            return Ok(VariantTensorMode::Identical);
        }

        let modular = encode_modular_delta_bf16_payload(base_bf16, target_bf16)?;
        if modular.len() < raw_byte_len {
            self.write_entry(
                name,
                VariantDeltaDtype::Bf16,
                VariantTensorMode::ModularDelta,
                num_elems,
                &modular,
            )?;
            Ok(VariantTensorMode::ModularDelta)
        } else {
            let mut raw_target = Vec::with_capacity(raw_byte_len);
            for &bits in target_bf16 {
                raw_target.extend_from_slice(&bits.to_le_bytes());
            }
            self.write_entry(
                name,
                VariantDeltaDtype::Bf16,
                VariantTensorMode::RawReplace,
                num_elems,
                &raw_target,
            )?;
            Ok(VariantTensorMode::RawReplace)
        }
    }

    fn write_entry(
        &mut self,
        name: &str,
        dtype: VariantDeltaDtype,
        mode: VariantTensorMode,
        num_elems: u64,
        payload: &[u8],
    ) -> Result<()> {
        validate_model_name("tensor name", name)?;
        ensure!(
            self.entries.len() < FLXD_MAX_TENSORS,
            "FLXD01 archive tensor count exceeds maximum {FLXD_MAX_TENSORS}"
        );
        ensure!(
            !self.seen_names.contains(name),
            "duplicate FLXD01 tensor name {name:?}"
        );
        let _ = dtype.raw_byte_len(num_elems)?;

        let payload_offset = if payload.is_empty() {
            self.cursor
        } else {
            let aligned_cursor = align_up_u64(self.cursor, FLXD_PAYLOAD_ALIGN as u64)
                .context("FLXD01 payload alignment overflow")?;
            let pad_len = usize::try_from(aligned_cursor - self.cursor)
                .context("FLXD01 alignment pad length overflow")?;
            if pad_len > 0 {
                let zeros = [0u8; FLXD_PAYLOAD_ALIGN];
                self.writer
                    .write_all(&zeros[..pad_len])
                    .context("writing FLXD01 alignment padding")?;
                self.cursor = aligned_cursor;
            }
            self.cursor
        };

        let payload_len = u64::try_from(payload.len()).context("FLXD01 payload length overflow")?;
        let next_cursor = payload_offset
            .checked_add(payload_len)
            .context("FLXD01 file offset overflow")?;
        let payload_sha256 = sha256_bytes(payload);

        if !payload.is_empty() {
            self.writer
                .write_all(payload)
                .with_context(|| format!("writing FLXD01 payload for {name:?}"))?;
            self.cursor = next_cursor;
        }

        let owned = name.to_owned();
        self.seen_names.insert(owned.clone());
        self.entries.push(FlxdTensorEntry {
            name: owned,
            dtype,
            mode,
            num_elems,
            payload_offset,
            payload_len,
            payload_sha256,
        });
        Ok(())
    }

    /// Append the SHA-256-authenticated trailing directory, commit the [`FLXD_MAGIC`] preamble
    /// at offset `0`, and flush the underlying sink.
    ///
    /// # Errors
    /// Fails closed if the serialized directory exceeds [`FLXD_MAX_HEADER_BYTES`] or I/O fails.
    pub fn finish(mut self) -> Result<W> {
        let mut dir_bytes = Vec::new();
        // Bind both Merkle roots inside the SHA-256-authenticated directory body as well as the
        // preamble so tampering either location fails verification on open.
        dir_bytes.extend_from_slice(&self.base_merkle_root);
        dir_bytes.extend_from_slice(&self.target_merkle_root);

        let base_name_bytes = self.base_model_name.as_bytes();
        let target_name_bytes = self.target_model_name.as_bytes();
        let base_name_len = u32::try_from(base_name_bytes.len())
            .context("FLXD01 base_model_name length exceeds u32")?;
        let target_name_len = u32::try_from(target_name_bytes.len())
            .context("FLXD01 target_model_name length exceeds u32")?;
        dir_bytes.extend_from_slice(&base_name_len.to_le_bytes());
        dir_bytes.extend_from_slice(base_name_bytes);
        dir_bytes.extend_from_slice(&target_name_len.to_le_bytes());
        dir_bytes.extend_from_slice(target_name_bytes);

        for entry in &self.entries {
            let name_bytes = entry.name.as_bytes();
            let name_len =
                u32::try_from(name_bytes.len()).context("FLXD01 tensor name length exceeds u32")?;
            dir_bytes.extend_from_slice(&name_len.to_le_bytes());
            dir_bytes.extend_from_slice(name_bytes);
            dir_bytes.push(entry.dtype.as_u8());
            dir_bytes.push(entry.mode.as_u8());
            dir_bytes.extend_from_slice(&[0u8; 2]);
            dir_bytes.extend_from_slice(&entry.num_elems.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.payload_offset.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.payload_len.to_le_bytes());
            dir_bytes.extend_from_slice(&entry.payload_sha256);
        }

        let directory_sha256 = sha256_bytes(&dir_bytes);
        dir_bytes.extend_from_slice(&directory_sha256);

        ensure!(
            dir_bytes.len() <= FLXD_MAX_HEADER_BYTES,
            "FLXD01 directory length {} exceeds maximum {FLXD_MAX_HEADER_BYTES} bytes",
            dir_bytes.len()
        );

        let directory_offset = self.cursor;
        let directory_len =
            u64::try_from(dir_bytes.len()).context("FLXD01 directory length overflow")?;
        let _end_offset = directory_offset
            .checked_add(directory_len)
            .context("FLXD01 archive end offset overflow")?;

        self.writer
            .write_all(&dir_bytes)
            .context("writing FLXD01 authenticated directory")?;

        let tensor_count =
            u32::try_from(self.entries.len()).context("FLXD01 tensor count exceeds u32")?;
        let mut preamble = [0u8; FLXD_PREAMBLE_BYTES];
        preamble[0..8].copy_from_slice(FLXD_MAGIC);
        preamble[8..12].copy_from_slice(&FLXD_VERSION.to_le_bytes());
        preamble[12..16].copy_from_slice(&tensor_count.to_le_bytes());
        preamble[16..24].copy_from_slice(&directory_offset.to_le_bytes());
        preamble[24..32].copy_from_slice(&directory_len.to_le_bytes());
        preamble[32..64].copy_from_slice(&self.base_merkle_root);
        preamble[64..96].copy_from_slice(&self.target_merkle_root);

        self.writer
            .seek(SeekFrom::Start(0))
            .context("seeking FLXD01 writer to preamble")?;
        self.writer
            .write_all(&preamble)
            .context("writing FLXD01 preamble")?;
        self.writer.flush().context("flushing FLXD01 archive")?;
        Ok(self.writer)
    }
}

/// Fail-closed reader for SHA-256-authenticated `FLXD01` multi-variant delta archives.
#[derive(Debug)]
pub struct VariantDeltaPackReader<R: Read + Seek> {
    reader: R,
    file_len: u64,
    header: VariantDeltaHeader,
    entries: Vec<FlxdTensorEntry>,
    index: HashMap<String, usize>,
}

impl VariantDeltaPackReader<File> {
    /// Open and cryptographically validate a `FLXD01` archive file from disk.
    ///
    /// # Errors
    /// Fails closed on I/O errors, bad magic/version, header bounds violations, SHA-256 directory
    /// tamper, preamble/directory Merkle mismatch, unknown dtype/mode tags, duplicate names,
    /// or invalid payload spans.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("opening FLXD01 archive {}", path_ref.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("reading metadata for FLXD01 archive {}", path_ref.display()))?
            .len();
        Self::from_reader(file, file_len)
            .with_context(|| format!("parsing FLXD01 archive {}", path_ref.display()))
    }
}

impl<'a> VariantDeltaPackReader<Cursor<&'a [u8]>> {
    /// Parse and validate an in-memory `FLXD01` byte slice.
    ///
    /// # Errors
    /// Fails closed on malformed, truncated, or tampered archive bytes.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        let file_len = u64::try_from(bytes.len()).context("FLXD01 slice length overflow")?;
        Self::from_reader(Cursor::new(bytes), file_len)
    }
}

impl<R: Read + Seek> VariantDeltaPackReader<R> {
    /// Parse and validate a `FLXD01` archive from any seekable reader with known `file_len`.
    ///
    /// # Errors
    /// Fails closed on bad magic/version, directory bounds/SHA-256 violations, malformed names,
    /// unknown tags, duplicate names, or invalid payload spans.
    pub fn from_reader(mut reader: R, file_len: u64) -> Result<Self> {
        ensure!(
            file_len >= FLXD_PREAMBLE_BYTES as u64,
            "FLXD01 archive too short ({file_len} bytes < {FLXD_PREAMBLE_BYTES})"
        );
        reader
            .seek(SeekFrom::Start(0))
            .context("seeking to FLXD01 preamble")?;
        let mut preamble = [0u8; FLXD_PREAMBLE_BYTES];
        reader
            .read_exact(&mut preamble)
            .context("reading FLXD01 preamble")?;

        ensure!(
            &preamble[0..8] == FLXD_MAGIC,
            "invalid FLXD01 magic bytes: {:?}",
            &preamble[0..8]
        );
        let version = u32::from_le_bytes([preamble[8], preamble[9], preamble[10], preamble[11]]);
        ensure!(
            version == FLXD_VERSION,
            "unsupported FLXD01 version {version} (expected {FLXD_VERSION})"
        );
        let tensor_count =
            u32::from_le_bytes([preamble[12], preamble[13], preamble[14], preamble[15]]) as usize;
        ensure!(
            tensor_count <= FLXD_MAX_TENSORS,
            "FLXD01 tensor count {tensor_count} exceeds maximum {FLXD_MAX_TENSORS}"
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
        let mut preamble_base_merkle = [0u8; FLXD_SHA256_BYTES];
        preamble_base_merkle.copy_from_slice(&preamble[32..64]);
        let mut preamble_target_merkle = [0u8; FLXD_SHA256_BYTES];
        preamble_target_merkle.copy_from_slice(&preamble[64..96]);

        ensure!(
            directory_offset >= FLXD_PREAMBLE_BYTES as u64,
            "FLXD01 directory_offset {directory_offset} overlaps preamble"
        );
        ensure!(
            directory_len_u64 >= FLXD_SHA256_BYTES as u64
                && directory_len_u64 <= FLXD_MAX_HEADER_BYTES as u64,
            "FLXD01 directory_len {directory_len_u64} out of bounds {FLXD_SHA256_BYTES}..={FLXD_MAX_HEADER_BYTES}"
        );
        let directory_end = directory_offset
            .checked_add(directory_len_u64)
            .context("FLXD01 directory end offset overflow")?;
        ensure!(
            directory_end == file_len,
            "FLXD01 directory span [{directory_offset}..{directory_end}) does not match file length {file_len}"
        );

        let directory_len =
            usize::try_from(directory_len_u64).context("FLXD01 directory_len exceeds usize")?;
        reader
            .seek(SeekFrom::Start(directory_offset))
            .context("seeking to FLXD01 directory")?;
        let mut dir_buf = vec![0u8; directory_len];
        reader
            .read_exact(&mut dir_buf)
            .context("reading FLXD01 directory")?;

        let dir_body_len = dir_buf.len() - FLXD_SHA256_BYTES;
        let dir_body = &dir_buf[..dir_body_len];
        let mut directory_sha256 = [0u8; FLXD_SHA256_BYTES];
        directory_sha256.copy_from_slice(&dir_buf[dir_body_len..]);
        let actual_dir_sha = sha256_bytes(dir_body);
        ensure!(
            digests_equal(&actual_dir_sha, &directory_sha256),
            "FLXD01 directory SHA-256 verification failed"
        );

        let mut cursor = 0usize;
        let dir_base_merkle = read_sha256(dir_body, &mut cursor, "dir.base_merkle_root")?;
        let dir_target_merkle = read_sha256(dir_body, &mut cursor, "dir.target_merkle_root")?;
        ensure!(
            digests_equal(&preamble_base_merkle, &dir_base_merkle),
            "FLXD01 preamble base_merkle_root does not match authenticated directory"
        );
        ensure!(
            digests_equal(&preamble_target_merkle, &dir_target_merkle),
            "FLXD01 preamble target_merkle_root does not match authenticated directory"
        );

        let base_model_name = read_bounded_utf8(dir_body, &mut cursor, "base_model_name")?;
        let target_model_name = read_bounded_utf8(dir_body, &mut cursor, "target_model_name")?;

        let empty_sha = sha256_bytes(&[]);
        let mut entries = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);
        let mut cumulative_raw_bytes = 0u64;

        for idx in 0..tensor_count {
            let name = read_bounded_utf8(dir_body, &mut cursor, &format!("entry[{idx}].name"))?;
            let fixed_end = cursor
                .checked_add(FLXD_FIXED_ENTRY_BYTES)
                .filter(|&e| e <= dir_body.len())
                .with_context(|| {
                    format!("FLXD01 entry[{idx}] ({name:?}) truncated in fixed metadata")
                })?;
            let _ = fixed_end;

            let dtype_byte = dir_body[cursor];
            let mode_byte = dir_body[cursor + 1];
            let reserved = [dir_body[cursor + 2], dir_body[cursor + 3]];
            cursor += 4;
            ensure!(
                reserved == [0, 0],
                "FLXD01 entry[{idx}] ({name:?}) has non-zero reserved bytes {reserved:?}"
            );
            let dtype = VariantDeltaDtype::try_from(dtype_byte)
                .with_context(|| format!("FLXD01 entry[{idx}] ({name:?})"))?;
            let mode = VariantTensorMode::try_from(mode_byte)
                .with_context(|| format!("FLXD01 entry[{idx}] ({name:?})"))?;

            let num_elems = read_u64_le(dir_body, &mut cursor, "entry.num_elems")?;
            let payload_offset = read_u64_le(dir_body, &mut cursor, "entry.payload_offset")?;
            let payload_len = read_u64_le(dir_body, &mut cursor, "entry.payload_len")?;
            let payload_sha256 = read_sha256(dir_body, &mut cursor, "entry.payload_sha256")?;

            let raw_bytes = dtype
                .raw_byte_len(num_elems)
                .with_context(|| format!("FLXD01 entry[{idx}] ({name:?})"))?;
            ensure!(
                raw_bytes <= FLXD_MAX_TENSOR_RAW_BYTES,
                "FLXD01 entry[{idx}] ({name:?}) raw byte length {raw_bytes} exceeds maximum {FLXD_MAX_TENSOR_RAW_BYTES}"
            );
            cumulative_raw_bytes = cumulative_raw_bytes
                .checked_add(raw_bytes)
                .filter(|&tot| tot <= FLXD_MAX_ARCHIVE_RAW_BYTES)
                .with_context(|| {
                    format!(
                        "FLXD01 archive cumulative raw bytes exceed maximum {FLXD_MAX_ARCHIVE_RAW_BYTES}"
                    )
                })?;
            ensure!(
                payload_offset >= FLXD_PREAMBLE_BYTES as u64,
                "FLXD01 entry[{idx}] ({name:?}) payload_offset {payload_offset} overlaps preamble"
            );
            let payload_end = payload_offset
                .checked_add(payload_len)
                .with_context(|| format!("FLXD01 entry[{idx}] ({name:?}) payload end overflow"))?;
            ensure!(
                payload_end <= directory_offset,
                "FLXD01 entry[{idx}] ({name:?}) payload [{payload_offset}..{payload_end}) exceeds directory_offset {directory_offset}"
            );
            let _ = usize::try_from(payload_len).with_context(|| {
                format!("FLXD01 entry[{idx}] ({name:?}) payload_len {payload_len} exceeds usize")
            })?;

            match mode {
                VariantTensorMode::Identical => {
                    ensure!(
                        payload_len == 0,
                        "FLXD01 Identical entry[{idx}] ({name:?}) must have 0 payload bytes, got {payload_len}"
                    );
                    ensure!(
                        digests_equal(&payload_sha256, &empty_sha),
                        "FLXD01 Identical entry[{idx}] ({name:?}) has non-empty SHA-256"
                    );
                }
                VariantTensorMode::ModularDelta => {
                    ensure!(
                        payload_len > 0,
                        "FLXD01 ModularDelta entry[{idx}] ({name:?}) must have non-empty payload"
                    );
                }
                VariantTensorMode::RawReplace => {
                    ensure!(
                        payload_len == raw_bytes,
                        "FLXD01 RawReplace entry[{idx}] ({name:?}) payload_len {payload_len} != raw_bytes {raw_bytes}"
                    );
                }
            }

            ensure!(
                !index.contains_key(&name),
                "duplicate tensor name {name:?} in FLXD01 directory"
            );

            index.insert(name.clone(), entries.len());
            entries.push(FlxdTensorEntry {
                name,
                dtype,
                mode,
                num_elems,
                payload_offset,
                payload_len,
                payload_sha256,
            });
        }

        ensure!(
            cursor == dir_body.len(),
            "FLXD01 directory has {} unparsed trailing bytes",
            dir_body.len() - cursor
        );

        Ok(Self {
            reader,
            file_len,
            header: VariantDeltaHeader {
                version,
                base_merkle_root: preamble_base_merkle,
                target_merkle_root: preamble_target_merkle,
                base_model_name,
                target_model_name,
                directory_sha256,
            },
            entries,
            index,
        })
    }

    /// Cryptographically validated archive header metadata.
    #[must_use]
    pub fn header(&self) -> &VariantDeltaHeader {
        &self.header
    }

    /// Fail-closed check ensuring this delta pack is cryptographically bound to `base_merkle`.
    ///
    /// # Errors
    /// Returns an error naming both expected and actual Merkle roots when they differ.
    pub fn verify_base_binding(&self, base_merkle: &[u8; FLXD_SHA256_BYTES]) -> Result<()> {
        ensure!(
            digests_equal(&self.header.base_merkle_root, base_merkle),
            "FLXD01 base checkpoint Merkle root mismatch for {} -> {}: archive requires {}, active base is {}",
            self.header.base_model_name,
            self.header.target_model_name,
            format_sha256_hex(&self.header.base_merkle_root),
            format_sha256_hex(base_merkle),
        );
        Ok(())
    }

    /// Aggregate summary statistics for status display and admission checks.
    #[must_use]
    pub fn summary(&self) -> VariantDeltaSummary {
        let mut identical_tensors = 0usize;
        let mut modular_delta_tensors = 0usize;
        let mut raw_replace_tensors = 0usize;
        let mut total_raw_bytes = 0u64;
        let mut total_payload_bytes = 0u64;

        for entry in &self.entries {
            match entry.mode {
                VariantTensorMode::Identical => identical_tensors += 1,
                VariantTensorMode::ModularDelta => modular_delta_tensors += 1,
                VariantTensorMode::RawReplace => raw_replace_tensors += 1,
            }
            if let Ok(raw) = entry.raw_byte_len() {
                total_raw_bytes = total_raw_bytes.saturating_add(raw);
            }
            total_payload_bytes = total_payload_bytes.saturating_add(entry.payload_len);
        }

        VariantDeltaSummary {
            base_model_name: self.header.base_model_name.clone(),
            target_model_name: self.header.target_model_name.clone(),
            base_merkle_root: self.header.base_merkle_root,
            target_merkle_root: self.header.target_merkle_root,
            total_tensors: self.entries.len(),
            identical_tensors,
            modular_delta_tensors,
            raw_replace_tensors,
            total_raw_bytes,
            total_payload_bytes,
            archive_bytes: self.file_len,
        }
    }

    /// Number of tensor entries in this archive.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this archive contains zero tensor entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All validated tensor directory entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[FlxdTensorEntry] {
        &self.entries
    }

    /// Look up directory metadata for tensor `name`.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&FlxdTensorEntry> {
        self.index.get(name).map(|&i| &self.entries[i])
    }

    /// Returns `true` if tensor `name` exists in this archive.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Read, SHA-256-verify, and decode the delta for tensor `name`.
    ///
    /// # Errors
    /// Fails closed if `name` is missing, payload reading fails, SHA-256 verification fails,
    /// or `tANS` decoding fails structural validation.
    pub fn read_tensor_delta(&mut self, name: &str) -> Result<DecodedTensorDelta> {
        let entry = self
            .entry(name)
            .cloned()
            .with_context(|| format!("tensor {name:?} not found in FLXD01 archive"))?;

        if entry.mode == VariantTensorMode::Identical {
            return Ok(DecodedTensorDelta::Identical {
                dtype: entry.dtype,
                num_elems: entry.num_elems,
            });
        }

        let payload_len = usize::try_from(entry.payload_len)
            .with_context(|| format!("FLXD01 payload_len overflow for {name:?}"))?;
        self.reader
            .seek(SeekFrom::Start(entry.payload_offset))
            .with_context(|| format!("seeking to FLXD01 payload for {name:?}"))?;
        let mut payload = vec![0u8; payload_len];
        self.reader
            .read_exact(&mut payload)
            .with_context(|| format!("reading FLXD01 payload for {name:?}"))?;

        let actual_sha = sha256_bytes(&payload);
        ensure!(
            digests_equal(&actual_sha, &entry.payload_sha256),
            "SHA-256 verification failed for FLXD01 tensor {name:?}"
        );

        match entry.mode {
            VariantTensorMode::Identical => unreachable!("handled above"),
            VariantTensorMode::RawReplace => Ok(DecodedTensorDelta::RawReplace {
                dtype: entry.dtype,
                num_elems: entry.num_elems,
                raw_target_bytes: payload,
            }),
            VariantTensorMode::ModularDelta => {
                let zz_delta_bytes =
                    decode_modular_delta_payload(entry.dtype, entry.num_elems, &payload)
                        .with_context(|| format!("decoding FLXD01 modular delta for {name:?}"))?;
                Ok(DecodedTensorDelta::ModularDelta {
                    dtype: entry.dtype,
                    num_elems: entry.num_elems,
                    zz_delta_bytes,
                })
            }
        }
    }
}

/// GPU hot-swap dispatcher for `modular_delta_apply_{u4,u8,bf16}` kernels.
///
/// Launches forward variant patches (`direction = +1`) and instant in-place reversible rollbacks
/// (`direction = -1`) directly on resident GPU weight buffers (`out == base` supported).
#[derive(Debug, Clone, Copy)]
pub struct VariantDeltaHotSwapper {
    u4_kernel: KernelHandle,
    u8_kernel: KernelHandle,
    bf16_kernel: KernelHandle,
}

impl VariantDeltaHotSwapper {
    /// Resolve all three `modular_delta_apply_{u4,u8,bf16}` kernels from `gpu`.
    ///
    /// # Errors
    /// Fails closed if any kernel symbol is missing or resolves to handle `0`.
    pub fn resolve(gpu: &dyn GpuBackend) -> Result<Self> {
        let u4_kernel = gpu.kernel(MODULAR_DELTA_KERNEL_MODULE, MODULAR_DELTA_U4_KERNEL)?;
        let u8_kernel = gpu.kernel(MODULAR_DELTA_KERNEL_MODULE, MODULAR_DELTA_U8_KERNEL)?;
        let bf16_kernel = gpu.kernel(MODULAR_DELTA_KERNEL_MODULE, MODULAR_DELTA_BF16_KERNEL)?;
        Self::from_handles(u4_kernel, u8_kernel, bf16_kernel)
    }

    /// Construct from pre-resolved kernel handles.
    ///
    /// # Errors
    /// Fails closed if any handle is `KernelHandle(0)`.
    pub fn from_handles(
        u4_kernel: KernelHandle,
        u8_kernel: KernelHandle,
        bf16_kernel: KernelHandle,
    ) -> Result<Self> {
        ensure!(
            u4_kernel.0 != 0,
            "{MODULAR_DELTA_U4_KERNEL} resolved to null KernelHandle(0)"
        );
        ensure!(
            u8_kernel.0 != 0,
            "{MODULAR_DELTA_U8_KERNEL} resolved to null KernelHandle(0)"
        );
        ensure!(
            bf16_kernel.0 != 0,
            "{MODULAR_DELTA_BF16_KERNEL} resolved to null KernelHandle(0)"
        );
        Ok(Self {
            u4_kernel,
            u8_kernel,
            bf16_kernel,
        })
    }

    /// Launch `modular_delta_apply_{u4,u8,bf16}` on device-resident buffers (`out == base` allowed).
    ///
    /// # Errors
    /// Fails closed on null device pointers, zero elements, odd `U4` element count, or launch error.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the exact 5-parameter CUDA kernel ABI plus backend, dtype, and stream"
    )]
    pub fn apply_device(
        &self,
        gpu: &dyn GpuBackend,
        dtype: VariantDeltaDtype,
        base: DevicePtr,
        zz_delta: DevicePtr,
        out: DevicePtr,
        num_elems: u64,
        direction: DeltaDirection,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            !base.is_null(),
            "{} called with NULL base pointer",
            dtype.kernel_name()
        );
        ensure!(
            !zz_delta.is_null(),
            "{} called with NULL zz_delta pointer",
            dtype.kernel_name()
        );
        ensure!(
            !out.is_null(),
            "{} called with NULL out pointer",
            dtype.kernel_name()
        );
        let _raw_bytes = dtype.raw_byte_len(num_elems)?;
        if dtype == VariantDeltaDtype::Bf16 {
            ensure!(
                base.0.is_multiple_of(2) && zz_delta.0.is_multiple_of(2) && out.0.is_multiple_of(2),
                "{} requires 2-byte aligned BF16 pointers (base={:#x}, zz_delta={:#x}, out={:#x})",
                dtype.kernel_name(),
                base.0,
                zz_delta.0,
                out.0,
            );
        }

        let (kernel, count_arg, vec_count) = match dtype {
            VariantDeltaDtype::U4 => {
                let num_bytes = num_elems / 2;
                (self.u4_kernel, num_bytes, num_bytes.div_ceil(16))
            }
            VariantDeltaDtype::U8 => (self.u8_kernel, num_elems, num_elems.div_ceil(16)),
            VariantDeltaDtype::Bf16 => (self.bf16_kernel, num_elems, num_elems.div_ceil(8)),
        };

        let grid_x = vec_count
            .div_ceil(u64::from(KERNEL_BLOCK_THREADS))
            .clamp(1, KERNEL_MAX_GRID_X) as u32;

        KernelLaunch::new(gpu, kernel)
            .grid([grid_x, 1, 1])
            .block([KERNEL_BLOCK_THREADS, 1, 1])
            .arg_ptr(base)
            .arg_ptr(zz_delta)
            .arg_ptr(out)
            .arg_u64(count_arg)
            .arg_i32(direction.as_i32())
            .launch(stream)
    }

    /// Apply a device-resident modular delta in-place (`direction = +1`, `out == weights`).
    ///
    /// # Errors
    /// Propagates pointer, element count, and launch validation errors.
    pub fn apply_in_place(
        &self,
        gpu: &dyn GpuBackend,
        dtype: VariantDeltaDtype,
        weights: DevicePtr,
        zz_delta: DevicePtr,
        num_elems: u64,
        stream: u64,
    ) -> Result<()> {
        self.apply_device(
            gpu,
            dtype,
            weights,
            zz_delta,
            weights,
            num_elems,
            DeltaDirection::Apply,
            stream,
        )
    }

    /// Roll back a device-resident modular delta in-place (`direction = -1`, `out == weights`).
    ///
    /// # Errors
    /// Propagates pointer, element count, and launch validation errors.
    pub fn undo_in_place(
        &self,
        gpu: &dyn GpuBackend,
        dtype: VariantDeltaDtype,
        weights: DevicePtr,
        zz_delta: DevicePtr,
        num_elems: u64,
        stream: u64,
    ) -> Result<()> {
        self.apply_device(
            gpu,
            dtype,
            weights,
            zz_delta,
            weights,
            num_elems,
            DeltaDirection::Undo,
            stream,
        )
    }

    /// Apply or undo a host-decoded [`DecodedTensorDelta`] in-place onto `weights`.
    ///
    /// - [`DecodedTensorDelta::Identical`]: `0` copies and `0` kernel launches.
    /// - [`DecodedTensorDelta::ModularDelta`]: uploads `zz_delta_bytes` to a temporary device
    ///   buffer, launches `modular_delta_apply_{u4,u8,bf16}` in-place with `direction`,
    ///   synchronizes `stream`, and unconditionally frees the temporary buffer.
    /// - [`DecodedTensorDelta::RawReplace`]: copies `raw_target_bytes` H2D on
    ///   [`DeltaDirection::Apply`]; fails closed on [`DeltaDirection::Undo`].
    ///
    /// # Errors
    /// Fails closed on null `weights`, invalid delta dimensions, `Undo` of `RawReplace`, or any
    /// GPU allocation, copy, launch, or synchronization error.
    pub fn apply_decoded_in_place(
        &self,
        gpu: &dyn GpuBackend,
        weights: DevicePtr,
        decoded: &DecodedTensorDelta,
        direction: DeltaDirection,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            !weights.is_null(),
            "VariantDeltaHotSwapper::apply_decoded_in_place called with NULL weights pointer"
        );
        match decoded {
            DecodedTensorDelta::Identical { .. } => Ok(()),
            DecodedTensorDelta::RawReplace {
                dtype,
                num_elems,
                raw_target_bytes,
            } => {
                ensure!(
                    direction == DeltaDirection::Apply,
                    "cannot roll back RawReplace tensor in-place without base checkpoint weights"
                );
                let expected = usize::try_from(dtype.raw_byte_len(*num_elems)?)
                    .context("RawReplace byte length exceeds usize")?;
                ensure!(
                    raw_target_bytes.len() == expected,
                    "RawReplace byte length mismatch: expected {expected}, got {}",
                    raw_target_bytes.len()
                );
                // Synchronize `stream` before synchronous default-stream H2D copy so
                // prior async GPU work reading `weights` on `stream` cannot race.
                gpu.synchronize(stream)
                    .context("synchronizing stream before RawReplace H2D copy")?;
                gpu.copy_h2d(raw_target_bytes, weights)
                    .context("copying RawReplace tensor payload H2D")
            }
            DecodedTensorDelta::ModularDelta {
                dtype,
                num_elems,
                zz_delta_bytes,
            } => {
                let expected = usize::try_from(dtype.raw_byte_len(*num_elems)?)
                    .context("ModularDelta byte length exceeds usize")?;
                ensure!(
                    zz_delta_bytes.len() == expected,
                    "ModularDelta byte length mismatch: expected {expected}, got {}",
                    zz_delta_bytes.len()
                );

                let d_zz = gpu.alloc(zz_delta_bytes.len()).with_context(|| {
                    format!(
                        "allocating temporary GPU delta buffer ({} bytes)",
                        zz_delta_bytes.len()
                    )
                })?;
                ensure!(
                    !d_zz.is_null(),
                    "temporary GPU delta buffer allocation returned NULL"
                );

                let launch_res = gpu
                    .copy_h2d(zz_delta_bytes, d_zz)
                    .context("copying ZigZag delta buffer H2D")
                    .and_then(|()| {
                        self.apply_device(
                            gpu, *dtype, weights, d_zz, weights, *num_elems, direction, stream,
                        )
                    });
                if let Err(err) = launch_res {
                    // Kernel was never launched onto `stream`, so freeing `d_zz` is safe.
                    let _ = gpu.free(d_zz);
                    return Err(err);
                }
                if let Err(sync_err) = gpu
                    .synchronize(stream)
                    .context("synchronizing stream before freeing temporary delta buffer")
                {
                    // Kernel may still be executing against `d_zz`; leak rather than GPU UAF.
                    tracing::warn!(
                        "VariantDeltaHotSwapper sync failed ({sync_err:#}); leaking temporary delta buffer {:#x} to avoid GPU UAF",
                        d_zz.0
                    );
                    return Err(sync_err);
                }
                gpu.free(d_zz).context("freeing temporary GPU delta buffer")
            }
        }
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

fn read_u16_le(buf: &[u8], cursor: &mut usize, field: &str) -> Result<u16> {
    let end = cursor
        .checked_add(2)
        .filter(|&e| e <= buf.len())
        .with_context(|| format!("truncated FLXD01 field {field}"))?;
    let val = u16::from_le_bytes([buf[*cursor], buf[*cursor + 1]]);
    *cursor = end;
    Ok(val)
}

fn read_u32_le(buf: &[u8], cursor: &mut usize, field: &str) -> Result<u32> {
    let end = cursor
        .checked_add(4)
        .filter(|&e| e <= buf.len())
        .with_context(|| format!("truncated FLXD01 field {field}"))?;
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
        .with_context(|| format!("truncated FLXD01 field {field}"))?;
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

fn read_sha256(buf: &[u8], cursor: &mut usize, field: &str) -> Result<[u8; FLXD_SHA256_BYTES]> {
    let end = cursor
        .checked_add(FLXD_SHA256_BYTES)
        .filter(|&e| e <= buf.len())
        .with_context(|| format!("truncated FLXD01 SHA-256 field {field}"))?;
    let mut out = [0u8; FLXD_SHA256_BYTES];
    out.copy_from_slice(&buf[*cursor..end]);
    *cursor = end;
    Ok(out)
}

fn read_bounded_utf8(buf: &[u8], cursor: &mut usize, field: &str) -> Result<String> {
    let len = read_u32_le(buf, cursor, field)? as usize;
    ensure!(
        len > 0 && len <= FLXD_MAX_NAME_BYTES,
        "FLXD01 {field} length {len} out of bounds 1..={FLXD_MAX_NAME_BYTES}"
    );
    let end = cursor
        .checked_add(len)
        .filter(|&e| e <= buf.len())
        .with_context(|| format!("FLXD01 {field} extends past directory"))?;
    let text = std::str::from_utf8(&buf[*cursor..end])
        .with_context(|| format!("FLXD01 {field} is not valid UTF-8"))?
        .to_owned();
    *cursor = end;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use atlas_quant::proof_codecs::{
        decode_variant_delta_bf16, decode_variant_delta_u4, decode_variant_delta_u8,
        encode_variant_delta_bf16, encode_variant_delta_u4, encode_variant_delta_u8,
    };
    use spark_runtime::gpu::KernelArg;
    use spark_runtime::gpu::mock::MockGpuBackend;

    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn make_correlated_u4(seed: u64, bytes: usize) -> (Vec<u8>, Vec<u8>) {
        let mut s = seed;
        let mut base = Vec::with_capacity(bytes);
        let mut target = Vec::with_capacity(bytes);
        for _ in 0..bytes {
            let r = next_u64(&mut s);
            let b_lo = (r & 0x0F) as u8;
            let b_hi = ((r >> 4) & 0x0F) as u8;
            // Small perturbation in ord space: 85% unchanged, 15% ±1 step.
            let step_lo: i8 = match (r >> 8) % 20 {
                0 => 1,
                1 => -1,
                2 => 2,
                _ => 0,
            };
            let step_hi: i8 = match (r >> 16) % 20 {
                0 => -1,
                1 => 1,
                _ => 0,
            };
            let t_lo = unord_u4(ord_u4(b_lo).wrapping_add(step_lo as u8) & 0x0F);
            let t_hi = unord_u4(ord_u4(b_hi).wrapping_add(step_hi as u8) & 0x0F);
            base.push(b_lo | (b_hi << 4));
            target.push(t_lo | (t_hi << 4));
        }
        (base, target)
    }

    fn make_correlated_u8(seed: u64, len: usize) -> (Vec<u8>, Vec<u8>) {
        let mut s = seed;
        let mut base = Vec::with_capacity(len);
        let mut target = Vec::with_capacity(len);
        for _ in 0..len {
            let r = next_u64(&mut s);
            let b = (r >> 56) as u8;
            let delta: i8 = match (r >> 48) % 16 {
                0 => 1,
                1 => -1,
                2 => 2,
                3 => -2,
                _ => 0,
            };
            let t = unord_u8(ord_u8(b).wrapping_add(delta as u8));
            base.push(b);
            target.push(t);
        }
        (base, target)
    }

    fn make_correlated_bf16(seed: u64, len: usize) -> (Vec<u16>, Vec<u16>) {
        let mut s = seed;
        let mut base = Vec::with_capacity(len);
        let mut target = Vec::with_capacity(len);
        for _ in 0..len {
            let r = next_u64(&mut s);
            let b = (r >> 48) as u16;
            let delta: i16 = match (r >> 32) % 12 {
                0 => 1,
                1 => -1,
                2 => 2,
                3 => -2,
                4 => 3,
                _ => 0,
            };
            let t = unord_bf16(ord_bf16(b).wrapping_add(delta as u16));
            base.push(b);
            target.push(t);
        }
        (base, target)
    }

    fn u16_slice_to_le_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn flxd01_roundtrip_u4_u8_bf16_identical_and_raw_fallback_bit_exact() {
        let (u4_base, u4_target) = make_correlated_u4(0x1111, 4096);
        let (u8_base, u8_target) = make_correlated_u8(0x2222, 4096);
        let (bf16_base, bf16_target) = make_correlated_bf16(0x3333, 4096);
        let identical_u4 = vec![0x3Cu8; 1024];

        // Uncorrelated small random tensor where raw is strictly smaller than tANS header+stream.
        let mut rng = 0x9999u64;
        let raw_base: Vec<u8> = (0..128).map(|_| (next_u64(&mut rng) >> 56) as u8).collect();
        let raw_target: Vec<u8> = (0..128).map(|_| (next_u64(&mut rng) >> 56) as u8).collect();

        let base_merkle = compute_checkpoint_merkle_root(&[
            ("blk.0.attn_q.weight", sha256_bytes(&u4_base)),
            ("blk.0.ffn_gate.weight", sha256_bytes(&u8_base)),
            (
                "blk.0.norm.weight",
                sha256_bytes(&u16_slice_to_le_bytes(&bf16_base)),
            ),
            ("blk.1.unchanged.weight", sha256_bytes(&identical_u4)),
            ("blk.2.uncorrelated.weight", sha256_bytes(&raw_base)),
        ]);
        let target_merkle = compute_checkpoint_merkle_root(&[
            ("blk.0.attn_q.weight", sha256_bytes(&u4_target)),
            ("blk.0.ffn_gate.weight", sha256_bytes(&u8_target)),
            (
                "blk.0.norm.weight",
                sha256_bytes(&u16_slice_to_le_bytes(&bf16_target)),
            ),
            ("blk.1.unchanged.weight", sha256_bytes(&identical_u4)),
            ("blk.2.uncorrelated.weight", sha256_bytes(&raw_target)),
        ]);

        let mut writer = VariantDeltaPackWriter::new(
            Cursor::new(Vec::<u8>::new()),
            "Base-30B-NVFP4",
            "Base-30B-Uncensored-NVFP4",
            base_merkle,
            target_merkle,
        )
        .expect("create writer");

        assert_eq!(
            writer
                .add_u4_tensor("blk.0.attn_q.weight", &u4_base, &u4_target)
                .expect("add u4"),
            VariantTensorMode::ModularDelta
        );
        assert_eq!(
            writer
                .add_u8_tensor("blk.0.ffn_gate.weight", &u8_base, &u8_target)
                .expect("add u8"),
            VariantTensorMode::ModularDelta
        );
        assert_eq!(
            writer
                .add_bf16_tensor("blk.0.norm.weight", &bf16_base, &bf16_target)
                .expect("add bf16"),
            VariantTensorMode::ModularDelta
        );
        assert_eq!(
            writer
                .add_u4_tensor("blk.1.unchanged.weight", &identical_u4, &identical_u4)
                .expect("add identical"),
            VariantTensorMode::Identical
        );
        assert_eq!(
            writer
                .add_u8_tensor("blk.2.uncorrelated.weight", &raw_base, &raw_target)
                .expect("add raw fallback"),
            VariantTensorMode::RawReplace
        );
        assert_eq!(writer.len(), 5);
        assert!(!writer.is_empty());

        let archive = writer.finish().expect("finish archive").into_inner();
        let mut reader = VariantDeltaPackReader::from_bytes(&archive).expect("parse archive");

        assert_eq!(reader.header().version, FLXD_VERSION);
        assert_eq!(reader.header().base_model_name, "Base-30B-NVFP4");
        assert_eq!(
            reader.header().target_model_name,
            "Base-30B-Uncensored-NVFP4"
        );
        reader
            .verify_base_binding(&base_merkle)
            .expect("matching base merkle must verify");

        let summary = reader.summary();
        assert_eq!(summary.total_tensors, 5);
        assert_eq!(summary.identical_tensors, 1);
        assert_eq!(summary.modular_delta_tensors, 3);
        assert_eq!(summary.raw_replace_tensors, 1);
        assert!(summary.compression_ratio() > 1.5, "{summary:?}");
        assert_eq!(
            reader
                .entry("blk.1.unchanged.weight")
                .expect("identical entry")
                .payload_len,
            0
        );

        // Verify bit-exact forward apply + exact undo rollback + parity with atlas_quant::proof_codecs!
        let d_u4 = reader
            .read_tensor_delta("blk.0.attn_q.weight")
            .expect("read u4");
        assert_eq!(d_u4.apply_cpu(&u4_base).expect("apply u4"), u4_target);
        assert_eq!(d_u4.undo_cpu(&u4_target).expect("undo u4"), u4_base);
        let ref_u4 = encode_variant_delta_u4(&u4_base, &u4_target).expect("ref u4 enc");
        assert_eq!(
            decode_variant_delta_u4(&u4_base, &ref_u4).expect("ref u4 dec"),
            u4_target
        );

        let d_u8 = reader
            .read_tensor_delta("blk.0.ffn_gate.weight")
            .expect("read u8");
        assert_eq!(d_u8.apply_cpu(&u8_base).expect("apply u8"), u8_target);
        assert_eq!(d_u8.undo_cpu(&u8_target).expect("undo u8"), u8_base);
        let ref_u8 = encode_variant_delta_u8(&u8_base, &u8_target).expect("ref u8 enc");
        assert_eq!(
            decode_variant_delta_u8(&u8_base, &ref_u8).expect("ref u8 dec"),
            u8_target
        );

        let bf16_base_bytes = u16_slice_to_le_bytes(&bf16_base);
        let bf16_target_bytes = u16_slice_to_le_bytes(&bf16_target);
        let d_bf16 = reader
            .read_tensor_delta("blk.0.norm.weight")
            .expect("read bf16");
        assert_eq!(
            d_bf16.apply_cpu(&bf16_base_bytes).expect("apply bf16"),
            bf16_target_bytes
        );
        assert_eq!(
            d_bf16.undo_cpu(&bf16_target_bytes).expect("undo bf16"),
            bf16_base_bytes
        );
        let ref_bf16 = encode_variant_delta_bf16(&bf16_base, &bf16_target).expect("ref bf16 enc");
        assert_eq!(
            decode_variant_delta_bf16(&bf16_base, &ref_bf16).expect("ref bf16 dec"),
            bf16_target
        );

        let d_ident = reader
            .read_tensor_delta("blk.1.unchanged.weight")
            .expect("read identical");
        assert_eq!(d_ident.mode(), VariantTensorMode::Identical);
        assert_eq!(
            d_ident.apply_cpu(&identical_u4).expect("apply ident"),
            identical_u4
        );
        assert_eq!(
            d_ident.undo_cpu(&identical_u4).expect("undo ident"),
            identical_u4
        );

        let d_raw = reader
            .read_tensor_delta("blk.2.uncorrelated.weight")
            .expect("read raw");
        assert_eq!(d_raw.mode(), VariantTensorMode::RawReplace);
        assert_eq!(d_raw.apply_cpu(&raw_base).expect("apply raw"), raw_target);
        assert!(
            d_raw.undo_cpu(&raw_target).is_err(),
            "RawReplace must fail closed on in-place undo"
        );
    }

    #[test]
    fn flxd01_rejects_wrong_base_merkle_root_and_any_single_byte_tamper() {
        let (u4_base, u4_target) = make_correlated_u4(0xCAFE, 2048);
        let base_merkle = [0x11u8; 32];
        let target_merkle = [0x22u8; 32];

        let mut writer = VariantDeltaPackWriter::new(
            Cursor::new(Vec::<u8>::new()),
            "Model-Base",
            "Model-Variant",
            base_merkle,
            target_merkle,
        )
        .expect("writer");
        writer
            .add_u4_tensor("layer.0.q_proj", &u4_base, &u4_target)
            .expect("add");
        let archive = writer.finish().expect("finish").into_inner();

        // Wrong base Merkle root fails closed.
        let reader = VariantDeltaPackReader::from_bytes(&archive).expect("valid open");
        let wrong_merkle = [0x99u8; 32];
        let err = reader
            .verify_base_binding(&wrong_merkle)
            .expect_err("wrong base_merkle_root must be rejected");
        assert!(
            err.to_string()
                .contains("base checkpoint Merkle root mismatch")
        );

        // 1-byte tamper in preamble magic -> rejected on open.
        let mut tampered_magic = archive.clone();
        tampered_magic[3] ^= 0x01;
        assert!(VariantDeltaPackReader::from_bytes(&tampered_magic).is_err());

        // 1-byte tamper in preamble base_merkle_root -> rejected on open.
        let mut tampered_base_root = archive.clone();
        tampered_base_root[40] ^= 0x80;
        let err = VariantDeltaPackReader::from_bytes(&tampered_base_root)
            .expect_err("preamble merkle tamper must fail");
        assert!(err.to_string().contains("base_merkle_root"));

        // 1-byte tamper in directory body -> rejected on open by directory SHA-256.
        let mut tampered_dir = archive.clone();
        let dir_probe = archive.len() - FLXD_SHA256_BYTES - 10;
        tampered_dir[dir_probe] ^= 0x01;
        let err = VariantDeltaPackReader::from_bytes(&tampered_dir)
            .expect_err("directory body tamper must fail");
        assert!(err.to_string().contains("directory SHA-256"));

        // 1-byte tamper in trailing directory SHA-256 -> rejected on open.
        let mut tampered_dir_sha = archive.clone();
        let last = tampered_dir_sha.len() - 1;
        tampered_dir_sha[last] ^= 0x01;
        assert!(VariantDeltaPackReader::from_bytes(&tampered_dir_sha).is_err());

        // 1-byte tamper in tensor payload -> rejected on read_tensor_delta by payload SHA-256.
        let entry = reader.entry("layer.0.q_proj").expect("entry");
        let payload_idx = entry.payload_offset as usize + 5;
        let mut tampered_payload = archive.clone();
        tampered_payload[payload_idx] ^= 0x40;
        let mut tampered_reader =
            VariantDeltaPackReader::from_bytes(&tampered_payload).expect("header still intact");
        let err = tampered_reader
            .read_tensor_delta("layer.0.q_proj")
            .expect_err("payload tamper must fail SHA-256 check");
        assert!(err.to_string().contains("SHA-256 verification failed"));

        // Truncated archives at various cut points never panic and always return Err.
        for cut in [
            0usize,
            1,
            8,
            32,
            95,
            96,
            archive.len() / 2,
            archive.len() - 1,
        ] {
            assert!(
                VariantDeltaPackReader::from_bytes(&archive[..cut]).is_err(),
                "truncated slice of len {cut} must fail"
            );
        }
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
        grid: [u32; 3],
        block: [u32; 3],
        stream: u64,
        args: Vec<RecordedArg>,
    }

    struct RecordingGpu {
        inner: MockGpuBackend,
        kernel_ids: Mutex<HashMap<(String, String), u64>>,
        kernel_names: Mutex<HashMap<u64, (String, String)>>,
        next_kernel: AtomicU64,
        launches: Mutex<Vec<RecordedLaunch>>,
        h2d_copies: Mutex<Vec<(DevicePtr, usize)>>,
    }

    impl RecordingGpu {
        fn new() -> Self {
            Self {
                inner: MockGpuBackend::new(),
                kernel_ids: Mutex::new(HashMap::new()),
                kernel_names: Mutex::new(HashMap::new()),
                next_kernel: AtomicU64::new(100),
                launches: Mutex::new(Vec::new()),
                h2d_copies: Mutex::new(Vec::new()),
            }
        }

        fn take_launches(&self) -> Vec<RecordedLaunch> {
            std::mem::take(&mut *self.launches.lock().expect("launches lock"))
        }

        fn take_h2d_copies(&self) -> Vec<(DevicePtr, usize)> {
            std::mem::take(&mut *self.h2d_copies.lock().expect("h2d lock"))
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
            self.h2d_copies
                .lock()
                .expect("h2d lock")
                .push((dst, src.len()));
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
                    grid,
                    block,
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

    #[test]
    fn hot_swapper_mock_gpu_forward_and_undo_launch_abi() {
        let gpu = RecordingGpu::new();
        let swapper = VariantDeltaHotSwapper::resolve(&gpu).expect("resolve 3 delta kernels");
        let w_u4 = gpu.alloc(4096).expect("alloc w_u4");
        let d_u4 = gpu.alloc(4096).expect("alloc d_u4");
        let w_u8 = gpu.alloc(2048).expect("alloc w_u8");
        let d_u8 = gpu.alloc(2048).expect("alloc d_u8");
        let w_bf16 = gpu.alloc(4096).expect("alloc w_bf16");
        let d_bf16 = gpu.alloc(4096).expect("alloc d_bf16");

        // Forward apply (+1) + reversible undo (-1) across all 3 dtypes.
        swapper
            .apply_in_place(&gpu, VariantDeltaDtype::U4, w_u4, d_u4, 8192, 7)
            .expect("apply u4");
        swapper
            .undo_in_place(&gpu, VariantDeltaDtype::U4, w_u4, d_u4, 8192, 7)
            .expect("undo u4");
        swapper
            .apply_in_place(&gpu, VariantDeltaDtype::U8, w_u8, d_u8, 2048, 8)
            .expect("apply u8");
        swapper
            .undo_in_place(&gpu, VariantDeltaDtype::Bf16, w_bf16, d_bf16, 2048, 9)
            .expect("undo bf16");

        let launches = gpu.take_launches();
        assert_eq!(launches.len(), 4);

        // Check U4 apply ABI: (base, zz_delta, out==base, num_bytes=4096u64, direction=+1i32)
        assert_eq!(launches[0].module, MODULAR_DELTA_KERNEL_MODULE);
        assert_eq!(launches[0].func_name, MODULAR_DELTA_U4_KERNEL);
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].grid, [1, 1, 1]); // 4096 / 16 = 256 vectors -> 1 block
        assert_eq!(launches[0].stream, 7);
        assert_eq!(
            launches[0].args,
            vec![
                RecordedArg::Buffer(w_u4),
                RecordedArg::Buffer(d_u4),
                RecordedArg::Buffer(w_u4),
                RecordedArg::Bytes(4096u64.to_le_bytes().to_vec()),
                RecordedArg::Bytes(1i32.to_le_bytes().to_vec()),
            ]
        );

        // Check U4 undo ABI: direction = -1i32
        assert_eq!(launches[1].func_name, MODULAR_DELTA_U4_KERNEL);
        assert_eq!(
            launches[1].args[4],
            RecordedArg::Bytes((-1i32).to_le_bytes().to_vec())
        );

        // Check U8 apply ABI: num_elems = 2048u64, direction = +1i32
        assert_eq!(launches[2].func_name, MODULAR_DELTA_U8_KERNEL);
        assert_eq!(
            launches[2].args[3],
            RecordedArg::Bytes(2048u64.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[2].args[4],
            RecordedArg::Bytes(1i32.to_le_bytes().to_vec())
        );

        // Check BF16 undo ABI: num_elems = 2048u64, direction = -1i32
        assert_eq!(launches[3].func_name, MODULAR_DELTA_BF16_KERNEL);
        assert_eq!(
            launches[3].args[3],
            RecordedArg::Bytes(2048u64.to_le_bytes().to_vec())
        );
        assert_eq!(
            launches[3].args[4],
            RecordedArg::Bytes((-1i32).to_le_bytes().to_vec())
        );

        // High-level apply_decoded_in_place: Identical does 0 launches and 0 H2D copies!
        let _ = gpu.take_h2d_copies();
        swapper
            .apply_decoded_in_place(
                &gpu,
                w_u4,
                &DecodedTensorDelta::Identical {
                    dtype: VariantDeltaDtype::U4,
                    num_elems: 8192,
                },
                DeltaDirection::Apply,
                0,
            )
            .expect("identical apply");
        assert!(gpu.take_launches().is_empty());
        assert!(gpu.take_h2d_copies().is_empty());

        // High-level ModularDelta uploads temporary delta buffer, launches in-place, and frees it.
        swapper
            .apply_decoded_in_place(
                &gpu,
                w_u8,
                &DecodedTensorDelta::ModularDelta {
                    dtype: VariantDeltaDtype::U8,
                    num_elems: 2048,
                    zz_delta_bytes: vec![0u8; 2048],
                },
                DeltaDirection::Undo,
                11,
            )
            .expect("decoded modular undo");
        let h2d = gpu.take_h2d_copies();
        assert_eq!(h2d.len(), 1);
        assert_eq!(h2d[0].1, 2048);
        let decoded_launches = gpu.take_launches();
        assert_eq!(decoded_launches.len(), 1);
        assert_eq!(decoded_launches[0].func_name, MODULAR_DELTA_U8_KERNEL);
        assert_eq!(decoded_launches[0].stream, 11);

        // High-level RawReplace: Apply copies H2D with 0 kernel launches; Undo fails closed.
        let raw_delta = DecodedTensorDelta::RawReplace {
            dtype: VariantDeltaDtype::U8,
            num_elems: 2048,
            raw_target_bytes: vec![0x7Au8; 2048],
        };
        swapper
            .apply_decoded_in_place(&gpu, w_u8, &raw_delta, DeltaDirection::Apply, 0)
            .expect("raw apply");
        assert!(gpu.take_launches().is_empty());
        assert_eq!(gpu.take_h2d_copies(), vec![(w_u8, 2048)]);
        assert!(
            swapper
                .apply_decoded_in_place(&gpu, w_u8, &raw_delta, DeltaDirection::Undo, 0)
                .is_err()
        );

        // Fail-closed validation: odd U4 element count, zero elems, null pointers.
        assert!(
            swapper
                .apply_in_place(&gpu, VariantDeltaDtype::U4, w_u4, d_u4, 17, 0)
                .is_err()
        );
        assert!(
            swapper
                .apply_in_place(&gpu, VariantDeltaDtype::U8, DevicePtr::NULL, d_u8, 16, 0)
                .is_err()
        );
        assert!(
            swapper
                .apply_in_place(&gpu, VariantDeltaDtype::Bf16, w_bf16, d_bf16, 0, 0)
                .is_err()
        );

        for ptr in [w_u4, d_u4, w_u8, d_u8, w_bf16, d_bf16] {
            gpu.free(ptr).expect("free");
        }
    }

    #[test]
    fn flxd01_rejects_decompression_bomb_and_leaks_temp_on_failed_sync() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        // M2: crafted small archive claiming > FLXD_MAX_TENSOR_RAW_BYTES must fail at parse time
        // before any allocation.
        let mut bomb = Vec::new();
        let dummy_payload = [1u8; 16];
        let dummy_sha = sha256_bytes(&dummy_payload);
        let payload_offset = FLXD_PREAMBLE_BYTES as u64;
        let directory_offset = payload_offset + dummy_payload.len() as u64;
        let base_m = [0x11u8; 32];
        let target_m = [0x22u8; 32];

        let mut dir_body = Vec::new();
        dir_body.extend_from_slice(&base_m);
        dir_body.extend_from_slice(&target_m);
        for s in ["base", "target", "bomb.w"] {
            dir_body.extend_from_slice(&(s.len() as u32).to_le_bytes());
            dir_body.extend_from_slice(s.as_bytes());
        }
        dir_body.push(VariantDeltaDtype::U8.as_u8());
        dir_body.push(VariantTensorMode::ModularDelta.as_u8());
        dir_body.extend_from_slice(&[0u8; 2]);
        dir_body.extend_from_slice(&(FLXD_MAX_TENSOR_RAW_BYTES + 1).to_le_bytes());
        dir_body.extend_from_slice(&payload_offset.to_le_bytes());
        dir_body.extend_from_slice(&(dummy_payload.len() as u64).to_le_bytes());
        dir_body.extend_from_slice(&dummy_sha);
        let dir_sha = sha256_bytes(&dir_body);
        dir_body.extend_from_slice(&dir_sha);

        let mut preamble = [0u8; FLXD_PREAMBLE_BYTES];
        preamble[0..8].copy_from_slice(FLXD_MAGIC);
        preamble[8..12].copy_from_slice(&FLXD_VERSION.to_le_bytes());
        preamble[12..16].copy_from_slice(&1u32.to_le_bytes());
        preamble[16..24].copy_from_slice(&directory_offset.to_le_bytes());
        preamble[24..32].copy_from_slice(&(dir_body.len() as u64).to_le_bytes());
        preamble[32..64].copy_from_slice(&base_m);
        preamble[64..96].copy_from_slice(&target_m);
        bomb.extend_from_slice(&preamble);
        bomb.extend_from_slice(&dummy_payload);
        bomb.extend_from_slice(&dir_body);

        let err = VariantDeltaPackReader::from_bytes(&bomb)
            .expect_err("decompression bomb exceeding FLXD_MAX_TENSOR_RAW_BYTES must be rejected");
        assert!(
            format!("{err:#}").contains("exceeds maximum"),
            "unexpected error: {err:#}"
        );

        // M1: misaligned BF16 pointer fails closed.
        let gpu_base = RecordingGpu::new();
        let swapper = VariantDeltaHotSwapper::resolve(&gpu_base).expect("resolve");
        assert!(
            swapper
                .apply_device(
                    &gpu_base,
                    VariantDeltaDtype::Bf16,
                    DevicePtr(0x1001),
                    DevicePtr(0x2000),
                    DevicePtr(0x1001),
                    16,
                    DeltaDirection::Apply,
                    0,
                )
                .is_err(),
            "odd-aligned BF16 pointer must be rejected"
        );

        // M1: ModularDelta with failing synchronize must NOT free d_zz (avoid GPU UAF),
        // and RawReplace must synchronize `stream` before copy_h2d.
        struct SyncGuardGpu {
            inner: RecordingGpu,
            fail_sync: AtomicBool,
            sync_calls: AtomicUsize,
            free_calls: AtomicUsize,
        }
        impl GpuBackend for SyncGuardGpu {
            fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
                self.inner.alloc(bytes)
            }
            fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
                self.inner.alloc_managed(bytes)
            }
            fn free(&self, ptr: DevicePtr) -> Result<()> {
                self.free_calls.fetch_add(1, Ordering::Relaxed);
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
            fn copy_d2d_async(
                &self,
                src: DevicePtr,
                dst: DevicePtr,
                bytes: usize,
                stream: u64,
            ) -> Result<()> {
                self.inner.copy_d2d_async(src, dst, bytes, stream)
            }
            fn kernel(&self, module: &str, name: &str) -> Result<KernelHandle> {
                self.inner.kernel(module, name)
            }
            fn launch(
                &self,
                kernel: KernelHandle,
                grid: [u32; 3],
                block: [u32; 3],
                shared_mem: u32,
                stream: u64,
                args: &mut [*mut std::ffi::c_void],
            ) -> Result<()> {
                self.inner
                    .launch(kernel, grid, block, shared_mem, stream, args)
            }
            fn synchronize(&self, stream: u64) -> Result<()> {
                self.sync_calls.fetch_add(1, Ordering::Relaxed);
                if self.fail_sync.load(Ordering::Relaxed) {
                    bail!("injected sync error");
                }
                self.inner.synchronize(stream)
            }
            fn default_stream(&self) -> u64 {
                self.inner.default_stream()
            }
            fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
                self.inner.memset(ptr, value, bytes)
            }
            fn memset_async(
                &self,
                ptr: DevicePtr,
                value: u8,
                bytes: usize,
                stream: u64,
            ) -> Result<()> {
                self.inner.memset_async(ptr, value, bytes, stream)
            }
            fn total_memory(&self) -> Result<usize> {
                self.inner.total_memory()
            }
            fn free_memory(&self) -> Result<usize> {
                self.inner.free_memory()
            }
        }

        let gpu = SyncGuardGpu {
            inner: RecordingGpu::new(),
            fail_sync: AtomicBool::new(true),
            sync_calls: AtomicUsize::new(0),
            free_calls: AtomicUsize::new(0),
        };
        let w = gpu.alloc(64).expect("alloc w");
        let mod_delta = DecodedTensorDelta::ModularDelta {
            dtype: VariantDeltaDtype::U8,
            num_elems: 64,
            zz_delta_bytes: vec![0u8; 64],
        };
        assert!(
            swapper
                .apply_decoded_in_place(&gpu, w, &mod_delta, DeltaDirection::Apply, 7)
                .is_err()
        );
        assert_eq!(
            gpu.free_calls.load(Ordering::Relaxed),
            0,
            "failed sync after kernel launch must leak d_zz rather than UAF"
        );

        let raw_delta = DecodedTensorDelta::RawReplace {
            dtype: VariantDeltaDtype::U8,
            num_elems: 64,
            raw_target_bytes: vec![0x33u8; 64],
        };
        assert!(
            swapper
                .apply_decoded_in_place(&gpu, w, &raw_delta, DeltaDirection::Apply, 7)
                .is_err(),
            "RawReplace must fail closed if synchronizing stream fails before copy_h2d"
        );
        assert!(gpu.inner.take_h2d_copies().len() <= 1);
    }
}
