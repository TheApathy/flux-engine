// SPDX-License-Identifier: AGPL-3.0-only

//! Resident D4S4 (~2.125 bpw) and NVFP4 (~4.5 bpw) Qwen4 PLE tables.
//!
//! The tables are produced by `repro-kit/scripts/repack_qwen4_ple_d4s4.py` into
//! `<checkpoint>/ple-d4s4/manifest.json` plus one safetensors shard per source
//! PLE tensor (`codes` U8, `scales` F8_E4M3, `global_scale` F32 \[1\]).
//!
//! D4S4 replaces every 4 PLE floats with one byte indexing a fixed 256-entry
//! D4 checkerboard-lattice codebook ([`d4_codebook`]) and adds one E4M3 scale
//! byte per 64 columns. With [`PleRotation::Hadamard64`] every 64-column group
//! was rotated by the orthonormal `H_64 / 8` before quantization; decoding
//! applies the same involution.
//!
//! The decode in this module is the CPU reference for the CUDA kernel
//! `qwen4_ple_d4s4_gather_bf16` (`kernels/gb10/common/qwen4_ple_d4s4.cu`), and
//! all three implementations (Python, Rust, CUDA) are bit-exact:
//!
//! ```text
//! s = f32(e4m3(scale)) * global_scale
//! no rotation : x[j] = f32(cb[code][j % 4]) * s
//! Hadamard-64 : x[j] = f32(FWHT64_i32(coords)[j]) * (s * 0.125)
//! bf16 = round_nearest_even(x)
//! ```

use std::fmt;
use std::ops::{Add, Sub};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde::Deserialize;

/// Columns sharing one D4S4 scale byte (and one Hadamard block).
pub const D4S4_GROUP: usize = 64;
/// Columns sharing one NVFP4 scale byte.
pub const NVFP4_GROUP: usize = 16;
/// Walsh-Hadamard block length; `(H_64 / 8)^2 = I`.
pub const HADAMARD_BLOCK: usize = 64;
/// Number of D4 codewords; one `u8` code per 4 columns.
pub const D4_CODEBOOK_ENTRIES: usize = 256;
/// Dimension of the D4 lattice (columns per code byte).
pub const D4_DIM: usize = 4;
/// Manifest `format` tag for D4S4 tables.
pub const D4S4_FORMAT: &str = "qwen4-ple-d4s4-v1";
/// Manifest `format` tag for NVFP4 tables.
pub const NVFP4_FORMAT: &str = "qwen4-ple-nvfp4-v1";
/// Sidecar directory written by the repacker inside the checkpoint.
pub const MANIFEST_DIR: &str = "ple-d4s4";
/// Manifest file name inside [`MANIFEST_DIR`].
pub const MANIFEST_FILE: &str = "manifest.json";
/// Compiled CUDA module hosting [`D4S4_GATHER_KERNEL`].
pub const D4S4_MODULE: &str = "qwen4_ple_d4s4";
/// CUDA entry point that gathers and dequantizes D4S4 rows to BF16.
pub const D4S4_GATHER_KERNEL: &str = "qwen4_ple_d4s4_gather_bf16";
/// Warps per block of [`D4S4_GATHER_KERNEL`]; must match `D4S4_WARPS_PER_BLOCK` in the `.cu`.
pub const D4S4_WARPS_PER_BLOCK: u32 = 4;
/// Byte width of one D4S4 gather row index (`u32`).
pub const D4S4_RESIDENT_SEL_BYTES: usize = std::mem::size_of::<u32>();

/// Launch geometry `(grid, block)` of [`D4S4_GATHER_KERNEL`] for `n_rows` gathered rows
/// of a D4S4 table with `padded_width` columns.
///
/// # Errors
///
/// Fails when `padded_width` is zero, not a multiple of [`D4S4_GROUP`], or `n_rows`
/// exceeds `u32::MAX`.
pub fn d4s4_launch_dims_for(padded_width: usize, n_rows: usize) -> Result<([u32; 3], [u32; 3])> {
    ensure!(
        padded_width > 0 && padded_width.is_multiple_of(D4S4_GROUP),
        "D4S4 padded_width {padded_width} must be a positive multiple of {D4S4_GROUP}"
    );
    let groups = u32::try_from(padded_width / D4S4_GROUP).context("D4S4 group count fits u32")?;
    let grid_x = u32::try_from(n_rows).context("gathered row count exceeds u32")?;
    let grid_y = groups.div_ceil(D4S4_WARPS_PER_BLOCK);
    Ok(([grid_x, grid_y, 1], [32 * D4S4_WARPS_PER_BLOCK, 1, 1]))
}

/// `1 / 8`, the normalization of `H_64`; a power of two, so multiplying by it is exact.
const HADAMARD_NORM: f32 = 0.125;
/// Largest coordinate magnitude in the codebook (shell 10 contains `±3`).
const D4_MAX_COORD: i8 = 3;
/// E2M1 nibble values (bit 3 is the sign).
const E2M1_VALUES: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// One D4 lattice point: integer coordinates with an even sum.
pub type D4Codeword = [i8; D4_DIM];

/// Returns the deterministic 256-entry D4 checkerboard codebook.
///
/// Entries are all integer 4-vectors with an even coordinate sum, sorted by
/// `(norm_sq, c0, c1, c2, c3)`, keeping the 256 lowest-energy points (shells
/// 0, 2, 4, 6, 8 complete plus the first 87 points of shell 10).
#[must_use]
pub fn d4_codebook() -> &'static [D4Codeword; D4_CODEBOOK_ENTRIES] {
    static CODEBOOK: OnceLock<[D4Codeword; D4_CODEBOOK_ENTRIES]> = OnceLock::new();
    CODEBOOK.get_or_init(build_d4_codebook)
}

fn build_d4_codebook() -> [D4Codeword; D4_CODEBOOK_ENTRIES] {
    let range = -D4_MAX_COORD..=D4_MAX_COORD;
    let mut points: Vec<D4Codeword> = Vec::new();
    for c0 in range.clone() {
        for c1 in range.clone() {
            for c2 in range.clone() {
                for c3 in range.clone() {
                    if (i32::from(c0) + i32::from(c1) + i32::from(c2) + i32::from(c3)) % 2 == 0 {
                        points.push([c0, c1, c2, c3]);
                    }
                }
            }
        }
    }
    points.sort_by_key(|p| (norm_sq(p), *p));
    let mut codebook = [[0i8; D4_DIM]; D4_CODEBOOK_ENTRIES];
    codebook.copy_from_slice(&points[..D4_CODEBOOK_ENTRIES]);
    codebook
}

fn norm_sq(p: &D4Codeword) -> i32 {
    p.iter().map(|&c| i32::from(c) * i32::from(c)).sum()
}

/// SHA-256 (lowercase hex) of the codebook as 1024 row-major `i8` bytes.
///
/// The repacker records the same digest in the manifest, so a mismatch means
/// the Python and Rust codebooks diverged.
#[must_use]
pub fn d4_codebook_sha256() -> String {
    let bytes: Vec<u8> = d4_codebook()
        .iter()
        .flatten()
        .map(|&c| c.to_le_bytes()[0])
        .collect();
    sha256_hex(&bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    digest
        .as_ref()
        .iter()
        .fold(String::with_capacity(64), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        })
}

/// Exact E4M3FN byte to `f32` (`0x7f`/`0xff` decode to NaN).
#[must_use]
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = u32::from(byte & 0x80) << 24;
    let exp = u32::from((byte >> 3) & 0x0F);
    let mant = u32::from(byte & 0x07);
    let magnitude = match (exp, mant) {
        // mant * 2^-9 is exact in f32.
        (0, _) => mant as f32 * 0.001_953_125,
        (15, 7) => f32::NAN,
        _ => f32::from_bits(((exp + 120) << 23) | (mant << 20)),
    };
    f32::from_bits(magnitude.to_bits() | sign)
}

/// In-place unnormalized Walsh-Hadamard transform with the fixed butterfly order
/// (strides 1, 2, ..., 32; `(lo, hi) <- (lo + hi, lo - hi)`).
fn fwht64<T>(x: &mut [T; HADAMARD_BLOCK])
where
    T: Copy + Add<Output = T> + Sub<Output = T>,
{
    let mut h = 1;
    while h < HADAMARD_BLOCK {
        for block in (0..HADAMARD_BLOCK).step_by(2 * h) {
            for j in block..block + h {
                let (lo, hi) = (x[j], x[j + h]);
                x[j] = lo + hi;
                x[j + h] = lo - hi;
            }
        }
        h *= 2;
    }
}

/// Quantized storage format of a PLE table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PleQuantMode {
    /// D4 lattice codes (1 byte / 4 cols) + E4M3 scale per 64 cols: 2.125 bpw.
    D4s4,
    /// E2M1 nibbles + E4M3 scale per 16 cols: 4.5 bpw.
    Nvfp4,
}

impl PleQuantMode {
    /// Columns per scale byte.
    #[must_use]
    pub fn group_size(self) -> usize {
        match self {
            Self::D4s4 => D4S4_GROUP,
            Self::Nvfp4 => NVFP4_GROUP,
        }
    }

    /// Logical columns stored per `codes` byte.
    #[must_use]
    pub fn cols_per_code_byte(self) -> usize {
        match self {
            Self::D4s4 => D4_DIM,
            Self::Nvfp4 => 2,
        }
    }

    /// Manifest `format` tag written by the repacker.
    #[must_use]
    pub fn format_tag(self) -> &'static str {
        match self {
            Self::D4s4 => D4S4_FORMAT,
            Self::Nvfp4 => NVFP4_FORMAT,
        }
    }

    /// Stored row width: `width` rounded up to the scale group (or Hadamard block).
    #[must_use]
    pub fn padded_width(self, width: usize, rotation: PleRotation) -> usize {
        let align = match rotation {
            PleRotation::Hadamard64 => HADAMARD_BLOCK,
            PleRotation::None => self.group_size(),
        };
        width.div_ceil(align) * align
    }
}

/// Optional orthonormal rotation applied per 64-column group before quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Deserialize)]
#[serde(try_from = "u32")]
pub enum PleRotation {
    /// Values were quantized as-is (`"hadamard": 0`).
    #[default]
    None,
    /// Values were rotated by `H_64 / 8` (`"hadamard": 64`).
    Hadamard64,
}

impl PleRotation {
    /// CUDA kernel argument (`0` or `64`).
    #[must_use]
    pub fn kernel_arg(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Hadamard64 => HADAMARD_BLOCK as u32,
        }
    }
}

impl TryFrom<u32> for PleRotation {
    type Error = InvalidRotationError;

    fn try_from(block: u32) -> Result<Self, Self::Error> {
        match block {
            0 => Ok(Self::None),
            64 => Ok(Self::Hadamard64),
            other => Err(InvalidRotationError(other)),
        }
    }
}

/// A manifest `hadamard` value other than 0 or 64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InvalidRotationError(pub u32);

impl fmt::Display for InvalidRotationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hadamard block must be 0 or 64, got {}", self.0)
    }
}

impl std::error::Error for InvalidRotationError {}

/// Codebook identity recorded in a D4S4 manifest.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Deserialize)]
pub struct PleCodebookInfo {
    /// Lattice name; always `"D4"`.
    pub lattice: String,
    /// Number of codewords; always 256.
    pub entries: usize,
    /// SHA-256 of the 256x4 `i8` codebook bytes.
    pub sha256: String,
}

/// One repacked PLE tensor (one safetensors shard) listed in the manifest.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PleD4s4TensorEntry {
    /// Original checkpoint tensor name.
    pub source_name: String,
    /// PLE shard index for `...ngram_embedding.shard_N.weight` sources.
    #[serde(default)]
    pub shard: Option<u32>,
    /// Shard file name, relative to the manifest directory.
    pub file: String,
    /// Table rows.
    pub rows: usize,
    /// Logical row width in columns.
    pub width: usize,
    /// Stored row width (zero-padded).
    pub padded_width: usize,
    /// Per-tensor `f32` scale multiplied into every group scale.
    pub global_scale: f32,
    /// Source dtype (`F8_E4M3`, `BF16`, `F16`, `F32`).
    #[serde(default)]
    pub source_dtype: String,
    /// Shard file size in bytes.
    pub bytes: u64,
    /// SHA-256 of the shard file (lowercase hex).
    pub sha256: String,
}

/// Validated `ple-d4s4/manifest.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PleD4s4Manifest {
    format: String,
    mode: PleQuantMode,
    hadamard: PleRotation,
    group_size: usize,
    #[serde(default)]
    codebook: Option<PleCodebookInfo>,
    tensors: Vec<PleD4s4TensorEntry>,
}

impl PleD4s4Manifest {
    /// Parses and validates manifest JSON.
    ///
    /// # Errors
    ///
    /// Fails on malformed JSON, a format tag or group size that disagrees with
    /// the mode, a D4S4 codebook digest that differs from [`d4_codebook_sha256`],
    /// or a tensor entry with inconsistent geometry or an unsafe file name.
    pub fn from_json(text: &str) -> Result<Self> {
        let manifest: Self = serde_json::from_str(text).context("parsing PLE D4S4 manifest")?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Reads `manifest.json` from a `ple-d4s4` directory (or a direct `.json` path).
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read or [`Self::from_json`] rejects it.
    pub fn load(path: impl AsRef<Path>) -> Result<(Self, PathBuf)> {
        let path = path.as_ref();
        let manifest_path = if path.extension().is_some_and(|ext| ext == "json") {
            path.to_path_buf()
        } else {
            path.join(MANIFEST_FILE)
        };
        let text = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("reading {}", manifest_path.display()))?;
        let manifest = Self::from_json(&text)
            .with_context(|| format!("validating {}", manifest_path.display()))?;
        let dir = manifest_path
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf);
        Ok((manifest, dir))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.format == self.mode.format_tag(),
            "format {:?} does not match mode {:?}",
            self.format,
            self.mode
        );
        ensure!(
            self.group_size == self.mode.group_size(),
            "group_size {} does not match mode {:?}",
            self.group_size,
            self.mode
        );
        if self.mode == PleQuantMode::D4s4 {
            let Some(codebook) = &self.codebook else {
                bail!("D4S4 manifest is missing its codebook digest");
            };
            ensure!(
                codebook.lattice == "D4" && codebook.entries == D4_CODEBOOK_ENTRIES,
                "unsupported codebook {}x{}",
                codebook.lattice,
                codebook.entries
            );
            let expected = d4_codebook_sha256();
            ensure!(
                codebook.sha256 == expected,
                "codebook digest {} differs from the Rust codebook {expected}",
                codebook.sha256
            );
        }
        ensure!(!self.tensors.is_empty(), "manifest lists no tensors");
        for entry in &self.tensors {
            self.validate_entry(entry)
                .with_context(|| format!("tensor {}", entry.source_name))?;
        }
        Ok(())
    }

    fn validate_entry(&self, entry: &PleD4s4TensorEntry) -> Result<()> {
        ensure!(entry.rows > 0 && entry.width > 0, "empty table");
        let expected = self.mode.padded_width(entry.width, self.hadamard);
        ensure!(
            entry.padded_width == expected,
            "padded_width {} != {expected} for width {}",
            entry.padded_width,
            entry.width
        );
        ensure!(
            !entry.file.is_empty()
                && !entry.file.contains(['/', '\\'])
                && entry.file != "."
                && entry.file != "..",
            "unsafe shard file name {:?}",
            entry.file
        );
        ensure!(
            entry.sha256.len() == 64 && entry.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "malformed sha256 {:?}",
            entry.sha256
        );
        ensure!(
            entry.global_scale.is_finite() && entry.global_scale > 0.0,
            "invalid global_scale {}",
            entry.global_scale
        );
        Ok(())
    }

    /// Storage format of every table in the manifest.
    #[must_use]
    pub fn mode(&self) -> PleQuantMode {
        self.mode
    }

    /// Rotation applied to every table in the manifest.
    #[must_use]
    pub fn rotation(&self) -> PleRotation {
        self.hadamard
    }

    /// Tensor entries in repack order.
    #[must_use]
    pub fn tensors(&self) -> &[PleD4s4TensorEntry] {
        &self.tensors
    }

    /// Total resident bytes of all shards' payloads (codes + scales + global scales).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .map(|t| {
                let row = t.padded_width / self.mode.cols_per_code_byte()
                    + t.padded_width / self.mode.group_size();
                (t.rows * row + 4) as u64
            })
            .sum()
    }
}

/// Tensor descriptor from a safetensors header.
#[derive(Debug, Deserialize)]
struct SafetensorsInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn safetensors_tensor<'buf>(
    bytes: &'buf [u8],
    header: &serde_json::Map<String, serde_json::Value>,
    data_base: usize,
    name: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<&'buf [u8]> {
    let value = header
        .get(name)
        .with_context(|| format!("missing tensor {name:?}"))?;
    let info = SafetensorsInfo::deserialize(value)
        .with_context(|| format!("malformed header entry {name:?}"))?;
    ensure!(
        info.dtype == dtype && info.shape == shape,
        "{name}: expected {dtype} {shape:?}, got {} {:?}",
        info.dtype,
        info.shape
    );
    let [begin, end] = info.data_offsets;
    let expected_len = shape.iter().product::<usize>();
    let elem = if dtype == "F32" { 4 } else { 1 };
    ensure!(
        end >= begin && end - begin == expected_len * elem,
        "{name}: data_offsets {begin}..{end} do not hold {expected_len} elements"
    );
    bytes
        .get(data_base + begin..data_base + end)
        .with_context(|| format!("{name}: data_offsets {begin}..{end} exceed the file"))
}

/// A decoded-on-demand resident PLE table (one manifest tensor).
#[derive(Debug, Clone, PartialEq)]
pub struct PleD4s4Table {
    mode: PleQuantMode,
    rotation: PleRotation,
    rows: usize,
    width: usize,
    padded_width: usize,
    global_scale: f32,
    codes: Vec<u8>,
    scales: Vec<u8>,
}

impl PleD4s4Table {
    /// Builds a table from raw row-major `codes` and `scales` buffers.
    ///
    /// # Errors
    ///
    /// Fails when the buffer lengths disagree with `width`, the mode and the
    /// rotation, or when `global_scale` is not finite and positive.
    pub fn from_parts(
        mode: PleQuantMode,
        rotation: PleRotation,
        width: usize,
        global_scale: f32,
        codes: Vec<u8>,
        scales: Vec<u8>,
    ) -> Result<Self> {
        ensure!(width > 0, "PLE width must be positive");
        ensure!(
            global_scale.is_finite() && global_scale > 0.0,
            "invalid global_scale {global_scale}"
        );
        let padded_width = mode.padded_width(width, rotation);
        let code_stride = padded_width / mode.cols_per_code_byte();
        let scale_stride = padded_width / mode.group_size();
        ensure!(
            !codes.is_empty() && codes.len().is_multiple_of(code_stride),
            "codes length {} is not a positive multiple of {code_stride}",
            codes.len()
        );
        let rows = codes.len() / code_stride;
        ensure!(
            scales.len() == rows * scale_stride,
            "scales length {} != {rows} rows x {scale_stride}",
            scales.len()
        );
        Ok(Self {
            mode,
            rotation,
            rows,
            width,
            padded_width,
            global_scale,
            codes,
            scales,
        })
    }

    /// Parses one repacked safetensors shard described by `entry`.
    ///
    /// # Errors
    ///
    /// Fails when the header is malformed, a tensor is missing or has the wrong
    /// dtype/shape, or the stored global scale differs from the manifest.
    pub fn from_safetensors(
        bytes: &[u8],
        manifest: &PleD4s4Manifest,
        entry: &PleD4s4TensorEntry,
    ) -> Result<Self> {
        let header_len = bytes
            .get(..8)
            .and_then(|b| <[u8; 8]>::try_from(b).ok())
            .map(u64::from_le_bytes)
            .context("truncated safetensors header length")?;
        let header_len = usize::try_from(header_len).context("safetensors header too large")?;
        let header_bytes = bytes
            .get(8..8 + header_len)
            .context("truncated safetensors header")?;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(header_bytes).context("parsing safetensors header")?;
        let data_base = 8 + header_len;
        let mode = manifest.mode();
        let rotation = manifest.rotation();
        let padded = mode.padded_width(entry.width, rotation);
        let codes = safetensors_tensor(
            bytes,
            &header,
            data_base,
            "codes",
            "U8",
            &[entry.rows, padded / mode.cols_per_code_byte()],
        )?;
        let scales = safetensors_tensor(
            bytes,
            &header,
            data_base,
            "scales",
            "F8_E4M3",
            &[entry.rows, padded / mode.group_size()],
        )?;
        let global = safetensors_tensor(bytes, &header, data_base, "global_scale", "F32", &[1])?;
        let global = f32::from_le_bytes(global.try_into().context("global_scale is not 4 bytes")?);
        ensure!(
            global.to_bits() == entry.global_scale.to_bits(),
            "shard global_scale {global} != manifest {}",
            entry.global_scale
        );
        Self::from_parts(
            mode,
            rotation,
            entry.width,
            global,
            codes.to_vec(),
            scales.to_vec(),
        )
    }

    /// Reads `entry`'s shard from `manifest_dir`, verifying its size and SHA-256.
    ///
    /// # Errors
    ///
    /// Fails on I/O errors, size or checksum mismatch, or a malformed shard.
    pub fn load(
        manifest_dir: impl AsRef<Path>,
        manifest: &PleD4s4Manifest,
        entry: &PleD4s4TensorEntry,
    ) -> Result<Self> {
        let path = manifest_dir.as_ref().join(&entry.file);
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            bytes.len() as u64 == entry.bytes,
            "{}: {} bytes, manifest says {}",
            path.display(),
            bytes.len(),
            entry.bytes
        );
        let digest = sha256_hex(&bytes);
        ensure!(
            digest == entry.sha256,
            "{}: SHA-256 {digest} != manifest {}",
            path.display(),
            entry.sha256
        );
        Self::from_safetensors(&bytes, manifest, entry)
            .with_context(|| format!("parsing {}", path.display()))
    }

    /// Table rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Logical columns per decoded row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Stored (padded) columns per row.
    #[must_use]
    pub fn padded_width(&self) -> usize {
        self.padded_width
    }

    /// Storage format.
    #[must_use]
    pub fn mode(&self) -> PleQuantMode {
        self.mode
    }

    /// Rotation applied before quantization.
    #[must_use]
    pub fn rotation(&self) -> PleRotation {
        self.rotation
    }

    /// Per-tensor scale multiplied into every group scale.
    #[must_use]
    pub fn global_scale(&self) -> f32 {
        self.global_scale
    }

    /// Row-major code bytes (`[rows, padded_width / cols_per_code_byte]`), for device upload.
    #[must_use]
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// Row-major E4M3 scale bytes (`[rows, padded_width / group_size]`), for device upload.
    #[must_use]
    pub fn scales(&self) -> &[u8] {
        &self.scales
    }

    /// Resident payload bytes (codes + scales + the f32 global scale).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() + 4
    }

    /// Decodes one row into `out[..width]` as `f32`.
    ///
    /// # Errors
    ///
    /// Fails when `row` is out of range or `out` is shorter than [`Self::width`].
    pub fn decode_row_f32(&self, row: usize, out: &mut [f32]) -> Result<()> {
        ensure!(
            row < self.rows,
            "PLE row {row} out of range ({} rows)",
            self.rows
        );
        ensure!(
            out.len() >= self.width,
            "output holds {} values, need {}",
            out.len(),
            self.width
        );
        let out = &mut out[..self.width];
        match self.mode {
            PleQuantMode::D4s4 => self.decode_d4s4_row(row, out),
            PleQuantMode::Nvfp4 => self.decode_nvfp4_row(row, out),
        }
        Ok(())
    }

    fn decode_d4s4_row(&self, row: usize, out: &mut [f32]) {
        let codebook = d4_codebook();
        let code_stride = self.padded_width / D4_DIM;
        let groups = self.padded_width / D4S4_GROUP;
        let codes = &self.codes[row * code_stride..(row + 1) * code_stride];
        let scales = &self.scales[row * groups..(row + 1) * groups];
        let group_codes = codes.chunks_exact(D4S4_GROUP / D4_DIM);
        for (group, (chunk, &scale)) in group_codes.zip(scales).enumerate() {
            let mut coords = [0i32; D4S4_GROUP];
            for (dst, &code) in coords.chunks_exact_mut(D4_DIM).zip(chunk) {
                for (d, &c) in dst.iter_mut().zip(&codebook[usize::from(code)]) {
                    *d = i32::from(c);
                }
            }
            let s = e4m3_to_f32(scale) * self.global_scale;
            let t = match self.rotation {
                PleRotation::None => s,
                PleRotation::Hadamard64 => {
                    fwht64(&mut coords);
                    s * HADAMARD_NORM
                }
            };
            let base = group * D4S4_GROUP;
            let valid = self.width.saturating_sub(base).min(D4S4_GROUP);
            for (dst, &c) in out[base..base + valid].iter_mut().zip(&coords) {
                *dst = c as f32 * t;
            }
        }
    }

    fn decode_nvfp4_row(&self, row: usize, out: &mut [f32]) {
        let code_stride = self.padded_width / 2;
        let groups = self.padded_width / NVFP4_GROUP;
        let packed = &self.codes[row * code_stride..(row + 1) * code_stride];
        let scales = &self.scales[row * groups..(row + 1) * groups];
        let mut values = vec![0f32; self.padded_width];
        for (col, value) in values.iter_mut().enumerate() {
            let nibble = (packed[col / 2] >> (4 * (col % 2))) & 0x0F;
            let s = e4m3_to_f32(scales[col / NVFP4_GROUP]) * self.global_scale;
            *value = E2M1_VALUES[usize::from(nibble)] * s;
        }
        if self.rotation == PleRotation::Hadamard64 {
            for block in values.chunks_exact_mut(HADAMARD_BLOCK) {
                let block: &mut [f32; HADAMARD_BLOCK] = block
                    .try_into()
                    .expect("chunks_exact yields HADAMARD_BLOCK-sized slices");
                fwht64(block);
                for v in block.iter_mut() {
                    *v *= HADAMARD_NORM;
                }
            }
        }
        out.copy_from_slice(&values[..self.width]);
    }

    /// Gathers `row_ids` and writes `row_ids.len() x width` BF16 values (RNE) to `out`.
    ///
    /// This is the CPU reference for [`D4S4_GATHER_KERNEL`] with `out_stride == width`.
    ///
    /// # Errors
    ///
    /// Fails when `out.len() != row_ids.len() * width` or a row id is out of range.
    pub fn gather_bf16(&self, row_ids: &[u32], out: &mut [bf16]) -> Result<()> {
        ensure!(
            out.len() == row_ids.len() * self.width,
            "output holds {} values, need {} rows x {}",
            out.len(),
            row_ids.len(),
            self.width
        );
        let mut row_f32 = vec![0f32; self.width];
        for (&row, dst) in row_ids.iter().zip(out.chunks_exact_mut(self.width)) {
            let row = usize::try_from(row).context("row id does not fit usize")?;
            self.decode_row_f32(row, &mut row_f32)?;
            for (d, &v) in dst.iter_mut().zip(&row_f32) {
                *d = bf16::from_f32(v);
            }
        }
        Ok(())
    }

    /// Quantizes row-major `values` (`[rows, width]`) into a resident [`PleD4s4Table`].
    ///
    /// Uses the same D4 checkerboard codebook, optional Hadamard-64 rotation, E4M3FN
    /// group scale search, and per-tensor `global_scale` contract as the Python repacker.
    ///
    /// # Errors
    ///
    /// Fails when `rows == 0`, `width == 0`, `values.len() != rows * width`, or `values`
    /// contains non-finite numbers.
    pub fn quantize_d4s4_f32(
        rows: usize,
        width: usize,
        rotation: PleRotation,
        values: &[f32],
    ) -> Result<Self> {
        const RMS_FACTOR: f32 = 0.8;
        const GUESS_CEILING: f32 = 288.0;
        const E4M3_MAX_CODE: u8 = 126;

        ensure!(
            rows > 0 && width > 0,
            "D4S4 table dimensions must be positive"
        );
        ensure!(
            values.len() == rows.saturating_mul(width),
            "values length {} != {rows} x {width}",
            values.len()
        );
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "D4S4 input contains non-finite values"
        );

        let padded_width = PleQuantMode::D4s4.padded_width(width, rotation);
        let groups_per_row = padded_width / D4S4_GROUP;
        let total_groups = rows * groups_per_row;
        let mut rotated_groups = vec![[0.0f32; D4S4_GROUP]; total_groups];
        let mut max_guess = 0.0f32;

        for (r, row_vals) in values.chunks_exact(width).enumerate() {
            for g in 0..groups_per_row {
                let mut block = [0.0f32; D4S4_GROUP];
                let base = g * D4S4_GROUP;
                let valid = width.saturating_sub(base).min(D4S4_GROUP);
                block[..valid].copy_from_slice(&row_vals[base..base + valid]);
                if rotation == PleRotation::Hadamard64 {
                    fwht64(&mut block);
                    for v in &mut block {
                        *v *= HADAMARD_NORM;
                    }
                }
                let sq_sum: f64 = block.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let rms = (sq_sum / D4S4_GROUP as f64).sqrt() as f32;
                let guess = rms * RMS_FACTOR;
                if guess > max_guess {
                    max_guess = guess;
                }
                rotated_groups[r * groups_per_row + g] = block;
            }
        }

        let global_scale = if max_guess > 0.0 && max_guess.is_finite() {
            max_guess / GUESS_CEILING
        } else {
            1.0
        };

        let pos_e4m3: [f32; 127] = std::array::from_fn(|code| e4m3_to_f32(code as u8));
        let f32_to_e4m3_pos = |mag: f32| -> u8 {
            if mag <= 0.0 {
                return 1;
            }
            let mut idx = 0usize;
            while idx < usize::from(E4M3_MAX_CODE) {
                let mid = 0.5 * (pos_e4m3[idx] + pos_e4m3[idx + 1]);
                if mag < mid || (mag == mid && idx.is_multiple_of(2)) {
                    break;
                }
                idx += 1;
            }
            (idx as u8).clamp(1, E4M3_MAX_CODE)
        };

        let codebook = d4_codebook();
        let vecs_per_group = D4S4_GROUP / D4_DIM;
        let mut codes = Vec::with_capacity(total_groups * vecs_per_group);
        let mut scales = Vec::with_capacity(total_groups);

        for group in &rotated_groups {
            let sq_sum: f64 = group.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            if sq_sum == 0.0 {
                codes.extend(std::iter::repeat_n(0u8, vecs_per_group));
                scales.push(0u8);
                continue;
            }
            let rms = (sq_sum / D4S4_GROUP as f64).sqrt() as f32;
            let amax = group.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let base_rms = i32::from(f32_to_e4m3_pos(rms * RMS_FACTOR / global_scale));
            let base_amax = i32::from(f32_to_e4m3_pos(amax / (3.0 * global_scale)));

            let mut best_err = f64::INFINITY;
            let mut best_scale = 1u8;
            let mut best_codes = [0u8; D4S4_GROUP / D4_DIM];

            let eval_scale = |sc: u8| -> (f64, [u8; D4S4_GROUP / D4_DIM]) {
                let s = e4m3_to_f32(sc) * global_scale;
                let inv_s = 1.0f32 / s;
                let mut g_codes = [0u8; D4S4_GROUP / D4_DIM];
                let mut err = 0.0f64;
                for (q, vec4) in group.chunks_exact(D4_DIM).enumerate() {
                    let u = [
                        vec4[0] * inv_s,
                        vec4[1] * inv_s,
                        vec4[2] * inv_s,
                        vec4[3] * inv_s,
                    ];
                    let mut best_c = 0u8;
                    let mut best_d = f32::INFINITY;
                    for (ci, cw) in codebook.iter().enumerate() {
                        let d0 = u[0] - f32::from(cw[0]);
                        let d1 = u[1] - f32::from(cw[1]);
                        let d2 = u[2] - f32::from(cw[2]);
                        let d3 = u[3] - f32::from(cw[3]);
                        let dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                        if dist < best_d {
                            best_d = dist;
                            best_c = ci as u8;
                        }
                    }
                    g_codes[q] = best_c;
                    let cw = codebook[usize::from(best_c)];
                    for k in 0..D4_DIM {
                        let diff = f64::from(cw[k]) * f64::from(s) - f64::from(vec4[k]);
                        err += diff * diff;
                    }
                }
                (err, g_codes)
            };

            for sign_bit in [0u8, 0x80u8] {
                for cand in [base_rms - 1, base_rms, base_rms + 1, base_amax] {
                    let sc = (cand.clamp(1, i32::from(E4M3_MAX_CODE)) as u8) | sign_bit;
                    let (err, g_codes) = eval_scale(sc);
                    if err < best_err {
                        best_err = err;
                        best_scale = sc;
                        best_codes = g_codes;
                    }
                }
            }

            codes.extend_from_slice(&best_codes);
            scales.push(best_scale);
        }

        Self::from_parts(
            PleQuantMode::D4s4,
            rotation,
            width,
            global_scale,
            codes,
            scales,
        )
    }

    /// Launch geometry `(grid, block)` of [`D4S4_GATHER_KERNEL`] for `n_rows` gathered rows.
    ///
    /// # Panics
    ///
    /// Panics when the table is not D4S4 or the grid does not fit in `u32`.
    #[must_use]
    pub fn d4s4_launch_dims(&self, n_rows: usize) -> ([u32; 3], [u32; 3]) {
        assert_eq!(
            self.mode,
            PleQuantMode::D4s4,
            "the gather kernel only decodes D4S4 tables"
        );
        d4s4_launch_dims_for(self.padded_width, n_rows).expect("valid D4S4 launch geometry")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Digest printed by `repack_qwen4_ple_d4s4.py --self-test`.
    const PY_CODEBOOK_SHA256: &str =
        "b7d034fa81ffa709bfe3430e16d49acb4efaede8f147b6308d80508596219e30";
    /// SHA-256 of `golden_decode_bf16(mode, hadamard)` from the Python repacker.
    const PY_GOLDEN: [(PleQuantMode, PleRotation, &str); 4] = [
        (
            PleQuantMode::D4s4,
            PleRotation::None,
            "2edc5e82145965572576c37bc1b9e30a70ffa58f72b2c6ab68e7fc0688766caa",
        ),
        (
            PleQuantMode::D4s4,
            PleRotation::Hadamard64,
            "7c347f02a12e862e1ffb13dd3243a44f381e8e28b58bccc9732558271ad2653f",
        ),
        (
            PleQuantMode::Nvfp4,
            PleRotation::None,
            "cf38949cb7d4c8b59a84a64050bb7bb9defd3ec22bbfc8d83843c8bb0b3dd407",
        ),
        (
            PleQuantMode::Nvfp4,
            PleRotation::Hadamard64,
            "f5607d30d3a10e1d22096445fc2d96170370d05933920624aaddcd25114405a5",
        ),
    ];
    const CUDA_SOURCE: &str = include_str!("../../../../../kernels/gb10/common/qwen4_ple_d4s4.cu");

    /// Mirrors `golden_decode_bf16` in the Python repacker.
    fn golden_table(mode: PleQuantMode, rotation: PleRotation) -> PleD4s4Table {
        let (rows, width) = (3usize, 160usize);
        let padded = mode.padded_width(width, rotation);
        let code_stride = padded / mode.cols_per_code_byte();
        let scale_stride = padded / mode.group_size();
        let codes = (0..rows)
            .flat_map(|r| (0..code_stride).map(move |i| ((i * 37 + r * 11 + 5) % 256) as u8))
            .collect();
        let scales = (0..rows)
            .flat_map(|r| (0..scale_stride).map(move |g| ((g * 13 + r * 7 + 40) % 120 + 1) as u8))
            .collect();
        // Python rounds the literal to f64 first, then to f32.
        let global = 0.0123_f64 as f32;
        PleD4s4Table::from_parts(mode, rotation, width, global, codes, scales)
            .expect("golden geometry is consistent")
    }

    fn bf16_bytes(values: &[bf16]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    }

    #[test]
    fn d4s4_codebook_is_sorted_even_unique_and_matches_python() {
        let cb = d4_codebook();
        assert_eq!(cb[0], [0, 0, 0, 0]);
        assert_eq!(cb[1], [-1, -1, 0, 0]);
        assert_eq!(cb[25], [-2, 0, 0, 0]);
        for pair in cb.windows(2) {
            assert!(
                (norm_sq(&pair[0]), pair[0]) < (norm_sq(&pair[1]), pair[1]),
                "{pair:?}"
            );
        }
        assert!(
            cb.iter()
                .all(|p| p.iter().map(|&c| i32::from(c)).sum::<i32>() % 2 == 0)
        );
        let shell_10 = cb.iter().filter(|p| norm_sq(p) == 10).count();
        assert_eq!(shell_10, 87);
        assert_eq!(d4_codebook_sha256(), PY_CODEBOOK_SHA256);
    }

    #[test]
    fn d4s4_cuda_codebook_literal_matches_generator() {
        let begin = CUDA_SOURCE
            .find("// BEGIN D4_CODEBOOK")
            .expect("BEGIN marker");
        let end = CUDA_SOURCE.find("// END D4_CODEBOOK").expect("END marker");
        let body = &CUDA_SOURCE[begin..end];
        let body = &body[body.find("= {").expect("initializer") + 3..];
        let numbers: Vec<i8> = body
            .split(|c: char| !(c == '-' || c.is_ascii_digit()))
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().expect("codebook literal is an i8"))
            .collect();
        let expected: Vec<i8> = d4_codebook().iter().flatten().copied().collect();
        assert_eq!(numbers, expected);
        assert!(CUDA_SOURCE.contains(&format!("void {D4S4_GATHER_KERNEL}(")));
        assert!(CUDA_SOURCE.contains(&format!(
            "#define D4S4_WARPS_PER_BLOCK {D4S4_WARPS_PER_BLOCK}"
        )));
    }

    #[test]
    fn d4s4_and_nvfp4_decode_match_python_golden_bits() {
        for (mode, rotation, expected) in PY_GOLDEN {
            let table = golden_table(mode, rotation);
            let mut out = vec![bf16::ZERO; 3 * table.width()];
            table.gather_bf16(&[0, 1, 2], &mut out).expect("gather");
            assert_eq!(
                sha256_hex(&bf16_bytes(&out)),
                expected,
                "{mode:?} {rotation:?}"
            );
        }
    }

    #[test]
    fn d4s4_e4m3_decode_is_exact() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
        assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6));
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7e), 448.0);
        assert_eq!(e4m3_to_f32(0xb8), -1.0);
        assert!(e4m3_to_f32(0x7f).is_nan());
        let positive: Vec<f32> = (0u8..=126).map(e4m3_to_f32).collect();
        assert!(positive.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn d4s4_hadamard_is_an_orthonormal_involution() {
        let mut x = [0f32; HADAMARD_BLOCK];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 7919) % 97) as f32 - 48.0;
        }
        let original = x;
        fwht64(&mut x);
        fwht64(&mut x);
        for (a, b) in x.iter().zip(&original) {
            assert_eq!(*a * HADAMARD_NORM * HADAMARD_NORM, *b);
        }
    }

    /// Emulates the CUDA warp butterfly (lane l holds elements 2l and 2l + 1).
    fn warp_fwht(coords: &[i32; HADAMARD_BLOCK]) -> [i32; HADAMARD_BLOCK] {
        let mut lanes: Vec<[i32; 2]> = (0..32)
            .map(|l| {
                let (a, b) = (coords[2 * l], coords[2 * l + 1]);
                [a + b, a - b]
            })
            .collect();
        let mut mask = 1;
        while mask < 32 {
            let prev = lanes.clone();
            for (l, lane) in lanes.iter_mut().enumerate() {
                let other = prev[l ^ mask];
                for j in 0..2 {
                    lane[j] = if l & mask != 0 {
                        other[j] - lane[j]
                    } else {
                        lane[j] + other[j]
                    };
                }
            }
            mask <<= 1;
        }
        let mut out = [0i32; HADAMARD_BLOCK];
        for (l, lane) in lanes.iter().enumerate() {
            out[2 * l] = lane[0];
            out[2 * l + 1] = lane[1];
        }
        out
    }

    #[test]
    fn d4s4_cuda_warp_butterfly_matches_reference_fwht() {
        let cb = d4_codebook();
        for seed in 0..32usize {
            let mut coords = [0i32; HADAMARD_BLOCK];
            for (v, chunk) in coords.chunks_exact_mut(D4_DIM).enumerate() {
                let code = (v * 97 + seed * 31 + 7) % D4_CODEBOOK_ENTRIES;
                for (d, &c) in chunk.iter_mut().zip(&cb[code]) {
                    *d = i32::from(c);
                }
            }
            let mut reference = coords;
            fwht64(&mut reference);
            assert_eq!(warp_fwht(&coords), reference, "seed {seed}");
        }
    }

    fn manifest_json(sha: &str, global: f32, codebook_sha: &str) -> String {
        format!(
            r#"{{
  "format": "qwen4-ple-d4s4-v1",
  "mode": "d4s4",
  "hadamard": 64,
  "group_size": 64,
  "codebook": {{"lattice": "D4", "entries": 256, "sha256": "{codebook_sha}"}},
  "stats": {{"bits_per_weight": 2.125}},
  "tensors": [{{
    "source_name": "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight",
    "shard": 0,
    "file": "ple-d4s4-0000.safetensors",
    "rows": 3,
    "width": 160,
    "padded_width": 192,
    "global_scale": {global_f64},
    "source_dtype": "F8_E4M3",
    "bytes": BYTES,
    "sha256": "{sha}"
  }}]
}}"#,
            // The f64 rendering of an f32 parses back to the identical f32.
            global_f64 = f64::from(global),
        )
    }

    fn safetensors_bytes(table: &PleD4s4Table) -> Vec<u8> {
        let codes = table.codes().len();
        let scales = table.scales().len();
        let header = format!(
            r#"{{"__metadata__":{{"format":"qwen4-ple-d4s4-v1"}},"codes":{{"dtype":"U8","shape":[{rows},{cs}],"data_offsets":[0,{codes}]}},"scales":{{"dtype":"F8_E4M3","shape":[{rows},{ss}],"data_offsets":[{codes},{se}]}},"global_scale":{{"dtype":"F32","shape":[1],"data_offsets":[{se},{ge}]}}}}"#,
            rows = table.rows(),
            cs = codes / table.rows(),
            ss = scales / table.rows(),
            se = codes + scales,
            ge = codes + scales + 4,
        );
        let mut header = header.into_bytes();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header);
        out.extend_from_slice(table.codes());
        out.extend_from_slice(table.scales());
        out.extend_from_slice(&table.global_scale().to_le_bytes());
        out
    }

    #[test]
    fn d4s4_manifest_and_shard_roundtrip_from_disk() {
        let table = golden_table(PleQuantMode::D4s4, PleRotation::Hadamard64);
        let shard = safetensors_bytes(&table);
        let json = manifest_json(
            &sha256_hex(&shard),
            table.global_scale(),
            &d4_codebook_sha256(),
        )
        .replace("BYTES", &shard.len().to_string());

        let dir = std::env::temp_dir().join(format!("d4s4-roundtrip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(dir.join(MANIFEST_FILE), &json).expect("write manifest");
        std::fs::write(dir.join("ple-d4s4-0000.safetensors"), &shard).expect("write shard");

        let (manifest, manifest_dir) = PleD4s4Manifest::load(&dir).expect("load manifest");
        assert_eq!(manifest.mode(), PleQuantMode::D4s4);
        assert_eq!(manifest.rotation(), PleRotation::Hadamard64);
        assert_eq!(manifest.resident_bytes(), table.resident_bytes() as u64);
        let loaded = PleD4s4Table::load(&manifest_dir, &manifest, &manifest.tensors()[0])
            .expect("load shard");
        assert_eq!(loaded, table);
        assert_eq!(loaded.d4s4_launch_dims(5), ([5, 1, 1], [128, 1, 1]));

        std::fs::write(
            dir.join("ple-d4s4-0000.safetensors"),
            &shard[..shard.len() - 1],
        )
        .expect("truncate shard");
        assert!(PleD4s4Table::load(&manifest_dir, &manifest, &manifest.tensors()[0]).is_err());
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn d4s4_manifest_rejects_inconsistent_inputs() {
        let sha = "0".repeat(64);
        let good = manifest_json(&sha, 0.5, &d4_codebook_sha256()).replace("BYTES", "1");
        PleD4s4Manifest::from_json(&good).expect("baseline manifest is valid");

        let cases = [
            manifest_json(&sha, 0.5, &"f".repeat(64)).replace("BYTES", "1"),
            good.replace("\"hadamard\": 64", "\"hadamard\": 32"),
            good.replace("\"padded_width\": 192", "\"padded_width\": 160"),
            good.replace("ple-d4s4-0000.safetensors", "../escape.safetensors"),
            good.replace("\"group_size\": 64", "\"group_size\": 16"),
            good.replace("\"mode\": \"d4s4\"", "\"mode\": \"nvfp4\""),
        ];
        for bad in cases {
            assert!(PleD4s4Manifest::from_json(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn d4s4_rejects_out_of_range_rows_and_short_buffers() {
        let table = golden_table(PleQuantMode::D4s4, PleRotation::None);
        let mut out = vec![bf16::ZERO; table.width()];
        assert!(table.gather_bf16(&[3], &mut out).is_err());
        assert!(table.gather_bf16(&[0, 1], &mut out).is_err());
        assert!(
            PleD4s4Table::from_parts(
                PleQuantMode::D4s4,
                PleRotation::None,
                160,
                1.0,
                vec![0; 48],
                vec![0; 2]
            )
            .is_err()
        );
    }

    #[test]
    fn d4s4_bits_per_weight_is_2_125_for_qwen4_rows() {
        let mode = PleQuantMode::D4s4;
        let width = 128;
        let padded = mode.padded_width(width, PleRotation::Hadamard64);
        let bytes_per_row = padded / mode.cols_per_code_byte() + padded / mode.group_size();
        assert_eq!(bytes_per_row * 8 * 1000 / width, 2125);
        let nvfp4 = PleQuantMode::Nvfp4;
        let padded = nvfp4.padded_width(width, PleRotation::None);
        let bytes_per_row = padded / nvfp4.cols_per_code_byte() + padded / nvfp4.group_size();
        assert_eq!(bytes_per_row * 8 * 1000 / width, 4500);
    }
}
