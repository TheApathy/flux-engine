// SPDX-License-Identifier: AGPL-3.0-only

//! Clean-room `SphereIndex` (`136 B/blk` at `D = 256`), Partial-RoPE Shrunk-Box
//! (`Quest-alpha`), zero-copy sparse decode block-table builder, and `128`-token
//! mean-query block-sparse prefill planner and CUDA dispatchers.
//!
//! CUDA entrypoints live in `kernels/gb10/common/sphere_index_sparse_sm120.cu`
//! (auto-discovered by `atlas-kernels` under module `"sphere_index_sparse_sm120"`):
//! - `sphere_index_build_bf16_sm120`
//! - `sphere_index_update_paged_k_sm120`
//! - `sphere_index_mean_pool_q_tiles_sm120`
//! - `sphere_index_score_blocks_sm120`
//! - `sphere_index_select_block_table_sm120`
//! - `quest_alpha_score_bf16_sm120`
//!
//! Opt-in runtime gates (strict fail-closed, default `"0"` OFF):
//! - `ATLAS_SPHERE_SPARSE_ATTN` (`"0"` / `"1"`)
//! - `ATLAS_SPHERE_SPARSE_PREFILL` (`"0"` / `"1"`)
//! - `ATLAS_SPHERE_RESIDENT_TOKENS` (`2048` default when `< 24` full-attn layers,
//!   `4096` default when `>= 24` full-attn layers)

use std::ffi::OsStr;
use std::fmt;
use std::sync::Once;

use anyhow::{Context, Result, ensure};
use half::f16;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};
use spark_runtime::kv_cache::KvCacheDtype;

/// Auto-discovered `atlas-kernels` module name for
/// `kernels/gb10/common/sphere_index_sparse_sm120.cu`.
pub const SPHERE_INDEX_MODULE: &str = "sphere_index_sparse_sm120";

/// Environment variable opting into `SphereIndex` zero-copy sparse decode attention.
pub const SPHERE_SPARSE_ATTN_ENV: &str = "ATLAS_SPHERE_SPARSE_ATTN";

/// Environment variable opting into `128`-token mean-query block-sparse prefill.
pub const SPHERE_SPARSE_PREFILL_ENV: &str = "ATLAS_SPHERE_SPARSE_PREFILL";

/// Environment variable overriding the active KV token budget `W`.
pub const SPHERE_RESIDENT_TOKENS_ENV: &str = "ATLAS_SPHERE_RESIDENT_TOKENS";

/// Tokens per paged KV block summarized by one `SphereIndex` entry (`B = 16`).
pub const SPHERE_BLOCK_SIZE: u32 = 16;

/// Contiguous lane width of each orthonormal randomized Walsh-Hadamard block (`R_32`).
pub const SPHERE_WHT_LANES: usize = 32;

/// Minimum supported head dimension (`D >= 32`, divisible by `32`).
pub const SPHERE_MIN_HEAD_DIM: usize = 32;

/// Maximum supported head dimension (`D <= 512`, divisible by `32`).
pub const SPHERE_MAX_HEAD_DIM: usize = 512;

/// Fixed `8`-byte header size (`[f32 scale (4B) | f16 r_rope (2B) | f16 r_nope (2B)]`).
pub const SPHERE_HEADER_BYTES: usize = 8;

/// Deterministic SplitMix64 base seed for `R_32` Rademacher signs (`seed ^ chunk_idx`).
pub const SPHERE_SPLITMIX64_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Normalization factor `1 / sqrt(32)` for 5-stage Sylvester Walsh-Hadamard butterflies.
pub const SPHERE_INV_SQRT32: f32 = 0.176_776_69;

/// Default tail-radius weight `beta` in `SphereIndex` Cauchy-Schwarz block scoring.
pub const SPHERE_DEFAULT_BETA: f32 = 0.10;

/// Default number of initial sink blocks unconditionally retained (`4 * 16 = 64` tokens).
pub const SPHERE_DEFAULT_SINK_BLOCKS: u32 = 4;

/// Default number of trailing local blocks unconditionally retained (`16 * 16 = 256` tokens).
pub const SPHERE_DEFAULT_LOCAL_BLOCKS: u32 = 16;

/// Query tile token length pooled into `q_bar` for block-sparse prefill (`128` tokens).
pub const SPHERE_PREFILL_TILE_TOKENS: u32 = 128;

/// Number of initial full-attention layers kept dense during prefill (`layers 0, 1`).
pub const SPHERE_PREFILL_DENSE_INITIAL_LAYERS: usize = 2;

/// Full-attention layer count threshold separating hybrid (`< 24`) vs pure (`>= 24`) models.
pub const SPHERE_HYBRID_LAYER_THRESHOLD: usize = 24;

/// Default resident KV token budget `W` for hybrid models (`< 24` full-attention layers).
pub const SPHERE_DEFAULT_RESIDENT_TOKENS_HYBRID: u32 = 2048;

/// Default resident KV token budget `W` for pure full-attention models (`>= 24` layers).
pub const SPHERE_DEFAULT_RESIDENT_TOKENS_DENSE: u32 = 4096;

/// Minimum allowed explicit `ATLAS_SPHERE_RESIDENT_TOKENS` override (`4` blocks = `64` tokens).
pub const SPHERE_MIN_RESIDENT_TOKENS: u32 = 64;

/// Maximum allowed explicit `ATLAS_SPHERE_RESIDENT_TOKENS` override (`262,144` tokens).
pub const SPHERE_MAX_RESIDENT_TOKENS: u32 = 262_144;

/// Head-dimension threshold at which `Quest-alpha` switches from `0.50` to `0.25`.
pub const QUEST_ALPHA_WIDE_HEAD_DIM: usize = 256;

/// Dimension-aware `Quest-alpha` shrinkage factor for `D >= 256` (e.g. `Qwen3.8-27B`, `Gemma-4`).
pub const QUEST_ALPHA_DEFAULT_WIDE: f32 = 0.25;

/// Dimension-aware `Quest-alpha` shrinkage factor for `D < 256` (e.g. `Qwen3` `D = 128`).
pub const QUEST_ALPHA_DEFAULT_NARROW: f32 = 0.50;

/// Binary opt-in state parsed strictly from `"0"` / `"1"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SphereSparseToggle {
    /// Feature disabled (default when unset or `"0"`).
    #[default]
    Disabled,
    /// Feature enabled (`"1"`).
    Enabled,
}

impl SphereSparseToggle {
    /// Returns `true` iff this toggle is [`Self::Enabled`].
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }

    /// Parse an optional UTF-8 token strictly against `{"0", "1"}`.
    ///
    /// # Errors
    /// Returns [`SphereSparseConfigError::InvalidBinaryFlag`] on any other token.
    pub fn parse_optional(
        env_name: &'static str,
        raw: Option<&str>,
    ) -> std::result::Result<Self, SphereSparseConfigError> {
        match raw {
            None | Some("0") => Ok(Self::Disabled),
            Some("1") => Ok(Self::Enabled),
            Some(other) => Err(SphereSparseConfigError::InvalidBinaryFlag {
                name: env_name,
                got: other.to_owned(),
            }),
        }
    }

    /// Parse an optional OS string strictly against `{"0", "1"}`.
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or any value outside `{"0", "1"}`.
    pub fn parse_os(
        env_name: &'static str,
        raw: Option<&OsStr>,
    ) -> std::result::Result<Self, SphereSparseConfigError> {
        let Some(os) = raw else {
            return Ok(Self::Disabled);
        };
        let utf8 = os
            .to_str()
            .ok_or(SphereSparseConfigError::NonUtf8 { name: env_name })?;
        Self::parse_optional(env_name, Some(utf8))
    }
}

/// Error returned when validating `ATLAS_SPHERE_*` environment variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SphereSparseConfigError {
    /// Environment variable contained invalid UTF-8 bytes.
    NonUtf8 {
        /// Offending environment variable name.
        name: &'static str,
    },
    /// Binary gate variable was neither `"0"` nor `"1"`.
    InvalidBinaryFlag {
        /// Offending environment variable name.
        name: &'static str,
        /// Raw string value encountered.
        got: String,
    },
    /// `ATLAS_SPHERE_RESIDENT_TOKENS` was non-numeric, out of bounds, or not a multiple of `16`.
    InvalidResidentTokens {
        /// Raw string value encountered.
        got: String,
    },
}

impl fmt::Display for SphereSparseConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonUtf8 { name } => write!(f, "{name} must contain valid UTF-8"),
            Self::InvalidBinaryFlag { name, got } => {
                write!(f, "{name} must be strictly 0 or 1, got {got:?}")
            }
            Self::InvalidResidentTokens { got } => write!(
                f,
                "{SPHERE_RESIDENT_TOKENS_ENV} must be an integer in {SPHERE_MIN_RESIDENT_TOKENS}..={SPHERE_MAX_RESIDENT_TOKENS} divisible by {SPHERE_BLOCK_SIZE}, got {got:?}"
            ),
        }
    }
}

impl std::error::Error for SphereSparseConfigError {}

/// Compute the architecture-aware default resident token window `W`.
#[inline]
#[must_use]
pub const fn default_sphere_resident_tokens(num_full_attn_layers: usize) -> u32 {
    if num_full_attn_layers < SPHERE_HYBRID_LAYER_THRESHOLD {
        SPHERE_DEFAULT_RESIDENT_TOKENS_HYBRID
    } else {
        SPHERE_DEFAULT_RESIDENT_TOKENS_DENSE
    }
}

/// Count non-sliding full-attention layers on a [`atlas_core::config::ModelConfig`].
#[must_use]
pub fn effective_full_attention_layers(config: &atlas_core::config::ModelConfig) -> usize {
    if config.sliding_window > 0 && !config.kv_layer_dims.is_empty() {
        let max_hd = config
            .kv_layer_dims
            .iter()
            .map(|&(_, hd)| hd)
            .max()
            .unwrap_or(config.head_dim);
        if max_hd > 0 {
            let full_count = config
                .kv_layer_dims
                .iter()
                .filter(|&&(_, hd)| hd == max_hd)
                .count();
            if full_count > 0 && full_count < config.kv_layer_dims.len() {
                return full_count;
            }
        }
    }
    config.num_attention_layers()
}

/// Strictly parse `ATLAS_SPHERE_RESIDENT_TOKENS` with layer-count-aware fallback.
///
/// # Errors
/// Fails closed if `raw` is not pure ASCII digits or lies outside
/// `[SPHERE_MIN_RESIDENT_TOKENS, SPHERE_MAX_RESIDENT_TOKENS]` or is not divisible by `16`.
pub fn parse_sphere_resident_tokens(
    raw: Option<&str>,
    num_full_attn_layers: usize,
) -> std::result::Result<u32, SphereSparseConfigError> {
    let Some(token) = raw else {
        return Ok(default_sphere_resident_tokens(num_full_attn_layers));
    };
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SphereSparseConfigError::InvalidResidentTokens {
            got: token.to_owned(),
        });
    }
    let parsed =
        token
            .parse::<u32>()
            .map_err(|_| SphereSparseConfigError::InvalidResidentTokens {
                got: token.to_owned(),
            })?;
    if !(SPHERE_MIN_RESIDENT_TOKENS..=SPHERE_MAX_RESIDENT_TOKENS).contains(&parsed)
        || !parsed.is_multiple_of(SPHERE_BLOCK_SIZE)
    {
        return Err(SphereSparseConfigError::InvalidResidentTokens {
            got: token.to_owned(),
        });
    }
    Ok(parsed)
}

/// Validated runtime configuration resolved from `ATLAS_SPHERE_*` environment variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SphereSparseEnvConfig {
    /// Decode sparse-attention gate (`ATLAS_SPHERE_SPARSE_ATTN`).
    pub sparse_attn: SphereSparseToggle,
    /// `128`-token mean-query block-sparse prefill gate (`ATLAS_SPHERE_SPARSE_PREFILL`).
    pub sparse_prefill: SphereSparseToggle,
    /// Active resident KV token budget `W` (`ATLAS_SPHERE_RESIDENT_TOKENS`).
    pub resident_tokens: u32,
}

impl SphereSparseEnvConfig {
    /// Disabled configuration with architecture-aware default `resident_tokens`.
    #[inline]
    #[must_use]
    pub const fn disabled(num_full_attn_layers: usize) -> Self {
        Self {
            sparse_attn: SphereSparseToggle::Disabled,
            sparse_prefill: SphereSparseToggle::Disabled,
            resident_tokens: default_sphere_resident_tokens(num_full_attn_layers),
        }
    }

    /// Returns `true` when either sparse decode or sparse prefill is enabled.
    #[inline]
    #[must_use]
    pub const fn any_enabled(self) -> bool {
        self.sparse_attn.is_enabled() || self.sparse_prefill.is_enabled()
    }

    /// Bounded static block-table capacity `W / 16`.
    #[inline]
    #[must_use]
    pub const fn resident_cap_blocks(self) -> u32 {
        self.resident_tokens / SPHERE_BLOCK_SIZE
    }

    /// Parse all three `ATLAS_SPHERE_*` variables strictly from the process environment.
    ///
    /// # Errors
    /// Fails closed on any malformed or non-UTF-8 environment token.
    pub fn from_env(
        num_full_attn_layers: usize,
    ) -> std::result::Result<Self, SphereSparseConfigError> {
        let raw_attn = std::env::var_os("ATLAS_SPHERE_SPARSE_ATTN");
        let raw_prefill = std::env::var_os("ATLAS_SPHERE_SPARSE_PREFILL");
        let raw_resident = std::env::var_os("ATLAS_SPHERE_RESIDENT_TOKENS");
        Self::from_os_parts(
            raw_attn.as_deref(),
            raw_prefill.as_deref(),
            raw_resident.as_deref(),
            num_full_attn_layers,
        )
    }

    /// Parse from explicit OS string values (used by [`Self::from_env`] and unit tests).
    ///
    /// # Errors
    /// Fails closed on non-UTF-8 or out-of-contract values.
    pub fn from_os_parts(
        raw_attn: Option<&OsStr>,
        raw_prefill: Option<&OsStr>,
        raw_resident: Option<&OsStr>,
        num_full_attn_layers: usize,
    ) -> std::result::Result<Self, SphereSparseConfigError> {
        let sparse_attn = SphereSparseToggle::parse_os(SPHERE_SPARSE_ATTN_ENV, raw_attn)?;
        let sparse_prefill = SphereSparseToggle::parse_os(SPHERE_SPARSE_PREFILL_ENV, raw_prefill)?;
        let resident_utf8 = match raw_resident {
            None => None,
            Some(os) => Some(os.to_str().ok_or(SphereSparseConfigError::NonUtf8 {
                name: SPHERE_RESIDENT_TOKENS_ENV,
            })?),
        };
        let resident_tokens = parse_sphere_resident_tokens(resident_utf8, num_full_attn_layers)?;
        Ok(Self {
            sparse_attn,
            sparse_prefill,
            resident_tokens,
        })
    }

    /// Fail-closed helper that logs once and returns [`Self::disabled`] on invalid env input.
    #[must_use]
    pub fn from_env_fail_closed(num_full_attn_layers: usize) -> Self {
        match Self::from_env(num_full_attn_layers) {
            Ok(cfg) => cfg,
            Err(err) => {
                static WARNED: Once = Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        error = %err,
                        "invalid ATLAS_SPHERE_* configuration — failing closed to Disabled"
                    );
                });
                Self::disabled(num_full_attn_layers)
            }
        }
    }
}

/// Dimension-aware default shrinkage `alpha` for Partial-RoPE `Quest-alpha` scoring.
#[inline]
#[must_use]
pub const fn default_quest_alpha(head_dim: usize) -> f32 {
    if head_dim >= QUEST_ALPHA_WIDE_HEAD_DIM {
        QUEST_ALPHA_DEFAULT_WIDE
    } else {
        QUEST_ALPHA_DEFAULT_NARROW
    }
}

/// Validate `(head_dim, d_rope)` against the `SphereIndex` specification.
///
/// # Errors
/// Fails if `head_dim` is outside `32..=512`, not divisible by `32`, or if
/// `d_rope > head_dim` or `d_rope` is odd.
pub fn validate_sphere_head_dims(head_dim: usize, d_rope: usize) -> Result<()> {
    ensure!(
        (SPHERE_MIN_HEAD_DIM..=SPHERE_MAX_HEAD_DIM).contains(&head_dim)
            && head_dim.is_multiple_of(SPHERE_WHT_LANES),
        "sphere_index: head_dim={head_dim} must lie in {SPHERE_MIN_HEAD_DIM}..={SPHERE_MAX_HEAD_DIM} and be divisible by {SPHERE_WHT_LANES}"
    );
    ensure!(
        d_rope <= head_dim && d_rope.is_multiple_of(2),
        "sphere_index: d_rope={d_rope} must be even and <= head_dim={head_dim}"
    );
    Ok(())
}

/// Compute exact `SphereIndex` byte size (`8 + D / 2`) per `(block, kv_head)`.
///
/// Yields `72 B` at `D = 128`, `136 B` at `D = 256`, and `264 B` at `D = 512`.
///
/// # Errors
/// Fails if `head_dim` is outside `32..=512` or not divisible by `32`.
pub fn sphere_summary_bytes(head_dim: usize) -> Result<usize> {
    validate_sphere_head_dims(head_dim, 0)?;
    Ok(SPHERE_HEADER_BYTES + (head_dim / 2))
}

/// Deterministic 32-lane Rademacher sign bitmask from SplitMix64 (`seed ^ chunk_idx`).
///
/// Bit `lane` (`0..32`) equal to `1` denotes `-1.0`; `0` denotes `+1.0`.
#[inline]
#[must_use]
pub const fn sphere_splitmix64_signs(chunk_idx: u32) -> u32 {
    let mut z = SPHERE_SPLITMIX64_SEED ^ (chunk_idx as u64);
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z = z ^ (z >> 31);
    (z & 0xffff_ffff) as u32
}

/// Apply the pure-register Block-32 orthonormal randomized Walsh-Hadamard transform `R_32`
/// in place over `vec` (`D >= 32`, `D % 32 == 0`).
///
/// # Errors
/// Fails if `vec.len()` is outside `32..=512` or not divisible by `32`.
pub fn apply_block32_r32_in_place(vec: &mut [f32]) -> Result<()> {
    validate_sphere_head_dims(vec.len(), 0)?;
    for (chunk_idx, chunk) in vec.chunks_exact_mut(SPHERE_WHT_LANES).enumerate() {
        let signs = sphere_splitmix64_signs(chunk_idx as u32);
        for (lane, elem) in chunk.iter_mut().enumerate() {
            let v = if elem.is_finite() { *elem } else { 0.0 };
            *elem = if ((signs >> lane) & 1) != 0 { -v } else { v };
        }
        for step in 0..5u32 {
            let mask = 1usize << step;
            let prev = <[f32; SPHERE_WHT_LANES]>::try_from(&*chunk)
                .expect("chunks_exact_mut guarantees 32 lanes");
            for lane in 0..SPHERE_WHT_LANES {
                let partner = prev[lane ^ mask];
                chunk[lane] = if (lane & mask) == 0 {
                    prev[lane] + partner
                } else {
                    partner - prev[lane]
                };
            }
        }
        for elem in chunk.iter_mut() {
            *elem *= SPHERE_INV_SQRT32;
        }
    }
    Ok(())
}

#[inline]
#[must_use]
fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Packed `SphereIndex` summary (`8 + D / 2` bytes, `8`-byte aligned) for one `(block, kv_head)`.
#[derive(Clone, Debug, PartialEq)]
pub struct SphereBlockSummary {
    /// Dequantization scale `amax / 7.0` (`FP32`, bytes `0..4`).
    pub scale: f32,
    /// IEEE-754 `FP16` bit pattern of rotary-subspace bounding sphere radius `r_rope` (bytes `4..6`).
    pub r_rope_bits: u16,
    /// IEEE-754 `FP16` bit pattern of non-rotary subspace bounding sphere radius `r_nope` (bytes `6..8`).
    pub r_nope_bits: u16,
    /// Packed signed 4-bit `R_32(mu)` codes (`[-7, 7]`, 2 codes per byte, `D / 2` bytes).
    pub packed_i4: Vec<u8>,
}

impl SphereBlockSummary {
    /// Head dimension `D` encoded by this summary (`2 * packed_i4.len()`).
    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.packed_i4.len() * 2
    }

    /// Exact serialized byte length (`8 + D / 2`).
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        SPHERE_HEADER_BYTES + self.packed_i4.len()
    }

    /// Decoded `FP32` rotary subspace radius `r_rope`.
    #[inline]
    #[must_use]
    pub fn r_rope(&self) -> f32 {
        f16::from_bits(self.r_rope_bits).to_f32()
    }

    /// Decoded `FP32` non-rotary subspace radius `r_nope`.
    #[inline]
    #[must_use]
    pub fn r_nope(&self) -> f32 {
        f16::from_bits(self.r_nope_bits).to_f32()
    }

    /// Summarize `n_valid` (`1..=16`) key vectors `keys[0 .. n_valid * head_dim]`.
    ///
    /// # Errors
    /// Fails if dimensions are invalid, `n_valid` is outside `1..=16`, or `keys` is too short.
    pub fn from_keys(keys: &[f32], n_valid: usize, head_dim: usize, d_rope: usize) -> Result<Self> {
        validate_sphere_head_dims(head_dim, d_rope)?;
        ensure!(
            (1..=SPHERE_BLOCK_SIZE as usize).contains(&n_valid),
            "sphere_index: n_valid={n_valid} must lie in 1..={SPHERE_BLOCK_SIZE}"
        );
        let needed = n_valid
            .checked_mul(head_dim)
            .context("sphere_index: key element count overflow")?;
        ensure!(
            keys.len() >= needed,
            "sphere_index: keys len {} < needed {needed}",
            keys.len()
        );

        let inv_n = 1.0f32 / (n_valid as f32);
        let mut mu = vec![0.0f32; head_dim];
        for tok in 0..n_valid {
            let row = &keys[tok * head_dim..(tok + 1) * head_dim];
            for (m, &kv) in mu.iter_mut().zip(row.iter()) {
                *m += sanitize_f32(kv);
            }
        }
        for m in &mut mu {
            *m *= inv_n;
        }

        let mut max_rope_sq = 0.0f32;
        let mut max_nope_sq = 0.0f32;
        for tok in 0..n_valid {
            let row = &keys[tok * head_dim..(tok + 1) * head_dim];
            let mut rope_sq = 0.0f32;
            let mut nope_sq = 0.0f32;
            for d in 0..d_rope {
                let diff = sanitize_f32(row[d]) - mu[d];
                rope_sq += diff * diff;
            }
            for d in d_rope..head_dim {
                let diff = sanitize_f32(row[d]) - mu[d];
                nope_sq += diff * diff;
            }
            max_rope_sq = max_rope_sq.max(rope_sq);
            max_nope_sq = max_nope_sq.max(nope_sq);
        }
        let r_rope_bits = f16::from_f32(max_rope_sq.max(0.0).sqrt()).to_bits();
        let r_nope_bits = f16::from_f32(max_nope_sq.max(0.0).sqrt()).to_bits();

        apply_block32_r32_in_place(&mut mu)?;
        let mut amax = 0.0f32;
        for &u in &mu {
            if u.is_finite() {
                amax = amax.max(u.abs());
            }
        }
        let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };

        let mut packed_i4 = vec![0u8; head_dim / 2];
        if scale > 0.0 {
            for (pair_idx, dst_byte) in packed_i4.iter_mut().enumerate() {
                let q0 = (mu[2 * pair_idx] / scale)
                    .round_ties_even()
                    .clamp(-7.0, 7.0) as i8;
                let q1 = (mu[2 * pair_idx + 1] / scale)
                    .round_ties_even()
                    .clamp(-7.0, 7.0) as i8;
                let lo = (q0 as u8) & 0x0F;
                let hi = ((q1 as u8) & 0x0F) << 4;
                *dst_byte = lo | hi;
            }
        }

        Ok(Self {
            scale,
            r_rope_bits,
            r_nope_bits,
            packed_i4,
        })
    }

    /// Encode into `dst` with exact layout `[f32 scale | f16 r_rope | f16 r_nope | u8 packed_i4[D/2]]`.
    ///
    /// # Errors
    /// Fails if `dst.len() < self.byte_len()`.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<()> {
        let len = self.byte_len();
        ensure!(
            dst.len() >= len,
            "sphere_index: dst len {} < summary byte_len {len}",
            dst.len()
        );
        dst[0..4].copy_from_slice(&self.scale.to_le_bytes());
        dst[4..6].copy_from_slice(&self.r_rope_bits.to_le_bytes());
        dst[6..8].copy_from_slice(&self.r_nope_bits.to_le_bytes());
        dst[8..len].copy_from_slice(&self.packed_i4);
        Ok(())
    }

    /// Serialize this summary into a newly allocated `8 + D / 2` byte vector.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.byte_len()];
        self.encode_into(&mut out)
            .expect("exact byte_len buffer cannot fail encode_into");
        out
    }

    /// Decode a `SphereBlockSummary` from `8 + D / 2` raw little-endian bytes.
    ///
    /// # Errors
    /// Fails if `head_dim` is invalid or `bytes.len() != 8 + head_dim / 2`.
    pub fn from_bytes(bytes: &[u8], head_dim: usize) -> Result<Self> {
        let expected = sphere_summary_bytes(head_dim)?;
        ensure!(
            bytes.len() == expected,
            "sphere_index: expected {expected} summary bytes for D={head_dim}, got {}",
            bytes.len()
        );
        let scale = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let r_rope_bits = u16::from_le_bytes([bytes[4], bytes[5]]);
        let r_nope_bits = u16::from_le_bytes([bytes[6], bytes[7]]);
        let packed_i4 = bytes[8..expected].to_vec();
        Ok(Self {
            scale,
            r_rope_bits,
            r_nope_bits,
            packed_i4,
        })
    }

    /// Unpack and dequantize the rotated centroid `dequant(mu_b)` (`D` floats) into `out`.
    ///
    /// # Panics
    /// Panics if `out.len() != self.head_dim()`.
    pub fn dequant_rotated_centroid_into(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.head_dim(),
            "dequant output len {} != head_dim {}",
            out.len(),
            self.head_dim()
        );
        for (pair_idx, &byte_val) in self.packed_i4.iter().enumerate() {
            let q0 = ((byte_val << 4) as i8) >> 4;
            let q1 = (byte_val as i8) >> 4;
            out[2 * pair_idx] = (q0 as f32) * self.scale;
            out[2 * pair_idx + 1] = (q1 as f32) * self.scale;
        }
    }
}

/// Score one `(block, kv_head)` `SphereBlockSummary` against all `gqa_ratio` query heads
/// in GQA group `G(h_kv)`:
/// `score(b) = sum_{g in G(h_kv)} [ (Rq_g . dequant(mu_b)) + beta * (||q_{g,rope}||_2 * r_rope + ||q_{g,nope}||_2 * r_nope) ]`.
///
/// # Errors
/// Fails if dimensions are invalid or `queries.len() < gqa_ratio * head_dim`.
pub fn score_sphere_gqa_group(
    queries: &[f32],
    gqa_ratio: usize,
    head_dim: usize,
    d_rope: usize,
    summary: &SphereBlockSummary,
    beta: f32,
) -> Result<f32> {
    validate_sphere_head_dims(head_dim, d_rope)?;
    ensure!(gqa_ratio > 0, "sphere_index: gqa_ratio must be > 0");
    ensure!(
        summary.head_dim() == head_dim,
        "sphere_index: summary head_dim {} != {head_dim}",
        summary.head_dim()
    );
    let needed = gqa_ratio
        .checked_mul(head_dim)
        .context("sphere_index: query group len overflow")?;
    ensure!(
        queries.len() >= needed,
        "sphere_index: queries len {} < needed {needed}",
        queries.len()
    );

    let mut dequant_u = vec![0.0f32; head_dim];
    summary.dequant_rotated_centroid_into(&mut dequant_u);
    let r_rope = summary.r_rope();
    let r_nope = summary.r_nope();

    let mut total_score = 0.0f32;
    let mut rq = vec![0.0f32; head_dim];
    for g in 0..gqa_ratio {
        let q_g = &queries[g * head_dim..(g + 1) * head_dim];
        let mut rope_sq = 0.0f32;
        let mut nope_sq = 0.0f32;
        for d in 0..d_rope {
            let v = sanitize_f32(q_g[d]);
            rope_sq += v * v;
            rq[d] = v;
        }
        for d in d_rope..head_dim {
            let v = sanitize_f32(q_g[d]);
            nope_sq += v * v;
            rq[d] = v;
        }
        apply_block32_r32_in_place(&mut rq)?;
        let mean_dot: f32 = rq.iter().zip(dequant_u.iter()).map(|(a, b)| a * b).sum();
        let q_rope_norm = rope_sq.max(0.0).sqrt();
        let q_nope_norm = nope_sq.max(0.0).sqrt();
        total_score += mean_dot + beta * (q_rope_norm * r_rope + q_nope_norm * r_nope);
    }
    Ok(total_score)
}

/// Companion Partial-RoPE Shrunk-Box (`Quest-alpha`) per-`(block, kv_head)` bounding-box summary.
#[derive(Clone, Debug, PartialEq)]
pub struct QuestAlphaBlockSummary {
    /// Per-coordinate midpoint `0.5 * (k_max + k_min)`.
    pub k_mid: Vec<f32>,
    /// Per-coordinate half-width `0.5 * (k_max - k_min) >= 0`.
    pub k_rad: Vec<f32>,
}

impl QuestAlphaBlockSummary {
    /// Head dimension `D` stored by this bounding-box summary.
    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.k_mid.len()
    }

    /// Build midpoint + radius vectors over `n_valid` (`1..=16`) key rows `keys[0 .. n_valid * head_dim]`.
    ///
    /// # Errors
    /// Fails if `head_dim` is invalid, `n_valid` is outside `1..=16`, or `keys` is too short.
    pub fn from_keys(keys: &[f32], n_valid: usize, head_dim: usize) -> Result<Self> {
        validate_sphere_head_dims(head_dim, 0)?;
        ensure!(
            (1..=SPHERE_BLOCK_SIZE as usize).contains(&n_valid),
            "quest_alpha: n_valid={n_valid} must lie in 1..={SPHERE_BLOCK_SIZE}"
        );
        let needed = n_valid
            .checked_mul(head_dim)
            .context("quest_alpha: key element count overflow")?;
        ensure!(
            keys.len() >= needed,
            "quest_alpha: keys len {} < needed {needed}",
            keys.len()
        );

        let mut k_min = vec![f32::INFINITY; head_dim];
        let mut k_max = vec![f32::NEG_INFINITY; head_dim];
        for tok in 0..n_valid {
            let row = &keys[tok * head_dim..(tok + 1) * head_dim];
            for d in 0..head_dim {
                let v = sanitize_f32(row[d]);
                k_min[d] = k_min[d].min(v);
                k_max[d] = k_max[d].max(v);
            }
        }
        let mut k_mid = vec![0.0f32; head_dim];
        let mut k_rad = vec![0.0f32; head_dim];
        for d in 0..head_dim {
            k_mid[d] = 0.5 * (k_max[d] + k_min[d]);
            k_rad[d] = 0.5 * (k_max[d] - k_min[d]);
        }
        Ok(Self { k_mid, k_rad })
    }
}

/// Score one `(block, kv_head)` [`QuestAlphaBlockSummary`] against `gqa_ratio` query heads:
/// `score_alpha(b) = sum_{g in G(h_kv)} [ q_g . k_mid(b) + alpha * |q_g| . k_rad(b) ]`.
///
/// # Errors
/// Fails if dimensions mismatch or `queries` has fewer than `gqa_ratio * head_dim` elements.
pub fn score_quest_alpha_gqa_group(
    queries: &[f32],
    gqa_ratio: usize,
    head_dim: usize,
    summary: &QuestAlphaBlockSummary,
    alpha: f32,
) -> Result<f32> {
    validate_sphere_head_dims(head_dim, 0)?;
    ensure!(gqa_ratio > 0, "quest_alpha: gqa_ratio must be > 0");
    ensure!(
        summary.head_dim() == head_dim,
        "quest_alpha: summary head_dim {} != {head_dim}",
        summary.head_dim()
    );
    let needed = gqa_ratio
        .checked_mul(head_dim)
        .context("quest_alpha: query group len overflow")?;
    ensure!(
        queries.len() >= needed,
        "quest_alpha: queries len {} < needed {needed}",
        queries.len()
    );

    let mut total = 0.0f32;
    for g in 0..gqa_ratio {
        let q_g = &queries[g * head_dim..(g + 1) * head_dim];
        let mut dot_mid = 0.0f32;
        let mut dot_rad = 0.0f32;
        for d in 0..head_dim {
            let qv = sanitize_f32(q_g[d]);
            dot_mid += qv * summary.k_mid[d];
            dot_rad += qv.abs() * summary.k_rad[d];
        }
        total += dot_mid + alpha * dot_rad;
    }
    Ok(total)
}

/// Reduction mode across KV heads when building a unified per-sequence `sparse_block_table`
/// for Flux's unmodified `paged_decode_attn_*` and `prefill_attention_paged_*` kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvHeadAggregation {
    /// Sum GQA group scores across `h_kv in 0..num_kv_heads` (`kv_agg_mode = 0`).
    #[default]
    Sum,
    /// Take maximum GQA group score across `h_kv in 0..num_kv_heads` (`kv_agg_mode = 1`).
    Max,
}

impl KvHeadAggregation {
    /// Numeric ABI code passed to CUDA kernels (`0` = Sum, `1` = Max).
    #[inline]
    #[must_use]
    pub const fn as_cuda_code(self) -> u32 {
        match self {
            Self::Sum => 0,
            Self::Max => 1,
        }
    }
}

/// Apply 1-hop **non-cascading** successor co-fetch on middle blocks `[m_start .. m_end)`:
/// `eff_score[b] = max(score[b], nextafter(score[b - 1], -inf))` for `b > m_start`.
#[must_use]
pub fn apply_one_hop_successor_cofetch(
    raw_scores: &[f32],
    m_start: usize,
    m_end: usize,
) -> Vec<f32> {
    if m_end <= m_start || m_start >= raw_scores.len() {
        return Vec::new();
    }
    let end = m_end.min(raw_scores.len());
    let mut out = Vec::with_capacity(end - m_start);
    for b in m_start..end {
        let cur = if raw_scores[b].is_nan() {
            f32::NEG_INFINITY
        } else {
            raw_scores[b]
        };
        let eff = if b > m_start {
            let prev = if raw_scores[b - 1].is_nan() {
                f32::NEG_INFINITY
            } else {
                raw_scores[b - 1]
            };
            cur.max(prev.next_down())
        } else {
            cur
        };
        out.push(eff);
    }
    out
}

#[inline]
#[must_use]
fn float_to_ord_u32(mut x: f32) -> u32 {
    if x.is_nan() {
        x = f32::NEG_INFINITY;
    } else if x == 0.0 {
        x = 0.0;
    }
    let bits = x.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Configuration parameters for `SphereIndex` sparse block-table selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseDecodePlanConfig {
    /// Active resident KV token window `W` (`cap_blocks = W / 16`).
    pub resident_tokens: u32,
    /// Initial attention sink blocks unconditionally retained (default `4` = `64` tokens).
    pub sink_blocks: u32,
    /// Trailing local window blocks unconditionally retained (default `16` = `256` tokens).
    pub local_blocks: u32,
    /// Subspace sphere-radius weight `beta` (default `0.10`).
    pub beta: f32,
    /// Multi-KV-head score reduction mode for sequence-unified block tables.
    pub agg: KvHeadAggregation,
}

impl Default for SparseDecodePlanConfig {
    fn default() -> Self {
        Self {
            resident_tokens: SPHERE_DEFAULT_RESIDENT_TOKENS_HYBRID,
            sink_blocks: SPHERE_DEFAULT_SINK_BLOCKS,
            local_blocks: SPHERE_DEFAULT_LOCAL_BLOCKS,
            beta: SPHERE_DEFAULT_BETA,
            agg: KvHeadAggregation::Sum,
        }
    }
}

impl SparseDecodePlanConfig {
    /// Construct a default config with explicit `resident_tokens`.
    #[inline]
    #[must_use]
    pub fn with_resident_tokens(resident_tokens: u32) -> Self {
        Self {
            resident_tokens,
            ..Self::default()
        }
    }

    /// Bounded static block-table capacity `W / 16`.
    #[inline]
    #[must_use]
    pub const fn cap_blocks(&self) -> u32 {
        self.resident_tokens / SPHERE_BLOCK_SIZE
    }
}

/// Result of `SphereIndex` sparse block-table selection for one sequence or query tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseBlockSelection {
    /// Selected logical block indices sorted in strictly ascending order (`len == min(num_blocks, W / 16)`).
    pub selected_logical_blocks: Vec<u32>,
    /// Physical block IDs gathered from `dense_block_table` in ascending logical order.
    pub sparse_block_table: Vec<u32>,
    /// Effective sequence length matching `sparse_block_table` (exact tail-token count preserved).
    pub sparse_seq_len: u32,
    /// Static block-table capacity `W / 16`.
    pub cap_blocks: u32,
}

/// Build the static-bounded, ascending-sorted `sparse_block_table` of length `min(num_blocks, W / 16)`
/// with `sink_blocks`, `1`-hop non-cascading successor co-fetch on middle blocks, and `local_blocks`.
///
/// Matches CUDA kernel `sphere_index_select_block_table_sm120` bit-for-bit (including `-0.0`
/// canonicalization and lowest-logical-block-index tie-breaking).
///
/// # Errors
/// Fails if `resident_tokens` is smaller than `16` or not divisible by `16`, or if
/// `dense_block_table` or `raw_scores` has fewer entries than `ceil(seq_len / 16)` when sparse.
pub fn select_sparse_block_table(
    raw_scores: &[f32],
    dense_block_table: &[u32],
    seq_len: u32,
    cfg: &SparseDecodePlanConfig,
) -> Result<SparseBlockSelection> {
    ensure!(
        cfg.resident_tokens >= SPHERE_BLOCK_SIZE
            && cfg.resident_tokens.is_multiple_of(SPHERE_BLOCK_SIZE),
        "sphere_index: resident_tokens={} must be >= {SPHERE_BLOCK_SIZE} and divisible by {SPHERE_BLOCK_SIZE}",
        cfg.resident_tokens
    );
    let cap_blocks = cfg.cap_blocks();
    if seq_len == 0 {
        return Ok(SparseBlockSelection {
            selected_logical_blocks: Vec::new(),
            sparse_block_table: Vec::new(),
            sparse_seq_len: 0,
            cap_blocks,
        });
    }

    let num_blocks = seq_len.div_ceil(SPHERE_BLOCK_SIZE) as usize;
    ensure!(
        dense_block_table.len() >= num_blocks,
        "sphere_index: dense_block_table len {} < num_blocks {num_blocks}",
        dense_block_table.len()
    );

    let cap_usize = cap_blocks as usize;
    if num_blocks <= cap_usize {
        let selected_logical_blocks: Vec<u32> = (0..num_blocks as u32).collect();
        let sparse_block_table = dense_block_table[..num_blocks].to_vec();
        return Ok(SparseBlockSelection {
            selected_logical_blocks,
            sparse_block_table,
            sparse_seq_len: seq_len,
            cap_blocks,
        });
    }

    let sink_end = (cfg.sink_blocks as usize).min(cap_usize);
    let rem_after_sink = cap_usize - sink_end;
    let eff_local_req = (cfg.local_blocks.max(1)) as usize;
    let local_keep = if rem_after_sink > 0 {
        eff_local_req.min(rem_after_sink)
    } else {
        0
    };
    let local_start = num_blocks - local_keep;
    let m_start = sink_end;
    let m_end = local_start;
    let k_sparse = rem_after_sink - local_keep;

    ensure!(
        raw_scores.len() >= m_end,
        "sphere_index: raw_scores len {} < middle block end {m_end}",
        raw_scores.len()
    );

    let mut selected_logical_blocks = Vec::with_capacity(cap_usize);
    for b in 0..sink_end {
        selected_logical_blocks.push(b as u32);
    }

    if k_sparse > 0 && m_end > m_start {
        let eff_scores = apply_one_hop_successor_cofetch(raw_scores, m_start, m_end);
        let mut candidates: Vec<(u32, u32)> = eff_scores
            .iter()
            .enumerate()
            .map(|(idx, &sc)| (float_to_ord_u32(sc), (m_start + idx) as u32))
            .collect();
        // Sort by descending ordinal score, then ascending logical block index `b`.
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut winners: Vec<u32> = candidates
            .into_iter()
            .take(k_sparse)
            .map(|(_, b)| b)
            .collect();
        winners.sort_unstable();
        selected_logical_blocks.extend(winners);
    }

    for b in local_start..num_blocks {
        selected_logical_blocks.push(b as u32);
    }

    let sparse_block_table: Vec<u32> = selected_logical_blocks
        .iter()
        .map(|&b| dense_block_table[b as usize])
        .collect();
    let tail_tokens = ((seq_len - 1) % SPHERE_BLOCK_SIZE) + 1;
    let sparse_seq_len = (cap_blocks - 1) * SPHERE_BLOCK_SIZE + tail_tokens;

    Ok(SparseBlockSelection {
        selected_logical_blocks,
        sparse_block_table,
        sparse_seq_len,
        cap_blocks,
    })
}

/// Reason why a prefill chunk stays on the dense FlashAttention path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DensePrefillReason {
    /// First 2 full-attention layers (`attn_layer_idx < 2`) remain dense so representations stabilize.
    InitialStabilizationLayer,
    /// `chunk_start < W`: prefix fits within the resident window budget `W`.
    ChunkStartWithinResidentWindow,
    /// Empty query chunk (`chunk_len == 0`).
    EmptyChunk,
}

/// Planned active block table and virtual causal offsets for one `128`-token prefill query tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparsePrefillTilePlan {
    /// `0`-based `128`-token tile index within the current prefill chunk.
    pub tile_index: u32,
    /// Token offset within the current prefill chunk (`tile_index * 128`).
    pub tile_token_start: u32,
    /// Valid query tokens in this tile (`1..=128`).
    pub tile_token_len: u32,
    /// Selected logical blocks from `[0 .. chunk_start / 16)` in ascending order (`<= W / 16`).
    pub active_prior_logical_blocks: Vec<u32>,
    /// Complete physical block table (`prior_active ++ current_chunk_causal_suffix`) for this tile.
    pub tile_block_table: Vec<u32>,
    /// Virtual `q_offset` passed to unmodified `prefill_attention_paged_*` so causal masking is exact.
    pub tile_q_offset: u32,
    /// Virtual `kv_len` passed to unmodified `prefill_attention_paged_*`.
    pub tile_kv_len: u32,
}

/// Output of Breakthrough #5 `128`-token mean-query block-sparse prefill planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SparsePrefillChunkPlan {
    /// Execute standard dense prefill on this layer/chunk.
    Dense {
        /// Reason dense prefill was selected.
        reason: DensePrefillReason,
    },
    /// Execute tile-wise `128`-token block-sparse prefill over `SphereIndex`.
    Sparse {
        /// Number of sealed historical blocks (`chunk_start / 16`) scored per tile.
        prior_sealed_blocks: u32,
        /// Per-`128`-token query tile plans.
        tiles: Vec<SparsePrefillTilePlan>,
    },
}

/// Mean-pool `q_chunk` (`[chunk_len, num_q_heads, head_dim]`) into `128`-token tile mean queries
/// `q_bar` (`[ceil(chunk_len / 128), num_q_heads, head_dim]`).
///
/// # Errors
/// Fails if dimensions are zero or `q_chunk` has fewer elements than `chunk_len * num_q_heads * head_dim`.
pub fn mean_pool_prefill_query_tiles(
    q_chunk: &[f32],
    chunk_len: usize,
    num_q_heads: usize,
    head_dim: usize,
    tile_tokens: usize,
) -> Result<Vec<f32>> {
    ensure!(
        chunk_len > 0 && num_q_heads > 0 && head_dim > 0 && tile_tokens > 0,
        "sphere_index: mean_pool dimensions must all be > 0"
    );
    let q_row_elems = num_q_heads
        .checked_mul(head_dim)
        .context("sphere_index: q_row_elems overflow")?;
    let needed = chunk_len
        .checked_mul(q_row_elems)
        .context("sphere_index: q_chunk len overflow")?;
    ensure!(
        q_chunk.len() >= needed,
        "sphere_index: q_chunk len {} < needed {needed}",
        q_chunk.len()
    );

    let num_tiles = chunk_len.div_ceil(tile_tokens);
    let mut q_bar = vec![0.0f32; num_tiles * q_row_elems];
    for tile_idx in 0..num_tiles {
        let t_start = tile_idx * tile_tokens;
        let t_end = (t_start + tile_tokens).min(chunk_len);
        let inv_count = 1.0f32 / ((t_end - t_start) as f32);
        let dst_tile = &mut q_bar[tile_idx * q_row_elems..(tile_idx + 1) * q_row_elems];
        for t in t_start..t_end {
            let src_row = &q_chunk[t * q_row_elems..(t + 1) * q_row_elems];
            for (dst, &qv) in dst_tile.iter_mut().zip(src_row.iter()) {
                *dst += sanitize_f32(qv);
            }
        }
        for dst in dst_tile.iter_mut() {
            // Match GPU kernel `sphere_index_mean_pool_q_tiles_sm120` BF16 round-trip.
            let bf16_val = half::bf16::from_f32(*dst * inv_count).to_f32();
            *dst = bf16_val;
        }
    }
    Ok(q_bar)
}

/// Breakthrough #5 CPU planner: `128`-token mean-query block-sparse prefill planner.
///
/// Enforces:
/// 1. First `2` full-attention layers (`attn_layer_idx < 2`) stay dense so representations stabilize.
/// 2. Chunks with `chunk_start < W` stay dense.
/// 3. For `chunk_start >= W` and `attn_layer_idx >= 2`, pools each `128`-token query tile into
///    `q_bar` per Q head, scores prior sealed `SphereIndex` blocks `[0 .. chunk_start / 16)`,
///    and builds each tile's bounded active block list (`sinks + top-K_sparse + local window`
///    with 1-hop `b+1` co-fetch) plus the causal intra-chunk suffix.
///
/// `prior_summaries` has row-major layout `[prior_sealed_blocks, num_kv_heads]` where
/// `prior_sealed_blocks = chunk_start / 16`.
///
/// # Errors
/// Fails if dimensions or buffer lengths are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn plan_sparse_prefill_chunk(
    attn_layer_idx: usize,
    chunk_start: u32,
    chunk_len: u32,
    q_chunk: &[f32],
    prior_summaries: &[SphereBlockSummary],
    dense_block_table: &[u32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rope: usize,
    cfg: &SparseDecodePlanConfig,
) -> Result<SparsePrefillChunkPlan> {
    validate_sphere_head_dims(head_dim, d_rope)?;
    ensure!(
        num_kv_heads > 0 && num_q_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads),
        "sphere_index: invalid head geometry nq={num_q_heads}, nkv={num_kv_heads}"
    );
    ensure!(
        cfg.resident_tokens >= SPHERE_BLOCK_SIZE
            && cfg.resident_tokens.is_multiple_of(SPHERE_BLOCK_SIZE),
        "sphere_index: resident_tokens={} must be >= {SPHERE_BLOCK_SIZE} and divisible by {SPHERE_BLOCK_SIZE}",
        cfg.resident_tokens
    );
    if chunk_len == 0 {
        return Ok(SparsePrefillChunkPlan::Dense {
            reason: DensePrefillReason::EmptyChunk,
        });
    }
    if attn_layer_idx < SPHERE_PREFILL_DENSE_INITIAL_LAYERS {
        return Ok(SparsePrefillChunkPlan::Dense {
            reason: DensePrefillReason::InitialStabilizationLayer,
        });
    }
    if chunk_start < cfg.resident_tokens {
        return Ok(SparsePrefillChunkPlan::Dense {
            reason: DensePrefillReason::ChunkStartWithinResidentWindow,
        });
    }

    let prior_sealed_blocks = chunk_start / SPHERE_BLOCK_SIZE;
    let total_end_pos = chunk_start
        .checked_add(chunk_len)
        .context("sphere_index: chunk_start + chunk_len overflow")?;
    let total_blocks_needed = total_end_pos.div_ceil(SPHERE_BLOCK_SIZE) as usize;
    ensure!(
        dense_block_table.len() >= total_blocks_needed,
        "sphere_index: dense_block_table len {} < needed {total_blocks_needed}",
        dense_block_table.len()
    );
    let expected_summaries = (prior_sealed_blocks as usize)
        .checked_mul(num_kv_heads)
        .context("sphere_index: prior_summaries len overflow")?;
    ensure!(
        prior_summaries.len() >= expected_summaries,
        "sphere_index: prior_summaries len {} < expected {expected_summaries}",
        prior_summaries.len()
    );

    let tile_tokens = SPHERE_PREFILL_TILE_TOKENS as usize;
    let q_bar = mean_pool_prefill_query_tiles(
        q_chunk,
        chunk_len as usize,
        num_q_heads,
        head_dim,
        tile_tokens,
    )?;

    let gqa_ratio = num_q_heads / num_kv_heads;
    let q_row_elems = num_q_heads * head_dim;
    let num_tiles = (chunk_len as usize).div_ceil(tile_tokens);
    let prior_sealed_seq_len = prior_sealed_blocks * SPHERE_BLOCK_SIZE;
    let chunk_rem = chunk_start % SPHERE_BLOCK_SIZE;

    let mut tiles = Vec::with_capacity(num_tiles);
    for tile_idx in 0..num_tiles {
        let tile_q_bar = &q_bar[tile_idx * q_row_elems..(tile_idx + 1) * q_row_elems];
        let mut block_scores = vec![0.0f32; prior_sealed_blocks as usize];
        for (b, dst_score) in block_scores.iter_mut().enumerate() {
            let mut seq_sc = match cfg.agg {
                KvHeadAggregation::Sum => 0.0f32,
                KvHeadAggregation::Max => f32::NEG_INFINITY,
            };
            for kv_head in 0..num_kv_heads {
                let q_group = &tile_q_bar
                    [kv_head * gqa_ratio * head_dim..(kv_head + 1) * gqa_ratio * head_dim];
                let summary = &prior_summaries[b * num_kv_heads + kv_head];
                let h_sc = score_sphere_gqa_group(
                    q_group, gqa_ratio, head_dim, d_rope, summary, cfg.beta,
                )?;
                match cfg.agg {
                    KvHeadAggregation::Sum => seq_sc += h_sc,
                    KvHeadAggregation::Max => seq_sc = seq_sc.max(h_sc),
                }
            }
            *dst_score = seq_sc;
        }

        let prior_sel =
            select_sparse_block_table(&block_scores, dense_block_table, prior_sealed_seq_len, cfg)?;
        let k_prior = prior_sel.sparse_block_table.len() as u32;

        let tile_token_start = (tile_idx * tile_tokens) as u32;
        let tile_token_len = (chunk_len - tile_token_start).min(SPHERE_PREFILL_TILE_TOKENS);
        let q_global_end = chunk_start + tile_token_start + tile_token_len;
        let suffix_start_blk = prior_sealed_blocks as usize;
        let suffix_end_blk = q_global_end.div_ceil(SPHERE_BLOCK_SIZE) as usize;

        let mut tile_block_table = Vec::with_capacity(
            prior_sel.sparse_block_table.len() + (suffix_end_blk - suffix_start_blk),
        );
        tile_block_table.extend_from_slice(&prior_sel.sparse_block_table);
        tile_block_table.extend_from_slice(&dense_block_table[suffix_start_blk..suffix_end_blk]);

        let tile_q_offset = k_prior * SPHERE_BLOCK_SIZE + chunk_rem + tile_token_start;
        let tile_kv_len = tile_q_offset + tile_token_len;

        tiles.push(SparsePrefillTilePlan {
            tile_index: tile_idx as u32,
            tile_token_start,
            tile_token_len,
            active_prior_logical_blocks: prior_sel.selected_logical_blocks,
            tile_block_table,
            tile_q_offset,
            tile_kv_len,
        });
    }

    Ok(SparsePrefillChunkPlan::Sparse {
        prior_sealed_blocks,
        tiles,
    })
}

// ============================================================================
// GPU Kernel Dispatchers (`sphere_index_sparse_sm120.cu`)
// ============================================================================

/// K-cache storage encoding supported by `sphere_index_update_paged_k_sm120`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpherePagedKDtype {
    /// Raw BF16 K pool (`k_dtype_code = 0`).
    Bf16,
    /// FP8 E4M3 K pool with per-tensor `fp8_k_scale` (`k_dtype_code = 1`).
    Fp8,
    /// NVFP4 E2M1 + per-16-element FP8 E4M3 group scale K pool (`k_dtype_code = 2`).
    Nvfp4,
}

impl SpherePagedKDtype {
    /// Map a [`KvCacheDtype`] to its K-pool encoding when supported (non-WHT K).
    #[inline]
    #[must_use]
    pub const fn from_kv_dtype(dtype: KvCacheDtype) -> Option<Self> {
        match dtype {
            KvCacheDtype::Bf16
            | KvCacheDtype::Bf16KTurbo2V
            | KvCacheDtype::Bf16KTurbo3V
            | KvCacheDtype::Bf16KTurbo4V => Some(Self::Bf16),
            KvCacheDtype::Fp8
            | KvCacheDtype::Fp8KTurbo2V
            | KvCacheDtype::Fp8KTurbo3V
            | KvCacheDtype::Fp8KTurbo4V => Some(Self::Fp8),
            KvCacheDtype::Nvfp4 => Some(Self::Nvfp4),
            KvCacheDtype::Turbo2
            | KvCacheDtype::Turbo3
            | KvCacheDtype::Turbo4
            | KvCacheDtype::Turbo8
            | KvCacheDtype::Turbo4KTurbo3V
            | KvCacheDtype::Turbo4KTurbo8V
            | KvCacheDtype::Turbo3KTurbo8V => None,
        }
    }

    /// Numeric ABI code passed to `sphere_index_update_paged_k_sm120`.
    #[inline]
    #[must_use]
    pub const fn as_cuda_code(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Fp8 => 1,
            Self::Nvfp4 => 2,
        }
    }
}

/// Block-table row addressing mode for multi-row scoring / selection launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SphereTableSharing {
    /// Each row `r` indexes `block_tables[r * stride ..]` (batched independent sequences).
    #[default]
    PerRow,
    /// Every row shares `block_tables[0 .. stride]` (prefill tiles of one sequence or verify).
    SharedRowZero,
}

impl SphereTableSharing {
    #[inline]
    #[must_use]
    const fn as_cuda_code(self) -> u32 {
        match self {
            Self::PerRow => 0,
            Self::SharedRowZero => 1,
        }
    }
}

/// Logical-block update scope for `sphere_index_update_paged_k_sm120`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SphereUpdateScope {
    /// CUDA-graph-safe decode mode: reads `seq_lens[seq]` on device and updates the
    /// trailing `tail_blocks` logical blocks ending at `ceil(seq_len / 16)`.
    DeviceTailBlocks {
        /// Device pointer to `i32[num_seqs]` sequence lengths.
        seq_lens_dev: DevicePtr,
        /// Number of trailing blocks per sequence to refresh (e.g. `2` for 1-token decode).
        tail_blocks: u32,
    },
    /// Prefill chunk mode: updates `[start_logical_block .. start_logical_block + num_logical_blocks)`
    /// for a known host `fixed_seq_len`.
    HostBlockRange {
        /// First logical block index touched by the chunk.
        start_logical_block: u32,
        /// Number of logical blocks to summarize.
        num_logical_blocks: u32,
        /// Total valid tokens `seq_len_start + chunk_len` after writing the chunk.
        fixed_seq_len: u32,
    },
}

/// Resolved CUDA kernel handles for `kernels/gb10/common/sphere_index_sparse_sm120.cu`.
#[derive(Clone, Copy, Debug)]
pub struct SphereIndexKernels {
    /// `sphere_index_build_bf16_sm120`
    pub build_bf16: KernelHandle,
    /// `sphere_index_update_paged_k_sm120`
    pub update_paged_k: KernelHandle,
    /// `sphere_index_mean_pool_q_tiles_sm120`
    pub mean_pool_q_tiles: KernelHandle,
    /// `sphere_index_score_blocks_sm120`
    pub score_blocks: KernelHandle,
    /// `sphere_index_select_block_table_sm120`
    pub select_block_table: KernelHandle,
    /// `quest_alpha_score_bf16_sm120`
    pub quest_alpha_score: KernelHandle,
}

impl Default for SphereIndexKernels {
    fn default() -> Self {
        Self {
            build_bf16: KernelHandle(0),
            update_paged_k: KernelHandle(0),
            mean_pool_q_tiles: KernelHandle(0),
            score_blocks: KernelHandle(0),
            select_block_table: KernelHandle(0),
            quest_alpha_score: KernelHandle(0),
        }
    }
}

impl PartialEq for SphereIndexKernels {
    fn eq(&self, other: &Self) -> bool {
        self.build_bf16.0 == other.build_bf16.0
            && self.update_paged_k.0 == other.update_paged_k.0
            && self.mean_pool_q_tiles.0 == other.mean_pool_q_tiles.0
            && self.score_blocks.0 == other.score_blocks.0
            && self.select_block_table.0 == other.select_block_table.0
            && self.quest_alpha_score.0 == other.quest_alpha_score.0
    }
}

impl Eq for SphereIndexKernels {}

impl SphereIndexKernels {
    /// Probe all entrypoints from module `"sphere_index_sparse_sm120"`.
    #[must_use]
    pub fn probe(gpu: &dyn GpuBackend) -> Self {
        Self {
            build_bf16: crate::layers::try_kernel(
                gpu,
                SPHERE_INDEX_MODULE,
                "sphere_index_build_bf16_sm120",
            ),
            update_paged_k: crate::layers::try_kernel(
                gpu,
                SPHERE_INDEX_MODULE,
                "sphere_index_update_paged_k_sm120",
            ),
            mean_pool_q_tiles: crate::layers::try_kernel(
                gpu,
                SPHERE_INDEX_MODULE,
                "sphere_index_mean_pool_q_tiles_sm120",
            ),
            score_blocks: crate::layers::try_kernel(
                gpu,
                SPHERE_INDEX_MODULE,
                "sphere_index_score_blocks_sm120",
            ),
            select_block_table: crate::layers::try_kernel(
                gpu,
                SPHERE_INDEX_MODULE,
                "sphere_index_select_block_table_sm120",
            ),
            quest_alpha_score: crate::layers::try_kernel(
                gpu,
                SPHERE_INDEX_MODULE,
                "quest_alpha_score_bf16_sm120",
            ),
        }
    }

    /// Returns `true` when paged decode update + score + select kernels are loaded.
    #[inline]
    #[must_use]
    pub const fn decode_ready(self) -> bool {
        self.update_paged_k.0 != 0 && self.score_blocks.0 != 0 && self.select_block_table.0 != 0
    }

    /// Returns `true` when decode kernels plus `mean_pool_q_tiles` are loaded for sparse prefill.
    #[inline]
    #[must_use]
    pub const fn prefill_ready(self) -> bool {
        self.decode_ready() && self.mean_pool_q_tiles.0 != 0
    }
}

/// Launch `sphere_index_build_bf16_sm120` over `[num_blocks, 16, num_kv_heads, head_dim]` BF16 keys.
///
/// # Errors
/// Fails if `kernel` is null, dimensions are invalid, or kernel launch fails.
#[allow(clippy::too_many_arguments)]
pub fn launch_sphere_index_build_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    k_blocks: DevicePtr,
    sphere_out: DevicePtr,
    valid_lens: Option<DevicePtr>,
    num_blocks: u32,
    num_kv_heads: u32,
    head_dim: u32,
    d_rope: u32,
    stream: u64,
) -> Result<()> {
    if num_blocks == 0 {
        return Ok(());
    }
    ensure!(
        kernel.0 != 0,
        "sphere_index_build_bf16_sm120 handle is null"
    );
    ensure!(
        num_kv_heads > 0,
        "sphere_index_build_bf16: num_kv_heads == 0"
    );
    validate_sphere_head_dims(head_dim as usize, d_rope as usize)?;

    KernelLaunch::new(gpu, kernel)
        .grid([num_kv_heads, num_blocks, 1])
        .block([32, 1, 1])
        .arg_ptr(k_blocks)
        .arg_ptr(sphere_out)
        .arg_ptr(valid_lens.unwrap_or(DevicePtr::NULL))
        .arg_u32(num_blocks)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_u32(d_rope)
        .launch(stream)
}

/// Parameters for [`launch_sphere_index_update_paged_k`].
#[derive(Clone, Copy, Debug)]
pub struct SphereUpdatePagedKArgs {
    /// Paged K pool base pointer (`kv_cache.k_pool_ptr(layer)`).
    pub k_cache: DevicePtr,
    /// `SphereIndex` pool `[num_phys_blocks, num_kv_heads, 8 + head_dim / 2]`.
    pub sphere_pool: DevicePtr,
    /// Device block table `[num_seqs, max_blocks_per_seq]` (`i32`).
    pub block_tables: DevicePtr,
    /// Number of sequences (`grid.y`).
    pub num_seqs: u32,
    /// Row stride of `block_tables` in blocks.
    pub max_blocks_per_seq: u32,
    /// Number of KV heads per token.
    pub num_kv_heads: u32,
    /// Per-head dimension `D` (`32..=512`, divisible by `32`).
    pub head_dim: u32,
    /// Rotary prefix width `d_rope` (`0..=D`, even).
    pub d_rope: u32,
    /// Paged K storage dtype (`Bf16`, `Fp8`, or `Nvfp4`).
    pub k_dtype: SpherePagedKDtype,
    /// Per-tensor FP8 scale when `k_dtype == SpherePagedKDtype::Fp8`.
    pub fp8_k_scale: f32,
    /// Byte stride between physical blocks in `k_cache`.
    pub k_block_stride_bytes: u64,
    /// Byte offset to the FP8 group-scale section inside each NVFP4 K block.
    pub nvfp4_data_bytes: u64,
    /// Total physical blocks allocated in `k_cache` and `sphere_pool`.
    pub num_phys_blocks: u32,
    /// Logical-block update scope (CUDA-graph tail mode or host prefill range).
    pub scope: SphereUpdateScope,
}

/// Launch `sphere_index_update_paged_k_sm120`.
///
/// # Errors
/// Fails if `kernel` is null, dimensions are invalid, or launch fails.
pub fn launch_sphere_index_update_paged_k(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &SphereUpdatePagedKArgs,
    stream: u64,
) -> Result<()> {
    if args.num_seqs == 0 || args.num_phys_blocks == 0 {
        return Ok(());
    }
    let (seq_lens_ptr, mode_tail_count, start_logical_block, fixed_seq_len, grid_z) =
        match args.scope {
            SphereUpdateScope::DeviceTailBlocks {
                seq_lens_dev,
                tail_blocks,
            } => {
                if tail_blocks == 0 {
                    return Ok(());
                }
                ensure!(
                    !seq_lens_dev.is_null(),
                    "sphere_index_update_paged_k: DeviceTailBlocks requires non-null seq_lens_dev"
                );
                (seq_lens_dev, tail_blocks, 0u32, 0u32, tail_blocks)
            }
            SphereUpdateScope::HostBlockRange {
                start_logical_block,
                num_logical_blocks,
                fixed_seq_len,
            } => {
                if num_logical_blocks == 0 || fixed_seq_len == 0 {
                    return Ok(());
                }
                (
                    DevicePtr::NULL,
                    0u32,
                    start_logical_block,
                    fixed_seq_len,
                    num_logical_blocks,
                )
            }
        };

    ensure!(
        kernel.0 != 0,
        "sphere_index_update_paged_k_sm120 handle is null"
    );
    ensure!(
        args.num_kv_heads > 0,
        "sphere_index_update_paged_k: num_kv_heads == 0"
    );
    validate_sphere_head_dims(args.head_dim as usize, args.d_rope as usize)?;

    KernelLaunch::new(gpu, kernel)
        .grid([args.num_kv_heads, args.num_seqs, grid_z])
        .block([32, 1, 1])
        .arg_ptr(args.k_cache)
        .arg_ptr(args.sphere_pool)
        .arg_ptr(args.block_tables)
        .arg_ptr(seq_lens_ptr)
        .arg_u32(args.max_blocks_per_seq)
        .arg_u32(args.num_kv_heads)
        .arg_u32(args.head_dim)
        .arg_u32(args.d_rope)
        .arg_u32(args.k_dtype.as_cuda_code())
        .arg_f32(args.fp8_k_scale)
        .arg_u64(args.k_block_stride_bytes)
        .arg_u64(args.nvfp4_data_bytes)
        .arg_u32(mode_tail_count)
        .arg_u32(start_logical_block)
        .arg_u32(fixed_seq_len)
        .arg_u32(args.num_phys_blocks)
        .launch(stream)
}

/// Launch `sphere_index_mean_pool_q_tiles_sm120` (`q: [q_len, q_stride]` -> `q_bar: [num_tiles, num_q_heads, head_dim]`).
///
/// # Errors
/// Fails if `kernel` is null, dimensions are zero, or launch fails.
#[allow(clippy::too_many_arguments)]
pub fn launch_sphere_index_mean_pool_q_tiles(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    q_bar_out: DevicePtr,
    q_len: u32,
    num_q_heads: u32,
    head_dim: u32,
    q_stride: u32,
    tile_tokens: u32,
    stream: u64,
) -> Result<()> {
    if q_len == 0 {
        return Ok(());
    }
    ensure!(
        kernel.0 != 0,
        "sphere_index_mean_pool_q_tiles_sm120 handle is null"
    );
    ensure!(
        num_q_heads > 0 && head_dim > 0 && tile_tokens > 0,
        "sphere_index_mean_pool_q_tiles: num_q_heads, head_dim, and tile_tokens must be > 0"
    );
    let num_tiles = div_ceil(q_len, tile_tokens);
    KernelLaunch::new(gpu, kernel)
        .grid([num_q_heads, num_tiles, 1])
        .block([128, 1, 1])
        .arg_ptr(q)
        .arg_ptr(q_bar_out)
        .arg_u32(q_len)
        .arg_u32(num_q_heads)
        .arg_u32(head_dim)
        .arg_u32(q_stride)
        .arg_u32(tile_tokens)
        .launch(stream)
}

/// Sequence-length source for [`launch_sphere_index_score_blocks`] and [`launch_sphere_index_select_block_table`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SphereSeqLenSource {
    /// CUDA-graph-safe device pointer `i32[num_rows]`, bounded on host by `max_blocks_upper_bound`
    /// (`grid.x = ceil(max_blocks_upper_bound / 64)`).
    Device {
        /// Device `i32[num_rows]` sequence lengths.
        seq_lens_dev: DevicePtr,
        /// Static upper bound on `ceil(seq_len / 16)` (e.g. `meta.max_blocks_per_seq`).
        max_blocks_upper_bound: u32,
    },
    /// Fixed sequence length known on host (e.g. `prior_sealed_blocks * 16` in prefill).
    FixedHost {
        /// Uniform sequence length in tokens across all rows.
        seq_len: u32,
    },
}

/// Parameters for [`launch_sphere_index_score_blocks`].
#[derive(Clone, Copy, Debug)]
pub struct SphereScoreBlocksArgs {
    /// BF16 queries `[num_rows, q_stride]`.
    pub q: DevicePtr,
    /// `SphereIndex` pool `[num_phys_blocks, num_kv_heads, 8 + head_dim / 2]`.
    pub sphere_pool: DevicePtr,
    /// Optional dense block table (`None` => identity mapping `phys_blk == b`).
    pub block_tables: Option<DevicePtr>,
    /// Output FP32 scores `[num_rows, score_stride]`.
    pub scores_out: DevicePtr,
    /// Number of query rows (`num_seqs` in decode or `num_tiles` in prefill).
    pub num_rows: u32,
    /// Stride of `block_tables` in blocks.
    pub max_blocks_per_seq: u32,
    /// Row stride of `scores_out` in `f32` elements.
    pub score_stride: u32,
    /// Capacity of `sphere_pool` in physical blocks.
    pub num_phys_blocks: u32,
    /// Number of query heads.
    pub num_q_heads: u32,
    /// Number of KV heads.
    pub num_kv_heads: u32,
    /// Head dimension `D`.
    pub head_dim: u32,
    /// Rotary prefix dimension `d_rope`.
    pub d_rope: u32,
    /// Stride between rows of `q` in BF16 elements.
    pub q_stride: u32,
    /// Cauchy-Schwarz tail weight `beta` (default `0.10`).
    pub beta: f32,
    /// Multi-KV-head score reduction mode.
    pub agg: KvHeadAggregation,
    /// Whether all rows share `block_tables[0]`.
    pub table_sharing: SphereTableSharing,
    /// Device or fixed-host sequence length source.
    pub seq_len_source: SphereSeqLenSource,
}

/// Launch `sphere_index_score_blocks_sm120`.
///
/// # Errors
/// Fails if `kernel` is null, head geometry is invalid, or launch fails.
pub fn launch_sphere_index_score_blocks(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &SphereScoreBlocksArgs,
    stream: u64,
) -> Result<()> {
    if args.num_rows == 0 {
        return Ok(());
    }
    let (seq_lens_ptr, fixed_num_blocks, grid_blocks) = match args.seq_len_source {
        SphereSeqLenSource::Device {
            seq_lens_dev,
            max_blocks_upper_bound,
        } => {
            if max_blocks_upper_bound == 0 {
                return Ok(());
            }
            ensure!(
                !seq_lens_dev.is_null(),
                "sphere_index_score_blocks: Device seq_len_source requires non-null seq_lens_dev"
            );
            (seq_lens_dev, max_blocks_upper_bound, max_blocks_upper_bound)
        }
        SphereSeqLenSource::FixedHost { seq_len } => {
            if seq_len == 0 {
                return Ok(());
            }
            let n_blks = div_ceil(seq_len, SPHERE_BLOCK_SIZE);
            (DevicePtr::NULL, n_blks, n_blks)
        }
    };

    ensure!(
        kernel.0 != 0,
        "sphere_index_score_blocks_sm120 handle is null"
    );
    ensure!(
        args.num_kv_heads > 0
            && args.num_q_heads > 0
            && args.num_q_heads.is_multiple_of(args.num_kv_heads),
        "sphere_index_score_blocks: invalid head geometry nq={}, nkv={}",
        args.num_q_heads,
        args.num_kv_heads
    );
    validate_sphere_head_dims(args.head_dim as usize, args.d_rope as usize)?;

    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(grid_blocks, 64), args.num_rows, 1])
        .block([128, 1, 1])
        .arg_ptr(args.q)
        .arg_ptr(args.sphere_pool)
        .arg_ptr(args.block_tables.unwrap_or(DevicePtr::NULL))
        .arg_ptr(seq_lens_ptr)
        .arg_ptr(args.scores_out)
        .arg_u32(args.max_blocks_per_seq)
        .arg_u32(args.score_stride)
        .arg_u32(args.num_phys_blocks)
        .arg_u32(args.num_q_heads)
        .arg_u32(args.num_kv_heads)
        .arg_u32(args.head_dim)
        .arg_u32(args.d_rope)
        .arg_u32(args.q_stride)
        .arg_f32(args.beta)
        .arg_u32(args.agg.as_cuda_code())
        .arg_u32(args.table_sharing.as_cuda_code())
        .arg_u32(fixed_num_blocks)
        .launch(stream)
}

/// Parameters for [`launch_sphere_index_select_block_table`].
#[derive(Clone, Copy, Debug)]
pub struct SphereSelectBlockTableArgs {
    /// FP32 block scores `[num_rows, score_stride]`.
    pub scores: DevicePtr,
    /// Optional dense block table (`None` => identity `b`).
    pub dense_block_tables: Option<DevicePtr>,
    /// Output sparse block table `[num_rows, sparse_table_stride]` (`i32`).
    pub sparse_block_tables: DevicePtr,
    /// Optional output effective sequence lengths `[num_rows]` (`i32`).
    pub sparse_seq_lens: Option<DevicePtr>,
    /// Number of rows (`num_seqs` in decode or `num_tiles` in prefill).
    pub num_rows: u32,
    /// Stride of `dense_block_tables` in blocks.
    pub dense_table_stride: u32,
    /// Stride of `sparse_block_tables` in blocks.
    pub sparse_table_stride: u32,
    /// Stride of `scores` in `f32` elements.
    pub score_stride: u32,
    /// Bounded resident block capacity `W / 16`.
    pub resident_cap_blocks: u32,
    /// Unconditionally retained initial sink blocks (default `4`).
    pub sink_blocks: u32,
    /// Unconditionally retained trailing local blocks (default `16`).
    pub local_blocks: u32,
    /// Whether all rows read `dense_block_tables[0]`.
    pub table_sharing: SphereTableSharing,
    /// Device or fixed-host sequence length source.
    pub seq_len_source: SphereSeqLenSource,
    /// Optional prefill current-chunk suffix `[suffix_start_block .. suffix_start_block + suffix_max_blocks)`.
    pub suffix_start_block: u32,
    /// Number of dense current-chunk suffix blocks to append after `resident_cap_blocks` (`0` for decode).
    pub suffix_max_blocks: u32,
}

/// Launch `sphere_index_select_block_table_sm120`.
///
/// # Errors
/// Fails if `kernel` is null, capacities are inconsistent, or launch fails.
pub fn launch_sphere_index_select_block_table(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &SphereSelectBlockTableArgs,
    stream: u64,
) -> Result<()> {
    if args.num_rows == 0 {
        return Ok(());
    }
    ensure!(
        kernel.0 != 0,
        "sphere_index_select_block_table_sm120 handle is null"
    );
    ensure!(
        args.resident_cap_blocks > 0 && args.sparse_table_stride >= args.resident_cap_blocks,
        "sphere_index_select_block_table: sparse_table_stride={} must be >= resident_cap_blocks={} (> 0)",
        args.sparse_table_stride,
        args.resident_cap_blocks
    );

    let (seq_lens_ptr, fixed_seq_len) = match args.seq_len_source {
        SphereSeqLenSource::Device { seq_lens_dev, .. } => {
            ensure!(
                !seq_lens_dev.is_null(),
                "sphere_index_select_block_table: Device seq_len_source requires non-null seq_lens_dev"
            );
            (seq_lens_dev, 0u32)
        }
        SphereSeqLenSource::FixedHost { seq_len } => (DevicePtr::NULL, seq_len),
    };

    KernelLaunch::new(gpu, kernel)
        .grid([args.num_rows, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(args.scores)
        .arg_ptr(args.dense_block_tables.unwrap_or(DevicePtr::NULL))
        .arg_ptr(seq_lens_ptr)
        .arg_ptr(args.sparse_block_tables)
        .arg_ptr(args.sparse_seq_lens.unwrap_or(DevicePtr::NULL))
        .arg_u32(args.dense_table_stride)
        .arg_u32(args.sparse_table_stride)
        .arg_u32(args.score_stride)
        .arg_u32(args.resident_cap_blocks)
        .arg_u32(args.sink_blocks)
        .arg_u32(args.local_blocks)
        .arg_u32(args.table_sharing.as_cuda_code())
        .arg_u32(fixed_seq_len)
        .arg_u32(args.suffix_start_block)
        .arg_u32(args.suffix_max_blocks)
        .launch(stream)
}

/// Launch companion `quest_alpha_score_bf16_sm120` over contiguous BF16 `[num_blocks, 16, num_kv_heads, head_dim]`.
///
/// # Errors
/// Fails if `kernel` is null, head dimensions are invalid, or launch fails.
#[allow(clippy::too_many_arguments)]
pub fn launch_quest_alpha_score_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    k_blocks: DevicePtr,
    valid_lens: Option<DevicePtr>,
    scores_out: DevicePtr,
    num_blocks: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    alpha: f32,
    agg: KvHeadAggregation,
    stream: u64,
) -> Result<()> {
    if num_blocks == 0 {
        return Ok(());
    }
    ensure!(kernel.0 != 0, "quest_alpha_score_bf16_sm120 handle is null");
    ensure!(
        num_kv_heads > 0 && num_q_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads),
        "quest_alpha_score_bf16: invalid head geometry nq={num_q_heads}, nkv={num_kv_heads}"
    );
    validate_sphere_head_dims(head_dim as usize, 0)?;

    KernelLaunch::new(gpu, kernel)
        .grid([num_blocks, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(q)
        .arg_ptr(k_blocks)
        .arg_ptr(valid_lens.unwrap_or(DevicePtr::NULL))
        .arg_ptr(scores_out)
        .arg_u32(num_blocks)
        .arg_u32(num_q_heads)
        .arg_u32(num_kv_heads)
        .arg_u32(head_dim)
        .arg_f32(alpha)
        .arg_u32(agg.as_cuda_code())
        .launch(stream)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use spark_runtime::gpu::{DevicePtr, KernelHandle, mock::MockGpuBackend};

    use super::*;

    /// Deterministic SplitMix64 PRNG for reproducible numerical unit tests.
    struct DetRng(u64);

    impl DetRng {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `(0, 1)`.
        fn next_open_unit(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as u32;
            ((bits as f64 + 0.5) / ((1u64 << 24) as f64)) as f32
        }

        /// Box-Muller standard normal `N(0, 1)`.
        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_open_unit().max(1e-7);
            let u2 = self.next_open_unit();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    #[test]
    fn exact_byte_layout_and_roundtrip_across_all_supported_head_dims() {
        let expected_sizes = [
            (64usize, 40usize),
            (128, 72),
            (192, 104),
            (256, 136),
            (320, 168),
            (512, 264),
        ];
        for (hd, expected_bytes) in expected_sizes {
            let got = sphere_summary_bytes(hd).expect("valid head_dim");
            assert_eq!(got, expected_bytes, "unexpected byte size for D={hd}");
            assert_eq!(got % 8, 0, "SphereIndex summary must be 8-byte aligned");
        }

        // Invalid head dims and rotary widths fail closed.
        for bad_hd in [0usize, 16, 48, 255, 544] {
            assert!(sphere_summary_bytes(bad_hd).is_err(), "bad_hd={bad_hd}");
        }
        assert!(validate_sphere_head_dims(256, 63).is_err());
        assert!(validate_sphere_head_dims(256, 258).is_err());

        // Round-trip encode/decode at D=128 (72B), D=256 (136B), D=512 (264B).
        let mut rng = DetRng::new(0x1234_5678_9abc_def0);
        for (hd, d_rope, expected_len) in [
            (128usize, 128usize, 72usize),
            (256, 64, 136),
            (512, 64, 264),
        ] {
            let keys: Vec<f32> = (0..16 * hd).map(|_| rng.next_normal()).collect();
            let summary =
                SphereBlockSummary::from_keys(&keys, 16, hd, d_rope).expect("build summary");
            let raw = summary.to_bytes();
            assert_eq!(raw.len(), expected_len);

            // Verify exact header field offsets [0..4 scale | 4..6 r_rope | 6..8 r_nope | 8.. packed_i4].
            assert_eq!(
                f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]).to_bits(),
                summary.scale.to_bits()
            );
            assert_eq!(u16::from_le_bytes([raw[4], raw[5]]), summary.r_rope_bits);
            assert_eq!(u16::from_le_bytes([raw[6], raw[7]]), summary.r_nope_bits);
            assert_eq!(&raw[8..], summary.packed_i4.as_slice());

            let decoded = SphereBlockSummary::from_bytes(&raw, hd).expect("decode summary");
            assert_eq!(decoded, summary);
        }
    }

    #[test]
    fn block32_randomized_wht_preserves_inner_products_and_norms() {
        let mut rng = DetRng::new(0xfeed_face_cafe_beef);
        for hd in [64usize, 128, 192, 256, 320, 512] {
            for trial in 0..32 {
                // Normalize vectors to O(1) L2 norm so inner products lie in [-1, 1].
                let mut x: Vec<f32> = (0..hd).map(|_| rng.next_normal()).collect();
                let mut y: Vec<f32> = (0..hd).map(|_| rng.next_normal()).collect();
                let x_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                let y_norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
                for v in &mut x {
                    *v /= x_norm;
                }
                for v in &mut y {
                    *v /= y_norm;
                }

                let orig_dot: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
                let orig_x_norm: f32 = x.iter().map(|a| a * a).sum::<f32>().sqrt();

                let mut rx = x.clone();
                let mut ry = y.clone();
                apply_block32_r32_in_place(&mut rx).expect("R_32(x)");
                apply_block32_r32_in_place(&mut ry).expect("R_32(y)");

                let rot_dot: f32 = rx.iter().zip(ry.iter()).map(|(a, b)| a * b).sum();
                let rot_x_norm: f32 = rx.iter().map(|a| a * a).sum::<f32>().sqrt();

                assert!(
                    (rot_dot - orig_dot).abs() < 1e-5,
                    "D={hd} trial={trial}: |(Rx . Ry) - (x . y)| = {} >= 1e-5",
                    (rot_dot - orig_dot).abs()
                );
                assert!(
                    (rot_x_norm - orig_x_norm).abs() < 1e-5,
                    "D={hd} trial={trial}: ||Rx|| - ||x|| = {} >= 1e-5",
                    (rot_x_norm - orig_x_norm).abs()
                );
            }
        }
    }

    #[test]
    fn dual_subspace_cauchy_schwarz_envelope_holds_across_rope_modes() {
        let mut rng = DetRng::new(0x7777_8888_9999_aaaa);
        for (hd, d_rope) in [(256usize, 64usize), (128, 128), (256, 0), (512, 64)] {
            let keys: Vec<f32> = (0..16 * hd).map(|_| rng.next_normal()).collect();
            let q: Vec<f32> = (0..hd).map(|_| rng.next_normal() * 0.25).collect();

            // Exact FP32 centroid + radii check: q . k_t <= q . mu + ||q_rope|| r_rope + ||q_nope|| r_nope.
            let mut mu = vec![0.0f32; hd];
            for t in 0..16 {
                for d in 0..hd {
                    mu[d] += keys[t * hd + d] / 16.0;
                }
            }
            let summary = SphereBlockSummary::from_keys(&keys, 16, hd, d_rope).unwrap();
            let q_rope_norm = q[..d_rope].iter().map(|v| v * v).sum::<f32>().sqrt();
            let q_nope_norm = q[d_rope..].iter().map(|v| v * v).sum::<f32>().sqrt();
            let q_dot_mu: f32 = q.iter().zip(mu.iter()).map(|(a, b)| a * b).sum();
            // Allow tiny FP16 rounding slack (1e-2) on decoded FP16 radii.
            let upper =
                q_dot_mu + q_rope_norm * summary.r_rope() + q_nope_norm * summary.r_nope() + 1e-2;
            for t in 0..16 {
                let kt = &keys[t * hd..(t + 1) * hd];
                let exact_dot: f32 = q.iter().zip(kt.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    exact_dot <= upper,
                    "D={hd} d_rope={d_rope} t={t}: exact_dot={exact_dot} > upper={upper}"
                );
            }
        }
    }

    #[test]
    fn qwen38_27b_partial_rope_needle_benchmark_proves_shrinkage_and_sphere_recall() {
        // Synthetic Qwen3.8-27B head geometry:
        // D = 256 (64 rotary + 192 non-rotary dims), 6:1 GQA (gqa_ratio = 6),
        // 256 sealed 16-token middle blocks (4,096 tokens).
        //
        // On partial-RoPE heads, the 192-dim non-rotary subspace exhibits ~2.7x
        // larger bounding-box half-width `k_rad` than midpoint magnitude `|k_mid|`
        // with heterogeneous intra-block token dispersion across blocks.
        const HD: usize = 256;
        const D_ROPE: usize = 64;
        const GQA_RATIO: usize = 6;
        const NUM_BLOCKS: usize = 256;
        const TOP_K: usize = 8;
        const TRIALS: usize = 64;

        assert_eq!(default_quest_alpha(HD), 0.25);
        assert_eq!(default_quest_alpha(128), 0.50);

        let mut rng = DetRng::new(0x2026_0327_b2b5_0001);
        let mut hits_alpha_100 = 0usize;
        let mut hits_alpha_025 = 0usize;
        let mut hits_sphere_010 = 0usize;
        let mut ratio_accum = 0.0f64;
        let mut ratio_blocks = 0usize;

        for trial in 0..TRIALS {
            let needle_block = (trial * 37 + 19) % NUM_BLOCKS;

            // Per-channel key mean across blocks (real transformer k_norm channel bias)
            // + unit-norm shared needle direction.
            let mut channel_mean = vec![0.0f32; HD];
            for d in 0..D_ROPE {
                channel_mean[d] = 0.55 * rng.next_normal();
            }
            for d in D_ROPE..HD {
                channel_mean[d] = 0.88 * rng.next_normal();
            }

            let mut needle_dir = vec![0.0f32; HD];
            for v in &mut needle_dir {
                *v = rng.next_normal();
            }
            let nd_norm = needle_dir.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in &mut needle_dir {
                *v /= nd_norm;
            }

            let mut q_group = vec![0.0f32; GQA_RATIO * HD];
            for g in 0..GQA_RATIO {
                for d in 0..HD {
                    q_group[g * HD + d] =
                        0.85 * needle_dir[d] + 0.15 * rng.next_normal() / (HD as f32).sqrt();
                }
            }

            let mut scores_a100 = Vec::with_capacity(NUM_BLOCKS);
            let mut scores_a025 = Vec::with_capacity(NUM_BLOCKS);
            let mut scores_sphere = Vec::with_capacity(NUM_BLOCKS);

            for b in 0..NUM_BLOCKS {
                // Heterogeneous 192-dim NoPE token spread in [0.95, 1.80] (mean ~1.375)
                // calibrated so E[k_rad_nope] / E[|k_mid_nope|] ~= 2.7x.
                let nope_spread = if b == needle_block {
                    1.15
                } else {
                    0.95 + 0.85 * rng.next_open_unit()
                };

                let mut block_keys = vec![0.0f32; 16 * HD];
                for t in 0..16 {
                    for d in 0..D_ROPE {
                        block_keys[t * HD + d] = channel_mean[d] + 0.35 * rng.next_normal();
                    }
                    for d in D_ROPE..HD {
                        block_keys[t * HD + d] = channel_mean[d] + nope_spread * rng.next_normal();
                    }
                }

                // Inject semantic needle span into `needle_block`.
                if b == needle_block {
                    for t in 2..12 {
                        for d in 0..HD {
                            block_keys[t * HD + d] += 8.5 * needle_dir[d];
                        }
                    }
                }

                let q_box = QuestAlphaBlockSummary::from_keys(&block_keys, 16, HD).unwrap();
                if trial == 0 {
                    let mid_abs_sum: f64 = q_box.k_mid[D_ROPE..]
                        .iter()
                        .map(|v| f64::from(v.abs()))
                        .sum();
                    let rad_sum: f64 = q_box.k_rad[D_ROPE..].iter().map(|&v| f64::from(v)).sum();
                    ratio_accum += rad_sum / mid_abs_sum.max(1e-9);
                    ratio_blocks += 1;
                }

                let sphere = SphereBlockSummary::from_keys(&block_keys, 16, HD, D_ROPE).unwrap();
                scores_a100.push(
                    score_quest_alpha_gqa_group(&q_group, GQA_RATIO, HD, &q_box, 1.0).unwrap(),
                );
                scores_a025.push(
                    score_quest_alpha_gqa_group(&q_group, GQA_RATIO, HD, &q_box, 0.25).unwrap(),
                );
                scores_sphere.push(
                    score_sphere_gqa_group(
                        &q_group,
                        GQA_RATIO,
                        HD,
                        D_ROPE,
                        &sphere,
                        SPHERE_DEFAULT_BETA,
                    )
                    .unwrap(),
                );
            }

            let in_top_k = |scores: &[f32], target: usize| -> bool {
                let target_sc = scores[target];
                let strictly_higher = scores.iter().filter(|&&s| s > target_sc).count();
                strictly_higher < TOP_K
            };
            if in_top_k(&scores_a100, needle_block) {
                hits_alpha_100 += 1;
            }
            if in_top_k(&scores_a025, needle_block) {
                hits_alpha_025 += 1;
            }
            if in_top_k(&scores_sphere, needle_block) {
                hits_sphere_010 += 1;
            }
        }

        let mean_nope_ratio = ratio_accum / (ratio_blocks as f64);
        assert!(
            (2.3..=3.1).contains(&mean_nope_ratio),
            "expected ~2.7x NoPE rad/|mid| ratio, got {mean_nope_ratio:.3}"
        );

        let recall_a100 = (hits_alpha_100 as f64) / (TRIALS as f64);
        let recall_a025 = (hits_alpha_025 as f64) / (TRIALS as f64);
        let recall_sphere = (hits_sphere_010 as f64) / (TRIALS as f64);

        assert!(
            recall_a100 < 0.40,
            "unweighted Quest (alpha=1.0) should fail (< 40% Top-8 recall), got {:.1}%",
            recall_a100 * 100.0
        );
        assert!(
            recall_a025 > 0.95,
            "shrunk Quest-alpha (alpha=0.25) must achieve > 95% Top-8 recall, got {:.1}%",
            recall_a025 * 100.0
        );
        assert!(
            recall_sphere > 0.95,
            "SphereIndex (beta=0.10) must achieve > 95% Top-8 recall, got {:.1}%",
            recall_sphere * 100.0
        );
    }

    #[test]
    fn one_hop_successor_cofetch_is_non_cascading_and_preserves_static_cap() {
        // Resident window W = 384 tokens -> cap_blocks = 24 (4 sinks + 4 middle + 16 local).
        let cfg = SparseDecodePlanConfig {
            resident_tokens: 384,
            sink_blocks: 4,
            local_blocks: 16,
            beta: SPHERE_DEFAULT_BETA,
            agg: KvHeadAggregation::Sum,
        };
        let num_blocks = 64usize;
        // Reverse-mapped physical IDs (`1000 + b * 3`) to verify physical table lookup.
        let dense_bt: Vec<u32> = (0..num_blocks as u32).map(|b| 1000 + b * 3).collect();

        // Middle blocks are [4 .. 48). Spike ONLY block 20 (boundary needle spilling into 21),
        // plus one secondary needle at block 35.
        let mut raw_scores = vec![-5.0f32; num_blocks];
        raw_scores[20] = 42.0; // primary boundary needle start
        raw_scores[21] = -9.0; // low raw score on successor block 21 -> must be promoted by 1-hop!
        raw_scores[22] = -8.0; // 2 hops away -> MUST NOT cascade!
        raw_scores[35] = 15.0; // secondary needle -> promotes 36 as the 4th middle slot!
        raw_scores[36] = -7.0;

        // Partial tail block: 63 full blocks + 5 tail tokens = 1013 tokens.
        let seq_len = 63 * 16 + 5;
        let sel = select_sparse_block_table(&raw_scores, &dense_bt, seq_len, &cfg).unwrap();

        assert_eq!(sel.cap_blocks, 24);
        assert_eq!(sel.sparse_block_table.len(), 24);
        assert_eq!(sel.selected_logical_blocks.len(), 24);
        // Strictly ascending logical block order.
        for pair in sel.selected_logical_blocks.windows(2) {
            assert!(pair[0] < pair[1], "blocks not strictly ascending: {pair:?}");
        }
        // Sinks [0..4) retained.
        assert_eq!(&sel.selected_logical_blocks[0..4], &[0, 1, 2, 3]);
        // Middle top-4 must be exactly [20, 21, 35, 36] (22 NOT cascaded!).
        assert_eq!(&sel.selected_logical_blocks[4..8], &[20, 21, 35, 36]);
        assert!(!sel.selected_logical_blocks.contains(&22));
        // Local window [48..64) retained.
        let expected_local: Vec<u32> = (48..64).collect();
        assert_eq!(
            &sel.selected_logical_blocks[8..24],
            expected_local.as_slice()
        );
        // Physical block IDs match dense_bt[logical].
        for (&logical, &phys) in sel
            .selected_logical_blocks
            .iter()
            .zip(sel.sparse_block_table.iter())
        {
            assert_eq!(phys, 1000 + logical * 3);
        }
        // Effective sparse_seq_len preserves exact 5 tail tokens on the 24th block.
        assert_eq!(sel.sparse_seq_len, 23 * 16 + 5);

        // Also verify 1-ULP priority: when K_sparse == 1 (`W = 336` -> 21 blocks = 4 + 1 + 16),
        // `b* = 20` strictly beats `b* + 1 = 21` because `next_down(42.0) < 42.0`.
        let cfg_k1 = SparseDecodePlanConfig {
            resident_tokens: 336,
            ..cfg
        };
        let sel_k1 = select_sparse_block_table(&raw_scores, &dense_bt, seq_len, &cfg_k1).unwrap();
        assert_eq!(sel_k1.selected_logical_blocks.len(), 21);
        assert_eq!(sel_k1.selected_logical_blocks[4], 20);

        // Dense regime (`seq_len <= W`): returns `num_blocks` (< W/16) unchanged.
        let short_sel = select_sparse_block_table(&raw_scores, &dense_bt, 165, &cfg).unwrap();
        assert_eq!(short_sel.selected_logical_blocks.len(), 11);
        assert_eq!(short_sel.sparse_seq_len, 165);
    }

    #[test]
    fn sparse_prefill_planner_keeps_first_two_layers_dense_and_plans_128_token_tiles() {
        const HD: usize = 128;
        const D_ROPE: usize = 64;
        const NQ: usize = 4;
        const NKV: usize = 2;

        let mut rng = DetRng::new(0x55aa_1122_3344_6677);
        // W = 512 tokens (32 blocks = 4 sinks + 12 sparse + 16 local).
        let cfg = SparseDecodePlanConfig {
            resident_tokens: 512,
            sink_blocks: 4,
            local_blocks: 16,
            beta: SPHERE_DEFAULT_BETA,
            agg: KvHeadAggregation::Sum,
        };

        // Chunk starting at 1,024 tokens (64 prior sealed blocks) with length 300 tokens
        // (3 tiles: 128 + 128 + 44 tokens).
        let chunk_start = 1024u32;
        let chunk_len = 300u32;
        let prior_blocks = (chunk_start / 16) as usize;
        let total_blocks = (chunk_start + chunk_len).div_ceil(16) as usize;
        let dense_bt: Vec<u32> = (0..total_blocks as u32).map(|b| 500 + b).collect();

        // Build needle direction for tile 0 at prior block 25 (promoting 26 via 1-hop)
        // and needle direction for tile 1 at prior block 40 (promoting 41 via 1-hop).
        let mut dir_t0 = vec![0.0f32; HD];
        let mut dir_t1 = vec![0.0f32; HD];
        for d in 0..HD {
            dir_t0[d] = rng.next_normal();
            dir_t1[d] = rng.next_normal();
        }

        let mut summaries = Vec::with_capacity(prior_blocks * NKV);
        for b in 0..prior_blocks {
            for kv_h in 0..NKV {
                let mut keys = vec![0.0f32; 16 * HD];
                for t in 0..16 {
                    for d in 0..HD {
                        let mut v = 0.2 * rng.next_normal();
                        if b == 25 && kv_h == 0 {
                            v += 6.0 * dir_t0[d];
                        }
                        if b == 40 && kv_h == 1 {
                            v += 6.0 * dir_t1[d];
                        }
                        keys[t * HD + d] = v;
                    }
                }
                summaries.push(SphereBlockSummary::from_keys(&keys, 16, HD, D_ROPE).unwrap());
            }
        }

        let mut q_chunk = vec![0.0f32; (chunk_len as usize) * NQ * HD];
        for t in 0..(chunk_len as usize) {
            let dir = if t < 128 { &dir_t0 } else { &dir_t1 };
            for h in 0..NQ {
                for d in 0..HD {
                    q_chunk[(t * NQ + h) * HD + d] = dir[d] + 0.05 * rng.next_normal();
                }
            }
        }

        // 1. Layers 0 and 1 MUST stay dense regardless of chunk_start >= W.
        for dense_layer in [0usize, 1usize] {
            let plan = plan_sparse_prefill_chunk(
                dense_layer,
                chunk_start,
                chunk_len,
                &q_chunk,
                &summaries,
                &dense_bt,
                NQ,
                NKV,
                HD,
                D_ROPE,
                &cfg,
            )
            .unwrap();
            assert_eq!(
                plan,
                SparsePrefillChunkPlan::Dense {
                    reason: DensePrefillReason::InitialStabilizationLayer
                }
            );
        }

        // 2. Layer >= 2 with chunk_start < W MUST stay dense.
        let early_plan = plan_sparse_prefill_chunk(
            2, 256, chunk_len, &q_chunk, &summaries, &dense_bt, NQ, NKV, HD, D_ROPE, &cfg,
        )
        .unwrap();
        assert_eq!(
            early_plan,
            SparsePrefillChunkPlan::Dense {
                reason: DensePrefillReason::ChunkStartWithinResidentWindow
            }
        );

        // 3. Layer 2 with chunk_start = 1024 >= W = 512 builds 3 128-token tile plans.
        let sparse_plan = plan_sparse_prefill_chunk(
            2,
            chunk_start,
            chunk_len,
            &q_chunk,
            &summaries,
            &dense_bt,
            NQ,
            NKV,
            HD,
            D_ROPE,
            &cfg,
        )
        .unwrap();

        let SparsePrefillChunkPlan::Sparse {
            prior_sealed_blocks,
            tiles,
        } = sparse_plan
        else {
            panic!("expected SparsePrefillChunkPlan::Sparse");
        };
        assert_eq!(prior_sealed_blocks, 64);
        assert_eq!(tiles.len(), 3);

        assert_eq!(tiles[0].tile_token_start, 0);
        assert_eq!(tiles[0].tile_token_len, 128);
        assert_eq!(tiles[0].active_prior_logical_blocks.len(), 32); // W / 16 = 32
        assert!(tiles[0].active_prior_logical_blocks.contains(&25));
        assert!(tiles[0].active_prior_logical_blocks.contains(&26)); // 1-hop co-fetch!
        assert_eq!(tiles[0].tile_q_offset, 32 * 16);
        assert_eq!(tiles[0].tile_kv_len, 32 * 16 + 128);

        assert_eq!(tiles[1].tile_token_start, 128);
        assert_eq!(tiles[1].tile_token_len, 128);
        assert_eq!(tiles[1].active_prior_logical_blocks.len(), 32);
        assert!(tiles[1].active_prior_logical_blocks.contains(&40));
        assert!(tiles[1].active_prior_logical_blocks.contains(&41)); // 1-hop co-fetch!
        assert_eq!(tiles[1].tile_q_offset, 32 * 16 + 128);
        assert_eq!(tiles[1].tile_kv_len, 32 * 16 + 256);

        assert_eq!(tiles[2].tile_token_start, 256);
        assert_eq!(tiles[2].tile_token_len, 44);
        assert_eq!(tiles[2].tile_q_offset, 32 * 16 + 256);
        assert_eq!(tiles[2].tile_kv_len, 32 * 16 + 300);
    }

    #[test]
    fn env_config_parses_strictly_and_honors_hybrid_vs_dense_defaults() {
        let hybrid = SphereSparseEnvConfig::from_os_parts(None, None, None, 16).unwrap();
        assert_eq!(hybrid.sparse_attn, SphereSparseToggle::Disabled);
        assert_eq!(hybrid.sparse_prefill, SphereSparseToggle::Disabled);
        assert_eq!(hybrid.resident_tokens, 2048);

        let dense = SphereSparseEnvConfig::from_os_parts(None, None, None, 24).unwrap();
        assert_eq!(dense.resident_tokens, 4096);

        let custom = SphereSparseEnvConfig::from_os_parts(
            Some(OsStr::new("1")),
            Some(OsStr::new("1")),
            Some(OsStr::new("3072")),
            16,
        )
        .unwrap();
        assert!(custom.sparse_attn.is_enabled());
        assert!(custom.sparse_prefill.is_enabled());
        assert_eq!(custom.resident_tokens, 3072);
        assert_eq!(custom.resident_cap_blocks(), 192);

        for bad_flag in ["", "true", "false", "2", " 1", "01"] {
            assert!(
                SphereSparseToggle::parse_optional(SPHERE_SPARSE_ATTN_ENV, Some(bad_flag)).is_err(),
                "bad_flag={bad_flag:?}"
            );
        }
        for bad_w in ["", "0", "48", "2050", "-2048", " 2048", "9999999"] {
            assert!(
                parse_sphere_resident_tokens(Some(bad_w), 16).is_err(),
                "bad_w={bad_w:?}"
            );
        }
    }

    #[test]
    fn gpu_launchers_validate_and_dispatch_expected_abi_on_mock_backend() {
        let cu_src =
            include_str!("../../../../../kernels/gb10/common/sphere_index_sparse_sm120.cu");
        for sym in [
            "sphere_index_build_bf16_sm120",
            "sphere_index_update_paged_k_sm120",
            "sphere_index_mean_pool_q_tiles_sm120",
            "sphere_index_score_blocks_sm120",
            "sphere_index_select_block_table_sm120",
            "quest_alpha_score_bf16_sm120",
        ] {
            assert!(cu_src.contains(sym), "missing CUDA kernel {sym}");
        }

        let gpu = MockGpuBackend::new();
        let k = KernelHandle(1);
        let p = DevicePtr(0x1000);

        launch_sphere_index_build_bf16(&gpu, k, p, p, None, 8, 4, 256, 64, 0).unwrap();
        launch_sphere_index_update_paged_k(
            &gpu,
            k,
            &SphereUpdatePagedKArgs {
                k_cache: p,
                sphere_pool: p,
                block_tables: p,
                num_seqs: 1,
                max_blocks_per_seq: 128,
                num_kv_heads: 4,
                head_dim: 256,
                d_rope: 64,
                k_dtype: SpherePagedKDtype::Nvfp4,
                fp8_k_scale: 1.0,
                k_block_stride_bytes: 9216,
                nvfp4_data_bytes: 8192,
                num_phys_blocks: 512,
                scope: SphereUpdateScope::DeviceTailBlocks {
                    seq_lens_dev: p,
                    tail_blocks: 2,
                },
            },
            0,
        )
        .unwrap();
        launch_sphere_index_mean_pool_q_tiles(&gpu, k, p, p, 256, 24, 256, 6144, 128, 0).unwrap();
        launch_sphere_index_score_blocks(
            &gpu,
            k,
            &SphereScoreBlocksArgs {
                q: p,
                sphere_pool: p,
                block_tables: Some(p),
                scores_out: p,
                num_rows: 1,
                max_blocks_per_seq: 256,
                score_stride: 512,
                num_phys_blocks: 512,
                num_q_heads: 24,
                num_kv_heads: 4,
                head_dim: 256,
                d_rope: 64,
                q_stride: 6144,
                beta: SPHERE_DEFAULT_BETA,
                agg: KvHeadAggregation::Sum,
                table_sharing: SphereTableSharing::PerRow,
                seq_len_source: SphereSeqLenSource::Device {
                    seq_lens_dev: p,
                    max_blocks_upper_bound: 256,
                },
            },
            0,
        )
        .unwrap();
        launch_sphere_index_select_block_table(
            &gpu,
            k,
            &SphereSelectBlockTableArgs {
                scores: p,
                dense_block_tables: Some(p),
                sparse_block_tables: p,
                sparse_seq_lens: Some(p),
                num_rows: 1,
                dense_table_stride: 256,
                sparse_table_stride: 128,
                score_stride: 512,
                resident_cap_blocks: 128,
                sink_blocks: 4,
                local_blocks: 16,
                table_sharing: SphereTableSharing::PerRow,
                seq_len_source: SphereSeqLenSource::Device {
                    seq_lens_dev: p,
                    max_blocks_upper_bound: 256,
                },
                suffix_start_block: 0,
                suffix_max_blocks: 0,
            },
            0,
        )
        .unwrap();
        launch_quest_alpha_score_bf16(
            &gpu,
            k,
            p,
            p,
            None,
            p,
            64,
            24,
            4,
            256,
            0.25,
            KvHeadAggregation::Sum,
            0,
        )
        .unwrap();
        assert_eq!(gpu.launch_count(), 6);
    }
}
