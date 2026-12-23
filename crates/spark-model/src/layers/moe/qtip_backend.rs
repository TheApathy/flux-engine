// SPDX-License-Identifier: AGPL-3.0-only

//! Native **3.25-bpw Hadamard-64 QTIP (`L=16, V=2, HYB-2048`)** routed MoE runtime backend
//! for **`Qwen4-35B-A3B` (`H=2048, I=512, E=256, topk=8, L=40`)** and
//! **`Qwen3.8-Flash-Next` (`H=2560, I=640, E=512, topk=10, L=48`)**.
//!
//! Architecture & invariants:
//! - Activated by `ATLAS_QWEN4_QTIP_MOE_DIR=/path/to/qtip_sidecar` containing
//!   `q4_qtip_w13_optA_tp1.bin` and `q4_qtip_w2_353b_tp1.bin`.
//! - Stores per-layer resident GPU weights in a process-wide registry keyed by the layer's
//!   unique `shared_expert_gate.weight` `DevicePtr`, guarded by an `AtomicBool` fast path so
//!   non-QTIP models incur zero overhead and `MoeLayer::clone_for_loop_pass` shares the handle.
//! - Pre-allocates a single contiguous 256-byte-aligned GPU scratch slab (`~33.8 MiB` for
//!   `M <= 8192`) and resolves all CUDA kernel handles + the 1-KB `HYB-2048` LUT once at layer
//!   load time — **zero per-step `gpu.alloc()`, zero host syncs, zero `copy_d2h`**, 100%
//!   CUDA-graph-capturable.
//! - Dispatches the small-M (`M = 1..=64`) decode/verify kernels (`cnt == 1` warp-dot +
//!   `M_TILE in {8, 16, 24, 32}` TC `mma.m16n8k16`) and the prefill (`M = 65..=8192`)
//!   8-warp `PF64_8W` kernels with fused in-SMEM FP16 Hadamard-64 and `ld.global.cs` weight loads.
//! - Preserves Qwen4 top-k routing weights (`norm_topk_prob`), shared-expert execution,
//!   sigmoid-gated shared-expert blend (`shared_expert_gate`), and EP all-reduce identically.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};
use parking_lot::RwLock;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::{MoeLayer, ops};
use crate::layer::ForwardContext;

/// Environment variable pointing to the directory containing the QTIP MoE sidecar `.bin` files.
pub(crate) const QTIP_MOE_DIR_ENV: &str = "ATLAS_QWEN4_QTIP_MOE_DIR";
/// Optional comma-separated list of layer indices (or inclusive `a-b` ranges) to keep
/// in native NVFP4 instead of loading QTIP 3.25-bpw routed experts (e.g. `0-3,39`).
pub(crate) const QTIP_SKIP_LAYERS_ENV: &str = "ATLAS_QWEN4_QTIP_SKIP_LAYERS";
/// When set to `1`/`true`/`on`, keeps native NVFP4 routed experts resident for
/// `W4A8` prefill (`M > 64`) while routing decode/verify (`M <= 64`) through QTIP.
pub(crate) const QTIP_DECODE_ONLY_ENV: &str = "ATLAS_QWEN4_QTIP_DECODE_ONLY";
/// Canonical W13 (`gate_up_proj`) sidecar filename inside `ATLAS_QWEN4_QTIP_MOE_DIR`.
pub(crate) const QTIP_W13_FILENAME: &str = "q4_qtip_w13_optA_tp1.bin";
/// Canonical W2 (`down_proj`) sidecar filename inside `ATLAS_QWEN4_QTIP_MOE_DIR`.
pub(crate) const QTIP_W2_FILENAME: &str = "q4_qtip_w2_353b_tp1.bin";
/// Native safetensors tensor name for the 1-KB `HYB-2048` `__half2` LUT (`[1024]` `U8`).
pub(crate) const QTIP_LUT_TENSOR_NAME: &str = "qtip.hyb2048_lut";
/// Per-layer native safetensors tensor name for routed `W13_q` (`U8`).
#[must_use]
pub(crate) fn qtip_w13_q_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w13_q")
}
/// Per-layer native safetensors tensor name for routed `W13_rs` (`U8`, raw IEEE-754 fp16).
#[must_use]
pub(crate) fn qtip_w13_rs_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w13_rs")
}
/// Per-layer native safetensors tensor name for routed `W2_q` (`U8`).
#[must_use]
pub(crate) fn qtip_w2_q_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w2_q")
}
/// Per-layer native safetensors tensor name for routed `W2_rs` (`U8`, raw IEEE-754 fp16).
#[must_use]
pub(crate) fn qtip_w2_rs_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w2_rs")
}
/// CUDA module name containing QTIP extension kernels (Theorems #4, #9, #10, #12).
pub(crate) const QTIP_EXT_CUDA_MODULE: &str = "qwen4_qtip_moe_ext";
/// Global safetensors tensor name for the 8-KB warp-tANS table (`U32 [2048]`, Theorem #9).
pub(crate) const QTIP_TANS_TABLE_TENSOR_NAME: &str = "qtip.tans_table";
/// Global safetensors tensor name for per-layer Bennett 16-entry FP16 LUT (`F16 [L, 16]`, Theorem #12).
pub(crate) const QTIP_BENNETT_LUT_TENSOR_NAME: &str = "qtip.bennett_per_layer_lut";
/// Per-layer variable-rate `bits_x2` vector (`U8 [num_experts]`, Theorem #4).
#[must_use]
pub(crate) fn qtip_expert_bits_x2_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_expert_bits_x2")
}
/// Per-layer variable-rate `W13_q` expert byte offsets (`U64 [num_experts + 1]`, Theorem #4).
#[must_use]
pub(crate) fn qtip_w13_expert_offsets_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w13_expert_offsets")
}
/// Per-layer variable-rate `W2_q` expert byte offsets (`U64 [num_experts + 1]`, Theorem #4).
#[must_use]
pub(crate) fn qtip_w2_expert_offsets_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w2_expert_offsets")
}
/// Per-layer tANS compressed `W13` bitstream (`U8`, Theorem #9).
#[must_use]
pub(crate) fn qtip_w13_tans_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w13_tans")
}
/// Per-layer tANS tile byte offsets for `W13` (`U32 [N_tiles + 1]`, Theorem #9).
#[must_use]
pub(crate) fn qtip_w13_tans_offsets_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w13_tans_offsets")
}
/// Per-layer tANS compressed `W2` bitstream (`U8`, Theorem #9).
#[must_use]
pub(crate) fn qtip_w2_tans_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w2_tans")
}
/// Per-layer tANS tile byte offsets for `W2` (`U32 [N_tiles + 1]`, Theorem #9).
#[must_use]
pub(crate) fn qtip_w2_tans_offsets_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w2_tans_offsets")
}
/// Per-layer shared-centroid `W13` matrix (`BF16 [2 * I_r, H]`, Theorem #10).
#[must_use]
pub(crate) fn qtip_w13_centroid_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w13_centroid")
}
/// Per-layer shared-centroid `W2` matrix (`BF16 [H, I_r]`, Theorem #10).
#[must_use]
pub(crate) fn qtip_w2_centroid_tensor_name(layer_prefix: &str) -> String {
    format!("{layer_prefix}.mlp.experts.qtip_w2_centroid")
}

/// Canonical `Qwen4-35B-A3B` routed MoE dimensions.
pub(crate) const QTIP_QWEN4_HIDDEN: usize = 2048;
pub(crate) const QTIP_QWEN4_INTER: usize = 512;
pub(crate) const QTIP_QWEN4_EXPERTS: usize = 256;
pub(crate) const QTIP_QWEN4_TOP_K: usize = 8;
pub(crate) const QTIP_QWEN4_LAYERS: usize = 40;
pub(crate) const QTIP_QWEN4_HAD_SIZE: usize = 64;
/// Maximum layer index supported by the 64-bit QTIP skip-layer mask
/// (covers both 40-layer Qwen4-35B-A3B and 48-layer Qwen3.8-Flash-Next).
pub(crate) const QTIP_MAX_LAYERS: usize = 64;

/// Parameterized QTIP MoE geometry covering both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QtipMoeGeometry {
    pub num_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub num_routed: usize,
    pub top_k: usize,
}

impl QtipMoeGeometry {
    pub const QWEN4_35B: Self = Self {
        num_layers: QTIP_QWEN4_LAYERS,
        hidden: QTIP_QWEN4_HIDDEN,
        inter: QTIP_QWEN4_INTER,
        num_routed: QTIP_QWEN4_EXPERTS,
        top_k: QTIP_QWEN4_TOP_K,
    };

    pub const QWEN38_FLASH_NEXT: Self = Self {
        num_layers: 48,
        hidden: 2560,
        inter: 640,
        num_routed: 512,
        top_k: 10,
    };

    /// Match a supported QTIP MoE geometry from `(num_layers, hidden, inter, num_routed)`.
    #[must_use]
    pub const fn match_dims(
        num_layers: usize,
        hidden: usize,
        inter: usize,
        num_routed: usize,
    ) -> Option<Self> {
        if num_layers == Self::QWEN4_35B.num_layers
            && hidden == Self::QWEN4_35B.hidden
            && inter == Self::QWEN4_35B.inter
            && num_routed == Self::QWEN4_35B.num_routed
        {
            Some(Self::QWEN4_35B)
        } else if num_layers == Self::QWEN38_FLASH_NEXT.num_layers
            && hidden == Self::QWEN38_FLASH_NEXT.hidden
            && inter == Self::QWEN38_FLASH_NEXT.inter
            && num_routed == Self::QWEN38_FLASH_NEXT.num_routed
        {
            Some(Self::QWEN38_FLASH_NEXT)
        } else {
            None
        }
    }

    /// Match a supported QTIP MoE geometry from runtime dispatch dimensions
    /// `(hidden, inter, num_routed, top_k)`.
    #[must_use]
    pub const fn match_runtime(
        hidden: usize,
        inter: usize,
        num_routed: usize,
        top_k: usize,
    ) -> Option<Self> {
        if hidden == Self::QWEN4_35B.hidden
            && inter == Self::QWEN4_35B.inter
            && num_routed == Self::QWEN4_35B.num_routed
            && top_k == Self::QWEN4_35B.top_k
        {
            Some(Self::QWEN4_35B)
        } else if hidden == Self::QWEN38_FLASH_NEXT.hidden
            && inter == Self::QWEN38_FLASH_NEXT.inter
            && num_routed == Self::QWEN38_FLASH_NEXT.num_routed
            && top_k == Self::QWEN38_FLASH_NEXT.top_k
        {
            Some(Self::QWEN38_FLASH_NEXT)
        } else {
            None
        }
    }

    /// Expected binary sidecar header byte size (`64 + 1024 + num_layers * 24`).
    #[must_use]
    pub const fn header_bytes(self) -> usize {
        64 + 1024 + self.num_layers * 24
    }

    /// Expected `W13` payload byte size (`num_routed + 1` experts) for `bits_x2`.
    #[must_use]
    pub const fn w13_layer_bytes(self, bits_x2: u32) -> usize {
        let experts = self.num_routed + 1;
        let u4_pair = (2 * bits_x2) as usize;
        let q_bytes = experts * (self.inter / 16) * (self.hidden / 16) * u4_pair * 16;
        let rs_bytes = experts * (self.inter / 16) * 32 * 2;
        q_bytes + rs_bytes
    }

    /// Expected `W2` payload byte size (`num_routed + 1` experts) for `bits_x2`.
    #[must_use]
    pub const fn w2_layer_bytes(self, bits_x2: u32) -> usize {
        let experts = self.num_routed + 1;
        let u4_pair = (2 * bits_x2) as usize;
        let q_bytes = experts * (self.hidden / 32) * (self.inter / 16) * u4_pair * 16;
        let rs_bytes = experts * self.hidden * 2;
        q_bytes + rs_bytes
    }
}
pub(crate) const QTIP_QWEN4_MAX_PREFILL_ROWS: usize = 8192;
pub(crate) const QTIP_SMALL_M_MAX_ROWS: usize = 64;
pub(crate) const QTIP_MIN_BITS_X2: u32 = 4;
pub(crate) const QTIP_MAX_BITS_X2: u32 = 10;

const QTIP_CUDA_MODULE: &str = "qwen4_qtip_moe";
const QTIP_ALIGN_BYTES: usize = 256;
const QTIP_PF64_M_TILE: usize = 64;
const QTIP_LUT_ENTRIES: usize = 256;
const QTIP_SMALL_M_TILES: [u32; 4] = [8, 16, 24, 32];
const QTIP_BITS_X2_TABLE: [u32; 7] = [4, 5, 6, 7, 8, 9, 10];

/// Resolves `ATLAS_QWEN4_QTIP_MOE_DIR` when set and non-empty.
#[must_use]
pub(crate) fn qtip_moe_dir_from_env() -> Option<PathBuf> {
    std::env::var_os(QTIP_MOE_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Parses a comma-separated layer skip list (`"0,1,39"` or `"0-3,39"`) into a 64-bit mask.
pub(crate) fn parse_qtip_skip_layers(spec: &str) -> Result<u64> {
    let mut mask = 0u64;
    for raw in spec.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = item.split_once('-') {
            let start: usize = start_s
                .trim()
                .parse()
                .with_context(|| format!("{QTIP_SKIP_LAYERS_ENV}: invalid range start {item:?}"))?;
            let end: usize = end_s
                .trim()
                .parse()
                .with_context(|| format!("{QTIP_SKIP_LAYERS_ENV}: invalid range end {item:?}"))?;
            ensure!(
                start <= end && end < QTIP_MAX_LAYERS,
                "{QTIP_SKIP_LAYERS_ENV}: range {item:?} out of bounds 0..{}",
                QTIP_MAX_LAYERS
            );
            for l in start..=end {
                mask |= 1u64 << l;
            }
        } else {
            let idx: usize = item
                .parse()
                .with_context(|| format!("{QTIP_SKIP_LAYERS_ENV}: invalid layer index {item:?}"))?;
            ensure!(
                idx < QTIP_MAX_LAYERS,
                "{QTIP_SKIP_LAYERS_ENV}: layer index {idx} out of bounds 0..{}",
                QTIP_MAX_LAYERS
            );
            mask |= 1u64 << idx;
        }
    }
    Ok(mask)
}

/// Resolves `ATLAS_QWEN4_QTIP_SKIP_LAYERS` into a bitmask of layers kept in NVFP4.
pub(crate) fn qtip_skip_layers_mask_from_env() -> Result<u64> {
    match std::env::var(QTIP_SKIP_LAYERS_ENV) {
        Ok(spec) if !spec.trim().is_empty() => parse_qtip_skip_layers(&spec),
        _ => Ok(0),
    }
}

/// Returns `true` when `ATLAS_QWEN4_QTIP_DECODE_ONLY` keeps native NVFP4 routed
/// experts for prefill (`M > 64`) and restricts QTIP to decode/verify (`M <= 64`).
#[inline]
#[must_use]
pub(crate) fn qtip_decode_only_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var(QTIP_DECODE_ONLY_ENV)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
    })
}

/// Returns `<dir>/q4_qtip_w13_optA_tp1.bin`.
#[must_use]
pub(crate) fn qtip_w13_file_path(dir: &Path) -> PathBuf {
    dir.join(QTIP_W13_FILENAME)
}

/// Returns `<dir>/q4_qtip_w2_353b_tp1.bin`.
#[must_use]
pub(crate) fn qtip_w2_file_path(dir: &Path) -> PathBuf {
    dir.join(QTIP_W2_FILENAME)
}

/// Returns `true` when both canonical QTIP sidecar `.bin` files exist under `dir`.
#[must_use]
pub(crate) fn qtip_sidecar_files_present(dir: &Path) -> bool {
    qtip_w13_file_path(dir).is_file() && qtip_w2_file_path(dir).is_file()
}

/// Validates that `bits_x2` is supported by the compiled QTIP CUDA kernels (`4..=7`).
///
/// # Errors
///
/// Returns an error if `bits_x2` is outside `4..=7`.
pub(crate) fn bits_x2_table_index(bits_x2: u32) -> Result<usize> {
    ensure!(
        (QTIP_MIN_BITS_X2..=QTIP_MAX_BITS_X2).contains(&bits_x2),
        "unsupported QTIP bits_x2={bits_x2} (expected {QTIP_MIN_BITS_X2}..={QTIP_MAX_BITS_X2})"
    );
    Ok((bits_x2 - QTIP_MIN_BITS_X2) as usize)
}

/// Exact byte count of routed `W13_q` (`[E, I/16, H/16, 2 * bits_x2]` `uint4`).
///
/// # Errors
///
/// Returns an error if geometry is misaligned, `bits_x2` is unsupported, or arithmetic overflows.
pub(crate) fn qtip_w13_routed_q_bytes(
    num_experts: usize,
    hidden: usize,
    inter: usize,
    bits_x2: u32,
) -> Result<usize> {
    let _ = bits_x2_table_index(bits_x2)?;
    ensure!(
        num_experts > 0
            && hidden > 0
            && hidden.is_multiple_of(QTIP_QWEN4_HAD_SIZE)
            && inter > 0
            && inter.is_multiple_of(16),
        "QTIP W13 requires positive num_experts ({num_experts}), hidden ({hidden} % {QTIP_QWEN4_HAD_SIZE} == 0), and inter ({inter} % 16 == 0)"
    );
    let n_blks = inter / 16;
    let k_blks = hidden / 16;
    let u4_pair = (2 * bits_x2) as usize;
    num_experts
        .checked_mul(n_blks)
        .and_then(|v| v.checked_mul(k_blks))
        .and_then(|v| v.checked_mul(u4_pair))
        .and_then(|v| v.checked_mul(16))
        .context("QTIP W13_q byte count overflow")
}

/// Exact byte count of routed `W13_rs` (`[E, I/16, 32]` `__half`).
///
/// # Errors
///
/// Returns an error if geometry is misaligned or arithmetic overflows.
pub(crate) fn qtip_w13_routed_rs_bytes(num_experts: usize, inter: usize) -> Result<usize> {
    ensure!(
        num_experts > 0 && inter > 0 && inter.is_multiple_of(16),
        "QTIP W13_rs requires positive num_experts ({num_experts}) and inter ({inter}) divisible by 16"
    );
    let n_blks = inter / 16;
    num_experts
        .checked_mul(n_blks)
        .and_then(|v| v.checked_mul(32))
        .and_then(|v| v.checked_mul(2))
        .context("QTIP W13_rs byte count overflow")
}

/// Exact byte count of routed `W2_q` (`[E, H/32, I/16, 2 * bits_x2]` `uint4`).
///
/// # Errors
///
/// Returns an error if geometry is misaligned, `bits_x2` is unsupported, or arithmetic overflows.
pub(crate) fn qtip_w2_routed_q_bytes(
    num_experts: usize,
    hidden: usize,
    inter: usize,
    bits_x2: u32,
) -> Result<usize> {
    let _ = bits_x2_table_index(bits_x2)?;
    ensure!(
        num_experts > 0
            && hidden > 0
            && hidden.is_multiple_of(32)
            && inter > 0
            && inter.is_multiple_of(QTIP_QWEN4_HAD_SIZE),
        "QTIP W2 requires num_experts={num_experts}, hidden={hidden} (% 32 == 0), inter={inter} (% 64 == 0)"
    );
    let h_blks = hidden / 32;
    let g_down = inter / 16;
    let u4_pair = (2 * bits_x2) as usize;
    num_experts
        .checked_mul(h_blks)
        .and_then(|v| v.checked_mul(g_down))
        .and_then(|v| v.checked_mul(u4_pair))
        .and_then(|v| v.checked_mul(16))
        .context("QTIP W2_q byte count overflow")
}

/// Exact byte count of routed `W2_rs` (`[E, H]` `__half`).
///
/// # Errors
///
/// Returns an error if geometry is zero or arithmetic overflows.
pub(crate) fn qtip_w2_routed_rs_bytes(num_experts: usize, hidden: usize) -> Result<usize> {
    ensure!(
        num_experts > 0 && hidden > 0,
        "QTIP W2_rs requires positive num_experts ({num_experts}) and hidden ({hidden})"
    );
    num_experts
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(2))
        .context("QTIP W2_rs byte count overflow")
}

/// Infers `bits_x2` (`4..=8`) from a routed `W13_q` byte count and validates exact divisibility.
///
/// # Errors
///
/// Returns an error if geometry is invalid or `byte_len` does not match any supported `bits_x2`.
pub(crate) fn qtip_infer_bits_x2_from_w13_bytes(
    num_experts: usize,
    hidden: usize,
    inter: usize,
    byte_len: usize,
) -> Result<u32> {
    let unit = qtip_w13_routed_q_bytes(num_experts, hidden, inter, 4)? / 4;
    ensure!(
        unit > 0 && byte_len.is_multiple_of(unit),
        "QTIP W13_q byte_len={byte_len} is not a multiple of unit={unit}"
    );
    let bits_x2 = u32::try_from(byte_len / unit).context("QTIP W13_q bits_x2 overflow")?;
    let _ = bits_x2_table_index(bits_x2)?;
    Ok(bits_x2)
}

/// Infers `bits_x2` (`4..=8`) from a routed `W2_q` byte count and validates exact divisibility.
///
/// # Errors
///
/// Returns an error if geometry is invalid or `byte_len` does not match any supported `bits_x2`.
pub(crate) fn qtip_infer_bits_x2_from_w2_bytes(
    num_experts: usize,
    hidden: usize,
    inter: usize,
    byte_len: usize,
) -> Result<u32> {
    let unit = qtip_w2_routed_q_bytes(num_experts, hidden, inter, 4)? / 4;
    ensure!(
        unit > 0 && byte_len.is_multiple_of(unit),
        "QTIP W2_q byte_len={byte_len} is not a multiple of unit={unit}"
    );
    let bits_x2 = u32::try_from(byte_len / unit).context("QTIP W2_q bits_x2 overflow")?;
    let _ = bits_x2_table_index(bits_x2)?;
    Ok(bits_x2)
}

#[inline]
const fn align_up(offset: usize, align: usize) -> usize {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

/// Byte offsets within the pre-allocated contiguous QTIP scratch slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QtipScratchLayout {
    pub(crate) max_rows: usize,
    pub(crate) max_picks: usize,
    pub(crate) small_m_picks: usize,
    pub(crate) max_pf_tiles: usize,
    pub(crate) x_had_h2_off: usize,
    pub(crate) x_had_sc_off: usize,
    pub(crate) inter_f32_off: usize,
    pub(crate) inter_amax_off: usize,
    pub(crate) active_exps_off: usize,
    pub(crate) active_offsets_off: usize,
    pub(crate) num_active_off: usize,
    pub(crate) exp_counts_off: usize,
    pub(crate) exp_toks_off: usize,
    pub(crate) exp_slots_off: usize,
    pub(crate) exp_wts_off: usize,
    pub(crate) pf_tiles_off: usize,
    pub(crate) y_base_w13_off: usize,
    pub(crate) z_bar_off: usize,
    pub(crate) total_bytes: usize,
}

impl QtipScratchLayout {
    /// Computes deterministic 256-byte-aligned scratch offsets for
    /// `(max_rows, hidden, inter, num_experts, top_k)`.
    ///
    /// # Errors
    ///
    /// Returns an error if any dimension is zero, misaligned to Had-64 geometry, or overflows.
    pub(crate) fn compute(
        max_rows: usize,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            max_rows > 0 && hidden > 0 && inter > 0 && num_experts > 0 && top_k > 0,
            "QTIP scratch dimensions must be positive"
        );
        ensure!(
            hidden.is_multiple_of(QTIP_QWEN4_HAD_SIZE) && inter.is_multiple_of(QTIP_QWEN4_HAD_SIZE),
            "QTIP scratch requires hidden ({hidden}) and inter ({inter}) divisible by {QTIP_QWEN4_HAD_SIZE}"
        );
        let max_picks = max_rows
            .checked_mul(top_k)
            .context("QTIP scratch max_picks overflow")?;
        let small_m_rows = max_rows.min(QTIP_SMALL_M_MAX_ROWS);
        let small_m_picks = small_m_rows
            .checked_mul(top_k)
            .context("QTIP scratch small_m_picks overflow")?;
        // Worst-case `M_TILE=64` tile count across `num_experts` experts with `max_picks` rows:
        // sum_e ceil(cnt_e / 64) <= floor(max_picks / 64) + num_experts.
        let max_pf_tiles = (max_picks / QTIP_PF64_M_TILE)
            .checked_add(num_experts)
            .context("QTIP scratch max_pf_tiles overflow")?;

        let mut cur = 0usize;
        let mut alloc = |bytes: usize| -> Result<usize> {
            let off = align_up(cur, QTIP_ALIGN_BYTES);
            cur = off
                .checked_add(bytes.max(QTIP_ALIGN_BYTES))
                .context("QTIP scratch byte offset overflow")?;
            Ok(off)
        };

        // `[max_rows, hidden / 2]` `__half2` (4 bytes each = `hidden * 2` bytes/row).
        let x_had_h2_off = alloc(
            max_rows
                .checked_mul(hidden)
                .and_then(|v| v.checked_mul(2))
                .context("x_had_h2 size overflow")?,
        )?;
        let x_had_sc_off = alloc(max_rows.checked_mul(4).context("x_had_sc size overflow")?)?;
        let inter_f32_off = alloc(
            small_m_picks
                .checked_mul(inter)
                .and_then(|v| v.checked_mul(4))
                .context("inter_f32 size overflow")?,
        )?;
        let inter_amax_off = alloc(
            small_m_picks
                .checked_mul(4)
                .context("inter_amax size overflow")?,
        )?;
        let active_exps_off = alloc(
            num_experts
                .checked_mul(4)
                .context("active_exps size overflow")?,
        )?;
        let active_offsets_off = alloc(
            num_experts
                .checked_mul(4)
                .context("active_offsets size overflow")?,
        )?;
        let num_active_off = alloc(4)?;
        let exp_counts_off = alloc(
            num_experts
                .checked_mul(4)
                .context("exp_counts size overflow")?,
        )?;
        let exp_toks_off = alloc(max_picks.checked_mul(4).context("exp_toks size overflow")?)?;
        let exp_slots_off = alloc(
            max_picks
                .checked_mul(4)
                .context("exp_slots size overflow")?,
        )?;
        let exp_wts_off = alloc(max_picks.checked_mul(4).context("exp_wts size overflow")?)?;
        let pf_tiles_off = alloc(
            max_pf_tiles
                .checked_mul(8)
                .context("pf_tiles size overflow")?,
        )?;
        let y_base_w13_off = alloc(
            small_m_rows
                .checked_mul(2)
                .and_then(|v| v.checked_mul(inter))
                .and_then(|v| v.checked_mul(4))
                .context("y_base_w13 size overflow")?,
        )?;
        let z_bar_off = alloc(
            small_m_rows
                .checked_mul(inter)
                .and_then(|v| v.checked_mul(4))
                .context("z_bar size overflow")?,
        )?;
        let total_bytes = align_up(cur, QTIP_ALIGN_BYTES);

        Ok(Self {
            max_rows,
            max_picks,
            small_m_picks,
            max_pf_tiles,
            x_had_h2_off,
            x_had_sc_off,
            inter_f32_off,
            inter_amax_off,
            active_exps_off,
            active_offsets_off,
            num_active_off,
            exp_counts_off,
            exp_toks_off,
            exp_slots_off,
            exp_wts_off,
            pf_tiles_off,
            y_base_w13_off,
            z_bar_off,
            total_bytes,
        })
    }
}

/// Optional theorem-extension pointers attached to a QTIP MoE layer (Theorems #4, #9, #10, #12).
#[derive(Debug, Clone, Default)]
pub(crate) struct QtipLayerExtensions {
    pub(crate) expert_bits_x2: Option<DevicePtr>,
    pub(crate) w13_expert_offsets: Option<DevicePtr>,
    pub(crate) w2_expert_offsets: Option<DevicePtr>,
    pub(crate) w13_tans: Option<DevicePtr>,
    pub(crate) w13_tans_offsets: Option<DevicePtr>,
    pub(crate) w2_tans: Option<DevicePtr>,
    pub(crate) w2_tans_offsets: Option<DevicePtr>,
    pub(crate) d_tans_table: Option<DevicePtr>,
    pub(crate) w13_centroid: Option<DevicePtr>,
    pub(crate) w2_centroid: Option<DevicePtr>,
    pub(crate) bennett_lut16: Option<DevicePtr>,
}

impl QtipLayerExtensions {
    #[inline]
    #[must_use]
    pub(crate) const fn is_varrate(&self) -> bool {
        self.expert_bits_x2.is_some()
            && self.w13_expert_offsets.is_some()
            && self.w2_expert_offsets.is_some()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_tans(&self) -> bool {
        self.w13_tans.is_some()
            && self.w13_tans_offsets.is_some()
            && self.w2_tans.is_some()
            && self.w2_tans_offsets.is_some()
            && self.d_tans_table.is_some()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_centroid(&self) -> bool {
        self.w13_centroid.is_some() && self.w2_centroid.is_some()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_bennett(&self) -> bool {
        self.bennett_lut16.is_some()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn requires_small_m(&self) -> bool {
        self.is_varrate() || self.is_tans() || self.has_centroid() || self.has_bennett()
    }
}

/// Resident GPU 3.25-bpw Hadamard-64 QTIP routed experts for one `Qwen4-35B-A3B` MoE layer.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct QtipQwen4RoutedExperts {
    pub(crate) layer_idx: usize,
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_size: usize,
    pub(crate) w13_bits_x2: u32,
    pub(crate) w2_bits_x2: u32,
    pub(crate) w13_q: DevicePtr,
    pub(crate) w13_rs: DevicePtr,
    pub(crate) w2_q: DevicePtr,
    pub(crate) w2_rs: DevicePtr,
    pub(crate) total_device_bytes: usize,
    /// When `true`, no base FP8/NVFP4 routed experts are resident for this layer, so
    /// QTIP handles prefill (`M > 64`) unconditionally even if `ATLAS_QWEN4_QTIP_DECODE_ONLY=1`.
    pub(crate) standalone_prefill: bool,
    pub(crate) extensions: QtipLayerExtensions,
}

#[derive(Clone, Copy)]
struct QtipQwen4Kernels {
    had64_prerot_k2048: KernelHandle,
    #[allow(dead_code)]
    build_buckets: KernelHandle,
    prerot_and_buckets: KernelHandle,
    buckets_from_offsets: KernelHandle,
    reduce_slots8_bf16: KernelHandle,
    reduce_slots8_blend_bf16: KernelHandle,
    /// Optional 0-SMEM/0-barrier `gatepre` twin (`qwen4_qtip_reduce_slots8_blend_gatepre_bf16`)
    /// consuming precomputed `[rows]` FP32 shared-expert gate scalars from `upmix_roof`.
    reduce_slots8_blend_gatepre_bf16: KernelHandle,
    /// Indexed by `[bits_idx (0..7 for bits_x2=4..=10)][mt_idx (0..4 for M_TILE=8,16,24,32)]`.
    stage1_small: [[KernelHandle; 4]; 7],
    /// Indexed by `[bits_idx (0..7 for bits_x2=4..=10)][mt_idx (0..4 for M_TILE=8,16,24,32)]`.
    stage2_small: [[KernelHandle; 4]; 7],
    /// Indexed by `[bits_idx (0..7 for bits_x2=4..=10)]`.
    stage1_pf64_8w: [KernelHandle; 7],
    /// Indexed by `[bits_idx (0..7 for bits_x2=4..=10)]`.
    stage2_pf64_8w: [KernelHandle; 7],
}

#[derive(Clone, Copy)]
struct QtipRuntimeState {
    geom: QtipMoeGeometry,
    kernels: QtipQwen4Kernels,
    d_lut256: DevicePtr,
    lut_checksum: u64,
    scratch_base: DevicePtr,
    layout: QtipScratchLayout,
}

impl QtipRuntimeState {
    #[inline]
    fn x_had_h2(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.x_had_h2_off)
    }

    #[inline]
    fn x_had_sc(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.x_had_sc_off)
    }

    #[inline]
    fn inter_f32(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.inter_f32_off)
    }

    #[inline]
    fn inter_amax(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.inter_amax_off)
    }

    #[inline]
    fn active_exps(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.active_exps_off)
    }

    #[inline]
    fn active_offsets(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.active_offsets_off)
    }

    #[inline]
    fn num_active(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.num_active_off)
    }

    #[inline]
    fn exp_counts(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_counts_off)
    }

    #[inline]
    fn exp_toks(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_toks_off)
    }

    #[inline]
    fn exp_slots(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_slots_off)
    }

    #[inline]
    fn exp_wts(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_wts_off)
    }

    #[inline]
    fn pf_tiles(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.pf_tiles_off)
    }

    #[inline]
    fn y_base_w13(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.y_base_w13_off)
    }

    #[inline]
    fn z_bar(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.z_bar_off)
    }
}

#[derive(Clone, Copy)]
struct QtipExtKernels {
    stage1_varrate: [KernelHandle; 2],
    stage2_varrate: [KernelHandle; 2],
    stage1_tans: [[KernelHandle; 2]; 7],
    stage2_tans: [[KernelHandle; 2]; 7],
    centroid_w13_bf16: KernelHandle,
    centroid_w2_zsum_f32: KernelHandle,
    centroid_w2_add_bf16: KernelHandle,
    stage1_centroid: [[KernelHandle; 2]; 5],
    stage1_bennett: [[KernelHandle; 2]; 2],
    stage2_bennett: [[KernelHandle; 2]; 2],
}

static QTIP_EXT_KERNELS: OnceLock<QtipExtKernels> = OnceLock::new();

pub(crate) fn ensure_qtip_ext_ready(gpu: &dyn GpuBackend) -> Result<()> {
    if QTIP_EXT_KERNELS.get().is_some() {
        return Ok(());
    }
    let req = |name: &str| -> Result<KernelHandle> {
        gpu.kernel(QTIP_EXT_CUDA_MODULE, name)
            .with_context(|| format!("missing CUDA kernel {QTIP_EXT_CUDA_MODULE}::{name}"))
    };
    let mut stage1_varrate = [KernelHandle(0); 2];
    let mut stage2_varrate = [KernelHandle(0); 2];
    for (mi, mt) in [8u32, 16u32].into_iter().enumerate() {
        stage1_varrate[mi] = req(&format!("qwen4_qtip_stage1_varrate_m{mt}"))?;
        stage2_varrate[mi] = req(&format!("qwen4_qtip_stage2_varrate_m{mt}"))?;
    }
    let mut stage1_tans = [[KernelHandle(0); 2]; 7];
    let mut stage2_tans = [[KernelHandle(0); 2]; 7];
    for (bi, &bits_x2) in QTIP_BITS_X2_TABLE.iter().enumerate() {
        for (mi, mt) in [8u32, 16u32].into_iter().enumerate() {
            stage1_tans[bi][mi] = req(&format!("qwen4_qtip_stage1_tans_b{bits_x2}_m{mt}"))?;
            stage2_tans[bi][mi] = req(&format!("qwen4_qtip_stage2_tans_b{bits_x2}_m{mt}"))?;
        }
    }
    let mut stage1_centroid = [[KernelHandle(0); 2]; 5];
    for (bi, bits_x2) in (4u32..=8).enumerate() {
        for (mi, mt) in [8u32, 16u32].into_iter().enumerate() {
            stage1_centroid[bi][mi] = req(&format!("qwen4_qtip_stage1_centroid_b{bits_x2}_m{mt}"))?;
        }
    }
    let mut stage1_bennett = [[KernelHandle(0); 2]; 2];
    let mut stage2_bennett = [[KernelHandle(0); 2]; 2];
    for (bi, bits) in [3u32, 4u32].into_iter().enumerate() {
        for (mi, mt) in [8u32, 16u32].into_iter().enumerate() {
            stage1_bennett[bi][mi] = req(&format!("qwen4_qtip_stage1_bennett_b{bits}_m{mt}"))?;
            stage2_bennett[bi][mi] = req(&format!("qwen4_qtip_stage2_bennett_b{bits}_m{mt}"))?;
        }
    }
    let ext = QtipExtKernels {
        stage1_varrate,
        stage2_varrate,
        stage1_tans,
        stage2_tans,
        centroid_w13_bf16: req("qwen4_qtip_centroid_w13_bf16")?,
        centroid_w2_zsum_f32: req("qwen4_qtip_centroid_w2_zsum_f32")?,
        centroid_w2_add_bf16: req("qwen4_qtip_centroid_w2_add_bf16")?,
        stage1_centroid,
        stage1_bennett,
        stage2_bennett,
    };
    let _ = QTIP_EXT_KERNELS.set(ext);
    Ok(())
}

/// Builds a validated [`super::qtip_tc_verify::GroupedTcVerifyPlan`] for a
/// QTIP Bennett-LUT Stage-1 (`W13`) layer geometry (`N = 2 * inter_size`,
/// `K = hidden_size`, per-row scale `group_size = hidden_size`).
///
/// # Errors
///
/// Returns [`super::qtip_tc_verify::TcVerifyRejectReason`] if `rows` is outside
/// `2..=16`, `w13_bits_x2` is not 3-bit (`6`) or 4-bit (`8`), or geometry/stride
/// invariants are violated.
pub(crate) fn bennett_stage1_grouped_tc_plan(
    qtip: &QtipQwen4RoutedExperts,
    rows: usize,
    max_active_experts: usize,
) -> std::result::Result<
    super::qtip_tc_verify::GroupedTcVerifyPlan,
    super::qtip_tc_verify::TcVerifyRejectReason,
> {
    let bits = match qtip.w13_bits_x2 {
        6 => 3u8,
        8 => 4u8,
        other => {
            return Err(
                super::qtip_tc_verify::TcVerifyRejectReason::UnsupportedBits {
                    bits: (other / 2) as u8,
                },
            );
        }
    };
    let n_cols = qtip.inter_size.saturating_mul(2);
    let k_dim = qtip.hidden_size;
    let q_stride =
        qtip_w13_routed_q_bytes(1, k_dim, qtip.inter_size, qtip.w13_bits_x2).unwrap_or(0) as u64;
    let s_stride = (qtip_w13_routed_rs_bytes(1, qtip.inter_size).unwrap_or(0) / 2) as u64;
    super::qtip_tc_verify::GroupedTcVerifyPlan::try_new(
        rows,
        max_active_experts,
        n_cols,
        k_dim,
        k_dim,
        bits,
        q_stride,
        s_stride,
    )
}

/// Builds a validated [`super::qtip_tc_verify::GroupedTcVerifyPlan`] for a
/// QTIP Bennett-LUT Stage-2 (`W2`) layer geometry (`N = hidden_size`,
/// `K = inter_size`, per-row scale `group_size = inter_size`).
///
/// # Errors
///
/// Returns [`super::qtip_tc_verify::TcVerifyRejectReason`] if `rows` is outside
/// `2..=16`, `w2_bits_x2` is not 3-bit (`6`) or 4-bit (`8`), or geometry/stride
/// invariants are violated.
pub(crate) fn bennett_stage2_grouped_tc_plan(
    qtip: &QtipQwen4RoutedExperts,
    rows: usize,
    max_active_experts: usize,
) -> std::result::Result<
    super::qtip_tc_verify::GroupedTcVerifyPlan,
    super::qtip_tc_verify::TcVerifyRejectReason,
> {
    let bits = match qtip.w2_bits_x2 {
        6 => 3u8,
        8 => 4u8,
        other => {
            return Err(
                super::qtip_tc_verify::TcVerifyRejectReason::UnsupportedBits {
                    bits: (other / 2) as u8,
                },
            );
        }
    };
    let n_cols = qtip.hidden_size;
    let k_dim = qtip.inter_size;
    let q_stride = qtip_w2_routed_q_bytes(1, n_cols, k_dim, qtip.w2_bits_x2).unwrap_or(0) as u64;
    let s_stride = (qtip_w2_routed_rs_bytes(1, n_cols).unwrap_or(0) / 2) as u64;
    super::qtip_tc_verify::GroupedTcVerifyPlan::try_new(
        rows,
        max_active_experts,
        n_cols,
        k_dim,
        k_dim,
        bits,
        q_stride,
        s_stride,
    )
}

/// Dispatches an unfused Bennett-LUT grouped MoE projection straight to
/// `bennett3/4_moe_grouped_tc_gemm_m16_bf16` when `ATLAS_QTIP_TC_VERIFY=1`
/// and `plan` is valid, without altering QTIP's fused SwiGLU / Had-64 path.
///
/// Returns `Ok(false)` with zero overhead when `ATLAS_QTIP_TC_VERIFY` is off
/// or the Blackwell TC kernels are unavailable on `gpu`.
///
/// # Errors
///
/// Propagates any CUDA kernel launch error from `gpu`.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn try_bennett_tc_grouped_proj(
    gpu: &dyn GpuBackend,
    plan: &super::qtip_tc_verify::GroupedTcVerifyPlan,
    worklist: super::qtip_tc_verify::GroupedMoeWorklist,
    w_q: DevicePtr,
    w_scales_fp16: DevicePtr,
    lut16_fp16: DevicePtr,
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    stream: u64,
) -> Result<bool> {
    if !super::qtip_tc_verify::env_enabled_cached() {
        return Ok(false);
    }
    super::qtip_tc_verify::try_launch_grouped_bennett_tc_gemm(
        gpu,
        plan,
        worklist,
        w_q,
        w_scales_fp16,
        lut16_fp16,
        x_bf16,
        y_bf16,
        stream,
    )
}

fn bennett_bits_index(bits_x2: u32) -> Result<usize> {
    match bits_x2 {
        6 => Ok(0),
        8 => Ok(1),
        _ => anyhow::bail!(
            "Bennett QTIP extension only supports 3/4-bit (bits_x2 in {{6, 8}}), got {bits_x2}"
        ),
    }
}

fn centroid_bits_index(bits_x2: u32) -> Result<usize> {
    match bits_x2 {
        4..=8 => Ok((bits_x2 - 4) as usize),
        _ => {
            anyhow::bail!("Shared-centroid QTIP extension supports bits_x2 in 4..=8, got {bits_x2}")
        }
    }
}

pub(crate) fn qtip_bennett_per_layer_check(
    lut_bytes: usize,
    num_layers: usize,
    w13_bits_x2: u32,
    w2_bits_x2: u32,
) -> Result<()> {
    let expected = num_layers
        .checked_mul(32)
        .context("Bennett per-layer LUT byte size overflow")?;
    ensure!(
        lut_bytes == expected,
        "{QTIP_BENNETT_LUT_TENSOR_NAME} byte length mismatch: got {lut_bytes}, expected {expected}"
    );
    let _ = bennett_bits_index(w13_bits_x2)?;
    let _ = bennett_bits_index(w2_bits_x2)?;
    Ok(())
}

static QTIP_RUNTIME_STATE: OnceLock<QtipRuntimeState> = OnceLock::new();
static QTIP_ANY_ATTACHED: AtomicBool = AtomicBool::new(false);
static QTIP_LAYER_REGISTRY: OnceLock<RwLock<HashMap<u64, Arc<QtipQwen4RoutedExperts>>>> =
    OnceLock::new();
static QTIP_PREFILL_RECEIPT_LOGGED: AtomicBool = AtomicBool::new(false);
static QTIP_VERIFY_RECEIPT_LOGGED: AtomicBool = AtomicBool::new(false);

fn layer_registry() -> &'static RwLock<HashMap<u64, Arc<QtipQwen4RoutedExperts>>> {
    QTIP_LAYER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn fnv1a_u32_slice(words: &[u32; QTIP_LUT_ENTRIES]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn upload_lut256(gpu: &dyn GpuBackend, lut: &[u32; QTIP_LUT_ENTRIES]) -> Result<DevicePtr> {
    let mut bytes = Vec::with_capacity(QTIP_LUT_ENTRIES * 4);
    for &w in lut {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let ptr = gpu.alloc(bytes.len().max(QTIP_ALIGN_BYTES))?;
    if let Err(err) = gpu.copy_h2d(&bytes, ptr) {
        let _ = gpu.free(ptr);
        return Err(err);
    }
    Ok(ptr)
}

#[inline]
const fn small_m_tile_index(rows: usize) -> usize {
    if rows <= 8 {
        0
    } else {
        // Use M_TILE=16 (index 1) across 9..=64 (including C=4/C=8 batched verify)
        // for 2x higher SM occupancy than M_TILE=32 while preserving exact c0 looping.
        1
    }
}

/// Initializes the shared QTIP GPU runtime state (kernels, 1-KB `HYB-2048` LUT, and the
/// single pre-allocated `M <= 8192` Had-64 + bucketer + `PF64_8W` scratch slab).
///
/// Called eagerly during layer loading so forward passes and CUDA graph capture perform
/// zero allocations, zero kernel lookups, and zero host transfers.
///
/// # Errors
///
/// Returns an error if any required `qwen4_qtip_moe` kernel is missing, LUT mismatches an
/// already-initialized runtime, or GPU allocation fails.
pub(crate) fn ensure_qtip_runtime_ready(
    gpu: &dyn GpuBackend,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
    lut_hyb2048: &[u32; QTIP_LUT_ENTRIES],
) -> Result<()> {
    let geom =
        QtipMoeGeometry::match_runtime(hidden, inter, num_experts, top_k).with_context(|| {
            format!(
                "QTIP runtime requires Qwen4-35B-A3B (H=2048, I=512, E=256, top_k=8) or \
                 Qwen3.8-Flash-Next (H=2560, I=640, E=512, top_k=10), \
                 got (H={hidden}, I={inter}, E={num_experts}, top_k={top_k})"
            )
        })?;
    let lut_checksum = fnv1a_u32_slice(lut_hyb2048);
    if let Some(existing) = QTIP_RUNTIME_STATE.get() {
        ensure!(
            existing.geom == geom,
            "QTIP runtime geometry mismatch across sidecar loads: initialized={:?}, requested={geom:?}",
            existing.geom
        );
        ensure!(
            existing.layout.max_rows >= QTIP_QWEN4_MAX_PREFILL_ROWS,
            "QTIP runtime scratch already initialized with insufficient max_rows"
        );
        ensure!(
            existing.lut_checksum == lut_checksum,
            "QTIP HYB-2048 LUT checksum mismatch across sidecar loads"
        );
        return Ok(());
    }

    let req = |name: &str| -> Result<KernelHandle> {
        gpu.kernel(QTIP_CUDA_MODULE, name)
            .with_context(|| format!("missing CUDA kernel {QTIP_CUDA_MODULE}::{name}"))
    };

    let mut stage1_small = [[KernelHandle(0); 4]; 7];
    let mut stage2_small = [[KernelHandle(0); 4]; 7];
    let mut stage1_pf64_8w = [KernelHandle(0); 7];
    let mut stage2_pf64_8w = [KernelHandle(0); 7];
    for (bi, &bits_x2) in QTIP_BITS_X2_TABLE.iter().enumerate() {
        for (mi, &mt) in QTIP_SMALL_M_TILES.iter().enumerate() {
            stage1_small[bi][mi] = req(&format!("qwen4_qtip_stage1_b{bits_x2}_m{mt}"))?;
            stage2_small[bi][mi] = req(&format!("qwen4_qtip_stage2_b{bits_x2}_m{mt}"))?;
            let _ = gpu.set_kernel_preferred_shared_memory_carveout(stage1_small[bi][mi], 100);
            let _ = gpu.set_kernel_preferred_shared_memory_carveout(stage2_small[bi][mi], 100);
        }
        stage1_pf64_8w[bi] = req(&format!("qwen4_qtip_stage1_pf64_8w_b{bits_x2}"))?;
        stage2_pf64_8w[bi] = req(&format!("qwen4_qtip_stage2_pf64_8w_b{bits_x2}"))?;
        let _ = gpu.set_kernel_preferred_shared_memory_carveout(stage1_pf64_8w[bi], 100);
        let _ = gpu.set_kernel_preferred_shared_memory_carveout(stage2_pf64_8w[bi], 100);
    }

    let kernels = QtipQwen4Kernels {
        had64_prerot_k2048: req("qwen4_qtip_had64_prerot_k2048")?,
        build_buckets: req("qwen4_qtip_build_buckets")?,
        prerot_and_buckets: req("qwen4_qtip_prerot_and_buckets")?,
        buckets_from_offsets: req("qwen4_qtip_buckets_from_offsets")?,
        reduce_slots8_bf16: req("qwen4_qtip_reduce_slots8_bf16")?,
        reduce_slots8_blend_bf16: req("qwen4_qtip_reduce_slots8_blend_bf16")?,
        reduce_slots8_blend_gatepre_bf16: crate::layers::try_kernel(
            gpu,
            "qwen4_qtip_moe",
            "qwen4_qtip_reduce_slots8_blend_gatepre_bf16",
        ),
        stage1_small,
        stage2_small,
        stage1_pf64_8w,
        stage2_pf64_8w,
    };

    let layout = QtipScratchLayout::compute(
        QTIP_QWEN4_MAX_PREFILL_ROWS,
        hidden,
        inter,
        num_experts,
        top_k,
    )?;

    let d_lut256 = upload_lut256(gpu, lut_hyb2048)?;
    let scratch_base = match gpu.alloc(layout.total_bytes) {
        Ok(p) => p,
        Err(err) => {
            let _ = gpu.free(d_lut256);
            return Err(err);
        }
    };
    if let Err(err) = gpu.memset(scratch_base, 0, layout.total_bytes) {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(d_lut256);
        return Err(err);
    }

    let state = QtipRuntimeState {
        geom,
        kernels,
        d_lut256,
        lut_checksum,
        scratch_base,
        layout,
    };

    if QTIP_RUNTIME_STATE.set(state).is_err() {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(d_lut256);
    } else {
        tracing::info!(
            "QWEN4_QTIP_RUNTIME_READY scratch_mib={:.2} max_rows={} max_picks={} max_pf_tiles={}",
            layout.total_bytes as f64 / (1024.0 * 1024.0),
            layout.max_rows,
            layout.max_picks,
            layout.max_pf_tiles,
        );
    }
    Ok(())
}

fn runtime_state_ready() -> Result<QtipRuntimeState> {
    QTIP_RUNTIME_STATE
        .get()
        .copied()
        .context("QTIP runtime scratch was not initialized at layer load time")
}

/// Registers a `QtipQwen4RoutedExperts` handle under `layer_key`.
///
/// # Errors
///
/// Returns an error if `layer_key` is null.
pub(crate) fn register_qtip_layer(
    layer_key: DevicePtr,
    experts: Arc<QtipQwen4RoutedExperts>,
) -> Result<()> {
    ensure!(
        !layer_key.is_null(),
        "cannot register QTIP routed experts under a null layer key"
    );
    layer_registry().write().insert(layer_key.0, experts);
    QTIP_ANY_ATTACHED.store(true, Ordering::Release);
    Ok(())
}

/// Fast-path lookup for a layer's attached `QtipQwen4RoutedExperts`.
#[inline]
#[must_use]
pub(crate) fn lookup_qtip_layer(layer_key: DevicePtr) -> Option<Arc<QtipQwen4RoutedExperts>> {
    if !QTIP_ANY_ATTACHED.load(Ordering::Acquire) || layer_key.is_null() {
        return None;
    }
    layer_registry().read().get(&layer_key.0).cloned()
}

/// Returns `true` when at least one QTIP routed MoE layer (native safetensors or sidecar)
/// has been attached in the current process.
#[inline]
#[must_use]
pub(crate) fn qtip_any_attached() -> bool {
    QTIP_ANY_ATTACHED.load(Ordering::Acquire)
}

impl MoeLayer {
    #[inline]
    fn qtip_layer_key(&self) -> DevicePtr {
        self.weights.shared_expert_gate.weight
    }

    /// Attaches loaded 3.25-bpw Hadamard-64 QTIP routed experts to this `MoeLayer`.
    ///
    /// # Errors
    ///
    /// Returns an error if `self.weights.shared_expert_gate.weight` is null.
    pub(crate) fn attach_qtip_routed(&self, experts: Arc<QtipQwen4RoutedExperts>) -> Result<()> {
        register_qtip_layer(self.qtip_layer_key(), experts)
    }

    /// Returns the attached QTIP routed experts for this layer, if any.
    #[inline]
    #[must_use]
    pub(crate) fn qtip_routed(&self) -> Option<Arc<QtipQwen4RoutedExperts>> {
        lookup_qtip_layer(self.qtip_layer_key())
    }

    /// Returns `true` when non-QTIP routed experts (FP8 or NVFP4) are resident for verify.
    #[inline]
    #[must_use]
    pub(crate) fn has_resident_verify_routed(&self) -> bool {
        self.has_fp8_routed()
            || self
                .weights
                .experts
                .first()
                .is_some_and(|e| !e.gate_proj.weight.is_null())
            || self.gate_ptrs_t.is_some()
    }

    /// Estimated device bytes of resident non-QTIP routed verify experts (`0` if standalone).
    #[must_use]
    pub(crate) fn resident_verify_routed_bytes(&self, hidden: usize, inter: usize) -> usize {
        let ne = self.weights.experts.len();
        if ne == 0 || hidden == 0 || inter == 0 {
            return 0;
        }
        if self.has_fp8_routed() {
            ne.saturating_mul(3)
                .saturating_mul(hidden)
                .saturating_mul(inter)
        } else if self
            .weights
            .experts
            .first()
            .is_some_and(|e| !e.gate_proj.weight.is_null())
            || self.gate_ptrs_t.is_some()
        {
            let elems = hidden.saturating_mul(inter);
            let per_proj = (elems / 2).saturating_add(elems / 16);
            ne.saturating_mul(3).saturating_mul(per_proj)
        } else {
            0
        }
    }

    /// Returns QTIP experts respecting Theorem #25 active `QuantViewMode` (`VerifyExactDense`
    /// toggles back to resident NVFP4/FP8 experts when `standalone_prefill == false`).
    #[inline]
    #[must_use]
    pub(crate) fn qtip_routed_for_active_view(&self) -> Option<Arc<QtipQwen4RoutedExperts>> {
        let qtip = self.qtip_routed()?;
        if crate::speculative_quant_verify::current_quant_view_mode()
            == Some(crate::speculative_quant_verify::QuantViewMode::VerifyExactDense)
            && !qtip.standalone_prefill
            && self.has_resident_verify_routed()
        {
            return None;
        }
        Some(qtip)
    }

    /// Returns `true` when this layer executes routed experts via Hadamard-64 QTIP.
    #[inline]
    #[must_use]
    pub(crate) fn has_qtip_routed(&self) -> bool {
        self.qtip_routed().is_some()
    }

    /// Returns the attached QTIP routed experts for prefill dispatch (disabled when
    /// `ATLAS_QWEN4_QTIP_DECODE_ONLY=1` routes prefill through resident NVFP4/FP8 experts,
    /// unless this layer is standalone QTIP with no base routed experts resident).
    #[inline]
    #[must_use]
    pub(crate) fn qtip_prefill(&self) -> Option<Arc<QtipQwen4RoutedExperts>> {
        let experts = self.qtip_routed()?;
        if experts.standalone_prefill || !qtip_decode_only_enabled() {
            Some(experts)
        } else {
            None
        }
    }

    /// Returns `true` when `forward_qtip_prefill_compact` can dispatch `qtip`
    /// cleanly for `rows` without exceeding the `QTIP_SMALL_M_MAX_ROWS` (64)
    /// limit of small-M QTIP extension kernels or requiring centroid fusion.
    #[must_use]
    pub(crate) fn qtip_compact_eligible(qtip: &QtipQwen4RoutedExperts, rows: usize) -> bool {
        !qtip.extensions.requires_small_m()
            || (!qtip.extensions.has_centroid() && rows <= QTIP_SMALL_M_MAX_ROWS)
    }

    /// Returns `true` when this layer routes prefill (`M > 64`) through QTIP.
    #[inline]
    #[must_use]
    pub(crate) fn has_qtip_prefill(&self) -> bool {
        self.qtip_prefill().is_some()
    }

    /// Executes the shared expert for `rows` tokens into `shared_down_out`, supporting
    /// `shared_bf16`, transposed NVFP4 (`shared_*_t` / `fast_v2`), and untransposed NVFP4.
    #[allow(clippy::too_many_arguments)]
    fn run_qtip_shared_expert(
        &self,
        input: DevicePtr,
        shared_gate_out: DevicePtr,
        shared_up_out: DevicePtr,
        shared_down_out: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let shared_inter = ctx.config.shared_expert_intermediate_size;
        if shared_inter == 0 {
            return Ok(());
        }
        let h = ctx.config.hidden_size;
        if let Some(ref sh) = self.weights.shared_bf16 {
            return self.shared_verify_rows_bf16(
                sh,
                ctx,
                input,
                shared_gate_out,
                shared_up_out,
                shared_down_out,
                rows as u32,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }
        if let (Some(sg), Some(su), Some(sd)) =
            (&self.shared_gate_t, &self.shared_up_t, &self.shared_down_t)
        {
            if (2..=256).contains(&rows)
                && !input.is_null()
                && input.0.is_multiple_of(16)
                && !shared_gate_out.is_null()
                && shared_gate_out.0.is_multiple_of(16)
                && !shared_down_out.is_null()
                && shared_down_out.0.is_multiple_of(16)
                && crate::layers::qwen4_fast_proj::shared_expert_nvfp4_t_fast_v2_available(
                    ctx.gpu, rows,
                )
                && crate::layers::qwen4_fast_proj::try_shared_expert_nvfp4_t_fast_v2(
                    ctx.gpu,
                    input,
                    sg,
                    su,
                    sd,
                    shared_gate_out,
                    shared_down_out,
                    rows,
                    shared_inter,
                    h,
                    stream,
                )?
            {
                return Ok(());
            }
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                input,
                sg,
                shared_gate_out,
                rows as u32,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                input,
                su,
                shared_up_out,
                rows as u32,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.moe_act_mul,
                shared_gate_out,
                shared_up_out,
                shared_gate_out,
                (rows * shared_inter) as u32,
                stream,
            )?;
            return ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                shared_gate_out,
                sd,
                shared_down_out,
                rows as u32,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }

        ensure!(
            !self.weights.shared_expert.gate_proj.is_null()
                && !self.weights.shared_expert.up_proj.is_null()
                && !self.weights.shared_expert.down_proj.is_null(),
            "QTIP shared expert has neither shared_bf16 nor live NVFP4 weights"
        );
        if rows == 1 {
            ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                input,
                &self.weights.shared_expert.gate_proj,
                shared_gate_out,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                input,
                &self.weights.shared_expert.up_proj,
                shared_up_out,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.moe_act_mul,
                shared_gate_out,
                shared_up_out,
                shared_gate_out,
                shared_inter as u32,
                stream,
            )?;
            return ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                shared_gate_out,
                &self.weights.shared_expert.down_proj,
                shared_down_out,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            input,
            &self.weights.shared_expert.gate_proj,
            shared_gate_out,
            rows as u32,
            shared_inter as u32,
            h as u32,
            stream,
        )?;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            input,
            &self.weights.shared_expert.up_proj,
            shared_up_out,
            rows as u32,
            shared_inter as u32,
            h as u32,
            stream,
        )?;
        ops::silu_mul(
            ctx.gpu,
            self.moe_act_mul,
            shared_gate_out,
            shared_up_out,
            shared_gate_out,
            (rows * shared_inter) as u32,
            stream,
        )?;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            shared_gate_out,
            &self.weights.shared_expert.down_proj,
            shared_down_out,
            rows as u32,
            h as u32,
            shared_inter as u32,
            stream,
        )
    }

    /// Launches standalone Had-64 input pre-rotation (`K = 2048`) into `rt.x_had_h2()`.
    fn launch_qtip_had64_prerot(
        rt: &QtipRuntimeState,
        input: DevicePtr,
        rows: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, rt.kernels.had64_prerot_k2048)
            .grid([rows as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(input)
            .arg_ptr(rt.x_had_h2())
            .arg_ptr(rt.x_had_sc())
            .arg_i32(rows as i32)
            .launch(stream)
    }

    /// Launches QTIP Stage 1 (`W13`) + Stage 2 (`W2`) using pre-rotated inputs in `rt.x_had_h2()`.
    ///
    /// - For `rows <= 64`: dispatches the fast small-M `M_TILE in {8, 16, 24, 32}` kernels
    ///   (`cnt == 1` warp-dot + TC `mma.m16n8k16`) using FP32 `inter_f32` + `inter_amax`.
    /// - For `rows >= 65`: dispatches the 8-warp `PF64_8W` kernels with fused in-SMEM FP16
    ///   Hadamard-64 into `inter_had_buf` (`ctx.buffers.expert_gate_out()`).
    /// - When `exp_wts_opt` is `DevicePtr::NULL`, Stage 2 writes unweighted sorted rows directly
    ///   to `out_bf16[(off_base + c) * 2048 + h]` (prefill ABI). Otherwise, Stage 2 multiplies by
    ///   `exp_wts` and scatters to `out_bf16[(tok * 8 + slt) * 2048 + h]` (decode/verify ABI).
    #[allow(clippy::too_many_arguments)]
    fn launch_qtip_gemms(
        qtip: &QtipQwen4RoutedExperts,
        rt: &QtipRuntimeState,
        input: DevicePtr,
        exp_toks: DevicePtr,
        exp_slots_opt: DevicePtr,
        exp_wts_opt: DevicePtr,
        inter_had_buf: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        picks: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let w13_bi = bits_x2_table_index(qtip.w13_bits_x2)?;
        let w2_bi = bits_x2_table_index(qtip.w2_bits_x2)?;
        let inter_i32 = qtip.inter_size as i32;
        let n_blks_i32 = (qtip.inter_size / 16) as i32;
        let ext = &qtip.extensions;

        if rows <= QTIP_SMALL_M_MAX_ROWS {
            ensure!(
                picks <= rt.layout.small_m_picks,
                "QTIP small-M picks={picks} exceeds small_m_picks={}",
                rt.layout.small_m_picks,
            );
            let max_e = qtip.num_experts.min(picks) as u32;
            let mt_idx = small_m_tile_index(rows);
            let ext_kernels = if ext.requires_small_m() {
                Some(
                    QTIP_EXT_KERNELS
                        .get()
                        .copied()
                        .context("QTIP extension kernels not initialized")?,
                )
            } else {
                None
            };

            // 2a. Small-M Stage 1 (`W13` + SwiGLU + `inter_amax`).
            if let (Some(ek), Some(bennett_lut)) = (ext_kernels, ext.bennett_lut16) {
                if (super::qtip_tc_verify::TC_VERIFY_MIN_M..=super::qtip_tc_verify::TC_VERIFY_MAX_M)
                    .contains(&rows)
                    && super::qtip_tc_verify::env_enabled_cached()
                {
                    let tc_ready = super::qtip_tc_verify::preflight_tc_verify(gpu);
                    if tc_ready
                        && let (Ok(plan_w13), Ok(plan_w2)) = (
                            bennett_stage1_grouped_tc_plan(qtip, rows, max_e as usize),
                            bennett_stage2_grouped_tc_plan(qtip, rows, max_e as usize),
                        )
                    {
                        static LOGGED_GROUPED_TC: std::sync::Once = std::sync::Once::new();
                        LOGGED_GROUPED_TC.call_once(|| {
                            tracing::info!(
                                layer = qtip.layer_idx,
                                m = plan_w13.max_m_rows(),
                                w13_n = plan_w13.n_cols(),
                                w13_k = plan_w13.k_dim(),
                                w13_bits = plan_w13.kernel().bits(),
                                w13_kernel = plan_w13.symbol_name(),
                                w2_n = plan_w2.n_cols(),
                                w2_k = plan_w2.k_dim(),
                                w2_bits = plan_w2.kernel().bits(),
                                w2_kernel = plan_w2.symbol_name(),
                                max_active_experts = plan_w13.max_active_experts(),
                                "grouped TC Bennett-LUT verification plan admitted (keeping fused SwiGLU/Had-64 QTIP numerical path)"
                            );
                        });
                    }
                }
                let b1_idx = bennett_bits_index(qtip.w13_bits_x2)?;
                KernelLaunch::new(gpu, ek.stage1_bennett[b1_idx][mt_idx])
                    .grid([n_blks_i32 as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.x_had_h2())
                    .arg_ptr(rt.x_had_sc())
                    .arg_ptr(qtip.w13_q)
                    .arg_ptr(qtip.w13_rs)
                    .arg_ptr(bennett_lut)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_i32(inter_i32)
                    .arg_i32(n_blks_i32)
                    .launch(stream)?;
            } else if let (Some(ek), true) = (ext_kernels, ext.is_varrate()) {
                KernelLaunch::new(gpu, ek.stage1_varrate[mt_idx])
                    .grid([n_blks_i32 as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.x_had_h2())
                    .arg_ptr(rt.x_had_sc())
                    .arg_ptr(qtip.w13_q)
                    .arg_ptr(ext.w13_expert_offsets.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(ext.expert_bits_x2.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(qtip.w13_rs)
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_i32(inter_i32)
                    .arg_i32(n_blks_i32)
                    .launch(stream)?;
            } else if let (Some(ek), true) = (ext_kernels, ext.is_tans()) {
                KernelLaunch::new(gpu, ek.stage1_tans[w13_bi][mt_idx])
                    .grid([n_blks_i32 as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.x_had_h2())
                    .arg_ptr(rt.x_had_sc())
                    .arg_ptr(ext.w13_tans.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(ext.w13_tans_offsets.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(ext.d_tans_table.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(qtip.w13_rs)
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_i32(inter_i32)
                    .arg_i32(n_blks_i32)
                    .launch(stream)?;
            } else if let (Some(ek), true) = (ext_kernels, ext.has_centroid()) {
                let c1_idx = centroid_bits_index(qtip.w13_bits_x2)?;
                KernelLaunch::new(gpu, ek.centroid_w13_bf16)
                    .grid([(2 * qtip.inter_size) as u32, rows as u32, 1])
                    .block([128, 1, 1])
                    .arg_ptr(input)
                    .arg_ptr(ext.w13_centroid.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(rt.y_base_w13())
                    .arg_i32(rows as i32)
                    .arg_i32(inter_i32)
                    .launch(stream)?;
                KernelLaunch::new(gpu, ek.stage1_centroid[c1_idx][mt_idx])
                    .grid([n_blks_i32 as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.x_had_h2())
                    .arg_ptr(rt.x_had_sc())
                    .arg_ptr(qtip.w13_q)
                    .arg_ptr(qtip.w13_rs)
                    .arg_ptr(rt.y_base_w13())
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_i32(inter_i32)
                    .arg_i32(n_blks_i32)
                    .launch(stream)?;
            } else {
                KernelLaunch::new(gpu, rt.kernels.stage1_small[w13_bi][mt_idx])
                    .grid([n_blks_i32 as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.x_had_h2())
                    .arg_ptr(rt.x_had_sc())
                    .arg_ptr(qtip.w13_q)
                    .arg_ptr(qtip.w13_rs)
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_i32(inter_i32)
                    .arg_i32(n_blks_i32)
                    .launch(stream)?;
            }

            if let (Some(ek), true) = (ext_kernels, ext.has_centroid() && !exp_wts_opt.is_null()) {
                gpu.memset_async(rt.z_bar(), 0, rows * qtip.inter_size * 4, stream)?;
                KernelLaunch::new(gpu, ek.centroid_w2_zsum_f32)
                    .grid([picks as u32, 1, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(exp_toks)
                    .arg_ptr(exp_wts_opt)
                    .arg_ptr(rt.z_bar())
                    .arg_i32(picks as i32)
                    .arg_i32(rows as i32)
                    .arg_i32(inter_i32)
                    .launch(stream)?;
            }

            // 3a. Small-M Stage 2 (`W2` + in-warp Had-64; 128 output cols/CTA -> 16 for H=2048, 20 for H=2560).
            if let (Some(ek), Some(bennett_lut)) = (ext_kernels, ext.bennett_lut16) {
                let b2_idx = bennett_bits_index(qtip.w2_bits_x2)?;
                KernelLaunch::new(gpu, ek.stage2_bennett[b2_idx][mt_idx])
                    .grid([(qtip.hidden_size / 128) as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_ptr(qtip.w2_q)
                    .arg_ptr(qtip.w2_rs)
                    .arg_ptr(bennett_lut)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(exp_slots_opt)
                    .arg_ptr(exp_wts_opt)
                    .arg_ptr(out_bf16)
                    .arg_i32(inter_i32)
                    .launch(stream)
            } else if let (Some(ek), true) = (ext_kernels, ext.is_varrate()) {
                KernelLaunch::new(gpu, ek.stage2_varrate[mt_idx])
                    .grid([(qtip.hidden_size / 128) as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_ptr(qtip.w2_q)
                    .arg_ptr(ext.w2_expert_offsets.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(ext.expert_bits_x2.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(qtip.w2_rs)
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(exp_slots_opt)
                    .arg_ptr(exp_wts_opt)
                    .arg_ptr(out_bf16)
                    .arg_i32(inter_i32)
                    .launch(stream)
            } else if let (Some(ek), true) = (ext_kernels, ext.is_tans()) {
                KernelLaunch::new(gpu, ek.stage2_tans[w2_bi][mt_idx])
                    .grid([(qtip.hidden_size / 128) as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_ptr(ext.w2_tans.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(ext.w2_tans_offsets.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(ext.d_tans_table.unwrap_or(DevicePtr::NULL))
                    .arg_ptr(qtip.w2_rs)
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(exp_slots_opt)
                    .arg_ptr(exp_wts_opt)
                    .arg_ptr(out_bf16)
                    .arg_i32(inter_i32)
                    .launch(stream)
            } else {
                KernelLaunch::new(gpu, rt.kernels.stage2_small[w2_bi][mt_idx])
                    .grid([(qtip.hidden_size / 128) as u32, max_e, 1])
                    .block([128, 1, 1])
                    .arg_ptr(rt.inter_f32())
                    .arg_ptr(rt.inter_amax())
                    .arg_ptr(qtip.w2_q)
                    .arg_ptr(qtip.w2_rs)
                    .arg_ptr(rt.d_lut256)
                    .arg_ptr(rt.active_exps())
                    .arg_ptr(rt.active_offsets())
                    .arg_ptr(rt.num_active())
                    .arg_ptr(rt.exp_counts())
                    .arg_ptr(exp_toks)
                    .arg_ptr(exp_slots_opt)
                    .arg_ptr(exp_wts_opt)
                    .arg_ptr(out_bf16)
                    .arg_i32(inter_i32)
                    .launch(stream)
            }
        } else {
            ensure!(
                !ext.requires_small_m(),
                "QTIP extension layer {} requires rows <= {QTIP_SMALL_M_MAX_ROWS}, got rows={rows}",
                qtip.layer_idx
            );
            let n_pf64_slots = ((picks / QTIP_PF64_M_TILE) + qtip.num_experts) as u32;
            // 2b. Prefill 8-warp `PF64_8W` Stage 1 (`W13` + fused in-SMEM FP16 Had-64).
            KernelLaunch::new(gpu, rt.kernels.stage1_pf64_8w[w13_bi])
                .grid([(n_blks_i32 as u32).div_ceil(8), n_pf64_slots, 1])
                .block([256, 1, 1])
                .arg_ptr(rt.x_had_h2())
                .arg_ptr(rt.x_had_sc())
                .arg_ptr(qtip.w13_q)
                .arg_ptr(qtip.w13_rs)
                .arg_ptr(rt.d_lut256)
                .arg_ptr(rt.pf_tiles())
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(exp_toks)
                .arg_ptr(inter_had_buf)
                .arg_i32(inter_i32)
                .arg_i32(n_blks_i32)
                .launch(stream)?;

            // 3b. Prefill 8-warp `PF64_8W` Stage 2 (`W2`, `ld.global.cs`, double-buffered `cp.async`;
            // 256 output cols/CTA -> 8 for H=2048, 10 for H=2560).
            KernelLaunch::new(gpu, rt.kernels.stage2_pf64_8w[w2_bi])
                .grid([(qtip.hidden_size / 256) as u32, n_pf64_slots, 1])
                .block([256, 1, 1])
                .arg_ptr(inter_had_buf)
                .arg_ptr(qtip.w2_q)
                .arg_ptr(qtip.w2_rs)
                .arg_ptr(rt.d_lut256)
                .arg_ptr(rt.pf_tiles())
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(exp_toks)
                .arg_ptr(exp_slots_opt)
                .arg_ptr(exp_wts_opt)
                .arg_ptr(out_bf16)
                .arg_i32(inter_i32)
                .launch(stream)
        }
    }

    /// Prefill routed-MoE dispatch (`M = 1..=8192`) inside `forward_prefill_routed` /
    /// `run_qwen4_compact`.
    ///
    /// Reuses `expert_offsets` and `sorted_token_ids` produced by `moe_sort_by_expert` and
    /// writes unweighted BF16 sorted expert outputs directly into `ctx.buffers.expert_down_out()`
    /// so downstream `MoeCombine` / `moe_unpermute_reduce_indexed` and `moe_batched_blend`
    /// (shared expert + sigmoid gate) run unmodified.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions exceed pre-allocated scratch or any kernel launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_qtip_prefill_compact(
        &self,
        qtip: &QtipQwen4RoutedExperts,
        input: DevicePtr,
        expert_offsets: DevicePtr,
        sorted_token_ids: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let rt = runtime_state_ready()?;
        let top_k = ctx.config.num_experts_per_tok;
        let picks = rows
            .checked_mul(top_k)
            .context("QTIP prefill picks overflow")?;
        ensure!(
            rows > 0 && rows <= rt.layout.max_rows && picks <= rt.layout.max_picks,
            "QTIP prefill rows={rows} (picks={picks}) exceeds pre-allocated scratch (max_rows={}, max_picks={})",
            rt.layout.max_rows,
            rt.layout.max_picks,
        );
        ensure!(
            ctx.config.hidden_size == qtip.hidden_size
                && ctx.config.moe_intermediate_size == qtip.inter_size
                && ctx.config.num_experts == qtip.num_experts
                && top_k == rt.geom.top_k,
            "QTIP prefill layer {} geometry mismatch: config=({}, {}, {}, k={top_k}), qtip=({}, {}, {}, k={})",
            qtip.layer_idx,
            ctx.config.hidden_size,
            ctx.config.moe_intermediate_size,
            ctx.config.num_experts,
            qtip.hidden_size,
            qtip.inter_size,
            qtip.num_experts,
            rt.geom.top_k,
        );
        let b_sizes = ctx.buffers.sizes();
        let inter_bytes = picks * qtip.inter_size * 2;
        let down_bytes = picks * qtip.hidden_size * 2;
        ensure!(
            inter_bytes <= b_sizes.expert_gate_out && down_bytes <= b_sizes.expert_down_out,
            "QTIP prefill arena too small for rows={rows} picks={picks}: need inter={inter_bytes} B / down={down_bytes} B, have ({}, {})",
            b_sizes.expert_gate_out,
            b_sizes.expert_down_out,
        );

        ensure!(
            !qtip.extensions.has_centroid(),
            "QTIP layer {} shared-centroid MoE requires fused chunked/decode reduction path",
            qtip.layer_idx
        );
        ensure!(
            !qtip.extensions.requires_small_m() || rows <= QTIP_SMALL_M_MAX_ROWS,
            "QTIP compact prefill layer {} extension requires rows <= {QTIP_SMALL_M_MAX_ROWS} (use chunked QTIP prefill for rows={rows})",
            qtip.layer_idx
        );

        let is_small_m = rows <= QTIP_SMALL_M_MAX_ROWS;
        let max_tiles = if is_small_m {
            0i32
        } else {
            ((picks / QTIP_PF64_M_TILE) + qtip.num_experts) as i32
        };
        let zero_amax_picks = if is_small_m { picks as i32 } else { 0i32 };

        // Build active-expert metadata (+ `PF64` tile list when `rows >= 65`, or zero `inter_amax` when `rows <= 64`).
        KernelLaunch::new(ctx.gpu, rt.kernels.buckets_from_offsets)
            .grid([1, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(expert_offsets)
            .arg_ptr(rt.active_exps())
            .arg_ptr(rt.active_offsets())
            .arg_ptr(rt.num_active())
            .arg_ptr(rt.exp_counts())
            .arg_ptr(if is_small_m {
                DevicePtr::NULL
            } else {
                rt.pf_tiles()
            })
            .arg_ptr(if is_small_m {
                rt.inter_amax()
            } else {
                DevicePtr::NULL
            })
            .arg_i32(max_tiles)
            .arg_i32(zero_amax_picks)
            .launch(stream)?;

        Self::launch_qtip_had64_prerot(&rt, input, rows, ctx.gpu, stream)?;
        Self::launch_qtip_gemms(
            qtip,
            &rt,
            input,
            sorted_token_ids,
            DevicePtr::NULL,
            DevicePtr::NULL,
            ctx.buffers.expert_gate_out(),
            ctx.buffers.expert_down_out(),
            rows,
            picks,
            ctx.gpu,
            stream,
        )?;

        if !QTIP_PREFILL_RECEIPT_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "QWEN4_QTIP_PREFILL_ENGAGED layer={} rows={rows} mode={} experts={} H={} I={} w13_bx2={} w2_bx2={}",
                qtip.layer_idx,
                if is_small_m { "small_m" } else { "pf64_8w" },
                qtip.num_experts,
                qtip.hidden_size,
                qtip.inter_size,
                qtip.w13_bits_x2,
                qtip.w2_bits_x2,
            );
        }
        Ok(())
    }

    /// Maximum single-shot QTIP prefill row count that fits both the pre-allocated QTIP
    /// scratch slab and the shared `expert_gate_out` / `expert_down_out` prefill arenas.
    #[must_use]
    pub(crate) fn qtip_prefill_single_shot_cap(
        &self,
        qtip: &QtipQwen4RoutedExperts,
        ctx: &ForwardContext,
    ) -> usize {
        let top_k = ctx.config.num_experts_per_tok.max(1);
        let b_sizes = ctx.buffers.sizes();
        let cap_inter = b_sizes.expert_gate_out / (top_k * qtip.inter_size * 2).max(1);
        let cap_down = b_sizes.expert_down_out / (top_k * qtip.hidden_size * 2).max(1);
        let max_rows = if qtip.extensions.requires_small_m() {
            QTIP_SMALL_M_MAX_ROWS
        } else {
            QTIP_QWEN4_MAX_PREFILL_ROWS
        };
        max_rows.min(cap_inter).min(cap_down).max(1)
    }

    fn maybe_add_centroid_w2(
        qtip: &QtipQwen4RoutedExperts,
        rt: &QtipRuntimeState,
        out_bf16: DevicePtr,
        rows: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        if let Some(w2_centroid) = qtip.extensions.w2_centroid {
            let ek = QTIP_EXT_KERNELS
                .get()
                .copied()
                .context("QTIP extension kernels not initialized for centroid W2 add")?;
            KernelLaunch::new(gpu, ek.centroid_w2_add_bf16)
                .grid([qtip.hidden_size as u32, rows as u32, 1])
                .block([128, 1, 1])
                .arg_ptr(rt.z_bar())
                .arg_ptr(w2_centroid)
                .arg_ptr(out_bf16)
                .arg_i32(rows as i32)
                .arg_i32(qtip.inter_size as i32)
                .launch(stream)?;
        }
        Ok(())
    }
}

/// Explicit default-OFF opt-in switch for QTIP prefill precomputed shared-expert gate blend (`W8-2`).
///
/// Separate from `ATLAS_QWEN4_PREFILL_MHC_GATEPRE` so existing recipes that already enable
/// `MHC_GATEPRE=1` on QTIP prefill (e.g. `recipes/flux-qwen4-35b-qtip-bf16dense.env`) do not
/// silently change numerics (`hc_fast_sigmoid_tanh` vs `1 / (1 + __expf(-v))` and reduction order).
pub(crate) const QTIP_PREFILL_GATEPRE_SELECTOR: &str = "ATLAS_QWEN4_QTIP_PREFILL_GATEPRE";

/// Strictly parse [`QTIP_PREFILL_GATEPRE_SELECTOR`] from an optional OS string (default OFF,
/// fail-closed on non-UTF-8 or unknown tokens).
pub(crate) fn parse_qtip_prefill_gatepre_os(raw: Option<&std::ffi::OsStr>) -> Result<bool> {
    let Some(os_val) = raw else {
        return Ok(false);
    };
    let s = os_val.to_str().ok_or_else(|| {
        anyhow::anyhow!("{QTIP_PREFILL_GATEPRE_SELECTOR}: environment value must be valid UTF-8")
    })?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => Ok(false),
        "1" | "on" | "true" => Ok(true),
        other => anyhow::bail!(
            "{QTIP_PREFILL_GATEPRE_SELECTOR}: unknown value {other:?} (expected 0, 1, off, on, false, true)"
        ),
    }
}

/// Process-wide cached opt-in state for [`QTIP_PREFILL_GATEPRE_SELECTOR`] (default OFF).
pub(crate) fn qtip_prefill_gatepre_enabled() -> Result<bool> {
    static ENABLED: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    ENABLED
        .get_or_init(|| {
            let raw = std::env::var_os(QTIP_PREFILL_GATEPRE_SELECTOR);
            parse_qtip_prefill_gatepre_os(raw.as_deref()).map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Shared-expert blend mode fused into [`MoeLayer::forward_qtip_prefill_chunked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QtipPrefillSharedBlend {
    /// Do not fuse shared-expert blend into QTIP slot reduction.
    None,
    /// Fuse 8-slot reduction + inline `sigmoid(dot(normed, gate_w)) * shared_down`.
    InlineGate {
        shared_down: DevicePtr,
        gate_w: DevicePtr,
    },
    /// Fuse 8-slot reduction + precomputed `gate_scalars[tok] * shared_down` (`W8-2`,
    /// zero DRAM re-read of `normed`, falling back to `InlineGate` if the `gatepre` kernel
    /// handle is absent on the compiled target).
    PrecomputedGate {
        shared_down: DevicePtr,
        gate_scalars: DevicePtr,
        fallback_gate_w: DevicePtr,
    },
}

impl QtipPrefillSharedBlend {
    /// Construct the strongest valid fused blend mode for `(shared_down, gate_w, gate_scalars)`.
    #[inline]
    #[must_use]
    pub(crate) fn from_gate(
        shared_down: DevicePtr,
        gate_w: DevicePtr,
        gate_scalars: Option<DevicePtr>,
    ) -> Self {
        match gate_scalars {
            Some(gs) if !gs.is_null() && gs.0.is_multiple_of(4) => Self::PrecomputedGate {
                shared_down,
                gate_scalars: gs,
                fallback_gate_w: gate_w,
            },
            _ => Self::InlineGate {
                shared_down,
                gate_w,
            },
        }
    }

    /// Returns `true` when QTIP slot reduction fuses the shared-expert blend.
    #[inline]
    #[must_use]
    pub(crate) const fn is_fused(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` iff `PrecomputedGate` can launch `reduce_slots8_blend_gatepre_bf16`.
    #[inline]
    #[must_use]
    pub(crate) const fn uses_gatepre_kernel(self, gatepre_kernel: KernelHandle) -> bool {
        matches!(self, Self::PrecomputedGate { .. }) && gatepre_kernel.0 != 0
    }
}

impl MoeLayer {
    /// Chunked prefill routed-MoE dispatch for arbitrary `rows` (`M > 8192`, e.g. `16K+`
    /// wide prefill chunks) writing reduced `[rows, H]` BF16 routed output directly into
    /// `output` in `<= cap`-row slices so `expert_down_out` and QTIP scratch never overflow.
    ///
    /// # Errors
    ///
    /// Returns an error if geometry mismatches or any kernel launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_qtip_prefill_chunked(
        &self,
        qtip: &QtipQwen4RoutedExperts,
        input: DevicePtr,
        indices_dev: DevicePtr,
        weights_dev: DevicePtr,
        output: DevicePtr,
        shared_blend: QtipPrefillSharedBlend,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let rt = runtime_state_ready()?;
        let h = ctx.config.hidden_size;
        let inter = ctx.config.moe_intermediate_size;
        let top_k = ctx.config.num_experts_per_tok;
        ensure!(
            h == qtip.hidden_size
                && inter == qtip.inter_size
                && ctx.config.num_experts == qtip.num_experts
                && top_k == rt.geom.top_k,
            "QTIP chunked prefill layer {} geometry mismatch",
            qtip.layer_idx,
        );
        let cap = self
            .qtip_prefill_single_shot_cap(qtip, ctx)
            .min(rt.layout.max_rows);
        ensure!(cap > 0, "QTIP chunked prefill arena capacity is zero");

        let slot_out_bf16 = ctx.buffers.expert_down_out();
        let inter_had_buf = ctx.buffers.expert_gate_out();
        let mut off = 0usize;
        while off < rows {
            let chunk = (rows - off).min(cap);
            let picks = chunk
                .checked_mul(top_k)
                .context("QTIP chunked prefill picks overflow")?;
            let is_small_m = chunk <= QTIP_SMALL_M_MAX_ROWS;
            let max_tiles = if is_small_m {
                0i32
            } else {
                ((picks / QTIP_PF64_M_TILE) + qtip.num_experts) as i32
            };
            let zero_amax_picks = if is_small_m { picks as i32 } else { 0i32 };
            let in_slice = input.offset(off * h * 2);
            let idx_slice = indices_dev.offset(off * top_k * 4);
            let wts_slice = weights_dev.offset(off * top_k * 4);
            let out_slice = output.offset(off * h * 2);

            KernelLaunch::new(ctx.gpu, rt.kernels.prerot_and_buckets)
                .grid([(chunk + 1) as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(in_slice)
                .arg_ptr(rt.x_had_h2())
                .arg_ptr(rt.x_had_sc())
                .arg_ptr(idx_slice)
                .arg_ptr(wts_slice)
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.num_active())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(rt.exp_toks())
                .arg_ptr(rt.exp_slots())
                .arg_ptr(rt.exp_wts())
                .arg_ptr(if is_small_m {
                    DevicePtr::NULL
                } else {
                    rt.pf_tiles()
                })
                .arg_ptr(if is_small_m {
                    rt.inter_amax()
                } else {
                    DevicePtr::NULL
                })
                .arg_i32(chunk as i32)
                .arg_i32(max_tiles)
                .arg_i32(zero_amax_picks)
                .launch(stream)?;

            Self::launch_qtip_gemms(
                qtip,
                &rt,
                in_slice,
                rt.exp_toks(),
                rt.exp_slots(),
                rt.exp_wts(),
                inter_had_buf,
                slot_out_bf16,
                chunk,
                picks,
                ctx.gpu,
                stream,
            )?;

            match shared_blend {
                QtipPrefillSharedBlend::PrecomputedGate {
                    shared_down,
                    gate_scalars,
                    ..
                } if shared_blend
                    .uses_gatepre_kernel(rt.kernels.reduce_slots8_blend_gatepre_bf16) =>
                {
                    let shared_slice = shared_down.offset(off * h * 2);
                    let gate_scalars_slice = gate_scalars.offset(off * 4);
                    KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_blend_gatepre_bf16)
                        .grid([chunk as u32, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(slot_out_bf16)
                        .arg_ptr(shared_slice)
                        .arg_ptr(gate_scalars_slice)
                        .arg_ptr(out_slice)
                        .arg_i32(chunk as i32)
                        .launch(stream)?;
                    static GATEPRE_LOGGED: AtomicBool = AtomicBool::new(false);
                    if !GATEPRE_LOGGED.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            "QWEN4_QTIP_PREFILL_GATEPRE_ENGAGED layer={} rows={rows} chunk={chunk} H={}",
                            qtip.layer_idx,
                            qtip.hidden_size
                        );
                    }
                }
                QtipPrefillSharedBlend::InlineGate {
                    shared_down,
                    gate_w,
                }
                | QtipPrefillSharedBlend::PrecomputedGate {
                    shared_down,
                    fallback_gate_w: gate_w,
                    ..
                } => {
                    let shared_slice = shared_down.offset(off * h * 2);
                    KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_blend_bf16)
                        .grid([chunk as u32, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(slot_out_bf16)
                        .arg_ptr(shared_slice)
                        .arg_ptr(in_slice)
                        .arg_ptr(gate_w)
                        .arg_ptr(out_slice)
                        .arg_i32(chunk as i32)
                        .launch(stream)?;
                }
                QtipPrefillSharedBlend::None => {
                    KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_bf16)
                        .grid([chunk as u32, 1, 1])
                        .block([256, 1, 1])
                        .arg_ptr(slot_out_bf16)
                        .arg_ptr(out_slice)
                        .arg_i32(chunk as i32)
                        .launch(stream)?;
                }
            }
            Self::maybe_add_centroid_w2(qtip, &rt, out_slice, chunk, ctx.gpu, stream)?;

            off += chunk;
        }

        if !QTIP_PREFILL_RECEIPT_LOGGED.swap(true, Ordering::Relaxed) {
            let mode_label =
                if shared_blend.uses_gatepre_kernel(rt.kernels.reduce_slots8_blend_gatepre_bf16) {
                    "fused_reduce_blend_gatepre_pf64"
                } else if shared_blend.is_fused() {
                    "fused_reduce_blend_pf64"
                } else {
                    "chunked_pf64_8w"
                };
            tracing::info!(
                "QWEN4_QTIP_PREFILL_ENGAGED layer={} rows={rows} mode={} chunk_cap={cap} experts={} H={} I={} w13_bx2={} w2_bx2={}",
                qtip.layer_idx,
                mode_label,
                qtip.num_experts,
                qtip.hidden_size,
                qtip.inter_size,
                qtip.w13_bits_x2,
                qtip.w2_bits_x2,
            );
        }
        Ok(())
    }

    /// Decode (`M = 1`) and verify (`M = 2..=256`) routed + shared MoE dispatch given
    /// router `indices_dev` (`[rows, top_k]` u32) and `weights_dev` (`[rows, top_k]` f32).
    ///
    /// Zero allocations, zero host syncs, 100% CUDA-graph-capturable.
    ///
    /// # Errors
    ///
    /// Returns an error if buffer sizing or kernel launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_qtip_routed_and_shared(
        &self,
        qtip: &QtipQwen4RoutedExperts,
        input: DevicePtr,
        indices_dev: DevicePtr,
        weights_dev: DevicePtr,
        shared_gate_out: DevicePtr,
        shared_up_out: DevicePtr,
        shared_down_out: DevicePtr,
        output: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let rt = runtime_state_ready()?;
        let h = ctx.config.hidden_size;
        let inter = ctx.config.moe_intermediate_size;
        let top_k = ctx.config.num_experts_per_tok;
        let picks = rows
            .checked_mul(top_k)
            .context("QTIP verify/decode picks overflow")?;
        ensure!(
            rows > 0 && rows <= rt.layout.max_rows && picks <= rt.layout.max_picks,
            "QTIP verify/decode rows={rows} (picks={picks}) exceeds pre-allocated scratch"
        );
        ensure!(
            h == qtip.hidden_size
                && inter == qtip.inter_size
                && ctx.config.num_experts == qtip.num_experts
                && top_k == rt.geom.top_k,
            "QTIP verify/decode layer {} geometry mismatch",
            qtip.layer_idx,
        );
        let b_sizes = ctx.buffers.sizes();
        let inter_bytes = picks * inter * 2;
        let down_bytes = picks * h * 2;
        ensure!(
            inter_bytes <= b_sizes.expert_gate_out && down_bytes <= b_sizes.expert_down_out,
            "QTIP verify/decode arena too small for rows={rows} picks={picks}"
        );

        let is_ep = ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        if is_ep {
            let (ep_start, ep_end) = ctx.config.local_expert_range();
            super::qwen4_compact_ops::launch_ep_mask_remote_weights(
                ctx.gpu,
                indices_dev,
                weights_dev,
                ep_start,
                ep_end,
                picks as u32,
                stream,
            )?;
        }

        let is_small_m = rows <= QTIP_SMALL_M_MAX_ROWS;
        let max_tiles = if is_small_m {
            0i32
        } else {
            ((picks / QTIP_PF64_M_TILE) + qtip.num_experts) as i32
        };
        let zero_amax_picks = if is_small_m { picks as i32 } else { 0i32 };

        // Optional speculative TMA L2 prefetch of active QTIP experts (`ATLAS_MOE_L2_PREFETCH=1`),
        // overlapped with Had-64 pre-rotation + bucketing below.
        if !qtip.extensions.is_varrate() && !qtip.extensions.is_tans() {
            let w13_q_bytes = ((2 * inter * h * qtip.w13_bits_x2 as usize) / 16) as u32;
            let w13_rs_bytes = (2 * inter * 2) as u32;
            let w2_q_bytes = ((h * inter * qtip.w2_bits_x2 as usize) / 16) as u32;
            let w2_rs_bytes = (h * 2) as u32;
            super::l2_prefetch::try_prefetch_qtip_experts(
                ctx.gpu,
                qtip.w13_q,
                qtip.w13_rs,
                qtip.w2_q,
                qtip.w2_rs,
                indices_dev,
                u64::from(w13_q_bytes),
                w13_q_bytes,
                u64::from(w13_rs_bytes),
                w13_rs_bytes,
                u64::from(w2_q_bytes),
                w2_q_bytes,
                u64::from(w2_rs_bytes),
                w2_rs_bytes,
                picks as u32,
                stream,
            )?;
        }

        // 1. Fused concurrent Had-64 pre-rotation (`blockIdx.x >= 1`) + 1-CTA bucketing
        //    (`blockIdx.x == 0`) in one launch so the 1-CTA bucketer overlaps with Had-64.
        KernelLaunch::new(ctx.gpu, rt.kernels.prerot_and_buckets)
            .grid([(rows + 1) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(input)
            .arg_ptr(rt.x_had_h2())
            .arg_ptr(rt.x_had_sc())
            .arg_ptr(indices_dev)
            .arg_ptr(weights_dev)
            .arg_ptr(rt.active_exps())
            .arg_ptr(rt.active_offsets())
            .arg_ptr(rt.num_active())
            .arg_ptr(rt.exp_counts())
            .arg_ptr(rt.exp_toks())
            .arg_ptr(rt.exp_slots())
            .arg_ptr(rt.exp_wts())
            .arg_ptr(if is_small_m {
                DevicePtr::NULL
            } else {
                rt.pf_tiles()
            })
            .arg_ptr(if is_small_m {
                rt.inter_amax()
            } else {
                DevicePtr::NULL
            })
            .arg_i32(rows as i32)
            .arg_i32(max_tiles)
            .arg_i32(zero_amax_picks)
            .launch(stream)?;

        // 2. QTIP routed expert GEMMs (`W13 + SwiGLU -> W2` into pre-weighted slots).
        let slot_out_bf16 = ctx.buffers.expert_down_out();
        Self::launch_qtip_gemms(
            qtip,
            &rt,
            input,
            rt.exp_toks(),
            rt.exp_slots(),
            rt.exp_wts(),
            ctx.buffers.expert_gate_out(),
            slot_out_bf16,
            rows,
            picks,
            ctx.gpu,
            stream,
        )?;

        let stage_prof = crate::model::decode_stages::enabled();
        let has_shared =
            ctx.config.shared_expert_intermediate_size > 0 && !shared_down_out.is_null();
        let gate_w = self.weights.shared_expert_gate.weight;
        let can_fuse_reduce_blend = !is_ep
            && has_shared
            && slot_out_bf16.0.is_multiple_of(16)
            && shared_down_out.0.is_multiple_of(16)
            && input.0.is_multiple_of(16)
            && output.0.is_multiple_of(16)
            && (gate_w.is_null() || gate_w.0.is_multiple_of(16));

        if can_fuse_reduce_blend {
            if stage_prof {
                spark_runtime::cublaslt::stage_timer::mark("qtip_routed", stream);
            }
            // 3. Shared expert (writes `shared_down_out`, disjoint from `slot_out_bf16`).
            self.run_qtip_shared_expert(
                input,
                shared_gate_out,
                shared_up_out,
                shared_down_out,
                rows,
                ctx,
                stream,
            )?;
            // 4. Fused 8-slot BF16 reduction + sigmoid-gated shared-expert blend in one write.
            KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_blend_bf16)
                .grid([rows as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(slot_out_bf16)
                .arg_ptr(shared_down_out)
                .arg_ptr(input)
                .arg_ptr(gate_w)
                .arg_ptr(output)
                .arg_i32(rows as i32)
                .launch(stream)?;
            Self::maybe_add_centroid_w2(qtip, &rt, output, rows, ctx.gpu, stream)?;
            if stage_prof {
                spark_runtime::cublaslt::stage_timer::mark("qtip_shared", stream);
            }
        } else {
            // 3. Vectorized 8-slot BF16 reduction (`[rows, 8, 2048] -> output [rows, 2048]`).
            KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_bf16)
                .grid([rows as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(slot_out_bf16)
                .arg_ptr(output)
                .arg_i32(rows as i32)
                .launch(stream)?;
            Self::maybe_add_centroid_w2(qtip, &rt, output, rows, ctx.gpu, stream)?;
            if stage_prof {
                spark_runtime::cublaslt::stage_timer::mark("qtip_routed", stream);
            }

            // 4. EP all-reduce (if multi-GPU EP) before adding shared expert so shared is not doubled.
            if is_ep && let Some(comm) = ctx.comm {
                if ctx.graph_capture {
                    comm.all_reduce(output.0, rows * h * 2)?;
                } else {
                    comm.all_reduce_async(output.0, rows * h * 2, stream)?;
                }
            }

            // 5. Shared expert + sigmoid gate blend (`output += sigmoid(dot(input, gate)) * shared`).
            if has_shared {
                self.run_qtip_shared_expert(
                    input,
                    shared_gate_out,
                    shared_up_out,
                    shared_down_out,
                    rows,
                    ctx,
                    stream,
                )?;
                if gate_w.is_null() {
                    ops::residual_add(
                        ctx.gpu,
                        self.bf16_residual_add,
                        output,
                        shared_down_out,
                        (rows * h) as u32,
                        stream,
                    )?;
                } else {
                    ops::moe_batched_blend(
                        ctx.gpu,
                        self.moe_batched_blend,
                        output,
                        shared_down_out,
                        input,
                        gate_w,
                        h as u32,
                        rows as u32,
                        stream,
                    )?;
                }
                if stage_prof {
                    spark_runtime::cublaslt::stage_timer::mark("qtip_shared", stream);
                }
            }
        }

        if !QTIP_VERIFY_RECEIPT_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "QWEN4_QTIP_DECODE_VERIFY_ENGAGED layer={} rows={rows} mode={} experts={} H={} I={} w13_bx2={} w2_bx2={}",
                qtip.layer_idx,
                if is_small_m { "small_m" } else { "pf64_8w" },
                qtip.num_experts,
                qtip.hidden_size,
                qtip.inter_size,
                qtip.w13_bits_x2,
                qtip.w2_bits_x2,
            );
        }
        Ok(())
    }

    /// Single-token (`M = 1`) decode entry point for `forward.rs` when `self.qtip_routed()` is active.
    ///
    /// Runs router GEMV + top-k softmax/sigmoid + QTIP routed MoE + shared expert + sigmoid blend.
    /// Zero allocations, zero host syncs, 100% CUDA-graph-capturable.
    ///
    /// # Errors
    ///
    /// Returns an error if QTIP weights are absent or any kernel launch fails.
    pub(crate) fn forward_qtip_decode(
        &self,
        input: DevicePtr,
        output: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let qtip = self
            .qtip_routed_for_active_view()
            .context("forward_qtip_decode called on a non-QTIP or verify-view MoE layer")?;
        let h = ctx.config.hidden_size as u32;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok as u32;
        let router_in = self.router_input(input, 1, h, ctx, stream)?;
        let gate_logits = ctx.buffers.gate_logits();
        if let Some(ref nvfp4) = self.gate_nvfp4 {
            ops::w4a16_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                router_in,
                nvfp4,
                gate_logits,
                num_experts,
                h,
                stream,
            )?;
        } else {
            ensure!(
                !self.weights.gate.weight.is_null(),
                "QTIP decode BF16 router weight is null"
            );
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv,
                router_in,
                &self.weights.gate,
                gate_logits,
                num_experts,
                h,
                stream,
            )?;
        }
        let indices_dev = ctx.buffers.scratch();
        let weights_dev = indices_dev.offset(top_k as usize * 4);
        if let Some(bias) = self.correction_bias_dev {
            ops::moe_topk_sigmoid_batched(
                ctx.gpu,
                self.moe_topk_sigmoid_batched_k,
                gate_logits,
                bias,
                indices_dev,
                weights_dev,
                num_experts,
                top_k,
                ctx.config.norm_topk_prob,
                1.0,
                1,
                stream,
            )?;
        } else {
            ops::moe_topk_softmax_batched(
                ctx.gpu,
                self.moe_topk_batched,
                gate_logits,
                indices_dev,
                weights_dev,
                num_experts,
                top_k,
                ctx.config.norm_topk_prob,
                1,
                stream,
            )?;
        }
        let shared_gate_out = ctx.buffers.logits();
        let shared_up_out = ctx.buffers.ssm_qkvz();
        let shared_down_out = ctx.buffers.attn_output();
        self.forward_qtip_routed_and_shared(
            &qtip,
            input,
            indices_dev,
            weights_dev,
            shared_gate_out,
            shared_up_out,
            shared_down_out,
            output,
            1,
            ctx,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_35b_qtip_routed_tensor_byte_math_is_exact() {
        // W13 routed (`E=256, H=2048, I=512, n_blks=32, k_blks=128`):
        // bits_x2=6 (3.0b): 256 * 32 * 128 * 12 * 16 = 201,326,592 B (192 MiB)
        // bits_x2=7 (3.5b): 256 * 32 * 128 * 14 * 16 = 234,881,024 B (224 MiB)
        assert_eq!(
            qtip_w13_routed_q_bytes(QTIP_QWEN4_EXPERTS, QTIP_QWEN4_HIDDEN, QTIP_QWEN4_INTER, 6)
                .unwrap(),
            201_326_592
        );
        assert_eq!(
            qtip_w13_routed_q_bytes(QTIP_QWEN4_EXPERTS, QTIP_QWEN4_HIDDEN, QTIP_QWEN4_INTER, 7)
                .unwrap(),
            234_881_024
        );
        assert_eq!(
            qtip_w13_routed_rs_bytes(QTIP_QWEN4_EXPERTS, QTIP_QWEN4_INTER).unwrap(),
            524_288
        );

        // W2 routed (`E=256, H=2048, I=512, h_blks=64, g_down=32`):
        // bits_x2=7 (3.5b): 256 * 64 * 32 * 14 * 16 = 117,440,512 B (112 MiB)
        assert_eq!(
            qtip_w2_routed_q_bytes(QTIP_QWEN4_EXPERTS, QTIP_QWEN4_HIDDEN, QTIP_QWEN4_INTER, 7)
                .unwrap(),
            117_440_512
        );
        assert_eq!(
            qtip_w2_routed_rs_bytes(QTIP_QWEN4_EXPERTS, QTIP_QWEN4_HIDDEN).unwrap(),
            1_048_576
        );

        // Total 40-layer routed GPU footprint (32 layers W13=3.0b + 8 layers W13=3.5b, all 40 W2=3.5b):
        let w13_total = 32 * (201_326_592usize + 524_288) + 8 * (234_881_024usize + 524_288);
        let w2_total = 40 * (117_440_512usize + 1_048_576);
        assert_eq!(w13_total + w2_total, 13_082_034_176);
    }

    #[test]
    fn qtip_byte_math_rejects_invalid_bits_and_geometry() {
        assert!(bits_x2_table_index(3).is_err());
        assert_eq!(bits_x2_table_index(8).unwrap(), 4);
        assert_eq!(bits_x2_table_index(9).unwrap(), 5);
        assert_eq!(bits_x2_table_index(10).unwrap(), 6);
        assert!(bits_x2_table_index(11).is_err());
        for b in 4..=10u32 {
            let w13_b = qtip_w13_routed_q_bytes(256, 2048, 512, b).unwrap();
            let w2_b = qtip_w2_routed_q_bytes(256, 2048, 512, b).unwrap();
            assert_eq!(
                qtip_infer_bits_x2_from_w13_bytes(256, 2048, 512, w13_b).unwrap(),
                b
            );
            assert_eq!(
                qtip_infer_bits_x2_from_w2_bytes(256, 2048, 512, w2_b).unwrap(),
                b
            );
        }
        assert!(qtip_infer_bits_x2_from_w13_bytes(256, 2048, 512, 12345).is_err());
        assert!(qtip_infer_bits_x2_from_w2_bytes(256, 2048, 512, 0).is_err());
        assert!(qtip_w13_routed_q_bytes(0, 2048, 512, 6).is_err());
        assert!(qtip_w13_routed_q_bytes(256, 2000, 512, 6).is_err());
        assert!(qtip_w13_routed_q_bytes(256, 2048, 500, 6).is_err());
        assert!(qtip_w2_routed_q_bytes(256, 2048, 48, 7).is_err());
        assert!(qtip_w2_routed_q_bytes(256, 2000, 512, 7).is_err());
    }

    #[test]
    fn scratch_layout_256b_aligned_for_m_1_16_64_8192() {
        for rows in [1usize, 16, 64, QTIP_QWEN4_MAX_PREFILL_ROWS] {
            let layout = QtipScratchLayout::compute(
                rows,
                QTIP_QWEN4_HIDDEN,
                QTIP_QWEN4_INTER,
                QTIP_QWEN4_EXPERTS,
                QTIP_QWEN4_TOP_K,
            )
            .unwrap();
            assert_eq!(layout.max_rows, rows);
            assert_eq!(layout.max_picks, rows * QTIP_QWEN4_TOP_K);
            assert_eq!(
                layout.small_m_picks,
                rows.min(QTIP_SMALL_M_MAX_ROWS) * QTIP_QWEN4_TOP_K
            );
            assert_eq!(
                layout.max_pf_tiles,
                (rows * QTIP_QWEN4_TOP_K) / QTIP_PF64_M_TILE + QTIP_QWEN4_EXPERTS
            );
            for off in [
                layout.x_had_h2_off,
                layout.x_had_sc_off,
                layout.inter_f32_off,
                layout.inter_amax_off,
                layout.active_exps_off,
                layout.active_offsets_off,
                layout.num_active_off,
                layout.exp_counts_off,
                layout.exp_toks_off,
                layout.exp_slots_off,
                layout.exp_wts_off,
                layout.pf_tiles_off,
                layout.total_bytes,
            ] {
                assert_eq!(off % QTIP_ALIGN_BYTES, 0, "unaligned offset {off}");
            }
            assert!(layout.x_had_h2_off < layout.x_had_sc_off);
            assert!(layout.x_had_sc_off < layout.inter_f32_off);
            assert!(layout.inter_f32_off < layout.inter_amax_off);
            assert!(layout.inter_amax_off < layout.active_exps_off);
            assert!(layout.active_exps_off < layout.active_offsets_off);
            assert!(layout.active_offsets_off < layout.num_active_off);
            assert!(layout.num_active_off < layout.exp_counts_off);
            assert!(layout.exp_counts_off < layout.exp_toks_off);
            assert!(layout.exp_toks_off < layout.exp_slots_off);
            assert!(layout.exp_slots_off < layout.exp_wts_off);
            assert!(layout.exp_wts_off < layout.pf_tiles_off);
            assert!(layout.pf_tiles_off < layout.total_bytes);
        }

        let full = QtipScratchLayout::compute(
            QTIP_QWEN4_MAX_PREFILL_ROWS,
            QTIP_QWEN4_HIDDEN,
            QTIP_QWEN4_INTER,
            QTIP_QWEN4_EXPERTS,
            QTIP_QWEN4_TOP_K,
        )
        .unwrap();
        assert!(
            full.total_bytes < 36 * 1024 * 1024,
            "expected < 36 MiB scratch, got {} B",
            full.total_bytes
        );
    }

    #[test]
    fn small_m_tile_selection_and_paths() {
        assert_eq!(small_m_tile_index(1), 0);
        assert_eq!(small_m_tile_index(8), 0);
        assert_eq!(small_m_tile_index(9), 1);
        assert_eq!(small_m_tile_index(16), 1);
        assert_eq!(small_m_tile_index(17), 1);
        assert_eq!(small_m_tile_index(24), 1);
        assert_eq!(small_m_tile_index(25), 1);
        assert_eq!(small_m_tile_index(64), 1);

        let dir = Path::new("/tmp/qtip_sidecar");
        assert_eq!(
            qtip_w13_file_path(dir),
            PathBuf::from("/tmp/qtip_sidecar/q4_qtip_w13_optA_tp1.bin")
        );
        assert_eq!(
            qtip_w2_file_path(dir),
            PathBuf::from("/tmp/qtip_sidecar/q4_qtip_w2_353b_tp1.bin")
        );
    }

    #[test]
    fn parse_qtip_skip_layers_handles_indices_and_ranges() {
        let mask = parse_qtip_skip_layers("0-3, 39, 47").unwrap();
        assert_eq!(
            mask,
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 39) | (1 << 47)
        );
        assert_eq!(parse_qtip_skip_layers("").unwrap(), 0);
        assert!(parse_qtip_skip_layers("64").is_err());
        assert!(parse_qtip_skip_layers("5-3").is_err());
    }

    #[test]
    fn qtip_moe_geometry_supports_qwen4_35b_and_qwen38_flash_next() {
        let g35 = QtipMoeGeometry::QWEN4_35B;
        let gfn = QtipMoeGeometry::QWEN38_FLASH_NEXT;

        assert_eq!(QtipMoeGeometry::match_dims(40, 2048, 512, 256), Some(g35));
        assert_eq!(QtipMoeGeometry::match_dims(48, 2560, 640, 512), Some(gfn));
        assert_eq!(QtipMoeGeometry::match_dims(32, 4096, 1024, 64), None);

        assert_eq!(QtipMoeGeometry::match_runtime(2048, 512, 256, 8), Some(g35));
        assert_eq!(
            QtipMoeGeometry::match_runtime(2560, 640, 512, 10),
            Some(gfn)
        );
        assert_eq!(QtipMoeGeometry::match_runtime(2560, 640, 512, 8), None);

        assert_eq!(g35.header_bytes(), 2048);
        assert_eq!(gfn.header_bytes(), 2240);

        // Flash-Next routed W13 (`E=512, H=2560, I=640, n_blks=40, k_blks=160`):
        // bits_x2=6 (3.0b): 512 * 40 * 160 * 12 * 16 = 629,145,600 B (600 MiB)
        assert_eq!(
            qtip_w13_routed_q_bytes(gfn.num_routed, gfn.hidden, gfn.inter, 6).unwrap(),
            629_145_600
        );
        assert_eq!(
            qtip_w13_routed_rs_bytes(gfn.num_routed, gfn.inter).unwrap(),
            1_310_720
        );
        // Flash-Next routed W2 (`E=512, H=2560, I=640, h_blks=80, g_down=40`):
        // bits_x2=7 (3.5b): 512 * 80 * 40 * 14 * 16 = 367,001,600 B (350 MiB)
        assert_eq!(
            qtip_w2_routed_q_bytes(gfn.num_routed, gfn.hidden, gfn.inter, 7).unwrap(),
            367_001_600
        );
        assert_eq!(
            qtip_w2_routed_rs_bytes(gfn.num_routed, gfn.hidden).unwrap(),
            2_621_440
        );
        // Flash-Next scratch layout alignment at full M=8192 prefill.
        let fn_layout = QtipScratchLayout::compute(
            QTIP_QWEN4_MAX_PREFILL_ROWS,
            gfn.hidden,
            gfn.inter,
            gfn.num_routed,
            gfn.top_k,
        )
        .unwrap();
        assert_eq!(fn_layout.max_picks, QTIP_QWEN4_MAX_PREFILL_ROWS * 10);
        assert_eq!(fn_layout.small_m_picks, QTIP_SMALL_M_MAX_ROWS * 10);
        assert_eq!(fn_layout.total_bytes % QTIP_ALIGN_BYTES, 0);
        assert_eq!(
            fn_layout.z_bar_off - fn_layout.y_base_w13_off,
            align_up(QTIP_SMALL_M_MAX_ROWS * 2 * gfn.inter * 4, QTIP_ALIGN_BYTES)
        );
    }

    #[test]
    fn qtip_extension_tensor_names_and_indices_validate_cleanly() {
        assert_eq!(QTIP_TANS_TABLE_TENSOR_NAME, "qtip.tans_table");
        assert_eq!(QTIP_BENNETT_LUT_TENSOR_NAME, "qtip.bennett_per_layer_lut");
        assert_eq!(
            qtip_expert_bits_x2_tensor_name("model.layers.3"),
            "model.layers.3.mlp.experts.qtip_expert_bits_x2"
        );
        assert_eq!(
            qtip_w13_tans_tensor_name("model.layers.3"),
            "model.layers.3.mlp.experts.qtip_w13_tans"
        );
        assert_eq!(
            qtip_w2_centroid_tensor_name("model.layers.3"),
            "model.layers.3.mlp.experts.qtip_w2_centroid"
        );
        assert_eq!(bennett_bits_index(6).unwrap(), 0);
        assert_eq!(bennett_bits_index(8).unwrap(), 1);
        assert!(bennett_bits_index(7).is_err());
        assert_eq!(centroid_bits_index(4).unwrap(), 0);
        assert_eq!(centroid_bits_index(8).unwrap(), 4);
        assert!(centroid_bits_index(9).is_err());
    }

    #[test]
    fn qtip_compact_eligible_gates_extension_layers() {
        let mut qtip = QtipQwen4RoutedExperts {
            layer_idx: 0,
            num_experts: 256,
            hidden_size: 2048,
            inter_size: 512,
            w13_q: DevicePtr::NULL,
            w13_rs: DevicePtr::NULL,
            w2_q: DevicePtr::NULL,
            w2_rs: DevicePtr::NULL,
            total_device_bytes: 0,
            w13_bits_x2: 6,
            w2_bits_x2: 6,
            standalone_prefill: true,
            extensions: QtipLayerExtensions::default(),
        };
        assert!(MoeLayer::qtip_compact_eligible(&qtip, 256));

        qtip.extensions.expert_bits_x2 = Some(DevicePtr(0x1000));
        qtip.extensions.w13_expert_offsets = Some(DevicePtr(0x2000));
        qtip.extensions.w2_expert_offsets = Some(DevicePtr(0x3000));
        assert!(MoeLayer::qtip_compact_eligible(&qtip, 64));
        assert!(!MoeLayer::qtip_compact_eligible(&qtip, 65));

        qtip.extensions = QtipLayerExtensions::default();
        qtip.extensions.w13_centroid = Some(DevicePtr(0x1000));
        qtip.extensions.w2_centroid = Some(DevicePtr(0x2000));
        assert!(!MoeLayer::qtip_compact_eligible(&qtip, 16));

        qtip.extensions = QtipLayerExtensions::default();
        qtip.extensions.bennett_lut16 = Some(DevicePtr(0x1000));
        assert!(MoeLayer::qtip_compact_eligible(&qtip, 64));
        assert!(!MoeLayer::qtip_compact_eligible(&qtip, 65));
    }

    #[test]
    fn qtip_tc_verify_grouped_bennett_plan_and_proj_entrypoint() {
        use super::super::qtip_tc_verify::{
            BENNETT3_MOE_TC_KERNEL_NAME, BENNETT4_MOE_TC_KERNEL_NAME, GroupedMoeWorklist,
            TcVerifyRejectReason,
        };
        use spark_runtime::gpu::mock::MockGpuBackend;

        let make_qtip = |hidden_size: usize,
                         inter_size: usize,
                         num_experts: usize,
                         w13_bits_x2: u32,
                         w2_bits_x2: u32| {
            QtipQwen4RoutedExperts {
                layer_idx: 0,
                num_experts,
                hidden_size,
                inter_size,
                w13_q: DevicePtr::NULL,
                w13_rs: DevicePtr::NULL,
                w2_q: DevicePtr::NULL,
                w2_rs: DevicePtr::NULL,
                total_device_bytes: 0,
                w13_bits_x2,
                w2_bits_x2,
                standalone_prefill: true,
                extensions: QtipLayerExtensions {
                    bennett_lut16: Some(DevicePtr(0x1000)),
                    ..QtipLayerExtensions::default()
                },
            }
        };

        // Qwen4-35B 3-bit W13 / 4-bit W2 at M=8, max_active=64.
        let q4 = make_qtip(2048, 512, 256, 6, 8);
        let p1 = bennett_stage1_grouped_tc_plan(&q4, 8, 64).expect("Qwen4 3-bit W13 valid");
        assert_eq!(p1.symbol_name(), BENNETT3_MOE_TC_KERNEL_NAME);
        assert_eq!(p1.n_cols(), 1024);
        assert_eq!(p1.k_dim(), 2048);
        assert_eq!(p1.grid_dim(), [128, 1, 64]);

        let p2 = bennett_stage2_grouped_tc_plan(&q4, 16, 128).expect("Qwen4 4-bit W2 valid");
        assert_eq!(p2.symbol_name(), BENNETT4_MOE_TC_KERNEL_NAME);
        assert_eq!(p2.n_cols(), 2048);
        assert_eq!(p2.k_dim(), 512);
        assert_eq!(p2.grid_dim(), [256, 1, 128]);

        // Qwen3.8-Flash-Next 4-bit W13 / 3-bit W2 at M=16, max_active=160.
        let fn_next = make_qtip(2560, 640, 512, 8, 6);
        let p1_fn =
            bennett_stage1_grouped_tc_plan(&fn_next, 16, 160).expect("Flash-Next 4-bit W13 valid");
        assert_eq!(p1_fn.symbol_name(), BENNETT4_MOE_TC_KERNEL_NAME);
        assert_eq!(p1_fn.n_cols(), 1280);
        assert_eq!(p1_fn.k_dim(), 2560);
        let p2_fn =
            bennett_stage2_grouped_tc_plan(&fn_next, 2, 20).expect("Flash-Next 3-bit W2 valid");
        assert_eq!(p2_fn.symbol_name(), BENNETT3_MOE_TC_KERNEL_NAME);

        // Reject out-of-range M and non-Bennett bit-widths.
        assert_eq!(
            bennett_stage1_grouped_tc_plan(&q4, 1, 8),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 1 })
        );
        assert_eq!(
            bennett_stage1_grouped_tc_plan(&q4, 17, 64),
            Err(TcVerifyRejectReason::BatchOutOfRange { m_rows: 17 })
        );
        let q_bad_bits = make_qtip(2048, 512, 256, 7, 5);
        assert!(matches!(
            bennett_stage1_grouped_tc_plan(&q_bad_bits, 8, 64),
            Err(TcVerifyRejectReason::UnsupportedBits { .. })
        ));
        assert!(matches!(
            bennett_stage2_grouped_tc_plan(&q_bad_bits, 8, 64),
            Err(TcVerifyRejectReason::UnsupportedBits { .. })
        ));

        // Entrypoint cleanly no-ops (Ok(false)) on MockGpuBackend when env is off or kernels absent.
        let gpu = MockGpuBackend::new();
        let wl = GroupedMoeWorklist {
            active_exps: DevicePtr(0x1000),
            active_offsets: DevicePtr(0x2000),
            num_active: DevicePtr(0x3000),
            exp_counts: DevicePtr(0x4000),
            exp_toks: DevicePtr(0x5000),
        };
        let launched = try_bennett_tc_grouped_proj(
            &gpu,
            &p1,
            wl,
            DevicePtr(0x6000),
            DevicePtr(0x7000),
            DevicePtr(0x8000),
            DevicePtr(0x9000),
            DevicePtr(0xa000),
            0,
        )
        .expect("try_bennett_tc_grouped_proj should not error on no-op");
        assert!(!launched);
    }

    #[test]
    fn qtip_prefill_shared_blend_selects_gatepre_and_falls_back_cleanly() {
        let shared = DevicePtr(0x1000);
        let gate_w = DevicePtr(0x2000);
        let gs = DevicePtr(0x3000);
        let k_ok = KernelHandle(99);
        let k_null = KernelHandle(0);

        let pre = QtipPrefillSharedBlend::from_gate(shared, gate_w, Some(gs));
        assert!(pre.is_fused());
        assert!(pre.uses_gatepre_kernel(k_ok));
        assert!(!pre.uses_gatepre_kernel(k_null));

        // Unaligned or null gate_scalars fall back to InlineGate cleanly.
        let bad_align = QtipPrefillSharedBlend::from_gate(shared, gate_w, Some(DevicePtr(0x3002)));
        assert_eq!(
            bad_align,
            QtipPrefillSharedBlend::InlineGate {
                shared_down: shared,
                gate_w,
            }
        );
        let null_gs = QtipPrefillSharedBlend::from_gate(shared, gate_w, Some(DevicePtr::NULL));
        assert_eq!(
            null_gs,
            QtipPrefillSharedBlend::InlineGate {
                shared_down: shared,
                gate_w,
            }
        );
        let absent = QtipPrefillSharedBlend::from_gate(shared, gate_w, None);
        assert_eq!(
            absent,
            QtipPrefillSharedBlend::InlineGate {
                shared_down: shared,
                gate_w,
            }
        );
        assert!(!QtipPrefillSharedBlend::None.is_fused());
        assert!(!QtipPrefillSharedBlend::None.uses_gatepre_kernel(k_ok));
    }

    #[test]
    fn qtip_prefill_gatepre_policy_defaults_off_and_fails_closed() {
        use std::ffi::OsStr;

        assert!(!parse_qtip_prefill_gatepre_os(None).unwrap());
        for off in ["", "0", "off", "FALSE", " off "] {
            assert!(!parse_qtip_prefill_gatepre_os(Some(OsStr::new(off))).unwrap());
        }
        for on in ["1", "on", "TRUE", " 1 "] {
            assert!(parse_qtip_prefill_gatepre_os(Some(OsStr::new(on))).unwrap());
        }
        for bad in ["2", "yes", "gatepre", "bogus"] {
            assert!(
                parse_qtip_prefill_gatepre_os(Some(OsStr::new(bad))).is_err(),
                "expected fail-closed error for {bad:?}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err = parse_qtip_prefill_gatepre_os(Some(OsStr::from_bytes(&[0xFF, 0xFE])))
                .expect_err("non-UTF-8 ATLAS_QWEN4_QTIP_PREFILL_GATEPRE must fail closed");
            assert!(err.to_string().contains("valid UTF-8"));
        }
    }
}
