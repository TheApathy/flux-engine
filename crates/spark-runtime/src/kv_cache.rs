// SPDX-License-Identifier: AGPL-3.0-only

//! Paged KV cache block allocator.
//!
//! Manages a pool of fixed-size blocks for attention KV storage.
//! Each block holds `block_size` token positions for all KV heads.
//!
//! ## Roadmap: TCQ (trellis-coded quantization) KV — long-context Phase 2
//!
//! The scalar per-element quantizers here (FP8, NVFP4, Turbo{2,3,4,8}) are
//! bandwidth-optimal at 8k context but leave quality on the table at long
//! context. Trellis-coded quantization (buun-llama-cpp / VBR) exploits the
//! correlation between adjacent cache entries via a Viterbi search over a coding
//! trellis, reaching ~lossless quality at 3.25 bpv (their Qwen3.6-27B numbers:
//! PPL 5.668 vs f16 5.683, median KLD 0.00163) and still-coherent output at
//! 1.25 bpv (KLD 0.026). That is ~2.5x smaller than FP8 at equal quality.
//!
//! WHY IT MATTERS ONLY AT LONG CONTEXT: this hybrid has just 16 full-attention
//! layers (the SSM layers hold no paged KV), so at 8k the KV read is a small
//! fraction of the 273 GB/s bandwidth wall — a TCQ win is negligible. At 32k+
//! the FP8 KV read grows to ~15 ms/token (doubling the step), and TCQ's 2.5x
//! reduction becomes the dominant lever; at 64k–262k it dominates.
//!
//! IMPLEMENTATION SHAPE (a multi-week kernel port, NOT yet built):
//!   1. Add `Tcq3` (3.25 bpv) / `Tcq2` (2.25) / `Tcq1` (1.25) variants + their
//!      asymmetric K/V pairings (`Fp8KTcq3V`, `Bf16KTcq2V`, …) — mirror the
//!      existing Turbo* wiring in `kv_pair`/`is_asymmetric`/Display and every
//!      dispatch match site.
//!   2. WRITE kernel: fork `reshape_and_cache_flash_turboN` to run the Viterbi
//!      encode over each block's V (and optionally K). NOTE from their repo: TCQ
//!      costs prefill (~25% slower — the re-encode is not free); DECODE is
//!      unaffected because the trellis is decoded by table lookup.
//!   3. DECODE kernel: a new `paged_decode_attn_tcqN` variant that dequantizes the
//!      trellis codes inline (mirroring `paged_decode_attn_turbo{2,3,4,8}`).
//!   4. VBR schedule: start hi-precision and degrade layer-by-layer as context
//!      grows. In Atlas terms this is a DYNAMIC version of the per-layer dtype
//!      vector — shrink the high-precision layer set (see the server's
//!      `--kv-high-precision-layer-set`, ranked by `local/kv_sensitivity_rank.py`)
//!      as sequence length crosses thresholds. Their degradation ladder:
//!      FP16 → 8.125 → 4.125 → 3.25tcq → 2.25tcq → 1.25tcq bpv.
//!
//! Until built, the measured per-layer sensitivity ordering (Phase 1) already
//! lets an operator spend the BF16 budget on the most KV-sensitive layers via
//! `--kv-high-precision-layer-set` — a scalar-quant win available today.

use crate::gpu::DevicePtr;
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const NVFP4_GROUP_SIZE: usize = 16;

/// Process-unique identity for each paged-KV allocation.
///
/// Auxiliary caches must not key ownership only by layer number: one process
/// can contain both the target cache and a native-MTP cache whose layer zero is
/// unrelated. Keeping the identity here lets those caches bind to the exact
/// [`PagedKvCache`] instance without depending on device-pointer reuse rules.
static NEXT_PAGED_KV_CACHE_ID: AtomicU64 = AtomicU64::new(1);

fn next_paged_kv_cache_id() -> Result<u64> {
    NEXT_PAGED_KV_CACHE_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| anyhow::anyhow!("paged-KV cache identity space exhausted"))
}

/// KV cache quantization dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheDtype {
    /// 2 bytes per element.
    Bf16,
    /// 1 byte per element (FP8 E4M3 with per-tensor scale).
    Fp8,
    /// 0.5 bytes data + per-group FP8 scale (E2M1 packed nibbles).
    Nvfp4,
    /// 4-bit WHT + Lloyd-Max quantization (TurboQuant). Same byte layout as NVFP4
    /// but with Walsh-Hadamard rotation and optimal Gaussian codebook for ~2x
    /// lower MSE at the same bit rate.
    Turbo4,
    /// 3-bit WHT + Lloyd-Max (8 levels). 22% smaller than turbo4.
    Turbo3,
    /// 2-bit WHT + Lloyd-Max (4 levels). 6.4x compression vs bf16 (2.5 bits/elem
    /// total: 2 b data + 0.5 b FP8 scale per 16-elem group). Backed by
    /// `reshape_and_cache_flash_turbo2` on the write path and dedicated
    /// `paged_decode_attn_turbo2` kernels (`HDIM` 128, 256, and 512) on decode.
    Turbo2,
    /// WHT + FP8 E4M3 data + per-group BF16 scales (9.0 bits/elem total: 8 b
    /// data + 1.0 b BF16 scale per 16-elem group, +12.5% vs raw FP8) with
    /// outlier suppression. Enables FP8-class memory for models with large RMS
    /// norm weights.
    Turbo8,
    /// TurboQuant+ asymmetric: K stored at turbo4 (4-bit), V at turbo3 (3-bit).
    /// K dominates attention score precision; V tolerates lower precision per
    /// turboquant_plus/docs/papers/asymmetric-kv-compression.md. Saves ~11.1%
    /// bandwidth at decode (4.5 b/elem K + 3.5 b/elem V = 8.0 vs 4.5 + 4.5 = 9.0
    /// symmetric turbo4). Decode kernel dispatch needs a new
    /// `paged_decode_attn_turbo4k_turbo3v` variant; write kernel forks
    /// `reshape_and_cache_flash_turbo4` for K and `..._turbo3` for V on the
    /// same launch.
    Turbo4KTurbo3V,
    /// K=turbo4 (4.5 b/elem), V=turbo8 (9.0 b/elem). Saves 25% bandwidth vs
    /// pure turbo8 symmetric (13.5 vs 18.0 b/elem). Same dispatch-table
    /// follow-up applies.
    Turbo4KTurbo8V,
    /// K=turbo3, V=turbo8. Smallest K (3-bit) with V=FP8 retention.
    Turbo3KTurbo8V,
    /// TurboQuant+ safer-asym: K stored at BF16 baseline (full precision), V
    /// compressed to turbo4 4-bit codebook. Preserves K's attention-score
    /// fidelity completely while compressing V which dominates KV bandwidth
    /// at long context.
    Bf16KTurbo4V,
    /// K=bf16, V=turbo3 (3-bit). Aggressive V compression with full-precision K.
    Bf16KTurbo3V,
    /// K=fp8 (1 byte/elem with per-tensor scale), V=turbo4. K kept at the
    /// usual fp8 quality; V at 4-bit codebook. Middle ground between bf16/turbo
    /// and pure turbo8.
    Fp8KTurbo4V,
    /// K=fp8, V=turbo3. Smallest combo retaining fp8 K precision.
    Fp8KTurbo3V,
    /// K=bf16 baseline, V=turbo2 (2-bit). Most aggressive V compression with
    /// full-precision K. Per asymmetric-kv-compression.md: symmetric turbo2/
    /// turbo2 collapses quality (+58.5% PPL); this asym preserves K and only
    /// pays the +9.5% V-side cost — 6× better quality at the same V compression.
    Bf16KTurbo2V,
    /// K=fp8, V=turbo2. The canonical "asymmetric rescue" config (analog of
    /// llama-cpp-turboquant's `q8_0/turbo2`). Best compression-to-quality
    /// ratio for turbo2 V on tested models.
    Fp8KTurbo2V,
}

impl KvCacheDtype {
    /// Every dtype the `--kv-cache-dtype` parser accepts, in declaration order.
    ///
    /// The Library tab offers this as the field's option set, so it is the ONE
    /// place that must stay in step with the enum — a variant added without a
    /// row here is a dtype the parser takes and the UI cannot offer.
    ///
    /// Includes `Turbo2` alongside the higher-bit `Turbo{3,4,8}` symmetric
    /// variants and all asymmetric K/V combinations.
    pub const ALL: [KvCacheDtype; 16] = [
        KvCacheDtype::Bf16,
        KvCacheDtype::Fp8,
        KvCacheDtype::Nvfp4,
        KvCacheDtype::Turbo4,
        KvCacheDtype::Turbo3,
        KvCacheDtype::Turbo2,
        KvCacheDtype::Turbo8,
        KvCacheDtype::Turbo4KTurbo3V,
        KvCacheDtype::Turbo4KTurbo8V,
        KvCacheDtype::Turbo3KTurbo8V,
        KvCacheDtype::Bf16KTurbo4V,
        KvCacheDtype::Bf16KTurbo3V,
        KvCacheDtype::Fp8KTurbo4V,
        KvCacheDtype::Fp8KTurbo3V,
        KvCacheDtype::Bf16KTurbo2V,
        KvCacheDtype::Fp8KTurbo2V,
    ];

    /// The spelling `--kv-cache-dtype` accepts and `Display` prints.
    pub const fn name(&self) -> &'static str {
        match self {
            KvCacheDtype::Bf16 => "bf16",
            KvCacheDtype::Fp8 => "fp8",
            KvCacheDtype::Nvfp4 => "nvfp4",
            KvCacheDtype::Turbo4 => "turbo4",
            KvCacheDtype::Turbo3 => "turbo3",
            KvCacheDtype::Turbo2 => "turbo2",
            KvCacheDtype::Turbo8 => "turbo8",
            KvCacheDtype::Turbo4KTurbo3V => "turbo4k_turbo3v",
            KvCacheDtype::Turbo4KTurbo8V => "turbo4k_turbo8v",
            KvCacheDtype::Turbo3KTurbo8V => "turbo3k_turbo8v",
            KvCacheDtype::Bf16KTurbo4V => "bf16k_turbo4v",
            KvCacheDtype::Bf16KTurbo3V => "bf16k_turbo3v",
            KvCacheDtype::Fp8KTurbo4V => "fp8k_turbo4v",
            KvCacheDtype::Fp8KTurbo3V => "fp8k_turbo3v",
            KvCacheDtype::Bf16KTurbo2V => "bf16k_turbo2v",
            KvCacheDtype::Fp8KTurbo2V => "fp8k_turbo2v",
        }
    }
}

impl std::fmt::Display for KvCacheDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Delegates so the spelling lives in exactly one match.
        f.write_str(self.name())
    }
}

impl KvCacheDtype {
    /// Returns the (K_dtype, V_dtype) pair. For symmetric variants both
    /// elements are identical. For asymmetric variants the pair differs.
    pub fn kv_pair(self) -> (KvCacheDtype, KvCacheDtype) {
        match self {
            KvCacheDtype::Turbo4KTurbo3V => (KvCacheDtype::Turbo4, KvCacheDtype::Turbo3),
            KvCacheDtype::Turbo4KTurbo8V => (KvCacheDtype::Turbo4, KvCacheDtype::Turbo8),
            KvCacheDtype::Turbo3KTurbo8V => (KvCacheDtype::Turbo3, KvCacheDtype::Turbo8),
            KvCacheDtype::Bf16KTurbo4V => (KvCacheDtype::Bf16, KvCacheDtype::Turbo4),
            KvCacheDtype::Bf16KTurbo3V => (KvCacheDtype::Bf16, KvCacheDtype::Turbo3),
            KvCacheDtype::Fp8KTurbo4V => (KvCacheDtype::Fp8, KvCacheDtype::Turbo4),
            KvCacheDtype::Fp8KTurbo3V => (KvCacheDtype::Fp8, KvCacheDtype::Turbo3),
            KvCacheDtype::Bf16KTurbo2V => (KvCacheDtype::Bf16, KvCacheDtype::Turbo2),
            KvCacheDtype::Fp8KTurbo2V => (KvCacheDtype::Fp8, KvCacheDtype::Turbo2),
            other => (other, other),
        }
    }

    /// True if K and V use different storage layouts.
    pub fn is_asymmetric(self) -> bool {
        matches!(
            self,
            KvCacheDtype::Turbo4KTurbo3V
                | KvCacheDtype::Turbo4KTurbo8V
                | KvCacheDtype::Turbo3KTurbo8V
                | KvCacheDtype::Bf16KTurbo4V
                | KvCacheDtype::Bf16KTurbo3V
                | KvCacheDtype::Fp8KTurbo4V
                | KvCacheDtype::Fp8KTurbo3V
                | KvCacheDtype::Bf16KTurbo2V
                | KvCacheDtype::Fp8KTurbo2V
        )
    }
}

impl std::str::FromStr for KvCacheDtype {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(KvCacheDtype::Bf16),
            "fp8" => Ok(KvCacheDtype::Fp8),
            "nvfp4" => Ok(KvCacheDtype::Nvfp4),
            "turbo4" => Ok(KvCacheDtype::Turbo4),
            "turbo3" => Ok(KvCacheDtype::Turbo3),
            "turbo2" => Ok(KvCacheDtype::Turbo2),
            "turbo8" => Ok(KvCacheDtype::Turbo8),
            "turbo4k_turbo3v" | "turbo4k3v" => Ok(KvCacheDtype::Turbo4KTurbo3V),
            "turbo4k_turbo8v" | "turbo4k8v" => Ok(KvCacheDtype::Turbo4KTurbo8V),
            "turbo3k_turbo8v" | "turbo3k8v" => Ok(KvCacheDtype::Turbo3KTurbo8V),
            "bf16k_turbo4v" | "bf16k4v" => Ok(KvCacheDtype::Bf16KTurbo4V),
            "bf16k_turbo3v" | "bf16k3v" => Ok(KvCacheDtype::Bf16KTurbo3V),
            "fp8k_turbo4v" | "fp8k4v" => Ok(KvCacheDtype::Fp8KTurbo4V),
            "fp8k_turbo3v" | "fp8k3v" => Ok(KvCacheDtype::Fp8KTurbo3V),
            "bf16k_turbo2v" | "bf16k2v" => Ok(KvCacheDtype::Bf16KTurbo2V),
            "fp8k_turbo2v" | "fp8k2v" => Ok(KvCacheDtype::Fp8KTurbo2V),
            other => bail!(
                "Unsupported --kv-cache-dtype '{other}'. Symmetric: 'bf16', 'fp8', 'nvfp4', 'turbo4', 'turbo3', 'turbo2', 'turbo8'. \
                Asymmetric (TQ+): turbo*_turbo*v, bf16k_turbo[234]v (safer asym: K baseline, V compressed), fp8k_turbo[234]v."
            ),
        }
    }
}

/// Configuration for the paged KV cache.
#[derive(Clone, Debug)]
pub struct KvCacheConfig {
    /// Tokens per block.
    pub block_size: usize,
    /// Number of KV heads.
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Number of attention layers (only full_attention layers have KV cache).
    pub num_layers: usize,
    /// Quantization dtype for cache storage (uniform fallback).
    pub dtype: KvCacheDtype,
    /// Per-layer KV cache dtype override. When non-empty, `layer_dtypes[i]`
    /// specifies the dtype for attention layer `i`. When empty, all layers
    /// use the uniform `dtype` field (backward compatible).
    pub layer_dtypes: Vec<KvCacheDtype>,
    /// Per-layer (num_kv_heads, head_dim) overrides for heterogeneous
    /// attention models (e.g. Gemma-4 with sliding 16×256 vs full 4×512).
    /// When non-empty, `layer_dims[i]` specifies the (nkv, hd) for layer
    /// `i`; allocation and kernel stride computations use these per-layer
    /// values so writes/reads land at the correct offsets. When empty,
    /// all layers use the uniform `num_kv_heads`/`head_dim` (backward
    /// compatible — homogeneous models need no change).
    pub layer_dims: Vec<(usize, usize)>,
    /// `--high-speed-swap` HBM-shrink knob (Phase 6.1). When `Some(N)`,
    /// each sequence is capped at `N` HBM-resident blocks; older blocks
    /// are evicted to disk via `HighSpeedSwap` and read back on demand.
    /// `None` (default) preserves the existing behavior — sequences hold
    /// every block in HBM forever and rely on `--swap-space-gb` for
    /// admission control.
    pub cache_blocks_per_seq: Option<u32>,
    /// Randomized-SVD / Oja online subspace protection rank (`0` = disabled,
    /// `4`, `8`, or `16` = active BF16 sidecar pools, Theorem #17).
    pub subspace_rank: usize,
}

impl KvCacheConfig {
    /// Resolve the effective dtype for a given attention layer index.
    pub fn dtype_for_layer(&self, layer_idx: usize) -> KvCacheDtype {
        if layer_idx < self.layer_dtypes.len() {
            self.layer_dtypes[layer_idx]
        } else {
            self.dtype
        }
    }

    /// Checked bytes per block (K or V, not both) for a specific dtype and
    /// `(num_kv_heads, head_dim)` pair. Returns `None` on `usize` overflow.
    fn checked_block_bytes_dims(
        &self,
        dtype: KvCacheDtype,
        nkv: usize,
        hd: usize,
    ) -> Option<usize> {
        let elems = self.block_size.checked_mul(nkv)?.checked_mul(hd)?;
        match dtype {
            KvCacheDtype::Bf16
            | KvCacheDtype::Bf16KTurbo4V
            | KvCacheDtype::Bf16KTurbo3V
            | KvCacheDtype::Bf16KTurbo2V => elems.checked_mul(2),
            KvCacheDtype::Fp8
            | KvCacheDtype::Fp8KTurbo4V
            | KvCacheDtype::Fp8KTurbo3V
            | KvCacheDtype::Fp8KTurbo2V => Some(elems),
            KvCacheDtype::Nvfp4
            | KvCacheDtype::Turbo4
            | KvCacheDtype::Turbo4KTurbo3V
            | KvCacheDtype::Turbo4KTurbo8V => {
                // Both NVFP4 and Turbo4 use 4-bit data + FP8 per-group scales.
                // Same byte layout, different codebook (E2M1 vs Lloyd-Max).
                let data = elems / 2; // 2 nibbles per byte
                let num_groups = elems / NVFP4_GROUP_SIZE;
                data.checked_add(num_groups) // +1 FP8 scale byte per group
            }
            KvCacheDtype::Turbo3 | KvCacheDtype::Turbo3KTurbo8V => {
                // 3-bit WHT + Lloyd-Max (8 levels). Packed: 8 values in 3 bytes.
                let data = (elems / 8)
                    .checked_mul(3)?
                    .checked_add(((elems % 8) * 3).div_ceil(8))?;
                let num_groups = elems / NVFP4_GROUP_SIZE;
                data.checked_add(num_groups)
            }
            KvCacheDtype::Turbo2 => {
                // 2-bit WHT + Lloyd-Max (4 levels). Packed: 4 values per byte.
                let data = elems / 4;
                let num_groups = elems / NVFP4_GROUP_SIZE;
                data.checked_add(num_groups)
            }
            KvCacheDtype::Turbo8 => {
                let num_groups = elems / NVFP4_GROUP_SIZE;
                elems.checked_add(num_groups.checked_mul(2)?)
            }
        }
    }

    /// Bytes per block (K or V, not both) for a specific dtype and
    /// (num_kv_heads, head_dim) pair. Per-layer callers pass their layer's
    /// actual dimensions; homogeneous callers pass the global values.
    fn block_bytes_dims(&self, dtype: KvCacheDtype, nkv: usize, hd: usize) -> usize {
        self.checked_block_bytes_dims(dtype, nkv, hd)
            .unwrap_or(usize::MAX)
    }

    /// V-side bytes per block for a specific (asym-aware) dtype and dims.
    /// For symmetric dtypes, equals `k_block_bytes_dims`.
    /// For asymmetric dtypes, returns the V component (e.g. `Bf16KTurbo3V` → turbo3 bytes).
    pub fn v_block_bytes_dims(&self, dtype: KvCacheDtype, nkv: usize, hd: usize) -> usize {
        let (_, v) = dtype.kv_pair();
        self.block_bytes_dims(v, nkv, hd)
    }

    /// K-side bytes per block for a specific (asym-aware) dtype and dims.
    /// For symmetric dtypes, returns the same value as `block_bytes_dims`.
    /// For asymmetric dtypes, returns the K component (e.g. `Bf16KTurbo3V` → bf16 bytes).
    pub fn k_block_bytes_dims(&self, dtype: KvCacheDtype, nkv: usize, hd: usize) -> usize {
        let (k, _) = dtype.kv_pair();
        self.block_bytes_dims(k, nkv, hd)
    }

    /// Checked K-side bytes per block for `layer_idx`. Returns `None` on overflow.
    #[must_use]
    pub fn checked_k_block_bytes_for_layer(&self, layer_idx: usize) -> Option<usize> {
        let (nkv, hd) = self.dims_for_layer(layer_idx);
        let (k, _) = self.dtype_for_layer(layer_idx).kv_pair();
        self.checked_block_bytes_dims(k, nkv, hd)
    }

    /// Checked V-side bytes per block for `layer_idx`. Returns `None` on overflow.
    #[must_use]
    pub fn checked_v_block_bytes_for_layer(&self, layer_idx: usize) -> Option<usize> {
        let (nkv, hd) = self.dims_for_layer(layer_idx);
        let (_, v) = self.dtype_for_layer(layer_idx).kv_pair();
        self.checked_block_bytes_dims(v, nkv, hd)
    }

    /// K-side bytes per block for a specific attention layer.
    /// Replaces the legacy single-stride view for asym dtypes by routing
    /// through the K component of the dtype pair.
    pub fn k_block_bytes_for_layer(&self, layer_idx: usize) -> usize {
        let (nkv, hd) = self.dims_for_layer(layer_idx);
        self.k_block_bytes_dims(self.dtype_for_layer(layer_idx), nkv, hd)
    }

    /// V-side bytes per block for a specific attention layer.
    /// For symmetric dtypes this equals `k_block_bytes_for_layer`.
    pub fn v_block_bytes_for_layer(&self, layer_idx: usize) -> usize {
        let (nkv, hd) = self.dims_for_layer(layer_idx);
        self.v_block_bytes_dims(self.dtype_for_layer(layer_idx), nkv, hd)
    }

    /// Legacy name: bytes per block using global dims and a given dtype.
    /// Used when the caller has a uniform KV geometry; prefer
    /// `block_bytes_for_layer` for layer-aware paths.
    fn block_bytes_for_dtype(&self, dtype: KvCacheDtype) -> usize {
        self.block_bytes_dims(dtype, self.num_kv_heads, self.head_dim)
    }

    /// Bytes per block per layer (K or V, not both), using the uniform dtype.
    pub fn block_bytes(&self) -> usize {
        self.block_bytes_for_dtype(self.dtype)
    }

    /// (num_kv_heads, head_dim) for a specific attention layer.
    /// Falls back to the global values when no per-layer override is set.
    pub fn dims_for_layer(&self, layer_idx: usize) -> (usize, usize) {
        if layer_idx < self.layer_dims.len() {
            self.layer_dims[layer_idx]
        } else {
            (self.num_kv_heads, self.head_dim)
        }
    }

    /// Bytes per block for a specific attention layer (K or V, not both).
    /// Uses per-layer (nkv, hd) from `layer_dims` when set — this lets
    /// heterogeneous layers (Gemma-4 sliding vs full) allocate tight,
    /// correctly-sized pools so the kernel's per-layer stride matches
    /// the allocation layout.
    pub fn block_bytes_for_layer(&self, layer_idx: usize) -> usize {
        let (nkv, hd) = self.dims_for_layer(layer_idx);
        self.block_bytes_dims(self.dtype_for_layer(layer_idx), nkv, hd)
    }

    /// Bytes per block per layer (K + V combined), using the uniform dtype and
    /// global KV geometry. Accounts for asymmetric K/V dtypes.
    pub fn block_bytes_kv(&self) -> usize {
        let (k, v) = self.dtype.kv_pair();
        let kb = self.checked_block_bytes_dims(k, self.num_kv_heads, self.head_dim);
        let vb = self.checked_block_bytes_dims(v, self.num_kv_heads, self.head_dim);
        kb.zip(vb)
            .and_then(|(k_bytes, v_bytes)| k_bytes.checked_add(v_bytes))
            .unwrap_or(usize::MAX)
    }

    /// Sum of K+V block bytes across all layers for one block slot.
    /// Accounts for mixed dtypes when layer_dtypes is set, asym K/V splits,
    /// and Theorem #17 subspace sidecar coordinates when `subspace_rank > 0`.
    pub fn block_bytes_kv_all_layers(&self) -> usize {
        let base: usize = (0..self.num_layers)
            .try_fold(0usize, |acc, i| {
                let k = self.checked_k_block_bytes_for_layer(i)?;
                let v = self.checked_v_block_bytes_for_layer(i)?;
                acc.checked_add(k)?.checked_add(v)
            })
            .unwrap_or(usize::MAX);
        if self.subspace_rank == 0 {
            base
        } else {
            let sub = crate::kv_cache_subspace::subspace_block_bytes_all_layers(self)
                .unwrap_or(usize::MAX);
            base.saturating_add(sub)
        }
    }

    /// Cache stride in elements (for FP8/BF16 kernels).
    /// Elements per block = block_size * num_kv_heads * head_dim.
    pub fn cache_stride_elements(&self) -> usize {
        self.block_size * self.num_kv_heads * self.head_dim
    }

    /// NVFP4 data section bytes per block (packed E2M1 nibbles).
    pub fn nvfp4_data_bytes(&self) -> usize {
        self.block_size * self.num_kv_heads * self.head_dim / 2
    }

    /// NVFP4 scale section bytes per block (FP8 per-group scales).
    pub fn nvfp4_scale_bytes(&self) -> usize {
        self.block_size * self.num_kv_heads * self.head_dim / NVFP4_GROUP_SIZE
    }

    /// Turbo4 data section bytes (same layout as NVFP4: 4-bit packed).
    pub fn turbo4_data_bytes(&self) -> usize {
        self.nvfp4_data_bytes()
    }

    /// Turbo4 scale section bytes (same layout as NVFP4: FP8 per-group).
    pub fn turbo4_scale_bytes(&self) -> usize {
        self.nvfp4_scale_bytes()
    }

    /// Turbo3 data section bytes (3-bit packed: 8 values in 3 bytes).
    pub fn turbo3_data_bytes(&self) -> usize {
        let elems = self.block_size * self.num_kv_heads * self.head_dim;
        (elems * 3).div_ceil(8)
    }

    /// Turbo3 scale section bytes (FP8 per-group, same as turbo4).
    pub fn turbo3_scale_bytes(&self) -> usize {
        self.nvfp4_scale_bytes()
    }

    /// Turbo2 data section bytes (2-bit packed: 4 values per byte).
    pub fn turbo2_data_bytes(&self) -> usize {
        let elems = self.block_size * self.num_kv_heads * self.head_dim;
        elems / 4
    }

    /// Turbo2 scale section bytes (FP8 per-group, same as turbo3/turbo4).
    pub fn turbo2_scale_bytes(&self) -> usize {
        self.nvfp4_scale_bytes()
    }

    /// Turbo8 data section bytes (FP8 E4M3: 1 byte per element).
    pub fn turbo8_data_bytes(&self) -> usize {
        self.block_size * self.num_kv_heads * self.head_dim
    }

    /// Turbo8 scale section bytes — **BF16 per-group scales** (2 bytes
    /// each, vs the 1-byte FP8 scales NVFP4/Turbo3/Turbo4 use). The
    /// BF16 upgrade is what makes Turbo8 viable across many-layer models
    /// like MiniMax M2.7 (58 Turbo8 layers under auto HP=2). Returns
    /// `(num_groups) * 2` bytes total.
    pub fn turbo8_scale_bytes(&self) -> usize {
        // num_groups = elems / GROUP_SIZE; each scale is 2 bytes (BF16).
        self.nvfp4_scale_bytes() * 2
    }
}

/// Per-layer KV cache pool.
struct LayerPool {
    k_pool: DevicePtr,
    v_pool: DevicePtr,
    /// Stride between K blocks in bytes (may differ from V for asym dtypes).
    k_block_stride: usize,
    /// Stride between V blocks in bytes (may differ from K for asym dtypes).
    v_block_stride: usize,
    /// Effective dtype for this layer.
    dtype: KvCacheDtype,
    /// True when V aliases K storage (e.g. MLA/DSA single-latent pool).
    v_aliases_k: bool,
    /// Optional Theorem #17 subspace sidecar pools (`None` when `subspace_rank == 0`
    /// or when this boundary layer is `Bf16`).
    subspace: Option<crate::kv_cache_subspace::SubspaceLayerPool>,
}

/// Paged KV cache across all attention layers.
pub struct PagedKvCache {
    cache_id: u64,
    layers: Vec<LayerPool>,
    num_blocks: usize,
    free_blocks: Vec<u32>,
    /// Per-block reference count. Enables shared blocks (prefix caching).
    /// Default: 1 on alloc, freed when decremented to 0.
    block_ref_counts: Vec<u32>,
    config: KvCacheConfig,
    /// Which pools came from the backend's carveout.
    placement: KvPlacement,
}

// Source-pinned by glm53_dsa_tests (full SHA-256): lint here, not in the file.
#[allow(clippy::manual_is_multiple_of)]
mod glm53_dsa;
mod paged_impl;
mod placement;
pub mod zero_runs;
pub use glm53_dsa::*;
pub use placement::{CarveoutOrder, KvBuffer, KvPlacement};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_tq_plus;
