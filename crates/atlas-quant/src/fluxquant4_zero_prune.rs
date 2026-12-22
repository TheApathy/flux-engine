// SPDX-License-Identifier: AGPL-3.0-only

//! Unified zero-pruning matrix-gauge `FluxQuant-4` engine for single-Spark
//! `GLM-5.3-Flash` (`320B`) and `DeepSeek-V4.1-Flash` (`~545B`).
//!
//! Combines three orthogonal, zero-pruning compression layers that preserve native
//! NVIDIA Blackwell (`sm_121a` GB10) `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` execution
//! in linear SRAM space (`0` DRAM decompression workspace):
//!
//! 1. **Zero-Cost Matrix Gauge Pre-Conditioner (`0` metadata bytes):**
//!    - **Shared-Input Block-Walsh-Hadamard Orthogonal Gauge**
//!      $\mathbf{Q} = (\mathbf{I}_{d/B} \otimes \mathbf{H}_B)\mathbf{S} \in \mathcal{O}(d)$,
//!      applied once per token (`O(d)` register butterfly) and absorbed offline into
//!      router and expert matrices, plus optional output gauge $\mathbf{Q}_{\text{out}}$.
//!    - **Exact SwiGLU Monomial + Cross-Expert Hungarian Alignment Gauge**
//!      $(\mathbf{\Pi}_e \in S_{d_{ff}}, \mathbf{D}_e = \operatorname{diag}(\pm 2^{k_j}))$,
//!      aligning hidden neurons across experts to their cluster centroids (`Git Re-Basin`)
//!      at `0` runtime FLOPs and `0` metadata bytes.
//! 2. **Profile A (`GLM-5.3-Flash`, `304.41B` routed experts + `10.85 GiB` spine):**
//!    Stacks Matrix Gauge + Shared `NVFP4` Cluster Bases $\widehat{\mathbf{B}}_c$ +
//!    Hessian `Block-LDLQ` Entropy-Constrained `NVFP4` + Lossless `DFloat4` (`4 KB` `smem`
//!    LUT) + Rank-16 `FP8 E4M3` Hessian `EoRA` (`~2.65–2.75 bpw`, `>= 21.5+ dB` H-SQNR).
//! 3. **Profile B (`DeepSeek-V4.1-Flash`, `529.99B` routed experts + `8.50 GiB` spine):**
//!    Stacks Matrix Gauge + Shared `NVFP4` Cluster Bases $\widehat{\mathbf{B}}_c$ +
//!    Variable-Rate `Hot-1536 + Block-512` Canonical Huffman over `E8-NVFP4` (`65,536`
//!    exact $E_8 \cap \text{E2M1}^8$ codewords + modal-delta `UE4M3` scales, `~1.15–1.30 bpw`
//!    residual -> `~1.52–1.62 bpw` total) + optional `FP8 EoRA`, decoding every 8-vector
//!    in a single 32-bit peek straight to `u32` (`8 × E2M1` nibbles).

use std::cmp::Ordering;
use std::sync::OnceLock;

use thiserror::Error;

use crate::dfloat4::{
    DFLOAT4_DEFAULT_TILE_K, DFLOAT4_MAX_SCALE_CODE_BITS, DFLOAT4_MMA_K, DFLOAT4_PAIR_SYMBOLS,
    DFLOAT4_SCALE_LUT_LEN, DFLOAT4_SCALE_SYMBOLS, DFLOAT4_TILE_N, DFLOAT4_WARP_LANES,
    DFloat4Codebook, DFloat4Error, DFloat4Tensor, DFloat4WarpTileHeader, E2M1_CANON15_NIBBLES,
    E2M1_CANON15_VALS, NVFP4_GROUP_SIZE, build_bounded_huffman_lengths, canonicalize_e2m1_byte,
    collect_dfloat4_frequencies, e2m1_to_f32, f32_to_canonical_e2m1_rn, f32_to_ue4m3_rn,
    ue4m3_to_f32,
};
use crate::e8_nvfp4::{
    E8_CODEBOOK_SIZE, E8Nvfp4Codebook, E8Nvfp4Error, E8Nvfp4QuantizedMatrix, PrecomputedHessian,
    compute_hessian_rayleigh_scale, f32_to_ue4m3, global_e8_codebook, pack_e2m1x8, unpack_e2m1x8,
};
use crate::fp8::fp8_e4m3_to_f32;
use crate::sparse_nvfp4_eora::{Fp8EoraAdapter, SparseNvfp4Error, fit_hessian_eora_fp8_with_chol};

/// Default Walsh-Hadamard block dimension (`128` -> 7-stage register butterfly).
pub const HADAMARD_BLOCK_128: usize = 128;

/// Number of direct high-frequency `E8-NVFP4` codewords stored in `6 KB` GPU `smem` (`1536 × u32`).
pub const VR_E8_HOT_SYMBOLS: usize = 1_536;

/// Number of 128-codeword block-escape prefixes covering all `65,536` `E8-NVFP4` codewords (`65536 / 128 = 512`).
pub const VR_E8_BLOCK_SYMBOLS: usize = 512;

/// Total alphabet size of the Variable-Rate `E8-NVFP4` Huffman tree (`1536 + 512 = 2048`).
pub const VR_E8_TOTAL_SYMBOLS: usize = VR_E8_HOT_SYMBOLS + VR_E8_BLOCK_SYMBOLS;

/// Maximum Huffman prefix bit-length for Variable-Rate `E8-NVFP4` (`2^12 = 4096 × u16 = 8 KB` `smem` LUT).
pub const VR_E8_MAX_CODE_BITS: u8 = 12;

/// Number of entries in the GPU `smem` Huffman LUT for Variable-Rate `E8-NVFP4` (`4096`).
pub const VR_E8_LUT_LEN: usize = 1 << VR_E8_MAX_CODE_BITS;

/// Number of literal suffix bits appended to a `VR_E8_BLOCK_SYMBOLS` prefix (`2^7 = 128`).
pub const VR_E8_BLOCK_SUFFIX_BITS: u32 = 7;

/// Number of Conway-Sloane sorted-magnitude leader orbits in `C_65536` (`14` Coset-0 + `6` Coset-1 + `1` L17).
pub const E8_NUM_ORBITS: usize = 21;

/// Exact Coset-0 (`D_8`) leader table `(norm_sq, magnitudes)` matching `e8_nvfp4.rs`.
const COS0_ORBIT_LEADERS: [(u8, [u8; 8]); 14] = [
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

/// Exact Coset-1 (`D_8 + 1/2`) leader table `(norm_sq, num_three_halves)` matching `e8_nvfp4.rs`.
const COS1_ORBIT_LEADERS: [(u8, usize); 6] = [(2, 0), (4, 1), (6, 2), (8, 3), (10, 4), (12, 5)];

/// Errors returned by unified zero-pruning `FluxQuant-4` gauge, alignment, and compression routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum FluxQuant4Error {
    /// Matrix or vector dimensions violate structural invariants.
    #[error("invalid dimensions [{rows}, {cols}] in {context}: {reason}")]
    InvalidDimensions {
        /// Subsystem context.
        context: &'static str,
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
        /// Violated invariant description.
        reason: &'static str,
    },

    /// Provided slice length disagrees with expected element count.
    #[error("buffer length mismatch for {field}: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Buffer identifier.
        field: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },

    /// Invalid Hadamard block size (must be a power of two dividing `dim`).
    #[error("invalid Hadamard block size {block_size} for dimension {dim}")]
    InvalidHadamardBlock {
        /// Requested block size.
        block_size: usize,
        /// Vector dimension.
        dim: usize,
    },

    /// Invalid SwiGLU monomial permutation, sign, or dyadic exponent shift.
    #[error("invalid SwiGLU monomial gauge: {reason}")]
    InvalidGauge {
        /// Explanation of the invalid gauge parameter.
        reason: &'static str,
    },

    /// Invalid cluster count for cross-expert cluster-delta compression.
    #[error("invalid cluster count {num_clusters} for {num_experts} experts")]
    InvalidClusterConfig {
        /// Number of experts.
        num_experts: usize,
        /// Requested number of shared clusters.
        num_clusters: usize,
    },

    /// Underlying `DFloat4` codec or tensor error.
    #[error("dfloat4 error: {0}")]
    DFloat4(#[from] DFloat4Error),

    /// Underlying `E8-NVFP4` lattice or Hessian factorization error.
    #[error("e8-nvfp4 error: {0}")]
    E8Nvfp4(#[from] E8Nvfp4Error),

    /// Underlying `FP8 EoRA` low-rank fitting error.
    #[error("eora error: {0}")]
    Eora(#[from] SparseNvfp4Error),

    /// Corrupt or out-of-bounds `VrE8Tensor` bitstream or codebook.
    #[error("corrupt vr-e8 bitstream: {reason}")]
    CorruptVrE8Bitstream {
        /// Validation failure reason.
        reason: &'static str,
    },
}

// ── 1. Zero-Cost Block-Walsh-Hadamard Orthogonal Gauge ──────────────────────

/// Rademacher sign pre-conditioning mode for [`BlockHadamardGauge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HadamardSignMode {
    /// Pure block Walsh-Hadamard transform (`S = I`).
    Identity,
    /// Deterministic Rademacher diagonal `S = diag(±1)` seeded via SplitMix64 (`QuIP#` incoherence).
    #[default]
    DeterministicRademacher,
}

/// Output row-space orthogonal gauge mode on weight matrices (`y = Q_out^T (W_rot (Q_in x))`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputGaugeMode {
    /// Output rows remain unrotated (`Q_out = I`, e.g. before fused elementwise `SiLU` on `gate_proj`).
    Disabled,
    /// Apply `128`-block Walsh-Hadamard + Rademacher gauge along output rows (`down_proj` / linear).
    #[default]
    BlockHadamard128,
}

/// LoftQ-style pre-quantization low-rank SVD deflation mode before residual quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreSvdDeflation {
    /// Quantize `R_e` directly and fit `EoRA` once on the post-quantization error.
    Disabled,
    /// Deflate top-`r` singular modes before quantization (`R_e - L_0 R_0`) to shrink residual entropy,
    /// then refit `EoRA` `(L_e, R_e)` in closed form on `R_e - ΔW_hat_e` (`0` extra runtime cost).
    #[default]
    Enabled,
}

/// Orthogonal block-Walsh-Hadamard matrix gauge $\mathbf{Q} = (\mathbf{I}_{d/B} \otimes \mathbf{H}_B)\mathbf{S}$.
///
/// Satisfies $\mathbf{Q}^\top \mathbf{Q} = \mathbf{Q} \mathbf{Q}^\top = \mathbf{I}_d$ exactly.
/// Costs `0` metadata bytes (fully determined by `(dim, block_size, sign_mode, seed)`) and
/// executes in `O(d log2 B)` register operations on GPU (`2` intra-thread + `5` warp-shuffle
/// stages for `B = 128`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockHadamardGauge {
    dim: usize,
    block_size: usize,
    signs: Vec<i8>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn fwht_in_place_f64(block: &mut [f64]) {
    let n = block.len();
    let mut h = 1usize;
    while h < n {
        for base in (0..n).step_by(h * 2) {
            for j in base..(base + h) {
                let u = block[j];
                let v = block[j + h];
                block[j] = u + v;
                block[j + h] = u - v;
            }
        }
        h <<= 1;
    }
    let scale = 1.0 / (n as f64).sqrt();
    for x in block.iter_mut() {
        *x *= scale;
    }
}

impl BlockHadamardGauge {
    /// Constructs a validated [`BlockHadamardGauge`] for dimension `dim` and power-of-two `block_size`.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::InvalidHadamardBlock`] if `dim == 0`, `block_size == 0`,
    /// `!block_size.is_power_of_two()`, or `dim % block_size != 0`.
    pub fn try_new(
        dim: usize,
        block_size: usize,
        sign_mode: HadamardSignMode,
        seed: u64,
    ) -> Result<Self, FluxQuant4Error> {
        if dim == 0
            || block_size == 0
            || !block_size.is_power_of_two()
            || !dim.is_multiple_of(block_size)
        {
            return Err(FluxQuant4Error::InvalidHadamardBlock { block_size, dim });
        }
        let mut signs = vec![1i8; dim];
        if sign_mode == HadamardSignMode::DeterministicRademacher {
            for (i, slot) in signs.iter_mut().enumerate() {
                let h = splitmix64(seed ^ (i as u64));
                *slot = if (h & 1) != 0 { -1 } else { 1 };
            }
        }
        Ok(Self {
            dim,
            block_size,
            signs,
        })
    }

    /// Vector dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Hadamard block size `B` (power of two dividing `dim`).
    #[inline]
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Diagonal Rademacher signs `S` (`+1` or `-1` per coordinate).
    #[inline]
    #[must_use]
    pub fn signs(&self) -> &[i8] {
        &self.signs
    }

    /// Packs `signs` into little-endian `u32` bitmasks (`bit = 1` iff `sign == -1`) for GPU upload.
    #[must_use]
    pub fn signs_bitmask_u32(&self) -> Vec<u32> {
        let words = self.dim.div_ceil(32);
        let mut mask = vec![0u32; words];
        for (i, &s) in self.signs.iter().enumerate() {
            if s < 0 {
                mask[i >> 5] |= 1u32 << (i & 31);
            }
        }
        mask
    }

    /// Applies forward orthogonal transform $\tilde{\mathbf{x}} = \mathbf{Q}\mathbf{x} = (\mathbf{I} \otimes \mathbf{H}_B)(\mathbf{S}\mathbf{x})$ in FP64.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `x.len() != self.dim`.
    pub fn apply_vec_in_place_f64(&self, x: &mut [f64]) -> Result<(), FluxQuant4Error> {
        if x.len() != self.dim {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "x",
                expected: self.dim,
                actual: x.len(),
            });
        }
        for (v, &s) in x.iter_mut().zip(self.signs.iter()) {
            if s < 0 {
                *v = -*v;
            }
        }
        for blk in x.chunks_exact_mut(self.block_size) {
            fwht_in_place_f64(blk);
        }
        Ok(())
    }

    /// Applies inverse/transpose transform $\mathbf{x} = \mathbf{Q}^\top \tilde{\mathbf{x}} = \mathbf{S}(\mathbf{I} \otimes \mathbf{H}_B)\tilde{\mathbf{x}}$ in FP64.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `y.len() != self.dim`.
    pub fn apply_vec_transpose_in_place_f64(&self, y: &mut [f64]) -> Result<(), FluxQuant4Error> {
        if y.len() != self.dim {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "y",
                expected: self.dim,
                actual: y.len(),
            });
        }
        for blk in y.chunks_exact_mut(self.block_size) {
            fwht_in_place_f64(blk);
        }
        for (v, &s) in y.iter_mut().zip(self.signs.iter()) {
            if s < 0 {
                *v = -*v;
            }
        }
        Ok(())
    }

    /// Applies forward $\mathbf{Q}$ across each row of a row-major `[rows, dim]` matrix (`W -> W Q^T` or `X -> X Q^T`).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `mat.len() != rows * self.dim`.
    pub fn apply_rows_f32(&self, mat: &[f32], rows: usize) -> Result<Vec<f32>, FluxQuant4Error> {
        if mat.len() != rows * self.dim {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "mat_rows",
                expected: rows * self.dim,
                actual: mat.len(),
            });
        }
        let mut out = vec![0.0f32; mat.len()];
        let mut buf = vec![0.0f64; self.dim];
        for r in 0..rows {
            let src = &mat[r * self.dim..(r + 1) * self.dim];
            for (d, &s) in buf.iter_mut().zip(src.iter()) {
                *d = f64::from(s);
            }
            self.apply_vec_in_place_f64(&mut buf)?;
            let dst = &mut out[r * self.dim..(r + 1) * self.dim];
            for (d, &s) in dst.iter_mut().zip(buf.iter()) {
                *d = s as f32;
            }
        }
        Ok(out)
    }

    /// Applies inverse $\mathbf{Q}^\top$ across each row of a row-major `[rows, dim]` matrix (`Y_rot -> Y_rot Q`).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `mat.len() != rows * self.dim`.
    pub fn apply_rows_transpose_f32(
        &self,
        mat: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, FluxQuant4Error> {
        if mat.len() != rows * self.dim {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "mat_rows_t",
                expected: rows * self.dim,
                actual: mat.len(),
            });
        }
        let mut out = vec![0.0f32; mat.len()];
        let mut buf = vec![0.0f64; self.dim];
        for r in 0..rows {
            let src = &mat[r * self.dim..(r + 1) * self.dim];
            for (d, &s) in buf.iter_mut().zip(src.iter()) {
                *d = f64::from(s);
            }
            self.apply_vec_transpose_in_place_f64(&mut buf)?;
            let dst = &mut out[r * self.dim..(r + 1) * self.dim];
            for (d, &s) in dst.iter_mut().zip(buf.iter()) {
                *d = s as f32;
            }
        }
        Ok(out)
    }

    /// Applies forward $\mathbf{Q}$ along columns of a `[dim, cols]` matrix (`W -> Q W`).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `mat.len() != self.dim * cols`.
    pub fn apply_cols_f32(&self, mat: &[f32], cols: usize) -> Result<Vec<f32>, FluxQuant4Error> {
        let expected = self
            .dim
            .checked_mul(cols)
            .ok_or(FluxQuant4Error::InvalidDimensions {
                context: "BlockHadamardGauge::apply_cols_f32",
                rows: self.dim,
                cols,
                reason: "matrix size overflow",
            })?;
        if mat.len() != expected {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "mat_cols",
                expected,
                actual: mat.len(),
            });
        }
        let mut out = vec![0.0f32; expected];
        let mut blk_f64 = vec![0.0f64; self.block_size * cols];
        let inv_sqrt = 1.0f64 / (self.block_size as f64).sqrt();
        for blk_base in (0..self.dim).step_by(self.block_size) {
            // Load block into f64 and apply Rademacher signs S along rows first.
            for r_off in 0..self.block_size {
                let sign = if self.signs[blk_base + r_off] < 0 {
                    -1.0f64
                } else {
                    1.0f64
                };
                let src = &mat[(blk_base + r_off) * cols..(blk_base + r_off + 1) * cols];
                let dst = &mut blk_f64[r_off * cols..(r_off + 1) * cols];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(s) * sign;
                }
            }
            // Vectorized row-wise FWHT in f64 across all `cols` simultaneously!
            let mut h = 1usize;
            while h < self.block_size {
                for base in (0..self.block_size).step_by(h * 2) {
                    for j in base..(base + h) {
                        let r_u = j;
                        let r_v = j + h;
                        let (top, bot) = blk_f64.split_at_mut(r_v * cols);
                        let u_slice = &mut top[r_u * cols..(r_u + 1) * cols];
                        let v_slice = &mut bot[..cols];
                        for (u, v) in u_slice.iter_mut().zip(v_slice.iter_mut()) {
                            let uf = *u;
                            let vf = *v;
                            *u = uf + vf;
                            *v = uf - vf;
                        }
                    }
                }
                h <<= 1;
            }
            for r_off in 0..self.block_size {
                let src = &blk_f64[r_off * cols..(r_off + 1) * cols];
                let dst = &mut out[(blk_base + r_off) * cols..(blk_base + r_off + 1) * cols];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = (s * inv_sqrt) as f32;
                }
            }
        }
        Ok(out)
    }

    /// Applies inverse $\mathbf{Q}^\top$ along columns of a `[dim, cols]` matrix (`W_rot -> Q^T W_rot`).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `mat.len() != self.dim * cols`.
    pub fn apply_cols_transpose_f32(
        &self,
        mat: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, FluxQuant4Error> {
        let expected = self
            .dim
            .checked_mul(cols)
            .ok_or(FluxQuant4Error::InvalidDimensions {
                context: "BlockHadamardGauge::apply_cols_transpose_f32",
                rows: self.dim,
                cols,
                reason: "matrix size overflow",
            })?;
        if mat.len() != expected {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "mat_cols_t",
                expected,
                actual: mat.len(),
            });
        }
        let mut out = vec![0.0f32; expected];
        let mut blk_f64 = vec![0.0f64; self.block_size * cols];
        let inv_sqrt = 1.0f64 / (self.block_size as f64).sqrt();
        for blk_base in (0..self.dim).step_by(self.block_size) {
            for r_off in 0..self.block_size {
                let src = &mat[(blk_base + r_off) * cols..(blk_base + r_off + 1) * cols];
                let dst = &mut blk_f64[r_off * cols..(r_off + 1) * cols];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(s);
                }
            }
            let mut h = 1usize;
            while h < self.block_size {
                for base in (0..self.block_size).step_by(h * 2) {
                    for j in base..(base + h) {
                        let r_u = j;
                        let r_v = j + h;
                        let (top, bot) = blk_f64.split_at_mut(r_v * cols);
                        let u_slice = &mut top[r_u * cols..(r_u + 1) * cols];
                        let v_slice = &mut bot[..cols];
                        for (u, v) in u_slice.iter_mut().zip(v_slice.iter_mut()) {
                            let uf = *u;
                            let vf = *v;
                            *u = uf + vf;
                            *v = uf - vf;
                        }
                    }
                }
                h <<= 1;
            }
            for r_off in 0..self.block_size {
                let s = if self.signs[blk_base + r_off] < 0 {
                    -inv_sqrt
                } else {
                    inv_sqrt
                };
                let src = &blk_f64[r_off * cols..(r_off + 1) * cols];
                let dst = &mut out[(blk_base + r_off) * cols..(blk_base + r_off + 1) * cols];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = (v * s) as f32;
                }
            }
        }
        Ok(out)
    }

    /// Transforms a symmetric calibration Hessian $\mathbf{H} \mapsto \tilde{\mathbf{H}} = \mathbf{Q}\mathbf{H}\mathbf{Q}^\top$
    /// in $O(d^2 \log_2 B)$ operations while preserving exact symmetry.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `hessian.len() != self.dim * self.dim`.
    pub fn congruence_hessian_f32(&self, hessian: &[f32]) -> Result<Vec<f32>, FluxQuant4Error> {
        let h_q = self.apply_rows_f32(hessian, self.dim)?;
        let mut q_h_qt = self.apply_cols_f32(&h_q, self.dim)?;
        for i in 0..self.dim {
            for j in (i + 1)..self.dim {
                let avg = 0.5 * q_h_qt[i * self.dim + j] + 0.5 * q_h_qt[j * self.dim + i];
                q_h_qt[i * self.dim + j] = avg;
                q_h_qt[j * self.dim + i] = avg;
            }
        }
        Ok(q_h_qt)
    }
}

// ── 2. Exact SwiGLU Monomial Gauge & Jonker-Volgenant Hungarian Alignment ────

/// Row-major triplet `(W_gate, W_up, W_down)` of a SwiGLU MLP or MoE expert.
#[derive(Debug, Clone, PartialEq)]
pub struct SwigluExpertWeights<T> {
    d_model: usize,
    d_ff: usize,
    w_gate: Vec<T>,
    w_up: Vec<T>,
    w_down: Vec<T>,
}

impl<T: Copy> SwigluExpertWeights<T> {
    /// Validates and builds a [`SwigluExpertWeights`] container.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `d_model == 0`, `d_ff == 0`, or buffer lengths mismatch.
    pub fn try_new(
        d_model: usize,
        d_ff: usize,
        w_gate: Vec<T>,
        w_up: Vec<T>,
        w_down: Vec<T>,
    ) -> Result<Self, FluxQuant4Error> {
        if d_model == 0 || d_ff == 0 {
            return Err(FluxQuant4Error::InvalidDimensions {
                context: "SwigluExpertWeights",
                rows: d_ff,
                cols: d_model,
                reason: "d_model and d_ff must be positive",
            });
        }
        let expected = d_model * d_ff;
        if w_gate.len() != expected {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "w_gate",
                expected,
                actual: w_gate.len(),
            });
        }
        if w_up.len() != expected {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "w_up",
                expected,
                actual: w_up.len(),
            });
        }
        if w_down.len() != expected {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "w_down",
                expected,
                actual: w_down.len(),
            });
        }
        Ok(Self {
            d_model,
            d_ff,
            w_gate,
            w_up,
            w_down,
        })
    }

    /// Model hidden dimension (`d_model`).
    #[inline]
    #[must_use]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    /// Intermediate FFN dimension (`d_ff`).
    #[inline]
    #[must_use]
    pub const fn d_ff(&self) -> usize {
        self.d_ff
    }

    /// Gate projection `[d_ff, d_model]`.
    #[inline]
    #[must_use]
    pub fn w_gate(&self) -> &[T] {
        &self.w_gate
    }

    /// Up projection `[d_ff, d_model]`.
    #[inline]
    #[must_use]
    pub fn w_up(&self) -> &[T] {
        &self.w_up
    }

    /// Down projection `[d_model, d_ff]`.
    #[inline]
    #[must_use]
    pub fn w_down(&self) -> &[T] {
        &self.w_down
    }
}

impl SwigluExpertWeights<f64> {
    /// Evaluates exact FP64 SwiGLU forward pass $\mathbf{y} = \mathbf{W}_{\text{down}}(\operatorname{SiLU}(\mathbf{W}_{\text{gate}}\mathbf{x}) \odot (\mathbf{W}_{\text{up}}\mathbf{x}))$.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `x.len() != m * self.d_model`.
    pub fn forward_f64(&self, x: &[f64], m: usize) -> Result<Vec<f64>, FluxQuant4Error> {
        if x.len() != m * self.d_model {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "x",
                expected: m * self.d_model,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0f64; m * self.d_model];
        let mut h = vec![0.0f64; self.d_ff];
        for tok in 0..m {
            let xr = &x[tok * self.d_model..(tok + 1) * self.d_model];
            for (j, h_slot) in h.iter_mut().enumerate().take(self.d_ff) {
                let gr = &self.w_gate[j * self.d_model..(j + 1) * self.d_model];
                let ur = &self.w_up[j * self.d_model..(j + 1) * self.d_model];
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for c in 0..self.d_model {
                    g_acc += gr[c] * xr[c];
                    u_acc += ur[c] * xr[c];
                }
                let silu_g = g_acc / (1.0 + (-g_acc).exp());
                *h_slot = silu_g * u_acc;
            }
            let yr = &mut out[tok * self.d_model..(tok + 1) * self.d_model];
            for (r, yr_slot) in yr.iter_mut().enumerate().take(self.d_model) {
                let dr = &self.w_down[r * self.d_ff..(r + 1) * self.d_ff];
                let mut d_acc = 0.0f64;
                for (j, &hj) in h.iter().enumerate().take(self.d_ff) {
                    d_acc += dr[j] * hj;
                }
                *yr_slot = d_acc;
            }
        }
        Ok(out)
    }
}

impl SwigluExpertWeights<f32> {
    /// Evaluates SwiGLU forward pass in FP64 accumulation over FP32 weights (`[m, d_model]`).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::LengthMismatch`] if `x.len() != m * self.d_model`.
    pub fn forward_f32(&self, x: &[f32], m: usize) -> Result<Vec<f32>, FluxQuant4Error> {
        if x.len() != m * self.d_model {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "x",
                expected: m * self.d_model,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0f32; m * self.d_model];
        let mut h = vec![0.0f64; self.d_ff];
        for tok in 0..m {
            let xr = &x[tok * self.d_model..(tok + 1) * self.d_model];
            for (j, h_slot) in h.iter_mut().enumerate().take(self.d_ff) {
                let gr = &self.w_gate[j * self.d_model..(j + 1) * self.d_model];
                let ur = &self.w_up[j * self.d_model..(j + 1) * self.d_model];
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for c in 0..self.d_model {
                    let xv = f64::from(xr[c]);
                    g_acc += f64::from(gr[c]) * xv;
                    u_acc += f64::from(ur[c]) * xv;
                }
                let silu_g = g_acc / (1.0 + (-g_acc).exp());
                *h_slot = silu_g * u_acc;
            }
            let yr = &mut out[tok * self.d_model..(tok + 1) * self.d_model];
            for (r, yr_slot) in yr.iter_mut().enumerate().take(self.d_model) {
                let dr = &self.w_down[r * self.d_ff..(r + 1) * self.d_ff];
                let mut d_acc = 0.0f64;
                for (j, &hj) in h.iter().enumerate().take(self.d_ff) {
                    d_acc += f64::from(dr[j]) * hj;
                }
                *yr_slot = d_acc as f32;
            }
        }
        Ok(out)
    }
}

/// Element $(\mathbf{\Pi}, \mathbf{D}) \in \mathcal{M}_{d_{ff}} = (\{\pm 2^{k_j}\})^{d_{ff}} \rtimes S_{d_{ff}}$
/// of the exact functionally lossless SwiGLU monomial gauge group (`0` runtime FLOPs, `0` metadata bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwigluMonomialGauge {
    perm: Vec<usize>,
    signs: Vec<i8>,
    exp_shifts: Vec<i8>,
}

impl SwigluMonomialGauge {
    /// Validates and constructs a [`SwigluMonomialGauge`].
    ///
    /// Aligned neuron `i` sources original neuron `perm[i]` with `w_up` scaled by
    /// `signs[i] * 2^{exp_shifts[i]}` and `w_down` column `i` scaled by `signs[i] * 2^{-exp_shifts[i]}`.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::InvalidGauge`] if `perm` is not a bijection, any sign is not `±1`,
    /// or any shift lies outside `-20..=20`.
    pub fn try_new(
        perm: Vec<usize>,
        signs: Vec<i8>,
        exp_shifts: Vec<i8>,
    ) -> Result<Self, FluxQuant4Error> {
        let n = perm.len();
        if n == 0 || signs.len() != n || exp_shifts.len() != n {
            return Err(FluxQuant4Error::InvalidGauge {
                reason: "empty or mismatched perm / signs / exp_shifts lengths",
            });
        }
        let mut seen = vec![false; n];
        for &p in &perm {
            if p >= n || seen[p] {
                return Err(FluxQuant4Error::InvalidGauge {
                    reason: "perm is not a bijection on 0..d_ff",
                });
            }
            seen[p] = true;
        }
        for &s in &signs {
            if s != 1 && s != -1 {
                return Err(FluxQuant4Error::InvalidGauge {
                    reason: "monomial sign must be +1 or -1",
                });
            }
        }
        for &k in &exp_shifts {
            if !(-20..=20).contains(&k) {
                return Err(FluxQuant4Error::InvalidGauge {
                    reason: "dyadic exponent shift out of [-20, 20] range",
                });
            }
        }
        Ok(Self {
            perm,
            signs,
            exp_shifts,
        })
    }

    /// Identity gauge on `d_ff` hidden neurons.
    #[must_use]
    pub fn identity(d_ff: usize) -> Self {
        Self {
            perm: (0..d_ff).collect(),
            signs: vec![1i8; d_ff],
            exp_shifts: vec![0i8; d_ff],
        }
    }

    /// Neuron permutation `perm[aligned_row] = orig_row`.
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Per-neuron signs `±1` applied to `w_up` and `w_down`.
    #[inline]
    #[must_use]
    pub fn signs(&self) -> &[i8] {
        &self.signs
    }

    /// Per-neuron dyadic exponent shifts `k_i` (`2^{k_i}` on `w_up`, `2^{-k_i}` on `w_down`).
    #[inline]
    #[must_use]
    pub fn exp_shifts(&self) -> &[i8] {
        &self.exp_shifts
    }

    /// Applies $(\mathbf{\Pi}\mathbf{W}_{\text{gate}}, \mathbf{D}\mathbf{\Pi}\mathbf{W}_{\text{up}}, \mathbf{W}_{\text{down}}\mathbf{\Pi}^\top \mathbf{D}^{-1})$ in FP64.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `weights.d_ff() != self.perm.len()`.
    pub fn apply_f64(
        &self,
        weights: &SwigluExpertWeights<f64>,
    ) -> Result<SwigluExpertWeights<f64>, FluxQuant4Error> {
        let d_ff = weights.d_ff();
        let d_model = weights.d_model();
        if d_ff != self.perm.len() {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "d_ff",
                expected: self.perm.len(),
                actual: d_ff,
            });
        }
        let mut w_gate = vec![0.0f64; d_ff * d_model];
        let mut w_up = vec![0.0f64; d_ff * d_model];
        let mut w_down = vec![0.0f64; d_model * d_ff];

        for i in 0..d_ff {
            let src = self.perm[i];
            let d_mul = f64::from(self.signs[i]) * 2.0f64.powi(i32::from(self.exp_shifts[i]));
            let d_inv = f64::from(self.signs[i]) * 2.0f64.powi(-i32::from(self.exp_shifts[i]));
            w_gate[i * d_model..(i + 1) * d_model]
                .copy_from_slice(&weights.w_gate()[src * d_model..(src + 1) * d_model]);
            for c in 0..d_model {
                w_up[i * d_model + c] = weights.w_up()[src * d_model + c] * d_mul;
            }
            for r in 0..d_model {
                w_down[r * d_ff + i] = weights.w_down()[r * d_ff + src] * d_inv;
            }
        }
        SwigluExpertWeights::try_new(d_model, d_ff, w_gate, w_up, w_down)
    }

    /// Applies $(\mathbf{\Pi}\mathbf{W}_{\text{gate}}, \mathbf{D}\mathbf{\Pi}\mathbf{W}_{\text{up}}, \mathbf{W}_{\text{down}}\mathbf{\Pi}^\top \mathbf{D}^{-1})$ in FP32.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `weights.d_ff() != self.perm.len()`.
    pub fn apply_f32(
        &self,
        weights: &SwigluExpertWeights<f32>,
    ) -> Result<SwigluExpertWeights<f32>, FluxQuant4Error> {
        let d_ff = weights.d_ff();
        let d_model = weights.d_model();
        if d_ff != self.perm.len() {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "d_ff",
                expected: self.perm.len(),
                actual: d_ff,
            });
        }
        let mut w_gate = vec![0.0f32; d_ff * d_model];
        let mut w_up = vec![0.0f32; d_ff * d_model];
        let mut w_down = vec![0.0f32; d_model * d_ff];

        for i in 0..d_ff {
            let src = self.perm[i];
            let d_mul = f32::from(self.signs[i]) * 2.0f32.powi(i32::from(self.exp_shifts[i]));
            let d_inv = f32::from(self.signs[i]) * 2.0f32.powi(-i32::from(self.exp_shifts[i]));
            w_gate[i * d_model..(i + 1) * d_model]
                .copy_from_slice(&weights.w_gate()[src * d_model..(src + 1) * d_model]);
            for c in 0..d_model {
                w_up[i * d_model + c] = weights.w_up()[src * d_model + c] * d_mul;
            }
            for r in 0..d_model {
                w_down[r * d_ff + i] = weights.w_down()[r * d_ff + src] * d_inv;
            }
        }
        SwigluExpertWeights::try_new(d_model, d_ff, w_gate, w_up, w_down)
    }
}

/// Solves the exact minimum-cost linear assignment problem $\min_{\pi \in S_n} \sum_{i=0}^{n-1} C[i, \pi(i)]$
/// using the Jonker-Volgenant / Hungarian shortest-augmenting-path algorithm ($O(n^3)$).
///
/// Returns `perm` of length `n` where row `i` is assigned to column `perm[i]`.
///
/// # Errors
///
/// Returns [`FluxQuant4Error::LengthMismatch`] if `cost.len() != n * n` or `n == 0`.
pub fn solve_linear_assignment_min_cost(
    cost: &[f64],
    n: usize,
) -> Result<Vec<usize>, FluxQuant4Error> {
    if n == 0 {
        return Err(FluxQuant4Error::InvalidDimensions {
            context: "solve_linear_assignment_min_cost",
            rows: 0,
            cols: 0,
            reason: "assignment dimension must be positive",
        });
    }
    let expected = n.checked_mul(n).ok_or(FluxQuant4Error::InvalidDimensions {
        context: "solve_linear_assignment_min_cost",
        rows: n,
        cols: n,
        reason: "assignment matrix size overflow",
    })?;
    if cost.len() != expected {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "cost_matrix",
            expected,
            actual: cost.len(),
        });
    }
    if !cost.iter().all(|c| c.is_finite()) {
        return Err(FluxQuant4Error::InvalidDimensions {
            context: "solve_linear_assignment_min_cost",
            rows: n,
            cols: n,
            reason: "cost matrix contains non-finite values",
        });
    }

    let max_abs = cost.iter().fold(0.0_f64, |m, &c| m.max(c.abs()));
    if max_abs == 0.0 {
        return Ok((0..n).collect());
    }
    let norm_cost: Vec<f64> = cost.iter().map(|&c| c / max_abs).collect();

    // 1-indexed potentials `u[1..=n]`, `v[1..=n]`, and column match `p[1..=n]` (`p[0]` = dummy).
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    let mut minv = vec![f64::INFINITY; n + 1];
    let mut used = vec![false; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        minv.fill(f64::INFINITY);
        used.fill(false);
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            let row_off = (i0 - 1) * n;
            let u_i0 = u[i0];
            for j in 1..=n {
                if !used[j] {
                    let cur = norm_cost[row_off + (j - 1)] - u_i0 - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if j1 == 0 || !delta.is_finite() {
                return Err(FluxQuant4Error::InvalidDimensions {
                    context: "solve_linear_assignment_min_cost",
                    rows: n,
                    cols: n,
                    reason: "linear assignment numerical failure",
                });
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut perm = vec![0usize; n];
    for j in 1..=n {
        if p[j] >= 1 && p[j] <= n {
            perm[p[j] - 1] = j - 1;
        }
    }
    Ok(perm)
}

/// Computes the exact optimal [`SwigluMonomialGauge`] $(\mathbf{\Pi}_e, \mathbf{D}_e)$ aligning `expert`
/// to `centroid` under joint `(gate, up, down)` Frobenius residual energy (`Git Re-Basin`).
///
/// Evaluates all three `[d_ff, d_ff]` cross-expert Gram matrices once and finds the globally
/// optimal $(s_{ij}, k_{ij}) \in \{\pm 1\} \times [-k_{\max}, k_{\max}]$ for every pair $(i, j)$ in $O(1)$
/// before running exact Hungarian assignment.
///
/// # Errors
///
/// Returns [`FluxQuant4Error`] if dimensions mismatch or `max_exp_shift` is outside `0..=8`.
pub fn align_swiglu_expert_to_centroid(
    expert: &SwigluExpertWeights<f32>,
    centroid: &SwigluExpertWeights<f32>,
    max_exp_shift: i8,
) -> Result<SwigluMonomialGauge, FluxQuant4Error> {
    if expert.d_model() != centroid.d_model() || expert.d_ff() != centroid.d_ff() {
        return Err(FluxQuant4Error::InvalidDimensions {
            context: "align_swiglu_expert_to_centroid",
            rows: expert.d_ff(),
            cols: expert.d_model(),
            reason: "expert and centroid SwiGLU shapes must match",
        });
    }
    if !(0..=8).contains(&max_exp_shift) {
        return Err(FluxQuant4Error::InvalidGauge {
            reason: "max_exp_shift must lie in 0..=8",
        });
    }

    let d_ff = expert.d_ff();
    let d_m = expert.d_model();

    let mut e_gate_sq = vec![0.0f64; d_ff];
    let mut e_up_sq = vec![0.0f64; d_ff];
    let mut e_down_sq = vec![0.0f64; d_ff];

    for j in 0..d_ff {
        let gr = &expert.w_gate()[j * d_m..(j + 1) * d_m];
        let ur = &expert.w_up()[j * d_m..(j + 1) * d_m];
        e_gate_sq[j] = gr.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        e_up_sq[j] = ur.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    }
    for r in 0..d_m {
        let dr = &expert.w_down()[r * d_ff..(r + 1) * d_ff];
        for (j, &v) in dr.iter().enumerate() {
            let vf = f64::from(v);
            e_down_sq[j] += vf * vf;
        }
    }

    // Compute [d_ff, d_ff] inner product matrices G_gate, G_up, G_down.
    let mut g_gate = vec![0.0f64; d_ff * d_ff];
    let mut g_up = vec![0.0f64; d_ff * d_ff];
    let mut g_down = vec![0.0f64; d_ff * d_ff];

    for i in 0..d_ff {
        let cg = &centroid.w_gate()[i * d_m..(i + 1) * d_m];
        let cu = &centroid.w_up()[i * d_m..(i + 1) * d_m];
        for j in 0..d_ff {
            let eg = &expert.w_gate()[j * d_m..(j + 1) * d_m];
            let eu = &expert.w_up()[j * d_m..(j + 1) * d_m];
            let mut dg = 0.0f64;
            let mut du = 0.0f64;
            for c in 0..d_m {
                dg += f64::from(cg[c]) * f64::from(eg[c]);
                du += f64::from(cu[c]) * f64::from(eu[c]);
            }
            g_gate[i * d_ff + j] = dg;
            g_up[i * d_ff + j] = du;
        }
    }
    for r in 0..d_m {
        let cd = &centroid.w_down()[r * d_ff..(r + 1) * d_ff];
        let ed = &expert.w_down()[r * d_ff..(r + 1) * d_ff];
        for i in 0..d_ff {
            let cdi = f64::from(cd[i]);
            if cdi == 0.0 {
                continue;
            }
            let gd_row = &mut g_down[i * d_ff..(i + 1) * d_ff];
            for j in 0..d_ff {
                gd_row[j] += cdi * f64::from(ed[j]);
            }
        }
    }

    let mut cost = vec![0.0f64; d_ff * d_ff];
    let mut best_s_mat = vec![1i8; d_ff * d_ff];
    let mut best_k_mat = vec![0i8; d_ff * d_ff];

    for i in 0..d_ff {
        for j in 0..d_ff {
            let idx = i * d_ff + j;
            let gate_term = e_gate_sq[j] - 2.0 * g_gate[idx];
            let alpha = g_up[idx];
            let beta = g_down[idx];
            let u_jj = e_up_sq[j];
            let v_jj = e_down_sq[j];

            let mut best_c = f64::INFINITY;
            let mut best_s = 1i8;
            let mut best_k = 0i8;

            for k in (-max_exp_shift)..=max_exp_shift {
                let p2 = 2.0f64.powi(i32::from(k));
                let inv_p2 = 1.0 / p2;
                let quad = (p2 * p2) * u_jj + (inv_p2 * inv_p2) * v_jj;
                let lin = 2.0 * (p2 * alpha + inv_p2 * beta);
                // Sign s = +1 vs s = -1: choose s matching the sign of `lin`.
                let (s_cand, val) = if lin >= 0.0 {
                    (1i8, gate_term + quad - lin)
                } else {
                    (-1i8, gate_term + quad + lin)
                };
                if val < best_c {
                    best_c = val;
                    best_s = s_cand;
                    best_k = k;
                }
            }
            cost[idx] = best_c;
            best_s_mat[idx] = best_s;
            best_k_mat[idx] = best_k;
        }
    }

    let perm = solve_linear_assignment_min_cost(&cost, d_ff)?;
    let mut signs = vec![1i8; d_ff];
    let mut exp_shifts = vec![0i8; d_ff];
    for i in 0..d_ff {
        let j = perm[i];
        signs[i] = best_s_mat[i * d_ff + j];
        exp_shifts[i] = best_k_mat[i * d_ff + j];
    }
    SwigluMonomialGauge::try_new(perm, signs, exp_shifts)
}

/// Output of `Git Re-Basin` cross-expert SwiGLU clustering and Hungarian monomial alignment.
#[derive(Debug, Clone)]
pub struct SwigluRebasinClusterResult {
    /// Gauge-aligned SwiGLU experts (`0` functional change vs input experts!).
    pub aligned_experts: Vec<SwigluExpertWeights<f32>>,
    /// Per-expert [`SwigluMonomialGauge`] applied offline.
    pub gauges: Vec<SwigluMonomialGauge>,
    /// Cluster assignment `c(e) ∈ 0..num_clusters` per expert.
    pub cluster_ids: Vec<usize>,
    /// Canonical cluster centroids in aligned neuron coordinates.
    pub centroids: Vec<SwigluExpertWeights<f32>>,
    /// Total cross-expert residual squared Frobenius norm BEFORE neuron alignment.
    pub unaligned_residual_frob_sq: f64,
    /// Total cross-expert residual squared Frobenius norm AFTER `Git Re-Basin` alignment.
    pub aligned_residual_frob_sq: f64,
}

fn swiglu_dist_sq(a: &SwigluExpertWeights<f32>, b: &SwigluExpertWeights<f32>) -> f64 {
    let f = |x: &[f32], y: &[f32]| -> f64 {
        x.iter()
            .zip(y.iter())
            .map(|(&u, &v)| {
                let d = f64::from(u) - f64::from(v);
                d * d
            })
            .sum()
    };
    f(a.w_gate(), b.w_gate()) + f(a.w_up(), b.w_up()) + f(a.w_down(), b.w_down())
}

/// Jointly clusters `experts` into `num_clusters` and aligns every expert's hidden neurons to its
/// cluster centroid via alternating `Git Re-Basin` Hungarian + Monomial updates (`0` runtime cost).
///
/// # Errors
///
/// Returns [`FluxQuant4Error`] if `experts` is empty, `num_clusters` is invalid, or shapes differ.
pub fn rebasin_align_swiglu_experts(
    experts: &[SwigluExpertWeights<f32>],
    num_clusters: usize,
    rebasin_iters: usize,
    max_exp_shift: i8,
) -> Result<SwigluRebasinClusterResult, FluxQuant4Error> {
    let num_experts = experts.len();
    if num_experts == 0 || num_clusters == 0 || num_clusters > num_experts {
        return Err(FluxQuant4Error::InvalidClusterConfig {
            num_experts,
            num_clusters,
        });
    }
    let d_model = experts[0].d_model();
    let d_ff = experts[0].d_ff();
    for exp in experts {
        if exp.d_model() != d_model || exp.d_ff() != d_ff {
            return Err(FluxQuant4Error::InvalidDimensions {
                context: "rebasin_align_swiglu_experts",
                rows: exp.d_ff(),
                cols: exp.d_model(),
                reason: "all SwiGLU experts must share identical (d_model, d_ff)",
            });
        }
    }

    // Deterministic max-min seeding of initial centroids.
    let mut centroids = Vec::with_capacity(num_clusters);
    centroids.push(experts[0].clone());
    let mut min_d = vec![f64::INFINITY; num_experts];
    for _ in 1..num_clusters {
        let last = centroids.last().expect("non-empty centroids");
        let mut best_e = 0usize;
        let mut best_val = -1.0f64;
        for (e, exp) in experts.iter().enumerate() {
            let d = swiglu_dist_sq(exp, last);
            if d < min_d[e] {
                min_d[e] = d;
            }
            if min_d[e] > best_val {
                best_val = min_d[e];
                best_e = e;
            }
        }
        centroids.push(experts[best_e].clone());
    }

    // Measure unaligned cluster residual first (standard K-Means centroid without gauge alignment).
    let mut unaligned_ids = vec![0usize; num_experts];
    for (e, exp) in experts.iter().enumerate() {
        let mut best_c = 0usize;
        let mut best_dist = f64::INFINITY;
        for (c, cent) in centroids.iter().enumerate() {
            let d = swiglu_dist_sq(exp, cent);
            if d < best_dist {
                best_dist = d;
                best_c = c;
            }
        }
        unaligned_ids[e] = best_c;
    }
    let unaligned_cents = average_swiglu_clusters(experts, &unaligned_ids, num_clusters);
    let unaligned_residual_frob_sq: f64 = experts
        .iter()
        .enumerate()
        .map(|(e, exp)| swiglu_dist_sq(exp, &unaligned_cents[unaligned_ids[e]]))
        .sum();

    let mut gauges = vec![SwigluMonomialGauge::identity(d_ff); num_experts];
    let mut aligned_experts = experts.to_vec();
    let mut cluster_ids = unaligned_ids;
    let iters = rebasin_iters.max(1);

    for _ in 0..iters {
        for e in 0..num_experts {
            let mut best_c = cluster_ids[e];
            let mut best_g =
                align_swiglu_expert_to_centroid(&experts[e], &centroids[best_c], max_exp_shift)?;
            let mut best_aligned = best_g.apply_f32(&experts[e])?;
            let mut best_dist = swiglu_dist_sq(&best_aligned, &centroids[best_c]);

            for (c, cent) in centroids.iter().enumerate() {
                if c == cluster_ids[e] {
                    continue;
                }
                let g_cand = align_swiglu_expert_to_centroid(&experts[e], cent, max_exp_shift)?;
                let al_cand = g_cand.apply_f32(&experts[e])?;
                let d = swiglu_dist_sq(&al_cand, cent);
                if d < best_dist {
                    best_dist = d;
                    best_c = c;
                    best_g = g_cand;
                    best_aligned = al_cand;
                }
            }
            cluster_ids[e] = best_c;
            gauges[e] = best_g;
            aligned_experts[e] = best_aligned;
        }
        centroids = average_swiglu_clusters(&aligned_experts, &cluster_ids, num_clusters);
    }

    let aligned_residual_frob_sq: f64 = aligned_experts
        .iter()
        .enumerate()
        .map(|(e, exp)| swiglu_dist_sq(exp, &centroids[cluster_ids[e]]))
        .sum();

    Ok(SwigluRebasinClusterResult {
        aligned_experts,
        gauges,
        cluster_ids,
        centroids,
        unaligned_residual_frob_sq,
        aligned_residual_frob_sq,
    })
}

fn average_swiglu_clusters(
    experts: &[SwigluExpertWeights<f32>],
    ids: &[usize],
    num_clusters: usize,
) -> Vec<SwigluExpertWeights<f32>> {
    let d_m = experts[0].d_model();
    let d_ff = experts[0].d_ff();
    let len = d_m * d_ff;
    let mut gates = vec![vec![0.0f64; len]; num_clusters];
    let mut ups = vec![vec![0.0f64; len]; num_clusters];
    let mut downs = vec![vec![0.0f64; len]; num_clusters];
    let mut counts = vec![0usize; num_clusters];

    for (e, exp) in experts.iter().enumerate() {
        let c = ids[e];
        counts[c] += 1;
        for i in 0..len {
            gates[c][i] += f64::from(exp.w_gate()[i]);
            ups[c][i] += f64::from(exp.w_up()[i]);
            downs[c][i] += f64::from(exp.w_down()[i]);
        }
    }

    let mut out = Vec::with_capacity(num_clusters);
    for c in 0..num_clusters {
        if counts[c] == 0 {
            out.push(experts[c % experts.len()].clone());
        } else {
            let inv = 1.0 / (counts[c] as f64);
            let g: Vec<f32> = gates[c].iter().map(|&v| (v * inv) as f32).collect();
            let u: Vec<f32> = ups[c].iter().map(|&v| (v * inv) as f32).collect();
            let d: Vec<f32> = downs[c].iter().map(|&v| (v * inv) as f32).collect();
            out.push(
                SwigluExpertWeights::try_new(d_m, d_ff, g, u, d)
                    .expect("averaged SwiGLU dimensions valid"),
            );
        }
    }
    out
}

// ── 3. Hessian-Weighted Block-LDLQ EC-NVFP4 Quantizer (Zero Pruning!) ────────

#[inline]
fn argmax_hist256(hist: &[u32; 256]) -> u8 {
    let mut best_i = 0u8;
    let mut best_c = hist[0];
    for (i, &c) in hist.iter().enumerate().skip(1) {
        if c > best_c {
            best_c = c;
            best_i = i as u8;
        }
    }
    best_i
}

#[inline]
fn solve_unit_upper_block(rhs_and_out: &mut [f64], u_full: &[f64], cols: usize, c_base: usize) {
    let blk = rhs_and_out.len();
    for j in 0..blk {
        let mut v = rhs_and_out[j];
        for m in 0..j {
            v -= rhs_and_out[m] * u_full[(c_base + m) * cols + (c_base + j)];
        }
        rhs_and_out[j] = v;
    }
}

/// Quantizes `[n, k]` FP32 weights to **100% dense 4-bit `NVFP4`** ([`crate::dfloat4::NvFp4Tensor`])
/// using Hessian-weighted `Block-LDLQ` error feedback + 2D nibble-pair Lagrangian rate-distortion
/// (`EC-NVFP4`) + closed-form Hessian Rayleigh `weight_scale_2`.
///
/// Every coordinate retains a genuine 4-bit `E2M1` nibble + per-16 `UE4M3` scale (**zero pruning**).
///
/// # Errors
///
/// Returns [`FluxQuant4Error`] if dimensions or Hessian factors mismatch.
pub fn quantize_nvfp4_ec_hessian_ldlq(
    weights: &[f32],
    n: usize,
    k: usize,
    factors: Option<&PrecomputedHessian>,
    lambda_rate: f32,
) -> Result<crate::dfloat4::NvFp4Tensor, FluxQuant4Error> {
    if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(FluxQuant4Error::InvalidDimensions {
            context: "quantize_nvfp4_ec_hessian_ldlq",
            rows: n,
            cols: k,
            reason: "n > 0, k > 0, and k % 16 == 0 required",
        });
    }
    if weights.len() != n * k {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "weights",
            expected: n * k,
            actual: weights.len(),
        });
    }
    if let Some(fac) = factors
        && fac.cols() != k
    {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "hessian_factors",
            expected: k,
            actual: fac.cols(),
        });
    }

    let half_k = k / 2;
    let num_groups = k / NVFP4_GROUP_SIZE;
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(FluxQuant4Error::DFloat4(DFloat4Error::NonFiniteWeight {
                index: idx,
            }));
        }
        max_abs = max_abs.max(w.abs());
        sum_sq += f64::from(w) * f64::from(w);
    }
    if max_abs == 0.0 {
        return Ok(crate::dfloat4::NvFp4Tensor::try_new(
            n,
            k,
            vec![0u8; n * half_k],
            vec![0u8; n * num_groups],
            1.0,
        )?);
    }

    let use_ec = lambda_rate > 0.0;
    let headroom = if use_ec { 2.0f64 } else { 1.25f64 };
    let scale2_init = (((headroom * f64::from(max_abs)) / (448.0 * 6.0)).max(1e-30)) as f32;
    let sigma2 = sum_sq / ((n * k) as f64);

    let mut h_diag = vec![1.0f32; k];
    let mut h_mean = 1.0f64;
    if let Some(fac) = factors {
        let h = fac.hessian();
        let mut h_sum = 0.0f64;
        for c in 0..k {
            let d = h[c * k + c].max(1e-12);
            h_diag[c] = d;
            h_sum += f64::from(d);
        }
        h_mean = h_sum / (k as f64);
    }
    let lam = f64::from(lambda_rate.max(0.0)) * sigma2 * h_mean;

    // Initial modal UE4M3 row scales + self-information tables (1 rapid pass if `use_ec`).
    let mut s_init = vec![0u8; n * num_groups];
    let mut row_modes = vec![0u8; n];
    for r in 0..n {
        let mut hist = [0u32; 256];
        for g in 0..num_groups {
            let grp = &weights[r * k + g * 16..r * k + (g + 1) * 16];
            let g_amax = grp.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sb = f32_to_ue4m3_rn((f64::from(g_amax) / (6.0 * f64::from(scale2_init))) as f32);
            s_init[r * num_groups + g] = sb;
            hist[usize::from(sb)] += 1;
        }
        row_modes[r] = argmax_hist256(&hist);
    }

    let mut pair_bits = [8.0f64; DFLOAT4_PAIR_SYMBOLS];
    pair_bits[0] = 1.0;
    let mut s_bits = [5.0f64; DFLOAT4_SCALE_SYMBOLS];
    s_bits[0] = 1.0;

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

    const CAND_OFFSETS: [i16; 7] = [-2, -1, 0, 1, 2, 4, 6];

    // Pre-pass bit-length calibration when `use_ec` is active so the Block-LDLQ pass uses true empirical entropies.
    if use_ec {
        let mut p_counts = [1u64; DFLOAT4_PAIR_SYMBOLS];
        let mut s_counts = [1u64; DFLOAT4_SCALE_SYMBOLS];
        for r in 0..n {
            let mode_sb = row_modes[r];
            for g in 0..num_groups {
                let grp = &weights[r * k + g * 16..r * k + (g + 1) * 16];
                let hd = &h_diag[g * 16..(g + 1) * 16];
                let init_sb = s_init[r * num_groups + g];
                let mut best_j = grp
                    .iter()
                    .zip(hd.iter())
                    .map(|(&v, &h)| {
                        let vf = f64::from(v);
                        f64::from(h) * vf * vf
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
                    let es = f64::from(ue4m3_to_f32(cand_sb)) * f64::from(scale2_init);
                    let ds = cand_sb.wrapping_sub(mode_sb);
                    let mut j_cost = lam * s_bits[usize::from(ds)];
                    let mut cq = [0u8; 16];
                    for p_idx in 0..8 {
                        let v0 = grp[p_idx * 2];
                        let v1 = grp[p_idx * 2 + 1];
                        let v0_f64 = f64::from(v0);
                        let v1_f64 = f64::from(v1);
                        let h0 = f64::from(hd[p_idx * 2]);
                        let h1 = f64::from(hd[p_idx * 2 + 1]);
                        let (c0s, n0) = candidate_syms_for(v0, es);
                        let (c1s, n1) = candidate_syms_for(v1, es);
                        let mut bp = f64::INFINITY;
                        let mut bs0 = 0u8;
                        let mut bs1 = 0u8;
                        for &s0 in &c0s[..n0] {
                            let d0 = v0_f64 - es * f64::from(E2M1_CANON15_VALS[usize::from(s0)]);
                            let e0 = h0 * d0 * d0;
                            for &s1 in &c1s[..n1] {
                                let d1 =
                                    v1_f64 - es * f64::from(E2M1_CANON15_VALS[usize::from(s1)]);
                                let p_sym = usize::from(s0) + 15 * usize::from(s1);
                                let cost = e0 + h1 * d1 * d1 + lam * pair_bits[p_sym];
                                if cost < bp {
                                    bp = cost;
                                    bs0 = s0;
                                    bs1 = s1;
                                }
                            }
                        }
                        cq[p_idx * 2] = bs0;
                        cq[p_idx * 2 + 1] = bs1;
                        j_cost += bp;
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
                s_counts[usize::from(best_sb.wrapping_sub(mode_sb))] += 1;
                for p_idx in 0..8 {
                    p_counts[usize::from(best_q[p_idx * 2])
                        + 15 * usize::from(best_q[p_idx * 2 + 1])] += 1;
                }
            }
        }
        let p_tot = p_counts.iter().sum::<u64>() as f64;
        for (ps, &cnt) in p_counts.iter().enumerate() {
            pair_bits[ps] = (-((cnt as f64) / p_tot).log2()).clamp(1.0, 11.0);
        }
        let s_tot = s_counts.iter().sum::<u64>() as f64;
        for (ds, &cnt) in s_counts.iter().enumerate() {
            s_bits[ds] = (-((cnt as f64) / s_tot).log2()).clamp(1.0, 10.0);
        }
    }

    // Main quantization pass with 16-column Block-LDLQ error feedback when `factors` is provided!
    let mut q_syms = vec![0u8; n * k];
    let mut scales = vec![0u8; n * num_groups];
    let mut w_unscaled = vec![0.0f32; n * k];
    let u_opt = factors.map(PrecomputedHessian::u_ldl);
    let mut e_orig = if u_opt.is_some() {
        vec![0.0f64; n * k]
    } else {
        Vec::new()
    };

    for g in 0..num_groups {
        let c_base = g * 16;
        let hd = &h_diag[c_base..c_base + 16];
        for r in 0..n {
            let mut target16 = [0.0f32; 16];
            if let Some(u) = u_opt {
                let e_row = &e_orig[r * k..r * k + c_base];
                let mut delta16 = [0.0f64; 16];
                for (i, &ei) in e_row.iter().enumerate() {
                    if ei == 0.0 {
                        continue;
                    }
                    let u_row = &u[i * k + c_base..i * k + c_base + 16];
                    for j in 0..16 {
                        delta16[j] += ei * u_row[j];
                    }
                }
                solve_unit_upper_block(&mut delta16, u, k, c_base);
                for j in 0..16 {
                    target16[j] = (f64::from(weights[r * k + c_base + j]) + delta16[j]) as f32;
                }
            } else {
                target16.copy_from_slice(&weights[r * k + c_base..r * k + c_base + 16]);
            }

            let mode_sb = row_modes[r];
            let g_amax = target16.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let dyn_sb =
                f32_to_ue4m3_rn((f64::from(g_amax) / (6.0 * f64::from(scale2_init))) as f32);

            let mut best_sb = mode_sb;
            let mut best_q = [0u8; 16];

            if !use_ec {
                if dyn_sb > 0 {
                    let mut best_err = f64::INFINITY;
                    let lo_sb = dyn_sb.saturating_sub(2).max(1);
                    let hi_sb = (dyn_sb + 3).min(0x7E);
                    for cand_sb in lo_sb..=hi_sb {
                        let es = f64::from(ue4m3_to_f32(cand_sb)) * f64::from(scale2_init);
                        let mut err = 0.0f64;
                        let mut cq = [0u8; 16];
                        for j in 0..16 {
                            let tj = f64::from(target16[j]);
                            let nib = f32_to_canonical_e2m1_rn((tj / es) as f32);
                            let sym = if nib > 8 { nib - 1 } else { nib };
                            cq[j] = sym;
                            let diff = tj - es * f64::from(E2M1_CANON15_VALS[usize::from(sym)]);
                            err += f64::from(hd[j]) * diff * diff;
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
                }
            } else {
                let mut best_j = target16
                    .iter()
                    .zip(hd.iter())
                    .map(|(&v, &h)| {
                        let vf = f64::from(v);
                        f64::from(h) * vf * vf
                    })
                    .sum::<f64>()
                    + lam * (s_bits[0] + 8.0 * pair_bits[0]);

                let mut cands = [0u8; 8];
                let mut n_cands = 0usize;
                if mode_sb > 0 {
                    cands[n_cands] = mode_sb;
                    n_cands += 1;
                }
                if dyn_sb > 0 {
                    for &doff in &CAND_OFFSETS {
                        let cs = (i16::from(dyn_sb) + doff).clamp(1, 0x7E) as u8;
                        if !cands[..n_cands].contains(&cs) {
                            cands[n_cands] = cs;
                            n_cands += 1;
                        }
                    }
                }
                for &cand_sb in &cands[..n_cands] {
                    let es = f64::from(ue4m3_to_f32(cand_sb)) * f64::from(scale2_init);
                    let ds = cand_sb.wrapping_sub(mode_sb);
                    let mut j_cost = lam * s_bits[usize::from(ds)];
                    let mut cq = [0u8; 16];
                    for p_idx in 0..8 {
                        let v0 = target16[p_idx * 2];
                        let v1 = target16[p_idx * 2 + 1];
                        let v0_f64 = f64::from(v0);
                        let v1_f64 = f64::from(v1);
                        let h0 = f64::from(hd[p_idx * 2]);
                        let h1 = f64::from(hd[p_idx * 2 + 1]);
                        let (c0s, n0) = candidate_syms_for(v0, es);
                        let (c1s, n1) = candidate_syms_for(v1, es);
                        let mut bp = f64::INFINITY;
                        let mut bs0 = 0u8;
                        let mut bs1 = 0u8;
                        for &s0 in &c0s[..n0] {
                            let d0 = v0_f64 - es * f64::from(E2M1_CANON15_VALS[usize::from(s0)]);
                            let e0 = h0 * d0 * d0;
                            for &s1 in &c1s[..n1] {
                                let d1 =
                                    v1_f64 - es * f64::from(E2M1_CANON15_VALS[usize::from(s1)]);
                                let p_sym = usize::from(s0) + 15 * usize::from(s1);
                                let cost = e0 + h1 * d1 * d1 + lam * pair_bits[p_sym];
                                if cost < bp {
                                    bp = cost;
                                    bs0 = s0;
                                    bs1 = s1;
                                }
                            }
                        }
                        cq[p_idx * 2] = bs0;
                        cq[p_idx * 2 + 1] = bs1;
                        j_cost += bp;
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
            }

            scales[r * num_groups + g] = best_sb;
            q_syms[r * k + c_base..r * k + c_base + 16].copy_from_slice(&best_q);
            let sb_val = ue4m3_to_f32(best_sb);
            let eff_s = sb_val * scale2_init;
            for j in 0..16 {
                let u_val = sb_val * E2M1_CANON15_VALS[usize::from(best_q[j])];
                w_unscaled[r * k + c_base + j] = u_val;
                if u_opt.is_some() {
                    e_orig[r * k + c_base + j] = f64::from(
                        weights[r * k + c_base + j]
                            - eff_s * E2M1_CANON15_VALS[usize::from(best_q[j])],
                    );
                }
            }
        }
    }

    let mut packed_e2m1 = vec![0u8; n * half_k];
    for r in 0..n {
        for p in 0..half_k {
            let s0 = usize::from(q_syms[r * k + p * 2]);
            let s1 = usize::from(q_syms[r * k + p * 2 + 1]);
            packed_e2m1[r * half_k + p] =
                E2M1_CANON15_NIBBLES[s0] | (E2M1_CANON15_NIBBLES[s1] << 4);
        }
    }

    let scale2_opt = compute_hessian_rayleigh_scale(
        weights,
        &w_unscaled,
        n,
        k,
        factors.map(PrecomputedHessian::hessian),
    );
    let final_s2 = if w_unscaled.iter().all(|&v| v == 0.0) {
        scale2_init
    } else {
        scale2_opt
    };

    Ok(crate::dfloat4::NvFp4Tensor::try_new(
        n,
        k,
        packed_e2m1,
        scales,
        final_s2,
    )?)
}

/// Computes the closed-form Hessian-optimal scalar projection gain
/// $\gamma^* = \operatorname{tr}(\mathbf{W}\mathbf{H}\mathbf{B}^\top) / \operatorname{tr}(\mathbf{B}\mathbf{H}\mathbf{B}^\top)$.
#[must_use]
pub fn compute_hessian_projection_gain(
    w_expert: &[f32],
    b_cluster: &[f32],
    rows: usize,
    cols: usize,
    hessian: Option<&[f32]>,
) -> f32 {
    if b_cluster.iter().all(|&v| v == 0.0) {
        return 0.0;
    }
    compute_hessian_rayleigh_scale(w_expert, b_cluster, rows, cols, hessian)
}

// ── 4. Profile A: GLM-5.3-Flash (`320B`) Zero-Pruning `-40%` True 4-Bit Layer ──

/// Configuration for Profile A (`GLM-5.3-Flash` `320B`: Gauge + Cluster-Delta `EC-NVFP4 + DFloat4` + `FP8 EoRA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm53ZeroPruneConfig {
    /// Number of shared `NVFP4` cluster bases $C \in [1, E]$.
    pub num_clusters: usize,
    /// Number of K-Means++ Lloyd refinement iterations.
    pub kmeans_iters: usize,
    /// Lagrangian rate-distortion weight $\lambda \ge 0$ for `EC-NVFP4` on $\Delta\mathbf{W}_e$.
    pub residual_lambda_rate: f32,
    /// Optional low-rank `FP8 E4M3` Hessian `EoRA` rank (`Some(16)` default -> `+0.095–0.102 bpw` on `[2048×4096]`).
    pub eora_rank: Option<usize>,
    /// LoftQ-style pre-SVD deflation mode before `EC-NVFP4` quantization.
    pub pre_svd: PreSvdDeflation,
    /// Warp-tile K width (`64..=1024`, multiple of `64`).
    pub tile_k: usize,
    /// Input Block-Hadamard dimension (`128` default).
    pub hadamard_block: usize,
    /// Rademacher sign mode on `Q_in` / `Q_out`.
    pub sign_mode: HadamardSignMode,
    /// Output orthogonal gauge mode (`Q_out`).
    pub output_gauge: OutputGaugeMode,
    /// Relative diagonal damping `λ` for Hessian `LDL` + `Cholesky` factorizations.
    pub hessian_damp: f64,
    /// Deterministic PRNG seed for Rademacher gauge signs.
    pub gauge_seed: u64,
}

impl Default for Glm53ZeroPruneConfig {
    fn default() -> Self {
        Self {
            num_clusters: 2,
            kmeans_iters: 6,
            residual_lambda_rate: 0.145,
            eora_rank: Some(16),
            pre_svd: PreSvdDeflation::Enabled,
            tile_k: DFLOAT4_DEFAULT_TILE_K,
            hadamard_block: HADAMARD_BLOCK_128,
            sign_mode: HadamardSignMode::DeterministicRademacher,
            output_gauge: OutputGaugeMode::BlockHadamard128,
            hessian_damp: 1e-2,
            gauge_seed: 0x674C_6D35_335F_4651,
        }
    }
}

/// Zero-Pruning `-40%` True 4-Bit MoE layer (`Profile A` for `GLM-5.3-Flash` `320B`).
///
/// Represents every routed expert in rotated linear space as:
/// $\mathbf{y} = \mathbf{Q}_{\text{out}}^\top \big(\gamma_e \widehat{\mathbf{B}}_{c(e)} (\mathbf{Q}_{\text{in}}\mathbf{x})
/// + \widehat{\Delta\mathbf{W}}_e (\mathbf{Q}_{\text{in}}\mathbf{x}) + \widehat{\mathbf{L}}_e (\widehat{\mathbf{R}}_e (\mathbf{Q}_{\text{in}}\mathbf{x}))\big)$.
#[derive(Debug, Clone)]
pub struct Glm53ZeroPruneLayer {
    n: usize,
    k: usize,
    q_in: BlockHadamardGauge,
    q_out: Option<BlockHadamardGauge>,
    cluster_bases: Vec<crate::dfloat4::NvFp4Tensor>,
    cluster_bases_dfloat4: Vec<DFloat4Tensor>,
    expert_cluster_ids: Vec<u16>,
    expert_base_gains: Vec<f32>,
    shared_delta_codebook: DFloat4Codebook,
    expert_deltas: Vec<DFloat4Tensor>,
    expert_eora: Vec<Option<Fp8EoraAdapter>>,
}

fn kmeans_assign_matrices(
    experts: &[Vec<f32>],
    num_clusters: usize,
    iters: usize,
) -> (Vec<Vec<f32>>, Vec<usize>) {
    let num_experts = experts.len();
    let dim = experts[0].len();
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(num_clusters);
    centroids.push(experts[0].clone());
    let mut min_d = vec![f64::INFINITY; num_experts];

    let dist_sq = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum()
    };

    for _ in 1..num_clusters {
        let last = centroids.last().expect("non-empty centroids");
        let mut best_e = 0usize;
        let mut best_val = -1.0f64;
        for (e, exp) in experts.iter().enumerate() {
            let d = dist_sq(exp, last);
            if d < min_d[e] {
                min_d[e] = d;
            }
            if min_d[e] > best_val {
                best_val = min_d[e];
                best_e = e;
            }
        }
        centroids.push(experts[best_e].clone());
    }

    let mut assignments = vec![0usize; num_experts];
    for _ in 0..iters.max(1) {
        let mut changed = false;
        for (e, exp) in experts.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_dist = f64::INFINITY;
            for (c, cent) in centroids.iter().enumerate() {
                let d = dist_sq(exp, cent);
                if d < best_dist {
                    best_dist = d;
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
        let mut counts = vec![0usize; num_clusters];
        for cent in &mut centroids {
            cent.fill(0.0);
        }
        for (e, &c) in assignments.iter().enumerate() {
            counts[c] += 1;
            for (d, &s) in centroids[c].iter_mut().zip(experts[e].iter()) {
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
                centroids[c] = experts[c % num_experts].clone();
                debug_assert_eq!(centroids[c].len(), dim);
            }
        }
    }
    (centroids, assignments)
}

impl Glm53ZeroPruneLayer {
    /// Compresses `E` routed `[n, k]` expert matrices (typically pre-aligned via [`rebasin_align_swiglu_experts`])
    /// into a unified zero-pruning `Profile A` representation.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if dimensions, cluster count, or Hessian factorizations fail.
    pub fn encode(
        experts: &[&[f32]],
        n: usize,
        k: usize,
        hessian: Option<&[f32]>,
        cfg: &Glm53ZeroPruneConfig,
    ) -> Result<Self, FluxQuant4Error> {
        let num_experts = experts.len();
        if num_experts == 0 || cfg.num_clusters == 0 || cfg.num_clusters > num_experts {
            return Err(FluxQuant4Error::InvalidClusterConfig {
                num_experts,
                num_clusters: cfg.num_clusters,
            });
        }
        if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(FluxQuant4Error::InvalidDimensions {
                context: "Glm53ZeroPruneLayer::encode",
                rows: n,
                cols: k,
                reason: "n > 0, k > 0, and k % 16 == 0 required",
            });
        }
        for &exp in experts {
            if exp.len() != n * k {
                return Err(FluxQuant4Error::LengthMismatch {
                    field: "expert_matrix",
                    expected: n * k,
                    actual: exp.len(),
                });
            }
        }

        let q_in =
            BlockHadamardGauge::try_new(k, cfg.hadamard_block, cfg.sign_mode, cfg.gauge_seed)?;
        let q_out = match cfg.output_gauge {
            OutputGaugeMode::Disabled => None,
            OutputGaugeMode::BlockHadamard128 => {
                let b_out = cfg.hadamard_block.min(n & n.wrapping_neg());
                if b_out >= 16 && n.is_multiple_of(b_out) {
                    Some(BlockHadamardGauge::try_new(
                        n,
                        b_out,
                        cfg.sign_mode,
                        cfg.gauge_seed ^ 0x55AA_55AA_F00D_CAFE,
                    )?)
                } else {
                    None
                }
            }
        };

        // Rotate all expert matrices offline into gauge space: W_rot = Q_out * W * Q_in^T.
        let mut rotated_experts = Vec::with_capacity(num_experts);
        for &exp in experts {
            let w_qin = q_in.apply_rows_f32(exp, n)?;
            let w_rot = if let Some(ref qo) = q_out {
                qo.apply_cols_f32(&w_qin, k)?
            } else {
                w_qin
            };
            rotated_experts.push(w_rot);
        }

        // Transform calibration Hessian into rotated input coordinates: H_rot = Q_in H Q_in^T.
        let rot_factors = if let Some(h) = hessian {
            let h_rot = q_in.congruence_hessian_f32(h)?;
            Some(PrecomputedHessian::try_new(&h_rot, k, cfg.hessian_damp)?)
        } else {
            None
        };

        let (centroids, assignments) =
            kmeans_assign_matrices(&rotated_experts, cfg.num_clusters, cfg.kmeans_iters);

        // Quantize shared cluster bases B_c with Hessian-weighted Block-LDLQ NVFP4 (`lambda = 0`).
        let mut cluster_bases = Vec::with_capacity(cfg.num_clusters);
        let mut cluster_bases_dfloat4 = Vec::with_capacity(cfg.num_clusters);
        let mut cluster_bases_deq = Vec::with_capacity(cfg.num_clusters);
        for cent in &centroids {
            let b_nv = quantize_nvfp4_ec_hessian_ldlq(cent, n, k, rot_factors.as_ref(), 0.0)?;
            let b_df4 = DFloat4Tensor::encode_with_tile_k(&b_nv, cfg.tile_k)?;
            cluster_bases_deq.push(b_nv.dequantize_f32());
            cluster_bases.push(b_nv);
            cluster_bases_dfloat4.push(b_df4);
        }

        let mut raw_deltas = Vec::with_capacity(num_experts);
        let mut expert_cluster_ids = Vec::with_capacity(num_experts);
        let mut expert_base_gains = Vec::with_capacity(num_experts);
        let mut expert_eora = Vec::with_capacity(num_experts);
        let mut pair_freqs = [0u64; DFLOAT4_PAIR_SYMBOLS];
        let mut scale_freqs = [0u64; DFLOAT4_SCALE_SYMBOLS];

        let h_rot_slice = rot_factors.as_ref().map(PrecomputedHessian::hessian);
        let c_chol_slice = rot_factors.as_ref().map(PrecomputedHessian::c_chol);

        for (e, w_rot) in rotated_experts.iter().enumerate() {
            let c = assignments[e];
            let b_deq = &cluster_bases_deq[c];
            let gamma = compute_hessian_projection_gain(w_rot, b_deq, n, k, h_rot_slice);

            let mut r_full = vec![0.0f32; n * k];
            for i in 0..n * k {
                r_full[i] = w_rot[i] - gamma * b_deq[i];
            }

            let r_full_sq: f64 = r_full.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

            // Optional LoftQ-style pre-SVD deflation so `EC-NVFP4` spends its entropy budget on the tail.
            let target_for_ec = match (cfg.eora_rank, cfg.pre_svd) {
                (Some(rank), PreSvdDeflation::Enabled) => {
                    let pre_eora =
                        fit_hessian_eora_fp8_with_chol(&r_full, n, k, rank, c_chol_slice, 3)?;
                    let l0_r0 = pre_eora.reconstruct_delta_f32();
                    r_full
                        .iter()
                        .zip(l0_r0.iter())
                        .map(|(&rv, &lv)| rv - lv)
                        .collect::<Vec<f32>>()
                }
                _ => r_full.clone(),
            };
            let target_sq: f64 = target_for_ec
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let var_boost = if target_sq > 1e-30 {
                (r_full_sq / target_sq).clamp(1.0, 3.0) as f32
            } else {
                1.0
            };

            let delta_nv = quantize_nvfp4_ec_hessian_ldlq(
                &target_for_ec,
                n,
                k,
                rot_factors.as_ref(),
                cfg.residual_lambda_rate * var_boost,
            )?;
            let _ = collect_dfloat4_frequencies(
                &delta_nv,
                cfg.tile_k,
                &mut pair_freqs,
                &mut scale_freqs,
            )?;

            let eora_adapter = if let Some(rank) = cfg.eora_rank {
                let delta_deq = delta_nv.dequantize_f32();
                let mut post_err = vec![0.0f32; n * k];
                for i in 0..n * k {
                    post_err[i] = r_full[i] - delta_deq[i];
                }
                Some(fit_hessian_eora_fp8_with_chol(
                    &post_err,
                    n,
                    k,
                    rank,
                    c_chol_slice,
                    4,
                )?)
            } else {
                None
            };

            raw_deltas.push(delta_nv);
            expert_cluster_ids.push(c as u16);
            expert_base_gains.push(gamma);
            expert_eora.push(eora_adapter);
        }

        let shared_delta_codebook = DFloat4Codebook::from_frequencies(&pair_freqs, &scale_freqs);
        let mut expert_deltas = Vec::with_capacity(num_experts);
        for d_nv in &raw_deltas {
            expert_deltas.push(DFloat4Tensor::encode_with_codebook(
                d_nv,
                shared_delta_codebook.clone(),
                cfg.tile_k,
            )?);
        }

        Ok(Self {
            n,
            k,
            q_in,
            q_out,
            cluster_bases,
            cluster_bases_dfloat4,
            expert_cluster_ids,
            expert_base_gains,
            shared_delta_codebook,
            expert_deltas,
            expert_eora,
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

    /// Shared input [`BlockHadamardGauge`] $\mathbf{Q}_{\text{in}}$.
    #[inline]
    #[must_use]
    pub const fn q_in(&self) -> &BlockHadamardGauge {
        &self.q_in
    }

    /// Optional output [`BlockHadamardGauge`] $\mathbf{Q}_{\text{out}}$.
    #[inline]
    #[must_use]
    pub fn q_out(&self) -> Option<&BlockHadamardGauge> {
        self.q_out.as_ref()
    }

    /// Shared `NVFP4` cluster bases (`[C]`).
    #[inline]
    #[must_use]
    pub fn cluster_bases(&self) -> &[crate::dfloat4::NvFp4Tensor] {
        &self.cluster_bases
    }

    /// Shared layer-wide `DFloat4` codebook (`481 B`).
    #[inline]
    #[must_use]
    pub const fn shared_delta_codebook(&self) -> &DFloat4Codebook {
        &self.shared_delta_codebook
    }

    /// Per-expert `DFloat4` residual bitstreams (`[E]`).
    #[inline]
    #[must_use]
    pub fn expert_deltas(&self) -> &[DFloat4Tensor] {
        &self.expert_deltas
    }

    /// Per-expert cluster index `c(e)`.
    #[inline]
    #[must_use]
    pub fn expert_cluster_ids(&self) -> &[u16] {
        &self.expert_cluster_ids
    }

    /// Per-expert base gain `gamma_e`.
    #[inline]
    #[must_use]
    pub fn expert_base_gains(&self) -> &[f32] {
        &self.expert_base_gains
    }

    /// Per-expert optional `FP8 E4M3` `EoRA` adapters (`[E]`).
    #[inline]
    #[must_use]
    pub fn expert_eora(&self) -> &[Option<Fp8EoraAdapter>] {
        &self.expert_eora
    }

    /// Total resident GPU UMA bytes (`NVFP4` cluster bases + `DFloat4` deltas + `FP8 EoRA` + metadata).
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
        let eora_bytes: usize = self
            .expert_eora
            .iter()
            .map(|a| a.as_ref().map_or(0, Fp8EoraAdapter::total_bytes))
            .sum();
        let meta_bytes = DFloat4Codebook::SERIALIZED_BYTES + self.num_experts() * (2 + 4);
        base_bytes + delta_bytes + eora_bytes + meta_bytes
    }

    /// Total cold-storage bytes when shared cluster bases are also `DFloat4`-compressed.
    #[must_use]
    pub fn total_storage_bytes(&self) -> usize {
        let base_df4: usize = self
            .cluster_bases_dfloat4
            .iter()
            .map(DFloat4Tensor::compressed_bytes)
            .sum();
        let delta_bytes: usize = self
            .expert_deltas
            .iter()
            .map(DFloat4Tensor::compressed_bytes_shared_codebook)
            .sum();
        let eora_bytes: usize = self
            .expert_eora
            .iter()
            .map(|a| a.as_ref().map_or(0, Fp8EoraAdapter::total_bytes))
            .sum();
        let meta_bytes = DFloat4Codebook::SERIALIZED_BYTES + self.num_experts() * (2 + 4);
        base_df4 + delta_bytes + eora_bytes + meta_bytes
    }

    /// Exact measured resident bits per weight on the encoded `[E, N, K]` tensors.
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        (self.total_resident_bytes() as f64 * 8.0) / ((self.num_experts() * self.n * self.k) as f64)
    }

    /// Projects exact `GLM-5.3-Flash` (`[2048 × 4096]`, `E = 288`) bits per weight by pairing
    /// the empirically measured `DFloat4` residual bitrate with exact `[2048 × 4096]` `EoRA` & base geometry.
    #[must_use]
    pub fn glm53_geometry_bits_per_weight(&self) -> f64 {
        let delta_only_bytes: usize = self
            .expert_deltas
            .iter()
            .map(DFloat4Tensor::compressed_bytes_shared_codebook)
            .sum();
        let raw_delta_bpw =
            (delta_only_bytes as f64 * 8.0) / ((self.num_experts() * self.n * self.k) as f64);
        // Adjust warp-tile header overhead from `[n, k]` to `[2048, 4096]` (`128 * 4 = 512` tiles for `8,388,608` weights).
        let n_tiles_cur = self.n.next_multiple_of(DFLOAT4_TILE_N) / DFLOAT4_TILE_N;
        let k_tiles_cur = self
            .k
            .next_multiple_of(DFLOAT4_MMA_K)
            .div_ceil(self.expert_deltas[0].tile_k());
        let cur_hdr_bpw =
            ((n_tiles_cur * k_tiles_cur * 72 + self.n.next_multiple_of(DFLOAT4_TILE_N) + 4) as f64
                * 8.0)
                / ((self.n * self.k) as f64);
        let glm_hdr_bpw = ((128 * 4 * 72 + 2048 + 4) as f64 * 8.0) / (2048.0 * 4096.0);
        let delta_bpw_glm = (raw_delta_bpw - cur_hdr_bpw + glm_hdr_bpw).max(0.5);

        let cluster_ratio = (self.num_clusters() as f64) / (self.num_experts() as f64);
        let base_bpw_glm = cluster_ratio * 4.50;
        let eora_bpw_glm = self.expert_eora[0].as_ref().map_or(0.0, |a| {
            let r = a.rank as f64;
            // L [2048, r] FP8 + scales [2048] F32 + R [r, 4096] FP8 + scales [r] F32
            let bytes = 2048.0 * r + 4096.0 * r + (2048.0 + r) * 4.0;
            (bytes * 8.0) / (2048.0 * 4096.0)
        });
        base_bpw_glm + delta_bpw_glm + eora_bpw_glm
    }

    /// Reconstructs expert `expert_idx` back into original unrotated coordinates
    /// $\widehat{\mathbf{W}}_e = \mathbf{Q}_{\text{out}}^\top (\gamma_e \widehat{\mathbf{B}}_c + \widehat{\Delta\mathbf{W}}_e + \widehat{\mathbf{L}}_e \widehat{\mathbf{R}}_e) \mathbf{Q}_{\text{in}}$
    /// for offline SQNR / H-SQNR verification.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `expert_idx` is out of bounds or decoding fails.
    pub fn reconstruct_expert_f32(&self, expert_idx: usize) -> Result<Vec<f32>, FluxQuant4Error> {
        let c = usize::from(*self.expert_cluster_ids.get(expert_idx).ok_or(
            FluxQuant4Error::InvalidClusterConfig {
                num_experts: self.num_experts(),
                num_clusters: expert_idx,
            },
        )?);
        let gamma = self.expert_base_gains[expert_idx];
        let b_deq = self.cluster_bases[c].dequantize_f32();
        let d_deq = self.expert_deltas[expert_idx].decode()?.dequantize_f32();
        let mut w_rot = Vec::with_capacity(self.n * self.k);
        for (&b, &d) in b_deq.iter().zip(d_deq.iter()) {
            w_rot.push(gamma * b + d);
        }
        if let Some(ref eora) = self.expert_eora[expert_idx] {
            let lr = eora.reconstruct_delta_f32();
            for (dst, &v) in w_rot.iter_mut().zip(lr.iter()) {
                *dst += v;
            }
        }
        let w_un_out = if let Some(ref qo) = self.q_out {
            qo.apply_cols_transpose_f32(&w_rot, self.k)?
        } else {
            w_rot
        };
        // Undo right multiplication `W_orig * Q_in^T`: `(W_rot * Q_in)` = apply_rows_transpose_f32!
        self.q_in.apply_rows_transpose_f32(&w_un_out, self.n)
    }

    /// Executes the exact **linear-space tile-streaming GPU forward pass**
    /// `Y = Q_out^T (gamma_e B_c (Q_in X) + ΔW_e (Q_in X) + L_e (R_e (Q_in X)))`
    /// matching `fq4_dfloat4_moe_sm121` (`O(tile + r)` SRAM, `0 B` DRAM workspace).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `x.len() != m * self.k` or `expert_idx` is invalid.
    pub fn linear_space_forward_f32(
        &self,
        expert_idx: usize,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, FluxQuant4Error> {
        if x.len() != m * self.k {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "x",
                expected: m * self.k,
                actual: x.len(),
            });
        }
        let c = usize::from(*self.expert_cluster_ids.get(expert_idx).ok_or(
            FluxQuant4Error::InvalidClusterConfig {
                num_experts: self.num_experts(),
                num_clusters: expert_idx,
            },
        )?);
        let gamma = self.expert_base_gains[expert_idx];
        let base = &self.cluster_bases[c];
        let delta = &self.expert_deltas[expert_idx];

        // 1. Shared-input `O(d)` register Hadamard gauge: `x_rot = X @ Q_in^T` + NVFP4 quantize.
        let x_rot = self.q_in.apply_rows_f32(x, m)?;
        let act_nvfp4 = crate::dfloat4::NvFp4Tensor::quantize_f32(&x_rot, m, self.k)?;

        // 2. O(r) linear-space EoRA projection on `x_rot` (matching `smem_z` in CUDA).
        let eora_y = self.expert_eora[expert_idx]
            .as_ref()
            .map(|ad| ad.forward_linear_space(&x_rot, m));

        // 3. Tile-by-tile `DFloat4` SRAM-LUT decode + dual `OMMA.SF.16864` (`B_c` + `ΔW_e`).
        let e2m1_lut = self.shared_delta_codebook.build_e2m1_sram_lut()?;
        let scale_lut = self.shared_delta_codebook.build_scale_sram_lut()?;
        let half_k = self.k / 2;
        let num_groups = self.k / NVFP4_GROUP_SIZE;
        let padded_n = self.n.next_multiple_of(DFLOAT4_TILE_N);
        let padded_k = self.k.next_multiple_of(DFLOAT4_MMA_K);
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(delta.tile_k());
        let alpha_base = act_nvfp4.weight_scale_2() * gamma * base.weight_scale_2();
        let alpha_delta = act_nvfp4.weight_scale_2() * delta.weight_scale_2();

        let mut y_rot = vec![0.0f32; m * self.n];
        let mut tile_delta_sfb = [[0u32; 4]; 16];

        for nt_idx in 0..n_tiles {
            let warp_n = nt_idx * DFLOAT4_TILE_N;
            let mut acc_b = vec![0.0f32; m * DFLOAT4_TILE_N];
            let mut acc_d = vec![0.0f32; m * DFLOAT4_TILE_N];

            for kt_idx in 0..k_tiles {
                let hdr = &delta.tiles()[nt_idx * k_tiles + kt_idx];
                let w_off = hdr.word_offset as usize;
                let tile_words =
                    &delta.bitstream_u32()[w_off..w_off + usize::from(hdr.word_count) + 2];
                let k_base = kt_idx * delta.tile_k();
                let ks_count = (padded_k - k_base).min(delta.tile_k()) / DFLOAT4_MMA_K;
                let mut cursors = [0u32; DFLOAT4_WARP_LANES];
                for (l, slot) in cursors.iter_mut().enumerate() {
                    *slot = u32::from(hdr.lane_byte_offsets[l]) * 8;
                }

                for ks_sub in (0..ks_count).step_by(4) {
                    let sub_steps = (ks_count - ks_sub).min(4);
                    for (lane, cur) in cursors.iter_mut().enumerate() {
                        let gid = lane >> 2;
                        let tid = lane & 3;
                        if tid < sub_steps {
                            let r0 = warp_n + gid;
                            let r1 = r0 + 8;
                            tile_delta_sfb[gid][tid] = decode_scale_sfb_local(
                                tile_words,
                                cur,
                                &scale_lut,
                                delta.row_bases()[r0],
                            );
                            tile_delta_sfb[gid + 8][tid] = decode_scale_sfb_local(
                                tile_words,
                                cur,
                                &scale_lut,
                                delta.row_bases()[r1],
                            );
                        }
                    }
                    for ks_local in 0..sub_steps {
                        let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                        let mut delta_k64 = [[0u8; 32]; 16];
                        for (lane, cur) in cursors.iter_mut().enumerate() {
                            let gid = lane >> 2;
                            let tid = lane & 3;
                            let d00 = decode_df4_e2m1x8_local(tile_words, cur, &e2m1_lut);
                            let d10 = decode_df4_e2m1x8_local(tile_words, cur, &e2m1_lut);
                            let d01 = decode_df4_e2m1x8_local(tile_words, cur, &e2m1_lut);
                            let d11 = decode_df4_e2m1x8_local(tile_words, cur, &e2m1_lut);
                            delta_k64[gid][tid * 4..tid * 4 + 4]
                                .copy_from_slice(&d00.to_le_bytes());
                            delta_k64[gid][16 + tid * 4..16 + tid * 4 + 4]
                                .copy_from_slice(&d10.to_le_bytes());
                            delta_k64[gid + 8][tid * 4..tid * 4 + 4]
                                .copy_from_slice(&d01.to_le_bytes());
                            delta_k64[gid + 8][16 + tid * 4..16 + tid * 4 + 4]
                                .copy_from_slice(&d11.to_le_bytes());
                        }
                        for mr in 0..m {
                            for (nr, sfb_row) in
                                tile_delta_sfb.iter().enumerate().take(DFLOAT4_TILE_N)
                            {
                                let gn = warp_n + nr;
                                if gn >= self.n {
                                    continue;
                                }
                                let sfb_d = sfb_row[ks_local].to_le_bytes();
                                let mut b_sum = 0.0f32;
                                let mut d_sum = 0.0f32;
                                for g_off in 0..4 {
                                    let g = kb / 16 + g_off;
                                    if g >= num_groups {
                                        break;
                                    }
                                    let sa =
                                        ue4m3_to_f32(act_nvfp4.scales_ue4m3()[mr * num_groups + g]);
                                    let sb_b =
                                        ue4m3_to_f32(base.scales_ue4m3()[gn * num_groups + g]);
                                    let sb_d = ue4m3_to_f32(sfb_d[g_off]);
                                    let mut dot_b = 0.0f32;
                                    let mut dot_d = 0.0f32;
                                    for b_idx in 0..8 {
                                        let cb = g * 8 + b_idx;
                                        let ab = canonicalize_e2m1_byte(
                                            act_nvfp4.packed_e2m1()[mr * half_k + cb],
                                        );
                                        let bb = canonicalize_e2m1_byte(
                                            base.packed_e2m1()[gn * half_k + cb],
                                        );
                                        let db = delta_k64[nr][g_off * 8 + b_idx];
                                        let a0 = e2m1_to_f32(ab & 0x0F);
                                        let a1 = e2m1_to_f32((ab >> 4) & 0x0F);
                                        dot_b += a0 * e2m1_to_f32(bb & 0x0F)
                                            + a1 * e2m1_to_f32((bb >> 4) & 0x0F);
                                        dot_d += a0 * e2m1_to_f32(db & 0x0F)
                                            + a1 * e2m1_to_f32((db >> 4) & 0x0F);
                                    }
                                    b_sum += dot_b * (sa * sb_b);
                                    d_sum += dot_d * (sa * sb_d);
                                }
                                acc_b[mr * DFLOAT4_TILE_N + nr] += b_sum;
                                acc_d[mr * DFLOAT4_TILE_N + nr] += d_sum;
                            }
                        }
                    }
                }
            }

            for mr in 0..m {
                for nr in 0..DFLOAT4_TILE_N {
                    let gn = warp_n + nr;
                    if gn < self.n {
                        let mut v = acc_b[mr * DFLOAT4_TILE_N + nr] * alpha_base
                            + acc_d[mr * DFLOAT4_TILE_N + nr] * alpha_delta;
                        if let Some(ref ey) = eora_y {
                            v += ey[mr * self.n + gn];
                        }
                        y_rot[mr * self.n + gn] = v;
                    }
                }
            }
        }

        // 4. Fused output inverse Hadamard butterfly `y = Q_out^T y_rot` (`Y_rot @ Q_out`).
        if let Some(ref qo) = self.q_out {
            qo.apply_rows_transpose_f32(&y_rot, m)
        } else {
            Ok(y_rot)
        }
    }
}

// ── 5. Profile B: Variable-Rate `E8-NVFP4` (`VR-E8-NVFP4`) & `DeepSeek-V4.1-Flash` Engine ──

struct E8OrbitMeta {
    orbit_of_code: Box<[u8; E8_CODEBOOK_SIZE]>,
    shell_of_code: Box<[u8; E8_CODEBOOK_SIZE]>,
    zero_code: u16,
}

fn global_e8_orbit_meta() -> &'static E8OrbitMeta {
    static META: OnceLock<E8OrbitMeta> = OnceLock::new();
    META.get_or_init(|| {
        let cb = global_e8_codebook();
        let mut orbit_of = vec![0u8; E8_CODEBOOK_SIZE];
        let mut shell_of = vec![0u8; E8_CODEBOOK_SIZE];
        let mut zero_code = 0u16;

        for c in 0..=u16::MAX {
            let vals = cb.decode_to_f32x8(c);
            let mut dmags = [0u8; 8];
            let mut norm2_x4 = 0u32;
            for (j, &v) in vals.iter().enumerate() {
                let dm = (v.abs() * 2.0).round() as u8;
                dmags[j] = dm;
                norm2_x4 += u32::from(dm) * u32::from(dm);
            }
            dmags.sort_unstable_by(|a, b| b.cmp(a));
            let norm_sq = (norm2_x4 / 4) as u8;
            let shell = (norm_sq / 2).min(6);
            shell_of[usize::from(c)] = shell;

            if norm_sq == 0 {
                zero_code = c;
                orbit_of[usize::from(c)] = 0;
                continue;
            }
            if (dmags[0] & 1) == 1 {
                // Coset 1: `D_8 + 1/2`, `r` entries of `3` (`1.5`), `8-r` entries of `1` (`0.5`).
                let r = dmags.iter().filter(|&&d| d == 3).count();
                orbit_of[usize::from(c)] = (14 + r.min(5)) as u8;
            } else {
                let mut half = [0u8; 8];
                for j in 0..8 {
                    half[j] = dmags[j] / 2;
                }
                let mut found = 20u8; // L17 `(2,2,1,1,1,1,0,0)`
                for (oid, (_, lead)) in COS0_ORBIT_LEADERS.iter().enumerate() {
                    if &half == lead {
                        found = oid as u8;
                        break;
                    }
                }
                orbit_of[usize::from(c)] = found;
            }
        }

        E8OrbitMeta {
            orbit_of_code: orbit_of.into_boxed_slice().try_into().expect("65536 len"),
            shell_of_code: shell_of.into_boxed_slice().try_into().expect("65536 len"),
            zero_code,
        }
    })
}

/// Returns the `65,536`-entry `code -> orbit_id (0..21)` table for GPU EC encoders.
#[inline]
#[must_use]
pub fn e8_orbit_of_code_table() -> &'static [u8; E8_CODEBOOK_SIZE] {
    &global_e8_orbit_meta().orbit_of_code
}

/// Returns the exact `u16` codeword of the zero `0^8` vector in `C_65536`.
#[inline]
#[must_use]
pub fn e8_zero_code() -> u16 {
    global_e8_orbit_meta().zero_code
}

/// Exact $O(1)$ Lagrangian Rate-Distortion Conway-Sloane encoder over `65,536` `E8 ∩ E2M1^8` vectors.
///
/// Minimizes $\text{eff\_s}^2 \|\mathbf{x} - \mathbf{v}_c\|_2^2 + \lambda R(\text{orbit}(c))$
/// across all 21 leader orbits by maximizing $\langle \mathbf{x}, \mathbf{v} \rangle - \frac{1}{2}\|\mathbf{v}\|_2^2 - \text{pen}(\text{orbit})$.
#[must_use]
pub fn encode_conway_sloane_ec(
    cb: &E8Nvfp4Codebook,
    x: &[f32; 8],
    eff_s_sq: f64,
    lambda_bits: f64,
    orbit_bits: &[f64; E8_NUM_ORBITS],
) -> (u16, [f32; 8]) {
    if lambda_bits <= 0.0 || eff_s_sq <= 1e-30 {
        return cb.encode_conway_sloane_exact(x);
    }
    let pen_scale = lambda_bits / (2.0 * eff_s_sq);

    let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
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

    for (oid, &(n2, mags)) in COS0_ORBIT_LEADERS.iter().enumerate() {
        let mut dot = 0.0f64;
        for k in 0..8 {
            if mags[k] > 0 {
                dot += f64::from(mags[k]) * ax[k];
            }
        }
        let score = dot - 0.5 * f64::from(n2) - pen_scale * orbit_bits[oid];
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

    let sum_ax: f64 = ax.iter().sum();
    let mut prefix_extra = 0.0f64;
    for (c1_idx, &(n2, r)) in COS1_ORBIT_LEADERS.iter().enumerate() {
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
            dot -= ax[7];
            let last = order[7];
            v[last] = -v[last];
        }
        let score = dot - 0.5 * f64::from(n2) - pen_scale * orbit_bits[14 + c1_idx];
        if score > best_score {
            best_score = score;
            best_word = pack_e2m1x8(&v);
        }
    }

    let ub17 =
        2.0 * (ax[0] + ax[1]) + ax[2] + ax[3] + ax[4] + ax[5] - 6.0 - pen_scale * orbit_bits[20];
    if ub17 > best_score + 1e-12 {
        let mut v_greedy = [0.0f32; 8];
        v_greedy[order[0]] = sx[order[0]] * 2.0;
        v_greedy[order[1]] = sx[order[1]] * 2.0;
        for &idx in &order[2..6] {
            v_greedy[idx] = sx[idx];
        }
        let w_greedy = pack_e2m1x8(&v_greedy);
        if cb.lookup_packed_word(w_greedy).is_some() {
            best_word = w_greedy;
        } else {
            let (c_uncon, v_uncon) = cb.encode_conway_sloane_exact(x);
            let oid = usize::from(global_e8_orbit_meta().orbit_of_code[usize::from(c_uncon)]);
            let mut dot = 0.0f64;
            let mut n2 = 0.0f64;
            for j in 0..8 {
                let vj = f64::from(v_uncon[j]);
                dot += f64::from(x[j]) * vj;
                n2 += vj * vj;
            }
            let sc = dot - 0.5 * n2 - pen_scale * orbit_bits[oid];
            if sc > best_score {
                return (c_uncon, v_uncon);
            }
        }
    }

    let code = cb
        .lookup_packed_word(best_word)
        .expect("all EC Conway-Sloane candidates belong to C_65536");
    (code, unpack_e2m1x8(best_word))
}

/// Shell occupancy telemetry across the 7 shells (`||v||^2 ∈ {0, 2, 4, 6, 8, 10, 12}`) of `E8-NVFP4`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct E8ShellHistogram {
    /// Vector counts per shell `0..=6`.
    pub counts: [u64; 7],
}

impl E8ShellHistogram {
    /// Total 8-dimensional `E_8` vectors encoded.
    #[inline]
    #[must_use]
    pub fn total_vectors(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// Fraction of vectors falling in Shells `0, 1, 2` (`||v||^2 <= 4`, `1 + 240 + 2160 = 2401` vectors).
    #[inline]
    #[must_use]
    pub fn shell_012_fraction(&self) -> f64 {
        let tot = self.total_vectors();
        if tot == 0 {
            0.0
        } else {
            ((self.counts[0] + self.counts[1] + self.counts[2]) as f64) / (tot as f64)
        }
    }

    /// Fraction of vectors equal to the exact zero vector (Shell 0).
    #[inline]
    #[must_use]
    pub fn shell_0_fraction(&self) -> f64 {
        let tot = self.total_vectors();
        if tot == 0 {
            0.0
        } else {
            (self.counts[0] as f64) / (tot as f64)
        }
    }
}

/// Computes the exact $E_8$ shell histogram across one or more [`E8Nvfp4QuantizedMatrix`] instances.
#[must_use]
pub fn compute_e8_shell_histogram(matrices: &[E8Nvfp4QuantizedMatrix]) -> E8ShellHistogram {
    let meta = global_e8_orbit_meta();
    let mut counts = [0u64; 7];
    for m in matrices {
        for &c in &m.codes {
            counts[usize::from(meta.shell_of_code[usize::from(c)])] += 1;
        }
    }
    E8ShellHistogram { counts }
}

/// Quantizes `[rows, cols]` FP32 residual weights into [`E8Nvfp4QuantizedMatrix`] using
/// **8-column `Block-LDLQ` error feedback + Entropy-Constrained Conway-Sloane (`EC-E8-NVFP4`) +
/// modal-scale search + closed-form Hessian Rayleigh $\alpha^*$**.
///
/// # Errors
///
/// Returns [`FluxQuant4Error`] if dimensions or Hessian factor lengths mismatch.
pub fn quantize_ec_e8_nvfp4_ldlq(
    weights: &[f32],
    rows: usize,
    cols: usize,
    factors: Option<&PrecomputedHessian>,
    lambda_rate: f32,
    scale_search_radius: u8,
) -> Result<E8Nvfp4QuantizedMatrix, FluxQuant4Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(FluxQuant4Error::InvalidDimensions {
            context: "quantize_ec_e8_nvfp4_ldlq",
            rows,
            cols,
            reason: "rows > 0, cols > 0, and cols % 16 == 0 required",
        });
    }
    if weights.len() != rows * cols {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "weights",
            expected: rows * cols,
            actual: weights.len(),
        });
    }
    if let Some(fac) = factors
        && fac.cols() != cols
    {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "hessian_factors",
            expected: cols,
            actual: fac.cols(),
        });
    }

    let cb = global_e8_codebook();
    let ometa = global_e8_orbit_meta();
    let n_groups16 = cols / 16;
    let n_blocks8 = cols / 8;

    let mut amax = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &v in weights {
        amax = amax.max(v.abs());
        sum_sq += f64::from(v) * f64::from(v);
    }
    if amax == 0.0 {
        return Ok(E8Nvfp4QuantizedMatrix {
            rows,
            cols,
            codes: vec![ometa.zero_code; rows * n_blocks8],
            block_scales_ue4m3: vec![0u8; rows * n_groups16],
            tensor_scale: 1.0,
        });
    }

    let alpha_init = (amax / (112.0 * 2.8)).max(1e-30);
    let sigma2 = sum_sq / ((rows * cols) as f64);

    let mut h_diag = vec![1.0f32; cols];
    let mut h_mean = 1.0f64;
    if let Some(fac) = factors {
        let h = fac.hessian();
        let mut h_sum = 0.0f64;
        for c in 0..cols {
            let d = h[c * cols + c].max(1e-12);
            h_diag[c] = d;
            h_sum += f64::from(d);
        }
        h_mean = h_sum / (cols as f64);
    }
    let lam = f64::from(lambda_rate.max(0.0)) * sigma2 * h_mean;

    // Default Gaussian shell self-information prior per orbit (`bits` per 8-vector).
    let orbit_bits: [f64; E8_NUM_ORBITS] = [
        1.0,  // 0: Shell 0 (0^8) -> 0.125 bpw!
        8.6,  // 1: Shell 1 D8 (±1^2, 0^6)
        12.1, // 2: Shell 2 D8 (±1^4, 0^4)
        11.2, // 3: Shell 2 D8 (±2, 0^7)
        14.8, // 4: Shell 3
        14.6, // 5: Shell 3
        16.8, // 6: Shell 4
        16.8, // 7: Shell 4
        16.2, // 8: Shell 4
        17.8, // 9: Shell 5
        17.6, // 10: Shell 5
        17.2, // 11: Shell 5
        18.2, // 12: Shell 6
        18.0, // 13: Shell 6
        8.8,  // 14: Shell 1 Coset-1 (±0.5^8)
        12.4, // 15: Shell 2 Coset-1 (±1.5, ±0.5^7)
        15.0, // 16: Shell 3 Coset-1
        17.0, // 17: Shell 4 Coset-1
        17.8, // 18: Shell 5 Coset-1
        18.4, // 19: Shell 6 Coset-1
        18.4, // 20: Shell 6 L17
    ];

    // Estimate per-row modal UE4M3 scale; under EC (`lam > 0`), shift +7 (~1.85x) into the Shell-1/2 regime!
    let ec_mode_shift: u8 = if lam > 0.0 { 7 } else { 0 };
    let mut row_modes = vec![0u8; rows];
    for r in 0..rows {
        let mut hist = [0u32; 256];
        for g16 in 0..n_groups16 {
            let grp = &weights[r * cols + g16 * 16..r * cols + (g16 + 1) * 16];
            let mut g_amax = 0.0f32;
            let mut g_sq = 0.0f64;
            for &v in grp {
                g_amax = g_amax.max(v.abs());
                let vf = f64::from(v);
                g_sq += vf * vf;
            }
            if g_amax > 0.0 {
                let est = ((g_sq.sqrt() / 3.2).max(f64::from(g_amax) / 2.8) / f64::from(alpha_init))
                    as f32;
                let b = f32_to_ue4m3(est)
                    .saturating_add(ec_mode_shift)
                    .clamp(1, 0x7E);
                hist[usize::from(b)] += 1;
            }
        }
        row_modes[r] = argmax_hist256(&hist);
    }

    let mut codes = vec![ometa.zero_code; rows * n_blocks8];
    let mut block_scales_ue4m3 = vec![0u8; rows * n_groups16];
    let mut w_tilde = vec![0.0f32; rows * cols];
    let u_opt = factors.map(PrecomputedHessian::u_ldl);
    let mut e_orig = if u_opt.is_some() {
        vec![0.0f64; rows * cols]
    } else {
        Vec::new()
    };

    for g16 in 0..n_groups16 {
        let c_base = g16 * 16;
        let b8_0 = g16 * 2;
        let b8_1 = b8_0 + 1;

        for r in 0..rows {
            let w_row = &weights[r * cols..(r + 1) * cols];
            let mode_b = row_modes[r];

            let mut s0_base = [0.0f64; 8];
            let mut s1_prior = [0.0f64; 8];
            if let Some(u) = u_opt {
                let e_row = &e_orig[r * cols..r * cols + c_base];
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
                solve_unit_upper_block(&mut s0_base, u, cols, c_base);
            }

            let mut target0 = [0.0f32; 8];
            let mut g_amax = 0.0f32;
            let mut g_sq = 0.0f64;
            for j in 0..8 {
                let t0 = (f64::from(w_row[c_base + j]) + s0_base[j]) as f32;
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
                block_scales_ue4m3[r * n_groups16 + g16] = mode_b;
                continue;
            }

            let est_scale =
                ((g_sq.sqrt() / 3.2).max(f64::from(g_amax) / 2.8) / f64::from(alpha_init)) as f32;
            let b_center = f32_to_ue4m3(est_scale).max(1);
            let b_lo = b_center.saturating_sub(scale_search_radius).max(1);
            let b_hi = b_center.saturating_add(scale_search_radius).min(0x7E);

            // Candidate 0: all-zero 16-block (`2 × Shell-0` + `scale_delta == 0` -> `3` total bits!).
            let mut zero_dist = 0.0f64;
            for j in 0..8 {
                let d0 = f64::from(target0[j]);
                let d1 = f64::from(w_row[c_base + 8 + j]) + s1_prior[j];
                zero_dist += f64::from(h_diag[c_base + j]) * d0 * d0
                    + f64::from(h_diag[c_base + 8 + j]) * d1 * d1;
            }
            let mut best_loss = if lam > 0.0 {
                zero_dist + lam * (1.0 + 2.0 * orbit_bits[0])
            } else {
                f64::INFINITY
            };
            let mut best_b = mode_b;
            let mut best_c0 = ometa.zero_code;
            let mut best_c1 = ometa.zero_code;
            let mut best_u0 = [0.0f32; 8];
            let mut best_u1 = [0.0f32; 8];

            let mut cands = Vec::with_capacity((b_hi - b_lo + 8) as usize);
            if mode_b > 0 {
                cands.push(mode_b);
            }
            for b in b_lo..=b_hi {
                if !cands.contains(&b) {
                    cands.push(b);
                }
            }
            if lam > 0.0 {
                for &up_step in &[8u8, 11, 14, 18] {
                    let b_up = b_center.saturating_add(up_step).min(0x7E);
                    if !cands.contains(&b_up) {
                        cands.push(b_up);
                    }
                }
            }

            for b in cands {
                let sb = ue4m3_to_f32(b);
                let eff_s = alpha_init * sb;
                if eff_s <= 0.0 {
                    continue;
                }
                let inv_s = 1.0 / eff_s;
                let eff_s_sq = f64::from(eff_s) * f64::from(eff_s) * h_mean;

                let mut x0 = [0.0f32; 8];
                for j in 0..8 {
                    x0[j] = target0[j] * inv_s;
                }
                let (c0, u0) = encode_conway_sloane_ec(cb, &x0, eff_s_sq, lam, &orbit_bits);

                let mut target1 = [0.0f32; 8];
                if let Some(u) = u_opt {
                    let mut delta1 = s1_prior;
                    for i in 0..8 {
                        let ei = f64::from(w_row[c_base + i] - eff_s * u0[i]);
                        let u_row =
                            &u[(c_base + i) * cols + c_base + 8..(c_base + i) * cols + c_base + 16];
                        for j in 0..8 {
                            delta1[j] += ei * u_row[j];
                        }
                    }
                    solve_unit_upper_block(&mut delta1, u, cols, c_base + 8);
                    for j in 0..8 {
                        target1[j] = (f64::from(w_row[c_base + 8 + j]) + delta1[j]) as f32;
                    }
                } else {
                    target1.copy_from_slice(&w_row[c_base + 8..c_base + 16]);
                }

                let mut x1 = [0.0f32; 8];
                for j in 0..8 {
                    x1[j] = target1[j] * inv_s;
                }
                let (c1, u1) = encode_conway_sloane_ec(cb, &x1, eff_s_sq, lam, &orbit_bits);

                let mut dist = 0.0f64;
                for j in 0..8 {
                    let q0 = f64::from(target0[j] - eff_s * u0[j]);
                    let q1 = f64::from(target1[j] - eff_s * u1[j]);
                    dist += f64::from(h_diag[c_base + j]) * q0 * q0
                        + f64::from(h_diag[c_base + 8 + j]) * q1 * q1;
                }
                let s_cost = if b == mode_b { 1.0 } else { 4.2 };
                let o0 = usize::from(ometa.orbit_of_code[usize::from(c0)]);
                let o1 = usize::from(ometa.orbit_of_code[usize::from(c1)]);
                let loss = dist + lam * (s_cost + orbit_bits[o0] + orbit_bits[o1]);

                if loss < best_loss {
                    best_loss = loss;
                    best_b = if c0 == ometa.zero_code && c1 == ometa.zero_code {
                        mode_b
                    } else {
                        b
                    };
                    best_c0 = c0;
                    best_c1 = c1;
                    best_u0 = u0;
                    best_u1 = u1;
                }
            }

            let sb = ue4m3_to_f32(best_b);
            let eff_s = alpha_init * sb;
            block_scales_ue4m3[r * n_groups16 + g16] = best_b;
            codes[r * n_blocks8 + b8_0] = best_c0;
            codes[r * n_blocks8 + b8_1] = best_c1;
            for j in 0..8 {
                w_tilde[r * cols + c_base + j] = sb * best_u0[j];
                w_tilde[r * cols + c_base + 8 + j] = sb * best_u1[j];
                if u_opt.is_some() {
                    e_orig[r * cols + c_base + j] =
                        f64::from(weights[r * cols + c_base + j] - eff_s * best_u0[j]);
                    e_orig[r * cols + c_base + 8 + j] =
                        f64::from(weights[r * cols + c_base + 8 + j] - eff_s * best_u1[j]);
                }
            }
        }
    }

    let tensor_scale = compute_hessian_rayleigh_scale(
        weights,
        &w_tilde,
        rows,
        cols,
        factors.map(PrecomputedHessian::hessian),
    );
    let final_scale = if w_tilde.iter().all(|&v| v == 0.0) {
        alpha_init
    } else {
        tensor_scale
    };

    Ok(E8Nvfp4QuantizedMatrix {
        rows,
        cols,
        codes,
        block_scales_ue4m3,
        tensor_scale: final_scale,
    })
}

// ── Variable-Rate `Hot-1536 + Block-512` `E8-NVFP4` SRAM-LUT Codec (`VrE8Tensor`) ──

#[derive(Clone, Copy, Default)]
struct LocalCanonicalCode {
    lsb_code: u16,
    len: u8,
}

fn build_vr_e8_codes_and_lut(
    code_lens: &[u8],
    max_bits: u8,
    lut_out: &mut [u16],
) -> Result<Vec<LocalCanonicalCode>, FluxQuant4Error> {
    let lut_len = 1usize << max_bits;
    assert_eq!(lut_out.len(), lut_len);

    let mut active: Vec<(u8, usize)> = Vec::new();
    for (sym, &len) in code_lens.iter().enumerate() {
        if len > max_bits {
            return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                reason: "vr-e8 codeword length exceeds max_bits",
            });
        }
        if len > 0 {
            active.push((len, sym));
        }
    }
    let mut codes = vec![LocalCanonicalCode::default(); code_lens.len()];
    if active.is_empty() {
        lut_out.fill(1u16 << 12);
        return Ok(codes);
    }
    if active.len() == 1 {
        let (len, sym) = active[0];
        if len != 1 {
            return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                reason: "single-symbol vr-e8 tree must have length 1",
            });
        }
        codes[sym] = LocalCanonicalCode {
            lsb_code: 0,
            len: 1,
        };
        lut_out.fill((1u16 << 12) | (sym as u16));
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
        return Err(FluxQuant4Error::CorruptVrE8Bitstream {
            reason: "vr-e8 code lengths violate Kraft equality",
        });
    }

    let mut msb_code: u32 = 0;
    let mut prev_len: u8 = 0;
    for &(len, sym) in &active {
        msb_code <<= len - prev_len;
        let lsb_code = (msb_code as u16).reverse_bits() >> (16 - len);
        codes[sym] = LocalCanonicalCode { lsb_code, len };
        let entry = (u16::from(len) << 12) | (sym as u16);
        let suffix_cnt = 1usize << (max_bits - len);
        let step = 1usize << len;
        let base = usize::from(lsb_code);
        for s in 0..suffix_cnt {
            lut_out[base + s * step] = entry;
        }
        msb_code += 1;
        prev_len = len;
    }
    Ok(codes)
}

fn build_scale_codes_and_lut(
    scale_lens: &[u8; DFLOAT4_SCALE_SYMBOLS],
    lut_out: &mut [u16; DFLOAT4_SCALE_LUT_LEN],
) -> Result<[LocalCanonicalCode; DFLOAT4_SCALE_SYMBOLS], FluxQuant4Error> {
    let mut active: Vec<(u8, usize)> = Vec::new();
    for (sym, &len) in scale_lens.iter().enumerate() {
        if len > DFLOAT4_MAX_SCALE_CODE_BITS {
            return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                reason: "scale code length exceeds 10 bits",
            });
        }
        if len > 0 {
            active.push((len, sym));
        }
    }
    let mut codes = [LocalCanonicalCode::default(); DFLOAT4_SCALE_SYMBOLS];
    if active.is_empty() {
        lut_out.fill(0x0100);
        return Ok(codes);
    }
    if active.len() == 1 {
        let (_, sym) = active[0];
        codes[sym] = LocalCanonicalCode {
            lsb_code: 0,
            len: 1,
        };
        lut_out.fill(0x0100 | (sym as u16));
        return Ok(codes);
    }
    active.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut kraft: u32 = 0;
    for &(len, _) in &active {
        kraft += 1u32 << (DFLOAT4_MAX_SCALE_CODE_BITS - len);
    }
    if kraft != (1u32 << DFLOAT4_MAX_SCALE_CODE_BITS) {
        return Err(FluxQuant4Error::CorruptVrE8Bitstream {
            reason: "scale code lengths violate Kraft equality",
        });
    }
    let mut msb: u32 = 0;
    let mut prev: u8 = 0;
    for &(len, sym) in &active {
        msb <<= len - prev;
        let lsb = (msb as u16).reverse_bits() >> (16 - len);
        codes[sym] = LocalCanonicalCode { lsb_code: lsb, len };
        let entry = (u16::from(len) << 8) | (sym as u16);
        let cnt = 1usize << (DFLOAT4_MAX_SCALE_CODE_BITS - len);
        let step = 1usize << len;
        for s in 0..cnt {
            lut_out[usize::from(lsb) + s * step] = entry;
        }
        msb += 1;
        prev = len;
    }
    Ok(codes)
}

/// Compact layer-shared Variable-Rate `E8-NVFP4` codebook (`5,376 B` serialized; expands to `8 KB`
/// prefix LUT + `6 KB` pre-decoded `E2M1x8` hot table + `2 KB` `UE4M3`-delta LUT in GPU `smem`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VrE8Codebook {
    hot_codes: Vec<u16>,
    e8_code_lens: Vec<u8>,
    scale_code_lens: [u8; DFLOAT4_SCALE_SYMBOLS],
    hot_lookup: Vec<u16>,
}

impl VrE8Codebook {
    /// Serialized byte size (`1536 * 2 + 2048 + 256 = 5,376` bytes per MoE layer).
    pub const SERIALIZED_BYTES: usize =
        VR_E8_HOT_SYMBOLS * 2 + VR_E8_TOTAL_SYMBOLS + DFLOAT4_SCALE_SYMBOLS;

    /// Builds an optimal bounded-length [`VrE8Codebook`] from empirical `65,536`-codeword and `256`-scale histograms.
    #[must_use]
    pub fn from_frequencies(
        e8_freqs: &[u64; E8_CODEBOOK_SIZE],
        scale_delta_freqs: &[u64; DFLOAT4_SCALE_SYMBOLS],
    ) -> Self {
        let z_code = global_e8_orbit_meta().zero_code;
        let mut order: Vec<u16> = (0..=u16::MAX).collect();
        order.sort_by(|&a, &b| {
            e8_freqs[usize::from(b)]
                .cmp(&e8_freqs[usize::from(a)])
                .then_with(|| (b == z_code).cmp(&(a == z_code)))
                .then_with(|| a.cmp(&b))
        });

        let hot_codes: Vec<u16> = order[..VR_E8_HOT_SYMBOLS].to_vec();
        let mut hot_lookup = vec![u16::MAX; E8_CODEBOOK_SIZE];
        for (slot_idx, &c) in hot_codes.iter().enumerate() {
            hot_lookup[usize::from(c)] = slot_idx as u16;
        }

        let mut sym_freqs = vec![0u64; VR_E8_TOTAL_SYMBOLS];
        for c in 0..=u16::MAX {
            let f = e8_freqs[usize::from(c)];
            if f == 0 {
                continue;
            }
            let hs = hot_lookup[usize::from(c)];
            if hs != u16::MAX {
                sym_freqs[usize::from(hs)] += f;
            } else {
                let blk = usize::from(c >> VR_E8_BLOCK_SUFFIX_BITS);
                sym_freqs[VR_E8_HOT_SYMBOLS + blk] += f;
            }
        }
        if sym_freqs.iter().all(|&f| f == 0) {
            sym_freqs[0] = 1;
        }

        let e8_code_lens = build_bounded_huffman_lengths(&sym_freqs, VR_E8_MAX_CODE_BITS);
        let sc_vec = build_bounded_huffman_lengths(scale_delta_freqs, DFLOAT4_MAX_SCALE_CODE_BITS);
        let mut scale_code_lens = [0u8; DFLOAT4_SCALE_SYMBOLS];
        scale_code_lens.copy_from_slice(&sc_vec);

        Self {
            hot_codes,
            e8_code_lens,
            scale_code_lens,
            hot_lookup,
        }
    }

    /// Expands the `4096 × u16` (`8 KB`) GPU `smem` Huffman prefix LUT (`(len << 12) | sym`).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::CorruptVrE8Bitstream`] if `e8_code_lens` fails Kraft validation.
    pub fn build_e8_sram_lut(&self) -> Result<[u16; VR_E8_LUT_LEN], FluxQuant4Error> {
        let mut lut = [0u16; VR_E8_LUT_LEN];
        let _ = build_vr_e8_codes_and_lut(&self.e8_code_lens, VR_E8_MAX_CODE_BITS, &mut lut)?;
        Ok(lut)
    }

    /// Expands the `1536 × u32` (`6 KB`) pre-decoded `8 × E2M1` hot table for single-lookup GPU register decode.
    #[must_use]
    pub fn build_hot_e2m1x8_sram_table(&self) -> [u32; VR_E8_HOT_SYMBOLS] {
        let cb = global_e8_codebook();
        let mut tbl = [0u32; VR_E8_HOT_SYMBOLS];
        for (i, &c) in self.hot_codes.iter().enumerate() {
            tbl[i] = cb.decode_to_e2m1x8(c);
        }
        tbl
    }

    /// Expands the `1024 × u16` (`2 KB`) `UE4M3` modal-delta `smem` LUT.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error::CorruptVrE8Bitstream`] if `scale_code_lens` fails Kraft validation.
    pub fn build_scale_sram_lut(&self) -> Result<[u16; DFLOAT4_SCALE_LUT_LEN], FluxQuant4Error> {
        let mut lut = [0u16; DFLOAT4_SCALE_LUT_LEN];
        let _ = build_scale_codes_and_lut(&self.scale_code_lens, &mut lut)?;
        Ok(lut)
    }

    /// Hot `u16` codeword table (`[1536]`).
    #[inline]
    #[must_use]
    pub fn hot_codes(&self) -> &[u16] {
        &self.hot_codes
    }
}

#[derive(Default)]
struct VrBitWriter {
    bytes: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl VrBitWriter {
    #[inline]
    fn write_bits(&mut self, val: u32, len: u32) {
        debug_assert!((1..=24).contains(&len));
        self.acc |= u64::from(val) << self.bits;
        self.bits += len;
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

#[inline]
fn peek32_local(words: &[u32], bit_cursor: u32) -> u32 {
    let w_idx = (bit_cursor >> 5) as usize;
    let shift = bit_cursor & 31;
    let lo = words[w_idx];
    if shift == 0 {
        lo
    } else {
        (lo >> shift) | (words[w_idx + 1] << (32 - shift))
    }
}

#[inline]
fn decode_scale_sfb_local(
    tile_words: &[u32],
    bit_cursor: &mut u32,
    scale_lut: &[u16; DFLOAT4_SCALE_LUT_LEN],
    row_base: u8,
) -> u32 {
    let mut win0 = peek32_local(tile_words, *bit_cursor);
    let e0 = scale_lut[(win0 & 0x3FF) as usize];
    let l0 = u32::from(e0 >> 8);
    win0 >>= l0;
    let e1 = scale_lut[(win0 & 0x3FF) as usize];
    *bit_cursor += l0 + u32::from(e1 >> 8);

    let mut win1 = peek32_local(tile_words, *bit_cursor);
    let e2 = scale_lut[(win1 & 0x3FF) as usize];
    let l2 = u32::from(e2 >> 8);
    win1 >>= l2;
    let e3 = scale_lut[(win1 & 0x3FF) as usize];
    *bit_cursor += l2 + u32::from(e3 >> 8);

    u32::from_le_bytes([
        row_base.wrapping_add((e0 & 0xFF) as u8),
        row_base.wrapping_add((e1 & 0xFF) as u8),
        row_base.wrapping_add((e2 & 0xFF) as u8),
        row_base.wrapping_add((e3 & 0xFF) as u8),
    ])
}

#[inline]
fn decode_df4_e2m1x8_local(
    tile_words: &[u32],
    bit_cursor: &mut u32,
    e2m1_lut: &[u16; 2048],
) -> u32 {
    let mut win0 = peek32_local(tile_words, *bit_cursor);
    let e0 = e2m1_lut[(win0 & 0x7FF) as usize];
    let l0 = u32::from(e0 >> 8);
    win0 >>= l0;
    let e1 = e2m1_lut[(win0 & 0x7FF) as usize];
    *bit_cursor += l0 + u32::from(e1 >> 8);

    let mut win1 = peek32_local(tile_words, *bit_cursor);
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

/// Decodes one `8 × E2M1` (`u32`) MMA fragment from a `VrE8Tensor` bitstream in a **single 32-bit peek**,
/// mirroring `decode_vr_e8_e2m1x8` in `fq4_gauge_moe.cu` bit-for-bit.
#[inline]
fn decode_vr_e8_e2m1x8_local(
    tile_words: &[u32],
    bit_cursor: &mut u32,
    vr_lut: &[u16; VR_E8_LUT_LEN],
    hot_e2m1x8: &[u32; VR_E8_HOT_SYMBOLS],
    cb: &E8Nvfp4Codebook,
) -> u32 {
    let win = peek32_local(tile_words, *bit_cursor);
    let entry = vr_lut[(win & 0xFFF) as usize];
    let len = u32::from(entry >> 12);
    let sym = usize::from(entry & 0x0FFF);
    if sym < VR_E8_HOT_SYMBOLS {
        *bit_cursor += len;
        hot_e2m1x8[sym]
    } else {
        let suf7 = (win >> len) & 0x7F;
        *bit_cursor += len + VR_E8_BLOCK_SUFFIX_BITS;
        let code16 =
            (((sym - VR_E8_HOT_SYMBOLS) as u16) << VR_E8_BLOCK_SUFFIX_BITS) | (suf7 as u16);
        cb.decode_to_e2m1x8(code16)
    }
}

fn validate_e8_matrix_for_vr(
    mat: &E8Nvfp4QuantizedMatrix,
    context: &'static str,
) -> Result<(usize, usize), FluxQuant4Error> {
    if mat.rows == 0 || mat.cols == 0 || !mat.cols.is_multiple_of(16) {
        return Err(FluxQuant4Error::InvalidDimensions {
            context,
            rows: mat.rows,
            cols: mat.cols,
            reason: "E8Nvfp4QuantizedMatrix requires rows > 0, cols > 0, and cols % 16 == 0",
        });
    }
    if !mat.tensor_scale.is_finite() {
        return Err(FluxQuant4Error::InvalidDimensions {
            context,
            rows: mat.rows,
            cols: mat.cols,
            reason: "E8Nvfp4QuantizedMatrix tensor_scale must be finite",
        });
    }
    let padded_n = mat.rows.checked_next_multiple_of(DFLOAT4_TILE_N).ok_or(
        FluxQuant4Error::InvalidDimensions {
            context,
            rows: mat.rows,
            cols: mat.cols,
            reason: "rows overflows tile padding",
        },
    )?;
    let padded_k = mat.cols.checked_next_multiple_of(DFLOAT4_MMA_K).ok_or(
        FluxQuant4Error::InvalidDimensions {
            context,
            rows: mat.rows,
            cols: mat.cols,
            reason: "cols overflows MMA padding",
        },
    )?;
    let expected_codes =
        mat.rows
            .checked_mul(mat.cols / 8)
            .ok_or(FluxQuant4Error::InvalidDimensions {
                context,
                rows: mat.rows,
                cols: mat.cols,
                reason: "codes size overflow",
            })?;
    if mat.codes.len() != expected_codes {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "codes",
            expected: expected_codes,
            actual: mat.codes.len(),
        });
    }
    let expected_scales =
        mat.rows
            .checked_mul(mat.cols / 16)
            .ok_or(FluxQuant4Error::InvalidDimensions {
                context,
                rows: mat.rows,
                cols: mat.cols,
                reason: "block_scales_ue4m3 size overflow",
            })?;
    if mat.block_scales_ue4m3.len() != expected_scales {
        return Err(FluxQuant4Error::LengthMismatch {
            field: "block_scales_ue4m3",
            expected: expected_scales,
            actual: mat.block_scales_ue4m3.len(),
        });
    }
    Ok((padded_n, padded_k))
}

/// Collects exact warp-tile padded `65,536`-codeword and `256`-scale-delta frequency histograms
/// for an [`E8Nvfp4QuantizedMatrix`].
///
/// # Errors
///
/// Returns [`FluxQuant4Error`] if `tile_k` is not a multiple of `64` in `64..=1024`,
/// or if `mat` has invalid dimensions or mismatched buffer lengths.
pub fn collect_vr_e8_frequencies(
    mat: &E8Nvfp4QuantizedMatrix,
    tile_k: usize,
    e8_freqs: &mut [u64; E8_CODEBOOK_SIZE],
    scale_freqs: &mut [u64; DFLOAT4_SCALE_SYMBOLS],
) -> Result<Vec<u8>, FluxQuant4Error> {
    if tile_k == 0 || tile_k > 1024 || !tile_k.is_multiple_of(DFLOAT4_MMA_K) {
        return Err(FluxQuant4Error::InvalidDimensions {
            context: "collect_vr_e8_frequencies",
            rows: DFLOAT4_TILE_N,
            cols: tile_k,
            reason: "tile_k must be a multiple of 64 in 64..=1024",
        });
    }
    let (padded_n, padded_k) = validate_e8_matrix_for_vr(mat, "collect_vr_e8_frequencies")?;
    let z_code = global_e8_orbit_meta().zero_code;
    let n = mat.rows;
    let k = mat.cols;
    let n_groups = k / 16;
    let n_blocks8 = k / 8;

    let mut row_bases = vec![0u8; padded_n];
    for (r, slot) in row_bases.iter_mut().take(n).enumerate() {
        let mut hist = [0u32; 256];
        for &sb in &mat.block_scales_ue4m3[r * n_groups..(r + 1) * n_groups] {
            hist[usize::from(sb)] += 1;
        }
        *slot = argmax_hist256(&hist);
    }

    let n_tiles = padded_n / DFLOAT4_TILE_N;
    let k_tiles = padded_k.div_ceil(tile_k);

    for nt_idx in 0..n_tiles {
        let warp_n = nt_idx * DFLOAT4_TILE_N;
        for kt_idx in 0..k_tiles {
            let k_base = kt_idx * tile_k;
            let ks_count = (padded_k - k_base).min(tile_k) / DFLOAT4_MMA_K;
            for lane in 0..DFLOAT4_WARP_LANES {
                let gid = lane >> 2;
                let tid = lane & 3;
                let r0 = warp_n + gid;
                let r1 = r0 + 8;

                for ks_sub in (0..ks_count).step_by(4) {
                    let sub_steps = (ks_count - ks_sub).min(4);
                    if tid < sub_steps {
                        let g_base = (k_base / 16) + (ks_sub + tid) * 4;
                        for (row, r_base) in [(r0, row_bases[r0]), (r1, row_bases[r1])] {
                            for g_off in 0..4 {
                                let g = g_base + g_off;
                                let sb = if row < n && g < n_groups {
                                    mat.block_scales_ue4m3[row * n_groups + g]
                                } else {
                                    r_base
                                };
                                scale_freqs[usize::from(sb.wrapping_sub(r_base))] += 1;
                            }
                        }
                    }
                    for ks_local in 0..sub_steps {
                        let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                        for row in [r0, r1] {
                            for half in [0usize, 32usize] {
                                let blk8 = (kb + half) / 8 + tid;
                                let code = if row < n && blk8 < n_blocks8 {
                                    mat.codes[row * n_blocks8 + blk8]
                                } else {
                                    z_code
                                };
                                e8_freqs[usize::from(code)] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(row_bases)
}

/// Losslessly entropy-coded 32-lane warp-striped Variable-Rate `E8-NVFP4` tensor (`VrE8Tensor`).
///
/// Decodes every 8-weight Gosset lattice vector straight to `u32` (`8 × E2M1` nibbles) in a
/// single 32-bit `SHF.R.U32` peek for native `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`.
#[derive(Debug, Clone, PartialEq)]
pub struct VrE8Tensor {
    n: usize,
    k: usize,
    tile_k: usize,
    tensor_scale: f32,
    codebook: VrE8Codebook,
    row_bases: Vec<u8>,
    tiles: Vec<DFloat4WarpTileHeader>,
    bitstream_u32: Vec<u32>,
}

impl VrE8Tensor {
    /// Encodes `mat` losslessly with its own optimal [`VrE8Codebook`].
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `tile_k` is invalid.
    pub fn encode(mat: &E8Nvfp4QuantizedMatrix, tile_k: usize) -> Result<Self, FluxQuant4Error> {
        let mut e8_freqs = Box::new([0u64; E8_CODEBOOK_SIZE]);
        let mut sc_freqs = [0u64; DFLOAT4_SCALE_SYMBOLS];
        let row_bases = collect_vr_e8_frequencies(mat, tile_k, &mut e8_freqs, &mut sc_freqs)?;
        let cb = VrE8Codebook::from_frequencies(&e8_freqs, &sc_freqs);
        Self::encode_with_codebook_and_bases(mat, cb, row_bases, tile_k)
    }

    /// Encodes `mat` losslessly using a layer-shared [`VrE8Codebook`].
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if any symbol in `mat` is absent from `codebook`.
    pub fn encode_with_codebook(
        mat: &E8Nvfp4QuantizedMatrix,
        codebook: VrE8Codebook,
        tile_k: usize,
    ) -> Result<Self, FluxQuant4Error> {
        if tile_k == 0 || tile_k > 1024 || !tile_k.is_multiple_of(DFLOAT4_MMA_K) {
            return Err(FluxQuant4Error::InvalidDimensions {
                context: "VrE8Tensor::encode_with_codebook",
                rows: DFLOAT4_TILE_N,
                cols: tile_k,
                reason: "tile_k must be a multiple of 64 in 64..=1024",
            });
        }
        let (padded_n, _) = validate_e8_matrix_for_vr(mat, "VrE8Tensor::encode_with_codebook")?;
        let n_groups = mat.cols / 16;
        let mut row_bases = vec![0u8; padded_n];
        for (r, slot) in row_bases.iter_mut().take(mat.rows).enumerate() {
            let mut hist = [0u32; 256];
            for &sb in &mat.block_scales_ue4m3[r * n_groups..(r + 1) * n_groups] {
                hist[usize::from(sb)] += 1;
            }
            *slot = argmax_hist256(&hist);
        }
        Self::encode_with_codebook_and_bases(mat, codebook, row_bases, tile_k)
    }

    fn encode_with_codebook_and_bases(
        mat: &E8Nvfp4QuantizedMatrix,
        codebook: VrE8Codebook,
        row_bases: Vec<u8>,
        tile_k: usize,
    ) -> Result<Self, FluxQuant4Error> {
        let mut dummy_vr_lut = [0u16; VR_E8_LUT_LEN];
        let mut dummy_sc_lut = [0u16; DFLOAT4_SCALE_LUT_LEN];
        let vr_codes = build_vr_e8_codes_and_lut(
            &codebook.e8_code_lens,
            VR_E8_MAX_CODE_BITS,
            &mut dummy_vr_lut,
        )?;
        let sc_codes = build_scale_codes_and_lut(&codebook.scale_code_lens, &mut dummy_sc_lut)?;
        let z_code = global_e8_orbit_meta().zero_code;

        let n = mat.rows;
        let k = mat.cols;
        let n_groups = k / 16;
        let n_blocks8 = k / 8;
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
                let ks_count = (padded_k - k_base).min(tile_k) / DFLOAT4_MMA_K;
                let mut lane_byte_offsets = [0u16; DFLOAT4_WARP_LANES];
                let mut tile_bytes: Vec<u8> = Vec::with_capacity(ks_count * 256);

                for (lane, off_slot) in lane_byte_offsets.iter_mut().enumerate() {
                    *off_slot = u16::try_from(tile_bytes.len()).map_err(|_| {
                        FluxQuant4Error::CorruptVrE8Bitstream {
                            reason: "lane byte offset overflowed u16",
                        }
                    })?;
                    let gid = lane >> 2;
                    let tid = lane & 3;
                    let r0 = warp_n + gid;
                    let r1 = r0 + 8;
                    let mut writer = VrBitWriter::default();

                    for ks_sub in (0..ks_count).step_by(4) {
                        let sub_steps = (ks_count - ks_sub).min(4);
                        if tid < sub_steps {
                            let g_base = (k_base / 16) + (ks_sub + tid) * 4;
                            for (row, r_base) in [(r0, row_bases[r0]), (r1, row_bases[r1])] {
                                for g_off in 0..4 {
                                    let g = g_base + g_off;
                                    let sb = if row < n && g < n_groups {
                                        mat.block_scales_ue4m3[row * n_groups + g]
                                    } else {
                                        r_base
                                    };
                                    let sc = sc_codes[usize::from(sb.wrapping_sub(r_base))];
                                    if sc.len == 0 {
                                        return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                                            reason: "missing scale delta symbol in VrE8Codebook",
                                        });
                                    }
                                    writer.write_bits(u32::from(sc.lsb_code), u32::from(sc.len));
                                }
                            }
                        }

                        for ks_local in 0..sub_steps {
                            let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                            for row in [r0, r1] {
                                for half in [0usize, 32usize] {
                                    let blk8 = (kb + half) / 8 + tid;
                                    let code16 = if row < n && blk8 < n_blocks8 {
                                        mat.codes[row * n_blocks8 + blk8]
                                    } else {
                                        z_code
                                    };
                                    let hs = codebook.hot_lookup[usize::from(code16)];
                                    if hs != u16::MAX {
                                        let hc = vr_codes[usize::from(hs)];
                                        if hc.len == 0 {
                                            return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                                                reason: "missing hot E8 symbol in VrE8Codebook",
                                            });
                                        }
                                        writer
                                            .write_bits(u32::from(hc.lsb_code), u32::from(hc.len));
                                    } else {
                                        let blk = usize::from(code16 >> VR_E8_BLOCK_SUFFIX_BITS);
                                        let suf7 = u32::from(code16 & 0x7F);
                                        let bc = vr_codes[VR_E8_HOT_SYMBOLS + blk];
                                        if bc.len == 0 {
                                            return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                                                reason: "missing block-prefix symbol in VrE8Codebook",
                                            });
                                        }
                                        let packed =
                                            u32::from(bc.lsb_code) | (suf7 << u32::from(bc.len));
                                        writer.write_bits(
                                            packed,
                                            u32::from(bc.len) + VR_E8_BLOCK_SUFFIX_BITS,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    tile_bytes.extend_from_slice(&writer.finish());
                }

                while !tile_bytes.len().is_multiple_of(4) {
                    tile_bytes.push(0);
                }
                let word_offset = u32::try_from(bitstream_u32.len()).map_err(|_| {
                    FluxQuant4Error::CorruptVrE8Bitstream {
                        reason: "vr-e8 bitstream word offset overflowed u32",
                    }
                })?;
                let word_count = u16::try_from(tile_bytes.len() / 4).map_err(|_| {
                    FluxQuant4Error::CorruptVrE8Bitstream {
                        reason: "vr-e8 tile word count overflowed u16",
                    }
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
        bitstream_u32.push(0);
        bitstream_u32.push(0);

        Ok(Self {
            n,
            k,
            tile_k,
            tensor_scale: mat.tensor_scale,
            codebook,
            row_bases,
            tiles,
            bitstream_u32,
        })
    }

    /// Decodes the 32-lane warp-striped `VrE8Tensor` bitstream back to its **100.000% bit-exact**
    /// [`E8Nvfp4QuantizedMatrix`] via the GPU-identical single-peek SRAM-LUT decoder.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if bitstream bounds fail validation.
    pub fn decode(&self) -> Result<E8Nvfp4QuantizedMatrix, FluxQuant4Error> {
        let cb = global_e8_codebook();
        let vr_lut = self.codebook.build_e8_sram_lut()?;
        let hot_u32 = self.codebook.build_hot_e2m1x8_sram_table();
        let scale_lut = self.codebook.build_scale_sram_lut()?;

        let n_groups = self.k / 16;
        let n_blocks8 = self.k / 8;
        let padded_n = self.n.next_multiple_of(DFLOAT4_TILE_N);
        let padded_k = self.k.next_multiple_of(DFLOAT4_MMA_K);
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(self.tile_k);

        let mut codes = vec![0u16; self.n * n_blocks8];
        let mut block_scales_ue4m3 = vec![0u8; self.n * n_groups];

        for nt_idx in 0..n_tiles {
            let warp_n = nt_idx * DFLOAT4_TILE_N;
            for kt_idx in 0..k_tiles {
                let hdr = &self.tiles[nt_idx * k_tiles + kt_idx];
                let w_off = hdr.word_offset as usize;
                let w_cnt = usize::from(hdr.word_count);
                if w_cnt == 0 || w_off.saturating_add(w_cnt + 2) > self.bitstream_u32.len() {
                    return Err(FluxQuant4Error::CorruptVrE8Bitstream {
                        reason: "tile word slice out of bounds",
                    });
                }
                let tile_words = &self.bitstream_u32[w_off..w_off + w_cnt + 2];
                let k_base = kt_idx * self.tile_k;
                let ks_count = (padded_k - k_base).min(self.tile_k) / DFLOAT4_MMA_K;

                for lane in 0..DFLOAT4_WARP_LANES {
                    let mut cur = u32::from(hdr.lane_byte_offsets[lane]) * 8;
                    let gid = lane >> 2;
                    let tid = lane & 3;
                    let r0 = warp_n + gid;
                    let r1 = r0 + 8;

                    for ks_sub in (0..ks_count).step_by(4) {
                        let sub_steps = (ks_count - ks_sub).min(4);
                        if tid < sub_steps {
                            let g_base = (k_base / 16) + (ks_sub + tid) * 4;
                            for (row, r_base) in
                                [(r0, self.row_bases[r0]), (r1, self.row_bases[r1])]
                            {
                                let sfb = decode_scale_sfb_local(
                                    tile_words, &mut cur, &scale_lut, r_base,
                                );
                                if row < self.n {
                                    for (g_off, &sb) in sfb.to_le_bytes().iter().enumerate() {
                                        let g = g_base + g_off;
                                        if g < n_groups {
                                            block_scales_ue4m3[row * n_groups + g] = sb;
                                        }
                                    }
                                }
                            }
                        }

                        for ks_local in 0..sub_steps {
                            let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                            for row in [r0, r1] {
                                for half in [0usize, 32usize] {
                                    let packed_w8 = decode_vr_e8_e2m1x8_local(
                                        tile_words, &mut cur, &vr_lut, &hot_u32, cb,
                                    );
                                    if row < self.n {
                                        let blk8 = (kb + half) / 8 + tid;
                                        if blk8 < n_blocks8 {
                                            let code16 = cb.lookup_packed_word(packed_w8).ok_or(
                                                FluxQuant4Error::CorruptVrE8Bitstream {
                                                    reason: "decoded word not in E8 C_65536",
                                                },
                                            )?;
                                            codes[row * n_blocks8 + blk8] = code16;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(E8Nvfp4QuantizedMatrix {
            rows: self.n,
            cols: self.k,
            codes,
            block_scales_ue4m3,
            tensor_scale: self.tensor_scale,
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

    /// Tile K width (`64..=1024`).
    #[inline]
    #[must_use]
    pub const fn tile_k(&self) -> usize {
        self.tile_k
    }

    /// Scalar Rayleigh multiplier (`tensor_scale`).
    #[inline]
    #[must_use]
    pub const fn tensor_scale(&self) -> f32 {
        self.tensor_scale
    }

    /// Per-row modal `UE4M3` bases (`padded_n`).
    #[inline]
    #[must_use]
    pub fn row_bases(&self) -> &[u8] {
        &self.row_bases
    }

    /// Warp-tile headers (`[n_tiles * k_tiles]`).
    #[inline]
    #[must_use]
    pub fn tiles(&self) -> &[DFloat4WarpTileHeader] {
        &self.tiles
    }

    /// Packed `u32` bitstream words.
    #[inline]
    #[must_use]
    pub fn bitstream_u32(&self) -> &[u32] {
        &self.bitstream_u32
    }

    /// Resident byte footprint when [`VrE8Codebook`] is amortized across an MoE layer.
    #[inline]
    #[must_use]
    pub fn compressed_bytes_shared_codebook(&self) -> usize {
        4 + self.row_bases.len()
            + self.tiles.len() * std::mem::size_of::<DFloat4WarpTileHeader>()
            + self.bitstream_u32.len() * 4
    }

    /// Resident bits per weight (including `UE4M3` delta scales and warp-tile headers) with shared codebook.
    #[inline]
    #[must_use]
    pub fn bits_per_weight_shared_codebook(&self) -> f64 {
        (self.compressed_bytes_shared_codebook() as f64 * 8.0) / ((self.n * self.k) as f64)
    }
}

/// Configuration for Profile B (`DeepSeek-V4.1-Flash` `~545B`: Gauge + Cluster-Delta `VR-E8-NVFP4` + optional `EoRA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dsv41ZeroPruneConfig {
    /// Number of shared `NVFP4` cluster bases $C \in [1, E]$.
    pub num_clusters: usize,
    /// Number of K-Means++ Lloyd refinement iterations.
    pub kmeans_iters: usize,
    /// Lagrangian rate-distortion weight $\lambda \ge 0$ for `EC-E8-NVFP4` residual quantization.
    pub residual_lambda_rate: f32,
    /// Local `UE4M3` scale search radius (`±radius`).
    pub scale_search_radius: u8,
    /// Optional `FP8 E4M3` Hessian `EoRA` rank (`Some(16)` = `+0.083 bpw` on `[2304 × 5120]`, or `None`).
    pub eora_rank: Option<usize>,
    /// LoftQ-style pre-SVD deflation mode.
    pub pre_svd: PreSvdDeflation,
    /// Warp-tile K width (`64..=1024`, multiple of `64`).
    pub tile_k: usize,
    /// Input Block-Hadamard dimension (`128` default).
    pub hadamard_block: usize,
    /// Rademacher sign mode on `Q_in` / `Q_out`.
    pub sign_mode: HadamardSignMode,
    /// Output orthogonal gauge mode (`Q_out`).
    pub output_gauge: OutputGaugeMode,
    /// Relative diagonal damping `λ` for Hessian `LDL` + `Cholesky`.
    pub hessian_damp: f64,
    /// Deterministic PRNG seed for Rademacher gauge signs.
    pub gauge_seed: u64,
}

impl Default for Dsv41ZeroPruneConfig {
    fn default() -> Self {
        Self {
            num_clusters: 2,
            kmeans_iters: 6,
            residual_lambda_rate: 0.35,
            scale_search_radius: 5,
            eora_rank: Some(16),
            pre_svd: PreSvdDeflation::Enabled,
            tile_k: DFLOAT4_DEFAULT_TILE_K,
            hadamard_block: HADAMARD_BLOCK_128,
            sign_mode: HadamardSignMode::DeterministicRademacher,
            output_gauge: OutputGaugeMode::BlockHadamard128,
            hessian_damp: 1e-2,
            gauge_seed: 0x4453_5634_315F_4538,
        }
    }
}

/// Zero-Pruning Variable-Rate `Cluster-Delta E8-NVFP4 + DFloat4` MoE layer (`Profile B` for `DeepSeek-V4.1-Flash` `~545B`).
#[derive(Debug, Clone)]
pub struct Dsv41ZeroPruneLayer {
    n: usize,
    k: usize,
    q_in: BlockHadamardGauge,
    q_out: Option<BlockHadamardGauge>,
    cluster_bases: Vec<crate::dfloat4::NvFp4Tensor>,
    expert_cluster_ids: Vec<u16>,
    expert_base_gains: Vec<f32>,
    shared_vr_e8_codebook: VrE8Codebook,
    expert_deltas: Vec<VrE8Tensor>,
    expert_eora: Vec<Option<Fp8EoraAdapter>>,
    shell_histogram: E8ShellHistogram,
}

impl Dsv41ZeroPruneLayer {
    /// Compresses `E` routed `[n, k]` expert matrices into a unified zero-pruning `Profile B` representation.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if dimensions, cluster count, or Hessian factorizations fail.
    pub fn encode(
        experts: &[&[f32]],
        n: usize,
        k: usize,
        hessian: Option<&[f32]>,
        cfg: &Dsv41ZeroPruneConfig,
    ) -> Result<Self, FluxQuant4Error> {
        let num_experts = experts.len();
        if num_experts == 0 || cfg.num_clusters == 0 || cfg.num_clusters > num_experts {
            return Err(FluxQuant4Error::InvalidClusterConfig {
                num_experts,
                num_clusters: cfg.num_clusters,
            });
        }
        if n == 0 || k == 0 || !k.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(FluxQuant4Error::InvalidDimensions {
                context: "Dsv41ZeroPruneLayer::encode",
                rows: n,
                cols: k,
                reason: "n > 0, k > 0, and k % 16 == 0 required",
            });
        }
        for &exp in experts {
            if exp.len() != n * k {
                return Err(FluxQuant4Error::LengthMismatch {
                    field: "expert_matrix",
                    expected: n * k,
                    actual: exp.len(),
                });
            }
        }

        let q_in =
            BlockHadamardGauge::try_new(k, cfg.hadamard_block, cfg.sign_mode, cfg.gauge_seed)?;
        let q_out = match cfg.output_gauge {
            OutputGaugeMode::Disabled => None,
            OutputGaugeMode::BlockHadamard128 => {
                let b_out = cfg.hadamard_block.min(n & n.wrapping_neg());
                if b_out >= 16 && n.is_multiple_of(b_out) {
                    Some(BlockHadamardGauge::try_new(
                        n,
                        b_out,
                        cfg.sign_mode,
                        cfg.gauge_seed ^ 0xA55A_5AA5_1234_5678,
                    )?)
                } else {
                    None
                }
            }
        };

        let mut rotated_experts = Vec::with_capacity(num_experts);
        for &exp in experts {
            let w_qin = q_in.apply_rows_f32(exp, n)?;
            let w_rot = if let Some(ref qo) = q_out {
                qo.apply_cols_f32(&w_qin, k)?
            } else {
                w_qin
            };
            rotated_experts.push(w_rot);
        }

        let rot_factors = if let Some(h) = hessian {
            let h_rot = q_in.congruence_hessian_f32(h)?;
            Some(PrecomputedHessian::try_new(&h_rot, k, cfg.hessian_damp)?)
        } else {
            None
        };

        let (centroids, assignments) =
            kmeans_assign_matrices(&rotated_experts, cfg.num_clusters, cfg.kmeans_iters);

        let mut cluster_bases = Vec::with_capacity(cfg.num_clusters);
        let mut cluster_bases_deq = Vec::with_capacity(cfg.num_clusters);
        for cent in &centroids {
            let b_nv = quantize_nvfp4_ec_hessian_ldlq(cent, n, k, rot_factors.as_ref(), 0.0)?;
            cluster_bases_deq.push(b_nv.dequantize_f32());
            cluster_bases.push(b_nv);
        }

        let mut raw_e8_deltas = Vec::with_capacity(num_experts);
        let mut expert_cluster_ids = Vec::with_capacity(num_experts);
        let mut expert_base_gains = Vec::with_capacity(num_experts);
        let mut expert_eora = Vec::with_capacity(num_experts);
        let mut e8_freqs = Box::new([0u64; E8_CODEBOOK_SIZE]);
        let mut scale_freqs = [0u64; DFLOAT4_SCALE_SYMBOLS];

        let h_rot_slice = rot_factors.as_ref().map(PrecomputedHessian::hessian);
        let c_chol_slice = rot_factors.as_ref().map(PrecomputedHessian::c_chol);

        for (e, w_rot) in rotated_experts.iter().enumerate() {
            let c = assignments[e];
            let b_deq = &cluster_bases_deq[c];
            let gamma = compute_hessian_projection_gain(w_rot, b_deq, n, k, h_rot_slice);

            let mut r_full = vec![0.0f32; n * k];
            for i in 0..n * k {
                r_full[i] = w_rot[i] - gamma * b_deq[i];
            }

            let r_full_sq: f64 = r_full.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

            let target_for_e8 = match (cfg.eora_rank, cfg.pre_svd) {
                (Some(rank), PreSvdDeflation::Enabled) => {
                    let pre_eora =
                        fit_hessian_eora_fp8_with_chol(&r_full, n, k, rank, c_chol_slice, 3)?;
                    let l0_r0 = pre_eora.reconstruct_delta_f32();
                    r_full
                        .iter()
                        .zip(l0_r0.iter())
                        .map(|(&rv, &lv)| rv - lv)
                        .collect::<Vec<f32>>()
                }
                _ => r_full.clone(),
            };
            let target_sq: f64 = target_for_e8
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let var_boost = if target_sq > 1e-30 {
                (r_full_sq / target_sq).clamp(1.0, 3.0) as f32
            } else {
                1.0
            };

            let e8_delta = quantize_ec_e8_nvfp4_ldlq(
                &target_for_e8,
                n,
                k,
                rot_factors.as_ref(),
                cfg.residual_lambda_rate * var_boost,
                cfg.scale_search_radius,
            )?;
            let _ =
                collect_vr_e8_frequencies(&e8_delta, cfg.tile_k, &mut e8_freqs, &mut scale_freqs)?;

            let eora_adapter = if let Some(rank) = cfg.eora_rank {
                let d_deq = e8_delta.dequantize_f32();
                let mut post_err = vec![0.0f32; n * k];
                for i in 0..n * k {
                    post_err[i] = r_full[i] - d_deq[i];
                }
                Some(fit_hessian_eora_fp8_with_chol(
                    &post_err,
                    n,
                    k,
                    rank,
                    c_chol_slice,
                    4,
                )?)
            } else {
                None
            };

            raw_e8_deltas.push(e8_delta);
            expert_cluster_ids.push(c as u16);
            expert_base_gains.push(gamma);
            expert_eora.push(eora_adapter);
        }

        let shell_histogram = compute_e8_shell_histogram(&raw_e8_deltas);
        let shared_vr_e8_codebook = VrE8Codebook::from_frequencies(&e8_freqs, &scale_freqs);
        let mut expert_deltas = Vec::with_capacity(num_experts);
        for d_e8 in &raw_e8_deltas {
            expert_deltas.push(VrE8Tensor::encode_with_codebook(
                d_e8,
                shared_vr_e8_codebook.clone(),
                cfg.tile_k,
            )?);
        }

        Ok(Self {
            n,
            k,
            q_in,
            q_out,
            cluster_bases,
            expert_cluster_ids,
            expert_base_gains,
            shared_vr_e8_codebook,
            expert_deltas,
            expert_eora,
            shell_histogram,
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

    /// Shared input [`BlockHadamardGauge`] $\mathbf{Q}_{\text{in}}$.
    #[inline]
    #[must_use]
    pub const fn q_in(&self) -> &BlockHadamardGauge {
        &self.q_in
    }

    /// Optional output [`BlockHadamardGauge`] $\mathbf{Q}_{\text{out}}$.
    #[inline]
    #[must_use]
    pub fn q_out(&self) -> Option<&BlockHadamardGauge> {
        self.q_out.as_ref()
    }

    /// Shared `NVFP4` cluster bases (`[C]`).
    #[inline]
    #[must_use]
    pub fn cluster_bases(&self) -> &[crate::dfloat4::NvFp4Tensor] {
        &self.cluster_bases
    }

    /// Shared layer-wide [`VrE8Codebook`].
    #[inline]
    #[must_use]
    pub const fn shared_vr_e8_codebook(&self) -> &VrE8Codebook {
        &self.shared_vr_e8_codebook
    }

    /// Per-expert [`VrE8Tensor`] residual bitstreams (`[E]`).
    #[inline]
    #[must_use]
    pub fn expert_deltas(&self) -> &[VrE8Tensor] {
        &self.expert_deltas
    }

    /// Per-expert cluster assignment `c(e)`.
    #[inline]
    #[must_use]
    pub fn expert_cluster_ids(&self) -> &[u16] {
        &self.expert_cluster_ids
    }

    /// Per-expert base gain `gamma_e`.
    #[inline]
    #[must_use]
    pub fn expert_base_gains(&self) -> &[f32] {
        &self.expert_base_gains
    }

    /// Per-expert optional `FP8 E4M3` `EoRA` adapters (`[E]`).
    #[inline]
    #[must_use]
    pub fn expert_eora(&self) -> &[Option<Fp8EoraAdapter>] {
        &self.expert_eora
    }

    /// Empirical $E_8$ shell distribution across all encoded expert deltas.
    #[inline]
    #[must_use]
    pub const fn shell_histogram(&self) -> E8ShellHistogram {
        self.shell_histogram
    }

    /// Residual-only compressed bits per weight (`VR-E8-NVFP4` codes + modal-delta `UE4M3` scales + headers).
    #[must_use]
    pub fn residual_bits_per_weight(&self) -> f64 {
        let delta_bytes: usize = self
            .expert_deltas
            .iter()
            .map(VrE8Tensor::compressed_bytes_shared_codebook)
            .sum();
        (delta_bytes as f64 * 8.0) / ((self.num_experts() * self.n * self.k) as f64)
    }

    /// Total resident GPU UMA bytes (`NVFP4` bases + `VrE8Tensor` deltas + `EoRA` + shared codebook).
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
            .map(VrE8Tensor::compressed_bytes_shared_codebook)
            .sum();
        let eora_bytes: usize = self
            .expert_eora
            .iter()
            .map(|a| a.as_ref().map_or(0, Fp8EoraAdapter::total_bytes))
            .sum();
        let meta_bytes = VrE8Codebook::SERIALIZED_BYTES + self.num_experts() * (2 + 4);
        base_bytes + delta_bytes + eora_bytes + meta_bytes
    }

    /// Exact measured resident bits per weight on `[E, N, K]`.
    #[inline]
    #[must_use]
    pub fn bits_per_weight(&self) -> f64 {
        (self.total_resident_bytes() as f64 * 8.0) / ((self.num_experts() * self.n * self.k) as f64)
    }

    /// Projects exact `DeepSeek-V4.1-Flash` (`[2304 × 5120]`, `E = 384`) bits per weight by pairing
    /// the empirically measured `VrE8Tensor` residual bitrate with exact `[2304 × 5120]` geometry.
    #[must_use]
    pub fn dsv41_geometry_bits_per_weight(&self) -> f64 {
        let raw_delta_bpw = self.residual_bits_per_weight();
        let n_tiles_cur = self.n.next_multiple_of(DFLOAT4_TILE_N) / DFLOAT4_TILE_N;
        let k_tiles_cur = self
            .k
            .next_multiple_of(DFLOAT4_MMA_K)
            .div_ceil(self.expert_deltas[0].tile_k());
        let cur_hdr_bpw =
            ((n_tiles_cur * k_tiles_cur * 72 + self.n.next_multiple_of(DFLOAT4_TILE_N) + 4) as f64
                * 8.0)
                / ((self.n * self.k) as f64);
        // [2304, 5120] with tile_k=1024 -> 144 * 5 = 720 tiles over 11,796,480 weights!
        let dsv_hdr_bpw = ((144 * 5 * 72 + 2304 + 4) as f64 * 8.0) / (2304.0 * 5120.0);
        let delta_bpw_dsv = (raw_delta_bpw - cur_hdr_bpw + dsv_hdr_bpw).max(0.3);

        let cluster_ratio = (self.num_clusters() as f64) / (self.num_experts() as f64);
        let base_bpw_dsv = cluster_ratio * 4.50;
        let eora_bpw_dsv = self.expert_eora[0].as_ref().map_or(0.0, |a| {
            let r = a.rank as f64;
            let bytes = 2304.0 * r + 5120.0 * r + (2304.0 + r) * 4.0;
            (bytes * 8.0) / (2304.0 * 5120.0)
        });
        base_bpw_dsv + delta_bpw_dsv + eora_bpw_dsv
    }

    /// Reconstructs expert `expert_idx` back into original unrotated coordinates for SQNR / H-SQNR verification.
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `expert_idx` is invalid or `VrE8Tensor` decoding fails.
    pub fn reconstruct_expert_f32(&self, expert_idx: usize) -> Result<Vec<f32>, FluxQuant4Error> {
        let c = usize::from(*self.expert_cluster_ids.get(expert_idx).ok_or(
            FluxQuant4Error::InvalidClusterConfig {
                num_experts: self.num_experts(),
                num_clusters: expert_idx,
            },
        )?);
        let gamma = self.expert_base_gains[expert_idx];
        let b_deq = self.cluster_bases[c].dequantize_f32();
        let d_deq = self.expert_deltas[expert_idx].decode()?.dequantize_f32();
        let mut w_rot = Vec::with_capacity(self.n * self.k);
        for (&b, &d) in b_deq.iter().zip(d_deq.iter()) {
            w_rot.push(gamma * b + d);
        }
        if let Some(ref eora) = self.expert_eora[expert_idx] {
            let lr = eora.reconstruct_delta_f32();
            for (dst, &v) in w_rot.iter_mut().zip(lr.iter()) {
                *dst += v;
            }
        }
        let w_un_out = if let Some(ref qo) = self.q_out {
            qo.apply_cols_transpose_f32(&w_rot, self.k)?
        } else {
            w_rot
        };
        self.q_in.apply_rows_transpose_f32(&w_un_out, self.n)
    }

    /// Executes the exact **linear-space tile-streaming GPU forward pass**
    /// `Y = Q_out^T (gamma_e B_c (Q_in X) + ΔW_e (Q_in X) + L_e (R_e (Q_in X)))`
    /// matching `fq4_vre8_moe_sm121` (`O(tile + r)` SRAM, `0 B` DRAM workspace).
    ///
    /// # Errors
    ///
    /// Returns [`FluxQuant4Error`] if `x.len() != m * self.k` or `expert_idx` is invalid.
    pub fn linear_space_forward_f32(
        &self,
        expert_idx: usize,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, FluxQuant4Error> {
        if x.len() != m * self.k {
            return Err(FluxQuant4Error::LengthMismatch {
                field: "x",
                expected: m * self.k,
                actual: x.len(),
            });
        }
        let c = usize::from(*self.expert_cluster_ids.get(expert_idx).ok_or(
            FluxQuant4Error::InvalidClusterConfig {
                num_experts: self.num_experts(),
                num_clusters: expert_idx,
            },
        )?);
        let gamma = self.expert_base_gains[expert_idx];
        let base = &self.cluster_bases[c];
        let delta = &self.expert_deltas[expert_idx];
        let cb = global_e8_codebook();

        let x_rot = self.q_in.apply_rows_f32(x, m)?;
        let act_nvfp4 = crate::dfloat4::NvFp4Tensor::quantize_f32(&x_rot, m, self.k)?;
        let eora_y = self.expert_eora[expert_idx]
            .as_ref()
            .map(|ad| ad.forward_linear_space(&x_rot, m));

        let vr_lut = self.shared_vr_e8_codebook.build_e8_sram_lut()?;
        let hot_u32 = self.shared_vr_e8_codebook.build_hot_e2m1x8_sram_table();
        let scale_lut = self.shared_vr_e8_codebook.build_scale_sram_lut()?;

        let half_k = self.k / 2;
        let num_groups = self.k / NVFP4_GROUP_SIZE;
        let padded_n = self.n.next_multiple_of(DFLOAT4_TILE_N);
        let padded_k = self.k.next_multiple_of(DFLOAT4_MMA_K);
        let n_tiles = padded_n / DFLOAT4_TILE_N;
        let k_tiles = padded_k.div_ceil(delta.tile_k());
        let alpha_base = act_nvfp4.weight_scale_2() * gamma * base.weight_scale_2();
        let alpha_delta = act_nvfp4.weight_scale_2() * delta.tensor_scale();

        let mut y_rot = vec![0.0f32; m * self.n];
        let mut tile_delta_sfb = [[0u32; 4]; 16];

        for nt_idx in 0..n_tiles {
            let warp_n = nt_idx * DFLOAT4_TILE_N;
            let mut acc_b = vec![0.0f32; m * DFLOAT4_TILE_N];
            let mut acc_d = vec![0.0f32; m * DFLOAT4_TILE_N];

            for kt_idx in 0..k_tiles {
                let hdr = &delta.tiles()[nt_idx * k_tiles + kt_idx];
                let w_off = hdr.word_offset as usize;
                let tile_words =
                    &delta.bitstream_u32()[w_off..w_off + usize::from(hdr.word_count) + 2];
                let k_base = kt_idx * delta.tile_k();
                let ks_count = (padded_k - k_base).min(delta.tile_k()) / DFLOAT4_MMA_K;
                let mut cursors = [0u32; DFLOAT4_WARP_LANES];
                for (l, slot) in cursors.iter_mut().enumerate() {
                    *slot = u32::from(hdr.lane_byte_offsets[l]) * 8;
                }

                for ks_sub in (0..ks_count).step_by(4) {
                    let sub_steps = (ks_count - ks_sub).min(4);
                    for (lane, cur) in cursors.iter_mut().enumerate() {
                        let gid = lane >> 2;
                        let tid = lane & 3;
                        if tid < sub_steps {
                            let r0 = warp_n + gid;
                            let r1 = r0 + 8;
                            tile_delta_sfb[gid][tid] = decode_scale_sfb_local(
                                tile_words,
                                cur,
                                &scale_lut,
                                delta.row_bases()[r0],
                            );
                            tile_delta_sfb[gid + 8][tid] = decode_scale_sfb_local(
                                tile_words,
                                cur,
                                &scale_lut,
                                delta.row_bases()[r1],
                            );
                        }
                    }

                    for ks_local in 0..sub_steps {
                        let kb = k_base + (ks_sub + ks_local) * DFLOAT4_MMA_K;
                        let mut delta_k64 = [[0u8; 32]; 16];
                        for (lane, cur) in cursors.iter_mut().enumerate() {
                            let gid = lane >> 2;
                            let tid = lane & 3;
                            let d00 =
                                decode_vr_e8_e2m1x8_local(tile_words, cur, &vr_lut, &hot_u32, cb);
                            let d10 =
                                decode_vr_e8_e2m1x8_local(tile_words, cur, &vr_lut, &hot_u32, cb);
                            let d01 =
                                decode_vr_e8_e2m1x8_local(tile_words, cur, &vr_lut, &hot_u32, cb);
                            let d11 =
                                decode_vr_e8_e2m1x8_local(tile_words, cur, &vr_lut, &hot_u32, cb);
                            delta_k64[gid][tid * 4..tid * 4 + 4]
                                .copy_from_slice(&d00.to_le_bytes());
                            delta_k64[gid][16 + tid * 4..16 + tid * 4 + 4]
                                .copy_from_slice(&d10.to_le_bytes());
                            delta_k64[gid + 8][tid * 4..tid * 4 + 4]
                                .copy_from_slice(&d01.to_le_bytes());
                            delta_k64[gid + 8][16 + tid * 4..16 + tid * 4 + 4]
                                .copy_from_slice(&d11.to_le_bytes());
                        }
                        for mr in 0..m {
                            for (nr, sfb_row) in
                                tile_delta_sfb.iter().enumerate().take(DFLOAT4_TILE_N)
                            {
                                let gn = warp_n + nr;
                                if gn >= self.n {
                                    continue;
                                }
                                let sfb_d = sfb_row[ks_local].to_le_bytes();
                                let mut b_sum = 0.0f32;
                                let mut d_sum = 0.0f32;
                                for g_off in 0..4 {
                                    let g = kb / 16 + g_off;
                                    if g >= num_groups {
                                        break;
                                    }
                                    let sa =
                                        ue4m3_to_f32(act_nvfp4.scales_ue4m3()[mr * num_groups + g]);
                                    let sb_b =
                                        ue4m3_to_f32(base.scales_ue4m3()[gn * num_groups + g]);
                                    let sb_d = ue4m3_to_f32(sfb_d[g_off]);
                                    let mut dot_b = 0.0f32;
                                    let mut dot_d = 0.0f32;
                                    for b_idx in 0..8 {
                                        let cb_col = g * 8 + b_idx;
                                        let ab = canonicalize_e2m1_byte(
                                            act_nvfp4.packed_e2m1()[mr * half_k + cb_col],
                                        );
                                        let bb = canonicalize_e2m1_byte(
                                            base.packed_e2m1()[gn * half_k + cb_col],
                                        );
                                        let db = delta_k64[nr][g_off * 8 + b_idx];
                                        let a0 = e2m1_to_f32(ab & 0x0F);
                                        let a1 = e2m1_to_f32((ab >> 4) & 0x0F);
                                        dot_b += a0 * e2m1_to_f32(bb & 0x0F)
                                            + a1 * e2m1_to_f32((bb >> 4) & 0x0F);
                                        dot_d += a0 * e2m1_to_f32(db & 0x0F)
                                            + a1 * e2m1_to_f32((db >> 4) & 0x0F);
                                    }
                                    b_sum += dot_b * (sa * sb_b);
                                    d_sum += dot_d * (sa * sb_d);
                                }
                                acc_b[mr * DFLOAT4_TILE_N + nr] += b_sum;
                                acc_d[mr * DFLOAT4_TILE_N + nr] += d_sum;
                            }
                        }
                    }
                }
            }

            for mr in 0..m {
                for nr in 0..DFLOAT4_TILE_N {
                    let gn = warp_n + nr;
                    if gn < self.n {
                        let mut v = acc_b[mr * DFLOAT4_TILE_N + nr] * alpha_base
                            + acc_d[mr * DFLOAT4_TILE_N + nr] * alpha_delta;
                        if let Some(ref ey) = eora_y {
                            v += ey[mr * self.n + gn];
                        }
                        y_rot[mr * self.n + gn] = v;
                    }
                }
            }
        }

        if let Some(ref qo) = self.q_out {
            qo.apply_rows_transpose_f32(&y_rot, m)
        } else {
            Ok(y_rot)
        }
    }
}

// ── 6. Exact 1-Spark (`119.21 GiB` Usable UMA) Flagship Memory Budget Reports ──

/// Exact 1× DGX Spark (`128 GB` = `119.209 GiB` usable physical UMA) memory budget projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spark1FlagshipBudget {
    /// Model name (`"GLM-5.3-Flash"` or `"DeepSeek-V4.1-Flash"`).
    pub model_name: &'static str,
    /// Exact routed MoE expert parameter count.
    pub routed_expert_params: u64,
    /// Non-routed spine footprint in GiB (`2^30` bytes).
    pub spine_gib: f64,
    /// Effective bits per weight across routed experts.
    pub expert_bpw: f64,
    /// Memory reduction vs raw `4.50 bpw` `NVFP4` (`%`).
    pub reduction_vs_nvfp4_pct: f64,
    /// Routed expert resident footprint in GiB (`2^30` bytes).
    pub expert_gib: f64,
    /// Total resident model footprint (`expert_gib + spine_gib`) in GiB.
    pub total_resident_gib: f64,
    /// Free LPDDR5X UMA headroom (`119.209 GiB - total_resident_gib`) for KV/DSA/MLA cache & OS.
    pub spark_uma_margin_gib: f64,
    /// Whether the entire model fits on 1× DGX Spark with `>= 8.0 GiB` runtime/KV headroom.
    pub fits_1_spark: bool,
}

impl Spark1FlagshipBudget {
    /// Usable physical memory on 1× 128 GB decimal (`128 * 10^9 / 2^30`) NVIDIA DGX Spark (GB10).
    pub const DGX_SPARK_USABLE_GIB: f64 = 119.209_289_550_781_25;

    /// Exact routed expert parameter count of `GLM-5.3-Flash` (`42 * 288 * 3 * 2048 * 4096`).
    pub const GLM53_ROUTED_PARAMS: u64 = 42 * 288 * 3 * 2048 * 4096;

    /// Non-routed spine GiB of `GLM-5.3-Flash` (shared experts, DSA/KDA attention, embeddings, MTP).
    pub const GLM53_SPINE_GIB: f64 = 10.85;

    /// Exact routed expert parameter count of `DeepSeek-V4.1-Flash` (`39 * 384 * 3 * 2304 * 5120`).
    pub const DSV41_ROUTED_PARAMS: u64 = 39 * 384 * 3 * 2304 * 5120;

    /// Non-routed MLA/Engram/shared-expert spine GiB of `DeepSeek-V4.1-Flash`.
    pub const DSV41_SPINE_GIB: f64 = 8.50;

    /// Projects exact 1× DGX Spark resident memory for `GLM-5.3-Flash` (`320B`) at `expert_bpw`.
    #[must_use]
    pub fn for_glm53_flash(expert_bpw: f64) -> Self {
        Self::compute(
            "GLM-5.3-Flash (320B)",
            Self::GLM53_ROUTED_PARAMS,
            Self::GLM53_SPINE_GIB,
            expert_bpw,
        )
    }

    /// Projects exact 1× DGX Spark resident memory for `DeepSeek-V4.1-Flash` (`~545B`) at `expert_bpw`.
    #[must_use]
    pub fn for_deepseek_v41_flash(expert_bpw: f64) -> Self {
        Self::compute(
            "DeepSeek-V4.1-Flash (~545B)",
            Self::DSV41_ROUTED_PARAMS,
            Self::DSV41_SPINE_GIB,
            expert_bpw,
        )
    }

    fn compute(
        model_name: &'static str,
        routed_expert_params: u64,
        spine_gib: f64,
        expert_bpw: f64,
    ) -> Self {
        let expert_bytes = (routed_expert_params as f64) * expert_bpw / 8.0;
        let expert_gib = expert_bytes / ((1u64 << 30) as f64);
        let total_resident_gib = expert_gib + spine_gib;
        let spark_uma_margin_gib = Self::DGX_SPARK_USABLE_GIB - total_resident_gib;
        let reduction_vs_nvfp4_pct = 100.0 * (4.50 - expert_bpw) / 4.50;
        Self {
            model_name,
            routed_expert_params,
            spine_gib,
            expert_bpw,
            reduction_vs_nvfp4_pct,
            expert_gib,
            total_resident_gib,
            spark_uma_margin_gib,
            fits_1_spark: spark_uma_margin_gib >= 8.0,
        }
    }
}

#[allow(dead_code)]
#[inline]
fn _unused_fp8_link_guard(b: u8) -> f32 {
    fp8_e4m3_to_f32(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfloat4::compute_sqnr_db;
    use crate::e8_nvfp4::{evaluate_quant_metrics, quantize_dense_nvfp4_reference};

    fn build_test_hessian(cols: usize, seed: u64) -> Vec<f32> {
        let mut h = vec![0.0f32; cols * cols];
        let mut sigma = vec![1.0f32; cols];
        for (c, s) in sigma.iter_mut().enumerate() {
            *s = if c.is_multiple_of(32) {
                4.5
            } else if c.is_multiple_of(8) {
                2.0
            } else {
                1.0
            };
        }
        for i in 0..cols {
            let mut rho_p = 1.0f64;
            for j in i..cols {
                let v = (f64::from(sigma[i]) * f64::from(sigma[j]) * rho_p) as f32;
                h[i * cols + j] = v;
                h[j * cols + i] = v;
                rho_p *= 0.55;
                if rho_p < 1e-8 {
                    break;
                }
            }
        }
        for m in 0..8u64 {
            let mode: Vec<f32> = (0..cols)
                .map(|c| {
                    let z = splitmix64(seed ^ (m << 16) ^ (c as u64));
                    let f = ((z >> 40) as f32 / ((1u32 << 24) as f32)) - 0.5;
                    f * 0.6 * sigma[c]
                })
                .collect();
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += mode[i] * mode[j];
                }
            }
        }
        h
    }

    #[test]
    fn block_hadamard_gauge_is_exact_orthogonal_and_absorbs_into_router_and_mlp() {
        let d_model = 256usize;
        let q_in = BlockHadamardGauge::try_new(
            d_model,
            HADAMARD_BLOCK_128,
            HadamardSignMode::DeterministicRademacher,
            0x1234_5678,
        )
        .expect("valid Q_in");

        let mut x: Vec<f64> = (0..d_model)
            .map(|i| ((i as f64) * 0.173).sin() * 3.1 - 0.4)
            .collect();
        let x_orig = x.clone();
        q_in.apply_vec_in_place_f64(&mut x).expect("forward Q");
        q_in.apply_vec_transpose_in_place_f64(&mut x)
            .expect("inverse Q^T");
        for (i, (&a, &b)) in x_orig.iter().zip(x.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-14,
                "Hadamard roundtrip error at {i}: {a} vs {b}"
            );
        }

        // Verify exact router logit absorption: `(W_router Q_in^T)(Q_in x) == W_router x`.
        let n_exp = 16usize;
        let w_router: Vec<f32> = (0..n_exp * d_model)
            .map(|i| ((i as f32) * 0.071).cos() * 0.5)
            .collect();
        let x_f32: Vec<f32> = x_orig.iter().map(|&v| v as f32).collect();
        let w_router_rot = q_in.apply_rows_f32(&w_router, n_exp).expect("router Q");
        let x_rot = q_in.apply_rows_f32(&x_f32, 1).expect("x Q");

        for e in 0..n_exp {
            let ref_logit: f64 = (0..d_model)
                .map(|c| f64::from(w_router[e * d_model + c]) * f64::from(x_f32[c]))
                .sum();
            let rot_logit: f64 = (0..d_model)
                .map(|c| f64::from(w_router_rot[e * d_model + c]) * f64::from(x_rot[c]))
                .sum();
            assert!(
                (ref_logit - rot_logit).abs() < 1e-5,
                "router logit mismatch on expert {e}: {ref_logit} vs {rot_logit}"
            );
        }
    }

    #[test]
    fn swiglu_monomial_gauge_is_functionally_lossless_to_fp64_machine_precision() {
        let d_model = 64usize;
        let d_ff = 48usize;
        let w_gate: Vec<f64> = (0..d_ff * d_model)
            .map(|i| ((i as f64) * 0.13 + 0.2).sin() * 0.4)
            .collect();
        let w_up: Vec<f64> = (0..d_ff * d_model)
            .map(|i| ((i as f64) * 0.29 - 0.7).cos() * 0.5)
            .collect();
        let w_down: Vec<f64> = (0..d_model * d_ff)
            .map(|i| ((i as f64) * 0.19 + 1.1).sin() * 0.3)
            .collect();
        let orig = SwigluExpertWeights::try_new(d_model, d_ff, w_gate, w_up, w_down)
            .expect("valid SwiGLU");

        let perm: Vec<usize> = (0..d_ff).map(|i| (i * 11 + 7) % d_ff).collect();
        let signs: Vec<i8> = (0..d_ff)
            .map(|i| if i.is_multiple_of(3) { -1 } else { 1 })
            .collect();
        let shifts: Vec<i8> = (0..d_ff).map(|i| ((i % 7) as i8) - 3).collect();
        let gauge = SwigluMonomialGauge::try_new(perm, signs, shifts).expect("valid gauge");
        let gauged = gauge.apply_f64(&orig).expect("gauged SwiGLU");

        let x: Vec<f64> = (0..4 * d_model)
            .map(|i| ((i as f64) * 0.37).cos() * 1.2)
            .collect();
        let y_ref = orig.forward_f64(&x, 4).expect("ref fwd");
        let y_gauged = gauged.forward_f64(&x, 4).expect("gauged fwd");
        for (idx, (&a, &b)) in y_ref.iter().zip(y_gauged.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-14,
                "SwiGLU monomial gauge error at {idx}: {} (|diff| = {:e})",
                a,
                (a - b).abs()
            );
        }
    }

    #[test]
    fn hungarian_rebasin_solves_unaligned_expert_delta_and_matches_bruteforce() {
        // 1. Verify exact Jonker-Volgenant Hungarian solver against all 6! = 720 permutations.
        let n = 6usize;
        let cost: Vec<f64> = (0..n * n)
            .map(|i| ((i as f64) * 1.618).sin() * 10.0 + 15.0)
            .collect();
        let perm = solve_linear_assignment_min_cost(&cost, n).expect("hungarian");
        let opt_val: f64 = (0..n).map(|i| cost[i * n + perm[i]]).sum();

        fn check_perms(idx: usize, cur: &mut [usize; 6], cost: &[f64], opt_val: f64) {
            if idx == 6 {
                let s: f64 = (0..6).map(|i| cost[i * 6 + cur[i]]).sum();
                assert!(
                    opt_val <= s + 1e-11,
                    "Hungarian suboptimal: {opt_val} > {s}"
                );
                return;
            }
            for j in idx..6 {
                cur.swap(idx, j);
                check_perms(idx + 1, cur, cost, opt_val);
                cur.swap(idx, j);
            }
        }
        let mut p0 = [0, 1, 2, 3, 4, 5];
        check_perms(0, &mut p0, &cost, opt_val);

        // 2. Verify Git Re-Basin recovers hidden neuron permutations + dyadic scales across SwiGLU experts!
        let d_model = 128usize;
        let d_ff = 64usize;
        let base_gate: Vec<f32> = (0..d_ff * d_model)
            .map(|i| ((i as f32) * 0.11).sin() * 0.3)
            .collect();
        let base_up: Vec<f32> = (0..d_ff * d_model)
            .map(|i| ((i as f32) * 0.17 + 0.5).cos() * 0.3)
            .collect();
        let base_down: Vec<f32> = (0..d_model * d_ff)
            .map(|i| ((i as f32) * 0.23 - 0.2).sin() * 0.3)
            .collect();
        let base_exp = SwigluExpertWeights::try_new(d_model, d_ff, base_gate, base_up, base_down)
            .expect("base");

        let mut unaligned_experts = Vec::with_capacity(8);
        for e in 0..8usize {
            // Scramble neuron order, signs, and dyadic scales + add realistic specialization residual!
            let coprime = [1usize, 3, 5, 7, 9, 11, 13, 15][e];
            let perm_e: Vec<usize> = (0..d_ff).map(|i| (i * coprime + e * 5) % d_ff).collect();
            let signs_e: Vec<i8> = (0..d_ff)
                .map(|i| if (i + e).is_multiple_of(2) { 1 } else { -1 })
                .collect();
            let shifts_e: Vec<i8> = (0..d_ff).map(|i| (((i + e) % 3) as i8) - 1).collect();
            let g_scram = SwigluMonomialGauge::try_new(perm_e, signs_e, shifts_e).expect("scram");
            let mut scrambled = g_scram.apply_f32(&base_exp).expect("apply");
            if e > 0 {
                for (idx, v) in scrambled.w_gate.iter_mut().enumerate() {
                    *v += ((idx + e * 97) as f32 * 0.31).sin() * 0.045;
                }
                for (idx, v) in scrambled.w_up.iter_mut().enumerate() {
                    *v += ((idx + e * 53) as f32 * 0.27).cos() * 0.045;
                }
                for (idx, v) in scrambled.w_down.iter_mut().enumerate() {
                    *v += ((idx + e * 71) as f32 * 0.19).sin() * 0.045;
                }
            }
            unaligned_experts.push(scrambled);
        }

        let res = rebasin_align_swiglu_experts(&unaligned_experts, 1, 3, 2).expect("rebasin");
        assert!(
            res.aligned_residual_frob_sq < res.unaligned_residual_frob_sq * 0.08,
            "expected >12x residual Frobenius energy drop, got {} -> {}",
            res.unaligned_residual_frob_sq,
            res.aligned_residual_frob_sq
        );

        // Verify functional exactness of every aligned expert!
        let x_test: Vec<f32> = (0..2 * d_model).map(|i| (i as f32 * 0.13).sin()).collect();
        for (orig_e, al_e) in unaligned_experts.iter().zip(res.aligned_experts.iter()) {
            let y0 = orig_e.forward_f32(&x_test, 2).expect("y0");
            let y1 = al_e.forward_f32(&x_test, 2).expect("y1");
            let sqnr = compute_sqnr_db(&y0, &y1);
            assert!(
                sqnr > 125.0,
                "expected lossless SwiGLU forward, got {sqnr:.2} dB"
            );
        }
    }

    #[test]
    fn vr_e8_tensor_roundtrips_bit_exact_and_compresses_concentrated_shells() {
        let rows = 128usize;
        let cols = 512usize;
        let mut weights = vec![0.0f32; rows * cols];
        for (i, slot) in weights.iter_mut().enumerate() {
            let z = splitmix64(0xCAFE_BABE ^ (i as u64));
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            // Laplacian-like concentrated cross-expert residual distribution.
            let sign = if (z & 1) == 0 { 1.0 } else { -1.0 };
            *slot = sign * (-0.08 * (u.max(1e-6)).ln());
        }
        let h = build_test_hessian(cols, 0x7777);
        let fac = PrecomputedHessian::try_new(&h, cols, 1e-2).expect("hessian");
        let q_e8 =
            quantize_ec_e8_nvfp4_ldlq(&weights, rows, cols, Some(&fac), 0.28, 5).expect("ec e8");

        let vr = VrE8Tensor::encode(&q_e8, 512).expect("vr encode");
        let dec = vr.decode().expect("vr decode");
        assert_eq!(q_e8, dec, "VrE8Tensor roundtrip must be 100.000% bit-exact");

        let bpw = vr.bits_per_weight_shared_codebook();
        assert!(
            bpw < 1.38,
            "expected VR-E8-NVFP4 residual bitrate < 1.38 bpw, got {bpw:.4}"
        );
        let hist = compute_e8_shell_histogram(std::slice::from_ref(&q_e8));
        assert!(
            hist.shell_012_fraction() > 0.80,
            "expected >80% concentration in Shells 0..=2, got {:.2}%",
            hist.shell_012_fraction() * 100.0
        );
    }

    #[test]
    fn profile_a_glm53_and_profile_b_dsv41_end_to_end_layers_and_linear_space_gemm() {
        let rows = 128usize;
        let cols = 256usize;
        let num_experts = 16usize;
        let h = build_test_hessian(cols, 0x9999);

        let base_w: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let c = i % cols;
                let outlier = if c.is_multiple_of(32) { 4.0 } else { 1.0 };
                let z = splitmix64(0x1111_2222 ^ (i as u64));
                let g = (((z >> 40) as f32) / ((1u32 << 24) as f32)) - 0.5;
                g * 0.5 * outlier
            })
            .collect();

        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut w = base_w.clone();
            if e > 0 {
                for (i, slot) in w.iter_mut().enumerate() {
                    let z = splitmix64(0x3333_4444 ^ ((e as u64) << 20) ^ (i as u64));
                    let g = (((z >> 40) as f32) / ((1u32 << 24) as f32)) - 0.5;
                    *slot += g * 0.14;
                }
            }
            experts.push(w);
        }
        let exp_refs: Vec<&[f32]> = experts.iter().map(Vec::as_slice).collect();

        // Profile A: GLM-5.3-Flash (`-40%` True 4-Bit + EoRA r=16)
        let glm_layer = Glm53ZeroPruneLayer::encode(
            &exp_refs,
            rows,
            cols,
            Some(&h),
            &Glm53ZeroPruneConfig {
                num_clusters: 1,
                residual_lambda_rate: 0.150,
                eora_rank: Some(16),
                tile_k: 256,
                ..Glm53ZeroPruneConfig::default()
            },
        )
        .expect("glm53 layer");

        let dense_ref =
            quantize_dense_nvfp4_reference(&experts[1], rows, cols, Some(&h)).expect("dense ref");
        let dense_m = evaluate_quant_metrics(
            &experts[1],
            &dense_ref.dequantize_f32(),
            rows,
            cols,
            Some(&h),
            4.50,
        );
        let glm_w1 = glm_layer.reconstruct_expert_f32(1).expect("recon glm");
        let glm_bpw = glm_layer.glm53_geometry_bits_per_weight();
        let glm_m = evaluate_quant_metrics(&experts[1], &glm_w1, rows, cols, Some(&h), glm_bpw);

        assert!(
            glm_m.hessian_sqnr_db >= 21.5 && glm_m.hessian_sqnr_db >= dense_m.hessian_sqnr_db,
            "Profile A H-SQNR {:.2} dB should beat dense NVFP4 {:.2} dB and >= 21.5 dB",
            glm_m.hessian_sqnr_db,
            dense_m.hessian_sqnr_db
        );
        let glm_budget = Spark1FlagshipBudget::for_glm53_flash(glm_bpw);
        assert!(
            glm_budget.fits_1_spark && glm_budget.total_resident_gib <= 110.0,
            "GLM-5.3-Flash should fit 1x Spark: {:.2} GiB ({:.3} bpw)",
            glm_budget.total_resident_gib,
            glm_bpw
        );

        // Sample held-out activations `x_in` from the true calibration distribution `N(0, H)` (`z @ C^T`).
        let fac_cal = PrecomputedHessian::try_new(&h, cols, 1e-4).expect("cal chol");
        let c_chol = fac_cal.c_chol();
        let mut x_in = vec![0.0f32; 8 * cols];
        for tok in 0..8 {
            let z_vec: Vec<f64> = (0..cols)
                .map(|c| {
                    let z = splitmix64(0xABCD_EF01 ^ ((tok as u64) << 16) ^ (c as u64));
                    (((z >> 40) as f64) / ((1u32 << 24) as f64)) - 0.5
                })
                .collect();
            for i in 0..cols {
                let mut s = 0.0f64;
                for j in 0..=i {
                    s += c_chol[i * cols + j] * z_vec[j];
                }
                x_in[tok * cols + i] = s as f32;
            }
        }
        let y_lin_a = glm_layer
            .linear_space_forward_f32(1, &x_in, 8)
            .expect("lin fwd A");
        let mut y_true_a = vec![0.0f32; 8 * rows];
        for tok in 0..8 {
            for r in 0..rows {
                y_true_a[tok * rows + r] = (0..cols)
                    .map(|c| x_in[tok * cols + c] * experts[1][r * cols + c])
                    .sum();
            }
        }
        let sqnr_fwd_a = compute_sqnr_db(&y_true_a, &y_lin_a);
        assert!(
            sqnr_fwd_a > 18.0,
            "Profile A W4A4 linear-space forward SQNR vs FP32: {sqnr_fwd_a:.2} dB"
        );
        // Verify W4A16 weight reconstruction forward SQNR >= 21.5 dB on held-out calibration tokens!
        let mut y_w4a16_a = vec![0.0f32; 8 * rows];
        for tok in 0..8 {
            for r in 0..rows {
                y_w4a16_a[tok * rows + r] = (0..cols)
                    .map(|c| x_in[tok * cols + c] * glm_w1[r * cols + c])
                    .sum();
            }
        }
        assert!(
            compute_sqnr_db(&y_true_a, &y_w4a16_a) >= 21.5,
            "Profile A W4A16 held-out SQNR too low: {:.2} dB",
            compute_sqnr_db(&y_true_a, &y_w4a16_a)
        );

        // Profile B: DeepSeek-V4.1-Flash (`~1.52-1.62 bpw` Variable-Rate E8-NVFP4)
        let dsv_layer = Dsv41ZeroPruneLayer::encode(
            &exp_refs,
            rows,
            cols,
            Some(&h),
            &Dsv41ZeroPruneConfig {
                num_clusters: 1,
                residual_lambda_rate: 0.36,
                eora_rank: Some(16),
                tile_k: 256,
                ..Dsv41ZeroPruneConfig::default()
            },
        )
        .expect("dsv41 layer");

        let dsv_bpw = dsv_layer.dsv41_geometry_bits_per_weight();
        let dsv_budget = Spark1FlagshipBudget::for_deepseek_v41_flash(dsv_bpw);
        assert!(
            dsv_budget.fits_1_spark && dsv_budget.total_resident_gib <= 111.0,
            "DeepSeek-V4.1-Flash should fit 1x Spark: {:.2} GiB ({:.3} bpw)",
            dsv_budget.total_resident_gib,
            dsv_bpw
        );

        let y_lin_b = dsv_layer
            .linear_space_forward_f32(1, &x_in, 8)
            .expect("lin fwd B");
        let sqnr_fwd_b = compute_sqnr_db(&y_true_a, &y_lin_b);
        assert!(
            sqnr_fwd_b > 17.5,
            "Profile B W4A4 linear-space forward SQNR vs FP32: {sqnr_fwd_b:.2} dB"
        );
    }

    #[test]
    fn regression_assignment_hadamard_ldlq_and_vr_e8_validation() {
        // P0: solve_linear_assignment_min_cost terminates on extreme finite costs and rejects NaN.
        let perm =
            solve_linear_assignment_min_cost(&[-1e308, 1e308, -1e308, 1e308], 2).expect("finite");
        assert_eq!(perm.len(), 2);
        assert!(solve_linear_assignment_min_cost(&[f64::NAN], 1).is_err());

        // P1: BlockHadamardGauge::apply_cols_f32 must not overflow on finite 1e37 with block=128.
        let g = BlockHadamardGauge::try_new(128, 128, HadamardSignMode::Identity, 0).unwrap();
        let out = g.apply_cols_f32(&vec![1e37_f32; 128], 1).expect("hadamard");
        assert!(
            out.iter().all(|v| v.is_finite()),
            "out[0..4]={:?}",
            &out[..4]
        );

        // P1: quantize_ec_e8_nvfp4_ldlq must not invert block scales on [1e20;16 | 1e18;16].
        let mut w_e8 = vec![1e18_f32; 32];
        w_e8[..16].fill(1e20_f32);
        let e8m = quantize_ec_e8_nvfp4_ldlq(&w_e8, 1, 32, None, 0.0, 2).expect("ec e8");
        assert!(
            e8m.block_scales_ue4m3[0] > e8m.block_scales_ue4m3[1],
            "scales={:?}",
            e8m.block_scales_ue4m3
        );

        // P1: quantize_nvfp4_ec_hessian_ldlq handles 1e22 without zeroing and 2e38 without overflow.
        let mut w_1e22 = vec![0.0_f32; 16];
        w_1e22[0] = 1e22;
        w_1e22[1] = 5e21;
        w_1e22[2] = 3e21;
        w_1e22[3] = 2e21;
        let t_1e22 = quantize_nvfp4_ec_hessian_ldlq(&w_1e22, 1, 16, None, 0.0).expect("1e22");
        let deq = t_1e22.dequantize_f32();
        assert!(
            (deq[0] - 1e22).abs() / 1e22 < 0.15,
            "deq[0..4]={:?}",
            &deq[..4]
        );

        let t_2e38 =
            quantize_nvfp4_ec_hessian_ldlq(&[2e38_f32; 16], 1, 16, None, 0.01).expect("2e38");
        assert!(t_2e38.weight_scale_2().is_finite() && t_2e38.weight_scale_2() > 0.0);

        // P1: collect_vr_e8_frequencies rejects truncated pub-field E8Nvfp4QuantizedMatrix.
        let bad_mat = E8Nvfp4QuantizedMatrix {
            rows: 16,
            cols: 64,
            codes: vec![],
            block_scales_ue4m3: vec![],
            tensor_scale: 1.0,
        };
        let mut e8f = [0u64; E8_CODEBOOK_SIZE];
        let mut scf = [0u64; DFLOAT4_SCALE_SYMBOLS];
        assert!(matches!(
            collect_vr_e8_frequencies(&bad_mat, 64, &mut e8f, &mut scf),
            Err(FluxQuant4Error::LengthMismatch { .. })
        ));
    }
}
