// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #15: Symmetric-Group (`S_d`) Channel Permutation Co-Clustering for Block-16 Scales.
//!
//! Permutes channels `W -> W P_π` (`π ∈ S_K`) grouping channels with similar RMS/max
//! magnitudes into contiguous 16-element hardware scale blocks, minimizing intra-block
//! dynamic range without any runtime FLOPs or metadata when `P_π^T` is folded into
//! paired upstream/downstream projections.

use thiserror::Error;

/// Hardware NVFP4 / block-scale group size (`16`).
pub const DEFAULT_PERM_BLOCK_SIZE: usize = 16;

/// Errors raised by channel permutation construction or application.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ChannelPermError {
    /// Invalid matrix dimensions or block size.
    #[error("invalid channel permutation input: {0}")]
    InvalidInput(&'static str),
    /// Permutation failed bijection validation.
    #[error("invalid permutation of length {len}: {detail}")]
    InvalidBijection {
        /// Expected permutation length.
        len: usize,
        /// Reason.
        detail: String,
    },
}

/// Validated channel permutation `π ∈ S_K` with its inverse `π^{-1}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelPermutation {
    /// Forward permutation: new channel `j` takes original channel `perm[j]`.
    pub perm: Vec<usize>,
    /// Inverse permutation: original channel `c` maps to new channel `inv_perm[c]`.
    pub inv_perm: Vec<usize>,
}

impl ChannelPermutation {
    /// Validate a bijection `perm` on `0..perm.len()` and build its inverse.
    ///
    /// # Errors
    /// Returns [`ChannelPermError::InvalidBijection`] if `perm` is empty or not a bijection.
    pub fn try_new(perm: Vec<usize>) -> Result<Self, ChannelPermError> {
        let n = perm.len();
        if n == 0 {
            return Err(ChannelPermError::InvalidBijection {
                len: 0,
                detail: "empty permutation".to_string(),
            });
        }
        let mut seen = vec![false; n];
        let mut inv_perm = vec![0usize; n];
        for (new_idx, &orig_idx) in perm.iter().enumerate() {
            if orig_idx >= n {
                return Err(ChannelPermError::InvalidBijection {
                    len: n,
                    detail: format!("index {orig_idx} out of bounds"),
                });
            }
            if seen[orig_idx] {
                return Err(ChannelPermError::InvalidBijection {
                    len: n,
                    detail: format!("duplicate index {orig_idx}"),
                });
            }
            seen[orig_idx] = true;
            inv_perm[orig_idx] = new_idx;
        }
        Ok(Self { perm, inv_perm })
    }

    /// Learn a channel permutation co-clustering equal-RMS channels into contiguous `block_size` blocks.
    ///
    /// `w` is `[rows, cols]` row-major. Optional `col_importance` weights channel scores.
    ///
    /// # Errors
    /// Returns [`ChannelPermError`] if dimensions are invalid or `cols % block_size != 0`.
    pub fn fit_block_rms(
        w: &[f64],
        rows: usize,
        cols: usize,
        block_size: usize,
        col_importance: Option<&[f64]>,
    ) -> Result<Self, ChannelPermError> {
        let rc = rows
            .checked_mul(cols)
            .ok_or(ChannelPermError::InvalidInput("dimension overflow"))?;
        if rows == 0 || cols == 0 || block_size == 0 || !cols.is_multiple_of(block_size) {
            return Err(ChannelPermError::InvalidInput(
                "rows, cols, block_size must be > 0 and cols divisible by block_size",
            ));
        }
        if w.len() != rc {
            return Err(ChannelPermError::InvalidInput("w length mismatch"));
        }
        if let Some(imp) = col_importance
            && imp.len() != cols
        {
            return Err(ChannelPermError::InvalidInput(
                "col_importance length mismatch",
            ));
        }

        let mut scores = Vec::with_capacity(cols);
        for c in 0..cols {
            let mut sum_sq = 0.0_f64;
            for r in 0..rows {
                let v = w[r * cols + c];
                sum_sq += v * v;
            }
            let rms = (sum_sq / (rows as f64)).sqrt();
            let imp = col_importance.map_or(1.0, |v| v[c].abs().max(1e-12));
            scores.push((rms * imp, c));
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let perm = scores.into_iter().map(|(_, c)| c).collect();
        Self::try_new(perm)
    }

    /// Apply column permutation `W' = W P_π` (`W'[r, j] = W[r, perm[j]]`).
    ///
    /// # Errors
    /// Returns [`ChannelPermError::InvalidInput`] if `w.len() != rows * perm.len()`.
    pub fn permute_cols(&self, w: &[f64], rows: usize) -> Result<Vec<f64>, ChannelPermError> {
        let cols = self.perm.len();
        let rc = rows
            .checked_mul(cols)
            .ok_or(ChannelPermError::InvalidInput("dimension overflow"))?;
        if rows == 0 || w.len() != rc {
            return Err(ChannelPermError::InvalidInput(
                "permute_cols shape mismatch",
            ));
        }
        let mut out = vec![0.0_f64; rc];
        for r in 0..rows {
            let src = &w[r * cols..(r + 1) * cols];
            let dst = &mut out[r * cols..(r + 1) * cols];
            for (j, &orig_c) in self.perm.iter().enumerate() {
                dst[j] = src[orig_c];
            }
        }
        Ok(out)
    }

    /// Apply inverse column permutation `W_orig = W' P_π^T` (`W_orig[r, orig] = W'[r, inv_perm[orig]]`).
    ///
    /// # Errors
    /// Returns [`ChannelPermError::InvalidInput`] if `w_perm.len() != rows * perm.len()`.
    pub fn unpermute_cols(
        &self,
        w_perm: &[f64],
        rows: usize,
    ) -> Result<Vec<f64>, ChannelPermError> {
        let cols = self.perm.len();
        let rc = rows
            .checked_mul(cols)
            .ok_or(ChannelPermError::InvalidInput("dimension overflow"))?;
        if rows == 0 || w_perm.len() != rc {
            return Err(ChannelPermError::InvalidInput(
                "unpermute_cols shape mismatch",
            ));
        }
        let mut out = vec![0.0_f64; rc];
        for r in 0..rows {
            let src = &w_perm[r * cols..(r + 1) * cols];
            let dst = &mut out[r * cols..(r + 1) * cols];
            for (orig_c, &new_j) in self.inv_perm.iter().enumerate() {
                dst[orig_c] = src[new_j];
            }
        }
        Ok(out)
    }

    /// Permute rows of a paired upstream/downstream matrix (`Y'[j, :] = Y[perm[j], :]`).
    ///
    /// # Errors
    /// Returns [`ChannelPermError::InvalidInput`] if `mat.len() != perm.len() * inner_cols`.
    pub fn permute_rows(
        &self,
        mat: &[f64],
        inner_cols: usize,
    ) -> Result<Vec<f64>, ChannelPermError> {
        let rows = self.perm.len();
        let rc = rows
            .checked_mul(inner_cols)
            .ok_or(ChannelPermError::InvalidInput("dimension overflow"))?;
        if inner_cols == 0 || mat.len() != rc {
            return Err(ChannelPermError::InvalidInput(
                "permute_rows shape mismatch",
            ));
        }
        let mut out = vec![0.0_f64; rc];
        for (new_r, &orig_r) in self.perm.iter().enumerate() {
            out[new_r * inner_cols..(new_r + 1) * inner_cols]
                .copy_from_slice(&mat[orig_r * inner_cols..(orig_r + 1) * inner_cols]);
        }
        Ok(out)
    }
}

/// Mean intra-block `max(|blk|) / rms(blk)` crest ratio across `[rows, cols]` blocks of `block_size`.
#[must_use]
pub fn mean_block_crest_ratio(w: &[f64], rows: usize, cols: usize, block_size: usize) -> f64 {
    if rows == 0
        || cols == 0
        || block_size == 0
        || !cols.is_multiple_of(block_size)
        || rows.checked_mul(cols) != Some(w.len())
    {
        return 1.0;
    }
    let blocks_per_row = cols / block_size;
    let mut sum_ratio = 0.0_f64;
    let mut count = 0usize;
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let blk = &w[r * cols + b * block_size..r * cols + (b + 1) * block_size];
            let amax = blk.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            if amax > 1e-15 && amax.is_finite() {
                let rms_norm = (blk.iter().map(|&v| (v / amax).powi(2)).sum::<f64>()
                    / (block_size as f64))
                    .sqrt();
                if rms_norm > 0.0 {
                    sum_ratio += 1.0 / rms_norm;
                    count += 1;
                }
            }
        }
    }
    if count == 0 {
        1.0
    } else {
        sum_ratio / (count as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SplitMix64, matvec_f64};
    use crate::swiglu_gauge::Nvfp4Tensor;

    #[test]
    fn channel_permutation_reduces_block16_crest_ratio_and_nvfp4_mse() {
        let mut rng = SplitMix64::new(0x5D_0015);
        let rows = 32;
        let cols = 256;

        // Interleaved multi-scale channels: 12.5% (32 cols) at scale 3.0, 87.5% (224 cols) at scale 0.18.
        let mut w = vec![0.0_f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let amp = if c % 8 == 0 { 3.0 } else { 0.18 };
                let sgn = if rng.next_unit_f64() < 0.5 { -1.0 } else { 1.0 };
                let mag = 0.7 + 0.3 * rng.next_unit_f64();
                w[r * cols + c] = amp * sgn * mag;
            }
        }

        let perm = ChannelPermutation::fit_block_rms(&w, rows, cols, 16, None).unwrap();
        let w_perm = perm.permute_cols(&w, rows).unwrap();

        // Bijection & exact functional equivalence check.
        let x: Vec<f64> = (0..cols).map(|_| rng.next_normal_f64()).collect();
        let x_perm: Vec<f64> = perm.perm.iter().map(|&idx| x[idx]).collect();
        let y_orig = matvec_f64(&w, &x, rows, cols);
        let y_perm = matvec_f64(&w_perm, &x_perm, rows, cols);
        for (a, b) in y_orig.iter().zip(y_perm.iter()) {
            assert!((a - b).abs() < 1e-10);
        }

        let crest_before = mean_block_crest_ratio(&w, rows, cols, 16);
        let crest_after = mean_block_crest_ratio(&w_perm, rows, cols, 16);
        assert!(
            crest_after < crest_before,
            "crest_after={crest_after} must be < crest_before={crest_before}"
        );

        // NVFP4 block-16 quantization MSE strictly drops after co-clustering.
        let w_f32: Vec<f32> = w.iter().map(|&v| v as f32).collect();
        let wp_f32: Vec<f32> = w_perm.iter().map(|&v| v as f32).collect();
        let q_before = Nvfp4Tensor::quantize_mse_optimal(&w_f32, rows, cols)
            .unwrap()
            .dequantize_f32();
        let q_after = Nvfp4Tensor::quantize_mse_optimal(&wp_f32, rows, cols)
            .unwrap()
            .dequantize_f32();
        let mse_before: f64 = w_f32
            .iter()
            .zip(q_before.iter())
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum();
        let mse_after: f64 = wp_f32
            .iter()
            .zip(q_after.iter())
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum();
        assert!(
            mse_after < mse_before,
            "NVFP4 MSE after perm ({mse_after}) must be < before ({mse_before})"
        );
    }

    #[test]
    fn regression_permute_rows_overflow_and_crest_bounds() {
        assert_eq!(mean_block_crest_ratio(&[], 1, 16, 16), 1.0);
        let p = ChannelPermutation::try_new(vec![0, 1]).unwrap();
        assert!(p.permute_rows(&[], usize::MAX / 2 + 1).is_err());
    }
}
