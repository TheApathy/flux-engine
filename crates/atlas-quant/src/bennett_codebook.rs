// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #12: Bennett-Optimal Per-Layer Empirical Lloyd–Max Codebooks.
//!
//! Fits per-layer `8`-entry (`3`-bit) or `16`-entry (`4`-bit) empirical Lloyd–Max codebooks
//! initialized via Bennett companding density `λ(x) ∝ p(x)^{1/3}` (optionally weighted by
//! K-FAC `G_out` sensitivity), and packs `[num_layers, 16]` IEEE-754 `FP16` LUTs
//! (`32 bytes/layer`) for GPU SMEM (`__shared__ __half sCodebook[16]`).

use thiserror::Error;

use crate::linalg::{f16_bits_to_f32, f32_to_f16_bits};

/// Fixed 16-entry `FP16` SMEM slot count per layer (`32 bytes/layer`).
pub const BENNETT_LUT_SLOTS: usize = 16;

/// Reference 3-bit (`8`-level) fixed `N(0, 1)` Lloyd–Max centroids.
pub const STANDARD_NORMAL_LLOYD_MAX_8: [f64; 8] = [
    -2.151_945, -1.343_909, -0.756_005, -0.245_094, 0.245_094, 0.756_005, 1.343_909, 2.151_945,
];

/// Reference 4-bit (`16`-level) fixed `N(0, 1)` Lloyd–Max centroids.
pub const STANDARD_NORMAL_LLOYD_MAX_16: [f64; 16] = [
    -2.732_598, -2.069_016, -1.618_046, -1.256_230, -0.942_343, -0.656_759, -0.388_052, -0.128_398,
    0.128_398, 0.388_052, 0.656_759, 0.942_343, 1.256_230, 1.618_046, 2.069_016, 2.732_598,
];

/// Errors raised by Bennett codebook fitting or packing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BennettError {
    /// Invalid sample buffer, bit width, or layer count.
    #[error("invalid Bennett codebook input: {0}")]
    InvalidInput(&'static str),
}

/// Fitted empirical Lloyd–Max codebook (`8` or `16` sorted centroids).
#[derive(Debug, Clone, PartialEq)]
pub struct BennettCodebook {
    /// Bit width (`3` or `4`).
    pub bits: u8,
    /// Sorted reconstruction centroids (`2^bits` entries).
    pub centroids: Vec<f64>,
    /// Weighted mean squared quantization error on the calibration samples.
    pub weighted_mse: f64,
}

impl BennettCodebook {
    /// Fit a `3`-bit (`8`-entry) or `4`-bit (`16`-entry) codebook using Bennett `p(x)^{1/3}`
    /// companding initialization followed by weighted Lloyd–Max iterations.
    ///
    /// # Errors
    /// Returns [`BennettError::InvalidInput`] if `bits` is not `3` or `4`, `samples` is empty,
    /// or `weights` length mismatches `samples`.
    pub fn fit(
        samples: &[f64],
        weights: Option<&[f64]>,
        bits: u8,
        iters: usize,
    ) -> Result<Self, BennettError> {
        if bits != 3 && bits != 4 {
            return Err(BennettError::InvalidInput("bits must be 3 or 4"));
        }
        if samples.is_empty() {
            return Err(BennettError::InvalidInput("empty sample slice"));
        }
        if let Some(w) = weights
            && w.len() != samples.len()
        {
            return Err(BennettError::InvalidInput("weights length mismatch"));
        }

        let k = 1usize << bits;
        let mut sorted: Vec<(f64, f64)> = match weights {
            Some(w) => samples
                .iter()
                .zip(w.iter())
                .filter(|&(&x, &wi)| x.is_finite() && wi.is_finite() && wi > 0.0)
                .map(|(&x, &wi)| (x, wi))
                .collect(),
            None => samples
                .iter()
                .filter(|&&x| x.is_finite())
                .map(|&x| (x, 1.0))
                .collect(),
        };
        if sorted.is_empty() {
            return Err(BennettError::InvalidInput(
                "no finite positive-weight samples",
            ));
        }
        // Normalize weights by max_weight so histogram/Lloyd-Max accumulations cannot overflow.
        let max_w = sorted.iter().fold(0.0_f64, |m, &(_, w)| m.max(w));
        if max_w <= 0.0 || !max_w.is_finite() {
            return Err(BennettError::InvalidInput(
                "no finite positive-weight samples",
            ));
        }
        for (_, w) in &mut sorted {
            *w /= max_w;
        }
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

        let xmin = sorted[0].0;
        let xmax = sorted[sorted.len() - 1].0;
        let x_scale = xmin.abs().max(xmax.abs()).max(1.0);
        // Bennett initialization: build empirical histogram (128 bins), raise density to 1/3 power,
        // and place initial centroids at equal quantiles of integral p(x)^{1/3} dx.
        const BINS: usize = 128;
        let bin_w = xmax / (BINS as f64) - xmin / (BINS as f64);
        if bin_w <= 1e-15 / (BINS as f64) || !bin_w.is_finite() {
            return Ok(Self {
                bits,
                centroids: vec![xmin; k],
                weighted_mse: 0.0,
            });
        }

        let mut hist = [0.0_f64; BINS];
        for &(x, w) in &sorted {
            let b_f = x / bin_w - xmin / bin_w;
            let b = if b_f.is_finite() && b_f >= 0.0 {
                (b_f as usize).min(BINS - 1)
            } else {
                0
            };
            hist[b] += w;
        }
        let mut comp_cdf = [0.0_f64; BINS + 1];
        for b in 0..BINS {
            comp_cdf[b + 1] = comp_cdf[b] + hist[b].cbrt();
        }
        let total_comp = comp_cdf[BINS].max(1e-30);
        let mut centroids = Vec::with_capacity(k);
        for i in 0..k {
            let target = (i as f64 + 0.5) / (k as f64) * total_comp;
            let bin = comp_cdf
                .partition_point(|&c| c < target)
                .saturating_sub(1)
                .min(BINS - 1);
            let frac = (target - comp_cdf[bin]) / (comp_cdf[bin + 1] - comp_cdf[bin]).max(1e-30);
            let t = (bin as f64 + frac.clamp(0.0, 1.0)) / (BINS as f64);
            centroids.push(xmin * (1.0 - t) + xmax * t);
        }

        // Weighted Lloyd-Max iterations on sorted samples.
        for _ in 0..iters {
            let mut sum_wx = vec![0.0_f64; k];
            let mut sum_w = vec![0.0_f64; k];
            let mut c_idx = 0usize;

            for &(x, w) in &sorted {
                while c_idx + 1 < k {
                    let mid = 0.5 * centroids[c_idx] + 0.5 * centroids[c_idx + 1];
                    if x > mid {
                        c_idx += 1;
                    } else {
                        break;
                    }
                }
                sum_wx[c_idx] += w * (x / x_scale);
                sum_w[c_idx] += w;
            }

            let mut max_shift = 0.0_f64;
            for i in 0..k {
                if sum_w[i] > 0.0 {
                    let next_c = (sum_wx[i] / sum_w[i]) * x_scale;
                    if next_c.is_finite() {
                        max_shift = max_shift.max((next_c - centroids[i]).abs());
                        centroids[i] = next_c;
                    }
                }
            }
            if max_shift <= 1e-12 {
                break;
            }
        }

        let weighted_mse = self_mse(&sorted, &centroids);
        Ok(Self {
            bits,
            centroids,
            weighted_mse,
        })
    }

    /// Quantize `vals` using nearest centroid lookup and return `(indices, reconstructed)`.
    #[must_use]
    pub fn quantize(&self, vals: &[f64]) -> (Vec<u8>, Vec<f64>) {
        let mut idxs = Vec::with_capacity(vals.len());
        let mut recon = Vec::with_capacity(vals.len());
        for &v in vals {
            let mut best_i = 0usize;
            let mut best_d = f64::INFINITY;
            for (i, &c) in self.centroids.iter().enumerate() {
                let d = (v - c).abs();
                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            idxs.push(best_i as u8);
            recon.push(self.centroids[best_i]);
        }
        (idxs, recon)
    }

    /// Pack into a `[16]` IEEE-754 FP16 slot array (zero-padded for 3-bit).
    #[must_use]
    pub fn to_fp16_slots(&self) -> [u16; BENNETT_LUT_SLOTS] {
        let mut slots = [0u16; BENNETT_LUT_SLOTS];
        for (i, &c) in self.centroids.iter().take(BENNETT_LUT_SLOTS).enumerate() {
            slots[i] = f32_to_f16_bits(c as f32);
        }
        slots
    }
}

/// Pack per-layer Bennett codebooks into `[num_layers, 16]` FP16 bytes (`32 bytes/layer`).
#[must_use]
pub fn pack_per_layer_fp16_luts(codebooks: &[BennettCodebook]) -> Vec<u16> {
    let mut out = Vec::with_capacity(codebooks.len() * BENNETT_LUT_SLOTS);
    for cb in codebooks {
        out.extend_from_slice(&cb.to_fp16_slots());
    }
    out
}

/// Unpack one 16-entry FP16 LUT layer row back to `f64` centroids.
#[must_use]
pub fn unpack_fp16_lut_row(slots: &[u16; BENNETT_LUT_SLOTS], bits: u8) -> Vec<f64> {
    let n = 1usize
        .checked_shl(u32::from(bits))
        .map_or(BENNETT_LUT_SLOTS, |v| v.min(BENNETT_LUT_SLOTS));
    slots[..n]
        .iter()
        .map(|&b| f64::from(f16_bits_to_f32(b)))
        .collect()
}

fn self_mse(sorted: &[(f64, f64)], centroids: &[f64]) -> f64 {
    let k = centroids.len();
    let mut c_idx = 0usize;
    let mut err = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for &(x, w) in sorted {
        while c_idx + 1 < k {
            let mid = 0.5 * centroids[c_idx] + 0.5 * centroids[c_idx + 1];
            if x > mid {
                c_idx += 1;
            } else {
                break;
            }
        }
        let d = x - centroids[c_idx];
        err += w * d * d;
        w_sum += w;
    }
    if w_sum > 0.0 { err / w_sum } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice_d4_e8::sqnr_db;
    use crate::linalg::SplitMix64;

    #[test]
    fn bennett_lloyd_max_beats_fixed_gaussian_lloyd_max_and_packs_fp16() {
        let mut rng = SplitMix64::new(0xBE44_E712);
        // Heavy-tailed / bimodal mixture typical of post-Hadamard or residual weights.
        let samples: Vec<f64> = (0..4096)
            .map(|i| {
                let u = rng.next_normal_f64();
                if i % 5 == 0 { u * 2.5 } else { u * 0.35 }
            })
            .collect();
        // Normalize sample std to 1.0 for fair comparison with N(0,1) Lloyd-Max.
        let var = samples.iter().map(|&v| v * v).sum::<f64>() / (samples.len() as f64);
        let std = var.sqrt();
        let norm_samples: Vec<f64> = samples.iter().map(|&v| v / std).collect();

        let cb3 = BennettCodebook::fit(&norm_samples, None, 3, 40).unwrap();
        let cb4 = BennettCodebook::fit(&norm_samples, None, 4, 40).unwrap();

        let (_, recon3) = cb3.quantize(&norm_samples);
        let (_, recon4) = cb4.quantize(&norm_samples);

        let fixed3_cb = BennettCodebook {
            bits: 3,
            centroids: STANDARD_NORMAL_LLOYD_MAX_8.to_vec(),
            weighted_mse: 0.0,
        };
        let fixed4_cb = BennettCodebook {
            bits: 4,
            centroids: STANDARD_NORMAL_LLOYD_MAX_16.to_vec(),
            weighted_mse: 0.0,
        };
        let (_, fixed3) = fixed3_cb.quantize(&norm_samples);
        let (_, fixed4) = fixed4_cb.quantize(&norm_samples);

        assert!(sqnr_db(&norm_samples, &recon3) > sqnr_db(&norm_samples, &fixed3));
        assert!(sqnr_db(&norm_samples, &recon4) > sqnr_db(&norm_samples, &fixed4));

        // Check [num_layers, 16] FP16 packing (32 bytes/layer) and 3-bit zero-padding.
        let packed = pack_per_layer_fp16_luts(&[cb3.clone(), cb4.clone()]);
        assert_eq!(packed.len(), 32);
        assert!(packed[8..16].iter().all(|&b| b == 0));
        let row0: [u16; 16] = packed[0..16].try_into().unwrap();
        let unpacked3 = unpack_fp16_lut_row(&row0, 3);
        for (a, b) in cb3.centroids.iter().zip(unpacked3.iter()) {
            assert!((a - b).abs() < 2e-3);
        }
    }

    #[test]
    fn bennett_fit_extreme_range_and_unpack_large_bits_stay_finite_and_safe() {
        let cb = BennettCodebook::fit(&[-1.0e308, 1.0e308], None, 3, 10).unwrap();
        assert_eq!(cb.centroids.len(), 8);
        assert!(
            cb.centroids.iter().all(|c| c.is_finite()),
            "centroids must remain finite on [-1e308, 1e308]: {:?}",
            cb.centroids
        );
        assert!(cb.centroids.windows(2).all(|w| w[0] <= w[1]));

        let slots = [0u16; BENNETT_LUT_SLOTS];
        assert_eq!(unpack_fp16_lut_row(&slots, 64).len(), BENNETT_LUT_SLOTS);
        assert_eq!(
            unpack_fp16_lut_row(&slots, u8::MAX).len(),
            BENNETT_LUT_SLOTS
        );

        let cb_w = BennettCodebook::fit(&[0.0, 0.0, 1.0], Some(&[1e308, 1e308, 1.0]), 3, 10)
            .expect("weight overflow normalized");
        assert!(
            cb_w.centroids.iter().all(|c| c.is_finite()),
            "centroids={:?}",
            cb_w.centroids
        );
    }
}
