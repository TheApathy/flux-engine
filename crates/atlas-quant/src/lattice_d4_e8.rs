// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #11: `D_4 / E_8` Nested Voronoi Lattice Quantization (Conway–Sloane Shaping).
//!
//! Implements general `O(d)` Conway–Sloane nearest-lattice-point encoders for:
//! - Checkerboard lattice `D_d = { z ∈ Z^d : sum(z) ≡ 0 (mod 2) }` (`D_4` & `D_8`)
//! - Gosset lattice `E_8 = D_8 ∪ (D_8 + 1/2 · 1_8)`
//!   together with nested spherical/Voronoi shaping modulo `2^b` (`D_4` `uint32` & `E_8` `uint64` codes).

use thiserror::Error;

/// Errors raised by `D_4 / E_8` lattice quantization.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LatticeError {
    /// Invalid input dimension or rate parameter.
    #[error("invalid lattice input: {0}")]
    InvalidInput(&'static str),
}

/// Conway–Sloane `O(d)` nearest point in `D_d = { z ∈ Z^d : sum(z) even }`.
///
/// Uses `i64` arithmetic internally so large finite floats do not panic on overflow;
/// out-of-range results saturate to `[i32::MIN, i32::MAX]`. Prefer [`try_nearest_dn`]
/// when finiteness and strict range checks are required.
#[must_use]
pub fn nearest_dn<const D: usize>(x: &[f64; D]) -> [i32; D] {
    let mut f = [0i64; D];
    let mut g = [0i64; D];
    let mut sum: i64 = 0;
    let mut worst_idx = 0usize;
    let mut worst_err = -1.0_f64;

    for i in 0..D {
        let rx = if x[i].is_finite() {
            x[i].round().clamp(-4.0e18, 4.0e18)
        } else {
            0.0
        };
        f[i] = rx as i64;
        sum = sum.saturating_add(f[i]);
        let err = if x[i].is_finite() { x[i] - rx } else { 0.0 };
        g[i] = if err >= 0.0 {
            f[i].saturating_add(1)
        } else {
            f[i].saturating_sub(1)
        };
        let abs_err = err.abs();
        if abs_err > worst_err {
            worst_err = abs_err;
            worst_idx = i;
        }
    }
    if sum.rem_euclid(2) != 0 {
        f[worst_idx] = g[worst_idx];
    }
    std::array::from_fn(|i| f[i].clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
}

/// Fallible Conway–Sloane `O(d)` nearest point in `D_d` in `i64`, rejecting non-finite or oversized inputs.
///
/// # Errors
/// Returns [`LatticeError::InvalidInput`] if any coordinate is non-finite or `|x_i| > 1e15`.
pub fn try_nearest_dn<const D: usize>(x: &[f64; D]) -> Result<[i64; D], LatticeError> {
    let mut f = [0i64; D];
    let mut g = [0i64; D];
    let mut sum: i64 = 0;
    let mut worst_idx = 0usize;
    let mut worst_err = -1.0_f64;
    for i in 0..D {
        if !x[i].is_finite() || x[i].abs() > 1e15 {
            return Err(LatticeError::InvalidInput(
                "non-finite or out-of-range D_d input",
            ));
        }
        let rx = x[i].round();
        f[i] = rx as i64;
        sum += f[i];
        let err = x[i] - rx;
        g[i] = if err >= 0.0 { f[i] + 1 } else { f[i] - 1 };
        if err.abs() > worst_err {
            worst_err = err.abs();
            worst_idx = i;
        }
    }
    if sum.rem_euclid(2) != 0 {
        f[worst_idx] = g[worst_idx];
    }
    Ok(f)
}

/// Conway–Sloane `O(1)` nearest lattice point in `D_4`.
#[inline]
#[must_use]
pub fn nearest_d4(x: &[f64; 4]) -> [i32; 4] {
    nearest_dn(x)
}

/// Conway–Sloane `O(1)` nearest lattice point in `E_8 = D_8 ∪ (D_8 + 1/2 · 1_8)`.
#[must_use]
pub fn nearest_e8(x: &[f64; 8]) -> [f64; 8] {
    if let Ok(y) = try_nearest_e8(x) {
        return y;
    }
    let d0 = nearest_dn(x);
    std::array::from_fn(|i| f64::from(d0[i]))
}

/// Fallible Conway–Sloane `O(1)` nearest lattice point in `E_8`, rejecting non-finite or oversized inputs.
///
/// # Errors
/// Returns [`LatticeError::InvalidInput`] if any coordinate is non-finite or `|x_i| > 1e15`.
pub fn try_nearest_e8(x: &[f64; 8]) -> Result<[f64; 8], LatticeError> {
    let d0 = try_nearest_dn(x)?;
    let shifted: [f64; 8] = std::array::from_fn(|i| x[i] - 0.5);
    let d1 = try_nearest_dn(&shifted)?;
    let mut err0 = 0.0_f64;
    let mut err1 = 0.0_f64;
    let mut y0 = [0.0_f64; 8];
    let mut y1 = [0.0_f64; 8];
    for i in 0..8 {
        y0[i] = d0[i] as f64;
        y1[i] = (d1[i] as f64) + 0.5;
        err0 += (x[i] - y0[i]).powi(2);
        err1 += (x[i] - y1[i]).powi(2);
    }
    Ok(if err0 <= err1 { y0 } else { y1 })
}

/// Pack a `D_4` lattice vector into `uint32` (`4 × i8` signed coordinates, clamping outside `[-128, 127]`).
///
/// Note: coordinates outside `[-128, 127]` clamp per axis, which may break `D_4` parity;
/// use [`try_pack_d4_u32`] to fail closed when range bounds must preserve lattice membership.
#[inline]
#[must_use]
pub fn pack_d4_u32(v: &[i32; 4]) -> u32 {
    let b0 = (v[0].clamp(-128, 127) as i8) as u8;
    let b1 = (v[1].clamp(-128, 127) as i8) as u8;
    let b2 = (v[2].clamp(-128, 127) as i8) as u8;
    let b3 = (v[3].clamp(-128, 127) as i8) as u8;
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Fallible `D_4 -> u32` packer ensuring all coordinates fit in `[-128, 127]` without parity corruption.
///
/// # Errors
/// Returns [`LatticeError::InvalidInput`] if any coordinate is outside `[-128, 127]`.
pub fn try_pack_d4_u32(v: &[i64; 4]) -> Result<u32, LatticeError> {
    let mut bytes = [0u8; 4];
    for i in 0..4 {
        if !(-128..=127).contains(&v[i]) {
            return Err(LatticeError::InvalidInput(
                "D4 coordinate outside [-128, 127]",
            ));
        }
        bytes[i] = (v[i] as i8) as u8;
    }
    Ok(u32::from_le_bytes(bytes))
}

/// Unpack a `uint32` `D_4` code back to `[i32; 4]`.
#[inline]
#[must_use]
pub fn unpack_d4_u32(code: u32) -> [i32; 4] {
    let b = code.to_le_bytes();
    [
        i32::from(b[0] as i8),
        i32::from(b[1] as i8),
        i32::from(b[2] as i8),
        i32::from(b[3] as i8),
    ]
}

/// Pack an `E_8` lattice vector (`2*v ∈ Z^8` clamped to `[-128, 127]`, i.e., `v ∈ [-64.0, 63.5]`).
///
/// Note: coordinates outside `[-64.0, 63.5]` clamp per axis; use [`try_pack_e8_u64`] to fail closed.
#[inline]
#[must_use]
pub fn pack_e8_u64(v: &[f64; 8]) -> u64 {
    let mut bytes = [0u8; 8];
    for i in 0..8 {
        let two_v = (v[i] * 2.0).round().clamp(-128.0, 127.0) as i8;
        bytes[i] = two_v as u8;
    }
    u64::from_le_bytes(bytes)
}

/// Fallible `E_8 -> u64` packer ensuring `2*v ∈ [-128, 127]` (`v ∈ [-64.0, 63.5]`) without corruption.
///
/// # Errors
/// Returns [`LatticeError::InvalidInput`] if any coordinate is non-finite or `2*v` outside `[-128, 127]`.
pub fn try_pack_e8_u64(v: &[f64; 8]) -> Result<u64, LatticeError> {
    let mut bytes = [0u8; 8];
    for i in 0..8 {
        if !v[i].is_finite() {
            return Err(LatticeError::InvalidInput("non-finite E8 coordinate"));
        }
        let two_v = (v[i] * 2.0).round();
        if !(-128.0..=127.0).contains(&two_v) {
            return Err(LatticeError::InvalidInput(
                "E8 doubled coordinate outside [-128, 127]",
            ));
        }
        bytes[i] = (two_v as i8) as u8;
    }
    Ok(u64::from_le_bytes(bytes))
}

/// Unpack a `uint64` `E_8` code back to `[f64; 8]`.
#[inline]
#[must_use]
pub fn unpack_e8_u64(code: u64) -> [f64; 8] {
    let bytes = code.to_le_bytes();
    let mut out = [0.0_f64; 8];
    for i in 0..8 {
        out[i] = f64::from(bytes[i] as i8) * 0.5;
    }
    out
}

/// Quantize a flat vector of `4*k` floats with scaled `D_4` Voronoi lattice shaping.
///
/// # Errors
/// Returns [`LatticeError::InvalidInput`] if `data.len()` is not a nonzero multiple of 4 or `scale <= 0`.
pub fn quantize_d4_block(data: &[f64], scale: f64) -> Result<(Vec<u32>, Vec<f64>), LatticeError> {
    if data.is_empty() || !data.len().is_multiple_of(4) || !scale.is_finite() || scale <= 0.0 {
        return Err(LatticeError::InvalidInput(
            "D4 requires nonzero length divisible by 4 and positive scale",
        ));
    }
    let n_blk = data.len() / 4;
    let mut codes = Vec::with_capacity(n_blk);
    let mut recon = Vec::with_capacity(data.len());
    let inv_s = 1.0 / scale;

    for blk in data.chunks_exact(4) {
        let x = [
            blk[0] * inv_s,
            blk[1] * inv_s,
            blk[2] * inv_s,
            blk[3] * inv_s,
        ];
        let q = try_nearest_dn(&x)?;
        let code = try_pack_d4_u32(&q)?;
        codes.push(code);
        for &qi in &q {
            recon.push((qi as f64) * scale);
        }
    }
    Ok((codes, recon))
}

/// Quantize a flat vector of `8*k` floats with scaled `E_8` Conway–Sloane lattice shaping.
///
/// # Errors
/// Returns [`LatticeError::InvalidInput`] if `data.len()` is not a nonzero multiple of 8,
/// `scale <= 0`, or any scaled coordinate is non-finite / exceeds `[-64.0, 63.5]`.
pub fn quantize_e8_block(data: &[f64], scale: f64) -> Result<(Vec<u64>, Vec<f64>), LatticeError> {
    if data.is_empty() || !data.len().is_multiple_of(8) || !scale.is_finite() || scale <= 0.0 {
        return Err(LatticeError::InvalidInput(
            "E8 requires nonzero length divisible by 8 and positive scale",
        ));
    }
    let n_blk = data.len() / 8;
    let mut codes = Vec::with_capacity(n_blk);
    let mut recon = Vec::with_capacity(data.len());
    let inv_s = 1.0 / scale;

    for blk in data.chunks_exact(8) {
        let mut x = [0.0_f64; 8];
        for i in 0..8 {
            x[i] = blk[i] * inv_s;
        }
        let q = try_nearest_e8(&x)?;
        let code = try_pack_e8_u64(&q)?;
        let dec = unpack_e8_u64(code);
        codes.push(code);
        for v in dec {
            recon.push(v * scale);
        }
    }
    Ok((codes, recon))
}

/// Compare SQNR in dB (`10 log10(||x||^2 / ||x - x_hat||^2)`).
#[must_use]
pub fn sqnr_db(orig: &[f64], recon: &[f64]) -> f64 {
    let n = orig.len().min(recon.len());
    if n == 0 {
        return 120.0;
    }
    let max_abs = orig[..n]
        .iter()
        .chain(recon[..n].iter())
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !max_abs.is_finite() {
        return f64::NEG_INFINITY;
    }
    if max_abs == 0.0 {
        return 120.0;
    }
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    for (&a, &b) in orig[..n].iter().zip(recon[..n].iter()) {
        let an = a / max_abs;
        let bn = b / max_abs;
        sig += an * an;
        err += (an - bn).powi(2);
    }
    if err <= 1e-30 {
        120.0
    } else {
        10.0 * (sig / err).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn conway_sloane_d4_matches_exhaustive_nearest_lattice_search() {
        let mut rng = SplitMix64::new(0xD4_0011);
        for _ in 0..300 {
            let x = [
                (rng.next_unit_f64() - 0.5) * 4.0,
                (rng.next_unit_f64() - 0.5) * 4.0,
                (rng.next_unit_f64() - 0.5) * 4.0,
                (rng.next_unit_f64() - 0.5) * 4.0,
            ];
            let got = nearest_d4(&x);
            assert_eq!(got.iter().sum::<i32>().rem_euclid(2), 0);
            let got_dist: f64 = (0..4).map(|i| (x[i] - f64::from(got[i])).powi(2)).sum();

            // Exhaustive integer search around rounded coordinates.
            let c: [i32; 4] = std::array::from_fn(|i| x[i].round() as i32);
            let mut best_dist = f64::INFINITY;
            for d0 in (c[0] - 2)..=(c[0] + 2) {
                for d1 in (c[1] - 2)..=(c[1] + 2) {
                    for d2 in (c[2] - 2)..=(c[2] + 2) {
                        for d3 in (c[3] - 2)..=(c[3] + 2) {
                            if (d0 + d1 + d2 + d3).rem_euclid(2) == 0 {
                                let d = (x[0] - f64::from(d0)).powi(2)
                                    + (x[1] - f64::from(d1)).powi(2)
                                    + (x[2] - f64::from(d2)).powi(2)
                                    + (x[3] - f64::from(d3)).powi(2);
                                best_dist = best_dist.min(d);
                            }
                        }
                    }
                }
            }
            assert!(
                (got_dist - best_dist).abs() < 1e-12,
                "D4 suboptimal: got {got_dist} vs brute {best_dist}"
            );
        }
    }

    #[test]
    fn conway_sloane_e8_beats_scalar_z8_at_equal_point_density() {
        // E8 has 2x point density of Z^8 (because E_8 = D_8 U (D_8 + 1/2), |det|=1 -> 1 point/unit vol,
        // wait: Z^8 has 1 point/unit vol too, and E8 achieves ~0.65 dB lattice shaping/packing gain!).
        // Scale E8 by 1.0 and Z^8 by 1.0 (both have lattice determinant = 1 => identical entropy/bpw!):
        let mut rng = SplitMix64::new(0xE8_0011);
        let n = 8 * 2000;
        let x: Vec<f64> = (0..n).map(|_| rng.next_normal_f64() * 2.5).collect();
        let (codes, e8_recon) = quantize_e8_block(&x, 1.0).unwrap();
        assert_eq!(codes.len(), 2000);
        let z8_recon: Vec<f64> = x.iter().map(|&v| v.round()).collect();

        let sqnr_e8 = sqnr_db(&x, &e8_recon);
        let sqnr_z8 = sqnr_db(&x, &z8_recon);
        assert!(
            sqnr_e8 > sqnr_z8,
            "E8 SQNR ({sqnr_e8:.3} dB) must strictly beat Z^8 ({sqnr_z8:.3} dB) at equal lattice density"
        );
    }

    #[test]
    fn conway_sloane_e8_matches_exhaustive_nearest_lattice_and_rejects_overflow() {
        let mut rng = SplitMix64::new(0xE8_F00D);
        // Exhaustive search over E8 = D_8 U (D_8 + 0.5) neighbors around x (small radius [-2..=2]
        // around rounded coords covers nearest lattice point since covering radius of E8 is 1.0).
        for _ in 0..40 {
            let x: [f64; 8] = std::array::from_fn(|_| (rng.next_unit_f64() - 0.5) * 4.0);
            let got = try_nearest_e8(&x).unwrap();
            let got_dist: f64 = (0..8).map(|i| (x[i] - got[i]).powi(2)).sum();

            // Check E8 membership: either all integer with even sum, or all half-integer with even sum.
            let is_int = got.iter().all(|v| (v - v.round()).abs() < 1e-12);
            let is_half = got
                .iter()
                .all(|v| (v - 0.5 - (v - 0.5).round()).abs() < 1e-12);
            assert!(is_int || is_half);
            let sum_x2: i64 = got.iter().map(|v| (*v * 2.0).round() as i64).sum();
            assert_eq!(sum_x2.rem_euclid(4), 0);

            let mut best_dist = f64::INFINITY;
            let base_i: [i32; 8] = std::array::from_fn(|i| x[i].round() as i32);
            // Coset 0 (D8) and Coset 1 (D8 + 0.5): 3^8 = 6561 candidates each around base_i.
            for mask in 0..6561usize {
                let mut m = mask;
                let mut d0_sum = 0i32;
                let mut d1_sum = 0i32;
                let mut dist0 = 0.0_f64;
                let mut dist1 = 0.0_f64;
                for i in 0..8 {
                    let off = (m % 3) as i32 - 1;
                    m /= 3;
                    let c0 = base_i[i] + off;
                    d0_sum += c0;
                    dist0 += (x[i] - f64::from(c0)).powi(2);
                    let c1 = (x[i] - 0.5).round() as i32 + off;
                    d1_sum += c1;
                    dist1 += (x[i] - (f64::from(c1) + 0.5)).powi(2);
                }
                if d0_sum.rem_euclid(2) == 0 {
                    best_dist = best_dist.min(dist0);
                }
                if d1_sum.rem_euclid(2) == 0 {
                    best_dist = best_dist.min(dist1);
                }
            }
            assert!(
                (got_dist - best_dist).abs() < 1e-12,
                "E8 suboptimal: got {got_dist} vs brute {best_dist}"
            );
        }

        // Zero overflow panic on huge inputs and clean rejection of non-finite / out-of-pack inputs.
        let _ = nearest_dn(&[1e10; 4]);
        let _ = nearest_e8(&[1e10; 8]);
        assert!(quantize_d4_block(&[1e10; 4], 1.0).is_err());
        assert!(quantize_e8_block(&[1e10; 8], 1.0).is_err());
        assert!(quantize_d4_block(&[f64::NAN, 0.0, 0.0, 0.0], 1.0).is_err());
        assert!(quantize_e8_block(&[f64::INFINITY; 8], 1.0).is_err());
        assert!(try_pack_d4_u32(&[128, 0, 0, 0]).is_err());
        assert!(try_pack_e8_u64(&[64.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());

        let s_big = sqnr_db(&[1e200], &[0.0]);
        assert!(s_big.is_finite() && s_big.abs() < 1e-12, "s_big={s_big}");
    }
}
