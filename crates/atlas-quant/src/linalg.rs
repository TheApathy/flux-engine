// SPDX-License-Identifier: AGPL-3.0-only

//! Internal pure-Rust linear algebra, SVD, Cholesky, Hadamard, FP16, and PRNG helpers.

#![allow(dead_code)]

use thiserror::Error;

/// Shared linear-algebra error for host-side theorem engines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LinalgError {
    /// Matrix or vector shape is zero or mismatched.
    #[error("invalid shape for {context}: {detail}")]
    InvalidShape {
        /// Calling routine context.
        context: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// Matrix is not symmetric positive-definite after regularization.
    #[error("matrix is not positive-definite at pivot {pivot}")]
    NotPositiveDefinite {
        /// Pivot index where Cholesky failed.
        pivot: usize,
    },
    /// Input contained `NaN` or `Inf`.
    #[error("non-finite floating-point value in {context}")]
    NonFinite {
        /// Calling routine context.
        context: &'static str,
    },
}

pub(crate) fn bad_shape(context: &'static str, detail: String) -> LinalgError {
    LinalgError::InvalidShape { context, detail }
}

pub(crate) fn checked_mat_len(
    m: usize,
    n: usize,
    context: &'static str,
) -> Result<usize, LinalgError> {
    m.checked_mul(n)
        .ok_or_else(|| bad_shape(context, format!("dimension overflow {m}x{n}")))
}

pub(crate) fn check_rect_f64(
    a: &[f64],
    m: usize,
    n: usize,
    context: &'static str,
) -> Result<usize, LinalgError> {
    let mn = checked_mat_len(m, n, context)?;
    if m == 0 || n == 0 || a.len() != mn {
        return Err(bad_shape(
            context,
            format!("expected {m}x{n}, got {}", a.len()),
        ));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(LinalgError::NonFinite { context });
    }
    Ok(mn)
}

/// Validate that `h` (`[n, n]`) is finite, symmetric, and positive semi-definite.
pub(crate) fn validate_sym_psd(
    h: &[f64],
    n: usize,
    context: &'static str,
) -> Result<(), LinalgError> {
    check_rect_f64(h, n, n, context)?;
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        if h[i * n + i] < -1e-10 {
            return Err(LinalgError::NotPositiveDefinite { pivot: i });
        }
        max_diag = max_diag.max(h[i * n + i].abs());
        for j in (i + 1)..n {
            let tol = 1e-6 * (1.0 + h[i * n + j].abs().max(h[j * n + i].abs()));
            if (h[i * n + j] - h[j * n + i]).abs() > tol {
                return Err(bad_shape(context, format!("asymmetric ({i},{j})")));
            }
        }
    }
    let (evals, _) = jacobi_sym_eigen(h, n)?;
    let floor = -1e-8 * max_diag.max(1.0);
    if let Some((idx, _)) = evals.iter().enumerate().find(|&(_, &ev)| ev < floor) {
        return Err(LinalgError::NotPositiveDefinite { pivot: idx });
    }
    Ok(())
}

/// Deterministic SplitMix64 PRNG for reproducible tests, dithering, and sampling.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn next_unit_f64(&mut self) -> f64 {
        // 53-bit uniform in [0, 1).
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub(crate) fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_unit_f64().max(1e-15);
        let u2 = self.next_unit_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Dense matrix multiply `C = A * B` (`[m, k] * [k, n] -> [m, n]`) in `f64`.
pub(crate) fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (p, &av) in a_row.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for (dst, &bv) in c_row.iter_mut().zip(b_row.iter()) {
                *dst += av * bv;
            }
        }
    }
    c
}

/// Matrix-vector product `y = A * x` (`[m, n] * [n] -> [m]`).
pub(crate) fn matvec_f64(a: &[f64], x: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; m];
    for (i, dst) in y.iter_mut().enumerate() {
        let row = &a[i * n..(i + 1) * n];
        let mut acc = 0.0_f64;
        for (&av, &xv) in row.iter().zip(x.iter()) {
            acc += av * xv;
        }
        *dst = acc;
    }
    y
}

/// Transpose `[m, n] -> [n, m]`.
pub(crate) fn transpose_f64(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// Squared Frobenius norm `sum_i v[i]^2`.
#[inline]
pub(crate) fn frob_sq_f64(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum()
}

/// Compute lower Cholesky factor `L` such that `L * L^T = A` (`[n, n]`).
pub(crate) fn cholesky_f64(a: &[f64], n: usize) -> Result<Vec<f64>, LinalgError> {
    let nn = check_rect_f64(a, n, n, "cholesky_f64")?;
    let mut l = vec![0.0_f64; nn];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * a[i * n + j] + 0.5 * a[j * n + i];
            for p in 0..j {
                sum -= l[i * n + p] * l[j * n + p];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(LinalgError::NotPositiveDefinite { pivot: i });
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

pub(crate) fn cholesky_solve_vec(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for p in 0..i {
            s -= l[i * n + p] * y[p];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for p in (i + 1)..n {
            s -= l[p * n + i] * x[p];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

pub(crate) fn cholesky_solve_right(l: &[f64], b: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows)
        .flat_map(|r| cholesky_solve_vec(l, &b[r * cols..(r + 1) * cols], cols))
        .collect()
}

pub(crate) fn jacobi_sym_eigen(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), LinalgError> {
    let nn = check_rect_f64(a, n, n, "jacobi_sym_eigen")?;
    let mut m = vec![0.0_f64; nn];
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * a[i * n + j] + 0.5 * a[j * n + i];
            m[i * n + j] = v;
            max_abs = max_abs.max(v.abs());
        }
    }
    let mut v = vec![0.0_f64; nn];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    if max_abs == 0.0 {
        return Ok((vec![0.0_f64; n], v));
    }
    let mut scale_sq = 0.0_f64;
    for slot in &mut m {
        *slot /= max_abs;
        scale_sq += (*slot) * (*slot);
    }
    let skip_tol = 1e-16 * scale_sq.sqrt().max(1e-30);
    let stop_tol = 1e-28 * scale_sq.max(1e-60);
    for _ in 0..64 {
        let mut off_norm_sq = 0.0_f64;
        for p in 0..n {
            off_norm_sq += ((p + 1)..n).map(|q| m[p * n + q].powi(2)).sum::<f64>();
        }
        if off_norm_sq <= stop_tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= skip_tol {
                    continue;
                }
                let (app, aqq) = (m[p * n + p], m[q * n + q]);
                let tau = (aqq - app) / (2.0 * apq);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                m[p * n + p] = app - t * apq;
                m[q * n + q] = aqq + t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let (mrp, mrq) = (m[r * n + p], m[r * n + q]);
                        let (nrp, nrq) = (c * mrp - s * mrq, s * mrp + c * mrq);
                        (m[r * n + p], m[p * n + r], m[r * n + q], m[q * n + r]) =
                            (nrp, nrp, nrq, nrq);
                    }
                    let (vrp, vrq) = (v[r * n + p], v[r * n + q]);
                    (v[r * n + p], v[r * n + q]) = (c * vrp - s * vrq, s * vrp + c * vrq);
                }
            }
        }
    }
    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (m[i * n + i] * max_abs, i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let evals = pairs.iter().map(|&(val, _)| val).collect();
    let mut evecs = vec![0.0_f64; nn];
    for (nc, &(_, oc)) in pairs.iter().enumerate() {
        (0..n).for_each(|row| evecs[row * n + nc] = v[row * n + oc]);
    }
    Ok((evals, evecs))
}

/// Compute symmetric matrix power `A^p` via spectral decomposition with eigenvalue floor `eps`.
pub(crate) fn sym_matrix_power(
    a: &[f64],
    n: usize,
    power: f64,
    eps: f64,
) -> Result<Vec<f64>, LinalgError> {
    let (evals, v) = jacobi_sym_eigen(a, n)?;
    if evals.iter().any(|ev| !ev.is_finite()) {
        return Err(LinalgError::NonFinite {
            context: "sym_matrix_power",
        });
    }
    let mut out = vec![0.0_f64; n * n];
    for (k, &ev) in evals.iter().enumerate() {
        let lam = ev.max(eps).powf(power);
        for i in 0..n {
            let vik = v[i * n + k] * lam;
            (0..n).for_each(|j| out[i * n + j] += vik * v[j * n + k]);
        }
    }
    Ok(out)
}

pub(crate) type SvdFactors = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Thin SVD `A = U * diag(S) * V^T` for `[m, n]` matrix using Jacobi on `A^T A`.
pub(crate) fn thin_svd_f64(a: &[f64], m: usize, n: usize) -> Result<SvdFactors, LinalgError> {
    check_rect_f64(a, m, n, "thin_svd_f64")?;
    if m < n {
        let (vt_t, s, u_t) = thin_svd_f64(&transpose_f64(a, m, n), n, m)?;
        return Ok((transpose_f64(&u_t, m, m), s, transpose_f64(&vt_t, n, m)));
    }
    let ata = matmul_f64(&transpose_f64(a, m, n), a, n, m, n);
    let (evals, v) = jacobi_sym_eigen(&ata, n)?;
    let (r, mut s, mut u) = (n, vec![0.0_f64; n], vec![0.0_f64; m * n]);
    for col in 0..r {
        let sv = evals[col].max(0.0).sqrt();
        s[col] = sv;
        if sv > 1e-12 {
            let inv_s = 1.0 / sv;
            for row in 0..m {
                let acc: f64 = (0..n).map(|k| a[row * n + k] * v[k * n + col]).sum();
                u[row * r + col] = acc * inv_s;
            }
        }
    }
    let orth_col = |dst: &mut [f64], u: &[f64], col: usize| {
        for prev in 0..col {
            let dot: f64 = (0..m).map(|i| dst[i] * u[i * r + prev]).sum();
            (0..m).for_each(|i| dst[i] -= dot * u[i * r + prev]);
        }
    };
    for col in 0..r {
        if s[col] <= 1e-12 {
            let (mut best_vec, mut best_norm) = (vec![0.0_f64; m], -1.0_f64);
            for cand in 0..m {
                let mut w = vec![0.0_f64; m];
                w[cand] = 1.0;
                orth_col(&mut w, &u, col);
                let nrm = frob_sq_f64(&w).sqrt();
                if nrm > best_norm {
                    (best_norm, best_vec) = (nrm, w);
                    if nrm > 0.5 {
                        break;
                    }
                }
            }
            let inv = if best_norm > 1e-15 {
                1.0 / best_norm
            } else {
                0.0
            };
            (0..m).for_each(|i| u[i * r + col] = best_vec[i] * inv);
        } else {
            let mut col_vec: Vec<f64> = (0..m).map(|i| u[i * r + col]).collect();
            orth_col(&mut col_vec, &u, col);
            let nrm = frob_sq_f64(&col_vec).sqrt();
            let inv = if nrm > 1e-15 { 1.0 / nrm } else { 1.0 };
            (0..m).for_each(|i| u[i * r + col] = col_vec[i] * inv);
        }
    }
    Ok((u, s, transpose_f64(&v, n, r)))
}

pub(crate) fn sylvester_wht_inplace(x: &mut [f64]) -> Result<(), LinalgError> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(bad_shape(
            "sylvester_wht_inplace",
            format!("len {n} not pow2"),
        ));
    }
    let mut step = 1usize;
    while step < n {
        for start in (0..n).step_by(step * 2) {
            for i in 0..step {
                let (a, b) = (x[start + i], x[start + i + step]);
                (x[start + i], x[start + i + step]) = (a + b, a - b);
            }
        }
        step *= 2;
    }
    let scale = 1.0 / (n as f64).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
    Ok(())
}

/// Round-to-nearest-even IEEE-754 `f32` to `u16` FP16 bit pattern.
#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7E00; // NaN
    }
    if abs_bits >= 0x4780_0000 {
        return sign | 0x7C00; // Inf / overflow
    }
    if abs_bits < 0x3880_0000 {
        if abs_bits < 0x3300_0000 {
            return sign;
        }
        let exp = (abs_bits >> 23) as i32;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let shift = 126 - exp;
        if shift > 24 {
            return sign;
        }
        let (half_mant, rem, halfway) = (
            mant >> shift,
            mant & ((1u32 << shift) - 1),
            1u32 << (shift - 1),
        );
        let round_up = rem > halfway || (rem == halfway && (half_mant & 1) == 1);
        return sign | ((half_mant + u32::from(round_up)) as u16);
    }
    let exp = ((abs_bits >> 23) - 112) as u16;
    let mant = (abs_bits & 0x007F_FFFF) >> 13;
    let rem = abs_bits & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1);
    let packed = (exp << 10) | (mant as u16);
    sign | packed.wrapping_add(u16::from(round_up))
}

/// Convert IEEE-754 `u16` FP16 bit pattern to `f32`.
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f_mant = (m & 0x03FF) << 13;
        return f32::from_bits(sign | (e << 23) | f_mant);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svd_cholesky_and_f16_roundtrip() {
        let a = [4.0, 1.2, 1.2, 3.0];
        let l = cholesky_f64(&a, 2).expect("spd");
        let b = [1.0, -2.0];
        let ax = matvec_f64(&a, &cholesky_solve_vec(&l, &b, 2), 2, 2);
        assert!((ax[0] - b[0]).abs() < 1e-12 && (ax[1] - b[1]).abs() < 1e-12);
        let mat = [1.0, 2.0, -1.0, 0.5, 3.0, 1.5];
        let (u, s, vt) = thin_svd_f64(&mat, 2, 3).expect("svd");
        let mut recon = [0.0; 6];
        for r in 0..2 {
            for i in 0..2 {
                (0..3).for_each(|j| recon[i * 3 + j] += u[i * 2 + r] * s[r] * vt[r * 3 + j]);
            }
        }
        assert!(mat.iter().zip(&recon).all(|(x, y)| (x - y).abs() < 1e-10));
        for &v in &[0.0_f32, 1.0, -2.5, 0.000_976_562_5, 65504.0, -12.25] {
            assert!((v - f16_bits_to_f32(f32_to_f16_bits(v))).abs() < 1e-3);
        }
        assert_eq!(f32_to_f16_bits(2.0_f32.powi(-15)), 0x0200);
        assert_eq!(f32_to_f16_bits(-2.0_f32.powi(-15)), 0x8200);
        assert_eq!(f32_to_f16_bits(2.0_f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x387F_FFFF)), 0x0400);
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x3300_0001)), 0x0001);
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x3300_0000)), 0x0000);
        assert!((1.0e-5_f32 - f16_bits_to_f32(f32_to_f16_bits(1.0e-5_f32))).abs() < 1e-7);
        assert!(jacobi_sym_eigen(&[1.0, f64::NAN, f64::NAN, 1.0], 2).is_err());
    }

    #[test]
    fn jacobi_and_cholesky_handle_extreme_scales_without_overflow() {
        // Indefinite large off-diagonal matrix must not bypass PSD validation.
        let indef = [0.0, 1e200, 1e200, 0.0];
        let (evals, _) = jacobi_sym_eigen(&indef, 2).expect("jacobi");
        assert!((evals[0] - 1e200).abs() <= 1e188, "evals={evals:?}");
        assert!((evals[1] + 1e200).abs() <= 1e188, "evals={evals:?}");
        assert!(matches!(
            validate_sym_psd(&indef, 2, "test"),
            Err(LinalgError::NotPositiveDefinite { .. })
        ));

        // Large SPD scalar must not overflow in 0.5 * (a + a).
        let spd = [1e308];
        let l = cholesky_f64(&spd, 1).expect("spd 1e308");
        assert!((l[0] - 1e154).abs() <= 1e142, "l={l:?}");
        let (e1, _) = jacobi_sym_eigen(&spd, 1).expect("jacobi 1e308");
        assert!(e1[0].is_finite() && (e1[0] - 1e308).abs() <= 1e296);
    }
}
