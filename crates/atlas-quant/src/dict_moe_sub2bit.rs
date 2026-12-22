// SPDX-License-Identifier: AGPL-3.0-only

//! Sub-2-Bit Cross-Expert Dictionary MoE (`1.5–2.25 bpw`).
//!
//! Decomposes `E` routed experts `W_e ∈ R^D` into `K` shared atomic bases `B_k`,
//! per-expert coefficients `C_{e,k}`, and per-block quantized residuals
//! (`1.58-bit` ternary 5-in-8 = `1.60 bpw` or `2-bit` symmetric 4-in-8 = `2.00 bpw`).

use std::error::Error;
use std::fmt;

/// Residual quantization mode for per-expert dictionary residuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualMode {
    /// 1.58-bit ternary `{-1, 0, +1}` packed 5 trits/byte (`1.60 bpw`).
    Ternary158,
    /// 2-bit symmetric `{-3, -1, +1, +3}` packed 4 values/byte (`2.00 bpw`).
    Uniform2Bit,
}

/// Configuration for [`fit_cross_expert_dictionary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictMoeConfig {
    /// Shared dictionary rank `K`.
    pub dict_size: usize,
    /// Weights per per-block scale factor.
    pub block_size: usize,
    /// Residual bit-width / packing mode.
    pub residual_mode: ResidualMode,
    /// Storage bits per shared dictionary weight (`16` BF16 or `8` FP8).
    pub dict_bits: u8,
    /// Storage bits per block scale (`16` FP16 or `8` FP8).
    pub scale_bits: u8,
    /// Alternating refinement iterations per block.
    pub quant_iters: usize,
}

impl Default for DictMoeConfig {
    fn default() -> Self {
        Self {
            dict_size: 4,
            block_size: 80,
            residual_mode: ResidualMode::Ternary158,
            dict_bits: 16,
            scale_bits: 16,
            quant_iters: 4,
        }
    }
}

/// Errors returned by Sub-2-Bit Cross-Expert Dictionary MoE routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DictMoeError {
    /// Invalid configuration parameter.
    InvalidConfig(&'static str),
    /// Input length mismatch `(expected, actual)`.
    ShapeMismatch(usize, usize),
    /// Expert index `(idx, num_experts)` out of bounds.
    ExpertOutOfRange(usize, usize),
}

impl fmt::Display for DictMoeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid dict-moe config: {m}"),
            Self::ShapeMismatch(e, a) => write!(f, "shape mismatch: expected {e}, got {a}"),
            Self::ExpertOutOfRange(i, n) => write!(f, "expert {i} out of range ({n})"),
        }
    }
}

impl Error for DictMoeError {}

/// Compressed MoE layer: shared bases, per-expert coefficients, and packed residuals.
#[derive(Debug, Clone, PartialEq)]
pub struct DictMoeLayer {
    /// Number of experts `E`.
    pub num_experts: usize,
    /// Flattened weight dimension `D` per expert.
    pub dim: usize,
    /// Effective dictionary rank `K <= min(config.dict_size, num_experts)`.
    pub dict_size: usize,
    /// Configuration used to fit this layer.
    pub config: DictMoeConfig,
    /// Shared dictionary bases `B` (`[K, D]`, row-major).
    pub bases: Vec<f32>,
    /// Per-expert projection coefficients `C` (`[E, K]`, row-major).
    pub coeffs: Vec<f32>,
    /// Packed quantized residuals (`[E, bytes_per_expert]`, row-major).
    pub packed_residuals: Vec<u8>,
    /// Per-block positive scale factors (`[E, num_blocks]`, row-major).
    pub scales: Vec<f32>,
}

impl DictMoeLayer {
    /// Reconstruct expert `expert_idx` as `sum_k C_{e,k} B_k + dequant(R_e)`.
    ///
    /// # Errors
    /// Returns [`DictMoeError::ExpertOutOfRange`] if `expert_idx >= self.num_experts`.
    pub fn reconstruct(&self, expert_idx: usize) -> Result<Vec<f32>, DictMoeError> {
        reconstruct_expert(self, expert_idx)
    }

    /// Amortized effective bits per weight across all `E * D` layer parameters.
    #[must_use]
    pub fn bpw(&self) -> f64 {
        effective_bpw(self)
    }
}

/// Pack ternary trits in `{-1, 0, +1}` into base-3 bytes (5 trits/byte = `1.60 bpw`).
#[must_use]
pub fn pack_ternary_5in8(trits: &[i8]) -> Vec<u8> {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let mut out = Vec::with_capacity(trits.len().div_ceil(5));
    for chunk in trits.chunks(5) {
        let mut code = 0u8;
        for (i, &p) in POW3.iter().enumerate() {
            let t = chunk.get(i).copied().unwrap_or(0).clamp(-1, 1);
            code += u8::try_from(t + 1).expect("0..=2") * p;
        }
        out.push(code);
    }
    out
}

/// Unpack `len` ternary trits in `{-1, 0, +1}` from base-3 packed bytes.
#[must_use]
pub fn unpack_ternary_5in8(packed: &[u8], len: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(len);
    for &b in packed {
        let mut c = b;
        for _ in 0..5 {
            if out.len() == len {
                return out;
            }
            out.push((c % 3) as i8 - 1);
            c /= 3;
        }
    }
    out
}

fn top_k_psd_eigh(gram: &[f64], n: usize, k: usize) -> Vec<(f64, Vec<f64>)> {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let deflate = |x: &mut [f64], prev: &[(f64, Vec<f64>)]| -> f64 {
        for (_, p) in prev {
            let d = dot(x, p);
            for (xi, &pi) in x.iter_mut().zip(p) {
                *xi -= d * pi;
            }
        }
        dot(x, x).sqrt()
    };
    let mut res: Vec<(f64, Vec<f64>)> = Vec::with_capacity(k);
    for idx in 0..k {
        let mut v: Vec<f64> = (0..n)
            .map(|i| (((i + idx + 1) as f64) * 1.618).sin())
            .collect();
        let mut w = vec![0.0_f64; n];
        for _ in 0..80 {
            let norm = deflate(&mut v, &res);
            if norm <= 1e-14 {
                break;
            }
            for vi in &mut v {
                *vi /= norm;
            }
            for r in 0..n {
                w[r] = dot(&gram[r * n..(r + 1) * n], &v);
            }
            let wn = deflate(&mut w, &res);
            if wn <= 1e-14 {
                v.fill(0.0);
                break;
            }
            let mut diff = 0.0;
            for (vi, &wi) in v.iter_mut().zip(&w) {
                diff += (*vi - wi / wn).powi(2);
                *vi = wi / wn;
            }
            if diff <= 1e-24 {
                break;
            }
        }
        let lam: f64 = (0..n)
            .map(|r| v[r] * dot(&gram[r * n..(r + 1) * n], &v))
            .sum();
        res.push((lam.max(0.0), v));
    }
    res
}

fn quantize_block_ternary(block: &[f32], iters: usize, out: &mut [i8]) -> f32 {
    let mean_abs =
        block.iter().map(|&v| f64::from(v).abs()).sum::<f64>() / (block.len().max(1) as f64);
    if mean_abs <= 1e-12 {
        out.fill(0);
        return 0.0;
    }
    let (mut thresh, mut scale) = (0.7 * mean_abs, mean_abs);
    for _ in 0..iters.max(1) {
        let (mut sum_abs, mut count) = (0.0_f64, 0usize);
        for (&val, t) in block.iter().zip(out.iter_mut()) {
            let av = f64::from(val).abs();
            if av > thresh {
                *t = if val >= 0.0 { 1 } else { -1 };
                sum_abs += av;
                count += 1;
            } else {
                *t = 0;
            }
        }
        if count == 0 {
            return 0.0;
        }
        scale = sum_abs / (count as f64);
        thresh = 0.5 * scale;
    }
    scale as f32
}

fn quantize_block_2bit(block: &[f32], iters: usize, out: &mut [u8]) -> f32 {
    const LEVELS: [f64; 4] = [-3.0, -1.0, 1.0, 3.0];
    let rms = (block
        .iter()
        .map(|&v| {
            let vf = f64::from(v);
            vf * vf
        })
        .sum::<f64>()
        / (block.len().max(1) as f64))
        .sqrt();
    if rms <= 1e-12 {
        out.fill(1);
        return 0.0;
    }
    let mut scale = 0.4979 * rms;
    for _ in 0..iters.max(1) {
        let (mut num, mut den, denom_s) = (0.0_f64, 0.0_f64, scale.max(1e-12));
        for (&val, code) in block.iter().zip(out.iter_mut()) {
            let vf = f64::from(val);
            let s = vf / denom_s;
            let idx = u8::from(s >= -2.0) + u8::from(s >= 0.0) + u8::from(s >= 2.0);
            *code = idx;
            let q = LEVELS[usize::from(idx)];
            num += vf * q;
            den += q * q;
        }
        if den <= 1e-12 {
            return 0.0;
        }
        scale = (num / den).max(1e-12);
    }
    scale as f32
}

/// Fit a Sub-2-Bit Cross-Expert Dictionary MoE layer to `experts` (`[num_experts, dim]`).
///
/// # Errors
/// Returns [`DictMoeError`] on invalid config or if `experts.len() != num_experts * dim`.
pub fn fit_cross_expert_dictionary(
    experts: &[f32],
    num_experts: usize,
    dim: usize,
    config: &DictMoeConfig,
) -> Result<DictMoeLayer, DictMoeError> {
    let bad = num_experts == 0
        || dim == 0
        || config.block_size == 0
        || config.dict_bits == 0
        || config.scale_bits == 0;
    if bad {
        return Err(DictMoeError::InvalidConfig("zero dimension or bit-width"));
    }
    let expected = num_experts
        .checked_mul(dim)
        .ok_or(DictMoeError::InvalidConfig("size overflow"))?;
    if experts.len() != expected {
        return Err(DictMoeError::ShapeMismatch(expected, experts.len()));
    }
    if experts.iter().any(|v| !v.is_finite()) {
        return Err(DictMoeError::InvalidConfig("non-finite expert weight"));
    }

    let k = config.dict_size.min(num_experts);
    let (mut bases, mut coeffs) = (vec![0.0_f32; k * dim], vec![0.0_f32; num_experts * k]);
    if k > 0 {
        let mut gram = vec![0.0_f64; num_experts * num_experts];
        for i in 0..num_experts {
            let ri = &experts[i * dim..(i + 1) * dim];
            for j in i..num_experts {
                let rj = &experts[j * dim..(j + 1) * dim];
                let d: f64 = ri
                    .iter()
                    .zip(rj)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                gram[i * num_experts + j] = d;
                gram[j * num_experts + i] = d;
            }
        }
        for (b_idx, (lam, u)) in top_k_psd_eigh(&gram, num_experts, k)
            .into_iter()
            .enumerate()
        {
            if lam <= 1e-18 {
                continue;
            }
            let sigma = lam.sqrt();
            let mut brow_f64 = vec![0.0_f64; dim];
            for (e, &u_e) in u.iter().enumerate() {
                coeffs[e * k + b_idx] = (u_e * sigma) as f32;
                let w_sc = u_e / sigma;
                let erow = &experts[e * dim..(e + 1) * dim];
                for (dst, &w) in brow_f64.iter_mut().zip(erow) {
                    *dst += w_sc * f64::from(w);
                }
            }
            let brow = &mut bases[b_idx * dim..(b_idx + 1) * dim];
            for (dst, &val) in brow.iter_mut().zip(brow_f64.iter()) {
                *dst = val as f32;
            }
        }
    }

    let num_blocks = dim.div_ceil(config.block_size);
    let mut packed_residuals = Vec::new();
    let mut scales = Vec::with_capacity(num_experts * num_blocks);
    let (mut res, mut trits, mut codes) = (vec![0.0; dim], vec![0i8; dim], vec![0u8; dim]);
    for e in 0..num_experts {
        res.copy_from_slice(&experts[e * dim..(e + 1) * dim]);
        for b_idx in 0..k {
            let c_eb = coeffs[e * k + b_idx];
            let brow = &bases[b_idx * dim..(b_idx + 1) * dim];
            for (r, &b) in res.iter_mut().zip(brow) {
                *r -= c_eb * b;
            }
        }
        for blk in 0..num_blocks {
            let (s, end) = (
                blk * config.block_size,
                ((blk + 1) * config.block_size).min(dim),
            );
            let sc = match config.residual_mode {
                ResidualMode::Ternary158 => {
                    quantize_block_ternary(&res[s..end], config.quant_iters, &mut trits[s..end])
                }
                ResidualMode::Uniform2Bit => {
                    quantize_block_2bit(&res[s..end], config.quant_iters, &mut codes[s..end])
                }
            };
            scales.push(sc);
        }
        match config.residual_mode {
            ResidualMode::Ternary158 => packed_residuals.extend(pack_ternary_5in8(&trits)),
            ResidualMode::Uniform2Bit => packed_residuals.extend(codes.chunks(4).map(|ch| {
                ch.iter()
                    .enumerate()
                    .fold(0u8, |b, (i, &v)| b | ((v & 3) << (2 * i)))
            })),
        }
    }

    Ok(DictMoeLayer {
        num_experts,
        dim,
        dict_size: k,
        config: *config,
        bases,
        coeffs,
        packed_residuals,
        scales,
    })
}

/// Reconstruct expert `expert_idx` from a [`DictMoeLayer`].
///
/// # Errors
/// Returns [`DictMoeError::ExpertOutOfRange`] if `expert_idx >= layer.num_experts`.
pub fn reconstruct_expert(
    layer: &DictMoeLayer,
    expert_idx: usize,
) -> Result<Vec<f32>, DictMoeError> {
    const LEVELS: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
    if layer.num_experts == 0 || layer.dim == 0 || layer.config.block_size == 0 {
        return Err(DictMoeError::InvalidConfig(
            "zero num_experts, dim, or block_size",
        ));
    }
    if expert_idx >= layer.num_experts {
        return Err(DictMoeError::ExpertOutOfRange(
            expert_idx,
            layer.num_experts,
        ));
    }
    let (dim, k, bs) = (layer.dim, layer.dict_size, layer.config.block_size);
    let expected_bases = k
        .checked_mul(dim)
        .ok_or(DictMoeError::InvalidConfig("bases size overflow"))?;
    if layer.bases.len() != expected_bases {
        return Err(DictMoeError::ShapeMismatch(
            expected_bases,
            layer.bases.len(),
        ));
    }
    let expected_coeffs = layer
        .num_experts
        .checked_mul(k)
        .ok_or(DictMoeError::InvalidConfig("coeffs size overflow"))?;
    if layer.coeffs.len() != expected_coeffs {
        return Err(DictMoeError::ShapeMismatch(
            expected_coeffs,
            layer.coeffs.len(),
        ));
    }
    let nb = dim.div_ceil(bs);
    let expected_scales = layer
        .num_experts
        .checked_mul(nb)
        .ok_or(DictMoeError::InvalidConfig("scales size overflow"))?;
    if layer.scales.len() != expected_scales {
        return Err(DictMoeError::ShapeMismatch(
            expected_scales,
            layer.scales.len(),
        ));
    }
    let pb = if layer.config.residual_mode == ResidualMode::Ternary158 {
        dim.div_ceil(5)
    } else {
        dim.div_ceil(4)
    };
    let expected_packed = layer
        .num_experts
        .checked_mul(pb)
        .ok_or(DictMoeError::InvalidConfig(
            "packed_residuals size overflow",
        ))?;
    if layer.packed_residuals.len() != expected_packed {
        return Err(DictMoeError::ShapeMismatch(
            expected_packed,
            layer.packed_residuals.len(),
        ));
    }

    let mut out = vec![0.0_f32; dim];
    for b_idx in 0..k {
        let c = layer.coeffs[expert_idx * k + b_idx];
        for (dst, &b) in out
            .iter_mut()
            .zip(&layer.bases[b_idx * dim..(b_idx + 1) * dim])
        {
            *dst += c * b;
        }
    }
    let sc = &layer.scales[expert_idx * nb..(expert_idx + 1) * nb];
    if layer.config.residual_mode == ResidualMode::Ternary158 {
        let packed = &layer.packed_residuals[expert_idx * pb..(expert_idx + 1) * pb];
        for (i, t) in unpack_ternary_5in8(packed, dim).into_iter().enumerate() {
            out[i] += sc[i / bs] * f32::from(t);
        }
    } else {
        let packed = &layer.packed_residuals[expert_idx * pb..(expert_idx + 1) * pb];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst += sc[i / bs] * LEVELS[usize::from((packed[i / 4] >> (2 * (i % 4))) & 3)];
        }
    }
    Ok(out)
}

/// Compute amortized effective bits per weight for a [`DictMoeLayer`].
#[must_use]
pub fn effective_bpw(layer: &DictMoeLayer) -> f64 {
    let total_w = (layer.num_experts as f64) * (layer.dim as f64);
    let res_bits = (layer.packed_residuals.len() as f64) * 8.0;
    let scale_bits = (layer.scales.len() as f64) * f64::from(layer.config.scale_bits);
    let dict_bits =
        (layer.dict_size as f64) * (layer.dim as f64) * f64::from(layer.config.dict_bits);
    let coeff_bits = (layer.num_experts as f64) * (layer.dict_size as f64) * 16.0;
    (res_bits + scale_bits + dict_bits + coeff_bits) / total_w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_normal(s: &mut u64) -> f32 {
        let mut step = || {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (*s ^ (*s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };
        let (u1, u2) = (step().max(1e-12), step());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    fn sqnr_db(r: &[f32], a: &[f32]) -> f64 {
        let sig: f64 = r.iter().map(|&x| f64::from(x).powi(2)).sum();
        let err: f64 = r
            .iter()
            .zip(a)
            .map(|(&x, &y)| f64::from(x - y).powi(2))
            .sum();
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[test]
    fn ternary_5in8_round_trip_and_validation() {
        let trits: Vec<i8> = (-1..=1).cycle().take(127).collect();
        let pt = pack_ternary_5in8(&trits);
        assert_eq!(pt.len(), 26);
        assert!(pt.iter().all(|&b| b <= 242));
        assert_eq!(unpack_ternary_5in8(&pt, trits.len()), trits);
        assert_eq!(
            fit_cross_expert_dictionary(&[0.0; 10], 2, 4, &DictMoeConfig::default()),
            Err(DictMoeError::ShapeMismatch(8, 10))
        );
        let bad = DictMoeConfig {
            block_size: 0,
            ..Default::default()
        };
        assert!(matches!(
            fit_cross_expert_dictionary(&[0.0; 8], 2, 4, &bad),
            Err(DictMoeError::InvalidConfig(_))
        ));
    }

    #[test]
    fn dict_moe_sub2bit_beats_flat_2bit_at_lower_bpw() {
        let (mut s, e_cnt, dim, rank) = (0xD1C7_0003_u64, 64, 960, 3);
        let bases: Vec<f32> = (0..rank * dim).map(|_| next_normal(&mut s)).collect();
        let mut experts = vec![0.0_f32; e_cnt * dim];
        for e in 0..e_cnt {
            for r in 0..rank {
                let c = 0.85 * next_normal(&mut s);
                for d in 0..dim {
                    experts[e * dim + d] += c * bases[r * dim + d];
                }
            }
            for d in 0..dim {
                experts[e * dim + d] += 0.65 * next_normal(&mut s);
            }
        }
        let flat_cfg = DictMoeConfig {
            dict_size: 0,
            residual_mode: ResidualMode::Uniform2Bit,
            ..Default::default()
        };
        let flat = fit_cross_expert_dictionary(&experts, e_cnt, dim, &flat_cfg).unwrap();
        let dict_cfg = DictMoeConfig {
            dict_size: 2,
            block_size: 120,
            residual_mode: ResidualMode::Ternary158,
            dict_bits: 8,
            scale_bits: 8,
            quant_iters: 4,
        };
        let dict = fit_cross_expert_dictionary(&experts, e_cnt, dim, &dict_cfg).unwrap();
        let flat_rec: Vec<f32> = (0..e_cnt)
            .flat_map(|e| flat.reconstruct(e).unwrap())
            .collect();
        let dict_rec: Vec<f32> = (0..e_cnt)
            .flat_map(|e| dict.reconstruct(e).unwrap())
            .collect();
        let (f_db, d_db) = (sqnr_db(&experts, &flat_rec), sqnr_db(&experts, &dict_rec));
        assert!((1.75..=2.0).contains(&dict.bpw()), "bpw={:.4}", dict.bpw());
        assert!(dict.bpw() < flat.bpw());
        assert!(d_db > f_db + 1.5, "dict {d_db:.2} <= flat {f_db:.2}");
    }

    #[test]
    fn regression_large_weight_gram_and_reconstruct_validation() {
        let cfg = DictMoeConfig {
            dict_size: 1,
            block_size: 4,
            residual_mode: ResidualMode::Ternary158,
            dict_bits: 16,
            scale_bits: 16,
            quant_iters: 10,
        };
        let experts = vec![1e20_f32; 8];
        let layer = fit_cross_expert_dictionary(&experts, 2, 4, &cfg).unwrap();
        assert!(
            layer.bases.iter().all(|&b| b.is_finite() && b.abs() > 0.1),
            "bases={:?}",
            layer.bases
        );
        let rec = reconstruct_expert(&layer, 0).unwrap();
        assert!(
            rec.iter()
                .all(|&v| v.is_finite() && (v - 1e20).abs() < 1e18)
        );

        // Non-finite weights must be rejected.
        assert!(matches!(
            fit_cross_expert_dictionary(&[f32::NAN; 8], 2, 4, &cfg),
            Err(DictMoeError::InvalidConfig(_))
        ));

        // block_size == 0 or truncated buffers must return Err, never panic.
        let bad = DictMoeLayer {
            num_experts: 1,
            dim: 4,
            dict_size: 0,
            config: DictMoeConfig {
                dict_size: 0,
                block_size: 0,
                residual_mode: ResidualMode::Ternary158,
                dict_bits: 16,
                scale_bits: 16,
                quant_iters: 1,
            },
            bases: vec![],
            coeffs: vec![],
            scales: vec![],
            packed_residuals: vec![],
        };
        assert!(matches!(
            reconstruct_expert(&bad, 0),
            Err(DictMoeError::InvalidConfig(_))
        ));
    }
}
