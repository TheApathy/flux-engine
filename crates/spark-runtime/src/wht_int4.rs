// SPDX-License-Identifier: AGPL-3.0-only

//! Clean-room zero-SMEM Walsh-Hadamard rotated symmetric 4-bit KV compression (`wht_int4`).
//!
//! Rotates each `D`-element vector (`D in {64, 128, 192, 256, 320, 512}`) using
//! deterministic Rademacher signs `s_i in {-1, +1}`, an intra-lane orthonormal
//! butterfly/Householder mix across `K = D / 32` registers, and a 5-stage 32-lane
//! Walsh-Hadamard butterfly scaled by `1 / sqrt(32)`, then quantizes to symmetric
//! 4-bit integers `q in [-7, +7]` (2 nibbles/byte) with a single `f32` scale.
//!
//! At `D = 256`, each vector occupies `256 / 2 + 4 = 132` bytes versus `512`
//! bytes in BF16 (`3.88x` compression) while dispersing heavy-tailed `20x`
//! channel outliers across the entire `D`-dimensional vector.

use anyhow::{Result, bail, ensure};
use half::bf16;

/// Supported head dimensions (`K * 32` for `K in {2, 4, 6, 8, 10, 16}`).
pub const SUPPORTED_DIMS: [usize; 6] = [64, 128, 192, 256, 320, 512];

/// Warp width of each orthonormal Walsh-Hadamard butterfly block.
pub const WHT_LANES: usize = 32;

/// Normalization factor `1 / sqrt(32)` making the 32-lane butterfly orthonormal.
pub const INV_SQRT_32: f32 = std::f32::consts::FRAC_1_SQRT_2 * 0.25;

/// Self-describing 8-byte stream magic prepended to `wht_int4` swap KV images.
pub const SWAP_WHT_INT4_MAGIC: [u8; 8] = *b"ATSWHT4\x01";

/// Host/disk swap KV compression mode controlled by `ATLAS_SWAP_KV_QUANT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SwapKvQuant {
    /// Store KV blocks verbatim on swap-out (default when unset).
    #[default]
    None,
    /// Compress BF16 KV slabs with `wht_int4` (`D/2 + 4` bytes per `D`-vector).
    WhtInt4,
}

impl SwapKvQuant {
    /// Canonical lowercase configuration token.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::WhtInt4 => "wht_int4",
        }
    }
}

impl std::fmt::Display for SwapKvQuant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for SwapKvQuant {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        parse_swap_kv_quant(Some(s))
    }
}

/// Parse an optional `ATLAS_SWAP_KV_QUANT` string (`None` -> [`SwapKvQuant::None`]).
///
/// # Errors
///
/// Fails closed if `raw` is `Some(...)` and not `"none"` or `"wht_int4"` (case-insensitive).
pub fn parse_swap_kv_quant(raw: Option<&str>) -> Result<SwapKvQuant> {
    let Some(val) = raw else {
        return Ok(SwapKvQuant::None);
    };
    let trimmed = val.trim();
    if trimmed.eq_ignore_ascii_case("none") {
        Ok(SwapKvQuant::None)
    } else if trimmed.eq_ignore_ascii_case("wht_int4") {
        Ok(SwapKvQuant::WhtInt4)
    } else {
        bail!("invalid ATLAS_SWAP_KV_QUANT {val:?}: expected 'none' or 'wht_int4'")
    }
}

/// Resolve and validate `ATLAS_SWAP_KV_QUANT` from the process environment.
///
/// # Errors
///
/// Fails closed if `ATLAS_SWAP_KV_QUANT` is non-UTF-8 or holds an unrecognized value.
pub fn resolve_swap_kv_quant_from_env() -> Result<SwapKvQuant> {
    match std::env::var("ATLAS_SWAP_KV_QUANT") {
        Err(std::env::VarError::NotPresent) => Ok(SwapKvQuant::None),
        Err(std::env::VarError::NotUnicode(_)) => {
            bail!("ATLAS_SWAP_KV_QUANT must be valid UTF-8")
        }
        Ok(val) => parse_swap_kv_quant(Some(&val)),
    }
}

/// Returns `true` when `head_dim` is supported by `wht_int4` (`{64, 128, 192, 256, 320, 512}`).
#[inline]
#[must_use]
pub const fn supports_dim(head_dim: usize) -> bool {
    matches!(head_dim, 64 | 128 | 192 | 256 | 320 | 512)
}

/// Compressed byte size (`D / 2 + 4`) for one `head_dim`-element vector.
#[inline]
#[must_use]
pub const fn packet_bytes(head_dim: usize) -> usize {
    head_dim / 2 + 4
}

/// Deterministic Rademacher sign `s_i in {-1.0, +1.0}` for coordinate `idx`.
///
/// Matches `wht_int4_sign` in `kernels/gb10/common/wht_int4_kv_sm120.cu` bit-for-bit.
#[inline]
#[must_use]
pub const fn rademacher_sign(idx: usize) -> f32 {
    let mut x = (idx as u32).wrapping_add(1).wrapping_mul(0x9E37_79B1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    if (x & 1) != 0 { -1.0 } else { 1.0 }
}

#[inline]
fn wht32_butterfly_only(block: &mut [f32; WHT_LANES]) {
    let mut stride = 1usize;
    while stride < WHT_LANES {
        let step = stride * 2;
        let mut i = 0usize;
        while i < WHT_LANES {
            for j in 0..stride {
                let a = block[i + j];
                let b = block[i + j + stride];
                block[i + j] = a + b;
                block[i + j + stride] = a - b;
            }
            i += step;
        }
        stride <<= 1;
    }
    for v in block.iter_mut() {
        *v *= INV_SQRT_32;
    }
}

/// In-place forward 32-lane randomized Walsh-Hadamard transform on `block`.
pub fn wht32_forward_inplace(block: &mut [f32; WHT_LANES], base_idx: usize) {
    for (lane, v) in block.iter_mut().enumerate() {
        *v *= rademacher_sign(base_idx + lane);
    }
    wht32_butterfly_only(block);
}

/// In-place inverse 32-lane randomized Walsh-Hadamard transform on `block`.
pub fn wht32_inverse_inplace(block: &mut [f32; WHT_LANES], base_idx: usize) {
    wht32_butterfly_only(block);
    for (lane, v) in block.iter_mut().enumerate() {
        *v *= rademacher_sign(base_idx + lane);
    }
}

/// Symmetric orthonormal involution (`M^T = M`, `M^2 = I`) across a lane's `K = D / 32` elements.
///
/// Mirrors `wht_mix_lane_regs<K>` in `kernels/gb10/common/wht_int4_kv_sm120.cu`.
fn mix_lane_regs(regs: &mut [f32]) {
    let k = regs.len();
    if k.is_power_of_two() {
        let mut s = 1usize;
        while s < k {
            let step = s * 2;
            let mut i = 0usize;
            while i < k {
                for j in 0..s {
                    let u = regs[i + j];
                    let w = regs[i + j + s];
                    regs[i + j] = u + w;
                    regs[i + j + s] = u - w;
                }
                i += step;
            }
            s <<= 1;
        }
        let inv = 1.0 / (k as f32).sqrt();
        for v in regs.iter_mut() {
            *v *= inv;
        }
    } else {
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for pair in regs.chunks_exact_mut(2) {
            let u = pair[0];
            let w = pair[1];
            pair[0] = (u + w) * inv_sqrt_2;
            pair[1] = (u - w) * inv_sqrt_2;
        }
        let m = k / 2;
        let two_over_m = 2.0 / (m as f32);
        let mut sum_even = 0.0f32;
        let mut sum_odd = 0.0f32;
        for g in 0..m {
            sum_even += regs[2 * g];
            sum_odd += regs[2 * g + 1];
        }
        sum_even *= two_over_m;
        sum_odd *= two_over_m;
        for g in 0..m {
            regs[2 * g] = sum_even - regs[2 * g];
            regs[2 * g + 1] = sum_odd - regs[2 * g + 1];
        }
    }
}

/// Forward orthonormal randomized WHT across all `D` elements (`D in SUPPORTED_DIMS`).
pub fn wht_forward_vec(input: &[f32], out: &mut [f32]) {
    let d = input.len();
    assert!(
        supports_dim(d),
        "unsupported wht_int4 dimension {d}: expected one of {SUPPORTED_DIMS:?}"
    );
    assert_eq!(
        out.len(),
        d,
        "wht_forward_vec output length mismatch: got {}, expected {d}",
        out.len()
    );
    let k_per_lane = d / WHT_LANES;
    let mut lane_regs = [[0.0f32; 16]; WHT_LANES];
    for (lane, regs) in lane_regs.iter_mut().enumerate() {
        for (k, slot) in regs[..k_per_lane].iter_mut().enumerate() {
            let idx = k * WHT_LANES + lane;
            *slot = input[idx] * rademacher_sign(idx);
        }
        mix_lane_regs(&mut regs[..k_per_lane]);
    }
    for k in 0..k_per_lane {
        let mut blk = [0.0f32; WHT_LANES];
        for (lane, &regs) in lane_regs.iter().enumerate() {
            blk[lane] = regs[k];
        }
        wht32_butterfly_only(&mut blk);
        out[k * WHT_LANES..(k + 1) * WHT_LANES].copy_from_slice(&blk);
    }
}

/// Inverse orthonormal randomized WHT across all `D` elements (`D in SUPPORTED_DIMS`).
pub fn wht_inverse_vec(rotated: &[f32], out: &mut [f32]) {
    let d = rotated.len();
    assert!(
        supports_dim(d),
        "unsupported wht_int4 dimension {d}: expected one of {SUPPORTED_DIMS:?}"
    );
    assert_eq!(
        out.len(),
        d,
        "wht_inverse_vec output length mismatch: got {}, expected {d}",
        out.len()
    );
    let k_per_lane = d / WHT_LANES;
    let mut lane_regs = [[0.0f32; 16]; WHT_LANES];
    for k in 0..k_per_lane {
        let mut blk = [0.0f32; WHT_LANES];
        blk.copy_from_slice(&rotated[k * WHT_LANES..(k + 1) * WHT_LANES]);
        wht32_butterfly_only(&mut blk);
        for (lane, regs) in lane_regs.iter_mut().enumerate() {
            regs[k] = blk[lane];
        }
    }
    for (lane, regs) in lane_regs.iter_mut().enumerate() {
        mix_lane_regs(&mut regs[..k_per_lane]);
        for (k, &val) in regs[..k_per_lane].iter().enumerate() {
            let idx = k * WHT_LANES + lane;
            out[idx] = val * rademacher_sign(idx);
        }
    }
}

/// Quantize one `f32` vector (`D in {64, 128, 192, 256, 320, 512}`) into `out_packet`
/// (`D / 2 + 4` bytes), returning the stored `f32` scale.
///
/// # Errors
///
/// Returns an error if `input.len()` is unsupported, `out_packet` is undersized,
/// or `input` contains non-finite values.
pub fn quantize_vec_f32(input: &[f32], out_packet: &mut [u8]) -> Result<f32> {
    let d = input.len();
    ensure!(
        supports_dim(d),
        "unsupported wht_int4 dimension {d}: expected one of {SUPPORTED_DIMS:?}"
    );
    let needed = packet_bytes(d);
    ensure!(
        out_packet.len() >= needed,
        "wht_int4 output packet too small: got {} bytes, need {needed}",
        out_packet.len()
    );
    ensure!(
        input.iter().all(|v| v.is_finite()),
        "wht_int4 input contains non-finite value"
    );

    let input_amax = input.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if input_amax == 0.0 {
        out_packet[..4].copy_from_slice(&0.0f32.to_le_bytes());
        out_packet[4..needed].fill(0x88);
        return Ok(0.0);
    }

    // Pre-scale to unit max amplitude in f64 before WHT so neither large finite
    // inputs (e.g. [±1e37; 64]) overflow the unnormalized butterfly nor tiny normal
    // inputs (e.g. [2e-38, 1e-38, 0..]) overflow `7.0 / cand_max` into binary collapse.
    let inv_input_amax = 1.0_f64 / f64::from(input_amax);
    let mut norm_in = [0.0f32; 512];
    for (dst, &src) in norm_in[..d].iter_mut().zip(input.iter()) {
        *dst = (f64::from(src) * inv_input_amax) as f32;
    }

    let mut rotated = [0.0f32; 512];
    wht_forward_vec(&norm_in[..d], &mut rotated[..d]);

    let amax = rotated[..d].iter().fold(0.0f32, |m, &y| m.max(y.abs()));
    if amax == 0.0 {
        out_packet[..4].copy_from_slice(&0.0f32.to_le_bytes());
        out_packet[4..needed].fill(0x88);
        return Ok(0.0);
    }

    let mut best_err = f32::INFINITY;
    let mut best_scale_norm = amax / 7.0;
    let mut best_inv = 7.0 / amax;
    for alpha in [0.72f32, 0.84, 1.0] {
        let cand_max = amax * alpha;
        let inv_s = 7.0 / cand_max;
        let mut sum_yq = 0.0f32;
        let mut sum_qq = 0.0f32;
        for &y in &rotated[..d] {
            let q = (y * inv_s).round_ties_even().clamp(-7.0, 7.0);
            sum_yq = y.mul_add(q, sum_yq);
            sum_qq = q.mul_add(q, sum_qq);
        }
        let sc = if sum_qq > 0.0 {
            sum_yq / sum_qq
        } else {
            cand_max / 7.0
        };
        let mut err = 0.0f32;
        for &y in &rotated[..d] {
            let q = (y * inv_s).round_ties_even().clamp(-7.0, 7.0);
            let diff = y - q * sc;
            err = diff.mul_add(diff, err);
        }
        if err < best_err {
            best_err = err;
            best_scale_norm = sc;
            best_inv = inv_s;
        }
    }

    let best_scale =
        (f64::from(best_scale_norm) * f64::from(input_amax)).clamp(0.0, f64::from(f32::MAX)) as f32;
    out_packet[..4].copy_from_slice(&best_scale.to_le_bytes());
    let nibbles = &mut out_packet[4..needed];
    for (m, byte_out) in nibbles.iter_mut().enumerate() {
        let q_lo = (rotated[2 * m] * best_inv)
            .round_ties_even()
            .clamp(-7.0, 7.0) as i8;
        let q_hi = (rotated[2 * m + 1] * best_inv)
            .round_ties_even()
            .clamp(-7.0, 7.0) as i8;
        let u_lo = ((q_lo + 8) as u8) & 0x0F;
        let u_hi = ((q_hi + 8) as u8) & 0x0F;
        *byte_out = u_lo | (u_hi << 4);
    }

    Ok(best_scale)
}

/// Dequantize one `wht_int4` packet (`D / 2 + 4` bytes) back into `out` (`D` floats).
///
/// # Errors
///
/// Returns an error if `head_dim` is unsupported, buffer lengths mismatch, or
/// the stored `f32` scale is negative or non-finite.
pub fn dequantize_vec_f32(packet: &[u8], head_dim: usize, out: &mut [f32]) -> Result<()> {
    ensure!(
        supports_dim(head_dim),
        "unsupported wht_int4 dimension {head_dim}: expected one of {SUPPORTED_DIMS:?}"
    );
    let needed = packet_bytes(head_dim);
    ensure!(
        packet.len() >= needed,
        "wht_int4 packet truncated: got {} bytes, need {needed}",
        packet.len()
    );
    ensure!(
        out.len() == head_dim,
        "wht_int4 output length mismatch: got {}, expected {head_dim}",
        out.len()
    );

    let scale = f32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]);
    ensure!(
        scale.is_finite() && scale >= 0.0,
        "invalid wht_int4 packet scale {scale}"
    );
    if scale == 0.0 {
        out.fill(0.0);
        return Ok(());
    }

    let nibbles = &packet[4..needed];
    let mut rotated_q = [0.0f32; 512];
    for (pair, &packed) in nibbles.iter().enumerate() {
        let q_lo = (i32::from(packed & 0x0F) - 8).clamp(-7, 7) as f32;
        let q_hi = (i32::from((packed >> 4) & 0x0F) - 8).clamp(-7, 7) as f32;
        rotated_q[2 * pair] = q_lo;
        rotated_q[2 * pair + 1] = q_hi;
    }
    wht_inverse_vec(&rotated_q[..head_dim], out);
    let scale_f64 = f64::from(scale);
    let max_f64 = f64::from(f32::MAX);
    for v in out.iter_mut() {
        let scaled = (f64::from(*v) * scale_f64).clamp(-max_f64, max_f64);
        *v = scaled as f32;
    }

    Ok(())
}

/// Quantize one BF16 vector (`D` elements) into `out_packet` (`D / 2 + 4` bytes).
///
/// # Errors
///
/// Propagates validation errors from [`quantize_vec_f32`].
pub fn quantize_vec_bf16(input: &[bf16], out_packet: &mut [u8]) -> Result<f32> {
    let d = input.len();
    ensure!(
        supports_dim(d),
        "unsupported wht_int4 dimension {d}: expected one of {SUPPORTED_DIMS:?}"
    );
    let mut f32_buf = [0.0f32; 512];
    for (dst, &src) in f32_buf[..d].iter_mut().zip(input.iter()) {
        *dst = src.to_f32();
    }
    quantize_vec_f32(&f32_buf[..d], out_packet)
}

/// Dequantize one `wht_int4` packet (`D / 2 + 4` bytes) into `out` (`D` BF16 elements).
///
/// # Errors
///
/// Propagates validation errors from [`dequantize_vec_f32`].
pub fn dequantize_vec_bf16(packet: &[u8], head_dim: usize, out: &mut [bf16]) -> Result<()> {
    ensure!(
        supports_dim(head_dim),
        "unsupported wht_int4 dimension {head_dim}: expected one of {SUPPORTED_DIMS:?}"
    );
    ensure!(
        out.len() == head_dim,
        "wht_int4 bf16 output length mismatch: got {}, expected {head_dim}",
        out.len()
    );
    let mut f32_buf = [0.0f32; 512];
    dequantize_vec_f32(packet, head_dim, &mut f32_buf[..head_dim])?;
    let bf16_max = bf16::MAX.to_f32();
    for (dst, &src) in out.iter_mut().zip(f32_buf[..head_dim].iter()) {
        *dst = bf16::from_f32(src.clamp(-bf16_max, bf16_max));
    }
    Ok(())
}

/// Compress a contiguous slab of little-endian BF16 vectors (`[num_vecs, head_dim]`)
/// into `out` (`num_vecs * (head_dim / 2 + 4)` bytes).
///
/// # Errors
///
/// Fails closed if `head_dim` is unsupported or `bf16_bytes.len()` is not an integer
/// multiple of `head_dim * 2`.
pub fn quantize_bf16_slab_bytes(
    bf16_bytes: &[u8],
    head_dim: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        supports_dim(head_dim),
        "unsupported wht_int4 slab head_dim {head_dim}: expected one of {SUPPORTED_DIMS:?}"
    );
    let vec_bf16_bytes = head_dim * 2;
    ensure!(
        bf16_bytes.len().is_multiple_of(vec_bf16_bytes),
        "BF16 slab length {} is not a multiple of vector byte size {vec_bf16_bytes}",
        bf16_bytes.len()
    );
    let num_vecs = bf16_bytes.len() / vec_bf16_bytes;
    let pkt_len = packet_bytes(head_dim);
    out.clear();
    out.resize(num_vecs * pkt_len, 0u8);

    let mut f32_vec = [0.0f32; 512];
    for (v_idx, raw_vec) in bf16_bytes.chunks_exact(vec_bf16_bytes).enumerate() {
        for (i, pair) in raw_vec.chunks_exact(2).enumerate() {
            f32_vec[i] = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
        }
        quantize_vec_f32(
            &f32_vec[..head_dim],
            &mut out[v_idx * pkt_len..(v_idx + 1) * pkt_len],
        )?;
    }
    Ok(())
}

/// Decompress a `wht_int4` slab (`num_vecs * (head_dim / 2 + 4)` bytes) back into
/// little-endian BF16 bytes (`num_vecs * head_dim * 2` bytes).
///
/// # Errors
///
/// Fails closed if `head_dim` is unsupported, `compressed` length mismatches, or any
/// packet header contains an invalid scale.
pub fn dequantize_bf16_slab_bytes(
    compressed: &[u8],
    num_vecs: usize,
    head_dim: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        supports_dim(head_dim),
        "unsupported wht_int4 slab head_dim {head_dim}: expected one of {SUPPORTED_DIMS:?}"
    );
    let pkt_len = packet_bytes(head_dim);
    let expected_in = num_vecs
        .checked_mul(pkt_len)
        .ok_or_else(|| anyhow::anyhow!("wht_int4 slab input size overflow"))?;
    ensure!(
        compressed.len() == expected_in,
        "wht_int4 slab byte length mismatch: got {}, expected {expected_in}",
        compressed.len()
    );
    let vec_bf16_bytes = head_dim * 2;
    let expected_out = num_vecs
        .checked_mul(vec_bf16_bytes)
        .ok_or_else(|| anyhow::anyhow!("wht_int4 slab output size overflow"))?;
    out.clear();
    out.resize(expected_out, 0u8);

    let mut f32_vec = [0.0f32; 512];
    let bf16_max = bf16::MAX.to_f32();
    for v_idx in 0..num_vecs {
        let pkt = &compressed[v_idx * pkt_len..(v_idx + 1) * pkt_len];
        dequantize_vec_f32(pkt, head_dim, &mut f32_vec[..head_dim])?;
        let dst = &mut out[v_idx * vec_bf16_bytes..(v_idx + 1) * vec_bf16_bytes];
        for (i, &val) in f32_vec[..head_dim].iter().enumerate() {
            let bytes = bf16::from_f32(val.clamp(-bf16_max, bf16_max)).to_le_bytes();
            dst[2 * i] = bytes[0];
            dst[2 * i + 1] = bytes[1];
        }
    }
    Ok(())
}

/// Reference unrotated symmetric INT4 (`q in [-7, +7]`, `scale = amax / 7.0`) round-trip.
#[must_use]
pub fn naive_symmetric_int4_roundtrip_f32(input: &[f32]) -> Vec<f32> {
    let amax = input.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if amax == 0.0 {
        return vec![0.0; input.len()];
    }
    let scale = amax / 7.0;
    let inv_scale = 7.0 / amax;
    input
        .iter()
        .map(|&v| (v * inv_scale).round_ties_even().clamp(-7.0, 7.0) * scale)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_norm(v: &[f32]) -> f32 {
        v.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    fn l2_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x - y;
                d * d
            })
            .sum::<f32>()
            .sqrt()
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        let denom = l2_norm(a) * l2_norm(b);
        if denom > 0.0 { dot / denom } else { 1.0 }
    }

    #[test]
    fn wht_is_orthonormal_and_exact_inverse_across_all_supported_dims() {
        for base in [0usize, 32, 128, 256, 480] {
            let orig: [f32; WHT_LANES] =
                std::array::from_fn(|i| ((base + i * 17 + 3) as f32 * 0.137).sin() * 4.2);
            let mut work = orig;
            wht32_forward_inplace(&mut work, base);
            assert!(
                (l2_norm(&orig) - l2_norm(&work)).abs() < 1e-4,
                "Parseval norm preservation failed at base={base}"
            );
            wht32_inverse_inplace(&mut work, base);
            for i in 0..WHT_LANES {
                assert!(
                    (orig[i] - work[i]).abs() < 1e-5,
                    "inverse mismatch at base={base} lane={i}: orig={} got={}",
                    orig[i],
                    work[i]
                );
            }
        }

        for &d in &SUPPORTED_DIMS {
            let orig: Vec<f32> = (0..d)
                .map(|i| ((i * 29 + d) as f32 * 0.093).sin() * 3.7)
                .collect();
            let mut rot = vec![0.0f32; d];
            let mut inv = vec![0.0f32; d];
            wht_forward_vec(&orig, &mut rot);
            assert!(
                (l2_norm(&orig) - l2_norm(&rot)).abs() < 1e-3,
                "full Parseval norm preservation failed at D={d}"
            );
            wht_inverse_vec(&rot, &mut inv);
            for i in 0..d {
                assert!(
                    (orig[i] - inv[i]).abs() < 1e-4,
                    "full inverse mismatch at D={d} i={i}: {} vs {}",
                    orig[i],
                    inv[i]
                );
            }
        }
    }

    #[test]
    fn packet_sizing_and_all_supported_dims_roundtrip() {
        // D=256: 132 B vs 512 B BF16 = 3.87878...x (~3.88x) compression.
        assert_eq!(packet_bytes(256), 132);
        let ratio_256 = (256.0 * 2.0) / (packet_bytes(256) as f64);
        assert!(
            ratio_256 > 3.87 && ratio_256 < 3.89,
            "ratio_256={ratio_256}"
        );

        for &d in &SUPPORTED_DIMS {
            assert!(supports_dim(d));
            assert_eq!(packet_bytes(d) % 4, 0, "packet size must stay 4B-aligned");
            let mut x: Vec<f32> = (0..d)
                .map(|i| ((i * 23 + d) as f32 * 0.071).cos() * 0.8)
                .collect();
            x[d / 4] = 16.0;
            let mut pkt = vec![0u8; packet_bytes(d)];
            let scale = quantize_vec_f32(&x, &mut pkt).expect("quantize");
            assert!(scale > 0.0);
            let mut recon = vec![0.0f32; d];
            dequantize_vec_f32(&pkt, d, &mut recon).expect("dequantize");
            let rel = l2_err(&x, &recon) / l2_norm(&x);
            let cos = cosine_similarity(&x, &recon);
            assert!(rel < 0.11, "D={d} rel_l2={rel}");
            assert!(cos > 0.994, "D={d} cos_sim={cos}");
        }
        assert!(!supports_dim(0));
        assert!(!supports_dim(96));
        assert!(!supports_dim(1024));
    }

    #[test]
    fn heavy_tailed_20x_outlier_channels_beat_naive_int4_by_over_3_5x() {
        // Deterministic Box-Muller N(0, 1) generator + 20x heavy-tailed RoPE/sink
        // outlier channel pairs `(c, c + 128)` at `D = 256`.
        let d = 256usize;
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_u01 = || -> f32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            ((u as f32) + 0.5) / ((1u32 << 24) as f32)
        };

        for trial in 0..16usize {
            let mut x = Vec::with_capacity(d);
            while x.len() < d {
                let u1 = next_u01();
                let u2 = next_u01();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = std::f32::consts::TAU * u2;
                x.push(r * theta.cos());
                x.push(r * theta.sin());
            }
            let ch0 = (trial * 7 + 3) % 128;
            let ch1 = ch0 + 128;
            x[ch0] = 20.0;
            x[ch1] = -19.2;

            let naive_recon = naive_symmetric_int4_roundtrip_f32(&x);
            let err_naive = l2_err(&x, &naive_recon);

            let mut pkt = vec![0u8; packet_bytes(d)];
            quantize_vec_f32(&x, &mut pkt).expect("wht_int4 quantize");
            let mut wht_recon = vec![0.0f32; d];
            dequantize_vec_f32(&pkt, d, &mut wht_recon).expect("wht_int4 dequantize");
            let err_wht = l2_err(&x, &wht_recon);

            let improvement = err_naive / err_wht;
            let rel_l2 = err_wht / l2_norm(&x);
            let cos_sim = cosine_similarity(&x, &wht_recon);

            assert!(
                improvement >= 3.5,
                "trial {trial}: expected >= 3.5x L2 improvement over naive INT4, got {improvement:.3}x (naive={err_naive:.4}, wht={err_wht:.4})"
            );
            assert!(
                rel_l2 < 0.11,
                "trial {trial}: expected rel_l2 < 0.11, got {rel_l2:.4}"
            );
            assert!(
                cos_sim > 0.994,
                "trial {trial}: expected cos_sim > 0.994, got {cos_sim:.5}"
            );
        }
    }

    #[test]
    fn bf16_slab_roundtrip_and_zero_vector_and_validation() {
        let head_dim = 256usize;
        let num_vecs = 8usize;
        let mut bf16_slab = Vec::with_capacity(num_vecs * head_dim * 2);
        for v in 0..num_vecs {
            for i in 0..head_dim {
                let val = if v == 0 {
                    0.0
                } else {
                    ((v * 97 + i * 13) as f32 * 0.051).sin() * 3.0
                };
                bf16_slab.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
            }
        }

        let mut compressed = Vec::new();
        quantize_bf16_slab_bytes(&bf16_slab, head_dim, &mut compressed).expect("compress slab");
        assert_eq!(compressed.len(), num_vecs * 132);

        let mut restored = Vec::new();
        dequantize_bf16_slab_bytes(&compressed, num_vecs, head_dim, &mut restored)
            .expect("decompress slab");
        assert_eq!(restored.len(), bf16_slab.len());
        // Vector 0 was all-zeros and must round-trip to exact +0.0.
        assert!(restored[..head_dim * 2].iter().all(|&b| b == 0));

        // Corrupt scale (-1.0) must fail closed.
        let mut bad = compressed.clone();
        bad[..4].copy_from_slice(&(-1.0f32).to_le_bytes());
        assert!(dequantize_bf16_slab_bytes(&bad, num_vecs, head_dim, &mut restored).is_err());

        // SwapKvQuant parser validation.
        assert_eq!(parse_swap_kv_quant(None).unwrap(), SwapKvQuant::None);
        assert_eq!(
            parse_swap_kv_quant(Some("none")).unwrap(),
            SwapKvQuant::None
        );
        assert_eq!(
            parse_swap_kv_quant(Some("wht_int4")).unwrap(),
            SwapKvQuant::WhtInt4
        );
        assert!(parse_swap_kv_quant(Some("")).is_err());
        assert!(parse_swap_kv_quant(Some("fp8")).is_err());
    }

    #[test]
    fn extreme_large_and_tiny_normal_inputs_quantize_and_dequantize_cleanly() {
        // (a) Large constructive finite BF16-range vector [±1e37; 64]: previously
        // overflowed the WHT butterfly to +Inf scale and caused dequantize to fail.
        let mut big = [0.0f32; 64];
        for (i, slot) in big.iter_mut().enumerate() {
            *slot = 1.0e37 * rademacher_sign(i);
        }
        let mut pkt = [0u8; 36];
        let scale = quantize_vec_f32(&big, &mut pkt).expect("quantize big finite vector");
        assert!(scale.is_finite() && scale > 0.0, "scale={scale}");
        let mut recon = [0.0f32; 64];
        dequantize_vec_f32(&pkt, 64, &mut recon).expect("dequantize big packet");
        assert!(recon.iter().all(|v| v.is_finite()));
        for (a, b) in big.iter().zip(recon.iter()) {
            let rel = (f64::from(*a) - f64::from(*b)).abs() / f64::from(*a).abs();
            assert!(rel < 0.05, "a={a:e}, b={b:e}, rel={rel}");
        }

        // Even constructive ±f32::MAX must produce a finite-scale packet accepted by dequantize.
        let mut max_vec = [0.0f32; 64];
        for (i, slot) in max_vec.iter_mut().enumerate() {
            *slot = f32::MAX * rademacher_sign(i);
        }
        let sc_max = quantize_vec_f32(&max_vec, &mut pkt).expect("quantize f32::MAX");
        assert!(sc_max.is_finite() && sc_max > 0.0);
        dequantize_vec_f32(&pkt, 64, &mut recon).expect("dequantize must accept packet");

        // (b) Tiny normal BF16 vector [2e-38, 1e-38, 0..]: previously overflowed
        // `7.0 / cand_max` to +Inf and collapsed all nibbles to {-7, 0, +7}.
        let mut small = [0.0f32; 64];
        small[0] = 2.0e-38;
        small[1] = 1.0e-38;
        let sc_small = quantize_vec_f32(&small, &mut pkt).expect("quantize tiny normal");
        assert!(sc_small.is_finite() && sc_small > 0.0);
        let mut intermediate = 0usize;
        for &b in &pkt[4..36] {
            let q0 = (b & 0x0F) as i8 - 8;
            let q1 = (b >> 4) as i8 - 8;
            if (1..=6).contains(&q0.abs()) {
                intermediate += 1;
            }
            if (1..=6).contains(&q1.abs()) {
                intermediate += 1;
            }
        }
        assert!(
            intermediate > 0,
            "tiny normal input must retain intermediate INT4 quantization levels"
        );
        dequantize_vec_f32(&pkt, 64, &mut recon).expect("dequantize tiny normal");
        assert!(recon.iter().all(|v| v.is_finite()));
        assert!((recon[0] - small[0]).abs() < 5.0e-39);
        assert!((recon[1] - small[1]).abs() < 5.0e-39);
    }

    #[test]
    fn dequantize_vec_bf16_rejects_head_dim_over_512_without_panicking() {
        let packet = vec![0u8; packet_bytes(1024)];
        let mut out = vec![bf16::ZERO; 1024];
        let err = dequantize_vec_bf16(&packet, 1024, &mut out)
            .expect_err("head_dim = 1024 must return Err rather than panicking on slice index");
        assert!(err.to_string().contains("unsupported wht_int4 dimension"));
    }

    #[test]
    fn dequantize_clamps_extreme_valid_scale_packet_to_finite_f32_and_bf16() {
        // Witness from P2-15: scale = f32::MAX with all +7 nibbles (0xFF) previously produced ±Inf.
        let mut packet = vec![0xFFu8; packet_bytes(64)];
        packet[..4].copy_from_slice(&f32::MAX.to_le_bytes());

        let mut f32_out = [0.0f32; 64];
        dequantize_vec_f32(&packet, 64, &mut f32_out).expect("valid finite scale succeeds");
        assert!(
            f32_out.iter().all(|v| v.is_finite()),
            "dequantize_vec_f32 must never emit non-finite values"
        );

        let mut bf16_out = [bf16::ZERO; 64];
        dequantize_vec_bf16(&packet, 64, &mut bf16_out).expect("bf16 dequantize succeeds");
        assert!(
            bf16_out.iter().all(|v| v.is_finite()),
            "dequantize_vec_bf16 must never emit non-finite BF16 values"
        );

        let mut slab_out = Vec::new();
        dequantize_bf16_slab_bytes(&packet, 1, 64, &mut slab_out).expect("slab dequantize");
        for pair in slab_out.chunks_exact(2) {
            let v = bf16::from_le_bytes([pair[0], pair[1]]);
            assert!(
                v.is_finite(),
                "dequantize_bf16_slab_bytes must never emit non-finite BF16 values"
            );
        }
    }

    #[test]
    #[should_panic(expected = "unsupported wht_int4 dimension")]
    fn wht_forward_vec_rejects_unsupported_dim() {
        let input = vec![0.0f32; 96];
        let mut out = vec![0.0f32; 96];
        wht_forward_vec(&input, &mut out);
    }

    #[test]
    #[should_panic(expected = "unsupported wht_int4 dimension")]
    fn wht_inverse_vec_rejects_unsupported_dim() {
        let input = vec![0.0f32; 96];
        let mut out = vec![0.0f32; 96];
        wht_inverse_vec(&input, &mut out);
    }
}
