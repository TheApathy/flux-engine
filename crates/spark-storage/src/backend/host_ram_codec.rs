// SPDX-License-Identifier: AGPL-3.0-only

//! Compressed host-tier KV page codec (`HostKvTierCodec`).

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use half::bf16;

pub const NVFP4_GROUP_ELEMS: usize = 16;
pub const NVFP4_GROUP_BYTES: usize = 9;
pub const NVFP4_HEADER_BYTES: usize = 4;
pub const TURBO4_GROUP_ELEMS: usize = 32;
pub const TURBO4_GROUP_BYTES: usize = 18;
pub const TURBO4_HEADER_BYTES: usize = 8;

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const E2M1_BOUNDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

/// Host-tier KV page compression format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HostKvCompression {
    #[default]
    None,
    Nvfp4Block16,
    Turbo4Bit,
}

impl HostKvCompression {
    #[must_use]
    pub const fn element_alignment(self) -> usize {
        match self {
            Self::None => 1,
            Self::Nvfp4Block16 => NVFP4_GROUP_ELEMS,
            Self::Turbo4Bit => TURBO4_GROUP_ELEMS,
        }
    }
}

/// Errors returned by [`HostKvTierCodec`] encoding, decoding, or mode parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostKvCodecError {
    UnalignedElementCount(HostKvCompression, usize, usize),
    DestinationTooSmall(usize, usize),
    InvalidEncodedLength(usize, usize),
    UnknownCompression(String),
}

impl fmt::Display for HostKvCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnalignedElementCount(c, n, a) => write!(f, "{c:?} needs align {a}, got {n}"),
            Self::DestinationTooSmall(req, got) => write!(f, "dst too small: {got} < {req} B"),
            Self::InvalidEncodedLength(exp, got) => write!(f, "encoded len {got} != {exp} B"),
            Self::UnknownCompression(raw) => write!(f, "unknown host KV compression {raw:?}"),
        }
    }
}
impl std::error::Error for HostKvCodecError {}

impl FromStr for HostKvCompression {
    type Err = HostKvCodecError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "bf16" | "raw" => Ok(Self::None),
            "nvfp4" | "nvfp4_block16" | "nvfp4-block16" => Ok(Self::Nvfp4Block16),
            "turbo4" | "turbo4bit" | "turbo4-bit" => Ok(Self::Turbo4Bit),
            _ => Err(HostKvCodecError::UnknownCompression(s.to_string())),
        }
    }
}

/// Measured compression ratio, reconstruction SQNR (dB), and PCIe transfer savings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostTierCompressionStats {
    pub compression: HostKvCompression,
    pub num_elements: usize,
    pub bf16_bytes: usize,
    pub fp8_bytes: usize,
    pub encoded_bytes: usize,
    pub ratio_vs_bf16: f64,
    pub ratio_vs_fp8: f64,
    pub sqnr_db: f64,
    pub pcie_bytes_saved_vs_bf16: usize,
    pub pcie_bytes_saved_vs_fp8: usize,
}

/// Zero-allocation host-tier KV page encoder/decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostKvTierCodec {
    compression: HostKvCompression,
}

impl HostKvTierCodec {
    #[must_use]
    pub const fn new(compression: HostKvCompression) -> Self {
        Self { compression }
    }
    #[must_use]
    pub const fn compression(&self) -> HostKvCompression {
        self.compression
    }
    pub fn encoded_byte_len(&self, n: usize) -> Result<usize, HostKvCodecError> {
        let (c, a) = (self.compression, self.compression.element_alignment());
        if !n.is_multiple_of(a) {
            return Err(HostKvCodecError::UnalignedElementCount(c, n, a));
        }
        Ok(match c {
            HostKvCompression::None => n * 2,
            HostKvCompression::Nvfp4Block16 if n == 0 => 0,
            HostKvCompression::Nvfp4Block16 => 4 + (n / 16) * NVFP4_GROUP_BYTES,
            HostKvCompression::Turbo4Bit if n == 0 => 0,
            HostKvCompression::Turbo4Bit => 8 + (n / 32) * TURBO4_GROUP_BYTES,
        })
    }
    pub fn encode_bf16_page(
        &self,
        src: &[bf16],
        dst: &mut [u8],
    ) -> Result<usize, HostKvCodecError> {
        let need = self.encoded_byte_len(src.len())?;
        if dst.len() < need {
            return Err(HostKvCodecError::DestinationTooSmall(need, dst.len()));
        }
        match self.compression {
            HostKvCompression::None => {
                for (v, o) in src.iter().zip(dst.chunks_exact_mut(2)) {
                    o.copy_from_slice(&v.to_le_bytes());
                }
            }
            HostKvCompression::Nvfp4Block16 if !src.is_empty() => {
                encode_nvfp4(src, &mut dst[..need]);
            }
            HostKvCompression::Turbo4Bit if !src.is_empty() => encode_turbo4(src, &mut dst[..need]),
            _ => {}
        }
        Ok(need)
    }
    pub fn decode_to_bf16_page(
        &self,
        src: &[u8],
        dst: &mut [bf16],
    ) -> Result<usize, HostKvCodecError> {
        let exp = self.encoded_byte_len(dst.len())?;
        if src.len() != exp {
            return Err(HostKvCodecError::InvalidEncodedLength(exp, src.len()));
        }
        match self.compression {
            HostKvCompression::None => {
                for (c, o) in src.chunks_exact(2).zip(dst.iter_mut()) {
                    *o = bf16::from_le_bytes([c[0], c[1]]);
                }
            }
            HostKvCompression::Nvfp4Block16 if !dst.is_empty() => decode_nvfp4(src, dst),
            HostKvCompression::Turbo4Bit if !dst.is_empty() => decode_turbo4(src, dst),
            _ => {}
        }
        Ok(dst.len())
    }
    #[must_use]
    pub fn measure_stats(
        &self,
        orig: &[bf16],
        enc: &[u8],
        rec: &[bf16],
    ) -> HostTierCompressionStats {
        let (n, eb) = (orig.len(), enc.len());
        let (b16, f8, den) = (n * 2, n, eb.max(1) as f64);
        HostTierCompressionStats {
            compression: self.compression,
            num_elements: n,
            bf16_bytes: b16,
            fp8_bytes: f8,
            encoded_bytes: eb,
            ratio_vs_bf16: if eb == 0 { 1.0 } else { b16 as f64 / den },
            ratio_vs_fp8: if eb == 0 { 1.0 } else { f8 as f64 / den },
            sqnr_db: sqnr_db(orig, rec),
            pcie_bytes_saved_vs_bf16: b16.saturating_sub(eb),
            pcie_bytes_saved_vs_fp8: f8.saturating_sub(eb),
        }
    }
}

/// Signal-to-quantization-noise ratio in decibels (`10 * log10(sum(x^2) / sum((x - y)^2))`).
#[must_use]
pub fn sqnr_db(original: &[bf16], reconstructed: &[bf16]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (&o, &r) in original.iter().zip(reconstructed.iter()) {
        let ov = f64::from(o.to_f32());
        sig += ov * ov;
        err += (ov - f64::from(r.to_f32())).powi(2);
    }
    if err == 0.0 {
        return f64::INFINITY;
    }
    if sig == 0.0 {
        return 0.0;
    }
    10.0 * (sig / err).log10()
}

fn clean_f32(v: bf16) -> f32 {
    let f = v.to_f32();
    if f.is_finite() { f } else { 0.0 }
}

fn e4m3fn_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|b| {
            let s = if (b >> 7) == 0 { 1.0f32 } else { -1.0f32 };
            let (exp, mant) = (((b >> 3) & 0xF) as i32, (b & 0x7) as f32);
            match (exp, b & 0x7) {
                (0, 0) => 0.0,
                (0, _) => s * mant * 2.0f32.powi(-9),
                (0xF, 0x7) => f32::NAN,
                _ => s * 2.0f32.powi(exp - 7) * (1.0 + mant / 8.0),
            }
        })
    })
}

fn nearest_e4m3_pos(val: f32, lut: &[f32; 256]) -> u8 {
    let p = lut[1..=126].partition_point(|&v| v < val).min(125) + 1;
    let pick_prev = p > 1 && (val - lut[p - 1]).abs() <= (lut[p] - val).abs();
    (p - usize::from(pick_prev)) as u8
}

fn nearest_e4m3_signed(val: f32, lut: &[f32; 256]) -> u8 {
    if val == 0.0 || !val.is_finite() {
        0
    } else {
        nearest_e4m3_pos(val.abs(), lut) | if val < 0.0 { 0x80 } else { 0 }
    }
}

fn quantize_e2m1(scaled: f32) -> u8 {
    let mag = E2M1_BOUNDS.partition_point(|&b| scaled.abs() >= b) as u8;
    mag | (u8::from(scaled.is_sign_negative() && mag != 0) * 0x8)
}

fn encode_nvfp4(src: &[bf16], dst: &mut [u8]) {
    let lut = e4m3fn_lut();
    let pmax = src.iter().map(|&v| clean_f32(v).abs()).fold(0.0, f32::max);
    let gs = if pmax > 0.0 { pmax / 768.0 } else { 1.0 };
    dst[..4].copy_from_slice(&gs.to_le_bytes());
    for (g, chunk) in src.chunks_exact(NVFP4_GROUP_ELEMS).enumerate() {
        let out = &mut dst[4 + g * NVFP4_GROUP_BYTES..][..NVFP4_GROUP_BYTES];
        let vals: [f32; NVFP4_GROUP_ELEMS] = std::array::from_fn(|i| clean_f32(chunk[i]));
        let amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if amax == 0.0 {
            out.fill(0);
            continue;
        }
        let lo = nearest_e4m3_pos((amax / 6.0) * 0.65 / gs, lut);
        let hi = nearest_e4m3_pos((amax / 1.5) * 1.1 / gs, lut).max(lo);
        let (mut best, mut best_mse) = (lo, f32::INFINITY);
        for c in lo..=hi {
            let sc = lut[c as usize] * gs;
            let err: f32 = vals
                .iter()
                .map(|&x| (x - E2M1_LUT[quantize_e2m1(x / sc) as usize] * sc).powi(2))
                .sum();
            if err < best_mse {
                (best, best_mse) = (c, err);
            }
        }
        let inv = 1.0 / (lut[best as usize] * gs);
        for p in 0..8 {
            out[p] = quantize_e2m1(vals[p * 2] * inv) | (quantize_e2m1(vals[p * 2 + 1] * inv) << 4);
        }
        out[8] = best;
    }
}

fn decode_nvfp4(src: &[u8], dst: &mut [bf16]) {
    let lut = e4m3fn_lut();
    let gs = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    for (g, out) in dst.chunks_exact_mut(NVFP4_GROUP_ELEMS).enumerate() {
        let inp = &src[4 + g * NVFP4_GROUP_BYTES..][..NVFP4_GROUP_BYTES];
        if inp[8] == 0 {
            out.fill(bf16::ZERO);
            continue;
        }
        let sc = lut[inp[8] as usize] * gs;
        for (b, pair) in inp[..8].iter().zip(out.chunks_exact_mut(2)) {
            pair[0] = bf16::from_f32(E2M1_LUT[(b & 0x0F) as usize] * sc);
            pair[1] = bf16::from_f32(E2M1_LUT[(b >> 4) as usize] * sc);
        }
    }
}

fn minmax_bf16(c: &[bf16]) -> (f32, f32) {
    c.iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
            let x = clean_f32(v);
            (a.min(x), b.max(x))
        })
}

fn encode_turbo4(src: &[bf16], dst: &mut [u8]) {
    let lut = e4m3fn_lut();
    let (mut pmax, mut mspan) = (0.0f32, 0.0f32);
    for c in src.chunks_exact(TURBO4_GROUP_ELEMS) {
        let (mn, mx) = minmax_bf16(c);
        pmax = pmax.max(mn.abs()).max(mx.abs());
        mspan = mspan.max((mx - mn).max(0.0));
    }
    let g_min = if pmax > 0.0 { pmax / 240.0 } else { 1.0 };
    let g_step = if mspan > 0.0 { mspan / 3600.0 } else { 1.0 };
    dst[0..4].copy_from_slice(&g_min.to_le_bytes());
    dst[4..8].copy_from_slice(&g_step.to_le_bytes());
    for (g, chunk) in src.chunks_exact(TURBO4_GROUP_ELEMS).enumerate() {
        let out = &mut dst[8 + g * TURBO4_GROUP_BYTES..][..TURBO4_GROUP_BYTES];
        let vals: [f32; TURBO4_GROUP_ELEMS] = std::array::from_fn(|i| clean_f32(chunk[i]));
        let (mn_r, mx_r) = minmax_bf16(chunk);
        let mc = nearest_e4m3_signed(mn_r / g_min, lut);
        let mn_q = lut[mc as usize] * g_min;
        let span = (mx_r - mn_q).max(0.0);
        if span == 0.0 {
            out[..16].fill(0);
            (out[16], out[17]) = (mc, 0);
            continue;
        }
        let c0 = nearest_e4m3_pos((span / 15.0) / g_step, lut);
        let (mut best, mut best_mse) = (c0, f32::INFINITY);
        for c in c0.saturating_sub(2).max(1)..=(c0 + 2).min(126) {
            let s = lut[c as usize] * g_step;
            let err: f32 = vals
                .iter()
                .map(|&x| (x - (mn_q + ((x - mn_q) / s).round().clamp(0.0, 15.0) * s)).powi(2))
                .sum();
            if err < best_mse {
                (best, best_mse) = (c, err);
            }
        }
        let inv = 1.0 / (lut[best as usize] * g_step);
        let q = |x: f32| ((x - mn_q) * inv).round().clamp(0.0, 15.0) as u8;
        for p in 0..16 {
            out[p] = q(vals[p * 2]) | (q(vals[p * 2 + 1]) << 4);
        }
        (out[16], out[17]) = (mc, best);
    }
}

fn decode_turbo4(src: &[u8], dst: &mut [bf16]) {
    let lut = e4m3fn_lut();
    let g_min = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    let g_step = f32::from_le_bytes([src[4], src[5], src[6], src[7]]);
    for (g, out) in dst.chunks_exact_mut(TURBO4_GROUP_ELEMS).enumerate() {
        let inp = &src[8 + g * TURBO4_GROUP_BYTES..][..TURBO4_GROUP_BYTES];
        let mn_q = lut[inp[16] as usize] * g_min;
        if inp[17] == 0 {
            out.fill(bf16::from_f32(mn_q));
            continue;
        }
        let step = lut[inp[17] as usize] * g_step;
        for (b, pair) in inp[..16].iter().zip(out.chunks_exact_mut(2)) {
            pair[0] = bf16::from_f32(mn_q + f32::from(b & 0x0F) * step);
            pair[1] = bf16::from_f32(mn_q + f32::from(b >> 4) * step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn roundtrip_ratios_sqnr_and_validation() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_4B17);
        let mut page = Vec::with_capacity(16_384);
        for _ in 0..512 {
            let dc: f32 = StandardNormal.sample(&mut rng);
            page.extend((0..32).map(|_| {
                let n: f32 = StandardNormal.sample(&mut rng);
                bf16::from_f32(dc * 1.4 + n * 0.25)
            }));
        }
        for (mode, min_db) in [
            (HostKvCompression::None, f64::INFINITY),
            (HostKvCompression::Nvfp4Block16, 22.0),
            (HostKvCompression::Turbo4Bit, 28.0),
        ] {
            let c = HostKvTierCodec::new(mode);
            let mut enc = vec![0u8; c.encoded_byte_len(page.len()).unwrap()];
            let mut dec = vec![bf16::ZERO; page.len()];
            assert_eq!(c.encode_bf16_page(&page, &mut enc).unwrap(), enc.len());
            assert_eq!(c.decode_to_bf16_page(&enc, &mut dec).unwrap(), page.len());
            let s = c.measure_stats(&page, &enc, &dec);
            if mode == HostKvCompression::None {
                assert_eq!(page, dec);
            } else {
                let ok = s.ratio_vs_bf16 > 3.55 && s.ratio_vs_fp8 > 1.77 && s.sqnr_db > min_db;
                assert!(ok && s.pcie_bytes_saved_vs_bf16 > 23_000, "{s:?}");
            }
        }
        let nv = HostKvTierCodec::new(HostKvCompression::Nvfp4Block16);
        assert!(nv.encoded_byte_len(15).is_err());
        assert!(
            nv.encode_bf16_page(&[bf16::ZERO; 16], &mut [0u8; 4])
                .is_err()
        );
        let p = str::parse::<HostKvCompression>;
        assert_eq!(p("nvfp4"), Ok(HostKvCompression::Nvfp4Block16));
        assert_eq!(p("turbo4"), Ok(HostKvCompression::Turbo4Bit));
        assert!(p("bad").is_err());
    }
}
