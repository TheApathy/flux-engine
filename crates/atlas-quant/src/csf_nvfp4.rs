// SPDX-License-Identifier: AGPL-3.0-only

//! Lossless `CSF` (`Compressed Scale Factor`) and combined `DFloat4 + CSF` codec for `NVFP4`.
//!
//! Compresses per-16 `UE4M3`/`E4M3` block scales via palette/row-delta canonical Huffman coding
//! and combines with `dfloat4`'s 15-state `E2M1` nibble-pair entropy coding for bit-exact `NVFP4`.

use thiserror::Error;

use crate::dfloat4::{
    CanonicalCode, DFLOAT4_MAX_E2M1_CODE_BITS, DFLOAT4_MAX_SCALE_CODE_BITS, DFLOAT4_PAIR_SYMBOLS,
    DFloat4Error, NVFP4_GROUP_SIZE, NvFp4Tensor, build_bounded_huffman_lengths,
    pack_e2m1_pair_symbol, unpack_e2m1_pair_symbol,
};

const CSF_HEADER_BYTES: usize = 16;
const DFLOAT4_CSF_HEADER_BYTES: usize = 24;

/// Errors returned by [`CsfScaleCodec`] and [`Dfloat4CsfCodec`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum CsfNvFp4Error {
    /// Underlying `NVFP4` / `DFloat4` tensor error.
    #[error(transparent)]
    DFloat4(#[from] DFloat4Error),
    /// Scale grid dimensions are zero, overflow, or disagree with buffer length.
    #[error("invalid scale buffer: {0}")]
    InvalidInput(&'static str),
    /// Codebook, palette, or bitstream failed structural validation.
    #[error("corrupt csf/dfloat4 bitstream: {0}")]
    CorruptBitstream(&'static str),
}

/// Strategy used by [`CsfScaleCodec`] to model `UE4M3`/`E4M3` block scales.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CsfScaleMode {
    /// Picks whichever of direct palette or row-modal-delta palette is smaller.
    #[default]
    Auto,
    /// Maps unique scale bytes directly to a compact palette before Huffman coding.
    DirectPalette,
    /// Subtracts each row's modal scale (mod 256) before palette + Huffman coding.
    RowDeltaPalette,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HuffStream(Vec<u8>, usize, Vec<u8>);

fn build_codes(lens: &[u8], max_b: u8) -> Result<(Vec<CanonicalCode>, u8), CsfNvFp4Error> {
    let bad = CsfNvFp4Error::CorruptBitstream;
    if lens.iter().any(|&l| l > max_b) {
        return Err(bad("codeword > max_bits"));
    }
    let mut act = Vec::new();
    for (s, &l) in lens.iter().enumerate() {
        if l > 0 {
            act.push((l, s));
        }
    }
    let mut codes = vec![CanonicalCode::default(); lens.len()];
    if act.is_empty() || (act.len() == 1 && act[0].0 != 1) {
        return Err(bad("invalid codebook"));
    }
    if act.len() == 1 {
        codes[act[0].1].len = 1;
        return Ok((codes, 0));
    }
    act.sort_unstable();
    let max_u = act[act.len() - 1].0;
    if act.iter().map(|&(l, _)| 1u32 << (max_u - l)).sum::<u32>() != (1u32 << max_u) {
        return Err(bad("Kraft violation"));
    }
    let (mut msb, mut prev) = (0u32, 0u8);
    for &(l, s) in &act {
        msb <<= l - prev;
        let lsb_code = (msb as u16).reverse_bits() >> (16 - l);
        codes[s] = CanonicalCode { lsb_code, len: l };
        msb += 1;
        prev = l;
    }
    Ok((codes, max_u))
}

impl HuffStream {
    fn encode(
        freqs: &[u64],
        max_b: u8,
        syms: impl IntoIterator<Item = usize>,
    ) -> Result<Self, CsfNvFp4Error> {
        let lens = build_bounded_huffman_lengths(freqs, max_b);
        let (codes, max_u) = build_codes(&lens, max_b)?;
        let (mut bytes, mut acc, mut bits, mut bit_len) = (Vec::new(), 0u64, 0u32, 0usize);
        for s in syms
            .into_iter()
            .take(if max_u > 0 { usize::MAX } else { 0 })
        {
            acc |= u64::from(codes[s].lsb_code) << bits;
            bits += u32::from(codes[s].len);
            bit_len += usize::from(codes[s].len);
            while bits >= 8 {
                bytes.push(acc as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            bytes.push(acc as u8);
        }
        Ok(Self(lens, bit_len, bytes))
    }

    fn decode(
        &self,
        max_b: u8,
        count: usize,
        map: impl Fn(usize) -> u8,
    ) -> Result<Vec<u8>, CsfNvFp4Error> {
        let bad = CsfNvFp4Error::CorruptBitstream;
        let (codes, max_u) = build_codes(&self.0, max_b)?;
        if max_u == 0 {
            if self.1 != 0 || !self.2.is_empty() {
                return Err(bad("bad 1-sym stream"));
            }
            let sym = self.0.iter().position(|&l| l > 0).expect("1 active");
            return Ok(vec![map(sym); count]);
        }
        if self.2.len() < self.1.div_ceil(8) {
            return Err(bad("truncated"));
        }
        let lut_len = 1usize << max_u;
        let mut lut = vec![0u16; lut_len];
        for (s, c) in codes.iter().enumerate().filter(|x| x.1.len > 0) {
            let e = (u16::from(c.len) << 8) | u16::from(map(s));
            for i in (usize::from(c.lsb_code)..lut_len).step_by(1usize << c.len) {
                lut[i] = e;
            }
        }
        let (mut out, mut pos, mut acc, mut bits, mut read) =
            (Vec::with_capacity(count), 0, 0u64, 0u32, 0);
        for _ in 0..count {
            while bits < u32::from(max_u) && pos < self.2.len() {
                acc |= u64::from(self.2[pos]) << bits;
                bits += 8;
                pos += 1;
            }
            let e = lut[(acc as usize) & (lut_len - 1)];
            let l = (e >> 8) as u32;
            if l == 0 || read + (l as usize) > self.1 {
                return Err(bad("bad codeword"));
            }
            out.push(e as u8);
            acc >>= l;
            bits = bits.saturating_sub(l);
            read += l as usize;
        }
        (read == self.1).then_some(out).ok_or(bad("trailing bits"))
    }
}

/// Losslessly compressed per-16 `UE4M3`/`E4M3` block scale factors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsfCompressedScales {
    rows: usize,
    groups: usize,
    row_bases: Vec<u8>,
    palette: Vec<u8>,
    stream: HuffStream,
}

impl CsfCompressedScales {
    /// Concrete mode stored (`RowDeltaPalette` if row bases are stored, else `DirectPalette`).
    #[must_use]
    pub fn mode(&self) -> CsfScaleMode {
        let i = usize::from(self.row_bases.is_empty());
        [CsfScaleMode::RowDeltaPalette, CsfScaleMode::DirectPalette][i]
    }
    /// Serialized compressed bytes (header, row bases, palette, code lengths, bitstream).
    #[must_use]
    pub fn encoded_bytes(&self) -> usize {
        let m = CSF_HEADER_BYTES + self.row_bases.len() + self.palette.len();
        m + self.stream.0.len() + self.stream.2.len()
    }
    /// Compressed-to-raw scale size ratio (`encoded_bytes / raw_bytes`).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        self.encoded_bytes() as f64 / (self.rows * self.groups).max(1) as f64
    }
}

/// Lossless `CSF` (`Compressed Scale Factor`) codec for per-16 `UE4M3`/`E4M3` scales.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CsfScaleCodec(CsfScaleMode);

impl CsfScaleCodec {
    /// Creates a [`CsfScaleCodec`] configured with `mode`.
    #[must_use]
    pub const fn new(mode: CsfScaleMode) -> Self {
        Self(mode)
    }
    /// Losslessly compresses row-major per-16 scale bytes (`[rows, groups]`).
    /// # Errors: returns [`CsfNvFp4Error::InvalidInput`] on invalid shape or length mismatch.
    pub fn encode(
        &self,
        scales: &[u8],
        rows: usize,
        groups: usize,
    ) -> Result<CsfCompressedScales, CsfNvFp4Error> {
        if rows.checked_mul(groups).filter(|&t| t > 0) != Some(scales.len()) {
            return Err(CsfNvFp4Error::InvalidInput("invalid scale shape or length"));
        }
        match self.0 {
            CsfScaleMode::DirectPalette => encode_scales(scales, rows, groups, false),
            CsfScaleMode::RowDeltaPalette => encode_scales(scales, rows, groups, true),
            CsfScaleMode::Auto => {
                let d = encode_scales(scales, rows, groups, false)?;
                let r = encode_scales(scales, rows, groups, true)?;
                Ok(if r.encoded_bytes() < d.encoded_bytes() {
                    r
                } else {
                    d
                })
            }
        }
    }
    /// Losslessly decodes [`CsfCompressedScales`] back to exact byte-for-byte scales.
    /// # Errors: returns [`CsfNvFp4Error::CorruptBitstream`] if codebook or stream is invalid.
    pub fn decode(&self, c: &CsfCompressedScales) -> Result<Vec<u8>, CsfNvFp4Error> {
        let bad = CsfNvFp4Error::CorruptBitstream;
        let Some(n) = c.rows.checked_mul(c.groups).filter(|&t| t > 0) else {
            return Err(bad("invalid count"));
        };
        if c.palette.is_empty() || c.palette.len() > 256 || c.palette.len() != c.stream.0.len() {
            return Err(bad("invalid palette"));
        }
        let mut out = c
            .stream
            .decode(DFLOAT4_MAX_SCALE_CODE_BITS, n, |s| c.palette[s])?;
        if !c.row_bases.is_empty() {
            if c.row_bases.len() != c.rows {
                return Err(bad("row_bases mismatch"));
            }
            for (row, &b) in out.chunks_exact_mut(c.groups).zip(&c.row_bases) {
                row.iter_mut().for_each(|d| *d = b.wrapping_add(*d));
            }
        }
        Ok(out)
    }
}

fn encode_scales(
    scales: &[u8],
    rows: usize,
    groups: usize,
    delta: bool,
) -> Result<CsfCompressedScales, CsfNvFp4Error> {
    let (mut row_bases, mut buf) = (Vec::new(), Vec::new());
    let vals = if delta {
        for row in scales.chunks_exact(groups) {
            let mut h = [0u32; 256];
            row.iter().for_each(|&v| h[usize::from(v)] += 1);
            let m = (0u8..=255).max_by_key(|&i| h[usize::from(i)]).unwrap_or(0);
            row_bases.push(m);
            buf.extend(row.iter().map(|&v| v.wrapping_sub(m)));
        }
        buf.as_slice()
    } else {
        scales
    };
    let (mut freqs, mut palette, mut pf, mut map) =
        ([0u64; 256], Vec::new(), Vec::new(), [0u8; 256]);
    vals.iter().for_each(|&v| freqs[usize::from(v)] += 1);
    for (v, &c) in freqs.iter().enumerate().filter(|x| *x.1 > 0) {
        map[v] = palette.len() as u8;
        palette.push(v as u8);
        pf.push(c);
    }
    let syms = vals.iter().map(|&v| usize::from(map[usize::from(v)]));
    let stream = HuffStream::encode(&pf, DFLOAT4_MAX_SCALE_CODE_BITS, syms)?;
    Ok(CsfCompressedScales {
        rows,
        groups,
        row_bases,
        palette,
        stream,
    })
}

/// Telemetry comparing raw `NVFP4`, scale-only `CSF`, and full `DFloat4 + CSF`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressionReport {
    /// Raw uncompressed `NVFP4` bytes (`packed_e2m1 + scales_ue4m3 + 4`).
    pub raw_bytes: usize,
    /// Total `NVFP4` bytes with scale-only `CSF` compression.
    pub scale_compressed_bytes: usize,
    /// Total `NVFP4` bytes with combined `DFloat4` nibbles + `CSF` scales compression.
    pub full_compressed_bytes: usize,
    /// Ratio `scale_compressed_bytes / raw_bytes`.
    pub scale_only_ratio: f64,
    /// Ratio `full_compressed_bytes / raw_bytes`.
    pub full_ratio: f64,
}

/// Combined lossless `DFloat4` (`E2M1` pairs) + `CSF` (`UE4M3` block scales) tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfloat4CsfCompressedTensor {
    n: usize,
    k: usize,
    s2: f32,
    scales: CsfCompressedScales,
    nibbles: HuffStream,
}

impl Dfloat4CsfCompressedTensor {
    /// Compressed `CSF` per-16 block scales.
    #[must_use]
    pub const fn scales(&self) -> &CsfCompressedScales {
        &self.scales
    }
    /// Builds a [`CompressionReport`] comparing raw `NVFP4`, scale-only `CSF`, and `DFloat4 + CSF`.
    #[must_use]
    pub fn report(&self) -> CompressionReport {
        let (p, sc) = (self.n * (self.k / 2), self.scales.encoded_bytes());
        let raw_bytes = p + self.n * (self.k / NVFP4_GROUP_SIZE) + 4;
        let scale_compressed_bytes = p + sc + 4;
        let active = self.nibbles.0.iter().filter(|&&l| l > 0).count();
        let tbl = (active * 2 + 2).min(self.nibbles.0.len());
        let full_compressed_bytes = DFLOAT4_CSF_HEADER_BYTES + tbl + self.nibbles.2.len() + sc;
        let d = raw_bytes.max(1) as f64;
        CompressionReport {
            raw_bytes,
            scale_compressed_bytes,
            full_compressed_bytes,
            scale_only_ratio: scale_compressed_bytes as f64 / d,
            full_ratio: full_compressed_bytes as f64 / d,
        }
    }
}

/// Combined lossless `DFloat4 + CSF` codec compressing both `E2M1` nibbles and `UE4M3` scales.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dfloat4CsfCodec(CsfScaleCodec);

impl Dfloat4CsfCodec {
    /// Creates a [`Dfloat4CsfCodec`] with `scale_mode` for its `CSF` scale sub-codec.
    #[must_use]
    pub const fn new(scale_mode: CsfScaleMode) -> Self {
        Self(CsfScaleCodec::new(scale_mode))
    }
    /// Losslessly compresses both `E2M1` nibble pairs and per-16 `UE4M3` scales.
    /// # Errors: returns [`CsfNvFp4Error`] on invalid scales or canonical Huffman failure.
    pub fn encode(&self, t: &NvFp4Tensor) -> Result<Dfloat4CsfCompressedTensor, CsfNvFp4Error> {
        let (n, k, s2, p) = (t.n(), t.k(), t.weight_scale_2(), t.packed_e2m1());
        let scales = self.0.encode(t.scales_ue4m3(), n, k / NVFP4_GROUP_SIZE)?;
        let mut freqs = [0u64; DFLOAT4_PAIR_SYMBOLS];
        for &b in p {
            freqs[usize::from(pack_e2m1_pair_symbol(b))] += 1;
        }
        let syms = p.iter().map(|&b| usize::from(pack_e2m1_pair_symbol(b)));
        let nibbles = HuffStream::encode(&freqs, DFLOAT4_MAX_E2M1_CODE_BITS, syms)?;
        Ok(Dfloat4CsfCompressedTensor {
            n,
            k,
            s2,
            scales,
            nibbles,
        })
    }
    /// Decodes a [`Dfloat4CsfCompressedTensor`] back to its bit-exact canonical [`NvFp4Tensor`].
    /// # Errors: returns [`CsfNvFp4Error`] if either compressed stream fails validation.
    pub fn decode(&self, c: &Dfloat4CsfCompressedTensor) -> Result<NvFp4Tensor, CsfNvFp4Error> {
        let scales = self.0.decode(&c.scales)?;
        let nb =
            c.n.checked_mul(c.k / 2)
                .ok_or(CsfNvFp4Error::CorruptBitstream("overflow"))?;
        let dec = |s| unpack_e2m1_pair_symbol(s as u8);
        let packed = c.nibbles.decode(DFLOAT4_MAX_E2M1_CODE_BITS, nb, dec)?;
        Ok(NvFp4Tensor::try_new(c.n, c.k, packed, scales, c.s2)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfloat4::f32_to_ue4m3_rn;

    fn rnd(s: &mut u64) -> f32 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (*s ^ (*s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (((z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB) >> 40) as f32) / 16_777_216.0
    }
    fn gauss(s: &mut u64) -> f32 {
        (-2.0 * rnd(s).max(1e-7).ln()).sqrt() * (std::f32::consts::TAU * rnd(s)).cos()
    }
    fn assert_exact(a: &NvFp4Tensor, b: &NvFp4Tensor) {
        assert_eq!(a.canonicalize(), b.canonicalize());
        let it = a.dequantize_f32().into_iter().zip(b.dequantize_f32());
        it.for_each(|(x, y)| assert_eq!(x.to_bits(), y.to_bits()));
    }

    #[test]
    fn csf_scales_and_dfloat4_csf_bit_exact_and_savings() {
        let (mut s, rows, groups, n, k) = (0xC5F0_2026_0001u64, 128, 64, 128, 1024);
        let sc: Vec<u8> = (0..rows * groups)
            .map(|i| {
                let g = 0.02f32 * (1.0 + (((i / groups) % 16) as f32) * 0.6);
                f32_to_ue4m3_rn(g * (1.0 + 0.12 * gauss(&mut s)).max(0.05) * 120.0)
            })
            .collect();
        let enc_m = |m| CsfScaleCodec::new(m).encode(&sc, rows, groups).unwrap();
        let (c, d, r, a) = (
            CsfScaleCodec::default(),
            enc_m(CsfScaleMode::DirectPalette),
            enc_m(CsfScaleMode::RowDeltaPalette),
            enc_m(CsfScaleMode::Auto),
        );
        [&d, &r, &a]
            .into_iter()
            .for_each(|e| assert_eq!(c.decode(e).unwrap(), sc));
        assert!(r.encoded_bytes() < d.encoded_bytes() && a.compression_ratio() < 0.50);
        assert_eq!(a.mode(), CsfScaleMode::RowDeltaPalette);
        let u = c.encode(&vec![0x3Cu8; 2048], 64, 32).unwrap();
        assert!(c.decode(&u).unwrap() == vec![0x3Cu8; 2048] && u.encoded_bytes() < 32);

        let codec = Dfloat4CsfCodec::default();
        let g: Vec<f32> = (0..n * k).map(|_| gauss(&mut s) * 0.02).collect();
        let l: Vec<f32> = (0..n * k)
            .map(|i| {
                let u = rnd(&mut s) - 0.5;
                let sgn = if u < 0.0 { -1.0 } else { 1.0 };
                -sgn * (1.0 - 2.0 * u.abs().min(0.499_999)).ln()
                    * if i % 16 == 0 { 0.14 } else { 0.012 }
            })
            .collect();
        let t3 = NvFp4Tensor::quantize_f32_entropy_constrained(&g, n, k, 0.04).unwrap();
        for (nv, sub85) in [
            (NvFp4Tensor::quantize_f32(&g, n, k).unwrap(), false),
            (NvFp4Tensor::quantize_f32(&l, n, k).unwrap(), true),
            (t3, true),
        ] {
            let enc = codec.encode(&nv).unwrap();
            assert_exact(&nv, &codec.decode(&enc).unwrap());
            let rep = enc.report();
            assert!(rep.full_compressed_bytes < rep.scale_compressed_bytes);
            assert!(rep.scale_compressed_bytes < rep.raw_bytes);
            if sub85 {
                let mult = (1.0 - rep.full_ratio) / (1.0 - rep.scale_only_ratio);
                assert!(rep.full_ratio <= 0.85 && mult >= 2.0);
            }
        }
        let mut p = vec![0x88u8; 2048];
        p.iter_mut().step_by(3).for_each(|b| *b = 0x78);
        let raw = NvFp4Tensor::try_new(32, 128, p, vec![0x42; 256], 0.125).unwrap();
        let mut enc = codec.encode(&raw).unwrap();
        assert_exact(&raw, &codec.decode(&enc).unwrap());
        enc.nibbles.2.pop();
        assert!(codec.decode(&enc).is_err() && c.encode(&[1, 2, 3], 2, 2).is_err());
    }
}
