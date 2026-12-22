// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #9: Shannon Source Coding — 32-Lane Warp-Parallel tANS (`L = 2048, R = 11`).
//!
//! Provides an `8 KB` SMEM-resident `U32 [2048]` tANS decode table (`qtip.tans_table`) and
//! 32-lane warp-independent tile/warp-strip codecs (`qtip_w{13,2}_tans` + `U32 [N_tiles+1]`
//! byte offsets) matching GPU `SHF.R` (`__funnelshift_r`) LSB-first decoding with zero
//! inter-thread prefix-sum dependencies and `0` bytes global DRAM decompression workspace.

use thiserror::Error;

/// tANS table log2 size (`R = 11`, `L = 2048` entries -> `8 KB` `U32` SMEM LUT).
pub const TANS_LOG2_TABLE: usize = 11;

/// Number of entries in `qtip.tans_table` (`2^11 = 2048`).
pub const TANS_TABLE_SIZE: usize = 1 << TANS_LOG2_TABLE;

/// Number of independent warp lanes per compressed tile (`32`).
pub const TANS_WARP_LANES: usize = 32;

/// Fixed 128-byte tile header: `init_state[32]` (`u16` LE) + `lane_byte_offsets[32]` (`u16` LE).
pub const TANS_TILE_HEADER_BYTES: usize = TANS_WARP_LANES * 4;

/// Mandatory zero tail padding appended to `qtip_w{13,2}_tans` for safe 32-bit `SHF.R` reads.
pub const TANS_TAIL_PAD_BYTES: usize = 8;

/// Errors returned by tANS table construction, encoding, or decoding.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TansError {
    /// Frequency histogram or symbol input is invalid.
    #[error("invalid tANS input: {0}")]
    InvalidInput(&'static str),
    /// Encoded symbol was absent from the tANS codebook (zero frequency).
    #[error("symbol {symbol} has zero frequency in tANS table")]
    MissingSymbol {
        /// Offending byte symbol.
        symbol: u8,
    },
    /// Compressed tile exceeded `u16::MAX` byte offset or failed structural validation.
    #[error("corrupt or oversized tANS stream: {0}")]
    CorruptStream(&'static str),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SymInterval {
    count: u16,
    base_pos: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EncodeStep {
    prev_state: u16,
    nb_bits: u8,
    next_base: u16,
}

/// `R = 11` (`L = 2048`) tANS codebook and `U32 [2048]` GPU SMEM decode table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TansCodebook {
    counts: [u16; 256],
    /// GPU `qtip.tans_table`: `(sym & 0xFF) | ((nb_bits & 0xFF) << 8) | ((next_base & 0xFFFF) << 16)`.
    decode_table: Box<[u32; TANS_TABLE_SIZE]>,
    sym_info: [SymInterval; 256],
    encode_steps: Vec<EncodeStep>,
}

impl TansCodebook {
    /// Normalize an empirical 256-symbol histogram to sum to `2048` and build the tANS tables.
    ///
    /// # Errors
    /// Returns [`TansError::InvalidInput`] if `freqs` is all zeros.
    pub fn from_frequencies(freqs: &[u64; 256]) -> Result<Self, TansError> {
        let total: u128 = freqs.iter().map(|&f| u128::from(f)).sum();
        if total == 0 {
            return Err(TansError::InvalidInput("empty frequency histogram"));
        }
        let mut counts = [0u16; 256];
        let (mut assigned, mut max_sym, mut max_f) = (0usize, 0usize, 0u64);
        for (s, &f) in freqs.iter().enumerate() {
            if f == 0 {
                continue;
            }
            if f > max_f {
                max_f = f;
                max_sym = s;
            }
            let c = (((u128::from(f) * TANS_TABLE_SIZE as u128) / total) as usize)
                .clamp(1, TANS_TABLE_SIZE);
            counts[s] = c as u16;
            assigned += c;
        }
        while assigned < TANS_TABLE_SIZE {
            counts[max_sym] += 1;
            assigned += 1;
        }
        while assigned > TANS_TABLE_SIZE {
            let donor = counts
                .iter()
                .enumerate()
                .filter(|(_, c)| **c > 1)
                .max_by_key(|(_, c)| **c)
                .map(|(s, _)| s)
                .ok_or(TansError::InvalidInput("cannot normalize counts to 2048"))?;
            counts[donor] -= 1;
            assigned -= 1;
        }

        Self::from_normalized_counts(&counts)
    }

    /// Construct directly from normalized counts summing to `2048`.
    ///
    /// # Errors
    /// Returns [`TansError::InvalidInput`] if counts do not sum to `2048`.
    pub fn from_normalized_counts(counts: &[u16; 256]) -> Result<Self, TansError> {
        let sum: usize = counts.iter().map(|&c| usize::from(c)).sum();
        if sum != TANS_TABLE_SIZE {
            return Err(TansError::InvalidInput(
                "normalized tANS counts must sum to 2048",
            ));
        }

        // Spread symbols across 0..2048 with coprime stride 1283 (= 5/8 * 2048 + 3).
        const STEP: usize = 1283;
        let mut state_to_sym = [0u8; TANS_TABLE_SIZE];
        let mut pos = 0usize;
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                state_to_sym[pos] = s as u8;
                pos = (pos + STEP) & (TANS_TABLE_SIZE - 1);
            }
        }
        let mut sym_info = [SymInterval::default(); 256];
        let mut cursor = 0usize;
        for (slot, &c) in sym_info.iter_mut().zip(counts.iter()) {
            *slot = SymInterval {
                count: c,
                base_pos: cursor,
            };
            cursor += usize::from(c);
        }
        let mut encode_steps = vec![
            EncodeStep {
                prev_state: 0,
                nb_bits: 0,
                next_base: 0
            };
            TANS_TABLE_SIZE
        ];
        let mut decode_table = Box::new([0u32; TANS_TABLE_SIZE]);
        let mut occ = [0u16; 256];
        for (state, &sym) in state_to_sym.iter().enumerate() {
            let s = usize::from(sym);
            let k = occ[s];
            occ[s] += 1;
            let y = usize::from(counts[s]) + usize::from(k);
            let floor_log2 = (usize::BITS - 1 - y.leading_zeros()) as usize;
            let nb_bits = (TANS_LOG2_TABLE - floor_log2) as u8;
            let next_base = ((y << nb_bits) - TANS_TABLE_SIZE) as u16;
            decode_table[state] =
                u32::from(sym) | (u32::from(nb_bits) << 8) | (u32::from(next_base) << 16);
            encode_steps[sym_info[s].base_pos + usize::from(k)] = EncodeStep {
                prev_state: state as u16,
                nb_bits,
                next_base,
            };
        }

        Ok(Self {
            counts: *counts,
            decode_table,
            sym_info,
            encode_steps,
        })
    }

    /// Borrow `U32 [2048]` `qtip.tans_table` for GPU SMEM upload.
    #[must_use]
    pub fn decode_table(&self) -> &[u32; TANS_TABLE_SIZE] {
        &self.decode_table
    }

    /// Borrow normalized `[256]` symbol counts (summing to `2048`).
    #[must_use]
    pub const fn counts(&self) -> &[u16; 256] {
        &self.counts
    }

    /// Encode one symbol stream into `(init_state, lsb_first_bytes)`.
    ///
    /// # Errors
    /// Returns [`TansError::MissingSymbol`] if a symbol has zero count.
    pub fn encode_stream(&self, symbols: &[u8]) -> Result<(u16, Vec<u8>), TansError> {
        let mut state: u16 = 0;
        let mut chunks: Vec<(u16, u8)> = Vec::with_capacity(symbols.len());

        for &sym in symbols.iter().rev() {
            let info = self.sym_info[usize::from(sym)];
            if info.count == 0 {
                return Err(TansError::MissingSymbol { symbol: sym });
            }
            // Binary/linear search over sym's c_s intervals partitioning [0, 2048).
            let base = info.base_pos;
            let count = usize::from(info.count);
            let mut found = None;
            for step in &self.encode_steps[base..base + count] {
                let width = 1u16 << step.nb_bits;
                if state >= step.next_base && state < step.next_base + width {
                    let bits = state - step.next_base;
                    found = Some((step.prev_state, bits, step.nb_bits));
                    break;
                }
            }
            let Some((prev_state, bits, nb)) = found else {
                return Err(TansError::CorruptStream("tANS interval partition failure"));
            };
            chunks.push((bits, nb));
            state = prev_state;
        }

        let mut acc = 0u64;
        let mut bit_cnt = 0u32;
        let mut bytes = Vec::new();
        for &(bits, nb) in chunks.iter().rev() {
            acc |= u64::from(bits) << bit_cnt;
            bit_cnt += u32::from(nb);
            while bit_cnt >= 8 {
                bytes.push((acc & 0xFF) as u8);
                acc >>= 8;
                bit_cnt -= 8;
            }
        }
        if bit_cnt > 0 {
            bytes.push((acc & 0xFF) as u8);
        }
        Ok((state, bytes))
    }

    /// Decode `len` symbols from `(init_state, bitstream)` using the exact GPU LUT logic.
    ///
    /// # Errors
    /// Returns [`TansError::CorruptStream`] if `init_state >= 2048` or stream is truncated.
    pub fn decode_stream(
        &self,
        init_state: u16,
        bitstream: &[u8],
        len: usize,
    ) -> Result<Vec<u8>, TansError> {
        decode_stream_with_table(&self.decode_table, init_state, bitstream, len)
    }

    /// Encode 32 lane streams into a 128B-header warp tile (`init_state[32] + lane_byte_offsets[32] + payloads`).
    ///
    /// # Errors
    /// Returns [`TansError`] if a symbol is missing or tile exceeds `u16::MAX` payload bytes.
    pub fn encode_warp_tile(&self, lanes: &[&[u8]; TANS_WARP_LANES]) -> Result<Vec<u8>, TansError> {
        let mut init_states = [0u16; TANS_WARP_LANES];
        let mut lane_offsets = [0u16; TANS_WARP_LANES];
        let mut payload = Vec::new();

        for l in 0..TANS_WARP_LANES {
            let off = payload.len();
            if off > usize::from(u16::MAX) {
                return Err(TansError::CorruptStream("warp tile payload exceeds u16"));
            }
            lane_offsets[l] = off as u16;
            let (st, bytes) = self.encode_stream(lanes[l])?;
            init_states[l] = st;
            payload.extend_from_slice(&bytes);
        }

        let mut out = Vec::with_capacity(TANS_TILE_HEADER_BYTES + payload.len());
        for &st in &init_states {
            out.extend_from_slice(&st.to_le_bytes());
        }
        for &off in &lane_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        Ok(out)
    }
}

/// Decode `len` symbols from a raw `[u32; 2048]` `qtip.tans_table` using 32-bit funnel reads.
///
/// # Errors
/// Returns [`TansError::CorruptStream`] if `init_state >= 2048` or bits are exhausted.
pub fn decode_stream_with_table(
    decode_table: &[u32; TANS_TABLE_SIZE],
    init_state: u16,
    bitstream: &[u8],
    len: usize,
) -> Result<Vec<u8>, TansError> {
    if usize::from(init_state) >= TANS_TABLE_SIZE {
        return Err(TansError::CorruptStream("init_state >= 2048"));
    }
    let mut state = usize::from(init_state);
    let mut out = Vec::with_capacity(len);
    let mut bit_cursor: usize = 0;
    let total_bits = bitstream.len().saturating_mul(8);

    for _ in 0..len {
        let entry = decode_table[state];
        let sym = (entry & 0xFF) as u8;
        let nb = ((entry >> 8) & 0xFF) as usize;
        let next_base = (entry >> 16) as usize;
        if nb > TANS_LOG2_TABLE {
            return Err(TansError::CorruptStream(
                "tANS table entry nb_bits exceeds TANS_LOG2_TABLE",
            ));
        }
        out.push(sym);

        let next_state = if nb > 0 {
            let next_cursor = bit_cursor
                .checked_add(nb)
                .ok_or(TansError::CorruptStream("tANS bit cursor overflow"))?;
            if next_cursor > total_bits {
                return Err(TansError::CorruptStream("unexpected end of tANS bitstream"));
            }
            let byte_idx = bit_cursor >> 3;
            let bit_off = bit_cursor & 7;
            let mut win = 0u32;
            for k in 0..4 {
                if byte_idx + k < bitstream.len() {
                    win |= u32::from(bitstream[byte_idx + k]) << (8 * k);
                }
            }
            let bits = ((win >> bit_off) & ((1u32 << nb) - 1)) as usize;
            bit_cursor = next_cursor;
            next_base
                .checked_add(bits)
                .ok_or(TansError::CorruptStream("tANS next state overflow"))?
        } else {
            next_base
        };
        if next_state >= TANS_TABLE_SIZE {
            return Err(TansError::CorruptStream(
                "tANS table transition state >= 2048",
            ));
        }
        state = next_state;
    }
    Ok(out)
}

/// Decode a 128B-header 32-lane warp tile into 32 lane vectors of `lane_len` symbols each.
///
/// # Errors
/// Returns [`TansError::CorruptStream`] if header/offsets are malformed or truncated.
pub fn decode_warp_tile_with_table(
    decode_table: &[u32; TANS_TABLE_SIZE],
    tile_bytes: &[u8],
    lane_len: usize,
) -> Result<Vec<Vec<u8>>, TansError> {
    if tile_bytes.len() < TANS_TILE_HEADER_BYTES {
        return Err(TansError::CorruptStream("tile shorter than 128B header"));
    }
    let mut init_states = [0u16; TANS_WARP_LANES];
    let mut lane_offsets = [0u16; TANS_WARP_LANES];
    for l in 0..TANS_WARP_LANES {
        init_states[l] = u16::from_le_bytes([tile_bytes[l * 2], tile_bytes[l * 2 + 1]]);
        let off_i = 64 + l * 2;
        lane_offsets[l] = u16::from_le_bytes([tile_bytes[off_i], tile_bytes[off_i + 1]]);
    }
    let payload = &tile_bytes[TANS_TILE_HEADER_BYTES..];
    let mut out = Vec::with_capacity(TANS_WARP_LANES);
    for l in 0..TANS_WARP_LANES {
        let start = usize::from(lane_offsets[l]);
        let end = if l + 1 < TANS_WARP_LANES {
            usize::from(lane_offsets[l + 1])
        } else {
            payload.len()
        };
        if start > end || end > payload.len() {
            return Err(TansError::CorruptStream("invalid lane byte offset"));
        }
        out.push(decode_stream_with_table(
            decode_table,
            init_states[l],
            &payload[start..end],
            lane_len,
        )?);
    }
    Ok(out)
}

/// Encode warp-strip tiles (`n_bursts` bursts of `32 * bytes_per_lane_per_burst` bytes per strip)
/// into `(tans_blob_with_8B_pad, tans_offsets_u32)`.
///
/// # Errors
/// Returns [`TansError`] if buffer lengths mismatch or encoding fails.
pub fn encode_warp_strips(
    codebook: &TansCodebook,
    raw_q: &[u8],
    num_strips: usize,
    bursts_per_strip: usize,
    bytes_per_lane_per_burst: usize,
) -> Result<(Vec<u8>, Vec<u32>), TansError> {
    if num_strips == 0 || bursts_per_strip == 0 || bytes_per_lane_per_burst == 0 {
        return Err(TansError::InvalidInput("strip dimensions must be > 0"));
    }
    let burst_bytes = TANS_WARP_LANES
        .checked_mul(bytes_per_lane_per_burst)
        .ok_or(TansError::InvalidInput("burst_bytes overflow"))?;
    let strip_bytes = bursts_per_strip
        .checked_mul(burst_bytes)
        .ok_or(TansError::InvalidInput("strip_bytes overflow"))?;
    let total_bytes = num_strips
        .checked_mul(strip_bytes)
        .ok_or(TansError::InvalidInput("total_bytes overflow"))?;
    if raw_q.len() != total_bytes {
        return Err(TansError::InvalidInput("raw_q length mismatch"));
    }

    let mut blob = Vec::new();
    let mut offsets = Vec::with_capacity(num_strips + 1);
    offsets.push(0u32);

    let lane_len = bursts_per_strip * bytes_per_lane_per_burst;
    let mut lane_bufs: Vec<Vec<u8>> = (0..TANS_WARP_LANES)
        .map(|_| Vec::with_capacity(lane_len))
        .collect();

    for strip_i in 0..num_strips {
        let strip = &raw_q[strip_i * strip_bytes..(strip_i + 1) * strip_bytes];
        for buf in &mut lane_bufs {
            buf.clear();
        }
        for b in 0..bursts_per_strip {
            let burst = &strip[b * burst_bytes..(b + 1) * burst_bytes];
            for (l, buf) in lane_bufs.iter_mut().enumerate() {
                let s = l * bytes_per_lane_per_burst;
                buf.extend_from_slice(&burst[s..s + bytes_per_lane_per_burst]);
            }
        }
        let lane_slices: [&[u8]; TANS_WARP_LANES] =
            std::array::from_fn(|l| lane_bufs[l].as_slice());
        let tile = codebook.encode_warp_tile(&lane_slices)?;
        blob.extend_from_slice(&tile);
        offsets.push(
            u32::try_from(blob.len())
                .map_err(|_| TansError::CorruptStream("tans blob exceeds u32"))?,
        );
    }
    blob.extend_from_slice(&[0u8; TANS_TAIL_PAD_BYTES]);
    Ok((blob, offsets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SplitMix64;

    #[test]
    fn tans_32_lane_warp_strip_roundtrip_is_bit_exact_and_compresses() {
        let mut rng = SplitMix64::new(0x7A45_0009);
        let num_strips = 4;
        let bursts_per_strip = 16;
        let bytes_per_lane = 12; // e.g., 2 * bits_x2 for bits_x2 = 6
        let strip_bytes = bursts_per_strip * TANS_WARP_LANES * bytes_per_lane;
        let total = num_strips * strip_bytes;

        // Low-entropy peaked QTIP-like byte stream (approx ~5.5 bits/byte entropy).
        let mut raw = vec![0u8; total];
        let mut freqs = [0u64; 256];
        for b in &mut raw {
            let g = rng.next_normal_f64();
            let sym = ((g * 12.0).round() as i32 + 128).clamp(0, 255) as u8;
            *b = sym;
            freqs[usize::from(sym)] += 1;
        }

        let cb = TansCodebook::from_frequencies(&freqs).unwrap();
        // Verify LUT invariants: sum of counts == 2048, every next_base + mask < 2048.
        assert_eq!(
            cb.counts().iter().map(|&c| usize::from(c)).sum::<usize>(),
            2048
        );
        for (s, &entry) in cb.decode_table().iter().enumerate() {
            let (nb, next_base) = ((entry >> 8) & 0xFF, entry >> 16);
            assert!(nb <= 11 && next_base + ((1 << nb) - 1) < 2048, "s={s}");
        }
        let (blob, offsets) =
            encode_warp_strips(&cb, &raw, num_strips, bursts_per_strip, bytes_per_lane).unwrap();
        assert_eq!(offsets.len(), num_strips + 1);
        assert!(blob.len() < (raw.len() * 85) / 100);
        let lane_len = bursts_per_strip * bytes_per_lane;
        let mut recon = Vec::with_capacity(raw.len());
        for s in 0..num_strips {
            let tile = &blob[offsets[s] as usize..offsets[s + 1] as usize];
            let dec_lanes = decode_warp_tile_with_table(cb.decode_table(), tile, lane_len).unwrap();
            for b in 0..bursts_per_strip {
                for lane in &dec_lanes {
                    let off = b * bytes_per_lane;
                    recon.extend_from_slice(&lane[off..off + bytes_per_lane]);
                }
            }
        }
        assert_eq!(recon, raw);
    }

    #[test]
    fn tans_handles_degenerate_single_symbol_stream() {
        let mut freqs = [0u64; 256];
        freqs[42] = 1000;
        let cb = TansCodebook::from_frequencies(&freqs).unwrap();
        let src = vec![42u8; 64];
        let (st, bs) = cb.encode_stream(&src).unwrap();
        let dec = cb.decode_stream(st, &bs, src.len()).unwrap();
        assert_eq!(dec, src);
    }

    #[test]
    fn tans_decode_rejects_corrupt_table_nb_and_oob_state() {
        let mut table = [0u32; TANS_TABLE_SIZE];
        // nb = 64 (> TANS_LOG2_TABLE = 11) must return CorruptStream, not panic on shift.
        table[0] = 64u32 << 8;
        assert!(matches!(
            decode_stream_with_table(&table, 0, &[0u8; 16], 1),
            Err(TansError::CorruptStream(_))
        ));

        // nb = 12 (> 11) also rejected.
        table[0] = 12u32 << 8;
        assert!(matches!(
            decode_stream_with_table(&table, 0, &[0u8; 16], 1),
            Err(TansError::CorruptStream(_))
        ));

        // next_base >= 2048 must return CorruptStream, not panic on OOB index.
        table[0] = (TANS_TABLE_SIZE as u32) << 16;
        assert!(matches!(
            decode_stream_with_table(&table, 0, &[0u8; 4], 2),
            Err(TansError::CorruptStream(_))
        ));

        // next_base + bits >= 2048 must also fail closed.
        table[0] = (1u32 << 8) | (((TANS_TABLE_SIZE as u32) - 1) << 16);
        assert!(matches!(
            decode_stream_with_table(&table, 0, &[0xFFu8; 4], 2),
            Err(TansError::CorruptStream(_))
        ));
    }

    #[test]
    fn tans_from_frequencies_handles_u64_max_sum() {
        let mut freqs = [0u64; 256];
        freqs[0] = u64::MAX;
        freqs[1] = u64::MAX;
        let cb = TansCodebook::from_frequencies(&freqs).expect("u128 total must not overflow");
        assert_eq!(cb.counts()[0], 1024);
        assert_eq!(cb.counts()[1], 1024);
    }
}
