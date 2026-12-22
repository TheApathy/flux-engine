// SPDX-License-Identifier: AGPL-3.0-only

//! FP8 E4M3 activation wire codec and packet layout for multi-GPU TP/EP AllReduce.
//!
//! Opt-in via `ATLAS_TP_FP8_WIRE=1` (or `FLUX_TP_FP8_WIRE=1`).
//! Each 128-element BF16 block is quantized to 128 FP8 E4M3 bytes plus one FP32
//! block scale (`amax / 448.0`), reducing wire traffic by ~1.94x over BF16 while
//! preserving block-local dynamic range.

use anyhow::Result;

/// Number of BF16 activation elements sharing one FP32 scale factor on the wire.
pub const FP8_WIRE_BLOCK_ELEMS: usize = 128;

/// Maximum finite magnitude representable in IEEE/OCP FP8 E4M3 (no Inf, 0x7F/0xFF = NaN).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Byte alignment for packet sections so FP32 scales and FP8 payloads remain 16-byte aligned.
const PACKET_ALIGN: usize = 16;

/// Wire packet geometry for a single rank's FP8-quantized BF16 activation tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8WirePacketLayout {
    /// Number of BF16 elements represented by this packet.
    pub elem_count: usize,
    /// Number of 128-element scaling blocks (`ceil(elem_count / 128)`).
    pub num_blocks: usize,
    /// Byte offset from the start of the packet to the FP8 E4M3 payload (`>= num_blocks * 4`, 16B aligned).
    pub payload_offset: usize,
    /// Total wire packet byte size (16B aligned for contiguous multi-rank AllGather slots).
    pub total_wire_bytes: usize,
}

impl Fp8WirePacketLayout {
    /// Compute the canonical wire packet layout for `bf16_bytes` of BF16 activations.
    ///
    /// # Errors
    /// Returns an error if `bf16_bytes` is odd or arithmetic overflows `usize`.
    pub fn for_bf16_bytes(bf16_bytes: usize) -> Result<Self> {
        anyhow::ensure!(
            bf16_bytes.is_multiple_of(2),
            "fp8_wire: BF16 byte count {bf16_bytes} must be even"
        );
        let elem_count = bf16_bytes / 2;
        if elem_count == 0 {
            return Ok(Self {
                elem_count: 0,
                num_blocks: 0,
                payload_offset: 0,
                total_wire_bytes: 0,
            });
        }
        let num_blocks = elem_count.div_ceil(FP8_WIRE_BLOCK_ELEMS);
        let raw_scales_bytes = num_blocks
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("fp8_wire: scale table byte size overflow"))?;
        let payload_offset = align_up(raw_scales_bytes, PACKET_ALIGN)?;
        let unaligned_total = payload_offset
            .checked_add(elem_count)
            .ok_or_else(|| anyhow::anyhow!("fp8_wire: packet byte size overflow"))?;
        let total_wire_bytes = align_up(unaligned_total, PACKET_ALIGN)?;
        Ok(Self {
            elem_count,
            num_blocks,
            payload_offset,
            total_wire_bytes,
        })
    }

    /// Bandwidth reduction ratio (`bf16_bytes / total_wire_bytes`).
    #[must_use]
    pub fn compression_ratio(self) -> f64 {
        if self.total_wire_bytes == 0 {
            1.0
        } else {
            (self.elem_count as f64 * 2.0) / self.total_wire_bytes as f64
        }
    }
}

fn align_up(value: usize, align: usize) -> Result<usize> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or_else(|| anyhow::anyhow!("fp8_wire: alignment overflow"))
    }
}

/// Resolve whether opt-in FP8 E4M3 TP wire compression is enabled via `ATLAS_TP_FP8_WIRE`
/// or `FLUX_TP_FP8_WIRE`.
#[must_use]
pub fn fp8_wire_enabled() -> bool {
    fp8_wire_enabled_from_lookup(|k| std::env::var(k).ok())
}

/// Pure testable helper for [`fp8_wire_enabled`].
pub fn fp8_wire_enabled_from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> bool {
    env_flag_enabled_from_lookup(&["ATLAS_TP_FP8_WIRE", "FLUX_TP_FP8_WIRE"], &mut lookup)
}

/// Resolve whether direct 4-rank P2P FP8 wire exchange is enabled via `ATLAS_TP_FP8_P2P`
/// or `FLUX_TP_FP8_P2P`.
#[must_use]
pub fn fp8_p2p_wire_enabled() -> bool {
    fp8_p2p_wire_enabled_from_lookup(|k| std::env::var(k).ok())
}

/// Pure testable helper for [`fp8_p2p_wire_enabled`].
pub fn fp8_p2p_wire_enabled_from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> bool {
    env_flag_enabled_from_lookup(&["ATLAS_TP_FP8_P2P", "FLUX_TP_FP8_P2P"], &mut lookup)
}

fn env_flag_enabled_from_lookup(
    keys: &[&str],
    lookup: &mut impl FnMut(&str) -> Option<String>,
) -> bool {
    for key in keys {
        if let Some(raw) = lookup(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                );
            }
        }
    }
    false
}

/// Encode a single finite `f32` value into OCP FP8 E4M3 (`1` sign, `4` exp bias-7, `3` mantissa)
/// with saturation to `±448.0` and NaN-bit scrubbing (`0x7F`/`0xFF` -> `0x7E`/`0xFE`).
#[must_use]
pub fn encode_e4m3(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let sign: u8 = if v.is_sign_negative() { 0x80 } else { 0x00 };
    let mag = v.abs().min(FP8_E4M3_MAX);
    if mag == 0.0 {
        return sign;
    }

    // Subnormal range: mag < 2^-6 = 0.015625; step = 2^-9.
    const MIN_NORMAL: f32 = 0.015_625; // 2^-6
    if mag < MIN_NORMAL {
        let mant = (mag * 512.0).round_ties_even() as u32;
        return if mant >= 8 {
            sign | 0x08 // rounds up to smallest normal (exp=1, mant=0)
        } else {
            sign | (mant as u8)
        };
    }

    let bits = mag.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = bits & 0x7F_FFFF;

    let mut exp = f32_exp + 7; // E4M3 bias = 7
    // Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa (shift = 20).
    let truncated = f32_mant >> 20;
    let remainder = f32_mant & 0xF_FFFF;
    let halfway = 0x8_0000;
    let mut mant = truncated
        + u32::from(remainder > halfway || (remainder == halfway && (truncated & 1) == 1));
    if mant == 8 {
        mant = 0;
        exp += 1;
    }
    if exp >= 15 && mant >= 7 {
        // Clamp to max finite E4M3 (exp=15, mant=6 => 448.0, never 0x7F NaN).
        return sign | 0x7E;
    }
    if exp > 15 {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (mant as u8)
}

/// Decode one OCP FP8 E4M3 byte to `f32`.
#[must_use]
pub fn decode_e4m3(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0 {
        return sign * (mant as f32) * (1.0 / 512.0);
    }
    if exp == 15 && mant == 7 {
        return 0.0; // scrubbed NaN guard
    }
    let significand = 1.0 + (mant as f32) / 8.0;
    let scale = 2.0f32.powi(i32::from(exp) - 7);
    sign * significand * scale
}

/// Quantize a slice of `f32` activations into the canonical FP8 E4M3 wire packet.
pub fn quantize_f32_to_wire_packet(src: &[f32]) -> Result<(Fp8WirePacketLayout, Vec<u8>)> {
    let bf16_bytes = src.len().checked_mul(2).ok_or_else(|| {
        anyhow::anyhow!(
            "fp8_wire: src length {} overflows BF16 byte count",
            src.len()
        )
    })?;
    let layout = Fp8WirePacketLayout::for_bf16_bytes(bf16_bytes)?;
    let mut packet = vec![0u8; layout.total_wire_bytes];
    for blk in 0..layout.num_blocks {
        let start = blk * FP8_WIRE_BLOCK_ELEMS;
        let end = (start + FP8_WIRE_BLOCK_ELEMS).min(src.len());
        let amax = src[start..end]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        let raw_scale = if amax > 0.0 {
            (f64::from(amax) / f64::from(FP8_E4M3_MAX)) as f32
        } else {
            1.0
        };
        let scale = if raw_scale > 0.0 && raw_scale.is_finite() {
            raw_scale
        } else {
            1.0
        };
        let inv_scale = 1.0_f64 / f64::from(scale);
        let s_off = blk * 4;
        packet[s_off..s_off + 4].copy_from_slice(&scale.to_le_bytes());
        for (i, &val) in src[start..end].iter().enumerate() {
            let scaled = if val.is_finite() {
                if raw_scale > 0.0 && raw_scale.is_finite() {
                    (f64::from(val) * inv_scale) as f32
                } else {
                    0.0
                }
            } else if val.is_infinite() {
                if val.is_sign_negative() {
                    -FP8_E4M3_MAX
                } else {
                    FP8_E4M3_MAX
                }
            } else {
                0.0
            };
            packet[layout.payload_offset + start + i] = encode_e4m3(scaled);
        }
    }
    Ok((layout, packet))
}

/// Dequantize one wire packet and accumulate into `dst` (mirroring `fp8_wire_dequant_add_e4m3_to_bf16`).
pub fn dequantize_add_wire_packet(
    dst: &mut [f32],
    packet: &[u8],
    layout: Fp8WirePacketLayout,
) -> Result<()> {
    anyhow::ensure!(
        dst.len() == layout.elem_count,
        "fp8_wire: dst length {} != layout.elem_count {}",
        dst.len(),
        layout.elem_count
    );
    anyhow::ensure!(
        packet.len() >= layout.total_wire_bytes,
        "fp8_wire: packet length {} < expected {}",
        packet.len(),
        layout.total_wire_bytes
    );
    let required_blocks = layout.elem_count.div_ceil(FP8_WIRE_BLOCK_ELEMS);
    anyhow::ensure!(
        layout.num_blocks >= required_blocks,
        "fp8_wire: layout.num_blocks {} < required {}",
        layout.num_blocks,
        required_blocks
    );
    let scale_table_bytes = layout
        .num_blocks
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow::anyhow!("fp8_wire: scale table byte size overflow"))?;
    anyhow::ensure!(
        scale_table_bytes <= layout.payload_offset && scale_table_bytes <= packet.len(),
        "fp8_wire: scale table ({scale_table_bytes} B) exceeds payload_offset ({}) or packet len ({})",
        layout.payload_offset,
        packet.len()
    );
    let payload_end = layout
        .payload_offset
        .checked_add(layout.elem_count)
        .ok_or_else(|| anyhow::anyhow!("fp8_wire: payload_offset + elem_count overflow"))?;
    anyhow::ensure!(
        payload_end <= packet.len(),
        "fp8_wire: payload end ({payload_end}) exceeds packet len ({})",
        packet.len()
    );
    for (idx, acc) in dst.iter_mut().enumerate() {
        let blk = idx / FP8_WIRE_BLOCK_ELEMS;
        let s_off = blk * 4;
        let raw_scale = f32::from_le_bytes([
            packet[s_off],
            packet[s_off + 1],
            packet[s_off + 2],
            packet[s_off + 3],
        ]);
        let scale = if raw_scale.is_finite() {
            raw_scale
        } else {
            0.0
        };
        let q = packet[layout.payload_offset + idx];
        *acc += decode_e4m3(q) * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_layout_geometry_and_compression_ratio() {
        let layout = Fp8WirePacketLayout::for_bf16_bytes(5120 * 2).unwrap();
        assert_eq!(layout.elem_count, 5120);
        assert_eq!(layout.num_blocks, 40);
        assert_eq!(layout.payload_offset, 160);
        assert_eq!(layout.total_wire_bytes, 5280);
        assert!(layout.compression_ratio() > 1.93);

        // Non-multiple-of-128 tail is padded cleanly to 16B alignment.
        let tail = Fp8WirePacketLayout::for_bf16_bytes(130 * 2).unwrap();
        assert_eq!(tail.num_blocks, 2);
        assert_eq!(tail.payload_offset, 16);
        assert_eq!(tail.total_wire_bytes, 160);

        assert!(Fp8WirePacketLayout::for_bf16_bytes(3).is_err());
    }

    #[test]
    fn env_toggle_respects_atlas_and_flux_aliases() {
        assert!(!fp8_wire_enabled_from_lookup(|_| None));
        assert!(fp8_wire_enabled_from_lookup(|k| {
            (k == "ATLAS_TP_FP8_WIRE").then(|| "1".to_string())
        }));
        assert!(fp8_wire_enabled_from_lookup(|k| {
            (k == "FLUX_TP_FP8_WIRE").then(|| "true".to_string())
        }));
        assert!(!fp8_wire_enabled_from_lookup(|k| {
            (k == "ATLAS_TP_FP8_WIRE").then(|| "0".to_string())
        }));
    }

    #[test]
    fn p2p_env_toggle_respects_atlas_and_flux_aliases() {
        assert!(!fp8_p2p_wire_enabled_from_lookup(|_| None));
        assert!(fp8_p2p_wire_enabled_from_lookup(|k| {
            (k == "ATLAS_TP_FP8_P2P").then(|| "1".to_string())
        }));
        assert!(fp8_p2p_wire_enabled_from_lookup(|k| {
            (k == "FLUX_TP_FP8_P2P").then(|| "yes".to_string())
        }));
        assert!(fp8_p2p_wire_enabled_from_lookup(|k| {
            (k == "FLUX_TP_FP8_P2P").then(|| "ON".to_string())
        }));
        assert!(!fp8_p2p_wire_enabled_from_lookup(|k| {
            (k == "ATLAS_TP_FP8_P2P").then(|| "0".to_string())
        }));
        // Explicit ATLAS_TP_FP8_P2P=0 takes precedence over FLUX_TP_FP8_P2P=1.
        assert!(!fp8_p2p_wire_enabled_from_lookup(|k| match k {
            "ATLAS_TP_FP8_P2P" => Some("0".to_string()),
            "FLUX_TP_FP8_P2P" => Some("1".to_string()),
            _ => None,
        }));
    }

    #[test]
    fn tp4_prefill_48mib_bf16_packet_geometry() {
        // 4096 tokens x 6144 hidden x 2 bytes (BF16) = 48 MiB.
        let bf16_bytes = 4096 * 6144 * 2;
        assert_eq!(bf16_bytes, 48 * 1024 * 1024);
        let layout = Fp8WirePacketLayout::for_bf16_bytes(bf16_bytes).unwrap();
        assert_eq!(layout.elem_count, 4096 * 6144);
        assert_eq!(layout.num_blocks, (4096 * 6144) / FP8_WIRE_BLOCK_ELEMS);
        // Fits comfortably in 32 MiB send buffer and 128 MiB TP=4 recv buffer (both 3-slot P2P and 4-slot AllGather).
        let send_cap = 32 * 1024 * 1024;
        let tp4_recv_cap = 4 * send_cap;
        assert!(
            layout.total_wire_bytes <= send_cap,
            "48 MiB BF16 wire packet ({} B) must fit in 32 MiB send buffer",
            layout.total_wire_bytes
        );
        assert!(
            layout.total_wire_bytes * 4 <= tp4_recv_cap,
            "4x 48 MiB BF16 wire packets ({} B) must fit in 128 MiB TP=4 recv buffer",
            layout.total_wire_bytes * 4
        );
        assert!(layout.compression_ratio() > 1.93);
    }

    #[test]
    fn four_rank_fp8_wire_allreduce_roundtrip_accuracy() {
        let n = 1024;
        let ranks: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                (0..n)
                    .map(|i| {
                        let phase = (r as f32 + 1.0) * 0.017;
                        ((i as f32) * phase + (r as f32)).sin() * (2.0 + r as f32 * 0.5)
                    })
                    .collect()
            })
            .collect();

        let packets: Vec<(Fp8WirePacketLayout, Vec<u8>)> = ranks
            .iter()
            .map(|v| quantize_f32_to_wire_packet(v).unwrap())
            .collect();

        for (local_rank, local_vals) in ranks.iter().enumerate() {
            let mut reduced = local_vals.clone();
            for (peer, (layout, pkt)) in packets.iter().enumerate() {
                if peer == local_rank {
                    continue;
                }
                dequantize_add_wire_packet(&mut reduced, pkt, *layout).unwrap();
            }

            let mut num_err = 0.0f64;
            let mut den_ref = 0.0f64;
            for (i, &got) in reduced.iter().enumerate() {
                let exact: f32 = ranks.iter().map(|r| r[i]).sum();
                let diff = f64::from(got - exact);
                num_err += diff * diff;
                den_ref += f64::from(exact) * f64::from(exact);
            }
            let rel_l2 = (num_err / den_ref).sqrt();
            assert!(
                rel_l2 < 0.025,
                "rank {local_rank} 4-rank FP8 wire AllReduce relative L2 error too high: {rel_l2}"
            );
        }
    }

    #[test]
    fn e4m3_codec_scrubs_nan_and_preserves_range() {
        assert_eq!(encode_e4m3(1e9) & 0x7F, 0x7E);
        assert_eq!(encode_e4m3(-1e9), 0xFE);
        assert!((decode_e4m3(encode_e4m3(448.0)) - 448.0).abs() < 1e-3);
        assert!((decode_e4m3(encode_e4m3(-12.5)) - (-12.5)).abs() < 1.0);
        assert_eq!(decode_e4m3(0x7F), 0.0);
        assert_eq!(decode_e4m3(0xFF), 0.0);
    }

    #[test]
    fn multi_rank_fp8_wire_allreduce_roundtrip_accuracy() {
        let n = 1024;
        let rank0: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.037).sin() * 3.5).collect();
        let rank1: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.019).cos() * 2.2).collect();
        let rank2: Vec<f32> = (0..n)
            .map(|i| {
                if i % 64 == 0 {
                    18.0
                } else {
                    -0.4 * ((i % 13) as f32 - 6.0)
                }
            })
            .collect();

        let (l1, p1) = quantize_f32_to_wire_packet(&rank1).unwrap();
        let (l2, p2) = quantize_f32_to_wire_packet(&rank2).unwrap();
        assert_eq!(l1, l2);

        let mut reduced = rank0.clone();
        dequantize_add_wire_packet(&mut reduced, &p1, l1).unwrap();
        dequantize_add_wire_packet(&mut reduced, &p2, l2).unwrap();

        let mut num_err = 0.0f64;
        let mut den_ref = 0.0f64;
        for i in 0..n {
            let exact = rank0[i] + rank1[i] + rank2[i];
            let diff = f64::from(reduced[i] - exact);
            num_err += diff * diff;
            den_ref += f64::from(exact) * f64::from(exact);
        }
        let rel_l2 = (num_err / den_ref).sqrt();
        assert!(
            rel_l2 < 0.02,
            "FP8 E4M3 3-rank wire AllReduce relative L2 error too high: {rel_l2}"
        );
    }

    #[test]
    fn tiny_normal_activations_not_wiped_and_nonfinite_isolated() {
        // Normal f32/bf16 values < 1.32e-36 must NOT be wiped to zero.
        let small = [1.0e-36_f32; FP8_WIRE_BLOCK_ELEMS];
        let (layout, pkt) = quantize_f32_to_wire_packet(&small).unwrap();
        let mut dst = vec![0.0f32; small.len()];
        dequantize_add_wire_packet(&mut dst, &pkt, layout).unwrap();
        assert_eq!(dst.iter().filter(|&&v| v > 0.0).count(), small.len());
        for &v in &dst {
            assert!((v - 1.0e-36).abs() < 1.0e-37, "got {v:e}");
        }

        // Single +Inf or NaN must NOT poison the remaining 127 elements to NaN.
        let mut with_inf = [1.0f32; FP8_WIRE_BLOCK_ELEMS];
        with_inf[0] = f32::INFINITY;
        with_inf[1] = f32::NEG_INFINITY;
        with_inf[2] = f32::NAN;
        let (layout2, pkt2) = quantize_f32_to_wire_packet(&with_inf).unwrap();
        let mut dst2 = vec![0.0f32; with_inf.len()];
        dequantize_add_wire_packet(&mut dst2, &pkt2, layout2).unwrap();
        assert!(dst2.iter().all(|v| v.is_finite()), "no NaNs/Infs allowed");
        assert_eq!(dst2[2], 0.0);
        for &v in &dst2[3..] {
            assert!((v - 1.0).abs() < 1e-2, "finite sibling corrupted: {v}");
        }
    }

    #[test]
    fn dequantize_add_rejects_unvalidated_malformed_layout() {
        let mut dst = [0.0f32; 1];
        let packet = [0u8; 4];

        // payload_offset + elem_count exceeds packet len.
        let bad_off = Fp8WirePacketLayout {
            elem_count: 1,
            num_blocks: 1,
            payload_offset: 4,
            total_wire_bytes: 4,
        };
        assert!(dequantize_add_wire_packet(&mut dst, &packet, bad_off).is_err());

        // payload_offset + elem_count overflows usize.
        let overflow_off = Fp8WirePacketLayout {
            elem_count: 1,
            num_blocks: 1,
            payload_offset: usize::MAX,
            total_wire_bytes: 0,
        };
        assert!(dequantize_add_wire_packet(&mut dst, &packet, overflow_off).is_err());

        // scale table overlaps payload_offset / exceeds packet.
        let bad_blocks = Fp8WirePacketLayout {
            elem_count: 1,
            num_blocks: 0,
            payload_offset: 0,
            total_wire_bytes: 1,
        };
        assert!(dequantize_add_wire_packet(&mut dst, &packet, bad_blocks).is_err());
    }

    #[test]
    fn subnormal_rne_and_nonfinite_wire_scale_scrubbed() {
        // Subnormal halfway ties must round to nearest even (IEEE RNE):
        // 0.5 * 2^-9 = 2^-10 -> ties to even 0 (0x00)
        // 1.5 * 2^-9 = 3 * 2^-10 -> ties to even 2 (0x02)
        // 2.5 * 2^-9 = 5 * 2^-10 -> ties to even 2 (0x02)
        assert_eq!(encode_e4m3(2.0_f32.powi(-10)), 0x00);
        assert_eq!(encode_e4m3(-2.0_f32.powi(-10)), 0x80);
        assert_eq!(encode_e4m3(3.0 * 2.0_f32.powi(-10)), 0x02);
        assert_eq!(encode_e4m3(5.0 * 2.0_f32.powi(-10)), 0x02);

        // Non-finite scale in a corrupted wire packet (e.g. +Inf, -Inf, NaN)
        // must scrub to 0.0 instead of computing 0.0 * Inf == NaN.
        let layout = Fp8WirePacketLayout::for_bf16_bytes(4).unwrap();
        for bad_scale in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut pkt = vec![0u8; layout.total_wire_bytes];
            pkt[0..4].copy_from_slice(&bad_scale.to_le_bytes());
            pkt[layout.payload_offset] = 0x00; // 0.0 * Inf would be NaN without scrubbing
            pkt[layout.payload_offset + 1] = encode_e4m3(1.0);
            let mut dst = [1.5f32, -2.5f32];
            dequantize_add_wire_packet(&mut dst, &pkt, layout).unwrap();
            assert_eq!(dst, [1.5f32, -2.5f32]);
        }
    }
}
