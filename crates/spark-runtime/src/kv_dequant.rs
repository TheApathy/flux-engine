// SPDX-License-Identifier: AGPL-3.0-only

//! Host-side dequantization of paged KV cache blocks → BF16.
//!
//! Used by `--high-speed-swap` Phase 6.2.c to produce BF16 source data for
//! the orchestrator's tile-streaming attention kernel from any of Atlas's
//! quantized KV layouts. The kernel-side packing/scale layouts mirrored
//! here:
//!
//! | Quant   | data bytes/elem | scale        | LUT                             | source kernel                                         |
//! |---------|-----------------|--------------|---------------------------------|-------------------------------------------------------|
//! | BF16    | 2               | none         | identity                        | (direct copy, not in this module)                     |
//! | FP8     | 1 (E4M3)        | tensor       | `e4m3_lut`                      | `reshape_and_cache.cu` / `paged_decode_attn_fp8.cu`   |
//! | NVFP4   | 0.5 (4-bit)     | group (FP8)  | `NVFP4_E2M1_LUT`                | `paged_decode_attn_nvfp4.cu`                          |
//! | Turbo4  | 0.5 (4-bit)     | group (FP8)  | `TURBO4_LUT` (Lloyd-Max 16)     | `paged_decode_attn_turbo4.cu`                         |
//! | Turbo3  | 0.375 (3-bit)   | group (FP8)  | `TURBO3_LUT` (Lloyd-Max 8)      | `paged_decode_attn_turbo3.cu`                         |
//! | Turbo2  | 0.25 (2-bit)    | group (FP8)  | `TURBO2_LUT` (Lloyd-Max 4)      | `paged_decode_attn_turbo2.cu`                         |
//! | Turbo8  | 1 (E4M3)        | group (BF16) | `e4m3_lut`                      | `paged_decode_attn_turbo8.cu`                         |
//!
//! "Group" scales cover 16 elements per group (`NVFP4_GROUP_SIZE`) and are
//! stored in a separate section after the data section within each block:
//! 1-byte FP8 E4M3 scales for NVFP4/Turbo4/Turbo3, and 2-byte BF16 scales for
//! Turbo8. All LUTs match their CUDA-side counterparts byte-for-byte.

use half::bf16;

/// Group size for per-group KV scales (1-byte FP8 for NVFP4/Turbo4/Turbo3;
/// 2-byte BF16 for Turbo8). Matches `NVFP4_GROUP_SIZE` in the per-quant
/// attention kernels.
pub const NVFP4_GROUP_SIZE: usize = 16;

/// E2M1 4-bit codebook (NVFP4). Matches `e2m1_lut_entry` in
/// `kernels/gb10/common/paged_decode_attn_nvfp4.cu`.
pub const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Turbo4 16-level Lloyd-Max codebook. Matches `turbo4_lut_entry` in
/// `kernels/gb10/common/paged_decode_attn_turbo4.cu`.
pub const TURBO4_LUT: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568,
    0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
];

/// Turbo3 8-level Lloyd-Max codebook. Matches `turbo3_lut_entry` in
/// `kernels/gb10/common/paged_decode_attn_turbo3.cu`.
pub const TURBO3_LUT: [f32; 8] = [
    -2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520,
];

/// Turbo2 4-level Lloyd-Max codebook for `N(0, 1)`. Matches `TURBO2_CODEBOOK` in
/// `kernels/gb10/common/reshape_and_cache_turbo.cu` and `turbo2_lut` in
/// `kernels/gb10/common/paged_decode_attn_turbo2.cu`.
pub const TURBO2_LUT: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];

/// Decision boundaries for 2-bit Lloyd-Max quantization (`TURBO2_BOUNDS` in
/// `kernels/gb10/common/reshape_and_cache_turbo.cu`).
pub const TURBO2_BOUNDS: [f32; 3] = [-0.9816, 0.0, 0.9816];

/// Maximum magnitude in [`TURBO2_LUT`] (`TURBO2_MAX` in `reshape_and_cache_turbo.cu`).
pub const TURBO2_MAX: f32 = 1.5104;

/// Sparse-V gating threshold matching `TQ_PLUS_SPARSE_V_THRESHOLD` in
/// `kernels/gb10/common/paged_decode_attn_turbo2.cu`.
pub const TURBO2_SPARSE_V_THRESHOLD: f32 = 1e-3;

/// E4M3 → f32 LUT (256 entries). Built lazily on first use.
pub fn e4m3_lut() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for byte in 0..256u32 {
            let sign_bit = (byte >> 7) & 1;
            let exp = ((byte >> 3) & 0xF) as i32;
            let mant = byte & 0x7;
            let s: f32 = if sign_bit == 0 { 1.0 } else { -1.0 };
            lut[byte as usize] = if exp == 0 {
                if mant == 0 {
                    s * 0.0
                } else {
                    s * (mant as f32) * 2.0f32.powi(-9)
                }
            } else if exp == 0xF && mant == 0x7 {
                f32::NAN
            } else {
                s * 2.0f32.powi(exp - 7) * (1.0 + (mant as f32) / 8.0)
            };
        }
        lut
    })
}

/// Dequant FP8 (E4M3) bytes to BF16, applying a per-tensor scale.
pub fn dequant_fp8_to_bf16(fp8_bytes: &[u8], scale: f32, out: &mut [bf16]) {
    assert_eq!(fp8_bytes.len(), out.len());
    let lut = e4m3_lut();
    for (i, b) in fp8_bytes.iter().enumerate() {
        out[i] = bf16::from_f32(lut[*b as usize] * scale);
    }
}

/// Dequant a 4-bit packed (NVFP4 or Turbo4) KV block to BF16.
///
/// Layout per block:
///   data:   `bs * nkv * (hd / 2)` bytes (2 nibbles/byte).
///   scales: `bs * nkv * (hd / NVFP4_GROUP_SIZE)` bytes (1 FP8 scale per group).
pub fn dequant_4bit_block_to_bf16(
    raw: &[u8],
    bs: usize,
    nkv: usize,
    hd: usize,
    lut: &[f32; 16],
    out: &mut [bf16],
) {
    assert!(hd.is_multiple_of(NVFP4_GROUP_SIZE));
    assert!(hd.is_multiple_of(2));
    let expected_out = bs
        .checked_mul(nkv)
        .and_then(|n| n.checked_mul(hd))
        .expect("dequant_4bit_block_to_bf16 output size overflow");
    assert_eq!(out.len(), expected_out);
    let head_data_bytes = hd / 2;
    let head_scale_bytes = hd / NVFP4_GROUP_SIZE;
    let token_data_stride = nkv
        .checked_mul(head_data_bytes)
        .expect("dequant_4bit_block_to_bf16 data stride overflow");
    let token_scale_stride = nkv
        .checked_mul(head_scale_bytes)
        .expect("dequant_4bit_block_to_bf16 scale stride overflow");
    let data_section_bytes = bs
        .checked_mul(token_data_stride)
        .expect("dequant_4bit_block_to_bf16 data section overflow");
    let scale_section_bytes = bs
        .checked_mul(token_scale_stride)
        .expect("dequant_4bit_block_to_bf16 scale section overflow");
    let required_raw = data_section_bytes
        .checked_add(scale_section_bytes)
        .expect("dequant_4bit_block_to_bf16 raw size overflow");
    assert!(raw.len() >= required_raw);
    let (data, scales) = raw.split_at(data_section_bytes);
    let e4m3 = e4m3_lut();
    for tok in 0..bs {
        for kv_h in 0..nkv {
            let d_off = tok * token_data_stride + kv_h * head_data_bytes;
            let s_off = tok * token_scale_stride + kv_h * head_scale_bytes;
            for byte_idx in 0..head_data_bytes {
                let byte = data[d_off + byte_idx];
                let n0 = (byte & 0x0F) as usize;
                let n1 = ((byte >> 4) & 0x0F) as usize;
                let elem_pair_idx = byte_idx * 2;
                let group_idx = elem_pair_idx / NVFP4_GROUP_SIZE;
                let scale = e4m3[scales[s_off + group_idx] as usize];
                let v0 = lut[n0] * scale;
                let v1 = lut[n1] * scale;
                let out_base = (tok * nkv + kv_h) * hd + elem_pair_idx;
                out[out_base] = bf16::from_f32(v0);
                out[out_base + 1] = bf16::from_f32(v1);
            }
        }
    }
}

/// Dequant a Turbo3 (3-bit packed) KV block to BF16.
///
/// Layout per block:
///   data:   `bs * nkv * (hd * 3 / 8)` bytes — 8 values packed in 3 bytes.
///   scales: `bs * nkv * (hd / NVFP4_GROUP_SIZE)` bytes.
/// Bit packing for 8 vals v0..v7 in 3 bytes b0,b1,b2 (mirrors
/// `turbo3_dot_k_bytes` in `kernels/gb10/common/paged_decode_attn_turbo3.cu`):
///   v0 = b0 & 0x7
///   v1 = (b0 >> 3) & 0x7
///   v2 = ((b0 >> 6) | (b1 << 2)) & 0x7
///   v3 = (b1 >> 1) & 0x7
///   v4 = (b1 >> 4) & 0x7
///   v5 = ((b1 >> 7) | (b2 << 1)) & 0x7
///   v6 = (b2 >> 2) & 0x7
///   v7 = (b2 >> 5) & 0x7
pub fn dequant_turbo3_block_to_bf16(
    raw: &[u8],
    bs: usize,
    nkv: usize,
    hd: usize,
    out: &mut [bf16],
) {
    assert!(hd.is_multiple_of(8));
    assert!(hd.is_multiple_of(NVFP4_GROUP_SIZE));
    let expected_out = bs
        .checked_mul(nkv)
        .and_then(|n| n.checked_mul(hd))
        .expect("dequant_turbo3_block_to_bf16 output size overflow");
    assert_eq!(out.len(), expected_out);
    let head_data_bytes = (hd / 8)
        .checked_mul(3)
        .expect("dequant_turbo3_block_to_bf16 head data overflow");
    let head_scale_bytes = hd / NVFP4_GROUP_SIZE;
    let token_data_stride = nkv
        .checked_mul(head_data_bytes)
        .expect("dequant_turbo3_block_to_bf16 data stride overflow");
    let token_scale_stride = nkv
        .checked_mul(head_scale_bytes)
        .expect("dequant_turbo3_block_to_bf16 scale stride overflow");
    let data_section_bytes = bs
        .checked_mul(token_data_stride)
        .expect("dequant_turbo3_block_to_bf16 data section overflow");
    let scale_section_bytes = bs
        .checked_mul(token_scale_stride)
        .expect("dequant_turbo3_block_to_bf16 scale section overflow");
    let required_raw = data_section_bytes
        .checked_add(scale_section_bytes)
        .expect("dequant_turbo3_block_to_bf16 raw size overflow");
    assert!(raw.len() >= required_raw);
    let (data, scales) = raw.split_at(data_section_bytes);
    let e4m3 = e4m3_lut();
    for tok in 0..bs {
        for kv_h in 0..nkv {
            let d_off = tok * token_data_stride + kv_h * head_data_bytes;
            let s_off = tok * token_scale_stride + kv_h * head_scale_bytes;
            for triplet_idx in 0..hd / 8 {
                let b0 = data[d_off + triplet_idx * 3] as u32;
                let b1 = data[d_off + triplet_idx * 3 + 1] as u32;
                let b2 = data[d_off + triplet_idx * 3 + 2] as u32;
                let nibbles = [
                    (b0) & 0x7,
                    (b0 >> 3) & 0x7,
                    ((b0 >> 6) | (b1 << 2)) & 0x7,
                    (b1 >> 1) & 0x7,
                    (b1 >> 4) & 0x7,
                    ((b1 >> 7) | (b2 << 1)) & 0x7,
                    (b2 >> 2) & 0x7,
                    (b2 >> 5) & 0x7,
                ];
                let elem_base_in_head = triplet_idx * 8;
                for k in 0..8 {
                    let elem = elem_base_in_head + k;
                    let group_idx = elem / NVFP4_GROUP_SIZE;
                    let scale = e4m3[scales[s_off + group_idx] as usize];
                    let v = TURBO3_LUT[nibbles[k] as usize] * scale;
                    let out_idx = (tok * nkv + kv_h) * hd + elem;
                    out[out_idx] = bf16::from_f32(v);
                }
            }
        }
    }
}

/// Quantize a positive `f32` scale into an FP8 E4M3 byte (round-to-nearest-even,
/// saturating to max finite `448.0`), matching `cvt.rn.satfinite.e4m3x2.f32`.
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x00;
    }
    if val == 0.0 {
        return if val.is_sign_negative() { 0x80 } else { 0x00 };
    }
    if val.is_infinite() {
        return if val.is_sign_negative() { 0xFE } else { 0x7E };
    }
    let lut = e4m3_lut();
    let clamped = val.clamp(-448.0, 448.0);
    let (start, end) = if clamped < 0.0 {
        (0x80usize, 0xFFusize)
    } else {
        (0x00usize, 0x7Fusize)
    };
    let mut best_byte = start as u8;
    let mut best_err = f32::INFINITY;
    for (b, &cand) in lut.iter().enumerate().take(end).skip(start) {
        if cand.is_nan() {
            continue;
        }
        let err = (cand - clamped).abs();
        if err < best_err || (err == best_err && (b & 1) == 0) {
            best_err = err;
            best_byte = b as u8;
        }
    }
    best_byte
}

#[inline]
fn turbo2_quantize_scalar(x: f32) -> u8 {
    if x >= TURBO2_BOUNDS[1] {
        if x >= TURBO2_BOUNDS[2] { 3 } else { 2 }
    } else if x >= TURBO2_BOUNDS[0] {
        1
    } else {
        0
    }
}

/// Quantize a BF16 KV block (`[bs, nkv, hd]`) into the `Turbo2` paged block layout,
/// matching `reshape_and_cache_flash_turbo2` in `kernels/gb10/common/reshape_and_cache_turbo.cu`
/// (matched-norm per-16-element FP8 scale + 4 × 2-bit Lloyd-Max indices per byte).
pub fn quantize_turbo2_block_from_bf16(
    src: &[bf16],
    bs: usize,
    nkv: usize,
    hd: usize,
    out_raw: &mut [u8],
) {
    assert!(hd.is_multiple_of(NVFP4_GROUP_SIZE));
    assert_eq!(src.len(), bs * nkv * hd);
    let n_elems = nkv * hd;
    let num_groups = n_elems / NVFP4_GROUP_SIZE;
    let token_data_stride = n_elems / 4;
    let data_section_bytes = bs * token_data_stride;
    assert!(out_raw.len() >= data_section_bytes + bs * num_groups);

    let (data_sec, scale_sec) = out_raw.split_at_mut(data_section_bytes);
    for tok in 0..bs {
        let tok_src = &src[tok * n_elems..(tok + 1) * n_elems];
        let tok_data = &mut data_sec[tok * token_data_stride..(tok + 1) * token_data_stride];
        let tok_scales = &mut scale_sec[tok * num_groups..(tok + 1) * num_groups];
        for (g, tok_scale) in tok_scales.iter_mut().enumerate() {
            let elem_off = g * NVFP4_GROUP_SIZE;
            let mut vals = [0.0f32; NVFP4_GROUP_SIZE];
            let mut norm_sq = 0.0f64;
            let mut amax = 0.0f32;
            for (val_slot, &src_val) in vals
                .iter_mut()
                .zip(&tok_src[elem_off..elem_off + NVFP4_GROUP_SIZE])
            {
                let raw = src_val.to_f32();
                let v = if raw.is_finite() { raw } else { 0.0 };
                *val_slot = v;
                let vf = f64::from(v);
                norm_sq += vf * vf;
                amax = amax.max(v.abs());
            }
            let inv = if amax > 1e-12 { TURBO2_MAX / amax } else { 1.0 };
            let mut idx = [0u8; NVFP4_GROUP_SIZE];
            let mut recon_sq = 0.0f32;
            for (idx_slot, &v) in idx.iter_mut().zip(&vals) {
                let qi = turbo2_quantize_scalar(v * inv);
                *idx_slot = qi;
                let c = TURBO2_LUT[usize::from(qi)];
                recon_sq += c * c;
            }
            let recon_norm = recon_sq.sqrt();
            let raw_scale = if recon_norm > 1e-10 {
                (norm_sq.sqrt() / f64::from(recon_norm)) as f32
            } else {
                amax / TURBO2_MAX
            };
            let scale = if raw_scale.is_finite() && raw_scale > 0.0 {
                raw_scale.min(448.0)
            } else {
                0.0
            };
            *tok_scale = f32_to_fp8_e4m3(scale);
            let byte_base = elem_off / 4;
            for b in 0..4 {
                let base = b * 4;
                tok_data[byte_base + b] =
                    idx[base] | (idx[base + 1] << 2) | (idx[base + 2] << 4) | (idx[base + 3] << 6);
            }
        }
    }
}

/// Dequant a Turbo2 (2-bit packed + FP8 per-16-elem group scale) KV block to BF16.
///
/// Layout per block (mirrors `paged_decode_attn_turbo2.cu`):
///   data:   `bs * nkv * (hd / 4)` bytes — 4 × 2-bit indices packed per byte.
///   scales: `bs * nkv * (hd / NVFP4_GROUP_SIZE)` bytes — 1 FP8 E4M3 byte per group.
pub fn dequant_turbo2_block_to_bf16(
    raw: &[u8],
    bs: usize,
    nkv: usize,
    hd: usize,
    out: &mut [bf16],
) {
    assert!(hd.is_multiple_of(NVFP4_GROUP_SIZE));
    let expected_out = bs
        .checked_mul(nkv)
        .and_then(|n| n.checked_mul(hd))
        .expect("dequant_turbo2_block_to_bf16 output size overflow");
    assert_eq!(out.len(), expected_out);
    let head_data_bytes = hd / 4;
    let head_scale_bytes = hd / NVFP4_GROUP_SIZE;
    let token_data_stride = nkv
        .checked_mul(head_data_bytes)
        .expect("dequant_turbo2_block_to_bf16 data stride overflow");
    let token_scale_stride = nkv
        .checked_mul(head_scale_bytes)
        .expect("dequant_turbo2_block_to_bf16 scale stride overflow");
    let data_section_bytes = bs
        .checked_mul(token_data_stride)
        .expect("dequant_turbo2_block_to_bf16 data section overflow");
    let scale_section_bytes = bs
        .checked_mul(token_scale_stride)
        .expect("dequant_turbo2_block_to_bf16 scale section overflow");
    let required_raw = data_section_bytes
        .checked_add(scale_section_bytes)
        .expect("dequant_turbo2_block_to_bf16 raw size overflow");
    assert!(raw.len() >= required_raw);
    let (data, scales) = raw.split_at(data_section_bytes);
    let e4m3 = e4m3_lut();
    let lut_f16: [f32; 4] = TURBO2_LUT.map(|v| half::f16::from_f32(v).to_f32());
    for tok in 0..bs {
        for kv_h in 0..nkv {
            let d_off = tok * token_data_stride + kv_h * head_data_bytes;
            let s_off = tok * token_scale_stride + kv_h * head_scale_bytes;
            for byte_idx in 0..head_data_bytes {
                let byte = data[d_off + byte_idx];
                let elem_base = byte_idx * 4;
                let group_idx = elem_base / NVFP4_GROUP_SIZE;
                let scale = e4m3[usize::from(scales[s_off + group_idx])];
                let out_base = (tok * nkv + kv_h) * hd + elem_base;
                for sub in 0..4 {
                    let idx = usize::from((byte >> (sub * 2)) & 0x3);
                    out[out_base + sub] = bf16::from_f32(lut_f16[idx] * scale);
                }
            }
        }
    }
}

/// Exact CPU reference for `paged_decode_attn_turbo2` (`kernels/gb10/common/paged_decode_attn_turbo2.cu`).
///
/// Decodes paged `Turbo2` `k_cache` and `v_cache` pools across `block_tables` for a
/// batch of single-token decode queries `q` (`[num_seqs, q_stride]`), using the
/// kernel's FP16-rounded 4-level Lloyd-Max codebook, FOSCAR group-scale folding,
/// and sparse-V gating.
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attn_turbo2_cpu_ref(
    q: &[bf16],
    k_cache: &[u8],
    v_cache: &[u8],
    block_tables: &[i32],
    seq_lens: &[i32],
    max_blocks_per_seq: usize,
    num_seqs: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    inv_sqrt_d: f32,
    q_stride: usize,
    block_stride_bytes: usize,
    data_section_bytes: usize,
    out: &mut [bf16],
) {
    assert!(num_kv_heads > 0, "num_kv_heads must be non-zero");
    assert!(block_size > 0, "block_size must be non-zero");
    assert!(head_dim.is_multiple_of(NVFP4_GROUP_SIZE));
    assert!(num_q_heads.is_multiple_of(num_kv_heads));
    let expected_out = num_seqs
        .checked_mul(num_q_heads)
        .and_then(|n| n.checked_mul(head_dim))
        .expect("paged_decode_attn_turbo2_cpu_ref output size overflow");
    assert_eq!(out.len(), expected_out);

    let gqa_ratio = num_q_heads / num_kv_heads;
    let head_data_bytes = head_dim / 4;
    let head_scale_bytes = head_dim / NVFP4_GROUP_SIZE;
    let token_data_stride = num_kv_heads * head_data_bytes;
    let token_scale_stride = num_kv_heads * head_scale_bytes;
    let lut_f16: [f32; 4] = TURBO2_LUT.map(|v| half::f16::from_f32(v).to_f32());
    let e4m3 = e4m3_lut();

    for (seq_idx, &raw_seq_len) in seq_lens.iter().enumerate().take(num_seqs) {
        let seq_len = usize::try_from(raw_seq_len).unwrap_or(0);
        if seq_len == 0 {
            continue;
        }
        let seq_bt =
            &block_tables[seq_idx * max_blocks_per_seq..(seq_idx + 1) * max_blocks_per_seq];
        for q_head in 0..num_q_heads {
            let kv_head = q_head / gqa_ratio;
            let q_base = seq_idx * q_stride + q_head * head_dim;
            let q_scaled: Vec<f32> = (0..head_dim)
                .map(|d| q[q_base + d].to_f32() * inv_sqrt_d)
                .collect();

            let mut m = -1.0e30_f32;
            let mut l = 0.0_f32;
            let mut o_acc = vec![0.0_f32; head_dim];

            for pos in 0..seq_len {
                let logical_block = pos / block_size;
                let block_offset = pos % block_size;
                let phys_block = usize::try_from(seq_bt[logical_block])
                    .expect("non-negative physical block index");
                let k_blk = &k_cache
                    [phys_block * block_stride_bytes..(phys_block + 1) * block_stride_bytes];
                let v_blk = &v_cache
                    [phys_block * block_stride_bytes..(phys_block + 1) * block_stride_bytes];

                let kd_base = block_offset * token_data_stride + kv_head * head_data_bytes;
                let ks_base = data_section_bytes
                    + block_offset * token_scale_stride
                    + kv_head * head_scale_bytes;

                let mut score = 0.0_f32;
                for g in 0..head_scale_bytes {
                    let gs_k = e4m3[usize::from(k_blk[ks_base + g])];
                    let mut grp_dot = 0.0_f32;
                    for b in 0..4 {
                        let byte = k_blk[kd_base + g * 4 + b];
                        let elem_base = g * NVFP4_GROUP_SIZE + b * 4;
                        for sub in 0..4 {
                            let idx = usize::from((byte >> (sub * 2)) & 0x3);
                            grp_dot = lut_f16[idx].mul_add(q_scaled[elem_base + sub], grp_dot);
                        }
                    }
                    score += gs_k * grp_dot;
                }

                let p_tok = if score > m {
                    let exp_old = (m - score).exp();
                    l = l.mul_add(exp_old, 1.0);
                    for v in &mut o_acc {
                        *v *= exp_old;
                    }
                    m = score;
                    1.0_f32
                } else {
                    let p = (score - m).exp();
                    l += p;
                    p
                };

                if p_tok > TURBO2_SPARSE_V_THRESHOLD {
                    let vd_base = kd_base;
                    let vs_base = ks_base;
                    for g in 0..head_scale_bytes {
                        let gs_v = e4m3[usize::from(v_blk[vs_base + g])];
                        let w_grp = p_tok * gs_v;
                        for b in 0..4 {
                            let byte = v_blk[vd_base + g * 4 + b];
                            let elem_base = g * NVFP4_GROUP_SIZE + b * 4;
                            for sub in 0..4 {
                                let idx = usize::from((byte >> (sub * 2)) & 0x3);
                                o_acc[elem_base + sub] =
                                    lut_f16[idx].mul_add(w_grp, o_acc[elem_base + sub]);
                            }
                        }
                    }
                }
            }

            let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
            let o_base = (seq_idx * num_q_heads + q_head) * head_dim;
            for (dst, &acc) in out[o_base..o_base + head_dim].iter_mut().zip(&o_acc) {
                *dst = bf16::from_f32(acc * inv_l);
            }
        }
    }
}

/// Dequant a Turbo8 (FP8 E4M3 data + per-group **BF16** scales) KV block to BF16.
///
/// Layout per block (post 2026-04-28 BF16-scale upgrade):
///   data:   `bs * nkv * hd` bytes (1 FP8 byte per element).
///   scales: `bs * nkv * (hd / NVFP4_GROUP_SIZE) * 2` bytes (BF16 = 2 bytes/scale).
/// Mirrors `kernels/gb10/common/paged_decode_attn_turbo8*.cu` post-upgrade.
pub fn dequant_turbo8_block_to_bf16(
    raw: &[u8],
    bs: usize,
    nkv: usize,
    hd: usize,
    out: &mut [bf16],
) {
    assert!(hd.is_multiple_of(NVFP4_GROUP_SIZE));
    let expected_out = bs
        .checked_mul(nkv)
        .and_then(|n| n.checked_mul(hd))
        .expect("dequant_turbo8_block_to_bf16 output size overflow");
    assert_eq!(out.len(), expected_out);
    let head_data_bytes = hd;
    let head_scale_bytes = (hd / NVFP4_GROUP_SIZE)
        .checked_mul(2)
        .expect("dequant_turbo8_block_to_bf16 scale stride overflow"); // BF16 scales: 2 bytes per group
    let token_data_stride = nkv
        .checked_mul(head_data_bytes)
        .expect("dequant_turbo8_block_to_bf16 data stride overflow");
    let token_scale_stride = nkv
        .checked_mul(head_scale_bytes)
        .expect("dequant_turbo8_block_to_bf16 scale stride overflow");
    let data_section_bytes = bs
        .checked_mul(token_data_stride)
        .expect("dequant_turbo8_block_to_bf16 data section overflow");
    let scale_section_bytes = bs
        .checked_mul(token_scale_stride)
        .expect("dequant_turbo8_block_to_bf16 scale section overflow");
    let required_raw = data_section_bytes
        .checked_add(scale_section_bytes)
        .expect("dequant_turbo8_block_to_bf16 raw size overflow");
    assert!(raw.len() >= required_raw);
    let (data, scales) = raw.split_at(data_section_bytes);
    let e4m3 = e4m3_lut();
    for tok in 0..bs {
        for kv_h in 0..nkv {
            let d_off = tok * token_data_stride + kv_h * head_data_bytes;
            let s_off = tok * token_scale_stride + kv_h * head_scale_bytes;
            for i in 0..hd {
                let byte = data[d_off + i] as usize;
                let group_idx = i / NVFP4_GROUP_SIZE;
                // Read BF16 scale (2 bytes, little-endian).
                let s_byte_off = s_off + group_idx * 2;
                let scale_bf16 = bf16::from_le_bytes([scales[s_byte_off], scales[s_byte_off + 1]]);
                let scale = scale_bf16.to_f32();
                let v = e4m3[byte] * scale;
                let out_idx = (tok * nkv + kv_h) * hd + i;
                out[out_idx] = bf16::from_f32(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FP8 E4M3 byte for +1.0: sign=0, exp=7, mantissa=0 → 0b00111000 = 0x38.
    const FP8_ONE: u8 = 0x38;

    #[test]
    fn e4m3_lut_basics() {
        let lut = e4m3_lut();
        assert_eq!(lut[0x00], 0.0);
        assert_eq!(lut[0x80], -0.0);
        assert!((lut[0x38] - 1.0).abs() < 1e-6); // +1.0
        assert!((lut[0xB8] + 1.0).abs() < 1e-6); // -1.0
        assert!((lut[0x3F] - 1.875).abs() < 1e-6); // mantissa max
        assert!((lut[0x40] - 2.0).abs() < 1e-6); // exp +1
        assert!((lut[0x78] - 256.0).abs() < 1e-6); // exp +8
        assert!((lut[0x7E] - 448.0).abs() < 1e-6); // max finite
        assert!(lut[0x7F].is_nan());
        assert!(lut[0xFF].is_nan());
        assert!((lut[0x01] - (1.0 / 512.0)).abs() < 1e-9); // smallest subnormal
    }

    #[test]
    fn fp8_dequant_with_scale() {
        let bytes = [0x38u8, 0x3F, 0x40, 0xB8];
        let mut out = vec![bf16::ZERO; 4];
        dequant_fp8_to_bf16(&bytes, 0.5, &mut out);
        let f: Vec<f32> = out.iter().map(|x| x.to_f32()).collect();
        assert!((f[0] - 0.5).abs() < 1e-2);
        assert!((f[1] - 0.9375).abs() < 1e-2);
        assert!((f[2] - 1.0).abs() < 1e-2);
        assert!((f[3] + 0.5).abs() < 1e-2);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn nvfp4_dequant_layout() {
        let bs = 1;
        let nkv = 1;
        let hd = 16;
        let mut raw = vec![0u8; 8 + 1];
        for i in 0..8 {
            let lo = (2 * i) & 0xF;
            let hi = (2 * i + 1) & 0xF;
            raw[i] = (lo as u8) | ((hi as u8) << 4);
        }
        raw[8] = FP8_ONE;
        let mut out = vec![bf16::ZERO; bs * nkv * hd];
        dequant_4bit_block_to_bf16(&raw, bs, nkv, hd, &NVFP4_E2M1_LUT, &mut out);
        for i in 0..hd {
            let expected = NVFP4_E2M1_LUT[i];
            assert!(
                (out[i].to_f32() - expected).abs() < 1e-2,
                "elem {i}: expected {expected}, got {}",
                out[i].to_f32(),
            );
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn turbo4_dequant_layout() {
        // Same nibble pattern, different LUT — verifies the LUT is honored.
        let bs = 1;
        let nkv = 1;
        let hd = 16;
        let mut raw = vec![0u8; 8 + 1];
        for i in 0..8 {
            raw[i] = ((2 * i) as u8 & 0xF) | (((2 * i + 1) as u8 & 0xF) << 4);
        }
        raw[8] = FP8_ONE;
        let mut out = vec![bf16::ZERO; hd];
        dequant_4bit_block_to_bf16(&raw, bs, nkv, hd, &TURBO4_LUT, &mut out);
        for i in 0..hd {
            assert!(
                (out[i].to_f32() - TURBO4_LUT[i]).abs() < 1e-2,
                "elem {i}: expected {}, got {}",
                TURBO4_LUT[i],
                out[i].to_f32(),
            );
        }
    }

    #[test]
    fn turbo3_unpack_round_trip() {
        let bs = 1;
        let nkv = 1;
        let hd = 16;
        let head_data_bytes = hd * 3 / 8; // 6
        let mut raw = vec![0u8; head_data_bytes + 1];
        let pack8 = |vals: [u8; 8]| -> [u8; 3] {
            let b0 = vals[0] | (vals[1] << 3) | (vals[2] << 6);
            let b1 = (vals[2] >> 2) | (vals[3] << 1) | (vals[4] << 4) | (vals[5] << 7);
            let b2 = (vals[5] >> 1) | (vals[6] << 2) | (vals[7] << 5);
            [b0, b1, b2]
        };
        let t0 = pack8([0, 1, 2, 3, 4, 5, 6, 7]);
        let t1 = pack8([7, 6, 5, 4, 3, 2, 1, 0]);
        raw[..3].copy_from_slice(&t0);
        raw[3..6].copy_from_slice(&t1);
        raw[head_data_bytes] = FP8_ONE;
        let mut out = vec![bf16::ZERO; bs * nkv * hd];
        dequant_turbo3_block_to_bf16(&raw, bs, nkv, hd, &mut out);
        let expect: Vec<f32> = (0..8u32)
            .map(|i| TURBO3_LUT[i as usize])
            .chain((0..8u32).rev().map(|i| TURBO3_LUT[i as usize]))
            .collect();
        for (i, e) in expect.iter().enumerate() {
            assert!(
                (out[i].to_f32() - e).abs() < 1e-2,
                "elem {i}: expected {e}, got {}",
                out[i].to_f32(),
            );
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn turbo8_dequant_layout() {
        // 2026-04-28: Turbo8 scales are BF16 (2 bytes), not FP8 (1 byte).
        // 1 token × 1 kv_head × hd=16, 1 group of 16. Total bytes = 16 (data) + 2 (scale).
        let bs = 1;
        let nkv = 1;
        let hd = 16;
        let mut raw = vec![FP8_ONE; hd + 2];
        // Scale = 1.0 in BF16 (= 0x3F80 little-endian bytes [0x80, 0x3F]).
        let scale_bytes = bf16::from_f32(1.0).to_le_bytes();
        raw[hd] = scale_bytes[0];
        raw[hd + 1] = scale_bytes[1];
        let mut out = vec![bf16::ZERO; bs * nkv * hd];
        dequant_turbo8_block_to_bf16(&raw, bs, nkv, hd, &mut out);
        for i in 0..hd {
            assert!(
                (out[i].to_f32() - 1.0).abs() < 1e-2,
                "elem {i}: expected 1.0, got {}",
                out[i].to_f32(),
            );
        }
    }

    #[test]
    fn multi_head_multi_token_consistency() {
        // 2 tokens × 2 kv_heads × hd=16 → 4 (token,head) groups, each 8 data
        // bytes + 1 scale byte. Deterministically build & verify the indexing.
        let bs = 2;
        let nkv = 2;
        let hd = 16;
        let head_data_bytes = hd / 2;
        let head_scale_bytes = hd / NVFP4_GROUP_SIZE;
        let token_data_stride = nkv * head_data_bytes;
        let token_scale_stride = nkv * head_scale_bytes;
        let data_section_bytes = bs * token_data_stride;
        let scale_section_bytes = bs * token_scale_stride;
        let mut raw = vec![0u8; data_section_bytes + scale_section_bytes];
        // Each (tok, kv_head) gets its own marker pattern.
        for tok in 0..bs {
            for kv_h in 0..nkv {
                let d_off = tok * token_data_stride + kv_h * head_data_bytes;
                let nibble_lo = ((tok * 2 + kv_h) as u8) & 0xF;
                let nibble_hi = (((tok * 2 + kv_h) + 8) as u8) & 0xF;
                for byte_idx in 0..head_data_bytes {
                    raw[d_off + byte_idx] = nibble_lo | (nibble_hi << 4);
                }
                let s_off = data_section_bytes + tok * token_scale_stride + kv_h * head_scale_bytes;
                raw[s_off] = FP8_ONE;
            }
        }
        let mut out = vec![bf16::ZERO; bs * nkv * hd];
        dequant_4bit_block_to_bf16(&raw, bs, nkv, hd, &NVFP4_E2M1_LUT, &mut out);
        for tok in 0..bs {
            for kv_h in 0..nkv {
                let nibble_lo = (tok * 2 + kv_h) & 0xF;
                let nibble_hi = ((tok * 2 + kv_h) + 8) & 0xF;
                let exp_lo = NVFP4_E2M1_LUT[nibble_lo];
                let exp_hi = NVFP4_E2M1_LUT[nibble_hi];
                let base = (tok * nkv + kv_h) * hd;
                for elem in 0..hd {
                    let expected = if elem % 2 == 0 { exp_lo } else { exp_hi };
                    assert!(
                        (out[base + elem].to_f32() - expected).abs() < 1e-2,
                        "tok={tok} kv_h={kv_h} elem={elem}: expected {expected}, got {}",
                        out[base + elem].to_f32(),
                    );
                }
            }
        }
    }

    #[test]
    fn turbo2_quant_dequant_and_paged_decode_cpu_parity() {
        let bs = 4usize;
        let nkv = 2usize;
        let nq = 4usize;
        let hd = 256usize;
        let num_blocks = 2usize;
        let seq_len = 6usize;

        let elems_per_block = bs * nkv * hd;
        let data_bytes = elems_per_block / 4;
        let scale_bytes = elems_per_block / NVFP4_GROUP_SIZE;
        let block_stride = data_bytes + scale_bytes;

        let mut k_pool = vec![0u8; num_blocks * block_stride];
        let mut v_pool = vec![0u8; num_blocks * block_stride];
        let mut k_deq_blocks = vec![bf16::ZERO; num_blocks * elems_per_block];
        let mut v_deq_blocks = vec![bf16::ZERO; num_blocks * elems_per_block];

        for blk in 0..num_blocks {
            let k_src: Vec<bf16> = (0..elems_per_block)
                .map(|i| bf16::from_f32(((blk * 997 + i * 31) as f32 * 0.037).sin() * 1.4))
                .collect();
            let v_src: Vec<bf16> = (0..elems_per_block)
                .map(|i| bf16::from_f32(((blk * 613 + i * 17) as f32 * 0.029).cos() * 1.1))
                .collect();

            let raw_range = blk * block_stride..(blk + 1) * block_stride;
            let deq_range = blk * elems_per_block..(blk + 1) * elems_per_block;
            quantize_turbo2_block_from_bf16(&k_src, bs, nkv, hd, &mut k_pool[raw_range.clone()]);
            quantize_turbo2_block_from_bf16(&v_src, bs, nkv, hd, &mut v_pool[raw_range.clone()]);
            dequant_turbo2_block_to_bf16(
                &k_pool[raw_range.clone()],
                bs,
                nkv,
                hd,
                &mut k_deq_blocks[deq_range.clone()],
            );
            dequant_turbo2_block_to_bf16(
                &v_pool[raw_range],
                bs,
                nkv,
                hd,
                &mut v_deq_blocks[deq_range],
            );
        }

        let q: Vec<bf16> = (0..nq * hd)
            .map(|i| bf16::from_f32(((i * 19 + 5) as f32 * 0.041).sin() * 0.9))
            .collect();
        let block_tables = [1i32, 0i32]; // Deliberately non-contiguous physical blocks
        let seq_lens = [seq_len as i32];
        let inv_sqrt_d = 1.0 / (hd as f32).sqrt();

        let mut turbo2_out = vec![bf16::ZERO; nq * hd];
        paged_decode_attn_turbo2_cpu_ref(
            &q,
            &k_pool,
            &v_pool,
            &block_tables,
            &seq_lens,
            block_tables.len(),
            1,
            nq,
            nkv,
            hd,
            bs,
            inv_sqrt_d,
            nq * hd,
            block_stride,
            data_bytes,
            &mut turbo2_out,
        );

        // Independent dense attention over dequantized BF16 K/V blocks must agree closely.
        let gqa = nq / nkv;
        for qh in 0..nq {
            let kvh = qh / gqa;
            let q_slice = &q[qh * hd..(qh + 1) * hd];
            let mut logits = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let phys = block_tables[pos / bs] as usize;
                let off = pos % bs;
                let k_base = phys * elems_per_block + (off * nkv + kvh) * hd;
                let dot: f32 = (0..hd)
                    .map(|d| q_slice[d].to_f32() * k_deq_blocks[k_base + d].to_f32())
                    .sum::<f32>()
                    * inv_sqrt_d;
                logits.push(dot);
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|&s| (s - max_l).exp()).collect();
            let sum_w: f32 = weights.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (pos, &w) in weights.iter().enumerate() {
                    if w > TURBO2_SPARSE_V_THRESHOLD {
                        let phys = block_tables[pos / bs] as usize;
                        let off = pos % bs;
                        let v_base = phys * elems_per_block + (off * nkv + kvh) * hd;
                        acc += (w / sum_w) * v_deq_blocks[v_base + d].to_f32();
                    }
                }
                let got = turbo2_out[qh * hd + d].to_f32();
                assert!(
                    (got - acc).abs() < 2e-2,
                    "qh={qh} d={d}: turbo2_ref={got} vs deq_bf16_attn={acc}"
                );
            }
        }
    }

    #[test]
    fn f32_to_fp8_e4m3_saturates_infinities_and_rounds_ties_to_even() {
        assert_eq!(f32_to_fp8_e4m3(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(f32::NEG_INFINITY), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x00);
        // 1.1875 is exact midpoint between 0x39 (1.125, odd) and 0x3A (1.25, even).
        assert_eq!(f32_to_fp8_e4m3(1.1875), 0x3A);
        assert_eq!(f32_to_fp8_e4m3(-1.1875), 0xBA);
        // 1.3125 is exact midpoint between 0x3A (1.25, even) and 0x3B (1.375, odd).
        assert_eq!(f32_to_fp8_e4m3(1.3125), 0x3A);
        assert_eq!(f32_to_fp8_e4m3(-1.3125), 0xBA);
    }

    #[test]
    fn turbo2_quantize_sanitizes_nonfinite_without_max_scale_448() {
        let mut src = vec![bf16::ZERO; 16];
        src[0] = bf16::NAN;
        let mut raw = vec![0u8; 4 + 1];
        quantize_turbo2_block_from_bf16(&src, 1, 1, 16, &mut raw);
        assert_eq!(raw[4], 0x00, "NaN input must not produce scale 448.0");
    }

    #[test]
    #[should_panic(expected = "num_kv_heads must be non-zero")]
    fn paged_decode_attn_turbo2_rejects_zero_kv_heads_before_gqa_div() {
        let mut out = [];
        paged_decode_attn_turbo2_cpu_ref(
            &[],
            &[],
            &[],
            &[],
            &[],
            0,
            0,
            0,
            0,
            16,
            4,
            1.0,
            0,
            0,
            0,
            &mut out,
        );
    }

    #[test]
    #[should_panic(expected = "block_size must be non-zero")]
    fn paged_decode_attn_turbo2_rejects_zero_block_size() {
        let mut out = [];
        paged_decode_attn_turbo2_cpu_ref(
            &[],
            &[],
            &[],
            &[],
            &[],
            0,
            0,
            1,
            1,
            16,
            0,
            1.0,
            0,
            0,
            0,
            &mut out,
        );
    }

    #[test]
    #[should_panic]
    fn dequant_4bit_enforces_group_alignment_at_runtime() {
        let raw = vec![0u8; 32];
        let mut out = vec![bf16::ZERO; 10];
        dequant_4bit_block_to_bf16(&raw, 1, 1, 10, &NVFP4_E2M1_LUT, &mut out);
    }
}
