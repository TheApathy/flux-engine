// SPDX-License-Identifier: AGPL-3.0-only

//! Live SM121a Stage 1 + Stage 2 GPU parity checks for `qwen4_qtip_moe_ext`
//! (`varrate_m8`, `tans_b6_m8`, `bennett_b3_m8`) against FP32 CPU reference.

use anyhow::{Result, ensure};
use half::{bf16, f16};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::suite_b::{A, call, dl, dl_bf, free_all, time_us, up};

const fn hash16_ref(s: u32) -> u32 {
    let mut h = (s & 0xFFFF)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(0x85EB_CA6B);
    h ^= h >> 16;
    h.wrapping_mul(0xC2B2_AE35)
}

fn decode_win0_f32(w_mag: f32) -> (f32, f32) {
    let mag_bits = u32::from(f16::from_f32(w_mag).to_bits());
    let mut packed = mag_bits | (mag_bits << 16);
    let h = hash16_ref(0);
    packed ^= h & 0x8000_8000;
    let lo = f16::from_bits((packed & 0xFFFF) as u16).to_f32();
    let hi = f16::from_bits((packed >> 16) as u16).to_f32();
    (lo, hi)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(super) fn test_qtip_stage12_parity(g: &dyn GpuBackend, s: u64) -> Result<()> {
    let model_name = atlas_kernels::all_ptx_sets()
        .first()
        .map(|set| set.target.model)
        .unwrap_or("qwen4-35b-a3b");
    let (h_dim, i_dim) = if model_name.contains("3.8") || model_name.contains("flash-next") {
        (2560usize, 640usize)
    } else {
        (2048usize, 512usize)
    };
    let n_blks_s1 = i_dim / 16;
    let h_32 = h_dim / 32;
    let n_ktiles_s2 = (i_dim / 16) / 8;

    // Constant X_had_h2 = (0.5, 0.25) packed as half2, X_sc = 1.0, W_rs = 1.0.
    let h2_pair =
        u32::from(f16::from_f32(0.5).to_bits()) | (u32::from(f16::from_f32(0.25).to_bits()) << 16);
    let dx_had = up(g, &vec![h2_pair; h_dim / 2])?;
    let dx_sc = up(g, &[1.0_f32])?;
    let rs_one = f16::from_f32(1.0).to_bits();
    let dw13_rs = up(g, &vec![rs_one; n_blks_s1 * 32])?;
    let dw2_rs = up(g, &vec![rs_one; h_dim])?;

    let lut_pair = u32::from(f16::from_f32(0.125).to_bits())
        | (u32::from(f16::from_f32(0.125).to_bits()) << 16);
    let dlut256 = up(g, &vec![lut_pair; 256])?;

    let d_active_exps = up(g, &[0i32])?;
    let d_active_offs = up(g, &[0i32])?;
    let d_num_active = up(g, &[1i32])?;
    let d_exp_counts = up(g, &[1i32])?;
    let d_exp_toks = up(g, &[0i32])?;
    let d_exp_slots = up(g, &[0i32])?;
    let d_exp_wts = up(g, &[1.0_f32])?;
    let d_inter = g.alloc(i_dim * 4)?;
    let d_amax = g.alloc(4)?;
    let d_out = g.alloc(8 * h_dim * 2)?;

    let (w0, w1) = decode_win0_f32(0.125);
    let s1_dot = (h_dim / 2) as f32 * (0.5 * w0 + 0.25 * w1);
    let ref_inter = silu(s1_dot) * s1_dot;
    let amax = ref_inter.abs();
    let s_isc = (amax / 256.0).max(1e-6);
    // In Stage 2, constant `inter = ref_inter` yields had64([C; 64])[0] = 8 * C,
    // quantized by s_isc (`C / s_isc`) and multiplied back by s_isc -> net 8 * C at k%64==0!
    let ref_out_lut = (i_dim / 64) as f32 * 8.0 * ref_inter * w0;

    let run_s1_s2_check = |label: &str,
                           s1_k: &str,
                           s2_k: &str,
                           ref_s2: f32,
                           launch_s1: &dyn Fn() -> Result<()>,
                           launch_s2: &dyn Fn() -> Result<()>|
     -> Result<()> {
        let us = time_us(g, s, || {
            g.memset_async(d_amax, 0, 4, s)?;
            launch_s1()?;
            launch_s2()
        })?;
        let got_inter = dl::<f32>(g, d_inter, i_dim)?;
        let got_out = dl_bf(g, d_out, h_dim)?;
        let e1 = got_inter
            .iter()
            .map(|&v| (v - ref_inter).abs())
            .fold(0.0_f32, f32::max);
        let e2 = got_out
            .iter()
            .map(|&v| (v - ref_s2).abs())
            .fold(0.0_f32, f32::max);
        let _ = (s1_k, s2_k, s_isc);
        ensure!(
            e1 < 0.05 && e2 < 0.05,
            "QTIP {label} parity fail: s1_err={e1:.5} (ref={ref_inter:.4}), s2_err={e2:.5} (ref={ref_s2:.4})"
        );
        println!("[PASS] #4/#9/#12 {label:<12} s1_err={e1:.5} s2_err={e2:.5} lat={us:.2} us");
        Ok(())
    };

    // 1. VarRate M8 (`bits_x2 = 6`)
    let k_s1_vr = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_stage1_varrate_m8")?;
    let k_s2_vr = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_stage2_varrate_m8")?;
    let vr_w13_bytes = n_blks_s1 * (h_dim / 16) * 2 * 6 * 16;
    let vr_w2_bytes = h_32 * n_ktiles_s2 * 4 * 2 * 6 * 16;
    let d_vr_w13 = up(g, &vec![0u8; vr_w13_bytes])?;
    let d_vr_w2 = up(g, &vec![0u8; vr_w2_bytes])?;
    let d_vr_w13_off = up(g, &[0u64, vr_w13_bytes as u64])?;
    let d_vr_w2_off = up(g, &[0u64, vr_w2_bytes as u64])?;
    let d_ebits = up(g, &[6u8])?;
    run_s1_s2_check(
        "varrate_b6",
        "stage1_varrate_m8",
        "stage2_varrate_m8",
        ref_out_lut,
        &|| {
            call(
                g,
                k_s1_vr,
                [n_blks_s1 as u32, 1, 1],
                [128, 1, 1],
                &[
                    A::P(dx_had),
                    A::P(dx_sc),
                    A::P(d_vr_w13),
                    A::P(d_vr_w13_off),
                    A::P(d_ebits),
                    A::P(dw13_rs),
                    A::P(dlut256),
                    A::P(d_active_exps),
                    A::P(d_active_offs),
                    A::P(d_num_active),
                    A::P(d_exp_counts),
                    A::P(d_exp_toks),
                    A::P(d_inter),
                    A::P(d_amax),
                    A::I(i_dim as i32),
                    A::I(n_blks_s1 as i32),
                ],
                s,
            )
        },
        &|| {
            call(
                g,
                k_s2_vr,
                [(h_dim / 128) as u32, 1, 1],
                [128, 1, 1],
                &[
                    A::P(d_inter),
                    A::P(d_amax),
                    A::P(d_vr_w2),
                    A::P(d_vr_w2_off),
                    A::P(d_ebits),
                    A::P(dw2_rs),
                    A::P(dlut256),
                    A::P(d_active_exps),
                    A::P(d_active_offs),
                    A::P(d_num_active),
                    A::P(d_exp_counts),
                    A::P(d_exp_toks),
                    A::P(d_exp_slots),
                    A::P(d_exp_wts),
                    A::P(d_out),
                    A::I(i_dim as i32),
                ],
                s,
            )
        },
    )?;

    // 2. tANS b6 M8 with ODD cumulative tile strides (exercises M3 byte-wise header fix)
    let k_s1_tans = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_stage1_tans_b6_m8")?;
    let k_s2_tans = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_stage2_tans_b6_m8")?;
    let tans_tbl = vec![1u32 << 8; 2048];
    let d_tans_tbl = up(g, &tans_tbl)?;
    let build_tans_buf =
        |n_tiles: usize, bytes_per_tile: usize| -> Result<(DevicePtr, DevicePtr)> {
            let stride = bytes_per_tile | 1; // force odd stride so odd-indexed tiles test unaligned hdr
            let mut offs = Vec::with_capacity(n_tiles + 1);
            for t in 0..=n_tiles {
                offs.push((t * stride) as u32);
            }
            let buf = vec![0u8; n_tiles * stride + 16];
            Ok((up(g, &buf)?, up(g, &offs)?))
        };
    let (d_tans_w13, d_tans_w13_off) = build_tans_buf(n_blks_s1 * 4, 128 + (h_dim / 128) * 12 + 8)?;
    let (d_tans_w2, d_tans_w2_off) = build_tans_buf(h_32, 128 + n_ktiles_s2 * 4 * 12 + 8)?;
    run_s1_s2_check(
        "tans_b6_odd",
        "stage1_tans_b6_m8",
        "stage2_tans_b6_m8",
        ref_out_lut,
        &|| {
            call(
                g,
                k_s1_tans,
                [n_blks_s1 as u32, 1, 1],
                [128, 1, 1],
                &[
                    A::P(dx_had),
                    A::P(dx_sc),
                    A::P(d_tans_w13),
                    A::P(d_tans_w13_off),
                    A::P(d_tans_tbl),
                    A::P(dw13_rs),
                    A::P(dlut256),
                    A::P(d_active_exps),
                    A::P(d_active_offs),
                    A::P(d_num_active),
                    A::P(d_exp_counts),
                    A::P(d_exp_toks),
                    A::P(d_inter),
                    A::P(d_amax),
                    A::I(i_dim as i32),
                    A::I(n_blks_s1 as i32),
                ],
                s,
            )
        },
        &|| {
            call(
                g,
                k_s2_tans,
                [(h_dim / 128) as u32, 1, 1],
                [128, 1, 1],
                &[
                    A::P(d_inter),
                    A::P(d_amax),
                    A::P(d_tans_w2),
                    A::P(d_tans_w2_off),
                    A::P(d_tans_tbl),
                    A::P(dw2_rs),
                    A::P(dlut256),
                    A::P(d_active_exps),
                    A::P(d_active_offs),
                    A::P(d_num_active),
                    A::P(d_exp_counts),
                    A::P(d_exp_toks),
                    A::P(d_exp_slots),
                    A::P(d_exp_wts),
                    A::P(d_out),
                    A::I(i_dim as i32),
                ],
                s,
            )
        },
    )?;

    // 3. Bennett b3 M8 (codebook index 1 = -0.125 across all 3-bit weights)
    let k_s1_ben = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_stage1_bennett_b3_m8")?;
    let k_s2_ben = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_stage2_bennett_b3_m8")?;
    let mut ben_lut = [0u16; 16];
    ben_lut[1] = f16::from_f32(-0.125).to_bits();
    let d_ben_lut = up(g, &ben_lut)?;
    let pat = [0x49u8, 0x92, 0x24];
    let ben_w13: Vec<u8> = (0..vr_w13_bytes).map(|i| pat[i % 3]).collect();
    let ben_w2: Vec<u8> = (0..vr_w2_bytes).map(|i| pat[i % 3]).collect();
    let (d_ben_w13, d_ben_w2) = (up(g, &ben_w13)?, up(g, &ben_w2)?);
    let b_s1_dot = (h_dim / 2) as f32 * (-0.125 * 0.5 + -0.125 * 0.25);
    let b_inter = silu(b_s1_dot) * b_s1_dot;
    let ref_out_ben = (i_dim / 64) as f32 * 8.0 * b_inter * (-0.125);
    // Recompute reference against `b_inter` directly for Bennett!
    let _ = bf16::from_f32(ref_out_ben);
    let ben_us = time_us(g, s, || {
        g.memset_async(d_amax, 0, 4, s)?;
        call(
            g,
            k_s1_ben,
            [n_blks_s1 as u32, 1, 1],
            [128, 1, 1],
            &[
                A::P(dx_had),
                A::P(dx_sc),
                A::P(d_ben_w13),
                A::P(dw13_rs),
                A::P(d_ben_lut),
                A::P(d_active_exps),
                A::P(d_active_offs),
                A::P(d_num_active),
                A::P(d_exp_counts),
                A::P(d_exp_toks),
                A::P(d_inter),
                A::P(d_amax),
                A::I(i_dim as i32),
                A::I(n_blks_s1 as i32),
            ],
            s,
        )?;
        call(
            g,
            k_s2_ben,
            [(h_dim / 128) as u32, 1, 1],
            [128, 1, 1],
            &[
                A::P(d_inter),
                A::P(d_amax),
                A::P(d_ben_w2),
                A::P(dw2_rs),
                A::P(d_ben_lut),
                A::P(d_active_exps),
                A::P(d_active_offs),
                A::P(d_num_active),
                A::P(d_exp_counts),
                A::P(d_exp_toks),
                A::P(d_exp_slots),
                A::P(d_exp_wts),
                A::P(d_out),
                A::I(i_dim as i32),
            ],
            s,
        )
    })?;
    let got_bi = dl::<f32>(g, d_inter, i_dim)?;
    let got_bo = dl_bf(g, d_out, h_dim)?;
    let be1 = got_bi
        .iter()
        .map(|&v| (v - b_inter).abs())
        .fold(0.0_f32, f32::max);
    let be2 = got_bo
        .iter()
        .map(|&v| (v - ref_out_ben).abs())
        .fold(0.0_f32, f32::max);
    ensure!(
        be1 < 0.05 && be2 < 0.05,
        "QTIP bennett_b3 parity fail: s1_err={be1:.5}, s2_err={be2:.5}"
    );
    println!("[PASS] #12 bennett_b3   s1_err={be1:.5} s2_err={be2:.5} lat={ben_us:.2} us");

    free_all(
        g,
        &[
            dx_had,
            dx_sc,
            dw13_rs,
            dw2_rs,
            dlut256,
            d_active_exps,
            d_active_offs,
            d_num_active,
            d_exp_counts,
            d_exp_toks,
            d_exp_slots,
            d_exp_wts,
            d_inter,
            d_amax,
            d_out,
            d_vr_w13,
            d_vr_w2,
            d_vr_w13_off,
            d_vr_w2_off,
            d_ebits,
            d_tans_tbl,
            d_tans_w13,
            d_tans_w13_off,
            d_tans_w2,
            d_tans_w2_off,
            d_ben_lut,
            d_ben_w13,
            d_ben_w2,
        ],
    );
    Ok(())
}
