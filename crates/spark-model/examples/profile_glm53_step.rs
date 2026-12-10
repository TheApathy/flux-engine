// SPDX-License-Identifier: AGPL-3.0-only

//! 1-Second Exact Hardware Micro-Profiler for 45-Layer `GLM-5.3-Flash` + `DFlash-2` on GB10:
//! Measures per-call & 45-layer projected GPU milliseconds for:
//!   1. `NVFP4` Spine Projections (`launch_native_nvfp4` at `M = 1`, `M = 4`, `M = 8`) vs BF16 cuBLASLt
//!   2. `fq4_dfloat4_moe_sm121` Routed MoE (`T = 1` 8 slots, `T = 4` ~22 unique slots, `T = 8` ~45 unique slots)
//!   3. `DFlash-2` 5-layer BF16 Drafter + `M = 7` `lm_head` Proposal

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use spark_model::layers::ops::Glm53Exl3Buffer;
use spark_model::traits::Model;
use spark_model::weight_loader::deepseek_v41::fq4_arena::Fq4ExpertArena;
use spark_model::weight_loader::glm53_fq4::{
    GLM53_FQ4_FORMAT_ID, Glm53Fq4RoutedMoe, build_glm53_fq4_concrete,
    build_glm53_fq4_concrete_with_dflash2,
};
use spark_model::weight_loader::{Glm53CustomRoutedMoe, Glm53Exl3Linear, Glm53NativeNvfp4Linear};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

fn bench_nvfp4_shape(
    gpu: &dyn GpuBackend,
    name: &str,
    count_in_model: usize,
    size_n: u32,
    size_k: u32,
    rows: u32,
    stream: u64,
) -> Result<f64> {
    let rot_k = gpu.kernel("fq4_gauge_moe", "glm53_fq4_spine_rot_amax_sm121")?;
    let quant_k = gpu.kernel("fq4_gauge_moe", "glm53_fq4_spine_quant_128x4_sm121")?;

    let e2m1_bytes = (size_n as usize) * (size_k as usize / 2);
    let sc_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
        size_n,
        size_k,
        spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
    );
    let max_rows = 64u32;
    let rot_bytes = (max_rows as usize) * (size_k as usize) * 2;
    let pack_bytes = (max_rows as usize) * (size_k as usize / 2);
    let act_sc_bytes = spark_runtime::cublaslt::block_scale_padded_bytes(
        max_rows,
        size_k,
        spark_runtime::cublaslt::NVFP4_BLOCK_SIZE,
    );

    let w_e2m1 = gpu.alloc(e2m1_bytes)?;
    let w_sc = gpu.alloc(sc_bytes)?;
    let s_rot = gpu.alloc(rot_bytes)?;
    let s_pack = gpu.alloc(pack_bytes)?;
    let s_sc = gpu.alloc(act_sc_bytes)?;
    let s_scalars = gpu.alloc(256)?;
    let x_in = gpu.alloc((rows as usize) * (size_k as usize) * 2)?;
    let y_out = gpu.alloc((rows as usize) * (size_n as usize) * 2)?;

    gpu.memset(w_e2m1, 0x22, e2m1_bytes)?;
    gpu.memset(w_sc, 0x38, sc_bytes)?;
    gpu.memset(s_rot, 0, rot_bytes)?;
    gpu.memset(s_pack, 0, pack_bytes)?;
    gpu.memset(s_sc, 0, act_sc_bytes)?;
    gpu.memset(s_scalars, 0, 256)?;
    gpu.memset(x_in, 0x3C, (rows as usize) * (size_k as usize) * 2)?;

    let lin = Glm53Exl3Linear::from_native_nvfp4(
        name,
        size_k,
        size_n,
        Glm53NativeNvfp4Linear {
            weight_e2m1: Glm53Exl3Buffer {
                ptr: w_e2m1,
                bytes: e2m1_bytes,
            },
            weight_scale_128x4: Glm53Exl3Buffer {
                ptr: w_sc,
                bytes: sc_bytes,
            },
            weight_s2_bits: 0.01f32.to_bits(),
            scratch_rot_bf16: Glm53Exl3Buffer {
                ptr: s_rot,
                bytes: rot_bytes,
            },
            scratch_packed_e2m1: Glm53Exl3Buffer {
                ptr: s_pack,
                bytes: pack_bytes,
            },
            scratch_scale_128x4: Glm53Exl3Buffer {
                ptr: s_sc,
                bytes: act_sc_bytes,
            },
            scratch_scalars: Glm53Exl3Buffer {
                ptr: s_scalars,
                bytes: 256,
            },
            scratch_max_rows: max_rows,
            rot_amax_kernel: rot_k,
            quant_128x4_kernel: quant_k,
        },
    )?;

    for _ in 0..5 {
        lin.launch_native_nvfp4(gpu, rows, x_in, y_out, stream)?;
    }
    gpu.synchronize(stream)?;

    let reps = 40usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        lin.launch_native_nvfp4(gpu, rows, x_in, y_out, stream)?;
    }
    gpu.synchronize(stream)?;
    let per_call_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (reps as f64);
    let model_ms = per_call_ms * (count_in_model as f64);

    println!(
        "  [NVFP4 M={rows:2}] {name:<22} [{size_n:6}, {size_k:5}] x{count_in_model:2}: {per_call_ms:6.3} ms/call -> {model_ms:6.2} ms/step"
    );

    gpu.free(w_e2m1)?;
    gpu.free(w_sc)?;
    gpu.free(s_rot)?;
    gpu.free(s_pack)?;
    gpu.free(s_sc)?;
    gpu.free(s_scalars)?;
    gpu.free(x_in)?;
    gpu.free(y_out)?;
    Ok(model_ms)
}

fn verify_e8f16_real_weights(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    use atlas_quant::e8_nvfp4::global_e8_codebook;
    use atlas_quant::fluxquant4_zero_prune::{
        BlockHadamardGauge, HADAMARD_BLOCK_128, HadamardSignMode,
    };
    use std::io::{Read, Seek, SeekFrom};

    type EncFn = unsafe extern "C" fn(
        *const u8,
        *const f32,
        *const u32,
        *const u32,
        *const u32,
        *const u16,
        *const u16,
        *const f32,
        *const f32,
        *mut u32,
        *mut u8,
        *mut f32,
        *mut u8,
        *mut f32,
        *mut u8,
        *mut f32,
        *mut f64,
        u16,
        u32,
        u32,
        u32,
        u32,
        u64,
    ) -> i32;

    unsafe extern "C" {
        fn dlopen(filename: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
        fn dlsym(
            handle: *mut std::ffi::c_void,
            symbol: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_void;
    }

    // SAFETY: Loads our local `/tmp/libfq4_glm53_rdo_encode.so` shared library and resolves the exact C ABI symbol.
    let enc_fn: EncFn = unsafe {
        let h = dlopen(c"/tmp/libfq4_glm53_rdo_encode.so".as_ptr(), 2);
        anyhow::ensure!(
            !h.is_null(),
            "dlopen /tmp/libfq4_glm53_rdo_encode.so failed"
        );
        let sym = dlsym(h, c"fq4_gpu_encode_e8f16_fp8_blk128".as_ptr());
        anyhow::ensure!(
            !sym.is_null(),
            "dlsym fq4_gpu_encode_e8f16_fp8_blk128 failed"
        );
        std::mem::transmute(sym)
    };

    let cb = global_e8_codebook();
    let zero_code = cb.lookup_packed_word(0).expect("zero_code in C_65536");

    let decode_fp8 = |b: u8| -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0F;
        let man = b & 0x07;
        let mag = if exp == 0 {
            f32::from(man) * (1.0 / 512.0)
        } else if exp == 15 && man == 7 {
            0.0
        } else {
            (1.0 + f32::from(man) * 0.125) * 2.0f32.powi(i32::from(exp) - 7)
        };
        sign * mag
    };

    for &(shard_path, layer_idx, e_start, e_count) in &[
        (
            "/tmp/glm53_pareto_cache/model-00032-of-00062.safetensors",
            3usize,
            258usize,
            16usize,
        ),
        (
            "/tmp/glm53_pareto_cache/model-00031-of-00062.safetensors",
            29usize,
            80usize,
            16usize,
        ),
    ] {
        let mut f = std::fs::File::open(shard_path)?;
        let mut lb = [0u8; 8];
        f.read_exact(&mut lb)?;
        let hlen = u64::from_le_bytes(lb) as usize;
        let mut hb = vec![0u8; hlen];
        f.read_exact(&mut hb)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hb)?;
        let data_base = 8 + hlen as u64;

        for &(proj_name, n, k, seed_off) in &[
            ("gate_proj", 2048usize, 4096usize, 101u64),
            ("up_proj", 2048usize, 4096usize, 202u64),
            ("down_proj", 4096usize, 2048usize, 303u64),
        ] {
            let mut w_fp8 = vec![0u8; e_count * n * k];
            let s_elems = (n / 128) * (k / 128);
            let mut s_inv = vec![0.0f32; e_count * s_elems];
            for ei in 0..e_count {
                let eid = e_start + ei;
                let wk = format!(
                    "model.language_model.layers.{layer_idx}.mlp.experts.{eid}.{proj_name}.weight"
                );
                let sk = format!("{wk}_scale_inv");
                let wo = hdr[&wk]["data_offsets"].as_array().expect("w offsets");
                let ws = wo[0].as_u64().unwrap();
                f.seek(SeekFrom::Start(data_base + ws))?;
                f.read_exact(&mut w_fp8[ei * n * k..(ei + 1) * n * k])?;

                let so = hdr[&sk]["data_offsets"].as_array().expect("s offsets");
                let ss = so[0].as_u64().unwrap();
                let mut sb = vec![0u8; s_elems * 4];
                f.seek(SeekFrom::Start(data_base + ss))?;
                f.read_exact(&mut sb)?;
                for (j, c) in sb.chunks_exact(4).enumerate() {
                    s_inv[ei * s_elems + j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }

            let q_in = BlockHadamardGauge::try_new(
                k,
                HADAMARD_BLOCK_128,
                HadamardSignMode::DeterministicRademacher,
                0x5153_474C_4D35_3300 ^ ((layer_idx as u64) << 16) ^ seed_off,
            )?;
            let q_out = BlockHadamardGauge::try_new(
                n,
                HADAMARD_BLOCK_128,
                HadamardSignMode::DeterministicRademacher,
                0x514F_474C_4D35_3300 ^ ((layer_idx as u64) << 16) ^ seed_off,
            )?;
            let q_in_u32 = q_in.signs_bitmask_u32();
            let q_out_u32 = q_out.signs_bitmask_u32();

            let n_tiles = n / 16;
            let k_steps = k / 64;
            let k_quads = k_steps.div_ceil(4);
            let words_per_e = n_tiles * (k_steps * 64 + k_quads * 32);

            // Build realistic LLM outlier activation Hessian (`8%` hot channels = `36x` variance)
            // rotated into `128x128` Hadamard gauge blocks (`Q_in @ diag(var) @ Q_in^T`) + packed `U_f16`!
            let n_blks = k / 128;
            let mut raw_var = vec![1.0f32; k];
            for c in 0..k {
                if (c * 17 + 5) % 13 == 0 {
                    raw_var[c] = 36.0;
                }
            }
            let mut hess_blk = vec![0.0f32; n_blks * 128 * 128];
            let mut hdiag = vec![0.0f32; k];
            let mut u_packed_f16 = vec![0u16; n_blks * 8256];
            for b in 0..n_blks {
                // Columns of `Q_in_blk` (`Q_in x = H_128 / sqrt(128) * (signs * x)`)
                let mut q_rows = vec![0.0f32; 128 * 128];
                let inv_sqrt128 = (128.0f32).sqrt().recip();
                for j in 0..128 {
                    let gcol = b * 128 + j;
                    let sgn = if ((q_in_u32[gcol >> 5] >> (gcol & 31)) & 1) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let mut v = [0.0f32; 128];
                    v[j] = sgn;
                    let mut len = 1usize;
                    while len < 128 {
                        for start in (0..128).step_by(len * 2) {
                            for off in 0..len {
                                let a = v[start + off];
                                let c = v[start + len + off];
                                v[start + off] = a + c;
                                v[start + len + off] = a - c;
                            }
                        }
                        len <<= 1;
                    }
                    for i in 0..128 {
                        q_rows[i * 128 + j] = v[i] * inv_sqrt128;
                    }
                }
                let hb = &mut hess_blk[b * 128 * 128..(b + 1) * 128 * 128];
                let mut a = vec![0.0f64; 128 * 128];
                let mut tr = 0.0f64;
                for i in 0..128 {
                    for j in 0..128 {
                        let mut s = 0.0f64;
                        for m in 0..128 {
                            s += (q_rows[i * 128 + m] as f64)
                                * (raw_var[b * 128 + m] as f64)
                                * (q_rows[j * 128 + m] as f64);
                        }
                        hb[i * 128 + j] = s as f32;
                        a[i * 128 + j] = s;
                    }
                    hdiag[b * 128 + i] = hb[i * 128 + i];
                    tr += a[i * 128 + i];
                }
                let damp = (0.015 * (tr / 128.0)).max(1e-8);
                for i in 0..128 {
                    a[i * 128 + i] += damp;
                }
                // Reverse-pivot `A = U D U^T`
                let mut u = vec![0.0f64; 128 * 128];
                let mut d = vec![0.0f64; 128];
                for j in (0..128).rev() {
                    let mut dj = a[j * 128 + j];
                    for m in (j + 1)..128 {
                        dj -= u[j * 128 + m] * u[j * 128 + m] * d[m];
                    }
                    d[j] = dj.max(1e-12);
                    u[j * 128 + j] = 1.0;
                    for i in 0..j {
                        let mut s = a[i * 128 + j];
                        for m in (j + 1)..128 {
                            s -= u[i * 128 + m] * u[j * 128 + m] * d[m];
                        }
                        u[i * 128 + j] = s / d[j];
                    }
                }
                let up = &mut u_packed_f16[b * 8256..(b + 1) * 8256];
                for r_u in 0..128 {
                    for c_u in r_u..128 {
                        let idx = ((r_u * (255 - r_u)) >> 1) + c_u;
                        up[idx] = half::f16::from_f64(u[r_u * 128 + c_u]).to_bits();
                    }
                }
            }

            for &(use_ldlq, mode_tag) in &[(false, "RTN "), (true, "LDLQ")] {
                let rank = 0u32;
                let mut swizzled = vec![0u32; e_count * words_per_e];
                let mut row_bases = vec![0u8; e_count * n];
                let mut tsc = vec![0.0f32; e_count];
                let mut stats = [0.0f64; 4];

                // SAFETY: All host slices match the exact dimensions required by `fq4_gpu_encode_e8f16_fp8_blk128`.
                let rc = unsafe {
                    enc_fn(
                        w_fp8.as_ptr(),
                        s_inv.as_ptr(),
                        q_in_u32.as_ptr(),
                        q_out_u32.as_ptr(),
                        cb.hash_keys_table().as_ptr(),
                        cb.hash_codes_table().as_ptr(),
                        if use_ldlq {
                            u_packed_f16.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        if use_ldlq {
                            hdiag.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        if use_ldlq {
                            hess_blk.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        swizzled.as_mut_ptr(),
                        row_bases.as_mut_ptr(),
                        tsc.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        stats.as_mut_ptr(),
                        zero_code,
                        e_count as u32,
                        n as u32,
                        k as u32,
                        rank,
                        0x4538_4631_3600_0000 ^ (layer_idx as u64),
                    )
                };
                anyhow::ensure!(rc == 0, "fq4_gpu_encode_e8f16_fp8_blk128 rc={rc}");
                let weight_sqnr = 10.0 * (stats[0] / stats[1]).log10();
                let hess_sqnr = 10.0 * (stats[2] / stats[3]).log10();
                let bpw = 2.25195;

                // End-to-end GPU kernel check (`prep_decode` + `fq4_e8f16_moe_sm121`) on expert 0
                // drawn from the same skewed outlier activation distribution!
                let mut x_bf16 = vec![0u16; k];
                let mut x_f32 = vec![0.0f32; k];
                for i in 0..k {
                    let std_scale = raw_var[i].sqrt();
                    let v = (((i * 73 + 19) % 200) as f32 - 100.0) * 0.0125 * std_scale;
                    let b = half::bf16::from_f32(v);
                    x_bf16[i] = b.to_bits();
                    x_f32[i] = b.to_f32();
                }
                let mut y_ref = vec![0.0f32; n];
                let c_blks = k / 128;
                for r in 0..n {
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        let sc = s_inv[(r / 128) * c_blks + (c / 128)];
                        let wv = decode_fp8(w_fp8[r * k + c]) * sc;
                        acc += wv * x_f32[c];
                    }
                    y_ref[r] = acc;
                }

                let prep_k = gpu.kernel("fq4_gauge_moe", "glm53_fq4_prepare_input_decode_sm121")?;
                let e8_k = gpu.kernel("fq4_gauge_moe", "fq4_e8f16_moe_sm121")?;

                let u32_bytes =
                    |s: &[u32]| -> Vec<u8> { s.iter().flat_map(|x| x.to_le_bytes()).collect() };
                let u16_bytes =
                    |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|x| x.to_le_bytes()).collect() };
                let f32_bytes =
                    |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|x| x.to_le_bytes()).collect() };

                let d_x = gpu.alloc(k * 2)?;
                let d_qin = gpu.alloc(q_in_u32.len() * 4)?;
                let d_qout = gpu.alloc(q_out_u32.len() * 4)?;
                // `glm53_fq4_prepare_input_decode_sm121` broadcasts across `TOP_K = 8` slots!
                let d_xrot = gpu.alloc(8 * k * 2)?;
                let d_ap = gpu.alloc(8 * (k / 2))?;
                let d_asc = gpu.alloc(8 * (k / 16))?;
                let d_as2 = gpu.alloc(8 * 4)?;
                gpu.copy_h2d(&u16_bytes(&x_bf16), d_x)?;
                gpu.copy_h2d(&u32_bytes(&q_in_u32), d_qin)?;
                gpu.copy_h2d(&u32_bytes(&q_out_u32), d_qout)?;

                KernelLaunch::new(gpu, prep_k)
                    .grid([1, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(d_x)
                    .arg_ptr(d_qin)
                    .arg_ptr(d_xrot)
                    .arg_ptr(d_ap)
                    .arg_ptr(d_asc)
                    .arg_ptr(d_as2)
                    .arg_u32(k as u32)
                    .launch(stream)?;

                let d_cbb = gpu.alloc(3954 * 4)?;
                let d_cbm = gpu.alloc(3954 * 2)?;
                let d_cbd = gpu.alloc(2272 * 4)?;
                gpu.copy_h2d(&u32_bytes(cb.bucket_base_table()), d_cbb)?;
                gpu.copy_h2d(&u16_bytes(cb.bucket_meta_table()), d_cbm)?;
                gpu.copy_h2d(&u32_bytes(cb.direct_words_table()), d_cbd)?;

                let d_swiz = gpu.alloc(words_per_e * 4)?;
                gpu.copy_h2d(&u32_bytes(&swizzled[..words_per_e]), d_swiz)?;
                let d_ptrs = gpu.alloc(8)?;
                gpu.copy_h2d(&d_swiz.0.to_le_bytes(), d_ptrs)?;
                let d_s2 = gpu.alloc(e_count * 4)?;
                let d_rb = gpu.alloc(e_count * n)?;
                let d_ids = gpu.alloc(4)?;
                gpu.copy_h2d(&f32_bytes(&tsc), d_s2)?;
                gpu.copy_h2d(&row_bases, d_rb)?;
                gpu.copy_h2d(&0u32.to_le_bytes(), d_ids)?;

                let d_c = gpu.alloc(n * 2)?;
                KernelLaunch::new(gpu, e8_k)
                    .grid([(n as u32).div_ceil(128), 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(d_ap)
                    .arg_ptr(d_asc)
                    .arg_ptr(d_as2)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(d_cbb)
                    .arg_ptr(d_cbm)
                    .arg_ptr(d_cbd)
                    .arg_ptr(d_s2)
                    .arg_ptr(d_rb)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(d_ptrs)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(d_qout)
                    .arg_ptr(d_ids)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(d_c)
                    .arg_u32(1)
                    .arg_u32(n as u32)
                    .arg_u32(k as u32)
                    .arg_u32(0)
                    .arg_u32(1)
                    .launch(stream)?;
                gpu.synchronize(stream)?;

                let mut y_bytes = vec![0u8; n * 2];
                gpu.copy_d2h(d_c, &mut y_bytes)?;
                let mut sig2 = 0.0f64;
                let mut err2 = 0.0f64;
                let mut dot = 0.0f64;
                let mut g2 = 0.0f64;
                for r in 0..n {
                    let yg = half::bf16::from_bits(u16::from_le_bytes([
                        y_bytes[2 * r],
                        y_bytes[2 * r + 1],
                    ]))
                    .to_f32() as f64;
                    let yr = y_ref[r] as f64;
                    sig2 += yr * yr;
                    err2 += (yr - yg) * (yr - yg);
                    dot += yr * yg;
                    g2 += yg * yg;
                }
                let out_sqnr = 10.0 * (sig2 / err2).log10();
                let cos = dot / (sig2.sqrt() * g2.sqrt());
                let pack_gib = (304_403_251_200.0 * bpw / 8.0) / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "  [L{layer_idx:02} {proj_name:<9} {mode_tag}] {bpw:.3} bpw ({pack_gib:5.2} GiB) | W-SQNR={weight_sqnr:5.2} dB, H-SQNR={hess_sqnr:5.2} dB | GPU GEMV SQNR={out_sqnr:5.2} dB, cos={cos:.6}"
                );

                for p in [
                    d_x, d_qin, d_qout, d_xrot, d_ap, d_asc, d_as2, d_cbb, d_cbm, d_cbd, d_swiz,
                    d_ptrs, d_s2, d_rb, d_ids, d_c,
                ] {
                    gpu.free(p)?;
                }
            }
        }
    }
    Ok(())
}

fn dump_calibration_activations(backend: Arc<dyn GpuBackend>) -> Result<()> {
    // 24 rich multi-domain calibration passages (~3,000+ tokens) spanning systems, DB, biology,
    // thermo, Python/Rust/C++/TS/SQL code, JSON tool calls, math/calculus/probability, multi-turn
    // chat, and Chinese (zh) to maximize expert coverage across all 288 experts while remaining
    // strictly disjoint from `glm53_kl_gate.rs` (`EVAL_PROMPTS`) and our live serve benchmarks.
    const CAL_PROMPTS: [&str; 24] = [
        "[gMASK]<sop><|user|>\nExplain how TCP BBRv3 estimates bottleneck bandwidth and minimum round-trip propagation delay during Startup, Drain, ProbeBW, and ProbeRTT phases.<|assistant|>\n<think></think>TCP BBRv3 models an end-to-end network path using two physical parameters: bottleneck delivery rate BtlBw and minimum propagation delay RTprop. During ProbeBW, BBRv3 cycles pacing_gain through Cruise, Refill, Up, and Down sub-states while bounding inflight data below inflight_hi whenever packet loss exceeds two percent.",
        "[gMASK]<sop><|user|>\nDescribe PostgreSQL Multi-Version Concurrency Control tuple visibility rules, Heap-Only Tuple updates, and Write-Ahead Log LSN ordering.<|assistant|>\n<think></think>Every PostgreSQL heap tuple header stores xmin and xmax transaction identifiers alongside infomask hint bits. A snapshot considers a tuple visible when xmin committed prior to the snapshot horizon and xmax is either invalid, aborted, or still in progress. Heap-Only Tuple updates avoid index bloat when no indexed column changes and free space exists on the same 8 KiB page.",
        "[gMASK]<sop><|user|>\nDetail the molecular mechanism of peptide bond catalysis and EF-G GTP-driven translocation inside the 70S bacterial ribosome.<|assistant|>\n<think></think>Inside the 50S ribosomal subunit peptidyl transferase center, 23S rRNA nucleotides position the A-site aminoacyl-tRNA alpha-amino nucleophile against the P-site peptidyl-tRNA ester carbonyl via a proton-shuttle network on the P-site A76 2'-hydroxyl group. Following transpeptidation, elongation factor EF-G hydrolyzes GTP to unlock 30S head swiveling and ratchet tRNAs into canonical P and E sites.",
        "[gMASK]<sop><|user|>\nCompare reversible Carnot heat engine efficiency against an air-standard Otto cycle on a temperature-entropy diagram.<|assistant|>\n<think></think>On a temperature-entropy diagram, a reversible Carnot cycle forms a rectangle bounded by isothermal heat addition at T_H, isentropic expansion, isothermal heat rejection at T_C, and isentropic compression, yielding thermal efficiency 1 - T_C / T_H. By contrast, an ideal Otto cycle transfers heat along constant-volume isochores, so its efficiency 1 - r^(1 - gamma) depends on the volumetric compression ratio r.",
        "[gMASK]<sop><|user|>\nWalk through how Python's asyncio event loop schedules coroutines over epoll file-descriptor readiness notifications and propagates CancelledError.<|assistant|>\n<think></think>An asyncio event loop registers non-blocking sockets with the Linux epoll instance and polls readiness queues each iteration. Ready callbacks resume suspended Task wrappers by invoking coroutine.send(None). Cancelling a Task schedules coroutine.throw(CancelledError) on the next tick so try/finally resource cleanup blocks execute deterministically before the Task transitions to cancelled.",
        "[gMASK]<sop><|user|>\nContrast proton-proton chain fusion in solar-mass stars with the carbon-nitrogen-oxygen catalytic cycle and triple-alpha helium burning.<|assistant|>\n<think></think>Below roughly fifteen million kelvin, main-sequence stars fuse hydrogen primarily via the proton-proton chain, rate-limited by weak-interaction deuterium formation. Above seventeen million kelvin, the CNO cycle dominates because proton captures onto carbon-12, nitrogen-14, and oxygen-15 have steep Coulomb-barrier temperature sensitivity T^17, whereas core helium burning requires 10^8 K to tunnel through the transient beryllium-8 resonance into carbon-12.",
        "[gMASK]<sop><|user|>\nExplain Static Single Assignment dominance frontiers, iterated phi-function insertion, and Chaitin-Briggs graph-coloring register coalescing.<|assistant|>\n<think></think>In a control-flow graph, node d strictly dominates n if every path from entry to n passes through d without d equaling n; the dominance frontier DF(d) contains join nodes where d dominates a predecessor but does not strictly dominate the join itself. Iterated dominance frontiers place minimal SSA phi nodes, after which interference-graph coloring coalesces non-interfering move-related live ranges.",
        "[gMASK]<sop><|user|>\nHow does slab dehydration trigger partial melting in the overlying mantle wedge along Wadati-Benioff subduction zones?<|assistant|>\n<think></think>As oceanic lithosphere descends along a Wadati-Benioff zone, increasing pressure and temperature drive prograde metamorphic breakdown of hydrous minerals such as lawsonite, chlorite, and serpentine. Expelled aqueous fluids migrate upward into the hot asthenospheric mantle wedge, depressing the peridotite solidus by several hundred degrees Celsius and generating calc-alkaline arc magmas.",
        "[gMASK]<sop><|user|>\nWrite a lock-free C++20 single-producer single-consumer ring buffer using acquire-release atomics and cache-line padding.<|assistant|>\n<think></think>```cpp\n#include <atomic>\n#include <array>\n#include <optional>\ntemplate <typename T, size_t N>\nclass SpscRing {\n    static_assert((N & (N - 1)) == 0);\n    alignas(64) std::atomic<size_t> head_{0};\n    alignas(64) std::atomic<size_t> tail_{0};\n    std::array<T, N> buf_{};\npublic:\n    bool push(const T& v) {\n        const size_t h = head_.load(std::memory_order_relaxed);\n        const size_t next = (h + 1) & (N - 1);\n        if (next == tail_.load(std::memory_order_acquire)) return false;\n        buf_[h] = v;\n        head_.store(next, std::memory_order_release);\n        return true;\n    }\n};\n```",
        "[gMASK]<sop><|user|>\nImplement a TypeScript async LRU cache with stale-while-revalidate deduplication of concurrent in-flight promises.<|assistant|>\n<think></think>```ts\nexport class AsyncLru<K, V> {\n  private map = new Map<K, { value: V; exp: number }>();\n  private inflight = new Map<K, Promise<V>>();\n  constructor(private cap: number, private ttlMs: number) {}\n  async get(key: K, loader: () => Promise<V>): Promise<V> {\n    const now = Date.now();\n    const hit = this.map.get(key);\n    if (hit && hit.exp > now) {\n      this.map.delete(key); this.map.set(key, hit);\n      return hit.value;\n    }\n    let p = this.inflight.get(key);\n    if (!p) {\n      p = loader().then((value) => {\n        this.map.set(key, { value, exp: Date.now() + this.ttlMs });\n        if (this.map.size > this.cap) this.map.delete(this.map.keys().next().value!);\n        return value;\n      }).finally(() => this.inflight.delete(key));\n      this.inflight.set(key, p);\n    }\n    return p;\n  }\n}\n```",
        "[gMASK]<sop><|user|>\nCall weather and flight tools in parallel for Tokyo (HND) and Zurich (ZRH) on 2026-05-14.<|assistant|>\n<think></think>{\"tool_calls\": [{\"id\": \"call_1\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Tokyo\\\", \\\"date\\\": \\\"2026-05-14\\\", \\\"units\\\": \\\"metric\\\"}\"}}, {\"id\": \"call_2\", \"type\": \"function\", \"function\": {\"name\": \"search_flights\", \"arguments\": \"{\\\"origin\\\": \\\"HND\\\", \\\"destination\\\": \\\"ZRH\\\", \\\"departure_date\\\": \\\"2026-05-14\\\", \\\"nonstop\\\": true}\"}}]}",
        "[gMASK]<sop><|user|>\nWrite a Go HTTP middleware that enforces a token-bucket rate limiter per client IP and returns Retry-After headers.<|assistant|>\n<think></think>```go\nfunc RateLimit(rps float64, burst int) func(http.Handler) http.Handler {\n    var mu sync.Mutex\n    buckets := make(map[string]*rate.Limiter)\n    return func(next http.Handler) http.Handler {\n        return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {\n            ip, _, _ := net.SplitHostPort(r.RemoteAddr)\n            mu.Lock()\n            lim, ok := buckets[ip]\n            if !ok { lim = rate.NewLimiter(rate.Limit(rps), burst); buckets[ip] = lim }\n            mu.Unlock()\n            if !lim.Allow() { w.Header().Set(\"Retry-After\", \"1\"); http.Error(w, \"rate limited\", 429); return }\n            next.ServeHTTP(w, r)\n        })\n    }\n}\n```",
        "[gMASK]<sop><|user|>\nProve using Cauchy-Schwarz and Jensen's inequality that the Kullback-Leibler divergence D_KL(P || Q) is always non-negative and equals zero if and only if P = Q almost everywhere.<|assistant|>\n<think></think>Let P and Q be probability distributions with P << Q. Since -log(t) is strictly convex on (0, infinity) with -log(t) >= 1 - t (equality iff t = 1), substituting t = Q(x)/P(x) gives D_KL(P || Q) = sum_x P(x) (-log(Q(x)/P(x))) >= sum_x P(x) (1 - Q(x)/P(x)) = sum_x P(x) - sum_x Q(x) = 1 - 1 = 0. Strict convexity forces equality iff Q(x)/P(x) = 1 for all x in supp(P).",
        "[gMASK]<sop><|user|>\nCompute the closed-form integral of x^2 * exp(-a * x^2) from -infinity to +infinity for a > 0 via Feynman differentiation under the integral sign.<|assistant|>\n<think></think>Start from the Gaussian integral I(a) = int_{-inf}^{inf} exp(-a x^2) dx = sqrt(pi) * a^(-1/2). Differentiating both sides with respect to the parameter a yields I'(a) = -int_{-inf}^{inf} x^2 exp(-a x^2) dx = -(1/2) sqrt(pi) a^(-3/2). Negating gives int_{-inf}^{inf} x^2 exp(-a x^2) dx = sqrt(pi) / (2 a^(3/2)).",
        "[gMASK]<sop><|user|>\nA biased coin lands heads with probability p = 0.3. Find the expected number of flips until two consecutive heads occur.<|assistant|>\n<think></think>Let E be the expected flips from the start and E_H the expected additional flips given the last flip was heads. Then E = 1 + p * E_H + (1 - p) * E and E_H = 1 + (1 - p) * E. Substituting E_H into the first equation gives p * E = 1 + p + p(1 - p) E, so p^2 E = 1 + p, hence E = (1 + p) / p^2 = 1.3 / 0.09 = 130/9 ≈ 14.444 flips.",
        "[gMASK]<sop><|user|>\nWrite a SQL query using window functions to compute 7-day rolling revenue and rank top-3 merchants per region.<|assistant|>\n<think></think>```sql\nWITH daily AS (\n  SELECT region, merchant_id, sale_date, SUM(amount_cents) AS rev\n  FROM orders WHERE status = 'settled'\n  GROUP BY region, merchant_id, sale_date\n), rolling AS (\n  SELECT region, merchant_id, sale_date,\n         SUM(rev) OVER (PARTITION BY region, merchant_id ORDER BY sale_date RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW) AS rev_7d\n  FROM daily\n)\nSELECT * FROM (SELECT *, DENSE_RANK() OVER (PARTITION BY region, sale_date ORDER BY rev_7d DESC) AS rk FROM rolling) t WHERE rk <= 3;\n```",
        "[gMASK]<sop><|user|>\n请详细解释Transformer架构中旋转位置编码（RoPE）如何通过复数乘法将相对位置信息注入注意力点积。<|assistant|>\n<think></think>旋转位置编码（RoPE）将查询向量 q 和键向量 k 的每两个相邻维度配对为二维平面向量，并在位置 m 和 n 处分别施加角度为 m*theta_i 与 n*theta_i 的二维正交旋转矩阵 R_m 和 R_n。由于正交矩阵满足 R_m^T R_n = R_{n-m}，注意力内积 (R_m q)^T (R_n k) = q^T R_{n-m} k 仅依赖于相对位置差 n - m，既保留了向量模长不变性，又具备良好的长序列外推能力。",
        "[gMASK]<sop><|user|>\n用中文简述中国宋代活字印刷术、指南针与火药三项发明对欧亚大陆技术传播的历史影响。<|assistant|>\n<think></think>北宋毕昇发明的胶泥活字印刷术显著降低了典籍复制成本，推动了科举教育与科学著作的广泛流传；水罗盘与旱罗盘应用于远洋航海，使船舶在阴雨与夜间依然能够精准定向；火药配方从炼丹与烟火演进至突火枪与震天雷等军械，经丝绸之路与海上贸易传往阿拉伯地区与欧洲后，深刻改变了世界航海、军事与知识传播格局。",
        "[gMASK]<sop><|user|>\nHey! I'm planning a 4-day trip to Lisbon in October with two friends. Any neighborhood tips and food spots?<|assistant|>\n<think></think>October is ideal for Lisbon—warm afternoons, lighter crowds, and crisp evenings. Base yourselves in Principe Real or Chiado for walkable cafes and easy tram access, then spend one morning exploring Alfama's steep tiled alleys before catching sunset at Miradouro da Senhora do Monte. For food, grab warm pasteis de nata straight from the oven at Manteigaria, book Taberna da Rua das Flores for seasonal petiscos, and take the ferry across the Tagus to Cacilhas for grilled sea bass along the water.",
        "[gMASK]<sop><|user|>\nWhat should I check first when my sourdough boule comes out dense and gummy with big tunnels near the top crust?<|assistant|>\n<think></think>Big cavernous tunnels under the crust paired with a dense, gummy bottom crumb is the classic signature of under-fermentation (often called fool's crumb). First check your starter peak activity—it should double or triple within 4 to 5 hours at 24 C before mixing. Next measure dough temperature during bulk fermentation and let the dough rise a full 50 to 75 percent by volume with visible bubbles along the sides before shaping.",
        "[gMASK]<sop><|user|>\nExplain how Linux io_uring submission and completion ring buffers eliminate per-I/O syscalls using memory barriers.<|assistant|>\n<think></think>io_uring maps two lock-free circular rings—the Submission Queue (SQ) and Completion Queue (CQ)—into memory shared between userspace and the kernel. Userspace writes SQE descriptors, updates the SQ tail pointer with a release store, and submits an entire batch with one io_uring_enter syscall (or zero syscalls under SQPOLL). The kernel harvests SQEs, dispatches NVMe or socket operations asynchronously, and publishes CQEs with a release store so userspace can reap completions via an acquire load.",
        "[gMASK]<sop><|user|>\nWrite a Python generator that parses NDJSON logs from a gzipped file, filters HTTP 5xx errors, and computes p95 latency per endpoint.<|assistant|>\n<think></think>```python\nimport gzip, json\nfrom collections import defaultdict\n\ndef p95_errors(path: str) -> dict[str, float]:\n    lat: dict[str, list[float]] = defaultdict(list)\n    with gzip.open(path, 'rt', encoding='utf-8') as fh:\n        for line in fh:\n            rec = json.loads(line)\n            if 500 <= rec.get('status', 0) < 600:\n                lat[rec['endpoint']].append(float(rec['latency_ms']))\n    out = {}\n    for ep, vals in lat.items():\n        vals.sort()\n        out[ep] = vals[min(len(vals) - 1, int(0.95 * len(vals)))]\n    return out\n```",
        "[gMASK]<sop><|user|>\nSummarize the differences between symmetric AES-256-GCM authenticated encryption and asymmetric X25519 + Ed25519 key exchange and signatures in TLS 1.3.<|assistant|>\n<think></think>In TLS 1.3, ephemeral X25519 elliptic-curve Diffie-Hellman establishes a forward-secret shared secret over Curve25519, while Ed25519 provides fast deterministic Edwards-curve digital signatures to authenticate the server's handshake transcript. Once HKDF derives traffic keys, bulk application records are encrypted and authenticated with AES-256-GCM (an AEAD cipher combining CTR mode encryption with GHASH polynomial MACs), rejecting any tampered ciphertext before plaintext release.",
        "[gMASK]<sop><|user|>\nInspect the git diff below and return a JSON patch plan fixing the off-by-one bug in binary search.\n```diff\n- while lo < hi {\n-     let mid = (lo + hi) / 2;\n+ while lo <= hi {\n```\n<|assistant|>\n<think></think>{\"tool_calls\": [{\"id\": \"call_edit_1\", \"type\": \"function\", \"function\": {\"name\": \"apply_patch\", \"arguments\": \"{\\\"file\\\": \\\"src/search.rs\\\", \\\"fix\\\": \\\"Use mid = lo + (hi - lo) / 2 to avoid usize overflow and guard hi == 0 before hi = mid - 1 when using inclusive bounds.\\\"}\"}}]}",
    ];

    let dump_dir = std::env::var("ATLAS_GLM53_DUMP_MOE_ACTS")
        .unwrap_or_else(|_| "/tmp/glm53_imatrix_acts".to_string());
    let model_dir = Path::new("/home/flocka/models/GLM-5.3-Flash-FQ4");
    let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("loading tokenizer.json: {e}"))?;

    println!(
        "[imatrix] Loading 45-layer GLM-5.3-Flash to capture calibration activations into `{dump_dir}`..."
    );
    let model = build_glm53_fq4_concrete(model_dir, backend.clone(), 2048)?;
    let stream = backend.default_stream();

    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for (idx, prompt) in CAL_PROMPTS.iter().enumerate() {
        let enc = tokenizer
            .encode(*prompt, false)
            .map_err(|e| anyhow::anyhow!("encoding cal prompt {idx}: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().to_vec();
        anyhow::ensure!(
            ids.len() >= 32,
            "cal prompt {idx} has {} tokens (< 32 dump threshold)",
            ids.len()
        );
        seqs.push(ids);
    }
    if let Ok(extra_path) = std::env::var("ATLAS_GLM53_CAL_TOKENS_FILE") {
        let raw = std::fs::read(&extra_path)?;
        let mut off = 0usize;
        while off + 4 <= raw.len() {
            let n = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            anyhow::ensure!(off + n * 4 <= raw.len(), "truncated cal tokens file");
            let mut ids = Vec::with_capacity(n);
            for c in raw[off..off + n * 4].chunks_exact(4) {
                ids.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            off += n * 4;
            if ids.len() >= 32 {
                seqs.push(ids);
            }
        }
        println!(
            "[imatrix] Loaded extra calibration sequences from `{extra_path}` -> total {} sequences",
            seqs.len()
        );
    }

    let mut total_tokens = 0usize;
    for (idx, ids) in seqs.iter().enumerate() {
        let mut seq = model.alloc_sequence()?;
        let _ = model.prefill(ids, &mut seq, stream)?;
        model.synchronize_stream(stream)?;
        model.free_sequence(&mut seq)?;
        total_tokens += ids.len();
        println!(
            "  [cal {}/{}] captured {} tokens (running total = {total_tokens})",
            idx + 1,
            seqs.len(),
            ids.len()
        );
    }
    model.free()?;

    let mut verified = 0usize;
    let expected_bytes = (total_tokens * 4096 * 2) as u64;
    for layer in 3..45usize {
        let p = Path::new(&dump_dir).join(format!("layer-{layer:02}.bf16"));
        let bytes = std::fs::metadata(&p)?.len();
        anyhow::ensure!(
            bytes == expected_bytes,
            "{}: got {bytes} B, expected {expected_bytes} B",
            p.display()
        );
        verified += 1;
    }
    println!(
        "[imatrix DONE] Verified {verified} MoE activation files ({total_tokens} tokens x 4096 BF16 = {:.2} MiB/layer) in `{dump_dir}`",
        expected_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn bench_spec_pipeline(backend: Arc<dyn GpuBackend>) -> Result<()> {
    let model_dir = Path::new("/home/flocka/models/GLM-5.3-Flash-FQ4");
    let draft_dir = Path::new("/home/flocka/models/GLM-5.3-Flash-DFlash2-bf582e4");
    let t_load = Instant::now();
    let model =
        build_glm53_fq4_concrete_with_dflash2(model_dir, backend.clone(), 2048, Some(draft_dir))?;
    println!(
        "[bench-spec] Loaded 45-layer GLM-5.3-Flash + DFlash2 in {:.2}s",
        t_load.elapsed().as_secs_f64()
    );
    let gpu = model.gpu();
    let stream = gpu.create_stream()?;
    let prompt: Vec<u32> = [151_331u32, 963, 8_568, 14, 21, 8, 374, 372]
        .iter()
        .copied()
        .cycle()
        .take(64)
        .collect();

    let median = |vals: &mut [f64]| -> f64 {
        vals.sort_by(f64::total_cmp);
        vals[vals.len() / 2]
    };

    // 1. Prefill + T=1 walk + DFlash2 propose
    let mut seq = model.alloc_sequence()?;
    let logits = model.prefill(&prompt, &mut seq, stream)?;
    gpu.synchronize(stream)?;
    let mut tok = model.argmax_host(logits)?;

    let mut prop_ms = Vec::new();
    for i in 0..10 {
        gpu.synchronize(stream)?;
        let t0 = Instant::now();
        let drafts = model.run_mtp_propose_multi(tok, seq.seq_len, 7, &mut seq, stream, None)?;
        gpu.synchronize(stream)?;
        if i >= 2 {
            prop_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let _ = drafts;
    }
    println!(
        "[bench-spec] DFlash-2 propose (block=8 -> 7 drafts, ctx=64): median = {:.2} ms",
        median(&mut prop_ms)
    );

    let mut walk_ms = Vec::new();
    for i in 0..12 {
        gpu.synchronize(stream)?;
        let t0 = Instant::now();
        let lg = model.decode_token(tok, stream)?;
        gpu.synchronize(stream)?;
        if i >= 3 {
            walk_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        tok = model.argmax_host(lg)?;
    }
    let m1 = median(&mut walk_ms);
    println!(
        "[bench-spec] Target T=1 decode_token: median = {:.2} ms ({:.2} tok/s)",
        m1,
        1000.0 / m1
    );
    model.free_sequence(&mut seq)?;

    // 2. Verify widths k = 2, 4, 6, 8 (exact vs non-exact vs graph replay)
    for &k in &[2usize, 4, 6, 8] {
        let block: Vec<u32> = (0..k).map(|i| prompt[i]).collect();

        let mut seq = model.alloc_sequence()?;
        let _ = model.prefill(&prompt, &mut seq, stream)?;
        let mut exact_ms = Vec::new();
        for i in 0..8 {
            gpu.synchronize(stream)?;
            let t0 = Instant::now();
            let _ = model.verify_tokens_full_exact(&block, stream)?;
            gpu.synchronize(stream)?;
            if i >= 2 {
                exact_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let me = median(&mut exact_ms);
        model.free_sequence(&mut seq)?;

        let mut seq = model.alloc_sequence()?;
        let _ = model.prefill(&prompt, &mut seq, stream)?;
        let mut batched_ms = Vec::new();
        for i in 0..8 {
            gpu.synchronize(stream)?;
            let t0 = Instant::now();
            let _ = model.verify_tokens_full(&block, stream)?;
            gpu.synchronize(stream)?;
            if i >= 2 {
                batched_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let mb = median(&mut batched_ms);
        let graph_ms = if std::env::var("ATLAS_GLM53_WIDE_TIMING").as_deref() != Ok("1") {
            let (_, sec) = model.verify_tokens_full_graph_probe(&block, stream)?;
            sec * 1e3
        } else {
            f64::NAN
        };
        model.free_sequence(&mut seq)?;

        println!(
            "[bench-spec] Verify k={k}: exact_verify = {me:6.2} ms | non_exact_wide = {mb:6.2} ms | cuda_graph_replay = {graph_ms:6.2} ms"
        );
    }

    model.free()?;
    Ok(())
}

fn main() -> Result<()> {
    let backend: Arc<dyn GpuBackend> =
        Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);
    let gpu = backend.as_ref();
    let stream = gpu.default_stream();

    if std::env::args().any(|a| a == "--bench-spec") {
        return bench_spec_pipeline(backend);
    }
    if std::env::args().any(|a| a == "--dump-cal-acts") {
        return dump_calibration_activations(backend);
    }
    if std::env::args().any(|a| a == "--verify-e8f16") {
        return verify_e8f16_real_weights(gpu, stream);
    }

    let spine_shapes = [
        ("kda.qkv_proj", 34usize, 24_576u32, 4_096u32),
        ("kda.o_proj", 34, 4_096, 8_192),
        ("dsa.q_a_proj", 11, 1_536, 4_096),
        ("dsa.q_b_proj", 11, 16_384, 1_536),
        ("dsa.o_proj", 11, 4_096, 16_384),
        ("dsa.indexer_wq_b", 11, 4_096, 1_536),
        ("dense.gate_up", 6, 12_288, 4_096),
        ("dense.down", 3, 4_096, 12_288),
        ("shared_exp.gate_up", 84, 2_048, 4_096),
        ("shared_exp.down", 42, 4_096, 2_048),
        ("lm_head", 1, 154_880, 4_096),
    ];

    for &rows in &[1u32, 4, 8] {
        println!("\n=== Spine Projections Total (`M = {rows}`) ===");
        let mut tot = 0.0;
        for &(name, cnt, n, k) in &spine_shapes {
            tot += bench_nvfp4_shape(gpu, name, cnt, n, k, rows, stream)?;
        }
        println!("  ==> TOTAL 45-Layer Spine + LM Head (`M = {rows}`): {tot:.2} ms/step");
    }

    // Benchmark 1 real MoE layer (`layer-03.safetensors`) via a 1-layer temporary manifest!
    let tmp_pack = Path::new("/tmp/glm53_1layer_prof");
    std::fs::create_dir_all(tmp_pack.join("layers"))?;
    let l3_real =
        Path::new("/home/flocka/models/GLM-5.3-Flash-FQ4/fq4-k288/layers/layer-03.safetensors");
    let l3_link = tmp_pack.join("layers/layer-03.safetensors");
    let _ = std::fs::remove_file(&l3_link);
    std::os::unix::fs::symlink(l3_real, &l3_link)?;
    let l3_bytes = std::fs::metadata(l3_real)?.len();
    let manifest = serde_json::json!({
        "format": GLM53_FQ4_FORMAT_ID,
        "layers_present": 1,
        "experts_per_layer": 288,
        "tile_k": 1024,
        "total_pack_bytes": l3_bytes,
        "shards": [{ "layer": 3, "file": "layers/layer-03.safetensors", "file_bytes": l3_bytes }]
    });
    std::fs::write(
        tmp_pack.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let arena = Arc::new(Fq4ExpertArena::load_with_geometry(
        tmp_pack,
        GLM53_FQ4_FORMAT_ID,
        1,
        288,
        4096,
        2048,
        None,
        &backend,
    )?);
    let moe = Glm53Fq4RoutedMoe::new(backend.clone(), arena)?;

    println!("\n=== Routed MoE (`fq4_dfloat4_moe_sm121`, projected x42 layers) ===");
    for &(rows, unique_stride, desc) in &[
        (1u32, 1u32, "T=1 decode (8 active experts/layer)"),
        (4, 3, "T=4 DFlash2 drafts=3 (~24 unique experts/layer)"),
        (8, 6, "T=8 DFlash2 drafts=7 (~46 unique experts/layer)"),
    ] {
        let x_in = gpu.alloc((rows as usize) * 4096 * 2)?;
        let sh_in = gpu.alloc((rows as usize) * 4096 * 2)?;
        let y_out = gpu.alloc((rows as usize) * 4096 * 2)?;
        let r_ids = gpu.alloc((rows as usize) * 8 * 4)?;
        let r_w = gpu.alloc((rows as usize) * 8 * 4)?;
        gpu.memset(x_in, 0x3C, (rows as usize) * 4096 * 2)?;
        gpu.memset(sh_in, 0x38, (rows as usize) * 4096 * 2)?;

        let mut ids_host = Vec::with_capacity((rows as usize) * 8);
        let mut w_host = Vec::with_capacity((rows as usize) * 8);
        for r in 0..rows {
            for k in 0..8u32 {
                // Realistic overlap across consecutive draft tokens (`~55-70%` unique experts)
                let eid = (r * unique_stride + k * 7) % 288;
                ids_host.extend_from_slice(&eid.to_le_bytes());
                w_host.extend_from_slice(&(0.125f32).to_le_bytes());
            }
        }
        gpu.copy_h2d(&ids_host, r_ids)?;
        gpu.copy_h2d(&w_host, r_w)?;

        for _ in 0..5 {
            moe.forward_routed_and_combine(gpu, 3, rows, x_in, r_ids, r_w, sh_in, y_out, stream)?;
        }
        gpu.synchronize(stream)?;

        let reps = 40usize;
        let t0 = Instant::now();
        for _ in 0..reps {
            moe.forward_routed_and_combine(gpu, 3, rows, x_in, r_ids, r_w, sh_in, y_out, stream)?;
        }
        gpu.synchronize(stream)?;
        let per_layer_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (reps as f64);
        println!(
            "  [{desc:<48}]: {per_layer_ms:6.3} ms/layer -> {:6.2} ms / 42 layers",
            per_layer_ms * 42.0
        );

        gpu.free(x_in)?;
        gpu.free(sh_in)?;
        gpu.free(y_out)?;
        gpu.free(r_ids)?;
        gpu.free(r_w)?;
    }

    let _ = std::fs::remove_dir_all(tmp_pack);
    drop(moe);

    // Benchmark Fixed-Rate `fq4_e8f16_moe_sm121` (`2.25 bpw` Gosset E8-16 + 4-bit per-16 UE4M3)
    // across a real 2.04 GB 288-expert cold-L2 pool!
    println!(
        "\n=== Routed MoE (`fq4_e8f16_moe_sm121` Fixed-Rate 2.25 bpw Gosset E8-16, cold-L2 x42 layers) ==="
    );
    let e8_k = gpu.kernel("fq4_gauge_moe", "fq4_e8f16_moe_sm121")?;
    let proj_bytes = 2_359_296usize; // Exact 2.2500 bpw for [2048, 4096] and [4096, 2048]
    let num_e = 288usize;
    let w1_pool = gpu.alloc(num_e * proj_bytes)?;
    let w3_pool = gpu.alloc(num_e * proj_bytes)?;
    let w2_pool = gpu.alloc(num_e * proj_bytes)?;
    gpu.memset(w1_pool, 0x35, num_e * proj_bytes)?;
    gpu.memset(w3_pool, 0x53, num_e * proj_bytes)?;
    gpu.memset(w2_pool, 0x2B, num_e * proj_bytes)?;

    let cb_base = gpu.alloc(3954 * 4)?;
    let cb_meta = gpu.alloc(3954 * 2)?;
    let cb_direct = gpu.alloc(2272 * 4)?;
    gpu.memset(cb_base, 0x21, 3954 * 4)?;
    gpu.memset(cb_meta, 0x05, 3954 * 2)?;
    gpu.memset(cb_direct, 0x32, 2272 * 4)?;

    let d_s2 = gpu.alloc(num_e * 4)?;
    let d_rb_gu = gpu.alloc(num_e * 2048)?;
    let d_rb_dn = gpu.alloc(num_e * 4096)?;
    let d_qout = gpu.alloc(4096 / 8)?;
    gpu.memset(d_s2, 0x3A, num_e * 4)?;
    gpu.memset(d_rb_gu, 0x38, num_e * 2048)?;
    gpu.memset(d_rb_dn, 0x38, num_e * 4096)?;
    gpu.memset(d_qout, 0xA5, 4096 / 8)?;

    for &(num_slots, active_unique, m_per_slot, desc) in &[
        (8u32, 8u32, 1u32, "T=1 decode (8 active experts/layer)"),
        (
            32,
            23,
            16,
            "T=4 DFlash2 drafts=3 (~23 unique experts/layer)",
        ),
        (
            48,
            34,
            16,
            "T=6 DFlash2 drafts=5 (~34 unique experts/layer)",
        ),
        (
            64,
            45,
            16,
            "T=8 DFlash2 drafts=7 (~45 unique experts/layer)",
        ),
    ] {
        let a_gu_p = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 2048)?;
        let a_gu_s = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 256)?;
        let a_s2 = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 4)?;
        let a_dn_p = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 1024)?;
        let a_dn_s = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 128)?;
        let c_gate = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 2048 * 2)?;
        let c_up = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 2048 * 2)?;
        let c_dn = gpu.alloc((num_slots as usize) * (m_per_slot as usize) * 4096 * 2)?;
        gpu.memset(
            a_gu_p,
            0x22,
            (num_slots as usize) * (m_per_slot as usize) * 2048,
        )?;
        gpu.memset(
            a_gu_s,
            0x38,
            (num_slots as usize) * (m_per_slot as usize) * 256,
        )?;
        gpu.memset(a_s2, 0x3C, (num_slots as usize) * (m_per_slot as usize) * 4)?;
        gpu.memset(
            a_dn_p,
            0x22,
            (num_slots as usize) * (m_per_slot as usize) * 1024,
        )?;
        gpu.memset(
            a_dn_s,
            0x38,
            (num_slots as usize) * (m_per_slot as usize) * 128,
        )?;

        // Build 12 distinct cold-L2 slot tables cycling across all 288 experts
        let sets = 12usize;
        let mut set_ids = Vec::with_capacity(sets);
        let mut set_p1 = Vec::with_capacity(sets);
        let mut set_p3 = Vec::with_capacity(sets);
        let mut set_p2 = Vec::with_capacity(sets);
        for s in 0..sets {
            let mut h_ids = Vec::with_capacity((num_slots as usize) * 4);
            let mut h_p1 = Vec::with_capacity((num_slots as usize) * 8);
            let mut h_p3 = Vec::with_capacity((num_slots as usize) * 8);
            let mut h_p2 = Vec::with_capacity((num_slots as usize) * 8);
            for slot in 0..num_slots {
                if slot < active_unique {
                    let eid = ((s as u32) * 23 + slot * 5) % (num_e as u32);
                    h_ids.extend_from_slice(&eid.to_le_bytes());
                    let off = (eid as u64) * (proj_bytes as u64);
                    h_p1.extend_from_slice(&(w1_pool.0 + off).to_le_bytes());
                    h_p3.extend_from_slice(&(w3_pool.0 + off).to_le_bytes());
                    h_p2.extend_from_slice(&(w2_pool.0 + off).to_le_bytes());
                } else {
                    h_ids.extend_from_slice(&u32::MAX.to_le_bytes());
                    h_p1.extend_from_slice(&0u64.to_le_bytes());
                    h_p3.extend_from_slice(&0u64.to_le_bytes());
                    h_p2.extend_from_slice(&0u64.to_le_bytes());
                }
            }
            let d_i = gpu.alloc(h_ids.len())?;
            let d_1 = gpu.alloc(h_p1.len())?;
            let d_3 = gpu.alloc(h_p3.len())?;
            let d_2 = gpu.alloc(h_p2.len())?;
            gpu.copy_h2d(&h_ids, d_i)?;
            gpu.copy_h2d(&h_p1, d_1)?;
            gpu.copy_h2d(&h_p3, d_3)?;
            gpu.copy_h2d(&h_p2, d_2)?;
            set_ids.push(d_i);
            set_p1.push(d_1);
            set_p3.push(d_3);
            set_p2.push(d_2);
        }

        let launch_3 = |s: usize| -> Result<()> {
            for &(n, k, a_p, a_sc, d_rb, ptrs, c_out) in &[
                (2048u32, 4096u32, a_gu_p, a_gu_s, d_rb_gu, set_p1[s], c_gate),
                (2048u32, 4096u32, a_gu_p, a_gu_s, d_rb_gu, set_p3[s], c_up),
                (4096u32, 2048u32, a_dn_p, a_dn_s, d_rb_dn, set_p2[s], c_dn),
            ] {
                KernelLaunch::new(gpu, e8_k)
                    .grid([n.div_ceil(128), m_per_slot.div_ceil(16), num_slots])
                    .block([256, 1, 1])
                    .arg_ptr(a_p)
                    .arg_ptr(a_sc)
                    .arg_ptr(a_s2)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(cb_base)
                    .arg_ptr(cb_meta)
                    .arg_ptr(cb_direct)
                    .arg_ptr(d_s2)
                    .arg_ptr(d_rb)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(ptrs)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(d_qout)
                    .arg_ptr(set_ids[s])
                    .arg_ptr(DevicePtr::NULL)
                    .arg_ptr(c_out)
                    .arg_u32(m_per_slot)
                    .arg_u32(n)
                    .arg_u32(k)
                    .arg_u32(0)
                    .arg_u32(1)
                    .launch(stream)?;
            }
            Ok(())
        };

        for r in 0..6 {
            launch_3(r % sets)?;
        }
        gpu.synchronize(stream)?;

        let reps = 48usize;
        let t0 = Instant::now();
        for r in 0..reps {
            launch_3(r % sets)?;
        }
        gpu.synchronize(stream)?;
        let per_layer_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (reps as f64);
        println!(
            "  [{desc:<48}]: {per_layer_ms:6.3} ms/layer -> {:6.2} ms / 42 layers",
            per_layer_ms * 42.0
        );

        for s in 0..sets {
            gpu.free(set_ids[s])?;
            gpu.free(set_p1[s])?;
            gpu.free(set_p3[s])?;
            gpu.free(set_p2[s])?;
        }
        gpu.free(a_gu_p)?;
        gpu.free(a_gu_s)?;
        gpu.free(a_s2)?;
        gpu.free(a_dn_p)?;
        gpu.free(a_dn_s)?;
        gpu.free(c_gate)?;
        gpu.free(c_up)?;
        gpu.free(c_dn)?;
    }
    gpu.free(w1_pool)?;
    gpu.free(w3_pool)?;
    gpu.free(w2_pool)?;
    gpu.free(cb_base)?;
    gpu.free(cb_meta)?;
    gpu.free(cb_direct)?;
    gpu.free(d_s2)?;
    gpu.free(d_rb_gu)?;
    gpu.free(d_rb_dn)?;
    gpu.free(d_qout)?;
    Ok(())
}
