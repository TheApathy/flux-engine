// SPDX-License-Identifier: AGPL-3.0-only

//! Standalone GB10 (`sm_121a`) microtest verifying M3 theorem kernels' GPU
//! numerical parity, memory footprint (< 256 MiB), and latency.

#[cfg(not(feature = "cuda"))]
fn main() {
    println!("theorems_sm121_microtest: compiled without `cuda` feature; skipping GPU checks.");
}

#[cfg(feature = "cuda")]
#[path = "theorems_sm121_parts/qtip_ext.rs"]
mod qtip_ext;
#[cfg(feature = "cuda")]
#[path = "theorems_sm121_parts/suite_b.rs"]
mod suite_b;

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    gpu_suite::run()
}

#[cfg(feature = "cuda")]
mod gpu_suite {
    use anyhow::{Result, ensure};
    use half::f16;
    use spark_model::layers::qwen3_attention::innerq_driver::compute_whitening_gauge_pair;
    use spark_runtime::cuda_backend::AtlasCudaBackend;
    use spark_runtime::gpu::GpuBackend;

    use super::suite_b::{
        A, call, det, dl_bf, dot, free_all, test_margin_and_qtip, test_subspace_kv, time_us, up,
        up_bf,
    };

    fn test_eym_and_butterfly(g: &dyn GpuBackend, s: u64) -> Result<()> {
        let (m, k, n, r) = (4u32, 128u32, 64u32, 8u32);
        let x = det((m * k) as usize, 1, 0.5);
        let vt = det((r * k) as usize, 2, 0.4);
        let u = det((n * r) as usize, 3, 0.4);
        let (dx, dvt, du) = (up_bf(g, &x)?, up_bf(g, &vt)?, up_bf(g, &u)?);
        let (dt, dy) = (
            g.alloc((m * r * 4) as usize)?,
            g.alloc((m * n * 2) as usize)?,
        );
        let k1 = g.kernel("eym_spike_gemm", "eym_spike_vt_proj_bf16")?;
        let k2 = g.kernel("eym_spike_gemm", "eym_spike_u_add_bf16")?;
        let us = time_us(g, s, || {
            g.memset_async(dy, 0, (m * n * 2) as usize, s)?;
            call(
                g,
                k1,
                [r, m, 1],
                [256, 1, 1],
                &[A::P(dx), A::P(dvt), A::P(dt), A::U(m), A::U(k), A::U(r)],
                s,
            )?;
            call(
                g,
                k2,
                [n.div_ceil(256), m, 1],
                [256, 1, 1],
                &[
                    A::P(dt),
                    A::P(du),
                    A::P(dy),
                    A::U(m),
                    A::U(n),
                    A::U(r),
                    A::F(1.0),
                ],
                s,
            )
        })?;
        let got = dl_bf(g, dy, (m * n) as usize)?;
        let mut err = 0.0f32;
        for mi in 0..m as usize {
            for ni in 0..n as usize {
                let mut rv = 0.0f32;
                for ri in 0..r as usize {
                    rv += u[ni * r as usize + ri]
                        * dot(
                            &x[mi * k as usize..(mi + 1) * k as usize],
                            &vt[ri * k as usize..(ri + 1) * k as usize],
                        );
                }
                err = err.max((got[mi * n as usize + ni] - rv).abs());
            }
        }
        free_all(g, &[dx, dvt, du, dt, dy]);
        ensure!(err < 0.05, "EYM spike err {err}");
        println!("[PASS] #2  eym_spike_gemm      max_err={err:.5} lat={us:.2} us");

        let (vecs, bdim, stg) = (8u32, 64u32, 6u32);
        let bx = det((vecs * bdim) as usize, 11, 1.0);
        let mut cs = Vec::with_capacity((stg * bdim) as usize);
        for st in 0..stg {
            for i in 0..bdim / 2 {
                let th = 0.13 * ((st * 31 + i) as f32).sin();
                cs.extend_from_slice(&[th.cos(), th.sin()]);
            }
        }
        let (dd, dcs) = (up_bf(g, &bx)?, up(g, &cs)?);
        let kf = g.kernel("butterfly_rot_bf16", "butterfly_rot_bf16_forward")?;
        let ki = g.kernel("butterfly_rot_bf16", "butterfly_rot_bf16_inverse")?;
        let args = [A::P(dd), A::P(dcs), A::U(vecs), A::U(bdim), A::U(stg)];
        let ub = time_us(g, s, || {
            call(g, kf, [vecs, 1, 1], [256, 1, 1], &args, s)?;
            call(g, ki, [vecs, 1, 1], [256, 1, 1], &args, s)
        })?;
        let berr = bx
            .iter()
            .zip(dl_bf(g, dd, bx.len())?)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        free_all(g, &[dd, dcs]);
        ensure!(berr < 0.05, "Butterfly err {berr}");
        println!("[PASS] #11 butterfly_rot_bf16  roundtrip_err={berr:.5} lat={ub:.2} us");
        Ok(())
    }

    fn test_d4_e8_and_bennett(g: &dyn GpuBackend, s: u64) -> Result<()> {
        let (m, n, k, gs) = (2u32, 32u32, 128u32, 32u32);
        let x = det((m * k) as usize, 21, 0.5);
        let wd4: Vec<u32> = (0..n * k / 4)
            .map(|i| {
                let v = |o: u32| (((i + o) % 5) as i8 - 2) as u8 as u32;
                (v(0) << 24) | (v(1) << 16) | (v(2) << 8) | v(3)
            })
            .collect();
        let we8: Vec<u64> = (0..n * k / 8)
            .map(|i| {
                (0..8).fold(0u64, |a, b| {
                    let q = (((i as usize + b) % 7) as i8 - 3) * 2;
                    a | ((q as u8 as u64) << (56 - b * 8))
                })
            })
            .collect();
        let sc: Vec<u16> = (0..n * k / gs)
            .map(|i| f16::from_f32(0.25 + 0.05 * (i % 4) as f32).to_bits())
            .collect();
        let (dx, dd4, de8, dsc) = (up_bf(g, &x)?, up(g, &wd4)?, up(g, &we8)?, up(g, &sc)?);
        let dy = g.alloc((m * n * 2) as usize)?;
        let kd4 = g.kernel("d4_e8_lattice_gemm", "d4_lattice_gemm_bf16")?;
        let ke8 = g.kernel("d4_e8_lattice_gemm", "e8_lattice_gemm_bf16")?;
        let ud4 = time_us(g, s, || {
            call(
                g,
                kd4,
                [n, m, 1],
                [128, 1, 1],
                &[
                    A::P(dx),
                    A::P(dd4),
                    A::P(dsc),
                    A::P(dy),
                    A::U(m),
                    A::U(n),
                    A::U(k),
                    A::U(gs),
                ],
                s,
            )
        })?;
        let gd4 = dl_bf(g, dy, (m * n) as usize)?;
        let ue8 = time_us(g, s, || {
            call(
                g,
                ke8,
                [n, m, 1],
                [128, 1, 1],
                &[
                    A::P(dx),
                    A::P(de8),
                    A::P(dsc),
                    A::P(dy),
                    A::U(m),
                    A::U(n),
                    A::U(k),
                    A::U(gs),
                ],
                s,
            )
        })?;
        let ge8 = dl_bf(g, dy, (m * n) as usize)?;
        let (mut ed4, mut ee8, ng) = (0.0f32, 0.0f32, (k / gs) as usize);
        for mi in 0..m as usize {
            for ni in 0..n as usize {
                let (mut r4, mut r8) = (0.0f32, 0.0f32);
                for ki in 0..k as usize {
                    let sv = f16::from_bits(sc[ni * ng + ki / gs as usize]).to_f32();
                    let w4 = ((wd4[ni * (k / 4) as usize + ki / 4] >> ((ki % 4) * 8)) as u8 as i8)
                        as f32;
                    let w8 = ((we8[ni * (k / 8) as usize + ki / 8] >> ((ki % 8) * 8)) as u8 as i8)
                        as f32
                        * 0.5;
                    r4 += x[mi * k as usize + ki] * w4 * sv;
                    r8 += x[mi * k as usize + ki] * w8 * sv;
                }
                ed4 = ed4.max((gd4[mi * n as usize + ni] - r4).abs());
                ee8 = ee8.max((ge8[mi * n as usize + ni] - r8).abs());
            }
        }
        free_all(g, &[dd4, de8]);
        ensure!(ed4 < 0.05 && ee8 < 0.05, "D4/E8 err {ed4}/{ee8}");
        println!(
            "[PASS] #8  d4_e8_lattice       d4_err={ed4:.5} ({ud4:.2} us) e8_err={ee8:.5} ({ue8:.2} us)"
        );

        let lut: Vec<u16> = (0..16)
            .map(|i| f16::from_f32((i as f32 - 7.5) * 0.2).to_bits())
            .collect();
        let wq4: Vec<u32> = (0..n * k / 8)
            .map(|i| 0x1357_9BDFu32.wrapping_add(i))
            .collect();
        let (dwq, dlut) = (up(g, &wq4)?, up(g, &lut)?);
        let kb = g.kernel("bennett_lut_gemv", "bennett_lut4_gemv_bf16")?;
        let ub = time_us(g, s, || {
            call(
                g,
                kb,
                [n, 1, 1],
                [128, 1, 1],
                &[
                    A::P(dx),
                    A::P(dwq),
                    A::P(dsc),
                    A::P(dlut),
                    A::P(dy),
                    A::U(1),
                    A::U(n),
                    A::U(k),
                    A::U(gs),
                ],
                s,
            )
        })?;
        let gb = dl_bf(g, dy, n as usize)?;
        let mut eb = 0.0f32;
        for ni in 0..n as usize {
            let mut rv = 0.0f32;
            for ki in 0..k as usize {
                let q = ((wq4[ni * (k / 8) as usize + ki / 8] >> ((ki % 8) * 4)) & 0xF) as usize;
                let sv = f16::from_bits(sc[ni * ng + ki / gs as usize]).to_f32();
                rv += x[ki] * f16::from_bits(lut[q]).to_f32() * sv;
            }
            eb = eb.max((gb[ni] - rv).abs());
        }
        free_all(g, &[dx, dwq, dlut, dsc, dy]);
        ensure!(eb < 0.05, "Bennett err {eb}");
        println!("[PASS] #12 bennett_lut_gemv    max_err={eb:.5} lut=32B lat={ub:.2} us");
        Ok(())
    }

    fn test_kronecker_and_gl(g: &dyn GpuBackend, s: u64) -> Result<()> {
        let (m, m1, n1, m2, n2) = (2u32, 8u32, 8u32, 8u32, 16u32);
        let (k, n) = (n1 * n2, m1 * m2);
        let (x, a, b) = (
            det((m * k) as usize, 41, 0.5),
            det((m1 * n1) as usize, 42, 0.5),
            det((m2 * n2) as usize, 43, 0.5),
        );
        let (dx, da, db) = (up_bf(g, &x)?, up_bf(g, &a)?, up_bf(g, &b)?);
        let (dt, dy) = (
            g.alloc((m * n1 * m2 * 4) as usize)?,
            g.alloc((m * n * 2) as usize)?,
        );
        let k1 = g.kernel("kronecker_peel_gemm", "kronecker_peel_stage1_bf16")?;
        let k2 = g.kernel("kronecker_peel_gemm", "kronecker_peel_stage2_add_bf16")?;
        let uk = time_us(g, s, || {
            g.memset_async(dy, 0, (m * n * 2) as usize, s)?;
            call(
                g,
                k1,
                [n1 * m2, m, 1],
                [128, 1, 1],
                &[
                    A::P(dx),
                    A::P(db),
                    A::P(dt),
                    A::U(m),
                    A::U(n1),
                    A::U(m2),
                    A::U(n2),
                ],
                s,
            )?;
            call(
                g,
                k2,
                [n.div_ceil(256), m, 1],
                [256, 1, 1],
                &[
                    A::P(dt),
                    A::P(da),
                    A::P(dy),
                    A::U(m),
                    A::U(m1),
                    A::U(n1),
                    A::U(m2),
                    A::F(1.0),
                ],
                s,
            )
        })?;
        let got = dl_bf(g, dy, (m * n) as usize)?;
        let mut ek = 0.0f32;
        for mi in 0..m as usize {
            for i1 in 0..m1 as usize {
                for i2 in 0..m2 as usize {
                    let mut rv = 0.0f32;
                    for j1 in 0..n1 as usize {
                        for j2 in 0..n2 as usize {
                            rv += a[i1 * n1 as usize + j1]
                                * b[i2 * n2 as usize + j2]
                                * x[mi * k as usize + j1 * n2 as usize + j2];
                        }
                    }
                    ek = ek.max((got[mi * n as usize + i1 * m2 as usize + i2] - rv).abs());
                }
            }
        }
        free_all(g, &[dx, da, db, dt, dy]);
        ensure!(ek < 0.05, "Kronecker err {ek}");
        println!("[PASS] #19 kronecker_peel_gemm max_err={ek:.5} lat={uk:.2} us");

        let (nq, hd, dn, off) = (4u32, 128u32, 64u32, 64u32);
        let mut cov = vec![0.0f32; (dn * dn) as usize];
        for i in 0..dn as usize {
            for j in 0..dn as usize {
                cov[i * dn as usize + j] = 0.6f32.powi((i as i32 - j as i32).abs());
            }
        }
        let (mt, minv) = compute_whitening_gauge_pair(&cov, dn as usize, 1e-2)?;
        let (q, kv) = (
            det((nq * hd) as usize, 51, 0.5),
            det((nq * hd) as usize, 52, 0.5),
        );
        let (dq, dq2, dk) = (up_bf(g, &q)?, up_bf(g, &q)?, up_bf(g, &kv)?);
        let (dmt, dmi, da) = (up(g, &mt)?, up(g, &minv)?, up(g, &[1i32])?);
        let kq = g.kernel("tq_plus_innerq_apply", "tq_plus_innerq_gl_apply_q_ptrs")?;
        let kk = g.kernel("tq_plus_innerq_apply", "tq_plus_innerq_gl_apply_k_ptrs")?;
        let qargs = [A::P(dq), A::U(hd), A::U(dn), A::U(off), A::P(dmt), A::P(da)];
        let ugl = time_us(g, s, || call(g, kq, [nq, 1, 1], [128, 1, 1], &qargs, s))?;
        call(
            g,
            kq,
            [nq, 1, 1],
            [128, 1, 1],
            &[
                A::P(dq2),
                A::U(hd),
                A::U(dn),
                A::U(off),
                A::P(dmt),
                A::P(da),
            ],
            s,
        )?;
        call(
            g,
            kk,
            [nq, 1, 1],
            [128, 1, 1],
            &[A::P(dk), A::U(hd), A::U(dn), A::U(off), A::P(dmi), A::P(da)],
            s,
        )?;
        g.synchronize(s)?;
        let (qx, kx) = (dl_bf(g, dq2, q.len())?, dl_bf(g, dk, kv.len())?);
        let mut egl = 0.0f32;
        for h in 0..nq as usize {
            let st = h * hd as usize;
            let o = dot(&q[st..st + hd as usize], &kv[st..st + hd as usize]);
            let xdot = dot(&qx[st..st + hd as usize], &kx[st..st + hd as usize]);
            egl = egl.max((o - xdot).abs());
        }
        free_all(g, &[dq, dq2, dk, dmt, dmi, da]);
        ensure!(egl < 0.05, "InnerQ GL err {egl}");
        println!("[PASS] #14 innerq_gl_apply     dot_invariance_err={egl:.5} lat={ugl:.2} us");
        Ok(())
    }

    pub fn run() -> Result<()> {
        let backend = AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?;
        let g: &dyn GpuBackend = &backend;
        let s = g.create_stream()?;
        let free0 = g.free_memory()?;
        println!(
            "=== SM121a Theorem Kernels Microtest (GPU free={:.1} MiB) ===",
            free0 as f64 / (1024.0 * 1024.0)
        );
        test_eym_and_butterfly(g, s)?;
        test_d4_e8_and_bennett(g, s)?;
        test_kronecker_and_gl(g, s)?;
        test_subspace_kv(g, s)?;
        test_margin_and_qtip(g, s)?;
        super::qtip_ext::test_qtip_stage12_parity(g, s)?;
        let delta = free0.saturating_sub(g.free_memory()?);
        ensure!(
            delta < 256 * 1024 * 1024,
            "retained GPU mem {delta} B >= 256 MiB"
        );
        println!(
            "=== ALL SM121a MICROTESTS PASSED (retained delta={:.2} MiB) ===",
            delta as f64 / (1024.0 * 1024.0)
        );
        Ok(())
    }
}
