// SPDX-License-Identifier: AGPL-3.0-only

//! Subspace KV + Margin Refine + QTIP Ext SM121a checks for `theorems_sm121_microtest`.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use half::bf16;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};

/// Marker for padding-free primitive types whose bit representation is always initialized.
///
/// # Safety
/// Every byte of any valid value of `Self` must be initialized with zero padding.
pub(super) unsafe trait Pod: Copy {}
// SAFETY: `u8` has no padding and accepts all bit patterns.
unsafe impl Pod for u8 {}
// SAFETY: Primitive integers and `f32` have no padding and accept all bit patterns.
unsafe impl Pod for u16 {}
// SAFETY: Primitive integers have no padding and accept all bit patterns.
unsafe impl Pod for u32 {}
// SAFETY: Primitive integers have no padding and accept all bit patterns.
unsafe impl Pod for i32 {}
// SAFETY: Primitive integers have no padding and accept all bit patterns.
unsafe impl Pod for i64 {}
// SAFETY: Primitive integers have no padding and accept all bit patterns.
unsafe impl Pod for u64 {}
// SAFETY: `f32` has no padding and any initialized 4-byte pattern is safe to read as bytes.
unsafe impl Pod for f32 {}

#[derive(Clone, Copy)]
pub(super) enum A {
    P(DevicePtr),
    U(u32),
    I(i32),
    L(u64),
    F(f32),
}

pub(super) fn call(
    g: &dyn GpuBackend,
    k: KernelHandle,
    grid: [u32; 3],
    blk: [u32; 3],
    args: &[A],
    s: u64,
) -> Result<()> {
    let mut l = KernelLaunch::new(g, k).grid(grid).block(blk);
    for &a in args {
        l = match a {
            A::P(v) => l.arg_ptr(v),
            A::U(v) => l.arg_u32(v),
            A::I(v) => l.arg_i32(v),
            A::L(v) => l.arg_u64(v),
            A::F(v) => l.arg_f32(v),
        };
    }
    l.launch(s)
}

pub(super) fn up<T: Pod>(g: &dyn GpuBackend, d: &[T]) -> Result<DevicePtr> {
    // SAFETY: `T: Pod` guarantees zero padding and full initialization across `d`.
    let raw =
        unsafe { std::slice::from_raw_parts(d.as_ptr().cast::<u8>(), std::mem::size_of_val(d)) };
    let p = g.alloc(raw.len().max(16))?;
    if let Err(e) = g.copy_h2d(raw, p) {
        let _ = g.free(p);
        return Err(e);
    }
    Ok(p)
}

pub(super) fn up_bf(g: &dyn GpuBackend, xs: &[f32]) -> Result<DevicePtr> {
    let b: Vec<u16> = xs.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
    up(g, &b)
}

pub(super) fn dl<T: Pod + Default>(g: &dyn GpuBackend, p: DevicePtr, n: usize) -> Result<Vec<T>> {
    let mut out = vec![T::default(); n];
    // SAFETY: `T: Pod` allows any bit pattern and `out` owns `n * size_of::<T>()` bytes.
    let raw = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * size_of::<T>())
    };
    g.copy_d2h(p, raw)?;
    Ok(out)
}

pub(super) fn dl_bf(g: &dyn GpuBackend, p: DevicePtr, n: usize) -> Result<Vec<f32>> {
    Ok(dl::<u16>(g, p, n)?
        .into_iter()
        .map(|b| bf16::from_bits(b).to_f32())
        .collect())
}

pub(super) fn free_all(g: &dyn GpuBackend, ptrs: &[DevicePtr]) {
    for &p in ptrs {
        let _ = g.free(p);
    }
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

pub(super) fn det(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

pub(super) fn time_us<F: FnMut() -> Result<()>>(
    g: &dyn GpuBackend,
    s: u64,
    mut f: F,
) -> Result<f64> {
    for _ in 0..5 {
        f()?;
    }
    g.synchronize(s)?;
    let t0 = Instant::now();
    for _ in 0..50 {
        f()?;
    }
    g.synchronize(s)?;
    Ok(t0.elapsed().as_secs_f64() * 1e6 / 50.0)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += f64::from(x) * f64::from(y);
        na += f64::from(x * x);
        nb += f64::from(y * y);
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        (d / (na.sqrt() * nb.sqrt())) as f32
    }
}

pub(super) fn test_subspace_kv(g: &dyn GpuBackend, s: u64) -> Result<()> {
    let (nq, nkv, hd, bs, seq_len, rank) = (4u32, 2u32, 128u32, 16u32, 32usize, 8usize);
    let cfg = KvCacheConfig {
        block_size: bs as usize,
        num_kv_heads: nkv as usize,
        head_dim: hd as usize,
        num_layers: 1,
        dtype: KvCacheDtype::Turbo3,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
        subspace_rank: rank,
    };
    let mut kv = PagedKvCache::new(cfg, 4, g)?;
    let (sub_k, sub_v, u_k, u_v, r) = kv.subspace_pool_ptrs(0).context("subspace missing")?;
    ensure!(r == rank, "rank mismatch");
    let mut kh = det(seq_len * nkv as usize * hd as usize, 61, 0.65);
    let mut vh = det(seq_len * nkv as usize * hd as usize, 62, 0.65);
    for t in 0..seq_len {
        for h in 0..nkv as usize {
            for j in 0..4 {
                let amp = 1.5 * ((t + 1) as f32 * 0.3 + j as f32).cos();
                kh[(t * nkv as usize + h) * hd as usize + j] += amp;
                vh[(t * nkv as usize + h) * hd as usize + j] += amp;
            }
        }
    }
    let qh = det((nq * hd) as usize, 63, 0.5);
    let dq = up_bf(g, &qh)?;
    let dk = up_bf(g, &kh)?;
    let dv = up_bf(g, &vh)?;
    let do_ = g.alloc((nq * hd * 2) as usize)?;
    let dsl = up(g, &(0..seq_len as i64).collect::<Vec<_>>())?;
    let dbt = up(g, &[0i32, 1i32])?;
    let dln = up(g, &[seq_len as i32])?;
    let kp = g.kernel("subspace_kv_proj", "subspace_kv_project_bf16")?;
    let kw = g.kernel("wht_bf16", "wht_bf16_inplace")?;
    let kpk = g.kernel("reshape_and_cache_turbo", "reshape_and_cache_flash_turbo3")?;
    let ka = g.kernel(
        "paged_decode_attn_subspace_turbo",
        "paged_decode_attn_subspace_turbo_128",
    )?;
    let st = nkv * hd;
    call(
        g,
        kp,
        [seq_len as u32, nkv, 1],
        [128, 1, 1],
        &[
            A::P(dk),
            A::P(dv),
            A::P(u_k),
            A::P(u_v),
            A::P(sub_k),
            A::P(sub_v),
            A::P(dk),
            A::P(dv),
            A::P(dsl),
            A::U(seq_len as u32),
            A::U(nkv),
            A::U(hd),
            A::U(rank as u32),
            A::U(bs),
            A::U(st),
            A::U(st),
            A::U(st),
            A::U(st),
        ],
        s,
    )?;
    call(
        g,
        kw,
        [seq_len as u32 * nkv, 1, 1],
        [32, 1, 1],
        &[A::P(dk), A::U(hd)],
        s,
    )?;
    call(
        g,
        kw,
        [seq_len as u32 * nkv, 1, 1],
        [32, 1, 1],
        &[A::P(dv), A::U(hd)],
        s,
    )?;
    call(
        g,
        kpk,
        [seq_len as u32, 1, 1],
        [256, 1, 1],
        &[
            A::P(dk),
            A::P(dv),
            A::P(kv.k_pool_ptr(0)),
            A::P(kv.v_pool_ptr(0)),
            A::P(dsl),
            A::U(nkv),
            A::U(hd),
            A::U(bs),
            A::U(st),
            A::U(st),
            A::L(kv.block_stride_bytes() as u64),
            A::L(kv.turbo3_data_bytes() as u64),
        ],
        s,
    )?;
    let inv_sqrt_d = 1.0 / (hd as f32).sqrt();
    let aa = [
        A::P(dq),
        A::P(kv.k_pool_ptr(0)),
        A::P(kv.v_pool_ptr(0)),
        A::P(sub_k),
        A::P(sub_v),
        A::P(u_k),
        A::P(u_v),
        A::P(do_),
        A::P(dbt),
        A::P(dln),
        A::U(2),
        A::U(nq),
        A::U(nkv),
        A::U(rank as u32),
        A::U(bs),
        A::F(inv_sqrt_d),
        A::F(1.0),
        A::U(nq * hd),
        A::L(kv.k_block_stride_bytes_for_layer(0) as u64),
        A::L(kv.turbo3_data_bytes() as u64),
        A::L(kv.v_block_stride_bytes_for_layer(0) as u64),
        A::L(kv.turbo3_data_bytes() as u64),
        A::U(3),
        A::U(0),
        A::U(0),
    ];
    let us = time_us(g, s, || call(g, ka, [nq, 1, 1], [256, 1, 1], &aa, s))?;
    let got_o = dl_bf(g, do_, (nq * hd) as usize)?;
    let mut ref_o = vec![0.0f32; (nq * hd) as usize];
    let gqa = (nq / nkv) as usize;
    for qh_i in 0..nq as usize {
        let kvh = qh_i / gqa;
        let sc: Vec<f32> = (0..seq_len)
            .map(|t| {
                let ks = (t * nkv as usize + kvh) * hd as usize;
                dot(
                    &qh[qh_i * hd as usize..(qh_i + 1) * hd as usize],
                    &kh[ks..ks + hd as usize],
                ) * inv_sqrt_d
            })
            .collect();
        let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f32 = sc.iter().map(|v| (v - mx).exp()).sum();
        for t in 0..seq_len {
            let w = (sc[t] - mx).exp() / sum_e;
            let vs = (t * nkv as usize + kvh) * hd as usize;
            for d in 0..hd as usize {
                ref_o[qh_i * hd as usize + d] += w * vh[vs + d];
            }
        }
    }
    let cos = cosine(&got_o, &ref_o);
    free_all(g, &[dq, dk, dv, do_, dsl, dbt, dln]);
    kv.release(g)?;
    ensure!(cos > 0.98, "Subspace Turbo3 cos={cos} < 0.98");
    let sub_blk_bytes =
        spark_runtime::kv_cache_subspace::subspace_kv_block_bytes(bs as usize, nkv as usize, rank)?;
    println!(
        "[PASS] #17 subspace_kv+turbo3  cos={cos:.5} sub_bytes/blk={sub_blk_bytes} lat={us:.2} us"
    );
    Ok(())
}

pub(super) fn test_margin_and_qtip(g: &dyn GpuBackend, s: u64) -> Result<()> {
    let pack = |val: f32, gid: u32| -> u64 {
        let bits = val.to_bits();
        let ord = if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        };
        (u64::from(ord) << 32) | u64::from(gid)
    };
    let model_name = atlas_kernels::all_ptx_sets()
        .first()
        .map(|s| s.target.model)
        .unwrap_or("qwen4-35b-a3b");
    let h_dim = if model_name.contains("3.8") || model_name.contains("flash-next") {
        2560usize
    } else {
        2048usize
    };
    let (m, cta_grid, r_cand, vocab) = (2usize, 240usize, 128usize, 64usize);
    let mut top32 = vec![0u64; m * cta_grid * 32];
    top32[0] = pack(10.0, 1);
    top32[1] = pack(5.0, 2);
    top32[cta_grid * 32] = pack(5.2, 3);
    top32[cta_grid * 32 + 1] = pack(5.0, 4);
    let (x, lm) = (det(m * h_dim, 71, 0.2), det(vocab * h_dim, 72, 0.2));
    let dt = up(g, &top32)?;
    let dcids = g.alloc(m * r_cand * 4)?;
    let dcvals = g.alloc(m * r_cand * 4)?;
    let dsk = g.alloc(m * 4)?;
    let dx = up_bf(g, &x)?;
    let dlm = up_bf(g, &lm)?;
    let km = g.kernel("qwen4_lm_head_1bit", "qwen4_lm_head_merge_top128_margin_k")?;
    let kr = g.kernel("qwen4_lm_head_1bit", "qwen4_lm_head_bf16_refine_masked_k")?;
    let us = time_us(g, s, || {
        call(
            g,
            km,
            [m as u32, 1, 1],
            [256, 1, 1],
            &[
                A::P(dt),
                A::P(dcids),
                A::P(dcvals),
                A::P(dsk),
                A::F(1.5),
                A::I(m as i32),
            ],
            s,
        )?;
        call(
            g,
            kr,
            [r_cand as u32, m as u32, 1],
            [32, 1, 1],
            &[
                A::P(dx),
                A::P(dlm),
                A::P(dcids),
                A::P(dsk),
                A::P(dcvals),
                A::I(vocab as i32),
                A::I(r_cand as i32),
            ],
            s,
        )
    })?;
    let (sk, cv) = (dl::<u32>(g, dsk, m)?, dl::<f32>(g, dcvals, m * r_cand)?);
    let ref_dot = dot(&x[h_dim..2 * h_dim], &lm[3 * h_dim..4 * h_dim]);
    free_all(g, &[dt, dcids, dcvals, dsk, dx, dlm]);
    ensure!(
        sk == vec![1, 0] && (cv[0] - 10.0).abs() < 1e-4 && (cv[r_cand] - ref_dot).abs() < 0.08,
        "margin mismatch ({model_name} H={h_dim}): sk={sk:?}, cv0={}, cv_r={}, ref_dot={ref_dot}",
        cv[0],
        cv[r_cand]
    );
    println!(
        "[PASS] #24 lm_head_margin_ref  skip={sk:?} refined_err={:.5} lat={us:.2} us",
        (cv[r_cand] - ref_dot).abs()
    );

    for sym in [
        "qwen4_qtip_stage1_varrate_m8",
        "qwen4_qtip_stage1_tans_b6_m8",
        "qwen4_qtip_stage1_centroid_b6_m8",
        "qwen4_qtip_stage1_bennett_b3_m8",
    ] {
        let _ = g.kernel("qwen4_qtip_moe_ext", sym)?;
    }
    let (mc, i_r) = (2usize, 64usize);
    let (xc, wc) = (det(mc * h_dim, 81, 0.25), det(2 * i_r * h_dim, 82, 0.25));
    let (dxc, dwc, dyb) = (up_bf(g, &xc)?, up_bf(g, &wc)?, g.alloc(mc * 2 * i_r * 4)?);
    let kc = g.kernel("qwen4_qtip_moe_ext", "qwen4_qtip_centroid_w13_bf16")?;
    let uc = time_us(g, s, || {
        call(
            g,
            kc,
            [(2 * i_r) as u32, mc as u32, 1],
            [128, 1, 1],
            &[
                A::P(dxc),
                A::P(dwc),
                A::P(dyb),
                A::I(mc as i32),
                A::I(i_r as i32),
            ],
            s,
        )
    })?;
    let yb = dl::<f32>(g, dyb, mc * 2 * i_r)?;
    let mut ec = 0.0f32;
    for mi in 0..mc {
        for r in 0..2 * i_r {
            let rv = dot(
                &xc[mi * h_dim..(mi + 1) * h_dim],
                &wc[r * h_dim..(r + 1) * h_dim],
            );
            ec = ec.max((yb[mi * 2 * i_r + r] - rv).abs());
        }
    }
    free_all(g, &[dxc, dwc, dyb]);
    ensure!(ec < 0.05, "QTIP centroid err {ec}");
    println!(
        "[PASS] #4/#9/#10/#12 qtip_ext  modules=ready centroid_w13_err={ec:.5} lat={uc:.2} us"
    );
    Ok(())
}
