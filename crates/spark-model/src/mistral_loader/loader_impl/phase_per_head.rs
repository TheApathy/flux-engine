// SPDX-License-Identifier: AGPL-3.0-only

//! Phase B: per-head transpose of W_UK, W_UV; carve out wq_b_rope rows.

use anyhow::{Context, Result};

use super::super::gpu_alloc_or_managed;
use super::ctx::MistralLayerCtx;
use crate::weight_map::DenseWeight;

pub(super) fn build_per_head_views(ctx: &mut MistralLayerCtx<'_>) -> Result<()> {
    let n_kv = ctx.n_kv;
    let kv_lora = ctx.kv_lora;
    let nope = ctx.nope;
    let rope = ctx.rope;
    let v_dim = ctx.v_dim;
    let hd = ctx.hd;
    let q_lora = ctx.q_lora;
    let bf16 = ctx.bf16;
    let gpu = ctx.gpu;
    let stride = nope
        .checked_add(v_dim)
        .context("Mistral per-head stride overflow")?;
    let wkv_b_weight = ctx.wkv_b.as_ref().expect("phase A must precede").weight;
    let wq_b_weight = ctx.wq_b.as_ref().expect("phase A must precede").weight;

    // Q absorption: Q_absorbed[lkv] = sum_p(Q_nope[p] * wkv_b_k[lkv, p])
    // wkv_b has K_nope portion as [nope, kv_lora] per head — must
    // TRANSPOSE to [kv_lora, nope] for correct dot product. D2H the
    // relevant portion of wkv_b, transpose on CPU, upload.
    let wkv_b_total_rows = n_kv
        .checked_mul(stride)
        .context("Mistral wkv_b row count overflow")?;
    let wkv_b_bytes = wkv_b_total_rows
        .checked_mul(kv_lora)
        .and_then(|v| v.checked_mul(bf16))
        .context("Mistral wkv_b byte size overflow")?;
    let mut wkv_b_host = vec![0u8; wkv_b_bytes];
    gpu.copy_d2h(wkv_b_weight, &mut wkv_b_host)?;

    // Transpose K portion: [nope, kv_lora] → [kv_lora, nope] per head.
    let w_uk_per_head = kv_lora
        .checked_mul(nope)
        .and_then(|v| v.checked_mul(bf16))
        .context("Mistral w_uk per-head byte size overflow")?;
    let w_uk_bytes = n_kv
        .checked_mul(w_uk_per_head)
        .context("Mistral w_uk total byte size overflow")?;
    let mut w_uk_host = vec![0u8; w_uk_bytes];
    for head in 0..n_kv {
        for p in 0..nope {
            for lkv in 0..kv_lora {
                let src_off = ((head * stride + p) * kv_lora + lkv) * bf16;
                let dst_off = (head * kv_lora * nope + lkv * nope + p) * bf16;
                w_uk_host[dst_off..dst_off + bf16]
                    .copy_from_slice(&wkv_b_host[src_off..src_off + bf16]);
            }
        }
    }
    let w_uk_t_ptr = ctx.allocs.adopt(gpu_alloc_or_managed(gpu, w_uk_bytes)?);
    gpu.copy_h2d(&w_uk_host, w_uk_t_ptr)?;

    // W_UV[n, l, v]: bmm-friendly extraction layout. We need:
    // attn_latent[N, 1, Lkv] @ W_UV[N, Lkv, V] → [N, 1, V]
    // For now store as [N, v_dim, kv_lora] and use a transposed-convention
    // GEMV path in V extraction (TODO: GPU transpose kernel).
    let w_uv_bytes = n_kv
        .checked_mul(kv_lora)
        .and_then(|v| v.checked_mul(v_dim))
        .and_then(|v| v.checked_mul(bf16))
        .context("Mistral w_uv byte size overflow")?;
    let w_uv_ptr = ctx.allocs.adopt(gpu_alloc_or_managed(gpu, w_uv_bytes)?);
    for head in 0..n_kv {
        for v in 0..v_dim {
            let src_row = head * stride + nope + v;
            let src = wkv_b_weight.offset(src_row * kv_lora * bf16);
            let dst = w_uv_ptr.offset((head * v_dim * kv_lora + v * kv_lora) * bf16);
            gpu.copy_d2d(src, dst, kv_lora * bf16)?;
        }
    }

    // Extract wq_b_rope: the rope portion of wq_b per head.
    // wq_b_rope[n*rope+r, l] = wq_b[n*hd+nope+r, l] for r in 0..rope.
    let wqbr_bytes = n_kv
        .checked_mul(rope)
        .and_then(|v| v.checked_mul(q_lora))
        .and_then(|v| v.checked_mul(bf16))
        .context("Mistral wq_b_rope byte size overflow")?;
    let wqbr_ptr = ctx.allocs.adopt(gpu_alloc_or_managed(gpu, wqbr_bytes)?);
    for head in 0..n_kv {
        for r in 0..rope {
            let src_row = head * hd + nope + r;
            let src = wq_b_weight.offset(src_row * q_lora * bf16);
            let dst = wqbr_ptr.offset((head * rope + r) * q_lora * bf16);
            gpu.copy_d2d(src, dst, q_lora * bf16)?;
        }
    }

    ctx.wq_b_rope = Some(DenseWeight { weight: wqbr_ptr });
    ctx.w_uk_t = Some(DenseWeight { weight: w_uk_t_ptr });
    ctx.w_uv = Some(DenseWeight { weight: w_uv_ptr });
    ctx.w_uk_host = w_uk_host;
    Ok(())
}
