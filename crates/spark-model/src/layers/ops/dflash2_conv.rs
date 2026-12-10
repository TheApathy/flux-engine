// SPDX-License-Identifier: AGPL-3.0-only

//! DFlash 2 `GroupedDynamicCausalConv` + candidate-selector ops.
//!
//! Conv math (reference: z-lab/dflash `dflash/model.py`):
//!   `out[b,l,g,s] = sum_offset (base[stage][offset][g,s] + dyn[b,l,stage,offset,g]) * x[b,l-offset,g,s]`
//! with causal zero padding. `prepare` runs stage 0 and exports the stage-1
//! dynamic rows for `finish` (which runs stage 1 on the sublayer output).

#![allow(unused_imports)]

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::*;

/// `dflash2_conv_prepare` — stage 0 conv of `hidden` plus export of the
/// stage-1 dynamic rows.
///
/// Args (device BF16 unless noted): hidden `[n_attn, hidden]`, dynamic
/// `[n_attn, 2*kernel*groups]`, base `[2, kernel, hidden]`, out
/// `[n_attn, hidden]`, dyn1_out `[n_attn, kernel*groups]`, n_attn, groups.
pub fn dflash2_conv_prepare(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    hidden: DevicePtr,
    dynamic: DevicePtr,
    base: DevicePtr,
    out: DevicePtr,
    dyn1_out: DevicePtr,
    n_attn: u32,
    groups: u32,
    stream: u64,
) -> Result<()> {
    let elems = n_attn as u64 * groups as u64 * 16; // GROUP_SIZE = 16
    let grid = div_ceil(elems as u32, 256);
    KernelLaunch::new(gpu, kernel)
        .grid([grid, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(hidden)
        .arg_ptr(dynamic)
        .arg_ptr(base)
        .arg_ptr(out)
        .arg_ptr(dyn1_out)
        .arg_u32(n_attn)
        .arg_u32(groups)
        .launch(stream)
}

/// `dflash2_conv_finish` — stage 1 conv of the sublayer output.
pub fn dflash2_conv_finish(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    hidden: DevicePtr,
    dynamic: DevicePtr,
    base: DevicePtr,
    out: DevicePtr,
    n_attn: u32,
    groups: u32,
    stream: u64,
) -> Result<()> {
    let elems = n_attn as u64 * groups as u64 * 16;
    let grid = div_ceil(elems as u32, 256);
    KernelLaunch::new(gpu, kernel)
        .grid([grid, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(hidden)
        .arg_ptr(dynamic)
        .arg_ptr(base)
        .arg_ptr(out)
        .arg_u32(n_attn)
        .arg_u32(groups)
        .launch(stream)
}

/// `dflash2_conv_prepare_batched` — cross-sequence batched stage-0 conv with
/// causal padding reset every `block_len` rows.
///
/// Exact ABI: same arguments as [`dflash2_conv_prepare`] plus final
/// `block_len: u32`. `n_attn` is the packed row count (`batch_size * block_len`).
#[allow(clippy::too_many_arguments)]
pub fn dflash2_conv_prepare_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    hidden: DevicePtr,
    dynamic: DevicePtr,
    base: DevicePtr,
    out: DevicePtr,
    dyn1_out: DevicePtr,
    n_attn: u32,
    groups: u32,
    block_len: u32,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        n_attn > 0 && groups > 0 && block_len > 0 && n_attn.is_multiple_of(block_len),
        "dflash2_conv_prepare_batched invalid geometry: n_attn={n_attn} groups={groups} block_len={block_len}"
    );
    let elems = u64::from(n_attn)
        .checked_mul(u64::from(groups))
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| anyhow::anyhow!("dflash2_conv_prepare_batched element count overflow"))?;
    let elems_u32 = u32::try_from(elems)
        .map_err(|_| anyhow::anyhow!("dflash2_conv_prepare_batched elements {elems} exceed u32"))?;
    let grid = div_ceil(elems_u32, 256);
    KernelLaunch::new(gpu, kernel)
        .grid([grid, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(hidden)
        .arg_ptr(dynamic)
        .arg_ptr(base)
        .arg_ptr(out)
        .arg_ptr(dyn1_out)
        .arg_u32(n_attn)
        .arg_u32(groups)
        .arg_u32(block_len)
        .launch(stream)
}

/// `dflash2_conv_finish_batched` — cross-sequence batched stage-1 conv with
/// causal padding reset every `block_len` rows.
///
/// Exact ABI: same arguments as [`dflash2_conv_finish`] plus final
/// `block_len: u32`. `n_attn` is the packed row count (`batch_size * block_len`).
#[allow(clippy::too_many_arguments)]
pub fn dflash2_conv_finish_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    hidden: DevicePtr,
    dynamic: DevicePtr,
    base: DevicePtr,
    out: DevicePtr,
    n_attn: u32,
    groups: u32,
    block_len: u32,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        n_attn > 0 && groups > 0 && block_len > 0 && n_attn.is_multiple_of(block_len),
        "dflash2_conv_finish_batched invalid geometry: n_attn={n_attn} groups={groups} block_len={block_len}"
    );
    let elems = u64::from(n_attn)
        .checked_mul(u64::from(groups))
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| anyhow::anyhow!("dflash2_conv_finish_batched element count overflow"))?;
    let elems_u32 = u32::try_from(elems)
        .map_err(|_| anyhow::anyhow!("dflash2_conv_finish_batched elements {elems} exceed u32"))?;
    let grid = div_ceil(elems_u32, 256);
    KernelLaunch::new(gpu, kernel)
        .grid([grid, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(hidden)
        .arg_ptr(dynamic)
        .arg_ptr(base)
        .arg_ptr(out)
        .arg_u32(n_attn)
        .arg_u32(groups)
        .arg_u32(block_len)
        .launch(stream)
}

/// `dflash2_selector_walk` — DFlash 2 candidate-selector greedy walk (T=0).
///
/// Reference: `CandidateSelector.select` (z-lab/dflash `dflash/model.py`),
/// greedy branch: per position, `scores[k] = unary[k] + (pred*hidden)·succ[k]`,
/// `index = argmax_k`, `predecessor = candidates[index]`.
///
/// Args:
///   unary      `[γ, TOP_K]` f32 (topk logits)
///   candidates `[γ, TOP_K]` u32 (topk token ids)
///   hidden_proj `[γ, rank]` BF16 (hidden_projection(draft hidden))
///   pred_codebook `[V, rank]` BF16
///   succ_codebook `[V, rank]` BF16
///   path       `[γ]` u32 out (selected draft token ids)
///   anchor_id  u32 — the last verified token (row 0's predecessor)
///   gamma      i32
///   rank       i32
///
/// One block of 16 threads (TOP_K), serialized across positions.
pub fn dflash2_selector_walk(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    unary: DevicePtr,
    candidates: DevicePtr,
    hidden_proj: DevicePtr,
    pred_codebook: DevicePtr,
    succ_codebook: DevicePtr,
    path: DevicePtr,
    anchor_id: u32,
    gamma: i32,
    rank: i32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([16, 1, 1])
        .arg_ptr(unary)
        .arg_ptr(candidates)
        .arg_ptr(hidden_proj)
        .arg_ptr(pred_codebook)
        .arg_ptr(succ_codebook)
        .arg_ptr(path)
        .arg_u32(anchor_id)
        .arg_i32(gamma)
        .arg_i32(rank)
        .launch(stream)
}

/// `dflash2_selector_walk_batched` — cross-sequence batched DFlash 2
/// candidate-selector greedy walk (T=0).
///
/// Exact ABI:
/// `(unary, candidates, hidden, pred, succ, path, anchor_ids, gamma, rank, batch_size)`
/// Grid `[batch_size, 1, 1]`, Block `[16, 1, 1]`. Each CTA `b` reads
/// `anchor_ids[b]` from device memory and walks `[b*gamma .. (b+1)*gamma)`.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_selector_walk_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    unary: DevicePtr,
    candidates: DevicePtr,
    hidden_proj: DevicePtr,
    pred_codebook: DevicePtr,
    succ_codebook: DevicePtr,
    path: DevicePtr,
    anchor_ids: DevicePtr,
    gamma: i32,
    rank: i32,
    batch_size: i32,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        batch_size > 0 && gamma > 0 && rank > 0,
        "dflash2_selector_walk_batched requires positive batch_size/gamma/rank (got batch_size={batch_size} gamma={gamma} rank={rank})"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([batch_size as u32, 1, 1])
        .block([16, 1, 1])
        .arg_ptr(unary)
        .arg_ptr(candidates)
        .arg_ptr(hidden_proj)
        .arg_ptr(pred_codebook)
        .arg_ptr(succ_codebook)
        .arg_ptr(path)
        .arg_ptr(anchor_ids)
        .arg_i32(gamma)
        .arg_i32(rank)
        .arg_i32(batch_size)
        .launch(stream)
}

/// Sampled DFlash2 selector walk. This is intentionally a different CUDA
/// symbol and Rust wrapper from [`dflash2_selector_walk`], preserving the
/// released greedy ABI byte-for-byte.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_selector_walk_probabilistic(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    unary: DevicePtr,
    candidates: DevicePtr,
    hidden_proj: DevicePtr,
    pred_codebook: DevicePtr,
    succ_codebook: DevicePtr,
    path: DevicePtr,
    uniforms: DevicePtr,
    q_modifier_token_ids: DevicePtr,
    q_modifier_values: DevicePtr,
    q_modifier_count: i32,
    temperature: f32,
    top_k: u32,
    min_p: f32,
    top_p: f32,
    q_probabilities: DevicePtr,
    q_candidates: DevicePtr,
    anchor_id: u32,
    gamma: i32,
    rank: i32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([16, 1, 1])
        .arg_ptr(unary)
        .arg_ptr(candidates)
        .arg_ptr(hidden_proj)
        .arg_ptr(pred_codebook)
        .arg_ptr(succ_codebook)
        .arg_ptr(path)
        .arg_ptr(uniforms)
        .arg_ptr(q_modifier_token_ids)
        .arg_ptr(q_modifier_values)
        .arg_i32(q_modifier_count)
        .arg_f32(temperature)
        .arg_u32(top_k)
        .arg_f32(min_p)
        .arg_f32(top_p)
        .arg_ptr(q_probabilities)
        .arg_ptr(q_candidates)
        .arg_u32(anchor_id)
        .arg_i32(gamma)
        .arg_i32(rank)
        .launch(stream)
}

/// Batched CRN noise-coupled Gumbel-Max DFlash2 selector walk.
///
/// Launches one 16-thread CTA per sequence in `0..batch_size` (`grid = [batch_size, 1, 1]`,
/// `block = [16, 1, 1]`). Sequences with `temperatures[b] <= 0.0` or non-finite temperature
/// execute the exact greedy argmax path of [`dflash2_selector_walk_batched`]; positive finite
/// temperatures apply temperature scaling, `top_k`, `min_p`, `top_p`, and position-coupled
/// SplitMix64 Gumbel-Max selection.
///
/// # Errors
///
/// Returns an error if `kernel` is null (`KernelHandle(0)`), any dimension (`batch_size`,
/// `gamma`, `rank`) is zero or exceeds `i32::MAX`, any device pointer is null, or the GPU
/// backend launch fails.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_selector_walk_gumbel_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    unary: DevicePtr,
    candidates: DevicePtr,
    hidden: DevicePtr,
    pred: DevicePtr,
    succ: DevicePtr,
    path: DevicePtr,
    anchor_ids: DevicePtr,
    seeds: DevicePtr,
    step0_abs_pos: DevicePtr,
    temperatures: DevicePtr,
    top_ks: DevicePtr,
    top_ps: DevicePtr,
    min_ps: DevicePtr,
    gamma: usize,
    rank: usize,
    batch_size: usize,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dflash2_selector_walk_gumbel_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        batch_size > 0 && gamma > 0 && rank > 0,
        "dflash2_selector_walk_gumbel_batched requires positive batch_size/gamma/rank (got batch_size={batch_size} gamma={gamma} rank={rank})"
    );
    for (name, ptr) in [
        ("unary", unary),
        ("candidates", candidates),
        ("hidden", hidden),
        ("pred", pred),
        ("succ", succ),
        ("path", path),
        ("anchor_ids", anchor_ids),
        ("seeds", seeds),
        ("step0_abs_pos", step0_abs_pos),
        ("temperatures", temperatures),
        ("top_ks", top_ks),
        ("top_ps", top_ps),
        ("min_ps", min_ps),
    ] {
        anyhow::ensure!(
            !ptr.is_null(),
            "dflash2_selector_walk_gumbel_batched {name} pointer is null"
        );
    }
    let gamma_i32 = i32::try_from(gamma).map_err(|_| {
        anyhow::anyhow!("dflash2_selector_walk_gumbel_batched gamma {gamma} exceeds i32")
    })?;
    let rank_i32 = i32::try_from(rank).map_err(|_| {
        anyhow::anyhow!("dflash2_selector_walk_gumbel_batched rank {rank} exceeds i32")
    })?;
    let batch_size_i32 = i32::try_from(batch_size).map_err(|_| {
        anyhow::anyhow!("dflash2_selector_walk_gumbel_batched batch_size {batch_size} exceeds i32")
    })?;

    KernelLaunch::new(gpu, kernel)
        .grid([batch_size as u32, 1, 1])
        .block([16, 1, 1])
        .arg_ptr(unary)
        .arg_ptr(candidates)
        .arg_ptr(hidden)
        .arg_ptr(pred)
        .arg_ptr(succ)
        .arg_ptr(path)
        .arg_ptr(anchor_ids)
        .arg_ptr(seeds)
        .arg_ptr(step0_abs_pos)
        .arg_ptr(temperatures)
        .arg_ptr(top_ks)
        .arg_ptr(top_ps)
        .arg_ptr(min_ps)
        .arg_i32(gamma_i32)
        .arg_i32(rank_i32)
        .arg_i32(batch_size_i32)
        .launch(stream)
}

/// Widened (`1 <= top_k_shortlist <= 32`) batched CRN noise-coupled Gumbel-Max
/// DFlash2 selector walk with per-position confidence probabilities.
///
/// Launches `dflash2_selector_walk_gumbel_batched_k32` with one 32-thread warp CTA
/// per sequence (`grid = [batch_size, 1, 1]`, `block = [32, 1, 1]`). Sequences with
/// `temperatures[b] <= 0.0` or non-finite temperature execute the exact greedy argmax
/// path plus shortlist softmax confidence; positive finite temperatures apply
/// temperature scaling, `top_k`, `min_p`, `top_p`, and position-coupled SplitMix64
/// Gumbel-Max selection with post-policy confidence written to `probs_out`.
///
/// # Errors
///
/// Returns an error if `kernel` is null (`KernelHandle(0)`), `top_k_shortlist` is
/// outside `1..=32`, any dimension (`batch_size`, `gamma`, `rank`) is zero or
/// exceeds `i32::MAX`, any of the 14 device pointers is null, or the GPU backend
/// launch fails.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_selector_walk_gumbel_batched_k32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    unary: DevicePtr,
    candidates: DevicePtr,
    hidden: DevicePtr,
    pred: DevicePtr,
    succ: DevicePtr,
    path_out: DevicePtr,
    probs_out: DevicePtr,
    anchor_ids: DevicePtr,
    seeds: DevicePtr,
    step0_abs_pos: DevicePtr,
    temperatures: DevicePtr,
    top_ks: DevicePtr,
    top_ps: DevicePtr,
    min_ps: DevicePtr,
    top_k_shortlist: usize,
    gamma: usize,
    rank: usize,
    batch_size: usize,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dflash2_selector_walk_gumbel_batched_k32 requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        (1..=32).contains(&top_k_shortlist),
        "dflash2_selector_walk_gumbel_batched_k32 requires 1 <= top_k_shortlist <= 32, got {top_k_shortlist}"
    );
    anyhow::ensure!(
        batch_size > 0 && gamma > 0 && rank > 0,
        "dflash2_selector_walk_gumbel_batched_k32 requires positive batch_size/gamma/rank (got batch_size={batch_size} gamma={gamma} rank={rank})"
    );
    for (name, ptr) in [
        ("unary", unary),
        ("candidates", candidates),
        ("hidden", hidden),
        ("pred", pred),
        ("succ", succ),
        ("path_out", path_out),
        ("probs_out", probs_out),
        ("anchor_ids", anchor_ids),
        ("seeds", seeds),
        ("step0_abs_pos", step0_abs_pos),
        ("temperatures", temperatures),
        ("top_ks", top_ks),
        ("top_ps", top_ps),
        ("min_ps", min_ps),
    ] {
        anyhow::ensure!(
            !ptr.is_null(),
            "dflash2_selector_walk_gumbel_batched_k32 {name} pointer is null"
        );
    }
    let top_k_shortlist_i32 = i32::try_from(top_k_shortlist).map_err(|_| {
        anyhow::anyhow!(
            "dflash2_selector_walk_gumbel_batched_k32 top_k_shortlist {top_k_shortlist} exceeds i32"
        )
    })?;
    let gamma_i32 = i32::try_from(gamma).map_err(|_| {
        anyhow::anyhow!("dflash2_selector_walk_gumbel_batched_k32 gamma {gamma} exceeds i32")
    })?;
    let rank_i32 = i32::try_from(rank).map_err(|_| {
        anyhow::anyhow!("dflash2_selector_walk_gumbel_batched_k32 rank {rank} exceeds i32")
    })?;
    let batch_size_i32 = i32::try_from(batch_size).map_err(|_| {
        anyhow::anyhow!(
            "dflash2_selector_walk_gumbel_batched_k32 batch_size {batch_size} exceeds i32"
        )
    })?;

    KernelLaunch::new(gpu, kernel)
        .grid([batch_size as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(unary)
        .arg_ptr(candidates)
        .arg_ptr(hidden)
        .arg_ptr(pred)
        .arg_ptr(succ)
        .arg_ptr(path_out)
        .arg_ptr(probs_out)
        .arg_ptr(anchor_ids)
        .arg_ptr(seeds)
        .arg_ptr(step0_abs_pos)
        .arg_ptr(temperatures)
        .arg_ptr(top_ks)
        .arg_ptr(top_ps)
        .arg_ptr(min_ps)
        .arg_i32(top_k_shortlist_i32)
        .arg_i32(gamma_i32)
        .arg_i32(rank_i32)
        .arg_i32(batch_size_i32)
        .launch(stream)
}

/// Remap packed hot-vocabulary token IDs `[0..prefix_len) U [prefix_len..hot_vocab)`
/// back to full-vocabulary token IDs `[0..prefix_len) U [tail_base..tail_base + tail_len)`
/// in place on the GPU.
///
/// # Errors
///
/// Returns an error if `count > 0` and `kernel` is zero (`KernelHandle(0)`),
/// `ids` is null, or the GPU backend launch fails.
pub fn dflash_remap_hot_vocab_ids(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    ids: DevicePtr,
    count: u32,
    prefix_len: u32,
    tail_base: u32,
    stream: u64,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    anyhow::ensure!(
        kernel.0 != 0,
        "dflash_remap_hot_vocab_ids requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        !ids.is_null(),
        "dflash_remap_hot_vocab_ids ids pointer is null"
    );
    const THREADS: u32 = 256;
    KernelLaunch::new(gpu, kernel)
        .grid([count.div_ceil(THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(ids)
        .arg_u32(count)
        .arg_u32(prefix_len)
        .arg_u32(tail_base)
        .launch(stream)
}

/// In-place BF16 elementwise add: `dst[i] = bf16(dst[i] + add[i])`.
///
/// Used by ALDRISE Q4-DSpark-16 `tap5_hc4` conditioning (`fc(tap5) + fc_hc4(hn_buf)`
/// before `hidden_norm`).
///
/// # Errors
///
/// Returns an error if `n_elems > 0` and `kernel` is zero, either pointer is null,
/// or the GPU backend launch fails.
pub fn dspark16_add_bf16_inplace(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    dst: DevicePtr,
    add: DevicePtr,
    n_elems: u64,
    stream: u64,
) -> Result<()> {
    if n_elems == 0 {
        return Ok(());
    }
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_add_bf16_inplace requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        !dst.is_null() && !add.is_null(),
        "dspark16_add_bf16_inplace pointers must be non-null"
    );
    let vec8 = n_elems.div_ceil(8);
    let grid_x = u32::try_from(vec8.div_ceil(256))
        .map_err(|_| anyhow::anyhow!("dspark16_add_bf16_inplace grid exceeds u32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(dst)
        .arg_ptr(add)
        .arg_u64(n_elems)
        .launch(stream)
}

/// Load-time per-row symmetric INT8 quantization of `sel_succ_cb.weight` `[vocab_sub, 256]` BF16.
///
/// # Errors
///
/// Returns an error if `kernel` is zero, `vocab_sub == 0`, any pointer is null, or launch fails.
pub fn dspark16_quantize_succ_cb_i8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src_bf16: DevicePtr,
    dst_i8: DevicePtr,
    dst_sc: DevicePtr,
    vocab_sub: usize,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_quantize_succ_cb_i8 requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        vocab_sub > 0,
        "dspark16_quantize_succ_cb_i8 requires vocab_sub > 0"
    );
    anyhow::ensure!(
        !src_bf16.is_null() && !dst_i8.is_null() && !dst_sc.is_null(),
        "dspark16_quantize_succ_cb_i8 pointers must be non-null"
    );
    let vocab_i32 = i32::try_from(vocab_sub)
        .map_err(|_| anyhow::anyhow!("dspark16_quantize_succ_cb_i8 vocab_sub exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([vocab_i32 as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src_bf16)
        .arg_ptr(dst_i8)
        .arg_ptr(dst_sc)
        .arg_i32(vocab_i32)
        .launch(stream)
}

/// Arguments for [`dspark16_prep_slot_projs`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16PrepProjsArgs {
    pub pred_h: DevicePtr,
    pub sel_hidden_proj: DevicePtr,
    pub eng_q_proj: DevicePtr,
    pub eng_q_proj_56: DevicePtr,
    pub d_hp: DevicePtr,
    pub d_q34: DevicePtr,
    pub d_q56: DevicePtr,
    pub num_rows: usize,
    pub has_engram: bool,
}

/// Precompute `d_hp [M, 256]`, `d_q34 [M, 64]`, and `d_q56 [M, 64]` once across all `M = B * K` slots.
///
/// # Errors
///
/// Returns an error if `kernel` is zero, `num_rows == 0`, required pointers are null, or launch fails.
pub fn dspark16_prep_slot_projs(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16PrepProjsArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_prep_slot_projs requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.num_rows > 0,
        "dspark16_prep_slot_projs requires num_rows > 0"
    );
    anyhow::ensure!(
        !args.pred_h.is_null() && !args.sel_hidden_proj.is_null() && !args.d_hp.is_null(),
        "dspark16_prep_slot_projs required pointers must be non-null"
    );
    let m_i32 = i32::try_from(args.num_rows)
        .map_err(|_| anyhow::anyhow!("dspark16_prep_slot_projs num_rows exceeds i32"))?;
    let grid_x = if args.has_engram { 384u32 } else { 256u32 };
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(args.pred_h)
        .arg_ptr(args.sel_hidden_proj)
        .arg_ptr(args.eng_q_proj)
        .arg_ptr(args.eng_q_proj_56)
        .arg_ptr(args.d_hp)
        .arg_ptr(args.d_q34)
        .arg_ptr(args.d_q56)
        .arg_i32(m_i32)
        .launch(stream)
}

/// Arguments for [`dspark16_engram56_markov_vec_batched`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16EngramMarkovArgs {
    pub d_hp: DevicePtr,
    pub d_q34: DevicePtr,
    pub d_q56: DevicePtr,
    pub sel_pred_cb: DevicePtr,
    pub eng_tables: [DevicePtr; 8],
    pub eng_k_proj: DevicePtr,
    pub eng_k_proj_56: DevicePtr,
    pub gate_scale: f32,
    pub gate_bias: f32,
    pub gate_scale_56: f32,
    pub gate_bias_56: f32,
    pub slots_34: usize,
    pub slots_56: usize,
    pub vocab_full: usize,
    pub d_hist_init: DevicePtr,
    pub d_hist_cur: DevicePtr,
    pub d_ei8: DevicePtr,
    pub d_esc: DevicePtr,
    pub batch_size: usize,
    pub slot_j: usize,
    pub k_per_seq: usize,
}

/// Compute quantized symmetric INT8 WideEngram-56 + context-modulated Markov vectors
/// for all `batch_size` sequences at draft position `slot_j`.
///
/// # Errors
///
/// Returns an error if `kernel` is zero, dimensions are invalid, required pointers are null,
/// or launch fails.
pub fn dspark16_engram56_markov_vec_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16EngramMarkovArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_engram56_markov_vec_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.batch_size > 0 && args.k_per_seq > 0 && args.slot_j < args.k_per_seq,
        "dspark16_engram56_markov_vec_batched invalid batch/slot geometry"
    );
    anyhow::ensure!(
        !args.d_hp.is_null()
            && !args.sel_pred_cb.is_null()
            && !args.d_hist_init.is_null()
            && !args.d_hist_cur.is_null()
            && !args.d_ei8.is_null()
            && !args.d_esc.is_null(),
        "dspark16_engram56_markov_vec_batched required pointers must be non-null"
    );
    let slots_34 =
        i32::try_from(args.slots_34).map_err(|_| anyhow::anyhow!("slots_34 exceeds i32"))?;
    let slots_56 =
        i32::try_from(args.slots_56).map_err(|_| anyhow::anyhow!("slots_56 exceeds i32"))?;
    let vocab_full =
        i32::try_from(args.vocab_full).map_err(|_| anyhow::anyhow!("vocab_full exceeds i32"))?;
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([args.batch_size as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(args.d_hp)
        .arg_ptr(args.d_q34)
        .arg_ptr(args.d_q56)
        .arg_ptr(args.sel_pred_cb)
        .arg_ptr(args.eng_tables[0])
        .arg_ptr(args.eng_tables[1])
        .arg_ptr(args.eng_tables[2])
        .arg_ptr(args.eng_tables[3])
        .arg_ptr(args.eng_tables[4])
        .arg_ptr(args.eng_tables[5])
        .arg_ptr(args.eng_tables[6])
        .arg_ptr(args.eng_tables[7])
        .arg_ptr(args.eng_k_proj)
        .arg_ptr(args.eng_k_proj_56)
        .arg_f32(args.gate_scale)
        .arg_f32(args.gate_bias)
        .arg_f32(args.gate_scale_56)
        .arg_f32(args.gate_bias_56)
        .arg_i32(slots_34)
        .arg_i32(slots_56)
        .arg_i32(vocab_full)
        .arg_ptr(args.d_hist_init)
        .arg_ptr(args.d_hist_cur)
        .arg_ptr(args.d_ei8)
        .arg_ptr(args.d_esc)
        .arg_i32(j)
        .arg_i32(k_b)
        .launch(stream)
}

/// Arguments for [`dspark16_dp4a_score_topk_batched`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16Dp4aScoreArgs {
    pub base_bf16: DevicePtr,
    pub sel_succ_i8: DevicePtr,
    pub sel_succ_sc: DevicePtr,
    pub d_ei8: DevicePtr,
    pub d_esc: DevicePtr,
    pub d_temps: DevicePtr,
    pub d_blk_ids: DevicePtr,
    pub d_blk_vals: DevicePtr,
    pub d_blk_max: DevicePtr,
    pub d_blk_sum: DevicePtr,
    pub batch_size: usize,
    pub slot_j: usize,
    pub k_per_seq: usize,
    pub vocab_sub: usize,
}

/// Score all `vocab_sub` sub-vocab rows via INT8 DP4A + base unary logits and emit per-CTA Top-8 & LSE.
///
/// # Errors
///
/// Returns an error if `kernel` is zero, dimensions are invalid, required pointers are null,
/// or launch fails.
pub fn dspark16_dp4a_score_topk_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16Dp4aScoreArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_dp4a_score_topk_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.batch_size > 0
            && args.k_per_seq > 0
            && args.slot_j < args.k_per_seq
            && args.vocab_sub > 0,
        "dspark16_dp4a_score_topk_batched invalid geometry"
    );
    anyhow::ensure!(
        !args.base_bf16.is_null()
            && !args.sel_succ_i8.is_null()
            && !args.sel_succ_sc.is_null()
            && !args.d_ei8.is_null()
            && !args.d_esc.is_null()
            && !args.d_blk_ids.is_null()
            && !args.d_blk_vals.is_null()
            && !args.d_blk_max.is_null()
            && !args.d_blk_sum.is_null(),
        "dspark16_dp4a_score_topk_batched required pointers must be non-null"
    );
    let n_blks = args.vocab_sub.div_ceil(256);
    anyhow::ensure!(
        n_blks <= 128,
        "dspark16_dp4a_score_topk_batched n_blks={n_blks} exceeds 128"
    );
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    let v_sub =
        i32::try_from(args.vocab_sub).map_err(|_| anyhow::anyhow!("vocab_sub exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([n_blks as u32, args.batch_size as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(args.base_bf16)
        .arg_ptr(args.sel_succ_i8)
        .arg_ptr(args.sel_succ_sc)
        .arg_ptr(args.d_ei8)
        .arg_ptr(args.d_esc)
        .arg_ptr(args.d_temps)
        .arg_ptr(args.d_blk_ids)
        .arg_ptr(args.d_blk_vals)
        .arg_ptr(args.d_blk_max)
        .arg_ptr(args.d_blk_sum)
        .arg_i32(j)
        .arg_i32(k_b)
        .arg_i32(v_sub)
        .launch(stream)
}

/// Multi-sequence weight-sharing variant of [`dspark16_dp4a_score_topk_batched`] for `2 <= B <= 8`.
///
/// Loads `sel_succ_i8` once across all `B` sequences in the cohort (`B×` less DRAM traffic).
///
/// # Errors
///
/// Returns an error if `kernel` is zero, dimensions are invalid, required pointers are null,
/// or launch fails.
pub fn dspark16_dp4a_score_topk_multi_b(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16Dp4aScoreArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_dp4a_score_topk_multi_b requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        (2..=8).contains(&args.batch_size)
            && args.k_per_seq > 0
            && args.slot_j < args.k_per_seq
            && args.vocab_sub > 0,
        "dspark16_dp4a_score_topk_multi_b invalid geometry"
    );
    anyhow::ensure!(
        !args.base_bf16.is_null()
            && !args.sel_succ_i8.is_null()
            && !args.sel_succ_sc.is_null()
            && !args.d_ei8.is_null()
            && !args.d_esc.is_null()
            && !args.d_blk_ids.is_null()
            && !args.d_blk_vals.is_null()
            && !args.d_blk_max.is_null()
            && !args.d_blk_sum.is_null(),
        "dspark16_dp4a_score_topk_multi_b required pointers must be non-null"
    );
    let n_blks = args.vocab_sub.div_ceil(256);
    anyhow::ensure!(
        n_blks <= 128,
        "dspark16_dp4a_score_topk_multi_b n_blks={n_blks} exceeds 128"
    );
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    let v_sub =
        i32::try_from(args.vocab_sub).map_err(|_| anyhow::anyhow!("vocab_sub exceeds i32"))?;
    let b_i32 =
        i32::try_from(args.batch_size).map_err(|_| anyhow::anyhow!("batch_size exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([n_blks as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(args.base_bf16)
        .arg_ptr(args.sel_succ_i8)
        .arg_ptr(args.sel_succ_sc)
        .arg_ptr(args.d_ei8)
        .arg_ptr(args.d_esc)
        .arg_ptr(args.d_temps)
        .arg_ptr(args.d_blk_ids)
        .arg_ptr(args.d_blk_vals)
        .arg_ptr(args.d_blk_max)
        .arg_ptr(args.d_blk_sum)
        .arg_i32(j)
        .arg_i32(k_b)
        .arg_i32(v_sub)
        .arg_i32(b_i32)
        .launch(stream)
}

/// Arguments for [`dspark16_topk_reduce_batched`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16TopkReduceArgs {
    pub d_blk_ids: DevicePtr,
    pub d_blk_vals: DevicePtr,
    pub d_blk_max: DevicePtr,
    pub d_blk_sum: DevicePtr,
    pub d_sub_ids: DevicePtr,
    pub d_hist_cur: DevicePtr,
    pub out_tokens: DevicePtr,
    pub out_probs: DevicePtr,
    pub d_seeds: DevicePtr,
    pub d_step0_pos: DevicePtr,
    pub d_temps: DevicePtr,
    pub d_top_ks: DevicePtr,
    pub d_top_ps: DevicePtr,
    pub d_min_ps: DevicePtr,
    pub batch_size: usize,
    pub slot_j: usize,
    pub k_per_seq: usize,
    pub n_blks: usize,
}

/// Reduce per-CTA Top-8 into global Top-16, map sub-vocab -> full-vocab IDs,
/// write `out_tokens[b, j]` (+ optional `out_probs`), and shift `d_hist_cur` in-place.
///
/// # Errors
///
/// Returns an error if `kernel` is zero, dimensions are invalid, required pointers are null,
/// or launch fails.
pub fn dspark16_topk_reduce_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16TopkReduceArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_topk_reduce_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.batch_size > 0
            && args.k_per_seq > 0
            && args.slot_j < args.k_per_seq
            && (1..=128).contains(&args.n_blks),
        "dspark16_topk_reduce_batched invalid geometry"
    );
    anyhow::ensure!(
        !args.d_blk_ids.is_null()
            && !args.d_blk_vals.is_null()
            && !args.d_blk_max.is_null()
            && !args.d_blk_sum.is_null()
            && !args.d_sub_ids.is_null()
            && !args.d_hist_cur.is_null()
            && !args.out_tokens.is_null(),
        "dspark16_topk_reduce_batched required pointers must be non-null"
    );
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    let n_blks = i32::try_from(args.n_blks).map_err(|_| anyhow::anyhow!("n_blks exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([args.batch_size as u32, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(args.d_blk_ids)
        .arg_ptr(args.d_blk_vals)
        .arg_ptr(args.d_blk_max)
        .arg_ptr(args.d_blk_sum)
        .arg_ptr(args.d_sub_ids)
        .arg_ptr(args.d_hist_cur)
        .arg_ptr(args.out_tokens)
        .arg_ptr(args.out_probs)
        .arg_ptr(args.d_seeds)
        .arg_ptr(args.d_step0_pos)
        .arg_ptr(args.d_temps)
        .arg_ptr(args.d_top_ks)
        .arg_ptr(args.d_top_ps)
        .arg_ptr(args.d_min_ps)
        .arg_i32(j)
        .arg_i32(k_b)
        .arg_i32(n_blks)
        .launch(stream)
}

/// Prepare Pass-2 unmasked token IDs (`[last_token, draft[0..u_unmask-1], mask...]`)
/// and shift `d_hist_cur` from `d_hist_init` for 2-pass `Q4-DSpark-16` denoising.
///
/// # Errors
///
/// Returns an error if `kernel` is zero, dimensions are invalid, required pointers are null,
/// or launch fails.
#[allow(clippy::too_many_arguments)]
pub fn dspark16_prep_pass2(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    d_pass2_tok_ids: DevicePtr,
    d_last_token: DevicePtr,
    d_draft_toks: DevicePtr,
    d_mask_dev: DevicePtr,
    d_hist_init: DevicePtr,
    d_hist_cur: DevicePtr,
    bs: usize,
    u_unmask: usize,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_prep_pass2 requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        bs > 1 && u_unmask > 0 && u_unmask < bs,
        "dspark16_prep_pass2 invalid geometry bs={bs} u_unmask={u_unmask}"
    );
    anyhow::ensure!(
        !d_pass2_tok_ids.is_null()
            && !d_last_token.is_null()
            && !d_draft_toks.is_null()
            && !d_mask_dev.is_null()
            && !d_hist_init.is_null()
            && !d_hist_cur.is_null(),
        "dspark16_prep_pass2 required pointers must be non-null"
    );
    let bs_i = i32::try_from(bs).map_err(|_| anyhow::anyhow!("bs exceeds i32"))?;
    let u_i = i32::try_from(u_unmask).map_err(|_| anyhow::anyhow!("u_unmask exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([1, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(d_pass2_tok_ids)
        .arg_ptr(d_last_token)
        .arg_ptr(d_draft_toks)
        .arg_ptr(d_mask_dev)
        .arg_ptr(d_hist_init)
        .arg_ptr(d_hist_cur)
        .arg_i32(bs_i)
        .arg_i32(u_i)
        .launch(stream)
}

#[cfg(test)]
mod k32_selector_tests {
    use spark_runtime::gpu::mock::MockGpuBackend;
    use spark_runtime::gpu::{DevicePtr, KernelHandle};

    use super::{dflash_remap_hot_vocab_ids, dflash2_selector_walk_gumbel_batched_k32};

    #[test]
    fn validates_shortlist_dims_and_pointers_before_launch() {
        let gpu = MockGpuBackend::new();
        let p = DevicePtr(0x1000);
        assert!(
            dflash2_selector_walk_gumbel_batched_k32(
                &gpu,
                KernelHandle(0),
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                32,
                8,
                256,
                4,
                0,
            )
            .is_err()
        );
        for (shortlist, gamma, rank, batch_size) in [
            (0, 8, 256, 4),
            (33, 8, 256, 4),
            (32, 0, 256, 4),
            (32, 8, 0, 4),
            (32, 8, 256, 0),
        ] {
            assert!(
                dflash2_selector_walk_gumbel_batched_k32(
                    &gpu,
                    KernelHandle(5),
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    shortlist,
                    gamma,
                    rank,
                    batch_size,
                    0,
                )
                .is_err()
            );
        }
        assert!(
            dflash2_selector_walk_gumbel_batched_k32(
                &gpu,
                KernelHandle(5),
                p,
                p,
                p,
                p,
                p,
                p,
                DevicePtr(0),
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                32,
                8,
                256,
                4,
                0,
            )
            .is_err()
        );
        assert_eq!(gpu.launch_count(), 0);

        dflash2_selector_walk_gumbel_batched_k32(
            &gpu,
            KernelHandle(5),
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            32,
            8,
            256,
            4,
            0,
        )
        .expect("valid k32 selector launch");
        assert_eq!(gpu.launch_count(), 1);
    }

    #[test]
    fn remap_hot_vocab_ids_validates_inputs_and_skips_zero_count() {
        let gpu = MockGpuBackend::new();
        let p = DevicePtr(0x1000);
        // count == 0 is a no-op without launching.
        dflash_remap_hot_vocab_ids(
            &gpu,
            KernelHandle(0),
            DevicePtr::NULL,
            0,
            49_119,
            248_044,
            0,
        )
        .expect("zero count must be a clean no-op");
        assert_eq!(gpu.launch_count(), 0);

        // Zero kernel handle or null pointer fails closed when count > 0.
        assert!(
            dflash_remap_hot_vocab_ids(&gpu, KernelHandle(0), p, 112, 49_119, 248_044, 0).is_err()
        );
        assert!(
            dflash_remap_hot_vocab_ids(
                &gpu,
                KernelHandle(7),
                DevicePtr::NULL,
                112,
                49_119,
                248_044,
                0,
            )
            .is_err()
        );
        assert_eq!(gpu.launch_count(), 0);

        // Valid launch succeeds.
        dflash_remap_hot_vocab_ids(&gpu, KernelHandle(7), p, 112, 49_119, 248_044, 0)
            .expect("valid hot-vocab remap launch");
        assert_eq!(gpu.launch_count(), 1);
    }
}
