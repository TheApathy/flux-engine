// SPDX-License-Identifier: AGPL-3.0-only

//! Native ALDRISE `Q4-DSpark-16` drafter head runtime:
//! - Optional `fc_hc4` (`[H, 4*H]`) additive residual conditioning from the target
//!   model's post-layer-39 `final_hc.hc_norm` 4-stream HC residual (`[M, 8192]`)
//! - Dedicated 32K sub-vocabulary FP8 E4M3 (row-scaled) / BF16 LM-head
//! - Exact 62-bit Dual-Gated 8-Table `WideEngram-56` + Rank-256 INT8 DP4A Markov
//!   selector + `sub_ids` full-vocabulary remap (`dspark16_head.cu`)
//!
//! 100% GPU-resident, zero host synchronizations per draft step, and CUDA-graph
//! compatible across both single-sequence (`C=1`) and batched (`C>=2`) decode.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle, PinnedHostBuffer};

use super::{
    BlockDiffusionDraftHead, DFLASH_BATCH_MAX_SEQS, DflashProposerState, DflashQuantization,
};
use crate::device_allocations::DeviceAllocations;
use crate::layers::ops;
use crate::weight_loader::dflash_loader::{AldriseDSpark16Weights, WideEngram56Weights};
use crate::weight_map::{
    DenseWeight, Fp8DenseWeight, QuantizedWeight, quantize_to_fp8, quantize_to_nvfp4,
};

/// Rank of the ALDRISE `Q4-DSpark-16` Markov selector & WideEngram-56 tables.
pub const DSPARK16_RANK: usize = 256;
/// Gate projection width for WideEngram-56 dual-gated cosine gates.
pub const DSPARK16_GATE_DIM: usize = 64;
/// Rolling 5-token history length `[t5, t4, t3, t2, t1]` for order-3..6 hashing.
pub const DSPARK16_HIST_LEN: usize = 5;
/// Rotating pinned host slots for zero-sync async H2D history uploads (`>= 8` for multi-pass DeepLoop).
const DSPARK16_HIST_RING_SLOTS: usize = 16;
/// CTA tile width used by `dspark16_dp4a_score_topk_batched`.
const DSPARK16_DP4A_BLOCK: usize = 256;
/// Per-CTA top-K shortlist emitted by `dspark16_dp4a_score_topk_batched`.
const DSPARK16_BLK_TOPK: usize = 8;

/// Exact 8 hash indices returned by [`compute_engram_hashes_56`], matching
/// `q4_dspark16::EngramHashes8` in `q4_dspark16_loader.h` bit-for-bit.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramHashes8 {
    pub h3a: u64,
    pub h3b: u64,
    pub h4a: u64,
    pub h4b: u64,
    pub h5a: u64,
    pub h5b: u64,
    pub h6a: u64,
    pub h6b: u64,
}

#[inline]
#[allow(dead_code)]
const fn engram_mix62(x: u64, p1: u64, p2: u64, slot_mask: u64) -> u64 {
    const MASK62: u64 = 0x3FFF_FFFF_FFFF_FFFF;
    let x = x.wrapping_mul(p1) & MASK62;
    let x = (x ^ (x >> 29)) & MASK62;
    let x = x.wrapping_mul(p2) & MASK62;
    let x = (x ^ (x >> 25)) & MASK62;
    x & slot_mask
}

#[inline]
#[allow(dead_code)]
const fn engram_chain62(prev_key: u64, tok18: u64, seed: u64, mul: u64) -> u64 {
    const MASK62: u64 = 0x3FFF_FFFF_FFFF_FFFF;
    let x = (prev_key ^ seed).wrapping_mul(mul) & MASK62;
    let x = (x ^ (x >> 29)) & MASK62;
    (x ^ tok18) & MASK62
}

/// Exact 62-bit unsigned-safe Dual-Gated 8-Table WideEngram-56 hashing,
/// bit-identical to `q4_dspark16::compute_engram_hashes_56` in
/// `q4_dspark16_loader.h` and `dspark16_head.cu`.
#[allow(dead_code)]
#[must_use]
pub const fn compute_engram_hashes_56(
    t5: i64,
    t4: i64,
    t3: i64,
    t2: i64,
    t1: i64,
    slots_34: u64,
    slots_56: u64,
) -> EngramHashes8 {
    let sm34 = slots_34.wrapping_sub(1);
    let sm56 = slots_56.wrapping_sub(1);
    let a1 = (t1 as u64) & 0x3_FFFF;
    let a2 = (t2 as u64) & 0x3_FFFF;
    let a3 = (t3 as u64) & 0x3_FFFF;
    let a4 = (t4 as u64) & 0x3_FFFF;
    let a5 = (t5 as u64) & 0x3_FFFF;

    let key2 = (a2 << 18) | a1;
    let key3 = (a3 << 36) | key2;
    let key4 = engram_chain62(key3, a4, 0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7345);
    let key5 = engram_chain62(key4, a5, 0x2B7E_1516_28AE_D2A7, 0x3C6E_F372_FE94_F82B);

    EngramHashes8 {
        h3a: engram_mix62(
            key2 ^ 0x1A2B_3C4D_5E6F_7081,
            0x2545_F491_4F6C_DD1D,
            0x369D_EA0F_31A5_3F85,
            sm34,
        ),
        h3b: engram_mix62(
            key2 ^ 0x2938_4756_1029_3847,
            0x1D8E_4E27_C47D_124F,
            0x27BB_2EE6_87B0_B0FD,
            sm34,
        ),
        h4a: engram_mix62(
            key3 ^ 0x3141_5926_5358_9793,
            0x21F0_AAAD_1B87_3593,
            0x1E35_A7BD_29A5_B7C5,
            sm34,
        ),
        h4b: engram_mix62(
            key3 ^ 0x0F1E_2D3C_4B5A_6978,
            0x3243_F6A8_885A_308D,
            0x1319_8A2E_0370_7345,
            sm34,
        ),
        h5a: engram_mix62(
            key4 ^ 0x1428_5714_2857_1429,
            0x2A5B_7C9D_1E3F_5071,
            0x3719_2837_4655_6473,
            sm56,
        ),
        h5b: engram_mix62(
            key4 ^ 0x2F1E_0D9C_8B7A_6957,
            0x19B8_A796_8574_6351,
            0x2C3D_4E5F_6071_8293,
            sm56,
        ),
        h6a: engram_mix62(
            key5 ^ 0x3366_99CC_FF00_1123,
            0x2718_2818_2845_9045,
            0x1618_0339_8874_9895,
            sm56,
        ),
        h6b: engram_mix62(
            key5 ^ 0x0D1E_2F3A_4B5C_6D79,
            0x3579_BDF1_3579_BDF1,
            0x1F2E_3D4C_5B6A_7987,
            sm56,
        ),
    }
}

/// Build the 5-token rolling history `{t5, t4, t3, t2, anchor}` for
/// WideEngram-56 order-3..6 hashing, matching `q4_engine.cu:7942-7946`.
///
/// Uses the exact verify window + pre-verify tail captured during target
/// verification (available unconditionally, even when PLD/retrieval mirrors
/// are off), falling back to `pld_tokens` on the very first post-prefill
/// step before any verify has executed.
#[must_use]
pub fn build_dspark16_hist5(
    pre_verify_tail: &[u32; 4],
    pre_verify_len: usize,
    verify_window: &[u32],
    last_num_accepted: usize,
    last_accepted_compact: &[usize],
    pld_tokens: &[u32],
    last_token: u32,
) -> [i32; DSPARK16_HIST_LEN] {
    let mut prev4 = [0u32; 4];
    if !verify_window.is_empty() {
        let mut committed = Vec::with_capacity(4 + 1 + last_num_accepted.min(verify_window.len()));
        let keep_pre = pre_verify_len.min(4);
        committed.extend_from_slice(&pre_verify_tail[4 - keep_pre..4]);
        committed.push(verify_window[0]);
        if last_accepted_compact.is_empty() {
            let n_acc = last_num_accepted.min(verify_window.len().saturating_sub(1));
            committed.extend_from_slice(&verify_window[1..=n_acc]);
        } else {
            for &compact_idx in last_accepted_compact {
                if let Some(&tok) = verify_window.get(compact_idx) {
                    committed.push(tok);
                }
            }
        }
        let n = committed.len();
        let take = n.min(4);
        prev4[4 - take..4].copy_from_slice(&committed[n - take..n]);
    } else if !pld_tokens.is_empty() {
        let prefix = if pld_tokens.last() == Some(&last_token) {
            &pld_tokens[..pld_tokens.len() - 1]
        } else {
            pld_tokens
        };
        let n = prefix.len();
        let take = n.min(4);
        prev4[4 - take..4].copy_from_slice(&prefix[n - take..n]);
    }
    [
        prev4[0] as i32,
        prev4[1] as i32,
        prev4[2] as i32,
        prev4[3] as i32,
        last_token as i32,
    ]
}

/// Device pointers for optional per-sequence SplitMix64 Gumbel sampling inputs
/// consumed by `dspark16_topk_reduce_batched`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Dspark16GumbelPtrs {
    pub seeds: DevicePtr,
    pub step0_pos: DevicePtr,
    pub temps: DevicePtr,
    pub top_ks: DevicePtr,
    pub top_ps: DevicePtr,
    pub min_ps: DevicePtr,
}

/// Maximum block rows supported by `dspark16_prep_pass2` (`16` = anchor + 15 drafts).
const DSPARK16_MAX_PASS2_ROWS: usize = 16;

/// Kernel handles loaded from `kernels/gb10/common/dspark16_head.cu`.
#[derive(Debug, Clone, Copy)]
pub struct Dspark16Kernels {
    pub add_bf16_inplace: KernelHandle,
    pub quantize_succ_cb_i8: KernelHandle,
    pub prep_slot_projs: KernelHandle,
    pub engram56_markov_vec_batched: KernelHandle,
    pub dp4a_score_topk_batched: KernelHandle,
    pub dp4a_score_topk_multi_b: KernelHandle,
    pub topk_reduce_batched: KernelHandle,
    pub prep_pass2: KernelHandle,
}

/// Dynamic per-step verify horizon (`Q4_CONF_M`, `ATLAS_DSPARK16_CONF_M`, default ON)
/// using `Q4-DSpark-16`'s calibrated `out_probs` to choose the throughput-optimal
/// verify width `M in {4, 5, 6, 8, 10, 12, 16}` with zero lag.
#[must_use]
pub(super) fn dspark16_conf_m_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("ATLAS_DSPARK16_CONF_M")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    })
}

/// Choose the optimal draft count `k = best_m - 1` (`best_m in {4, 5, 6, 8, 10, 12, 16}`)
/// maximizing expected tokens per millisecond `E[tokens(m)] / step_cost_ms(m)` using
/// `Q4-DSpark-16`'s per-slot top-1 probabilities `probs[0..gamma_eff]`.
#[must_use]
pub(super) fn dspark16_select_conf_k(probs: &[f32], gamma_eff: usize) -> usize {
    if gamma_eff <= 3 || probs.len() < gamma_eff {
        return gamma_eff;
    }
    let is_qtip = crate::layers::moe::qtip_backend::qtip_any_attached()
        || crate::layers::moe::qtip_backend::qtip_moe_dir_from_env().is_some();
    // Measured GB10 verify + DSpark16 1-pass drafter step latencies (ms) for M = 0..=16.
    const COST_QTIP: [f64; 17] = [
        18.0, 18.0, 18.0, 18.4, 19.0, 19.5, 20.1, 20.7, 21.3, 22.4, 23.0, 23.6, 24.2, 24.8, 25.4,
        26.0, 26.6,
    ];
    const COST_NVFP4: [f64; 17] = [
        22.0, 22.0, 22.0, 22.4, 23.1, 23.8, 24.5, 25.3, 26.2, 27.6, 28.4, 29.2, 30.0, 30.8, 31.6,
        32.4, 33.2,
    ];
    let costs = if is_qtip { &COST_QTIP } else { &COST_NVFP4 };
    let max_m = (gamma_eff + 1).min(16);
    let mut surv = 1.0f64;
    let mut exp_tok = 1.0f64;
    let mut best_rate = -1.0f64;
    let mut best_m = 4usize.min(max_m);
    for m in 2..=max_m {
        let p = f64::from(probs[m - 2].clamp(1e-4, 1.0));
        let q = (0.96 * p.powf(0.75)).min(1.0);
        surv *= q;
        exp_tok += surv;
        if !matches!(m, 4 | 5 | 6 | 8 | 10 | 12 | 16) && m != max_m {
            continue;
        }
        let rate = exp_tok / costs[m];
        if rate > best_rate {
            best_rate = rate;
            best_m = m;
        }
    }
    best_m.saturating_sub(1).clamp(3.min(gamma_eff), gamma_eff)
}

/// Number of Pass-1 tokens to unmask for 2-pass causal `Q4-DSpark-16` denoising
/// (`ATLAS_DSPARK16_2PASS`, default `0` = off, matching ALDRISE V5.9; set `1..=3` to enable).
#[must_use]
pub(super) fn dspark16_2pass_unmask_count() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| match std::env::var("ATLAS_DSPARK16_2PASS").ok() {
        None => 0,
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
            {
                0
            } else {
                trimmed.parse::<usize>().unwrap_or(0).min(3)
            }
        }
    })
}

/// Active precision form of the optional `fc_hc4` (`[H, 4*H]`) projection.
pub enum Dspark16FcHc4 {
    Bf16(DenseWeight),
    Fp8(Fp8DenseWeight),
    Nvfp4(QuantizedWeight),
}

struct Dspark16HistStaging {
    pinned: PinnedHostBuffer,
    slot_bytes: usize,
    next_slot: usize,
}

impl Dspark16HistStaging {
    fn next_slot_off(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % DSPARK16_HIST_RING_SLOTS;
        slot * self.slot_bytes
    }
}

/// Runtime weights, pre-quantized tables, and device scratch for native
/// ALDRISE `Q4-DSpark-16`.
pub struct Dspark16Head {
    pub fc_hc4: Option<Dspark16FcHc4>,
    pub lm_head_bf16: DenseWeight,
    pub lm_head_fp8: Option<Fp8DenseWeight>,
    pub lm_head_nvfp4: Option<QuantizedWeight>,
    pub sub_ids: DevicePtr,
    pub sel_hidden_proj: DenseWeight,
    pub sel_pred_cb: DenseWeight,
    pub sel_succ_i8: DevicePtr,
    pub sel_succ_sc: DevicePtr,
    pub engram: Option<WideEngram56Weights>,
    pub draft_vocab_size: usize,
    pub full_vocab_size: usize,
    pub selector_rank: usize,
    pub max_out_rows: usize,
    pub n_blks: usize,
    pub hc4_out_rows: usize,
    pub kernels: Dspark16Kernels,

    // Device scratch (all owned and tracked in `owned_ptrs`).
    pub hc4_out: DevicePtr,
    pub base_logits_bf16: DevicePtr,
    pub d_hp: DevicePtr,
    pub d_q34: DevicePtr,
    pub d_q56: DevicePtr,
    pub d_hist_init: DevicePtr,
    pub d_hist_cur: DevicePtr,
    pub d_ei8: DevicePtr,
    pub d_esc: DevicePtr,
    pub d_blk_ids: DevicePtr,
    pub d_blk_vals: DevicePtr,
    pub d_blk_max: DevicePtr,
    pub d_blk_sum: DevicePtr,
    pub d_pass2_tok_ids: DevicePtr,

    hist_staging: Mutex<Dspark16HistStaging>,
    owned_ptrs: Vec<DevicePtr>,
    released: AtomicBool,
}

impl Dspark16Head {
    /// Construct and initialize the `Q4-DSpark-16` runtime head from loaded
    /// safetensors weights.
    ///
    /// - Quantizes `fc_hc4` (`[H, 4*H]`) according to `quantization`.
    /// - Quantizes the 32K sub-vocab `lm_head` (`[V_sub, H]`) to row-scaled
    ///   FP8 E4M3 when the FP8 quantizer + coalesced/dflash GEMM kernels are
    ///   available (64 MiB vs 128 MiB BF16, ~0.25 ms for 15 rows).
    /// - Quantizes `sel_succ_cb` (`[V_sub, 256]`) on GPU to symmetric per-row
    ///   INT8 (`sc = max(max_abs / 127, 1e-8)`) matching `q4_dspark16_markov_int8.bin`
    ///   bit-for-bit.
    ///
    /// # Errors
    ///
    /// Returns an error if required `dspark16_head` kernels are missing,
    /// dimensions violate the kernel ABI, or any GPU allocation/quantization
    /// fails.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_weights(
        weights: AldriseDSpark16Weights,
        hidden_size: usize,
        ctx_window: usize,
        max_out_rows: usize,
        quantization: DflashQuantization,
        has_fp8_gemm: bool,
        gpu: &dyn GpuBackend,
        quantized_bf16_sources: &mut Vec<DevicePtr>,
    ) -> Result<Self> {
        ensure!(
            hidden_size == 2048,
            "ALDRISE Q4-DSpark-16 kernels require hidden_size=2048; got {hidden_size}"
        );
        ensure!(
            weights.selector_rank == DSPARK16_RANK,
            "ALDRISE Q4-DSpark-16 kernels require selector_rank={DSPARK16_RANK}; got {}",
            weights.selector_rank
        );
        ensure!(
            weights.draft_vocab_size > 0 && weights.draft_vocab_size <= weights.full_vocab_size,
            "ALDRISE Q4-DSpark-16 invalid vocab geometry: draft={} full={}",
            weights.draft_vocab_size,
            weights.full_vocab_size
        );
        if let Some(eng) = &weights.engram {
            ensure!(
                eng.gate_dim == DSPARK16_GATE_DIM,
                "ALDRISE Q4-DSpark-16 kernels require engram_gate_dim={DSPARK16_GATE_DIM}; got {}",
                eng.gate_dim
            );
            ensure!(
                eng.slots_34.is_power_of_two() && eng.slots_56.is_power_of_two(),
                "ALDRISE Q4-DSpark-16 engram slot counts must be powers of two: {}, {}",
                eng.slots_34,
                eng.slots_56
            );
        }

        let kernels = Dspark16Kernels {
            add_bf16_inplace: gpu
                .kernel("dspark16_head", "dspark16_add_bf16_inplace")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_add_bf16_inplace kernel")?,
            quantize_succ_cb_i8: gpu
                .kernel("dspark16_head", "dspark16_quantize_succ_cb_i8")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_quantize_succ_cb_i8 kernel")?,
            prep_slot_projs: gpu
                .kernel("dspark16_head", "dspark16_prep_slot_projs")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_prep_slot_projs kernel")?,
            engram56_markov_vec_batched: gpu
                .kernel("dspark16_head", "dspark16_engram56_markov_vec_batched")
                .context(
                    "ALDRISE Q4-DSpark-16: missing dspark16_engram56_markov_vec_batched kernel",
                )?,
            dp4a_score_topk_batched: gpu
                .kernel("dspark16_head", "dspark16_dp4a_score_topk_batched")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_dp4a_score_topk_batched kernel")?,
            dp4a_score_topk_multi_b: gpu
                .kernel("dspark16_head", "dspark16_dp4a_score_topk_multi_b")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_dp4a_score_topk_multi_b kernel")?,
            topk_reduce_batched: gpu
                .kernel("dspark16_head", "dspark16_topk_reduce_batched")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_topk_reduce_batched kernel")?,
            prep_pass2: gpu
                .kernel("dspark16_head", "dspark16_prep_pass2")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_prep_pass2 kernel")?,
        };

        let qstream = gpu.default_stream();
        let mut alloc_tx = DeviceAllocations::new(gpu);
        let mut owned_ptrs = Vec::with_capacity(24);
        let mut track = |ptr: DevicePtr| {
            if !ptr.is_null() {
                owned_ptrs.push(ptr);
            }
            ptr
        };

        // Optional `fc_hc4` (`[H, 4*H]`) quantized to match active drafter precision.
        let quantize_fp8_k = crate::layers::try_kernel(gpu, "gemv_fp8w", "quantize_bf16_to_fp8");
        let fc_hc4 = match weights.fc_hc4 {
            None => None,
            Some(fc_hc4_bf16) => match quantization {
                DflashQuantization::Bf16 => Some(Dspark16FcHc4::Bf16(fc_hc4_bf16)),
                DflashQuantization::Fp8 => {
                    let qk = gpu.kernel("gemv_fp8w", "quantize_bf16_to_fp8")?;
                    let fp8 = quantize_to_fp8(
                        &fc_hc4_bf16,
                        hidden_size,
                        4 * hidden_size,
                        gpu,
                        qk,
                        qstream,
                    )?;
                    alloc_tx.adopt(fp8.weight);
                    alloc_tx.adopt(fp8.row_scale);
                    track(fp8.weight);
                    track(fp8.row_scale);
                    quantized_bf16_sources.push(fc_hc4_bf16.weight);
                    Some(Dspark16FcHc4::Fp8(fp8))
                }
                DflashQuantization::Nvfp4 => {
                    let absmax_k = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
                    let qk = gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")?;
                    let nvfp4 = quantize_to_nvfp4(
                        &fc_hc4_bf16,
                        hidden_size,
                        4 * hidden_size,
                        gpu,
                        absmax_k,
                        qk,
                        qstream,
                    )?;
                    alloc_tx.adopt(nvfp4.weight);
                    alloc_tx.adopt(nvfp4.weight_scale);
                    track(nvfp4.weight);
                    track(nvfp4.weight_scale);
                    quantized_bf16_sources.push(fc_hc4_bf16.weight);
                    Some(Dspark16FcHc4::Nvfp4(nvfp4))
                }
            },
        };

        // Quantize 32K sub-vocab LM-head to row-scaled FP8 E4M3 (when `ATLAS_DSPARK16_LM_HEAD_FP8=1`
        // or FP8 drafter quantization), NVFP4 (when `quantization == Nvfp4`), or keep BF16 when
        // explicitly forced via `ATLAS_DSPARK16_LM_HEAD_BF16=1`.
        let force_bf16_lm_head =
            std::env::var("ATLAS_DSPARK16_LM_HEAD_BF16").ok().as_deref() == Some("1");
        let force_fp8_lm_head =
            std::env::var("ATLAS_DSPARK16_LM_HEAD_FP8").ok().as_deref() == Some("1");
        let (lm_head_nvfp4, lm_head_fp8) = if force_bf16_lm_head {
            (None, None)
        } else if force_fp8_lm_head && has_fp8_gemm && quantize_fp8_k.0 != 0 {
            let fp8 = quantize_to_fp8(
                &weights.lm_head,
                weights.draft_vocab_size,
                hidden_size,
                gpu,
                quantize_fp8_k,
                qstream,
            )?;
            alloc_tx.adopt(fp8.weight);
            alloc_tx.adopt(fp8.row_scale);
            track(fp8.weight);
            track(fp8.row_scale);
            quantized_bf16_sources.push(weights.lm_head.weight);
            (None, Some(fp8))
        } else if quantization == DflashQuantization::Nvfp4 {
            let absmax_k = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
            let qk = gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")?;
            let nvfp4 = quantize_to_nvfp4(
                &weights.lm_head,
                weights.draft_vocab_size,
                hidden_size,
                gpu,
                absmax_k,
                qk,
                qstream,
            )?;
            alloc_tx.adopt(nvfp4.weight);
            alloc_tx.adopt(nvfp4.weight_scale);
            track(nvfp4.weight);
            track(nvfp4.weight_scale);
            quantized_bf16_sources.push(weights.lm_head.weight);
            (Some(nvfp4), None)
        } else if has_fp8_gemm && quantize_fp8_k.0 != 0 {
            let fp8 = quantize_to_fp8(
                &weights.lm_head,
                weights.draft_vocab_size,
                hidden_size,
                gpu,
                quantize_fp8_k,
                qstream,
            )?;
            alloc_tx.adopt(fp8.weight);
            alloc_tx.adopt(fp8.row_scale);
            track(fp8.weight);
            track(fp8.row_scale);
            quantized_bf16_sources.push(weights.lm_head.weight);
            (None, Some(fp8))
        } else {
            (None, None)
        };

        // Per-row symmetric INT8 quantization of `sel_succ_cb` `[V_sub, 256]`.
        let v_sub = weights.draft_vocab_size;
        let sel_succ_i8 = track(alloc_tx.alloc(v_sub * DSPARK16_RANK)?);
        let sel_succ_sc = track(alloc_tx.alloc(v_sub * size_of::<f32>())?);
        ops::dspark16_quantize_succ_cb_i8(
            gpu,
            kernels.quantize_succ_cb_i8,
            weights.sel_succ_cb.weight,
            sel_succ_i8,
            sel_succ_sc,
            v_sub,
            qstream,
        )?;
        gpu.synchronize(qstream)?;
        quantized_bf16_sources.push(weights.sel_succ_cb.weight);

        // Allocate fixed-capacity device scratch (zero alloc during decode/graph).
        let hc4_out_rows = ctx_window.max(64);
        let n_blks = v_sub.div_ceil(DSPARK16_DP4A_BLOCK);
        let hc4_out = if fc_hc4.is_some() {
            track(alloc_tx.alloc(hc4_out_rows * hidden_size * 2)?)
        } else {
            DevicePtr::NULL
        };
        let base_logits_bf16 = track(alloc_tx.alloc(max_out_rows * v_sub * 2)?);
        let d_hp = track(alloc_tx.alloc(max_out_rows * DSPARK16_RANK * size_of::<f32>())?);
        let d_q34 = track(alloc_tx.alloc(max_out_rows * DSPARK16_GATE_DIM * size_of::<f32>())?);
        let d_q56 = track(alloc_tx.alloc(max_out_rows * DSPARK16_GATE_DIM * size_of::<f32>())?);
        let d_hist_init =
            track(alloc_tx.alloc(DFLASH_BATCH_MAX_SEQS * DSPARK16_HIST_LEN * size_of::<i32>())?);
        let d_hist_cur =
            track(alloc_tx.alloc(DFLASH_BATCH_MAX_SEQS * DSPARK16_HIST_LEN * size_of::<i32>())?);
        let d_ei8 = track(alloc_tx.alloc(DFLASH_BATCH_MAX_SEQS * DSPARK16_RANK)?);
        let d_esc = track(alloc_tx.alloc(DFLASH_BATCH_MAX_SEQS * size_of::<f32>())?);
        let d_blk_ids = track(
            alloc_tx
                .alloc(DFLASH_BATCH_MAX_SEQS * n_blks * DSPARK16_BLK_TOPK * size_of::<i32>())?,
        );
        let d_blk_vals = track(
            alloc_tx
                .alloc(DFLASH_BATCH_MAX_SEQS * n_blks * DSPARK16_BLK_TOPK * size_of::<f32>())?,
        );
        let d_blk_max = track(alloc_tx.alloc(DFLASH_BATCH_MAX_SEQS * n_blks * size_of::<f32>())?);
        let d_blk_sum = track(alloc_tx.alloc(DFLASH_BATCH_MAX_SEQS * n_blks * size_of::<f32>())?);
        let d_pass2_tok_ids = track(alloc_tx.alloc(DSPARK16_MAX_PASS2_ROWS * size_of::<u32>())?);

        gpu.memset(
            d_hist_init,
            0,
            DFLASH_BATCH_MAX_SEQS * DSPARK16_HIST_LEN * size_of::<i32>(),
        )?;
        gpu.memset(
            d_hist_cur,
            0,
            DFLASH_BATCH_MAX_SEQS * DSPARK16_HIST_LEN * size_of::<i32>(),
        )?;

        let slot_bytes = DFLASH_BATCH_MAX_SEQS * DSPARK16_HIST_LEN * size_of::<i32>();
        let mut pinned = gpu.alloc_host_pinned(slot_bytes * DSPARK16_HIST_RING_SLOTS)?;
        pinned.as_mut_slice().fill(0);

        alloc_tx.commit();

        tracing::info!(
            "ALDRISE Q4-DSpark-16 head ready: draft_vocab={}, full_vocab={}, fc_hc4={}, \
             lm_head_nvfp4={}, lm_head_fp8={}, engram56={}, max_out_rows={}, n_blks={}",
            v_sub,
            weights.full_vocab_size,
            fc_hc4.is_some(),
            lm_head_nvfp4.is_some(),
            lm_head_fp8.is_some(),
            weights.engram.is_some(),
            max_out_rows,
            n_blks,
        );

        let mut lm_head_bf16 = weights.lm_head;
        if lm_head_fp8.is_some() || lm_head_nvfp4.is_some() {
            lm_head_bf16.weight = DevicePtr::NULL;
        }
        Ok(Self {
            fc_hc4,
            lm_head_bf16,
            lm_head_fp8,
            lm_head_nvfp4,
            sub_ids: weights.sub_ids,
            sel_hidden_proj: weights.sel_hidden_proj,
            sel_pred_cb: weights.sel_pred_cb,
            sel_succ_i8,
            sel_succ_sc,
            engram: weights.engram,
            draft_vocab_size: v_sub,
            full_vocab_size: weights.full_vocab_size,
            selector_rank: weights.selector_rank,
            max_out_rows,
            n_blks,
            hc4_out_rows,
            kernels,
            hc4_out,
            base_logits_bf16,
            d_hp,
            d_q34,
            d_q56,
            d_hist_init,
            d_hist_cur,
            d_ei8,
            d_esc,
            d_blk_ids,
            d_blk_vals,
            d_blk_max,
            d_blk_sum,
            d_pass2_tok_ids,
            hist_staging: Mutex::new(Dspark16HistStaging {
                pinned,
                slot_bytes,
                next_slot: 0,
            }),
            owned_ptrs,
            released: AtomicBool::new(false),
        })
    }

    /// True when `fc_hc4` (`[H, 4*H]`) additive conditioning is active.
    #[inline]
    #[must_use]
    pub const fn has_fc_hc4(&self) -> bool {
        self.fc_hc4.is_some()
    }

    /// Release all owned device allocations (scratch + load-time quantized
    /// `lm_head_fp8`, `fc_hc4`, `sel_succ_i8`, `sel_succ_sc`) during teardown.
    pub(super) fn release_gpu_resources(&self, gpu: &dyn GpuBackend) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        for &ptr in &self.owned_ptrs {
            if !ptr.is_null()
                && let Err(error) = gpu.free(ptr)
            {
                tracing::error!(
                    "Dspark16Head::release_gpu_resources: free({ptr}) failed: {error:#}"
                );
            }
        }
    }
}

impl BlockDiffusionDraftHead {
    /// True when this head is an ALDRISE `Q4-DSpark-16` drafter with active
    /// `fc_hc4` conditioning.
    #[inline]
    #[must_use]
    pub(crate) fn has_dspark16_fc_hc4(&self) -> bool {
        self.dspark16.as_ref().is_some_and(Dspark16Head::has_fc_hc4)
    }

    /// Project `num_rows` contiguous rows of post-`final_hc.hc_norm` 4-stream
    /// residual `hc4_src` (`[num_rows, 4*H]` BF16) through `fc_hc4` and add
    /// the result in-place onto `fc_dst` (`[num_rows, H]` BF16), matching
    /// `q4_engine.cu:5038-5048` (`bf16(fc(tap) + fc_hc4(hn))` before `hidden_norm`).
    pub(super) fn dspark16_add_fc_hc4_rows(
        &self,
        gpu: &dyn GpuBackend,
        hc4_src: DevicePtr,
        fc_dst: DevicePtr,
        num_rows: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ds) = self.dspark16.as_ref() else {
            return Ok(());
        };
        let Some(fc_hc4) = ds.fc_hc4.as_ref() else {
            return Ok(());
        };
        if num_rows == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let hc4_dim = 4 * h;
        let bf16 = 2usize;
        let mut done = 0usize;
        while done < num_rows {
            let chunk = (num_rows - done).min(ds.hc4_out_rows);
            let src = hc4_src.offset(done * hc4_dim * bf16);
            let dst = fc_dst.offset(done * h * bf16);
            match fc_hc4 {
                Dspark16FcHc4::Fp8(w) => {
                    self.stage_fp8_project(
                        gpu,
                        src,
                        w,
                        ds.hc4_out,
                        chunk as u32,
                        h as u32,
                        hc4_dim as u32,
                        stream,
                    )?;
                }
                Dspark16FcHc4::Nvfp4(w) => {
                    if chunk == 1 {
                        ops::w4a16_gemv(
                            gpu,
                            self.kernels.w4a16_gemv,
                            src,
                            w,
                            ds.hc4_out,
                            h as u32,
                            hc4_dim as u32,
                            stream,
                        )?;
                    } else {
                        self.nvfp4_project_coalesced_or_gemm(
                            gpu,
                            src,
                            w,
                            ds.hc4_out,
                            chunk as u32,
                            h as u32,
                            hc4_dim as u32,
                            stream,
                        )?;
                    }
                }
                Dspark16FcHc4::Bf16(w) => {
                    if chunk == 1 {
                        ops::dense_gemv(
                            gpu,
                            self.kernels.dense_gemv,
                            src,
                            w,
                            ds.hc4_out,
                            h as u32,
                            hc4_dim as u32,
                            stream,
                        )?;
                    } else {
                        self.project_bf16_dense(
                            gpu,
                            src,
                            w,
                            ds.hc4_out,
                            chunk as u32,
                            h as u32,
                            hc4_dim as u32,
                            stream,
                        )?;
                    }
                }
            }
            ops::dspark16_add_bf16_inplace(
                gpu,
                ds.kernels.add_bf16_inplace,
                dst,
                ds.hc4_out,
                (chunk * h) as u64,
                stream,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Asynchronously stage and upload the 5-token rolling history `{t5..t1}`
    /// for single-sequence (`C=1`) `Q4-DSpark-16` execution prior to Stage-2
    /// graph launch (zero host syncs).
    pub(super) fn dspark16_upload_hist_c1(
        &self,
        gpu: &dyn GpuBackend,
        dstate: &DflashProposerState,
        last_token: u32,
        stream: u64,
    ) -> Result<()> {
        let Some(ds) = self.dspark16.as_ref() else {
            return Ok(());
        };
        let hist5 = build_dspark16_hist5(
            &dstate.dspark16_pre_verify_tail,
            dstate.dspark16_pre_verify_len,
            &dstate.dspark16_verify_window,
            dstate.last_num_accepted,
            &dstate.last_accepted_compact,
            &dstate.pld_tokens,
            last_token,
        );
        let mut staging = ds.hist_staging.lock();
        let off = staging.next_slot_off();
        let copy_bytes = DSPARK16_HIST_LEN * size_of::<i32>();
        {
            let slot_slice = &mut staging.pinned.as_mut_slice()[off..off + copy_bytes];
            for (i, &tok) in hist5.iter().enumerate() {
                slot_slice[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        let slice = staging.pinned.pinned_slice_range(off, copy_bytes)?;
        // SAFETY: `staging.pinned` is page-locked and owned by `Dspark16Head`, rotating
        // across `DSPARK16_HIST_RING_SLOTS` disjoint slots.
        unsafe { gpu.copy_h2d_pinned_async(slice, ds.d_hist_init, stream) }
    }

    /// Asynchronously stage and upload the `[padded_b, 5]` rolling token
    /// histories for cross-sequence batched (`C>=2`) `Q4-DSpark-16` execution
    /// prior to Stage-2 graph launch (zero host syncs).
    pub(super) fn dspark16_upload_hist_batched(
        &self,
        gpu: &dyn GpuBackend,
        dstates: &[&mut DflashProposerState],
        last_tokens: &[u32],
        padded_b: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ds) = self.dspark16.as_ref() else {
            return Ok(());
        };
        ensure!(
            dstates.len() == last_tokens.len() && padded_b <= DFLASH_BATCH_MAX_SEQS,
            "ALDRISE Q4-DSpark-16 batched hist invalid batch geometry: actual={} padded={padded_b}",
            dstates.len()
        );
        let mut staging = ds.hist_staging.lock();
        let off = staging.next_slot_off();
        let total_bytes = padded_b * DSPARK16_HIST_LEN * size_of::<i32>();
        {
            let slot_slice = &mut staging.pinned.as_mut_slice()[off..off + total_bytes];
            slot_slice.fill(0);
            for s in 0..dstates.len() {
                let hist5 = build_dspark16_hist5(
                    &dstates[s].dspark16_pre_verify_tail,
                    dstates[s].dspark16_pre_verify_len,
                    &dstates[s].dspark16_verify_window,
                    dstates[s].last_num_accepted,
                    &dstates[s].last_accepted_compact,
                    &dstates[s].pld_tokens,
                    last_tokens[s],
                );
                let base = s * DSPARK16_HIST_LEN * size_of::<i32>();
                for (i, &tok) in hist5.iter().enumerate() {
                    slot_slice[base + i * 4..base + (i + 1) * 4]
                        .copy_from_slice(&tok.to_le_bytes());
                }
            }
        }
        let slice = staging.pinned.pinned_slice_range(off, total_bytes)?;
        // SAFETY: `staging.pinned` is page-locked and owned by `Dspark16Head`, rotating
        // across `DSPARK16_HIST_RING_SLOTS` disjoint slots.
        unsafe { gpu.copy_h2d_pinned_async(slice, ds.d_hist_init, stream) }
    }

    /// Populate `d_pass2_tok_ids` (`[last_token, draft[0..u_unmask-1], mask...]`)
    /// and shift `d_hist_cur` from `d_hist_init` for Pass 2 of 2-pass denoising.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dspark16_prep_pass2_tokens(
        &self,
        gpu: &dyn GpuBackend,
        last_token_dev: DevicePtr,
        draft_tokens_dev: DevicePtr,
        mask_dev: DevicePtr,
        bs: usize,
        u_unmask: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let ds = self.dspark16.as_ref().ok_or_else(|| {
            anyhow::anyhow!("dspark16_prep_pass2_tokens called without Dspark16Head")
        })?;
        ensure!(
            bs <= DSPARK16_MAX_PASS2_ROWS,
            "ALDRISE Q4-DSpark-16 2-pass bs={bs} exceeds DSPARK16_MAX_PASS2_ROWS={DSPARK16_MAX_PASS2_ROWS}"
        );
        ops::dspark16_prep_pass2(
            gpu,
            ds.kernels.prep_pass2,
            ds.d_pass2_tok_ids,
            last_token_dev,
            draft_tokens_dev,
            mask_dev,
            ds.d_hist_init,
            ds.d_hist_cur,
            bs,
            u_unmask,
            stream,
        )?;
        Ok(ds.d_pass2_tok_ids)
    }

    /// Execute the full `Q4-DSpark-16` output head on GPU (100% CUDA-graph safe,
    /// zero host syncs):
    /// 1. 32K sub-vocabulary FP8/BF16 LM-head (`norm_noise [M, H]` -> `base_logits_bf16 [M, 32768]`)
    /// 2. Fused slot projections `d_hp`, `d_q34`, `d_q56` (`dspark16_prep_slot_projs`)
    /// 3. Sequential `j = 0..gamma_eff` WideEngram-56 + INT8 DP4A Markov scoring
    ///    + top-16 reduction + `sub_ids` full-vocab remap into `out_tokens_dev`
    ///      (and optional `out_probs_dev`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dspark16_run_head(
        &self,
        gpu: &dyn GpuBackend,
        norm_noise: DevicePtr,
        batch_size: usize,
        gamma_eff: usize,
        out_tokens_dev: DevicePtr,
        out_probs_dev: DevicePtr,
        gumbel_ptrs: Option<Dspark16GumbelPtrs>,
        stream: u64,
    ) -> Result<()> {
        self.dspark16_run_head_range(
            gpu,
            norm_noise,
            batch_size,
            0,
            gamma_eff,
            gamma_eff,
            out_tokens_dev,
            out_probs_dev,
            gumbel_ptrs,
            stream,
        )
    }

    /// Execute a contiguous slot range `[j_start..j_end)` of the `Q4-DSpark-16`
    /// output head on GPU (supports both full-range batched execution and
    /// C=1 2-pass split `[0..u_2p)` + `[u_2p..gamma_eff)` inside CUDA graphs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dspark16_run_head_range(
        &self,
        gpu: &dyn GpuBackend,
        norm_noise: DevicePtr,
        batch_size: usize,
        j_start: usize,
        j_end: usize,
        gamma_eff: usize,
        out_tokens_dev: DevicePtr,
        out_probs_dev: DevicePtr,
        gumbel_ptrs: Option<Dspark16GumbelPtrs>,
        stream: u64,
    ) -> Result<()> {
        let ds = self
            .dspark16
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("dspark16_run_head called without Dspark16Head"))?;
        let is_subrange = j_start != 0 || j_end != gamma_eff;
        ensure!(
            j_start < j_end && j_end <= gamma_eff,
            "ALDRISE Q4-DSpark-16 invalid slot range [{j_start}..{j_end}) for gamma={gamma_eff}"
        );
        ensure!(
            !is_subrange || batch_size == 1,
            "ALDRISE Q4-DSpark-16 subrange head requires batch_size=1; got {batch_size}"
        );
        let k_cnt = j_end - j_start;
        let m = batch_size * k_cnt;
        let total_m = batch_size * gamma_eff;
        ensure!(
            batch_size > 0
                && batch_size <= DFLASH_BATCH_MAX_SEQS
                && gamma_eff > 0
                && total_m <= ds.max_out_rows,
            "ALDRISE Q4-DSpark-16 head row count M={total_m} (B={batch_size}, gamma={gamma_eff}) \
             exceeds max_out_rows={}",
            ds.max_out_rows
        );

        let v_sub = ds.draft_vocab_size;
        let h = self.hidden_size;
        let base_logits_dst = ds.base_logits_bf16.offset(j_start * v_sub * 2);
        let d_hp_dst = ds.d_hp.offset(j_start * DSPARK16_RANK * size_of::<f32>());

        // 1. 32K sub-vocabulary LM-head projection for the active `[j_start..j_end)` rows.
        if let Some(nvfp4) = ds.lm_head_nvfp4.as_ref() {
            if m <= 16
                && crate::layers::dense_ffn::try_coalesced_nvfp4_sm120_small_m(
                    gpu,
                    norm_noise,
                    nvfp4,
                    base_logits_dst,
                    m as u32,
                    v_sub as u32,
                    h as u32,
                    16,
                    stream,
                )?
            {
                // Completed via Blackwell coalesced small-M NVFP4 Tensor Core kernel.
            } else {
                self.nvfp4_project_coalesced_or_gemm(
                    gpu,
                    norm_noise,
                    nvfp4,
                    base_logits_dst,
                    m as u32,
                    v_sub as u32,
                    h as u32,
                    stream,
                )?;
            }
        } else if let Some(fp8) = ds.lm_head_fp8.as_ref() {
            self.stage_fp8_project(
                gpu,
                norm_noise,
                fp8,
                base_logits_dst,
                m as u32,
                v_sub as u32,
                h as u32,
                stream,
            )?;
        } else {
            self.project_bf16_dense(
                gpu,
                norm_noise,
                &ds.lm_head_bf16,
                base_logits_dst,
                m as u32,
                v_sub as u32,
                h as u32,
                stream,
            )?;
        }

        // 2. Precompute selector hidden projections (`d_hp`) and WideEngram-56
        //    gate queries (`d_q34`, `d_q56`) across the active M output slots.
        let (eng_q_proj, eng_q_proj_56, d_q34, d_q56, d_q34_dst, d_q56_dst) =
            match ds.engram.as_ref() {
                Some(eng) => (
                    eng.q_proj.weight,
                    eng.q_proj_56.weight,
                    ds.d_q34,
                    ds.d_q56,
                    ds.d_q34
                        .offset(j_start * DSPARK16_GATE_DIM * size_of::<f32>()),
                    ds.d_q56
                        .offset(j_start * DSPARK16_GATE_DIM * size_of::<f32>()),
                ),
                None => (
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                ),
            };
        ops::dspark16_prep_slot_projs(
            gpu,
            ds.kernels.prep_slot_projs,
            &ops::Dspark16PrepProjsArgs {
                pred_h: norm_noise,
                sel_hidden_proj: ds.sel_hidden_proj.weight,
                eng_q_proj,
                eng_q_proj_56,
                d_hp: d_hp_dst,
                d_q34: d_q34_dst,
                d_q56: d_q56_dst,
                num_rows: m,
                has_engram: ds.engram.is_some(),
            },
            stream,
        )?;

        let (
            eng_tables,
            eng_k_proj,
            eng_k_proj_56,
            gate_scale,
            gate_bias,
            gate_scale_56,
            gate_bias_56,
            slots_34,
            slots_56,
        ) = match ds.engram.as_ref() {
            Some(eng) => (
                [
                    eng.tables[0].weight,
                    eng.tables[1].weight,
                    eng.tables[2].weight,
                    eng.tables[3].weight,
                    eng.tables[4].weight,
                    eng.tables[5].weight,
                    eng.tables[6].weight,
                    eng.tables[7].weight,
                ],
                eng.k_proj.weight,
                eng.k_proj_56.weight,
                eng.gate_scale,
                eng.gate_bias,
                eng.gate_scale_56,
                eng.gate_bias_56,
                eng.slots_34,
                eng.slots_56,
            ),
            None => (
                [DevicePtr::NULL; 8],
                DevicePtr::NULL,
                DevicePtr::NULL,
                1.0,
                0.0,
                1.0,
                0.0,
                1,
                1,
            ),
        };

        let (g_seeds, g_step0, g_temps, g_top_ks, g_top_ps, g_min_ps) = match gumbel_ptrs {
            Some(g) => (g.seeds, g.step0_pos, g.temps, g.top_ks, g.top_ps, g.min_ps),
            None => (
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
            ),
        };

        // 3. Autoregressive left-to-right walk over `[j_start..j_end)`.
        for j in j_start..j_end {
            ops::dspark16_engram56_markov_vec_batched(
                gpu,
                ds.kernels.engram56_markov_vec_batched,
                &ops::Dspark16EngramMarkovArgs {
                    d_hp: ds.d_hp,
                    d_q34,
                    d_q56,
                    sel_pred_cb: ds.sel_pred_cb.weight,
                    eng_tables,
                    eng_k_proj,
                    eng_k_proj_56,
                    gate_scale,
                    gate_bias,
                    gate_scale_56,
                    gate_bias_56,
                    slots_34,
                    slots_56,
                    vocab_full: ds.full_vocab_size,
                    d_hist_init: ds.d_hist_init,
                    d_hist_cur: ds.d_hist_cur,
                    d_ei8: ds.d_ei8,
                    d_esc: ds.d_esc,
                    batch_size,
                    slot_j: j,
                    k_per_seq: gamma_eff,
                },
                stream,
            )?;

            let dp4a_args = ops::Dspark16Dp4aScoreArgs {
                base_bf16: ds.base_logits_bf16,
                sel_succ_i8: ds.sel_succ_i8,
                sel_succ_sc: ds.sel_succ_sc,
                d_ei8: ds.d_ei8,
                d_esc: ds.d_esc,
                d_temps: g_temps,
                d_blk_ids: ds.d_blk_ids,
                d_blk_vals: ds.d_blk_vals,
                d_blk_max: ds.d_blk_max,
                d_blk_sum: ds.d_blk_sum,
                batch_size,
                slot_j: j,
                k_per_seq: gamma_eff,
                vocab_sub: v_sub,
            };
            if (2..=8).contains(&batch_size) {
                ops::dspark16_dp4a_score_topk_multi_b(
                    gpu,
                    ds.kernels.dp4a_score_topk_multi_b,
                    &dp4a_args,
                    stream,
                )?;
            } else {
                ops::dspark16_dp4a_score_topk_batched(
                    gpu,
                    ds.kernels.dp4a_score_topk_batched,
                    &dp4a_args,
                    stream,
                )?;
            }

            ops::dspark16_topk_reduce_batched(
                gpu,
                ds.kernels.topk_reduce_batched,
                &ops::Dspark16TopkReduceArgs {
                    d_blk_ids: ds.d_blk_ids,
                    d_blk_vals: ds.d_blk_vals,
                    d_blk_max: ds.d_blk_max,
                    d_blk_sum: ds.d_blk_sum,
                    d_sub_ids: ds.sub_ids,
                    d_hist_cur: ds.d_hist_cur,
                    out_tokens: out_tokens_dev,
                    out_probs: out_probs_dev,
                    d_seeds: g_seeds,
                    d_step0_pos: g_step0,
                    d_temps: g_temps,
                    d_top_ks: g_top_ks,
                    d_top_ps: g_top_ps,
                    d_min_ps: g_min_ps,
                    batch_size,
                    slot_j: j,
                    k_per_seq: gamma_eff,
                    n_blks: ds.n_blks,
                },
                stream,
            )?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{EngramHashes8, build_dspark16_hist5, compute_engram_hashes_56};
    use crate::weight_loader::dflash_loader::parse_dflash_config;
    use crate::weight_loader::drafter_matches_profile;

    #[test]
    fn compute_engram_hashes_56_matches_aldrise_cpp_header_bit_for_bit() {
        // Golden outputs verified directly against `q4_dspark16::compute_engram_hashes_56`
        // in `q4_dspark16_loader.h` for slots_34 = slots_56 = 524288.
        let h_zero = compute_engram_hashes_56(0, 0, 0, 0, 0, 524_288, 524_288);
        assert_eq!(
            h_zero,
            EngramHashes8 {
                h3a: 246_313,
                h3b: 205_278,
                h4a: 249_469,
                h4b: 256_916,
                h5a: 502_574,
                h5b: 46_537,
                h6a: 319_086,
                h6b: 119_647,
            }
        );

        let h_sample =
            compute_engram_hashes_56(151_644, 872, 198, 248_077, 12_345, 524_288, 524_288);
        assert_eq!(
            h_sample,
            EngramHashes8 {
                h3a: 190_401,
                h3b: 51_471,
                h4a: 401_188,
                h4b: 77_230,
                h5a: 319_189,
                h5b: 447_128,
                h6a: 16_986,
                h6b: 463_893,
            }
        );

        // Verify 18-bit token masking (`& 0x3FFFF`): 262144 + 7 aliases cleanly with 7.
        let h_masked =
            compute_engram_hashes_56(248_319, 248_077, 262_144 + 7, 1, 0, 524_288, 524_288);
        let h_alias = compute_engram_hashes_56(248_319, 248_077, 7, 1, 0, 524_288, 524_288);
        assert_eq!(h_masked, h_alias);
        assert_eq!(
            h_masked,
            EngramHashes8 {
                h3a: 275_896,
                h3b: 385_312,
                h4a: 304_718,
                h4b: 146_923,
                h5a: 236_090,
                h5b: 20_159,
                h6a: 251_912,
                h6b: 314_435,
            }
        );
    }

    #[test]
    fn build_dspark16_hist5_tracks_verify_accepts_and_fallbacks() {
        // Zero-accept verify: committed = [10, 20, 30, 40, root=50], next anchor = 60.
        let h0 = build_dspark16_hist5(&[10, 20, 30, 40], 10, &[50, 51, 52], 0, &[], &[], 60);
        assert_eq!(h0, [20, 30, 40, 50, 60]);

        // 2-draft flat accept: committed = [..., 40, 50, 51, 52], next anchor = 99.
        let h2 = build_dspark16_hist5(&[10, 20, 30, 40], 10, &[50, 51, 52, 53], 2, &[], &[], 99);
        assert_eq!(h2, [40, 50, 51, 52, 99]);

        // Short prompt (<4 pre-verify tokens) left-pads with zeros.
        let h_short = build_dspark16_hist5(&[0, 0, 0, 7], 1, &[8, 9], 0, &[], &[], 11);
        assert_eq!(h_short, [0, 0, 7, 8, 11]);

        // Pre-verify step falls back to `pld_tokens` (stripping trailing anchor if present).
        let h_pld = build_dspark16_hist5(&[0; 4], 0, &[], 0, &[], &[1, 2, 3, 4, 5, 6], 6);
        assert_eq!(h_pld, [2, 3, 4, 5, 6]);

        // Tree-fork sparse accept uses `last_accepted_compact` indices.
        let h_tree =
            build_dspark16_hist5(&[1, 2, 3, 4], 4, &[10, 11, 12, 13, 14], 2, &[1, 4], &[], 99);
        assert_eq!(h_tree, [4, 10, 11, 14, 99]);
    }

    #[test]
    fn aldrise_q4_dspark16_config_parses_and_matches_model_toml_profile() {
        let json = r#"{
            "architectures": ["AldriseQ4DSpark16Model"],
            "model_type": "aldrise_q4_dspark16",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "vocab_size": 248320,
            "draft_vocab_size": 32768,
            "block_size": 16,
            "is_causal": true,
            "use_conv": true,
            "sliding_window": 2048,
            "cond_mode": "tap5_hc4",
            "target_capture_layer_ids": [20, 24, 28, 32, 36],
            "has_fc_hc4": true,
            "mask_token_id": 248077,
            "selector_rank": 256,
            "engram_slots": 524288,
            "engram_slots_56": 524288,
            "engram_gate_dim": 64
        }"#;
        let cfg = parse_dflash_config(json).expect("parse Q4-DSpark-16 config.json");
        assert!(cfg.is_aldrise_q4_dspark16());
        assert_eq!(cfg.resolved_block_size(), 16);
        assert_eq!(cfg.resolve_draft_count(None).expect("default gamma"), 15);
        assert_eq!(cfg.resolve_draft_count(Some(15)).expect("gamma 15"), 15);
        let sub = cfg.dflash_config.as_ref().expect("dflash_config");
        assert_eq!(sub.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(sub.mask_token_id, 248_077);
        assert_eq!(sub.conv_kernel_size, 2);
        assert_eq!(sub.conv_group_size, 16);
        assert_eq!(sub.selector_rank, 256);

        let profile = atlas_kernels::drafter_profiles_for("qwen4-35b-a3b")
            .find(|p| p.name == "aldrise-q4-dspark16")
            .expect("aldrise-q4-dspark16 profile in MODEL.toml");
        assert!(
            drafter_matches_profile(&cfg, profile),
            "parsed Q4-DSpark-16 config must match qwen4-35b-a3b/aldrise-q4-dspark16 profile"
        );
        assert_eq!(profile.verify_k, Some((2, 16)));
        assert_eq!(
            profile.capture_mode,
            atlas_kernels::DrafterCaptureMode::Qwen4LayerAttnHc
        );
    }
}
