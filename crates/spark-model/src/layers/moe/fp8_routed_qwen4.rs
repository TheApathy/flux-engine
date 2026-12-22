// SPDX-License-Identifier: AGPL-3.0-only

//! Native 8-bit FP8 routed MoE dispatch helpers for Qwen4-style checkpoints where
//! routed experts (`experts.{e}.{gate,up,down}_proj`) are FP8E4M3 block-scaled
//! while the shared expert, router, attention, and GDN remain BF16/NVFP4.
//!
//! Activated by `ATLAS_QWEN4_NATIVE_FP8_MOE=1` (opt-in; default preserves existing
//! NVFP4 / QTIP / FQ4 paths with zero overhead).

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::DevicePtr;

use super::{MoeLayer, ops};
use crate::layer::ForwardContext;
use crate::weight_map::Fp8Weight;

/// Environment opt-in enabling native 8-bit FP8 routed MoE experts on Qwen4 FP8 checkpoints.
pub(crate) const QWEN4_NATIVE_FP8_MOE_ENV: &str = "ATLAS_QWEN4_NATIVE_FP8_MOE";

/// Returns `true` when `ATLAS_QWEN4_NATIVE_FP8_MOE` is set to `1`/`true`/`on`.
#[must_use]
pub(crate) fn qwen4_native_fp8_moe_enabled() -> bool {
    std::env::var(QWEN4_NATIVE_FP8_MOE_ENV)
        .ok()
        .map(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

/// Sentinel null `Fp8Weight` accepted by `moe_shared_expert_fused_fp8*.cu` to skip
/// the fused FP8 shared expert when the shared expert lives in BF16/NVFP4 instead.
pub(super) const NULL_FP8_WEIGHT: Fp8Weight = Fp8Weight {
    weight: DevicePtr::NULL,
    row_scale: DevicePtr::NULL,
    n: 0,
    k: 0,
};

impl MoeLayer {
    /// Returns `true` when native 8-bit FP8 routed expert pointer tables are loaded.
    #[inline]
    #[must_use]
    pub(crate) fn has_fp8_routed(&self) -> bool {
        self.fp8_gate_weight_ptrs.is_some()
            && self.fp8_up_weight_ptrs.is_some()
            && self.fp8_down_weight_ptrs.is_some()
    }

    /// Executes the non-FP8 shared expert (BF16 or NVFP4) for `rows` tokens into
    /// `shared_down_out` when `self.fp8_shared_expert.is_none()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_non_fp8_shared_expert(
        &self,
        input: DevicePtr,
        shared_gate_out: DevicePtr,
        shared_up_out: DevicePtr,
        shared_down_out: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let shared_inter = ctx.config.shared_expert_intermediate_size;
        if shared_inter == 0 {
            return Ok(());
        }
        let h = ctx.config.hidden_size;
        let n = rows as u32;
        if let Some(ref sbf16) = self.weights.shared_bf16 {
            return self.shared_verify_rows_bf16(
                sbf16,
                ctx,
                input,
                shared_gate_out,
                shared_up_out,
                shared_down_out,
                n,
                h as u32,
                shared_inter as u32,
                stream,
            );
        }
        if let (Some(sg_t), Some(su_t), Some(sd_t)) = (
            self.shared_gate_t.as_ref(),
            self.shared_up_t.as_ref(),
            self.shared_down_t.as_ref(),
        ) {
            if (2..=256).contains(&rows)
                && input.0.is_multiple_of(16)
                && shared_gate_out.0.is_multiple_of(16)
                && shared_down_out.0.is_multiple_of(16)
                && crate::layers::qwen4_fast_proj::shared_expert_nvfp4_t_fast_v2_available(
                    ctx.gpu, rows,
                )
                && crate::layers::qwen4_fast_proj::try_shared_expert_nvfp4_t_fast_v2(
                    ctx.gpu,
                    input,
                    sg_t,
                    su_t,
                    sd_t,
                    shared_gate_out,
                    shared_down_out,
                    rows,
                    shared_inter,
                    h,
                    stream,
                )?
            {
                return Ok(());
            }
            if rows == 1 && !self.weights.shared_expert.gate_proj.is_null() {
                let sh = &self.weights.shared_expert;
                ops::w4a16_gemv(
                    ctx.gpu,
                    self.w4a16_gemv,
                    input,
                    &sh.gate_proj,
                    shared_gate_out,
                    shared_inter as u32,
                    h as u32,
                    stream,
                )?;
                ops::w4a16_gemv(
                    ctx.gpu,
                    self.w4a16_gemv,
                    input,
                    &sh.up_proj,
                    shared_up_out,
                    shared_inter as u32,
                    h as u32,
                    stream,
                )?;
                ops::silu_mul(
                    ctx.gpu,
                    self.moe_act_mul,
                    shared_gate_out,
                    shared_up_out,
                    shared_gate_out,
                    shared_inter as u32,
                    stream,
                )?;
                ops::w4a16_gemv(
                    ctx.gpu,
                    self.w4a16_gemv,
                    shared_gate_out,
                    &sh.down_proj,
                    shared_down_out,
                    h as u32,
                    shared_inter as u32,
                    stream,
                )?;
                return Ok(());
            }
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                input,
                sg_t,
                shared_gate_out,
                n,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                input,
                su_t,
                shared_up_out,
                n,
                shared_inter as u32,
                h as u32,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.moe_act_mul,
                shared_gate_out,
                shared_up_out,
                shared_gate_out,
                n * shared_inter as u32,
                stream,
            )?;
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t,
                shared_gate_out,
                sd_t,
                shared_down_out,
                n,
                h as u32,
                shared_inter as u32,
                stream,
            )?;
            return Ok(());
        }
        let sh = &self.weights.shared_expert;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            input,
            &sh.gate_proj,
            shared_gate_out,
            n,
            shared_inter as u32,
            h as u32,
            stream,
        )?;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            input,
            &sh.up_proj,
            shared_up_out,
            n,
            shared_inter as u32,
            h as u32,
            stream,
        )?;
        ops::silu_mul(
            ctx.gpu,
            self.moe_act_mul,
            shared_gate_out,
            shared_up_out,
            shared_gate_out,
            n * shared_inter as u32,
            stream,
        )?;
        ops::w4a16_gemm(
            ctx.gpu,
            self.w4a16_gemm,
            shared_gate_out,
            &sh.down_proj,
            shared_down_out,
            n,
            h as u32,
            shared_inter as u32,
            stream,
        )
    }

    /// Multi-row (`rows = 1..=256`) native 8-bit FP8 routed + BF16/NVFP4/FP8 shared MoE
    /// dispatch for DSpark16/DFlash2/MTP verify and `C=8` batched decode.
    ///
    /// Tiles routed FP8 compute with `fp8_batch3` / `fp8_batch2` / `fp8_batch1` (0-ULP
    /// parity with `M=1` FP8 decode, zero host sync, 100% CUDA-graph-capturable), then
    /// runs the shared expert and blends via `moe_weighted_sum_blend_batch3`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_fp8_routed_and_shared(
        &self,
        input: DevicePtr,
        indices_dev: DevicePtr,
        weights_dev: DevicePtr,
        shared_gate_out: DevicePtr,
        shared_up_out: DevicePtr,
        shared_down_out: DevicePtr,
        output: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let (Some(gp), Some(up), Some(dp)) = (
            &self.fp8_gate_weight_ptrs,
            &self.fp8_up_weight_ptrs,
            &self.fp8_down_weight_ptrs,
        ) else {
            anyhow::bail!("forward_fp8_routed_and_shared called without FP8 expert tables");
        };
        let h = ctx.config.hidden_size;
        let inter = ctx.config.moe_intermediate_size;
        let top_k = ctx.config.num_experts_per_tok;
        let h_u = h as u32;
        let inter_u = inter as u32;
        let top_k_u = top_k as u32;
        let expert_gate_out = ctx.buffers.expert_gate_out();
        let expert_up_out = ctx.buffers.expert_up_out();
        let expert_down_out = ctx.buffers.expert_down_out();
        let sh_gate = self
            .fp8_shared_expert
            .as_ref()
            .map_or(&NULL_FP8_WEIGHT, |s| &s.gate_proj);
        let sh_up = self
            .fp8_shared_expert
            .as_ref()
            .map_or(&NULL_FP8_WEIGHT, |s| &s.up_proj);
        let sh_down = self
            .fp8_shared_expert
            .as_ref()
            .map_or(&NULL_FP8_WEIGHT, |s| &s.down_proj);

        let mut off = 0usize;
        while off < rows {
            let rem = rows - off;
            let chunk = if rem >= 3 && self.moe_expert_gate_up_shared_fp8_batch3.0 != 0 {
                3
            } else if rem >= 2 && self.moe_expert_gate_up_shared_fp8_batch2.0 != 0 {
                2
            } else {
                1
            };
            let in_p = input.offset(off * h * 2);
            let idx_p = indices_dev.offset(off * top_k * 4);
            let eg_p = expert_gate_out.offset(off * top_k * inter * 2);
            let eu_p = expert_up_out.offset(off * top_k * inter * 2);
            let ed_p = expert_down_out.offset(off * top_k * h * 2);
            let sg_p = shared_gate_out.offset(off * inter * 2);
            let su_p = shared_up_out.offset(off * inter * 2);
            let sd_p = shared_down_out.offset(off * h * 2);
            match chunk {
                3 => {
                    ops::moe_expert_gate_up_shared_fp8_batch3(
                        ctx.gpu,
                        self.moe_expert_gate_up_shared_fp8_batch3,
                        in_p,
                        gp.weight_ptrs,
                        gp.scale_ptrs,
                        eg_p,
                        up.weight_ptrs,
                        up.scale_ptrs,
                        eu_p,
                        idx_p,
                        sh_gate,
                        sg_p,
                        sh_up,
                        su_p,
                        inter_u,
                        h_u,
                        top_k_u,
                        stream,
                    )?;
                    ops::moe_expert_silu_down_shared_fp8_batch3(
                        ctx.gpu,
                        self.moe_expert_silu_down_shared_fp8_batch3,
                        eg_p,
                        eu_p,
                        dp.weight_ptrs,
                        dp.scale_ptrs,
                        ed_p,
                        idx_p,
                        sg_p,
                        su_p,
                        sh_down,
                        sd_p,
                        h_u,
                        inter_u,
                        top_k_u,
                        stream,
                    )?;
                }
                2 => {
                    ops::moe_expert_gate_up_shared_fp8_batch2(
                        ctx.gpu,
                        self.moe_expert_gate_up_shared_fp8_batch2,
                        in_p,
                        gp.weight_ptrs,
                        gp.scale_ptrs,
                        eg_p,
                        up.weight_ptrs,
                        up.scale_ptrs,
                        eu_p,
                        idx_p,
                        sh_gate,
                        sg_p,
                        sh_up,
                        su_p,
                        inter_u,
                        h_u,
                        top_k_u,
                        stream,
                    )?;
                    ops::moe_expert_silu_down_shared_fp8_batch2(
                        ctx.gpu,
                        self.moe_expert_silu_down_shared_fp8_batch2,
                        eg_p,
                        eu_p,
                        dp.weight_ptrs,
                        dp.scale_ptrs,
                        ed_p,
                        idx_p,
                        sg_p,
                        su_p,
                        sh_down,
                        sd_p,
                        h_u,
                        inter_u,
                        top_k_u,
                        stream,
                    )?;
                }
                _ => {
                    ops::moe_expert_gate_up_shared_fp8(
                        ctx.gpu,
                        self.moe_expert_gate_up_shared_fp8,
                        in_p,
                        gp.weight_ptrs,
                        gp.scale_ptrs,
                        eg_p,
                        up.weight_ptrs,
                        up.scale_ptrs,
                        eu_p,
                        idx_p,
                        sh_gate,
                        sg_p,
                        sh_up,
                        su_p,
                        inter_u,
                        h_u,
                        top_k_u,
                        stream,
                    )?;
                    ops::moe_expert_silu_down_shared_fp8(
                        ctx.gpu,
                        self.moe_expert_silu_down_shared_fp8,
                        eg_p,
                        eu_p,
                        dp.weight_ptrs,
                        dp.scale_ptrs,
                        ed_p,
                        idx_p,
                        sg_p,
                        su_p,
                        sh_down,
                        sd_p,
                        h_u,
                        inter_u,
                        top_k_u,
                        stream,
                    )?;
                }
            }
            off += chunk;
        }

        let has_shared = ctx.config.shared_expert_intermediate_size > 0;
        if self.fp8_shared_expert.is_none() && has_shared {
            self.run_non_fp8_shared_expert(
                input,
                shared_gate_out,
                shared_up_out,
                shared_down_out,
                rows,
                ctx,
                stream,
            )?;
        }

        let is_ep = ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        if is_ep {
            let (ep_start, ep_end) = ctx.config.local_expert_range();
            super::qwen4_compact_ops::launch_ep_mask_remote_weights(
                ctx.gpu,
                indices_dev,
                weights_dev,
                ep_start,
                ep_end,
                (rows * top_k) as u32,
                stream,
            )?;
            ops::moe_weighted_sum_blend_batch3(
                ctx.gpu,
                self.moe_weighted_sum_blend_batch3,
                output,
                expert_down_out,
                weights_dev,
                DevicePtr::NULL,
                input,
                DevicePtr::NULL,
                h_u,
                top_k_u,
                h_u,
                rows as u32,
                stream,
            )?;
            if let Some(comm) = ctx.comm {
                if ctx.graph_capture {
                    comm.all_reduce(output.0, rows * h * 2)?;
                } else {
                    comm.all_reduce_async(output.0, rows * h * 2, stream)?;
                }
            }
            if has_shared {
                ops::moe_batched_blend(
                    ctx.gpu,
                    self.moe_batched_blend,
                    output,
                    shared_down_out,
                    input,
                    self.weights.shared_expert_gate.weight,
                    h_u,
                    rows as u32,
                    stream,
                )?;
            }
        } else {
            ops::moe_weighted_sum_blend_batch3(
                ctx.gpu,
                self.moe_weighted_sum_blend_batch3,
                output,
                expert_down_out,
                weights_dev,
                if has_shared {
                    shared_down_out
                } else {
                    DevicePtr::NULL
                },
                input,
                if has_shared {
                    self.weights.shared_expert_gate.weight
                } else {
                    DevicePtr::NULL
                },
                h_u,
                top_k_u,
                h_u,
                rows as u32,
                stream,
            )?;
        }
        Ok(())
    }

    /// Maximum prefill rows handled in one shot before `expert_down_out` (`[rows * top_k, H]`)
    /// would overflow the shared serving arena (e.g. `16K` wide prefill chunks).
    #[must_use]
    pub(super) fn fp8_prefill_single_shot_cap(&self, ctx: &ForwardContext) -> usize {
        let top_k = ctx.config.num_experts_per_tok.max(1);
        let h = ctx.config.hidden_size.max(1);
        let inter = ctx.config.moe_intermediate_size.max(1);
        let sizes = ctx.buffers.sizes();
        let cap_down = sizes.expert_down_out / (top_k * h * 2);
        let cap_gate = sizes.expert_gate_out / (top_k * inter * 2);
        let cap_up = sizes.expert_up_out / (top_k * inter * 2);
        cap_down.min(cap_gate).min(cap_up).max(1)
    }

    /// Routed native 8-bit FP8 grouped-GEMM prefill (`W13` gate/up → `silu_mul` → `W2` down
    /// into `ctx.buffers.expert_down_out()` in BF16) integrated with Qwen4's prefill pipeline.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_fp8_prefill_routed(
        &self,
        expert_input: DevicePtr,
        expert_offsets: DevicePtr,
        sorted_token_ids: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let (Some(gp), Some(up), Some(dp)) = (
            &self.fp8_gate_weight_ptrs,
            &self.fp8_up_weight_ptrs,
            &self.fp8_down_weight_ptrs,
        ) else {
            anyhow::bail!("forward_fp8_prefill_routed called without FP8 expert tables");
        };
        let fp8_grouped_k = self.fp8_grouped_kernel();
        ensure!(
            fp8_grouped_k.0 != 0,
            "FP8 grouped GEMM kernel not loaded for Qwen4 FP8 prefill"
        );
        let h = ctx.config.hidden_size;
        let inter = ctx.config.moe_intermediate_size;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok;
        let total_expanded = rows
            .checked_mul(top_k)
            .context("FP8 prefill total_expanded overflow")?;
        let te_u = total_expanded as u32;
        let max_m_tiles = te_u.div_ceil(64).max(1);

        let expert_gate_out = ctx.buffers.expert_gate_out();
        let expert_up_out = ctx.buffers.expert_up_out();
        let expert_down_out = ctx.buffers.expert_down_out();
        let b_sizes = ctx.buffers.sizes();
        let inter_bytes = total_expanded * inter * 2;
        let down_bytes = total_expanded * h * 2;
        ensure!(
            inter_bytes <= b_sizes.expert_gate_out
                && inter_bytes <= b_sizes.expert_up_out
                && down_bytes <= b_sizes.expert_down_out,
            "FP8 prefill arena too small for rows={rows} picks={total_expanded}: \
             need ({inter_bytes}, {inter_bytes}, {down_bytes}), have ({}, {}, {})",
            b_sizes.expert_gate_out,
            b_sizes.expert_up_out,
            b_sizes.expert_down_out,
        );

        ctx.gpu
            .memset_async(expert_gate_out, 0, inter_bytes, stream)?;
        ctx.gpu
            .memset_async(expert_up_out, 0, inter_bytes, stream)?;
        ctx.gpu
            .memset_async(expert_down_out, 0, down_bytes, stream)?;

        ops::moe_fp8_grouped_gemm(
            ctx.gpu,
            fp8_grouped_k,
            expert_input,
            gp.weight_ptrs,
            gp.scale_ptrs,
            expert_gate_out,
            expert_offsets,
            sorted_token_ids,
            num_experts,
            inter as u32,
            h as u32,
            max_m_tiles,
            stream,
        )?;
        ops::moe_fp8_grouped_gemm(
            ctx.gpu,
            fp8_grouped_k,
            expert_input,
            up.weight_ptrs,
            up.scale_ptrs,
            expert_up_out,
            expert_offsets,
            sorted_token_ids,
            num_experts,
            inter as u32,
            h as u32,
            max_m_tiles,
            stream,
        )?;
        let inter_u = u32::try_from(inter)
            .map_err(|_| anyhow::anyhow!("Qwen4 FP8 MoE inter={inter} exceeds u32"))?;
        let silu_elems = te_u.checked_mul(inter_u).ok_or_else(|| {
            anyhow::anyhow!("Qwen4 FP8 MoE silu_mul element count overflow ({te_u} * {inter_u})")
        })?;
        ops::silu_mul(
            ctx.gpu,
            self.moe_act_mul,
            expert_gate_out,
            expert_up_out,
            expert_gate_out,
            silu_elems,
            stream,
        )?;
        ops::moe_fp8_grouped_gemm(
            ctx.gpu,
            fp8_grouped_k,
            expert_gate_out,
            dp.weight_ptrs,
            dp.scale_ptrs,
            expert_down_out,
            expert_offsets,
            DevicePtr::NULL,
            num_experts,
            h as u32,
            inter as u32,
            max_m_tiles,
            stream,
        )
    }

    /// Chunked native 8-bit FP8 routed prefill for large chunks (`num_tokens > single_shot_cap`,
    /// e.g. `16K`) so `expert_down_out` never overflows; writes reduced routed output into `output`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_fp8_prefill_chunked(
        &self,
        input: DevicePtr,
        indices_dev: DevicePtr,
        weights_dev: DevicePtr,
        output: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let cap = self.fp8_prefill_single_shot_cap(ctx);
        let h = ctx.config.hidden_size;
        let top_k = ctx.config.num_experts_per_tok;
        let ne = ctx.config.num_experts;
        let gate_logits = ctx.buffers.gate_logits();
        let expert_down_out = ctx.buffers.expert_down_out();
        let mut off = 0usize;
        while off < num_tokens {
            let chunk = (num_tokens - off).min(cap);
            let te = chunk * top_k;
            let sorted_token_ids = gate_logits;
            let sorted_expert_ids = gate_logits.offset(te * 4);
            let expert_offsets = gate_logits.offset(te * 4 * 2);
            let token_to_perm = gate_logits.offset(te * 4 * 2 + (ne + 1) * 4);
            let in_p = input.offset(off * h * 2);
            let idx_p = indices_dev.offset(off * top_k * 4);
            let wt_p = weights_dev.offset(off * top_k * 4);
            let out_p = output.offset(off * h * 2);
            ops::moe_sort_by_expert(
                ctx.gpu,
                self.moe_sort_by_expert,
                idx_p,
                sorted_token_ids,
                sorted_expert_ids,
                expert_offsets,
                token_to_perm,
                te as u32,
                ne as u32,
                top_k as u32,
                stream,
            )?;
            self.forward_fp8_prefill_routed(
                in_p,
                expert_offsets,
                sorted_token_ids,
                chunk,
                ctx,
                stream,
            )?;
            ops::moe_unpermute_reduce_indexed(
                ctx.gpu,
                self.moe_unpermute_reduce,
                expert_down_out,
                out_p,
                token_to_perm,
                wt_p,
                h as u32,
                chunk as u32,
                top_k as u32,
                stream,
            )?;
            off += chunk;
        }
        Ok(())
    }
}
