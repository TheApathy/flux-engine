// SPDX-License-Identifier: AGPL-3.0-only

//! MoeLayer::forward_batched.

use super::*;

impl MoeLayer {
    /// Batched forward: GEMM gate for N tokens, per-token expert dispatch.
    ///
    /// Gate projection reads weights once for N tokens (GEMM M=N).
    /// Expert dispatch remains per-token (data-dependent routing).
    pub fn forward_batched(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.has_fq4_routed() || self.qtip_routed_for_active_view().is_some() {
            return self.forward_prefill(input, num_tokens, ctx, stream);
        }
        anyhow::ensure!(
            self.routed_scale_layout == RoutedScaleLayout::FlatE4m3,
            "unported MoE path requires FlatE4m3; set ATLAS_MOE_SCALE_TS4E=0"
        );
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.moe_intermediate_size as u32;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok as u32;
        let bf16 = 2usize;
        let n = num_tokens as u32;

        // Gemma-4 router pre-norm (no-op for other models).
        let router_in = self.router_input(input, n, h, ctx, stream)?;
        // Gate GEMM: [N, H] × [H, num_experts] → [N, num_experts]
        let gate_logits = ctx.buffers.gate_logits(); // [N, 512] BF16
        if let Some(ref nvfp4) = self.gate_nvfp4 {
            ops::w4a16_gemm(
                ctx.gpu,
                self.w4a16_gemm,
                router_in,
                nvfp4,
                gate_logits,
                n,
                num_experts,
                h,
                stream,
            )?;
        } else {
            anyhow::ensure!(
                !self.weights.gate.weight.is_null(),
                "MoE BF16 router was released (ATLAS_QWEN4_DENSE_DEDUP); this route needs the NVFP4 router"
            );
            ops::dense_gemm(
                ctx.gpu,
                self.dense_gemm,
                router_in,
                &self.weights.gate,
                gate_logits,
                n,
                num_experts,
                h,
                stream,
            )?;
        }

        // Per-token: topK routing + expert dispatch + weighted sum
        let h_usize = h as usize;
        let expert_gate_out = ctx.buffers.expert_gate_out();
        let expert_up_out = ctx.buffers.expert_up_out();
        let expert_down_out = ctx.buffers.expert_down_out();
        // ⚠ `logits` buffer is aliased as shared-gate scratch (see `moe/forward.rs`).
        // Concurrent callers using `buffers.logits()` during the forward loop MUST
        // offset past `shared_expert_intermediate_size * 2` bytes.
        let shared_gate_scratch = ctx.buffers.logits();
        let shared_up_scratch = ctx.buffers.ssm_qkvz();

        for t in 0..num_tokens {
            let input_t = input.offset(t * h_usize * bf16);
            let gate_t = gate_logits.offset(t * num_experts as usize * bf16);
            let output_t = ctx.buffers.moe_output().offset(t * h_usize * bf16);

            let scratch = ctx.buffers.scratch();
            let indices_dev = scratch;
            let weights_dev = scratch.offset(top_k as usize * 4);

            if let Some(bias) = self.correction_bias_dev {
                ops::moe_topk_sigmoid(
                    ctx.gpu,
                    self.moe_topk_sigmoid_k,
                    gate_t,
                    bias,
                    indices_dev,
                    weights_dev,
                    num_experts,
                    top_k,
                    ctx.config.norm_topk_prob,
                    1.0,
                    stream,
                )?;
            } else {
                ops::moe_topk_softmax(
                    ctx.gpu,
                    self.moe_topk,
                    gate_t,
                    indices_dev,
                    weights_dev,
                    num_experts,
                    top_k,
                    ctx.config.norm_topk_prob,
                    stream,
                )?;
            }

            // Apply optional pre-expert norm (Gemma-4 26B) per token into scratch
            // so `input_t` remains preserved for the shared-expert gate.
            let expert_input_t = if let Some(ref norm_w) = self.pre_expert_norm {
                let normed = ctx.buffers.ssm_deinterleaved();
                let eps = ctx.config.rms_norm_eps as f32;
                ops::rms_norm(
                    ctx.gpu,
                    self.pre_expert_norm_k,
                    input_t,
                    norm_w,
                    normed,
                    1,
                    h,
                    eps,
                    stream,
                )?;
                normed
            } else {
                input_t
            };

            let shared_out = ctx.buffers.attn_output();
            if let (Some(gp), Some(up), Some(dp)) = (
                &self.fp8_gate_weight_ptrs,
                &self.fp8_up_weight_ptrs,
                &self.fp8_down_weight_ptrs,
            ) {
                let sh_gate = self
                    .fp8_shared_expert
                    .as_ref()
                    .map_or(&super::fp8_routed_qwen4::NULL_FP8_WEIGHT, |s| &s.gate_proj);
                let sh_up = self
                    .fp8_shared_expert
                    .as_ref()
                    .map_or(&super::fp8_routed_qwen4::NULL_FP8_WEIGHT, |s| &s.up_proj);
                let sh_down = self
                    .fp8_shared_expert
                    .as_ref()
                    .map_or(&super::fp8_routed_qwen4::NULL_FP8_WEIGHT, |s| &s.down_proj);
                // FP8 path for batched decode
                ops::moe_expert_gate_up_shared_fp8(
                    ctx.gpu,
                    self.moe_expert_gate_up_shared_fp8,
                    expert_input_t,
                    gp.weight_ptrs,
                    gp.scale_ptrs,
                    expert_gate_out,
                    up.weight_ptrs,
                    up.scale_ptrs,
                    expert_up_out,
                    indices_dev,
                    sh_gate,
                    shared_gate_scratch,
                    sh_up,
                    shared_up_scratch,
                    inter,
                    h,
                    top_k,
                    stream,
                )?;
                ops::moe_expert_silu_down_shared_fp8(
                    ctx.gpu,
                    self.moe_expert_silu_down_shared_fp8,
                    expert_gate_out,
                    expert_up_out,
                    dp.weight_ptrs,
                    dp.scale_ptrs,
                    expert_down_out,
                    indices_dev,
                    shared_gate_scratch,
                    shared_up_scratch,
                    sh_down,
                    shared_out,
                    h,
                    inter,
                    top_k,
                    stream,
                )?;
                if self.fp8_shared_expert.is_none() {
                    self.run_non_fp8_shared_expert(
                        expert_input_t,
                        shared_gate_scratch,
                        shared_up_scratch,
                        shared_out,
                        1,
                        ctx,
                        stream,
                    )?;
                }
            } else if self.use_t_layout_for_prefill() {
                // Phase 8a unified-layout NVFP4 batched prefill — transposed
                // kernels coalesce well at large N. Hybrid mode lands here too.
                let gate_t = self
                    .gate_ptrs_t
                    .as_ref()
                    .expect("gate_ptrs_t under unified_t");
                let up_t = self.up_ptrs_t.as_ref().expect("up_ptrs_t under unified_t");
                let down_t = self
                    .down_ptrs_t
                    .as_ref()
                    .expect("down_ptrs_t under unified_t");
                let null_qw = QuantizedWeight::null();
                let sh_gate_t = self.shared_gate_t.as_ref().unwrap_or(&null_qw);
                let sh_up_t = self.shared_up_t.as_ref().unwrap_or(&null_qw);
                let sh_down_t = self.shared_down_t.as_ref().unwrap_or(&null_qw);
                ops::moe_expert_gate_up_shared_t(
                    ctx.gpu,
                    self.moe_expert_gate_up_shared_t_k,
                    expert_input_t,
                    gate_t.packed_ptrs,
                    gate_t.scale_ptrs,
                    gate_t.scale2_vals,
                    expert_gate_out,
                    up_t.packed_ptrs,
                    up_t.scale_ptrs,
                    up_t.scale2_vals,
                    expert_up_out,
                    indices_dev,
                    sh_gate_t,
                    shared_gate_scratch,
                    sh_up_t,
                    shared_up_scratch,
                    inter,
                    h,
                    top_k,
                    stream,
                )?;
                ops::moe_expert_silu_down_shared_t(
                    ctx.gpu,
                    self.moe_expert_silu_down_shared_t_k,
                    expert_gate_out,
                    expert_up_out,
                    down_t.packed_ptrs,
                    down_t.scale_ptrs,
                    down_t.scale2_vals,
                    expert_down_out,
                    indices_dev,
                    shared_gate_scratch,
                    shared_up_scratch,
                    sh_down_t,
                    shared_out,
                    h,
                    inter,
                    top_k,
                    stream,
                )?;
            } else {
                // NVFP4 path
                ops::moe_expert_gate_up_shared(
                    ctx.gpu,
                    self.moe_expert_gate_up_shared,
                    expert_input_t,
                    self.gate_ptrs.packed_ptrs,
                    self.gate_ptrs.scale_ptrs,
                    self.gate_ptrs.scale2_vals,
                    expert_gate_out,
                    self.up_ptrs.packed_ptrs,
                    self.up_ptrs.scale_ptrs,
                    self.up_ptrs.scale2_vals,
                    expert_up_out,
                    indices_dev,
                    &self.weights.shared_expert.gate_proj,
                    shared_gate_scratch,
                    &self.weights.shared_expert.up_proj,
                    shared_up_scratch,
                    inter,
                    h,
                    top_k,
                    stream,
                )?;
                ops::moe_expert_silu_down_shared(
                    ctx.gpu,
                    self.moe_expert_silu_down_shared,
                    expert_gate_out,
                    expert_up_out,
                    self.down_ptrs.packed_ptrs,
                    self.down_ptrs.scale_ptrs,
                    self.down_ptrs.scale2_vals,
                    expert_down_out,
                    indices_dev,
                    shared_gate_scratch,
                    shared_up_scratch,
                    &self.weights.shared_expert.down_proj,
                    shared_out,
                    h,
                    inter,
                    top_k,
                    stream,
                )?;
            }

            let is_ep =
                ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
            let shared_for_blend = if is_ep && !shared_out.is_null() {
                // EP: exclude replicated shared expert before all-reduce so it is not
                // summed `ep_world_size` times; blend it once after all-reduce below.
                let zero_buf = ctx.buffers.expert_gate_out();
                ctx.gpu.memset_async(zero_buf, 0, h_usize * bf16, stream)?;
                zero_buf
            } else {
                shared_out
            };

            ops::moe_weighted_sum_blend(
                ctx.gpu,
                self.moe_weighted_sum_blend,
                output_t,
                expert_down_out,
                weights_dev,
                shared_for_blend,
                input_t,
                self.weights.shared_expert_gate.weight,
                h,
                top_k,
                h,
                stream,
            )?;

            // EP all-reduce per-token partial routed output, then add shared expert once.
            if ctx.config.ep_world_size > 1
                && let Some(comm) = ctx.comm
                && comm.world_size() > 1
            {
                if ctx.graph_capture {
                    comm.all_reduce(output_t.0, h_usize * bf16)?;
                } else {
                    comm.all_reduce_async(output_t.0, h_usize * bf16, stream)?;
                }
                if !shared_out.is_null() {
                    if self.weights.shared_expert_gate.weight.0 == 0 {
                        ops::residual_add(
                            ctx.gpu,
                            self.bf16_residual_add,
                            output_t,
                            shared_out,
                            h,
                            stream,
                        )?;
                    } else {
                        ops::moe_batched_blend(
                            ctx.gpu,
                            self.moe_batched_blend,
                            output_t,
                            shared_out,
                            input_t,
                            self.weights.shared_expert_gate.weight,
                            h,
                            1,
                            stream,
                        )?;
                    }
                }
            }
        }

        Ok(())
    }
}
