// SPDX-License-Identifier: AGPL-3.0-only

//! MoeLayer::forward_k3 (verify K=3).

use super::*;

impl MoeLayer {
    /// Fused K=3 forward: process 3 tokens through MoE in 5 kernel launches.
    ///
    /// Gate GEMV batch3 → batched topK → fused expert gate+up → fused silu+down → fused wsum+blend.
    /// Expert buffers sized for 3*top_k slots. Output at moe_output() [3, H].
    pub fn forward_k3(
        &self,
        input: DevicePtr, // [3, H] BF16 — normed MoE input for 3 tokens
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // Unified layout + ATLAS_MOE_T_LANES: plain decode runs the exact
        // _t_lanes kernels, so K=3 verify must match them row for row; the
        // batch3_t kernels below do not (fn-decode). Route through the exact
        // rows path (per-row router GEMV, batched top-k, _t_lanes_rows, blend).
        if self.t_lanes_rows_route() {
            return self.forward_qwen4_exact(input, 3, ctx, stream);
        }
        anyhow::ensure!(
            self.routed_scale_layout == RoutedScaleLayout::FlatE4m3,
            "unported MoE path requires FlatE4m3; set ATLAS_MOE_SCALE_TS4E=0"
        );
        let h = ctx.config.hidden_size as u32;
        let inter = ctx.config.moe_intermediate_size as u32;
        let num_experts = ctx.config.num_experts as u32;
        let top_k = ctx.config.num_experts_per_tok as u32;

        // Gemma-4 router pre-norm (no-op for other models).
        let router_in = self.router_input(input, 3, h, ctx, stream)?;
        // 1. Gate GEMV batch3: reads gate weight once for 3 tokens
        let gate_logits = ctx.buffers.gate_logits();
        if let Some(ref nvfp4) = self.gate_nvfp4 {
            if std::env::var("ATLAS_QWEN4_K5_HYBRID").ok().as_deref() == Some("1") {
                for row in 0..3usize {
                    ops::w4a16_gemv(
                        ctx.gpu,
                        self.w4a16_gemv,
                        router_in.offset(row * h as usize * 2),
                        nvfp4,
                        gate_logits.offset(row * num_experts as usize * 2),
                        num_experts,
                        h,
                        stream,
                    )?;
                }
            } else {
                ops::w4a16_gemv_batch3(
                    ctx.gpu,
                    self.w4a16_gemv_batch3,
                    router_in,
                    nvfp4,
                    gate_logits,
                    num_experts,
                    h,
                    stream,
                )?;
            }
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
                3,
                num_experts,
                h,
                stream,
            )?;
        }

        // 2. Batched topK for 3 tokens. Sigmoid+bias for MiniMax/DeepSeek-V3,
        //    softmax otherwise.
        let scratch = ctx.buffers.scratch();
        let indices_dev = scratch;
        let weights_dev = scratch.offset(3 * top_k as usize * 4);
        if let Some(bias) = self.correction_bias_dev {
            ops::moe_topk_sigmoid_batched(
                ctx.gpu,
                self.moe_topk_sigmoid_batched_k,
                gate_logits,
                bias,
                indices_dev,
                weights_dev,
                num_experts,
                top_k,
                ctx.config.norm_topk_prob,
                1.0,
                3,
                stream,
            )?;
        } else {
            ops::moe_topk_softmax_batched(
                ctx.gpu,
                self.moe_topk_batched,
                gate_logits,
                indices_dev,
                weights_dev,
                num_experts,
                top_k,
                ctx.config.norm_topk_prob,
                3,
                stream,
            )?;
        }

        // Phase 1 instrumentation: cross-token expert collision rate.
        // Gated on `ATLAS_MOE_COLLISION_TRACE=1`; no-op otherwise.
        // Skip during graph capture (stream sync is illegal then).
        if !ctx.graph_capture {
            super::collision_trace::sample(ctx.gpu, indices_dev, top_k, stream)?;
        }

        // Optional pre-expert norm (Gemma-4 26B): write to scratch so raw `input`
        // remains intact for shared-expert gating and caller residual paths.
        let expert_input = if let Some(ref norm_w) = self.pre_expert_norm {
            let need_bytes = 3 * h as usize * 2;
            anyhow::ensure!(
                need_bytes <= ctx.buffers.sizes().ssm_deinterleaved,
                "forward_k3 pre_expert_norm needs {need_bytes} B in ssm_deinterleaved, arena has {}",
                ctx.buffers.sizes().ssm_deinterleaved,
            );
            let normed = ctx.buffers.ssm_deinterleaved();
            let eps = ctx.config.rms_norm_eps as f32;
            ops::rms_norm(
                ctx.gpu,
                self.pre_expert_norm_k,
                input,
                norm_w,
                normed,
                3,
                h,
                eps,
                stream,
            )?;
            normed
        } else {
            input
        };

        // 3-5. Fused expert dispatch for 3 tokens
        let expert_gate_out = ctx.buffers.expert_gate_out();
        let expert_up_out = ctx.buffers.expert_up_out();
        let shared_gate_scratch = ctx.buffers.logits();
        let shared_up_scratch = ctx.buffers.ssm_qkvz();
        let expert_down_out = ctx.buffers.expert_down_out();
        let shared_down_out = ctx.buffers.attn_output();
        let output = ctx.buffers.moe_output();

        let is_ep = ctx.config.ep_world_size > 1 && ctx.comm.is_some_and(|c| c.world_size() > 1);
        let k3_sort_bytes = (3 * top_k as usize) * 12 + (num_experts as usize + 1) * 4;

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
            // FP8 batch3 path
            ops::moe_expert_gate_up_shared_fp8_batch3(
                ctx.gpu,
                self.moe_expert_gate_up_shared_fp8_batch3,
                expert_input,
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
            ops::moe_expert_silu_down_shared_fp8_batch3(
                ctx.gpu,
                self.moe_expert_silu_down_shared_fp8_batch3,
                expert_gate_out,
                expert_up_out,
                dp.weight_ptrs,
                dp.scale_ptrs,
                expert_down_out,
                indices_dev,
                shared_gate_scratch,
                shared_up_scratch,
                sh_down,
                shared_down_out,
                h,
                inter,
                top_k,
                stream,
            )?;
            if self.fp8_shared_expert.is_none() {
                self.run_non_fp8_shared_expert(
                    expert_input,
                    shared_gate_scratch,
                    shared_up_scratch,
                    shared_down_out,
                    3,
                    ctx,
                    stream,
                )?;
            }
            // EP fix: after silu_down, expert_gate_out is free — use as zero buffer
            let shared_for_blend = if is_ep && !shared_down_out.is_null() {
                ctx.gpu
                    .memset_async(expert_gate_out, 0, 3 * h as usize * 2, stream)?;
                expert_gate_out
            } else {
                shared_down_out
            };
            ops::moe_weighted_sum_blend_batch3(
                ctx.gpu,
                self.moe_weighted_sum_blend_fp8_batch3,
                output,
                expert_down_out,
                weights_dev,
                shared_for_blend,
                input,
                self.weights.shared_expert_gate.weight,
                h,
                top_k,
                h,
                3,
                stream,
            )?;
        } else if self.use_t_layout_for_decode() {
            // Phase 8a unified-layout NVFP4 batch=3 verify (MTP K=3). Hybrid
            // mode skips this branch — small-N MTP verify wins on warp-
            // reduction originals.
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
            ops::moe_expert_gate_up_shared_batch3_t(
                ctx.gpu,
                self.moe_expert_gate_up_shared_batch3_t_k,
                expert_input,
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
            ops::moe_expert_silu_down_shared_batch3_t(
                ctx.gpu,
                self.moe_expert_silu_down_shared_batch3_t_k,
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
                shared_down_out,
                h,
                inter,
                top_k,
                stream,
            )?;
            // The _t kernels leave routed rows in expert_down_out and the
            // shared expert in shared_down_out; without this blend
            // moe_output keeps whatever an earlier MoE call wrote.
            let shared_for_blend = if is_ep && !shared_down_out.is_null() {
                ctx.gpu
                    .memset_async(expert_gate_out, 0, 3 * h as usize * 2, stream)?;
                expert_gate_out
            } else {
                shared_down_out
            };
            ops::moe_weighted_sum_blend_batch3(
                ctx.gpu,
                self.moe_weighted_sum_blend_batch3,
                output,
                expert_down_out,
                weights_dev,
                shared_for_blend,
                input,
                self.weights.shared_expert_gate.weight,
                h,
                top_k,
                h,
                3,
                stream,
            )?;
        } else if !is_ep
            && self.k3_fused_gate_up_eligible()
            && k3_sort_bytes <= ctx.buffers.sizes().gate_logits
        {
            // ── NVFP4 fused gate+up path for K=3 ──
            //
            // Deduplicates tokens per expert via sort-by-expert and dispatches
            // the tensor-core grouped GEMM (`moe_w4a16_fused_gate_up_t_k64`)
            // over transposed gate/up weight tables using N-tile splitting
            // (lower half → gate weights, upper half → up weights).
            //
            // Pipeline mirrors `forward_prefill` (N=3):
            //   sort-by-expert → fused gate+up GEMM → silu_mul →
            //   grouped down GEMM → unpermute_reduce → shared expert
            //   GEMV → moe_batched_blend.
            //
            // Gated behind `ATLAS_MOE_K3_FUSED_GATE_UP=1` AND the
            // transposed weight tables being resident (full persistent
            // transpose, NOT the lazy scratch path). Falls through to
            // the existing batch3 path when any precondition fails.
            self.forward_k3_fused_gate_up(
                input,
                expert_input,
                gate_logits,
                indices_dev,
                weights_dev,
                expert_gate_out,
                expert_up_out,
                expert_down_out,
                shared_down_out,
                output,
                h,
                inter,
                num_experts,
                top_k,
                ctx,
                stream,
            )?;
        } else {
            // NVFP4 batch3 path
            ops::moe_expert_gate_up_shared_batch3(
                ctx.gpu,
                self.moe_expert_gate_up_shared_batch3,
                expert_input,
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
                3,
                stream,
            )?;
            ops::moe_expert_silu_down_shared_batch3(
                ctx.gpu,
                self.moe_expert_silu_down_shared_batch3,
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
                shared_down_out,
                h,
                inter,
                top_k,
                3,
                stream,
            )?;
            // EP fix: after silu_down, expert_gate_out is free — use as zero buffer
            let shared_for_blend = if is_ep && !shared_down_out.is_null() {
                ctx.gpu
                    .memset_async(expert_gate_out, 0, 3 * h as usize * 2, stream)?;
                expert_gate_out
            } else {
                shared_down_out
            };
            ops::moe_weighted_sum_blend_batch3(
                ctx.gpu,
                self.moe_weighted_sum_blend_batch3,
                output,
                expert_down_out,
                weights_dev,
                shared_for_blend,
                input,
                self.weights.shared_expert_gate.weight,
                h,
                top_k,
                h,
                3,
                stream,
            )?;
        }

        // EP all-reduce: sum partial outputs for 3 tokens
        if ctx.config.ep_world_size > 1
            && let Some(comm) = ctx.comm
            && comm.world_size() > 1
        {
            if ctx.graph_capture {
                comm.all_reduce(output.0, 3 * h as usize * 2)?;
            } else {
                comm.all_reduce_async(output.0, 3 * h as usize * 2, stream)?;
            }
            // Add shared expert with sigmoid gate (BUG #41 fix)
            if !shared_down_out.is_null() {
                if self.weights.shared_expert_gate.weight.0 == 0 {
                    ops::residual_add(
                        ctx.gpu,
                        self.bf16_residual_add,
                        output,
                        shared_down_out,
                        3 * h,
                        stream,
                    )?;
                } else {
                    ops::moe_batched_blend(
                        ctx.gpu,
                        self.moe_batched_blend,
                        output,
                        shared_down_out,
                        input,
                        self.weights.shared_expert_gate.weight,
                        h,
                        3,
                        stream,
                    )?;
                }
            }
        }

        Ok(())
    }
}
