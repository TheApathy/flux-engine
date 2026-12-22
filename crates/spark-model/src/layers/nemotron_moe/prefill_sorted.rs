// SPDX-License-Identifier: AGPL-3.0-only

//! Nemotron MoE prefill — sorted-MoE expert dispatch path.
//!
//! Extracted from `NemotronMoeLayer::prefill` for file-size budget.
//! See `nemotron_moe.rs` for the surrounding setup; this helper handles the
//! batched grouped-GEMM dispatch when sorted-MoE kernels are available.

use anyhow::{Context, Result};
use spark_runtime::gpu::DevicePtr;
use spark_runtime::kernel_args::KernelLaunch;

use super::NemotronMoeLayer;
use crate::layer::ForwardContext;
use crate::layers::ops;

/// CUDA hardware upper bound on `gridDim.y` (`nemotron_moe_topk_sigmoid_batched`
/// indexes `token = blockIdx.y`).
pub(super) const MAX_TOPK_SIGMOID_GRID_Y: u32 = 65_535;

/// Locals captured from `prefill` and passed to the sorted-MoE branch.
pub(super) struct SortedPrefillCtx {
    pub n: u32,
    pub num_tokens: usize,
    pub h: usize,
    pub inter: u32,
    pub shared_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub scale: f32,
    pub latent: u32,
    pub gate_logits: DevicePtr,
    pub indices_dev: DevicePtr,
    pub weights_dev: DevicePtr,
    pub normed: DevicePtr,
    pub hidden: DevicePtr,
    pub latent_base: Option<DevicePtr>,
    pub shared_up_out_base: DevicePtr,
}

impl NemotronMoeLayer {
    /// Launch `nemotron_moe_topk_sigmoid_batched` chunked along `gridDim.y <= 65535`
    /// so large prefills (`N > 65535`) never violate CUDA's `gridDim.y` hardware limit.
    pub(super) fn launch_topk_sigmoid_batched_chunked(
        &self,
        p: &SortedPrefillCtx,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let ne = p.num_experts as usize;
        let tk = p.top_k as usize;
        let norm_flag = u32::from(ctx.config.norm_topk_prob);
        let mut start = 0usize;
        while start < p.num_tokens {
            let chunk = (p.num_tokens - start).min(MAX_TOPK_SIGMOID_GRID_Y as usize);
            let chunk_u32 = u32::try_from(chunk).context("nemotron topk chunk exceeds u32")?;
            let gate_off = start
                .checked_mul(ne)
                .and_then(|v| v.checked_mul(2))
                .context("nemotron topk gate_logits offset overflow")?;
            let out_off = start
                .checked_mul(tk)
                .and_then(|v| v.checked_mul(4))
                .context("nemotron topk output offset overflow")?;
            KernelLaunch::new(ctx.gpu, self.topk_sigmoid_batched_k)
                .grid([1, chunk_u32, 1])
                .block([256, 1, 1])
                .arg_ptr(p.gate_logits.offset(gate_off))
                .arg_ptr(self.weights.e_score_correction_bias.weight)
                .arg_ptr(p.indices_dev.offset(out_off))
                .arg_ptr(p.weights_dev.offset(out_off))
                .arg_u32(p.num_experts)
                .arg_u32(p.top_k)
                .arg_u32(norm_flag)
                .arg_f32(p.scale)
                .arg_u32(chunk_u32)
                .launch(stream)?;
            start += chunk;
        }
        Ok(())
    }

    pub(super) fn prefill_sorted_path(
        &self,
        p: &SortedPrefillCtx,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let total_expanded =
            p.n.checked_mul(p.top_k)
                .context("nemotron MoE total_expanded (n * top_k) u32 overflow")?;
        let ne = p.num_experts as usize;
        let te = total_expanded as usize;

        // 5a. Batched routing: [N, E] → indices[N*p.top_k], weights[N*p.top_k]
        self.launch_topk_sigmoid_batched_chunked(p, ctx, stream)?;

        // 5b. Sort by expert → sorted_token_ids, expert_offsets
        // Reuse p.gate_logits buffer for sorted arrays (p.gate_logits no longer needed)
        let sorted_token_ids = p.gate_logits;
        let sorted_expert_ids = p.gate_logits.offset(te * 4);
        let expert_offsets = p.gate_logits.offset(te * 4 * 2);
        let token_to_perm = p.gate_logits.offset(te * 4 * 2 + (ne + 1) * 4);
        ops::moe_sort_by_expert(
            ctx.gpu,
            self.moe_sort_k,
            p.indices_dev,
            sorted_token_ids,
            sorted_expert_ids,
            expert_offsets,
            token_to_perm,
            total_expanded,
            p.num_experts,
            p.top_k,
            stream,
        )?;

        // Determine expert input source and dimensions based on LatentMoE vs direct.
        // LatentMoE (Super): experts operate in p.latent space [L], input from fc1_latent.
        // Direct (Nano): experts operate in p.hidden space [H], input from p.normed.
        let is_latent = self.moe_latent_size > 0;
        let expert_input = if is_latent {
            p.latent_base.unwrap()
        } else {
            p.normed
        };
        let expert_k = if is_latent { p.latent } else { p.h as u32 }; // input dim to expert UP
        let expert_out_dim = if is_latent { p.latent } else { p.h as u32 }; // output dim from expert DOWN

        // 5c. Grouped UP GEMM: [sorted, K_expert] → [sorted, p.inter]
        // Size grid.y for the worst-case skewed expert so hot experts never truncate tokens.
        let expert_up_out = ctx.buffers.expert_up_out();
        let max_m_tiles = (p.num_tokens * p.top_k as usize).div_ceil(64).max(1) as u32;
        if let Some(ref upt) = self.up_ptrs_t
            && self.moe_grouped_gemm_n128_k.0 != 0
        {
            ops::moe_w4a16_grouped_gemm_ptrtable(
                ctx.gpu,
                self.moe_grouped_gemm_n128_k,
                expert_input,
                upt.packed_ptrs,
                upt.scale_ptrs,
                upt.scale2_vals,
                expert_up_out,
                expert_offsets,
                sorted_token_ids,
                p.num_experts,
                p.inter,
                expert_k,
                max_m_tiles,
                stream,
            )?;
        } else {
            ops::moe_w4a16_grouped_gemm_ptrtable(
                ctx.gpu,
                self.moe_grouped_gemm_k,
                expert_input,
                self.up_ptrs.packed_ptrs,
                self.up_ptrs.scale_ptrs,
                self.up_ptrs.scale2_vals,
                expert_up_out,
                expert_offsets,
                sorted_token_ids,
                p.num_experts,
                p.inter,
                expert_k,
                max_m_tiles,
                stream,
            )?;
        }

        // 5d. ReLU² activation in-place on expert_up_out
        let relu2_n = total_expanded
            .checked_mul(p.inter)
            .context("nemotron MoE relu2_n (total_expanded * inter) u32 overflow")?;
        KernelLaunch::new(ctx.gpu, self.moe_relu2_elementwise_k)
            .grid([relu2_n.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(expert_up_out)
            .arg_u32(relu2_n)
            .launch(stream)?;

        // 5e. Grouped DOWN GEMM: [sorted, p.inter] → [sorted, expert_out_dim]
        let expert_down_out = ctx.buffers.expert_down_out();
        if let Some(ref dpt) = self.down_ptrs_t
            && self.moe_grouped_gemm_n128_k.0 != 0
        {
            ops::moe_w4a16_grouped_gemm_ptrtable(
                ctx.gpu,
                self.moe_grouped_gemm_n128_k,
                expert_up_out,
                dpt.packed_ptrs,
                dpt.scale_ptrs,
                dpt.scale2_vals,
                expert_down_out,
                expert_offsets,
                DevicePtr::NULL,
                p.num_experts,
                expert_out_dim,
                p.inter,
                max_m_tiles,
                stream,
            )?;
        } else {
            ops::moe_w4a16_grouped_gemm_ptrtable(
                ctx.gpu,
                self.moe_grouped_gemm_k,
                expert_up_out,
                self.down_ptrs.packed_ptrs,
                self.down_ptrs.scale_ptrs,
                self.down_ptrs.scale2_vals,
                expert_down_out,
                expert_offsets,
                DevicePtr::NULL,
                p.num_experts,
                expert_out_dim,
                p.inter,
                max_m_tiles,
                stream,
            )?;
        }

        // 5f. Unpermute + weighted reduce → [N, expert_out_dim]
        let routed_out = ctx.buffers.moe_output();
        ops::moe_unpermute_reduce_indexed(
            ctx.gpu,
            self.moe_unpermute_reduce_k,
            expert_down_out,
            routed_out,
            token_to_perm,
            p.weights_dev,
            expert_out_dim,
            p.n,
            p.top_k,
            stream,
        )?;

        // 5g. Shared expert: shared_up_out already computed in step 3.
        let shared_down_out = ctx.buffers.ssm_deinterleaved();
        let shared_relu2_n =
            p.n.checked_mul(p.shared_inter)
                .context("nemotron MoE shared_relu2_n (n * shared_inter) u32 overflow")?;
        KernelLaunch::new(ctx.gpu, self.moe_relu2_elementwise_k)
            .grid([shared_relu2_n.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(p.shared_up_out_base)
            .arg_u32(shared_relu2_n)
            .launch(stream)?;
        if let Some(ref sdt) = self.shared_down_t
            && self.w4a16_gemm_t_k.0 != 0
        {
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t_k,
                p.shared_up_out_base,
                sdt,
                shared_down_out,
                p.n,
                p.h as u32,
                p.shared_inter,
                stream,
            )?;
        } else {
            ops::w4a16_gemm(
                ctx.gpu,
                self.w4a16_gemm_k,
                p.shared_up_out_base,
                &self.weights.shared_down,
                shared_down_out,
                p.n,
                p.h as u32,
                p.shared_inter,
                stream,
            )?;
        }

        let hidden_elems = p
            .num_tokens
            .checked_mul(p.h)
            .and_then(|v| u32::try_from(v).ok())
            .context("nemotron MoE residual_add element count u32 overflow")?;
        if is_latent {
            // 5h-p.latent. fc2_latent: routed_out [N, L] → [N, H], then blend with shared
            let fc2 = self.weights.fc2_latent_proj.as_ref().unwrap();
            let fc2_out = ctx.buffers.attn_output();
            ops::dense_gemm(
                ctx.gpu,
                self.dense_gemm_k,
                routed_out,
                fc2,
                fc2_out,
                p.n,
                p.h as u32,
                p.latent,
                stream,
            )?;
            // output = fc2_out + shared_down_out → p.hidden
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                fc2_out,
                shared_down_out,
                hidden_elems,
                stream,
            )?;
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                p.hidden,
                fc2_out,
                hidden_elems,
                stream,
            )?;
        } else {
            // 5h-direct. output = routed_out + shared_down_out → p.hidden
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                routed_out,
                shared_down_out,
                hidden_elems,
                stream,
            )?;
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                p.hidden,
                routed_out,
                hidden_elems,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::MAX_TOPK_SIGMOID_GRID_Y;

    #[test]
    fn nemotron_checked_u32_and_grid_y_limit_reject_witness_overflow() {
        // Witness W_NEMOTRON_U32_GRID: N=72629, top_k=22, inter=2688 overflows u32.
        let n = 72_629u32;
        let top_k = 22u32;
        let inter = 2688u32;
        assert!(n > MAX_TOPK_SIGMOID_GRID_Y);
        let te = n.checked_mul(top_k).expect("n*top_k fits u32");
        assert!(
            te.checked_mul(inter).is_none(),
            "72629 * 22 * 2688 must be caught by checked_mul"
        );
    }
}
