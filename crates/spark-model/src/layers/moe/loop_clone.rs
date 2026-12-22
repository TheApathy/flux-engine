// SPDX-License-Identifier: AGPL-3.0-only

//! Weight-aliasing shallow clone and active-pass LoRA accessor for [`super::MoeLayer`]
//! under `Looped-Qwen3.8-Flash-Next` (`Issue #18`).

use std::sync::{Arc, OnceLock};

use super::MoeLayer;
use crate::loop_adapter::{MoePassLora, active_loop_pass};

impl MoeLayer {
    #[inline]
    pub(crate) fn active_loop_lora(&self) -> Option<&MoePassLora> {
        let pass = active_loop_pass();
        self.loop_loras.get(pass).and_then(Option::as_deref)
    }

    pub(crate) fn set_loop_loras(&mut self, loras: Vec<Option<Arc<MoePassLora>>>) {
        self.loop_loras = loras;
    }

    /// Create a zero-extra-VRAM alias of `self` for an extra core attention pass.
    /// Owning slab/stream fields stay empty on the alias so base layer teardown owns them uniquely.
    #[must_use]
    pub(crate) fn clone_for_loop_pass(&self) -> Self {
        Self {
            weights: self.weights.clone(),
            routed_scale_layout: self.routed_scale_layout,
            gate_nvfp4: self.gate_nvfp4,
            pre_expert_norm: self.pre_expert_norm,
            pre_expert_norm_k: self.pre_expert_norm_k,
            dense_gemv: self.dense_gemv,
            dense_gemv_batchn: self.dense_gemv_batchn,
            w4a16_gemv: self.w4a16_gemv,
            w4a16_gemv_rows: self.w4a16_gemv_rows,
            w4a16_gemv_exact_m4: self.w4a16_gemv_exact_m4,
            w4a16_gemv_exact_m8: self.w4a16_gemv_exact_m8,
            w4a16_gemv_exact_m17: self.w4a16_gemv_exact_m17,
            w4a16_gemv_exact_m32: self.w4a16_gemv_exact_m32,
            w4a16_gemm: self.w4a16_gemm,
            dense_gemm: self.dense_gemm,
            router_bf16_tk64: self.router_bf16_tk64,
            moe_expert_gate_up_shared: self.moe_expert_gate_up_shared,
            moe_expert_silu_down_shared: self.moe_expert_silu_down_shared,
            moe_topk: self.moe_topk,
            moe_weighted_sum_blend: self.moe_weighted_sum_blend,
            residual_add: self.residual_add,
            bf16_residual_add: self.bf16_residual_add,
            moe_topk_batched: self.moe_topk_batched,
            moe_expert_gate_up_shared_batch2: self.moe_expert_gate_up_shared_batch2,
            moe_expert_silu_down_shared_batch2: self.moe_expert_silu_down_shared_batch2,
            moe_weighted_sum_blend_batch2: self.moe_weighted_sum_blend_batch2,
            w4a16_gemv_batch2: self.w4a16_gemv_batch2,
            moe_expert_gate_up_shared_batch3: self.moe_expert_gate_up_shared_batch3,
            moe_expert_silu_down_shared_batch3: self.moe_expert_silu_down_shared_batch3,
            moe_expert_gate_up_shared_dedup: self.moe_expert_gate_up_shared_dedup,
            moe_expert_silu_down_shared_dedup: self.moe_expert_silu_down_shared_dedup,
            moe_dedup_act_rows_k: self.moe_dedup_act_rows_k,
            moe_expert_silu_down_shared_dedup_act: self.moe_expert_silu_down_shared_dedup_act,
            moe_down_act_buf: OnceLock::new(),
            moe_weighted_sum_blend_batch3: self.moe_weighted_sum_blend_batch3,
            w4a16_gemv_batch3: self.w4a16_gemv_batch3,
            moe_sort_by_expert: self.moe_sort_by_expert,
            moe_grouped_gemm: self.moe_grouped_gemm,
            moe_silu_mul: self.moe_silu_mul,
            moe_act_mul: self.moe_act_mul,
            gelu_activation: self.gelu_activation,
            moe_unpermute_reduce: self.moe_unpermute_reduce,
            moe_batched_blend: self.moe_batched_blend,
            gate_ptrs: self.gate_ptrs,
            up_ptrs: self.up_ptrs,
            down_ptrs: self.down_ptrs,
            gate_ptrs_t: self.gate_ptrs_t,
            up_ptrs_t: self.up_ptrs_t,
            down_ptrs_t: self.down_ptrs_t,
            routed_gate_up_transpose_slab: None,
            routed_down_transpose_slab: None,
            routed_ts4e_scale_slabs: Vec::new(),
            routed_bounded_transpose_owners: Vec::new(),
            routed_original_groups: None,
            down_t_scratch_packed: self.down_t_scratch_packed,
            down_t_scratch_scale: self.down_t_scratch_scale,
            stream_t_scratch: self.stream_t_scratch,
            moe_transpose_u8_batched_k: self.moe_transpose_u8_batched_k,
            moe_expert_gate_up_shared_t_k: self.moe_expert_gate_up_shared_t_k,
            moe_expert_silu_down_shared_t_k: self.moe_expert_silu_down_shared_t_k,
            moe_expert_gate_up_shared_t_lanes_k: self.moe_expert_gate_up_shared_t_lanes_k,
            moe_expert_silu_down_shared_t_lanes_k: self.moe_expert_silu_down_shared_t_lanes_k,
            moe_expert_gate_up_shared_t_lanes_t8_k: self.moe_expert_gate_up_shared_t_lanes_t8_k,
            moe_expert_silu_down_shared_t_lanes_t8_k: self.moe_expert_silu_down_shared_t_lanes_t8_k,
            moe_expert_gate_up_shared_t_lanes_rows_k: self.moe_expert_gate_up_shared_t_lanes_rows_k,
            moe_expert_silu_down_shared_t_lanes_rows_k: self
                .moe_expert_silu_down_shared_t_lanes_rows_k,
            t_lanes_rows_spec: self.t_lanes_rows_spec.clone(),
            moe_expert_gate_up_shared_t_lanes_rows_t8_tiers: self
                .moe_expert_gate_up_shared_t_lanes_rows_t8_tiers,
            moe_expert_silu_down_shared_t_lanes_rows_t8_tiers: self
                .moe_expert_silu_down_shared_t_lanes_rows_t8_tiers,
            moe_build_unique_worklist_r8_k: self.moe_build_unique_worklist_r8_k,
            moe_expert_gate_up_worklist_t8_tiers: self.moe_expert_gate_up_worklist_t8_tiers,
            moe_expert_gate_up_worklist_t_lanes_rows_r2_k: self
                .moe_expert_gate_up_worklist_t_lanes_rows_r2_k,
            moe_expert_gate_up_worklist_t_lanes_rows_r4_k: self
                .moe_expert_gate_up_worklist_t_lanes_rows_r4_k,
            moe_expert_gate_up_worklist_t_lanes_rows_tiers: self
                .moe_expert_gate_up_worklist_t_lanes_rows_tiers,
            moe_silu_mul_rows_f32_k: self.moe_silu_mul_rows_f32_k,
            moe_expert_down_act_shared_t_lanes_rows_t8_tiers: self
                .moe_expert_down_act_shared_t_lanes_rows_t8_tiers,
            moe_t8_worklist_buf: OnceLock::new(),
            moe_t8_act_buf: OnceLock::new(),
            moe_expert_gate_up_shared_batch2_t_k: self.moe_expert_gate_up_shared_batch2_t_k,
            moe_expert_silu_down_shared_batch2_t_k: self.moe_expert_silu_down_shared_batch2_t_k,
            moe_expert_gate_up_shared_batch3_t_k: self.moe_expert_gate_up_shared_batch3_t_k,
            moe_expert_silu_down_shared_batch3_t_k: self.moe_expert_silu_down_shared_batch3_t_k,
            unified_layout: self.unified_layout,
            nvfp4_gate_up_m128: self.nvfp4_gate_up_m128,
            k3_fused_gate_up: self.k3_fused_gate_up,
            hybrid_layout: self.hybrid_layout,
            shared_gate_t: self.shared_gate_t,
            qwen4_shared_fp8: None,
            shared_up_t: self.shared_up_t,
            shared_down_t: self.shared_down_t,
            moe_grouped_gemm_t_k64: self.moe_grouped_gemm_t_k64,
            moe_fused_gate_up_t_k64: self.moe_fused_gate_up_t_k64,
            moe_fused_gate_up_t_k64_m128: self.moe_fused_gate_up_t_k64_m128,
            nvfp4_moe_worklist: self.nvfp4_moe_worklist,
            qwen4_compact: self.qwen4_compact,
            moe_build_nvfp4_worklist_k: self.moe_build_nvfp4_worklist_k,
            moe_fused_gate_up_t_k64_worklist_k: self.moe_fused_gate_up_t_k64_worklist_k,
            moe_grouped_gemm_t_k64_worklist_k: self.moe_grouped_gemm_t_k64_worklist_k,
            w4a16_gemm_t: self.w4a16_gemm_t,
            gate_fp8: self.gate_fp8,
            shared_gate_fp8: self.shared_gate_fp8,
            shared_up_fp8: self.shared_up_fp8,
            shared_down_fp8: self.shared_down_fp8,
            fp8_gemm_k: self.fp8_gemm_k,
            prefill_stream: 0,
            event_a: 0,
            event_b: 0,
            correction_bias_dev: self.correction_bias_dev,
            moe_topk_sigmoid_k: self.moe_topk_sigmoid_k,
            moe_topk_sigmoid_batched_k: self.moe_topk_sigmoid_batched_k,
            moe_expert_gate_up_shared_fp8: self.moe_expert_gate_up_shared_fp8,
            moe_expert_silu_down_shared_fp8: self.moe_expert_silu_down_shared_fp8,
            moe_expert_gate_up_shared_fp8_batch2: self.moe_expert_gate_up_shared_fp8_batch2,
            moe_expert_silu_down_shared_fp8_batch2: self.moe_expert_silu_down_shared_fp8_batch2,
            moe_weighted_sum_blend_fp8_batch2: self.moe_weighted_sum_blend_fp8_batch2,
            moe_expert_gate_up_shared_fp8_batch3: self.moe_expert_gate_up_shared_fp8_batch3,
            moe_expert_silu_down_shared_fp8_batch3: self.moe_expert_silu_down_shared_fp8_batch3,
            moe_weighted_sum_blend_fp8_batch3: self.moe_weighted_sum_blend_fp8_batch3,
            moe_fp8_grouped_gemm_k: self.moe_fp8_grouped_gemm_k,
            moe_fp8_grouped_gemm_v2_k: self.moe_fp8_grouped_gemm_v2_k,
            fp8_moe_coalesced_enabled: self.fp8_moe_coalesced_enabled,
            w8a16_gemm_k: self.w8a16_gemm_k,
            fp8_gate_weight_ptrs: self.fp8_gate_weight_ptrs,
            fp8_up_weight_ptrs: self.fp8_up_weight_ptrs,
            fp8_down_weight_ptrs: self.fp8_down_weight_ptrs,
            fp8_shared_expert: self.fp8_shared_expert,
            is_dflash_capture_layer: self.is_dflash_capture_layer,
            loop_loras: self.loop_loras.clone(),
        }
    }
}
