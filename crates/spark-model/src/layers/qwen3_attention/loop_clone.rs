// SPDX-License-Identifier: AGPL-3.0-only

//! Weight-aliasing shallow clone and active-pass LoRA accessor for [`super::Qwen3AttentionLayer`]
//! under `Looped-Qwen3.8-Flash-Next` (`Issue #18`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;

use super::Qwen3AttentionLayer;
use crate::loop_adapter::{AttnPassLora, MoePassLora, active_loop_pass};

impl Qwen3AttentionLayer {
    #[inline]
    pub(crate) fn active_loop_lora(&self) -> Option<&AttnPassLora> {
        let pass = active_loop_pass();
        self.loop_loras.get(pass).and_then(Option::as_deref)
    }

    pub(crate) fn set_loop_loras(
        &mut self,
        attn_loras: Vec<Option<Arc<AttnPassLora>>>,
        moe_loras: Vec<Option<Arc<MoePassLora>>>,
    ) {
        self.loop_loras = attn_loras;
        self.ffn.set_loop_loras(moe_loras);
    }

    /// Create an isolated `(attn_layer_idx, Qwen4QsaIndexer)` alias for an extra core pass.
    pub(crate) fn clone_for_loop_pass(
        &self,
        new_attn_idx: usize,
        gpu: &dyn GpuBackend,
        config: &ModelConfig,
    ) -> Result<Self> {
        let qwen4_attn_hyper = self
            .qwen4_attn_hyper
            .as_ref()
            .map(|h| h.clone_aliasing_weights(gpu))
            .transpose()?;
        let qwen4_mlp_hyper = self
            .qwen4_mlp_hyper
            .as_ref()
            .map(|h| h.clone_aliasing_weights(gpu))
            .transpose()?;
        let qwen4_qsa = self
            .qwen4_qsa
            .as_ref()
            .map(|q| q.clone_aliasing_weights(gpu, config))
            .transpose()?;
        let moe_ffn = self
            .moe_ffn
            .as_ref()
            .map(|f| f.clone_for_loop_pass())
            .transpose()?;

        Ok(Self {
            input_norm: self.input_norm,
            attn: self.attn,
            post_attn_norm: self.post_attn_norm,
            ffn: self.ffn.clone_for_loop_pass()?,
            qwen4_attn_hyper,
            qwen4_mlp_hyper,
            qwen4_qsa,
            attn_layer_idx: new_attn_idx,
            gated: self.gated,
            mrope_interleaved: self.mrope_interleaved,
            yarn: self.yarn,
            head_dim_override: self.head_dim_override,
            num_q_heads_override: self.num_q_heads_override,
            num_kv_heads_override: self.num_kv_heads_override,
            sliding_window: self.sliding_window,
            rope_theta_override: self.rope_theta_override,
            rotary_dim_override: self.rotary_dim_override,
            rope_proportional: self.rope_proportional,
            attn_scale_override: self.attn_scale_override,
            k_eq_v: self.k_eq_v,
            v_norm_weight: self.v_norm_weight,
            post_attn_out_norm: self.post_attn_out_norm,
            post_ffn_out_norm: self.post_ffn_out_norm,
            post_norm_eps: self.post_norm_eps,
            attn_gate_proj: self.attn_gate_proj,
            attn_gate_proj_nvfp4_t: self.attn_gate_proj_nvfp4_t,
            layer_scalar: self.layer_scalar,
            moe_ffn,
            pre_moe_norm: self.pre_moe_norm,
            post_moe_out_norm: self.post_moe_out_norm,
            post_dense_ffn_norm: self.post_dense_ffn_norm,
            kv_dtype: self.kv_dtype,
            q_weight: self.q_weight,
            k_weight: self.k_weight,
            v_weight: self.v_weight,
            o_weight: self.o_weight,
            o_dense_bf16: self.o_dense_bf16,
            q_dense_bf16_decode: self.q_dense_bf16_decode,
            k_dense_bf16_decode: self.k_dense_bf16_decode,
            v_dense_bf16_decode: self.v_dense_bf16_decode,
            o_dense_bf16_decode: self.o_dense_bf16_decode,
            qwen4_dense_fp8: None,
            mla: None,
            q_nvfp4_t: self.q_nvfp4_t,
            k_nvfp4_t: self.k_nvfp4_t,
            v_nvfp4_t: self.v_nvfp4_t,
            o_nvfp4_t: self.o_nvfp4_t,
            q_fp8w_t: self.q_fp8w_t,
            k_fp8w_t: self.k_fp8w_t,
            v_fp8w_t: self.v_fp8w_t,
            o_fp8w_t: self.o_fp8w_t,
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            flashinfer_projection_prefill: None,
            w8a16_gemm_t_k: self.w8a16_gemm_t_k,
            rms_norm_k: self.rms_norm_k,
            rms_norm_residual_k: self.rms_norm_residual_k,
            dense_gemv_k: self.dense_gemv_k,
            dense_gemv_batchn_k: self.dense_gemv_batchn_k,
            w4a16_gemv_k: self.w4a16_gemv_k,
            w4a16_exact_qkv_kernels: self.w4a16_exact_qkv_kernels,
            w4a16_exact_qkv_m17_astage_kernels: self.w4a16_exact_qkv_m17_astage_kernels,
            w4a16_exact_o_proj_kernels: self.w4a16_exact_o_proj_kernels,
            w4a16_gemv_sw_k: self.w4a16_gemv_sw_k,
            gemv_sw: self.gemv_sw,
            w8a16_gemv_k: self.w8a16_gemv_k,
            w8a16_gemm_k: self.w8a16_gemm_k,
            w4a16_gemv_dual_k: self.w4a16_gemv_dual_k,
            rope_k: self.rope_k,
            rope_mrope_interleaved_k: self.rope_mrope_interleaved_k,
            rope_mrope_interleaved_yarn_k: self.rope_mrope_interleaved_yarn_k,
            rope_strided_b3_k: self.rope_strided_b3_k,
            rope_yarn_k: self.rope_yarn_k,
            rope_yarn_scaled_k: self.rope_yarn_scaled_k,
            rope_strided_yarn_scaled_k: self.rope_strided_yarn_scaled_k,
            qwen4_yarn_inv_freq: self.qwen4_yarn_inv_freq,
            qwen4_yarn_attention_factor: self.qwen4_yarn_attention_factor,
            rope_proportional_k: self.rope_proportional_k,
            reshape_cache_k: self.reshape_cache_k,
            wht_bf16_k: self.wht_bf16_k,
            wht_bf16_k_inv: self.wht_bf16_k_inv,
            innerq_apply_q_k: self.innerq_apply_q_k,
            innerq_apply_k_k: self.innerq_apply_k_k,
            innerq_gl_apply_q_k: self.innerq_gl_apply_q_k,
            innerq_gl_apply_k_k: self.innerq_gl_apply_k_k,
            paged_decode_k: self.paged_decode_k,
            paged_decode_bf16_gated_k: self.paged_decode_bf16_gated_k,
            paged_decode_bf16_qwen_tree_k: self.paged_decode_bf16_qwen_tree_k,
            paged_decode_512_k: self.paged_decode_512_k,
            paged_decode_mla_k: self.paged_decode_mla_k,
            mla_batched_gemv_k: self.mla_batched_gemv_k,
            mla_q_rope_scatter_k: self.mla_q_rope_scatter_k,
            mla_q_rope_writeback_k: self.mla_q_rope_writeback_k,
            mla_cache_assemble_k: self.mla_cache_assemble_k,
            mla_q_rope_extract_batched_k: self.mla_q_rope_extract_batched_k,
            mla_q_rope_writeback_batched_k: self.mla_q_rope_writeback_batched_k,
            mla_kv_assemble_batched_k: self.mla_kv_assemble_batched_k,
            mla_cache_assemble_batched_k: self.mla_cache_assemble_batched_k,
            mla_q_final_assemble_k: self.mla_q_final_assemble_k,
            mla_fused_prefill_k: self.mla_fused_prefill_k,
            mla_prefill_paged_k: self.mla_prefill_paged_k,
            mla_v_extract_batched_k: self.mla_v_extract_batched_k,
            dense_gemm_tc_k: self.dense_gemm_tc_k,
            paged_decode_splitk_k: self.paged_decode_splitk_k,
            paged_decode_reduce_k: self.paged_decode_reduce_k,
            paged_decode_kgamma_k: self.paged_decode_kgamma_k,
            paged_decode_kgamma_fp8_bc4_k: self.paged_decode_kgamma_fp8_bc4_k,
            paged_decode_kgamma_bf16_k: self.paged_decode_kgamma_bf16_k,
            paged_decode_kgamma_vec_k: self.paged_decode_kgamma_vec_k,
            paged_decode_kgamma_splitk_k: self.paged_decode_kgamma_splitk_k,
            paged_decode_kgamma_reduce_k: self.paged_decode_kgamma_reduce_k,
            paged_decode_kgamma_fa2_k: self.paged_decode_kgamma_fa2_k,
            paged_decode_kgamma_tc_splitk_k: self.paged_decode_kgamma_tc_splitk_k,
            paged_decode_gqa12_ragged_k: self.paged_decode_gqa12_ragged_k,
            bitfp4_kv_kernels: self.bitfp4_kv_kernels,
            sphere_sparse: None,
            subspace_kv_kernels: self.subspace_kv_kernels,
            residual_add_k: self.residual_add_k,
            sigmoid_gate_mul_k: self.sigmoid_gate_mul_k,
            deinterleave_qg_k: self.deinterleave_qg_k,
            w4a16_gemv_qg_k: self.w4a16_gemv_qg_k,
            residual_add_rms_norm_k: self.residual_add_rms_norm_k,
            w4a16_gemv_qg_batch2_k: self.w4a16_gemv_qg_batch2_k,
            w4a16_gemv_dual_batch2_k: self.w4a16_gemv_dual_batch2_k,
            w4a16_gemv_batch2_k: self.w4a16_gemv_batch2_k,
            w4a16_gemv_qg_batch3_k: self.w4a16_gemv_qg_batch3_k,
            w4a16_gemv_dual_batch3_k: self.w4a16_gemv_dual_batch3_k,
            w4a16_gemv_batch3_k: self.w4a16_gemv_batch3_k,
            w4a16_gemv_qg_batch3_strided_k: self.w4a16_gemv_qg_batch3_strided_k,
            w4a16_gemv_dual_batch3_strided_k: self.w4a16_gemv_dual_batch3_strided_k,
            rms_norm_qk_batch3_k: self.rms_norm_qk_batch3_k,
            w4a16_gemm_k: self.w4a16_gemm_k,
            w4a16_gemm_pipe_k: self.w4a16_gemm_pipe_k,
            w4a16_gemm_pipe_m128n128_k: self.w4a16_gemm_pipe_m128n128_k,
            dequant_nvfp4_to_bf16_k: self.dequant_nvfp4_to_bf16_k,
            bf16_weight_cache: Mutex::new(HashMap::new()),
            w4a16_gemm_t_w8_k: self.w4a16_gemm_t_w8_k,
            fp8_gemm_t_w8_k: self.fp8_gemm_t_w8_k,
            w4a16_gemm_pipe_dual_k: self.w4a16_gemm_pipe_dual_k,
            w4a16_gemm_t_k: self.w4a16_gemm_t_k,
            w4a16_gemm_t_m128_k: self.w4a16_gemm_t_m128_k,
            w4a16_gemm_t_m32_n64_k: self.w4a16_gemm_t_m32_n64_k,
            w4a16_gemm_t_m32_n64_splitk_k: self.w4a16_gemm_t_m32_n64_splitk_k,
            reduce_splitk_k: self.reduce_splitk_k,
            qkv_splitk_workspace: Mutex::new(None),
            w4a16_gemm_t_m128_v2_k: self.w4a16_gemm_t_m128_v2_k,
            w4a16_gemm_t_m128_v3_k: self.w4a16_gemm_t_m128_v3_k,
            w4a16_gemm_t_m16_k: self.w4a16_gemm_t_m16_k,
            dense_gemm_k: self.dense_gemm_k,
            prefill_attn_k: self.prefill_attn_k,
            prefill_attn_512_k: self.prefill_attn_512_k,
            prefill_attn_512_tc_k: self.prefill_attn_512_tc_k,
            prefill_attn_512_tc_requested: self.prefill_attn_512_tc_requested,
            prefill_attn_paged_512_k: self.prefill_attn_paged_512_k,
            prefill_attn_64_k: self.prefill_attn_64_k,
            prefill_attn_64_gate_fused_k: self.prefill_attn_64_gate_fused_k,
            prefill_attn_128_k: self.prefill_attn_128_k,
            prefill_attn_paged_k: self.prefill_attn_paged_k,
            prefill_attn_paged_fp8_k: self.prefill_attn_paged_fp8_k,
            prefill_attn_paged_nvfp4_k: self.prefill_attn_paged_nvfp4_k,
            prefill_attn_paged_64_k: self.prefill_attn_paged_64_k,
            prefill_attn_paged_fp8_64_k: self.prefill_attn_paged_fp8_64_k,
            prefill_attn_paged_nvfp4_64_k: self.prefill_attn_paged_nvfp4_64_k,
            prefill_attn_paged_nvfp4_128_k: self.prefill_attn_paged_nvfp4_128_k,
            prefill_attn_paged_turbo2_64_k: self.prefill_attn_paged_turbo2_64_k,
            prefill_attn_paged_turbo3_64_k: self.prefill_attn_paged_turbo3_64_k,
            prefill_attn_paged_bf16k_turbo3v_64_k: self.prefill_attn_paged_bf16k_turbo3v_64_k,
            prefill_attn_paged_bf16k_turbo4v_64_k: self.prefill_attn_paged_bf16k_turbo4v_64_k,
            prefill_attn_paged_bf16k_turbo2v_64_k: self.prefill_attn_paged_bf16k_turbo2v_64_k,
            prefill_attn_paged_fp8k_turbo3v_64_k: self.prefill_attn_paged_fp8k_turbo3v_64_k,
            prefill_attn_paged_fp8k_turbo4v_64_k: self.prefill_attn_paged_fp8k_turbo4v_64_k,
            prefill_attn_paged_fp8k_turbo2v_64_k: self.prefill_attn_paged_fp8k_turbo2v_64_k,
            prefill_attn_paged_turbo4k_turbo3v_64_k: self.prefill_attn_paged_turbo4k_turbo3v_64_k,
            prefill_attn_paged_turbo4k_turbo8v_64_k: self.prefill_attn_paged_turbo4k_turbo8v_64_k,
            prefill_attn_paged_turbo3k_turbo8v_64_k: self.prefill_attn_paged_turbo3k_turbo8v_64_k,
            prefill_attn_paged_batched_k: self.prefill_attn_paged_batched_k,
            prefill_attn_paged_fp8_batched_k: self.prefill_attn_paged_fp8_batched_k,
            prefill_attn_paged_nvfp4_batched_k: self.prefill_attn_paged_nvfp4_batched_k,
            prefill_attn_paged_batched_64_k: self.prefill_attn_paged_batched_64_k,
            prefill_attn_paged_fp8_batched_64_k: self.prefill_attn_paged_fp8_batched_64_k,
            deinterleave_qg_split_k: self.deinterleave_qg_split_k,
            deinterleave_qg_split_qnorm_k: self.deinterleave_qg_split_qnorm_k,
            qwen38_prefill_qknorm_rope_k: self.qwen38_prefill_qknorm_rope_k,
            sigmoid_gate_mul_batched_k: self.sigmoid_gate_mul_batched_k,
            q_fp8: self.q_fp8,
            k_fp8: self.k_fp8,
            v_fp8: self.v_fp8,
            o_fp8: self.o_fp8,
            q_fp8_scaled: self.q_fp8_scaled,
            k_fp8_scaled: self.k_fp8_scaled,
            v_fp8_scaled: self.v_fp8_scaled,
            o_fp8_scaled: self.o_fp8_scaled,
            fp8_gemm_k: self.fp8_gemm_k,
            bf16_to_fp8_k: self.bf16_to_fp8_k,
            fp8_fp8_gemm_k: self.fp8_fp8_gemm_k,
            fp8_gemm_t_m128_k: self.fp8_gemm_t_m128_k,
            fp8_fp8_gemm_t_m128_k: self.fp8_fp8_gemm_t_m128_k,
            fp8_calibration: None,
            loop_loras: self.loop_loras.clone(),
            o_proj_eym: self.o_proj_eym,
            eym_scratch: self.eym_scratch.clone(),
        })
    }
}
