// SPDX-License-Identifier: AGPL-3.0-only

//! Per-layer SSM, Attention, and MoE LoRA loading + `in_proj_ba` dense pre-folding (`Issue #18`).

use std::sync::Arc;

use anyhow::Result;
use atlas_core::config::{LoopAdapterConfig, ModelConfig};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::safetensors_io::{SafetensorsReader, fold_ssm_ba_dense, load_lora_pair};
use super::{AttnPassLora, MoePassLora, SsmPassLora};
use crate::layer::TransformerLayer;
use crate::layers::{Qwen3AttentionLayer, Qwen3SsmLayer};

#[allow(clippy::too_many_arguments)]
pub(super) fn attach_layer_loras_for_passes(
    st: &SafetensorsReader,
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
    cfg: &LoopAdapterConfig,
    layer: &mut dyn TransformerLayer,
    prefix: &str,
    tmp_f32: DevicePtr,
    is_core: bool,
) -> Result<()> {
    let h = config.hidden_size;
    let inter = config
        .shared_expert_intermediate_size
        .max(config.moe_intermediate_size);
    let passes: Vec<Option<usize>> = if is_core {
        std::iter::once(None)
            .chain((1..cfg.loop_passes).map(Some))
            .collect()
    } else {
        vec![Some(0)]
    };

    if let Some(ssm) = layer
        .as_any_mut()
        .and_then(|a| a.downcast_mut::<Qwen3SsmLayer>())
    {
        let qkv_dim = config.ssm_qkv_size();
        let z_dim = config.ssm_z_size();
        let val_dim = config.linear_num_value_heads * config.linear_value_head_dim;
        let nv = config.linear_num_value_heads;
        let nk = config.linear_num_key_heads;
        let base_ba = ssm.base_in_proj_ba();
        let mut ssm_vec = Vec::with_capacity(passes.len());
        let mut ba_vec = Vec::with_capacity(passes.len());
        let mut moe_vec = Vec::with_capacity(passes.len());

        for &p_opt in &passes {
            if is_core && p_opt.is_none() {
                ssm_vec.push(None);
                ba_vec.push(None);
                moe_vec.push(None);
                continue;
            }
            let cond = if is_core { p_opt } else { None };
            let qkv = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "linear_attn.in_proj_qkv",
                h,
                qkv_dim,
                cond,
                None,
            )?
            .map(|(_, _, p)| p);
            let z = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "linear_attn.in_proj_z",
                h,
                z_dim,
                cond,
                None,
            )?
            .map(|(_, _, p)| p);
            let out_proj = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "linear_attn.out_proj",
                val_dim,
                h,
                cond,
                None,
            )?
            .map(|(_, _, p)| p);
            let b_raw = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "linear_attn.in_proj_b",
                h,
                nv,
                cond,
                None,
            )?
            .map(|(a, b, _)| (a, b));
            let a_raw = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "linear_attn.in_proj_a",
                h,
                nv,
                cond,
                None,
            )?
            .map(|(a, b, _)| (a, b));
            ba_vec.push(fold_ssm_ba_dense(
                gpu,
                base_ba,
                nv,
                nk,
                h,
                cfg.lora_rank,
                b_raw.as_ref(),
                a_raw.as_ref(),
            )?);
            ssm_vec.push(
                (qkv.is_some() || z.is_some() || out_proj.is_some()).then(|| {
                    Arc::new(SsmPassLora {
                        qkv,
                        z,
                        out_proj,
                        tmp_f32,
                    })
                }),
            );
            moe_vec.push(load_moe_lora(
                st, gpu, config, cfg, prefix, inter, cond, tmp_f32,
            )?);
        }
        ssm.set_loop_loras(ssm_vec, ba_vec, moe_vec);
        return Ok(());
    }

    if let Some(attn) = layer
        .as_any_mut()
        .and_then(|a| a.downcast_mut::<Qwen3AttentionLayer>())
    {
        let nq = config.num_attention_heads;
        let nkv = config.num_key_value_heads;
        let hd = config.head_dim;
        let q_out_dim = if config.attn_gated {
            nq * hd * 2
        } else {
            nq * hd
        };
        let perm = config.attn_gated.then_some((nq, hd));
        let mut attn_vec = Vec::with_capacity(passes.len());
        let mut moe_vec = Vec::with_capacity(passes.len());

        for &p_opt in &passes {
            if is_core && p_opt.is_none() {
                attn_vec.push(None);
                moe_vec.push(None);
                continue;
            }
            let cond = if is_core { p_opt } else { None };
            let q = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "self_attn.q_proj",
                h,
                q_out_dim,
                cond,
                perm,
            )?
            .map(|(_, _, p)| p);
            let k = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "self_attn.k_proj",
                h,
                nkv * hd,
                cond,
                None,
            )?
            .map(|(_, _, p)| p);
            let v = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "self_attn.v_proj",
                h,
                nkv * hd,
                cond,
                None,
            )?
            .map(|(_, _, p)| p);
            let o = load_lora_pair(
                st,
                gpu,
                cfg,
                prefix,
                "self_attn.o_proj",
                nq * hd,
                h,
                cond,
                None,
            )?
            .map(|(_, _, p)| p);
            attn_vec.push(
                (q.is_some() || k.is_some() || v.is_some() || o.is_some()).then(|| {
                    Arc::new(AttnPassLora {
                        q,
                        k,
                        v,
                        o,
                        tmp_f32,
                    })
                }),
            );
            moe_vec.push(load_moe_lora(
                st, gpu, config, cfg, prefix, inter, cond, tmp_f32,
            )?);
        }
        attn.set_loop_loras(attn_vec, moe_vec);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn load_moe_lora(
    st: &SafetensorsReader,
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
    cfg: &LoopAdapterConfig,
    prefix: &str,
    shared_inter: usize,
    cond_pass: Option<usize>,
    tmp_f32: DevicePtr,
) -> Result<Option<Arc<MoePassLora>>> {
    let h = config.hidden_size;
    let router_gate = load_lora_pair(
        st,
        gpu,
        cfg,
        prefix,
        "mlp.gate",
        h,
        config.num_experts,
        cond_pass,
        None,
    )?
    .map(|(_, _, p)| p);
    let shared_gate = load_lora_pair(
        st,
        gpu,
        cfg,
        prefix,
        "mlp.shared_expert.gate_proj",
        h,
        shared_inter,
        cond_pass,
        None,
    )?
    .map(|(_, _, p)| p);
    let shared_up = load_lora_pair(
        st,
        gpu,
        cfg,
        prefix,
        "mlp.shared_expert.up_proj",
        h,
        shared_inter,
        cond_pass,
        None,
    )?
    .map(|(_, _, p)| p);
    let shared_down = load_lora_pair(
        st,
        gpu,
        cfg,
        prefix,
        "mlp.shared_expert.down_proj",
        shared_inter,
        h,
        cond_pass,
        None,
    )?
    .map(|(_, _, p)| p);
    Ok((router_gate.is_some()
        || shared_gate.is_some()
        || shared_up.is_some()
        || shared_down.is_some())
    .then(|| {
        Arc::new(MoePassLora {
            router_gate,
            shared_gate,
            shared_up,
            shared_down,
            tmp_f32,
        })
    }))
}
