// SPDX-License-Identifier: AGPL-3.0-only

//! High-level runtime builder loading `ckpt_final.safetensors` v3 into [`super::Qwen4LoopRuntime`].

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use atlas_core::config::{LayerType, ModelConfig};
use spark_runtime::gpu::GpuBackend;

use super::loader_loras::attach_layer_loras_for_passes;
use super::safetensors_io::{SafetensorsReader, upload_f32};
use super::{
    CrossPassMixerWeights, DflashBridgeWeights, LoopScratch, Qwen4LoopRuntime,
    WorkspaceEntryWeights,
};
use crate::layer::TransformerLayer;
use crate::layers::Qwen3AttentionLayer;

/// Load `ckpt_final.safetensors`, attach per-pass LoRAs onto `layers`, clone core attention passes,
/// and construct [`Qwen4LoopRuntime`].
///
/// # Errors
/// Fails closed if any required tensor is missing, malformed, or shape-mismatched.
pub fn build_loop_runtime(
    config: &ModelConfig,
    layers: &mut [Box<dyn TransformerLayer>],
    max_batch_tokens: usize,
    gpu: &dyn GpuBackend,
) -> Result<Option<Qwen4LoopRuntime>> {
    let Some(ref loop_cfg) = config.loop_config else {
        return Ok(None);
    };
    let st = SafetensorsReader::open(&loop_cfg.safetensors_path)?;
    let h = config.hidden_size;
    let hc = config.hc_count;
    let width = hc.checked_mul(h).context("loop adapter width overflow")?;
    let max_rows = max_batch_tokens.max(32);

    // Load dflash bridges before sizing `tmp_rank_f32` so arbitrary bridge ranks
    // are accounted for in `scratch.max_rank` and cannot overflow GPU scratch.
    let mut dflash_bridges = BTreeMap::new();
    let mut max_bridge_rank = 0usize;
    if loop_cfg.enable_dflash_bridges {
        for &tap in &loop_cfg.dflash_tap_layers {
            let bpfx = format!("dflash_bridges.layer_{tap}");
            if let Some((_, norm_vals)) =
                st.read_f32_optional(&[format!("{bpfx}.norm.weight")], Some(h))?
            {
                let (pa_shape, pa_vals) = st
                    .read_f32_optional(
                        &[format!("{bpfx}.proj_a.weight"), format!("{bpfx}.proj_a")],
                        None,
                    )?
                    .with_context(|| format!("missing {bpfx}.proj_a"))?;
                ensure!(
                    pa_shape.len() == 2 && pa_shape[1] == h && pa_shape[0] > 0,
                    "invalid {bpfx}.proj_a shape {pa_shape:?}"
                );
                let brank = pa_shape[0];
                let pb_elems = h.checked_mul(brank).with_context(|| {
                    format!("{bpfx}.proj_b size overflow (h={h}, rank={brank})")
                })?;
                let pb_vals = st.read_f32_checked(
                    &[format!("{bpfx}.proj_b.weight"), format!("{bpfx}.proj_b")],
                    Some(pb_elems),
                )?;
                max_bridge_rank = max_bridge_rank.max(brank);
                dflash_bridges.insert(
                    tap,
                    DflashBridgeWeights {
                        norm_f32: upload_f32(gpu, &norm_vals)?,
                        proj_a_f32: upload_f32(gpu, &pa_vals)?,
                        proj_b_f32: upload_f32(gpu, &pb_vals)?,
                        rank: brank,
                    },
                );
            }
        }
    }

    let max_rank = loop_cfg
        .entry_rank
        .max(loop_cfg.mixer_rank)
        .max(loop_cfg.lora_rank)
        .max(max_bridge_rank)
        .max(64);
    let tmp_f32_elems = max_rows
        .checked_mul(max_rank)
        .context("loop adapter tmp_rank_f32 element count overflow")?;
    let tmp_rank_bytes = tmp_f32_elems
        .checked_mul(4)
        .context("loop adapter tmp_rank_f32 byte size overflow")?;
    let row_4h_bytes = max_rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(2))
        .context("loop adapter 4h scratch byte size overflow")?;
    let cat_8h_bytes = row_4h_bytes
        .checked_mul(2)
        .context("loop adapter 8h scratch byte size overflow")?;
    let ref_logits_bytes = 33usize
        .checked_mul(config.vocab_size)
        .and_then(|n| n.checked_mul(2))
        .context("loop adapter ref_logits byte size overflow")?;
    let scratch = LoopScratch {
        max_rows,
        max_rank,
        anchor_4h_bf16: gpu.alloc(row_4h_bytes)?,
        m0_4h_bf16: gpu.alloc(row_4h_bytes)?,
        m_prev_4h_bf16: gpu.alloc(row_4h_bytes)?,
        m_penult_4h_bf16: gpu.alloc(row_4h_bytes)?,
        cat_8h_bf16: gpu.alloc(cat_8h_bytes)?,
        tmp_rank_f32: gpu.alloc(tmp_rank_bytes)?,
        ref_logits_bf16: gpu.alloc(ref_logits_bytes)?,
    };

    let entry = if loop_cfg.extra_passes() > 0 {
        let ep = loop_cfg.max_passes - 1;
        Some(WorkspaceEntryWeights {
            norm_s_f32: upload_f32(
                gpu,
                &st.read_f32_checked(&["entry.norm_s.weight".into()], Some(width))?,
            )?,
            norm_a_f32: upload_f32(
                gpu,
                &st.read_f32_checked(&["entry.norm_a.weight".into()], Some(width))?,
            )?,
            entry_a_f32: upload_f32(
                gpu,
                &st.read_f32_checked(
                    &["entry.entry_a.weight".into(), "entry.entry_a".into()],
                    Some(loop_cfg.entry_rank * 2 * width),
                )?,
            )?,
            entry_b_f32: upload_f32(
                gpu,
                &st.read_f32_checked(
                    &["entry.entry_b.weight".into(), "entry.entry_b".into()],
                    Some(width * loop_cfg.entry_rank),
                )?,
            )?,
            rank: loop_cfg.entry_rank,
            g_state_base: st.read_f32_checked(&["entry.g_state_base".into()], Some(1))?[0],
            g_state_pass: st.read_f32_checked(&["entry.g_state_pass".into()], Some(ep))?,
            g_state_rem: st.read_f32_checked(&["entry.g_state_rem".into()], Some(ep))?,
            g_mix_base: st.read_f32_checked(&["entry.g_mix_base".into()], Some(1))?[0],
            g_mix_pass: st.read_f32_checked(&["entry.g_mix_pass".into()], Some(ep))?,
            g_mix_rem: st.read_f32_checked(&["entry.g_mix_rem".into()], Some(ep))?,
        })
    } else {
        None
    };

    let mut core_mixers = Vec::with_capacity(loop_cfg.core_len());
    let mut extra_core_attn: BTreeMap<(usize, usize), Box<dyn TransformerLayer>> = BTreeMap::new();
    let base_attn_layers = config.base_num_attention_layers();
    let core_attn_len = (loop_cfg.core_start..loop_cfg.core_end)
        .filter(|&i| config.layer_type(i) == LayerType::FullAttention)
        .count();

    if loop_cfg.extra_passes() > 0 {
        let ep = loop_cfg.max_passes - 1;
        let mut local_attn = 0usize;
        for core_i in 0..loop_cfg.core_len() {
            let lid = loop_cfg.core_start + core_i;
            let pfx = format!("core_steps.{core_i}");
            let mpfx = format!("core_steps.{core_i}.mixer");
            core_mixers.push(CrossPassMixerWeights {
                norm_f32: upload_f32(
                    gpu,
                    &st.read_f32_checked(
                        &[format!("{pfx}.norm.weight"), format!("{mpfx}.norm.weight")],
                        Some(width),
                    )?,
                )?,
                mix_a_f32: upload_f32(
                    gpu,
                    &st.read_f32_checked(
                        &[
                            format!("{pfx}.mix_a.weight"),
                            format!("{pfx}.mix_a"),
                            format!("{mpfx}.mix_a.weight"),
                            format!("{mpfx}.mix_a"),
                        ],
                        Some(loop_cfg.mixer_rank * width),
                    )?,
                )?,
                mix_b_f32: upload_f32(
                    gpu,
                    &st.read_f32_checked(
                        &[
                            format!("{pfx}.mix_b.weight"),
                            format!("{pfx}.mix_b"),
                            format!("{mpfx}.mix_b.weight"),
                            format!("{mpfx}.mix_b"),
                        ],
                        Some(width * loop_cfg.mixer_rank),
                    )?,
                )?,
                rank: loop_cfg.mixer_rank,
                gamma: st.read_f32_checked(
                    &[format!("{pfx}.gamma"), format!("{mpfx}.gamma")],
                    Some(1),
                )?[0],
                gamma_pass: st.read_f32_checked(
                    &[format!("{pfx}.gamma_pass"), format!("{mpfx}.gamma_pass")],
                    Some(ep),
                )?,
                gamma_rem: st.read_f32_checked(
                    &[format!("{pfx}.gamma_rem"), format!("{mpfx}.gamma_rem")],
                    Some(ep),
                )?,
                delta_kappa: st.read_f32_checked(
                    &[format!("{pfx}.delta_kappa"), format!("{mpfx}.delta_kappa")],
                    Some(1),
                )?[0],
                dkappa_pass: st.read_f32_checked(
                    &[format!("{pfx}.dkappa_pass"), format!("{mpfx}.dkappa_pass")],
                    Some(ep),
                )?,
                dkappa_rem: st.read_f32_checked(
                    &[format!("{pfx}.dkappa_rem"), format!("{mpfx}.dkappa_rem")],
                    Some(ep),
                )?,
            });

            attach_layer_loras_for_passes(
                &st,
                gpu,
                config,
                loop_cfg,
                layers[lid].as_mut(),
                &pfx,
                scratch.tmp_rank_f32,
                tmp_f32_elems,
                true,
            )?;

            if config.layer_type(lid) == LayerType::FullAttention {
                let attn_ref = layers[lid]
                    .as_any()
                    .and_then(|a| a.downcast_ref::<Qwen3AttentionLayer>())
                    .context("expected Qwen3AttentionLayer at FullAttention core layer")?;
                for pass in 1..loop_cfg.loop_passes {
                    let new_idx = base_attn_layers + (pass - 1) * core_attn_len + local_attn;
                    let cloned = attn_ref.clone_for_loop_pass(new_idx, gpu, config)?;
                    extra_core_attn.insert((pass, lid), Box::new(cloned));
                }
                local_attn += 1;
            }
        }
    }

    for coda_i in 0..loop_cfg.coda_lora_layers {
        let lid = loop_cfg.core_end + coda_i;
        let pfx = format!("coda.{coda_i}");
        attach_layer_loras_for_passes(
            &st,
            gpu,
            config,
            loop_cfg,
            layers[lid].as_mut(),
            &pfx,
            scratch.tmp_rank_f32,
            tmp_f32_elems,
            false,
        )?;
    }

    Ok(Some(Qwen4LoopRuntime {
        cfg: loop_cfg.clone(),
        entry,
        core_mixers,
        extra_core_attn,
        slot_states: Vec::new(),
        dflash_bridges,
        scratch,
    }))
}
