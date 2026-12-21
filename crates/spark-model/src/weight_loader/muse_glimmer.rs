// SPDX-License-Identifier: AGPL-3.0-only

//! Weight loader for Muse Glimmer 1.5 (`muse_glimmer`).
//!
//! Muse Glimmer 1.5 30B is a dense 52-layer causal transformer with:
//! - 3:1 sliding-window (`2048`) + global NoPE attention (`32` Q heads, `2` KV heads, `head_dim = 128`)
//! - Parameter-free unit RMSNorm on `embed_tokens`, `q`, and `k` (scaled on Q by `qk_scale_factor = 3.87`)
//! - Separate attention output gate projection (`self_attn.gate_proj`, applied via `sigmoid(gate) * attn_out`)
//! - 4 centered (`1 + w`) RMSNorms per decoder layer (`rms_norm_eps = 1e-5` pre, `post_norm_eps = 1e-8` post)
//! - Absolute-weight final `model.language_model.norm` (`x * rms * w`, `eps = 1e-5`)
//! - Pre-multiplied logit softcap: `20.0 * tanh(logits * 0.19611613513818404 / 20.0)`
//! - `W4A16_NVFP4` (`weight`/`weight_scale`/`weight_scale_2`, no `input_scale`) on `embed_tokens`,
//!   `lm_head`, and `self_attn.{q,k,v,o,gate}_proj`; `NVFP4` on `mlp.{gate,up,down}_proj`.

use anyhow::{Context, Result};
use atlas_core::config::{ModelConfig, MuseGlimmerAttnKind};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::WeightStore;

use super::ModelWeightLoader;
use crate::layer::TransformerLayer;
use crate::layers::dense_ffn::DenseFfnWeights;
use crate::layers::{DenseFfnLayer, FfnActivation, FfnComponent, Qwen3AttentionLayer};
use crate::weight_map::{
    AttentionWeights, DenseWeight, MtpWeights, QuantWeight, QuantizeCtx, dense,
    dequant_nvfp4_to_bf16, detect_nvfp4_variant, load_kv_scales, quantized_any,
};

pub struct MuseGlimmerWeightLoader;

/// Allocate a zero-filled BF16 buffer of length `len` so `common/rms_norm.cu`
/// (`out = x * (1 + w) * rms`) computes parameter-free unit RMSNorm.
fn make_unit_norm_zeros_bf16(gpu: &dyn GpuBackend, len: usize) -> Result<DenseWeight> {
    let bytes = len
        .checked_mul(2)
        .context("unit norm buffer byte count overflow")?;
    let ptr = gpu.alloc(bytes)?;
    let zeros = vec![0u8; bytes];
    gpu.copy_h2d(&zeros, ptr)?;
    Ok(DenseWeight { weight: ptr })
}

fn load_dense_or_nvfp4_bf16(
    store: &WeightStore,
    prefix: &str,
    n: usize,
    k: usize,
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    if store.contains(&format!("{prefix}.weight_scale"))
        || store.contains(&format!("{prefix}.weight_packed"))
    {
        dequant_nvfp4_to_bf16(store, prefix, n, k, gpu)
    } else {
        dense(store, &format!("{prefix}.weight"))
    }
}

impl ModelWeightLoader for MuseGlimmerWeightLoader {
    fn supports_tp(&self) -> bool {
        // Milestone 1 targets single-DGX-Spark serving (`tp_world_size == 1`).
        false
    }

    fn load_layers(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        layer_kv_dtypes: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>> {
        let mg = config
            .muse_glimmer
            .as_ref()
            .context("muse_glimmer weight loader requires ModelConfig::muse_glimmer")?;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let nq = config.num_attention_heads;
        let nkv = config.num_key_value_heads;
        let hd = config.head_dim;
        let q_dim = nq
            .checked_mul(hd)
            .context("muse_glimmer q_dim overflows usize")?;
        let kv_dim = nkv
            .checked_mul(hd)
            .context("muse_glimmer kv_dim overflows usize")?;

        let variant = detect_nvfp4_variant(store, config);
        tracing::info!(
            "Muse Glimmer 1.5 NVFP4 variant: {variant:?} (layers={}, H={h}, I={inter}, nq={nq}, nkv={nkv}, hd={hd})",
            config.num_hidden_layers
        );

        let absmax_k = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
        let quantize_k = gpu
            .kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4_weight_rne")
            .or_else(|_| gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4"))?;
        let stream = gpu.default_stream();
        let qctx = QuantizeCtx {
            absmax_k,
            quantize_k,
            stream,
        };

        // Shared zero-filled BF16 weight for parameter-free unit Q/K RMSNorm.
        let unit_qk_norm = make_unit_norm_zeros_bf16(gpu, hd)?;
        let attn_scale = mg.qk_scale_factor / (hd as f32).sqrt();
        let shared_splitk =
            crate::layers::shared_splitk::SharedSplitkWorkspace::for_max_n(h.max(inter));
        let transpose_ffn = crate::layers::ffn_m16_transposed_enabled();
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let flashinfer_ffn = crate::layers::prefill_ffn_flashinfer_enabled()?;

        let mut layers: Vec<Box<dyn TransformerLayer>> =
            Vec::with_capacity(config.num_hidden_layers);

        for i in 0..config.num_hidden_layers {
            let lp = config.layer_prefix(i);
            let p = format!("{lp}.self_attn");

            let input_norm = dense(store, &format!("{lp}.input_layernorm.weight"))?;
            let pre_ffn_norm = dense(store, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let post_attn_out_norm =
                dense(store, &format!("{lp}.post_attention_layernorm.weight"))?;
            let post_ffn_out_norm =
                dense(store, &format!("{lp}.post_feedforward_layernorm.weight"))?;

            let q_nvfp4 =
                quantized_any(store, &format!("{p}.q_proj"), q_dim, h, gpu, variant, qctx)?;
            let k_nvfp4 =
                quantized_any(store, &format!("{p}.k_proj"), kv_dim, h, gpu, variant, qctx)?;
            let v_nvfp4 =
                quantized_any(store, &format!("{p}.v_proj"), kv_dim, h, gpu, variant, qctx)?;
            let o_nvfp4 =
                quantized_any(store, &format!("{p}.o_proj"), h, q_dim, gpu, variant, qctx)?;
            let attn_gate_nvfp4 = quantized_any(
                store,
                &format!("{p}.gate_proj"),
                q_dim,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let (k_scale, v_scale) = load_kv_scales(store, &p, gpu);

            let attn = AttentionWeights {
                q_proj: DenseWeight {
                    weight: DevicePtr::NULL,
                },
                k_proj: DenseWeight {
                    weight: DevicePtr::NULL,
                },
                v_proj: DenseWeight {
                    weight: DevicePtr::NULL,
                },
                o_proj: o_nvfp4,
                q_norm: unit_qk_norm,
                k_norm: unit_qk_norm,
                q_norm_full: None,
                k_norm_full: None,
                k_scale,
                v_scale,
            };

            let gate_proj = quantized_any(
                store,
                &format!("{lp}.mlp.gate_proj"),
                inter,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let up_proj = quantized_any(
                store,
                &format!("{lp}.mlp.up_proj"),
                inter,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let down_proj = quantized_any(
                store,
                &format!("{lp}.mlp.down_proj"),
                h,
                inter,
                gpu,
                variant,
                qctx,
            )?;
            let mut ffn_layer = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj,
                    up_proj,
                    down_proj,
                },
                FfnActivation::SiLU,
                gpu,
            )?;
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            if flashinfer_ffn {
                ffn_layer.prepare_flashinfer_prefill(gpu, i, h, inter)?;
            }
            if transpose_ffn {
                let gate_t = ffn_layer.weights.gate_proj.transpose_for_gemm_cached(
                    gpu,
                    inter,
                    h,
                    &format!("L{i}.mlp.gate_proj.t"),
                )?;
                let up_t = ffn_layer.weights.up_proj.transpose_for_gemm_cached(
                    gpu,
                    inter,
                    h,
                    &format!("L{i}.mlp.up_proj.t"),
                )?;
                let down_t = ffn_layer.weights.down_proj.transpose_for_gemm_cached(
                    gpu,
                    h,
                    inter,
                    &format!("L{i}.mlp.down_proj.t"),
                )?;
                ffn_layer.set_transposed_weights(gate_t, up_t, down_t);
                ffn_layer.alloc_splitk_workspace(gpu, h.max(inter) as u32, Some(&shared_splitk))?;
            }

            let layer_kv_dtype = layer_kv_dtypes
                .get(i)
                .copied()
                .unwrap_or(KvCacheDtype::Bf16);
            let mut layer = Qwen3AttentionLayer::new_ungated(
                input_norm,
                attn,
                pre_ffn_norm,
                FfnComponent::Dense(ffn_layer),
                i,
                Some(q_nvfp4),
                Some(k_nvfp4),
                Some(v_nvfp4),
                gpu,
                layer_kv_dtype,
                config.fp8_kv_calibration_tokens,
                config,
            )?;
            layer.set_attn_scale_override(attn_scale);
            layer.set_post_sublayer_norms(post_attn_out_norm, post_ffn_out_norm);
            layer.set_post_norm_eps(mg.post_norm_eps);
            if transpose_ffn {
                let qt = q_nvfp4.transpose_for_gemm_cached(
                    gpu,
                    q_dim,
                    h,
                    &format!("L{i}.self_attn.q_proj.t"),
                )?;
                let kt = k_nvfp4.transpose_for_gemm_cached(
                    gpu,
                    kv_dim,
                    h,
                    &format!("L{i}.self_attn.k_proj.t"),
                )?;
                let vt = v_nvfp4.transpose_for_gemm_cached(
                    gpu,
                    kv_dim,
                    h,
                    &format!("L{i}.self_attn.v_proj.t"),
                )?;
                let ot = layer.attn.o_proj.transpose_for_gemm_cached(
                    gpu,
                    h,
                    q_dim,
                    &format!("L{i}.self_attn.o_proj.t"),
                )?;
                let gate_t = attn_gate_nvfp4.transpose_for_gemm_cached(
                    gpu,
                    q_dim,
                    h,
                    &format!("L{i}.self_attn.gate_proj.t"),
                )?;
                layer.set_prefill_weights(Some(qt), Some(kt), Some(vt), Some(ot));
                layer.alloc_qkv_splitk_workspace(
                    gpu,
                    q_dim.max(kv_dim).max(h) as u32,
                    Some(&shared_splitk),
                )?;
                layer.set_attn_gate_proj(QuantWeight::Nvfp4(attn_gate_nvfp4), Some(gate_t));
            } else {
                layer.set_attn_gate_proj(QuantWeight::Nvfp4(attn_gate_nvfp4), None);
            }

            if mg.is_no_rope(i) {
                layer.set_rope_overrides(0.0, hd as u32);
            } else {
                let theta = mg
                    .layer_rope_theta
                    .get(i)
                    .copied()
                    .unwrap_or(config.rope_theta) as f32;
                layer.set_rope_overrides(theta, hd as u32);
            }
            if mg.attn_kind(i) == MuseGlimmerAttnKind::Sliding && config.sliding_window > 0 {
                layer.set_sliding_window(Some(config.sliding_window));
            } else {
                layer.set_sliding_window(None);
            }

            layers.push(Box::new(layer));
            if (i + 1) % 13 == 0 || i + 1 == config.num_hidden_layers {
                tracing::info!(
                    "Muse Glimmer 1.5: loaded {}/{} layers",
                    i + 1,
                    config.num_hidden_layers
                );
            }
        }
        gpu.synchronize(stream)?;
        Ok(layers)
    }

    fn load_embedding(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        let prefix = format!("{}.embed_tokens", config.weight_prefix);
        load_dense_or_nvfp4_bf16(store, &prefix, config.vocab_size, config.hidden_size, gpu)
    }

    fn load_final_norm(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        dense(store, &format!("{}.norm.weight", config.weight_prefix))
    }

    fn load_lm_head(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        for prefix in [
            "lm_head",
            "model.lm_head",
            "language_model.lm_head",
            "model.language_model.lm_head",
        ] {
            if store.contains(&format!("{prefix}.weight"))
                || store.contains(&format!("{prefix}.weight_packed"))
            {
                return load_dense_or_nvfp4_bf16(
                    store,
                    prefix,
                    config.vocab_size,
                    config.hidden_size,
                    gpu,
                );
            }
        }
        self.load_embedding(store, config, gpu)
    }

    fn load_mtp_weights(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<MtpWeights>> {
        // Muse Glimmer 1.5 uses an external DFlash-2 assistant, not built-in MTP.
        Ok(None)
    }

    fn kv_layer_dims(&self, config: &ModelConfig) -> Vec<(usize, usize)> {
        vec![(config.num_key_value_heads, config.head_dim); config.num_hidden_layers]
    }
}
