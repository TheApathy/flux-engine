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

use std::sync::Arc;

use anyhow::{Context, Result};
use atlas_core::config::{ModelConfig, MuseGlimmerAttnKind};
use atlas_quant::tans::TANS_WARP_LANES;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::ModelWeightLoader;
use crate::layer::TransformerLayer;
use crate::layers::dense_ffn::DenseFfnWeights;
use crate::layers::{DenseFfnLayer, FfnActivation, FfnComponent, Qwen3AttentionLayer};
use crate::weight_map::{
    AttentionWeights, DenseWeight, LosslessPrefillScratch, MtpWeights, Nvfp4Variant, QuantWeight,
    QuantizeCtx, QuantizedWeight, dense, dequant_nvfp4_to_bf16, detect_nvfp4_variant,
    load_kv_scales, quantized_any, tans_bf16_dense_enabled,
};

pub struct MuseGlimmerWeightLoader;

/// Candidate `lm_head` tensor prefixes across raw, wrapped, and multimodal
/// HuggingFace checkpoints.
const LM_HEAD_PREFIXES: [&str; 4] = [
    "lm_head",
    "model.lm_head",
    "language_model.lm_head",
    "model.language_model.lm_head",
];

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

/// Exact single-projection scratch slab capacity for a dense FFN (`max(inter*h, h*inter)*2`).
fn dense_ffn_tans_scratch_bytes(h: usize, inter: usize) -> Result<usize> {
    let gate_up = LosslessPrefillScratch::required_bf16_bytes(inter, h)?;
    let down = LosslessPrefillScratch::required_bf16_bytes(h, inter)?;
    Ok(gate_up.max(down))
}

/// Total uncompressed BF16 byte footprint across `gate_proj`, `up_proj`, and `down_proj`.
fn dense_ffn_raw_bf16_bytes(h: usize, inter: usize) -> Result<usize> {
    let gate_up = LosslessPrefillScratch::required_bf16_bytes(inter, h)?;
    let down = LosslessPrefillScratch::required_bf16_bytes(h, inter)?;
    gate_up
        .checked_mul(2)
        .and_then(|b| b.checked_add(down))
        .context("dense FFN raw BF16 byte total overflows usize")
}

/// Return raw BF16 `(gate_proj, up_proj, down_proj)` device handles when every FFN projection
/// in `store` for `layer_prefix` is an unquantized `WeightDtype::BF16` tensor with exact
/// `tANS-BF16`-aligned shapes (`h`, `inter` multiples of 32) and distinct non-null pointers.
fn pure_bf16_dense_ffn_weights(
    store: &WeightStore,
    layer_prefix: &str,
    h: usize,
    inter: usize,
) -> Option<(DenseWeight, DenseWeight, DenseWeight)> {
    if h < TANS_WARP_LANES
        || !h.is_multiple_of(TANS_WARP_LANES)
        || inter < TANS_WARP_LANES
        || !inter.is_multiple_of(TANS_WARP_LANES)
    {
        return None;
    }

    let lookup = |name: &str, exp_n: usize, exp_k: usize| -> Option<DenseWeight> {
        let proj_prefix = format!("{layer_prefix}.mlp.{name}");
        if store.contains(&format!("{proj_prefix}.weight_packed"))
            || store.contains(&format!("{proj_prefix}.weight_scale"))
            || store.contains(&format!("{proj_prefix}.weight_scale_inv"))
            || store.contains(&format!("{proj_prefix}.weight_scale_2"))
            || store.contains(&format!("{proj_prefix}.weight_global_scale"))
        {
            return None;
        }
        let tensor = store.get(&format!("{proj_prefix}.weight")).ok()?;
        if tensor.dtype != WeightDtype::BF16
            || tensor.shape.as_slice() != [exp_n, exp_k]
            || tensor.ptr.is_null()
        {
            return None;
        }
        Some(DenseWeight { weight: tensor.ptr })
    };

    let gate = lookup("gate_proj", inter, h)?;
    let up = lookup("up_proj", inter, h)?;
    let down = lookup("down_proj", h, inter)?;
    if gate.weight == up.weight || gate.weight == down.weight || up.weight == down.weight {
        return None;
    }
    Some((gate, up, down))
}

/// Model-wide shared prefill scratch slab and aggregate compression telemetry for
/// `ATLAS_TANS_BF16_DENSE=1`.
#[derive(Default)]
struct TansBf16DenseLoadState {
    scratch: Option<Arc<LosslessPrefillScratch>>,
    layers_compressed: usize,
    raw_bytes_total: usize,
    compressed_bytes_total: usize,
    saved_bytes_total: usize,
}

impl TansBf16DenseLoadState {
    fn ensure_scratch(
        &mut self,
        gpu: &dyn GpuBackend,
        h: usize,
        inter: usize,
    ) -> Result<Arc<LosslessPrefillScratch>> {
        if let Some(existing) = self.scratch.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let cap = dense_ffn_tans_scratch_bytes(h, inter)?;
        let scratch = Arc::new(LosslessPrefillScratch::new(gpu, cap)?);
        self.scratch = Some(Arc::clone(&scratch));
        Ok(scratch)
    }

    fn record_layer(&mut self, raw_layer_bytes: usize, saved_bytes: usize) {
        let compressed_layer_bytes = raw_layer_bytes.saturating_sub(saved_bytes);
        self.layers_compressed += 1;
        self.raw_bytes_total = self.raw_bytes_total.saturating_add(raw_layer_bytes);
        self.compressed_bytes_total = self
            .compressed_bytes_total
            .saturating_add(compressed_layer_bytes);
        self.saved_bytes_total = self.saved_bytes_total.saturating_add(saved_bytes);
    }

    fn effective_bpw(&self) -> f64 {
        let total_weights = self.raw_bytes_total / 2;
        if total_weights == 0 {
            return 0.0;
        }
        (self.compressed_bytes_total as f64 * 8.0) / (total_weights as f64)
    }

    fn log_summary(&self) {
        if self.layers_compressed == 0 {
            return;
        }
        let bpw = self.effective_bpw();
        let freed_mib = self.saved_bytes_total as f64 / (1024.0 * 1024.0);
        let scratch_mib = self
            .scratch
            .as_ref()
            .map_or(0.0, |s| s.capacity_bytes() as f64 / (1024.0 * 1024.0));
        tracing::info!(
            layers = self.layers_compressed,
            bpw = format_args!("{bpw:.2}"),
            freed_mib = format_args!("{freed_mib:.1}"),
            scratch_mib = format_args!("{scratch_mib:.1}"),
            scratch_cublaslt = crate::layers::ops::tans_scratch_cublas_default(),
            "Muse Glimmer 1.5: lossless tANS-BF16 dense FFN compression complete (raw BF16 buffers freed, 1 shared prefill scratch slab)"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained dense FFN tANS-BF16 builder keeping loader loop concise and unit-testable"
)]
fn try_build_tans_bf16_dense_ffn(
    store: &WeightStore,
    layer_prefix: &str,
    layer_idx: usize,
    h: usize,
    inter: usize,
    gpu: &dyn GpuBackend,
    enabled: bool,
    variant: Nvfp4Variant,
    state: &mut TansBf16DenseLoadState,
) -> Result<Option<DenseFfnLayer>> {
    if !enabled {
        return Ok(None);
    }
    let Some((gate_bf16, up_bf16, down_bf16)) =
        pure_bf16_dense_ffn_weights(store, layer_prefix, h, inter)
    else {
        if layer_idx == 0 {
            tracing::info!(
                layer = layer_idx,
                ?variant,
                "Muse Glimmer 1.5: ATLAS_TANS_BF16_DENSE=1 skipped on quantized FFN weights; keeping native quantized path"
            );
        } else {
            tracing::debug!(
                layer = layer_idx,
                ?variant,
                "Muse Glimmer 1.5: ATLAS_TANS_BF16_DENSE=1 skipped on non-BF16 FFN layer"
            );
        }
        return Ok(None);
    };

    let scratch = state.ensure_scratch(gpu, h, inter)?;
    let mut ffn_layer = DenseFfnLayer::new_with_activation(
        DenseFfnWeights {
            gate_proj: QuantizedWeight::null(),
            up_proj: QuantizedWeight::null(),
            down_proj: QuantizedWeight::null(),
        },
        FfnActivation::SiLU,
        gpu,
    )?;
    ffn_layer.set_bf16_weights(gate_bf16, up_bf16, down_bf16);
    ffn_layer.set_tans_scratch_cublas(crate::layers::ops::tans_scratch_cublas_default());
    let saved_bytes = ffn_layer
        .compress_bf16_weights_to_tans_releasing_with(gpu, h, inter, scratch, |raw_bf16| {
            let mut first_err: Option<anyhow::Error> = None;
            for (proj, ptr) in [
                ("down_proj", raw_bf16.down_proj.weight),
                ("up_proj", raw_bf16.up_proj.weight),
                ("gate_proj", raw_bf16.gate_proj.weight),
            ] {
                let name = format!("{layer_prefix}.mlp.{proj}.weight");
                if let Err(err) = store.release_consumed_alias(&name, ptr, WeightDtype::BF16, gpu)
                    && first_err.is_none()
                {
                    first_err = Some(err);
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })
        .with_context(|| {
            format!(
                "compressing Muse Glimmer BF16 FFN layer {layer_idx} ({layer_prefix}) to tANS-BF16"
            )
        })?;
    let raw_layer_bytes = dense_ffn_raw_bf16_bytes(h, inter)?;
    state.record_layer(raw_layer_bytes, saved_bytes);
    Ok(Some(ffn_layer))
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
        let tans_bf16_dense = tans_bf16_dense_enabled();
        let mut tans_state = TansBf16DenseLoadState::default();
        let mut w4a4_sk3_summary = crate::layers::ops::W4a4DecodeSk3LoadSummary::default();

        let mut eym_sidecar = crate::weight_map::eym_sidecar::EymSpikeSidecar::load_from_env(gpu)?;
        let eym_scratch = match eym_sidecar.as_ref() {
            Some(sidecar) => match crate::weight_map::eym_sidecar::EymSpikeScratch::new(
                gpu,
                crate::weight_map::eym_sidecar::EYM_SPIKE_DEFAULT_MAX_M,
                sidecar.max_rank(),
            ) {
                Ok(scratch) => Some(Arc::new(scratch)),
                Err(err) => {
                    if let Some(sc) = eym_sidecar.take() {
                        sc.free_unclaimed(gpu);
                    }
                    return Err(err);
                }
            },
            None => None,
        };
        let mut attached_o_eym = 0usize;
        let mut attached_down_eym = 0usize;

        let mut layers: Vec<Box<dyn TransformerLayer>> =
            Vec::with_capacity(config.num_hidden_layers);

        let load_layers_res: Result<()> = (|| {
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

                let mut ffn_layer = if let Some(tans_ffn) = try_build_tans_bf16_dense_ffn(
                    store,
                    &lp,
                    i,
                    h,
                    inter,
                    gpu,
                    tans_bf16_dense,
                    variant,
                    &mut tans_state,
                )? {
                    tans_ffn
                } else {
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
                        ffn_layer.alloc_splitk_workspace(
                            gpu,
                            h.max(inter) as u32,
                            Some(&shared_splitk),
                        )?;
                    }
                    ffn_layer
                };
                if let (Some(sidecar), Some(scratch)) = (eym_sidecar.as_mut(), eym_scratch.as_ref())
                    && let Some(spike) =
                        sidecar.claim_for_module(&format!("{lp}.mlp.down_proj"), h, inter)?
                {
                    ffn_layer.set_down_proj_eym(spike, Arc::clone(scratch));
                    attached_down_eym += 1;
                }
                w4a4_sk3_summary.record(ffn_layer.prepare_w4a4_decode_sk3_at_load(
                    gpu,
                    h as u32,
                    inter as u32,
                ));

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
                if let (Some(sidecar), Some(scratch)) = (eym_sidecar.as_mut(), eym_scratch.as_ref())
                    && let Some(spike) =
                        sidecar.claim_for_module(&format!("{lp}.self_attn.o_proj"), h, q_dim)?
                {
                    layer.set_o_proj_eym(spike, Arc::clone(scratch));
                    attached_o_eym += 1;
                }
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
            Ok(())
        })();
        if let Err(err) = load_layers_res {
            if let Some(sidecar) = eym_sidecar.take() {
                let _ = sidecar.free_unclaimed(gpu);
            }
            return Err(err);
        }
        tans_state.log_summary();
        w4a4_sk3_summary.log_summary("muse_glimmer");
        if let Some(sidecar) = eym_sidecar.take() {
            let max_rank = sidecar.max_rank();
            let freed_unclaimed = sidecar.free_unclaimed(gpu);
            tracing::info!(
                "Muse Glimmer 1.5: attached EYM spike sidecar to {attached_o_eym} o_proj + {attached_down_eym} down_proj layers (max_rank={max_rank}, freed_unclaimed={freed_unclaimed})",
            );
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
        for prefix in LM_HEAD_PREFIXES {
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

    fn load_lm_head_nvfp4(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<QuantizedWeight>> {
        for prefix in LM_HEAD_PREFIXES {
            if store.contains(&format!("{prefix}.weight_scale"))
                || store.contains(&format!("{prefix}.weight_packed"))
            {
                let variant = detect_nvfp4_variant(store, config);
                let absmax_k = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
                let quantize_k = gpu
                    .kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4_weight_rne")
                    .or_else(|_| gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4"))?;
                let qctx = QuantizeCtx {
                    absmax_k,
                    quantize_k,
                    stream: gpu.default_stream(),
                };
                let weight = quantized_any(
                    store,
                    prefix,
                    config.vocab_size,
                    config.hidden_size,
                    gpu,
                    variant,
                    qctx,
                )?;
                return Ok(Some(weight));
            }
            if store.contains(&format!("{prefix}.weight")) {
                // BF16 `lm_head` present without NVFP4 scales: fall back to `load_lm_head`.
                return Ok(None);
            }
        }
        Ok(None)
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use atlas_core::config::ModelConfig;
    use spark_runtime::gpu::GpuBackend;
    use spark_runtime::gpu::mock::MockGpuBackend;
    use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

    use super::MuseGlimmerWeightLoader;
    use crate::weight_loader::ModelWeightLoader;

    fn test_config(vocab_size: usize, hidden_size: usize) -> ModelConfig {
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "muse_glimmer".to_string();
        cfg.vocab_size = vocab_size;
        cfg.hidden_size = hidden_size;
        cfg.quantization_config = None;
        cfg
    }

    #[test]
    fn load_lm_head_nvfp4_loads_modelopt_nvfp4_zero_copy() {
        let gpu = MockGpuBackend::new();
        let vocab = 64;
        let hidden = 32;
        let cfg = test_config(vocab, hidden);

        let weight_ptr = gpu.alloc(vocab * (hidden / 2)).expect("alloc packed");
        let scale_ptr = gpu.alloc(vocab * (hidden / 16)).expect("alloc scales");
        let scale2_ptr = gpu.alloc(4).expect("alloc scale2");
        gpu.copy_h2d(&0.125_f32.to_le_bytes(), scale2_ptr)
            .expect("upload scale2");

        let mut map = HashMap::new();
        map.insert(
            "model.language_model.lm_head.weight".to_string(),
            WeightTensor {
                ptr: weight_ptr,
                shape: vec![vocab, hidden / 2],
                dtype: WeightDtype::UInt8,
            },
        );
        map.insert(
            "model.language_model.lm_head.weight_scale".to_string(),
            WeightTensor {
                ptr: scale_ptr,
                shape: vec![vocab, hidden / 16],
                dtype: WeightDtype::FP8E4M3,
            },
        );
        map.insert(
            "model.language_model.lm_head.weight_scale_2".to_string(),
            WeightTensor {
                ptr: scale2_ptr,
                shape: vec![1],
                dtype: WeightDtype::FP32,
            },
        );
        let store = WeightStore::from_map(map);

        let allocs_before = gpu.alloc_count();
        let launches_before = gpu.launch_count();
        let loaded = MuseGlimmerWeightLoader
            .load_lm_head_nvfp4(&store, &cfg, &gpu)
            .expect("direct NVFP4 lm_head load")
            .expect("expected Some(QuantizedWeight)");

        assert_eq!(loaded.weight, weight_ptr);
        assert_eq!(loaded.weight_scale, scale_ptr);
        assert!((loaded.weight_scale_2 - 0.125_f32).abs() < 1e-6);
        assert!(loaded.input_scale.is_null());
        assert_eq!(
            gpu.alloc_count(),
            allocs_before,
            "direct NVFP4 load must not allocate a BF16 dequant buffer"
        );
        assert_eq!(
            gpu.launch_count(),
            launches_before,
            "direct NVFP4 load must not launch re-quantization kernels"
        );
    }

    #[test]
    fn load_lm_head_nvfp4_returns_none_for_bf16_or_tied_lm_head() {
        let gpu = MockGpuBackend::new();
        let vocab = 64;
        let hidden = 32;
        let cfg = test_config(vocab, hidden);

        let bf16_ptr = gpu.alloc(vocab * hidden * 2).expect("alloc bf16");
        let mut bf16_map = HashMap::new();
        bf16_map.insert(
            "lm_head.weight".to_string(),
            WeightTensor {
                ptr: bf16_ptr,
                shape: vec![vocab, hidden],
                dtype: WeightDtype::BF16,
            },
        );
        let bf16_store = WeightStore::from_map(bf16_map);
        assert!(
            MuseGlimmerWeightLoader
                .load_lm_head_nvfp4(&bf16_store, &cfg, &gpu)
                .expect("bf16 fallback")
                .is_none()
        );

        let tied_store = WeightStore::from_map(HashMap::new());
        assert!(
            MuseGlimmerWeightLoader
                .load_lm_head_nvfp4(&tied_store, &cfg, &gpu)
                .expect("tied fallback")
                .is_none()
        );
    }

    fn make_synthetic_bf16_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed;
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bucket = ((x >> 56) & 0x7) as u16;
            let exp: u16 = match bucket {
                0..=3 => 122,
                4..=5 => 123,
                6 => 121,
                _ => 124,
            };
            let sign = ((x >> 63) & 1) as u16;
            let mant = ((x >> 48) & 0x7F) as u16;
            let bits = (sign << 15) | (exp << 7) | mant;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    #[test]
    fn tans_bf16_dense_scratch_sizing_and_eligibility_predicate() {
        use super::{
            dense_ffn_raw_bf16_bytes, dense_ffn_tans_scratch_bytes, pure_bf16_dense_ffn_weights,
        };
        use spark_runtime::gpu::DevicePtr;

        assert_eq!(
            dense_ffn_tans_scratch_bytes(64, 128).expect("scratch bytes"),
            128 * 64 * 2
        );
        assert_eq!(
            dense_ffn_raw_bf16_bytes(64, 128).expect("raw bytes"),
            3 * 128 * 64 * 2
        );
        assert!(dense_ffn_tans_scratch_bytes(0, 128).is_err());
        assert!(dense_ffn_tans_scratch_bytes(usize::MAX, 64).is_err());

        let gpu = MockGpuBackend::new();
        let h = 256usize;
        let inter = 512usize;
        let g_ptr = gpu.alloc(inter * h * 2).expect("g");
        let u_ptr = gpu.alloc(inter * h * 2).expect("u");
        let d_ptr = gpu.alloc(h * inter * 2).expect("d");
        let scale_ptr = gpu.alloc(64).expect("scale");

        let make_base = || {
            HashMap::from([
                (
                    "L0.mlp.gate_proj.weight".to_string(),
                    WeightTensor {
                        ptr: g_ptr,
                        shape: vec![inter, h],
                        dtype: WeightDtype::BF16,
                    },
                ),
                (
                    "L0.mlp.up_proj.weight".to_string(),
                    WeightTensor {
                        ptr: u_ptr,
                        shape: vec![inter, h],
                        dtype: WeightDtype::BF16,
                    },
                ),
                (
                    "L0.mlp.down_proj.weight".to_string(),
                    WeightTensor {
                        ptr: d_ptr,
                        shape: vec![h, inter],
                        dtype: WeightDtype::BF16,
                    },
                ),
            ])
        };

        let bf16_store = WeightStore::from_map(make_base());
        let (g, u, d) =
            pure_bf16_dense_ffn_weights(&bf16_store, "L0", h, inter).expect("pure bf16 eligible");
        assert_eq!((g.weight, u.weight, d.weight), (g_ptr, u_ptr, d_ptr));

        // Unaligned dims fail eligibility.
        assert!(pure_bf16_dense_ffn_weights(&bf16_store, "L0", 48, inter).is_none());
        assert!(pure_bf16_dense_ffn_weights(&bf16_store, "L0", h, 96).is_none());

        // Quantized markers (NVFP4 / FP8) disqualify eligibility.
        for suffix in [
            "weight_scale",
            "weight_packed",
            "weight_scale_inv",
            "weight_scale_2",
            "weight_global_scale",
        ] {
            let mut m = make_base();
            m.insert(
                format!("L0.mlp.gate_proj.{suffix}"),
                WeightTensor {
                    ptr: scale_ptr,
                    shape: vec![1],
                    dtype: WeightDtype::FP32,
                },
            );
            let q_store = WeightStore::from_map(m);
            assert!(
                pure_bf16_dense_ffn_weights(&q_store, "L0", h, inter).is_none(),
                "suffix {suffix} must disqualify pure BF16"
            );
        }

        // Duplicate / aliased or NULL pointers disqualify eligibility.
        let mut aliased = make_base();
        aliased.get_mut("L0.mlp.up_proj.weight").expect("up").ptr = g_ptr;
        assert!(
            pure_bf16_dense_ffn_weights(&WeightStore::from_map(aliased), "L0", h, inter).is_none()
        );

        let mut null_map = make_base();
        null_map
            .get_mut("L0.mlp.down_proj.weight")
            .expect("down")
            .ptr = DevicePtr::NULL;
        assert!(
            pure_bf16_dense_ffn_weights(&WeightStore::from_map(null_map), "L0", h, inter).is_none()
        );
    }

    #[test]
    fn tans_bf16_dense_shares_one_scratch_slab_frees_raw_bf16_and_skips_quantized() {
        use std::sync::Arc;

        use super::{TansBf16DenseLoadState, try_build_tans_bf16_dense_ffn};
        use crate::weight_map::Nvfp4Variant;

        let gpu = MockGpuBackend::new();
        let h = 256usize;
        let inter = 512usize;

        let mut map = HashMap::new();
        let mut raw_ptrs = Vec::new();
        for layer in 0..3usize {
            for (proj, rows, cols, seed) in [
                ("gate_proj", inter, h, 10 + layer as u64),
                ("up_proj", inter, h, 20 + layer as u64),
                ("down_proj", h, inter, 30 + layer as u64),
            ] {
                let bytes = make_synthetic_bf16_bytes(seed, rows * cols);
                let ptr = gpu.alloc(bytes.len()).expect("alloc raw bf16");
                gpu.copy_h2d(&bytes, ptr).expect("upload raw bf16");
                raw_ptrs.push(ptr);
                map.insert(
                    format!("model.layers.{layer}.mlp.{proj}.weight"),
                    WeightTensor {
                        ptr,
                        shape: vec![rows, cols],
                        dtype: WeightDtype::BF16,
                    },
                );
            }
        }
        let store = WeightStore::from_map(map);

        // Disabled (default OFF): zero scratch allocation, returns Ok(None).
        let mut off_state = TansBf16DenseLoadState::default();
        let allocs_before = gpu.alloc_count();
        assert!(
            try_build_tans_bf16_dense_ffn(
                &store,
                "model.layers.0",
                0,
                h,
                inter,
                &gpu,
                false,
                Nvfp4Variant::Bf16Raw,
                &mut off_state,
            )
            .expect("disabled no-op")
            .is_none()
        );
        assert!(off_state.scratch.is_none());
        assert_eq!(gpu.alloc_count(), allocs_before);

        // Enabled on pure BF16 checkpoint across 3 layers: ONE shared scratch, raw BF16 freed.
        let mut on_state = TansBf16DenseLoadState::default();
        let mut first_scratch = None;
        for layer in 0..3usize {
            let built = try_build_tans_bf16_dense_ffn(
                &store,
                &format!("model.layers.{layer}"),
                layer,
                h,
                inter,
                &gpu,
                true,
                Nvfp4Variant::Bf16Raw,
                &mut on_state,
            )
            .expect("compress bf16 layer")
            .expect("expected Some(DenseFfnLayer)");
            assert!(built.has_tans_bf16());
            assert!(built.has_tans_bf16_prefill());
            assert_eq!(
                built.tans_scratch_cublas,
                crate::layers::ops::tans_scratch_cublas_default(),
                "loader must select the scratch GEMM route"
            );
            let cur = on_state.scratch.as_ref().expect("shared scratch allocated");
            match first_scratch.as_ref() {
                None => first_scratch = Some(Arc::clone(cur)),
                Some(first) => assert!(Arc::ptr_eq(first, cur), "must share one scratch slab"),
            }
        }
        assert_eq!(on_state.layers_compressed, 3);
        assert_eq!(on_state.raw_bytes_total, 3 * 3 * inter * h * 2);
        assert!(on_state.saved_bytes_total > 0);
        assert!(on_state.effective_bpw() < 16.0);
        for ptr in raw_ptrs {
            assert!(
                gpu.read_alloc(ptr).is_none(),
                "raw BF16 weight buffer {ptr:?} should have been freed"
            );
        }
        for layer in 0..3usize {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("model.layers.{layer}.mlp.{proj}.weight");
                assert!(
                    !store.contains(&name),
                    "WeightStore must tombstone consumed tensor {name} (L1)"
                );
                assert!(
                    store.get(&name).is_err(),
                    "WeightStore::get must fail closed on consumed tensor {name} (L1)"
                );
            }
        }
        assert_eq!(gpu.invalid_free_count(), 0);

        // Quantized checkpoint with flag enabled skips gracefully with zero scratch allocation.
        let q_ptr = gpu.alloc(inter * h / 2).expect("q_ptr");
        let q_store = WeightStore::from_map(HashMap::from([(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            WeightTensor {
                ptr: q_ptr,
                shape: vec![inter, h / 2],
                dtype: WeightDtype::UInt8,
            },
        )]));
        let mut q_state = TansBf16DenseLoadState::default();
        assert!(
            try_build_tans_bf16_dense_ffn(
                &q_store,
                "model.layers.0",
                0,
                h,
                inter,
                &gpu,
                true,
                Nvfp4Variant::Standard,
                &mut q_state,
            )
            .expect("quantized skip")
            .is_none()
        );
        assert!(q_state.scratch.is_none());
        assert_eq!(q_state.layers_compressed, 0);
    }
}
