// SPDX-License-Identifier: AGPL-3.0-only

use std::cell::RefCell;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use atlas_quant::tans::TANS_WARP_LANES;
use spark_runtime::gpu::{GpuBackend, KernelHandle};
use spark_runtime::weights::{WeightDtype, WeightStore};

use crate::layers::dense_ffn::{DenseFfnQtipSession, DenseFfnWeights, SharedE2m1Scratch};
use crate::layers::shared_splitk::SharedSplitkWorkspace;
use crate::layers::{DenseFfnLayer, FfnComponent};
use crate::memlean::DenseLoadPlan;
use crate::weight_map::w3_sidecar::{W3SidecarRequest, W3SidecarSession};
use crate::weight_map::{
    DenseWeight, LosslessPrefillScratch, Nvfp4Variant, QuantizedWeight, load_dense_ffn,
    tans_bf16_dense_enabled,
};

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
            "Qwen3.5 dense: lossless tANS-BF16 dense FFN compression complete (raw BF16 buffers freed, 1 shared prefill scratch slab)"
        );
    }
}

pub(super) struct DenseFfnLoadContext<'a> {
    store: &'a WeightStore,
    config: &'a ModelConfig,
    gpu: &'a dyn GpuBackend,
    variant: Nvfp4Variant,
    absmax_k: KernelHandle,
    quantize_k: KernelHandle,
    stream: u64,
    flashinfer_requested: bool,
    lean: DenseLoadPlan,
    /// `ATLAS_MEMLEAN_SHARED_SCRATCH`: the activation arena every layer adopts.
    shared_scratch: Option<SharedE2m1Scratch>,
    /// `ATLAS_MEMLEAN_SHARED_SCRATCH`: the model's one split-K workspace.
    shared_splitk: Option<&'a SharedSplitkWorkspace>,
    /// `ATLAS_TANS_BF16_DENSE=1` gate sampled once per model load.
    tans_bf16_dense: bool,
    /// Lazy model-wide shared [`LosslessPrefillScratch`] slab + aggregate compression counters.
    tans_state: RefCell<TansBf16DenseLoadState>,
    /// Per-model load-time `ATLAS_W4A4_DECODE_SK3` route summary counters.
    w4a4_sk3_summary: RefCell<crate::layers::ops::W4a4DecodeSk3LoadSummary>,
}

impl<'a> DenseFfnLoadContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        store: &'a WeightStore,
        config: &'a ModelConfig,
        gpu: &'a dyn GpuBackend,
        variant: Nvfp4Variant,
        absmax_k: KernelHandle,
        quantize_k: KernelHandle,
        stream: u64,
        flashinfer_requested: bool,
        lean: DenseLoadPlan,
        shared_splitk: Option<&'a SharedSplitkWorkspace>,
    ) -> Self {
        Self {
            store,
            config,
            gpu,
            variant,
            absmax_k,
            quantize_k,
            stream,
            flashinfer_requested,
            lean,
            shared_scratch: lean.shared_scratch.then(SharedE2m1Scratch::default),
            shared_splitk,
            tans_bf16_dense: tans_bf16_dense_enabled(),
            tans_state: RefCell::new(TansBf16DenseLoadState::default()),
            w4a4_sk3_summary: RefCell::new(crate::layers::ops::W4a4DecodeSk3LoadSummary::default()),
        }
    }

    fn try_load_tans_bf16_ffn(
        &self,
        layer: usize,
        layer_prefix: &str,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Option<DenseFfnLayer>> {
        if !self.tans_bf16_dense {
            return Ok(None);
        }
        let Some((gate_bf16, up_bf16, down_bf16)) =
            pure_bf16_dense_ffn_weights(self.store, layer_prefix, hidden, intermediate)
        else {
            if layer == 0 {
                tracing::info!(
                    layer,
                    variant = ?self.variant,
                    "Qwen3.5 dense: ATLAS_TANS_BF16_DENSE=1 skipped on quantized FFN weights; keeping native quantized path"
                );
            } else {
                tracing::debug!(
                    layer,
                    variant = ?self.variant,
                    "Qwen3.5 dense: ATLAS_TANS_BF16_DENSE=1 skipped on non-BF16 FFN layer"
                );
            }
            return Ok(None);
        };

        let scratch =
            self.tans_state
                .borrow_mut()
                .ensure_scratch(self.gpu, hidden, intermediate)?;
        let mut ffn_layer = DenseFfnLayer::new(
            DenseFfnWeights {
                gate_proj: QuantizedWeight::null(),
                up_proj: QuantizedWeight::null(),
                down_proj: QuantizedWeight::null(),
            },
            self.gpu,
        )?;
        ffn_layer.set_bf16_weights(gate_bf16, up_bf16, down_bf16);
        ffn_layer.set_tans_scratch_cublas(crate::layers::ops::tans_scratch_cublas_default());
        let saved_bytes = ffn_layer
            .compress_bf16_weights_to_tans_releasing_with(
                self.gpu,
                hidden,
                intermediate,
                scratch,
                |raw_bf16| {
                    let mut first_err: Option<anyhow::Error> = None;
                    for (proj, ptr) in [
                        ("down_proj", raw_bf16.down_proj.weight),
                        ("up_proj", raw_bf16.up_proj.weight),
                        ("gate_proj", raw_bf16.gate_proj.weight),
                    ] {
                        let name = format!("{layer_prefix}.mlp.{proj}.weight");
                        if let Err(err) = self.store.release_consumed_alias(
                            &name,
                            ptr,
                            WeightDtype::BF16,
                            self.gpu,
                        ) && first_err.is_none()
                        {
                            first_err = Some(err);
                        }
                    }
                    match first_err {
                        Some(err) => Err(err),
                        None => Ok(()),
                    }
                },
            )
            .with_context(|| {
                format!(
                    "compressing Qwen3.5 dense BF16 FFN layer {layer} ({layer_prefix}) to tANS-BF16"
                )
            })?;
        let raw_layer_bytes = dense_ffn_raw_bf16_bytes(hidden, intermediate)?;
        self.tans_state
            .borrow_mut()
            .record_layer(raw_layer_bytes, saved_bytes);
        Ok(Some(ffn_layer))
    }

    /// Build one layer's dense FFN. Also returns the checkpoint bytes the
    /// MEMLEAN gate/up alias released for it (0 when that selector is off).
    pub(super) fn load(
        &self,
        layer: usize,
        layer_prefix: &str,
        w3_session: &mut Option<W3SidecarSession>,
        qtip_session: &mut Option<DenseFfnQtipSession>,
    ) -> Result<(FfnComponent, usize)> {
        ensure!(
            !self.lean.ffn_gate_up_alias || self.flashinfer_requested,
            "{}=1 requires ATLAS_PREFILL_FFN_FLASHINFER=1 (the merged operand it aliases)",
            crate::memlean::FFN_GATE_UP_ALIAS
        );
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        // Allocation-receipt passes, summed over layers and logged with the
        // target-layers ledger phase.
        let weights_pass = spark_runtime::alloc_receipt::pass("ffn/weights");
        let tans_ffn = self.try_load_tans_bf16_ffn(layer, layer_prefix, hidden, intermediate)?;
        let tans_compressed = tans_ffn.is_some();
        let mut ffn_layer = match tans_ffn {
            Some(compressed_layer) => compressed_layer,
            None => {
                let weights = load_dense_ffn(
                    self.store,
                    layer_prefix,
                    self.gpu,
                    self.variant,
                    self.absmax_k,
                    self.quantize_k,
                    self.stream,
                    self.config,
                )?;
                DenseFfnLayer::new(weights, self.gpu)?
            }
        };
        drop(weights_pass);
        if !tans_compressed && let Some(shared) = &self.shared_scratch {
            ffn_layer.adopt_shared_e2m1_scratch(shared)?;
            if layer == 0 {
                tracing::info!(
                    "MEMLEAN_SHARED_SCRATCH selector={}: one W4A4/FlashInfer activation arena for all {} dense FFN layers",
                    crate::memlean::SHARED_SCRATCH,
                    self.config.num_hidden_layers
                );
            }
        }

        let mut released_gate_up = 0usize;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if !tans_compressed && self.flashinfer_requested {
            let _flashinfer_pass = spark_runtime::alloc_receipt::pass("ffn/flashinfer");
            ffn_layer.prepare_flashinfer_prefill(self.gpu, layer, hidden, intermediate)?;
            if self.lean.ffn_gate_up_alias {
                released_gate_up = self.alias_gate_up(&mut ffn_layer, layer_prefix)?;
            }
            if layer + 1 == self.config.num_hidden_layers {
                tracing::info!(
                    layers = self.config.num_hidden_layers,
                    hidden,
                    intermediate,
                    "FlashInfer SM121 FFN prefill construction complete"
                );
            }
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        ensure!(
            !self.flashinfer_requested,
            "ATLAS_PREFILL_FFN_FLASHINFER=1 requires a Linux CUDA build"
        );

        // Retain the incumbent optional W4 transforms. They remain fallback
        // operands for prefill and every route not covered by W3.
        if !tans_compressed && crate::layers::ffn_m16_transposed_enabled() {
            let _transposes_pass = spark_runtime::alloc_receipt::pass("ffn/transposes");
            let gate_t = ffn_layer.weights.gate_proj.transpose_for_gemm_cached(
                self.gpu,
                intermediate,
                hidden,
                &format!("L{layer}.mlp.gate_proj.t"),
            )?;
            let up_t = ffn_layer.weights.up_proj.transpose_for_gemm_cached(
                self.gpu,
                intermediate,
                hidden,
                &format!("L{layer}.mlp.up_proj.t"),
            )?;
            let down_t = ffn_layer.weights.down_proj.transpose_for_gemm_cached(
                self.gpu,
                hidden,
                intermediate,
                &format!("L{layer}.mlp.down_proj.t"),
            )?;
            ffn_layer.set_transposed_weights(gate_t, up_t, down_t);
            ffn_layer.alloc_splitk_workspace(
                self.gpu,
                hidden.max(intermediate) as u32,
                self.shared_splitk,
            )?;
            if layer == 0 {
                tracing::info!(
                    "Dense FFN M_TILE=16 transposed-weight path enabled \
                     (default on; disable with ATLAS_FFN_M16_TRANSPOSED=0): \
                     transposed gate/up/down per layer for w4a16_gemm_n128_m16"
                );
            }
        }

        if !tans_compressed && crate::layers::prefill_ffn_fp8_enabled() {
            let _fp8_pass = spark_runtime::alloc_receipt::pass("ffn/fp8-predequant");
            ffn_layer.predequant_for_prefill(self.gpu, hidden, intermediate, self.stream)?;
            if layer == 0 {
                tracing::info!(
                    "Dense FFN FP8 predequant prefill path enabled \
                     (ATLAS_FFN_PREDEQUANT_FP8=1): \
                     pre-dequanted gate/up/down per layer for fp8_gemm_t_m128"
                );
            }
        }

        let _w3_pass = w3_session
            .is_some()
            .then(|| spark_runtime::alloc_receipt::pass("ffn/w3"));
        if let Some(session) = w3_session.as_mut()
            && let Some(w3) = session.upload_layer(layer, self.gpu)?
        {
            let gemv = DenseFfnWeights {
                gate_proj: w3.gate,
                up_proj: w3.up,
                down_proj: w3.down,
            };
            let gemm_t = DenseFfnWeights {
                gate_proj: w3.gate_t,
                up_proj: w3.up_t,
                down_proj: w3.down_t,
            };
            ffn_layer.set_w3_weights(gemv, gemm_t);
            session.mark_installed(layer)?;
            tracing::info!(layer, "W3 FFN sidecar weights installed");
        }
        if let Some(qtip_sess) = qtip_session.as_mut()
            && let Some(qtip) = qtip_sess.upload_layer(layer, self.gpu)?
        {
            ffn_layer.set_qtip_sidecar(qtip);
            tracing::info!(layer, "QTIP dense FFN decode-only sidecar installed");
        }
        let sk3_route =
            ffn_layer.prepare_w4a4_decode_sk3_at_load(self.gpu, hidden as u32, intermediate as u32);
        self.w4a4_sk3_summary.borrow_mut().record(sk3_route);
        if layer + 1 == self.config.num_hidden_layers {
            self.tans_state.borrow().log_summary();
            self.w4a4_sk3_summary.borrow().log_summary("qwen35_dense");
        }
        Ok((FfnComponent::Dense(ffn_layer), released_gate_up))
    }
}

impl DenseFfnLoadContext<'_> {
    /// `ATLAS_MEMLEAN_FFN_GATE_UP_ALIAS=1`: re-point gate/up at the merged
    /// FlashInfer operand (same bytes) and release the checkpoint packed
    /// weights from the store. The construction stream is drained first, the
    /// same quiescent-window pattern as the loader's other releases (BUG #29).
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn alias_gate_up(&self, ffn_layer: &mut DenseFfnLayer, layer_prefix: &str) -> Result<usize> {
        use spark_runtime::weights::WeightDtype;

        self.gpu.synchronize(self.stream)?;
        let (gate, up) = ffn_layer.alias_gate_up_to_flashinfer_merged()?;
        let mut released = 0usize;
        for (name, ptr) in [("gate_proj", gate), ("up_proj", up)] {
            let key = format!("{layer_prefix}.mlp.{name}.weight");
            let bytes =
                self.store
                    .release_consumed_alias(&key, ptr, WeightDtype::UInt8, self.gpu)?;
            ensure!(
                bytes != 0,
                "{key} is not the store allocation the merged gate/up operand replaced"
            );
            released += bytes;
        }
        Ok(released)
    }
}

pub(super) fn prepare_w3_session(
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Option<W3SidecarSession>> {
    let Some(request) = W3SidecarRequest::from_env(config.num_hidden_layers)? else {
        return Ok(None);
    };
    gpu.kernel("w3a16_gemm", "w3a16_gemm_t_m32_n64")?;
    let layer_prefixes = (0..config.num_hidden_layers)
        .map(|layer| config.layer_prefix(layer))
        .collect::<Vec<_>>();
    W3SidecarSession::prepare(
        request,
        &layer_prefixes,
        config.hidden_size,
        config.intermediate_size,
    )
    .map(Some)
}

pub(super) fn finish_w3_session(session: Option<W3SidecarSession>) -> Result<()> {
    let Some(session) = session else {
        return Ok(());
    };
    let receipt = session.finish()?;
    ensure!(
        receipt.requested_layers == receipt.validated_layers
            && receipt.requested_layers == receipt.uploaded_layers
            && receipt.requested_layers == receipt.installed_layers,
        "W3 sidecar layer census differs at publication boundary"
    );
    ensure!(
        receipt.requested_count == receipt.validated_count
            && receipt.requested_count == receipt.uploaded_count
            && receipt.requested_count == receipt.installed_count
            && receipt.requested_count == receipt.requested_layers.len(),
        "W3 sidecar count census differs at publication boundary"
    );
    tracing::info!(
        layers = receipt.installed_count,
        size = receipt.size,
        device = receipt.device,
        inode = receipt.inode,
        "W3 FFN sidecar installation census complete"
    );
    Ok(())
}

#[cfg(test)]
mod tans_bf16_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use atlas_core::config::ModelConfig;
    use spark_runtime::gpu::mock::MockGpuBackend;
    use spark_runtime::gpu::{GpuBackend, KernelHandle};
    use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

    use super::{
        DenseFfnLoadContext, dense_ffn_raw_bf16_bytes, dense_ffn_tans_scratch_bytes,
        pure_bf16_dense_ffn_weights,
    };
    use crate::layers::FfnComponent;
    use crate::memlean::DenseLoadPlan;
    use crate::weight_map::Nvfp4Variant;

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
    fn scratch_sizing_and_pure_bf16_eligibility_checks() {
        assert_eq!(
            dense_ffn_tans_scratch_bytes(64, 192).expect("scratch bytes"),
            192 * 64 * 2
        );
        assert_eq!(
            dense_ffn_raw_bf16_bytes(64, 192).expect("raw bytes"),
            3 * 192 * 64 * 2
        );
        assert!(dense_ffn_tans_scratch_bytes(0, 64).is_err());
        assert!(dense_ffn_tans_scratch_bytes(64, 0).is_err());

        let gpu = MockGpuBackend::new();
        let h = 64usize;
        let inter = 128usize;
        let g_ptr = gpu.alloc(inter * h * 2).expect("g");
        let u_ptr = gpu.alloc(inter * h * 2).expect("u");
        let d_ptr = gpu.alloc(h * inter * 2).expect("d");
        let scale_ptr = gpu.alloc(64).expect("s");

        let make_base = || {
            HashMap::from([
                (
                    "model.layers.0.mlp.gate_proj.weight".to_string(),
                    WeightTensor {
                        ptr: g_ptr,
                        shape: vec![inter, h],
                        dtype: WeightDtype::BF16,
                    },
                ),
                (
                    "model.layers.0.mlp.up_proj.weight".to_string(),
                    WeightTensor {
                        ptr: u_ptr,
                        shape: vec![inter, h],
                        dtype: WeightDtype::BF16,
                    },
                ),
                (
                    "model.layers.0.mlp.down_proj.weight".to_string(),
                    WeightTensor {
                        ptr: d_ptr,
                        shape: vec![h, inter],
                        dtype: WeightDtype::BF16,
                    },
                ),
            ])
        };
        let store = WeightStore::from_map(make_base());
        assert!(pure_bf16_dense_ffn_weights(&store, "model.layers.0", h, inter).is_some());
        assert!(pure_bf16_dense_ffn_weights(&store, "model.layers.0", 48, inter).is_none());

        // Quantized FP8/NVFP4 scale marker disqualifies pure BF16.
        let mut map = make_base();
        map.insert(
            "model.layers.0.mlp.down_proj.weight_scale_inv".to_string(),
            WeightTensor {
                ptr: scale_ptr,
                shape: vec![1, 1],
                dtype: WeightDtype::FP32,
            },
        );
        let fp8_store = WeightStore::from_map(map);
        assert!(pure_bf16_dense_ffn_weights(&fp8_store, "model.layers.0", h, inter).is_none());
    }

    #[test]
    fn dense_ffn_load_context_shares_one_tans_scratch_frees_raw_and_skips_nvfp4_transforms() {
        let gpu = MockGpuBackend::new();
        let mut cfg = ModelConfig::qwen3_next_80b_nvfp4();
        cfg.hidden_size = 256;
        cfg.intermediate_size = 512;
        cfg.num_hidden_layers = 3;
        cfg.num_experts = 0;

        let mut map = HashMap::new();
        let mut raw_ptrs = Vec::new();
        for layer in 0..cfg.num_hidden_layers {
            for (proj, rows, cols, seed) in [
                (
                    "gate_proj",
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    100 + layer as u64,
                ),
                (
                    "up_proj",
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    200 + layer as u64,
                ),
                (
                    "down_proj",
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    300 + layer as u64,
                ),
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

        let mut ctx = DenseFfnLoadContext::new(
            &store,
            &cfg,
            &gpu,
            Nvfp4Variant::Bf16Raw,
            KernelHandle(1),
            KernelHandle(2),
            0,
            false,
            DenseLoadPlan::default(),
            None,
        );
        ctx.tans_bf16_dense = true;

        let mut w3 = None;
        let mut qtip = None;
        let mut first_scratch = None;
        for layer in 0..cfg.num_hidden_layers {
            let (ffn, released_gate_up) = ctx
                .load(layer, &format!("model.layers.{layer}"), &mut w3, &mut qtip)
                .expect("load compressed bf16 layer");
            assert_eq!(released_gate_up, 0);
            let FfnComponent::Dense(dense_layer) = ffn else {
                panic!("expected FfnComponent::Dense");
            };
            assert!(dense_layer.has_tans_bf16());
            assert!(dense_layer.has_tans_bf16_prefill());
            assert_eq!(
                dense_layer.tans_scratch_cublas,
                crate::layers::ops::tans_scratch_cublas_default(),
                "loader must select the scratch GEMM route"
            );
            // NVFP4 transpose/predequant transforms must NOT have run on null placeholder weights.
            assert!(dense_layer.weights.gate_proj.is_null());
            assert!(dense_layer.weights.up_proj.is_null());
            assert!(dense_layer.weights.down_proj.is_null());

            let state = ctx.tans_state.borrow();
            let cur = state.scratch.as_ref().expect("shared scratch allocated");
            match first_scratch.as_ref() {
                None => first_scratch = Some(Arc::clone(cur)),
                Some(first) => assert!(Arc::ptr_eq(first, cur), "must reuse single scratch slab"),
            }
        }

        {
            let state = ctx.tans_state.borrow();
            assert_eq!(state.layers_compressed, 3);
            assert_eq!(
                state.raw_bytes_total,
                3 * 3 * cfg.intermediate_size * cfg.hidden_size * 2
            );
            assert!(state.saved_bytes_total > 0);
            assert!(state.effective_bpw() < 16.0);
        }
        for ptr in raw_ptrs {
            assert!(
                gpu.read_alloc(ptr).is_none(),
                "raw BF16 buffer {ptr:?} must be freed immediately"
            );
        }
        for layer in 0..cfg.num_hidden_layers {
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

        // Quantized checkpoint with tans_bf16_dense=true skips gracefully with 0 scratch allocs.
        let q_ptr = gpu
            .alloc(cfg.intermediate_size * cfg.hidden_size / 2)
            .expect("q");
        let q_store = WeightStore::from_map(HashMap::from([(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            WeightTensor {
                ptr: q_ptr,
                shape: vec![cfg.intermediate_size, cfg.hidden_size / 2],
                dtype: WeightDtype::UInt8,
            },
        )]));
        let mut q_ctx = DenseFfnLoadContext::new(
            &q_store,
            &cfg,
            &gpu,
            Nvfp4Variant::Standard,
            KernelHandle(1),
            KernelHandle(2),
            0,
            false,
            DenseLoadPlan::default(),
            None,
        );
        q_ctx.tans_bf16_dense = true;
        assert!(
            q_ctx
                .try_load_tans_bf16_ffn(
                    0,
                    "model.layers.0",
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )
                .expect("quantized skip")
                .is_none()
        );
        assert!(q_ctx.tans_state.borrow().scratch.is_none());

        // Default OFF leaves tans_state completely untouched.
        let mut off_ctx = DenseFfnLoadContext::new(
            &store,
            &cfg,
            &gpu,
            Nvfp4Variant::Bf16Raw,
            KernelHandle(1),
            KernelHandle(2),
            0,
            false,
            DenseLoadPlan::default(),
            None,
        );
        off_ctx.tans_bf16_dense = false;
        assert!(
            off_ctx
                .try_load_tans_bf16_ffn(
                    0,
                    "model.layers.0",
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )
                .expect("disabled no-op")
                .is_none()
        );
        assert!(off_ctx.tans_state.borrow().scratch.is_none());
    }
}
