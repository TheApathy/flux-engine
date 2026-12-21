// SPDX-License-Identifier: AGPL-3.0-only

//! Weight loading traits and per-model loader implementations.
//!
//! Translates flat [`WeightStore`] into typed [`TransformerLayer`] objects.
//! Each model architecture has its own [`ModelWeightLoader`] implementation
//! that knows the HuggingFace weight name patterns.
//!
//! Submodules contain per-family loaders:
//!   - `qwen3`: Qwen3-Next (NVFP4, hybrid SSM+Attention+MoE)
//!   - `qwen35`: Qwen3.5 MoE (35B, 122B)
//!   - `qwen35_dense`: Qwen3.5 Dense (27B)
//!   - `qwen3_vl`: Qwen3-VL (vision-language)
//!   - `nemotron`: Nemotron-H (Mamba-2 + MoE + Attention)
//!   - `gemma4`: Gemma-4 (pure attention, GeGLU, sliding + full attention)
//!   - `muse_glimmer`: Muse Glimmer 1.5 (dense attention, separate output gate, sliding + NoPE)

pub mod autoematic_sidecar;
pub mod deepseek_v41;
mod dflash_admission;
pub mod dflash_loader;
mod dflash_validation;
pub mod dspark_confidence;
mod gemma4;
mod glm53_catalog;
mod glm53_context;
mod glm53_dflash2;
mod glm53_exl3;
mod glm53_exl3_catalog;
mod glm53_exl3_device;
mod glm53_exl3_linear;
mod glm53_exl3_native;
mod glm53_exl3_target;
mod glm53_exl3_vision;
pub mod glm53_fq4;
mod glm53_gguf;
mod glm53_prefill;
mod minimax;
mod muse_glimmer;
mod nemotron;
mod qwen3;
mod qwen35;
mod qwen35_dense;
mod qwen35_mixed_precision;
mod qwen3_vl;
pub mod qwen4_mtp;
pub mod transform_cache;

pub use dflash_admission::{DflashDrafterConfig, parse_dflash_drafter_config};
pub use dflash_loader::{
    DflashConfig, DflashConvWeights, DflashLayerProjections, DflashLayerWeights,
    DflashQuantizationConfig, DflashSelectorWeights, DflashSubConfig, DflashWeights,
    DrafterCheckpointFamily, DsparkConfidenceConfig, DsparkConfidenceWeights, DsparkVerifyMode,
    MarkovWeights, load_dflash_weights, store_has_dflash_weights, store_has_markov_head,
};
pub(crate) use dflash_validation::{drafter_matches_profile, exact_dflash2_profile};
pub use gemma4::Gemma4WeightLoader;
pub use glm53_catalog::{
    Glm53AttentionKind, Glm53AttentionWeights, Glm53DenseFfnWeights, Glm53DsaWeights, Glm53FfnKind,
    Glm53FfnWeights, Glm53GgufCatalog, Glm53HyperBranchWeights, Glm53HyperWeights, Glm53KdaWeights,
    Glm53LayerDescriptor, Glm53LayerNorms, Glm53MoeWeights, Glm53NextnWeights,
    Glm53TargetLayerWeights,
};
pub use glm53_context::{
    GLM53_DENSE_KV_CACHE_STREAMS, GLM53_DSA_LAYERS, GLM53_KDA_LAYERS, GLM53_MAX_CONTEXT_TOKENS,
    Glm53ContextAdmission, Glm53ContextDtype, Glm53ContextPlan, Glm53ContextRegion,
    Glm53DsaStorage,
};
pub use glm53_dflash2::{
    GLM53_DFLASH2_PAYLOAD_BYTES, GLM53_DFLASH2_TENSOR_COUNT, Glm53Dflash2CandidateSelectorWeights,
    Glm53Dflash2Config, Glm53Dflash2ConvWeights, Glm53Dflash2LayerWeights, Glm53Dflash2SubConfig,
    Glm53Dflash2Weights, load_glm53_dflash2_weights, parse_glm53_dflash2_config,
    validate_glm53_dflash2_store,
};
pub use glm53_exl3::{
    GLM53_EXL3_DATA_BYTES, GLM53_EXL3_LEDGER_ENTRIES, GLM53_EXL3_QUANTIZED_ENTRIES,
    GLM53_EXL3_TENSOR_COUNT, Glm53Exl3Admission, Glm53Exl3Dtype, Glm53Exl3Files,
    Glm53Exl3ShardInfo, Glm53Exl3TensorInfo, admit_glm53_exl3_checkpoint, admit_glm53_exl3_files,
};
pub use glm53_exl3_catalog::{
    GLM53_EXL3_TARGET_LINEAR_COUNT, GLM53_EXL3_TARGET_PHYSICAL_TENSOR_COUNT,
    GLM53_EXL3_TARGET_RAW_COUNT, Glm53Exl3RawTensor, Glm53Exl3TargetCatalog,
    validate_glm53_exl3_target_manifest,
};
pub use glm53_exl3_device::{
    Glm53Exl3DeviceLoadError, Glm53Exl3DeviceStore, Glm53Exl3DeviceStoreFreeError,
    Glm53Exl3DeviceTensor, load_glm53_exl3_store,
};
pub use glm53_exl3_linear::{
    Glm53Exl3Bf16LinearBuffers, Glm53Exl3Linear, Glm53Exl3LinearBuffers, Glm53NativeMxfp8Linear,
    Glm53NativeNvfp4Linear, PreparedGlm53Exl3Bf16Linear, PreparedGlm53Exl3Linear,
};
pub use glm53_exl3_native::{
    Glm53Exl3NativeDtype, Glm53Exl3NativeLoadError, Glm53Exl3NativeStore, Glm53Exl3NativeTensor,
    materialize_glm53_exl3_native,
};
pub use glm53_exl3_target::{
    GLM53_EXL3_TARGET_EXPERTS, GLM53_EXL3_TARGET_LAYERS, Glm53CustomRoutedMoe,
    Glm53Exl3AttentionWeights, Glm53Exl3DenseFfnWeights, Glm53Exl3DsaWeights,
    Glm53Exl3ExpertWeights, Glm53Exl3FfnWeights, Glm53Exl3HyperBranchWeights,
    Glm53Exl3HyperWeights, Glm53Exl3KdaWeights, Glm53Exl3MoeWeights, Glm53Exl3NormWeights,
    Glm53Exl3TargetLayerWeights, Glm53Exl3TargetWeights,
};
pub use glm53_exl3_vision::{
    GLM53_EXL3_VISION_BLOCKS, GLM53_EXL3_VISION_LINEAR_COUNT,
    GLM53_EXL3_VISION_PHYSICAL_TENSOR_COUNT, GLM53_EXL3_VISION_RAW_COUNT, Glm53Exl3VisionCatalog,
    Glm53Exl3VisionRawTensor, validate_glm53_exl3_vision_manifest,
};
pub use glm53_gguf::{Glm53GgufExperts, Glm53GgufF32, Glm53GgufMatrix, Glm53GgufMatrixBank};
pub use glm53_prefill::{
    GLM53_PREFILL_BLOCK_TOKENS, GLM53_PREFILL_MAX_CHUNK_TOKENS, GLM53_PREFILL_MAX_CHUNKS,
    GLM53_PREFILL_MAX_GRID_Y, Glm53PrefillChunk, Glm53PrefillContracts, Glm53PrefillIndexState,
    Glm53PrefillSchedule,
};
pub use minimax::MinimaxM2WeightLoader;
pub use muse_glimmer::MuseGlimmerWeightLoader;
pub use nemotron::NemotronHWeightLoader;
pub use qwen3::Qwen3WeightLoader;
pub use qwen3_vl::Qwen3VLWeightLoader;
pub use qwen35::Qwen35WeightLoader;
pub(crate) use qwen35::{load_qwen4_mtp_layer, qwen4_mtp_config};
pub use qwen35_dense::Qwen35DenseWeightLoader;

#[cfg(test)]
#[path = "glm53_gguf_tests.rs"]
mod glm53_gguf_tests;

use anyhow::Result;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::WeightStore;

use crate::layer::TransformerLayer;
use crate::layers::VisionEncoder;
use crate::weight_map::{
    DenseWeight, MtpDenseWeights, MtpWeights, Nvfp4Variant, detect_nvfp4_variant,
};

/// Runtime quantization format for weight dispatch.
///
/// Determines which GEMV/GEMM kernels are used for decode, prefill, and
/// MTP verify. Adding a new quant format requires:
/// 1. Add variant here
/// 2. Add kernel dispatch in the layer forward paths
/// 3. Add weight loading logic in load_moe_qwen35 / attention loader
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    /// NVFP4 E2M1 — default, highest throughput. Uses w4a16 kernels.
    Nvfp4,
    /// FP8 E4M3 block-scaled — native FP8 serving. Uses w8a16 kernels.
    Fp8,
    // Future: Int4, AWQ, GPTQ, etc.
}

impl QuantFormat {
    /// Peak GPU memory multiplier for OOM pre-flight estimation.
    ///
    /// Accounts for model-building overhead on top of raw weight bytes:
    /// - NVFP4: 1.15x (weight pointers aliased, transposed copies + predequant)
    /// - FP8: 1.5x (zero-copy weights, transposed attention copies, FP8 pointer tables)
    ///
    /// Adding a new format: set the multiplier based on empirical peak/on-disk ratio.
    pub fn peak_memory_multiplier(&self) -> f64 {
        match self {
            // NVFP4: weights are mmap'd (zero-copy), temporary buffers for
            // runtime quantization (FP8→BF16→NVFP4) are freed after each layer.
            // Empirical peak/on-disk ratio on GB10: ~1.15x.
            Self::Nvfp4 => 1.15,
            Self::Fp8 => 1.5,
        }
    }
}

/// Checkpoint weight format, detected from safetensors metadata.
///
/// Determines how raw weight bytes are interpreted and transformed into
/// the runtime NVFP4 format used by Atlas GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    /// NVFP4 E2M1 on disk (nvidia ModelOpt or compressed-tensors).
    /// Weights load directly into `QuantizedWeight` with no conversion.
    Nvfp4,
    /// FP8 E4M3 block-scaled on disk (e.g. `quant_method: "fp8"` with `weight_block_size`).
    /// Each weight tensor has a `weight_scale_inv` (BF16 per-block) companion.
    /// At load time: FP8 -> BF16 -> NVFP4 (runtime quantization).
    Fp8BlockScaled,
    /// BF16 dense on disk (unquantized, e.g. attention Q/K/V in Standard NVFP4 models).
    /// At load time: BF16 -> NVFP4 (runtime quantization).
    Bf16Dense,
}

impl WeightFormat {
    /// Detect the weight format from a [`WeightStore`] by probing key names.
    pub fn detect(store: &WeightStore, config: &ModelConfig) -> Self {
        match detect_nvfp4_variant(store, config) {
            Nvfp4Variant::Fp8Dequanted => Self::Fp8BlockScaled,
            Nvfp4Variant::CompressedTensors | Nvfp4Variant::Standard => Self::Nvfp4,
            // Bf16Raw fine-tunes get runtime-quantized to NVFP4 inside the
            // weight loader, so the downstream pipeline sees Nvfp4.
            Nvfp4Variant::Bf16Raw => Self::Nvfp4,
        }
    }

    /// Whether this format requires FP8 -> BF16 dequantization at load time.
    pub fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8BlockScaled)
    }
}

/// Loads weights from a [`WeightStore`] into typed layer objects.
pub trait ModelWeightLoader {
    /// Whether this loader's weight slicing is TP-aware. **No default** —
    /// every loader MUST declare this explicitly so adding a new model
    /// architecture cannot accidentally inherit a `false` and silently
    /// regress users who pass `--tp-size > 1`.
    ///
    /// Loaders that honour `config.tp_world_size` / `config.tp_rank` when
    /// loading attention Q/K/V/O, MoE gate/up/down, head-parallel SSM
    /// components, and lm_head return `true`. Loaders that always load
    /// full replicated weights return `false`.
    ///
    /// The startup path in `crates/spark-server/src/main_modules/serve_phases/topology.rs`
    /// consults this method to fail-fast at load time when `--tp-size > 1` is
    /// requested against a TP-unaware loader. Extending TP to a new architecture
    /// requires:
    ///   1. Wire the sharding helpers (`load_qkvo_tp`, `shard_dense_bf16`,
    ///      `shard_quantized_nvfp4`, `shard_fp8_block_scaled` in
    ///      `crate::tp_shard`) per Q/K/V/O, gate/up/down, and any
    ///      head-parallel SSM tensors.
    ///   2. Divide `num_attention_heads` / `num_key_value_heads` per the
    ///      same axis when constructing layer state.
    ///   3. Return `true` from this method.
    ///
    /// See `weight_loader/minimax.rs` for the reference implementation.
    fn supports_tp(&self) -> bool;

    /// Load all transformer layers from the weight store.
    ///
    /// `layer_kv_dtypes` is indexed by attention layer index (0-based sequential
    /// counter over full-attention layers only). Each attention layer receives its
    /// own KV cache dtype, enabling mixed-precision KV caching where boundary
    /// layers use higher precision.
    fn load_layers(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        layer_kv_dtypes: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>>;

    /// Per-(layer, role) weight precision schedule (C.3, 2026-04-25).
    /// Default impl returns the empty schedule (every lookup yields
    /// `Dtype::Inherit`), preserving the existing per-checkpoint
    /// dtype logic byte-for-byte. Loader-specific implementations
    /// can override to honour MODEL.toml's `[precision]` block.
    fn precision_schedule(
        &self,
        _config: &ModelConfig,
    ) -> crate::precision_schedule::PrecisionSchedule {
        crate::precision_schedule::PrecisionSchedule::default()
    }

    /// `gpu` is passed so model-specific loaders can do on-device weight
    /// transforms at load time, matching `load_final_norm`/`load_lm_head`
    /// below (DeepSeek-V4.1 delegates all three to the same dense helpers).
    fn load_embedding(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight>;
    /// Load the final RMSNorm weight used before the LM head.
    ///
    /// `gpu` is passed so model-specific loaders can do on-device weight
    /// transforms at load time (e.g. FP32-to-BF16 norm conversion via
    /// `dense_f32_safe` or DeepSeek-V4.1 device transforms). Loaders that
    /// don't need it should ignore the argument.
    fn load_final_norm(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight>;

    /// Optional terminal Qwen4 hyperconnection mixer. Conventional models
    /// return `None` and use `final_norm` as before.
    fn load_qwen4_final_mixer(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<crate::layers::Qwen4HyperConnection>> {
        Ok(None)
    }
    fn load_lm_head(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight>;

    /// Optional pre-quantized NVFP4 `lm_head` loaded directly from `WeightStore`
    /// without BF16 dequantization + re-quantization (e.g. Muse Glimmer 1.5
    /// `W4A16_NVFP4` `lm_head`). Returns `Ok(None)` for BF16 `lm_head` checkpoints.
    fn load_lm_head_nvfp4(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<crate::weight_map::QuantizedWeight>> {
        Ok(None)
    }

    /// Load MTP head weights (returns None if no MTP weights in store).
    fn load_mtp_weights(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<MtpWeights>>;

    /// Load *dense* MTP head weights for non-MoE models that ship an MTP
    /// block (Qwen3.5/3.6 27B family, AEON-7 re-quants). Default returns
    /// `None` so existing MoE loaders are untouched. Loaders that opt in
    /// override this and forward to
    /// [`crate::weight_map::load_mtp_dense`].
    ///
    /// `build_mtp_proposer` checks this method only when `load_mtp_weights`
    /// returns `None`, so the two paths are mutually exclusive per model.
    fn load_mtp_dense_weights(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<MtpDenseWeights>> {
        Ok(None)
    }

    /// Load MTP weights for multi-module MTP (DeepSeek-V3 / MiniMax-M2
    /// style: N independent transformer modules, each with its own
    /// attention + MoE + KV cache). Returns an empty `Vec` when the
    /// checkpoint has no MTP modules, a 1-element Vec for single-module
    /// MTP (Qwen3.5 family), or N elements for multi-module.
    ///
    /// Default impl adapts `load_mtp_weights` so existing single-module
    /// loaders don't need to change. MiniMax overrides this directly.
    fn load_mtp_weights_multi(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Vec<MtpWeights>> {
        Ok(self
            .load_mtp_weights(store, config, gpu)?
            .into_iter()
            .collect())
    }

    /// Per-layer (num_kv_heads, head_dim) overrides for heterogeneous
    /// attention models (e.g. Gemma-4 with sliding 16×256 and full 4×512).
    /// Default empty — homogeneous models skip per-layer dims and the KV
    /// cache allocator uses the global (num_kv_heads, head_dim). Populated
    /// by loaders whose models have different attention geometries per
    /// layer. Indexed by attention layer index (same as layer_kv_dtypes).
    fn kv_layer_dims(&self, _config: &ModelConfig) -> Vec<(usize, usize)> {
        Vec::new()
    }

    /// Load DFlash drafter weights from a separate `WeightStore` pointing
    /// at the drafter checkpoint (`z-lab/Qwen3.6-{27B,35B-A3B}-DFlash`).
    /// Default impl returns `None` so loaders that don't yet support
    /// DFlash silently fall through to the existing MTP path. Override in
    /// loaders whose target models pair with a DFlash drafter (Qwen3.5/3.6
    /// family). The same drafter format works across both 27B-dense and
    /// 35B-A3B-MoE targets — only the `target_hidden_size` validated
    /// against the drafter's `fc` input dimension differs.
    fn load_dflash_weights(
        &self,
        _drafter_store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
        _tp_size: usize,
    ) -> Result<Option<DflashWeights>> {
        Ok(None)
    }

    /// Load vision encoder weights (returns None for text-only models).
    fn load_vision_encoder(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<VisionEncoder>> {
        Ok(None)
    }
}
