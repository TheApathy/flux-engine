// SPDX-License-Identifier: AGPL-3.0-only

//! Model factory: builds the right model from config + weights.
//!
//! Weight loader selection is registry-driven — add new models by implementing
//! [`ModelWeightLoader`] and registering in [`loader_for_config`]. No other
//! code changes needed.

use anyhow::{Result, bail};
use atlas_core::config::ModelConfig;
use spark_runtime::weights::WeightStore;

use crate::mistral_loader::MistralWeightLoader;
use crate::weight_loader::{
    DflashConfig, DsparkVerifyMode, Gemma4WeightLoader, MinimaxM2WeightLoader, ModelWeightLoader,
    MuseGlimmerWeightLoader, NemotronHWeightLoader, Qwen3VLWeightLoader, Qwen3WeightLoader,
    Qwen35DenseWeightLoader, Qwen35WeightLoader,
};

/// DFlash speculative-decoding build arguments. `None` for non-DFlash runs;
/// `Some(...)` carries the drafter's separate [`WeightStore`], parsed
/// `config.json`, the explicit DSpark verify planner mode, and CLI overrides
/// for gamma and the sliding-window size.
///
/// Construction order: the caller (`spark-server::main`) loads the drafter
/// checkpoint into a fresh [`WeightStore`] via the same `WeightStore::load`
/// path used for the target, then parses `config.json` via
/// [`crate::weight_loader::dflash_loader::parse_dflash_config`]. Both inputs
/// flow through to [`build_model`] which validates dimensions against the
/// target before constructing [`crate::layers::BlockDiffusionDraftHead`].
pub struct DflashBuildArgs<'a> {
    pub drafter_store: &'a WeightStore,
    pub donor_store: Option<&'a WeightStore>,
    pub drafter_config: DflashConfig,
    pub gamma: Option<usize>,
    pub dspark_verify_mode: DsparkVerifyMode,
    pub window_size: Option<usize>,
    pub quantization: crate::layers::DflashQuantization,
    pub draft_sample_method: crate::dflash_sampling::DflashDraftSampleMethod,
    pub probabilistic_qualification_enabled: bool,
}

// ── Loader registry ─────────────────────────────────────────────────────────
// Adding a new model: implement ModelWeightLoader and add a match arm below.
// Everything else (KV cache, buffers, TransformerModel) is model-agnostic.

/// Select the weight loader for a given model config.
///
/// Central registry for generic `TransformerModel` weight loaders (dedicated
/// builders such as `deepseek_v41` and GLM-5.3 handle their own model-specific
/// dispatch separately).
pub fn loader_for_config(config: &ModelConfig) -> Result<Box<dyn ModelWeightLoader>> {
    let normalized = config.model_type.to_lowercase().replace(['-', '.'], "_");
    match normalized.as_str() {
        // Qwen3 family: sub-dispatch by config predicates
        "qwen3_next" => Ok(Box::new(Qwen3WeightLoader)),
        // DeepSeek-V4.1 (forward-ported): its own loader — CB3 experts, not EXL3/NVFP4.
        "deepseek_v41" => Ok(Box::new(
            crate::weight_loader::deepseek_v41::DeepSeekV41WeightLoader,
        )),
        "qwen3_vl_moe" => Ok(Box::new(Qwen3VLWeightLoader)),
        "qwen3_5_moe" | "qwen3_5" | "qwen35_moe" | "qwen35" => {
            // Dense check has to come first. Qwen3.6-27B-FP8 is the dense text
            // sibling of the Qwen3.6 VL family — its config declares the same
            // `vision_config` block as the MoE-VL siblings (so `is_qwen3_vl()`
            // returns true), but the checkpoint ships no vision tower and no
            // MoE router, so the VL loader panics on a missing `mlp.gate`.
            // `is_qwen35_dense()` requires `num_experts == 0`, which only the
            // dense text models satisfy — VL-MoE always has experts.
            if config.is_qwen35_dense() {
                Ok(Box::new(Qwen35DenseWeightLoader))
            } else if config.is_qwen3_vl() {
                Ok(Box::new(Qwen3VLWeightLoader))
            } else {
                Ok(Box::new(Qwen35WeightLoader))
            }
        }
        // Qwen3.6: identical architecture to Qwen3.5 MoE at the weight level
        // (GDN + full-attention + MoE hybrid, same expert layout, same MTP).
        // Only difference is MRoPE-interleaved layout + attn_output_gate on
        // full-attention layers — both handled at forward-pass layer time,
        // not during weight loading.
        "qwen3_6_moe" => Ok(Box::new(Qwen35WeightLoader)),
        // Qwen3.8-Flash-Next (Qwen4 experimental text architecture) reuses
        // the Qwen3.5 attention/GDN/MoE cores and installs its gated
        // four-stream wrappers in that loader.
        "qwen4_exp" => Ok(Box::new(Qwen35WeightLoader)),
        // Nemotron-H family (Mamba-2 + MoE + Attention)
        "nemotron_h" => Ok(Box::new(NemotronHWeightLoader)),
        // Gemma-4 family (pure attention, GeGLU, sliding + full attention)
        "gemma4" | "gemma_4" => Ok(Box::new(Gemma4WeightLoader)),
        // Mistral family (absorbed MLA + MoE)
        "mistral" => Ok(Box::new(MistralWeightLoader)),
        // MiniMax M2 family (M2.1 / M2.7) — full attention + 256-expert
        // sigmoid-routed MoE + 3-module MTP.
        "minimax_m2" => Ok(Box::new(MinimaxM2WeightLoader)),
        // Muse Glimmer 1.5 (dense sliding + global NoPE attention, separate output gate).
        "muse_glimmer" => Ok(Box::new(MuseGlimmerWeightLoader)),
        _ => bail!(
            "Unsupported model type: '{}' (normalized: '{}'). \
             Supported: qwen3_next, deepseek_v41, qwen3_5_moe, qwen3_5, qwen3_6_moe, qwen4_exp, qwen3_vl_moe, nemotron_h, gemma4, mistral, minimax_m2, muse_glimmer",
            config.model_type,
            normalized,
        ),
    }
}

/// Resolve the chunk for both preflight and allocation. The attention
/// ring leaves 8192 usable rows, below the six-expert grid limit.
///
/// # Errors
/// Fails for an explicit malformed, zero or oversized chunk.
pub fn parse_dsv41_chunk(value: Option<&str>) -> Result<usize> {
    use crate::weight_loader::deepseek_v41::attn_block::{RING, WINDOW};
    const MAX: usize = RING - WINDOW;
    let Some(raw) = value else { return Ok(512) };
    if let Ok(chunk) = raw.trim().parse::<usize>()
        && (1..=MAX).contains(&chunk)
    {
        return Ok(chunk);
    }
    bail!("ATLAS_DSV41_CHUNK must be an integer in 1..={MAX}, got {raw:?}")
}

/// Read the operator override without treating non-Unicode values as absent.
///
/// # Errors
/// Returns an error for invalid Unicode or an invalid chunk size.
pub fn dsv41_chunk() -> Result<usize> {
    let raw = std::env::var("ATLAS_DSV41_CHUNK");
    match raw {
        Ok(value) => parse_dsv41_chunk(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_dsv41_chunk(None),
        Err(std::env::VarError::NotUnicode(_)) => bail!("ATLAS_DSV41_CHUNK must be UTF-8"),
    }
}

#[cfg(test)]
#[test]
fn dsv41_chunk_uses_one_bounded_contract() {
    assert_eq!(parse_dsv41_chunk(None).unwrap(), 512);
    for (value, expected) in [("1", 1), (" 128 ", 128), ("8192", 8192)] {
        assert_eq!(parse_dsv41_chunk(Some(value)).unwrap(), expected);
    }
    for value in [
        "",
        "0",
        "8193",
        "10922",
        "10923",
        "-1",
        "nan",
        "18446744073709551616",
    ] {
        assert!(parse_dsv41_chunk(Some(value)).is_err(), "{value}");
    }
}

mod build;
pub(crate) use build::{LmHeadPeelHook, plan_lm_head_peel_chunks};
pub use build::{
    active_kv_subspace_rank, active_quant_self_verify, set_kv_subspace_rank,
    set_quant_self_verify_enabled,
};
mod glm53;
mod glm53_build;
mod glm53_exl3_build;
mod glm53_runtime;
pub mod kv_pool;
mod m2_setup;
mod qwen4_prefill_reserve;
mod qwen4_stream_t;
mod source;
pub mod step6_reserve;

pub use build::build_model;
pub use glm53::{AdmittedGlm53Features, Glm53FeatureRequest, PreparedGlm53Target};
pub use glm53_build::build_glm53_model;
pub use glm53_exl3_build::build_glm53_exl3_model;
pub use glm53_runtime::{
    Glm53OwnedStoreCleanupError, Glm53TargetRuntimeAdmissionError, Glm53TargetRuntimeWeights,
};
pub use source::{
    ConfiguredModelLoader, Glm53QuantProfile, Glm53TargetLoader, ModelSourceKind, loader_for_source,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::mtp_head::MtpQuantization;
    use spark_runtime::kv_cache::KvCacheDtype;
    use spark_runtime::prefix_cache::PrefixCache;

    #[test]
    fn test_unsupported_model_type() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "llama".to_string();

        let gpu = spark_runtime::gpu::mock::MockGpuBackend::new();
        let store = WeightStore::empty();

        let prefix_cache: Box<dyn PrefixCache> =
            Box::new(spark_runtime::prefix_cache::NoPrefixCaching);
        let result = build_model(
            config,
            &store,
            std::sync::Arc::new(gpu),
            1,
            16,
            4096,
            8,
            MtpQuantization::Nvfp4,
            false,
            prefix_cache,
            0,
            None,
            false,
            1,
            KvCacheDtype::Fp8,
            1024 * 1024 * 1024,
            0.90,
            0,
            vec![],
            0,
            None,
            None, // kv_pool_tokens
            None, // dflash_args
        );
        match result {
            Err(e) => assert!(e.to_string().contains("Unsupported model type: 'llama'")),
            Ok(_) => panic!("Expected error for unsupported model type"),
        }
    }

    #[test]
    fn test_loader_selection() {
        let mut config = ModelConfig::qwen3_next_80b_nvfp4();
        config.model_type = "qwen3_next".to_string();
        assert!(loader_for_config(&config).is_ok());

        config.model_type = "nemotron_h".to_string();
        assert!(loader_for_config(&config).is_ok());

        config.model_type = "unsupported_model".to_string();
        assert!(loader_for_config(&config).is_err());
    }
}
