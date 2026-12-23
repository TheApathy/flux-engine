// SPDX-License-Identifier: AGPL-3.0-only
//
//! Pre-flight weight-store / config consistency checks.
//!
//! Runs **before** NCCL init and model construction so obvious checkpoint
//! mismatches (wrong expert count, missing `lm_head`, MiniMax checkpoint
//! shipped with MTP tensors that the loader can't consume, etc.) fail fast
//! with a readable error instead of surfacing later as:
//!
//!   * an `ncclCommInitRank` hang (when only one rank bails before
//!     reaching collective init),
//!   * a cryptic `build_model` error ~10 minutes into startup,
//!   * an opaque "Received NCCL unique ID from master" log trail with
//!     no explanation of the underlying checkpoint mismatch.
//!
//! The checks are intentionally cheap: they only consult tensor NAMES
//! already in the `WeightStore` (loaded lazily by the safetensors index
//! pass), never touch GPU memory, and never issue collectives. Safe to
//! call on every rank.

use anyhow::{Result, bail};
use atlas_core::config::ModelConfig;
use spark_runtime::weights::WeightStore;

/// Run all model-agnostic + model-type-specific pre-flight checks.
///
/// Called by `spark-server/src/main.rs` immediately after the
/// `WeightStore` is populated and before `spark_comm::NcclBackend::new`
/// runs, so a bad checkpoint aborts rank 0 before rank 1 even connects.
///
/// `use_speculative` is the final resolved flag (user `--speculative`
/// OR model default). It gates MiniMax-specific MTP-presence diagnostics:
/// if the user didn't ask for speculative decoding, MTP tensors in the
/// checkpoint are harmless dead weight and do not warrant a bail.
pub fn preflight(store: &WeightStore, config: &ModelConfig, use_speculative: bool) -> Result<()> {
    // Model-agnostic checks — driven purely by `store.names()` and
    // `config` (which already carries the parsed `config.json` values).
    // Validate `pp_layer_offset + num_hidden_layers` BEFORE `check_layer_count`
    // so an overflowing config fails closed instead of wrapping or mis-reporting
    // missing layers inside `check_layer_count`.
    let expected_end = config
        .pp_layer_offset
        .checked_add(config.num_hidden_layers)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Pre-flight: pp_layer_offset ({}) + num_hidden_layers ({}) overflows",
                config.pp_layer_offset,
                config.num_hidden_layers,
            )
        })?;
    check_quant_method(config)?;
    check_embedding_and_head(store)?;
    let max_layer_idx = check_layer_count(store, config)?;
    check_expert_count(store, config)?;
    check_correction_bias_shape(store, config)?;

    // If the checkpoint has layers beyond `config.num_hidden_layers` AND
    // the user asked for speculative decoding, warn/error about MTP
    // consumability. The only model family where Atlas currently bails
    // rather than ignoring extra MTP layers is MiniMax — but the check
    // itself is discovery-based, not name-based.
    if use_speculative && max_layer_idx >= expected_end {
        check_mtp_consumability(config)?;
    }

    tracing::info!("Pre-flight checks passed");
    Ok(())
}

/// Fail fast when the checkpoint declares a `quant_method` the loader doesn't
/// understand. Discovery-based fallback at load time would either silently
/// mis-detect the format or die with a cryptic dtype error.
fn check_quant_method(config: &ModelConfig) -> Result<()> {
    let Some(qc) = &config.quantization_config else {
        return Ok(());
    };
    // Empty method strings are fine — the config-parser already skips
    // fully-empty blocks; a non-empty ignore list with empty method
    // just means "use heuristic detection on the tensor names".
    if qc.quant_method.is_empty() {
        return Ok(());
    }
    const KNOWN_METHODS: &[&str] = &["compressed-tensors", "modelopt", "fp8", "qtip"];
    if !KNOWN_METHODS.contains(&qc.quant_method.as_str()) {
        bail!(
            "Pre-flight: checkpoint declares quant_method={:?} which Flux Engine doesn't \
             recognize. Supported schemes: {:?}. If this is a new NVIDIA/HF format, \
             add an impl of `QuantFormat` in `crates/spark-model/src/quant_format/` \
             and extend `detect_quant_format`. See `docs/HARDWARE.md`.",
            qc.quant_method,
            KNOWN_METHODS,
        );
    }
    Ok(())
}

fn check_embedding_and_head(store: &WeightStore) -> Result<()> {
    // Four canonical embedding-tensor naming schemes across the
    // families Flux Engine supports:
    //   `*.embed_tokens.weight`  — HF standard (Qwen, Gemma, MiniMax)
    //   `*.embeddings.weight`    — Nemotron-H backbone prefix
    //   `tok_embeddings.weight`  — Mistral consolidated checkpoints
    // Scan discovery-based so future families that adopt yet-another
    // spelling only need to appear as a new suffix here — no enumerated
    // prefix list to maintain.
    //   `embed.weight`           — DeepSeek-V4 / V4.1 (bare, no prefix)
    const EMBED_SUFFIXES: &[&str] = &[".embed_tokens.weight", ".embeddings.weight"];
    const EMBED_EXACTS: &[&str] = &[
        "tok_embeddings.weight",
        "embed_tokens.weight",
        "embed.weight",
    ];
    let has_embed = store
        .names()
        .any(|n| EMBED_EXACTS.contains(&n) || EMBED_SUFFIXES.iter().any(|s| n.ends_with(s)));
    if !has_embed {
        bail!(
            "Pre-flight: no embedding tensor found (checked exact: {EMBED_EXACTS:?}, \
             suffixes: {EMBED_SUFFIXES:?}). Is this a language-model checkpoint?"
        );
    }
    // LM head is optional (tied embeddings skip it). Scan suffixes:
    //   `lm_head.weight`       — HF / Qwen / Gemma / MiniMax
    //   `output.weight`        — Mistral consolidated
    //   `head.weight`          — DeepSeek-V4 / V4.1
    let has_head = store
        .names()
        .any(|n| n.ends_with("lm_head.weight") || n == "output.weight" || n == "head.weight");
    if !has_head {
        tracing::info!("Pre-flight: no dedicated LM head tensor; assuming tied embeddings.");
    }
    Ok(())
}

/// Detect the highest per-layer index present in the store by scanning
/// any tensor matching `*.layers.{N}.*`. Returns the observed max index
/// so the caller can decide whether extra MTP layers were shipped.
///
/// We intentionally do NOT key off a specific sub-path like
/// `input_layernorm`: Nemotron-H's Mamba2 layers ship `norm.weight`
/// instead, so anchoring on `input_layernorm` breaks preflight for
/// Nemotron checkpoints. Any tensor under `.layers.N.` counts as
/// evidence that layer N exists.
fn check_layer_count(store: &WeightStore, config: &ModelConfig) -> Result<usize> {
    let mut observed: Vec<usize> = Vec::new();
    for name in store.names() {
        // Accept `*.layers.N.*` (HF-style with any prefix) AND
        // `layers.N.*` (Mistral consolidated checkpoints have no
        // leading `model.` / `backbone.` prefix).
        let tail = if let Some(pos) = name.find(".layers.") {
            &name[pos + ".layers.".len()..]
        } else if let Some(rest) = name.strip_prefix("layers.") {
            rest
        } else {
            continue;
        };
        let Some(end) = tail.find('.') else { continue };
        let Ok(idx) = tail[..end].parse::<usize>() else {
            continue;
        };
        observed.push(idx);
    }
    if observed.is_empty() {
        bail!(
            "Pre-flight: no `*.layers.N.*` tensors found. \
             Checkpoint is empty or uses a naming convention Flux Engine \
             doesn't recognize (expected {} layers).",
            config.num_hidden_layers,
        );
    }
    observed.sort_unstable();
    observed.dedup();
    let max_idx = *observed.last().unwrap();
    let (pp_start, expected_end) = config.pp_layer_range();
    let local_observed = observed
        .iter()
        .filter(|&&idx| idx >= pp_start && idx < expected_end)
        .count();
    let below_expected_end = expected_end > 0 && max_idx < expected_end - 1;
    if below_expected_end || local_observed != config.num_hidden_layers {
        bail!(
            "Pre-flight: checkpoint has layers matching max_idx={} (local [{pp_start}..{expected_end}) count={local_observed}) \
             but config expects {} layers in [{pp_start}..{expected_end}). \
             Wrong variant, or the index pass dropped tensors.",
            max_idx,
            config.num_hidden_layers,
        );
    }
    if max_idx >= expected_end {
        let extras = (max_idx as u128 - expected_end as u128) + 1;
        tracing::info!(
            "Pre-flight: checkpoint has {extras} layer(s) beyond expected layer end {expected_end} \
             (max index {max_idx}). Treating extras as MTP/draft modules."
        );
    }
    Ok(max_idx)
}

/// Detect the highest expert index across every layer and compare with
/// `config.num_experts`. Catches the "community re-quant shipped a
/// different base model" class of error cheaply.
fn check_expert_count(store: &WeightStore, config: &ModelConfig) -> Result<()> {
    if config.num_experts == 0 {
        return Ok(());
    }
    let mut max_expert: Option<usize> = None;
    for name in store.names() {
        // Patterns seen across supported MoE models:
        //   <prefix>.layers.{L}.block_sparse_moe.experts.{E}.w?.weight
        //   <prefix>.layers.{L}.mlp.experts.{E}.{up|down|gate}_proj.weight
        //   <prefix>.layers.{L}.feed_forward.experts.{E}.weight
        let Some(idx) = extract_expert_idx(name) else {
            continue;
        };
        max_expert = Some(max_expert.map_or(idx, |m| m.max(idx)));
    }
    let Some(max_idx) = max_expert else {
        if store.contains(crate::layers::moe::qtip_backend::QTIP_LUT_TENSOR_NAME) {
            tracing::info!(
                "Pre-flight: native safetensors QTIP routed MoE detected (packed per-layer tensors for {} experts)",
                config.num_experts,
            );
            return Ok(());
        }
        // Config says we're MoE but no expert tensors exist at all —
        // EP=2 may have sharded them all onto another rank, which is
        // legitimate. Warn rather than fail.
        tracing::warn!(
            "Pre-flight: config.num_experts={} but no expert tensors found locally. \
             Normal under EP>1 when the local rank owns zero experts; otherwise check \
             your checkpoint.",
            config.num_experts,
        );
        return Ok(());
    };
    let expected = config.num_experts;
    if max_idx >= expected {
        let observed_experts = (max_idx as u128) + 1;
        bail!(
            "Pre-flight: checkpoint has experts 0..{observed_experts} (max index {max_idx}) \
             but config.num_experts = {expected}. \
             Likely a different base-model variant (e.g. {observed_experts}-expert re-quant \
             shipped with a {expected}-expert config).",
        );
    }
    Ok(())
}

/// Parse the expert index `E` out of a tensor key, handling the four
/// common naming conventions (`block_sparse_moe.experts.{E}`,
/// `mlp.experts.{E}`, `feed_forward.experts.{E}`, and bare `.experts.{E}`).
fn extract_expert_idx(name: &str) -> Option<usize> {
    for marker in [
        ".block_sparse_moe.experts.",
        ".mlp.experts.",
        ".feed_forward.experts.",
        ".experts.",
    ] {
        if let Some(tail) = name.split(marker).nth(1)
            && let Some(end) = tail.find('.')
            && let Ok(idx) = tail[..end].parse::<usize>()
        {
            return Some(idx);
        }
    }
    None
}

/// Check whether the loader for the declared `model_type` can actually
/// consume the extra layers the checkpoint ships. Today only MiniMax
/// ships per-module MTP layers that Flux Engine's loader doesn't handle yet
/// (see `weight_loader/minimax.rs:load_mtp_weights_multi`). Every other
/// family either embeds MTP differently (Qwen3.5 / Qwen3-Next ship
/// a dedicated `mtp.safetensors` shard with its own prefix — not extra
/// transformer layers) or doesn't ship it at all.
///
/// This function stays discovery-based: when new families grow MTP
/// support, add an entry in `MTP_SUPPORTED_MODEL_TYPES` below and it
/// works without further preflight surgery.
fn check_mtp_consumability(config: &ModelConfig) -> Result<()> {
    const MTP_SUPPORTED_MODEL_TYPES: &[&str] = &[
        "qwen3_next",
        "qwen3_5_moe",
        "qwen3_6_moe",
        "qwen3_vl_moe",
        "qwen3_coder_next",
        "qwen4_exp",
    ];
    if MTP_SUPPORTED_MODEL_TYPES.contains(&config.model_type.as_str()) {
        return Ok(());
    }
    bail!(
        "Pre-flight: `--speculative` requested, but the checkpoint for model_type='{}' \
         ships MTP module layers that Flux Engine's loader doesn't consume yet. \
         Either retry without `--speculative`, or pick a checkpoint variant that \
         omits the MTP layers. Supported MTP model_types: {:?}.",
        config.model_type,
        MTP_SUPPORTED_MODEL_TYPES,
    );
}

/// Generic MoE correction_bias shape check (DeepSeek V3 / MiniMax M2 /
/// any future family that uses the loss-free-balancing bias). The
/// bias tensor name is `<moe-prefix>.e_score_correction_bias` and its
/// shape must match `config.num_experts`. Discovery-based: we scan
/// `store.names()` for ANY tensor ending in that suffix and validate
/// each one, so we don't need to know the MoE prefix
/// (`block_sparse_moe` on MiniMax, `mlp` on DeepSeek V3, etc.).
fn check_correction_bias_shape(store: &WeightStore, config: &ModelConfig) -> Result<()> {
    if config.num_experts == 0 {
        return Ok(());
    }
    for name in store.names() {
        if !name.ends_with(".e_score_correction_bias") && !name.ends_with(".correction_bias") {
            continue;
        }
        let t = store.get(name)?;
        let n_elems = t.num_elements();
        if n_elems != config.num_experts {
            bail!(
                "Pre-flight: '{name}' has {n_elems} elements but config.num_experts = {}. \
                 The checkpoint is for a different expert count; EP sharding math would \
                 be wrong and the MoE router would route to non-existent experts.",
                config.num_experts,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_embedding_and_head;
    use spark_runtime::gpu::DevicePtr;
    use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

    fn store(names: &[&str]) -> WeightStore {
        let t = || WeightTensor {
            ptr: DevicePtr(0x1000),
            shape: vec![1],
            dtype: WeightDtype::BF16,
        };
        WeightStore::from_map(names.iter().map(|n| (n.to_string(), t())).collect())
    }

    /// DeepSeek-V4 / V4.1 name their embedding `embed.weight` and head `head.weight`, bare.
    #[test]
    fn deepseek_bare_embed_is_accepted() {
        assert!(
            check_embedding_and_head(&store(&["embed.weight", "head.weight", "layers.0.x"]))
                .is_ok()
        );
        assert!(check_embedding_and_head(&store(&["model.embed_tokens.weight"])).is_ok());
        // CONTROL: no embedding at all is still refused.
        assert!(check_embedding_and_head(&store(&["head.weight", "layers.0.x"])).is_err());
    }

    #[test]
    fn pp_stage_layer_slice_passes_preflight_with_speculative() {
        let mut cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen4_exp".to_string();
        cfg.num_experts = 0;
        cfg.pp_world_size = 3;
        cfg.pp_rank = 1;
        cfg.pp_layer_offset = 16;
        cfg.num_hidden_layers = 16;
        let mut names: Vec<String> = vec![
            "model.language_model.embed_tokens.weight".to_string(),
            "lm_head.weight".to_string(),
        ];
        for i in 16..32 {
            names.push(format!("model.language_model.layers.{i}.mlp.gate.weight"));
        }
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let st = store(&refs);
        assert!(super::preflight(&st, &cfg, true).is_ok());

        // Missing one local stage layer must fail closed.
        let mut short = names.clone();
        short.pop();
        let short_refs: Vec<&str> = short.iter().map(String::as_str).collect();
        assert!(super::preflight(&store(&short_refs), &cfg, true).is_err());
    }

    #[test]
    fn usize_max_expert_and_layer_indices_never_wrap_or_bypass_preflight() {
        let mut cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "minimax_m2".to_string();
        cfg.num_hidden_layers = 2;
        cfg.num_experts = 128;
        cfg.pp_world_size = 1;
        cfg.pp_layer_offset = 0;

        // Crafted `usize::MAX` expert index must fail `check_expert_count` without overflowing.
        let max_u = usize::MAX;
        let expert_tensor = format!("model.layers.0.mlp.experts.{max_u}.gate_proj.weight");
        let st_bad_expert = store(&[
            "model.embed_tokens.weight",
            "model.layers.0.x",
            "model.layers.1.x",
            &expert_tensor,
        ]);
        assert!(super::preflight(&st_bad_expert, &cfg, false).is_err());

        // Crafted `usize::MAX` extra layer index with `use_speculative = true` must trigger
        // `check_mtp_consumability` (and fail for unsupported MiniMax) without wrapping.
        let layer_tensor = format!("model.layers.{max_u}.x");
        let st_bad_layer = store(&[
            "model.embed_tokens.weight",
            "model.layers.0.x",
            "model.layers.1.x",
            &layer_tensor,
        ]);
        assert!(super::preflight(&st_bad_layer, &cfg, true).is_err());
    }

    #[test]
    fn single_gpu_truncated_checkpoint_missing_early_layers_fails_preflight() {
        let mut cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen3_next".to_string();
        cfg.num_hidden_layers = 4;
        cfg.num_experts = 0;
        cfg.pp_world_size = 1;
        cfg.pp_layer_offset = 0;

        // Only the final layer (index 3) is present; layers 0..3 are missing.
        let truncated = store(&["model.embed_tokens.weight", "model.layers.3.x"]);
        assert!(super::preflight(&truncated, &cfg, false).is_err());

        // All 4 layers present passes.
        let complete = store(&[
            "model.embed_tokens.weight",
            "model.layers.0.x",
            "model.layers.1.x",
            "model.layers.2.x",
            "model.layers.3.x",
        ]);
        assert!(super::preflight(&complete, &cfg, false).is_ok());
    }

    #[test]
    fn pp_layer_offset_plus_num_hidden_layers_overflow_fails_before_layer_count() {
        let mut cfg = atlas_core::config::ModelConfig::qwen3_next_80b_nvfp4();
        cfg.model_type = "qwen3_next".to_string();
        cfg.pp_world_size = 2;
        cfg.pp_rank = 1;
        cfg.pp_layer_offset = usize::MAX;
        cfg.num_hidden_layers = 4;
        cfg.num_experts = 0;

        let st = store(&["model.embed_tokens.weight", "model.layers.0.x"]);
        let err = super::preflight(&st, &cfg, false)
            .expect_err("overflowing pp_layer_offset + num_hidden_layers must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("overflows"),
            "overflow check must fire before check_layer_count; got: {msg}"
        );
    }
}
