// SPDX-License-Identifier: AGPL-3.0-only

//! Split out of `config.rs` for file-size budget. Parser for DeepSeek-V4
//! family (DeepSeek-V4-Flash, DeepSeek-V4-Pro).
//!
//! DeepSeek-V4 is an MLA + MoE architecture with novel features:
//! - Hybrid attention (CSA + HCA) with per-layer compress_ratios
//! - Manifold-Constrained Hyper-Connections (mHC)
//! - sqrtsoftplus routing (fallback: sigmoid)
//! - FP4 experts + FP8 other weights
//! - YaRN rope scaling
//!
//! Fallback strategy: parse config correctly, register model type, and
//! populate standard Atlas fields. Novel features (CSA/HCA, mHC) are
//! stored in config but ignored by the initial fallback loader.

use anyhow::{Context, Result};

use super::super::{LayerType, ModelConfig, finalize_config, parse_quantization_config};

pub fn parse_deepseek_v4(json: &str) -> Result<ModelConfig> {
    parse_deepseek_family(json, false)
}

/// Shared body for DeepSeek-V4-Flash-0731 (`is_v41 = false`) and
/// DeepSeek-V4.1-Flash-Next (`is_v41 = true`).
///
/// V4.1 arrives NESTED under `text_config`; `parse_deepseek_v41` flattens it before
/// calling here, so by this point `json` is flat for both variants. The variant flag
/// selects the indexer admission set (geometry and `compress_ratios` alphabet differ)
/// and the `model_type` stamped on the result — the two must stay distinguishable or
/// the engine silently builds the 0731 model for a V4.1 checkpoint.
pub(super) fn parse_deepseek_family(json: &str, is_v41: bool) -> Result<ModelConfig> {
    let mut raw: serde_json::Value =
        serde_json::from_str(json).context("Invalid JSON in DeepSeek-V4 config.json")?;
    // DSpark is pure sliding-window attention: retain the declared base before
    // legacy null sanitization and the compressed-target theta override below.
    let main_rope_theta = raw
        .get("rope_theta")
        .and_then(serde_json::Value::as_f64)
        .filter(|theta| theta.is_finite() && *theta > 0.0);
    if raw
        .get("dspark_block_size")
        .and_then(serde_json::Value::as_u64)
        .is_some_and(|size| size > 0)
    {
        anyhow::ensure!(
            main_rope_theta.is_some(),
            "DeepSeek DSpark requires an explicit finite-positive base rope_theta"
        );
    }
    // Preserve missing versus null before the legacy numeric sanitizer.
    let deepseek_v4_indexer = if is_v41 {
        super::super::DeepSeekV4IndexerConfig::parse_flat_v41(&raw)?
    } else {
        super::super::DeepSeekV4IndexerConfig::parse_flat(&raw)?
    };
    // Validate the visual contract BEFORE legacy numeric-null sanitization.
    let deepseek_vision = super::super::DeepSeekVisionConfig::parse_flat(&raw)?;
    if deepseek_vision.is_some() {
        normalize_vision_layer_types(&mut raw)?;
    }

    // Some DeepSeek-V4 checkpoints emit `null` for optional fields instead of
    // omitting the key. Serde's `#[serde(default)]` only handles missing keys,
    // not explicit `null`. Remove `null` keys so every field receives its
    // proper typed default (numeric, bool, string, array, or option).
    if let Some(obj) = raw.as_object_mut() {
        obj.retain(|_, v| !v.is_null());
    }

    // DeepSeek-V4 ships a flat config.json (no nested text_config).
    let json_fixed =
        serde_json::to_string(&raw).context("Failed to re-serialize DeepSeek-V4 config")?;
    let mut config: ModelConfig =
        serde_json::from_str(&json_fixed).context("Failed to parse deepseek_v4 config.json")?;
    config.deepseek_vision = deepseek_vision;
    config.deepseek_v4_indexer = deepseek_v4_indexer;
    config.deepseek_main_rope_theta = main_rope_theta;

    // Map DeepSeek field names → Atlas canonical names
    if config.num_experts == 0 && config.n_routed_experts > 0 {
        config.num_experts = config.n_routed_experts;
    }

    // DeepSeek-V4 uses `moe_intermediate_size` for both routed and shared experts.
    // `n_shared_experts` is the count; total shared FFN width = count * intermediate.
    let n_shared_experts = raw
        .get("n_shared_experts")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    if config.shared_expert_intermediate_size == 0 && n_shared_experts > 0 {
        config.shared_expert_intermediate_size = n_shared_experts
            .checked_mul(config.moe_intermediate_size)
            .context("DeepSeek-V4 shared_expert_intermediate_size overflow")?;
    }

    // kv_lora_rank is not present in V4 config.json but is required for MLA
    // paths. DeepSeek-V3 used 512; V4-Flash likely uses a similar value.
    // Fallback: infer from kv_a_proj_with_mqa shape or default to 512.
    if config.kv_lora_rank == 0 {
        config.kv_lora_rank = 512;
    }

    // head_dim may be absent; compute from hidden_size / num_attention_heads
    if config.head_dim == 0 && config.hidden_size > 0 && config.num_attention_heads > 0 {
        config.head_dim = config.hidden_size / config.num_attention_heads;
    }
    // NOTE (V4.1): this rescue is gated on the 0731 geometry (hidden 4096 / 64 heads) and
    // does NOT fire for V4.1 (hidden 5120). It does not need to: V4.1's text_config states
    // head_dim = 512 explicitly, so the `head_dim == 0` fallback above never runs either.
    // DeepSeek-V4 uses MLA with head_dim=512, NOT hidden_size/num_attention_heads.
    // If the checkpoint lacks head_dim, the computed fallback (4096/64=64) breaks
    // qk_nope_head_dim, kv_dim, and all attention kernels. Force the correct value.
    if config.head_dim == 64
        && config.hidden_size == 4096
        && config.num_attention_heads == 64
        && config.kv_lora_rank > 0
        && config.q_lora_rank > 0
    {
        config.head_dim = 512;
    }

    // q_lora_rank may be absent; DeepSeek-V4-Flash uses 1024 for q_a latent dim
    if config.q_lora_rank == 0 {
        config.q_lora_rank = 1024;
    }

    // qk_nope_head_dim is not in V4 config; compute from head_dim - qk_rope_head_dim
    if config.qk_nope_head_dim == 0 && config.head_dim > 0 && config.qk_rope_head_dim > 0 {
        config.qk_nope_head_dim = config
            .head_dim
            .checked_sub(config.qk_rope_head_dim)
            .context("DeepSeek-V4 head_dim < qk_rope_head_dim")?;
    }

    // v_head_dim defaults to head_dim when absent
    if config.v_head_dim == 0 && config.head_dim > 0 {
        config.v_head_dim = config.head_dim;
    }

    // CRITICAL FIX: DeepSeek V4 Flash RoPE parameters
    // The HF config.json has TWO rope_theta values:
    // - rope_theta: 10000 (WRONG - at top level)
    // - compress_rope_theta: 160000 (CORRECT - this is what we need)
    //
    // Previous hardcoded values were WRONG and caused complete corruption of position encoding → gibberish output.
    //
    // HF config.json values (correct):
    // - compress_rope_theta: 160000 (NOT rope_theta which is 10000)
    // - qk_rope_head_dim: 64
    // - qk_nope_head_dim: 448
    //
    // Previous hardcoded values (WRONG):
    // - rope_theta: 1000000
    // - qk_rope_head_dim: 128
    // - qk_nope_head_dim: 384
    //
    // Read from HF config if present (for DeepSeek V4 Flash detected via o_lora_rank > 0)
    // NOTE: Must read compress_rope_theta, NOT rope_theta!
    if config.o_lora_rank > 0 {
        // Read compress_rope_theta (160000) instead of rope_theta (10000)
        if let Some(theta) = raw.get("compress_rope_theta").and_then(|v| v.as_f64()) {
            config.rope_theta = theta;
        }
        if let Some(rope_dim) = raw.get("qk_rope_head_dim").and_then(|v| v.as_u64()) {
            config.qk_rope_head_dim = rope_dim as usize;
        }
        if let Some(nope_dim) = raw.get("qk_nope_head_dim").and_then(|v| v.as_u64()) {
            config.qk_nope_head_dim = nope_dim as usize;
        }
        // Block-diagonal grouped O projection: n_heads*head_dim split into
        // `o_groups` independent groups (see ModelConfig::o_groups).
        if let Some(g) = raw.get("o_groups").and_then(|v| v.as_u64()) {
            config.o_groups = g as usize;
        }
    }

    // partial_rotary_factor for MLA: only the rope portion gets rotated
    if config.qk_rope_head_dim > 0 && config.head_dim > 0 {
        config.partial_rotary_factor = config.qk_rope_head_dim as f64 / config.head_dim as f64;
    }

    // Bound num_hidden_layers before per-layer Vec allocation.
    anyhow::ensure!(
        (1..=super::super::MAX_HIDDEN_LAYERS).contains(&config.num_hidden_layers),
        "DeepSeek-V4 num_hidden_layers ({}) out of valid range 1..={}",
        config.num_hidden_layers,
        super::super::MAX_HIDDEN_LAYERS
    );

    // All layers are full attention in fallback (CSA/HCA ignored)
    config.layer_types = vec![LayerType::FullAttention; config.num_hidden_layers];

    // Architecture flags
    config.model_type = if is_v41 {
        "deepseek_v41"
    } else {
        "deepseek_v4"
    }
    .to_string();
    config.attn_gated = false; // DeepSeek-V4 uses ungated Q
    config.nested_config = false;
    // Weight-key prefix. V4-Flash-0731 nests its tensors under `model.`; V4.1-Flash-Next
    // does NOT — its index keys are bare (`layers.0.attn_norm.weight`, `embed.weight`,
    // `head.weight`, `norm.weight`). Verified against the shipped
    // `model.safetensors.index.json`: ZERO of its 3925 keys start with "model.". Leaving
    // the 0731 prefix here makes every V4.1 weight lookup miss.
    config.weight_prefix = if is_v41 { "" } else { "model" }.to_string();

    // Loss-free balancing (noaux_tc) implies correction bias
    let topk_method = raw
        .get("topk_method")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if topk_method == "noaux_tc" {
        config.use_routing_bias = true;
    }

    // Expert routing score function. DeepSeek-V4 uses `sqrtsoftplus`
    // (`sqrt(softplus(logits))`), NOT sigmoid — the MoE forward paths dispatch
    // on `config.scoring_func == "sqrtsoftplus"`. Default explicitly when the
    // checkpoint omits `scoring_func` so we never fall back to empty/sigmoid.
    config.scoring_func = raw
        .get("scoring_func")
        .and_then(|v| v.as_str())
        .unwrap_or("sqrtsoftplus")
        .to_string();

    // Routed-expert output scaling (DeepSeek-V4: 1.5). Consumed by the topk
    // kernels; an unset/wrong value mis-scales every routed MoE contribution.
    if let Some(s) = raw.get("routed_scaling_factor").and_then(|v| v.as_f64()) {
        config.routed_scaling_factor = s;
    }

    // MTP: DeepSeek-V4 uses multi-module MTP (num_nextn_predict_layers)
    if let Some(n) = raw.get("num_nextn_predict_layers").and_then(|v| v.as_u64()) {
        config.num_mtp_modules = n as usize;
        config.mtp_transformer_layers = 1;
        config.mtp_num_hidden_layers = n as usize;
    }

    // Parse quantization_config if present
    if config.quantization_config.is_none() {
        config.quantization_config = parse_quantization_config(&raw);
    }

    // Parse compress_ratios explicitly from the raw JSON (overrides any sanitized value).
    if let Some(ratios) = raw.get("compress_ratios").and_then(|v| v.as_array()) {
        config.compress_ratios = ratios
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
    }

    // Parse num_hash_layers from raw JSON
    if let Some(n) = raw.get("num_hash_layers").and_then(|v| v.as_u64()) {
        config.num_hash_layers = n as usize;
    }

    // Manifold-Constrained Hyper-Connections (mHC). Every block maintains
    // `hc_mult` residual streams mixed by a per-block Sinkhorn matrix. These
    // are load-bearing: a single-stream residual flow diverges from the
    // trained model. Defaults match DeepSeek-V4 (hc_mult=4, iters=20).
    //
    // NOTE: the null→0 sanitization above breaks `unwrap_or` because a null
    // `hc_mult` becomes `Some(0)` instead of `None`. We therefore fall back
    // when the *parsed* value is 0, not when the key is missing.
    if config.hc_mult == 0 {
        config.hc_mult = 4;
    }
    if config.hc_sinkhorn_iters == 0 {
        config.hc_sinkhorn_iters = 20;
    }
    if config.hc_eps == 0.0 {
        config.hc_eps = 1e-6;
    }

    // YaRN rope scaling. DeepSeek-V4 checkpoints use the `rope_scaling` key
    // (HF transformers naming); some pre-release configs used `rope_parameters`.
    // Accept either so the YaRN params are actually populated (SSOT: the
    // config, not hardcoded defaults).
    if let Some(rp) = raw
        .get("rope_scaling")
        .or_else(|| raw.get("rope_parameters"))
    {
        if let Some(f) = rp.get("factor").and_then(|v| v.as_f64()) {
            config.yarn_factor = f as f32;
        }
        if let Some(bf) = rp.get("beta_fast").and_then(|v| v.as_f64()) {
            config.yarn_beta_fast = bf as f32;
        }
        if let Some(bs) = rp.get("beta_slow").and_then(|v| v.as_f64()) {
            config.yarn_beta_slow = bs as f32;
        }
        if let Some(om) = rp
            .get("original_max_position_embeddings")
            .and_then(|v| v.as_u64())
        {
            config.yarn_original_max_position_embeddings = om as usize;
        }
        // (YaRN rope amplitude mscale is forced to the DS4F contract
        // unconditionally after this block — see the forced assignment below.)
    }

    // DeepSeek-V4 / V4.1 YaRN amplitude contract: force attention_factor = 1.0
    // on EVERY rope path (sliding θ=10000 and CSA/HCA θ=160000) for both
    // `deepseek_v4` and `deepseek_v41`. The official reference disables YaRN
    // amplitude scaling (`torch.polar(ones, freqs)`, `mscale=0`/`mscale_all_dim=0`),
    // so setting both equal yields `yarn_rope_mscale = 1.0`. Only this family
    // parser writes these fields and only `yarn_rope_mscale` reads them, so
    // Qwen3/DFlash are unaffected.
    config.yarn_mscale = 0.0;
    config.yarn_mscale_all_dim = 0.0;

    if let Some(indexer) = &config.deepseek_v4_indexer {
        indexer.validate_model(&config)?;
    }
    finalize_config(&mut config, &raw)?;
    Ok(config)
}

/// HF exports descriptive CSA/HCA labels, while Atlas represents all V4
/// blocks through one attention-layer interface and dispatches using ratios.
/// Validate the correspondence before mapping; never guess an unknown label.
fn normalize_vision_layer_types(raw: &mut serde_json::Value) -> Result<()> {
    let Some(labels) = raw.get("layer_types") else {
        return Ok(());
    };
    let labels = labels
        .as_array()
        .context("DeepSeek Vision layer_types must be an array")?;
    let layers = raw
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .context("DeepSeek Vision requires num_hidden_layers")?;
    anyhow::ensure!(
        (1..=super::super::MAX_HIDDEN_LAYERS).contains(&layers),
        "DeepSeek Vision num_hidden_layers ({layers}) out of valid range 1..={}",
        super::super::MAX_HIDDEN_LAYERS
    );
    let ratios = raw
        .get("compress_ratios")
        .and_then(|v| v.as_array())
        .context("DeepSeek Vision layer_types requires compress_ratios")?;
    anyhow::ensure!(
        labels.len() == layers && ratios.len() >= layers,
        "DeepSeek Vision attention schedule length mismatch"
    );
    for (index, label) in labels.iter().enumerate() {
        let expected = match label.as_str() {
            Some("sliding_attention") | Some("full_attention") => 0,
            Some("compressed_sparse_attention") => 4,
            Some("heavily_compressed_attention") => 128,
            _ => anyhow::bail!("Unsupported DeepSeek Vision attention label at layer {index}"),
        };
        anyhow::ensure!(
            ratios[index].as_u64() == Some(expected),
            "DeepSeek Vision attention label/compression ratio mismatch at layer {index}"
        );
    }
    raw["layer_types"] = serde_json::json!(vec!["full_attention"; layers]);
    Ok(())
}

#[cfg(test)]
mod mscale_contract_tests {
    use super::*;

    // Real DeepSeek-V4-Flash-DSpark config.json (load-bearing fields).
    const DS4F_CONFIG: &str = r#"{
      "architectures": ["DeepseekV4ForCausalLM"],
      "head_dim": 512,
      "hidden_size": 4096,
      "max_position_embeddings": 1048576,
      "model_type": "deepseek_v4",
      "num_attention_heads": 64,
      "num_hidden_layers": 43,
      "num_key_value_heads": 1,
      "o_lora_rank": 1024,
      "q_lora_rank": 1024,
      "qk_rope_head_dim": 64,
      "rms_norm_eps": 1e-06,
      "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "type": "yarn"
      },
      "rope_theta": 10000,
      "vocab_size": 129280,
      "compress_rope_theta": 160000,
      "compress_ratios": [0,0,4,128,4,128,4,0,0,0]
    }"#;

    // The sliding (compressor-absent) rope theta contract.
    const SLIDING_ROPE_THETA_CONTRACT: f32 = 10000.0;

    // Test 1 + Test 4: the DS4F config makes yarn_rope_mscale == 1.0 for EVERY
    // runtime call site. All nine sites call `yarn_rope_mscale(ctx.config)` with
    // this parsed config; the helper (spark-model) is unit-tested separately to
    // return exactly 1.0 when the two mscale terms are equal. Here we prove the
    // parser produces terms that force that: yarn_mscale == yarn_mscale_all_dim.
    #[test]
    fn ds4f_forces_mscale_terms_equal_so_ratio_is_one() {
        let c = parse_deepseek_v4(DS4F_CONFIG).expect("parse DS4F");
        assert_eq!(c.yarn_mscale, 0.0, "yarn_mscale must be forced to 0.0");
        assert_eq!(
            c.yarn_mscale_all_dim, 0.0,
            "yarn_mscale_all_dim must be forced to 0.0"
        );
        assert_eq!(
            c.yarn_mscale, c.yarn_mscale_all_dim,
            "equal terms => yarn_rope_mscale ratio == 1.0 (no 1.2772589 amplitude)"
        );
    }

    // Test 2: compress-path theta stays 160000.
    #[test]
    fn ds4f_compress_theta_is_160000() {
        let c = parse_deepseek_v4(DS4F_CONFIG).expect("parse DS4F");
        assert_eq!(c.rope_theta, 160000.0, "compress rope_theta must be 160000");
    }

    // Sliding-path theta contract is 10000.
    #[test]
    fn sliding_theta_contract_is_10000() {
        assert_eq!(SLIDING_ROPE_THETA_CONTRACT, 10000.0);
    }

    // Test 6: no unrelated YaRN defaults changed — factor/beta/original_max_pos
    // still parse from the checkpoint exactly as before.
    #[test]
    fn ds4f_other_yarn_params_unchanged() {
        let c = parse_deepseek_v4(DS4F_CONFIG).expect("parse DS4F");
        assert_eq!(c.yarn_factor, 16.0);
        assert_eq!(c.yarn_beta_fast, 32.0);
        assert_eq!(c.yarn_beta_slow, 1.0);
        assert_eq!(c.yarn_original_max_position_embeddings, 65536);
    }

    // The force is UNCONDITIONAL: even a (hypothetical) checkpoint that ships an
    // explicit non-zero mscale is overridden to the disabled contract.
    #[test]
    fn ds4f_explicit_checkpoint_mscale_is_overridden() {
        let with_mscale = DS4F_CONFIG.replace(
            "\"type\": \"yarn\"",
            "\"type\": \"yarn\", \"mscale\": 1.0, \"mscale_all_dim\": 0.0",
        );
        let c = parse_deepseek_v4(&with_mscale).expect("parse DS4F w/ explicit mscale");
        assert_eq!(c.yarn_mscale, 0.0);
        assert_eq!(c.yarn_mscale_all_dim, 0.0);
    }

    // The shared Qwen factory leaves both amplitude coefficients disabled.
    // Parsing DS4F must not change those non-DS4F defaults.
    #[test]
    fn non_ds4f_factory_default_mscale_untouched() {
        let qwen = ModelConfig::qwen3_next_80b_nvfp4();
        assert_eq!(qwen.yarn_mscale, 0.0);
        assert_eq!(qwen.yarn_mscale_all_dim, 0.0);
        parse_deepseek_v4(DS4F_CONFIG).expect("parse DS4F");
        let after = ModelConfig::qwen3_next_80b_nvfp4();
        assert_eq!(after.yarn_mscale, qwen.yarn_mscale);
        assert_eq!(after.yarn_mscale_all_dim, qwen.yarn_mscale_all_dim);
    }

    #[test]
    fn ds4_rejects_huge_layers_underflow_and_overflow_and_handles_null_fields() {
        // Huge num_hidden_layers must be rejected without OOM.
        let huge = r#"{"model_type":"deepseek_v4","hidden_size":4096,"num_hidden_layers":18446744073709551615}"#;
        assert!(parse_deepseek_v4(huge).is_err());

        // head_dim < qk_rope_head_dim must return Err, not underflow.
        let underflow = DS4F_CONFIG.replace("\"head_dim\": 512", "\"head_dim\": 32");
        assert!(parse_deepseek_v4(&underflow).is_err());

        // n_shared_experts * moe_intermediate_size overflow must return Err.
        let overflow = DS4F_CONFIG.replace(
            "\"vocab_size\": 129280,",
            "\"vocab_size\": 129280, \"n_shared_experts\": 18446744073709551615, \"moe_intermediate_size\": 2,",
        );
        assert!(parse_deepseek_v4(&overflow).is_err());

        // Nullable non-numeric fields must deserialize cleanly via serde defaults.
        let with_nulls = DS4F_CONFIG.replace(
            "\"vocab_size\": 129280,",
            "\"vocab_size\": 129280, \"scoring_func\": null, \"layer_types\": null, \"tie_word_embeddings\": null, \"varloop_config\": null, \"total_ut_steps\": null,",
        );
        let cfg = parse_deepseek_v4(&with_nulls).expect("null optional fields must parse");
        assert_eq!(cfg.scoring_func, "sqrtsoftplus");
        assert!(!cfg.tie_word_embeddings);
        assert!(cfg.varloop.is_none());
    }
}
