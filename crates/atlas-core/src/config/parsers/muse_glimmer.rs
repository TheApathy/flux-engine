// SPDX-License-Identifier: AGPL-3.0-only

//! Parser for Meta `muse_glimmer` (`MuseGlimmerForConditionalGeneration`) configs.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use super::super::{
    LayerType, MAX_HIDDEN_LAYERS, ModelConfig, MuseGlimmerAttnKind, MuseGlimmerConfig,
    finalize_config, parse_vision_config_checked,
};

const DEFAULT_SLIDING_WINDOW: u32 = 2048;
const DEFAULT_ROPE_THETA: f64 = 500_000.0;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_POST_NORM_EPS: f32 = 1e-8;
const DEFAULT_QK_SCALE_FACTOR: f32 = 1.0;
const DEFAULT_OUTPUT_MULTIPLIER: f32 = 1.0;

/// Parse a Hugging Face `muse_glimmer` `config.json` into [`ModelConfig`].
///
/// # Errors
/// Returns an error if `text_config` is missing, required dimensions are zero,
/// `layer_types` contains an unknown entry, or per-layer schedules do not match
/// `num_hidden_layers`.
pub(crate) fn parse_muse_glimmer_params(raw: &Value) -> Result<ModelConfig> {
    let tc = raw
        .get("text_config")
        .context("muse_glimmer config missing text_config")?;

    let nested_type = tc
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("muse_glimmer_text");
    ensure!(
        nested_type == "muse_glimmer_text",
        "muse_glimmer requires text_config.model_type=muse_glimmer_text, got {nested_type:?}"
    );

    let read_usize = |key: &str| -> usize {
        tc.get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    };
    let read_f64 =
        |key: &str, default: f64| -> f64 { tc.get(key).and_then(Value::as_f64).unwrap_or(default) };

    let hidden_size = read_usize("hidden_size");
    let num_hidden_layers = read_usize("num_hidden_layers");
    let num_attention_heads = read_usize("num_attention_heads");
    let num_key_value_heads = read_usize("num_key_value_heads");
    let head_dim = read_usize("head_dim");
    let intermediate_size = read_usize("intermediate_size");
    let vocab_size = read_usize("vocab_size");

    ensure!(
        hidden_size > 0
            && (1..=MAX_HIDDEN_LAYERS).contains(&num_hidden_layers)
            && num_attention_heads > 0
            && head_dim > 0,
        "muse_glimmer config has invalid core dims: hidden={hidden_size} layers={num_hidden_layers} q_heads={num_attention_heads} head_dim={head_dim}"
    );
    ensure!(
        num_key_value_heads > 0 && num_attention_heads.is_multiple_of(num_key_value_heads),
        "muse_glimmer config requires num_attention_heads ({num_attention_heads}) divisible by num_key_value_heads ({num_key_value_heads})"
    );

    let layer_attn_kind: Vec<MuseGlimmerAttnKind> = match tc
        .get("layer_types")
        .and_then(Value::as_array)
    {
        Some(arr) => {
            ensure!(
                arr.len() == num_hidden_layers,
                "muse_glimmer layer_types length ({}) != num_hidden_layers ({num_hidden_layers})",
                arr.len()
            );
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("sliding_attention") => Ok(MuseGlimmerAttnKind::Sliding),
                    Some("full_attention") => Ok(MuseGlimmerAttnKind::Full),
                    other => bail!("unknown muse_glimmer layer_types entry: {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?
        }
        None => vec![MuseGlimmerAttnKind::Full; num_hidden_layers],
    };

    let default_theta = tc
        .get("rope_parameters")
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or(DEFAULT_ROPE_THETA);

    let layer_rope_theta: Vec<f64> = match tc.get("layer_rope_theta").and_then(Value::as_array) {
        Some(arr) => {
            ensure!(
                arr.len() == num_hidden_layers,
                "muse_glimmer layer_rope_theta length ({}) != num_hidden_layers ({num_hidden_layers})",
                arr.len()
            );
            arr.iter()
                .map(|v| {
                    v.as_f64()
                        .context("muse_glimmer layer_rope_theta entries must be numbers")
                })
                .collect::<Result<Vec<_>>>()?
        }
        None => vec![default_theta; num_hidden_layers],
    };

    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    config.linear_num_key_heads = 0;
    config.linear_key_head_dim = 0;
    config.linear_num_value_heads = 0;
    config.linear_value_head_dim = 0;
    config.linear_conv_kernel_dim = 0;
    config.num_experts = 0;
    config.num_experts_per_tok = 1;
    config.moe_intermediate_size = 0;
    config.shared_expert_intermediate_size = 0;
    config.norm_topk_prob = false;
    config.mtp_num_hidden_layers = 0;

    config.model_type = "muse_glimmer".to_string();
    config.nested_config = true;
    config.weight_prefix = "model.language_model".to_string();
    config.hidden_size = hidden_size;
    config.num_hidden_layers = num_hidden_layers;
    config.intermediate_size = intermediate_size;
    config.vocab_size = vocab_size;
    config.num_attention_heads = num_attention_heads;
    config.num_key_value_heads = num_key_value_heads;
    config.head_dim = head_dim;
    config.rotary_dim = head_dim;
    config.partial_rotary_factor = 1.0;
    config.layer_types = vec![LayerType::FullAttention; num_hidden_layers];
    config.sliding_window = tc
        .get("sliding_window")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(DEFAULT_SLIDING_WINDOW);
    config.max_position_embeddings = read_usize("max_position_embeddings");
    config.rope_theta = default_theta;
    config.rms_norm_eps = read_f64("rms_norm_eps", DEFAULT_RMS_NORM_EPS);
    config.tie_word_embeddings = tc
        .get("tie_word_embeddings")
        .or_else(|| raw.get("tie_word_embeddings"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let eos_token_ids: Vec<u32> = tc
        .get("eos_token_id")
        .or_else(|| raw.get("eos_token_id"))
        .map(|v| match v {
            Value::Number(n) => n
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .into_iter()
                .collect(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect(),
            _ => Vec::new(),
        })
        .unwrap_or_default();
    ensure!(
        !eos_token_ids.is_empty(),
        "muse_glimmer config missing valid eos_token_id"
    );
    config.eos_token_id = eos_token_ids[0];
    // Parse bos_token_id from text_config / top-level raw, defaulting to 0
    // rather than inheriting Qwen3-Next's 151643.
    config.bos_token_id = match tc.get("bos_token_id").or_else(|| raw.get("bos_token_id")) {
        None | Some(Value::Null) => 0,
        Some(v) => {
            let id = v
                .as_u64()
                .context("muse_glimmer bos_token_id must be a non-negative integer")?;
            u32::try_from(id).context("muse_glimmer bos_token_id exceeds u32::MAX")?
        }
    };
    // Separate `self_attn.gate_proj` tensor (not interleaved inside `q_proj`).
    config.attn_gated = false;
    config.final_logit_softcapping = read_f64("final_logit_softcapping", 0.0) as f32;
    config.embed_scale = 0.0;
    config.vision = parse_vision_config_checked(raw)?;

    let post_norm_eps = read_f64("post_norm_eps", f64::from(DEFAULT_POST_NORM_EPS)) as f32;
    let qk_scale_factor = read_f64("qk_scale_factor", f64::from(DEFAULT_QK_SCALE_FACTOR)) as f32;
    let output_multiplier =
        read_f64("output_multiplier", f64::from(DEFAULT_OUTPUT_MULTIPLIER)) as f32;
    config.muse_glimmer = Some(MuseGlimmerConfig {
        post_norm_eps,
        qk_scale_factor,
        output_multiplier,
        layer_rope_theta,
        layer_attn_kind,
        norm_embeddings: true,
        eos_token_ids,
    });

    finalize_config(&mut config, raw)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Value {
        serde_json::json!({
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "tie_word_embeddings": false,
                "eos_token_id": 200001,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention"
                ]
            }
        })
    }

    #[test]
    fn parses_muse_glimmer_fields_and_nope_schedule() {
        let cfg = parse_muse_glimmer_params(&sample_config()).expect("parse muse_glimmer");
        assert_eq!(cfg.model_type, "muse_glimmer");
        assert_eq!(cfg.hidden_size, 6656);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.sliding_window, 2048);
        assert!(!cfg.attn_gated, "gate_proj is separate, not interleaved");
        assert_eq!(cfg.final_logit_softcapping, 20.0);
        let mg = cfg.muse_glimmer.as_ref().expect("muse_glimmer metadata");
        assert_eq!(mg.post_norm_eps, 1e-8);
        assert!((mg.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((mg.output_multiplier - 0.19611614).abs() < 1e-6);
        assert!(!mg.is_no_rope(0));
        assert!(mg.is_no_rope(3));
        assert_eq!(mg.attn_kind(2), MuseGlimmerAttnKind::Sliding);
        assert_eq!(mg.attn_kind(3), MuseGlimmerAttnKind::Full);
    }

    #[test]
    fn rejects_bad_layer_types_or_length_mismatch() {
        let mut bad = sample_config();
        bad["text_config"]["layer_types"] = serde_json::json!(["sliding_attention", "bogus"]);
        assert!(parse_muse_glimmer_params(&bad).is_err());

        let mut short_theta = sample_config();
        short_theta["text_config"]["layer_rope_theta"] = serde_json::json!([500000.0]);
        assert!(parse_muse_glimmer_params(&short_theta).is_err());
    }

    #[test]
    fn parses_eos_token_id_array_and_rejects_missing_eos() {
        let mut arr_cfg = sample_config();
        arr_cfg["text_config"]["eos_token_id"] = serde_json::json!([200001, 200008]);
        let cfg = parse_muse_glimmer_params(&arr_cfg).expect("parse array eos_token_id");
        assert_eq!(cfg.eos_token_id, 200001);
        let mg = cfg.muse_glimmer.as_ref().expect("muse_glimmer metadata");
        assert_eq!(mg.eos_token_ids, vec![200001, 200008]);

        let mut missing = sample_config();
        missing["text_config"]
            .as_object_mut()
            .expect("text_config object")
            .remove("eos_token_id");
        assert!(parse_muse_glimmer_params(&missing).is_err());

        let mut empty_arr = sample_config();
        empty_arr["text_config"]["eos_token_id"] = serde_json::json!([]);
        assert!(parse_muse_glimmer_params(&empty_arr).is_err());
    }

    #[test]
    fn omitted_layer_types_defaults_every_layer_to_full_attention() {
        let mut cfg_json = sample_config();
        cfg_json["text_config"]
            .as_object_mut()
            .expect("text_config object")
            .remove("layer_types");
        let cfg = parse_muse_glimmer_params(&cfg_json).expect("parse without layer_types");
        let mg = cfg.muse_glimmer.as_ref().expect("muse_glimmer metadata");
        assert_eq!(mg.layer_attn_kind.len(), 4);
        assert!(
            mg.layer_attn_kind
                .iter()
                .all(|&kind| kind == MuseGlimmerAttnKind::Full)
        );
    }

    #[test]
    fn muse_glimmer_parses_bos_token_id_and_rejects_huge_layers() {
        // Default bos_token_id when omitted is 0, not Qwen3's 151643.
        let cfg = parse_muse_glimmer_params(&sample_config()).expect("parse default bos");
        assert_eq!(cfg.bos_token_id, 0);

        let mut with_bos = sample_config();
        with_bos["text_config"]["bos_token_id"] = serde_json::json!(200000);
        let cfg_bos = parse_muse_glimmer_params(&with_bos).expect("parse explicit bos");
        assert_eq!(cfg_bos.bos_token_id, 200000);

        // Huge num_hidden_layers must be rejected without OOM.
        let mut huge = sample_config();
        huge["text_config"]["num_hidden_layers"] = serde_json::json!(u64::MAX);
        assert!(parse_muse_glimmer_params(&huge).is_err());
    }
}
