// SPDX-License-Identifier: AGPL-3.0-only

use crate::config::{Glm5NextIndexerType, Glm5NextMlpType, LayerType, parse_config};

const GLM53_CONFIG: &str = r#"{
  "model_type": "glm5_next",
  "architectures": ["Glm5NextForConditionalGeneration"],
  "image_token_id": 154854,
  "video_token_id": 154855,
  "vision_config": {
    "model_type": "glm5_next_vision",
    "depth": 24,
    "hidden_size": 1024,
    "num_heads": 16,
    "patch_size": 14,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "intermediate_size": 4096,
    "out_hidden_size": 4096,
    "in_channels": 3,
    "image_size": 448,
    "projection_intermediate_size": 10240,
    "rms_norm_eps": 0.00001,
    "swiglu_limit": 10.0
  },
  "text_config": {
    "model_type": "glm5_next_text",
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 45,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "head_dim": 0,
    "qk_head_dim": 256,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "v_head_dim": 256,
    "linear_attn_config": {
      "num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0,
      "kda_layers": [0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44],
      "full_attn_layers": [3,7,11,15,19,23,27,31,35,39,43]
    },
    "layer_types": [
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention",
      "linear_attention"
    ],
    "mlp_layer_types": [
      "dense", "dense", "dense", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse",
      "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse", "sparse"
    ],
    "indexer_types": ["full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full", "full"],
    "n_routed_experts": 288,
    "n_shared_experts": 1,
    "first_k_dense_replace": 3,
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 2048,
    "scoring_func": "sigmoid",
    "norm_topk_prob": true,
    "routed_scaling_factor": 2.5,
    "topk_method": "noaux_tc",
    "hidden_act": "silu",
    "moe_router_dtype": "float32",
    "attention_bias": false,
    "hc_mult": 4,
    "hc_eps": 0.000001,
    "hc_sinkhorn_iters": 20,
    "mhc": true,
    "mla_use_nope": true,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_topk": 2048,
    "index_kpool": 4,
    "index_kpool_always_select_tail": true,
    "index_kpool_compress": true,
    "index_share_for_mtp_iteration": true,
    "indexer_rope_interleave": true,
    "swiglu_limit": 10.0,
    "num_nextn_predict_layers": 1,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 0.00001,
    "vocab_size": 154880,
    "eos_token_id": [154820, 154827, 154829],
    "pad_token_id": 154820,
    "tie_word_embeddings": false
  },
  "quantization_config": {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
    "modules_to_not_convert": [
      "model.layers.0.self_attn.q_proj", "model.embed_tokens", "lm_head"
    ]
  }
}"#;

#[test]
fn parses_minimal_official_glm53_flash_contract() {
    let cfg = parse_config(GLM53_CONFIG).unwrap();
    assert_eq!(cfg.model_type, "glm5_next");
    assert_eq!(cfg.weight_prefix, "model.language_model");
    assert_eq!(cfg.num_hidden_layers, 45);
    assert_eq!(cfg.num_attention_layers(), 11);
    assert_eq!(cfg.num_ssm_layers(), 34);
    assert_eq!(cfg.layer_type(3), LayerType::FullAttention);
    assert_eq!(cfg.num_experts, 288);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.shared_expert_intermediate_size, 2048);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rotary_dim(), 0);
    assert_eq!(cfg.num_mtp_modules, 1);
    assert_eq!(cfg.eos_token_id, 154820);
    assert_eq!(cfg.stop_token_ids(), [154820, 154827, 154829]);
    let vision = cfg.vision.as_ref().expect("official GLM vision contract");
    assert_eq!(vision.model_type, "glm5_next_vision");
    assert_eq!(vision.depth, 24);
    assert_eq!(vision.hidden_size, 1024);
    assert_eq!(vision.num_heads, 16);
    assert_eq!(vision.patch_size, 14);
    assert_eq!(vision.temporal_patch_size, 2);
    assert_eq!(vision.spatial_merge_size, 2);
    assert_eq!(vision.intermediate_size, 4096);
    assert_eq!(vision.out_hidden_size, 4096);
    assert_eq!(vision.projection_intermediate_size, 10240);
    assert_eq!(vision.image_pad_token_id, 154854);
    assert_eq!(vision.video_pad_token_id, 154855);
    let quant = cfg.quantization_config.as_ref().unwrap();
    assert_eq!(quant.quant_method, "fp8");
    assert_eq!(quant.format, "e4m3");
    assert!(
        quant
            .ignore_modules
            .contains(&"model.language_model.layers.0.self_attn.q_proj".to_string())
    );
    assert!(
        quant
            .ignore_modules
            .contains(&"model.language_model.embed_tokens".to_string())
    );

    let glm = cfg.glm5_next.unwrap();
    assert_eq!(glm.mlp_layer_types[0], Glm5NextMlpType::Dense);
    assert_eq!(glm.mlp_layer_types[3], Glm5NextMlpType::Sparse);
    assert_eq!(glm.indexer_types[43], Glm5NextIndexerType::Full);
    assert_eq!(glm.eos_token_ids, [154820, 154827, 154829]);
    assert_eq!(glm.index_topk, 2048);
    assert_eq!(glm.index_kpool, 4);
    assert_eq!(glm.linear_lower_bound, -5.0);
}

fn exl3_config() -> serde_json::Value {
    let mut raw: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    raw["quantization_config"] = serde_json::json!({
        "quant_method": "exl3",
        "version": "1.4.4",
        "bits": 2.05,
        "head_bits": 5,
        "calibration": {"rows": 250, "cols": 2048},
        "out_scales": "always",
        "codebook": "mul1",
        "modules_to_not_convert": ["model.embed_tokens", "lm_head"],
        "original_quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["model.embed_tokens", "lm_head"]
        }
    });
    raw
}

#[test]
fn admits_only_the_pinned_glm53_exl3_quantization_contract() {
    let raw = exl3_config();
    let config = parse_config(&raw.to_string()).unwrap();
    let quant = config.quantization_config.unwrap();
    assert_eq!(quant.quant_method, "exl3");
    assert!(
        quant
            .ignore_modules
            .contains(&"model.language_model.embed_tokens".to_string())
    );

    for (pointer, replacement, needle) in [
        (
            "/quantization_config/version",
            serde_json::json!("1.4.3"),
            "version",
        ),
        ("/quantization_config/bits", serde_json::json!(2.1), "bits"),
        (
            "/quantization_config/head_bits",
            serde_json::json!(4),
            "head_bits",
        ),
        (
            "/quantization_config/calibration/rows",
            serde_json::json!(249),
            "calibration",
        ),
        (
            "/quantization_config/original_quantization_config/fmt",
            serde_json::json!("e5m2"),
            "original_quantization_config.fmt",
        ),
    ] {
        let mut mutated = exl3_config();
        *mutated.pointer_mut(pointer).unwrap() = replacement;
        let error = parse_config(&mutated.to_string()).unwrap_err();
        assert!(format!("{error:#}").contains(needle), "{error:#}");
    }
}

#[test]
fn rejects_incompatible_kpool_geometry() {
    let json = GLM53_CONFIG.replace("\"index_topk\": 2048", "\"index_topk\": 2047");
    let err = parse_config(&json).unwrap_err().to_string();
    assert!(err.contains("index_topk"), "{err}");
}

#[test]
fn rejects_incompatible_vision_geometry() {
    for (from, to) in [
        ("\"depth\": 24", "\"depth\": 23"),
        ("\"patch_size\": 14", "\"patch_size\": 16"),
        (
            "\"projection_intermediate_size\": 10240",
            "\"projection_intermediate_size\": 4096",
        ),
        ("\"image_token_id\": 154854", "\"image_token_id\": 154853"),
    ] {
        let mutated = GLM53_CONFIG.replace(from, to);
        assert_ne!(mutated, GLM53_CONFIG, "mutation pattern must exist: {from}");
        let err = parse_config(&mutated).unwrap_err();
        assert!(
            format!("{err:#}").contains("unsupported glm5_next vision geometry"),
            "{err:#}"
        );
    }
}

#[test]
fn rejects_load_bearing_abi_mutations() {
    for (from, to) in [
        ("\"n_group\": 1", "\"n_group\": 2"),
        ("\"topk_group\": 1", "\"topk_group\": 2"),
        ("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\""),
        ("\"attention_bias\": false", "\"attention_bias\": true"),
        (
            "\"moe_router_dtype\": \"float32\"",
            "\"moe_router_dtype\": \"bfloat16\"",
        ),
        ("\"qk_head_dim\": 256", "\"qk_head_dim\": 128"),
        (
            "\"first_k_dense_replace\": 3",
            "\"first_k_dense_replace\": 2",
        ),
        (
            "\"full_attn_layers\": [3,7,11,15,19,23,27,31,35,39,43]",
            "\"full_attn_layers\": [3,7,11,15,19,23,27,31,35,39,42]",
        ),
    ] {
        let mutated = GLM53_CONFIG.replace(from, to);
        assert_ne!(mutated, GLM53_CONFIG, "mutation pattern must exist: {from}");
        let err = parse_config(&mutated).unwrap_err();
        assert!(format!("{err:#}").contains("unsupported glm5_next geometry"));
    }
}

#[test]
fn rejects_malformed_or_incompatible_fp8_metadata() {
    for (from, to, needle) in [
        ("\"fmt\": \"e4m3\"", "\"fmt\": \"e5m2\"", "fmt"),
        (
            "\"activation_scheme\": \"dynamic\"",
            "\"activation_scheme\": \"static\"",
            "activation_scheme",
        ),
        (
            "\"weight_block_size\": [128, 128]",
            "\"weight_block_size\": [64, 128]",
            "weight_block_size",
        ),
        (
            "\"model.layers.0.self_attn.q_proj\", \"model.embed_tokens\"",
            "17, \"model.embed_tokens\"",
            "modules_to_not_convert",
        ),
    ] {
        let mutated = GLM53_CONFIG.replace(from, to);
        assert_ne!(mutated, GLM53_CONFIG, "mutation pattern must exist: {from}");
        let err = parse_config(&mutated).unwrap_err();
        assert!(format!("{err:#}").contains(needle), "{err:#}");
    }

    let malformed = GLM53_CONFIG.replace(
        "\"quantization_config\": {",
        "\"quantization_config_unused\": {",
    );
    assert!(
        parse_config(&malformed).is_ok(),
        "absence is the explicit BF16 case"
    );
    let malformed = GLM53_CONFIG.replace(
        "\"quantization_config\": {",
        "\"quantization_config\": null, \"unused\": {",
    );
    let err = parse_config(&malformed).unwrap_err();
    assert!(format!("{err:#}").contains("must be an object"));
}

fn exlr8_v4_config(quant_method: &str) -> serde_json::Value {
    let mut raw: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    raw["quantization_config"] = serde_json::json!({
        "quant_method": quant_method,
        "format_version": "exlr8-v4",
        "version": "4.0.0",
        "codebook": "mul1",
        "dense_codebook": "mul1-f16",
        "dense_bits": 6,
        "expert_widths": [2, 3, 4],
        "target_bpw": 3.22,
        "bits": 3.22,
        "modules_to_not_convert": ["model.embed_tokens", "lm_head"]
    });
    raw
}

fn full_glm53_78l_config(vision_model_type: &str) -> serde_json::Value {
    let mut raw: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    let layer_types: Vec<&str> = (0..78)
        .map(|i| {
            if i % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let kda_layers: Vec<usize> = (0..78).filter(|i| i % 4 != 3).collect();
    let full_attn_layers: Vec<usize> = (3..78).step_by(4).collect();
    let mlp_layer_types: Vec<&str> = (0..78)
        .map(|i| if i < 3 { "dense" } else { "sparse" })
        .collect();
    let indexer_types: Vec<&str> = (0..78).map(|_| "full").collect();

    raw["vision_config"]["model_type"] = serde_json::json!(vision_model_type);
    raw["vision_config"]["out_hidden_size"] = serde_json::json!(6144);
    raw["text_config"]["hidden_size"] = serde_json::json!(6144);
    raw["text_config"]["num_hidden_layers"] = serde_json::json!(78);
    raw["text_config"]["q_lora_rank"] = serde_json::json!(2048);
    raw["text_config"]["n_routed_experts"] = serde_json::json!(256);
    raw["text_config"]["layer_types"] = serde_json::json!(layer_types);
    raw["text_config"]["mlp_layer_types"] = serde_json::json!(mlp_layer_types);
    raw["text_config"]["indexer_types"] = serde_json::json!(indexer_types);
    raw["text_config"]["linear_attn_config"]["kda_layers"] = serde_json::json!(kda_layers);
    raw["text_config"]["linear_attn_config"]["full_attn_layers"] =
        serde_json::json!(full_attn_layers);
    raw["quantization_config"] = serde_json::json!({
        "quant_method": "exlr8-v4",
        "format_version": "exlr8-v4",
        "codebook": "mul1-f16",
        "dense_bits": 6,
        "expert_widths": [2, 3, 4],
        "target_bpw": 3.22,
        "modules_to_not_convert": ["model.embed_tokens", "lm_head"]
    });
    raw
}

#[test]
fn admits_exlr8_and_exlr8_v4_quantization_contracts_and_rejects_invalid_fields() {
    for method in ["exlr8", "exlr8-v4"] {
        let raw = exlr8_v4_config(method);
        let cfg = parse_config(&raw.to_string()).unwrap();
        let quant = cfg.quantization_config.unwrap();
        assert_eq!(quant.quant_method, method);
        assert!(
            quant
                .ignore_modules
                .contains(&"model.language_model.embed_tokens".to_string())
        );
    }

    // Minimal required fields only (optional target_bpw/bits/version/format_version omitted).
    let mut minimal = exlr8_v4_config("exlr8");
    let obj = minimal["quantization_config"].as_object_mut().unwrap();
    obj.remove("target_bpw");
    obj.remove("bits");
    obj.remove("version");
    obj.remove("format_version");
    obj.remove("dense_codebook");
    obj.remove("modules_to_not_convert");
    obj.insert("codebook".into(), serde_json::json!("mul1-f16"));
    obj.insert("dense_bits".into(), serde_json::json!(4));
    obj.insert("expert_widths".into(), serde_json::json!([2, 4]));
    assert!(parse_config(&minimal.to_string()).is_ok());

    for (pointer, replacement, needle) in [
        (
            "/quantization_config/codebook",
            serde_json::json!("mul2"),
            "codebook",
        ),
        (
            "/quantization_config/dense_bits",
            serde_json::json!(7),
            "dense_bits",
        ),
        (
            "/quantization_config/dense_bits",
            serde_json::json!(1),
            "dense_bits",
        ),
        (
            "/quantization_config/expert_widths",
            serde_json::json!([]),
            "expert_widths",
        ),
        (
            "/quantization_config/expert_widths",
            serde_json::json!([2, 3, 5]),
            "expert_widths",
        ),
        (
            "/quantization_config/target_bpw",
            serde_json::json!(1.9),
            "target_bpw",
        ),
        ("/quantization_config/bits", serde_json::json!(6.5), "bits"),
        (
            "/quantization_config/version",
            serde_json::json!(""),
            "version",
        ),
        (
            "/quantization_config/format_version",
            serde_json::json!(""),
            "format_version",
        ),
    ] {
        let mut mutated = exlr8_v4_config("exlr8-v4");
        *mutated.pointer_mut(pointer).unwrap() = replacement;
        let err = parse_config(&mutated.to_string()).unwrap_err();
        assert!(format!("{err:#}").contains(needle), "{err:#}");
    }
}

#[test]
fn admits_full_78_layer_glm53_geometry_with_glm53v_and_exlr8_v4() {
    for vision_type in ["glm53v", "glm5_next_vision"] {
        let raw = full_glm53_78l_config(vision_type);
        let cfg = parse_config(&raw.to_string()).unwrap();
        assert_eq!(cfg.num_hidden_layers, 78);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.hidden_size, 6144);
        assert_eq!(cfg.num_mtp_modules, 1);
        assert_eq!(cfg.num_attention_layers(), 19);
        assert_eq!(cfg.num_ssm_layers(), 59);
        let glm = cfg.glm5_next.as_ref().unwrap();
        assert_eq!(glm.mlp_layer_types[2], Glm5NextMlpType::Dense);
        assert_eq!(glm.mlp_layer_types[3], Glm5NextMlpType::Sparse);
        assert_eq!(glm.mlp_layer_types[77], Glm5NextMlpType::Sparse);
        let vision = cfg.vision.as_ref().unwrap();
        assert_eq!(vision.model_type, vision_type);
        assert_eq!(vision.out_hidden_size, 6144);
        let quant = cfg.quantization_config.as_ref().unwrap();
        assert_eq!(quant.quant_method, "exlr8-v4");
    }

    // Reject wrong expert count on 78L.
    let mut wrong_experts = full_glm53_78l_config("glm53v");
    wrong_experts["text_config"]["n_routed_experts"] = serde_json::json!(288);
    assert!(parse_config(&wrong_experts.to_string()).is_err());

    // Reject dense layer past 0..=2.
    let mut wrong_mlp = full_glm53_78l_config("glm53v");
    wrong_mlp["text_config"]["mlp_layer_types"][3] = serde_json::json!("dense");
    assert!(parse_config(&wrong_mlp.to_string()).is_err());

    // Reject vision out_hidden_size mismatch against text hidden_size.
    let mut wrong_vision = full_glm53_78l_config("glm53v");
    wrong_vision["vision_config"]["out_hidden_size"] = serde_json::json!(4096);
    let err = parse_config(&wrong_vision.to_string()).unwrap_err();
    assert!(
        format!("{err:#}").contains("unsupported glm5_next vision geometry"),
        "{err:#}"
    );
}
