// SPDX-License-Identifier: AGPL-3.0-only

//! Split out of `config.rs` for file-size budget. Parser for a model family.

#![allow(unused_imports)]

use anyhow::{Context, Result};
use serde_json::Value;

use super::super::{ModelConfig, VisionConfig};

pub(crate) fn parse_vision_config(raw: &serde_json::Value) -> Option<VisionConfig> {
    parse_vision_config_checked(raw).ok().flatten()
}

pub(crate) fn parse_vision_config_checked(raw: &serde_json::Value) -> Result<Option<VisionConfig>> {
    let Some(vc_val) = raw.get("vision_config") else {
        return Ok(None);
    };
    if vc_val.is_null() {
        return Ok(None);
    }
    let Some(vc) = vc_val.as_object() else {
        anyhow::bail!("vision_config must be a JSON object or null");
    };
    let get_usize = |key: &str| -> usize {
        vc.get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    };
    let deepstack_visual_indexes = vc
        .get("deepstack_visual_indexes")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_u64)
                .filter_map(|v| usize::try_from(v).ok())
                .collect()
        })
        .unwrap_or_default();
    let parse_optional_token_id = |key: &str| -> Result<u32> {
        let val = raw
            .get(key)
            .filter(|v| !v.is_null())
            .or_else(|| vc.get(key).filter(|v| !v.is_null()));
        match val {
            None => Ok(0),
            Some(v) => {
                let raw_id = v
                    .as_u64()
                    .with_context(|| format!("{key} must be a non-negative integer"))?;
                u32::try_from(raw_id).with_context(|| format!("{key} exceeds u32::MAX"))
            }
        }
    };
    // Some checkpoints declare the image placeholder token at the TOP
    // level (Qwen3.6: `image_token_id`). Older VL configs embed it under
    // `vision_config`. Read both; fall back to 0 which downstream treats
    // as "use the Qwen3-VL default 151655".
    let image_pad_token_id = parse_optional_token_id("image_token_id")?;
    let video_pad_token_id = parse_optional_token_id("video_token_id")?;
    Ok(Some(VisionConfig {
        model_type: vc
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        depth: get_usize("depth"),
        hidden_size: get_usize("hidden_size"),
        num_heads: get_usize("num_heads"),
        patch_size: get_usize("patch_size"),
        temporal_patch_size: get_usize("temporal_patch_size"),
        spatial_merge_size: get_usize("spatial_merge_size"),
        intermediate_size: get_usize("intermediate_size"),
        out_hidden_size: get_usize("out_hidden_size"),
        in_channels: get_usize("in_channels"),
        image_size: get_usize("image_size"),
        projection_intermediate_size: get_usize("projection_intermediate_size"),
        rms_norm_eps: vc
            .get("rms_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0),
        swiglu_limit: vc
            .get("swiglu_limit")
            .and_then(serde_json::Value::as_f64)
            .map(|value| value as f32),
        deepstack_visual_indexes,
        image_pad_token_id,
        video_pad_token_id,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_vision_config_is_none_and_non_object_or_overflow_token_id_is_err() {
        let null_vc = serde_json::json!({ "vision_config": null });
        assert!(parse_vision_config(&null_vc).is_none());
        assert!(parse_vision_config_checked(&null_vc).unwrap().is_none());

        let bad_vc = serde_json::json!({ "vision_config": "invalid" });
        assert!(parse_vision_config_checked(&bad_vc).is_err());

        let huge_tok = serde_json::json!({
            "image_token_id": (u32::MAX as u64) + 1,
            "vision_config": { "patch_size": 16 }
        });
        assert!(parse_vision_config_checked(&huge_tok).is_err());
    }
}
