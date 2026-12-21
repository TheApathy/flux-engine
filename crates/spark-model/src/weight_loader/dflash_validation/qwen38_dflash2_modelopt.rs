// SPDX-License-Identifier: AGPL-3.0-only

use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use spark_runtime::weights::WeightDtype;

use super::config::Dimensions;
use super::qwen38_dflash2::add;
use super::{TensorMetadataSource, require_tensor};
use crate::weight_loader::dflash_loader::DflashConfig;

const MODELOPT_CALIBRATED_TENSOR_COUNT: usize = 186;
const MODELOPT_W4A16_TENSOR_COUNT: usize = 153;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelOptDflash2Mode {
    /// Calibrated NVFP4: BF16 `fc.weight` plus 4-tensor per-layer projections (`input_scale`).
    CalibratedNvfp4,
    /// Weight-only `W4A16_NVFP4`: 3-tensor `fc` plus 3-tensor per-layer projections (no `input_scale`).
    W4a16Nvfp4,
}

impl ModelOptDflash2Mode {
    fn from_algo(algo: &str) -> Option<Self> {
        if algo.eq_ignore_ascii_case("NVFP4") {
            Some(Self::CalibratedNvfp4)
        } else if algo.eq_ignore_ascii_case("W4A16_NVFP4") {
            Some(Self::W4a16Nvfp4)
        } else {
            None
        }
    }

    fn tensor_count(self) -> usize {
        match self {
            Self::CalibratedNvfp4 => MODELOPT_CALIBRATED_TENSOR_COUNT,
            Self::W4a16Nvfp4 => MODELOPT_W4A16_TENSOR_COUNT,
        }
    }

    fn has_input_scale(self) -> bool {
        matches!(self, Self::CalibratedNvfp4)
    }

    fn has_packed_fc(self) -> bool {
        matches!(self, Self::W4a16Nvfp4)
    }
}

pub(super) fn has_tensor_signature(source: &dyn TensorMetadataSource) -> bool {
    source.names().any(|name| {
        let name = name.strip_prefix("model.").unwrap_or(name);
        name.starts_with("layers.")
            && (name.ends_with(".weight_scale")
                || name.ends_with(".weight_scale_2")
                || name.ends_with(".input_scale"))
    })
}

pub(super) fn validate_tensors(
    source: &dyn TensorMetadataSource,
    prefix: &str,
    config: &DflashConfig,
    dim: Dimensions,
) -> Result<()> {
    let quant = config
        .quantization_config
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("ModelOpt DFlash2 tensors require quantization_config"))?;
    ensure!(
        quant.quant_method == "modelopt" && quant.group_size == 16,
        "DFlash2 packed projections require ModelOpt NVFP4/W4A16_NVFP4 group_size=16"
    );
    let mode = ModelOptDflash2Mode::from_algo(&quant.quant_algo).ok_or_else(|| {
        anyhow::anyhow!(
            "unsupported ModelOpt DFlash2 quant_algo `{}` (expected NVFP4 or W4A16_NVFP4)",
            quant.quant_algo
        )
    })?;

    let mut expected = BTreeSet::new();
    if mode.has_packed_fc() {
        validate_projection(
            source,
            &mut expected,
            &format!("{prefix}fc"),
            dim.hidden,
            dim.target_stack,
            mode.has_input_scale(),
        )?;
    } else {
        let fc_name = format!("{prefix}fc.weight");
        add(&mut expected, fc_name.clone())?;
        require_tensor(source, &fc_name, &[dim.hidden, dim.target_stack])?;
    }
    for (name, shape) in [
        (format!("{prefix}hidden_norm.weight"), vec![dim.hidden]),
        (format!("{prefix}norm.weight"), vec![dim.hidden]),
    ] {
        add(&mut expected, name.clone())?;
        require_tensor(source, &name, &shape)?;
    }

    let groups = dim
        .hidden
        .checked_div(16)
        .ok_or_else(|| anyhow::anyhow!("official DFlash2 conv group division failed"))?;
    let projection_rows = 4usize
        .checked_mul(groups)
        .ok_or_else(|| anyhow::anyhow!("official DFlash2 conv projection width overflow"))?;
    for layer in 0..config.num_hidden_layers {
        add_layer_tensors(
            source,
            &mut expected,
            prefix,
            layer,
            dim,
            projection_rows,
            mode.has_input_scale(),
        )?;
    }

    for (name, shape) in [
        (
            format!("{prefix}candidate_selector.hidden_projection.weight"),
            vec![256, dim.hidden],
        ),
        (
            format!("{prefix}candidate_selector.predecessor_codebook"),
            vec![config.vocab_size, 256],
        ),
        (
            format!("{prefix}candidate_selector.successor_codebook"),
            vec![config.vocab_size, 256],
        ),
    ] {
        add(&mut expected, name.clone())?;
        require_tensor(source, &name, &shape)?;
    }

    let expected_count = mode.tensor_count();
    ensure!(
        expected.len() == expected_count,
        "internal ModelOpt DFlash2 tensor census is not {expected_count}"
    );
    let observed = source.names().map(str::to_owned).collect::<BTreeSet<_>>();
    ensure!(
        observed == expected,
        "ModelOpt DFlash2 ({mode:?}) requires the exact {expected_count}-tensor census; missing={:?}, extra={:?}",
        expected.difference(&observed).collect::<Vec<_>>(),
        observed.difference(&expected).collect::<Vec<_>>()
    );
    Ok(())
}

fn add_layer_tensors(
    source: &dyn TensorMetadataSource,
    expected: &mut BTreeSet<String>,
    prefix: &str,
    layer: usize,
    dim: Dimensions,
    projection_rows: usize,
    has_input_scale: bool,
) -> Result<()> {
    let lp = format!("{prefix}layers.{layer}");
    for (suffix, shape) in [
        ("input_layernorm.weight", vec![dim.hidden]),
        ("post_attention_layernorm.weight", vec![dim.hidden]),
        ("self_attn.q_norm.weight", vec![dim.head]),
        ("self_attn.k_norm.weight", vec![dim.head]),
    ] {
        let name = format!("{lp}.{suffix}");
        add(expected, name.clone())?;
        require_tensor(source, &name, &shape)?;
    }
    for (stem, n, k) in [
        ("self_attn.q_proj", dim.query, dim.hidden),
        ("self_attn.k_proj", dim.key_value, dim.hidden),
        ("self_attn.v_proj", dim.key_value, dim.hidden),
        ("self_attn.o_proj", dim.hidden, dim.query),
        ("mlp.gate_proj", dim.intermediate, dim.hidden),
        ("mlp.up_proj", dim.intermediate, dim.hidden),
        ("mlp.down_proj", dim.hidden, dim.intermediate),
    ] {
        validate_projection(
            source,
            expected,
            &format!("{lp}.{stem}"),
            n,
            k,
            has_input_scale,
        )?;
    }
    for stem in ["attention_conv", "mlp_conv"] {
        for (suffix, shape) in [
            ("base_kernel", vec![2, 2, dim.hidden]),
            (
                "kernel_projection.weight",
                vec![projection_rows, dim.hidden],
            ),
        ] {
            let name = format!("{lp}.{stem}.{suffix}");
            add(expected, name.clone())?;
            require_tensor(source, &name, &shape)?;
        }
    }
    Ok(())
}

fn validate_projection(
    source: &dyn TensorMetadataSource,
    expected: &mut BTreeSet<String>,
    stem: &str,
    n: usize,
    k: usize,
    has_input_scale: bool,
) -> Result<()> {
    ensure!(
        k.is_multiple_of(16),
        "ModelOpt input width is not divisible by 16"
    );
    let weight_shape = [n, k / 2];
    let scale_shape = [n, k / 16];
    let mut specs: Vec<(&str, Option<&[usize]>, WeightDtype)> = vec![
        ("weight", Some(&weight_shape), WeightDtype::UInt8),
        ("weight_scale", Some(&scale_shape), WeightDtype::FP8E4M3),
        ("weight_scale_2", None, WeightDtype::FP32),
    ];
    if has_input_scale {
        specs.push(("input_scale", None, WeightDtype::FP32));
    }
    for (suffix, expected_shape, dtype) in specs {
        let name = format!("{stem}.{suffix}");
        add(expected, name.clone())?;
        let tensor = source
            .metadata(&name)
            .ok_or_else(|| anyhow::anyhow!("DFlash checkpoint missing required tensor `{name}`"))?;
        let shape_ok = match expected_shape {
            Some(shape) => tensor.shape == shape,
            None => tensor.shape.is_empty() || tensor.shape == [1],
        };
        ensure!(
            tensor.dtype == dtype && shape_ok,
            "DFlash ModelOpt tensor `{name}` has {:?} {:?}; expected {:?} {}",
            tensor.dtype,
            tensor.shape,
            dtype,
            match expected_shape {
                Some(shape) => format!("{shape:?}"),
                None => "[] or [1]".to_string(),
            }
        );
    }
    Ok(())
}
