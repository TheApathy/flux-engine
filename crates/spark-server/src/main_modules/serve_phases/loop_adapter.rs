// SPDX-License-Identifier: AGPL-3.0-only

//! Startup validation and resolution for `--loop-adapter` (`Looped-Qwen3.8-Flash-Next`
//! v3 latent-looping adapters + `LoopCD`, Issue #18).

use anyhow::{Result, bail, ensure};
use atlas_core::config::{LoopAdapterConfig, LoopCdMode, ModelConfig};

use crate::cli::ServeArgs;

pub(crate) const LOOP_CD_MODE_ENV: &str = "ATLAS_LOOP_CD_MODE";

fn parse_loop_cd_mode(raw: Option<&str>) -> Result<LoopCdMode> {
    match raw.map(str::trim) {
        None | Some("") | Some("hidden") => Ok(LoopCdMode::Hidden),
        Some("logits") => Ok(LoopCdMode::Logits),
        Some(other) => bail!("{LOOP_CD_MODE_ENV} must be \"hidden\" or \"logits\", got {other:?}"),
    }
}

pub(in crate::main_modules) fn resolve_loop_config(
    args: &ServeArgs,
    config: &mut ModelConfig,
) -> Result<()> {
    let Some(ref adapter_path) = args.loop_adapter else {
        if let Some(p) = args.loop_passes
            && p != 1
        {
            bail!("--loop-passes {p} requires --loop-adapter <PATH>");
        }
        if let Some(w) = args.loop_cd_weight
            && w > 0.0
        {
            bail!("--loop-cd-weight {w} requires --loop-adapter <PATH>");
        }
        config.loop_config = None;
        return Ok(());
    };

    ensure!(
        config.is_qwen4_exp(),
        "--loop-adapter is only supported on qwen4_exp models (got model_type={:?})",
        config.model_type
    );
    ensure!(
        args.tp_size <= 1 && args.ep_size <= 1 && args.pp_size <= 1,
        "--loop-adapter currently requires single-rank execution (TP=1, EP=1, PP=1)"
    );

    let mode_raw = std::env::var(LOOP_CD_MODE_ENV).ok();
    let cd_mode = parse_loop_cd_mode(mode_raw.as_deref())?;
    let loop_cfg = LoopAdapterConfig::load_and_validate(
        adapter_path,
        config.num_hidden_layers,
        args.loop_passes,
        args.loop_cd_weight,
        cd_mode,
    )?;

    tracing::info!(
        adapter = %loop_cfg.safetensors_path.display(),
        core_start = loop_cfg.core_start,
        core_end = loop_cfg.core_end,
        loop_passes = loop_cfg.loop_passes,
        max_passes = loop_cfg.max_passes,
        lora_rank = loop_cfg.lora_rank,
        coda_lora_layers = loop_cfg.coda_lora_layers,
        dflash_bridges = loop_cfg.enable_dflash_bridges,
        loop_cd_weight = loop_cfg.loop_cd_weight,
        loop_cd_mode = ?loop_cfg.loop_cd_mode,
        "Resolved qwen4_exp latent-looping adapter (Issue #18)"
    );

    config.loop_config = Some(loop_cfg);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_loop_cd_mode_strictly() {
        assert_eq!(parse_loop_cd_mode(None).unwrap(), LoopCdMode::Hidden);
        assert_eq!(
            parse_loop_cd_mode(Some("hidden")).unwrap(),
            LoopCdMode::Hidden
        );
        assert_eq!(
            parse_loop_cd_mode(Some("logits")).unwrap(),
            LoopCdMode::Logits
        );
        assert!(parse_loop_cd_mode(Some("invalid")).is_err());
    }
}
