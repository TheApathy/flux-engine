// SPDX-License-Identifier: AGPL-3.0-only

//! Latent-looping adapter metadata (`ckpt_final.json` v3) and runtime configuration
//! for `qwen4_exp` (`Looped-Qwen3.8-Flash-Next` / `LoopCD`, Issue #18).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Contrast application domain for `LoopCD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoopCdMode {
    /// Outlier-masked contrast on the `4*H` residual stream before coda (`LoopCD-Hidden`).
    #[default]
    Hidden,
    /// Logit-level contrast `(1 + omega) * logits_T - omega * logits_ref` after `lm_head`.
    Logits,
}

/// Reference pass used by `LoopCD` contrast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoopCdRef {
    /// Contrast final pass `T - 1` against penultimate pass `T - 2` (`m_penult`).
    #[default]
    Prev,
    /// Contrast final pass `T - 1` against initial stock core pass `0` (`m0`).
    First,
}

fn default_true() -> bool {
    true
}

fn default_lora_alpha() -> f32 {
    32.0
}

fn default_dflash_taps() -> Vec<usize> {
    vec![5, 15, 25, 35, 45]
}

/// On-disk `ckpt_final.json` v3 schema for `qwen4_exp` latent-looping adapters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CkptFinalMetadataV3 {
    pub version: u32,
    pub arch: String,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub mode: String,
    pub mixer_rank: usize,
    pub entry_rank: usize,
    pub lora_rank: usize,
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: f32,
    #[serde(default)]
    pub coda_lora_layers: usize,
    #[serde(default = "default_true")]
    pub per_pass_conditioning: bool,
    #[serde(default)]
    pub enable_dflash_bridges: bool,
    #[serde(default = "default_dflash_taps")]
    pub dflash_tap_layers: Vec<usize>,
    #[serde(default)]
    pub loop_cd_omega: f32,
    #[serde(default)]
    pub loop_cd_ref: LoopCdRef,
    #[serde(default = "default_true")]
    pub loop_cd_rms_match: bool,
    #[serde(default = "default_true")]
    pub loop_cd_thinking: bool,
}

/// Validated runtime configuration attached to [`super::ModelConfig`] when `--loop-adapter` is set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopAdapterConfig {
    pub safetensors_path: PathBuf,
    pub metadata_path: PathBuf,
    pub core_start: usize,
    pub core_end: usize,
    pub loop_passes: usize,
    pub max_passes: usize,
    pub mixer_rank: usize,
    pub entry_rank: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub coda_lora_layers: usize,
    pub per_pass_conditioning: bool,
    pub enable_dflash_bridges: bool,
    pub dflash_tap_layers: Vec<usize>,
    pub loop_cd_weight: f32,
    pub loop_cd_mode: LoopCdMode,
    pub loop_cd_ref: LoopCdRef,
    pub loop_cd_rms_match: bool,
    pub loop_cd_thinking: bool,
}

impl LoopAdapterConfig {
    /// Resolve `(ckpt_final.safetensors, ckpt_final.json)` from a directory or `.safetensors` file,
    /// parse `ckpt_final.json` v3, and validate bounds against `num_hidden_layers`.
    ///
    /// # Errors
    /// Returns an error if files are missing, `version != 3`, `arch != "qwen4_exp"`,
    /// `mode != "gated_workspace"`, or pass/weight overrides are out of range.
    pub fn load_and_validate(
        adapter_path: &Path,
        num_hidden_layers: usize,
        passes_override: Option<usize>,
        cd_weight_override: Option<f32>,
        cd_mode: LoopCdMode,
    ) -> Result<Self> {
        let (safetensors_path, metadata_path) = resolve_adapter_files(adapter_path)?;
        let raw = std::fs::read_to_string(&metadata_path).with_context(|| {
            format!("reading loop adapter metadata {}", metadata_path.display())
        })?;
        let meta: CkptFinalMetadataV3 = serde_json::from_str(&raw).with_context(|| {
            format!("parsing loop adapter metadata {}", metadata_path.display())
        })?;
        Self::from_metadata(
            safetensors_path,
            metadata_path,
            meta,
            num_hidden_layers,
            passes_override,
            cd_weight_override,
            cd_mode,
        )
    }

    /// Validate parsed [`CkptFinalMetadataV3`] against target layer geometry and runtime overrides.
    ///
    /// # Errors
    /// Fails closed when schema invariants or numeric bounds are violated.
    pub fn from_metadata(
        safetensors_path: PathBuf,
        metadata_path: PathBuf,
        meta: CkptFinalMetadataV3,
        num_hidden_layers: usize,
        passes_override: Option<usize>,
        cd_weight_override: Option<f32>,
        cd_mode: LoopCdMode,
    ) -> Result<Self> {
        ensure!(
            meta.version == 3,
            "unsupported loop adapter metadata version {} in {} (expected version 3)",
            meta.version,
            metadata_path.display()
        );
        ensure!(
            meta.arch == "qwen4_exp",
            "unsupported loop adapter arch {:?} in {} (expected \"qwen4_exp\")",
            meta.arch,
            metadata_path.display()
        );
        ensure!(
            meta.mode == "gated_workspace",
            "unsupported loop adapter workspace mode {:?} in {} (expected \"gated_workspace\")",
            meta.mode,
            metadata_path.display()
        );
        ensure!(
            meta.core_start < meta.core_end && meta.core_end <= num_hidden_layers,
            "invalid core layer span [{}..{}) for {num_hidden_layers}-layer target",
            meta.core_start,
            meta.core_end
        );
        ensure!(
            meta.core_end
                .checked_add(meta.coda_lora_layers)
                .is_some_and(|end| end <= num_hidden_layers),
            "coda_lora_layers={} starting at core_end={} exceeds {num_hidden_layers} layers",
            meta.coda_lora_layers,
            meta.core_end
        );
        ensure!(
            meta.num_passes >= 2 && meta.num_passes <= 8,
            "invalid adapter max num_passes={} (expected 2..=8)",
            meta.num_passes
        );
        ensure!(
            meta.lora_rank > 0 && meta.lora_rank <= 32,
            "unsupported lora_rank={} (expected 1..=32)",
            meta.lora_rank
        );
        ensure!(
            meta.lora_alpha.is_finite() && meta.lora_alpha > 0.0,
            "invalid lora_alpha={} (expected finite > 0.0)",
            meta.lora_alpha
        );
        if meta.enable_dflash_bridges {
            ensure!(
                !meta.dflash_tap_layers.is_empty(),
                "enable_dflash_bridges requires at least one dflash_tap_layers entry"
            );
        }
        for &tap in &meta.dflash_tap_layers {
            ensure!(
                tap < num_hidden_layers,
                "dflash_tap_layers entry {tap} out of bounds for {num_hidden_layers}-layer target"
            );
        }
        ensure!(
            meta.entry_rank > 0
                && meta.entry_rank <= 256
                && meta.mixer_rank > 0
                && meta.mixer_rank <= 256,
            "unsupported entry_rank={} or mixer_rank={} (expected 1..=256)",
            meta.entry_rank,
            meta.mixer_rank
        );
        let loop_passes = passes_override.unwrap_or(meta.num_passes);
        ensure!(
            (1..=meta.num_passes).contains(&loop_passes),
            "--loop-passes {loop_passes} out of range 1..={} for {}",
            meta.num_passes,
            metadata_path.display()
        );
        let loop_cd_weight = cd_weight_override.unwrap_or(meta.loop_cd_omega);
        ensure!(
            loop_cd_weight.is_finite() && loop_cd_weight >= 0.0,
            "--loop-cd-weight must be finite and >= 0.0, got {loop_cd_weight}"
        );
        if loop_cd_weight > 0.0 && loop_passes <= 1 {
            bail!(
                "--loop-cd-weight {loop_cd_weight} requires --loop-passes >= 2 (got {loop_passes})"
            );
        }
        Ok(Self {
            safetensors_path,
            metadata_path,
            core_start: meta.core_start,
            core_end: meta.core_end,
            loop_passes,
            max_passes: meta.num_passes,
            mixer_rank: meta.mixer_rank,
            entry_rank: meta.entry_rank,
            lora_rank: meta.lora_rank,
            lora_alpha: meta.lora_alpha,
            coda_lora_layers: meta.coda_lora_layers,
            per_pass_conditioning: meta.per_pass_conditioning,
            enable_dflash_bridges: meta.enable_dflash_bridges,
            dflash_tap_layers: meta.dflash_tap_layers,
            loop_cd_weight,
            loop_cd_mode: cd_mode,
            loop_cd_ref: meta.loop_cd_ref,
            loop_cd_rms_match: meta.loop_cd_rms_match,
            loop_cd_thinking: meta.loop_cd_thinking,
        })
    }

    /// Number of extra latent passes (`T - 1`) executed over `[core_start..core_end)`.
    #[must_use]
    pub const fn extra_passes(&self) -> usize {
        self.loop_passes.saturating_sub(1)
    }

    /// Number of layers inside the looped core `[core_start..core_end)`.
    #[must_use]
    pub const fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }

    /// Conditioning indices `(p_idx, rem_idx)` for extra pass `p` in `1..loop_passes`.
    ///
    /// # Panics
    /// Panics if `pass == 0` or `pass >= self.loop_passes`.
    #[must_use]
    pub const fn pass_conditioning_indices(&self, pass: usize) -> (usize, usize) {
        assert!(
            pass >= 1 && pass < self.loop_passes,
            "pass must be in 1..loop_passes"
        );
        let p_idx = pass - 1;
        let rem_idx = self.loop_passes - 1 - pass;
        (p_idx, rem_idx)
    }
}

fn resolve_adapter_files(adapter_path: &Path) -> Result<(PathBuf, PathBuf)> {
    if adapter_path.is_dir() {
        let st = adapter_path.join("ckpt_final.safetensors");
        let js = adapter_path.join("ckpt_final.json");
        ensure!(
            st.is_file(),
            "loop adapter directory {} is missing ckpt_final.safetensors",
            adapter_path.display()
        );
        ensure!(
            js.is_file(),
            "loop adapter directory {} is missing ckpt_final.json",
            adapter_path.display()
        );
        return Ok((st, js));
    }
    ensure!(
        adapter_path.is_file(),
        "loop adapter path {} does not exist",
        adapter_path.display()
    );
    let mut js = adapter_path.with_extension("json");
    if !js.is_file()
        && let Some(parent) = adapter_path.parent()
    {
        let fallback = parent.join("ckpt_final.json");
        if fallback.is_file() {
            js = fallback;
        }
    }
    ensure!(
        js.is_file(),
        "loop adapter metadata JSON not found alongside {}",
        adapter_path.display()
    );
    Ok((adapter_path.to_path_buf(), js))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> CkptFinalMetadataV3 {
        CkptFinalMetadataV3 {
            version: 3,
            arch: "qwen4_exp".to_string(),
            core_start: 16,
            core_end: 32,
            num_passes: 4,
            mode: "gated_workspace".to_string(),
            mixer_rank: 128,
            entry_rank: 128,
            lora_rank: 16,
            lora_alpha: 32.0,
            coda_lora_layers: 8,
            per_pass_conditioning: true,
            enable_dflash_bridges: true,
            dflash_tap_layers: vec![5, 15, 25, 35, 45],
            loop_cd_omega: 0.0,
            loop_cd_ref: LoopCdRef::Prev,
            loop_cd_rms_match: true,
            loop_cd_thinking: true,
        }
    }

    #[test]
    fn validates_v3_metadata_and_pass_indices() {
        let cfg = LoopAdapterConfig::from_metadata(
            PathBuf::from("ckpt_final.safetensors"),
            PathBuf::from("ckpt_final.json"),
            sample_meta(),
            48,
            Some(3),
            Some(0.35),
            LoopCdMode::Hidden,
        )
        .unwrap();
        assert_eq!(cfg.extra_passes(), 2);
        assert_eq!(cfg.core_len(), 16);
        assert_eq!(cfg.pass_conditioning_indices(1), (0, 1));
        assert_eq!(cfg.pass_conditioning_indices(2), (1, 0));
    }

    #[test]
    fn rejects_invalid_version_arch_and_pass_bounds() {
        let mut bad_ver = sample_meta();
        bad_ver.version = 2;
        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                bad_ver,
                48,
                None,
                None,
                LoopCdMode::Hidden,
            )
            .is_err()
        );

        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                sample_meta(),
                48,
                Some(5),
                None,
                LoopCdMode::Hidden,
            )
            .is_err()
        );

        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                sample_meta(),
                48,
                Some(1),
                Some(0.5),
                LoopCdMode::Hidden,
            )
            .is_err()
        );
    }

    #[test]
    fn supports_40_layer_qwen4_35b_a3b_and_rejects_48_layer_overflow() {
        let mut meta_40 = sample_meta();
        meta_40.core_start = 12;
        meta_40.core_end = 28;
        meta_40.coda_lora_layers = 6;
        meta_40.dflash_tap_layers = vec![19, 23, 27, 31, 35];

        let cfg = LoopAdapterConfig::from_metadata(
            PathBuf::from("ckpt_final.safetensors"),
            PathBuf::from("ckpt_final.json"),
            meta_40,
            40,
            Some(4),
            Some(0.25),
            LoopCdMode::Hidden,
        )
        .unwrap();
        assert_eq!(cfg.core_start, 12);
        assert_eq!(cfg.core_end, 28);
        assert_eq!(cfg.core_len(), 16);
        assert_eq!(cfg.extra_passes(), 3);
        assert_eq!(cfg.pass_conditioning_indices(1), (0, 2));
        assert_eq!(cfg.pass_conditioning_indices(3), (2, 0));

        // A 48-layer adapter (core_end=32, coda_lora_layers=10 -> 42 > 40) must fail closed on 40 layers.
        let mut bad_coda = sample_meta();
        bad_coda.coda_lora_layers = 10;
        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                bad_coda,
                40,
                None,
                None,
                LoopCdMode::Hidden,
            )
            .is_err()
        );

        let mut bad_core = sample_meta();
        bad_core.core_end = 41;
        bad_core.coda_lora_layers = 0;
        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                bad_core,
                40,
                None,
                None,
                LoopCdMode::Hidden,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_coda_overflow_invalid_lora_alpha_and_oob_taps() {
        // Overflow in core_end + coda_lora_layers must fail closed, never wrap.
        let mut overflow = sample_meta();
        overflow.coda_lora_layers = usize::MAX - 15;
        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                overflow,
                48,
                None,
                None,
                LoopCdMode::Hidden,
            )
            .is_err()
        );

        for bad_alpha in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut m = sample_meta();
            m.lora_alpha = bad_alpha;
            assert!(
                LoopAdapterConfig::from_metadata(
                    PathBuf::new(),
                    PathBuf::new(),
                    m,
                    48,
                    None,
                    None,
                    LoopCdMode::Hidden,
                )
                .is_err(),
                "expected lora_alpha={bad_alpha} to fail"
            );
        }

        let mut bad_taps = sample_meta();
        bad_taps.dflash_tap_layers = vec![5, 48];
        assert!(
            LoopAdapterConfig::from_metadata(
                PathBuf::new(),
                PathBuf::new(),
                bad_taps,
                48,
                None,
                None,
                LoopCdMode::Hidden,
            )
            .is_err()
        );
    }
}
