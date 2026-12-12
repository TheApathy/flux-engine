// SPDX-License-Identifier: AGPL-3.0-only

//! Native `exlr8-v4` manifest parsing and KL-guided multi-width shard selection.
//! Supports `K6` dense (`mul1`/`mul1-f16`) paired with per-layer `K2/K3/K4` routed MoE.

use crate::bit_budget::{
    BitBudgetError, LayerBudgetCandidate, LayerRateOption, MixedBitBudgetPlan,
    allocate_kl_guided_budget,
};
use crate::trellis::TrellisRate;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use thiserror::Error;

/// Primary and fallback env vars selecting an `exlr8-v4` target average bpw.
pub const ATLAS_EXLR8_TARGET_BPW_ENV: &str = "ATLAS_EXLR8_TARGET_BPW";
pub const FLUX_EXLR8_TARGET_BPW_ENV: &str = "FLUX_EXLR8_TARGET_BPW";
const BPW_RANGE: std::ops::RangeInclusive<f64> = 2.0..=6.0;

/// Errors raised while loading, validating, or solving an `exlr8-v4` manifest.
#[derive(Debug, Error)]
pub enum Exlr8ManifestError {
    #[error("failed to read exlr8 manifest: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse exlr8 manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid exlr8 manifest: {0}")]
    InvalidManifest(String),
    #[error("unknown exlr8 profile '{0}'")]
    UnknownProfile(String),
    #[error("exlr8 manifest has no default_profile configured")]
    MissingDefaultProfile,
    #[error("invalid exlr8 target bpw {value} (expected finite value in 2.0..=6.0)")]
    InvalidTargetBpw { value: f64 },
    #[error("invalid {var}='{raw}': {reason}")]
    InvalidEnvVar {
        var: &'static str,
        raw: String,
        reason: String,
    },
    #[error("exlr8 bit-budget allocation failed: {0}")]
    Budget(#[from] BitBudgetError),
}

/// Optional engine/runtime requirement field (`string` or `list<string>`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Exlr8Requires {
    Single(String),
    Multiple(Vec<String>),
}

impl Default for Exlr8Requires {
    fn default() -> Self {
        Self::Multiple(Vec::new())
    }
}

impl Exlr8Requires {
    #[must_use]
    pub fn as_strs(&self) -> Vec<&str> {
        match self {
            Self::Single(s) => vec![s.as_str()],
            Self::Multiple(v) => v.iter().map(String::as_str).collect(),
        }
    }
}

/// Named width profile stored in an `exlr8-v4` manifest (e.g. `golden-beta` / `bit322`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Exlr8Profile {
    pub description: Option<String>,
    pub target_bpw: Option<f64>,
    pub layer_widths: BTreeMap<String, u8>,
}

/// One encoded routed-expert width (`K2`, `K3`, or `K4`) available for a layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exlr8LayerWidthEntry {
    pub bits: u8,
    pub bytes: u64,
    #[serde(default, alias = "kl")]
    pub kl_divergence: f64,
    #[serde(alias = "index_file")]
    pub expert_index_file: String,
    #[serde(default)]
    pub shards: Vec<String>,
}

/// Per-layer multi-width routed MoE descriptor inside an `exlr8-v4` manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exlr8LayerEntry {
    #[serde(alias = "layer")]
    pub layer_index: usize,
    #[serde(default)]
    pub layer_id: Option<String>,
    pub num_weights: u64,
    pub widths: Vec<Exlr8LayerWidthEntry>,
}

impl Exlr8LayerEntry {
    #[must_use]
    pub fn canonical_id(&self) -> String {
        self.layer_id
            .clone()
            .unwrap_or_else(|| format!("layer_{:02}", self.layer_index))
    }
}

/// Top-level `exlr8-v4` checkpoint manifest.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Exlr8Manifest {
    pub format_version: String,
    pub requires: Exlr8Requires,
    pub codebook: String,
    pub dense_bits: u8,
    pub dense_codebook: Option<String>,
    pub dense_shards: Vec<String>,
    pub dense_num_weights: u64,
    pub dense_bytes: u64,
    pub default_profile: Option<String>,
    pub profiles: BTreeMap<String, Exlr8Profile>,
    pub layers: Vec<Exlr8LayerEntry>,
}

/// How [`Exlr8Manifest::select_width_plan`] picks per-layer routed widths.
#[derive(Clone, Debug, PartialEq)]
pub enum Exlr8SelectionTarget<'a> {
    DefaultProfile,
    Profile(&'a str),
    TargetBpw(f64),
}

/// Chosen routed width and shard paths for one MoE layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Exlr8SelectedLayer {
    pub layer_index: usize,
    pub layer_id: String,
    pub bits: u8,
    pub rate: TrellisRate,
    pub bytes: u64,
    pub kl_divergence: f64,
    pub expert_index_file: String,
    pub shards: Vec<String>,
}

/// Resolved load plan containing only chosen shards and pruned unused widths.
#[derive(Clone, Debug)]
pub struct Exlr8LoadPlan {
    pub profile_name: String,
    pub codebook: String,
    pub dense_bits: u8,
    pub dense_codebook: String,
    pub budget_plan: MixedBitBudgetPlan,
    pub selected_layers: Vec<Exlr8SelectedLayer>,
    pub selected_files: Vec<String>,
    pub pruned_files: Vec<String>,
}

impl Exlr8LoadPlan {
    /// Serialize the solved width profile via [`MixedBitBudgetPlan::to_width_profile_json`].
    #[must_use]
    pub fn to_width_profile_json(&self) -> String {
        self.budget_plan.to_width_profile_json(&self.profile_name)
    }

    /// Map from layer index to chosen routed expert bit-width (`2`, `3`, or `4`).
    #[must_use]
    pub fn layer_width_map(&self) -> BTreeMap<usize, u8> {
        self.selected_layers
            .iter()
            .map(|l| (l.layer_index, l.bits))
            .collect()
    }
}

static EMPTY_PINS: BTreeMap<String, u8> = BTreeMap::new();

impl Exlr8Manifest {
    /// Parse and validate an `exlr8-v4` manifest from JSON.
    pub fn from_json_str(json: &str) -> Result<Self, Exlr8ManifestError> {
        let m: Self = serde_json::from_str(json)?;
        m.validate()?;
        Ok(m)
    }

    /// Load, parse, and validate an `exlr8-v4` manifest from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Exlr8ManifestError> {
        Self::from_json_str(&std::fs::read_to_string(path)?)
    }

    /// Resolved dense codebook, falling back to `self.codebook` when omitted.
    #[must_use]
    pub fn resolved_dense_codebook(&self) -> &str {
        self.dense_codebook.as_deref().unwrap_or(&self.codebook)
    }

    /// Validate structural invariants of this `exlr8-v4` manifest.
    pub fn validate(&self) -> Result<(), Exlr8ManifestError> {
        let cb_ok = |s: &str| matches!(s, "mul1" | "mul1-f16");
        if self.format_version != "exlr8-v4"
            || !cb_ok(&self.codebook)
            || !cb_ok(self.resolved_dense_codebook())
            || !(2..=6).contains(&self.dense_bits)
            || self.layers.is_empty()
        {
            return Err(invalid(
                "bad format_version, codebook, dense_bits, or layers",
            ));
        }
        let mut seen_layers = BTreeSet::new();
        for layer in &self.layers {
            let idx = layer.layer_index;
            if !seen_layers.insert(idx) || layer.num_weights == 0 || layer.widths.is_empty() {
                return Err(invalid(format!("invalid or duplicate layer {idx}")));
            }
            let mut seen_bits = BTreeSet::new();
            for e in &layer.widths {
                let ok = routed_rate(e.bits).is_some()
                    && seen_bits.insert(e.bits)
                    && e.bytes > 0
                    && e.kl_divergence.is_finite()
                    && e.kl_divergence >= 0.0
                    && !e.expert_index_file.trim().is_empty();
                if !ok {
                    return Err(invalid(format!("layer {idx} bad width K{}", e.bits)));
                }
            }
        }
        Ok(())
    }

    /// Select per-layer `K2/K3/K4` routed widths and prune unselected shard files.
    pub fn select_width_plan(
        &self,
        target: Exlr8SelectionTarget<'_>,
    ) -> Result<Exlr8LoadPlan, Exlr8ManifestError> {
        self.validate()?;
        let (profile_name, target_bpw, layer_widths) = match target {
            Exlr8SelectionTarget::DefaultProfile => {
                let n = self
                    .default_profile
                    .as_deref()
                    .ok_or(Exlr8ManifestError::MissingDefaultProfile)?;
                let p = self.lookup_profile(n)?;
                (n.to_owned(), p.target_bpw, &p.layer_widths)
            }
            Exlr8SelectionTarget::Profile(n) => {
                let p = self.lookup_profile(n)?;
                (n.to_owned(), p.target_bpw, &p.layer_widths)
            }
            Exlr8SelectionTarget::TargetBpw(bpw) => {
                validate_bpw(bpw)?;
                (format!("bpw-{bpw:.2}"), Some(bpw), &EMPTY_PINS)
            }
        };

        let mut candidates = Vec::with_capacity(self.layers.len());
        let (mut routed_w, mut max_bytes) = (0u64, 0u64);
        for layer in &self.layers {
            let layer_id = layer.canonical_id();
            routed_w = routed_w.saturating_add(layer.num_weights);
            let pin = layer_widths
                .get(&layer.layer_index.to_string())
                .or_else(|| layer_widths.get(&layer_id))
                .copied();
            let options: Vec<LayerRateOption> = layer
                .widths
                .iter()
                .filter(|w| pin.is_none_or(|p| p == w.bits))
                .map(|w| LayerRateOption {
                    rate: routed_rate(w.bits).expect("validated width"),
                    bytes: w.bytes,
                    kl_divergence: w.kl_divergence,
                })
                .collect();
            if options.is_empty() {
                return Err(invalid(format!(
                    "profile '{profile_name}' pins missing width on layer {}",
                    layer.layer_index
                )));
            }
            max_bytes =
                max_bytes.saturating_add(options.iter().map(|o| o.bytes).max().unwrap_or(0));
            candidates.push(LayerBudgetCandidate {
                layer_id,
                num_weights: layer.num_weights,
                options,
            });
        }

        let target_bytes = match target_bpw {
            Some(bpw) => {
                let total_b = ((bpw * routed_w.saturating_add(self.dense_num_weights) as f64) / 8.0)
                    .floor() as u64;
                if self.dense_num_weights > 0 {
                    total_b.saturating_sub(self.dense_bytes)
                } else {
                    total_b
                }
            }
            None => max_bytes,
        };
        let budget_plan = allocate_kl_guided_budget(&candidates, target_bytes)?;
        Ok(self.assemble_load_plan(profile_name, budget_plan))
    }

    fn lookup_profile(&self, name: &str) -> Result<&Exlr8Profile, Exlr8ManifestError> {
        let p = self
            .profiles
            .get(name)
            .ok_or_else(|| Exlr8ManifestError::UnknownProfile(name.to_owned()))?;
        if let Some(bpw) = p.target_bpw {
            validate_bpw(bpw)?;
        }
        if p.target_bpw.is_none() && p.layer_widths.is_empty() {
            return Err(invalid(format!("empty profile '{name}'")));
        }
        Ok(p)
    }

    fn assemble_load_plan(
        &self,
        profile: String,
        budget_plan: MixedBitBudgetPlan,
    ) -> Exlr8LoadPlan {
        let mut selected_layers = Vec::with_capacity(self.layers.len());
        let (mut sel, mut pruned, mut selected_files) =
            (BTreeSet::new(), BTreeSet::new(), Vec::new());
        let mut add = |f: &str| {
            if sel.insert(f.to_owned()) {
                selected_files.push(f.to_owned());
            }
        };
        self.dense_shards.iter().for_each(|s| add(s));
        for (layer, alloc) in self.layers.iter().zip(&budget_plan.allocations) {
            let bits = alloc.rate.exl3_bits().expect("routed rate has EXL3 bits");
            let c = layer
                .widths
                .iter()
                .find(|w| w.bits == bits)
                .expect("width exists");
            add(&c.expert_index_file);
            c.shards.iter().for_each(|s| add(s));
            for o in layer.widths.iter().filter(|w| w.bits != bits) {
                pruned.insert(o.expert_index_file.clone());
                pruned.extend(o.shards.iter().cloned());
            }
            selected_layers.push(Exlr8SelectedLayer {
                layer_index: layer.layer_index,
                layer_id: alloc.layer_id.clone(),
                bits,
                rate: alloc.rate,
                bytes: alloc.bytes,
                kl_divergence: alloc.kl_divergence,
                expert_index_file: c.expert_index_file.clone(),
                shards: c.shards.clone(),
            });
        }
        let pruned_files = pruned.into_iter().filter(|f| !sel.contains(f)).collect();
        Exlr8LoadPlan {
            profile_name: profile,
            codebook: self.codebook.clone(),
            dense_bits: self.dense_bits,
            dense_codebook: self.resolved_dense_codebook().to_owned(),
            budget_plan,
            selected_layers,
            selected_files,
            pruned_files,
        }
    }
}

/// Read an optional target bpw override from `ATLAS_EXLR8_TARGET_BPW` or `FLUX_EXLR8_TARGET_BPW`.
pub fn target_bpw_from_env() -> Result<Option<f64>, Exlr8ManifestError> {
    for var in [ATLAS_EXLR8_TARGET_BPW_ENV, FLUX_EXLR8_TARGET_BPW_ENV] {
        if let Some(raw) = std::env::var_os(var) {
            let text = raw
                .to_str()
                .ok_or_else(|| env_err(var, &raw.to_string_lossy(), "non-UTF8"))?;
            return parse_target_bpw_str(var, text).map(Some);
        }
    }
    Ok(None)
}

/// Parse a target bpw string from an environment variable and check `2.0..=6.0`.
pub fn parse_target_bpw_str(var: &'static str, raw: &str) -> Result<f64, Exlr8ManifestError> {
    let v = raw
        .trim()
        .parse::<f64>()
        .map_err(|e| env_err(var, raw, e.to_string()))?;
    validate_bpw(v)
        .map(|()| v)
        .map_err(|_| env_err(var, raw, "expected finite value in 2.0..=6.0"))
}

fn invalid(msg: impl Into<String>) -> Exlr8ManifestError {
    Exlr8ManifestError::InvalidManifest(msg.into())
}

fn env_err(var: &'static str, raw: &str, reason: impl Into<String>) -> Exlr8ManifestError {
    Exlr8ManifestError::InvalidEnvVar {
        var,
        raw: raw.to_owned(),
        reason: reason.into(),
    }
}

fn validate_bpw(bpw: f64) -> Result<(), Exlr8ManifestError> {
    (bpw.is_finite() && BPW_RANGE.contains(&bpw))
        .then_some(())
        .ok_or(Exlr8ManifestError::InvalidTargetBpw { value: bpw })
}

const fn routed_rate(bits: u8) -> Option<TrellisRate> {
    match bits {
        2 => Some(TrellisRate::K2),
        3 => Some(TrellisRate::K3),
        4 => Some(TrellisRate::K4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_json() -> String {
        let mk = |i: usize, [k2, k3, k4]: [f64; 3]| {
            format!(
                r#"{{"layer_index":{i},"num_weights":2000000,"widths":[{{"bits":2,"bytes":500000,"kl_divergence":{k2},"expert_index_file":"l{i:02}_k2.idx","shards":["l{i:02}_k2.st"]}},{{"bits":3,"bytes":750000,"kl_divergence":{k3},"expert_index_file":"l{i:02}_k3.idx","shards":["l{i:02}_k3.st"]}},{{"bits":4,"bytes":1000000,"kl_divergence":{k4},"expert_index_file":"l{i:02}_k4.idx","shards":["l{i:02}_k4.st"]}}]}}"#
            )
        };
        format!(
            r#"{{"format_version":"exlr8-v4","requires":["exl3-mul1","exl3-k6-dense"],"codebook":"mul1","dense_bits":6,"dense_codebook":"mul1-f16","dense_shards":["dense_k6.st"],"dense_num_weights":1000000,"dense_bytes":750000,"default_profile":"golden-beta","profiles":{{"golden-beta":{{"target_bpw":3.22}},"bit322":{{"target_bpw":3.22}},"pinned-k3":{{"layer_widths":{{"3":4,"4":3,"5":2,"6":4}}}}}},"layers":[{},{},{},{}]}}"#,
            mk(3, [0.40, 0.10, 0.02]),
            mk(4, [0.08, 0.02, 0.005]),
            mk(5, [0.06, 0.015, 0.004]),
            mk(6, [0.36, 0.09, 0.018])
        )
    }

    #[test]
    fn solves_322_bpw_mixed_widths_shard_pruning_and_rejects_errors() {
        use Exlr8ManifestError::{Budget, InvalidTargetBpw, UnknownProfile};
        use Exlr8SelectionTarget::{DefaultProfile, Profile, TargetBpw};
        let raw = sample_json();
        let m = Exlr8Manifest::from_json_str(&raw).unwrap();
        assert_eq!((m.dense_bits, m.resolved_dense_codebook()), (6, "mul1-f16"));
        assert_eq!(m.requires.as_strs(), ["exl3-mul1", "exl3-k6-dense"]);
        let p = m.select_width_plan(DefaultProfile).unwrap();
        let w = p.layer_width_map();
        assert_eq!(w, BTreeMap::from([(3, 4), (4, 2), (5, 2), (6, 3)]));
        assert!(p.budget_plan.total_bytes <= p.budget_plan.target_bytes);
        assert_eq!((p.selected_files.len(), p.pruned_files.len()), (9, 16));
        assert!(p.selected_files.iter().any(|f| f == "dense_k6.st"));
        assert!(p.selected_files.iter().any(|f| f == "l03_k4.st"));
        assert!(p.pruned_files.iter().any(|f| f == "l03_k2.st"));
        assert!(p.selected_files.iter().all(|f| !p.pruned_files.contains(f)));
        let j = p.to_width_profile_json();
        assert!(j.contains("\"profile\": \"golden-beta\"") && j.contains("\"rate\": \"k4\""));
        for tgt in [Profile("bit322"), TargetBpw(3.22)] {
            assert_eq!(m.select_width_plan(tgt).unwrap().layer_width_map(), w);
        }
        let pin = m.select_width_plan(Profile("pinned-k3")).unwrap();
        assert_eq!(
            pin.layer_width_map(),
            BTreeMap::from([(3, 4), (4, 3), (5, 2), (6, 4)])
        );
        assert!(matches!(
            m.select_width_plan(Profile("x")),
            Err(UnknownProfile(_))
        ));
        assert!(matches!(
            m.select_width_plan(TargetBpw(1.5)),
            Err(InvalidTargetBpw { .. })
        ));
        assert!(matches!(
            m.select_width_plan(TargetBpw(2.0)),
            Err(Budget(_))
        ));
        for (a, b) in [("exlr8-v4", "v3"), ("bits\":6", "bits\":7")] {
            assert!(Exlr8Manifest::from_json_str(&raw.replace(a, b)).is_err());
        }
        assert_eq!(
            parse_target_bpw_str(ATLAS_EXLR8_TARGET_BPW_ENV, "3.22").unwrap(),
            3.22
        );
        for bad in ["bad", "6.5"] {
            assert!(parse_target_bpw_str(FLUX_EXLR8_TARGET_BPW_ENV, bad).is_err());
        }
    }
}
