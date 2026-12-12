// SPDX-License-Identifier: AGPL-3.0-only

//! Native variable-depth looped transformer configuration (`varloop` / Ouro).
//!
//! Parses HuggingFace `config.json` recurrent-depth models (Ouro,
//! `TML-d24-varloop-research`, universal transformers) directly into
//! [`VarLoopConfig`] with zero external `--loop-adapter` file.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default cumulative halting CDF threshold for adaptive variable-depth gates.
pub const DEFAULT_VARLOOP_HALTING_THRESHOLD: f32 = 0.95;

type Res<T> = std::result::Result<T, VarLoopConfigError>;

/// Validation and parsing errors for [`VarLoopConfig`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[must_use]
pub enum VarLoopConfigError {
    #[error("invalid varloop max_steps {0} (must be >= 1)")]
    InvalidMaxSteps(usize),
    #[error("invalid varloop core span [{0}..{1}) for {2} layers")]
    InvalidCoreSpan(usize, usize, usize),
    #[error("invalid varloop halting_threshold {0} (expected finite value in (0.0, 1.0])")]
    InvalidHaltingThreshold(f32),
    #[error("invalid varloop field '{0}': {1}")]
    InvalidField(&'static str, String),
    #[error("varloop slot out of bounds (layer={0}, step={1}): {2}")]
    SlotOutOfBounds(usize, usize, &'static str),
    #[error("varloop effective depth overflowed usize")]
    DepthOverflow,
}

/// Per-token halting gate semantics for variable-depth looped execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarLoopGateKind {
    #[default]
    FixedDepth,
    OuroCdf,
    PonderThreshold,
}

impl VarLoopGateKind {
    /// Parse a HuggingFace `config.json` halting gate label.
    pub fn parse_str(raw: &str) -> Res<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fixed_depth" | "fixed" => Ok(Self::FixedDepth),
            "ouro_cdf" | "ouro" | "cdf" => Ok(Self::OuroCdf),
            "ponder_threshold" | "ponder" | "pondernet" => Ok(Self::PonderThreshold),
            _ => Err(bad("gate_kind", format!("unsupported {raw:?}"))),
        }
    }

    /// Default halting CDF threshold for this gate kind.
    #[must_use]
    pub const fn default_threshold(self) -> f32 {
        match self {
            Self::FixedDepth => 1.0,
            Self::OuroCdf | Self::PonderThreshold => DEFAULT_VARLOOP_HALTING_THRESHOLD,
        }
    }
}

/// Logical KV cache allocation policy across recurrent core steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarLoopKvPolicy {
    #[default]
    PerStepIsolated,
    SharedFinalStep,
}

impl VarLoopKvPolicy {
    /// Parse a HuggingFace `config.json` KV policy label.
    pub fn parse_str(raw: &str) -> Res<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "per_step_isolated" | "isolated" | "per_step" => Ok(Self::PerStepIsolated),
            "shared_final_step" | "shared" | "final_step" => Ok(Self::SharedFinalStep),
            _ => Err(bad("kv_policy", format!("unsupported {raw:?}"))),
        }
    }
}

/// Conditioning mode for per-step loop embeddings injected into core hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopStepEmbedding {
    #[default]
    Disabled,
    PerStepAdditive,
}

impl LoopStepEmbedding {
    /// Parse from a JSON boolean (`loop_embedding_enabled`) or canonical string label.
    pub fn parse_json(value: &Value) -> Res<Self> {
        match value {
            Value::Bool(true) => Ok(Self::PerStepAdditive),
            Value::Bool(false) => Ok(Self::Disabled),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "disabled" | "none" | "false" => Ok(Self::Disabled),
                "per_step_additive" | "additive" | "enabled" | "true" => Ok(Self::PerStepAdditive),
                _ => Err(bad("loop_embedding_enabled", format!("unsupported {s:?}"))),
            },
            _ => Err(bad("loop_embedding_enabled", "expected bool or string")),
        }
    }
}

/// Validated native variable-depth looped transformer configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarLoopConfig {
    pub max_steps: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_hidden_layers: usize,
    pub halting_threshold: f32,
    pub gate_kind: VarLoopGateKind,
    pub kv_policy: VarLoopKvPolicy,
    pub step_embedding: LoopStepEmbedding,
}

impl VarLoopConfig {
    /// Validate geometry, depth, and threshold invariants.
    pub fn validate(&self) -> Res<()> {
        use VarLoopConfigError as E;
        let (s, e, n) = (self.core_start, self.core_end, self.num_hidden_layers);
        if self.max_steps == 0 {
            return Err(E::InvalidMaxSteps(0));
        }
        if n == 0 || s >= e || e > n {
            return Err(E::InvalidCoreSpan(s, e, n));
        }
        let t = self.halting_threshold;
        if !t.is_finite() || t <= 0.0 || t > 1.0 {
            return Err(E::InvalidHaltingThreshold(t));
        }
        self.core_layers()
            .checked_mul(self.max_steps)
            .and_then(|k| k.checked_add(s + self.coda_layers()))
            .ok_or(E::DepthOverflow)?;
        Ok(())
    }

    #[must_use]
    pub const fn prelude_layers(&self) -> usize {
        self.core_start
    }
    #[must_use]
    pub const fn core_layers(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }
    #[must_use]
    pub const fn coda_layers(&self) -> usize {
        self.num_hidden_layers.saturating_sub(self.core_end)
    }
    /// Maximum unrolled depth `prelude + max_steps * core + coda`.
    #[must_use]
    pub const fn effective_depth(&self) -> usize {
        self.core_start + self.max_steps * self.core_layers() + self.coda_layers()
    }
    /// Total logical KV cache layers required under [`Self::kv_policy`].
    #[must_use]
    pub const fn total_kv_layers(&self) -> usize {
        match self.kv_policy {
            VarLoopKvPolicy::PerStepIsolated => self.effective_depth(),
            VarLoopKvPolicy::SharedFinalStep => self.num_hidden_layers,
        }
    }
    #[must_use]
    pub const fn is_core_layer(&self, layer: usize) -> bool {
        layer >= self.core_start && layer < self.core_end
    }

    /// Map `(physical_layer, loop_step)` to its logical KV cache layer index.
    pub fn logical_kv_layer(&self, layer: usize, step: usize) -> Res<usize> {
        use VarLoopConfigError::SlotOutOfBounds as Oob;
        if layer >= self.num_hidden_layers {
            return Err(Oob(layer, step, "layer >= num_hidden_layers"));
        }
        let core = self.is_core_layer(layer);
        if (!core && step != 0) || (core && step >= self.max_steps) {
            return Err(Oob(
                layer,
                step,
                if core {
                    "step >= max_steps"
                } else {
                    "non-core step != 0"
                },
            ));
        }
        if self.kv_policy == VarLoopKvPolicy::SharedFinalStep || layer < self.core_start {
            return Ok(layer);
        }
        let off = if core {
            step * self.core_layers() + (layer - self.core_start)
        } else {
            self.max_steps * self.core_layers() + (layer - self.core_end)
        };
        Ok(self.core_start + off)
    }
}

/// Auto-detect and parse [`VarLoopConfig`] from a HuggingFace `config.json` value.
pub fn parse_varloop_config(raw: &Value, num_layers: usize) -> Res<Option<VarLoopConfig>> {
    use VarLoopConfigError as E;
    let text = raw
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(raw);
    let is_ouro = raw["model_type"] == "ouro" || text["model_type"] == "ouro";
    let is_vl = raw["model_type"] == "varloop" || text["model_type"] == "varloop";
    let obj = match text
        .get("varloop_config")
        .or_else(|| raw.get("varloop_config"))
    {
        Some(Value::Null) | None => None,
        Some(v) if v.is_object() => Some(v),
        Some(_) => return Err(bad("varloop_config", "expected JSON object")),
    };
    let srcs = [obj, Some(text), Some(raw)];
    let ut_set = val(&srcs, "total_ut_steps").is_some();
    let step_keys = [
        "total_ut_steps",
        "num_recurrent_steps",
        "max_loop_depth",
        "max_steps",
    ];
    let steps = unique_usize(&srcs, &step_keys)?;
    if steps == Some(0) {
        return Err(E::InvalidMaxSteps(0));
    }
    if !(is_ouro || is_vl || obj.is_some() || steps.is_some_and(|n| n > 1)) {
        return Ok(None);
    }
    let core_start = unique_usize(&srcs, &["prelude_layers", "core_start"])?.unwrap_or(0);
    let coda = unique_usize(&srcs, &["coda_layers"])?;
    if coda.is_some_and(|c| c > num_layers) {
        return Err(E::InvalidCoreSpan(core_start, 0, num_layers));
    }
    let core_end = match (
        coda.map(|c| num_layers - c),
        unique_usize(&srcs, &["core_end"])?,
    ) {
        (Some(a), Some(b)) if a != b => return Err(bad("core_end", format!("{a} != {b}"))),
        (a, b) => a.or(b).unwrap_or(num_layers),
    };
    let thresh = first_val(&srcs, &["halting_threshold", "early_exit_threshold"])
        .map(|(k, v)| Ok(v.as_f64().ok_or_else(|| bad(k, "expected number"))? as f32))
        .transpose()?;
    let gate_kind = match first_val(&srcs, &["gate_kind", "halting_gate", "exit_gate"]) {
        Some(kv) => VarLoopGateKind::parse_str(as_str(kv)?)?,
        None if is_ouro || ut_set || thresh.is_some_and(|t| t < 1.0) => VarLoopGateKind::OuroCdf,
        None => VarLoopGateKind::FixedDepth,
    };
    let kv_policy = match first_val(&srcs, &["kv_policy", "kv_cache_policy"]) {
        Some(kv) => VarLoopKvPolicy::parse_str(as_str(kv)?)?,
        None => VarLoopKvPolicy::PerStepIsolated,
    };
    let step_embedding = match first_val(&srcs, &["loop_embedding_enabled", "step_embedding"]) {
        Some((_, v)) => LoopStepEmbedding::parse_json(v)?,
        None => LoopStepEmbedding::Disabled,
    };
    let cfg = VarLoopConfig {
        max_steps: steps.unwrap_or(0),
        core_start,
        core_end,
        num_hidden_layers: num_layers,
        halting_threshold: thresh.unwrap_or_else(|| gate_kind.default_threshold()),
        gate_kind,
        kv_policy,
        step_embedding,
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

fn bad(field: &'static str, detail: impl Into<String>) -> VarLoopConfigError {
    VarLoopConfigError::InvalidField(field, detail.into())
}
fn as_str<'a>((k, v): (&'static str, &'a Value)) -> Res<&'a str> {
    v.as_str().ok_or_else(|| bad(k, "expected string"))
}
fn val<'a>(srcs: &[Option<&'a Value>], k: &str) -> Option<&'a Value> {
    srcs.iter()
        .flatten()
        .find_map(|o| o.get(k))
        .filter(|v| !v.is_null())
}
fn first_val<'a>(
    srcs: &[Option<&'a Value>],
    ks: &[&'static str],
) -> Option<(&'static str, &'a Value)> {
    ks.iter().find_map(|&k| val(srcs, k).map(|v| (k, v)))
}

fn unique_usize(srcs: &[Option<&Value>], ks: &[&'static str]) -> Res<Option<usize>> {
    let mut acc = None;
    for &k in ks {
        if let Some(raw) = val(srcs, k) {
            let n = raw.as_u64().ok_or_else(|| bad(k, "expected integer"))?;
            let v = usize::try_from(n).map_err(|_| VarLoopConfigError::DepthOverflow)?;
            if acc.is_some_and(|p| p != v) {
                return Err(bad(k, format!("conflicting value {v}")));
            }
            acc = Some(v);
        }
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_config;

    #[test]
    fn parses_ouro_tml_fixed_adaptive_and_rejects_invalid() {
        let j1 = r#"{"model_type":"ouro","hidden_size":2048,"num_hidden_layers":24,"total_ut_steps":4,"early_exit_threshold":0.92}"#;
        let ouro = parse_config(j1).expect("ouro");
        assert!(!ouro.attn_gated);
        let v = ouro.varloop.expect("ouro varloop");
        assert_eq!((v.max_steps, v.core_start, v.core_end), (4, 0, 24));
        assert_eq!((v.effective_depth(), v.total_kv_layers()), (96, 96));
        assert_eq!(v.gate_kind, VarLoopGateKind::OuroCdf);
        assert_eq!(v.kv_policy, VarLoopKvPolicy::PerStepIsolated);
        assert_eq!(v.step_embedding, LoopStepEmbedding::Disabled);
        assert!((v.halting_threshold - 0.92).abs() < 1e-6);

        let j2 = r#"{"model_type":"varloop","hidden_size":1536,"num_hidden_layers":24,"varloop_config":{"max_loop_depth":6,"prelude_layers":2,"coda_layers":4,"gate_kind":"ponder_threshold","kv_policy":"shared_final_step","loop_embedding_enabled":true}}"#;
        let v = parse_config(j2).expect("tml").varloop.expect("tml vl");
        assert_eq!((v.prelude_layers(), v.core_layers()), (2, 18));
        assert_eq!(
            (v.coda_layers(), v.effective_depth(), v.total_kv_layers()),
            (4, 114, 24)
        );
        assert_eq!(v.gate_kind, VarLoopGateKind::PonderThreshold);
        assert_eq!(v.kv_policy, VarLoopKvPolicy::SharedFinalStep);
        assert_eq!(v.step_embedding, LoopStepEmbedding::PerStepAdditive);
        assert!((v.halting_threshold - 0.95).abs() < 1e-6);

        let j3 = r#"{"model_type":"llama","hidden_size":1024,"num_hidden_layers":10,"num_recurrent_steps":3,"prelude_layers":2,"coda_layers":2}"#;
        let fx = parse_config(j3).expect("fx").varloop.expect("fx vl");
        assert_eq!(fx.gate_kind, VarLoopGateKind::FixedDepth);
        assert_eq!((fx.effective_depth(), fx.total_kv_layers()), (22, 22));
        assert!((fx.halting_threshold - 1.0).abs() < 1e-6);
        assert_eq!(fx.logical_kv_layer(0, 0), Ok(0));
        assert_eq!(fx.logical_kv_layer(2, 1), Ok(8));
        assert_eq!(fx.logical_kv_layer(8, 0), Ok(20));
        assert!(fx.logical_kv_layer(0, 1).is_err());

        let j4 = r#"{"model_type":"llama","hidden_size":1024,"num_hidden_layers":10,"total_ut_steps":3,"kv_policy":"shared_final_step"}"#;
        let ad = parse_config(j4).expect("ad").varloop.expect("ad vl");
        assert_eq!(ad.gate_kind, VarLoopGateKind::OuroCdf);
        assert_eq!((ad.effective_depth(), ad.total_kv_layers()), (30, 10));
        assert!((ad.halting_threshold - 0.95).abs() < 1e-6);
        assert_eq!(ad.logical_kv_layer(5, 2), Ok(5));

        for c in [
            r#""max_loop_depth":0"#,
            r#""max_loop_depth":4,"prelude_layers":4,"coda_layers":4"#,
            r#""max_loop_depth":4,"prelude_layers":9"#,
            r#""max_loop_depth":4,"coda_layers":9"#,
            r#""max_loop_depth":4,"halting_threshold":0.0"#,
            r#""max_loop_depth":4,"halting_threshold":1.05"#,
            r#""max_loop_depth":4,"gate_kind":"unknown""#,
            r#""max_loop_depth":4,"kv_policy":"invalid""#,
            r#""max_loop_depth":4,"prelude_layers":1,"core_start":2"#,
        ] {
            let j = format!(
                r#"{{"model_type":"varloop","hidden_size":512,"num_hidden_layers":8,{c}}}"#
            );
            assert!(parse_config(&j).is_err(), "{c}");
        }
        let j5 = r#"{"model_type":"llama","hidden_size":512,"num_hidden_layers":8}"#;
        assert!(parse_config(j5).expect("plain").varloop.is_none());
    }
}
