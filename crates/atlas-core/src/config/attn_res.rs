// SPDX-License-Identifier: AGPL-3.0-only

//! Configuration types and HuggingFace `config.json` parsers for Moonshot /
//! Uzu-inspired Block Attention Residuals (`AttnRes`) and low-rank `MessageGates`.

use std::fmt;

use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum number of prior block residual sources retained per `AttnRes` window.
pub const ATTN_RES_MAX_SOURCES: usize = 16;

/// Default RMSNorm epsilon used by depth-wise `AttnRes` source normalization.
pub const ATTN_RES_DEFAULT_EPSILON: f32 = 1e-6;

const fn default_max_sources() -> usize {
    ATTN_RES_MAX_SOURCES
}

const fn default_epsilon() -> f32 {
    ATTN_RES_DEFAULT_EPSILON
}

/// Validation and parsing errors for [`BlockAttnResConfig`] and [`MessageGateConfig`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[must_use]
pub enum AttnResConfigError {
    /// `max_sources` fell outside `1..=ATTN_RES_MAX_SOURCES`.
    #[error("invalid attn_res max_sources {max_sources} (expected 1..={max_allowed})")]
    InvalidMaxSources {
        max_sources: usize,
        max_allowed: usize,
    },

    /// RMSNorm `epsilon` was non-finite or non-positive.
    #[error("invalid attn_res epsilon {epsilon} (must be finite and > 0)")]
    InvalidEpsilon { epsilon: f32 },

    /// Low-rank `MessageGateConfig::rank` was zero.
    #[error("invalid message_gate rank {rank} (must be > 0)")]
    InvalidMessageGateRank { rank: usize },

    /// `MessageGateConfig::rank` exceeded the model hidden dimension.
    #[error("message_gate rank {rank} exceeds hidden_dim {hidden_dim}")]
    RankExceedsHiddenDim { rank: usize, hidden_dim: usize },

    /// Target model `hidden_dim` was zero during geometry validation.
    #[error("invalid attn_res hidden_dim {hidden_dim} (must be > 0)")]
    InvalidHiddenDim { hidden_dim: usize },

    /// A required or explicitly named config key resolved to JSON `null`.
    #[error("attn_res config key '{key}' must not be null")]
    NullConfigField { key: &'static str },

    /// Underlying `serde_json` parse or conversion error.
    #[error("failed to parse attn_res config json: {message}")]
    Json { message: String },
}

impl From<serde_json::Error> for AttnResConfigError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json {
            message: err.to_string(),
        }
    }
}

/// How depth-wise `AttnRes` reads are allocated across sublayer projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QkvReadMode {
    /// One shared depth-wise read supplies the residual state across Q, K, and V.
    #[default]
    #[serde(alias = "SingleShared", alias = "shared", alias = "single")]
    SingleShared,
    /// Separate depth-wise reads are computed per sublayer / QKV projection.
    #[serde(
        alias = "SeparatePerSublayer",
        alias = "per_sublayer",
        alias = "separate"
    )]
    SeparatePerSublayer,
    /// Separate depth-wise reads are computed for attention and MLP sublayers.
    #[serde(
        alias = "AttentionAndMlp",
        alias = "attn_and_mlp",
        alias = "attention_mlp"
    )]
    AttentionAndMlp,
}

impl QkvReadMode {
    /// Number of independent depth-wise attention reads issued for Q, K, and V.
    #[must_use]
    pub const fn qkv_read_count(self) -> usize {
        match self {
            Self::SingleShared | Self::AttentionAndMlp => 1,
            Self::SeparatePerSublayer => 3,
        }
    }

    /// Total depth-wise read queries per transformer block (attention + MLP).
    #[must_use]
    pub const fn reads_per_block(self) -> usize {
        match self {
            Self::SingleShared => 1,
            Self::AttentionAndMlp => 2,
            Self::SeparatePerSublayer => 4,
        }
    }
}

/// Parameter-sharing policy for the low-rank `MessageGates` projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageProjectionSharing {
    /// Forget and gain gates share one pair of low-rank `(state, message)` projections.
    #[default]
    #[serde(alias = "SharedAcrossGates", alias = "shared")]
    SharedAcrossGates,
    /// Forget and gain gates each own independent low-rank `(state, message)` projections.
    #[serde(alias = "PerGate", alias = "separate")]
    PerGate,
}

impl MessageProjectionSharing {
    /// Number of distinct `(state_proj, msg_proj)` projection pairs required.
    #[must_use]
    pub const fn projection_pair_count(self) -> usize {
        match self {
            Self::SharedAcrossGates => 1,
            Self::PerGate => 2,
        }
    }
}

/// Low-rank `MessageGates` configuration controlling forget/gain residual gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MessageGateConfig {
    /// Low-rank bottleneck dimension (`> 0`).
    pub rank: usize,
    /// Sharing mode across the forget and gain gate projections.
    #[serde(default, alias = "sharing", alias = "proj_sharing")]
    pub projection_sharing: MessageProjectionSharing,
}

impl MessageGateConfig {
    /// Construct a [`MessageGateConfig`] with explicit `rank` and sharing policy.
    #[must_use]
    pub const fn new(rank: usize, projection_sharing: MessageProjectionSharing) -> Self {
        Self {
            rank,
            projection_sharing,
        }
    }

    /// Validate rank invariants independently of model hidden width.
    ///
    /// # Errors
    /// Returns [`AttnResConfigError::InvalidMessageGateRank`] when `rank == 0`.
    pub fn validate(&self) -> Result<(), AttnResConfigError> {
        if self.rank == 0 {
            return Err(AttnResConfigError::InvalidMessageGateRank { rank: self.rank });
        }
        Ok(())
    }

    /// Validate rank invariants against a concrete transformer `hidden_dim`.
    ///
    /// # Errors
    /// Returns an error when `rank == 0`, `hidden_dim == 0`, or `rank > hidden_dim`.
    pub fn validate_for_hidden_dim(&self, hidden_dim: usize) -> Result<(), AttnResConfigError> {
        self.validate()?;
        if hidden_dim == 0 {
            return Err(AttnResConfigError::InvalidHiddenDim { hidden_dim });
        }
        if self.rank > hidden_dim {
            return Err(AttnResConfigError::RankExceedsHiddenDim {
                rank: self.rank,
                hidden_dim,
            });
        }
        Ok(())
    }
}

/// Configuration for Moonshot / Uzu-inspired Block Attention Residuals (`AttnRes`).
///
/// Supports direct JSON deserialization as well as HuggingFace `config.json`
/// envelopes carrying `block_attention_residual` or `attn_res_config` (at top
/// level or nested under `text_config`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BlockAttnResConfig {
    /// Maximum number of source blocks kept in the depth ring (`1..=16`).
    pub max_sources: usize,
    /// Numerical-stability epsilon for `UpcastMode::FullLayer` RMSNorm.
    pub epsilon: f32,
    /// Depth-wise QKV/sublayer read sharing mode.
    pub read_mode: QkvReadMode,
    /// Optional low-rank `MessageGates` configuration for gated residual updates.
    pub message_gate: Option<MessageGateConfig>,
}

impl Default for BlockAttnResConfig {
    fn default() -> Self {
        Self {
            max_sources: ATTN_RES_MAX_SOURCES,
            epsilon: ATTN_RES_DEFAULT_EPSILON,
            read_mode: QkvReadMode::default(),
            message_gate: None,
        }
    }
}

#[derive(Deserialize)]
struct RawBlockAttnResConfig {
    #[serde(
        default = "default_max_sources",
        alias = "block_attn_res_max_sources",
        alias = "num_sources"
    )]
    max_sources: usize,
    #[serde(default = "default_epsilon", alias = "eps", alias = "rms_norm_eps")]
    epsilon: f32,
    #[serde(default, alias = "qkv_read_mode")]
    read_mode: QkvReadMode,
    #[serde(default, alias = "message_gates", alias = "gate")]
    message_gate: Option<MessageGateConfig>,
}

impl From<RawBlockAttnResConfig> for BlockAttnResConfig {
    fn from(raw: RawBlockAttnResConfig) -> Self {
        Self {
            max_sources: raw.max_sources,
            epsilon: raw.epsilon,
            read_mode: raw.read_mode,
            message_gate: raw.message_gate,
        }
    }
}

fn find_hf_subconfig(raw: &Value) -> Option<(&'static str, &Value)> {
    let obj = raw.as_object()?;
    if let Some(v) = obj.get("block_attention_residual") {
        return Some(("block_attention_residual", v));
    }
    if let Some(v) = obj.get("attn_res_config") {
        return Some(("attn_res_config", v));
    }
    if let Some(text_obj) = obj.get("text_config").and_then(Value::as_object) {
        if let Some(v) = text_obj.get("block_attention_residual") {
            return Some(("text_config.block_attention_residual", v));
        }
        if let Some(v) = text_obj.get("attn_res_config") {
            return Some(("text_config.attn_res_config", v));
        }
    }
    None
}

impl<'de> Deserialize<'de> for BlockAttnResConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        let target = match find_hf_subconfig(&value) {
            Some((key, sub)) => {
                if sub.is_null() {
                    return Err(de::Error::custom(format!(
                        "attn_res config key '{key}' is null"
                    )));
                }
                sub
            }
            None => {
                if !value.is_object() {
                    return Err(de::Error::custom(
                        "expected JSON object for BlockAttnResConfig",
                    ));
                }
                &value
            }
        };
        let raw: RawBlockAttnResConfig =
            serde_json::from_value(target.clone()).map_err(de::Error::custom)?;
        Ok(Self::from(raw))
    }
}

impl BlockAttnResConfig {
    /// Parse an optional `block_attention_residual` / `attn_res_config` block
    /// from an HF `config.json` string and validate it.
    ///
    /// Returns `Ok(None)` when neither key is present (or when its JSON value is `null`).
    ///
    /// # Errors
    /// Returns [`AttnResConfigError`] if JSON parsing or config validation fails.
    pub fn from_hf_json(json: &str) -> Result<Option<Self>, AttnResConfigError> {
        let raw: Value = serde_json::from_str(json)?;
        Self::from_hf_value(&raw)
    }

    /// Parse an optional `block_attention_residual` / `attn_res_config` block
    /// from a pre-parsed HF `config.json` [`serde_json::Value`] and validate it.
    ///
    /// Checks top-level keys first, then `text_config`. Returns `Ok(None)` when
    /// absent or `null`.
    ///
    /// # Errors
    /// Returns [`AttnResConfigError`] if deserialization or validation fails.
    pub fn from_hf_value(raw: &Value) -> Result<Option<Self>, AttnResConfigError> {
        let Some((_key, sub)) = find_hf_subconfig(raw) else {
            return Ok(None);
        };
        if sub.is_null() {
            return Ok(None);
        }
        let parsed: RawBlockAttnResConfig = serde_json::from_value(sub.clone())?;
        let cfg = Self::from(parsed);
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Validate configuration bounds and invariants.
    ///
    /// # Errors
    /// Returns [`AttnResConfigError`] if `max_sources` is outside `1..=16`,
    /// `epsilon` is non-finite or `<= 0.0`, or `message_gate` has `rank == 0`.
    pub fn validate(&self) -> Result<(), AttnResConfigError> {
        if !(1..=ATTN_RES_MAX_SOURCES).contains(&self.max_sources) {
            return Err(AttnResConfigError::InvalidMaxSources {
                max_sources: self.max_sources,
                max_allowed: ATTN_RES_MAX_SOURCES,
            });
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(AttnResConfigError::InvalidEpsilon {
                epsilon: self.epsilon,
            });
        }
        if let Some(ref gate) = self.message_gate {
            gate.validate()?;
        }
        Ok(())
    }

    /// Validate configuration bounds against a concrete transformer `hidden_dim`.
    ///
    /// # Errors
    /// Returns [`AttnResConfigError`] when [`Self::validate`] fails, `hidden_dim == 0`,
    /// or `message_gate.rank > hidden_dim`.
    pub fn validate_for_hidden_dim(&self, hidden_dim: usize) -> Result<(), AttnResConfigError> {
        self.validate()?;
        if hidden_dim == 0 {
            return Err(AttnResConfigError::InvalidHiddenDim { hidden_dim });
        }
        if let Some(ref gate) = self.message_gate {
            gate.validate_for_hidden_dim(hidden_dim)?;
        }
        Ok(())
    }
}

impl fmt::Display for QkvReadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingleShared => f.write_str("single_shared"),
            Self::SeparatePerSublayer => f.write_str("separate_per_sublayer"),
            Self::AttentionAndMlp => f.write_str("attention_and_mlp"),
        }
    }
}

impl fmt::Display for MessageProjectionSharing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SharedAcrossGates => f.write_str("shared_across_gates"),
            Self::PerGate => f.write_str("per_gate"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_direct_and_hf_config_envelopes() {
        let direct_json = r#"{
            "max_sources": 12,
            "epsilon": 1e-5,
            "read_mode": "attention_and_mlp",
            "message_gate": {
                "rank": 64,
                "projection_sharing": "per_gate"
            }
        }"#;
        let direct: BlockAttnResConfig = serde_json::from_str(direct_json).expect("direct json");
        direct.validate().expect("valid direct config");
        assert_eq!(direct.max_sources, 12);
        assert_eq!(direct.epsilon, 1e-5);
        assert_eq!(direct.read_mode, QkvReadMode::AttentionAndMlp);
        assert_eq!(
            direct.message_gate,
            Some(MessageGateConfig::new(
                64,
                MessageProjectionSharing::PerGate
            ))
        );

        let hf_block_json = r#"{
            "model_type": "moonshot_attn_res",
            "hidden_size": 2048,
            "block_attention_residual": {
                "max_sources": 8,
                "eps": 1e-6,
                "read_mode": "separate_per_sublayer",
                "message_gate": {
                    "rank": 32,
                    "projection_sharing": "shared_across_gates"
                }
            }
        }"#;
        let from_serde: BlockAttnResConfig =
            serde_json::from_str(hf_block_json).expect("hf block_attention_residual");
        from_serde.validate().expect("valid hf block");
        assert_eq!(from_serde.max_sources, 8);
        assert_eq!(from_serde.read_mode, QkvReadMode::SeparatePerSublayer);
        assert_eq!(
            from_serde.message_gate,
            Some(MessageGateConfig::new(
                32,
                MessageProjectionSharing::SharedAcrossGates
            ))
        );

        let nested_hf_json = r#"{
            "model_type": "qwen_attn_res",
            "text_config": {
                "attn_res_config": {
                    "max_sources": 16,
                    "read_mode": "single_shared",
                    "message_gate": {
                        "rank": 16,
                        "projection_sharing": "per_gate"
                    }
                }
            }
        }"#;
        let parsed = BlockAttnResConfig::from_hf_json(nested_hf_json)
            .expect("nested hf json")
            .expect("present attn_res_config");
        assert_eq!(parsed.max_sources, ATTN_RES_MAX_SOURCES);
        assert_eq!(parsed.epsilon, ATTN_RES_DEFAULT_EPSILON);
        assert_eq!(parsed.read_mode, QkvReadMode::SingleShared);
        assert_eq!(
            parsed.message_gate,
            Some(MessageGateConfig::new(
                16,
                MessageProjectionSharing::PerGate
            ))
        );
    }

    #[test]
    fn rejects_invalid_rank_sources_and_epsilon() {
        let zero_rank_json = r#"{
            "attn_res_config": {
                "max_sources": 8,
                "message_gate": {
                    "rank": 0,
                    "projection_sharing": "shared_across_gates"
                }
            }
        }"#;
        let cfg: BlockAttnResConfig = serde_json::from_str(zero_rank_json).expect("deserialize");
        assert_eq!(
            cfg.validate(),
            Err(AttnResConfigError::InvalidMessageGateRank { rank: 0 })
        );
        assert_eq!(
            BlockAttnResConfig::from_hf_json(zero_rank_json),
            Err(AttnResConfigError::InvalidMessageGateRank { rank: 0 })
        );

        let too_many_sources = BlockAttnResConfig {
            max_sources: ATTN_RES_MAX_SOURCES + 1,
            ..BlockAttnResConfig::default()
        };
        assert_eq!(
            too_many_sources.validate(),
            Err(AttnResConfigError::InvalidMaxSources {
                max_sources: 17,
                max_allowed: 16,
            })
        );

        let zero_sources = BlockAttnResConfig {
            max_sources: 0,
            ..BlockAttnResConfig::default()
        };
        assert_eq!(
            zero_sources.validate(),
            Err(AttnResConfigError::InvalidMaxSources {
                max_sources: 0,
                max_allowed: 16,
            })
        );

        let bad_eps = BlockAttnResConfig {
            epsilon: 0.0,
            ..BlockAttnResConfig::default()
        };
        assert_eq!(
            bad_eps.validate(),
            Err(AttnResConfigError::InvalidEpsilon { epsilon: 0.0 })
        );

        let oversize_rank = BlockAttnResConfig {
            message_gate: Some(MessageGateConfig::new(
                128,
                MessageProjectionSharing::PerGate,
            )),
            ..BlockAttnResConfig::default()
        };
        assert_eq!(
            oversize_rank.validate_for_hidden_dim(64),
            Err(AttnResConfigError::RankExceedsHiddenDim {
                rank: 128,
                hidden_dim: 64,
            })
        );
    }

    #[test]
    fn absent_or_null_hf_config_returns_none() {
        assert_eq!(
            BlockAttnResConfig::from_hf_json(r#"{"hidden_size": 1024}"#).expect("absent"),
            None
        );
        assert_eq!(
            BlockAttnResConfig::from_hf_json(r#"{"block_attention_residual": null}"#)
                .expect("null"),
            None
        );
    }
}
