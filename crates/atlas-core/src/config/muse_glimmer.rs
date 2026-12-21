// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer (`muse_glimmer`) configuration types.

/// Attention pattern kind for a single Muse Glimmer decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseGlimmerAttnKind {
    /// Local sliding-window causal attention (bounded by `ModelConfig::sliding_window`).
    Sliding,
    /// Global causal attention (unbounded context; typically NoPE when `layer_rope_theta == 0`).
    Full,
}

/// Muse Glimmer-specific architectural scalars and per-layer schedules.
///
/// Stored on [`super::ModelConfig::muse_glimmer`] so unrelated model families
/// carry zero overhead and invalid Muse Glimmer states stay unrepresentable.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerConfig {
    /// Epsilon used by `post_attention_layernorm` and `post_feedforward_layernorm`.
    pub post_norm_eps: f32,
    /// Scale factor applied to unit-RMS-normalized queries (`RMSNorm(q) * qk_scale_factor`).
    pub qk_scale_factor: f32,
    /// Pre-softcap logit multiplier (`T * tanh(logits * output_multiplier / T)`).
    pub output_multiplier: f32,
    /// Per-layer RoPE base frequency; `0.0` disables RoPE (NoPE) on that layer.
    pub layer_rope_theta: Vec<f64>,
    /// Per-layer attention schedule (`Sliding` vs `Full`).
    pub layer_attn_kind: Vec<MuseGlimmerAttnKind>,
    /// Whether `embed_tokens` outputs pass through parameter-free unit RMSNorm.
    pub norm_embeddings: bool,
    /// Full generation stop token set parsed from `eos_token_id` (scalar or array).
    pub eos_token_ids: Vec<u32>,
}

impl MuseGlimmerConfig {
    /// Returns `true` when layer `idx` disables rotary position embeddings (NoPE).
    #[must_use]
    pub fn is_no_rope(&self, idx: usize) -> bool {
        self.layer_rope_theta
            .get(idx)
            .is_some_and(|&theta| theta == 0.0)
    }

    /// Returns the attention kind for layer `idx`, defaulting to `Full` if out of bounds.
    #[must_use]
    pub fn attn_kind(&self, idx: usize) -> MuseGlimmerAttnKind {
        self.layer_attn_kind
            .get(idx)
            .copied()
            .unwrap_or(MuseGlimmerAttnKind::Full)
    }
}
