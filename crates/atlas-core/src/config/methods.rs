// SPDX-License-Identifier: AGPL-3.0-only

//! [`ModelConfig`] inherent helper methods. Split out of `config.rs` for
//! file-size budget. Pure derived getters + small predicates over the
//! struct fields.

#![allow(unused_imports)]

use super::{LayerType, ModelConfig};

impl ModelConfig {
    /// Width of the persistent residual stream. Conventional transformers
    /// have one stream; Qwen4-Exp concatenates `hc_count` streams.
    pub fn residual_width(&self) -> usize {
        self.hidden_size.saturating_mul(self.hc_count.max(1))
    }

    /// GQA ratio: number of Q heads per KV head (guaranteed `>= 1`).
    pub fn gqa_ratio(&self) -> usize {
        self.num_attention_heads
            .checked_div(self.num_key_value_heads)
            .filter(|&r| r > 0)
            .unwrap_or(1)
    }

    /// Layer type for a given layer index.
    /// Falls back to `full_attention_interval` if `layer_types` is empty
    /// (`full_attention_interval == 0` treats every layer as full attention,
    /// matching [`Self::num_attention_layers`]).
    pub fn layer_type(&self, layer_idx: usize) -> LayerType {
        if !self.layer_types.is_empty() {
            self.layer_types
                .get(layer_idx)
                .cloned()
                .unwrap_or(LayerType::FullAttention)
        } else if self.full_attention_interval == 0
            || (layer_idx + 1).is_multiple_of(self.full_attention_interval)
        {
            LayerType::FullAttention
        } else {
            LayerType::LinearAttention
        }
    }

    /// Physical full-attention layers in the unlooped trunk (`0..num_hidden_layers`).
    pub fn base_num_attention_layers(&self) -> usize {
        if !self.layer_types.is_empty() {
            self.layer_types
                .iter()
                .filter(|t| **t == LayerType::FullAttention)
                .count()
        } else {
            self.num_hidden_layers
                .checked_div(self.full_attention_interval)
                .unwrap_or(self.num_hidden_layers)
        }
    }

    /// Physical SSM (linear attention) layers in the unlooped trunk (`0..num_hidden_layers`).
    pub fn base_num_ssm_layers(&self) -> usize {
        if !self.layer_types.is_empty() {
            self.layer_types
                .iter()
                .filter(|t| **t == LayerType::LinearAttention)
                .count()
        } else {
            self.num_hidden_layers - self.base_num_attention_layers()
        }
    }

    /// Number of full attention layers, including extra latent core passes when `loop_config` has `T > 1`.
    pub fn num_attention_layers(&self) -> usize {
        let base = self.base_num_attention_layers();
        let Some(ref loop_cfg) = self.loop_config else {
            return base;
        };
        let extra = loop_cfg.extra_passes();
        if extra == 0 {
            return base;
        }
        let core_attn = (loop_cfg.core_start..loop_cfg.core_end)
            .filter(|&i| self.layer_type(i) == LayerType::FullAttention)
            .count();
        base + extra * core_attn
    }

    /// Number of SSM (linear attention) layers, including extra latent core passes when `loop_config` has `T > 1`.
    pub fn num_ssm_layers(&self) -> usize {
        let base = self.base_num_ssm_layers();
        let Some(ref loop_cfg) = self.loop_config else {
            return base;
        };
        let extra = loop_cfg.extra_passes();
        if extra == 0 {
            return base;
        }
        let core_ssm = (loop_cfg.core_start..loop_cfg.core_end)
            .filter(|&i| self.layer_type(i) == LayerType::LinearAttention)
            .count();
        base + extra * core_ssm
    }

    /// Zero-based decoder layer index receiving `qwen4_ple` injection (1-indexed in `ple_layer_ids`).
    #[must_use]
    pub fn qwen4_ple_target_layer(&self) -> Option<usize> {
        self.ple_layer_ids
            .first()
            .copied()
            .and_then(|id| id.checked_sub(1))
    }

    /// Rotary embedding dimension.
    ///
    /// Priority:
    /// 1. Explicit `rotary_dim` field (MiniMax M2 — integer in config.json).
    /// 2. `partial_rotary_factor * head_dim` (Qwen3/Gemma-4 convention — float).
    pub fn rotary_dim(&self) -> usize {
        if self.rotary_dim > 0 {
            self.rotary_dim
        } else {
            (self.partial_rotary_factor * self.head_dim as f64) as usize
        }
    }

    /// Checked SSM projection output size: Q + K + V + Z concatenated.
    #[must_use]
    pub fn checked_ssm_qkvz_size(&self) -> Option<usize> {
        let qk = self
            .linear_num_key_heads
            .checked_mul(self.linear_key_head_dim)?
            .checked_mul(2)?;
        let vz = self
            .linear_num_value_heads
            .checked_mul(self.linear_value_head_dim)?
            .checked_mul(2)?;
        qk.checked_add(vz)
    }

    /// SSM projection output size: Q + K + V + Z concatenated.
    pub fn ssm_qkvz_size(&self) -> usize {
        self.checked_ssm_qkvz_size()
            .expect("ModelConfig::ssm_qkvz_size overflowed usize")
    }

    /// Checked SSM QKV projection output size (without Z): Q + K + V.
    #[must_use]
    pub fn checked_ssm_qkv_size(&self) -> Option<usize> {
        let qk = self
            .linear_num_key_heads
            .checked_mul(self.linear_key_head_dim)?
            .checked_mul(2)?;
        let v = self
            .linear_num_value_heads
            .checked_mul(self.linear_value_head_dim)?;
        qk.checked_add(v)
    }

    /// SSM QKV projection output size (without Z): Q + K + V.
    pub fn ssm_qkv_size(&self) -> usize {
        self.checked_ssm_qkv_size()
            .expect("ModelConfig::ssm_qkv_size overflowed usize")
    }

    /// Checked SSM Z gate projection output size.
    #[must_use]
    pub fn checked_ssm_z_size(&self) -> Option<usize> {
        self.linear_num_value_heads
            .checked_mul(self.linear_value_head_dim)
    }

    /// SSM Z gate projection output size.
    pub fn ssm_z_size(&self) -> usize {
        self.checked_ssm_z_size()
            .expect("ModelConfig::ssm_z_size overflowed usize")
    }

    /// Checked SSM beta+alpha projection output size.
    #[must_use]
    pub fn checked_ssm_ba_size(&self) -> Option<usize> {
        self.linear_num_value_heads.checked_mul(2)
    }

    /// SSM beta+alpha projection output size.
    pub fn ssm_ba_size(&self) -> usize {
        self.checked_ssm_ba_size()
            .expect("ModelConfig::ssm_ba_size overflowed usize")
    }

    /// Range of expert indices local to this EP rank.
    /// Returns (start, end) where start is inclusive and end is exclusive.
    pub fn local_expert_range(&self) -> (usize, usize) {
        if self.ep_world_size <= 1 {
            return (0, self.num_experts);
        }
        let per_rank = self.num_experts / self.ep_world_size;
        let start = self.ep_rank * per_rank;
        let end = if self.ep_rank == self.ep_world_size - 1 {
            self.num_experts // last rank gets remainder
        } else {
            start + per_rank
        };
        (start, end)
    }

    /// Whether the given expert ID is local to this EP rank.
    pub fn is_local_expert(&self, expert_id: usize) -> bool {
        let (start, end) = self.local_expert_range();
        expert_id >= start && expert_id < end
    }

    /// Range `[start, end)` of a `total`-sized dimension owned by this TP rank.
    /// `total` must be divisible by `tp_world_size`. Returns `(0, total)` when
    /// TP is disabled.
    pub fn tp_shard_range(&self, total: usize) -> (usize, usize) {
        if self.tp_world_size <= 1 {
            return (0, total);
        }
        debug_assert!(
            total.is_multiple_of(self.tp_world_size),
            "tp_shard_range: total={} not divisible by tp_world_size={}",
            total,
            self.tp_world_size,
        );
        let per_rank = total / self.tp_world_size;
        let start = self.tp_rank * per_rank;
        (start, start + per_rank)
    }

    /// Per-rank shard size for a `total`-sized dimension under TP.
    pub fn tp_shard_dim(&self, total: usize) -> usize {
        if self.tp_world_size <= 1 {
            return total;
        }
        total / self.tp_world_size
    }

    /// Effective KV-head TP shard divisor (`tp_world_size / tp_kv_replicate`).
    /// Equals `tp_world_size` when KV heads are not replicated, or the global KV
    /// head count when `tp_world_size > global_kv_heads` (e.g. `2` at `TP=4, kv=2`).
    pub fn kv_tp_size(&self) -> usize {
        let tp = self.tp_world_size.max(1);
        let rep = self.tp_kv_replicate.max(1);
        (tp / rep).max(1)
    }

    /// KV-head shard index owned by this TP rank (`tp_rank / tp_kv_replicate`).
    pub fn kv_tp_rank(&self) -> usize {
        let rep = self.tp_kv_replicate.max(1);
        self.tp_rank / rep
    }

    /// Weight key prefix for layer-level weights.
    /// Returns `"model.layers.{global_idx}"` when `weight_prefix` is empty,
    /// or `"{weight_prefix}.layers.{global_idx}"` otherwise (e.g.
    /// `"model.language_model.layers.{global_idx}"` for conditional-generation models).
    /// Accounts for `pp_layer_offset` when pipeline parallelism slices stages.
    pub fn layer_prefix(&self, layer_idx: usize) -> String {
        let global_idx = self.pp_layer_offset + layer_idx;
        if self.weight_prefix.is_empty() {
            format!("model.layers.{global_idx}")
        } else {
            format!("{}.layers.{global_idx}", self.weight_prefix)
        }
    }

    /// Global `[start, end)` layer range owned by this pipeline stage.
    pub fn pp_layer_range(&self) -> (usize, usize) {
        (
            self.pp_layer_offset,
            self.pp_layer_offset + self.num_hidden_layers,
        )
    }

    /// True when this instance executes the first pipeline stage (embedding + stage 0).
    pub fn is_first_pp_stage(&self) -> bool {
        self.pp_world_size <= 1 || self.pp_rank == 0
    }

    /// True when this instance executes the final pipeline stage (final norm / mixer + LM head).
    pub fn is_last_pp_stage(&self) -> bool {
        let pp = self.pp_world_size.max(1);
        pp <= 1 || self.pp_rank + 1 == pp
    }

    /// Derive model-agnostic capabilities from this config.
    pub fn capabilities(&self) -> crate::capabilities::ModelCapabilities {
        crate::capabilities::ModelCapabilities::from_config(self)
    }

    // ── Factory sub-dispatch predicates ──
    // Used only by loader_for_config() to select the right weight loader
    // within the qwen3_5_moe model_type family. Not for general use —
    // prefer config fields (attn_gated, nested_config) or capabilities.

    /// Factory use only. Prefer `config.attn_gated` or `config.capabilities()`.
    pub fn is_qwen35(&self) -> bool {
        self.model_type == "qwen3_5_moe"
    }

    /// Factory use only.
    pub fn is_qwen35_dense(&self) -> bool {
        self.model_type == "qwen3_5" && self.num_experts == 0
    }

    /// Factory use only.
    ///
    /// Recognises the upstream `qwen3_vl_moe` model_type (Qwen3-VL MoE)
    /// and Qwen3.5-VL — which ships with `model_type = "qwen3_5"` plus
    /// `architectures = ["Qwen3_5ForConditionalGeneration"]` and a
    /// populated `vision_config` block. The vision_config presence is
    /// the durable signal: the trunk model_type stays `qwen3_5` whether
    /// the checkpoint is text-only or VL, but VL ships an extra
    /// vision encoder which the parser exposes as `config.vision`.
    pub fn is_qwen3_vl(&self) -> bool {
        if self.model_type == "qwen3_vl_moe" {
            return true;
        }
        // Qwen3.5-VL: trunk model_type is `qwen3_5`; the vision tower
        // is detected by the parsed `vision_config` block.
        if self.model_type == "qwen3_5" && self.vision.is_some() {
            return true;
        }
        false
    }

    /// Qwen4 experimental architecture used by Qwen3.8-Flash-Next.
    pub fn is_qwen4_exp(&self) -> bool {
        self.model_type == "qwen4_exp"
    }

    /// True for dense Qwen4 (`qwen4` / `qwen4_text` canonicalized to `qwen4_exp` with `num_experts == 0`).
    #[must_use]
    pub fn is_qwen4_dense(&self) -> bool {
        self.is_qwen4_exp() && self.num_experts == 0
    }

    /// The model-level final RMSNorm is an identity for architectures whose
    /// terminal mixer already performs the final normalization. Qwen4-Exp's
    /// learned model-level hyperconnection mixer owns that normalization and
    /// feeds its H-wide output directly to the LM head.
    pub fn final_norm_is_identity(&self) -> bool {
        self.is_qwen4_exp()
    }

    /// Whether to skip NVFP4 quantization of the LM head.
    /// MLA models (kv_lora_rank > 0) lose logit precision under NVFP4.
    /// Gemma-4 dense (31B): the LM head ties to BF16 embed_tokens whose
    /// rows have heavy outliers (final_norm.weight max=510, several
    /// embedding rows in similar range). The runtime BF16→NVFP4 path
    /// uses a single per-tensor absmax for `scale2`, which forces a
    /// coarse scale that loses ~7 bits in normal-magnitude rows. For a
    /// 262 144-row vocab matrix that compounds into the 0.14-margin
    /// argmax flip on creative prompts (quantization noise in the
    /// tiebreak logit channel). Skipping the
    /// runtime quantization keeps the LM head as plain BF16 dense; the
    /// FP32 lm_head path (gated by `ATLAS_GEMMA4_FP32_LMHEAD=1`) can
    /// then act on full-precision weights without the NVFP4 floor.
    pub fn skip_lm_head_quantization(&self) -> bool {
        if self.kv_lora_rank > 0 {
            return true;
        }
        if self.model_type == "gemma4" && self.num_experts == 0 {
            // Allow rollback via env for A/B testing.
            return std::env::var("ATLAS_GEMMA4_LMHEAD_NVFP4").ok().as_deref() != Some("1");
        }
        false
    }

    /// Whether to use an FP32 residual stream (`hidden_states`/residual buffers).
    ///
    /// - Dense Gemma-4 (`num_experts == 0`): defaults to `true` (override with
    ///   `ATLAS_GEMMA4_FP32=0`); Gemma-4 MoE always returns `false`.
    /// - Other non-GDN models (`linear_num_key_heads == 0`): always `false` (BF16).
    /// - GDN models (e.g. Qwen3.5): controlled by `ATLAS_FP32_RESIDUAL`, falling
    ///   back to the build-time `HARDWARE.toml` `use_fp32_residual` default baked
    ///   by `atlas-core/build.rs`. FP32 avoids BF16 truncation across deep stacks
    ///   at 2× residual memory bandwidth cost (so GB10 defaults to BF16 while HBM
    ///   targets can enable FP32).
    pub fn use_fp32_residual(&self) -> bool {
        // Gemma-4 dense variants (31B) opt into FP32 residual to survive
        // cumulative layer_scalar underflow. Gemma-4 MoE variants (26B)
        // have a dual-FFN decode branch (`qwen3_attention/trait_impl/`)
        // where `moe_ffn.forward(hidden, …)` reads the raw hidden pointer
        // — that path is not FP32-aware. Enabling FP32 residual on 26B
        // makes the MoE path read FP32 bytes as BF16, corrupting decode.
        //
        // Gate on "has MoE experts": dense Gemma-4 (31B) gets FP32; MoE
        // Gemma-4 (26B) keeps BF16. Env var `ATLAS_GEMMA4_FP32=0`
        // disables even for 31B for A/B testing.
        if self.model_type == "gemma4" {
            if self.num_experts > 0 {
                return false; // Gemma-4 MoE path not FP32-safe
            }
            return std::env::var("ATLAS_GEMMA4_FP32").ok().as_deref() != Some("0");
        }
        if self.linear_num_key_heads == 0 {
            return false; // Other non-GDN models have BF16 residual only
        }
        // Check env override first, then fall back to build-time default
        match std::env::var("ATLAS_FP32_RESIDUAL") {
            Ok(v) => v == "1" || v.eq_ignore_ascii_case("true"),
            Err(_) => {
                // Build-time default from HARDWARE.toml (baked by atlas-core/build.rs)
                option_env!("ATLAS_HW_FP32_RESIDUAL").map_or(false, |v| v == "1" || v == "true")
            }
        }
    }

    /// Checked Mamba-2 `d_inner = mamba_num_heads * mamba_head_dim`.
    #[must_use]
    pub fn checked_mamba2_d_inner(&self) -> Option<usize> {
        self.mamba_num_heads.checked_mul(self.mamba_head_dim)
    }

    /// Mamba-2 d_inner = mamba_num_heads * mamba_head_dim.
    pub fn mamba2_d_inner(&self) -> usize {
        self.checked_mamba2_d_inner()
            .expect("ModelConfig::mamba2_d_inner overflowed usize")
    }

    /// Checked Mamba-2 `d_xBC = d_inner + 2 * n_groups * ssm_state_size`.
    #[must_use]
    pub fn checked_mamba2_d_xbc(&self) -> Option<usize> {
        let bc = 2usize
            .checked_mul(self.n_groups)?
            .checked_mul(self.ssm_state_size)?;
        self.checked_mamba2_d_inner()?.checked_add(bc)
    }

    /// Mamba-2 d_xBC = d_inner + 2 * n_groups * ssm_state_size.
    /// This is the dimension that goes through conv1d (x + B + C concatenated).
    pub fn mamba2_d_xbc(&self) -> usize {
        self.checked_mamba2_d_xbc()
            .expect("ModelConfig::mamba2_d_xbc overflowed usize")
    }

    /// Checked Mamba-2 `in_proj` output size = `z + xBC + dt`.
    #[must_use]
    pub fn checked_mamba2_in_proj_size(&self) -> Option<usize> {
        self.checked_mamba2_d_inner()?
            .checked_add(self.checked_mamba2_d_xbc()?)?
            .checked_add(self.mamba_num_heads)
    }

    /// Mamba-2 in_proj output size = z + xBC + dt.
    pub fn mamba2_in_proj_size(&self) -> usize {
        self.checked_mamba2_in_proj_size()
            .expect("ModelConfig::mamba2_in_proj_size overflowed usize")
    }

    /// Checked per-layer SSM hidden state size in bytes (FP32).
    #[must_use]
    pub fn checked_ssm_h_state_bytes(&self) -> Option<usize> {
        if self.mamba_num_heads > 0 && self.mamba_head_dim > 0 {
            self.mamba_num_heads
                .checked_mul(self.mamba_head_dim)?
                .checked_mul(self.ssm_state_size)?
                .checked_mul(4)
        } else {
            self.linear_num_value_heads
                .checked_mul(self.linear_value_head_dim)?
                .checked_mul(self.linear_key_head_dim)?
                .checked_mul(4)
        }
    }

    /// Per-layer SSM hidden state size in bytes (FP32).
    /// Dispatches on SSM architecture: Mamba-2 vs GDN, using config fields.
    pub fn ssm_h_state_bytes(&self) -> usize {
        self.checked_ssm_h_state_bytes()
            .expect("ModelConfig::ssm_h_state_bytes overflowed usize")
    }

    /// Checked per-layer SSM conv state size in bytes (FP32).
    #[must_use]
    pub fn checked_ssm_conv_state_bytes(&self) -> Option<usize> {
        let d_conv = self.linear_conv_kernel_dim;
        if self.mamba_num_heads > 0 && self.mamba_head_dim > 0 {
            self.checked_mamba2_d_xbc()?
                .checked_mul(d_conv)?
                .checked_mul(4)
        } else {
            let conv_dim = self
                .linear_num_key_heads
                .checked_mul(self.linear_key_head_dim)?
                .checked_mul(2)?
                .checked_add(
                    self.linear_num_value_heads
                        .checked_mul(self.linear_value_head_dim)?,
                )?;
            conv_dim.checked_mul(d_conv)?.checked_mul(4)
        }
    }

    /// Per-layer SSM conv state size in bytes (FP32).
    pub fn ssm_conv_state_bytes(&self) -> usize {
        self.checked_ssm_conv_state_bytes()
            .expect("ModelConfig::ssm_conv_state_bytes overflowed usize")
    }

    /// SSM state normalization dimensions: (num_heads, k_dim, v_dim).
    /// Used by the state normalization kernel to prevent drift.
    pub fn ssm_state_norm_dims(&self) -> (usize, usize, usize) {
        if self.mamba_num_heads > 0 && self.mamba_head_dim > 0 {
            (
                self.mamba_num_heads,
                self.mamba_head_dim,
                self.ssm_state_size,
            )
        } else {
            (
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim,
            )
        }
    }

    /// MoE expert input dimension: latent size if LatentMoE, else hidden_size.
    pub fn moe_input_size(&self) -> usize {
        if self.moe_latent_size > 0 {
            self.moe_latent_size
        } else {
            self.hidden_size
        }
    }

    /// Number of MoE-only layers (Nemotron-H).
    pub fn num_moe_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| **t == LayerType::Moe)
            .count()
    }
}
