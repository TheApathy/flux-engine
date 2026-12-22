// SPDX-License-Identifier: AGPL-3.0-only

//! Clean-room runtime structures and CPU reference math for `Looped-Qwen3.8-Flash-Next`
//! (`ckpt_final.safetensors` + `ckpt_final.json` v3, `arch: "qwen4_exp"`) and `LoopCD` (Issue #18).

pub mod loader;
mod loader_loras;
pub mod ops;
mod ops_structural;
pub mod safetensors_io;

use std::cell::Cell;
use std::collections::BTreeMap;

use anyhow::Result;
use atlas_core::config::LoopAdapterConfig;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use crate::layer::{LayerState, TransformerLayer};

thread_local! {
    static ACTIVE_LOOP_PASS: Cell<usize> = const { Cell::new(0) };
}

/// Active latent core pass index (`0` for prelude, core pass `0`, and coda; `1..T` for extra passes).
#[inline]
#[must_use]
pub fn active_loop_pass() -> usize {
    ACTIVE_LOOP_PASS.with(Cell::get)
}

/// RAII scope guard setting [`active_loop_pass`] for the duration of an extra core pass `pass`.
pub struct ScopedLoopPass {
    prev: usize,
}

impl ScopedLoopPass {
    #[inline]
    #[must_use]
    pub fn enter(pass: usize) -> Self {
        let prev = ACTIVE_LOOP_PASS.with(|c| {
            let old = c.get();
            c.set(pass);
            old
        });
        Self { prev }
    }
}

impl Drop for ScopedLoopPass {
    fn drop(&mut self) {
        ACTIVE_LOOP_PASS.with(|c| c.set(self.prev));
    }
}

/// Pre-folded low-rank adapter pair `(a_f32 [rank, in_dim], b_eff_f32 [out_dim, rank])` on device.
#[derive(Debug, Clone, Copy)]
pub struct PassLoraPair {
    pub a_f32: DevicePtr,
    pub b_eff_f32: DevicePtr,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
}

/// Per-pass LoRA bundle attached to a `Qwen3SsmLayer` (`in_proj_ba` is pre-folded into `ssm.in_proj_ba`).
#[derive(Debug, Clone)]
pub struct SsmPassLora {
    pub qkv: Option<PassLoraPair>,
    pub z: Option<PassLoraPair>,
    pub out_proj: Option<PassLoraPair>,
    pub tmp_f32: DevicePtr,
    pub tmp_f32_elems: usize,
}

/// Per-pass LoRA bundle attached to a `Qwen3AttentionLayer` (`q_proj` is pre-permuted to planar `[Q|Gate]`).
#[derive(Debug, Clone)]
pub struct AttnPassLora {
    pub q: Option<PassLoraPair>,
    pub k: Option<PassLoraPair>,
    pub v: Option<PassLoraPair>,
    pub o: Option<PassLoraPair>,
    pub tmp_f32: DevicePtr,
    pub tmp_f32_elems: usize,
}

/// Per-pass LoRA bundle attached to a `MoeLayer` (`mlp.gate` + `mlp.shared_expert.{gate,up,down}_proj`).
#[derive(Debug, Clone)]
pub struct MoePassLora {
    pub router_gate: Option<PassLoraPair>,
    pub shared_gate: Option<PassLoraPair>,
    pub shared_up: Option<PassLoraPair>,
    pub shared_down: Option<PassLoraPair>,
    pub tmp_f32: DevicePtr,
    pub tmp_f32_elems: usize,
}

/// `HCWorkspaceEntry` (`mode: "gated_workspace"`) weights and host conditioning vectors.
#[derive(Debug, Clone)]
pub struct WorkspaceEntryWeights {
    pub norm_s_f32: DevicePtr,
    pub norm_a_f32: DevicePtr,
    pub entry_a_f32: DevicePtr,
    pub entry_b_f32: DevicePtr,
    pub rank: usize,
    pub g_state_base: f32,
    pub g_state_pass: Vec<f32>,
    pub g_state_rem: Vec<f32>,
    pub g_mix_base: f32,
    pub g_mix_pass: Vec<f32>,
    pub g_mix_rem: Vec<f32>,
}

impl WorkspaceEntryWeights {
    /// Effective `(gs_eff, gm_eff)` scalars for extra pass `pass` (`1..loop_passes`).
    #[must_use]
    pub fn effective_gates(&self, cfg: &LoopAdapterConfig, pass: usize) -> (f32, f32) {
        if !cfg.per_pass_conditioning {
            return (self.g_state_base.tanh(), self.g_mix_base);
        }
        let (p_idx, rem_idx) = cfg.pass_conditioning_indices(pass);
        let gs = self.g_state_base
            + self.g_state_pass.get(p_idx).copied().unwrap_or(0.0)
            + self.g_state_rem.get(rem_idx).copied().unwrap_or(0.0);
        let gm = self.g_mix_base
            + self.g_mix_pass.get(p_idx).copied().unwrap_or(0.0)
            + self.g_mix_rem.get(rem_idx).copied().unwrap_or(0.0);
        (gs.tanh(), gm)
    }
}

/// `HCCrossPassMixer` weights and host conditioning vectors for one core step `i in 0..core_len`.
#[derive(Debug, Clone)]
pub struct CrossPassMixerWeights {
    pub norm_f32: DevicePtr,
    pub mix_a_f32: DevicePtr,
    pub mix_b_f32: DevicePtr,
    pub rank: usize,
    pub gamma: f32,
    pub gamma_pass: Vec<f32>,
    pub gamma_rem: Vec<f32>,
    pub delta_kappa: f32,
    pub dkappa_pass: Vec<f32>,
    pub dkappa_rem: Vec<f32>,
}

impl CrossPassMixerWeights {
    /// Effective `(dk_eff, g_eff)` scalars for extra pass `pass` (`1..loop_passes`).
    #[must_use]
    pub fn effective_gates(&self, cfg: &LoopAdapterConfig, pass: usize) -> (f32, f32) {
        if !cfg.per_pass_conditioning {
            return (self.delta_kappa, self.gamma);
        }
        let (p_idx, rem_idx) = cfg.pass_conditioning_indices(pass);
        let dk = self.delta_kappa
            + self.dkappa_pass.get(p_idx).copied().unwrap_or(0.0)
            + self.dkappa_rem.get(rem_idx).copied().unwrap_or(0.0);
        let g = self.gamma
            + self.gamma_pass.get(p_idx).copied().unwrap_or(0.0)
            + self.gamma_rem.get(rem_idx).copied().unwrap_or(0.0);
        (dk, g)
    }
}

/// `dflash_bridges.layer_{lid}` (`rank = 64`) RMSNorm + residual low-rank adapter.
#[derive(Debug, Clone, Copy)]
pub struct DflashBridgeWeights {
    pub norm_f32: DevicePtr,
    pub proj_a_f32: DevicePtr,
    pub proj_b_f32: DevicePtr,
    pub rank: usize,
}

/// Shared device scratch buffers sized to `(max_rows, max_rank)` for latent multi-pass execution.
#[derive(Debug, Clone, Copy)]
pub struct LoopScratch {
    pub max_rows: usize,
    pub max_rank: usize,
    pub anchor_4h_bf16: DevicePtr,
    pub m0_4h_bf16: DevicePtr,
    pub m_prev_4h_bf16: DevicePtr,
    pub m_penult_4h_bf16: DevicePtr,
    pub cat_8h_bf16: DevicePtr,
    pub tmp_rank_f32: DevicePtr,
    pub ref_logits_bf16: DevicePtr,
}

/// Active multi-pass runtime installed on `TransformerModel` when `--loop-adapter` is configured.
pub struct Qwen4LoopRuntime {
    pub cfg: LoopAdapterConfig,
    pub entry: Option<WorkspaceEntryWeights>,
    pub core_mixers: Vec<CrossPassMixerWeights>,
    /// Keyed by `(pass, layer_idx)` (`pass in 1..T`), holds weight-aliased `Qwen3AttentionLayer`
    /// clones with isolated `(attn_layer_idx, Qwen4QsaIndexer)` per `(layer_idx, pass)`.
    pub extra_core_attn: BTreeMap<(usize, usize), Box<dyn TransformerLayer>>,
    /// Per-slot isolated `LayerState` vectors (`[extra_passes * core_len]`) bound to `SsmStatePool`.
    pub slot_states: Vec<Mutex<Vec<Box<dyn LayerState>>>>,
    pub dflash_bridges: BTreeMap<usize, DflashBridgeWeights>,
    pub scratch: LoopScratch,
}

impl Qwen4LoopRuntime {
    /// Release cross-sequence verify descriptors on extra core attention passes during model teardown.
    ///
    /// # Errors
    /// Propagates any backend error from layer resource release.
    pub fn release_cross_seq_resources(&self, gpu: &dyn GpuBackend) -> Result<()> {
        for layer in self.extra_core_attn.values() {
            layer.release_qwen4_cross_seq_resources(gpu)?;
        }
        Ok(())
    }
}

/// Pure-CPU reference for `GroupedStandardRMSNorm(x, weight, hidden_size, eps)` (`* weight`, not `1 + weight`).
#[must_use]
pub fn cpu_grouped_rms_norm(x: &[f32], weight: &[f32], hidden_size: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let hc_count = weight.len() / hidden_size;
    let width = hc_count * hidden_size;
    for (row_idx, row) in x.chunks_exact(width).enumerate() {
        for s in 0..hc_count {
            let start = s * hidden_size;
            let slice = &row[start..start + hidden_size];
            let mean_sq = slice.iter().map(|v| v * v).sum::<f32>() / (hidden_size as f32);
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            for c in 0..hidden_size {
                out[row_idx * width + start + c] = slice[c] * inv_rms * weight[start + c];
            }
        }
    }
    out
}

/// Pure-CPU reference for `LoopCD-Hidden` outlier-masked contrast + optional masked RMS-matching.
#[must_use]
pub fn cpu_loop_cd_hidden(
    m_prev: &[f32],
    m_ref: &[f32],
    width: usize,
    omega: f32,
    rms_match: bool,
) -> Vec<f32> {
    let mut out = m_prev.to_vec();
    for (row_idx, (h_row, r_row)) in m_prev
        .chunks_exact(width)
        .zip(m_ref.chunks_exact(width))
        .enumerate()
    {
        let rms = (h_row.iter().map(|v| v * v).sum::<f32>() / (width as f32) + 1e-6).sqrt();
        let thresh = 8.0 * rms;
        let mut kept_prev_sq = 0.0f32;
        let mut kept_cd_sq = 0.0f32;
        let mut kept_cnt = 0.0f32;
        for c in 0..width {
            if h_row[c].abs() <= thresh {
                let cd = h_row[c] + omega * (h_row[c] - r_row[c]);
                kept_prev_sq += h_row[c] * h_row[c];
                kept_cd_sq += cd * cd;
                kept_cnt += 1.0;
            }
        }
        let gain = if rms_match && kept_cnt > 0.0 && kept_cd_sq > 0.0 {
            ((kept_prev_sq / kept_cnt + 1e-6) / (kept_cd_sq / kept_cnt + 1e-6)).sqrt()
        } else {
            1.0
        };
        for c in 0..width {
            if h_row[c].abs() <= thresh {
                let cd = h_row[c] + omega * (h_row[c] - r_row[c]);
                out[row_idx * width + c] = cd * gain;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::config::{CkptFinalMetadataV3, LoopCdMode, LoopCdRef};
    use std::path::PathBuf;

    #[test]
    fn loop_cd_hidden_masks_outliers_and_matches_rms() {
        let mut m_prev: Vec<f32> = (0..127)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        m_prev.push(50.0);
        let mut m_ref: Vec<f32> = (0..127)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect();
        m_ref.push(1.0);
        let out = cpu_loop_cd_hidden(&m_prev, &m_ref, 128, 0.5, true);
        // Outlier 50.0 (> 8 * rms where rms ~= 4.53, 8*rms ~= 36.3) must be untouched.
        assert_eq!(out[127], 50.0);
        // Kept RMS matches original kept RMS closely.
        let prev_kept_sq: f32 = m_prev[..127].iter().map(|v| v * v).sum::<f32>() / 127.0;
        let out_kept_sq: f32 = out[..127].iter().map(|v| v * v).sum::<f32>() / 127.0;
        assert!((prev_kept_sq - out_kept_sq).abs() < 1e-4);
    }

    #[test]
    fn workspace_entry_gates_condition_on_pass_and_remaining() {
        let meta = CkptFinalMetadataV3 {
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
        };
        let cfg = LoopAdapterConfig::from_metadata(
            PathBuf::new(),
            PathBuf::new(),
            meta,
            48,
            Some(3),
            None,
            LoopCdMode::Hidden,
        )
        .unwrap();
        let entry = WorkspaceEntryWeights {
            norm_s_f32: DevicePtr::NULL,
            norm_a_f32: DevicePtr::NULL,
            entry_a_f32: DevicePtr::NULL,
            entry_b_f32: DevicePtr::NULL,
            rank: 128,
            g_state_base: 0.2,
            g_state_pass: vec![0.1, 0.2, 0.3],
            g_state_rem: vec![0.01, 0.02, 0.03],
            g_mix_base: 0.5,
            g_mix_pass: vec![0.1, 0.2, 0.3],
            g_mix_rem: vec![0.05, 0.06, 0.07],
        };
        // T=3, pass=1 -> p_idx=0, rem_idx=1
        let (gs1, gm1) = entry.effective_gates(&cfg, 1);
        assert!((gs1 - (0.2f32 + 0.1 + 0.02).tanh()).abs() < 1e-6);
        assert!((gm1 - (0.5f32 + 0.1 + 0.06)).abs() < 1e-6);
    }

    #[test]
    fn workspace_entry_and_coda_geometry_match_40_layer_qwen4_35b_a3b() {
        let meta = CkptFinalMetadataV3 {
            version: 3,
            arch: "qwen4_exp".to_string(),
            core_start: 12,
            core_end: 28,
            num_passes: 4,
            mode: "gated_workspace".to_string(),
            mixer_rank: 128,
            entry_rank: 128,
            lora_rank: 16,
            lora_alpha: 32.0,
            coda_lora_layers: 6,
            per_pass_conditioning: true,
            enable_dflash_bridges: true,
            dflash_tap_layers: vec![19, 23, 27, 31, 35],
            loop_cd_omega: 0.25,
            loop_cd_ref: LoopCdRef::Prev,
            loop_cd_rms_match: true,
            loop_cd_thinking: true,
        };
        let cfg = LoopAdapterConfig::from_metadata(
            PathBuf::new(),
            PathBuf::new(),
            meta,
            40,
            Some(4),
            None,
            LoopCdMode::Hidden,
        )
        .unwrap();
        assert_eq!(cfg.core_len(), 16);
        assert_eq!(cfg.extra_passes(), 3);
        let entry = WorkspaceEntryWeights {
            norm_s_f32: DevicePtr::NULL,
            norm_a_f32: DevicePtr::NULL,
            entry_a_f32: DevicePtr::NULL,
            entry_b_f32: DevicePtr::NULL,
            rank: 128,
            g_state_base: 0.1,
            g_state_pass: vec![0.05, 0.10, 0.15],
            g_state_rem: vec![0.01, 0.02, 0.03],
            g_mix_base: 0.4,
            g_mix_pass: vec![0.02, 0.04, 0.06],
            g_mix_rem: vec![0.03, 0.05, 0.07],
        };
        // T=4, pass=2 -> p_idx=1, rem_idx=1
        let (gs2, gm2) = entry.effective_gates(&cfg, 2);
        assert!((gs2 - (0.1f32 + 0.10 + 0.02).tanh()).abs() < 1e-6);
        assert!((gm2 - (0.4f32 + 0.04 + 0.05)).abs() < 1e-6);
    }
}
