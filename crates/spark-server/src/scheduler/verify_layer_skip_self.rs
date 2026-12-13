// SPDX-License-Identifier: AGPL-3.0-only

//! Scheduler helper for Breakthrough #4 Layer-Skipping Self-Draft + Full-Depth Self-Verify.
//!
//! Wraps [`LayerSkipPlan`] and [`LayerSkipSelfVerifyState`] with canonical Qwen4 (`40L`) and
//! Flash-Next (`48L`) hybrid layer-skip builders, exact verify accounting, and [`LayerSkipTelemetry`].

use spark_model::layer_skip_self_verify::{
    LayerSkipError, LayerSkipPhase, LayerSkipPlan, LayerSkipSelfVerifyState, VerifyBlockOutcome,
};
use spark_model::traits::Model;

/// Canonical Qwen4-35B-A3B total layer count.
pub const QWEN4_40L_NUM_LAYERS: usize = 40;

/// Canonical Flash-Next total layer count.
pub const FLASH_NEXT_48L_NUM_LAYERS: usize = 48;

/// Canonical Qwen4 / Flash-Next full-attention/QSA stride (every 4th layer).
pub const QWEN4_FULL_ATTENTION_INTERVAL: usize = 4;

/// Default middle-layer skip fraction (`48%` of middle layers => `42.5–43.8%` of all layers).
pub const DEFAULT_QWEN4_MIDDLE_SKIP_FRACTION: f64 = 0.48;

/// Default batched `M <= 16` full-depth verify cost relative to a single decode step.
pub const DEFAULT_VERIFY_OVERHEAD_RATIO: f64 = 1.15;

/// Build the attention/QSA mask matching `atlas_core::config` (`(i + 1) % interval == 0`).
#[must_use]
pub fn build_qwen4_attention_mask(num_layers: usize, full_attention_interval: usize) -> Vec<bool> {
    (0..num_layers)
        .map(|idx| {
            full_attention_interval == 0 || (idx + 1).is_multiple_of(full_attention_interval)
        })
        .collect()
}

/// Build the default lossless Qwen4 / Flash-Next [`LayerSkipPlan`].
///
/// Preserves the leading 2 and trailing 2 boundary layers and 100% of attention/QSA layers
/// while skipping ~48% of middle layers (~42.5–43.8% of total layers, ~1.74–1.78x draft speedup).
///
/// # Errors
/// Fails closed if `gamma` is outside `1..=15`, `num_layers < 5`, or too few non-attention
/// middle layers exist to meet the 35–50% middle-layer skip budget.
pub fn build_default_qwen4_skip_plan(
    num_layers: usize,
    full_attention_interval: usize,
    gamma: usize,
) -> Result<LayerSkipPlan, LayerSkipError> {
    let attention_mask = build_qwen4_attention_mask(num_layers, full_attention_interval);
    LayerSkipPlan::build_even_skip_plan(
        num_layers,
        &attention_mask,
        true,
        DEFAULT_QWEN4_MIDDLE_SKIP_FRACTION,
        gamma,
    )
}

/// Convenience builder for canonical Qwen4-35B-A3B (`40L`, `full_attention_interval = 4`).
///
/// # Errors
/// Fails closed if `gamma` is outside `1..=15`.
pub fn build_qwen4_40l_skip_plan(gamma: usize) -> Result<LayerSkipPlan, LayerSkipError> {
    build_default_qwen4_skip_plan(QWEN4_40L_NUM_LAYERS, QWEN4_FULL_ATTENTION_INTERVAL, gamma)
}

/// Convenience builder for canonical Flash-Next (`48L`, `full_attention_interval = 4`).
///
/// # Errors
/// Fails closed if `gamma` is outside `1..=15`.
pub fn build_flash_next_48l_skip_plan(gamma: usize) -> Result<LayerSkipPlan, LayerSkipError> {
    build_default_qwen4_skip_plan(
        FLASH_NEXT_48L_NUM_LAYERS,
        QWEN4_FULL_ATTENTION_INTERVAL,
        gamma,
    )
}

/// Scheduler telemetry snapshot for Breakthrough #4 layer-skipping self-verify.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSkipTelemetry {
    pub num_layers: usize,
    pub skipped_layers: usize,
    pub middle_skip_fraction: f64,
    pub total_skip_fraction: f64,
    pub configured_gamma: usize,
    pub active_gamma: usize,
    pub active_verify_rows: usize,
    pub phase: LayerSkipPhase,
    pub ema_acceptance_rate: f64,
    pub draft_blocks: u64,
    pub verify_blocks: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub committed_tokens: u64,
    pub rolled_back_tokens: u64,
    pub rollback_events: u64,
    pub commit_events: u64,
    pub mean_accepted_per_block: f64,
    pub mean_emitted_per_block: f64,
    pub estimated_speedup: f64,
}

impl LayerSkipTelemetry {
    /// Capture a telemetry snapshot from `state` using `verify_overhead_ratio`.
    #[must_use]
    pub fn from_state(state: &LayerSkipSelfVerifyState, verify_overhead_ratio: f64) -> Self {
        let plan = &state.plan;
        let active_gamma = state.active_gamma;
        let ema = state.ema_acceptance_rate;
        let c = state.counters;
        Self {
            num_layers: plan.num_layers,
            skipped_layers: plan.skipped_layers,
            middle_skip_fraction: plan.middle_skip_fraction(),
            total_skip_fraction: plan.total_skip_fraction(),
            configured_gamma: plan.gamma,
            active_gamma,
            active_verify_rows: state.active_verify_rows(),
            phase: state.phase,
            ema_acceptance_rate: ema,
            draft_blocks: c.draft_blocks,
            verify_blocks: c.verify_blocks,
            drafted_tokens: c.drafted_tokens,
            accepted_tokens: c.accepted_tokens,
            committed_tokens: c.committed_tokens,
            rolled_back_tokens: c.rolled_back_tokens,
            rollback_events: c.rollback_events,
            commit_events: c.commit_events,
            mean_accepted_per_block: state.mean_accepted_per_block(),
            mean_emitted_per_block: state.mean_emitted_per_block(),
            estimated_speedup: plan.expected_speedup(active_gamma, ema, verify_overhead_ratio),
        }
    }
}

/// Execute exact Leviathan maximal-coupling verify accounting for one drafted block
/// and return the [`VerifyBlockOutcome`] alongside updated [`LayerSkipTelemetry`].
///
/// # Errors
/// Fails closed and propagates [`LayerSkipError`] on invalid draft/target rows.
pub fn step_layer_skip_verify_accounting(
    state: &mut LayerSkipSelfVerifyState,
    draft_tokens: &[u32],
    target_p_rows: &[&[f32]],
    draft_q_rows: &[&[f32]],
    seed: u64,
    step_base: u64,
    verify_overhead_ratio: f64,
) -> Result<(VerifyBlockOutcome, LayerSkipTelemetry), LayerSkipError> {
    state.enter_verify_phase();
    let outcome = state.verify_draft_block_exact(
        draft_tokens,
        target_p_rows,
        draft_q_rows,
        seed,
        step_base,
    )?;
    let telemetry = LayerSkipTelemetry::from_state(state, verify_overhead_ratio);
    Ok((outcome, telemetry))
}

/// Record a fail-closed abort rollback and return updated [`LayerSkipTelemetry`].
#[must_use]
pub fn abort_layer_skip_verify_accounting(
    state: &mut LayerSkipSelfVerifyState,
    rolled_back_drafts: usize,
    verify_overhead_ratio: f64,
) -> LayerSkipTelemetry {
    state.record_abort_rollback(rolled_back_drafts);
    LayerSkipTelemetry::from_state(state, verify_overhead_ratio)
}

/// RAII scope guard that installs a [`LayerSkipSelfVerifyState`]'s active skip mask on
/// entry and unconditionally clears it (`set_layer_skip_mask(None)`) on drop, including
/// during panic unwinds, so full-depth verify can never run with a stale skip mask.
#[must_use = "dropping LayerSkipDraftGuard immediately clears the layer skip mask"]
pub struct LayerSkipDraftGuard<'a> {
    model: &'a dyn Model,
}

impl std::fmt::Debug for LayerSkipDraftGuard<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerSkipDraftGuard")
            .field(
                "active_layer_skip_count",
                &self.model.active_layer_skip_count(),
            )
            .finish()
    }
}

impl<'a> LayerSkipDraftGuard<'a> {
    /// Install `state.active_skip_mask()` on `model` and return a guard that clears it on drop.
    ///
    /// # Errors
    /// Propagates any error from [`Model::set_layer_skip_mask`] (such as a mask length
    /// mismatch against the model's layer count) without returning a guard.
    pub fn enter_draft_scope(
        model: &'a dyn Model,
        state: &LayerSkipSelfVerifyState,
    ) -> anyhow::Result<Self> {
        model.set_layer_skip_mask(state.active_skip_mask())?;
        Ok(Self { model })
    }
}

impl Drop for LayerSkipDraftGuard<'_> {
    fn drop(&mut self) {
        if let Err(err) = self.model.set_layer_skip_mask(None) {
            tracing::error!("LayerSkipDraftGuard failed to clear layer skip mask on drop: {err:#}");
        }
    }
}

/// Enter a panic-safe layer-skip draft scope on `model` using `state.active_skip_mask()`.
///
/// # Errors
/// Propagates any error from [`Model::set_layer_skip_mask`].
pub fn enter_draft_scope<'a>(
    model: &'a dyn Model,
    state: &LayerSkipSelfVerifyState,
) -> anyhow::Result<LayerSkipDraftGuard<'a>> {
    LayerSkipDraftGuard::enter_draft_scope(model, state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_qwen4_plan_invariants(plan: &LayerSkipPlan, expected_layers: usize) {
        assert_eq!(plan.num_layers, expected_layers);
        assert!(plan.preserve_attention);

        // Leading 2 and trailing 2 boundary layers are never skipped.
        assert!(!plan.should_skip_layer(0));
        assert!(!plan.should_skip_layer(1));
        assert!(!plan.should_skip_layer(expected_layers - 2));
        assert!(!plan.should_skip_layer(expected_layers - 1));

        // 100% of attention/QSA layers (`(i + 1) % 4 == 0`) are preserved.
        let mut attn_count = 0usize;
        for idx in 0..expected_layers {
            if (idx + 1).is_multiple_of(QWEN4_FULL_ATTENTION_INTERVAL) {
                attn_count += 1;
                assert!(
                    !plan.should_skip_layer(idx),
                    "attention/QSA layer {idx} must not be skipped"
                );
            }
        }
        assert_eq!(attn_count, expected_layers / QWEN4_FULL_ATTENTION_INTERVAL);

        // Both middle-layer and total skip fractions stay in 40–50%.
        let mid_frac = plan.middle_skip_fraction();
        let total_frac = plan.total_skip_fraction();
        assert!(
            (0.40..=0.50).contains(&mid_frac),
            "middle skip fraction {mid_frac} outside [0.40, 0.50]"
        );
        assert!(
            (0.40..=0.50).contains(&total_frac),
            "total skip fraction {total_frac} outside [0.40, 0.50]"
        );
    }

    #[test]
    fn qwen4_40l_plan_preserves_boundaries_and_attention_layers() {
        let plan = build_qwen4_40l_skip_plan(8).unwrap();
        assert_qwen4_plan_invariants(&plan, QWEN4_40L_NUM_LAYERS);
        assert_eq!(plan.skipped_layers, 17);
        assert_eq!(plan.active_draft_layer_count(), 23);
    }

    #[test]
    fn flash_next_48l_plan_preserves_boundaries_and_attention_layers() {
        let plan = build_flash_next_48l_skip_plan(12).unwrap();
        assert_qwen4_plan_invariants(&plan, FLASH_NEXT_48L_NUM_LAYERS);
        assert_eq!(plan.skipped_layers, 21);
        assert_eq!(plan.active_draft_layer_count(), 27);
    }

    #[test]
    fn dense_all_attention_model_fails_closed_when_preserving_attention() {
        let err = build_default_qwen4_skip_plan(40, 1, 8).unwrap_err();
        assert!(matches!(err, LayerSkipError::InvalidConfig(_)));
    }

    #[test]
    fn accounting_step_and_abort_update_telemetry_cleanly() {
        let plan = build_qwen4_40l_skip_plan(8).unwrap();
        let mut state = LayerSkipSelfVerifyState::new(plan);
        state.enter_draft_phase();

        let p = [0.1_f32, 0.8, 0.1];
        let q = [0.1_f32, 0.8, 0.1];
        let p_rows: [&[f32]; 5] = [&p, &p, &p, &p, &p];
        let q_rows: [&[f32]; 4] = [&q, &q, &q, &q];

        let (out, tel) = step_layer_skip_verify_accounting(
            &mut state,
            &[1, 1, 1, 1],
            &p_rows,
            &q_rows,
            42,
            0,
            DEFAULT_VERIFY_OVERHEAD_RATIO,
        )
        .unwrap();
        assert_eq!(out.accepted_drafts, 4);
        assert_eq!(out.emitted_tokens, 5);
        assert_eq!(out.rolled_back_drafts, 0);
        assert_eq!(tel.phase, LayerSkipPhase::VerifyFullDepth);
        assert_eq!(tel.committed_tokens, 5);
        assert_eq!(tel.rollback_events, 0);
        assert!(tel.estimated_speedup.is_finite() && tel.estimated_speedup > 0.0);
        assert!(
            state
                .plan
                .expected_speedup(6, 0.95, DEFAULT_VERIFY_OVERHEAD_RATIO)
                > 1.30
        );

        let abort_tel =
            abort_layer_skip_verify_accounting(&mut state, 4, DEFAULT_VERIFY_OVERHEAD_RATIO);
        assert_eq!(abort_tel.rollback_events, 1);
        assert_eq!(abort_tel.rolled_back_tokens, 4);
    }

    struct MockLayerSkipModel {
        num_layers: usize,
        mask: std::sync::RwLock<Option<Vec<bool>>>,
        skip_count: std::sync::atomic::AtomicUsize,
    }

    impl MockLayerSkipModel {
        fn new(num_layers: usize) -> Self {
            Self {
                num_layers,
                mask: std::sync::RwLock::new(None),
                skip_count: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn current_mask(&self) -> Option<Vec<bool>> {
            self.mask.read().expect("mask lock poisoned").clone()
        }
    }

    impl Model for MockLayerSkipModel {
        fn vocab_size(&self) -> usize {
            64
        }

        fn prefill(
            &self,
            _tokens: &[u32],
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
            unreachable!("prefill not used in layer-skip guard tests")
        }

        fn prefill_chunk(
            &self,
            _tokens: &[u32],
            _seq: &mut spark_model::traits::SequenceState,
            _chunk_start: usize,
            _chunk_len: usize,
            _is_last: bool,
            _stream: u64,
        ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
            unreachable!("prefill_chunk not used in layer-skip guard tests")
        }

        fn decode(
            &self,
            _token: u32,
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
            unreachable!("decode not used in layer-skip guard tests")
        }

        fn decode_batch(
            &self,
            _tokens: &[u32],
            _seqs: &mut [&mut spark_model::traits::SequenceState],
            _stream: u64,
        ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
            unreachable!("decode_batch not used in layer-skip guard tests")
        }

        fn alloc_sequence(&self) -> anyhow::Result<spark_model::traits::SequenceState> {
            unreachable!("alloc_sequence not used in layer-skip guard tests")
        }

        fn free_sequence(
            &self,
            _seq: &mut spark_model::traits::SequenceState,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn logits_buffer_ptr(&self) -> spark_runtime::gpu::DevicePtr {
            spark_runtime::gpu::DevicePtr::NULL
        }

        fn hidden_after_norm(&self) -> spark_runtime::gpu::DevicePtr {
            spark_runtime::gpu::DevicePtr::NULL
        }

        fn decode_verify(
            &self,
            _tokens: &[u32],
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<Vec<u32>> {
            unreachable!("decode_verify not used in layer-skip guard tests")
        }

        fn checkpoint_ssm_states(
            &self,
            _seq: &mut spark_model::traits::SequenceState,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn rollback_ssm_states(
            &self,
            _seq: &mut spark_model::traits::SequenceState,
            _pos: usize,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn generate_speculative(
            &self,
            _prompt: &[u32],
            _params: &spark_runtime::sampler::SamplingParams,
            _num_drafts: usize,
        ) -> anyhow::Result<spark_model::engine::GenerateResult> {
            unreachable!("generate_speculative not used in layer-skip guard tests")
        }

        fn has_proposer(&self) -> bool {
            false
        }

        fn has_self_speculative(&self) -> bool {
            false
        }

        fn decode_draft(
            &self,
            _token: u32,
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<spark_runtime::gpu::DevicePtr> {
            unreachable!("decode_draft not used in layer-skip guard tests")
        }

        fn argmax_on_device(
            &self,
            _logits: spark_runtime::gpu::DevicePtr,
            _stream: u64,
        ) -> anyhow::Result<u32> {
            unreachable!("argmax_on_device not used in layer-skip guard tests")
        }

        fn argmax_batch(
            &self,
            _logits: spark_runtime::gpu::DevicePtr,
            _batch_size: usize,
            _stream: u64,
        ) -> anyhow::Result<Vec<u32>> {
            unreachable!("argmax_batch not used in layer-skip guard tests")
        }

        fn bind_gpu_to_thread(&self) -> anyhow::Result<()> {
            Ok(())
        }

        fn copy_logits_to_host(
            &self,
            _logits: spark_runtime::gpu::DevicePtr,
            _dst: &mut [u8],
        ) -> anyhow::Result<()> {
            unreachable!("copy_logits_to_host not used in layer-skip guard tests")
        }

        fn cache_sequence(&self, _seq: &spark_model::traits::SequenceState) {}

        fn compact_sequence(
            &self,
            _seq: &mut spark_model::traits::SequenceState,
            _new_slot: usize,
        ) -> anyhow::Result<bool> {
            Ok(false)
        }

        fn decode_verify_graphed(
            &self,
            _tokens: &[u32; 2],
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<[u32; 2]> {
            unreachable!("decode_verify_graphed not used in layer-skip guard tests")
        }

        fn decode_verify_graphed_k3(
            &self,
            _tokens: &[u32; 3],
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<[u32; 3]> {
            unreachable!("decode_verify_graphed_k3 not used in layer-skip guard tests")
        }

        fn decode_verify_graphed_k4(
            &self,
            _tokens: &[u32; 4],
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<[u32; 4]> {
            unreachable!("decode_verify_graphed_k4 not used in layer-skip guard tests")
        }

        fn save_hidden_for_mtp(&self, _pos: usize, _stream: u64) -> anyhow::Result<()> {
            Ok(())
        }

        fn run_mtp_propose(
            &self,
            _token: u32,
            _pos: usize,
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
        ) -> anyhow::Result<Option<u32>> {
            Ok(None)
        }

        fn run_mtp_propose_multi(
            &self,
            _token: u32,
            _pos: usize,
            _k: usize,
            _seq: &mut spark_model::traits::SequenceState,
            _stream: u64,
            _allowed: Option<&[i32]>,
        ) -> anyhow::Result<Vec<u32>> {
            Ok(Vec::new())
        }

        fn trim_proposer_state(
            &self,
            _seq: &mut spark_model::traits::SequenceState,
            _keep: usize,
            _stream: u64,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn synchronize_stream(&self, _stream: u64) -> anyhow::Result<()> {
            Ok(())
        }

        fn set_layer_skip_mask(&self, mask: Option<&[bool]>) -> anyhow::Result<()> {
            match mask {
                Some(slice) => {
                    anyhow::ensure!(
                        slice.len() == self.num_layers,
                        "layer_skip_mask length mismatch: got {}, expected {} layers",
                        slice.len(),
                        self.num_layers
                    );
                    let skip_count = slice.iter().filter(|&&skip| skip).count();
                    *self.mask.write().expect("mask lock poisoned") = Some(slice.to_vec());
                    self.skip_count
                        .store(skip_count, std::sync::atomic::Ordering::Release);
                    Ok(())
                }
                None => {
                    *self.mask.write().expect("mask lock poisoned") = None;
                    self.skip_count
                        .store(0, std::sync::atomic::Ordering::Release);
                    Ok(())
                }
            }
        }

        fn active_layer_skip_count(&self) -> usize {
            self.skip_count.load(std::sync::atomic::Ordering::Acquire)
        }
    }

    #[test]
    fn layer_skip_draft_guard_installs_flash_next_mask_and_restores_on_drop() {
        let model = MockLayerSkipModel::new(FLASH_NEXT_48L_NUM_LAYERS);
        let plan = build_flash_next_48l_skip_plan(12).expect("valid 48L Flash-Next plan");
        let expected_mask = plan.skip_mask.clone();
        let mut state = LayerSkipSelfVerifyState::new(plan);

        // VerifyFullDepth installs None (0 skipped layers).
        state.enter_verify_phase();
        {
            let _verify_guard =
                enter_draft_scope(&model, &state).expect("verify phase scope succeeds");
            assert_eq!(model.active_layer_skip_count(), 0);
            assert_eq!(model.current_mask(), None);
        }

        // DraftLayerSkip installs the exact 21/48 Flash-Next mask and restores None on drop.
        state.enter_draft_phase();
        {
            let _draft_guard =
                LayerSkipDraftGuard::enter_draft_scope(&model, &state).expect("draft scope enters");
            assert_eq!(model.active_layer_skip_count(), 21);
            assert_eq!(
                model.current_mask().as_deref(),
                Some(expected_mask.as_slice())
            );
        }
        assert_eq!(model.active_layer_skip_count(), 0);
        assert_eq!(model.current_mask(), None);
    }

    #[test]
    fn layer_skip_draft_guard_restores_none_on_panic_unwind() {
        let model = MockLayerSkipModel::new(FLASH_NEXT_48L_NUM_LAYERS);
        let plan = build_flash_next_48l_skip_plan(12).expect("valid 48L Flash-Next plan");
        let expected_mask = plan.skip_mask.clone();
        let mut state = LayerSkipSelfVerifyState::new(plan);
        state.enter_draft_phase();

        let unwind_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _draft_guard =
                enter_draft_scope(&model, &state).expect("draft scope enters before panic");
            assert_eq!(model.active_layer_skip_count(), 21);
            assert_eq!(
                model.current_mask().as_deref(),
                Some(expected_mask.as_slice())
            );
            panic!("simulated draft failure inside layer-skip scope");
        }));

        assert!(unwind_result.is_err(), "panic should have been caught");
        assert_eq!(
            model.active_layer_skip_count(),
            0,
            "guard drop must clear active_layer_skip_count on unwind"
        );
        assert_eq!(
            model.current_mask(),
            None,
            "guard drop must restore None mask on unwind"
        );
    }

    #[test]
    fn layer_skip_draft_guard_propagates_mask_length_mismatch() {
        let wrong_depth_model = MockLayerSkipModel::new(QWEN4_40L_NUM_LAYERS);
        let plan = build_flash_next_48l_skip_plan(12).expect("valid 48L Flash-Next plan");
        let mut state = LayerSkipSelfVerifyState::new(plan);
        state.enter_draft_phase();

        let err = enter_draft_scope(&wrong_depth_model, &state)
            .expect_err("48L mask on 40L model must fail");
        assert!(
            err.to_string().contains("length mismatch"),
            "unexpected error: {err:#}"
        );
        assert_eq!(wrong_depth_model.active_layer_skip_count(), 0);
        assert_eq!(wrong_depth_model.current_mask(), None);
    }
}
