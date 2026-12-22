// SPDX-License-Identifier: AGPL-3.0-only

//! Per-token adaptive halting and loop execution controller (`varloop` / Ouro).
//!
//! Implements Ouro / PonderNet geometric CDF halting (`λ_t = sigmoid(g_t)`,
//! `S_t = Π_{j<t} (1 - λ_j)`, `p_t = S_t · λ_t` with `p_{T-1} = S_{T-1}`),
//! early-exit active-token compaction, weighted exit-state blending,
//! per-loop logical KV slot mapping, and speculative verify snapshot/rollback.

use std::fmt;

use atlas_core::config::{VarLoopConfig, VarLoopConfigError, VarLoopGateKind};

type Res<T> = std::result::Result<T, VarLoopHaltingError>;

/// Errors produced by [`VarLoopHaltingController`] and [`ActiveTokenSet`].
#[derive(Debug, Clone, PartialEq)]
#[must_use]
pub enum VarLoopHaltingError {
    Config(VarLoopConfigError),
    InvalidShape(&'static str),
    InvalidStep(usize, usize),
    NonFiniteLogit(usize, f32),
    InvalidRollback(usize, usize),
}

impl fmt::Display for VarLoopHaltingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(f, "varloop config error: {e}"),
            Self::InvalidShape(m) => write!(f, "invalid varloop shape: {m}"),
            Self::InvalidStep(exp, got) => write!(f, "invalid step {got} (expected {exp})"),
            Self::NonFiniteLogit(t, g) => write!(f, "non-finite logit {g} at token {t}"),
            Self::InvalidRollback(a, n) => write!(f, "accepted {a} exceeds batch size {n}"),
        }
    }
}

impl std::error::Error for VarLoopHaltingError {}

impl From<VarLoopConfigError> for VarLoopHaltingError {
    fn from(err: VarLoopConfigError) -> Self {
        Self::Config(err)
    }
}

/// Compacted ordered set of token indices still active in the recurrent core.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ActiveTokenSet(Vec<usize>);
impl ActiveTokenSet {
    #[must_use]
    pub fn all(n: usize) -> Self {
        Self((0..n).collect())
    }
    #[must_use]
    pub fn indices(&self) -> &[usize] {
        &self.0
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Gather only the active token rows from `full` into a dense compacted buffer.
    pub fn compact_rows(&self, full: &[f32], hidden: usize) -> Res<Vec<f32>> {
        if hidden == 0 || !full.len().is_multiple_of(hidden) {
            return Err(VarLoopHaltingError::InvalidShape("hidden width mismatch"));
        }
        let n_tok = full.len() / hidden;
        let mut out = Vec::with_capacity(self.0.len() * hidden);
        for &tok in &self.0 {
            if tok >= n_tok {
                return Err(VarLoopHaltingError::InvalidShape("token out of range"));
            }
            out.extend_from_slice(&full[tok * hidden..(tok + 1) * hidden]);
        }
        Ok(out)
    }
}

/// Per-token halting trajectory and survival state during a recurrent batch.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLoopState {
    pub survival: f64,
    pub cumulative_cdf: f64,
    pub step_weights: Vec<f64>,
    pub steps_executed: usize,
    pub halted: bool,
}
impl TokenLoopState {
    /// Exact sum of assigned exit weights `Σ_t p_t`.
    #[must_use]
    pub fn weight_sum(&self) -> f64 {
        self.step_weights.iter().sum()
    }
    /// Returns `true` when this token exited before `max_steps`.
    #[must_use]
    pub fn halted_early(&self) -> bool {
        self.halted && self.steps_executed < self.step_weights.len()
    }
}

/// Summary of one recurrent core step executed by [`VarLoopHaltingController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarLoopStepOutcome {
    pub step: usize,
    pub executed_tokens: usize,
    pub newly_halted: usize,
    pub remaining_active: usize,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct BatchFrame {
    current_step: usize,
    active: ActiveTokenSet,
    states: Vec<TokenLoopState>,
    output: Vec<f32>,
}

/// Saved pre-verify state for speculative decoding rollback/commit.
#[derive(Debug, Clone, PartialEq)]
pub struct VarLoopVerifySnapshot {
    committed: Vec<TokenLoopState>,
    frame: BatchFrame,
}

/// Result of speculative verify commit or partial-accept rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarLoopRollbackOutcome {
    pub accepted_tokens: usize,
    pub rejected_tokens: usize,
    pub committed_seq_len: usize,
    pub kv_layers_to_truncate: usize,
}

/// Numerically stable `sigmoid(logit)` evaluated in `f64`.
#[inline]
#[must_use]
pub fn stable_sigmoid_f64(logit: f32) -> f64 {
    let x = f64::from(logit);
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

/// Controller for per-token adaptive halting, active compaction, exit blending,
/// per-loop KV slot mapping, and speculative verify rollback.
#[derive(Debug, Clone, PartialEq)]
pub struct VarLoopHaltingController {
    config: VarLoopConfig,
    hidden_size: usize,
    frame: BatchFrame,
    committed: Vec<TokenLoopState>,
}

impl VarLoopHaltingController {
    /// Create a validated controller initialized for a `batch_size`-token pass.
    pub fn try_new(config: VarLoopConfig, batch_size: usize, hidden_size: usize) -> Res<Self> {
        config.validate()?;
        if hidden_size == 0 {
            return Err(VarLoopHaltingError::InvalidShape("hidden_size must be > 0"));
        }
        let mut c = Self {
            config,
            hidden_size,
            frame: BatchFrame::default(),
            committed: Vec::new(),
        };
        c.begin_batch(batch_size);
        Ok(c)
    }

    /// Reset per-batch halting buffers while preserving committed sequence history.
    pub fn begin_batch(&mut self, batch_size: usize) {
        let st = TokenLoopState {
            survival: 1.0,
            cumulative_cdf: 0.0,
            step_weights: vec![0.0; self.config.max_steps],
            steps_executed: 0,
            halted: false,
        };
        self.frame = BatchFrame {
            current_step: 0,
            active: ActiveTokenSet::all(batch_size),
            states: vec![st; batch_size],
            output: vec![0.0; batch_size * self.hidden_size],
        };
    }

    #[must_use]
    pub fn active_tokens(&self) -> &ActiveTokenSet {
        &self.frame.active
    }
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.frame.active.is_empty() || self.frame.current_step >= self.config.max_steps
    }
    #[must_use]
    pub fn token_states(&self) -> &[TokenLoopState] {
        &self.frame.states
    }
    #[must_use]
    pub fn output_hidden(&self) -> &[f32] {
        &self.frame.output
    }
    #[must_use]
    pub fn committed_tokens(&self) -> &[TokenLoopState] {
        &self.committed
    }
    #[must_use]
    pub const fn total_kv_layers(&self) -> usize {
        self.config.total_kv_layers()
    }
    /// Map `(physical_layer, loop_step)` to its logical KV cache layer slot.
    pub fn kv_slot(&self, physical_layer: usize, loop_step: usize) -> Res<usize> {
        Ok(self.config.logical_kv_layer(physical_layer, loop_step)?)
    }

    /// Advance one recurrent core step over currently active compacted tokens.
    pub fn step(&mut self, step: usize, logits: &[f32], hidden: &[f32]) -> Res<VarLoopStepOutcome> {
        use VarLoopHaltingError as E;
        let max_steps = self.config.max_steps;
        if step != self.frame.current_step || step >= max_steps {
            return Err(E::InvalidStep(self.frame.current_step, step));
        }
        let (n_act, h) = (self.frame.active.len(), self.hidden_size);
        if logits.len() != n_act || hidden.len() != n_act * h {
            return Err(E::InvalidShape("logits or hidden length mismatch"));
        }
        let (is_final, thresh, gate) = (
            step + 1 == max_steps,
            f64::from(self.config.halting_threshold),
            self.config.gate_kind,
        );
        if gate != VarLoopGateKind::FixedDepth {
            for (slot, &tok) in self.frame.active.0.iter().enumerate() {
                let g = logits[slot];
                if !g.is_finite() {
                    return Err(E::NonFiniteLogit(tok, g));
                }
            }
        }
        let (mut next_active, mut newly_halted) = (Vec::with_capacity(n_act), 0usize);
        for (slot, &tok) in self.frame.active.0.iter().enumerate() {
            let src = &hidden[slot * h..(slot + 1) * h];
            let dst = &mut self.frame.output[tok * h..(tok + 1) * h];
            let st = &mut self.frame.states[tok];
            st.steps_executed = step + 1;
            let (w, halt, rescale) = match gate {
                VarLoopGateKind::FixedDepth if is_final => (1.0, true, None),
                VarLoopGateKind::FixedDepth => {
                    next_active.push(tok);
                    continue;
                }
                _ => {
                    let g = logits[slot];
                    if !g.is_finite() {
                        return Err(E::NonFiniteLogit(tok, g));
                    }
                    let lam = stable_sigmoid_f64(g);
                    let (raw_w, next_s) = (st.survival * lam, st.survival * (1.0 - lam));
                    let cdf = 1.0 - next_s;
                    if is_final || (cdf >= thresh && gate == VarLoopGateKind::PonderThreshold) {
                        (st.survival, true, None)
                    } else if cdf >= thresh {
                        (raw_w, true, Some(1.0 / cdf))
                    } else {
                        (st.survival, st.cumulative_cdf) = (next_s, cdf);
                        (raw_w, false, None)
                    }
                }
            };
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = (f64::from(*d) + w * f64::from(s)) as f32;
            }
            st.step_weights[step] = w;
            if halt {
                if let Some(inv) = rescale {
                    st.step_weights[..=step].iter_mut().for_each(|p| *p *= inv);
                    dst.iter_mut()
                        .for_each(|v| *v = (f64::from(*v) * inv) as f32);
                }
                (st.survival, st.cumulative_cdf, st.halted) = (0.0, 1.0, true);
                newly_halted += 1;
            } else {
                next_active.push(tok);
            }
        }
        self.frame.active = ActiveTokenSet(next_active);
        self.frame.current_step += 1;
        Ok(VarLoopStepOutcome {
            step,
            executed_tokens: n_act,
            newly_halted,
            remaining_active: self.frame.active.len(),
        })
    }

    /// Commit all completed tokens in the current batch to sequence history.
    pub fn commit_batch(&mut self) -> Res<usize> {
        if !self.frame.active.is_empty() {
            return Err(VarLoopHaltingError::InvalidShape("active batch"));
        }
        let n = self.frame.states.len();
        self.committed.append(&mut self.frame.states);
        self.frame = BatchFrame::default();
        Ok(n)
    }
    /// Capture an exact pre-verify snapshot before speculative verification.
    #[must_use]
    pub fn capture_verify_snapshot(&self) -> VarLoopVerifySnapshot {
        let (committed, frame) = (self.committed.clone(), self.frame.clone());
        VarLoopVerifySnapshot { committed, frame }
    }
    /// Commit `num_accepted` verified tokens or restore exact pre-verify state when `0`.
    pub fn rollback_to_accepted(
        &mut self,
        snap: &VarLoopVerifySnapshot,
        num_accepted: usize,
    ) -> Res<VarLoopRollbackOutcome> {
        let verified = self.frame.states.len();
        if num_accepted > verified {
            return Err(VarLoopHaltingError::InvalidRollback(num_accepted, verified));
        }
        let rejected = verified - num_accepted;
        self.committed = snap.committed.clone();
        self.frame = if num_accepted == 0 {
            snap.frame.clone()
        } else {
            self.committed
                .extend(self.frame.states.drain(..num_accepted));
            BatchFrame::default()
        };
        Ok(VarLoopRollbackOutcome {
            accepted_tokens: num_accepted,
            rejected_tokens: rejected,
            committed_seq_len: self.committed.len(),
            kv_layers_to_truncate: usize::from(rejected > 0) * self.total_kv_layers(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use VarLoopGateKind::*;
    use atlas_core::config::{LoopStepEmbedding, VarLoopKvPolicy};
    use std::collections::HashSet;

    type Ctrl = VarLoopHaltingController;

    fn mk_cfg(gate_kind: VarLoopGateKind, halting_threshold: f32) -> VarLoopConfig {
        VarLoopConfig {
            max_steps: 4,
            core_start: 2,
            core_end: 6,
            num_hidden_layers: 8,
            halting_threshold,
            gate_kind,
            kv_policy: VarLoopKvPolicy::PerStepIsolated,
            step_embedding: LoopStepEmbedding::Disabled,
        }
    }

    #[test]
    fn weights_sum_to_one_and_compaction_blends_exact_states() {
        let trajs = [
            [-6.0f32, -4.0, -2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [4.0, -1.0, 2.0, -3.0],
            [-1.5, 1.2, 3.5, 0.5],
            [12.0, 12.0, 12.0, 12.0],
            [-12.0, -12.0, -12.0, -12.0],
        ];
        for gate in [OuroCdf, PonderThreshold, FixedDepth] {
            for thresh in [0.75f32, 0.95, 1.0] {
                let mut c = Ctrl::try_new(mk_cfg(gate, thresh), 6, 2).expect("ctrl");
                for s in 0..4 {
                    if c.is_complete() {
                        break;
                    }
                    let act = c.active_tokens().indices().to_vec();
                    let g: Vec<f32> = act.iter().map(|&i| trajs[i][s]).collect();
                    c.step(s, &g, &vec![1.0f32; act.len() * 2]).expect("s");
                }
                assert!(c.is_complete());
                for st in c.token_states() {
                    assert!((st.weight_sum() - 1.0).abs() < 1e-6);
                }
            }
        }
        let mut c = Ctrl::try_new(mk_cfg(OuroCdf, 0.90), 3, 2).expect("ctrl");
        let h0 = [10.0, 20.0, 1.0, 2.0, 4.0, 8.0];
        let o0 = c.step(0, &[4.0, 0.0, -4.0], &h0).expect("s0");
        assert_eq!((o0.executed_tokens, o0.newly_halted), (3, 1));
        assert_eq!(c.active_tokens().indices(), &[1, 2]);
        let h1 = [99.0, 99.0, 5.0, 10.0, 6.0, 12.0];
        let c1 = c.active_tokens().compact_rows(&h1, 2).expect("c1");
        assert_eq!(c1, [5.0, 10.0, 6.0, 12.0]);
        let o1 = c.step(1, &[3.0, -4.0], &c1).expect("s1");
        let o2 = c.step(2, &[-4.0], &[8.0, 16.0]).expect("s2");
        let o3 = c.step(3, &[0.0], &[10.0, 20.0]).expect("s3");
        assert_eq!((o1.executed_tokens, o2.executed_tokens), (2, 1));
        assert_eq!(o3.remaining_active, 0);
        let (out, st) = (c.output_hidden(), c.token_states());
        let w1 = &st[1].step_weights;
        assert!((out[0] - 10.0).abs() < 1e-5 && (out[1] - 20.0).abs() < 1e-5);
        assert!((out[2] - (w1[0] + w1[1] * 5.0) as f32).abs() < 1e-5);
        assert!(st[0].halted_early() && st[0].steps_executed == 1);
        assert_eq!((st[1].steps_executed, st[2].steps_executed), (2, 4));
    }

    #[test]
    fn isolated_kv_slots_bijective_and_verify_rollback_exact() {
        let cfg = mk_cfg(PonderThreshold, 0.90);
        let mut c = Ctrl::try_new(cfg.clone(), 2, 2).expect("ctrl");
        let total = c.total_kv_layers();
        assert_eq!(total, 20);
        let mut seen = HashSet::with_capacity(total);
        for l in 0..cfg.num_hidden_layers {
            for s in 0..if cfg.is_core_layer(l) { 4 } else { 1 } {
                assert!(seen.insert(c.kv_slot(l, s).expect("slot")));
            }
        }
        assert!(seen.len() == total && seen.iter().all(|&s| s < total));
        c.step(0, &[4.0, 4.0], &[1.0, 2.0, 3.0, 4.0]).expect("pf");
        assert_eq!(c.commit_batch().expect("commit"), 2);
        let (snap, pre) = (c.capture_verify_snapshot(), c.clone());
        let vh = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        c.begin_batch(3);
        c.step(0, &[4.0, 4.0, 4.0], &vh).expect("v0");
        let r0 = c.rollback_to_accepted(&snap, 0).expect("rb0");
        assert_eq!((r0.accepted_tokens, r0.rejected_tokens), (0, 3));
        assert_eq!((r0.committed_seq_len, r0.kv_layers_to_truncate), (2, total));
        assert_eq!(c, pre);
        c.begin_batch(3);
        c.step(0, &[4.0, 4.0, 4.0], &vh).expect("v1");
        let r2 = c.rollback_to_accepted(&snap, 2).expect("rb2");
        assert_eq!((r2.accepted_tokens, r2.rejected_tokens), (2, 1));
        assert_eq!(r2.committed_seq_len, 4);
        assert!(c.rollback_to_accepted(&snap, 5).is_err());
    }

    #[test]
    fn non_finite_logit_error_is_atomic_and_retry_matches_clean_run() {
        for gate in [OuroCdf, PonderThreshold] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut c = Ctrl::try_new(mk_cfg(gate, 0.90), 2, 2).expect("ctrl");
                let before = c.clone();
                let hidden = [10.0, 20.0, 30.0, 40.0];
                let err = c
                    .step(0, &[0.0, bad], &hidden)
                    .expect_err("non-finite logit must fail");
                assert!(
                    matches!(err, VarLoopHaltingError::NonFiniteLogit(1, _)),
                    "unexpected error for gate={gate:?} bad={bad:?}: {err:?}"
                );
                assert_eq!(
                    c, before,
                    "controller state must be unchanged on NonFiniteLogit"
                );

                // Retry with valid logits must match a fresh controller bit-for-bit.
                let mut clean = Ctrl::try_new(mk_cfg(gate, 0.90), 2, 2).expect("clean");
                let out_retry = c.step(0, &[0.0, 0.0], &hidden).expect("retry");
                let out_clean = clean.step(0, &[0.0, 0.0], &hidden).expect("clean step");
                assert_eq!(out_retry, out_clean);
                assert_eq!(c, clean);
            }
        }
    }
}
