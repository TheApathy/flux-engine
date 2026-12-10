// SPDX-License-Identifier: AGPL-3.0-only

//! GLM-5.3 DFlash2 speculative step (`Model::requires_verify_policy`).
//!
//! GLM owns recurrent KDA/DSA state and its drafter captures, so the generic
//! verifiers (`step_mtp`) do not apply; the model runs a policy-before-commit
//! transaction instead (`decode_verify_with_policy`). This driver supplies the
//! policy, and it adds no sampler or token transition of its own: every row
//! the transaction offers is sampled and committed by the ordinary decode
//! path, `process_decode_logits`, reading that row's logits where the model
//! staged them on the device. A speculative step therefore emits exactly the
//! tokens, stream events and request state that one ordinary decode per row
//! would, and it stops at the first row whose ordinary pick differs from the
//! draft. Steps with no usable proposal run `step_decode_only` itself.
//!
//! Because each pick is a real emission, the transaction's checkpoint and
//! restore are no-ops and the driver never asks for an ordinary replay. Any
//! error after the transaction staged target state poisons the model, and
//! the sequence is retired with the error.

use std::sync::atomic::{AtomicU64, Ordering};

use super::helpers::honor_eos_inside_thinking;
use super::{ActiveSeq, Model, process_decode_logits, send_error, step_decode_only};
use anyhow::{Context, Result, bail, ensure};
use spark_model::model::glm53::verify_policy_transaction::{
    PolicyAdvance, VerifyOutcome, VerifyPolicy,
};
use spark_runtime::gpu::DevicePtr;

/// Minimum exact suffix match length (including the unfed `last_token`)
/// required for the GLM-5.3 hybrid n-gram arbiter to pre-empt `DFlash2`.
pub(super) const GLM53_NGRAM_MIN_MATCH: usize = 3;

/// Minimum continuation length accepted by the partial-match n-gram fallback
/// when an exact suffix match has fewer than the desired trailing tokens.
const GLM53_NGRAM_MIN_DRAFTS: usize = 2;

/// Maximum speculative drafts supported by GLM-5.3 verification (`M <= 8` rows).
const GLM53_NGRAM_MAX_DRAFTS: usize = 7;

/// Upper bound on backward suffix extension so degenerate all-equal histories
/// exit in O(1) once a long match is found.
const GLM53_NGRAM_MAX_MATCH: usize = 64;

/// How many hybrid n-gram engagements between periodic info summary logs.
const NGRAM_LOG_EVERY: u64 = 64;

struct HybridNgramCounters {
    hits: AtomicU64,
    proposed: AtomicU64,
    accepted: AtomicU64,
    dflash_fallbacks: AtomicU64,
}

static HYBRID_NGRAM_COUNTERS: HybridNgramCounters = HybridNgramCounters {
    hits: AtomicU64::new(0),
    proposed: AtomicU64::new(0),
    accepted: AtomicU64::new(0),
    dflash_fallbacks: AtomicU64::new(0),
};

/// Whether the GLM-5.3 policy driver checks prompt/context n-gram lookup
/// before calling `DFlash2::propose`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GlmNgramMode {
    Disabled,
    Enabled,
}

/// Which proposer produced the draft tokens verified by a GLM-5.3 step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GlmProposalSource {
    Dflash2,
    Ngram { match_len: usize },
}

/// Exact suffix-match continuation extracted from the sequence's committed
/// prompt + generated token history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct NgramMatch {
    pub drafts: Vec<u32>,
    pub match_len: usize,
}

/// The token ids and sampler settings `step_decode_only` receives.
pub(super) struct DecodeSettings<'a> {
    pub think_end_token: Option<u32>,
    pub think_start_token: Option<u32>,
    pub code_fence_token: Option<u32>,
    pub tool_call_start_token: Option<u32>,
    pub tool_call_end_token: Option<u32>,
    pub reflection_suppress_ids: &'a [u32],
    pub adaptive_sampling: bool,
    pub ngram_mode: GlmNgramMode,
}

/// One scheduler step for the single active GLM sequence.
pub(super) fn step(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    num_drafts: usize,
    settings: &DecodeSettings<'_>,
) {
    step_retiring(model, active, cache_on_finish, num_drafts, settings);
    // Every retirement path drains `active`; keep the parallel retirement
    // sidecar in lockstep, as `step_decode_only` does.
    if active.is_empty() {
        cache_on_finish.clear();
    }
}

fn step_retiring(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    num_drafts: usize,
    settings: &DecodeSettings<'_>,
) {
    if active.is_empty() {
        return;
    }
    if active.len() != 1 {
        for mut a in active.drain(..) {
            send_error(
                model,
                &mut a,
                "GLM speculation requires exactly one active sequence",
            );
        }
        return;
    }
    if active[0].finished {
        return;
    }
    let stream = model.default_stream();
    if let Err(error) = step_one(model, active, cache_on_finish, num_drafts, settings, stream) {
        model.poison_verify_policy(stream);
        tracing::error!("GLM speculative step failed: {error:#}");
        for mut a in active.drain(..) {
            send_error(model, &mut a, &format!("GLM speculative step: {error:#}"));
        }
    }
}

fn step_one(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    num_drafts: usize,
    settings: &DecodeSettings<'_>,
    stream: u64,
) -> Result<()> {
    ensure!(
        model.requires_verify_policy(),
        "GLM speculative step requires the model's policy verifier"
    );
    ensure!(
        (1..=7).contains(&num_drafts),
        "GLM speculation takes 1..=7 drafts, got {num_drafts}"
    );
    // Drafts are proposed and verified within one step; nothing carries over.
    active[0].pending_drafts.clear();
    let (drafts, source) = propose(
        model,
        &mut active[0],
        num_drafts,
        settings.ngram_mode,
        stream,
    )?;
    if drafts.is_empty() {
        ordinary(model, active, cache_on_finish, settings);
        return Ok(());
    }
    verify(model, active, &drafts, source, settings, stream)
}

fn ordinary(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    cache_on_finish: &mut Vec<bool>,
    settings: &DecodeSettings<'_>,
) {
    step_decode_only(
        model,
        active,
        cache_on_finish,
        settings.think_end_token,
        settings.think_start_token,
        settings.code_fence_token,
        settings.tool_call_start_token,
        settings.tool_call_end_token,
        settings.reflection_suppress_ids,
        settings.adaptive_sampling,
    );
}

fn token_allowed_by_mask(mask: &[i32], token: u32) -> bool {
    let idx = token as usize;
    let word = idx >> 5;
    let bit = idx & 31;
    mask.get(word)
        .is_some_and(|&bits| (bits & (1i32 << bit)) != 0)
}

/// Find the longest exact `>= GLM53_NGRAM_MIN_MATCH`-gram suffix of the
/// sequence's logical history `tokens ++ [last_token]` that occurs earlier in
/// `tokens` with at least `requested` continuation tokens following it.
///
/// Ties in match length resolve to the most recent occurrence so iterative
/// code edits, diffs, and repeated tool outputs prefer the freshest span.
pub(super) fn lookup_ngram_drafts(
    tokens: &[u32],
    last_token: u32,
    requested: usize,
    vocab_size: usize,
    grammar_mask: Option<&[i32]>,
) -> Option<NgramMatch> {
    let n = tokens.len();
    if requested == 0 || n < GLM53_NGRAM_MIN_MATCH + requested {
        return None;
    }
    let prev1 = tokens[n - 1];
    let prev2 = tokens[n - 2];
    let mut best_len = 0usize;
    let mut best_end = 0usize;

    for end in (GLM53_NGRAM_MIN_MATCH..=n - requested).rev() {
        if tokens[end - 1] != last_token || tokens[end - 2] != prev1 || tokens[end - 3] != prev2 {
            continue;
        }
        let candidate = &tokens[end..end + requested];
        if candidate.iter().any(|&tok| (tok as usize) >= vocab_size) {
            continue;
        }
        if let Some(mask) = grammar_mask
            && !token_allowed_by_mask(mask, candidate[0])
        {
            continue;
        }
        let max_ext = end.min(GLM53_NGRAM_MAX_MATCH);
        let mut match_len = GLM53_NGRAM_MIN_MATCH;
        while match_len < max_ext && tokens[end - 1 - match_len] == tokens[n - match_len] {
            match_len += 1;
        }
        if match_len > best_len {
            best_len = match_len;
            best_end = end;
            if best_len == GLM53_NGRAM_MAX_MATCH {
                break;
            }
        }
    }

    if best_len < GLM53_NGRAM_MIN_MATCH {
        return None;
    }
    Some(NgramMatch {
        drafts: tokens[best_end..best_end + requested].to_vec(),
        match_len: best_len,
    })
}

/// Effective N-gram draft target for a GLM-5.3 verify step.
///
/// Allows expanding N-gram lookups to full-7 (`7.min(remaining - 1).min(cap)`)
/// when prefix-commit (or an explicit `ATLAS_GLM53_PREFIX_COMMIT_ROWS`) permits
/// 7 rows, while always respecting `seq_len + 1 + n <= 2047`.
fn ngram_target_drafts(requested: usize, remaining: usize, seq_len: usize) -> usize {
    let prefix_commit_on = std::env::var("ATLAS_GLM53_PREFIX_COMMIT").as_deref() == Ok("1");
    let explicit_rows = std::env::var("ATLAS_GLM53_PREFIX_COMMIT_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&rows| (1..=GLM53_NGRAM_MAX_DRAFTS).contains(&rows));
    let prefix_commit_cap = explicit_rows.unwrap_or(GLM53_NGRAM_MAX_DRAFTS);

    let allow_full7 = (prefix_commit_on || explicit_rows.is_some())
        && prefix_commit_cap >= GLM53_NGRAM_MAX_DRAFTS;
    let desired = if allow_full7 {
        GLM53_NGRAM_MAX_DRAFTS
    } else {
        requested.min(prefix_commit_cap)
    };
    let budget_cap = remaining.saturating_sub(1);
    let context_cap = spark_model::model::glm53::GLM53_DFLASH2_CONTEXT_CAPACITY
        .saturating_sub(seq_len.saturating_add(1));
    desired.min(budget_cap).min(context_cap)
}

/// Look up an exact suffix match for up to `max_drafts` continuation tokens,
/// falling back safely down to `GLM53_NGRAM_MIN_DRAFTS` (2) when the history
/// match has fewer than `max_drafts` trailing tokens.
fn lookup_ngram_drafts_with_fallback(
    tokens: &[u32],
    last_token: u32,
    max_drafts: usize,
    vocab_size: usize,
    grammar_mask: Option<&[i32]>,
) -> Option<NgramMatch> {
    if max_drafts == 0 {
        return None;
    }
    if let Some(hit) = lookup_ngram_drafts(tokens, last_token, max_drafts, vocab_size, grammar_mask)
    {
        return Some(hit);
    }
    let min_drafts = GLM53_NGRAM_MIN_DRAFTS.min(max_drafts);
    for len in (min_drafts..max_drafts).rev() {
        if let Some(hit) = lookup_ngram_drafts(tokens, last_token, len, vocab_size, grammar_mask) {
            return Some(hit);
        }
    }
    None
}

fn propose(
    model: &dyn Model,
    a: &mut ActiveSeq,
    requested: usize,
    ngram_mode: GlmNgramMode,
    _stream: u64,
) -> Result<(Vec<u32>, GlmProposalSource)> {
    if a.remaining < 2 {
        // A one-token budget gains nothing from a draft.
        return Ok((Vec::new(), GlmProposalSource::Dflash2));
    }
    ensure!(
        a.seq.tokens.len() == a.seq.seq_len && a.seq.kv_valid_tokens == a.seq.seq_len,
        "GLM host prefix extents require reconciliation"
    );
    let mask = super::spec_step::mtp_grammar_mask_for(a);
    let last_token = a.last_token;
    let ngram_requested = ngram_target_drafts(requested, a.remaining, a.seq.seq_len);
    if ngram_mode == GlmNgramMode::Enabled
        && let Some(hit) = lookup_ngram_drafts_with_fallback(
            &a.seq.tokens,
            last_token,
            ngram_requested,
            model.vocab_size(),
            mask.as_deref(),
        )
    {
        return Ok((
            hit.drafts,
            GlmProposalSource::Ngram {
                match_len: hit.match_len,
            },
        ));
    }
    super::proposal_lifecycle::propose_and_install(
        model,
        a,
        last_token,
        requested,
        mask.as_deref(),
    )
    .context("GLM DFlash2 proposal failed")?;
    let drafts = std::mem::take(&mut a.pending_drafts);
    ensure!(
        drafts.len() <= requested && drafts.iter().all(|&v| (v as usize) < model.vocab_size()),
        "GLM proposer returned an invalid extent or token"
    );
    Ok((drafts, GlmProposalSource::Dflash2))
}

fn verify(
    model: &dyn Model,
    active: &mut Vec<ActiveSeq>,
    drafts: &[u32],
    source: GlmProposalSource,
    settings: &DecodeSettings<'_>,
    stream: u64,
) -> Result<()> {
    let (start, before_output) = (active[0].seq.seq_len, active[0].output_tokens.len());
    let mut inputs = Vec::with_capacity(drafts.len() + 1);
    inputs.push(active[0].last_token);
    inputs.extend_from_slice(drafts);
    let bound = model.bind_verify_policy_request(&inputs, &active[0].seq, stream)?;
    let outcome = {
        let mut policy = OrdinaryDecodePolicy {
            model,
            active: &mut *active,
            settings,
            t0: std::time::Instant::now(),
        };
        model.decode_verify_with_policy(bound, &mut policy)?
    };
    let VerifyOutcome::Committed(receipt) = outcome else {
        bail!("GLM verify restored for an ordinary replay this policy never requests");
    };
    let accepted = receipt.accepted_drafts();
    let a = active
        .first_mut()
        .context("GLM sequence retired during a committed verify")?;
    let published = receipt.publish(
        &mut a.seq.tokens,
        &mut a.seq.seq_len,
        &mut a.seq.kv_valid_tokens,
    )?;
    let emitted = published.emitted_tokens();
    ensure!(
        emitted.last() == Some(&a.last_token),
        "GLM committed verify disagrees with the ordinary emission"
    );
    let metric_kind = match source {
        GlmProposalSource::Dflash2 => "dflash",
        GlmProposalSource::Ngram { .. } => "ngram",
    };
    crate::metrics::SPEC_DECODE_VERIFY
        .with_label_values(&[
            metric_kind,
            if accepted == drafts.len() {
                "accept_all"
            } else {
                "accept_partial"
            },
        ])
        .inc();
    crate::metrics::compat_metrics::record_spec_decode(drafts.len() as u64, accepted as u64);
    crate::metrics::compat_metrics::set_kv_blocks_free(model.num_free_blocks());
    match source {
        GlmProposalSource::Ngram { match_len } => {
            let hits = HYBRID_NGRAM_COUNTERS.hits.fetch_add(1, Ordering::Relaxed) + 1;
            let proposed = HYBRID_NGRAM_COUNTERS
                .proposed
                .fetch_add(drafts.len() as u64, Ordering::Relaxed)
                + drafts.len() as u64;
            let total_accepted = HYBRID_NGRAM_COUNTERS
                .accepted
                .fetch_add(accepted as u64, Ordering::Relaxed)
                + accepted as u64;
            if hits == 1 || hits.is_multiple_of(NGRAM_LOG_EVERY) {
                let dflash_fallbacks = HYBRID_NGRAM_COUNTERS
                    .dflash_fallbacks
                    .load(Ordering::Relaxed);
                tracing::info!(
                    ngram_hits = hits,
                    dflash_fallbacks,
                    ngram_proposed = proposed,
                    ngram_accepted = total_accepted,
                    ngram_accept_rate = total_accepted as f64 / proposed.max(1) as f64,
                    match_len,
                    "GLM hybrid n-gram arbiter progress"
                );
            }
        }
        GlmProposalSource::Dflash2 if settings.ngram_mode == GlmNgramMode::Enabled => {
            HYBRID_NGRAM_COUNTERS
                .dflash_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }
        GlmProposalSource::Dflash2 => {}
    }
    tracing::debug!(
        start,
        end = a.seq.seq_len,
        source = metric_kind,
        proposed = drafts.len(),
        accepted,
        output_tokens_added = a.output_tokens.len().saturating_sub(before_output),
        finished = a.finished,
        "GLM DFlash2 verify committed"
    );
    Ok(())
}

/// Samples and commits each verify row through the ordinary decode path.
struct OrdinaryDecodePolicy<'a, 's> {
    model: &'a dyn Model,
    active: &'a mut Vec<ActiveSeq>,
    settings: &'a DecodeSettings<'s>,
    t0: std::time::Instant,
}

impl VerifyPolicy for OrdinaryDecodePolicy<'_, '_> {
    fn checkpoint(&mut self) -> Result<()> {
        Ok(())
    }

    fn pick(&mut self, _row: usize, _logits: &[u8]) -> Result<u32> {
        bail!("GLM ordinary-decode policy needs the staged logits resident on the device")
    }

    fn pick_resident(
        &mut self,
        row: usize,
        _logits: &[u8],
        device_row: Option<DevicePtr>,
    ) -> Result<u32> {
        let device_row = device_row
            .context("GLM ordinary-decode policy needs the staged logits resident on the device")?;
        ensure!(
            self.active.len() == 1 && !self.active[0].finished,
            "GLM verify row {row} offered to a retired sequence"
        );
        let s = self.settings;
        process_decode_logits(
            self.model,
            self.active,
            device_row,
            self.t0,
            s.think_end_token,
            s.think_start_token,
            s.code_fence_token,
            s.tool_call_start_token,
            s.tool_call_end_token,
            s.reflection_suppress_ids,
            s.adaptive_sampling,
            honor_eos_inside_thinking(),
        );
        // The ordinary path retires the sequence itself on a sampling error.
        let a = self
            .active
            .first()
            .context("GLM sequence was retired by the ordinary sampler")?;
        Ok(a.last_token)
    }

    fn advance(&mut self, token: u32) -> Result<PolicyAdvance> {
        let a = self
            .active
            .first()
            .context("GLM sequence was retired by the ordinary sampler")?;
        ensure!(
            a.last_token == token,
            "GLM policy advanced an unpicked token"
        );
        Ok(if a.finished {
            PolicyAdvance::Terminal
        } else {
            PolicyAdvance::Continue
        })
    }

    fn restore(&mut self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "glm53_policy_driver_tests.rs"]
mod tests;
