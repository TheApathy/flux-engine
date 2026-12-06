// SPDX-License-Identifier: AGPL-3.0-only

//! Compact rubric prompt construction and calibrated log-sum-exp single-pass
//! scoring for `/v1/decisions` and `/v1/systemone`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::Value;

use super::types::{
    ChoiceOption, ChoiceQuestion, DecisionAnswer, NamedQuestion, NoulQuestion, ScoreQuestion,
    ValidatedQuestion,
};
use crate::api::TokenLogprobs;
use crate::tokenizer::ChatTokenizer;

/// Concise system instruction steering the model to emit only the rubric code token.
pub const SYSTEM_RUBRIC_PROMPT: &str = "You are a calibrated System One decision classifier. \
Evaluate the <state> against the rubric and respond with ONLY the exact single code token.";

/// Canonical code token for the `false` branch of a `noul` question.
pub const NOUL_FALSE_CODE: &str = "No";

/// Canonical code token for the `true` branch of a `noul` question.
pub const NOUL_TRUE_CODE: &str = "Yes";

/// Deterministic code token assigned to option `index` out of `total` options.
///
/// Uses uppercase ASCII letters `"A"`..`"Z"` when `total <= 26` and integer
/// codes `"0"`..`"254"` for larger option sets (`27..=255`).
#[must_use]
pub fn choice_code(index: usize, total: usize) -> String {
    if total <= 26 && index < 26 {
        let byte = b'A' + (index as u8);
        char::from(byte).to_string()
    } else {
        index.to_string()
    }
}

/// Deterministic single-digit code token (`"0"`..`"9"`) for a `score` level index.
#[must_use]
pub fn score_code(index: usize) -> String {
    index.to_string()
}

/// Recommended `top_logprobs` count (`20..=255`) for a validated question.
///
/// Uses `20` for `noul`, `score` (`2..=10`), and `choice` up to `10` options,
/// scaling up to `255` when a `choice` rubric defines more than `10` options.
#[must_use]
pub fn recommended_top_logprobs(question: &ValidatedQuestion) -> u8 {
    let candidate_count = match question {
        ValidatedQuestion::Choice(c) => c.options.len(),
        ValidatedQuestion::Noul(_) => 2,
        ValidatedQuestion::Score(s) => s.levels.len(),
    };
    let wanted = candidate_count.saturating_mul(2).clamp(20, 255);
    wanted as u8
}

/// Build the user-turn rubric prompt placing `<state>` first for KV prefix-cache reuse.
#[must_use]
pub fn build_rubric_prompt(state_text: &str, named: &NamedQuestion) -> String {
    let mut buf = String::with_capacity(state_text.len().saturating_add(256));
    let _ = writeln!(buf, "<state>\n{state_text}\n</state>\n");

    match &named.question {
        ValidatedQuestion::Choice(choice_q) => write_choice_rubric(&mut buf, &named.name, choice_q),
        ValidatedQuestion::Noul(noul_q) => write_noul_rubric(&mut buf, &named.name, noul_q),
        ValidatedQuestion::Score(score_q) => write_score_rubric(&mut buf, &named.name, score_q),
    }

    buf
}

fn write_choice_rubric(buf: &mut String, name: &str, choice_q: &ChoiceQuestion) {
    let instruction = choice_q.instructions.as_deref().unwrap_or(name);
    let total = choice_q.options.len();
    let _ = writeln!(buf, "Question ({name}): {instruction}");
    let _ = writeln!(buf, "Options:");
    let mut codes = Vec::with_capacity(total);
    for (idx, opt) in choice_q.options.iter().enumerate() {
        let code = choice_code(idx, total);
        match &opt.criteria {
            Some(desc) => {
                let _ = writeln!(buf, "{code}: {} - {desc}", opt.key);
            }
            None => {
                let _ = writeln!(buf, "{code}: {}", opt.key);
            }
        }
        codes.push(code);
    }
    if codes.len() == 1 {
        let _ = write!(buf, "Answer with ONLY {}:", codes[0]);
    } else if let (Some(first), Some(last)) = (codes.first(), codes.last()) {
        let _ = write!(buf, "Answer with ONLY the option code ({first}..{last}):");
    }
}

fn write_noul_rubric(buf: &mut String, name: &str, noul_q: &NoulQuestion) {
    let instruction = noul_q.instructions.as_deref().unwrap_or(name);
    let _ = writeln!(buf, "Question ({name}): {instruction}");
    if noul_q.criteria.when_false.is_some() || noul_q.criteria.when_true.is_some() {
        let _ = writeln!(buf, "Criteria:");
        if let Some(when_false) = &noul_q.criteria.when_false {
            let _ = writeln!(buf, "{NOUL_FALSE_CODE} (false): {when_false}");
        }
        if let Some(when_true) = &noul_q.criteria.when_true {
            let _ = writeln!(buf, "{NOUL_TRUE_CODE} (true): {when_true}");
        }
    }
    let _ = write!(
        buf,
        "Answer with ONLY {NOUL_TRUE_CODE} or {NOUL_FALSE_CODE}:"
    );
}

fn write_score_rubric(buf: &mut String, name: &str, score_q: &ScoreQuestion) {
    let instruction = score_q.instructions.as_deref().unwrap_or(name);
    let max_idx = score_q.levels.len().saturating_sub(1);
    let _ = writeln!(buf, "Question ({name}): {instruction}");
    let _ = writeln!(buf, "Scale (0 to {max_idx}):");
    for (idx, level) in score_q.levels.iter().enumerate() {
        let code = score_code(idx);
        let _ = writeln!(buf, "{code}: {level}");
    }
    let _ = write!(
        buf,
        "Answer with ONLY the single digit score (0-{max_idx}):"
    );
}

/// Build the OpenAI chat-message array (`system` + `user`) for single-pass scoring.
#[must_use]
pub fn build_rubric_messages(state_text: &str, named: &NamedQuestion) -> Vec<Value> {
    let user_prompt = build_rubric_prompt(state_text, named);
    vec![
        serde_json::json!({
            "role": "system",
            "content": SYSTEM_RUBRIC_PROMPT,
        }),
        serde_json::json!({
            "role": "user",
            "content": user_prompt,
        }),
    ]
}

/// Numerically stable log-sum-exp `max + ln(sum_i exp(x_i - max))`.
#[must_use]
pub fn log_sum_exp(logprobs: &[f64]) -> f64 {
    let mut max_lp = f64::NEG_INFINITY;
    for &lp in logprobs {
        if lp.is_finite() && lp > max_lp {
            max_lp = lp;
        }
    }
    if !max_lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum_exp: f64 = logprobs
        .iter()
        .copied()
        .filter(|lp| lp.is_finite())
        .map(|lp| (lp - max_lp).exp())
        .sum();
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return max_lp;
    }
    max_lp + sum_exp.ln()
}

/// Renormalize candidate log-probabilities via log-sum-exp into calibrated `p_k` in `[0, 1]`.
#[must_use]
pub fn renormalize_logprobs(logprobs: &[f64]) -> Vec<f64> {
    match logprobs.len() {
        0 => return Vec::new(),
        1 => return vec![1.0],
        _ => {}
    }

    let z = log_sum_exp(logprobs);
    if !z.is_finite() {
        let uniform = 1.0 / (logprobs.len() as f64);
        return vec![uniform; logprobs.len()];
    }

    let mut probs: Vec<f64> = logprobs
        .iter()
        .map(|&lp| if lp.is_finite() { (lp - z).exp() } else { 0.0 })
        .collect();
    let total: f64 = probs.iter().sum();
    if total > 0.0 && total.is_finite() {
        for p in &mut probs {
            *p = (*p / total).clamp(0.0, 1.0);
        }
    } else {
        let uniform = 1.0 / (logprobs.len() as f64);
        probs.fill(uniform);
    }
    probs
}

/// Shannon entropy `H(p) = -sum_k p_k ln(p_k)` in natural units (nats).
#[must_use]
pub fn shannon_entropy_nats(probs: &[f64]) -> f64 {
    probs
        .iter()
        .copied()
        .filter(|&p| p > 0.0 && p.is_finite())
        .map(|p| -p * p.ln())
        .sum()
}

/// Normalized Shannon certainty `1 - H(p) / ln(K)` in `[0.0, 1.0]` (`1.0` when `K <= 1`).
#[must_use]
pub fn normalized_shannon_confidence(probs: &[f64]) -> f64 {
    if probs.len() <= 1 {
        return 1.0;
    }
    let max_entropy = (probs.len() as f64).ln();
    if max_entropy <= 0.0 {
        return 1.0;
    }
    (1.0 - (shannon_entropy_nats(probs) / max_entropy)).clamp(0.0, 1.0)
}

/// Compute calibrated `choice` answer directly from per-option log-probabilities.
#[must_use]
pub fn score_choice_from_logprobs(
    options: &[ChoiceOption],
    candidate_logprobs: &[f64],
) -> DecisionAnswer {
    let probs = renormalize_logprobs(candidate_logprobs);
    let mut best_idx = 0usize;
    let mut best_prob = f64::NEG_INFINITY;
    for (idx, &p) in probs.iter().enumerate() {
        if p > best_prob {
            best_prob = p;
            best_idx = idx;
        }
    }
    let mut probabilities = BTreeMap::new();
    for (opt, &p) in options.iter().zip(&probs) {
        probabilities.insert(opt.key.clone(), p);
    }
    let choice = options
        .get(best_idx)
        .map_or_else(String::new, |o| o.key.clone());
    let confidence = if options.len() == 1 {
        1.0
    } else {
        normalized_shannon_confidence(&probs)
    };
    DecisionAnswer::Choice {
        choice,
        probabilities,
        confidence,
    }
}

/// Compute calibrated `noul` (`P(true)`) answer from `[false_logprob, true_logprob]`.
#[must_use]
pub fn score_noul_from_logprobs(false_logprob: f64, true_logprob: f64) -> DecisionAnswer {
    let probs = renormalize_logprobs(&[false_logprob, true_logprob]);
    let p_true = probs.get(1).copied().unwrap_or(0.5).clamp(0.0, 1.0);
    DecisionAnswer::Noul { noul: p_true }
}

/// Compute calibrated `score` answer (`sum_{i=0..K-1} i * p_i`, `probabilities`, `confidence`, `legend`).
#[must_use]
pub fn score_levels_from_logprobs(levels: &[String], candidate_logprobs: &[f64]) -> DecisionAnswer {
    let probs = renormalize_logprobs(candidate_logprobs);
    let expected_score: f64 = probs
        .iter()
        .enumerate()
        .map(|(idx, &p)| (idx as f64) * p)
        .sum();
    let mut probabilities = BTreeMap::new();
    let mut legend = BTreeMap::new();
    for (idx, (level, &p)) in levels.iter().zip(&probs).enumerate() {
        let key = idx.to_string();
        probabilities.insert(key.clone(), p);
        legend.insert(key, level.clone());
    }
    let confidence = normalized_shannon_confidence(&probs);
    DecisionAnswer::Score {
        score: expected_score,
        probabilities,
        confidence,
        legend,
    }
}

/// Extract a `(token_id -> logprob)` lookup table and unobserved-token tail floor
/// from a single scheduler [`TokenLogprobs`] step.
#[must_use]
pub fn extract_step_logprob_map(step: &TokenLogprobs) -> (BTreeMap<u32, f64>, f64) {
    let mut lp_map = BTreeMap::new();
    let sampled_lp = f64::from(step.logprob);
    let mut min_lp = sampled_lp;
    if sampled_lp.is_finite() {
        lp_map.insert(step.token_id, sampled_lp);
    }
    for &(tid, lp32) in &step.top {
        let lp = f64::from(lp32);
        if lp.is_finite() {
            if !min_lp.is_finite() || lp < min_lp {
                min_lp = lp;
            }
            lp_map.entry(tid).or_insert(lp);
        }
    }
    let observed_mass: f64 = lp_map.values().map(|&lp| lp.exp()).sum();
    let remaining_mass = (1.0 - observed_mass).max(1e-12);
    let floor_lp = if min_lp.is_finite() {
        (min_lp - 10.0).min(remaining_mass.ln())
    } else {
        -30.0
    };
    (lp_map, floor_lp)
}

/// Aggregate disjoint surface-form token IDs for one rubric code via `log_sum_exp`.
#[must_use]
pub fn group_logprob(lp_map: &BTreeMap<u32, f64>, floor_lp: f64, token_ids: &[u32]) -> f64 {
    let mut matched = Vec::with_capacity(token_ids.len());
    for tid in token_ids {
        if let Some(&lp) = lp_map.get(tid) {
            matched.push(lp);
        }
    }
    if matched.is_empty() {
        floor_lp
    } else {
        log_sum_exp(&matched)
    }
}

/// Collect candidate first-step token IDs for `primary` and optional surface `aliases`.
///
/// Space-prefixed forms (`" A"`, `" Yes"`, `" 0"`) are included only when they
/// encode as a single merged BPE token, preventing whitespace-splitting tokenizers
/// from mapping every option onto the shared space token.
#[must_use]
pub fn candidate_surface_token_ids(
    tokenizer: &ChatTokenizer,
    primary: &str,
    aliases: &[&str],
) -> Vec<u32> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for surface in std::iter::once(primary).chain(aliases.iter().copied()) {
        if surface.is_empty() {
            continue;
        }
        if let Ok(ids) = tokenizer.encode(surface)
            && let Some(&first) = ids.first()
            && seen.insert(first)
        {
            out.push(first);
        }
        if !surface.starts_with(char::is_whitespace) {
            let spaced = format!(" {surface}");
            if let Ok(spaced_ids) = tokenizer.encode(&spaced)
                && spaced_ids.len() == 1
                && let Some(&sp_tok) = spaced_ids.first()
                && seen.insert(sp_tok)
            {
                out.push(sp_tok);
            }
        }
    }
    out
}

/// Remove any token IDs appearing in more than one candidate group so every
/// rubric option aggregates strictly disjoint vocabulary events.
fn make_groups_disjoint(groups: &mut [Vec<u32>]) {
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for group in groups.iter() {
        let unique: BTreeSet<u32> = group.iter().copied().collect();
        for tid in unique {
            *counts.entry(tid).or_insert(0) += 1;
        }
    }
    for group in groups.iter_mut() {
        group.retain(|tid| counts.get(tid).copied().unwrap_or(0) == 1);
    }
}

/// Score a validated question from a single scheduler [`TokenLogprobs`] step.
///
/// # Errors
/// Returns an error string if the tokenizer cannot resolve disjoint code tokens
/// for a multi-option question.
pub fn score_question_step(
    tokenizer: &ChatTokenizer,
    question: &ValidatedQuestion,
    step: &TokenLogprobs,
) -> Result<DecisionAnswer, String> {
    let (lp_map, floor_lp) = extract_step_logprob_map(step);

    match question {
        ValidatedQuestion::Choice(choice_q) => {
            let total = choice_q.options.len();
            if total == 1 {
                return Ok(score_choice_from_logprobs(&choice_q.options, &[0.0]));
            }
            let mut groups: Vec<Vec<u32>> = (0..total)
                .map(|idx| {
                    let code = choice_code(idx, total);
                    let opt_key = choice_q.options[idx].key.as_str();
                    candidate_surface_token_ids(tokenizer, &code, &[opt_key])
                })
                .collect();
            make_groups_disjoint(&mut groups);
            if groups.iter().all(Vec::is_empty) {
                return Err("tokenizer failed to resolve disjoint choice code tokens".to_string());
            }
            let lps: Vec<f64> = groups
                .iter()
                .map(|g| group_logprob(&lp_map, floor_lp, g))
                .collect();
            Ok(score_choice_from_logprobs(&choice_q.options, &lps))
        }
        ValidatedQuestion::Noul(_) => {
            let mut groups = vec![
                candidate_surface_token_ids(
                    tokenizer,
                    NOUL_FALSE_CODE,
                    &["no", "false", "False", "0"],
                ),
                candidate_surface_token_ids(
                    tokenizer,
                    NOUL_TRUE_CODE,
                    &["yes", "true", "True", "1"],
                ),
            ];
            make_groups_disjoint(&mut groups);
            if groups[0].is_empty() || groups[1].is_empty() {
                return Err("tokenizer failed to resolve disjoint Yes/No noul tokens".to_string());
            }
            let lp_false = group_logprob(&lp_map, floor_lp, &groups[0]);
            let lp_true = group_logprob(&lp_map, floor_lp, &groups[1]);
            Ok(score_noul_from_logprobs(lp_false, lp_true))
        }
        ValidatedQuestion::Score(score_q) => {
            let mut groups: Vec<Vec<u32>> = (0..score_q.levels.len())
                .map(|idx| {
                    let code = score_code(idx);
                    candidate_surface_token_ids(tokenizer, &code, &[])
                })
                .collect();
            make_groups_disjoint(&mut groups);
            if groups.iter().all(Vec::is_empty) {
                return Err("tokenizer failed to resolve disjoint score digit tokens".to_string());
            }
            let lps: Vec<f64> = groups
                .iter()
                .map(|g| group_logprob(&lp_map, floor_lp, g))
                .collect();
            Ok(score_levels_from_logprobs(&score_q.levels, &lps))
        }
    }
}
