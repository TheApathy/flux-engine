// SPDX-License-Identifier: AGPL-3.0-only

//! Compact rubric prompt construction and calibrated log-sum-exp single-pass
//! scoring for `/v1/decisions` and `/v1/systemone`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};

use parking_lot::RwLock;
use serde_json::Value;

use super::types::{
    ChoiceOption, ChoiceQuestion, DecisionAnswer, MAX_CHOICE_OPTIONS, MAX_SCORE_LEVELS,
    MIN_SCORE_LEVELS, NamedQuestion, NoulQuestion, ScoreQuestion, ValidatedQuestion,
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
    write_rubric_question_suffix(&mut buf, named);
    buf
}

pub(super) fn write_rubric_question_suffix(buf: &mut String, named: &NamedQuestion) {
    match &named.question {
        ValidatedQuestion::Choice(choice_q) => write_choice_rubric(buf, &named.name, choice_q),
        ValidatedQuestion::Noul(noul_q) => write_noul_rubric(buf, &named.name, noul_q),
        ValidatedQuestion::Score(score_q) => write_score_rubric(buf, &named.name, score_q),
    }
}

pub(super) fn build_rubric_message_pair(user_prompt: String) -> [Value; 2] {
    [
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
    build_rubric_message_pair(user_prompt).to_vec()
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

/// Maximum number of tokenizer instances retained in the process-wide rubric code cache.
const MAX_CACHED_TOKENIZERS: usize = 16;

/// Maximum number of distinct option-key alias strings cached per tokenizer.
const MAX_CACHED_ALIAS_SURFACES: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TokenizerCacheKey {
    chat_tok_addr: usize,
    inner_tok_addr: usize,
    vocab_size: usize,
    eos_token_id: u32,
    probe_a: Option<u32>,
    probe_zero: Option<u32>,
    probe_yes: Option<u32>,
    probe_no: Option<u32>,
    probe_sp_a: Option<u32>,
}

impl TokenizerCacheKey {
    fn of(tokenizer: &ChatTokenizer) -> Self {
        let inner = tokenizer.inner();
        Self {
            chat_tok_addr: std::ptr::from_ref(tokenizer) as usize,
            inner_tok_addr: std::ptr::from_ref(inner) as usize,
            vocab_size: tokenizer.vocab_size(),
            eos_token_id: tokenizer.eos_token_id(),
            probe_a: inner.token_to_id("A"),
            probe_zero: inner.token_to_id("0"),
            probe_yes: inner.token_to_id("Yes"),
            probe_no: inner.token_to_id("No"),
            probe_sp_a: inner.token_to_id("ĠA").or_else(|| inner.token_to_id("▁A")),
        }
    }
}

struct TokenizerRubricCache {
    noul_groups: Result<(Box<[u32]>, Box<[u32]>), String>,
    score_groups_by_len: Vec<Result<Box<[Box<[u32]>]>, String>>,
    letter_code_tokens: [Box<[u32]>; 26],
    numeric_code_tokens: OnceLock<Box<[Box<[u32]>]>>,
    alias_surface_cache: RwLock<HashMap<String, Box<[u32]>>>,
}

impl TokenizerRubricCache {
    fn build(tokenizer: &ChatTokenizer) -> Self {
        let mut noul_raw = vec![
            candidate_surface_token_ids(tokenizer, NOUL_FALSE_CODE, &["no", "false", "False", "0"]),
            candidate_surface_token_ids(tokenizer, NOUL_TRUE_CODE, &["yes", "true", "True", "1"]),
        ];
        make_groups_disjoint(&mut noul_raw);
        let noul_groups = if noul_raw[0].is_empty() || noul_raw[1].is_empty() {
            Err("tokenizer failed to resolve disjoint Yes/No noul tokens".to_string())
        } else {
            let mut it = noul_raw.into_iter();
            let false_ids = it.next().unwrap_or_default().into_boxed_slice();
            let true_ids = it.next().unwrap_or_default().into_boxed_slice();
            Ok((false_ids, true_ids))
        };

        let mut score_groups_by_len = Vec::with_capacity(MAX_SCORE_LEVELS + 1);
        for k in 0..=MAX_SCORE_LEVELS {
            if k < MIN_SCORE_LEVELS {
                score_groups_by_len.push(Err(
                    "tokenizer failed to resolve disjoint score digit tokens".to_string(),
                ));
                continue;
            }
            let mut groups: Vec<Vec<u32>> = (0..k)
                .map(|idx| {
                    let code = score_code(idx);
                    candidate_surface_token_ids(tokenizer, &code, &[])
                })
                .collect();
            make_groups_disjoint(&mut groups);
            if groups.iter().all(Vec::is_empty) {
                score_groups_by_len.push(Err(
                    "tokenizer failed to resolve disjoint score digit tokens".to_string(),
                ));
            } else {
                let boxed: Box<[Box<[u32]>]> =
                    groups.into_iter().map(Vec::into_boxed_slice).collect();
                score_groups_by_len.push(Ok(boxed));
            }
        }

        let letter_code_tokens = std::array::from_fn(|idx| {
            let ch = char::from(b'A' + (idx as u8));
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            candidate_surface_token_ids(tokenizer, s, &[]).into_boxed_slice()
        });

        Self {
            noul_groups,
            score_groups_by_len,
            letter_code_tokens,
            numeric_code_tokens: OnceLock::new(),
            alias_surface_cache: RwLock::new(HashMap::new()),
        }
    }

    fn choice_code_tokens<'a>(
        &'a self,
        tokenizer: &ChatTokenizer,
        idx: usize,
        total: usize,
    ) -> &'a [u32] {
        if total <= 26 && idx < 26 {
            &self.letter_code_tokens[idx]
        } else {
            let numeric = self.numeric_code_tokens.get_or_init(|| {
                (0..MAX_CHOICE_OPTIONS)
                    .map(|i| {
                        let code = i.to_string();
                        candidate_surface_token_ids(tokenizer, &code, &[]).into_boxed_slice()
                    })
                    .collect()
            });
            numeric.get(idx).map_or(&[], Box::as_ref)
        }
    }

    fn alias_tokens(&self, tokenizer: &ChatTokenizer, surface: &str) -> Box<[u32]> {
        if surface.is_empty() {
            return Box::new([]);
        }
        if let Some(hit) = self.alias_surface_cache.read().get(surface) {
            return hit.clone();
        }
        let resolved = candidate_surface_token_ids(tokenizer, surface, &[]).into_boxed_slice();
        let mut guard = self.alias_surface_cache.write();
        if guard.len() < MAX_CACHED_ALIAS_SURFACES {
            guard.insert(surface.to_string(), resolved.clone());
        }
        resolved
    }
}

fn rubric_cache_for(tokenizer: &ChatTokenizer) -> Arc<TokenizerRubricCache> {
    static CACHE: OnceLock<RwLock<Vec<(TokenizerCacheKey, Arc<TokenizerRubricCache>)>>> =
        OnceLock::new();
    let table = CACHE.get_or_init(|| RwLock::new(Vec::with_capacity(4)));
    let key = TokenizerCacheKey::of(tokenizer);

    if let Some((_, found)) = table.read().iter().find(|(k, _)| *k == key) {
        return Arc::clone(found);
    }

    let built = Arc::new(TokenizerRubricCache::build(tokenizer));
    let mut writer = table.write();
    if let Some((_, existing)) = writer.iter().find(|(k, _)| *k == key) {
        return Arc::clone(existing);
    }
    if writer.len() >= MAX_CACHED_TOKENIZERS {
        writer.remove(0);
    }
    writer.push((key, Arc::clone(&built)));
    built
}

/// Remove any token IDs appearing in more than one candidate group so every
/// rubric option aggregates strictly disjoint vocabulary events.
fn make_groups_disjoint(groups: &mut [Vec<u32>]) {
    let total_tids: usize = groups.iter().map(Vec::len).sum();
    if total_tids <= 1 {
        return;
    }
    let mut seen_group_pairs: Vec<(u32, usize)> = Vec::with_capacity(total_tids);
    for (g_idx, group) in groups.iter().enumerate() {
        for &tid in group {
            seen_group_pairs.push((tid, g_idx));
        }
    }
    seen_group_pairs.sort_unstable();
    seen_group_pairs.dedup();

    let mut shared_tids: Vec<u32> = Vec::new();
    for pair in seen_group_pairs.windows(2) {
        if pair[0].0 == pair[1].0 && shared_tids.last().copied() != Some(pair[0].0) {
            shared_tids.push(pair[0].0);
        }
    }
    if !shared_tids.is_empty() {
        for group in groups.iter_mut() {
            group.retain(|tid| shared_tids.binary_search(tid).is_err());
        }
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
    let cache = rubric_cache_for(tokenizer);

    match question {
        ValidatedQuestion::Choice(choice_q) => {
            let total = choice_q.options.len();
            if total == 1 {
                return Ok(score_choice_from_logprobs(&choice_q.options, &[0.0]));
            }
            let mut groups: Vec<Vec<u32>> = Vec::with_capacity(total);
            for (idx, opt) in choice_q.options.iter().enumerate() {
                let code_ids = cache.choice_code_tokens(tokenizer, idx, total);
                let alias_ids = cache.alias_tokens(tokenizer, opt.key.as_str());
                let mut merged = Vec::with_capacity(code_ids.len() + alias_ids.len());
                for &tid in code_ids.iter().chain(alias_ids.iter()) {
                    if !merged.contains(&tid) {
                        merged.push(tid);
                    }
                }
                groups.push(merged);
            }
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
            let (false_ids, true_ids) = cache.noul_groups.as_ref().map_err(Clone::clone)?;
            let lp_false = group_logprob(&lp_map, floor_lp, false_ids);
            let lp_true = group_logprob(&lp_map, floor_lp, true_ids);
            Ok(score_noul_from_logprobs(lp_false, lp_true))
        }
        ValidatedQuestion::Score(score_q) => {
            let k = score_q.levels.len();
            if let Some(cached) = cache.score_groups_by_len.get(k) {
                let groups = cached.as_ref().map_err(Clone::clone)?;
                let lps: Vec<f64> = groups
                    .iter()
                    .map(|g| group_logprob(&lp_map, floor_lp, g))
                    .collect();
                Ok(score_levels_from_logprobs(&score_q.levels, &lps))
            } else {
                let mut groups: Vec<Vec<u32>> = (0..k)
                    .map(|idx| {
                        let code = score_code(idx);
                        candidate_surface_token_ids(tokenizer, &code, &[])
                    })
                    .collect();
                make_groups_disjoint(&mut groups);
                if groups.iter().all(Vec::is_empty) {
                    return Err(
                        "tokenizer failed to resolve disjoint score digit tokens".to_string()
                    );
                }
                let lps: Vec<f64> = groups
                    .iter()
                    .map(|g| group_logprob(&lp_map, floor_lp, g))
                    .collect();
                Ok(score_levels_from_logprobs(&score_q.levels, &lps))
            }
        }
    }
}
