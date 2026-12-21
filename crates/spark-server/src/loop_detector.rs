// SPDX-License-Identifier: AGPL-3.0-only

//! Generic, model- and client-agnostic loop detection for assistant
//! turns.
//!
//! Replaces what used to be four hand-rolled "layers" in `api/chat_phases/`,
//! each chasing a specific failure shape (identical tool args,
//! identical text+tool combo, identical text prefix, etc.). Every new
//! observed failure pattern grew the layer count and introduced
//! per-shape thresholds that interacted badly (a fix for one shape
//! triggered false positives on another). This module replaces all of
//! it with a single content-similarity measure.
//!
//! The contract: given the recent assistant messages of a
//! conversation, return a `LoopState` describing whether the model is
//! repeating itself and how strongly. The detector is oblivious to
//! the client (Claude Code, opencode, raw OpenAI) and to the tool
//! schema — it operates only on text + tool-arg JSON, treated as
//! opaque strings.
//!
//! ## Method
//!
//! 1. For each recent assistant message, build a multi-channel
//!    `Signature` of n-gram shingle hash sets:
//!      - `text`: 4-token shingles over the message's prose content
//!      - `tools`: 4-token shingles over the concatenated tool-call
//!        names + JSON arguments
//!      - `combined`: 4-token shingles over the union of the two
//!    Empty channels produce empty sets.
//!
//! 2. For the most recent K signatures, compute pairwise Jaccard
//!    similarity per channel. The detector reports the strongest
//!    consecutive-similarity run found in any channel — a model
//!    repeating only its prose intro across turns hits via the `text`
//!    channel; a model repeating identical bash commands hits via
//!    `tools`; a model emitting near-identical (text + slight tool
//!    drift) hits via `combined`.
//!
//! 3. The report is a single `LoopState` enum:
//!      - `None` — no significant similarity
//!      - `Hint` — moderate similarity (>= 0.50) over >= 3 turns OR high
//!        similarity (>= 0.65) across 2 consecutive turns; recommend injecting
//!        a "verify before retrying" notice without hard-suppressing tool
//!        emission
//!      - `Suppress` — high similarity (>= 0.65) over >= 3 turns OR
//!        moderate similarity over >= 4 turns; recommend masking
//!        `<tool_call>` for one turn so the model breaks out
//!
//! Thresholds and the n-gram order are tuned globally; there is no
//! per-shape knob to drift.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

/// Number of consecutive tokens in each shingle. Order 4 gives
/// strong "the model said almost the same paragraph twice"
/// discrimination without firing on trivial 2-3 word echoes that
/// would naturally recur in code generation.
const SHINGLE_ORDER: usize = 4;

/// How many recent assistant messages to inspect. Must be at least 8 so
/// periodic alternating loops (`A-B-A-B` and `A-B-C-A-B-C`) have enough
/// history to confirm multiple complete cycles.
const RECENT_WINDOW: usize = 8;

/// Below this length the message has too little signal to shingle
/// meaningfully. Channels shorter than this threshold are zeroed.
const MIN_CHANNEL_TOKENS: usize = 8;

/// Pairwise similarity above which a turn pair is considered "near
/// identical". Matches "same intro phrase + similar tool args".
///
/// Tuned to 0.65 so paraphrased loops at non-zero temperature (typically
/// 0.62–0.73 Jaccard) are caught without tripping on legitimate iterative
/// refactors (typically 0.45–0.60 across turns).
const HIGH_SIMILARITY: f64 = 0.65;

/// Lower band — "definitely on the same trajectory" but not identical.
/// Catches same intent with slight variation (~0.50+) while rejecting
/// unrelated turns (typically 0.10–0.30).
const MODERATE_SIMILARITY: f64 = 0.50;

/// Verdict produced by [`detect`]. The caller chooses how to act.
#[derive(Debug, Clone, PartialEq)]
pub enum LoopState {
    /// No repetitive pattern detected — proceed normally.
    None,
    /// Moderate repetition over the recent window. The caller should
    /// inject a soft hint but should NOT hard-suppress tool emission
    /// (the model often needs verification tools to escape).
    Hint {
        /// Maximum pairwise similarity observed.
        score: f64,
        /// How many turns participate in the detected loop (`>= 3` for
        /// moderate consecutive similarity, `2` for a single high-similarity
        /// pair, `4` for two `A-B` cycles, or `6` for two `A-B-C` cycles).
        run_length: usize,
        /// Which channel(s) drove the hit, for logging.
        channel: SimilarityChannel,
        /// Repetition period in turns (`1` = consecutive, `2` = `A-B-A-B`,
        /// `3` = `A-B-C-A-B-C`).
        period: usize,
    },
    /// Strong repetition — recommend hard-suppressing
    /// `<tool_call>` token emission for the next turn so the model
    /// is forced to produce different content.
    Suppress {
        score: f64,
        run_length: usize,
        channel: SimilarityChannel,
        period: usize,
        /// True iff `channel == SimilarityChannel::Tools` and every matched
        /// pair in the winning run matched via canonical `exact_tools`
        /// equality rather than fuzzy n-gram Jaccard overlap.
        exact_tools_match: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimilarityChannel {
    Text,
    Tools,
    Combined,
}

impl SimilarityChannel {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Tools => "tools",
            Self::Combined => "combined",
        }
    }
}

/// Lightweight assistant-message signature used for similarity
/// comparison. Built once per message and cheap to hash-compare.
#[derive(Debug, Clone, Default)]
pub struct Signature {
    text: HashSet<u64>,
    tools: HashSet<u64>,
    combined: HashSet<u64>,
    /// Canonical exact hash of all `(name, args)` tool calls on this turn.
    /// Captures short tool invocations (e.g. `webfetch({"url":"https://lite.es"})`,
    /// 5 tokens) that fall below [`MIN_CHANNEL_TOKENS`] and would otherwise
    /// produce empty shingle sets and be skipped from detection.
    exact_tools: Option<u64>,
    /// True iff the turn contained either non-whitespace prose or at least one
    /// tool call. Only truly blank heartbeats (`!has_content`) are skipped by
    /// [`detect`]; short `< MIN_CHANNEL_TOKENS` prose replies stay in the window
    /// as loop barriers so a terse reply breaks a prior tool loop immediately.
    has_content: bool,
}

impl Signature {
    /// Build a signature from the message's text content and an
    /// iterator of tool-call `(name, json_args)` pairs. Shingle channels
    /// tokenise the raw text/tool strings; `exact_tools` canonically parses
    /// JSON arguments (falling back to canonical string hashing for non-JSON).
    pub fn build<'a, I>(text: &str, tool_calls: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let text_tokens = tokenise(text);
        let mut tool_string = String::new();
        let mut exact_hasher = std::collections::hash_map::DefaultHasher::new();
        let mut tool_count = 0usize;
        for (name, args) in tool_calls {
            if !tool_string.is_empty() {
                tool_string.push('\n');
            }
            tool_string.push_str(name);
            tool_string.push(' ');
            tool_string.push_str(args);

            hash_canonical_tool_str(name, false, &mut exact_hasher);
            0x1fu8.hash(&mut exact_hasher);
            match serde_json::from_str::<serde_json::Value>(args) {
                Ok(val) => {
                    b'J'.hash(&mut exact_hasher);
                    hash_canonical_json(&val, &mut exact_hasher);
                }
                Err(_) => {
                    b'R'.hash(&mut exact_hasher);
                    hash_canonical_tool_str(args, true, &mut exact_hasher);
                }
            }
            0x1eu8.hash(&mut exact_hasher);
            tool_count += 1;
        }
        let exact_tools = (tool_count > 0).then(|| exact_hasher.finish());
        let has_content = tool_count > 0 || !text.trim().is_empty();
        let tool_tokens = tokenise(&tool_string);

        let text = if text_tokens.len() >= MIN_CHANNEL_TOKENS {
            shingles(&text_tokens, SHINGLE_ORDER)
        } else {
            HashSet::new()
        };
        let tools = if tool_tokens.len() >= MIN_CHANNEL_TOKENS {
            shingles(&tool_tokens, SHINGLE_ORDER)
        } else {
            HashSet::new()
        };
        let combined_tokens: Vec<&str> = text_tokens
            .iter()
            .chain(tool_tokens.iter())
            .copied()
            .collect();
        let combined = if combined_tokens.len() >= MIN_CHANNEL_TOKENS {
            shingles(&combined_tokens, SHINGLE_ORDER)
        } else {
            HashSet::new()
        };
        Self {
            text,
            tools,
            combined,
            exact_tools,
            has_content,
        }
    }

    /// True iff every similarity channel is empty (no shingles above
    /// [`MIN_CHANNEL_TOKENS`] and no tool calls).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
            && self.tools.is_empty()
            && self.combined.is_empty()
            && self.exact_tools.is_none()
    }

    /// True iff the message had neither non-whitespace text nor any tool calls
    /// (a truly blank heartbeat). [`detect`] skips only blank signatures so
    /// short `< MIN_CHANNEL_TOKENS` prose replies still break prior tool loops.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        !self.has_content
    }
}

/// Candidate verdict produced while scanning channels and periods.
#[derive(Debug, Clone, Copy)]
struct LoopCandidate {
    is_suppress: bool,
    exact_tools_match: bool,
    turns: usize,
    period: usize,
    score: f64,
    channel: SimilarityChannel,
}

impl LoopCandidate {
    fn beats(&self, other: &Self) -> bool {
        let rank = |c: &Self| {
            (
                c.is_suppress,
                c.exact_tools_match,
                c.turns,
                std::cmp::Reverse(c.period),
            )
        };
        match rank(self).cmp(&rank(other)) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.score > other.score,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PairSim {
    score: f64,
    exact_tools: bool,
}

fn channel_similarity(ch: SimilarityChannel, a: &Signature, b: &Signature) -> PairSim {
    match ch {
        SimilarityChannel::Text => PairSim {
            score: jaccard(&a.text, &b.text),
            exact_tools: false,
        },
        SimilarityChannel::Tools => {
            if a.exact_tools.is_some() && a.exact_tools == b.exact_tools {
                PairSim {
                    score: 1.0,
                    exact_tools: true,
                }
            } else {
                PairSim {
                    score: jaccard(&a.tools, &b.tools),
                    exact_tools: false,
                }
            }
        }
        SimilarityChannel::Combined => PairSim {
            score: jaccard(&a.combined, &b.combined),
            exact_tools: false,
        },
    }
}

fn qualify_run(
    pair_run: usize,
    high_pairs: usize,
    max_score: f64,
    period: usize,
    ch: SimilarityChannel,
    exact_tools_match: bool,
) -> Option<LoopCandidate> {
    if pair_run == 0 {
        return None;
    }
    let turns = pair_run + period;
    let (qualifies, is_suppress) = match period {
        1 => {
            let high_band = high_pairs >= 2 || (high_pairs >= 1 && pair_run >= 3);
            let q = pair_run >= 2 || max_score >= HIGH_SIMILARITY;
            let sup = high_band || (max_score >= HIGH_SIMILARITY && turns >= 3) || turns >= 4;
            (q, sup)
        }
        2 => {
            // Alternating A-B-A-B loop: require at least one full repeated
            // cycle (pair_run >= 2, i.e. 4 turns) to avoid false positives on
            // single interleaved tool retries.
            let q = (pair_run >= 2 && high_pairs >= 2) || pair_run >= 3;
            let sup = (pair_run >= 3 && high_pairs >= 2) || pair_run >= 4;
            (q, sup)
        }
        3 => {
            // Three-step A-B-C-A-B-C loop: require two complete cycles (6 turns)
            // for Hint and 7+ turns for Suppress.
            let q = pair_run >= 3 && high_pairs >= 3;
            let sup = pair_run >= 4 && high_pairs >= 3;
            (q, sup)
        }
        _ => return None,
    };

    qualifies.then_some(LoopCandidate {
        is_suppress,
        exact_tools_match: exact_tools_match && ch == SimilarityChannel::Tools,
        turns,
        period,
        score: max_score,
        channel: ch,
    })
}

fn evaluate_period(
    recent: &[&Signature],
    ch: SimilarityChannel,
    period: usize,
) -> Option<LoopCandidate> {
    if recent.len() <= period {
        return None;
    }
    let sims: Vec<PairSim> = (0..recent.len() - period)
        .map(|i| channel_similarity(ch, recent[i], recent[i + period]))
        .collect();

    // Leading run of pairs at lag `period` meeting MODERATE_SIMILARITY.
    let mut pair_run = 0usize;
    let mut max_score = 0.0_f64;
    let mut all_exact = ch == SimilarityChannel::Tools;
    for &p in &sims {
        if p.score >= MODERATE_SIMILARITY {
            pair_run += 1;
            if p.score > max_score {
                max_score = p.score;
            }
            all_exact &= p.exact_tools;
        } else {
            break;
        }
    }
    if pair_run == 0 {
        return None;
    }

    let high_pairs = sims
        .iter()
        .take(pair_run)
        .filter(|p| p.score >= HIGH_SIMILARITY)
        .count();
    let fuzzy_cand = qualify_run(pair_run, high_pairs, max_score, period, ch, all_exact);

    // If a leading exact tool loop is followed by an older fuzzy-similar tool
    // call, evaluate the exact-only leading prefix too so the older fuzzy turn
    // cannot downgrade a true exact tool loop to `exact_tools_match = false`.
    let exact_cand = if ch == SimilarityChannel::Tools && !all_exact {
        let exact_pair_run = sims.iter().take_while(|p| p.exact_tools).count();
        qualify_run(exact_pair_run, exact_pair_run, 1.0, period, ch, true)
    } else {
        None
    };

    match (fuzzy_cand, exact_cand) {
        (Some(f), Some(e)) => Some(if e.beats(&f) { e } else { f }),
        (Some(c), None) | (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

/// Run the detector over the most recent assistant signatures
/// (newest first). Returns a single verdict — the strongest signal
/// across all three channels and periods (`1` consecutive, `2` alternating
/// `A-B-A-B`, `3` alternating `A-B-C-A-B-C`) wins.
///
/// Caller responsibilities:
///  - Pass signatures in newest-first order.
///  - Filter out signatures from non-assistant turns (system, user,
///    tool-result) before calling — the detector treats every input
///    as a candidate assistant message.
pub fn detect(recent_newest_first: &[Signature]) -> LoopState {
    let recent: Vec<&Signature> = recent_newest_first
        .iter()
        .filter(|s| !s.is_blank())
        .take(RECENT_WINDOW)
        .collect();
    if recent.len() < 3 {
        return LoopState::None;
    }

    let channels = [
        SimilarityChannel::Combined,
        SimilarityChannel::Text,
        SimilarityChannel::Tools,
    ];

    let mut best: Option<LoopCandidate> = None;
    for period in 1..=3 {
        if (period == 2 && recent.len() < 4) || (period == 3 && recent.len() < 6) {
            continue;
        }
        for ch in channels {
            if let Some(cand) = evaluate_period(&recent, ch, period) {
                match best {
                    Some(prev) if !cand.beats(&prev) => {}
                    _ => best = Some(cand),
                }
            }
        }
    }

    match best {
        None => LoopState::None,
        Some(cand) if cand.is_suppress => LoopState::Suppress {
            score: cand.score,
            run_length: cand.turns,
            channel: cand.channel,
            period: cand.period,
            exact_tools_match: cand.exact_tools_match,
        },
        Some(cand) => LoopState::Hint {
            score: cand.score,
            run_length: cand.turns,
            channel: cand.channel,
            period: cand.period,
        },
    }
}

/// Recursively hash a parsed JSON tool-argument value canonically:
///  - Object keys are sorted explicitly (the workspace enables
///    `serde_json`'s `preserve_order` feature, so iteration order is
///    otherwise insertion order) and hashed case-sensitively.
///  - String values starting with `http://` or `https://` have their scheme
///    and host lowercased and trailing `/` stripped right before `?`, `#`,
///    or end-of-string; all non-URL strings preserve exact bytes and case.
fn hash_canonical_json(val: &serde_json::Value, h: &mut impl Hasher) {
    match val {
        serde_json::Value::Null => 0u8.hash(h),
        serde_json::Value::Bool(b) => {
            1u8.hash(h);
            b.hash(h);
        }
        serde_json::Value::Number(n) => {
            2u8.hash(h);
            if let Some(u) = n.as_u64() {
                0u8.hash(h);
                u.hash(h);
            } else if let Some(i) = n.as_i64() {
                1u8.hash(h);
                i.hash(h);
            } else if let Some(f) = n.as_f64() {
                2u8.hash(h);
                let bits = if f == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    f.to_bits()
                };
                bits.hash(h);
            } else {
                3u8.hash(h);
                n.to_string().hash(h);
            }
        }
        serde_json::Value::String(s) => {
            3u8.hash(h);
            hash_canonical_json_string(s, h);
        }
        serde_json::Value::Array(items) => {
            4u8.hash(h);
            items.len().hash(h);
            for item in items {
                hash_canonical_json(item, h);
            }
        }
        serde_json::Value::Object(map) => {
            5u8.hash(h);
            map.len().hash(h);
            let mut entries: Vec<(&str, &serde_json::Value)> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            entries.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
            for (k, v) in entries {
                k.hash(h);
                hash_canonical_json(v, h);
            }
        }
    }
}

fn hash_canonical_json_string(s: &str, h: &mut impl Hasher) {
    let bytes = s.as_bytes();
    let scheme_len = if bytes.len() >= 7 && bytes[..7].eq_ignore_ascii_case(b"http://") {
        Some(7)
    } else if bytes.len() >= 8 && bytes[..8].eq_ignore_ascii_case(b"https://") {
        Some(8)
    } else {
        None
    };

    let Some(scheme_len) = scheme_len.filter(|_| !s.chars().any(char::is_whitespace)) else {
        h.write(bytes);
        h.write_u8(0xff);
        return;
    };

    // Scheme prefix is pure ASCII so `scheme_len` is always a UTF-8 boundary.
    for &b in &bytes[..scheme_len] {
        h.write_u8(b.to_ascii_lowercase());
    }
    let rest = &s[scheme_len..];
    let suffix_start = rest.find(['?', '#']).unwrap_or(rest.len());
    let trimmed = rest[..suffix_start].trim_end_matches('/');
    let path_start = trimmed.find('/').unwrap_or(trimmed.len());
    for b in trimmed[..path_start].bytes() {
        h.write_u8(b.to_ascii_lowercase());
    }
    h.write(&trimmed.as_bytes()[path_start..]);
    h.write(&rest.as_bytes()[suffix_start..]);
    h.write_u8(0xff);
}

/// Hash a tool name or argument string canonically (trimmed, lowercased,
/// ASCII whitespace collapsed). When `strip_trailing_slash` is true, a `/`
/// immediately following an alphanumeric char and followed by a quote,
/// whitespace, or end-of-string is elided so URL trailing-slash retries
/// (`"https://lite.es"` vs `"https://lite.es/"`) hash identically without
/// conflating root paths (`"ls /"`) or distinct punctuation (`-1` vs `1`).
fn hash_canonical_tool_str(s: &str, strip_trailing_slash: bool, h: &mut impl Hasher) {
    let mut chars = s.trim().chars().peekable();
    let mut prev_was_alnum = false;
    let mut pending_space = false;
    while let Some(ch) = chars.next() {
        if ch.is_ascii_whitespace() {
            pending_space = true;
            prev_was_alnum = false;
            continue;
        }
        if strip_trailing_slash
            && ch == '/'
            && prev_was_alnum
            && matches!(
                chars.peek(),
                None | Some('"' | '\'' | ' ' | '\t' | '\n' | '\r' | '}' | ']' | ',')
            )
        {
            continue;
        }
        if pending_space {
            ' '.hash(h);
            pending_space = false;
        }
        for lc in ch.to_lowercase() {
            lc.hash(h);
        }
        prev_was_alnum = ch.is_alphanumeric();
    }
}

fn tokenise(s: &str) -> Vec<&str> {
    // Word tokens, lowercased on-the-fly via a fresh string would
    // require allocation per token. Instead we keep references and
    // hash them case-insensitively in `shingles`. Punctuation is
    // dropped — the goal is semantic similarity, not byte equality.
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect()
}

fn shingles(tokens: &[&str], order: usize) -> HashSet<u64> {
    if tokens.len() < order {
        return HashSet::new();
    }
    let mut out = HashSet::with_capacity(tokens.len());
    for window in tokens.windows(order) {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for tok in window {
            // Lowercase by hashing each lowercase char individually
            // (avoids allocating a lowercase string per token).
            for ch in tok.chars() {
                for lc in ch.to_lowercase() {
                    lc.hash(&mut h);
                }
            }
            // Separator so "ab cd" and "abcd" don't collide.
            0u8.hash(&mut h);
        }
        out.insert(h.finish());
    }
    out
}

fn jaccard(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        intersection / union
    }
}

#[cfg(test)]
mod tests;
