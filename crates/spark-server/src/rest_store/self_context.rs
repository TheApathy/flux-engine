// SPDX-License-Identifier: AGPL-3.0-only

//! Self-context drafting: retrieval whose corpus is the sequence itself.
//!
//! The static `.rest` store can only draft text that resembles something
//! indexed offline. This tier indexes nothing: it matches the sequence's
//! own history — prompt plus everything generated so far — so it works on
//! prompts that were never seen, needs no file and no network, and gets
//! stronger as the generation grows. Repetitive code is exactly its case:
//! re-emitted helper bodies, recurring identifiers, a complexity section
//! that restates the method names written a thousand tokens earlier.
//!
//! # Structure
//!
//! An incremental suffix automaton ([`rest_store::sam`]) maintained per
//! sequence. Appending a token is O(1) amortized and the longest-suffix
//! match is maintained as a side effect, so the per-step cost does not
//! grow with history length — unlike the linear rescan it replaces.
//!
//! # Surviving the scheduler
//!
//! Two things happen to a sequence's history that a naive index would get
//! wrong, and both are handled in [`SelfContextIndex::sync`]:
//!
//! * **Batched appends.** An accepted γ-block adds several tokens at once.
//!   Sync replays them in order, so the automaton sees the same stream a
//!   token-at-a-time run would have.
//! * **Rollback.** Rejected speculation and the degeneration watchdog can
//!   both *shorten* the committed history. Sync detects this — by length
//!   and by a fingerprint over the tail of what was indexed, which also
//!   catches a rollback that has already regrown past its old length — and
//!   rebuilds rather than indexing a prefix that no longer exists.
//!
//! Neither case can corrupt output: a draft is a proposal and verification
//! is unchanged. What they would corrupt is the *usefulness* of the index,
//! by proposing continuations of text the sequence never emitted.
//!
//! # Memory
//!
//! Bounded per sequence by `ATLAS_SELF_CONTEXT_MAX_TOKENS`. When the
//! window fills, the automaton is rebuilt over the most recent half —
//! amortized O(1) per token, and the recent half is where the matches
//! worth having live. The index lives in `ActiveSeq`, so it is freed when
//! the sequence ends.
//!
//! # Environment
//!
//! | Variable | Default | Meaning |
//! |---|---|---|
//! | `ATLAS_SELF_CONTEXT_DRAFT` | unset | `1` enables the legacy single-SAM tier; anything else leaves it inert |
//! | `ATLAS_SELF_CONTEXT_MIN_MATCH` | 16 | Engage gate on legacy suffix-match length |
//! | `ATLAS_SELF_CONTEXT_MAX_TOKENS` | 16384 | Indexed window per sequence (legacy tier) |
//! | `ATLAS_SELF_CONTEXT_MAX_DRAFTER_ACCEPT` | 10 | Skip legacy pre-emption when the drafter's last frame accepted this many or more |
//! | `ATLAS_DUAL_SAM` / `FLUX_DUAL_SAM` | `0` | `1` enables zero-VRAM Dual-SAM (`prompt_sam` + `output_sam`) K=16 drafting |
//! | `ATLAS_DUAL_SAM_MAX_DRAFTS` | `15` | Max Dual-SAM draft tokens per frame (clamped `4..=15`, `K <= 16`) |
//! | `ATLAS_DUAL_SAM_MIN_OUTPUT_MATCH` | `4` | Minimum suffix match length in `output_sam` |
//! | `ATLAS_DUAL_SAM_MIN_PROMPT_MATCH` | `5` | Minimum suffix match length in `prompt_sam` |
//! | `ATLAS_DUAL_SAM_CHAIN` | `1` | `1` enables Mode 2 (chain-after-DFlash2 extension) when `ATLAS_DUAL_SAM=1` |

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use rest_store::sam::SuffixAutomaton;

/// Tokens of indexed tail hashed to detect a rollback that regrew.
const TAIL_FINGERPRINT: usize = 32;

/// Maximum prompt tokens indexed by Dual-SAM's `prompt_sam` (covers 16K+ prompts).
pub const PROMPT_SAM_MAX_TOKENS: usize = 32_768;

/// Maximum output tokens indexed by Dual-SAM's `output_sam`.
pub const OUTPUT_SAM_MAX_TOKENS: usize = 16_384;

/// Default maximum draft tokens proposed by Dual-SAM (`K = 16` with root token).
pub const DEFAULT_DUAL_SAM_MAX_DRAFTS: usize = 15;

/// Minimum allowed value for `ATLAS_DUAL_SAM_MAX_DRAFTS`.
pub const DUAL_SAM_MIN_DRAFTS: usize = 4;

/// Hard upper bound for `ATLAS_DUAL_SAM_MAX_DRAFTS` (`K = 16` with root token).
pub const DUAL_SAM_MAX_DRAFTS_HARD_CAP: usize = 15;

/// Default minimum suffix match length in `output_sam`.
pub const DEFAULT_DUAL_SAM_MIN_OUTPUT_MATCH: usize = 4;

/// Default minimum suffix match length in `prompt_sam`.
pub const DEFAULT_DUAL_SAM_MIN_PROMPT_MATCH: usize = 5;

/// Frames to skip Dual-SAM pre-empt after a misfire (`accepted < 3`).
pub const DUAL_SAM_COOLDOWN_FRAMES: u8 = 4;

/// Accepted-draft count strictly below which a Dual-SAM pre-empt misfires.
pub const DUAL_SAM_MISFIRE_THRESHOLD: usize = 3;

/// Accepted-draft count at or above which Dual-SAM cooldown resets to zero.
pub const DUAL_SAM_RESET_THRESHOLD: usize = 4;

/// Bounded suffix-link hops when updating recency (`last_end`) on online append.
/// Keeps every append O(1) worst-case even on degenerate periodic strings.
const MAX_RECENCY_HOPS: usize = 16;

/// Engage gate, in matched tokens.
///
/// This is the number the offline eval decided, and it is much higher
/// than a "is this match meaningful" threshold would suggest, because the
/// bar is not *usefulness* — it is **the drafter this chain displaces**.
/// At γ=15 and the measured per-token acceptance p≈0.90, a DFlash frame
/// is worth p(1-p^15)/(1-p) ≈ 7.15 accepted tokens. A retrieval chain
/// that accepts fewer than that is a loss, however impressive it looks
/// next to zero.
///
/// Replaying 120 real long-form generations (63,710 decode steps), accepted
/// tokens per engaged step:
///
/// | min_match | engagement | accepted/engaged | verdict |
/// |---|---|---|---|
/// | 6 | 13.52 % | 4.64 | loses to the drafter |
/// | 8 | 8.83 % | 5.54 | loses |
/// | 10 | 6.23 % | 6.41 | loses |
/// | 12 | 4.59 % | 7.26 | break-even |
/// | 16 | 2.86 % | 8.77 | wins by 1.6 tok/engagement |
/// | 20 | 2.06 % | 9.71 | wins, at half the engagement |
///
/// 16 is where the win is clear without giving up most of the
/// engagement. A code workload (1,096 regenerated Magicoder answers,
/// 777k steps) agrees: 9.40 accepted/engaged at the same gate.
pub const DEFAULT_MIN_MATCH: usize = 16;

/// Resolved self-context configuration.
#[derive(Debug, Clone, Copy)]
pub struct SelfContextConfig {
    /// Whether the tier is enabled at all.
    pub enabled: bool,
    /// Minimum suffix-match length, counting the freshly sampled token.
    ///
    /// See [`DEFAULT_MIN_MATCH`] for why this is as high as it is.
    pub min_match: usize,
    /// Indexed window per sequence.
    pub max_tokens: usize,
}

impl Default for SelfContextConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_match: DEFAULT_MIN_MATCH,
            max_tokens: 16384,
        }
    }
}

impl SelfContextConfig {
    fn from_env() -> Self {
        let d = Self::default();
        Self {
            enabled: std::env::var("ATLAS_SELF_CONTEXT_DRAFT").ok().as_deref() == Some("1"),
            min_match: super::env_usize("ATLAS_SELF_CONTEXT_MIN_MATCH", d.min_match),
            max_tokens: super::env_usize("ATLAS_SELF_CONTEXT_MAX_TOKENS", d.max_tokens)
                .max(TAIL_FINGERPRINT * 2),
        }
    }
}

/// How many engagements between periodic summary logs.
const LOG_EVERY: u64 = 128;

/// Do not pre-empt when the drafter's last frame accepted at least this
/// many tokens.
///
/// The crossover is this tier's own measured yield: replaying the three
/// long generations, an engaged step accepts 9.69 tokens on average, so
/// displacing a drafter that just did better than that loses tokens. The
/// eval cannot measure the drafter's acceptance at those positions — it
/// has no drafter — and the sign of the whole feature depends on it:
///
/// | assumed drafter acceptance at engaged positions | net |
/// |---|---|
/// | 7.15 (its unconditional mean) | +2.54 tok/engagement, +4.5 % tok/step |
/// | 11.07 (elevated on repetitive text) | -1.39, -2.5 % |
/// | 15.00 (saturated) | -5.31, -9.4 % |
///
/// Rather than bet on which column is true, the scheduler measures it per
/// sequence and skips pre-emption when the drafter is winning.
pub const DEFAULT_MAX_DRAFTER_ACCEPT: usize = 10;

/// The saturation gate, from `ATLAS_SELF_CONTEXT_MAX_DRAFTER_ACCEPT`.
pub fn max_drafter_accept() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        super::env_usize(
            "ATLAS_SELF_CONTEXT_MAX_DRAFTER_ACCEPT",
            DEFAULT_MAX_DRAFTER_ACCEPT,
        )
    })
}

/// Cached configuration; read once, off the decode hot path.
pub fn config() -> &'static SelfContextConfig {
    static CFG: OnceLock<SelfContextConfig> = OnceLock::new();
    CFG.get_or_init(SelfContextConfig::from_env)
}

/// Whether self-context drafting is enabled.
pub fn enabled() -> bool {
    config().enabled
}

/// Resolved Dual-SAM (`ATLAS_DUAL_SAM`) configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualSamConfig {
    /// Whether Dual-SAM drafting is enabled (`ATLAS_DUAL_SAM=1` or `FLUX_DUAL_SAM=1`).
    pub enabled: bool,
    /// Maximum draft tokens per frame (`4..=15`, default `15` for `K = 16`).
    pub max_drafts: usize,
    /// Minimum suffix match length required in `output_sam` (default `4`).
    pub min_output_match: usize,
    /// Minimum suffix match length required in `prompt_sam` (default `5`).
    pub min_prompt_match: usize,
    /// Whether Mode 2 (chain-after-DFlash2 extension) is enabled (default `true` when `enabled`).
    pub chain: bool,
}

impl Default for DualSamConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_drafts: DEFAULT_DUAL_SAM_MAX_DRAFTS,
            min_output_match: DEFAULT_DUAL_SAM_MIN_OUTPUT_MATCH,
            min_prompt_match: DEFAULT_DUAL_SAM_MIN_PROMPT_MATCH,
            chain: false,
        }
    }
}

impl DualSamConfig {
    fn from_env() -> Self {
        let d = Self::default();
        let enabled = std::env::var("ATLAS_DUAL_SAM")
            .or_else(|_| std::env::var("FLUX_DUAL_SAM"))
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("1");
        let max_drafts = super::env_usize("ATLAS_DUAL_SAM_MAX_DRAFTS", d.max_drafts)
            .clamp(DUAL_SAM_MIN_DRAFTS, DUAL_SAM_MAX_DRAFTS_HARD_CAP);
        let min_output_match =
            super::env_usize("ATLAS_DUAL_SAM_MIN_OUTPUT_MATCH", d.min_output_match).max(1);
        let min_prompt_match =
            super::env_usize("ATLAS_DUAL_SAM_MIN_PROMPT_MATCH", d.min_prompt_match).max(1);
        let chain = enabled
            && std::env::var("ATLAS_DUAL_SAM_CHAIN")
                .ok()
                .as_deref()
                .map(str::trim)
                != Some("0");
        Self {
            enabled,
            max_drafts,
            min_output_match,
            min_prompt_match,
            chain,
        }
    }
}

/// Cached Dual-SAM configuration; read once off the decode hot path.
pub fn dual_sam_config() -> &'static DualSamConfig {
    static CFG: OnceLock<DualSamConfig> = OnceLock::new();
    CFG.get_or_init(DualSamConfig::from_env)
}

/// Whether Dual-SAM (`ATLAS_DUAL_SAM=1`) is enabled.
pub fn dual_sam_enabled() -> bool {
    dual_sam_config().enabled
}

/// Whether Dual-SAM Mode 2 (chain-after-DFlash2) is enabled.
pub fn dual_sam_chain_enabled() -> bool {
    dual_sam_config().chain
}

/// Which half of the Dual-SAM index supplied a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualSamSource {
    /// Matched against generated output tokens (`output_sam`).
    Output,
    /// Matched against prompt tokens (`prompt_sam`).
    Prompt,
}

/// Post-verify disposition of a Dual-SAM frame for downstream EMA accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualSamSettledFrame {
    /// Ordinary non-Dual-SAM frame.
    None,
    /// Dual-SAM pre-empted the drafter completely; do not feed DFlash downshift EMA.
    Preempted,
    /// DFlash2 ran for `dflash_len` drafts and Dual-SAM appended a continuation.
    Chained { dflash_len: usize },
}

struct DualSamCounters {
    preempt_engaged: AtomicU64,
    preempt_accepted: AtomicU64,
    chain_engaged: AtomicU64,
    chain_accepted: AtomicU64,
    prompt_hits: AtomicU64,
    output_hits: AtomicU64,
    output_rebuilds: AtomicU64,
}

static DUAL_SAM_COUNTERS: DualSamCounters = DualSamCounters {
    preempt_engaged: AtomicU64::new(0),
    preempt_accepted: AtomicU64::new(0),
    chain_engaged: AtomicU64::new(0),
    chain_accepted: AtomicU64::new(0),
    prompt_hits: AtomicU64::new(0),
    output_hits: AtomicU64::new(0),
    output_rebuilds: AtomicU64::new(0),
};

/// Record a Dual-SAM Mode 1 (pre-empt) engagement for observability.
pub fn record_dual_sam_preempt_engaged(source: DualSamSource, match_len: usize, draft_len: usize) {
    match source {
        DualSamSource::Output => {
            DUAL_SAM_COUNTERS
                .output_hits
                .fetch_add(1, Ordering::Relaxed);
        }
        DualSamSource::Prompt => {
            DUAL_SAM_COUNTERS
                .prompt_hits
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    let engaged = DUAL_SAM_COUNTERS
        .preempt_engaged
        .fetch_add(1, Ordering::Relaxed)
        + 1;
    if engaged == 1 {
        tracing::info!(
            ?source,
            match_len,
            draft_len,
            "Dual-SAM pre-empt engaged for the first time"
        );
    } else if engaged.is_multiple_of(LOG_EVERY) {
        let preempt_accepted = DUAL_SAM_COUNTERS.preempt_accepted.load(Ordering::Relaxed);
        let chain_engaged = DUAL_SAM_COUNTERS.chain_engaged.load(Ordering::Relaxed);
        let chain_accepted = DUAL_SAM_COUNTERS.chain_accepted.load(Ordering::Relaxed);
        let output_hits = DUAL_SAM_COUNTERS.output_hits.load(Ordering::Relaxed);
        let prompt_hits = DUAL_SAM_COUNTERS.prompt_hits.load(Ordering::Relaxed);
        let output_rebuilds = DUAL_SAM_COUNTERS.output_rebuilds.load(Ordering::Relaxed);
        tracing::info!(
            preempt_engaged = engaged,
            preempt_accepted,
            preempt_accept_per_frame = preempt_accepted as f64 / engaged as f64,
            chain_engaged,
            chain_accepted,
            output_hits,
            prompt_hits,
            output_rebuilds,
            "Dual-SAM drafting progress"
        );
    }
}

/// Record a Dual-SAM Mode 2 (chain-after-DFlash2) extension for observability.
pub fn record_dual_sam_chain_engaged(source: DualSamSource, match_len: usize, added_len: usize) {
    match source {
        DualSamSource::Output => {
            DUAL_SAM_COUNTERS
                .output_hits
                .fetch_add(1, Ordering::Relaxed);
        }
        DualSamSource::Prompt => {
            DUAL_SAM_COUNTERS
                .prompt_hits
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    let engaged = DUAL_SAM_COUNTERS
        .chain_engaged
        .fetch_add(1, Ordering::Relaxed)
        + 1;
    if engaged == 1 {
        tracing::info!(
            ?source,
            match_len,
            added_len,
            "Dual-SAM chain-after-DFlash2 engaged for the first time"
        );
    }
}

struct Counters {
    engaged: AtomicU64,
    accepted: AtomicU64,
    rebuilds: AtomicU64,
    declined_short_chain: AtomicU64,
}

static COUNTERS: Counters = Counters {
    engaged: AtomicU64::new(0),
    accepted: AtomicU64::new(0),
    rebuilds: AtomicU64::new(0),
    declined_short_chain: AtomicU64::new(0),
};

/// Count tokens the target accepted from a self-context frame.
pub fn record_accepted(tokens: usize) {
    COUNTERS
        .accepted
        .fetch_add(tokens as u64, Ordering::Relaxed);
}

/// Engagements, accepted tokens, index rebuilds, short-chain declines.
pub fn stats() -> (u64, u64, u64, u64) {
    (
        COUNTERS.engaged.load(Ordering::Relaxed),
        COUNTERS.accepted.load(Ordering::Relaxed),
        COUNTERS.rebuilds.load(Ordering::Relaxed),
        COUNTERS.declined_short_chain.load(Ordering::Relaxed),
    )
}

fn fingerprint(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
        (h ^ u64::from(t)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn tail_fingerprint_at(tokens: &[u32], synced: usize) -> u64 {
    let end = synced.min(tokens.len());
    let start = end.saturating_sub(TAIL_FINGERPRINT);
    fingerprint(&tokens[start..end])
}

fn prompt_fingerprint(prompt: &[u32]) -> u64 {
    let head_len = prompt.len().min(TAIL_FINGERPRINT);
    let tail_start = prompt.len().saturating_sub(TAIL_FINGERPRINT);
    let h1 = fingerprint(&prompt[..head_len]);
    let h2 = fingerprint(&prompt[tail_start..]);
    h1 ^ h2.rotate_left(17) ^ (prompt.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// State node for the arbitrary-tail queryable suffix automaton used by Dual-SAM.
struct DualSamState {
    len: u32,
    link: u32,
    first_end: u32,
    prev_end: u32,
    last_end: u32,
    next: Vec<(u32, u32)>,
}

impl DualSamState {
    fn get(&self, token: u32) -> Option<u32> {
        self.next
            .binary_search_by_key(&token, |&(t, _)| t)
            .ok()
            .map(|i| self.next[i].1)
    }

    fn set(&mut self, token: u32, to: u32) {
        match self.next.binary_search_by_key(&token, |&(t, _)| t) {
            Ok(i) => self.next[i].1 = to,
            Err(i) => self.next.insert(i, (token, to)),
        }
    }

    fn record_recency(&mut self, end: u32) {
        if self.last_end != end {
            if self.last_end > 0 {
                self.prev_end = self.last_end;
            }
            self.last_end = end;
        }
    }

    /// Most recent exclusive end position with at least one following token.
    fn best_continuation_end(&self, total_len: usize) -> Option<usize> {
        let last = self.last_end as usize;
        if last > 0 && last < total_len {
            return Some(last);
        }
        let prev = self.prev_end as usize;
        if prev > 0 && prev < total_len {
            return Some(prev);
        }
        let first = self.first_end as usize;
        if first > 0 && first < total_len {
            return Some(first);
        }
        None
    }
}

/// Incremental suffix automaton supporting arbitrary-slice suffix queries and
/// recency-biased continuation lookup for Dual-SAM (`prompt_sam` / `output_sam`).
struct DualSamAutomaton {
    states: Vec<DualSamState>,
    tokens: Vec<u32>,
    last: u32,
}

impl DualSamAutomaton {
    fn new() -> Self {
        let root = DualSamState {
            len: 0,
            link: u32::MAX,
            first_end: 0,
            prev_end: 0,
            last_end: 0,
            next: Vec::new(),
        };
        Self {
            states: vec![root],
            tokens: Vec::new(),
            last: 0,
        }
    }

    fn from_slice(tokens: &[u32]) -> Self {
        let mut sam = Self::new();
        sam.tokens.reserve(tokens.len());
        sam.states
            .reserve(tokens.len().saturating_mul(2).saturating_add(1));
        sam.extend_from_slice(tokens);
        sam
    }

    fn len(&self) -> usize {
        self.tokens.len()
    }

    fn heap_bytes(&self) -> usize {
        let per_state = std::mem::size_of::<DualSamState>();
        let edges: usize = self.states.iter().map(|s| s.next.capacity()).sum();
        self.states.capacity() * per_state
            + edges * std::mem::size_of::<(u32, u32)>()
            + self.tokens.capacity() * std::mem::size_of::<u32>()
    }

    fn new_state(
        &mut self,
        len: u32,
        link: u32,
        first_end: u32,
        prev_end: u32,
        last_end: u32,
        next: Vec<(u32, u32)>,
    ) -> u32 {
        self.states.push(DualSamState {
            len,
            link,
            first_end,
            prev_end,
            last_end,
            next,
        });
        (self.states.len() - 1) as u32
    }

    fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let pos = self.tokens.len() as u32;
        let cur = self.new_state(
            self.states[self.last as usize].len + 1,
            u32::MAX,
            pos,
            0,
            pos,
            Vec::new(),
        );

        let mut p = self.last;
        loop {
            if self.states[p as usize].get(token).is_some() {
                break;
            }
            self.states[p as usize].set(token, cur);
            match self.states[p as usize].link {
                u32::MAX => {
                    self.states[cur as usize].link = 0;
                    self.last = cur;
                    return;
                }
                link => p = link,
            }
        }

        let q = self.states[p as usize]
            .get(token)
            .expect("loop exits only on an existing transition");
        if self.states[p as usize].len + 1 == self.states[q as usize].len {
            self.states[cur as usize].link = q;
        } else {
            let clone = self.new_state(
                self.states[p as usize].len + 1,
                self.states[q as usize].link,
                self.states[q as usize].first_end,
                self.states[q as usize].prev_end,
                self.states[q as usize].last_end,
                self.states[q as usize].next.clone(),
            );
            while self.states[p as usize].get(token) == Some(q) {
                self.states[p as usize].set(token, clone);
                match self.states[p as usize].link {
                    u32::MAX => break,
                    link => p = link,
                }
            }
            self.states[q as usize].link = clone;
            self.states[cur as usize].link = clone;
        }
        self.last = cur;

        let mut anc = self.states[cur as usize].link;
        let mut hops = 0usize;
        while anc != 0 && anc != u32::MAX && hops < MAX_RECENCY_HOPS {
            self.states[anc as usize].record_recency(pos);
            anc = self.states[anc as usize].link;
            hops += 1;
        }
    }

    fn extend_from_slice(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// Longest suffix of `tail` (length `>= min_match`) with a continuation in
    /// `self.tokens`, returning `(match_len, end_exclusive)`.
    fn query_with_continuation(&self, tail: &[u32], min_match: usize) -> Option<(usize, usize)> {
        if self.tokens.is_empty() || tail.len() < min_match || min_match == 0 {
            return None;
        }
        let mut state = 0u32;
        let mut len = 0u32;
        for &tok in tail {
            loop {
                if let Some(next) = self.states[state as usize].get(tok) {
                    state = next;
                    len += 1;
                    break;
                }
                let link = self.states[state as usize].link;
                if link == u32::MAX {
                    state = 0;
                    len = 0;
                    break;
                }
                state = link;
                len = self.states[state as usize].len;
            }
        }

        let total_len = self.tokens.len();
        let mut cur_state = state;
        let mut cur_len = len as usize;
        while cur_state != 0 && cur_len >= min_match {
            if let Some(end) = self.states[cur_state as usize].best_continuation_end(total_len) {
                return Some((cur_len, end));
            }
            let link = self.states[cur_state as usize].link;
            if link == u32::MAX || link == 0 {
                break;
            }
            cur_state = link;
            cur_len = self.states[cur_state as usize].len as usize;
        }
        None
    }

    fn extract_continuation(
        &self,
        start: usize,
        max_drafts: usize,
        eos_tokens: &[u32],
    ) -> Vec<u32> {
        let end = start.saturating_add(max_drafts).min(self.tokens.len());
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for &tok in &self.tokens[start..end] {
            if eos_tokens.contains(&tok) {
                break;
            }
            out.push(tok);
        }
        out
    }
}

/// Per-sequence self-context index (legacy single-SAM + Dual-SAM `prompt_sam`/`output_sam`).
///
/// `Default` is an empty, unallocated index: a sequence that never drafts
/// from self-context or Dual-SAM carries no heap allocations.
#[derive(Default)]
pub struct SelfContextIndex {
    sam: Option<SuffixAutomaton>,
    /// Index into the sequence's token stream where the window starts.
    window_start: usize,
    /// How much of the token stream has been indexed.
    synced: usize,
    /// Fingerprint of the last [`TAIL_FINGERPRINT`] indexed tokens.
    tail_fp: u64,

    /// Dual-SAM prompt index: built once over prompt tokens (up to [`PROMPT_SAM_MAX_TOKENS`])
    /// and untouched by output rollbacks.
    prompt_sam: Option<DualSamAutomaton>,
    prompt_len_indexed: usize,
    prompt_fp: u64,

    /// Dual-SAM generated-output index: incrementally extended with rollback detection.
    output_sam: Option<DualSamAutomaton>,
    output_synced: usize,
    output_tail_fp: u64,

    /// Per-sequence adaptive misfire cooldown (skips Dual-SAM pre-empt while `> 0`).
    dual_sam_cooldown: u8,
    /// Whether the currently in-flight frame was pre-empted by Dual-SAM.
    last_dual_sam_used: bool,
    /// Original DFlash2 draft length when Dual-SAM Mode 2 extended the in-flight frame.
    last_dual_sam_chained_dflash_len: Option<usize>,
}

impl SelfContextIndex {
    /// Indexed window length, in tokens.
    pub fn indexed(&self) -> usize {
        self.sam.as_ref().map_or(0, SuffixAutomaton::len)
    }

    /// Prompt tokens indexed in Dual-SAM's `prompt_sam`.
    pub fn prompt_indexed(&self) -> usize {
        self.prompt_sam.as_ref().map_or(0, DualSamAutomaton::len)
    }

    /// Output tokens indexed in Dual-SAM's `output_sam`.
    pub fn output_indexed(&self) -> usize {
        self.output_sam.as_ref().map_or(0, DualSamAutomaton::len)
    }

    /// Remaining Dual-SAM misfire cooldown frames (`0` = ready to pre-empt).
    pub fn dual_sam_cooldown(&self) -> u8 {
        self.dual_sam_cooldown
    }

    /// Whether the current in-flight frame was pre-empted by Dual-SAM.
    pub fn last_dual_sam_used(&self) -> bool {
        self.last_dual_sam_used
    }

    /// Whether the current in-flight frame is either Dual-SAM pre-empted or chained.
    pub fn is_dual_sam_frame(&self) -> bool {
        self.last_dual_sam_used || self.last_dual_sam_chained_dflash_len.is_some()
    }

    /// Mark the next in-flight verify frame as Dual-SAM Mode 1 (pre-empted).
    pub fn mark_dual_sam_preempt(&mut self) {
        self.last_dual_sam_used = true;
        self.last_dual_sam_chained_dflash_len = None;
    }

    /// Mark the next in-flight verify frame as Dual-SAM Mode 2 (chained onto `dflash_len` drafts).
    pub fn mark_dual_sam_chained(&mut self, dflash_len: usize) {
        self.last_dual_sam_used = false;
        self.last_dual_sam_chained_dflash_len = Some(dflash_len);
    }

    /// Clear any in-flight Dual-SAM frame marker without mutating cooldown.
    pub fn clear_dual_sam_frame_marker(&mut self) {
        self.last_dual_sam_used = false;
        self.last_dual_sam_chained_dflash_len = None;
    }

    /// Settle the just-verified frame: update adaptive misfire cooldown and
    /// report whether DFlash gamma-downshift EMA should skip or clamp this frame.
    pub fn settle_dual_sam_frame(&mut self, accepted: usize) -> DualSamSettledFrame {
        if self.last_dual_sam_used {
            self.last_dual_sam_used = false;
            self.last_dual_sam_chained_dflash_len = None;
            DUAL_SAM_COUNTERS
                .preempt_accepted
                .fetch_add(accepted as u64, Ordering::Relaxed);
            if accepted < DUAL_SAM_MISFIRE_THRESHOLD {
                self.dual_sam_cooldown = DUAL_SAM_COOLDOWN_FRAMES;
            } else if accepted >= DUAL_SAM_RESET_THRESHOLD {
                self.dual_sam_cooldown = 0;
            }
            DualSamSettledFrame::Preempted
        } else if let Some(dflash_len) = self.last_dual_sam_chained_dflash_len.take() {
            self.dual_sam_cooldown = self.dual_sam_cooldown.saturating_sub(1);
            let sam_accepted = accepted.saturating_sub(dflash_len);
            DUAL_SAM_COUNTERS
                .chain_accepted
                .fetch_add(sam_accepted as u64, Ordering::Relaxed);
            DualSamSettledFrame::Chained { dflash_len }
        } else {
            self.dual_sam_cooldown = self.dual_sam_cooldown.saturating_sub(1);
            DualSamSettledFrame::None
        }
    }

    /// Approximate heap footprint, in bytes.
    pub fn heap_bytes(&self) -> usize {
        self.sam.as_ref().map_or(0, SuffixAutomaton::heap_bytes)
            + self
                .prompt_sam
                .as_ref()
                .map_or(0, DualSamAutomaton::heap_bytes)
            + self
                .output_sam
                .as_ref()
                .map_or(0, DualSamAutomaton::heap_bytes)
    }

    /// Release the index. Called when a sequence's history is no longer
    /// worth keeping; the next sync rebuilds from scratch.
    pub fn clear(&mut self) {
        self.sam = None;
        self.window_start = 0;
        self.synced = 0;
        self.tail_fp = 0;
        self.prompt_sam = None;
        self.prompt_len_indexed = 0;
        self.prompt_fp = 0;
        self.output_sam = None;
        self.output_synced = 0;
        self.output_tail_fp = 0;
        self.dual_sam_cooldown = 0;
        self.last_dual_sam_used = false;
        self.last_dual_sam_chained_dflash_len = None;
    }

    fn rebuild_output_sam(&mut self, output_slice: &[u32], max_tokens: usize) {
        DUAL_SAM_COUNTERS
            .output_rebuilds
            .fetch_add(1, Ordering::Relaxed);
        let start = output_slice.len().saturating_sub(max_tokens);
        self.output_sam = Some(DualSamAutomaton::from_slice(&output_slice[start..]));
        self.output_synced = output_slice.len();
        self.output_tail_fp = tail_fingerprint_at(output_slice, self.output_synced);
    }

    /// Synchronize Dual-SAM's separate `prompt_sam` and `output_sam` indices
    /// with the sequence's committed token stream (`tokens[..prompt_len]` is
    /// the prompt; `tokens[prompt_len..]` is generated output).
    ///
    /// `prompt_sam` is built once per prompt (capped at [`PROMPT_SAM_MAX_TOKENS`])
    /// and is never rebuilt by output rollbacks. `output_sam` appends
    /// incrementally and rebuilds cleanly on rollback or tail divergence.
    pub fn sync_dual_sam(&mut self, tokens: &[u32], prompt_len: usize) {
        let prompt_end = prompt_len.min(tokens.len());
        let prompt_slice = &tokens[..prompt_end];
        let p_fp = prompt_fingerprint(prompt_slice);
        if prompt_end > 0
            && (self.prompt_sam.is_none()
                || self.prompt_len_indexed != prompt_end
                || self.prompt_fp != p_fp)
        {
            let p_start = prompt_end.saturating_sub(PROMPT_SAM_MAX_TOKENS);
            self.prompt_sam = Some(DualSamAutomaton::from_slice(&prompt_slice[p_start..]));
            self.prompt_len_indexed = prompt_end;
            self.prompt_fp = p_fp;
        } else if prompt_end == 0 && self.prompt_sam.is_some() {
            self.prompt_sam = None;
            self.prompt_len_indexed = 0;
            self.prompt_fp = 0;
        }

        let output_slice = &tokens[prompt_end..];
        if output_slice.is_empty() {
            if self.output_sam.is_some() || self.output_synced > 0 {
                self.output_sam = None;
                self.output_synced = 0;
                self.output_tail_fp = 0;
            }
            return;
        }

        let cur_tail_fp = tail_fingerprint_at(output_slice, self.output_synced);
        let diverged =
            output_slice.len() < self.output_synced || cur_tail_fp != self.output_tail_fp;
        if self.output_sam.is_none() || diverged {
            self.rebuild_output_sam(output_slice, OUTPUT_SAM_MAX_TOKENS);
            return;
        }
        let appended = &output_slice[self.output_synced..];
        if !appended.is_empty() {
            self.output_sam
                .as_mut()
                .expect("checked above")
                .extend_from_slice(appended);
            self.output_synced = output_slice.len();
            self.output_tail_fp = tail_fingerprint_at(output_slice, self.output_synced);
            if self.output_indexed() > OUTPUT_SAM_MAX_TOKENS {
                self.rebuild_output_sam(output_slice, OUTPUT_SAM_MAX_TOKENS / 2);
            }
        }
    }

    /// Query both `output_sam` and `prompt_sam` for a continuation after `tail`
    /// of up to `max_drafts` tokens (clamped to [`DUAL_SAM_MAX_DRAFTS_HARD_CAP`]).
    ///
    /// Uses the configured `ATLAS_DUAL_SAM_MIN_OUTPUT_MATCH` and
    /// `ATLAS_DUAL_SAM_MIN_PROMPT_MATCH` thresholds.
    pub fn dual_sam_query(&self, tail: &[u32], max_drafts: usize) -> Option<Vec<u32>> {
        self.dual_sam_query_with_eos(tail, max_drafts, &[])
            .map(|(_, _, chain)| chain)
    }

    /// Query Dual-SAM using configured thresholds while stopping before any EOS token.
    pub fn dual_sam_query_with_eos(
        &self,
        tail: &[u32],
        max_drafts: usize,
        eos_tokens: &[u32],
    ) -> Option<(DualSamSource, usize, Vec<u32>)> {
        let cfg = dual_sam_config();
        self.dual_sam_query_with_thresholds(
            tail,
            max_drafts,
            cfg.min_output_match,
            cfg.min_prompt_match,
            eos_tokens,
        )
    }

    /// Query Dual-SAM with explicit match thresholds and EOS stop list.
    ///
    /// Prefers `output_sam` when `output_match >= min_output_match` and
    /// `output_match + 1 >= prompt_match`; otherwise selects `prompt_sam` when
    /// `prompt_match >= min_prompt_match`. Falls back to the secondary match if
    /// the primary continuation stops immediately at an EOS token.
    pub fn dual_sam_query_with_thresholds(
        &self,
        tail: &[u32],
        max_drafts: usize,
        min_output_match: usize,
        min_prompt_match: usize,
        eos_tokens: &[u32],
    ) -> Option<(DualSamSource, usize, Vec<u32>)> {
        let max_drafts = max_drafts.min(DUAL_SAM_MAX_DRAFTS_HARD_CAP);
        if max_drafts == 0 || tail.is_empty() {
            return None;
        }
        let out_hit = self
            .output_sam
            .as_ref()
            .and_then(|s| s.query_with_continuation(tail, min_output_match));
        let prompt_hit = self
            .prompt_sam
            .as_ref()
            .and_then(|s| s.query_with_continuation(tail, min_prompt_match));

        let output_match = out_hit.map_or(0, |(len, _)| len);
        let prompt_match = prompt_hit.map_or(0, |(len, _)| len);

        let prefer_output = output_match >= min_output_match && output_match + 1 >= prompt_match;
        let order = if prefer_output {
            [
                out_hit.map(|(m, e)| (DualSamSource::Output, m, e)),
                prompt_hit.map(|(m, e)| (DualSamSource::Prompt, m, e)),
            ]
        } else {
            [
                prompt_hit.map(|(m, e)| (DualSamSource::Prompt, m, e)),
                out_hit.map(|(m, e)| (DualSamSource::Output, m, e)),
            ]
        };

        for candidate in order.into_iter().flatten() {
            let (source, match_len, end_exclusive) = candidate;
            let sam = match source {
                DualSamSource::Output => self.output_sam.as_ref(),
                DualSamSource::Prompt => self.prompt_sam.as_ref(),
            };
            if let Some(sam) = sam {
                let chain = sam.extract_continuation(end_exclusive, max_drafts, eos_tokens);
                if !chain.is_empty() {
                    return Some((source, match_len, chain));
                }
            }
        }
        None
    }

    fn tail_of(&self, tokens: &[u32]) -> u64 {
        let end = self.synced.min(tokens.len());
        let start = end.saturating_sub(TAIL_FINGERPRINT);
        fingerprint(&tokens[start..end])
    }

    fn rebuild(&mut self, tokens: &[u32], max_tokens: usize) {
        COUNTERS.rebuilds.fetch_add(1, Ordering::Relaxed);
        let start = tokens.len().saturating_sub(max_tokens);
        let mut sam = SuffixAutomaton::new();
        sam.extend_from_slice(&tokens[start..]);
        self.sam = Some(sam);
        self.window_start = start;
        self.synced = tokens.len();
        self.tail_fp = self.tail_of(tokens);
    }

    /// Bring the index up to date with the sequence's committed tokens.
    ///
    /// Cheap in the common case (append the few tokens the last step
    /// committed) and correct in the uncommon ones: a shortened history or
    /// one that diverged from what was indexed forces a rebuild, and an
    /// overfull window is rebuilt over its recent half.
    pub fn sync(&mut self, tokens: &[u32]) {
        let cfg = config();
        let diverged = tokens.len() < self.synced || self.tail_of(tokens) != self.tail_fp;
        if self.sam.is_none() || diverged {
            self.rebuild(tokens, cfg.max_tokens);
            return;
        }
        let appended = &tokens[self.synced..];
        self.sam
            .as_mut()
            .expect("checked above")
            .extend_from_slice(appended);
        self.synced = tokens.len();
        self.tail_fp = self.tail_of(tokens);
        if self.indexed() > cfg.max_tokens {
            // Halve the window rather than dropping it: rebuilding once
            // per max_tokens/2 appended tokens keeps this amortized O(1),
            // and recent history is where the matches live anyway.
            self.rebuild(tokens, cfg.max_tokens / 2);
        }
    }

    /// The draft chain continuing `tokens ++ [next]`, or `None`.
    ///
    /// Declines unless the matched suffix reaches `min_match` (counting
    /// `next`) and the earlier occurrence has at least `num_drafts` tokens
    /// after it, so the chain fills the same verify width DFlash would.
    pub fn propose(&mut self, tokens: &[u32], next: u32, num_drafts: usize) -> Option<Vec<u32>> {
        let cfg = config();
        if num_drafts == 0 || tokens.len() < cfg.min_match {
            return None;
        }
        self.sync(tokens);
        let (match_len, end) = self.sam.as_ref()?.peek(next);
        if match_len < cfg.min_match {
            return None;
        }
        // `end` is a window offset; the chain is read from the sequence.
        let from = self.window_start + end;
        if from + num_drafts > tokens.len() {
            COUNTERS
                .declined_short_chain
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let engaged = COUNTERS.engaged.fetch_add(1, Ordering::Relaxed) + 1;
        if engaged == 1 {
            tracing::info!(
                match_len,
                indexed = self.indexed(),
                "self-context drafting engaged for the first time"
            );
        } else if engaged.is_multiple_of(LOG_EVERY) {
            let (engaged, accepted, rebuilds, declined) = stats();
            tracing::info!(
                engaged,
                accepted_tokens = accepted,
                dflash_steps_skipped = engaged,
                index_rebuilds = rebuilds,
                declined_short_chain = declined,
                accepted_per_engagement = accepted as f64 / engaged as f64,
                indexed = self.indexed(),
                index_kib = self.heap_bytes() / 1024,
                "self-context drafting progress"
            );
        }
        Some(tokens[from..from + num_drafts].to_vec())
    }

    /// The single next token the history predicts — the prompt-lookup
    /// query, answered from the same index so there is one implementation
    /// of longest-suffix matching rather than two.
    pub fn propose_one(&mut self, tokens: &[u32], min_match: usize) -> Option<u32> {
        if tokens.is_empty() {
            return None;
        }
        let (&last, head) = tokens.split_last()?;
        self.sync(head);
        let (match_len, end) = self.sam.as_ref()?.peek(last);
        let from = self.window_start + end;
        (match_len >= min_match && from < head.len()).then(|| head[from])
    }

    /// Predict after an emitted token that has not yet been fed to the target.
    ///
    /// Scheduler histories contain target *inputs*, while `last_token` is the
    /// newly committed output and is deliberately absent until the following
    /// decode. Building a proposal from `tokens` alone is therefore one token
    /// behind. This split form queries the same suffix automaton as
    /// [`Self::propose_one`] without cloning the full history just to append
    /// `next`.
    pub fn propose_one_after(
        &mut self,
        tokens: &[u32],
        next: u32,
        min_match: usize,
    ) -> Option<u32> {
        self.sync(tokens);
        let (match_len, end) = self.sam.as_ref()?.peek(next);
        let from = self.window_start + end;
        (match_len >= min_match && from < tokens.len()).then(|| tokens[from])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The config is process-wide and read once, so tests assert the
    /// defaults and the structure rather than re-reading the environment.
    #[test]
    fn defaults_are_the_documented_ones() {
        let d = SelfContextConfig::default();
        assert!(!d.enabled, "the tier must be inert unless asked for");
        assert_eq!(d.min_match, DEFAULT_MIN_MATCH);
        assert_eq!(d.max_tokens, 16384);
    }

    /// The gate exists to beat the drafter, not to beat nothing.
    #[test]
    fn the_gate_clears_the_drafters_expected_acceptance() {
        // p(1-p^k)/(1-p) at p=0.90, k=15.
        let drafter = 0.9 * (1.0 - 0.9f64.powi(15)) / (1.0 - 0.9);
        assert!(
            (7.0..7.3).contains(&drafter),
            "the break-even this gate was tuned against moved: {drafter}"
        );
        const {
            assert!(
                DEFAULT_MIN_MATCH >= 12,
                "below 12 the eval measured fewer accepted tokens than the drafter it pre-empts"
            )
        };
    }

    #[test]
    fn a_repeated_span_proposes_its_earlier_continuation() {
        let mut idx = SelfContextIndex::default();
        let gate = config().min_match;
        // A span long enough to clear the gate, then repeated up to the
        // token before the match completes.
        let base: Vec<u32> = (100..100 + (gate as u32 + 12)).collect();
        let mut tokens = base.clone();
        tokens.extend_from_slice(&base[..gate - 1]);
        let next = base[gate - 1];
        assert_eq!(
            idx.propose(&tokens, next, 4),
            Some(base[gate..gate + 4].to_vec()),
            "the chain must continue the earlier occurrence"
        );
    }

    #[test]
    fn novel_text_proposes_nothing() {
        let mut idx = SelfContextIndex::default();
        let tokens: Vec<u32> = (0..500).collect();
        assert_eq!(idx.propose(&tokens, 9999, 4), None);
    }

    #[test]
    fn a_chain_shorter_than_the_verify_width_is_declined() {
        let mut idx = SelfContextIndex::default();
        // The only occurrence sits at the very end, so nothing follows it.
        let gate = config().min_match;
        let base: Vec<u32> = (100..100 + (gate as u32 + 12)).collect();
        let mut tokens = base.clone();
        tokens.extend_from_slice(&base[..gate - 1]);
        // Ask for a wider chain than the history can supply after the match.
        assert_eq!(idx.propose(&tokens, base[gate - 1], 4096), None);
    }

    #[test]
    fn a_shortened_history_rebuilds_instead_of_indexing_a_ghost() {
        let mut idx = SelfContextIndex::default();
        let tokens: Vec<u32> = (0..200).map(|i| i % 50).collect();
        idx.sync(&tokens);
        assert_eq!(idx.indexed(), 200);

        // Watchdog rollback: history shrinks.
        idx.sync(&tokens[..120]);
        assert_eq!(
            idx.indexed(),
            120,
            "the index must follow the rollback down"
        );
    }

    #[test]
    fn a_rollback_that_regrew_is_detected_by_the_tail_fingerprint() {
        let mut idx = SelfContextIndex::default();
        let original: Vec<u32> = (0..300).map(|i| (i * 7) % 61).collect();
        idx.sync(&original);
        let synced_before = idx.synced;

        // Rolled back to 200 and regenerated DIFFERENT tokens past the old
        // length. Length alone cannot see this; the fingerprint must.
        let mut regrown = original[..200].to_vec();
        regrown.extend((0..150).map(|i| 1000 + i));
        assert!(
            regrown.len() > synced_before,
            "the regrowth passes the old length"
        );
        idx.sync(&regrown);
        assert_eq!(
            idx.indexed(),
            regrown.len(),
            "a diverged history must be reindexed, not appended to"
        );
    }

    #[test]
    fn the_window_stays_bounded_on_a_long_history() {
        let mut idx = SelfContextIndex::default();
        let cap = config().max_tokens;
        let tokens: Vec<u32> = (0..(cap + cap / 2) as u32).map(|i| i % 997).collect();
        idx.sync(&tokens);
        assert!(
            idx.indexed() <= cap,
            "indexed {} exceeds the {cap}-token window",
            idx.indexed()
        );
        // The window is anchored to the RECENT tail, which is what a
        // continuing generation matches against.
        assert_eq!(idx.window_start + idx.indexed(), tokens.len());
    }

    #[test]
    fn prompt_lookup_answers_from_the_same_index() {
        let mut idx = SelfContextIndex::default();
        // [1,2,3,4,5,1,2,3] — suffix [1,2,3] occurred, followed by 4.
        let tokens = vec![1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(idx.propose_one(&tokens, 2), Some(4));
        assert_eq!(idx.propose_one(&[1, 2, 3, 4, 5, 6, 7, 8], 2), None);
        assert_eq!(idx.propose_one(&[1, 2], 2), None);
        assert_eq!(
            idx.propose_one(&[10, 20, 30, 10, 20, 30, 10, 20], 2),
            Some(30)
        );
    }

    #[test]
    fn prompt_lookup_after_unfed_token_matches_appended_history() {
        let fed = vec![1, 2, 3, 4, 5, 1, 2];
        let mut split = SelfContextIndex::default();
        let mut appended = SelfContextIndex::default();
        let mut logical = fed.clone();
        logical.push(3);
        assert_eq!(split.propose_one_after(&fed, 3, 2), Some(4));
        assert_eq!(
            split.propose_one_after(&fed, 3, 2),
            appended.propose_one(&logical, 2)
        );
    }

    #[test]
    fn dual_sam_config_defaults_are_documented() {
        let d = DualSamConfig::default();
        assert!(
            !d.enabled,
            "Dual-SAM must be inert unless explicitly enabled"
        );
        assert_eq!(d.max_drafts, DEFAULT_DUAL_SAM_MAX_DRAFTS);
        assert_eq!(d.min_output_match, DEFAULT_DUAL_SAM_MIN_OUTPUT_MATCH);
        assert_eq!(d.min_prompt_match, DEFAULT_DUAL_SAM_MIN_PROMPT_MATCH);
        assert!(!d.chain);
    }

    #[test]
    fn dual_sam_prompt_vs_output_separation_and_priority() {
        let mut idx = SelfContextIndex::default();
        // Prompt contains shared 4-token anchor [10, 20, 30, 40] preceded by [5, 6]
        // (6-token match in prompt -> [501, 502, 503, 504, 505]).
        let prompt = vec![1, 2, 5, 6, 10, 20, 30, 40, 501, 502, 503, 504, 505, 99];
        // Output contains [10, 20, 30, 40] -> [601, 602, 603, 604, 605] (4-token match).
        let output = vec![70, 71, 10, 20, 30, 40, 601, 602, 603, 604, 605, 72];
        let mut tokens = prompt.clone();
        tokens.extend_from_slice(&output);

        idx.sync_dual_sam(&tokens, prompt.len());
        assert_eq!(idx.prompt_indexed(), prompt.len());
        assert_eq!(idx.output_indexed(), output.len());

        // Case 1: 4-token match in output vs 4-token match in prompt (4 + 1 >= 4) -> prefers output_sam.
        let hit_out = idx
            .dual_sam_query_with_thresholds(&[88, 10, 20, 30, 40], 5, 4, 5, &[])
            .expect("output_sam should match 4-token suffix");
        assert_eq!(hit_out.0, DualSamSource::Output);
        assert_eq!(hit_out.1, 4);
        assert_eq!(hit_out.2, vec![601, 602, 603, 604, 605]);

        // Case 2: 5-token match in prompt ([6, 10, 20, 30, 40]) vs 4-token match in output:
        // output_match + 1 == 5 >= prompt_match (5) -> output_sam still wins tie-break by +1.
        let hit_tie = idx
            .dual_sam_query_with_thresholds(&[6, 10, 20, 30, 40], 5, 4, 5, &[])
            .expect("output_sam wins 4+1 >= 5 tie");
        assert_eq!(hit_tie.0, DualSamSource::Output);
        assert_eq!(hit_tie.2, vec![601, 602, 603, 604, 605]);

        // Case 3: 6-token match in prompt ([5, 6, 10, 20, 30, 40]) vs 4-token match in output:
        // output_match + 1 == 5 < prompt_match (6) -> prompt_sam wins!
        let hit_prompt = idx
            .dual_sam_query_with_thresholds(&[5, 6, 10, 20, 30, 40], 5, 4, 5, &[])
            .expect("prompt_sam should win when strictly > output_match + 1");
        assert_eq!(hit_prompt.0, DualSamSource::Prompt);
        assert_eq!(hit_prompt.1, 6);
        assert_eq!(hit_prompt.2, vec![501, 502, 503, 504, 505]);
    }

    #[test]
    fn dual_sam_repeating_json_schema_drafts_15_tokens_and_prefers_recency() {
        let mut idx = SelfContextIndex::default();
        let prompt = vec![1, 2, 3, 4];
        // Older schema record followed by newer schema record with the same 4-token key prefix
        // [100, 101, 102, 103] and a 16-token continuation.
        let old_record: Vec<u32> = [100, 101, 102, 103].into_iter().chain(200..216).collect();
        let new_record: Vec<u32> = [100, 101, 102, 103].into_iter().chain(300..316).collect();
        let mut tokens = prompt.clone();
        tokens.extend_from_slice(&old_record);
        tokens.extend_from_slice(&new_record);
        // Partial third record up to the first 3 key tokens; proposal_token will be 103.
        tokens.extend_from_slice(&[100, 101, 102]);

        idx.sync_dual_sam(&tokens, prompt.len());
        let probe = vec![100, 101, 102, 103];
        let (source, match_len, chain) = idx
            .dual_sam_query_with_thresholds(&probe, 15, 4, 5, &[])
            .expect("repeating JSON schema must hit output_sam");
        assert_eq!(source, DualSamSource::Output);
        assert_eq!(match_len, 4);
        assert_eq!(chain.len(), 15, "must draft up to 15 tokens (K=16)");
        assert_eq!(
            chain,
            (300..315).collect::<Vec<u32>>(),
            "output_sam must prefer the more recent record"
        );
        assert_eq!(
            idx.dual_sam_query(&probe, 15),
            Some((300..315).collect::<Vec<u32>>()),
            "dual_sam_query convenience wrapper matches thresholded query"
        );

        // EOS token inside the continuation truncates cleanly before EOS.
        let (_, _, eos_clamped) = idx
            .dual_sam_query_with_thresholds(&probe, 15, 4, 5, &[304])
            .expect("prefix before EOS must still return");
        assert_eq!(eos_clamped, vec![300, 301, 302, 303]);
    }

    #[test]
    fn dual_sam_output_rollback_never_disturbs_prompt_sam() {
        let mut idx = SelfContextIndex::default();
        let prompt: Vec<u32> = (10..30).collect();
        let mut tokens = prompt.clone();
        tokens.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507]);

        idx.sync_dual_sam(&tokens, prompt.len());
        let prompt_fp_before = idx.prompt_fp;
        assert_eq!(idx.prompt_indexed(), prompt.len());
        assert_eq!(idx.output_indexed(), 8);

        // Rollback output to 3 tokens and regrow past old length with completely different tokens.
        tokens.truncate(prompt.len() + 3);
        idx.sync_dual_sam(&tokens, prompt.len());
        assert_eq!(idx.output_indexed(), 3);
        assert_eq!(idx.prompt_indexed(), prompt.len());
        assert_eq!(idx.prompt_fp, prompt_fp_before);

        tokens.extend_from_slice(&[800, 801, 802, 803, 804, 805, 806, 807, 808, 809]);
        idx.sync_dual_sam(&tokens, prompt.len());
        assert_eq!(idx.output_indexed(), 13);

        // Rolled-back ghost tokens [503, 504, 505, 506] must no longer match in output_sam.
        assert_eq!(
            idx.dual_sam_query_with_thresholds(&[503, 504, 505, 506], 4, 4, 5, &[]),
            None
        );

        // Prompt SAM remains completely intact and answers 5-token prompt quotes.
        let prompt_hit = idx
            .dual_sam_query_with_thresholds(&[12, 13, 14, 15, 16], 6, 4, 5, &[])
            .expect("prompt_sam must survive output rollback");
        assert_eq!(prompt_hit.0, DualSamSource::Prompt);
        assert_eq!(prompt_hit.2, vec![17, 18, 19, 20, 21, 22]);
    }

    #[test]
    fn dual_sam_adaptive_misfire_cooldown_lifecycle() {
        let mut idx = SelfContextIndex::default();
        assert_eq!(idx.dual_sam_cooldown(), 0);
        assert!(!idx.last_dual_sam_used());

        // Misfire (accepted = 2 < 3) arms a 4-frame cooldown.
        idx.mark_dual_sam_preempt();
        assert!(idx.last_dual_sam_used());
        assert_eq!(idx.settle_dual_sam_frame(2), DualSamSettledFrame::Preempted);
        assert!(!idx.last_dual_sam_used());
        assert_eq!(idx.dual_sam_cooldown(), 4);

        // Each non-SAM frame decrements cooldown down to 0.
        assert_eq!(idx.settle_dual_sam_frame(5), DualSamSettledFrame::None);
        assert_eq!(idx.dual_sam_cooldown(), 3);
        assert_eq!(idx.settle_dual_sam_frame(5), DualSamSettledFrame::None);
        assert_eq!(idx.dual_sam_cooldown(), 2);
        assert_eq!(idx.settle_dual_sam_frame(5), DualSamSettledFrame::None);
        assert_eq!(idx.dual_sam_cooldown(), 1);
        assert_eq!(idx.settle_dual_sam_frame(5), DualSamSettledFrame::None);
        assert_eq!(idx.dual_sam_cooldown(), 0);
        // Saturates at 0.
        assert_eq!(idx.settle_dual_sam_frame(5), DualSamSettledFrame::None);
        assert_eq!(idx.dual_sam_cooldown(), 0);

        // Strong hit (accepted >= 4) keeps/resets cooldown to 0.
        idx.dual_sam_cooldown = 3;
        idx.mark_dual_sam_preempt();
        assert_eq!(idx.settle_dual_sam_frame(4), DualSamSettledFrame::Preempted);
        assert_eq!(idx.dual_sam_cooldown(), 0);

        // Chained frame reports dflash_len and decrements cooldown.
        idx.dual_sam_cooldown = 2;
        idx.mark_dual_sam_chained(7);
        assert!(idx.is_dual_sam_frame());
        assert_eq!(
            idx.settle_dual_sam_frame(11),
            DualSamSettledFrame::Chained { dflash_len: 7 }
        );
        assert_eq!(idx.dual_sam_cooldown(), 1);
        assert!(!idx.is_dual_sam_frame());
    }

    #[test]
    fn dual_sam_chain_after_dflash2_tail_probing_extends_to_15() {
        let mut idx = SelfContextIndex::default();
        // 16K-style prompt containing a field-guide span [1000..1030].
        let mut prompt: Vec<u32> = (1..200).collect();
        prompt.extend(1000..1030);
        prompt.extend(200..300);

        let mut tokens = prompt.clone();
        // Committed output just entered a fresh paragraph (unrelated tail).
        tokens.extend_from_slice(&[900, 901, 902, 903, 904]);
        idx.sync_dual_sam(&tokens, prompt.len());

        // DFlash2 proposed 7 tokens whose suffix [1003, 1004, 1005, 1006, 1007] matches prompt_sam.
        let proposal_token = 905;
        let mut drafts = vec![906, 907, 1003, 1004, 1005, 1006, 1007];
        assert_eq!(drafts.len(), 7);

        let tail_start = tokens.len().saturating_sub(16);
        let mut probe = Vec::with_capacity(tokens.len() - tail_start + 1 + drafts.len());
        probe.extend_from_slice(&tokens[tail_start..]);
        probe.push(proposal_token);
        probe.extend_from_slice(&drafts);

        let remaining = 15usize.saturating_sub(drafts.len());
        assert_eq!(remaining, 8);
        let (source, match_len, extra) = idx
            .dual_sam_query_with_thresholds(&probe, remaining, 4, 5, &[])
            .expect("chain probe must match 5-token prompt suffix at end of DFlash2 drafts");
        assert_eq!(source, DualSamSource::Prompt);
        assert_eq!(match_len, 5);
        assert_eq!(extra, (1008..1016).collect::<Vec<u32>>());

        drafts.extend_from_slice(&extra);
        assert_eq!(drafts.len(), 15, "chained frame reaches full K=16 (1+15)");
    }
}
