// SPDX-License-Identifier: AGPL-3.0-only

//! Thinking-budget nudge (`FLUX_THINK_BUDGET_NUDGE`, default ON).
//!
//! When a turn's thinking reaches its budget, the scheduler used to force a
//! bare `</think>`. The model then often kept reasoning in the answer channel
//! (9.15.6 LCB arm G: 9 of 11 length-cut answers had no code). Now one
//! sentence telling the model to answer is forced into the think block first,
//! and the existing forced `</think>` follows it.
//!
//! Every injected token is a forced sample through the same seam as the
//! forced `</think>` and the repetition nudge ([`super::think_nudge`]): it is
//! committed through the ordinary per-token path, counted as a thinking token
//! and as an output token, so the KV/SSM state describes exactly the
//! committed tokens and `max_output_tokens` bounds the nudge. A nudge that
//! would not leave room for itself plus `</think>` is not started: the close
//! is the bare `</think>` as before.
//!
//! The in-fence deferral of the forced `</think>` ([`should_inject_think_end`])
//! gates the nudge too, so it never lands mid code statement.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use anyhow::{Result, bail};
use parking_lot::Mutex;

use crate::api::InferenceRequest;
use crate::tokenizer::ChatTokenizer;

use super::ActiveSeq;
use super::confidence::{compute_think_defer_hard_override, should_inject_think_end};

/// Qwen3's published thinking-budget wording. The Qwen3.8 chat template
/// carries no budget string, so this is the fallback text, verbatim.
/// The forced `</think>` follows this text; the model writes the answer.
pub const BUDGET_NUDGE_TEXT: &str = "\n\nConsidering the limited time by the user, I have to \
give the solution based on the thinking directly now.\n";

/// Default thinking-token cap when Muse Glimmer spontaneously opens `to=self`
/// on an `enable_thinking=false` + `tools_active=true` turn and the operator
/// did not configure `--thinking-off-budget` / `FLUX_THINKING_OFF_BUDGET`.
/// Keeps spontaneous reasoning tightly bounded so the tool-safe forced close
/// transitions promptly without burning `max_tokens`.
pub(super) const DEFAULT_MUSE_GLIMMER_THINKING_OFF_BUDGET: u32 = 128;

/// Process-wide installed budget-close strategy.
#[derive(Debug, Clone)]
enum InstalledBudgetClose {
    /// Standard single-token `</think>` model: nudge text forced before
    /// `ActiveSeq::think_end_token`.
    NudgeBeforeThinkEnd(Arc<[u32]>),
    /// Multi-token channel-closing model (Muse Glimmer 1.5):
    /// - `nudge_prefix`: optional `BUDGET_NUDGE_TEXT` prefix (enabled when
    ///   `FLUX_THINK_BUDGET_NUDGE` is on)
    /// - `user_close`: `<|eom|><|start|>assistant to=user<|message|>` (`!tools_active`)
    /// - `tool_open_close`: `<|eom|><|start|>assistant to` (`tools_active` Auto/Required)
    MultiTokenChannelClose {
        nudge_prefix: Option<Arc<[u32]>>,
        user_close: Arc<[u32]>,
        tool_open_close: Option<Arc<[u32]>>,
    },
}

/// Per-request channel-close target for multi-token channel models (Muse Glimmer).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ChannelClosePolicy {
    /// Default (`!tools_active`): `<|eom|><|start|>assistant to=user<|message|>`.
    #[default]
    User,
    /// `tools_active` (`auto` / `required` without a specific function):
    /// `<|eom|><|start|>assistant to` followed by a post-close header guard
    /// banning immediate `to=self` / `to=thought` re-entry.
    ToolOpen,
    /// `tools_active` with `ToolChoice::Specific { function }`: pre-tokenized
    /// `<|eom|><|start|>assistant to=<function><|message|>`.
    SpecificTool(Arc<[u32]>),
}

/// One-to-two-step post-close header guard preventing immediate reopening of
/// `to=self` / `to=thought` after a [`ChannelClosePolicy::ToolOpen`] close.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PostCloseHeaderGuard {
    #[default]
    Inactive,
    /// Just committed `<|eom|><|start|>assistant to`: ban `after_to` (`=self`).
    /// Transitions to [`Self::AfterEq`] on standalone `=`, else [`Self::Inactive`].
    AfterTo,
    /// Committed `<|eom|><|start|>assistant to=`: ban `after_eq` (`self`, `thought`),
    /// then transition to [`Self::Inactive`].
    AfterEq,
}

/// Per-sequence multi-token channel-close configuration and post-close header guard.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChannelCloseState {
    pub policy: ChannelClosePolicy,
    pub post_close_guard: PostCloseHeaderGuard,
}

/// Sidecar key linking an enqueued [`InferenceRequest`] to its per-request
/// Muse Glimmer channel-close policy without altering `InferenceRequest`'s layout.
///
/// Includes a content hash of `prompt_tokens` plus immutable per-request
/// parameters alongside buffer/Arc addresses so allocator address reuse after
/// a dropped request cannot alias unrelated requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RequestCloseKey {
    prompt_ptr: usize,
    prompt_len: usize,
    prompt_hash: u64,
    session_hash: u64,
    cache_salt: u64,
    max_tokens: usize,
    seed: Option<u64>,
    thinking_budget: Option<u32>,
    enable_thinking: bool,
    require_tool_call: bool,
    suppress_tool_call: bool,
    cancel_ptr: usize,
    ledger_ptr: usize,
}

fn hash_prompt_tokens_fnv1a(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in tokens {
        h ^= u64::from(tok);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn request_close_key(req: &InferenceRequest) -> RequestCloseKey {
    match req {
        InferenceRequest::Blocking {
            prompt_tokens,
            session_hash,
            cache_salt,
            max_tokens,
            seed,
            thinking_budget,
            enable_thinking,
            require_tool_call,
            suppress_tool_call,
            intervention_ledger,
            ..
        } => RequestCloseKey {
            prompt_ptr: prompt_tokens.as_ptr() as usize,
            prompt_len: prompt_tokens.len(),
            prompt_hash: hash_prompt_tokens_fnv1a(prompt_tokens),
            session_hash: *session_hash,
            cache_salt: *cache_salt,
            max_tokens: *max_tokens,
            seed: *seed,
            thinking_budget: *thinking_budget,
            enable_thinking: *enable_thinking,
            require_tool_call: *require_tool_call,
            suppress_tool_call: *suppress_tool_call,
            cancel_ptr: 0,
            ledger_ptr: intervention_ledger
                .as_ref()
                .map_or(0, |l| Arc::as_ptr(l) as usize),
        },
        InferenceRequest::Streaming {
            prompt_tokens,
            session_hash,
            cache_salt,
            max_tokens,
            seed,
            thinking_budget,
            enable_thinking,
            require_tool_call,
            suppress_tool_call,
            cancel_flag,
            intervention_ledger,
            ..
        } => RequestCloseKey {
            prompt_ptr: prompt_tokens.as_ptr() as usize,
            prompt_len: prompt_tokens.len(),
            prompt_hash: hash_prompt_tokens_fnv1a(prompt_tokens),
            session_hash: *session_hash,
            cache_salt: *cache_salt,
            max_tokens: *max_tokens,
            seed: *seed,
            thinking_budget: *thinking_budget,
            enable_thinking: *enable_thinking,
            require_tool_call: *require_tool_call,
            suppress_tool_call: *suppress_tool_call,
            cancel_ptr: Arc::as_ptr(cancel_flag) as usize,
            ledger_ptr: intervention_ledger
                .as_ref()
                .map_or(0, |l| Arc::as_ptr(l) as usize),
        },
    }
}

const REQUEST_CHANNEL_CLOSE_CAP: usize = 8_192;

fn request_channel_close_registry()
-> &'static Mutex<HashMap<RequestCloseKey, (ChannelClosePolicy, Instant)>> {
    static REGISTRY: OnceLock<Mutex<HashMap<RequestCloseKey, (ChannelClosePolicy, Instant)>>> =
        OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Resolve the Muse Glimmer forced channel-close policy for one HTTP request.
///
/// Returns `None` when the default [`ChannelClosePolicy::User`] applies
/// (`!tools_active`), avoiding any registry overhead on non-tool turns.
#[must_use]
pub(crate) fn resolve_muse_glimmer_close_policy(
    tokenizer: &ChatTokenizer,
    tools_active: bool,
    tool_choice: Option<&crate::tool_parser::ToolChoice>,
) -> Option<ChannelClosePolicy> {
    if !tools_active {
        return None;
    }
    if let Some(crate::tool_parser::ToolChoice::Specific { function }) = tool_choice {
        match crate::muse_glimmer::build_specific_tool_channel_close_tail(tokenizer, &function.name)
        {
            Ok(tail) => return Some(ChannelClosePolicy::SpecificTool(Arc::from(tail))),
            Err(err) => {
                tracing::warn!(
                    function = %function.name,
                    "Failed to build specific-tool channel-close tail ({err:#}); falling back to open tool header"
                );
            }
        }
    }
    Some(ChannelClosePolicy::ToolOpen)
}

/// Register a per-request [`ChannelClosePolicy`] before handing `req` to the
/// scheduler channel. Pair with [`discard_request_channel_close_key`] if
/// admission fails before the scheduler receives `req`.
pub(crate) fn register_request_channel_close(
    req: &InferenceRequest,
    policy: ChannelClosePolicy,
) -> RequestCloseKey {
    let key = request_close_key(req);
    let mut map = request_channel_close_registry().lock();
    if map.len() >= REQUEST_CHANNEL_CLOSE_CAP && !map.contains_key(&key) {
        let mut entries: Vec<(RequestCloseKey, Instant)> =
            map.iter().map(|(&k, &(_, ts))| (k, ts)).collect();
        entries.sort_unstable_by_key(|&(_, ts)| ts);
        for (stale_key, _) in entries.into_iter().take(map.len() / 2) {
            map.remove(&stale_key);
        }
    }
    map.insert(key, (policy, Instant::now()));
    key
}

/// Discard a previously registered policy key when request submission fails.
pub(crate) fn discard_request_channel_close_key(key: RequestCloseKey) {
    request_channel_close_registry().lock().remove(&key);
}

/// Discard any registered policy for a pruned pending request.
pub(super) fn discard_request_channel_close(req: &InferenceRequest) {
    let key = request_close_key(req);
    request_channel_close_registry().lock().remove(&key);
}

/// Consume the per-request [`ChannelCloseState`] when prefill starts.
pub(super) fn take_request_channel_close(req: &InferenceRequest) -> ChannelCloseState {
    let key = request_close_key(req);
    let policy = request_channel_close_registry()
        .lock()
        .remove(&key)
        .map(|(policy, _)| policy)
        .unwrap_or_default();
    ChannelCloseState {
        policy,
        post_close_guard: PostCloseHeaderGuard::Inactive,
    }
}

static INSTALLED_CLOSE: RwLock<Option<InstalledBudgetClose>> = RwLock::new(None);

fn extract_nudge_prefix(full: Option<Arc<[u32]>>, bare_close: &[u32]) -> Option<Arc<[u32]>> {
    let full = full?;
    if full.len() > bare_close.len() && full.ends_with(bare_close) {
        Some(Arc::from(&full[..full.len() - bare_close.len()]))
    } else if !full.is_empty() && full.as_ref() != bare_close {
        Some(full)
    } else {
        None
    }
}

/// `FLUX_THINK_BUDGET_NUDGE`: unset/empty/on = on, `0`/`off`/`false` = off.
pub fn parse_enabled(raw: Option<&str>) -> Result<bool> {
    match raw.map(str::trim) {
        None | Some("") | Some("on") | Some("1") | Some("true") => Ok(true),
        Some("off") | Some("0") | Some("false") => Ok(false),
        Some(other) => bail!("FLUX_THINK_BUDGET_NUDGE={other:?}: expected on|off"),
    }
}

/// Validate the tokenized nudge: non-empty, no structural ids.
pub fn validate_tokens(ids: Vec<u32>, forbidden: &[u32]) -> Result<Arc<[u32]>> {
    if ids.is_empty() {
        bail!("thinking-budget nudge tokenizes to nothing");
    }
    if let Some(bad) = ids.iter().find(|id| forbidden.contains(id)) {
        bail!("thinking-budget nudge contains structural token {bad}");
    }
    Ok(Arc::from(ids))
}

/// Install the process-wide nudge tokens on model load (`None` = off).
/// Overwrites any prior model's configuration cleanly across model swaps.
pub fn install(tokens: Option<Arc<[u32]>>) {
    let close = tokens.map(InstalledBudgetClose::NudgeBeforeThinkEnd);
    *INSTALLED_CLOSE.write().unwrap_or_else(|e| e.into_inner()) = close;
}

/// Install a multi-token self-closing channel transition sequence (e.g. Muse
/// Glimmer `<|eom|><|start|>assistant to=user<|message|>`), optionally preceded
/// by `BUDGET_NUDGE_TEXT` in `full`.
pub fn install_channel_close(full: Option<Arc<[u32]>>, bare_close: Arc<[u32]>) {
    let nudge_prefix = extract_nudge_prefix(full, &bare_close);
    install_channel_close_with_tool_open(nudge_prefix, bare_close, None);
}

/// Install a request-aware multi-token channel-close configuration for Muse
/// Glimmer, supplying both the `!tools_active` user-channel close tail
/// (`<|eom|><|start|>assistant to=user<|message|>`) and the `tools_active`
/// open-header close tail (`<|eom|><|start|>assistant to`), plus an optional
/// `BUDGET_NUDGE_TEXT` prefix.
pub fn install_channel_close_with_tool_open(
    nudge_prefix: Option<Arc<[u32]>>,
    user_close: Arc<[u32]>,
    tool_open_close: Option<Arc<[u32]>>,
) {
    *INSTALLED_CLOSE.write().unwrap_or_else(|e| e.into_inner()) =
        Some(InstalledBudgetClose::MultiTokenChannelClose {
            nudge_prefix,
            user_close,
            tool_open_close,
        });
}

#[cfg(not(test))]
fn installed_close() -> Option<InstalledBudgetClose> {
    INSTALLED_CLOSE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

// Tests never install the process-wide tokens (that would turn the nudge on
// for every other test); a test sets its own thread's tokens instead.
#[cfg(test)]
thread_local! {
    static TEST_CLOSE: std::cell::RefCell<Option<InstalledBudgetClose>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn installed_close() -> Option<InstalledBudgetClose> {
    TEST_CLOSE.with(|t| t.borrow().clone())
}

#[cfg(test)]
pub(super) fn set_test_tokens(tokens: Option<Arc<[u32]>>) {
    TEST_CLOSE.with(|t| *t.borrow_mut() = tokens.map(InstalledBudgetClose::NudgeBeforeThinkEnd));
}

#[cfg(test)]
pub(super) fn set_test_channel_close(full: Option<Arc<[u32]>>, bare_close: Arc<[u32]>) {
    let nudge_prefix = extract_nudge_prefix(full, &bare_close);
    set_test_channel_close_with_tool_open(nudge_prefix, bare_close, None);
}

#[cfg(test)]
pub(super) fn set_test_channel_close_with_tool_open(
    nudge_prefix: Option<Arc<[u32]>>,
    user_close: Arc<[u32]>,
    tool_open_close: Option<Arc<[u32]>>,
) {
    TEST_CLOSE.with(|t| {
        *t.borrow_mut() = Some(InstalledBudgetClose::MultiTokenChannelClose {
            nudge_prefix,
            user_close,
            tool_open_close,
        });
    });
}

/// One sequence's in-flight budget nudge (or multi-token channel close sequence).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetNudge {
    tokens: Arc<[u32]>,
    next: usize,
    closes_thinking: bool,
    arm_post_close_guard: bool,
}

impl BudgetNudge {
    /// Start a nudge if the response cap leaves room for every nudge token
    /// plus the forced `</think>`; `None` means a bare `</think>` close.
    pub fn plan(
        tokens: Option<Arc<[u32]>>,
        output_len: usize,
        max_output_tokens: usize,
    ) -> Option<Self> {
        let tokens = tokens?;
        let room = max_output_tokens.saturating_sub(output_len);
        (room > tokens.len()).then_some(Self {
            tokens,
            next: 0,
            closes_thinking: false,
            arm_post_close_guard: false,
        })
    }

    /// Start a self-closing multi-token sequence (e.g. Muse Glimmer nudge +
    /// `<|eom|><|start|>assistant to=user<|message|>`), falling back to
    /// `bare_close` when `full` is `None` or does not fit the remaining room.
    pub fn plan_closing(
        full: Option<Arc<[u32]>>,
        bare_close: Option<Arc<[u32]>>,
        output_len: usize,
        max_output_tokens: usize,
    ) -> Option<Self> {
        Self::plan_closing_with_guard(full, bare_close, output_len, max_output_tokens, false)
    }

    fn plan_closing_with_guard(
        full: Option<Arc<[u32]>>,
        bare_close: Option<Arc<[u32]>>,
        output_len: usize,
        max_output_tokens: usize,
        arm_post_close_guard: bool,
    ) -> Option<Self> {
        let room = max_output_tokens.saturating_sub(output_len);
        if let Some(tokens) = full
            && !tokens.is_empty()
            && room >= tokens.len()
        {
            return Some(Self {
                tokens,
                next: 0,
                closes_thinking: true,
                arm_post_close_guard,
            });
        }
        if let Some(tokens) = bare_close
            && !tokens.is_empty()
            && room >= tokens.len()
        {
            return Some(Self {
                tokens,
                next: 0,
                closes_thinking: true,
                arm_post_close_guard,
            });
        }
        None
    }

    /// Force a self-closing tail unconditionally (used after natural `<|eom|>`
    /// when a content grammar is active so the open-channel header always
    /// precedes grammar activation, bounded by `max_output_tokens`).
    fn force_closing(tokens: Arc<[u32]>) -> Self {
        Self {
            tokens,
            next: 0,
            closes_thinking: true,
            arm_post_close_guard: false,
        }
    }

    pub fn pending_token(&self) -> Option<u32> {
        self.tokens.get(self.next).copied()
    }

    /// Whether the final token of this sequence itself closes thinking (no
    /// trailing single-token `</think>` follows).
    #[must_use]
    pub fn closes_thinking(&self) -> bool {
        self.closes_thinking
    }

    /// Whether at least one token of this sequence has already been committed.
    #[must_use]
    pub fn is_mid_injection(&self) -> bool {
        self.next > 0
    }

    /// Whether committing `tok` completes a self-closing multi-token sequence.
    #[must_use]
    pub fn is_final_token(&self, tok: u32) -> bool {
        self.closes_thinking
            && self.next.saturating_add(1) == self.tokens.len()
            && self.pending_token() == Some(tok)
    }

    /// The state after `tok` was committed: advanced on the expected token,
    /// `None` once complete or when another token was committed mid-nudge
    /// (the close then falls back to the bare `</think>`). Before the first
    /// nudge token any other token leaves it waiting: the token that armed
    /// the close, and tokens while the close is deferred inside a fence.
    pub fn advanced(&self, tok: u32) -> Option<Self> {
        if self.pending_token() != Some(tok) {
            return (self.next == 0).then(|| self.clone());
        }
        let next = self.next + 1;
        (next < self.tokens.len()).then(|| Self {
            tokens: Arc::clone(&self.tokens),
            next,
            closes_thinking: self.closes_thinking,
            arm_post_close_guard: self.arm_post_close_guard,
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

// ── Scheduler hooks ──────────────────────────────────────────────────────────

fn plan_for_seq(a: &ActiveSeq, output_len: usize) -> Option<BudgetNudge> {
    match installed_close()? {
        InstalledBudgetClose::NudgeBeforeThinkEnd(tokens) => {
            BudgetNudge::plan(Some(tokens), output_len, a.max_output_tokens)
        }
        InstalledBudgetClose::MultiTokenChannelClose {
            nudge_prefix,
            user_close,
            tool_open_close,
        } => {
            let (bare_close, arm_guard) = match &a.channel_close.policy {
                ChannelClosePolicy::User => (user_close, false),
                ChannelClosePolicy::SpecificTool(tail) if !tail.is_empty() => {
                    (Arc::clone(tail), false)
                }
                ChannelClosePolicy::ToolOpen | ChannelClosePolicy::SpecificTool(_) => {
                    match tool_open_close {
                        Some(open) if !open.is_empty() => (open, true),
                        _ => (user_close, false),
                    }
                }
            };
            // Only prepend the English budget-nudge sentence when the client
            // requested thinking (`enable_thinking=true`). Spontaneous `to=self`
            // under `enable_thinking=false` closes bare to avoid wasting tokens
            // in a dropped reasoning channel.
            let full = if a.enable_thinking
                && let Some(prefix) = nudge_prefix
                && !prefix.is_empty()
            {
                let mut combined = Vec::with_capacity(prefix.len() + bare_close.len());
                combined.extend_from_slice(&prefix);
                combined.extend_from_slice(&bare_close);
                Some(Arc::from(combined))
            } else {
                None
            };
            BudgetNudge::plan_closing_with_guard(
                full,
                Some(bare_close),
                output_len,
                a.max_output_tokens,
                arm_guard,
            )
        }
    }
}

/// Post-`<|eom|>` open-channel tail (`<|start|>assistant to=user<|message|>`)
/// sliced from the installed multi-token channel-close sequence.
fn post_eom_open_channel_tail() -> Option<Arc<[u32]>> {
    let InstalledBudgetClose::MultiTokenChannelClose { user_close, .. } = installed_close()? else {
        return None;
    };
    if user_close.len() >= 2
        && user_close[0] == crate::muse_glimmer::EOM_ID
        && user_close.last() == Some(&crate::muse_glimmer::MESSAGE_ID)
    {
        Some(Arc::from(&user_close[1..]))
    } else {
        None
    }
}

/// Whether an installed multi-token channel-close tail provides a post-`<|eom|>`
/// `<|start|>...<|message|>` suffix for grammar-constrained turns.
#[must_use]
pub(super) fn has_post_eom_open_channel_tail() -> bool {
    post_eom_open_channel_tail().is_some()
}

/// Whether committing `<|eom|>` on `a` must keep `a.inside_thinking = true`
/// (grammar dormant) so `<|start|>assistant to=user<|message|>` can be forced
/// before XGrammar activates on the first token of the `to=user` body.
#[must_use]
pub(super) fn should_defer_eom_for_grammar(a: &ActiveSeq, tok: u32) -> bool {
    a.inside_thinking
        && a.think_end_token.is_none()
        && a.grammar_state.is_some()
        && tok == crate::muse_glimmer::EOM_ID
        && crate::muse_glimmer::serving()
        && post_eom_open_channel_tail().is_some()
}

/// Arm the post-`<|eom|>` open-channel tail (`<|start|>assistant to=user<|message|>`)
/// when a grammar-constrained Muse Glimmer sequence naturally emits `<|eom|>`
/// inside `to=self`.
///
/// Returns `true` when this call newly armed the tail on this step (so callers
/// must neither overwrite it with `arm_budget_close` nor advance `budget_nudge`
/// on the `<|eom|>` token itself).
pub(super) fn arm_post_eom_channel_open_if_needed(a: &mut ActiveSeq, tok: u32) -> bool {
    if !should_defer_eom_for_grammar(a, tok) {
        return false;
    }
    let nudge_consuming_eom = a.budget_nudge.as_ref().is_some_and(|n| {
        n.closes_thinking()
            && close_allowed(a)
            && n.pending_token() == Some(crate::muse_glimmer::EOM_ID)
            && n.tokens.last() == Some(&crate::muse_glimmer::MESSAGE_ID)
    });
    if nudge_consuming_eom {
        return false;
    }
    let Some(tail) = post_eom_open_channel_tail() else {
        return false;
    };
    a.force_end_thinking = true;
    a.in_code_fence = false;
    a.budget_nudge = Some(BudgetNudge::force_closing(tail));
    true
}

/// Every "thinking budget exhausted" site calls this: arms the forced close,
/// plans the nudge and writes the receipt. `unpushed` is 1 when the token
/// that exhausted the budget is not in `output_tokens` yet but will be (the
/// serial decode step arms before it pushes), else 0.
pub(super) fn arm_budget_close(a: &mut ActiveSeq, budget: u32, unpushed: usize) {
    a.force_end_thinking = true;
    let output_len = a.output_tokens.len() + unpushed;
    a.budget_nudge = plan_for_seq(a, output_len);
    let nudge = if a.budget_nudge.is_some() {
        "on"
    } else {
        "off"
    };
    crate::metrics::THINK_BUDGET_FORCED_CLOSE
        .with_label_values(&[nudge])
        .inc();
    tracing::info!(
        "THINK_BUDGET_FORCED_CLOSE session={:016x} thinking_tokens={} cap={} nudge={}",
        a.session_hash,
        a.thinking_tokens,
        budget,
        nudge,
    );
}

/// Ensure a multi-token channel-close model (where `a.think_end_token` is `None`,
/// e.g. Muse Glimmer 1.5) has its `budget_nudge` populated whenever
/// `a.force_end_thinking` was armed outside `arm_budget_close` (such as prefill
/// zero-budget, F2 confidence early-stop, or a thinking-loop watchdog).
pub(super) fn ensure_channel_close_armed(a: &mut ActiveSeq) {
    if a.inside_thinking
        && a.force_end_thinking
        && a.budget_nudge.is_none()
        && a.think_end_token.is_none()
        && matches!(
            installed_close(),
            Some(InstalledBudgetClose::MultiTokenChannelClose { .. })
        )
    {
        a.budget_nudge = plan_for_seq(a, a.output_tokens.len());
    }
}

/// Resolve the thinking-token cap for spontaneous Muse Glimmer `to=self` entry
/// when `enable_thinking == false` (e.g. `tools_active == true`).
#[must_use]
pub(super) fn resolve_muse_glimmer_spontaneous_think_budget(
    spontaneous_think_budget: u32,
    thinking_off_budget: Option<u32>,
    max_output_tokens: usize,
) -> u32 {
    if let Some(off_cap) = thinking_off_budget {
        return off_cap;
    }
    let base = if spontaneous_think_budget > 0 {
        spontaneous_think_budget.min(DEFAULT_MUSE_GLIMMER_THINKING_OFF_BUDGET)
    } else {
        DEFAULT_MUSE_GLIMMER_THINKING_OFF_BUDGET
    };
    let half_max = u32::try_from(max_output_tokens / 2).unwrap_or(u32::MAX);
    if half_max > 0 {
        base.min(half_max)
    } else {
        base
    }
}

/// Detect spontaneous Muse Glimmer `to=self<|message|>` / `to=thought<|message|>`
/// entry when `enable_thinking == false` (notably `tools_active == true`, where
/// the prompt ends at `<|start|>assistant`).
///
/// Enters `a.inside_thinking = true`, refunds the initial header tokens back to
/// `a.remaining`, credits `a.thinking_tokens` (reported as `reasoning_tokens`),
/// and installs a tight `thinking_budget` from `effective_thinking_off_budget()`
/// (or [`DEFAULT_MUSE_GLIMMER_THINKING_OFF_BUDGET`]) so rambling in `to=self`
/// triggers the tool-safe forced close.
///
/// Returns `true` when spontaneous channel thinking was entered on this token.
pub(super) fn maybe_enter_spontaneous_channel_thinking(
    a: &mut ActiveSeq,
    tok: u32,
    tok_already_pushed: bool,
) -> bool {
    if a.inside_thinking
        || a.enable_thinking
        || a.think_ended
        || a.think_end_token.is_some()
        || tok != crate::muse_glimmer::MESSAGE_ID
        || !crate::muse_glimmer::serving()
    {
        return false;
    }
    let prior = if tok_already_pushed {
        &a.output_tokens[..a.output_tokens.len().saturating_sub(1)]
    } else {
        &a.output_tokens[..]
    };
    if !crate::muse_glimmer::is_initial_thought_header(prior) {
        return false;
    }
    let header_len = prior.len();
    a.remaining = a
        .remaining
        .saturating_add(header_len)
        .min(a.max_output_tokens);
    a.content_started = false;
    a.content_tokens = 0;
    a.inside_thinking = true;
    a.think_skip_count = 0;
    a.post_think_gate_steps = 0;
    a.thinking_tokens = a
        .thinking_tokens
        .saturating_add(u32::try_from(header_len.saturating_add(1)).unwrap_or(u32::MAX));
    let cap = resolve_muse_glimmer_spontaneous_think_budget(
        a.spontaneous_think_budget,
        crate::api::chat::effective_thinking_off_budget(),
        a.max_output_tokens,
    );
    a.thinking_budget = Some(cap);
    tracing::debug!(
        session = format_args!("{:016x}", a.session_hash),
        header_tokens = header_len + 1,
        cap,
        "Spontaneous Muse Glimmer to=self detected under enable_thinking=false; tracking reasoning"
    );
    if a.thinking_tokens >= cap && !a.force_end_thinking {
        let unpushed = usize::from(!tok_already_pushed);
        arm_budget_close(a, cap, unpushed);
    }
    true
}

/// Single source of truth for whether committing `tok` closes `a.inside_thinking`:
///
/// 1. Standard single-token delimiter (`a.think_end_token == Some(tok)`),
/// 2. Final token of a self-closing multi-token `BudgetNudge` (Muse Glimmer `<|message|>` or ` to`),
/// 3. Natural Muse Glimmer `to=self` channel exit (`EOM_ID` when NOT mid-channel-close
///    and NOT deferred for an active content grammar),
/// 4. Muse Glimmer first channel header ending in `<|message|>` for a non-thought
///    channel (`to=user` / `to=commentary` / `to=<tool>`).
///
/// `tok_already_pushed` is `true` in `emit_token` (which pushes `tok` to
/// `a.output_tokens` before evaluating thinking transitions) and `false` in
/// serial decode / pre-commit verify boundary checks.
pub(super) fn token_closes_thinking(a: &ActiveSeq, tok: u32, tok_already_pushed: bool) -> bool {
    if !a.inside_thinking {
        return false;
    }
    if a.think_end_token == Some(tok) {
        return true;
    }
    if let Some(ref nudge) = a.budget_nudge
        && nudge.closes_thinking()
    {
        if nudge.is_final_token(tok) {
            return true;
        }
        // Mid-sequence `<|eom|>` inside `...<|eom|><|start|>assistant to...`
        // must NOT close thinking early; wait until the final token commits.
        // Only suppress when `close_allowed(a)` holds so a deferred close inside a code
        // fence cannot swallow a natural `<|eom|>`.
        if close_allowed(a) && (nudge.is_mid_injection() || nudge.pending_token() == Some(tok)) {
            return false;
        }
    }
    if a.think_end_token.is_none() && crate::muse_glimmer::serving() {
        if tok == crate::muse_glimmer::EOM_ID {
            return !should_defer_eom_for_grammar(a, tok);
        }
        if tok == crate::muse_glimmer::MESSAGE_ID {
            let prior = if tok_already_pushed {
                &a.output_tokens[..a.output_tokens.len().saturating_sub(1)]
            } else {
                &a.output_tokens[..]
            };
            if crate::muse_glimmer::is_initial_non_thought_header(prior) {
                return true;
            }
        }
    }
    false
}

/// Whether the forced close may fire at this position (the boundary gate
/// shared by the nudge and the forced `</think>`).
pub(super) fn close_allowed(a: &ActiveSeq) -> bool {
    let defer_hard_override = compute_think_defer_hard_override(
        a.thinking_tokens,
        a.thinking_budget,
        a.output_tokens.len(),
        a.max_output_tokens,
    );
    a.inside_thinking
        && should_inject_think_end(a.force_end_thinking, a.in_code_fence, defer_hard_override)
}

/// The nudge token this position must commit, if one is being injected.
pub(super) fn forced_token(a: &ActiveSeq) -> Option<u32> {
    a.budget_nudge
        .as_ref()
        .filter(|_| close_allowed(a))
        .and_then(BudgetNudge::pending_token)
}

/// Up to `max_len` known forced tokens queued for this sequence (`budget_nudge`
/// remainder followed by `</think>`) when `close_allowed(a)` is active.
pub(super) fn remaining_forced_drafts(a: &ActiveSeq, max_len: usize) -> Vec<u32> {
    if max_len == 0
        || !close_allowed(a)
        || a.pending_tree_payload.is_some()
        || a.pending_dflash_sampled_proposal.is_some()
    {
        return Vec::new();
    }
    let closes_thinking = a
        .budget_nudge
        .as_ref()
        .is_some_and(BudgetNudge::closes_thinking);
    let mut out = Vec::with_capacity(max_len);
    if let Some(ref nudge) = a.budget_nudge {
        for &tok in nudge.tokens.get(nudge.next..).unwrap_or(&[]) {
            if out.len() >= max_len {
                break;
            }
            out.push(tok);
        }
    }
    if !closes_thinking
        && out.len() < max_len
        && let Some(end) = a.think_end_token
    {
        out.push(end);
    }
    out
}

/// Return a full `num_drafts` forced chain when the queued budget nudge (+ `</think>`)
/// covers the entire draft window, letting callers skip the drafter forward pass while
/// keeping cohort width uniform.
pub(super) fn full_forced_draft_chain(a: &ActiveSeq, num_drafts: usize) -> Option<Vec<u32>> {
    if num_drafts == 0 {
        return None;
    }
    let chain = remaining_forced_drafts(a, num_drafts);
    (chain.len() == num_drafts).then_some(chain)
}

/// Overwrite the leading positions of a freshly proposed flat draft chain with
/// any queued budget-nudge tokens (+ `</think>`) so speculative verification
/// accepts them in a single batched verify step without ejecting the cohort.
pub(super) fn splice_forced_drafts(a: &ActiveSeq, drafts: &mut [u32]) {
    if drafts.is_empty() {
        return;
    }
    let forced = remaining_forced_drafts(a, drafts.len());
    if !forced.is_empty() {
        drafts[..forced.len()].copy_from_slice(&forced);
    }
}

/// Call once per committed thinking-content token when `close_allowed(a)` is
/// active (and not on the step that just armed the budget close).
pub(super) fn on_thinking_token(a: &mut ActiveSeq, tok: u32) {
    if !close_allowed(a) {
        return;
    }
    a.budget_nudge = a.budget_nudge.as_ref().and_then(|n| n.advanced(tok));
}

/// Call when the think block closes (or is abandoned) without an open-header guard.
pub(super) fn on_think_closed(a: &mut ActiveSeq) {
    a.budget_nudge = None;
}

/// Call when committing `tok` closes `a.inside_thinking`. Arms the post-close
/// `to=self` / `to=thought` header guard when `tok` completed a
/// [`ChannelClosePolicy::ToolOpen`] forced close.
pub(super) fn on_think_closed_by(a: &mut ActiveSeq, tok: u32) {
    let arm_guard = a
        .budget_nudge
        .as_ref()
        .is_some_and(|n| n.arm_post_close_guard && n.is_final_token(tok));
    a.budget_nudge = None;
    if arm_guard {
        a.channel_close.post_close_guard = PostCloseHeaderGuard::AfterTo;
    }
}

/// Whether `a` has an active post-close header ban (blocking `to=self` /
/// `to=thought` re-entry immediately after a tool-open forced close).
#[inline]
#[must_use]
pub(super) fn has_post_close_ban(a: &ActiveSeq) -> bool {
    !a.inside_thinking
        && a.channel_close.post_close_guard != PostCloseHeaderGuard::Inactive
        && crate::muse_glimmer::serving()
}

/// Token IDs that must be masked to `-inf` on the current post-close header
/// step (empty whenever the guard is inactive).
#[must_use]
pub(super) fn post_close_banned_tokens(a: &ActiveSeq) -> Vec<u32> {
    if !has_post_close_ban(a) {
        return Vec::new();
    }
    let ban = crate::muse_glimmer::post_close_thought_ban();
    match a.channel_close.post_close_guard {
        PostCloseHeaderGuard::Inactive => Vec::new(),
        PostCloseHeaderGuard::AfterTo => ban.after_to,
        PostCloseHeaderGuard::AfterEq => ban.after_eq,
    }
}

/// Advance (or clear) the post-close header guard after one non-thinking token
/// commits.
pub(super) fn on_post_close_content_token(a: &mut ActiveSeq, tok: u32) {
    match a.channel_close.post_close_guard {
        PostCloseHeaderGuard::Inactive => {}
        PostCloseHeaderGuard::AfterTo => {
            let ban = crate::muse_glimmer::post_close_thought_ban();
            if ban.eq_token == Some(tok) && !ban.after_eq.is_empty() {
                a.channel_close.post_close_guard = PostCloseHeaderGuard::AfterEq;
            } else {
                a.channel_close.post_close_guard = PostCloseHeaderGuard::Inactive;
            }
        }
        PostCloseHeaderGuard::AfterEq => {
            a.channel_close.post_close_guard = PostCloseHeaderGuard::Inactive;
        }
    }
}

#[cfg(test)]
#[path = "think_budget_nudge_tests.rs"]
mod think_budget_nudge_tests;

#[cfg(test)]
mod runway_override_tests {
    use super::*;

    #[test]
    fn close_allowed_and_forced_token_fire_mid_fence_when_answer_runway_exhausted() {
        const MAX_OUTPUT: usize = 4_096;
        const BUDGET: u32 = 3_072; // 3x = 9,216 >> MAX_OUTPUT
        let runway = crate::scheduler::confidence::min_answer_runway(MAX_OUTPUT);
        assert_eq!(runway, 409);
        let cutoff = MAX_OUTPUT - runway;

        let mut a = crate::scheduler::test_fixtures::active_seq(
            crate::scheduler::ResponseSink::Blocking(None),
            0,
        );
        a.inside_thinking = true;
        a.enable_thinking = true;
        a.think_ended = false;
        a.think_end_token = Some(60);
        a.max_output_tokens = MAX_OUTPUT;
        a.remaining = MAX_OUTPUT;
        a.thinking_budget = Some(BUDGET);
        a.force_end_thinking = true;
        a.in_code_fence = true;
        a.thinking_tokens = (cutoff - 1) as u32;
        a.output_tokens = vec![40; cutoff - 1];
        a.budget_nudge = BudgetNudge::plan(Some(Arc::from(vec![49u32, 50, 51])), 3_072, MAX_OUTPUT);

        assert!(
            !close_allowed(&a),
            "still deferred inside code fence 1 token before answer runway"
        );
        assert_eq!(forced_token(&a), None);

        a.output_tokens.push(40);
        a.thinking_tokens += 1;
        assert!(
            close_allowed(&a),
            "answer-runway exhaustion must override in-fence deferral via SSOT"
        );
        assert_eq!(forced_token(&a), Some(49));
    }
}
