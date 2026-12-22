// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer 1.5 multi-channel output router and ATEM XML tool-call parser.
//!
//! Muse Glimmer 1.5 emits one or more `<|eom|>`-separated channel messages
//! ending in `<|eot|>` (or `<|end_of_text|>`):
//!
//! - `to=self<|message|>{reasoning}<|eom|>` — private chain-of-thought
//! - `<|start|>assistant to=commentary<|message|>{update}<|eom|>` — user-visible
//!   intermediate updates (typically preceding tool calls)
//! - `<|start|>assistant to=<fn_name><|message|><atem:function_calls>...</atem:function_calls>`
//!   — single tool call per message (parallel calls are consecutive messages)
//! - `<|start|>assistant to=user<|message|>{answer}<|eot|>` — final answer
//!
//! Because `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, and `<|end_of_text|>`
//! are special tokens in `o200k`, both blocking and streaming paths MUST decode
//! via `decode_with_special` and feed this router rather than stripping special
//! tokens beforehand.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use crate::tokenizer::ChatTokenizer;
use crate::tool_parser::{FunctionCall, ToolCall, ToolDefinition, next_tool_call_id};

/// Start of role+channel header (`200022`).
pub const START_TOK: &str = "<|start|>";
/// Header-to-body separator (`200023`).
pub const MESSAGE_TOK: &str = "<|message|>";
/// End of channel message; assistant turn continues (`200007`).
pub const EOM_TOK: &str = "<|eom|>";
/// End of assistant turn / EOS (`200008`).
pub const EOT_TOK: &str = "<|eot|>";
/// End of text / EOS (`200001`).
pub const END_OF_TEXT_TOK: &str = "<|end_of_text|>";

/// Token ID for `<|end_of_text|>`.
pub const END_OF_TEXT_ID: u32 = 200_001;
/// Token ID for `<|eom|>`.
pub const EOM_ID: u32 = 200_007;
/// Token ID for `<|eot|>`.
pub const EOT_ID: u32 = 200_008;
/// Token ID for `<|start|>`.
pub const START_ID: u32 = 200_022;
/// Token ID for `<|message|>`.
pub const MESSAGE_ID: u32 = 200_023;

/// Whether the currently served model is Muse Glimmer 1.5 (`model_type = "muse_glimmer"`).
static SERVING: AtomicBool = AtomicBool::new(false);

/// Tokenized channel headers identifying a thinking turn (`" to=self"`, `"to=self"`,
/// `" to=thought"`, `"to=thought"`), populated from the active checkpoint tokenizer
/// at model load. Empty when not configured (e.g. unit tests without a tokenizer).
static THOUGHT_HEADER_PREFIXES: RwLock<Vec<Vec<u32>>> = RwLock::new(Vec::new());

/// Token IDs that would reopen a thinking channel (`to=self` / `to=thought`)
/// immediately after a tool-safe forced close ending in `<|eom|><|start|>assistant to`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PostCloseThoughtBan {
    /// Tokens directly starting `=self` / `=thought` after `"assistant to"` (e.g. `=self`).
    pub after_to: Vec<u32>,
    /// Standalone `"="` token (valid for `to=commentary` / `to=<tool>`, so NOT banned itself).
    pub eq_token: Option<u32>,
    /// Tokens that complete `=self` / `=thought` immediately after `eq_token` (e.g. `self`, `thought`).
    pub after_eq: Vec<u32>,
}

static POST_CLOSE_THOUGHT_BAN: RwLock<PostCloseThoughtBan> = RwLock::new(PostCloseThoughtBan {
    after_to: Vec::new(),
    eq_token: None,
    after_eq: Vec::new(),
});

#[cfg(test)]
thread_local! {
    static TEST_SERVING_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_THOUGHT_HEADERS_OVERRIDE: std::cell::RefCell<Option<Vec<Vec<u32>>>> =
        const { std::cell::RefCell::new(None) };
    static TEST_POST_CLOSE_BAN_OVERRIDE: std::cell::RefCell<Option<PostCloseThoughtBan>> =
        const { std::cell::RefCell::new(None) };
}

/// Set on every model load so a swap away from Muse Glimmer disables its
/// channel-aware thinking close hooks.
pub fn set_serving(on: bool) {
    SERVING.store(on, Ordering::Relaxed);
}

/// Whether the loaded model is Muse Glimmer 1.5 (see [`set_serving`]).
#[must_use]
pub fn serving() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SERVING_OVERRIDE.with(std::cell::Cell::get) {
        return on;
    }
    SERVING.load(Ordering::Relaxed)
}

/// Compute the post-close thinking-header ban table from `tokenizer` so a
/// tool-safe forced close (`<|eom|><|start|>assistant to`) can block immediate
/// `to=self` / `to=thought` re-entry without disturbing natural BPE merges for
/// `to=user`, `to=commentary`, or `to=<fn>`.
#[must_use]
pub fn compute_post_close_thought_ban(tokenizer: &ChatTokenizer) -> PostCloseThoughtBan {
    let mut ban = PostCloseThoughtBan::default();
    let Ok(base_ids) = tokenizer.encode("assistant to") else {
        return ban;
    };
    if base_ids.is_empty() {
        return ban;
    }
    if let Ok(eq_ids) = tokenizer.encode("assistant to=")
        && eq_ids.starts_with(&base_ids)
        && eq_ids.len() == base_ids.len() + 1
    {
        ban.eq_token = Some(eq_ids[base_ids.len()]);
    }
    for channel in ["self", "thought"] {
        if let Ok(full_ids) = tokenizer.encode(&format!("assistant to={channel}"))
            && full_ids.starts_with(&base_ids)
        {
            let tail = &full_ids[base_ids.len()..];
            if tail.len() == 1 {
                if !ban.after_to.contains(&tail[0]) {
                    ban.after_to.push(tail[0]);
                }
            } else if ban.eq_token.is_some()
                && tail.first() == ban.eq_token.as_ref()
                && tail.len() == 2
                && !ban.after_eq.contains(&tail[1])
            {
                ban.after_eq.push(tail[1]);
            }
        }
        if let Ok(standalone) = tokenizer.encode(channel)
            && standalone.len() == 1
            && !ban.after_eq.contains(&standalone[0])
        {
            ban.after_eq.push(standalone[0]);
        }
    }
    ban
}

/// Record the active tokenizer's encodings of Muse Glimmer thinking channel
/// headers (`" to=self"`, `"to=self"`, `" to=thought"`, `"to=thought"`) and
/// post-close re-entry ban tokens so the scheduler can detect direct non-thought
/// opens, spontaneous `to=self` entries, and block thinking re-entry after a
/// tool-safe forced close.
pub fn configure_thinking_headers(tokenizer: &ChatTokenizer) {
    let mut prefixes = Vec::new();
    for candidate in [" to=self", "to=self", " to=thought", "to=thought"] {
        if let Ok(ids) = tokenizer.encode(candidate)
            && !ids.is_empty()
            && !prefixes.contains(&ids)
        {
            prefixes.push(ids);
        }
    }
    let ban = compute_post_close_thought_ban(tokenizer);
    *THOUGHT_HEADER_PREFIXES
        .write()
        .unwrap_or_else(|e| e.into_inner()) = prefixes;
    *POST_CLOSE_THOUGHT_BAN
        .write()
        .unwrap_or_else(|e| e.into_inner()) = ban;
}

/// Clear stored thinking-channel header prefixes and post-close ban table
/// (called when swapping away from Muse Glimmer).
pub fn clear_thinking_headers() {
    THOUGHT_HEADER_PREFIXES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    *POST_CLOSE_THOUGHT_BAN
        .write()
        .unwrap_or_else(|e| e.into_inner()) = PostCloseThoughtBan::default();
}

/// Return the active post-close thinking-header ban tokens for Muse Glimmer.
#[must_use]
pub fn post_close_thought_ban() -> PostCloseThoughtBan {
    #[cfg(test)]
    if let Some(ban) = TEST_POST_CLOSE_BAN_OVERRIDE.with(|cell| cell.borrow().clone()) {
        return ban;
    }
    POST_CLOSE_THOUGHT_BAN
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Returns `true` when `prior_tokens` (the tokens generated BEFORE a `<|message|>`
/// delimiter) is the turn's first channel header and matches one of the configured
/// `to=self` / `to=thought` thinking headers.
#[must_use]
pub fn is_initial_thought_header(prior_tokens: &[u32]) -> bool {
    if prior_tokens.is_empty()
        || prior_tokens.len() > 16
        || prior_tokens.contains(&MESSAGE_ID)
        || prior_tokens.contains(&EOM_ID)
        || prior_tokens.contains(&START_ID)
    {
        return false;
    }
    #[cfg(test)]
    if let Some(found) = TEST_THOUGHT_HEADERS_OVERRIDE.with(|cell| {
        cell.borrow().as_ref().map(|prefixes| {
            !prefixes.is_empty() && prefixes.iter().any(|p| p.as_slice() == prior_tokens)
        })
    }) {
        return found;
    }
    let prefixes = THOUGHT_HEADER_PREFIXES
        .read()
        .unwrap_or_else(|e| e.into_inner());
    !prefixes.is_empty() && prefixes.iter().any(|p| p.as_slice() == prior_tokens)
}

/// Returns `true` when `prior_tokens` (the tokens generated BEFORE a `<|message|>`
/// delimiter) is the turn's first channel header and does NOT match any
/// configured `to=self` / `to=thought` header (e.g. `to=user` or `to=<tool>`).
///
/// Returns `false` if headers were not configured (unit tests without a real
/// tokenizer), if `prior_tokens` is empty (prompt already ended at `to=self<|message|>`),
/// or if a prior `<|message|>` / `<|eom|>` already occurred.
#[must_use]
pub fn is_initial_non_thought_header(prior_tokens: &[u32]) -> bool {
    if prior_tokens.is_empty()
        || prior_tokens.len() > 16
        || prior_tokens.contains(&MESSAGE_ID)
        || prior_tokens.contains(&EOM_ID)
    {
        return false;
    }
    #[cfg(test)]
    if let Some(found) = TEST_THOUGHT_HEADERS_OVERRIDE.with(|cell| {
        cell.borrow().as_ref().map(|prefixes| {
            !prefixes.is_empty() && !prefixes.iter().any(|p| p.as_slice() == prior_tokens)
        })
    }) {
        return found;
    }
    let prefixes = THOUGHT_HEADER_PREFIXES
        .read()
        .unwrap_or_else(|e| e.into_inner());
    !prefixes.is_empty() && !prefixes.iter().any(|p| p.as_slice() == prior_tokens)
}

/// Target channel for a forced Muse Glimmer thinking close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelCloseTarget<'a> {
    /// No active tools: `<|eom|><|start|>assistant to=user<|message|>`.
    User,
    /// Tools active (`auto` / `required`): `<|eom|><|start|>assistant to`
    /// so the next token merges naturally as `=<fn>` or `=user` (with
    /// `to=self` / `to=thought` blocked on the immediately following header step).
    OpenToolOrUser,
    /// Explicit `tool_choice` for a specific function:
    /// `<|eom|><|start|>assistant to=<function><|message|>`.
    SpecificTool(&'a str),
}

fn validate_channel_header_ids(label: &str, header_ids: &[u32]) -> anyhow::Result<()> {
    if header_ids.is_empty() {
        anyhow::bail!("Muse Glimmer channel close header '{label}' tokenized to empty");
    }
    if let Some(&bad) = header_ids
        .iter()
        .find(|&&id| matches!(id, END_OF_TEXT_ID | EOT_ID | EOM_ID | START_ID | MESSAGE_ID))
    {
        anyhow::bail!("Muse Glimmer channel close header '{label}' contains control token {bad}");
    }
    Ok(())
}

/// Build Muse Glimmer's multi-token channel-close tail:
/// `<|eom|><|start|>assistant to=user<|message|>`.
///
/// # Errors
///
/// Returns an error if `"assistant to=user"` fails to tokenize, tokenizes to
/// empty, or contains a control/EOS token ID.
pub fn build_channel_close_tail(tokenizer: &ChatTokenizer) -> anyhow::Result<Vec<u32>> {
    build_channel_close_tail_for(tokenizer, ChannelCloseTarget::User)
}

/// Build Muse Glimmer's tool-safe open channel-close tail:
/// `<|eom|><|start|>assistant to`.
///
/// Stops before `=` because `o200k` merges `=` with common recipient prefixes
/// (`=user`, `=get`, `=B`, `=list`, `=find`), keeping the next sampled header
/// token on its native BPE boundary.
///
/// # Errors
///
/// Returns an error if `"assistant to"` fails to tokenize, tokenizes to empty,
/// or contains a control/EOS token ID.
pub fn build_tool_open_channel_close_tail(tokenizer: &ChatTokenizer) -> anyhow::Result<Vec<u32>> {
    build_channel_close_tail_for(tokenizer, ChannelCloseTarget::OpenToolOrUser)
}

/// Build Muse Glimmer's specific-tool channel-close tail:
/// `<|eom|><|start|>assistant to=<function_name><|message|>`.
///
/// # Errors
///
/// Returns an error if `function_name` is empty, contains whitespace or special
/// token delimiters, or fails header tokenization validation.
pub fn build_specific_tool_channel_close_tail(
    tokenizer: &ChatTokenizer,
    function_name: &str,
) -> anyhow::Result<Vec<u32>> {
    build_channel_close_tail_for(tokenizer, ChannelCloseTarget::SpecificTool(function_name))
}

/// Build Muse Glimmer's multi-token channel-close tail for the requested
/// [`ChannelCloseTarget`].
///
/// # Errors
///
/// Returns an error if the target function name is invalid or if the header
/// fails tokenization validation.
pub fn build_channel_close_tail_for(
    tokenizer: &ChatTokenizer,
    target: ChannelCloseTarget<'_>,
) -> anyhow::Result<Vec<u32>> {
    let (header_text, append_message_tok) = match target {
        ChannelCloseTarget::User => ("assistant to=user".to_string(), true),
        ChannelCloseTarget::OpenToolOrUser => ("assistant to".to_string(), false),
        ChannelCloseTarget::SpecificTool(name) => {
            if name.is_empty()
                || name.chars().any(char::is_whitespace)
                || name.contains("<|")
                || name.contains("|>")
            {
                anyhow::bail!("invalid Muse Glimmer specific tool channel name {name:?}");
            }
            (format!("assistant to={name}"), true)
        }
    };
    let header_ids = tokenizer.encode(&header_text)?;
    validate_channel_header_ids(&header_text, &header_ids)?;
    let extra = 2 + usize::from(append_message_tok);
    let mut seq = Vec::with_capacity(header_ids.len() + extra);
    seq.push(EOM_ID);
    seq.push(START_ID);
    seq.extend_from_slice(&header_ids);
    if append_message_tok {
        seq.push(MESSAGE_ID);
    }
    Ok(seq)
}

/// Thread-local RAII guard overriding [`serving`], optional thought-header
/// prefixes, and optional post-close ban tokens inside unit tests without
/// racing parallel tests on other threads.
#[cfg(test)]
pub(crate) struct TestServingGuard {
    prev_serving: Option<bool>,
    prev_headers: Option<Vec<Vec<u32>>>,
    prev_ban: Option<PostCloseThoughtBan>,
}

#[cfg(test)]
impl TestServingGuard {
    pub(crate) fn new(on: bool) -> Self {
        let prev_serving = TEST_SERVING_OVERRIDE.with(|c| c.replace(Some(on)));
        let prev_headers = TEST_THOUGHT_HEADERS_OVERRIDE.with(|c| c.replace(None));
        let prev_ban = TEST_POST_CLOSE_BAN_OVERRIDE.with(|c| c.replace(None));
        Self {
            prev_serving,
            prev_headers,
            prev_ban,
        }
    }

    pub(crate) fn with_thought_headers(on: bool, headers: Vec<Vec<u32>>) -> Self {
        let prev_serving = TEST_SERVING_OVERRIDE.with(|c| c.replace(Some(on)));
        let prev_headers = TEST_THOUGHT_HEADERS_OVERRIDE.with(|c| c.replace(Some(headers)));
        let prev_ban = TEST_POST_CLOSE_BAN_OVERRIDE.with(|c| c.replace(None));
        Self {
            prev_serving,
            prev_headers,
            prev_ban,
        }
    }

    pub(crate) fn with_thought_headers_and_ban(
        on: bool,
        headers: Vec<Vec<u32>>,
        ban: PostCloseThoughtBan,
    ) -> Self {
        let prev_serving = TEST_SERVING_OVERRIDE.with(|c| c.replace(Some(on)));
        let prev_headers = TEST_THOUGHT_HEADERS_OVERRIDE.with(|c| c.replace(Some(headers)));
        let prev_ban = TEST_POST_CLOSE_BAN_OVERRIDE.with(|c| c.replace(Some(ban)));
        Self {
            prev_serving,
            prev_headers,
            prev_ban,
        }
    }
}

#[cfg(test)]
impl Drop for TestServingGuard {
    fn drop(&mut self) {
        TEST_SERVING_OVERRIDE.with(|c| c.set(self.prev_serving));
        TEST_THOUGHT_HEADERS_OVERRIDE.with(|c| {
            let _ = c.replace(self.prev_headers.take());
        });
        TEST_POST_CLOSE_BAN_OVERRIDE.with(|c| {
            let _ = c.replace(self.prev_ban.take());
        });
    }
}

const ATEM_OPEN: &str = "<atem:function_calls>";
const ATEM_CLOSE: &str = "</atem:function_calls>";
const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN: &str = "<atem:parameter";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

/// Logical output channel selected by a Muse Glimmer message header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Channel {
    /// `to=self` — private reasoning routed to `reasoning_content` (or dropped when disabled).
    SelfThought,
    /// `to=commentary` — intermediate user-visible update routed to `content`.
    Commentary,
    /// `to=user` — final user-visible response routed to `content`.
    User,
    /// `to=<fn_name>` — tool invocation payload buffered for ATEM parsing.
    Tool(String),
}

/// Incremental event emitted by [`MuseGlimmerRouter`] and [`MuseGlimmerStreamState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    /// Incremental reasoning fragment from `to=self`.
    Reasoning(String),
    /// Incremental user-visible content fragment from `to=commentary` or `to=user`.
    Content(String),
    /// Complete parsed ATEM tool call emitted at turn completion.
    ToolCall { index: usize, call: ToolCall },
    /// Terminal finish reason (`"stop"`, `"length"`, or `"tool_calls"`).
    Finish(String),
}

/// Complete blocking output produced by routing a Muse Glimmer generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseGlimmerOutput {
    /// Concatenated `to=self` reasoning text when thinking is enabled and non-empty.
    pub reasoning: Option<String>,
    /// Concatenated user-visible text from `to=commentary` and `to=user`.
    pub content: String,
    /// Parsed ATEM tool calls across all `to=<tool>` (and inline fallback) blocks.
    pub tool_calls: Vec<ToolCall>,
    /// Whether a client stop string terminated generation.
    pub stopped: bool,
    /// Effective OpenAI `finish_reason`.
    pub finish_reason: String,
}

/// Returns `true` if `id` is a Muse Glimmer terminal EOS token (`<|end_of_text|>`,
/// `<|eot|>`, or the tokenizer's configured primary EOS).
#[must_use]
pub fn is_eos_token_id(id: u32, primary_eos: u32) -> bool {
    id == primary_eos || id == END_OF_TEXT_ID || id == EOT_ID
}

/// Strip a single trailing terminal EOS token when the scheduler finished on `"stop"`.
#[must_use]
pub fn strip_terminal_eos<'a>(
    tokens: &'a [u32],
    primary_eos: u32,
    finish_reason: &str,
) -> &'a [u32] {
    if finish_reason == "stop"
        && let Some((&last, rest)) = tokens.split_last()
        && is_eos_token_id(last, primary_eos)
    {
        return rest;
    }
    tokens
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RouterPhase {
    Header,
    Body(Channel),
    InlineAtem { return_channel: Channel },
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyHit {
    Eom,
    Start,
    TurnEnd,
    StopString,
    InlineAtemOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InlineHit {
    Close,
    Eom,
    Start,
    TurnEnd,
    StopString,
}

/// Streaming and blocking state machine routing Muse Glimmer special-token
/// channels (`to=self`, `to=commentary`, `to=<tool>`, `to=user`).
#[derive(Debug)]
pub struct MuseGlimmerRouter {
    enable_thinking: bool,
    detect_inline_atem: bool,
    stop_strings: Vec<String>,
    phase: RouterPhase,
    pending: String,
    had_commentary: bool,
    need_commentary_user_sep: bool,
    last_content_ended_with_newline: bool,
    stopped: bool,
    current_tool_buf: String,
    inline_atem_buf: String,
    tool_payloads: Vec<(String, String)>,
    emitted_tool_count: usize,
}

impl MuseGlimmerRouter {
    /// Construct a new router.
    ///
    /// Set `prefilled_user_channel` to `true` when the prompt appended
    /// `" to=user<|message|>"` directly after `<|start|>assistant` so generation
    /// begins inside [`Channel::User`].
    #[must_use]
    pub fn new(
        enable_thinking: bool,
        prefilled_user_channel: bool,
        stop_strings: Vec<String>,
    ) -> Self {
        let mut stops: Vec<String> = stop_strings.into_iter().filter(|s| !s.is_empty()).collect();
        stops.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Self {
            enable_thinking,
            detect_inline_atem: true,
            stop_strings: stops,
            phase: if prefilled_user_channel {
                RouterPhase::Body(Channel::User)
            } else {
                RouterPhase::Header
            },
            pending: String::new(),
            had_commentary: false,
            need_commentary_user_sep: false,
            last_content_ended_with_newline: false,
            stopped: false,
            current_tool_buf: String::new(),
            inline_atem_buf: String::new(),
            tool_payloads: Vec::new(),
            emitted_tool_count: 0,
        }
    }

    /// Control whether `<atem:function_calls>` blocks emitted inside
    /// `to=user` or `to=commentary` are intercepted as fallback tool calls.
    #[must_use]
    pub fn with_inline_atem(mut self, enabled: bool) -> Self {
        self.detect_inline_atem = enabled;
        self
    }

    /// Returns `true` once a client stop string has matched in user-visible content.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feed incremental `decode_with_special` text and return any immediately
    /// releasable deltas.
    pub fn feed(&mut self, text: &str) -> Vec<Delta> {
        if self.phase == RouterPhase::Done || text.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(text);
        let mut out = Vec::new();
        self.drain(&mut out);
        out
    }

    /// Finalize routing at end-of-stream, flushing held-back text and parsing
    /// buffered ATEM tool payloads against `tools`.
    pub fn finish(&mut self, tools: &[ToolDefinition], base_finish_reason: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        if self.phase != RouterPhase::Done {
            self.drain(&mut out);
            let rem = std::mem::take(&mut self.pending);
            match std::mem::replace(&mut self.phase, RouterPhase::Done) {
                RouterPhase::Header => {
                    self.emit_header_fallback(rem, &mut out);
                }
                RouterPhase::Body(channel) => {
                    if !rem.is_empty() {
                        self.emit_body_chunk(&channel, rem, &mut out);
                    }
                    self.close_channel(&channel);
                }
                RouterPhase::InlineAtem { .. } => {
                    self.inline_atem_buf.push_str(&rem);
                    let payload = std::mem::take(&mut self.inline_atem_buf);
                    if !payload.is_empty() {
                        self.tool_payloads.push((String::new(), payload));
                    }
                }
                RouterPhase::Done => {}
            }
        }

        let mut parsed_any_tool = false;
        let payloads = std::mem::take(&mut self.tool_payloads);
        for (recipient, payload) in payloads {
            let calls = parse_atem_tool_calls(&payload, tools);
            if !calls.is_empty() {
                parsed_any_tool = true;
                for call in calls {
                    let index = self.emitted_tool_count;
                    self.emitted_tool_count += 1;
                    out.push(Delta::ToolCall { index, call });
                }
            } else if !payload.trim().is_empty()
                && (recipient.is_empty() || !looks_like_atem_markup(&payload))
            {
                self.emit_content_chunk(payload, false, &mut out);
            }
        }

        let finish_reason = if parsed_any_tool || self.emitted_tool_count > 0 {
            "tool_calls".to_string()
        } else if self.stopped {
            "stop".to_string()
        } else {
            base_finish_reason.to_string()
        };
        out.push(Delta::Finish(finish_reason));
        out
    }

    fn emit_header_fallback(&mut self, mut header: String, out: &mut Vec<Delta>) {
        if looks_like_incomplete_header(&header) {
            return;
        }
        let earliest_stop = self
            .stop_strings
            .iter()
            .filter_map(|stop| header.find(stop.as_str()))
            .min();
        if let Some(stop_pos) = earliest_stop {
            header.truncate(stop_pos);
            self.stopped = true;
        }
        if !header.is_empty() {
            self.emit_content_chunk(header, false, out);
        }
    }

    fn drain(&mut self, out: &mut Vec<Delta>) {
        loop {
            match self.phase.clone() {
                RouterPhase::Done => {
                    self.pending.clear();
                    break;
                }
                RouterPhase::Header => {
                    let msg_pos = self.pending.find(MESSAGE_TOK);
                    let eot_pos = self.pending.find(EOT_TOK);
                    let end_pos = self.pending.find(END_OF_TEXT_TOK);
                    let turn_end_pos = match (eot_pos, end_pos) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };

                    match (msg_pos, turn_end_pos) {
                        (Some(mp), Some(ep)) if ep < mp => {
                            let header = self.pending[..ep].to_string();
                            self.pending.clear();
                            self.emit_header_fallback(header, out);
                            self.phase = RouterPhase::Done;
                            break;
                        }
                        (Some(mp), _) => {
                            let header = self.pending[..mp].to_string();
                            self.pending.drain(..mp + MESSAGE_TOK.len());
                            let channel = parse_header_channel(&header);
                            if channel == Channel::User && self.had_commentary {
                                self.need_commentary_user_sep = true;
                            }
                            self.phase = RouterPhase::Body(channel);
                        }
                        (None, Some(ep)) => {
                            let header = self.pending[..ep].to_string();
                            self.pending.clear();
                            self.emit_header_fallback(header, out);
                            self.phase = RouterPhase::Done;
                            break;
                        }
                        (None, None) => {
                            // Hold every header byte until `<|message|>` arrives so
                            // zero routing metadata ever leaks into streamed output.
                            break;
                        }
                    }
                }
                RouterPhase::Body(channel) => {
                    let user_visible = matches!(channel, Channel::User | Channel::Commentary);
                    let mut best: Option<(usize, usize, BodyHit)> = None;
                    let mut consider = |pos: usize, len: usize, hit: BodyHit| {
                        let better = match best {
                            None => true,
                            Some((bp, bl, _)) => pos < bp || (pos == bp && len > bl),
                        };
                        if better {
                            best = Some((pos, len, hit));
                        }
                    };

                    if let Some(p) = self.pending.find(EOM_TOK) {
                        consider(p, EOM_TOK.len(), BodyHit::Eom);
                    }
                    if let Some(p) = self.pending.find(EOT_TOK) {
                        consider(p, EOT_TOK.len(), BodyHit::TurnEnd);
                    }
                    if let Some(p) = self.pending.find(END_OF_TEXT_TOK) {
                        consider(p, END_OF_TEXT_TOK.len(), BodyHit::TurnEnd);
                    }
                    if let Some(p) = self.pending.find(START_TOK) {
                        consider(p, START_TOK.len(), BodyHit::Start);
                    }
                    if user_visible {
                        for stop in &self.stop_strings {
                            if let Some(p) = self.pending.find(stop.as_str()) {
                                consider(p, stop.len(), BodyHit::StopString);
                            }
                        }
                        if self.detect_inline_atem
                            && let Some(p) = self.pending.find(ATEM_OPEN)
                        {
                            consider(p, ATEM_OPEN.len(), BodyHit::InlineAtemOpen);
                        }
                    }

                    if let Some((pos, len, hit)) = best {
                        if pos > 0 {
                            let prefix = self.pending[..pos].to_string();
                            self.emit_body_chunk(&channel, prefix, out);
                        }
                        match hit {
                            BodyHit::Eom | BodyHit::Start => {
                                self.pending.drain(..pos + len);
                                self.close_channel(&channel);
                                self.phase = RouterPhase::Header;
                            }
                            BodyHit::TurnEnd => {
                                self.pending.clear();
                                self.close_channel(&channel);
                                self.phase = RouterPhase::Done;
                                break;
                            }
                            BodyHit::StopString => {
                                self.pending.clear();
                                self.close_channel(&channel);
                                self.stopped = true;
                                self.phase = RouterPhase::Done;
                                break;
                            }
                            BodyHit::InlineAtemOpen => {
                                self.pending.drain(..pos + len);
                                self.inline_atem_buf.clear();
                                self.inline_atem_buf.push_str(ATEM_OPEN);
                                self.phase = RouterPhase::InlineAtem {
                                    return_channel: channel,
                                };
                            }
                        }
                        continue;
                    }

                    let mut holdback = longest_partial_suffix(
                        &self.pending,
                        &[EOM_TOK, EOT_TOK, END_OF_TEXT_TOK, START_TOK],
                    );
                    if user_visible {
                        for stop in &self.stop_strings {
                            holdback = holdback.max(partial_suffix_len(&self.pending, stop));
                        }
                        if self.detect_inline_atem {
                            holdback = holdback.max(partial_suffix_len(&self.pending, ATEM_OPEN));
                        }
                    }
                    let safe_len = self.pending.len().saturating_sub(holdback);
                    if safe_len > 0 && self.pending.is_char_boundary(safe_len) {
                        let tail = self.pending.split_off(safe_len);
                        let safe = std::mem::replace(&mut self.pending, tail);
                        self.emit_body_chunk(&channel, safe, out);
                    }
                    break;
                }
                RouterPhase::InlineAtem { return_channel } => {
                    let mut best: Option<(usize, usize, InlineHit)> = None;
                    let mut consider = |pos: usize, len: usize, hit: InlineHit| {
                        let better = match best {
                            None => true,
                            Some((bp, bl, _)) => pos < bp || (pos == bp && len > bl),
                        };
                        if better {
                            best = Some((pos, len, hit));
                        }
                    };

                    if let Some(p) = self.pending.find(ATEM_CLOSE) {
                        consider(p, ATEM_CLOSE.len(), InlineHit::Close);
                    }
                    if let Some(p) = self.pending.find(EOM_TOK) {
                        consider(p, EOM_TOK.len(), InlineHit::Eom);
                    }
                    if let Some(p) = self.pending.find(EOT_TOK) {
                        consider(p, EOT_TOK.len(), InlineHit::TurnEnd);
                    }
                    if let Some(p) = self.pending.find(END_OF_TEXT_TOK) {
                        consider(p, END_OF_TEXT_TOK.len(), InlineHit::TurnEnd);
                    }
                    if let Some(p) = self.pending.find(START_TOK) {
                        consider(p, START_TOK.len(), InlineHit::Start);
                    }
                    for stop in &self.stop_strings {
                        if let Some(p) = self.pending.find(stop.as_str()) {
                            consider(p, stop.len(), InlineHit::StopString);
                        }
                    }

                    if let Some((pos, len, hit)) = best {
                        match hit {
                            InlineHit::Close => {
                                self.inline_atem_buf.push_str(&self.pending[..pos + len]);
                                self.pending.drain(..pos + len);
                                let payload = std::mem::take(&mut self.inline_atem_buf);
                                self.tool_payloads.push((String::new(), payload));
                                self.phase = RouterPhase::Body(return_channel);
                            }
                            InlineHit::Eom | InlineHit::Start => {
                                self.inline_atem_buf.push_str(&self.pending[..pos]);
                                self.pending.drain(..pos + len);
                                let payload = std::mem::take(&mut self.inline_atem_buf);
                                self.tool_payloads.push((String::new(), payload));
                                self.phase = RouterPhase::Header;
                            }
                            InlineHit::TurnEnd => {
                                self.inline_atem_buf.push_str(&self.pending[..pos]);
                                self.pending.clear();
                                let payload = std::mem::take(&mut self.inline_atem_buf);
                                self.tool_payloads.push((String::new(), payload));
                                self.phase = RouterPhase::Done;
                                break;
                            }
                            InlineHit::StopString => {
                                self.inline_atem_buf.push_str(&self.pending[..pos]);
                                self.pending.clear();
                                let payload = std::mem::take(&mut self.inline_atem_buf);
                                if !payload.is_empty() {
                                    self.tool_payloads.push((String::new(), payload));
                                }
                                self.stopped = true;
                                self.phase = RouterPhase::Done;
                                break;
                            }
                        }
                        continue;
                    }

                    let mut holdback = longest_partial_suffix(
                        &self.pending,
                        &[ATEM_CLOSE, EOM_TOK, EOT_TOK, END_OF_TEXT_TOK, START_TOK],
                    );
                    for stop in &self.stop_strings {
                        holdback = holdback.max(partial_suffix_len(&self.pending, stop));
                    }
                    let safe_len = self.pending.len().saturating_sub(holdback);
                    if safe_len > 0 && self.pending.is_char_boundary(safe_len) {
                        let tail = self.pending.split_off(safe_len);
                        let safe = std::mem::replace(&mut self.pending, tail);
                        self.inline_atem_buf.push_str(&safe);
                    }
                    break;
                }
            }
        }
    }

    fn emit_body_chunk(&mut self, channel: &Channel, chunk: String, out: &mut Vec<Delta>) {
        if chunk.is_empty() {
            return;
        }
        match channel {
            Channel::SelfThought => {
                if self.enable_thinking {
                    out.push(Delta::Reasoning(chunk));
                }
            }
            Channel::Commentary => {
                self.emit_content_chunk(chunk, true, out);
            }
            Channel::User => {
                self.emit_content_chunk(chunk, false, out);
            }
            Channel::Tool(_) => {
                self.current_tool_buf.push_str(&chunk);
            }
        }
    }

    fn emit_content_chunk(&mut self, chunk: String, is_commentary: bool, out: &mut Vec<Delta>) {
        if chunk.is_empty() {
            return;
        }
        if is_commentary {
            self.had_commentary = true;
            self.last_content_ended_with_newline = chunk.ends_with('\n');
            out.push(Delta::Content(chunk));
            return;
        }
        if self.need_commentary_user_sep {
            self.need_commentary_user_sep = false;
            self.had_commentary = false;
            if !self.last_content_ended_with_newline && !chunk.starts_with('\n') {
                let mut joined = String::with_capacity(2 + chunk.len());
                joined.push_str("\n\n");
                joined.push_str(&chunk);
                self.last_content_ended_with_newline = joined.ends_with('\n');
                out.push(Delta::Content(joined));
                return;
            }
        }
        self.last_content_ended_with_newline = chunk.ends_with('\n');
        out.push(Delta::Content(chunk));
    }

    fn close_channel(&mut self, channel: &Channel) {
        if let Channel::Tool(name) = channel {
            let payload = std::mem::take(&mut self.current_tool_buf);
            if !payload.is_empty() {
                self.tool_payloads.push((name.clone(), payload));
            }
        }
    }
}

/// Route a completed `decode_with_special` Muse Glimmer response into structured
/// reasoning, content, and parsed ATEM tool calls.
#[must_use]
pub fn route_blocking(
    text: &str,
    enable_thinking: bool,
    prefilled_user_channel: bool,
    stop_strings: &[String],
    tools: &[ToolDefinition],
    detect_inline_atem: bool,
    base_finish_reason: &str,
) -> MuseGlimmerOutput {
    let mut router = MuseGlimmerRouter::new(
        enable_thinking,
        prefilled_user_channel,
        stop_strings.to_vec(),
    )
    .with_inline_atem(detect_inline_atem);
    let mut deltas = router.feed(text);
    deltas.extend(router.finish(tools, base_finish_reason));

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = base_finish_reason.to_string();

    for delta in deltas {
        match delta {
            Delta::Reasoning(r) => reasoning.push_str(&r),
            Delta::Content(c) => content.push_str(&c),
            Delta::ToolCall { call, .. } => tool_calls.push(call),
            Delta::Finish(r) => finish_reason = r,
        }
    }

    MuseGlimmerOutput {
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
        content,
        tool_calls,
        stopped: router.is_stopped(),
        finish_reason,
    }
}

/// Narrow `tools` to the single requested function when `tool_choice` is
/// `ToolChoice::Specific { function }`, otherwise borrow `tools` unchanged.
#[must_use]
pub fn filter_tools_for_choice<'a>(
    tools: &'a [ToolDefinition],
    tool_choice: Option<&crate::tool_parser::ToolChoice>,
) -> std::borrow::Cow<'a, [ToolDefinition]> {
    if let Some(crate::tool_parser::ToolChoice::Specific { function }) = tool_choice {
        std::borrow::Cow::Owned(
            tools
                .iter()
                .filter(|tool| tool.function.name == function.name)
                .cloned()
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(tools)
    }
}

/// Filter parsed `calls` when `tool_choice` is `ToolChoice::Specific { function }`,
/// rejecting any call whose name does not match the explicitly requested function
/// before downstream validation (preventing single-tool fuzzy name repair from
/// silently rewriting a disallowed tool into the requested one).
#[must_use]
pub fn filter_calls_for_choice(
    calls: Vec<ToolCall>,
    tool_choice: Option<&crate::tool_parser::ToolChoice>,
) -> (Vec<ToolCall>, Vec<String>) {
    let Some(crate::tool_parser::ToolChoice::Specific { function }) = tool_choice else {
        return (calls, Vec::new());
    };
    let mut allowed = Vec::with_capacity(calls.len());
    let mut rejected = Vec::new();
    for call in calls {
        if call.function.name == function.name {
            allowed.push(call);
        } else {
            rejected.push(format!(
                "tool call '{}' rejected by tool_choice.function='{}'",
                call.function.name, function.name
            ));
        }
    }
    (allowed, rejected)
}

/// Split completed Muse Glimmer text into `(reasoning, content)` for
/// [`crate::reasoning_parser::ReasoningParser`].
#[must_use]
pub fn extract_thinking(text: &str, enable_thinking: bool) -> (Option<String>, String) {
    let out = route_blocking(text, enable_thinking, false, &[], &[], false, "stop");
    let reasoning = out.reasoning.filter(|r| !r.trim().is_empty());
    (reasoning, out.content)
}

/// Streaming token-domain state machine pairing `decode_with_special`
/// incremental detokenization with [`MuseGlimmerRouter`].
pub struct MuseGlimmerStreamState {
    router: MuseGlimmerRouter,
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
    primary_eos: u32,
    cancel: Arc<AtomicBool>,
}

impl MuseGlimmerStreamState {
    /// Create a streaming state configured from the loaded [`ChatTokenizer`].
    #[must_use]
    pub fn new(
        tok: &ChatTokenizer,
        enable_thinking: bool,
        prefilled_user_channel: bool,
        stop_strings: Vec<String>,
        detect_inline_atem: bool,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self::new_with_eos(
            enable_thinking,
            prefilled_user_channel,
            stop_strings,
            detect_inline_atem,
            tok.eos_token_id(),
            cancel,
        )
    }

    /// Create a streaming state with an explicit primary EOS token ID.
    #[must_use]
    pub fn new_with_eos(
        enable_thinking: bool,
        prefilled_user_channel: bool,
        stop_strings: Vec<String>,
        detect_inline_atem: bool,
        primary_eos: u32,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            router: MuseGlimmerRouter::new(enable_thinking, prefilled_user_channel, stop_strings)
                .with_inline_atem(detect_inline_atem),
            ids: Vec::new(),
            prefix: 0,
            read: 0,
            primary_eos,
            cancel,
        }
    }

    /// Shared cooperative cancellation flag read by the scheduler.
    #[must_use]
    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.cancel
    }

    /// Returns `true` once a client stop string has matched in routed output.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.router.is_stopped()
    }

    /// Feed already-decoded text directly into the inner router.
    pub fn feed_text(&mut self, text: &str) -> Vec<Delta> {
        let out = self.router.feed(text);
        if self.router.is_stopped() {
            self.cancel.store(true, Ordering::Release);
        }
        out
    }

    /// Finish routing when feeding text directly without token IDs.
    pub fn finish_text(&mut self, tools: &[ToolDefinition], finish_reason: &str) -> Vec<Delta> {
        self.router.finish(tools, finish_reason)
    }

    fn detok_push(&mut self, tok: &ChatTokenizer, id: u32) -> String {
        self.ids.push(id);
        let dec = |ids: &[u32]| tok.decode_with_special(ids).unwrap_or_default();
        let full = dec(&self.ids[self.prefix..]);
        let prev = dec(&self.ids[self.prefix..self.read]);
        if full.len() > prev.len() && !full.ends_with('\u{FFFD}') {
            let out = full.get(prev.len()..).unwrap_or_default().to_string();
            self.prefix = self.read;
            self.read = self.ids.len();
            return out;
        }
        String::new()
    }

    fn detok_flush(&mut self, tok: &ChatTokenizer) -> String {
        let dec = |ids: &[u32]| tok.decode_with_special(ids).unwrap_or_default();
        let full = dec(&self.ids[self.prefix..]);
        let prev = dec(&self.ids[self.prefix..self.read]);
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        full.get(prev.len()..).unwrap_or_default().to_string()
    }

    /// Push one generated token ID and return all emitted deltas.
    pub fn on_token(&mut self, tok: &ChatTokenizer, id: u32) -> Vec<Delta> {
        if self.router.is_stopped() || is_eos_token_id(id, self.primary_eos) {
            return Vec::new();
        }
        let text = self.detok_push(tok, id);
        self.feed_text(&text)
    }

    /// Flush residual UTF-8 bytes and finalize channels and ATEM tool calls.
    pub fn on_done(
        &mut self,
        tok: &ChatTokenizer,
        tools: &[ToolDefinition],
        finish_reason: &str,
    ) -> Vec<Delta> {
        let mut out = Vec::new();
        if !self.router.is_stopped() {
            let tail = self.detok_flush(tok);
            out.extend(self.router.feed(&tail));
        }
        out.extend(self.router.finish(tools, finish_reason));
        out
    }
}

impl Drop for MuseGlimmerStreamState {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

/// Parse schema-aware ATEM XML tool calls (`<atem:function_calls>`) from `text`.
///
/// Uses substring scanning rather than a strict XML parser so raw parameter
/// bodies containing `<`, `>`, `&`, quotes, or multiline code parse cleanly.
/// Leading and trailing whitespace is preserved verbatim for `string` parameters.
#[must_use]
pub fn parse_atem_tool_calls(text: &str, tools: &[ToolDefinition]) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_open) = text[cursor..].find(ATEM_OPEN) {
        let body_start = cursor + rel_open + ATEM_OPEN.len();
        let rest = &text[body_start..];
        if let Some(rel_close) = rest.find(ATEM_CLOSE) {
            let block = &rest[..rel_close];
            parse_atem_invokes(block, tools, &mut calls);
            cursor = body_start + rel_close + ATEM_CLOSE.len();
        } else {
            // Unclosed tail recovery when generation truncated after one or more
            // complete `</atem:invoke>` blocks.
            if rest.contains(ATEM_INVOKE_CLOSE) {
                parse_atem_invokes(rest, tools, &mut calls);
            }
            break;
        }
    }

    // Fallback when a `to=<tool>` message omitted the outer wrapper and emitted
    // `<atem:invoke ...>...</atem:invoke>` directly.
    if calls.is_empty() && text.contains(ATEM_INVOKE_OPEN) && text.contains(ATEM_INVOKE_CLOSE) {
        parse_atem_invokes(text, tools, &mut calls);
    }

    calls
}

fn parse_atem_invokes(block: &str, tools: &[ToolDefinition], out: &mut Vec<ToolCall>) {
    let mut cursor = 0usize;
    while let Some(rel_open) = block[cursor..].find(ATEM_INVOKE_OPEN) {
        let tag_start = cursor + rel_open + ATEM_INVOKE_OPEN.len();
        // Ensure tag name boundary (whitespace or `>`).
        let Some(next_ch) = block[tag_start..].chars().next() else {
            break;
        };
        if !next_ch.is_whitespace() && next_ch != '>' {
            cursor = tag_start;
            continue;
        }
        let Some(tag_end_rel) = find_tag_close(&block[tag_start..]) else {
            break;
        };
        let attrs = &block[tag_start..tag_start + tag_end_rel];
        let body_start = tag_start + tag_end_rel + 1;
        let Some(rel_close) = block[body_start..].find(ATEM_INVOKE_CLOSE) else {
            break;
        };
        let invoke_body = &block[body_start..body_start + rel_close];
        cursor = body_start + rel_close + ATEM_INVOKE_CLOSE.len();

        let Some(raw_name) = extract_xml_attr(attrs, "name") else {
            continue;
        };
        let fn_name = unescape_xml_attr(&raw_name);
        if fn_name.is_empty() {
            continue;
        }

        let schema_props = tools
            .iter()
            .find(|t| t.function.name == fn_name)
            .and_then(|t| t.function.parameters.as_ref())
            .and_then(|p| p.get("properties"))
            .and_then(serde_json::Value::as_object);

        let mut args_map = serde_json::Map::new();
        parse_atem_parameters(invoke_body, schema_props, &mut args_map);
        let arguments = serde_json::to_string(&serde_json::Value::Object(args_map))
            .unwrap_or_else(|_| "{}".to_string());

        out.push(ToolCall {
            id: next_tool_call_id(),
            call_type: "function".to_string(),
            function: FunctionCall {
                name: fn_name,
                arguments,
            },
        });
    }
}

fn parse_atem_parameters(
    invoke_body: &str,
    schema_props: Option<&serde_json::Map<String, serde_json::Value>>,
    args_map: &mut serde_json::Map<String, serde_json::Value>,
) {
    let mut cursor = 0usize;
    while let Some(rel_open) = invoke_body[cursor..].find(ATEM_PARAM_OPEN) {
        let tag_start = cursor + rel_open + ATEM_PARAM_OPEN.len();
        let Some(next_ch) = invoke_body[tag_start..].chars().next() else {
            break;
        };
        if !next_ch.is_whitespace() && next_ch != '>' {
            cursor = tag_start;
            continue;
        }
        let Some(tag_end_rel) = find_tag_close(&invoke_body[tag_start..]) else {
            break;
        };
        let attrs = &invoke_body[tag_start..tag_start + tag_end_rel];
        let val_start = tag_start + tag_end_rel + 1;
        let Some(rel_close) = invoke_body[val_start..].find(ATEM_PARAM_CLOSE) else {
            break;
        };
        let raw_value = &invoke_body[val_start..val_start + rel_close];
        cursor = val_start + rel_close + ATEM_PARAM_CLOSE.len();

        let Some(raw_param_name) = extract_xml_attr(attrs, "name") else {
            continue;
        };
        let param_name = unescape_xml_attr(&raw_param_name);
        if param_name.is_empty() {
            continue;
        }
        let param_schema = schema_props.and_then(|props| props.get(&param_name));
        let value = coerce_atem_parameter(raw_value, param_schema);
        args_map.insert(param_name, value);
    }
}

fn coerce_atem_parameter(
    raw_value: &str,
    param_schema: Option<&serde_json::Value>,
) -> serde_json::Value {
    match param_schema.and_then(|s| s.get("type")) {
        Some(serde_json::Value::String(ty)) => match ty.as_str() {
            "string" => serde_json::Value::String(raw_value.to_string()),
            "integer" | "number" | "boolean" | "array" | "object" | "null" => {
                serde_json::from_str::<serde_json::Value>(raw_value.trim())
                    .unwrap_or_else(|_| serde_json::Value::String(raw_value.to_string()))
            }
            _ => coerce_untyped_parameter(raw_value),
        },
        Some(serde_json::Value::Array(types)) => {
            let has_string = types.iter().any(|v| v.as_str() == Some("string"));
            let has_null = types.iter().any(|v| v.as_str() == Some("null"));
            if has_null && raw_value.trim() == "null" {
                serde_json::Value::Null
            } else if has_string {
                serde_json::Value::String(raw_value.to_string())
            } else {
                serde_json::from_str::<serde_json::Value>(raw_value.trim())
                    .unwrap_or_else(|_| serde_json::Value::String(raw_value.to_string()))
            }
        }
        _ => coerce_untyped_parameter(raw_value),
    }
}

fn coerce_untyped_parameter(raw_value: &str) -> serde_json::Value {
    let trimmed = raw_value.trim();
    match trimmed {
        "true" => return serde_json::Value::Bool(true),
        "false" => return serde_json::Value::Bool(false),
        "null" => return serde_json::Value::Null,
        _ => {}
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || looks_like_json_number(trimmed))
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed)
    {
        return parsed;
    }
    serde_json::Value::String(raw_value.to_string())
}

fn looks_like_json_number(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i == bytes.len() {
            return false;
        }
    }
    match bytes[i] {
        b'0' => {
            i += 1;
            // Reject leading zeros like "0123".
            if i < bytes.len() && bytes[i].is_ascii_digit() {
                return false;
            }
        }
        b'1'..=b'9' => {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        _ => return false,
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == bytes.len()
}

/// Find the closing `>` of an XML opening tag while respecting single/double-quoted attributes.
fn find_tag_close(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (idx, b) in s.bytes().enumerate() {
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(idx),
            None => {}
        }
    }
    None
}

/// Extract the raw value of attribute `attr_name` (`name="..."` or `name='...'`) from tag attributes.
fn extract_xml_attr(attrs: &str, attr_name: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let needle = attr_name.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let key = &bytes[key_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let val = if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let slice = &attrs[val_start..i];
            i += 1;
            slice
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            &attrs[val_start..i]
        };
        if key == needle {
            return Some(val.to_string());
        }
    }
    None
}

/// Unescape XML attribute entities emitted by `esc_attr` in `chat_template.jinja`
/// in a single left-to-right pass so `&amp;lt;` becomes `&lt;`, not `<`.
pub(crate) fn unescape_xml_attr(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(rem) = after.strip_prefix("&amp;") {
            out.push('&');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&quot;") {
            out.push('"');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&#39;") {
            out.push('\'');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&apos;") {
            out.push('\'');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&lt;") {
            out.push('<');
            rest = rem;
        } else if let Some(rem) = after.strip_prefix("&gt;") {
            out.push('>');
            rest = rem;
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn parse_header_channel(header: &str) -> Channel {
    let mut rest = header.trim();
    while let Some(stripped) = rest.strip_prefix(START_TOK) {
        rest = stripped.trim_start();
    }
    if let Some(after_role) = rest.strip_prefix("assistant")
        && (after_role.is_empty()
            || after_role.starts_with(char::is_whitespace)
            || after_role.starts_with("to="))
    {
        rest = after_role.trim_start();
    }
    let recipient = if let Some(after_to) = rest.strip_prefix("to=") {
        after_to.trim()
    } else if let Some(idx) = rest.rfind("to=") {
        rest[idx + 3..].trim()
    } else {
        ""
    };
    let recipient = recipient.split_whitespace().next().unwrap_or("");
    match recipient {
        "self" | "thought" => Channel::SelfThought,
        "commentary" => Channel::Commentary,
        "user" | "" => Channel::User,
        tool_name => Channel::Tool(tool_name.to_string()),
    }
}

fn looks_like_incomplete_header(header: &str) -> bool {
    let t = header.trim();
    if t.is_empty() {
        return true;
    }
    if t.starts_with("<|") || t == "<" {
        return true;
    }
    if t == "to" || t.starts_with("to=") {
        return true;
    }
    if t == "assistant"
        || t.starts_with("assistant ")
        || t.starts_with("assistant\t")
        || t.starts_with("assistant\n")
    {
        return true;
    }
    false
}

fn looks_like_atem_markup(text: &str) -> bool {
    text.contains("<atem:function_calls") || text.contains("<atem:invoke")
}

fn longest_partial_suffix(s: &str, needles: &[&str]) -> usize {
    let mut best = 0usize;
    for needle in needles {
        best = best.max(partial_suffix_len(s, needle));
    }
    best
}

fn partial_suffix_len(s: &str, needle: &str) -> usize {
    let max_len = s.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let split = s.len() - len;
        if needle.is_char_boundary(len)
            && s.is_char_boundary(split)
            && s.as_bytes()[split..] == needle.as_bytes()[..len]
        {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_parser::FunctionDefinition;
    use serde_json::json;

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Look up weather".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string"}
                    },
                    "required": ["city"]
                })),
            },
        }
    }

    fn time_tool() -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "get_time".to_string(),
                description: Some("Look up current time".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "tz": {"type": "string"}
                    }
                })),
            },
        }
    }

    fn reassemble_stream_char_by_char(
        input: &str,
        enable_thinking: bool,
        prefilled_user_channel: bool,
        stop_strings: Vec<String>,
        tools: &[ToolDefinition],
    ) -> MuseGlimmerOutput {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut st = MuseGlimmerStreamState::new_with_eos(
            enable_thinking,
            prefilled_user_channel,
            stop_strings,
            true,
            END_OF_TEXT_ID,
            cancel,
        );
        let mut deltas = Vec::new();
        for ch in input.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let emitted = st.feed_text(s);
            for d in &emitted {
                match d {
                    Delta::Content(c) | Delta::Reasoning(c) => {
                        assert!(
                            !c.contains("to=self")
                                && !c.contains("to=user")
                                && !c.contains(MESSAGE_TOK)
                                && !c.contains(START_TOK)
                                && !c.contains(EOM_TOK)
                                && !c.contains(EOT_TOK),
                            "header/control bytes leaked in stream delta: {c:?}"
                        );
                    }
                    _ => {}
                }
            }
            deltas.extend(emitted);
        }
        deltas.extend(st.finish_text(tools, "stop"));

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = String::new();
        for d in deltas {
            match d {
                Delta::Reasoning(r) => reasoning.push_str(&r),
                Delta::Content(c) => content.push_str(&c),
                Delta::ToolCall { index, call } => {
                    assert_eq!(index, tool_calls.len());
                    tool_calls.push(call);
                }
                Delta::Finish(r) => finish_reason = r,
            }
        }
        MuseGlimmerOutput {
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            content,
            tool_calls,
            stopped: st.router.is_stopped(),
            finish_reason,
        }
    }

    #[test]
    fn splits_to_self_and_to_user_with_special_tokens() {
        let input = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>42<|eot|>";
        let out = route_blocking(input, true, false, &[], &[], true, "stop");
        assert_eq!(out.reasoning.as_deref(), Some("think"));
        assert_eq!(out.content, "42");
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.finish_reason, "stop");
    }

    #[test]
    fn enable_thinking_false_drops_to_self_without_leaking() {
        let input = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>42<|eot|>";
        let out = route_blocking(input, false, false, &[], &[], true, "stop");
        assert_eq!(out.reasoning, None);
        assert_eq!(out.content, "42");
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.finish_reason, "stop");
    }

    #[test]
    fn prefilled_user_channel_emits_directly() {
        let out = route_blocking("42<|eot|>", false, true, &[], &[], true, "stop");
        assert_eq!(out.reasoning, None);
        assert_eq!(out.content, "42");
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.finish_reason, "stop");
    }

    #[test]
    fn truncated_mid_think_never_leaks_to_content() {
        let input = " to=self<|message|>still thinking...";
        let with_thinking = route_blocking(input, true, false, &[], &[], true, "length");
        assert_eq!(
            with_thinking.reasoning.as_deref(),
            Some("still thinking...")
        );
        assert_eq!(with_thinking.content, "");
        assert!(with_thinking.tool_calls.is_empty());
        assert_eq!(with_thinking.finish_reason, "length");

        let without_thinking = route_blocking(input, false, false, &[], &[], true, "length");
        assert_eq!(without_thinking.reasoning, None);
        assert_eq!(without_thinking.content, "");
        assert!(without_thinking.tool_calls.is_empty());
        assert_eq!(without_thinking.finish_reason, "length");

        // Truncation inside the routing header itself must also never leak `" to=self"`.
        let truncated_header = route_blocking(" to=self", true, false, &[], &[], true, "length");
        assert_eq!(truncated_header.reasoning, None);
        assert_eq!(truncated_header.content, "");
    }

    #[test]
    fn parses_commentary_and_parallel_atem_tool_calls() {
        let tools = vec![weather_tool(), time_tool()];
        let input = concat!(
            " to=self<|message|>Need weather and time.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking weather...<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>",
            "<|start|>assistant to=get_time<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_time\">\n",
            "<atem:parameter name=\"tz\">Asia/Tokyo</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eot|>",
        );
        let out = route_blocking(input, true, false, &[], &tools, true, "stop");
        assert_eq!(out.reasoning.as_deref(), Some("Need weather and time."));
        assert_eq!(out.content, "Checking weather...");
        assert_eq!(out.tool_calls.len(), 2);
        assert_eq!(out.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&out.tool_calls[0].function.arguments)
                .unwrap(),
            json!({"city": "Tokyo"})
        );
        assert_eq!(out.tool_calls[1].function.name, "get_time");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&out.tool_calls[1].function.arguments)
                .unwrap(),
            json!({"tz": "Asia/Tokyo"})
        );
        assert_eq!(out.finish_reason, "tool_calls");
    }

    #[test]
    fn atem_preserves_string_whitespace_and_coerces_json_scalars() {
        let tools = vec![ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "run&edit".to_string(),
                description: None,
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "nullable_str": {"type": ["string", "null"]},
                        "present_nullable_str": {"type": ["string", "null"]},
                        "count": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "flag": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "meta": {"type": "object"},
                        "x\"y": {"type": "string"}
                    }
                })),
            },
        }];
        let xml = concat!(
            "<atem:function_calls>\n",
            "<atem:invoke name=\"run&amp;edit\">\n",
            "<atem:parameter name=\"code\">  if a < b && c > d:\n    return \"ok\"  </atem:parameter>\n",
            "<atem:parameter name=\"nullable_str\">null</atem:parameter>\n",
            "<atem:parameter name=\"present_nullable_str\">  keep spaces  </atem:parameter>\n",
            "<atem:parameter name=\"count\">42</atem:parameter>\n",
            "<atem:parameter name=\"ratio\">3.5</atem:parameter>\n",
            "<atem:parameter name=\"flag\">true</atem:parameter>\n",
            "<atem:parameter name=\"tags\">[\"rust\", \"cuda\"]</atem:parameter>\n",
            "<atem:parameter name=\"meta\">{\"k\": 1}</atem:parameter>\n",
            "<atem:parameter name=\"x&quot;y\">  quoted  </atem:parameter>\n",
            "<atem:parameter name=\"untyped_zip\">01234</atem:parameter>\n",
            "<atem:parameter name=\"untyped_num\">7</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls>",
        );
        let calls = parse_atem_tool_calls(xml, &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "run&edit");
        let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(parsed["code"], "  if a < b && c > d:\n    return \"ok\"  ");
        assert!(parsed["nullable_str"].is_null());
        assert_eq!(parsed["present_nullable_str"], "  keep spaces  ");
        assert_eq!(parsed["count"], 42);
        assert_eq!(parsed["ratio"], 3.5);
        assert_eq!(parsed["flag"], true);
        assert_eq!(parsed["tags"], json!(["rust", "cuda"]));
        assert_eq!(parsed["meta"], json!({"k": 1}));
        assert_eq!(parsed["x\"y"], "  quoted  ");
        assert_eq!(parsed["untyped_zip"], "01234");
        assert_eq!(parsed["untyped_num"], 7);
    }

    #[test]
    fn streaming_parity_byte_for_byte_at_1_byte_and_token_splits() {
        let tools = vec![weather_tool(), time_tool()];
        let fixtures = [
            (
                " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>42<|eot|>",
                true,
                false,
                vec![],
            ),
            (
                " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>42<|eot|>",
                false,
                false,
                vec![],
            ),
            ("42<|eot|>", false, true, vec![]),
            (" to=self<|message|>still thinking...", true, false, vec![]),
            (
                concat!(
                    " to=self<|message|>Plan.<|eom|>",
                    "<|start|>assistant to=commentary<|message|>Checking...<|eom|>",
                    "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
                    "<atem:invoke name=\"get_weather\">\n",
                    "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
                    "</atem:invoke>\n",
                    "</atem:function_calls><|eom|>",
                    "<|start|>assistant to=user<|message|>Done!<|eot|>",
                ),
                true,
                false,
                vec![],
            ),
            (
                " to=self<|message|>STOP here is ignored<|eom|><|start|>assistant to=user<|message|>hello STOP tail<|eot|>",
                true,
                false,
                vec!["STOP".to_string()],
            ),
        ];

        for (input, thinking, prefilled, stops) in fixtures {
            let blocking = route_blocking(input, thinking, prefilled, &stops, &tools, true, "stop");
            let streamed =
                reassemble_stream_char_by_char(input, thinking, prefilled, stops.clone(), &tools);

            assert_eq!(streamed.reasoning, blocking.reasoning, "input={input:?}");
            assert_eq!(streamed.content, blocking.content, "input={input:?}");
            assert_eq!(streamed.stopped, blocking.stopped, "input={input:?}");
            assert_eq!(
                streamed.finish_reason, blocking.finish_reason,
                "input={input:?}"
            );
            assert_eq!(
                streamed.tool_calls.len(),
                blocking.tool_calls.len(),
                "input={input:?}"
            );
            for (sc, bc) in streamed.tool_calls.iter().zip(blocking.tool_calls.iter()) {
                assert_eq!(sc.function, bc.function, "input={input:?}");
            }

            // Also verify multi-char token-like splits (3-char and 7-char chunks).
            for chunk_chars in [3usize, 7usize] {
                let mut router = MuseGlimmerRouter::new(thinking, prefilled, stops.clone());
                let mut deltas = Vec::new();
                let chars: Vec<char> = input.chars().collect();
                for chunk in chars.chunks(chunk_chars) {
                    let s: String = chunk.iter().collect();
                    deltas.extend(router.feed(&s));
                }
                deltas.extend(router.finish(&tools, "stop"));
                let mut r = String::new();
                let mut c = String::new();
                let mut calls = Vec::new();
                for d in deltas {
                    match d {
                        Delta::Reasoning(s) => r.push_str(&s),
                        Delta::Content(s) => c.push_str(&s),
                        Delta::ToolCall { call, .. } => calls.push(call),
                        Delta::Finish(_) => {}
                    }
                }
                assert_eq!(
                    (!r.is_empty()).then_some(r),
                    blocking.reasoning,
                    "chunk={chunk_chars} input={input:?}"
                );
                assert_eq!(c, blocking.content, "chunk={chunk_chars} input={input:?}");
                assert_eq!(calls.len(), blocking.tool_calls.len());
            }
        }
    }

    #[test]
    fn budget_nudge_multi_token_channel_close_routes_without_leaking_tags() {
        let nudge = crate::scheduler::think_budget_nudge::BUDGET_NUDGE_TEXT;
        let input = format!(
            " to=self<|message|>Checking edge cases.{nudge}<|eom|>\
             <|start|>assistant to=user<|message|>def f(x): return x + 1<|eot|>"
        );
        let blocking = route_blocking(&input, true, false, &[], &[], true, "stop");
        assert_eq!(blocking.content, "def f(x): return x + 1");
        let expected_reasoning = format!("Checking edge cases.{nudge}");
        assert_eq!(
            blocking.reasoning.as_deref(),
            Some(expected_reasoning.as_str())
        );
        assert!(blocking.tool_calls.is_empty());
        assert_eq!(blocking.finish_reason, "stop");
        assert!(!blocking.content.contains("<|eom|>"));
        assert!(!blocking.content.contains("<|start|>"));
        assert!(!blocking.content.contains("<|message|>"));

        let streamed = reassemble_stream_char_by_char(&input, true, false, vec![], &[]);
        assert_eq!(streamed.content, blocking.content);
        assert_eq!(streamed.reasoning, blocking.reasoning);
        assert_eq!(streamed.finish_reason, "stop");
    }

    #[test]
    fn initial_non_thought_header_detects_direct_user_or_tool_channel() {
        let _guard = TestServingGuard::with_thought_headers(true, vec![vec![10, 11], vec![12, 13]]);
        assert!(serving());
        // Configured `to=self` / `to=thought` headers stay inside thinking.
        assert!(!is_initial_non_thought_header(&[10, 11]));
        assert!(!is_initial_non_thought_header(&[12, 13]));
        // Direct `to=user` or `to=<tool>` headers exit thinking immediately at `<|message|>`.
        assert!(is_initial_non_thought_header(&[10, 99]));
        assert!(is_initial_non_thought_header(&[77, 88, 99]));
        // Empty prefix (already prefilled) or later `<|message|>` after a previous channel returns false.
        assert!(!is_initial_non_thought_header(&[]));
        assert!(!is_initial_non_thought_header(&[10, 11, MESSAGE_ID, 42]));
        assert!(!is_initial_non_thought_header(&[10, 11, EOM_ID, 42]));
    }

    #[test]
    fn thought_channel_header_routes_to_self_thought_not_tool() {
        let input = " to=thought<|message|>plan carefully<|eom|><|start|>assistant to=user<|message|>42<|eot|>";
        let routed = route_blocking(input, true, false, &[], &[], true, "stop");
        assert_eq!(routed.reasoning.as_deref(), Some("plan carefully"));
        assert_eq!(routed.content, "42");
        assert!(
            routed.tool_calls.is_empty(),
            "to=thought must not be routed as a tool call"
        );
        assert_eq!(routed.finish_reason, "stop");

        let streamed = reassemble_stream_char_by_char(input, true, false, vec![], &[]);
        assert_eq!(streamed.reasoning, routed.reasoning);
        assert_eq!(streamed.content, routed.content);
        assert!(streamed.tool_calls.is_empty());
    }

    #[test]
    fn inline_atem_scans_client_stop_strings_blocking_and_char_by_char() {
        let tools = vec![weather_tool()];
        let stops = vec!["STOP_HERE".to_string()];

        // Unclosed `<atem:function_calls>` containing a client stop string must
        // stop cleanly in both blocking and 1-char streaming, setting `stopped`
        // and tripping the streaming `cancel_flag`.
        let unclosed = concat!(
            " to=user<|message|>Before ",
            "<atem:function_calls><atem:invoke name=\"get_weather\">",
            "<atem:parameter name=\"city\">TokyoSTOP_HERE_NEVER_EMIT",
        );
        let expected_unclosed = concat!(
            "Before ",
            "<atem:function_calls><atem:invoke name=\"get_weather\">",
            "<atem:parameter name=\"city\">Tokyo",
        );
        let blocking = route_blocking(unclosed, false, false, &stops, &tools, true, "length");
        assert!(
            blocking.stopped,
            "blocking InlineAtem must honor stop_strings"
        );
        assert_eq!(blocking.finish_reason, "stop");
        assert_eq!(blocking.content, expected_unclosed);
        assert!(
            !blocking.content.contains("STOP_HERE") && !blocking.content.contains("NEVER_EMIT")
        );
        assert!(blocking.tool_calls.is_empty());

        let cancel = Arc::new(AtomicBool::new(false));
        let mut st = MuseGlimmerStreamState::new_with_eos(
            false,
            false,
            stops.clone(),
            true,
            END_OF_TEXT_ID,
            Arc::clone(&cancel),
        );
        let mut streamed_content = String::new();
        for ch in unclosed.chars() {
            let mut buf = [0u8; 4];
            for d in st.feed_text(ch.encode_utf8(&mut buf)) {
                if let Delta::Content(c) = d {
                    streamed_content.push_str(&c);
                }
            }
        }
        assert!(
            st.is_stopped(),
            "streaming InlineAtem must stop on stop_strings"
        );
        assert!(
            cancel.load(Ordering::Acquire),
            "streaming InlineAtem stop must trip cancel_flag"
        );
        let mut finish_reason = String::new();
        for d in st.finish_text(&tools, "length") {
            match d {
                Delta::Content(c) => streamed_content.push_str(&c),
                Delta::Finish(r) => finish_reason = r,
                _ => {}
            }
        }
        assert_eq!(streamed_content, expected_unclosed);
        assert_eq!(finish_reason, "stop");

        // Closed `<atem:function_calls>...</atem:function_calls>` followed by a
        // client stop string must still parse the tool call cleanly and stop.
        let closed_then_stop = concat!(
            " to=user<|message|>Intro ",
            "<atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Osaka</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls>",
            " after STOP_HERE tail",
        );
        let blocking_closed =
            route_blocking(closed_then_stop, false, false, &stops, &tools, true, "stop");
        assert!(blocking_closed.stopped);
        assert_eq!(blocking_closed.content, "Intro  after ");
        assert_eq!(blocking_closed.tool_calls.len(), 1);
        assert_eq!(blocking_closed.tool_calls[0].function.name, "get_weather");

        let streamed_closed =
            reassemble_stream_char_by_char(closed_then_stop, false, false, stops, &tools);
        assert!(streamed_closed.stopped);
        assert_eq!(streamed_closed.content, blocking_closed.content);
        assert_eq!(streamed_closed.tool_calls.len(), 1);
        assert_eq!(
            streamed_closed.tool_calls[0].function,
            blocking_closed.tool_calls[0].function
        );
    }

    #[test]
    fn initial_thought_header_matches_only_self_and_thought_channels() {
        let _guard = TestServingGuard::with_thought_headers(
            true,
            vec![vec![328, 19_669], vec![328, 41, 156_037]],
        );
        assert!(is_initial_thought_header(&[328, 19_669]));
        assert!(is_initial_thought_header(&[328, 41, 156_037]));
        assert!(!is_initial_thought_header(&[]));
        assert!(!is_initial_thought_header(&[328, 76_976]));
        assert!(!is_initial_thought_header(&[328, 61_320, 42]));
        assert!(!is_initial_thought_header(&[328, 19_669, MESSAGE_ID, 5]));
        assert!(!is_initial_thought_header(&[328, 19_669, EOM_ID, 5]));
    }

    #[test]
    fn channel_close_tails_route_cleanly_for_user_tool_open_and_specific_tool() {
        let tools = vec![weather_tool()];

        // 1. Tool-open forced close (`<|eom|><|start|>assistant to`) followed by
        //    either `=get_weather<|message|>` or `=user<|message|>` parses cleanly.
        let tool_open_call = concat!(
            " to=self<|message|>Budget reached.<|eom|>",
            "<|start|>assistant to",
            "=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Kyoto</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eot|>",
        );
        let blocking_call = route_blocking(tool_open_call, true, false, &[], &tools, true, "stop");
        assert_eq!(blocking_call.reasoning.as_deref(), Some("Budget reached."));
        assert_eq!(blocking_call.content, "");
        assert_eq!(blocking_call.tool_calls.len(), 1);
        assert_eq!(blocking_call.tool_calls[0].function.name, "get_weather");
        assert_eq!(blocking_call.finish_reason, "tool_calls");
        let streamed_call =
            reassemble_stream_char_by_char(tool_open_call, true, false, vec![], &tools);
        assert_eq!(streamed_call.reasoning, blocking_call.reasoning);
        assert_eq!(streamed_call.content, blocking_call.content);
        assert_eq!(streamed_call.tool_calls.len(), 1);
        assert_eq!(
            streamed_call.tool_calls[0].function,
            blocking_call.tool_calls[0].function
        );

        let tool_open_user = concat!(
            " to=self<|message|>No tool needed.<|eom|>",
            "<|start|>assistant to",
            "=user<|message|>Direct answer.<|eot|>",
        );
        let blocking_user = route_blocking(tool_open_user, true, false, &[], &tools, true, "stop");
        assert_eq!(blocking_user.reasoning.as_deref(), Some("No tool needed."));
        assert_eq!(blocking_user.content, "Direct answer.");
        assert!(blocking_user.tool_calls.is_empty());
        assert_eq!(blocking_user.finish_reason, "stop");
        let streamed_user =
            reassemble_stream_char_by_char(tool_open_user, true, false, vec![], &tools);
        assert_eq!(streamed_user.content, blocking_user.content);
        assert_eq!(streamed_user.reasoning, blocking_user.reasoning);
    }

    #[test]
    fn header_turn_end_fallback_enforces_stop_strings() {
        let mut router = MuseGlimmerRouter::new(true, false, vec!["STOP_HERE".to_string()]);
        let mut deltas = router.feed("Answer: 42\nSTOP_HERE leaked secret<|eot|>");
        deltas.extend(router.finish(&[], "stop"));
        let content: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "Answer: 42\n");
        assert!(router.is_stopped());
    }
}
