// SPDX-License-Identifier: AGPL-3.0-only

//! Reasoning parser — model-agnostic thinking/reasoning block detection.
//!
//! Each served model family delimits its chain-of-thought differently.
//! This module abstracts that behind the [`ReasoningParser`] trait so the
//! server can extract reasoning vs. final content for any model:
//!
//! | Format                  | Delimiters                  | Models |
//! |-------------------------|-----------------------------|--------|
//! | [`ReasoningFormat::Qwen`]       | `<think>` / `</think>`      | Qwen3.5/3.6/Next/VL |
//! | [`ReasoningFormat::DeepSeekR1`] | `<think>` / `</think>`      | Nemotron-H / Nano-3 / Super (`nano_v3`) |
//! | [`ReasoningFormat::MiniMax`]    | `<think>` / `</think>`      | MiniMax M2 / M2.7 |
//! | [`ReasoningFormat::Mistral`]    | `[THINK]` / `[/THINK]`      | Mistral Small 4 / Magistral |
//! | [`ReasoningFormat::Gemma4`]     | `<|channel>` / `<channel|>` | Gemma 4 (channel format) |
//!
//! The Qwen / DeepSeek-R1 / MiniMax families all use `<think>` tags with
//! the *same* extraction contract — the chat template injects the opening
//! tag into the prompt, so output begins inside the reasoning block — and
//! share one implementation, configured per-family with a distinct
//! identity. Mistral differs structurally: the model emits its own
//! `[THINK]`, so the parser does not assume an open block. Gemma 4 uses a
//! channel format entirely unlike `<think>` tags and has its own parser.
//!
//! Follows the same trait + enum + TOML-auto-detect pattern as
//! `ToolCallParser`.

mod parsers;
#[cfg(test)]
mod tests;

use std::str::FromStr;

use crate::tokenizer::ChatTokenizer;

/// Parses reasoning/thinking blocks from completed model output.
pub trait ReasoningParser: Send + Sync {
    /// Parser name for logging (e.g. `"qwen"`, `"deepseek_r1"`).
    fn name(&self) -> &str;

    /// Opening delimiter (e.g. `"<think>"`, `"[THINK]"`, `"<|channel>"`).
    fn start_tag(&self) -> &str;

    /// Closing delimiter (e.g. `"</think>"`, `"[/THINK]"`, `"<channel|>"`).
    fn end_tag(&self) -> &str;

    /// Whether the model's chat template injects the opening reasoning delimiter
    /// into the prompt so generation starts inside the thinking phase when
    /// `enable_thinking = true`.
    ///
    /// Returns `true` by default (Qwen, DeepSeek-R1, MiniMax, Muse Glimmer),
    /// and `false` for models that emit their own opening delimiter (Gemma 4
    /// `<|channel>` and Mistral `[THINK]`).
    fn prompt_opens_think(&self) -> bool {
        true
    }

    /// Strip any format-specific leading reasoning delimiter or channel role
    /// label (such as Gemma 4's `"thought\n"` / `"thought"` label or a
    /// non-special opening tag) from decoded reasoning text.
    fn strip_reasoning_prefix<'a>(&self, reasoning: &'a str) -> &'a str {
        reasoning
    }

    /// Resolve the end-of-thinking token ID from the tokenizer.
    /// Returns `None` if the end tag doesn't encode to a single token.
    fn end_token_id(&self, tokenizer: &ChatTokenizer) -> Option<u32> {
        let start_id = match tokenizer.encode(self.start_tag()) {
            Ok(ids) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        };
        crate::scheduler::set_prompt_thinking_mode(self.prompt_opens_think(), start_id);
        match tokenizer.encode(self.end_tag()) {
            Ok(ids) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        }
    }

    /// Split completed generation text into `(reasoning, content)`.
    ///
    /// `enable_thinking` is the resolved per-request thinking state.
    /// When `false` the reasoning is discarded (`None`); the answer is
    /// always returned in `content`.
    fn extract_thinking(&self, text: &str, enable_thinking: bool) -> (Option<String>, String);
}

/// Supported reasoning-block formats. One variant per model family — see
/// the module docs for the delimiter/contract of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningFormat {
    /// `<think>...</think>` — Qwen3 family.
    Qwen,
    /// `<think>...</think>` — DeepSeek-R1 / NVIDIA Nemotron (`nano_v3`).
    DeepSeekR1,
    /// `<think>...</think>` — MiniMax M2 / M2.7.
    MiniMax,
    /// `[THINK]...[/THINK]` — Mistral / Magistral.
    Mistral,
    /// `<|channel>thought ... <channel|> ...` — Gemma 4 channel format.
    Gemma4,
    /// `<|start|>assistant to=self<|message|>...<|eom|>` — Meta Muse Glimmer 1.5 channel format.
    MuseGlimmer,
}

impl FromStr for ReasoningFormat {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "qwen" | "qwen3" => Ok(Self::Qwen),
            "deepseek_r1" | "deepseek" | "nemotron" | "nemotron_h" | "nano_v3" => {
                Ok(Self::DeepSeekR1)
            }
            "minimax" | "minimax_m2" => Ok(Self::MiniMax),
            "mistral" => Ok(Self::Mistral),
            "gemma4" | "gemma" => Ok(Self::Gemma4),
            "muse_glimmer" | "glimmer" => Ok(Self::MuseGlimmer),
            other => Err(format!(
                "Unknown reasoning parser '{other}'. Supported: qwen, \
                 deepseek_r1, minimax, mistral, gemma4, muse_glimmer"
            )),
        }
    }
}

impl ReasoningFormat {
    /// Create a boxed parser for this format.
    pub fn into_parser(self) -> Box<dyn ReasoningParser> {
        parsers::build(self)
    }
}

/// Strip Gemma 4's leading `<|channel>` opening tag (if decoded literally)
/// and `"thought\r\n"` / `"thought\n"` / exact `"thought"` channel role label
/// from a decoded reasoning body without touching ordinary words like
/// `"thoughtful"`.
#[must_use]
pub fn strip_gemma4_thought_prefix(text: &str) -> &str {
    let rem = text.strip_prefix("<|channel>").unwrap_or(text);
    if let Some(after) = rem.strip_prefix("thought\r\n") {
        after
    } else if let Some(after) = rem.strip_prefix("thought\n") {
        after
    } else if rem == "thought" || rem == "thought\r" {
        ""
    } else {
        rem
    }
}
