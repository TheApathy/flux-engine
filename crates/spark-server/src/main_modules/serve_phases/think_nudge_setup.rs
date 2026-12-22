// SPDX-License-Identifier: AGPL-3.0-only

//! Resolve the thinking nudge (`FLUX_THINK_NUDGE`, default off; opt-in via
//! `FLUX_THINK_NUDGE=on` for qualified Qwen3.8 targets) for the model being
//! loaded. The result seeds the runtime settings, whose request snapshots carry
//! the config to the scheduler, so a swap to an unsupported model, or a
//! relaunch with `FLUX_THINK_NUDGE=off`, turns it off.

use anyhow::Result;

use crate::scheduler::think_nudge::{self, NewlineClass, ThinkNudgeConfig, ThinkNudgePolicy};

/// What the load resolved, for the runtime settings (`think_nudge.*`).
pub(crate) struct ThinkNudgeSetup {
    /// The token tables, built for every supported model whether or not the
    /// nudge is on at launch, so it can be turned on at runtime. `None`: the
    /// model does not support the nudge.
    pub(crate) tables: Option<ThinkNudgeConfig>,
    /// The launch policy, `None` when `FLUX_THINK_NUDGE` is off.
    pub(crate) startup_policy: Option<ThinkNudgePolicy>,
    /// A launch setting named the nudge (on, or tuned).
    pub(crate) set_at_startup: bool,
}

/// Whether thinking nudges and budget-close sequences apply to the loaded model.
///
/// `ModelCapabilities::supports_thinking` is currently only `true` for SSM /
/// Mamba-2 architectures, whereas pure-attention reasoning models such as
/// Muse Glimmer 1.5 and DeepSeek-V4.1 declare thinking support via
/// `MODEL.toml` (`thinking_default = true`) and/or a reasoning parser.
#[must_use]
pub(crate) const fn resolve_nudge_thinking_support(
    capability_supports_thinking: bool,
    behavior_thinking_default: bool,
    has_reasoning_parser: bool,
) -> bool {
    capability_supports_thinking || behavior_thinking_default || has_reasoning_parser
}

/// `structural` are ids a nudge must never contain (EOS, think and tool-call
/// delimiters). A malformed setting is a startup error.
pub(crate) fn configure_think_nudge(
    tokenizer: &crate::tokenizer::ChatTokenizer,
    target_model: &str,
    supports_thinking: bool,
    structural: &[u32],
) -> Result<ThinkNudgeSetup> {
    let set_at_startup = think_nudge::env_setting("THINK_NUDGE")?.is_some();
    let policy = think_nudge::parse_settings(think_nudge::env_setting)?;
    let qualified = supports_thinking && think_nudge::model_supported(target_model);
    if !qualified {
        if policy.is_some() {
            tracing::warn!(
                "FLUX_THINK_NUDGE=on is ignored for '{target_model}': the nudge is \
                 qualified for qwen3.8-flash-next, qwen4-35b-a3b, qwen3.8-27b, \
                 deepseek-v4.1, and muse-glimmer-1.5-30b only"
            );
        }
        return Ok(ThinkNudgeSetup {
            tables: None,
            startup_policy: None,
            set_at_startup,
        });
    }
    let vocab = tokenizer.inner().get_vocab_size(true);
    let mut newline = Vec::with_capacity(vocab);
    for id in 0..vocab as u32 {
        let class = tokenizer
            .decode(&[id])
            .map(|text| NewlineClass::of(&text))
            .unwrap_or(NewlineClass::Other);
        newline.push(class as u8);
    }
    let tables = ThinkNudgeConfig::build(
        policy.clone().unwrap_or_default(),
        |text| tokenizer.encode(text),
        newline,
        structural,
    )?;
    if let Some(policy) = &policy {
        tracing::info!(
            min_tokens = policy.min_tokens,
            window = policy.window,
            rate = policy.rate,
            max_per_turn = policy.max_nudges,
            nudge1_tokens = tables.tokens(0, false).len(),
            nudge2_tokens = tables.tokens(1, false).len(),
            "Thinking nudge ENABLED (FLUX_THINK_NUDGE=on): injects a commit sentence into \
             circling thinking; never closes thinking or stops generation"
        );
    }
    Ok(ThinkNudgeSetup {
        tables: Some(tables),
        startup_policy: policy,
        set_at_startup,
    })
}

/// Resolve and install the thinking-budget nudge (`FLUX_THINK_BUDGET_NUDGE`,
/// default on) for the model being loaded. Qualified for the same model
/// families as the repetition nudge; other models keep the bare forced
/// `</think>`. A malformed setting is a startup error.
pub(crate) fn configure_think_budget_nudge(
    tokenizer: &crate::tokenizer::ChatTokenizer,
    target_model: &str,
    supports_thinking: bool,
    structural: &[u32],
) -> Result<()> {
    use crate::scheduler::think_budget_nudge::{self as budget, BUDGET_NUDGE_TEXT};
    let raw = think_nudge::env_setting("THINK_BUDGET_NUDGE")?;
    let enabled = budget::parse_enabled(raw.as_deref())?;
    let qualified = supports_thinking && think_nudge::model_supported(target_model);
    if target_model == "muse-glimmer-1.5-30b" && supports_thinking {
        let user_close_tail = crate::muse_glimmer::build_channel_close_tail(tokenizer)?;
        let tool_open_tail = crate::muse_glimmer::build_tool_open_channel_close_tail(tokenizer)?;
        let nudge_prefix: Option<std::sync::Arc<[u32]>> = if enabled && qualified {
            let mut nudge_forbidden = structural.to_vec();
            nudge_forbidden.extend_from_slice(&[
                crate::muse_glimmer::EOM_ID,
                crate::muse_glimmer::START_ID,
                crate::muse_glimmer::MESSAGE_ID,
            ]);
            let nudge_ids =
                budget::validate_tokens(tokenizer.encode(BUDGET_NUDGE_TEXT)?, &nudge_forbidden)?;
            Some(nudge_ids)
        } else {
            None
        };
        let user_close_arc: std::sync::Arc<[u32]> = std::sync::Arc::from(user_close_tail);
        let tool_open_arc: std::sync::Arc<[u32]> = std::sync::Arc::from(tool_open_tail);
        tracing::info!(
            enabled,
            qualified,
            nudge_prefix_tokens = nudge_prefix.as_ref().map_or(0, |t| t.len()),
            user_close_tokens = user_close_arc.len(),
            tool_open_close_tokens = tool_open_arc.len(),
            "Thinking-budget channel close (muse-glimmer): {}",
            if nudge_prefix.is_some() {
                "answer-now nudge + request-aware <|eom|><|start|>assistant to[=user|=tool]<|message|>"
            } else {
                "bare request-aware <|eom|><|start|>assistant to[=user|=tool]<|message|>"
            }
        );
        budget::install_channel_close_with_tool_open(
            nudge_prefix,
            user_close_arc,
            Some(tool_open_arc),
        );
        return Ok(());
    }
    let tokens = if enabled && qualified {
        Some(budget::validate_tokens(
            tokenizer.encode(BUDGET_NUDGE_TEXT)?,
            structural,
        )?)
    } else {
        None
    };
    tracing::info!(
        enabled,
        qualified,
        nudge_tokens = tokens.as_ref().map_or(0, |t| t.len()),
        "Thinking-budget nudge: {}",
        if tokens.is_some() {
            "a budget-forced </think> is preceded by an answer-now sentence"
        } else {
            "off; a budget-forced </think> is injected bare"
        }
    );
    budget::install(tokens);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_nudge_thinking_support_covers_non_ssm_reasoning_models() {
        // Pure-attention reasoning models (Muse Glimmer 1.5, DeepSeek-V4.1) have
        // capability_supports_thinking=false, but declare thinking_default and/or a
        // reasoning parser; they MUST qualify for budget-close & thinking nudges.
        assert!(resolve_nudge_thinking_support(false, true, false));
        assert!(resolve_nudge_thinking_support(false, false, true));
        assert!(resolve_nudge_thinking_support(false, true, true));
        // SSM / Mamba-2 models continue to qualify via capability bit.
        assert!(resolve_nudge_thinking_support(true, false, false));
        // Non-thinking models remain disabled.
        assert!(!resolve_nudge_thinking_support(false, false, false));
    }
}
