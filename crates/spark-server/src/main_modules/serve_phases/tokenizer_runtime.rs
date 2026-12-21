// SPDX-License-Identifier: AGPL-3.0-only

//! Tokenizer-derived runtime: vocab cap, reasoning parser, think tokens,
//! ChatML im_start hard-stop, reflection suppression, tool-call open/close
//! tokens, and the XGrammar engine.

use atlas_core::config::ModelConfig;

use crate::cli;

/// Pure-CPU tokenizer artifacts precomputed on a background thread during
/// GPU init and weight loading so startup avoids parsing `tokenizer.json`
/// twice and hides ~0.7–0.8 s of mask + XGrammar construction off the critical
/// path. Never mutates process globals on the worker thread.
pub(crate) struct PreparedTokenizerArtifacts {
    numeric_mask: Vec<bool>,
    numeric_count: usize,
    boundary_mask: Vec<bool>,
    boundary_count: usize,
    code_fence_tokens: Vec<u32>,
    grammar_engine: Option<crate::grammar::GrammarEngine>,
    grammar_error: Option<String>,
}

pub(crate) struct PreparedTokenizer {
    pub(crate) tokenizer: crate::tokenizer::ChatTokenizer,
    pub(crate) tokenizer_vocab: usize,
    artifacts: PreparedTokenizerArtifacts,
}

impl PreparedTokenizer {
    pub(crate) fn into_parts(
        self,
    ) -> (crate::tokenizer::ChatTokenizer, PreparedTokenizerArtifacts) {
        (self.tokenizer, self.artifacts)
    }
}

struct VocabMasks {
    numeric_mask: Vec<bool>,
    numeric_count: usize,
    boundary_mask: Vec<bool>,
    boundary_count: usize,
    code_fence_tokens: Vec<u32>,
}

/// Returns `true` when one decoded vocab token contains an odd number of
/// triple-backtick markdown fences (`"```"`), so emitting it flips fence parity
/// (covers `o200k` variants such as `"```"`, `"```\n"`, `"\n```\n"`, `"```python"`
/// while leaving paired `"``````"` neutral).
fn is_code_fence_text(s: &str) -> bool {
    !s.matches("```").count().is_multiple_of(2)
}

fn build_vocab_masks(tokenizer: &crate::tokenizer::ChatTokenizer) -> VocabMasks {
    let vocab_size = tokenizer.inner().get_vocab_size(true);
    let mut numeric_mask = vec![false; vocab_size];
    let mut numeric_count = 0usize;
    let mut boundary_mask = vec![false; vocab_size];
    let mut boundary_count = 0usize;
    let mut code_fence_tokens = Vec::new();
    let is_boundary = |s: &str| -> bool {
        let trimmed = s.trim_end_matches([' ', '\t', '"', '\'', ')', ']', '}', '\r']);
        match trimmed.chars().last() {
            Some('\n') => true,
            Some('.') | Some('!') | Some('?') => true,
            _ => s.ends_with('\n'),
        }
    };
    for id in 0..vocab_size {
        if let Ok(s) = tokenizer.decode_with_special(&[id as u32])
            && !s.is_empty()
        {
            let body = s.strip_prefix(' ').unwrap_or(&s);
            if !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()) {
                numeric_mask[id] = true;
                numeric_count += 1;
            }
            if is_boundary(&s) {
                boundary_mask[id] = true;
                boundary_count += 1;
            }
            if is_code_fence_text(&s) {
                code_fence_tokens.push(id as u32);
            }
        }
    }
    VocabMasks {
        numeric_mask,
        numeric_count,
        boundary_mask,
        boundary_count,
        code_fence_tokens,
    }
}

/// Spawn pure-CPU tokenizer loading, single-pass vocab mask classification,
/// and XGrammar initialization on a background thread so they overlap with
/// CUDA initialization and NVMe weight loading.
pub(crate) fn spawn_tokenizer_prep(
    model_dir: std::path::PathBuf,
    eos_tokens: Vec<u32>,
    supports_thinking: bool,
    model_type: String,
    config_vocab_size: usize,
) -> anyhow::Result<std::thread::JoinHandle<anyhow::Result<PreparedTokenizer>>> {
    let handle = std::thread::Builder::new()
        .name("tokenizer-prep".into())
        .spawn(move || -> anyhow::Result<PreparedTokenizer> {
            let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
                &model_dir,
                eos_tokens[0],
                supports_thinking,
                &model_type,
                Some(std::path::Path::new(".")),
            )?;
            let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
            let masks = build_vocab_masks(&tokenizer);

            // GLM-5.3 overrides `config.vocab_size` to physical rows after
            // payload inspection, so defer its XGrammar build to the main
            // thread. Every other model knows its exact capped vocab size now.
            let (grammar_engine, grammar_error) = if model_type == "glm5_next" {
                (None, None)
            } else {
                let effective_vocab = if tokenizer_vocab > 0 && tokenizer_vocab < config_vocab_size
                {
                    tokenizer_vocab
                } else {
                    config_vocab_size
                };
                let mut stop_ids: Vec<i32> = eos_tokens.iter().map(|&id| id as i32).collect();
                if let Some(im_start_id) = tokenizer
                    .encode("<|im_start|>")
                    .ok()
                    .and_then(|ids| (ids.len() == 1).then_some(ids[0]))
                    && !stop_ids.contains(&(im_start_id as i32))
                {
                    stop_ids.push(im_start_id as i32);
                }
                match crate::grammar::GrammarEngine::from_tokenizer(
                    tokenizer.inner(),
                    Some(effective_vocab),
                    &stop_ids,
                ) {
                    Ok(engine) => (Some(engine), None),
                    Err(e) => (None, Some(e.to_string())),
                }
            };

            Ok(PreparedTokenizer {
                tokenizer,
                tokenizer_vocab,
                artifacts: PreparedTokenizerArtifacts {
                    numeric_mask: masks.numeric_mask,
                    numeric_count: masks.numeric_count,
                    boundary_mask: masks.boundary_mask,
                    boundary_count: masks.boundary_count,
                    code_fence_tokens: masks.code_fence_tokens,
                    grammar_engine,
                    grammar_error,
                },
            })
        })
        .map_err(|e| anyhow::anyhow!("failed to spawn tokenizer preparation thread: {e}"))?;
    Ok(handle)
}

pub(crate) struct TokenizerRuntime {
    pub(crate) reasoning_parser_box: Option<Box<dyn crate::reasoning_parser::ReasoningParser>>,
    pub(crate) think_end_token: Option<u32>,
    pub(crate) think_start_token: Option<u32>,
    /// Token ID for a markdown code fence (```). Used to suppress the
    /// confidence-based thinking early-stop (F2) while the model is
    /// productively emitting a fenced code block inside `<think>`:
    /// code tokens are near-deterministic (top-1 prob ≥ 0.95 for long
    /// runs) but that is NOT a "done reasoning" signal. `None` =
    /// tokenizer has no atomic fence token → guard disabled (fail-open,
    /// F2 keeps its prior behaviour).
    pub(crate) code_fence_token: Option<u32>,
    pub(crate) reflection_suppress_ids: Vec<u32>,
    pub(crate) tool_call_start_token: Option<u32>,
    pub(crate) tool_call_end_token: Option<u32>,
    pub(crate) grammar_engine: Option<crate::grammar::GrammarEngine>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_tokenizer_runtime(
    args: &cli::ServeArgs,
    ptx_set: &atlas_kernels::TargetPtxSet,
    config: &mut ModelConfig,
    tokenizer: &crate::tokenizer::ChatTokenizer,
    eos_tokens: &mut Vec<u32>,
    supports_thinking: bool,
    precomputed: Option<PreparedTokenizerArtifacts>,
) -> anyhow::Result<TokenizerRuntime> {
    use crate::{grammar, reasoning_parser};

    // Not for GLM-5.3 (`glm5_next`): the payload pads the embedding to 154,880
    // physical rows while tokenizer.json holds 154,856 tokens; capping here
    // would undo `serve_load`'s physical-vocab override and hand XGrammar a
    // truncated vocab size.
    let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
    if config.model_type != "glm5_next"
        && tokenizer_vocab > 0
        && tokenizer_vocab < config.vocab_size
    {
        tracing::info!(
            "Capping vocab_size from {} (config) to {} (tokenizer incl. special tokens)",
            config.vocab_size,
            tokenizer_vocab,
        );
        config.vocab_size = tokenizer_vocab;
    }

    let reasoning_parser_box: Option<Box<dyn reasoning_parser::ReasoningParser>> = {
        let defaults_toml = include_str!("../../../tool_defaults.toml");
        let defaults: toml::Value =
            toml::from_str(defaults_toml).unwrap_or(toml::Value::Table(Default::default()));
        let auto_format = defaults
            .get("reasoning")
            .and_then(|t| t.get(config.model_type.as_str()))
            .and_then(|s| s.as_str())
            .and_then(|s| s.parse::<reasoning_parser::ReasoningFormat>().ok());
        if let Some(fmt) = auto_format {
            let p = fmt.into_parser();
            tracing::info!(
                "Reasoning parser: {} (auto-detected from model_type '{}')",
                p.name(),
                config.model_type
            );
            Some(p)
        } else if supports_thinking {
            let p = reasoning_parser::ReasoningFormat::Qwen.into_parser();
            tracing::info!(
                "Reasoning parser: {} (default for thinking-capable model)",
                p.name()
            );
            Some(p)
        } else {
            None
        }
    };
    let think_end_token = reasoning_parser_box
        .as_ref()
        .and_then(|p| p.end_token_id(tokenizer));
    let think_start_tag = reasoning_parser_box
        .as_ref()
        .map_or("<think>", |p| p.start_tag());
    let think_start_token: Option<u32> = tokenizer
        .encode(think_start_tag)
        .ok()
        .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None });
    // Digit-normalized content-loop watchdog mask, Phase-C boundary-token mask,
    // and multi-variant markdown code-fence token table. Reuse single-pass masks
    // precomputed on the background tokenizer thread when available so startup
    // never pays 2×248K serial decodes after GPU build.
    let (code_fence_tokens, precomputed_grammar, precomputed_grammar_error) =
        if let Some(prep) = precomputed {
            let vocab_size = prep.numeric_mask.len();
            crate::scheduler::set_numeric_token_mask(std::sync::Arc::from(prep.numeric_mask));
            tracing::info!(
                "Numeric-token mask: {}/{vocab_size} ids classified \
                 as digit-runs (digit-normalized content-loop path active)",
                prep.numeric_count
            );
            crate::scheduler::set_boundary_token_mask(std::sync::Arc::from(prep.boundary_mask));
            tracing::info!(
                "Boundary-token mask: {}/{vocab_size} ids end in a \
                 newline / sentence boundary (rollback-to-boundary active)",
                prep.boundary_count
            );
            (
                prep.code_fence_tokens,
                prep.grammar_engine,
                prep.grammar_error,
            )
        } else {
            let masks = build_vocab_masks(tokenizer);
            let vocab_size = masks.numeric_mask.len();
            crate::scheduler::set_numeric_token_mask(std::sync::Arc::from(masks.numeric_mask));
            tracing::info!(
                "Numeric-token mask: {}/{vocab_size} ids classified \
                 as digit-runs (digit-normalized content-loop path active)",
                masks.numeric_count
            );
            crate::scheduler::set_boundary_token_mask(std::sync::Arc::from(masks.boundary_mask));
            tracing::info!(
                "Boundary-token mask: {}/{vocab_size} ids end in a \
                 newline / sentence boundary (rollback-to-boundary active)",
                masks.boundary_count
            );
            (masks.code_fence_tokens, None, None)
        };

    // Markdown code fence (```) tokens. Multi-variant BPE tokenizers like o200k
    // split open/close fences across distinct IDs (`1488`, `2223`, `6453`, etc.),
    // so register every odd-parity `"```"` vocab token alongside the canonical id.
    let code_fence_count = code_fence_tokens.len();
    let fallback_fence_token = code_fence_tokens.first().copied();
    crate::scheduler::set_code_fence_tokens(std::sync::Arc::from(code_fence_tokens));
    let code_fence_token: Option<u32> = tokenizer
        .encode("```")
        .ok()
        .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None })
        .or(fallback_fence_token);
    if let Some(fid) = code_fence_token {
        tracing::info!(
            "Code-fence token: {} (``` — fence guard active across {} vocab fence token(s))",
            fid,
            code_fence_count.max(1)
        );
    }

    // CFG jump-forward classification table (ATLAS_DFLASH_CFG_JF=1, default
    // off). Classifies every vocab id into a structural delimiter class
    // (open/close bracket, quote, triple-quote, colon, newline) so the DFlash
    // draft-splice path ([`scheduler::cfg_jump_forward`]) can force closing
    // delimiters into the draft chain by pure table lookup on the hot path.
    // Built ONLY when the flag is set (skips ~250K decodes otherwise). Fully
    // lossless: only changes what is proposed, never what is committed.
    if crate::scheduler::cfg_jf_enabled() {
        let vocab_size = tokenizer.inner().get_vocab_size(true);
        let decode = |id: u32| tokenizer.decode_with_special(&[id]).ok();
        let (table, structural) = crate::scheduler::build_delim_table(vocab_size, decode);
        crate::scheduler::set_delim_table(std::sync::Arc::from(table));
        let forced = crate::scheduler::build_forced_ids(vocab_size, |id| {
            tokenizer.decode_with_special(&[id]).ok()
        });
        crate::scheduler::set_forced_ids(std::sync::Arc::new(forced));
        tracing::info!(
            "CFG jump-forward: ENABLED — {structural}/{vocab_size} ids classified \
             as structural delimiters (ATLAS_DFLASH_CFG_JF=1, lossless draft splice)"
        );
    }

    if let Some(tid) = think_end_token {
        tracing::info!(
            "Thinking end token: {} ({})",
            tid,
            reasoning_parser_box.as_ref().unwrap().end_tag()
        );
    }
    if let Some(tid) = think_start_token {
        tracing::info!("Thinking start token: {tid} ({think_start_tag})");
    }

    let im_start_id: Option<u32> = tokenizer
        .encode("<|im_start|>")
        .ok()
        .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None });
    if let Some(id) = im_start_id {
        if !eos_tokens.contains(&id) {
            eos_tokens.push(id);
        }
        crate::scheduler::set_im_start_hard_stop(id);
        tracing::info!("ChatML role-boundary hard stop: <|im_start|> (id {id}) registered");
    }

    let reflection_mode = super::reflection_gate::parse_reflection_mode(
        std::env::var(super::reflection_gate::REFLECTION_ENV)
            .ok()
            .as_deref(),
    )?;
    let reflection_suppress_ids =
        super::reflection_gate::resolve_reflection_ids(reflection_mode, |word| {
            tokenizer.encode(word).ok()
        });
    tracing::info!(
        "{}",
        super::reflection_gate::reflection_receipt(reflection_mode, reflection_suppress_ids.len())
    );

    // Decoding-efficiency wave (all default-OFF, env-gated): hesitation
    // penalty (ATLAS_HESITATION_PENALTY), soft </think> exit bias
    // (ATLAS_THINK_EXIT_BIAS + ATLAS_THINK_SOFT_START), and adaptive thinking
    // budget (ATLAS_ADAPTIVE_THINK). With all vars unset this installs an
    // inert config and resolves NO hesitation ids — every apply site is a
    // no-op, so the committed token stream (and counting-eval md5) is
    // byte-identical. Only when a var is set does behaviour change, and then
    // it is OUTPUT-SHAPING (fewer thinking tokens), validated by eval quality.
    {
        let mut cfg = crate::scheduler::parse_think_efficiency_config(
            std::env::var("ATLAS_HESITATION_PENALTY").ok().as_deref(),
            std::env::var("ATLAS_THINK_EXIT_BIAS").ok().as_deref(),
            std::env::var("ATLAS_THINK_SOFT_START").ok().as_deref(),
            std::env::var("ATLAS_ADAPTIVE_THINK").ok().as_deref(),
        );
        // Build the hesitation id set only when the penalty is on (skips the
        // ~50 tokenizer encodes otherwise). Single-token variants only —
        // multi-token phrases can't be penalised at one logit position.
        if let Some(hesitation_penalty) = cfg.hesitation_penalty {
            cfg.hesitation_ids =
                crate::scheduler::build_hesitation_ids(|s| tokenizer.encode(s).ok());
            tracing::info!(
                "Hesitation penalty ENABLED (ATLAS_HESITATION_PENALTY={}): {} token IDs resolved",
                hesitation_penalty,
                cfg.hesitation_ids.len(),
            );
        }
        if let Some(bias) = cfg.think_exit_bias {
            tracing::info!(
                "Soft </think> exit bias ENABLED (ATLAS_THINK_EXIT_BIAS={bias}, \
                 soft_start={} tokens): linear ramp to budget",
                cfg.think_soft_start,
            );
        }
        if cfg.adaptive_think {
            tracing::info!(
                "Adaptive thinking budget ENABLED (ATLAS_ADAPTIVE_THINK=1): \
                 difficulty-scaled over first {} thinking tokens",
                crate::scheduler::ADAPTIVE_PROBE_TOKENS_LOG,
            );
        }
        crate::scheduler::set_think_efficiency_config(cfg);
    }

    let tool_call_format_name: Option<String> = args
        .tool_call_parser
        .clone()
        .or_else(|| {
            (!ptx_set.behavior.tool_call_parser.is_empty())
                .then(|| ptx_set.behavior.tool_call_parser.to_string())
        })
        .or_else(|| {
            let defaults: toml::Table = toml::from_str(include_str!("../../../tool_defaults.toml"))
                .expect("invalid tool_defaults.toml");
            defaults
                .get("model_type")
                .and_then(|t| t.as_table())
                .and_then(|t| t.get(config.model_type.as_str()))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        });
    let (tc_start_str, tc_end_str): (&str, &str) = match tool_call_format_name.as_deref() {
        Some("minimax_xml") => ("<minimax:tool_call>", "</minimax:tool_call>"),
        Some("gemma4") => ("<|tool_call>", "<tool_call|>"),
        Some("mistral") => ("[TOOL_CALLS]", ""),
        Some("dsml_v41") => ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
        Some("muse_glimmer") => ("<atem:function_calls>", "</atem:function_calls>"),
        _ => ("<tool_call>", "</tool_call>"),
    };
    let tool_call_start_token = tokenizer
        .encode(tc_start_str)
        .ok()
        .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None });
    if let Some(tid) = tool_call_start_token {
        tracing::info!("Tool call start token: {} ({})", tid, tc_start_str);
    } else if matches!(
        tool_call_format_name.as_deref(),
        Some("muse_glimmer" | "dsml_v41")
    ) {
        tracing::info!(
            "Tool call start delimiter {tc_start_str} is multi-token for {:?} — handled by channel/DSML router",
            tool_call_format_name.as_deref().unwrap_or("")
        );
    } else {
        tracing::warn!(
            "Tool call start token unresolved for {tc_start_str} — \
             require_tool_call / suppress / force-emit-after-think will be no-ops"
        );
    }
    let tool_call_end_token = if tc_end_str.is_empty() {
        None
    } else {
        tokenizer
            .encode(tc_end_str)
            .ok()
            .and_then(|ids| if ids.len() == 1 { Some(ids[0]) } else { None })
    };
    if let Some(tid) = tool_call_end_token {
        tracing::info!("Tool call end token: {} ({})", tid, tc_end_str);
    }

    let grammar_engine = if let Some(engine) = precomputed_grammar
        && engine.vocab_size() == config.vocab_size
    {
        tracing::info!(
            "Grammar engine initialized (vocab_size={}, vocab_type=auto-detected from tokenizer)",
            engine.vocab_size()
        );
        Some(engine)
    } else if let Some(err) = precomputed_grammar_error {
        tracing::warn!("Grammar engine init failed (constrained decoding disabled): {err}");
        None
    } else {
        let stop_ids: Vec<i32> = eos_tokens.iter().map(|&id| id as i32).collect();
        let model_vocab_size = Some(config.vocab_size);
        match grammar::GrammarEngine::from_tokenizer(tokenizer.inner(), model_vocab_size, &stop_ids)
        {
            Ok(engine) => {
                tracing::info!(
                    "Grammar engine initialized (vocab_size={}, vocab_type=auto-detected from tokenizer)",
                    engine.vocab_size()
                );
                Some(engine)
            }
            Err(e) => {
                tracing::warn!("Grammar engine init failed (constrained decoding disabled): {e}");
                None
            }
        }
    };

    Ok(TokenizerRuntime {
        reasoning_parser_box,
        think_end_token,
        think_start_token,
        code_fence_token,
        reflection_suppress_ids,
        tool_call_start_token,
        tool_call_end_token,
        grammar_engine,
    })
}

#[cfg(test)]
mod tests {
    use super::is_code_fence_text;

    #[test]
    fn code_fence_text_classifier_matches_o200k_variants_and_odd_parity() {
        for fence in ["```", "```\n", "\n```\n", "\n```", "```python", "````"] {
            assert!(is_code_fence_text(fence), "expected fence for {fence:?}");
        }
        for non_fence in ["", "`", "``", "`code`", "``````", "```\n```", "hello"] {
            assert!(
                !is_code_fence_text(non_fence),
                "expected non-fence for {non_fence:?}"
            );
        }
    }
}
