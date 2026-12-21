// SPDX-License-Identifier: AGPL-3.0-only
//
// Jinja template helpers for ChatTokenizer. Free fns split out of
// chat_impl.rs to keep the parent under 500 LoC.

use anyhow::{Context, Result};
use std::path::Path;

pub(super) const TEMPLATE_OVERRIDE_DIR: &str = "jinja-templates";

/// HF's chat-template `tojson`: `json.dumps(x, ensure_ascii=False, indent=None,
/// separators=None, sort_keys=False)`, the same keywords accepted (and an
/// `indent` positional, as Jinja's own filter takes).
fn hf_tojson(
    value: &minijinja::Value,
    indent: Option<minijinja::Value>,
    kwargs: minijinja::value::Kwargs,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    use minijinja::{Error, ErrorKind};
    let bad = |m: String| Error::new(ErrorKind::InvalidOperation, m);
    let indent = match kwargs.get::<Option<minijinja::Value>>("indent")?.or(indent) {
        None => None,
        Some(v) if v.is_none() || v.is_undefined() => None,
        // Python: an int n is n spaces (n <= 0 -> newlines only), a str is used as is.
        Some(v) => Some(match v.as_str() {
            Some(s) => s.to_string(),
            None => {
                let n = i64::try_from(v.clone())
                    .map_err(|_| bad(format!("tojson: indent must be an int or str, got {v}")))?;
                " ".repeat(n.max(0) as usize)
            }
        }),
    };
    let separators = match kwargs.get::<Option<Vec<String>>>("separators")? {
        None => None,
        Some(s) if s.len() == 2 => Some((s[0].clone(), s[1].clone())),
        Some(s) => return Err(bad(format!("tojson: separators must be a pair, got {s:?}"))),
    };
    let opts = crate::pyjson::DumpOpts {
        ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
        indent,
        separators,
        sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    let json = serde_json::to_value(value)
        .map_err(|e| bad(format!("tojson: value is not JSON-serialisable: {e}")))?;
    Ok(minijinja::Value::from_safe_string(
        crate::pyjson::dumps_with(&json, &opts),
    ))
}

/// Resolve the template source without letting the stale dense-Qwen override
/// hide a newer checkpoint contract.  Qwen3.5/3.6 retain the override (and
/// therefore their established prompt bytes); a dense `qwen3_5` checkpoint
/// that declares both Qwen3.8-only controls gets its own template.
pub(super) fn select_chat_template(
    model_type: &str,
    override_tmpl: Option<String>,
    checkpoint_tmpl: Option<String>,
    supports_thinking: bool,
) -> (String, bool) {
    let checkpoint_is_qwen38 = model_type == "qwen3_5"
        && checkpoint_tmpl
            .as_deref()
            .is_some_and(has_qwen38_reasoning_effort_contract);
    if checkpoint_is_qwen38 {
        tracing::info!(
            "Using checkpoint-owned dense-Qwen template (native reasoning_effort/preserve_thinking contract)"
        );
        return (checkpoint_tmpl.expect("checked Some above"), true);
    }
    let selected = if let Some(t) = override_tmpl {
        t
    } else if let Some(t) = checkpoint_tmpl {
        t
    } else {
        tracing::warn!("No chat template found — using default ChatML");
        return (default_chatml_template(supports_thinking), false);
    };
    // Flash-Next (qwen4_exp) ships the same `xhigh | medium | low` contract.
    // Keep the existing override precedence, but forward the request's effort
    // when the selected template consumes it; otherwise every effort rendered
    // the template's xhigh default.
    let qwen4_effort = model_type == "qwen4_exp" && has_qwen38_reasoning_effort_contract(&selected);
    (selected, qwen4_effort)
}

fn has_qwen38_reasoning_effort_contract(template: &str) -> bool {
    template.contains("resolved_reasoning_effort") && template.contains("preserve_thinking")
}

pub(super) fn has_qwen4_reasoning_effort_contract(template: &str) -> bool {
    template.contains("Supported efforts are xhigh, high, low and off")
        && template.contains("preserve_thinking")
}

pub(super) fn has_muse_glimmer_reasoning_effort_contract(template: &str) -> bool {
    template.contains("Expected one of: low, medium, high, xhigh.")
}

/// Build a precompiled minijinja Environment from the chat template.
/// Leaks the template string to 'static — acceptable since one ChatTokenizer
/// lives for the entire server lifetime.
pub(super) fn build_jinja_env(chat_template: &str) -> Result<minijinja::Environment<'static>> {
    let template_static: &'static str = Box::leak(chat_template.to_string().into_boxed_str());
    let mut env = minijinja::Environment::new();
    let syntax = minijinja::syntax::SyntaxConfig::builder()
        .lstrip_blocks(true)
        .trim_blocks(true)
        .build()?;
    env.set_syntax(syntax);

    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_filter("rtrim", |s: String| -> String {
        s.trim_end_matches('\n').to_string()
    });
    env.add_filter("ltrim", |s: String| -> String {
        s.trim_start_matches('\n').to_string()
    });
    env.add_filter("split_first", |s: String, sep: String| -> String {
        s.split(&sep).next().unwrap_or("").to_string()
    });
    env.add_filter("split_last", |s: String, sep: String| -> String {
        s.rsplit(&sep).next().unwrap_or("").to_string()
    });
    // HF transformers replaces Jinja's `tojson` with `json.dumps(x,
    // ensure_ascii=False, indent=None, separators=None, sort_keys=False)`
    // (chat_template_utils._compile_jinja_template), so tool schemas render
    // in the request's key order with `", "`/`": "` separators. minijinja's
    // built-in is compact and escapes HTML characters; templates were written
    // against HF's.
    env.add_filter("tojson", hf_tojson);

    // F76 (2026-04-29): bridge Python-style `.items()` / `.keys()` /
    // `.values()` methods on Maps to the corresponding minijinja
    // filters. MiniMax M2.7's chat_template.jinja line 112 calls
    // `_args.items()` on the tool_call arguments dict; without this
    // callback minijinja raises `UnknownMethod: map has no method
    // named items` and the second turn of every tool-use
    // conversation 500's. The callback only fires on
    // `UnknownMethod` errors, so it is a no-cost compat layer.
    //
    // Also bridges Python-style `str.split(sep)` to the minijinja
    // `split` filter. Gemma-4's chat template calls `text.split('<channel|>')`
    // and `part.split('<|channel>')` inside its `strip_thinking` macro
    // (gemma4.jinja:143/145). minijinja has no `.split()` *method* on
    // strings — only a filter — so every assistant (model-role) turn
    // raised `UnknownMethod: string has no method named split`. The
    // existing `convert_python_jinja_to_minijinja` text-rewrites only
    // cover the literal `.split('<think>')`/`.split('</think>')`
    // patterns; this callback makes `.split()` work for any separator.
    env.set_unknown_method_callback(
        |state, value, method, args| -> Result<minijinja::Value, minijinja::Error> {
            use minijinja::value::{ValueKind, from_args};
            if value.kind() == ValueKind::String {
                match method {
                    "split" => {
                        // Python `str.split(sep)` → minijinja `split` filter.
                        // The separator is forwarded verbatim; an absent
                        // separator falls through to the filter's default
                        // (whitespace split), matching Python semantics.
                        let (sep,): (Option<minijinja::Value>,) = from_args(args)?;
                        let mut filter_args = vec![value.clone()];
                        if let Some(sep) = sep {
                            filter_args.push(sep);
                        }
                        return state.apply_filter("split", &filter_args);
                    }
                    // Python `str.find/rfind/replace/strip()` (upstream's
                    // bridge). GLM-5.3's template calls `content.strip()` on
                    // every assistant history turn. These only fire where
                    // minijinja would otherwise raise UnknownMethod, so no
                    // template that renders today changes.
                    "find" | "rfind" => {
                        let (needle,): (String,) = from_args(args)?;
                        let haystack = value.as_str().unwrap_or_default();
                        let idx = if method == "find" {
                            haystack.find(&needle)
                        } else {
                            haystack.rfind(&needle)
                        }
                        // Return Python/Unicode character index, not UTF-8 byte offset,
                        // so subsequent Jinja string slicing (`s[idx:]`) matches Python
                        // on CJK, emoji, and accented text.
                        .map(|byte_idx| haystack[..byte_idx].chars().count() as i64)
                        .unwrap_or(-1);
                        return Ok(minijinja::Value::from(idx));
                    }
                    "replace" => {
                        let (from, to): (String, String) = from_args(args)?;
                        let s = value.as_str().unwrap_or_default().replace(&from, &to);
                        return Ok(minijinja::Value::from(s));
                    }
                    "strip" => {
                        let _: () = from_args(args)?;
                        let s = value.as_str().unwrap_or_default().trim().to_string();
                        return Ok(minijinja::Value::from(s));
                    }
                    _ => {}
                }
            }
            if value.kind() == ValueKind::Map {
                match method {
                    "items" => {
                        let _: () = from_args(args)?;
                        return state.apply_filter("items", std::slice::from_ref(value));
                    }
                    "keys" => {
                        let _: () = from_args(args)?;
                        let keys: Vec<minijinja::Value> = value.try_iter()?.collect();
                        return Ok(minijinja::Value::from(keys));
                    }
                    "values" => {
                        let _: () = from_args(args)?;
                        let values: Vec<minijinja::Value> = value
                            .try_iter()?
                            .map(|k| value.get_item(&k))
                            .collect::<Result<_, _>>()?;
                        return Ok(minijinja::Value::from(values));
                    }
                    "get" => {
                        let (key, default): (minijinja::Value, Option<minijinja::Value>) =
                            from_args(args)?;
                        return Ok(value
                            .get_item(&key)
                            .ok()
                            .filter(|v| !v.is_undefined())
                            .unwrap_or_else(|| default.unwrap_or(minijinja::Value::UNDEFINED)));
                    }
                    _ => {}
                }
            }
            Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod))
        },
    );

    env.add_template("chat", template_static)
        .context("Failed to compile Jinja chat template")?;
    Ok(env)
}

/// The repo's `jinja-templates/` compiled into the binary, as `(relative path, text)`.
///
/// The override lookup used to be relative to the process CWD only, so the template a model
/// served depended on where `spark` was launched from: from a checkout that has
/// `glm5_next.jinja`, GLM-5.3 got the Atlas template (native image triplet), and from anywhere
/// else it got the checkpoint's text-only one, which renders images as a refusal. Same binary,
/// different prompts. The embedded copy is the last fallback, so an explicit directory still
/// wins and a checkout still overrides (for template development).
const EMBEDDED_TEMPLATES: &[(&str, &str)] = &[
    (
        "gemma4.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/gemma4.jinja"
        )),
    ),
    (
        "glm5_next.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/glm5_next.jinja"
        )),
    ),
    (
        "mistral.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/mistral.jinja"
        )),
    ),
    (
        "nemotron_h.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/nemotron_h.jinja"
        )),
    ),
    (
        "qwen3_5.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/qwen3_5.jinja"
        )),
    ),
    (
        "qwen3_5_moe.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/qwen3_5_moe.jinja"
        )),
    ),
    (
        "openai/qwen3_5_moe.jinja",
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/openai/qwen3_5_moe.jinja"
        )),
    ),
];

/// Candidate override files for `rel` (e.g. `qwen3_5.jinja`, `openai/x.jinja`):
/// `$ATLAS_TEMPLATE_DIR`, then `<repo_root>/jinja-templates`, then `./jinja-templates`.
fn override_candidates(rel: &str, repo_root: Option<&Path>) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Some(dir) = std::env::var_os("ATLAS_TEMPLATE_DIR") {
        out.push(std::path::PathBuf::from(dir).join(rel));
    }
    if let Some(r) = repo_root {
        out.push(r.join(TEMPLATE_OVERRIDE_DIR).join(rel));
    }
    out.push(std::path::PathBuf::from(TEMPLATE_OVERRIDE_DIR).join(rel));
    out
}

/// Read the first existing override for `rel`, else the embedded copy.
fn read_override(rel: &str, repo_root: Option<&Path>) -> Option<(String, String)> {
    for candidate in override_candidates(rel, repo_root) {
        if candidate.exists() {
            match std::fs::read_to_string(&candidate) {
                Ok(raw) => return Some((raw, candidate.display().to_string())),
                Err(e) => tracing::warn!(
                    "Failed to read override template {}: {e}",
                    candidate.display()
                ),
            }
        }
    }
    EMBEDDED_TEMPLATES
        .iter()
        .find(|(name, _)| *name == rel)
        .map(|(name, text)| {
            (
                (*text).to_string(),
                format!("<embedded>/jinja-templates/{name}"),
            )
        })
}

/// Try loading an override template from jinja-templates/{model_type}.jinja.
pub(super) fn load_override_template(model_type: &str, repo_root: Option<&Path>) -> Option<String> {
    let (raw, from) = read_override(&format!("{model_type}.jinja"), repo_root)?;
    let converted = convert_python_jinja_to_minijinja(&raw);
    tracing::info!(
        "Using override Jinja template from {from} ({} chars)",
        converted.len()
    );
    Some(converted)
}

/// Try loading an OpenAI-variant template from jinja-templates/openai/{model_type}.jinja.
pub(super) fn load_openai_template(model_type: &str, repo_root: Option<&Path>) -> Option<String> {
    read_override(&format!("openai/{model_type}.jinja"), repo_root)
        .map(|(raw, _)| convert_python_jinja_to_minijinja(&raw))
}

/// Load template from tokenizer_config.json or standalone chat_template.jinja
/// in `model_dir` (falling back to `model_dir/tokenizer-compat/` for Qwen4
/// checkpoints that ship tiktoken at root and HF Jinja compat in a subdir).
pub(super) fn load_config_template(model_dir: &Path) -> Result<Option<String>> {
    for candidate_dir in [model_dir, &model_dir.join("tokenizer-compat")] {
        let config_path = candidate_dir.join("tokenizer_config.json");
        if config_path.exists() {
            let config_json = std::fs::read_to_string(&config_path)
                .with_context(|| format!("Failed to read {}", config_path.display()))?;
            let config: serde_json::Value = serde_json::from_str(&config_json)
                .with_context(|| format!("Failed to parse {}", config_path.display()))?;
            if let Some(t) = config.get("chat_template").and_then(|v| v.as_str()) {
                let converted = convert_python_jinja_to_minijinja(t);
                tracing::info!(
                    "Loaded Jinja chat template from {} ({} chars)",
                    config_path.display(),
                    converted.len()
                );
                return Ok(Some(converted));
            }
        }
        let jinja_path = candidate_dir.join("chat_template.jinja");
        if jinja_path.exists() {
            let raw = std::fs::read_to_string(&jinja_path)
                .with_context(|| format!("Failed to read {}", jinja_path.display()))?;
            let converted = convert_python_jinja_to_minijinja(&raw);
            tracing::info!(
                "Loaded standalone {} ({} chars)",
                jinja_path.display(),
                converted.len()
            );
            return Ok(Some(converted));
        }
    }
    Ok(None)
}

/// The `bos_token` string from tokenizer_config.json (plain string or an
/// AddedToken object). Templates such as Gemma 4 open with `{{ bos_token }}`;
/// without it in the render context they silently drop BOS. Empty when absent.
pub(super) fn load_bos_token(model_dir: &Path) -> String {
    load_config_special_token(model_dir, "bos_token")
}

/// The `eos_token` string from tokenizer_config.json (plain string or an
/// AddedToken object). Empty when absent (caller may fall back to `id_to_token`).
pub(super) fn load_eos_token(model_dir: &Path) -> String {
    load_config_special_token(model_dir, "eos_token")
}

fn load_config_special_token(model_dir: &Path, key: &str) -> String {
    for candidate_dir in [model_dir, &model_dir.join("tokenizer-compat")] {
        let Ok(text) = std::fs::read_to_string(candidate_dir.join("tokenizer_config.json")) else {
            continue;
        };
        let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let tok = special_token_from_config(&config, key);
        if !tok.is_empty() {
            return tok;
        }
    }
    String::new()
}

#[cfg(test)]
pub(super) fn bos_token_from_config(config: &serde_json::Value) -> String {
    special_token_from_config(config, "bos_token")
}

fn special_token_from_config(config: &serde_json::Value, key: &str) -> String {
    match config.get(key) {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Object(o)) => o
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

/// Default ChatML template for models without tokenizer_config.json.
/// Always includes an empty system block if no system message (required by Nemotron-H).
pub(super) fn default_chatml_template(supports_thinking: bool) -> String {
    let gen_prompt = if supports_thinking {
        "{{ '<|im_start|>assistant\\n<think>\\n' }}"
    } else {
        "{{ '<|im_start|>assistant\\n' }}"
    };
    format!(
        r#"{{% if messages[0].role != 'system' %}}{{{{ '<|im_start|>system\n<|im_end|>\n' }}}}{{% endif %}}{{% for message in messages %}}{{% if message.role == 'system' %}}{{% if loop.first %}}{{{{ '<|im_start|>system\n' + message.content + '<|im_end|>\n' }}}}{{% endif %}}{{% elif message.role == 'user' %}}{{{{ '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}}}{{% elif message.role == 'assistant' %}}{{{{ '<|im_start|>assistant\n' + message.content + '<|im_end|>\n' }}}}{{% endif %}}{{% endfor %}}{{% if add_generation_prompt %}}{gen_prompt}{{% endif %}}"#
    )
}

/// Convert Python Jinja2 syntax to minijinja-compatible syntax.
/// Handles: slice reversal, string methods, etc.
pub(super) fn convert_python_jinja_to_minijinja(template: &str) -> String {
    let mut t = template.to_string();

    // Strip HuggingFace `{% generation %}` / `{% endgeneration %}` assistant-mask
    // markers (e.g. Qwen4 `tokenizer-compat/chat_template.jinja`), which carry no
    // text output during inference rendering and are unknown tags in minijinja.
    for tag in [
        "{%- generation -%}",
        "{%- generation %}",
        "{% generation -%}",
        "{% generation %}",
        "{%- endgeneration -%}",
        "{%- endgeneration %}",
        "{% endgeneration -%}",
        "{% endgeneration %}",
    ] {
        t = t.replace(tag, "");
    }

    // messages[::-1] → messages | reverse
    t = t.replace("messages[::-1]", "messages | reverse");

    // content.startswith('X') → content is startingwith('X')
    // Need regex for this — use simple string replacements for known patterns
    t = t.replace(
        ".startswith('<tool_response>')",
        " is startingwith '<tool_response>'",
    );
    t = t.replace(".startswith('\\n')", " is startingwith '\\n'");
    t = t.replace(
        ".endswith('</tool_response>')",
        " is endingwith '</tool_response>'",
    );
    t = t.replace(".endswith('\\n')", " is endingwith '\\n'");

    // content.split('X') → content | split('X') — minijinja has split filter
    // content.split('</think>')[0] → (content | split('</think>'))[0]
    // This is complex — use a custom filter instead
    // For now, register split as a method via custom function

    // content.rstrip('\n') → content | rtrim  (custom filter)
    // content.lstrip('\n') → content | ltrim  (custom filter)
    // content.strip('\n')  → content | rtrim | ltrim  (chain, custom filters)
    //
    // MiniMax M2's chat_template.jinja chains `.split('</think>')[0]
    // .strip('\n').split('<think>')[-1].strip('\n')`. After each
    // substring replace the chain remains a valid filter pipeline
    // because minijinja filters associate left-to-right.
    t = t.replace(".rstrip('\\n')", " | rtrim");
    t = t.replace(".lstrip('\\n')", " | ltrim");
    t = t.replace(".strip('\\n')", " | rtrim | ltrim");

    // .split('</think>')[0] → handled by custom split_first/split_last filters
    // Replace: content.split('</think>')[0] → content | split_first('</think>')
    // Replace: content.split('</think>')[-1] → content | split_last('</think>')
    t = t.replace(".split('</think>')[0]", " | split_first('</think>')");
    t = t.replace(".split('</think>')[-1]", " | split_last('</think>')");

    // .split('<think>')[-1] → | split_last('<think>')
    t = t.replace(".split('<think>')[-1]", " | split_last('<think>')");
    // .split('<think>')[0] → | split_first('<think>')
    t = t.replace(".split('<think>')[0]", " | split_first('<think>')");

    // `tojson(ensure_ascii=...)`, `tojson(indent=...)` etc. are handled by the
    // registered HF-compatible `tojson` filter (`hf_tojson`), kwargs included.

    // messages[1:] — minijinja 2.x supports slice syntax natively

    t
}

#[cfg(test)]
mod template_selection_tests {
    use super::select_chat_template;

    #[test]
    fn qwen38_checkpoint_contract_outranks_stale_dense_override() {
        let checkpoint = "resolved_reasoning_effort preserve_thinking".to_string();
        let (selected, is_qwen38) = select_chat_template(
            "qwen3_5",
            Some("retired-qwen3_5-override".into()),
            Some(checkpoint.clone()),
            true,
        );
        assert_eq!(selected, checkpoint);
        assert!(is_qwen38);
    }

    #[test]
    fn flash_next_checkpoint_contract_forwards_request_effort() {
        let checkpoint = "resolved_reasoning_effort preserve_thinking".to_string();
        let (selected, forwards_effort) =
            select_chat_template("qwen4_exp", None, Some(checkpoint.clone()), true);
        assert_eq!(selected, checkpoint);
        assert!(forwards_effort);
    }

    #[test]
    fn flash_next_override_keeps_precedence_and_is_checked_itself() {
        let checkpoint = "resolved_reasoning_effort preserve_thinking".to_string();
        let (selected, forwards_effort) = select_chat_template(
            "qwen4_exp",
            Some("operator-override".into()),
            Some(checkpoint),
            true,
        );
        assert_eq!(selected, "operator-override");
        assert!(!forwards_effort);
    }

    #[test]
    fn other_model_types_never_forward_effort() {
        let checkpoint = "resolved_reasoning_effort preserve_thinking".to_string();
        for model_type in ["qwen3", "qwen3_5_moe", "mistral3"] {
            let (selected, forwards_effort) =
                select_chat_template(model_type, None, Some(checkpoint.clone()), true);
            assert_eq!(selected, checkpoint);
            assert!(!forwards_effort, "{model_type}");
        }
    }

    #[test]
    fn qwen36_keeps_existing_override_prompt_contract() {
        let (selected, is_qwen38) = select_chat_template(
            "qwen3_5",
            Some("qwen36-established-override".into()),
            Some("preserve_thinking only".into()),
            true,
        );
        assert_eq!(selected, "qwen36-established-override");
        assert!(!is_qwen38);
    }
}

#[cfg(test)]
mod embedded_template_tests {
    use super::*;

    /// Tests run with CWD = crates/spark-server, which has no jinja-templates/: the
    /// override must still come from the embedded copy, byte-identical to the repo file.
    /// Control: a model type with no override file gets none.
    #[test]
    fn overrides_resolve_without_a_checkout_in_cwd() {
        assert!(!std::path::Path::new(TEMPLATE_OVERRIDE_DIR).exists());
        let (raw, from) = read_override("glm5_next.jinja", None).expect("embedded glm5_next");
        assert!(from.starts_with("<embedded>"), "{from}");
        let on_disk = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../jinja-templates/glm5_next.jinja"
        ))
        .unwrap();
        assert_eq!(raw, on_disk);
        assert!(load_openai_template("qwen3_5_moe", None).is_some());
        assert!(load_override_template("no_such_model_type", None).is_none());
    }
}

#[cfg(test)]
mod hf_tojson_tests {
    use super::build_jinja_env;

    fn render(tmpl: &str) -> String {
        let x: serde_json::Value = serde_json::from_str(
            r#"{"type": "function", "function": {"name": "f", "description": "<é>", "parameters": {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "number", "default": 1.5}}}}}"#,
        )
        .unwrap();
        let env = build_jinja_env(tmpl).unwrap();
        let t = env.get_template("chat").unwrap();
        t.render(minijinja::context! { x => minijinja::Value::from(minijinja::value::Serde(&x)) })
            .unwrap()
    }

    /// Expected strings are CPython `json.dumps` with HF's tojson defaults.
    #[test]
    fn tojson_is_hf_json_dumps() {
        assert_eq!(
            render("{{ x | tojson }}"),
            r#"{"type": "function", "function": {"name": "f", "description": "<é>", "parameters": {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "number", "default": 1.5}}}}}"#
        );
        assert_eq!(
            render("{{ x.function.parameters | tojson(ensure_ascii=True, indent=2) }}"),
            "{\n  \"type\": \"object\",\n  \"properties\": {\n    \"b\": {\n      \"type\": \"integer\"\n    },\n    \"a\": {\n      \"type\": \"number\",\n      \"default\": 1.5\n    }\n  }\n}"
        );
        assert_eq!(
            render("{{ x.function.description | tojson(ensure_ascii=True) }}"),
            r#""<\u00e9>""#
        );
        assert_eq!(
            render(
                "{{ x.function.parameters.properties | tojson(sort_keys=True, separators=[',', ':']) }}"
            ),
            r#"{"a":{"default":1.5,"type":"number"},"b":{"type":"integer"}}"#
        );
        // CONTROL: minijinja's built-in tojson (what ran before) is compact and
        // escapes '<' -- it must not be what this environment renders.
        let builtin = minijinja::Environment::new()
            .render_str("{{ x | tojson }}", minijinja::context! { x => "<é>" })
            .unwrap();
        assert_ne!(builtin, render("{{ x.function.description | tojson }}"));
    }
}

#[cfg(test)]
mod bos_token_tests {
    use super::bos_token_from_config;

    #[test]
    fn bos_token_reads_string_object_and_absent_forms() {
        let plain = serde_json::json!({"bos_token": "<bos>"});
        assert_eq!(bos_token_from_config(&plain), "<bos>");
        let added = serde_json::json!({"bos_token": {"content": "<s>", "lstrip": false}});
        assert_eq!(bos_token_from_config(&added), "<s>");
        // Qwen ships `"bos_token": null`; templates that never reference it
        // must keep rendering exactly as before.
        assert_eq!(
            bos_token_from_config(&serde_json::json!({"bos_token": null})),
            ""
        );
        assert_eq!(bos_token_from_config(&serde_json::json!({})), "");
    }

    #[test]
    fn python_find_and_rfind_return_unicode_char_indices() {
        let env =
            super::build_jinja_env("{{ s.find('x') }}|{{ s.rfind('x') }}|{{ s[s.find('x'):] }}")
                .unwrap();
        let tmpl = env.get_template("chat").unwrap();
        // '中' (3 bytes) + '文' (3 bytes) + 'x' (char idx 2, byte idx 6) + '😀' (4 bytes) + 'x' (char idx 4, byte idx 11)
        let out = tmpl
            .render(minijinja::context! { s => "中文x😀x" })
            .unwrap();
        assert_eq!(out, "2|4|x😀x");
    }

    #[test]
    fn python_map_keys_and_values_methods_work() {
        let env = super::build_jinja_env("{{ d.keys() | join(',') }}|{{ d.values() | join(',') }}")
            .unwrap();
        let tmpl = env.get_template("chat").unwrap();
        let map: serde_json::Value = serde_json::json!({"a": 1, "b": 2});
        let out = tmpl
            .render(
                minijinja::context! { d => minijinja::Value::from(minijinja::value::Serde(&map)) },
            )
            .unwrap();
        assert_eq!(out, "a,b|1,2");
    }
}
