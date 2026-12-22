// SPDX-License-Identifier: AGPL-3.0-only
#![allow(unused_imports, dead_code)]

use super::*;

pub(super) fn parse_qwen3_coder_call(text: &str, _idx: u32) -> Option<ToolCall> {
    // Handle both <function=name> (correct) and <function name> (common model error).
    // Handle NVFP4 quantization variants: <function=name>, <function name>,
    // <|function=name>, <|function name> (pipe prefix is a common NVFP4 artifact).
    let (func_start, prefix_len) = if let Some(pos) = text.find("<function=") {
        (pos, "<function=".len())
    } else if let Some(pos) = text.find("<|function=") {
        (pos, "<|function=".len())
    } else if let Some(pos) = text.find("<function ") {
        (pos, "<function ".len())
    } else if let Some(pos) = text.find("<|function ") {
        (pos, "<|function ".len())
    } else {
        return None;
    };
    let name_start = func_start + prefix_len;
    // Name ends at '>', '\n', or '<' — whichever comes first.
    // NVFP4 models sometimes emit <function=bash\n<parameter=...> without
    // closing the function tag, so we stop at newline or next tag start.
    let name_end = name_start
        + text[name_start..]
            .find(['>', '\n', '<'])
            .unwrap_or(text[name_start..].len());
    let mut func_name = text[name_start..name_end].trim().to_string();
    // Handle XML attribute-style: <function name="write"> → "write"
    // The model sometimes generates standard XML attributes instead of Qwen3 = syntax.
    if func_name.starts_with("name=") || func_name.starts_with("name =") {
        func_name = func_name
            .trim_start_matches("name")
            .trim_start()
            .trim_start_matches('=')
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .to_string();
    }
    // Strip any surrounding quotes
    func_name = func_name.trim_matches('"').trim_matches('\'').to_string();
    // Sanitize: at long context the model may generate "Bash=Bash" or "write=write".
    // Take only the part before the first '=' if it looks like a duplicate.
    if let Some(eq_pos) = func_name.find('=') {
        func_name = func_name[..eq_pos].trim().to_string();
    }
    if func_name.is_empty() {
        return None;
    }

    let mut args = serde_json::Map::new();
    let after_name = if name_end < text.len() {
        // When the function tag omitted `>` and ran straight into `<parameter=...`,
        // keep the `<` delimiter intact so the first parameter is not dropped.
        if text.as_bytes()[name_end] == b'<' {
            &text[name_end..]
        } else {
            &text[name_end + 1..]
        }
    } else {
        ""
    };
    let mut rest = after_name;

    while let Some(p) = rest.find("<parameter=") {
        // Hard terminator: when `</function>` appears BEFORE the next
        // `<parameter=`, the current function block has ended and the
        // upcoming `<parameter=` belongs to a SIBLING `<function=...>`
        // block. Without this break the loop would continue to harvest
        // parameters past the `</function>` boundary and merge them
        // into THIS call's args dict — producing a single tool_call
        // whose arguments mix fields from multiple tools' schemas
        // (opencode session 2026-04-25: a `Write` call with `command`
        // / `description` / `timeout` fields from the next `bash`
        // call). This fix is independent of the recovery branches
        // below: those handle "missing `</parameter>` close inside
        // the same function"; this guard handles "consecutive
        // function blocks".
        if let Some(fc) = rest.find("</function>")
            && fc < p
        {
            break;
        }
        rest = &rest[p + "<parameter=".len()..];
        let Some(key_end) = rest.find('>') else {
            break;
        };
        let param_name = rest[..key_end].trim().to_string();
        rest = &rest[key_end + 1..];

        // Stop at the matching `</parameter>` when this parameter is properly
        // closed before any sibling `<parameter=` or `<function` (so literal
        // `</function>` inside code payloads is preserved). Only fall back to
        // `<parameter=` or `</function>` when `</parameter>` is missing.
        let proper = rest.find("</parameter>");
        let next_param = rest.find("<parameter=");
        let func_close = rest.find("</function>");
        let mut val_end = rest.len();
        let mut consumed_close = false;
        if let Some(p) = proper
            && next_param.is_none_or(|np| p < np)
            && !rest[..p].contains("<function")
        {
            val_end = p;
            consumed_close = true;
        } else {
            if let Some(p) = proper {
                val_end = p;
                consumed_close = true;
            }
            for cand in [next_param, func_close].into_iter().flatten() {
                if cand < val_end {
                    val_end = cand;
                    consumed_close = false;
                }
            }
        }
        // Preserve significant leading/trailing indentation inside code payloads
        // (e.g. `Edit(old_string="    def foo():")`): strip at most one outer
        // formatting newline around the XML tag delimiters, matching vLLM's
        // Qwen3-Coder parser. On the unclosed-tag recovery path, trim trailing
        // indentation before the next tag.
        let raw_slice = &rest[..val_end];
        let raw_no_lead = raw_slice
            .strip_prefix("\r\n")
            .or_else(|| raw_slice.strip_prefix('\n'))
            .unwrap_or(raw_slice);
        let raw_value = if consumed_close {
            raw_no_lead
                .strip_suffix("\r\n")
                .or_else(|| raw_no_lead.strip_suffix('\n'))
                .unwrap_or(raw_no_lead)
        } else {
            raw_no_lead.trim_end()
        };
        let advanced_to_func_close =
            !consumed_close && val_end < rest.len() && rest[val_end..].starts_with("</function>");
        rest = if consumed_close {
            &rest[val_end + "</parameter>".len()..]
        } else if val_end < rest.len() {
            // Recovery path: leave the next `<parameter=` / `</function>`
            // in place so the surrounding loop sees it.
            &rest[val_end..]
        } else {
            ""
        };

        // Always treat values as strings — the OpenAI tool calling spec
        // requires arguments to match the tool's JSON schema, and the model
        // emits values as raw text inside XML tags. If the schema declares
        // "content": {"type": "string"}, passing a parsed JSON object would
        // cause schema validation errors in clients (e.g. OpenCode).
        args.insert(param_name, serde_json::Value::String(raw_value.to_string()));

        // If the value was terminated by `</function>` (param had no
        // proper `</parameter>` close), we've reached the end of this
        // function's parameter list. Stop here so the next iteration
        // doesn't fall through to a sibling `<function=...>` block.
        if advanced_to_func_close {
            break;
        }
    }

    // XML-attribute drift salvage. Runs only when the strict loop produced no
    // arguments, so literal `<parameter name="x">y</parameter>` inside code
    // arguments cannot inject bogus keys.
    if args.is_empty() {
        harvest_attribute_params(after_name, &mut args);
    }

    // Fallback: if no <parameter> tags found, try JSON between the function
    // tag and </function>. Grammar-constrained decoding emits:
    //   <function=Bash>{"command":"which cargo"}</function>
    if args.is_empty() {
        let body = after_name
            .find("</function>")
            .map(|end| after_name[..end].trim())
            .unwrap_or(after_name.trim());
        if body.starts_with('{')
            && let Ok(json_args) =
                serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(body)
        {
            args = json_args;
        }
    }

    // TAFC strip (A.4, 2026-04-25): the optional `_think` scratchpad
    // field (added to schemas via grammar::augment_schema_with_tafc_think
    // when [behavior].enable_tafc=true) carries the model's rationale
    // for selecting this tool. It must NOT reach the client tool
    // implementation — those expect schema-strict args. Strip
    // unconditionally; the field is only ever present when TAFC is
    // active in MODEL.toml.
    args.remove("_think");

    Some(ToolCall {
        id: next_tool_call_id(),
        call_type: "function".into(),
        function: FunctionCall {
            name: func_name,
            arguments: serde_json::to_string(&serde_json::Value::Object(args))
                .unwrap_or_else(|_| "{}".into()),
        },
    })
}

/// Recover the narrow XML-attribute drift of the qwen3_coder parameter form:
/// `<parameter key="value">...` and `<parameter name="key">value`.
/// Exactly one fully quoted attribute is required and a sibling function
/// boundary is never crossed.
fn harvest_attribute_params(body: &str, args: &mut serde_json::Map<String, serde_json::Value>) {
    let mut rest = body;
    while let Some(p) = rest.find("<parameter ") {
        if let Some(fc) = rest.find("</function>")
            && fc < p
        {
            return;
        }
        rest = &rest[p + "<parameter ".len()..];
        let Some(tag_end) = rest.find('>') else {
            return;
        };
        if let Some(fc) = rest.find("</function>")
            && fc < tag_end
        {
            return;
        }
        let attrs = &rest[..tag_end];
        let after_tag = &rest[tag_end + 1..];
        let param_close = after_tag.find("</parameter>");
        let func_close = after_tag.find("</function>");
        let (inner_end, consumed_param_close) = match (param_close, func_close) {
            (Some(pc), Some(fc)) if pc < fc => (pc, true),
            (Some(pc), None) => (pc, true),
            (_, Some(fc)) => (fc, false),
            (None, None) => (after_tag.len(), false),
        };
        let inner = after_tag[..inner_end].trim();
        rest = if consumed_param_close {
            &after_tag[inner_end + "</parameter>".len()..]
        } else {
            &after_tag[inner_end..]
        };
        let Some((ident, value)) = split_single_attribute(attrs) else {
            continue;
        };
        let (key, val) = if ident.eq_ignore_ascii_case("name") {
            (value, inner.to_string())
        } else {
            (ident, value)
        };
        if !key.is_empty() {
            args.entry(key).or_insert(serde_json::Value::String(val));
        }
    }
}

/// Split exactly one `KEY="VALUE"` (or single-quoted equivalent).
fn split_single_attribute(attrs: &str) -> Option<(String, String)> {
    let attrs = attrs.trim().trim_end_matches('/').trim_end();
    let (ident, value) = attrs.split_once('=')?;
    let ident = ident.trim();
    if ident.is_empty()
        || !ident.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        || !ident
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return None;
    }
    let value = value.trim();
    let quote = value.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let unquoted = value.strip_prefix(quote)?.strip_suffix(quote)?;
    if unquoted.contains(quote) {
        return None;
    }
    Some((ident.to_string(), unquoted.to_string()))
}

/// Parse tag-style function call: `<function>NAME</function>` with optional `<parameters>` block.
///
/// Fallback for models that output XML tag format instead of qwen3_coder attribute format.
/// Handles: `<function>NAME</function><parameters>...<value>V</value>...</parameters>`
pub(super) fn parse_tag_style_call(text: &str, _idx: u32) -> Option<ToolCall> {
    let func_start = text.find("<function>")?;
    let after_tag = &text[func_start + "<function>".len()..];
    let close = after_tag.find("</function>")?;
    let raw_name = after_tag[..close].trim();

    // If the name region contains nested tags, extract <name> from within
    let func_name = if raw_name.contains('<') {
        extract_tag_value(raw_name, "name")?
    } else if raw_name.is_empty() {
        return None;
    } else {
        raw_name.to_string()
    };

    let mut args = serde_json::Map::new();
    let rest = &after_tag[close + "</function>".len()..];

    // Extract from <parameters> block if present BEFORE the next <function> call
    // so a parameterless `<function>a</function>` never steals `<function>b</function>`'s
    // `<parameters>` block.
    let next_func = rest
        .find("<function>")
        .into_iter()
        .chain(rest.find("<function="))
        .min()
        .unwrap_or(rest.len());
    let params_scope = &rest[..next_func];
    if let Some(ps) = params_scope.find("<parameters>") {
        let params_inner = &params_scope[ps + "<parameters>".len()..];
        let pe = params_inner
            .find("</parameters>")
            .unwrap_or(params_inner.len());
        extract_params_from_block(&params_inner[..pe], &mut args);
    }

    Some(ToolCall {
        id: next_tool_call_id(),
        call_type: "function".into(),
        function: FunctionCall {
            name: func_name,
            arguments: serde_json::to_string(&serde_json::Value::Object(args))
                .unwrap_or_else(|_| "{}".into()),
        },
    })
}

/// Extract text content between `<tag>` and `</tag>`.
fn extract_tag_value(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)? + open.len();
    let end = start + text[start..].find(&close)?;
    let val = text[start..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

/// Extract parameter name-value pairs from a `<parameters>` block.
///
/// Handles two layouts:
/// - Direct: `<name>N</name>...<value>V</value>` (single param at top level)
/// - Nested: `<parameter><name>N</name><value>V</value></parameter>` (multiple params)
fn extract_params_from_block(block: &str, args: &mut serde_json::Map<String, serde_json::Value>) {
    // Case 1: <parameter> children, each with <name> and <value>
    let mut rest = block;
    let mut found_any = false;
    while let Some(ps) = rest.find("<parameter>") {
        rest = &rest[ps + "<parameter>".len()..];
        let pe = rest.find("</parameter>").unwrap_or(rest.len());
        let param_block = &rest[..pe];
        if let (Some(name), Some(value)) = (
            extract_tag_value(param_block, "name"),
            extract_tag_value(param_block, "value"),
        ) {
            let json_val = serde_json::from_str::<serde_json::Value>(&value)
                .unwrap_or(serde_json::Value::String(value));
            args.insert(name, json_val);
            found_any = true;
        }
        rest = if pe < rest.len() {
            &rest[pe + "</parameter>".len()..]
        } else {
            ""
        };
    }
    if found_any {
        return;
    }

    // Case 2: Direct <name>/<value> pair at top level (single parameter)
    if let (Some(name), Some(value)) = (
        extract_tag_value(block, "name"),
        extract_tag_value(block, "value"),
    ) {
        let json_val = serde_json::from_str::<serde_json::Value>(&value)
            .unwrap_or(serde_json::Value::String(value));
        args.insert(name, json_val);
        return;
    }

    // Case 3: JSON object body (`<parameters>{"city":"NYC"}</parameters>`)
    if let Ok(serde_json::Value::Object(map)) =
        serde_json::from_str::<serde_json::Value>(block.trim())
    {
        for (k, v) in map {
            args.insert(k, v);
        }
    }
}

/// Find the end of a bare function block for streaming detection.
/// Returns byte offset past the last closing tag, or `None` if incomplete.
pub(super) fn bare_function_end(text: &str) -> Option<usize> {
    if text.starts_with("<function>") {
        // Tag-style: <function>NAME</function>[<parameters>...</parameters>][</function>]
        let p = text.find("</function>")?;
        let after = p + "</function>".len();
        let tail = &text[after..];
        let trimmed = tail.trim_start();
        let ws = tail.len() - trimmed.len();

        // Hold across chunk boundaries when `<parameters>` may still arrive:
        // stream-end `flush()` emits parameterless `<function>NAME</function>`.
        if trimmed.is_empty() || "<parameters>".starts_with(trimmed) {
            return None;
        }
        if trimmed.starts_with("<parameters>") {
            let next_fn = trimmed
                .find("<function>")
                .into_iter()
                .chain(trimmed.find("<function="))
                .min()
                .unwrap_or(trimmed.len());
            let scope = &trimmed[..next_fn];
            let pe = scope.find("</parameters>")?;
            let end_params = after + ws + pe + "</parameters>".len();
            // Consume optional redundant trailing `</function>` if already present.
            let after_params = &text[end_params..];
            let trimmed2 = after_params.trim_start();
            if trimmed2.starts_with("</function>") {
                let ws2 = after_params.len() - trimmed2.len();
                return Some(end_params + ws2 + "</function>".len());
            }
            return Some(end_params);
        }
        if trimmed.starts_with("</function>") {
            return Some(after + ws + "</function>".len());
        }
        return Some(after);
    } else if text.starts_with("<function=") || text.starts_with("<function ") {
        // Attribute-style: <function=NAME> or <function NAME> (lenient).
        // Ignore literal `</function>` substrings nested inside open
        // `<parameter=...>` values until the parameter closes.
        return find_function_block_end_strict(text);
    }
    None
}
