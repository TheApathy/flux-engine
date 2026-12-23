// SPDX-License-Identifier: AGPL-3.0-only

//! DSML tool-call EBNF grammar builder for DeepSeek-V4.1 (matching the
//! DeepSeek-V4.1 reference DSML grammar specification; see
//! `THIRD_PARTY_NOTICES.md`). Emits the exact EBNF validated by
//! `tests_grammar::grammar_text_is_byte_identical_to_python`.
//!
//! Compiled automatically whenever a DeepSeek-V4.1 request supplies tools.

use serde_json::Value;

use super::encoding::{CALLS_BLOCK, DSML, INVOKE_TAG, PARAM_TAG};

pub const DEFAULT_MAX_CALLS: usize = 8;

/// "Any character except U+FF5C", written as positive ranges. Negated classes
/// in xgrammar are ASCII-only, so `[^｜]` would silently accept U+FF5C.
pub const VALUE_CHAR: &str = r"[\u0000-\uFF5B\uFF5D-\U0010FFFF]";
const NAME_CHAR: &str = r"[\x20-\x21\x23-\uFF5B\uFF5D-\U0010FFFF]";
const JSON_STRING_CHAR: &str = r"[\x20-\x21\x23-\x5b\x5d-\uFF5B\uFF5D-\U0010FFFF]";

const JSON_RULES: &str = r#"jws ::= [ \n\r\t]{0,4}
jnull ::= "null"
jbool ::= "true" | "false"
jint ::= "-"? ("0" | [1-9] [0-9]*)
jnum ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
jhex ::= [0-9a-fA-F]
jesc ::= [\"\\/bfnrt] | "u" jhex jhex jhex jhex
jchar ::= JSON_STRING_CHAR | "\\" jesc
jstr ::= "\"" jchar* "\""
jval ::= jstr | jnum | jbool | jnull | jarr | jobj
jarr ::= "[" jws (jval jws ("," jws jval jws)*)? "]"
jobj ::= "{" jws (jstr jws ":" jws jval jws ("," jws jstr jws ":" jws jval jws)*)? "}""#;

/// Opening DSML calls tag used by structural-tag grammar triggers.
pub fn dsml_calls_open_tag() -> String {
    format!("<{DSML}{CALLS_BLOCK}>\n")
}

/// Closing DSML calls tag used by structural-tag grammar terminators.
pub fn dsml_calls_close_tag() -> String {
    block_close()
}

fn block_open() -> String {
    format!("\n\n<{DSML}{CALLS_BLOCK}>\n")
}
fn block_close() -> String {
    format!("</{DSML}{CALLS_BLOCK}>")
}
fn invoke_open() -> String {
    format!("<{DSML}{INVOKE_TAG} name=")
}
fn invoke_close() -> String {
    format!("</{DSML}{INVOKE_TAG}>\n")
}
fn param_open() -> String {
    format!("<{DSML}{PARAM_TAG} name=")
}
fn param_close() -> String {
    format!("</{DSML}{PARAM_TAG}>\n")
}

/// `_lit`: one EBNF string literal.
pub fn lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `dsml_safe`: can `name` sit in `name="..."` unambiguously?
pub fn dsml_safe(name: &str) -> bool {
    !name.is_empty()
        && !name
            .chars()
            .any(|c| c == '"' || c == '｜' || (c as u32) < 0x20 || c as u32 == 0x7f)
}

fn scalar_rule(t: &str) -> Option<&'static str> {
    match t {
        "integer" => Some("jint"),
        "number" => Some("jnum"),
        "boolean" => Some("jbool"),
        "null" => Some("jnull"),
        "string" => Some("jstr"),
        _ => None,
    }
}

fn type_str(schema: &Value) -> Option<&str> {
    schema.get("type").and_then(Value::as_str).map(str::trim)
}

/// `_param_value`: EBNF for a non-string parameter's JSON value.
fn param_value(schema: &Value) -> Option<String> {
    match type_str(schema) {
        Some(t @ ("integer" | "number" | "boolean" | "null")) => scalar_rule(t).map(str::to_string),
        Some("object") => Some("jobj".into()),
        Some("array") => {
            let rule = schema
                .get("items")
                .filter(|i| i.is_object())
                .and_then(type_str)
                .and_then(scalar_rule);
            Some(match rule {
                None => "jarr".into(),
                Some(r) => format!("(\"[\" jws ({r} jws (\",\" jws {r} jws)*)? \"]\")"),
            })
        }
        _ => None,
    }
}

/// Keep the reference grammar for unconstrained values. For declared
/// object fields, emit a canonical property order just like the outer
/// DSML parameters. A field can occur at most once. Each suffix has two
/// states so optional fields never introduce leading or trailing commas.
fn constrained_json(
    schema: &Value,
    id: &str,
    rules: &mut Vec<String>,
    depth: usize,
) -> Option<String> {
    if depth > 32 {
        return None;
    }
    let kind = type_str(schema);
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let choices: Vec<_> = values
            .iter()
            .filter(|v| match kind {
                Some("integer") => v.is_i64() || v.is_u64(),
                Some("number") => v.is_number(),
                Some("boolean") => v.is_boolean(),
                Some("string") => v.is_string(),
                Some("null") => v.is_null(),
                None => true,
                _ => false,
            })
            .filter(|v| !v.is_object() && !v.is_array())
            .map(|v| lit(&v.to_string().replace('｜', r"\uff5c")))
            .collect();
        if !choices.is_empty() {
            return Some(format!("({})", choices.join(" | ")));
        }
        return None;
    }
    if kind == Some("array")
        && let Some(item) = schema.get("items")
    {
        let nested = format!("{id}i");
        let expr = constrained_json(item, &nested, rules, depth + 1)?;
        let element = format!("{id}elem");
        rules.push(format!("{element} ::= {expr}"));
        return Some(format!(
            r#""[" jws ({element} jws ("," jws {element} jws)*)? "]""#
        ));
    }
    if kind != Some("object") && !(kind.is_none() && schema.get("properties").is_some()) {
        return Some(
            match kind {
                Some("array") => "jarr",
                Some(t) => scalar_rule(t).unwrap_or("jval"),
                None => "jval",
            }
            .to_string(),
        );
    }
    let required = schema
        .get("required")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let Some(fields) = schema.get("properties").and_then(Value::as_object) else {
        return required.is_empty().then(|| "jobj".into());
    };
    if required
        .iter()
        .any(|key| !key.as_str().is_some_and(|s| fields.contains_key(s)))
    {
        return None;
    }
    if fields.is_empty() {
        return Some(
            if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
                r#""{" jws "}""#.into()
            } else {
                "jobj".into()
            },
        );
    }
    let mut first = String::new();
    let mut rest = String::new();
    for (i, (name, field)) in fields.iter().enumerate().rev() {
        let key = lit(&Value::String(name.clone())
            .to_string()
            .replace('｜', r"\uff5c"));
        let child = format!("{id}k{i}");
        let expr = constrained_json(field, &child, rules, depth + 1)?;
        rules.push(format!(r#"{child} ::= {key} jws ":" jws {expr} jws"#));
        let mandatory = required.iter().any(|v| v.as_str() == Some(name.as_str()));
        let skip = if mandatory || first.is_empty() {
            String::new()
        } else {
            format!(" | {first}")
        };
        let head = format!("{child}first");
        rules.push(format!("{head} ::= {child}{rest}{skip}"));
        first = head;
        if i != 0 {
            let optional = if mandatory { "" } else { "?" };
            let tail = format!("{child}rest");
            rules.push(format!(r#"{tail} ::= ("," jws {child}){optional}{rest}"#));
            rest = format!(" {tail}");
        }
    }
    let optional = if required.is_empty() { "?" } else { "" };
    Some(format!(r#""{{" jws {first}{optional} "}}""#))
}

fn needs_json_constraints(schema: &Value, depth: usize) -> bool {
    if depth > 32 {
        return true;
    }
    if type_str(schema) == Some("string") {
        return depth > 0 && schema.get("enum").is_some();
    }
    if schema.get("properties").is_some() || schema.get("required").is_some() {
        return true;
    }
    if schema
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|values| type_str(schema).is_some() || values.iter().any(|v| !v.is_string()))
    {
        return true;
    }
    schema
        .get("items")
        .is_some_and(|item| needs_json_constraints(item, depth + 1))
}

/// `_string_value`.
fn string_value(schema: &Value) -> String {
    if let Some(Value::Array(e)) = schema.get("enum")
        && !e.is_empty()
        && e.iter()
            .all(|x| x.as_str().is_some_and(|s| !s.contains('｜')))
    {
        let alts: Vec<String> = e.iter().filter_map(Value::as_str).map(lit).collect();
        return format!("({})", alts.join(" | "));
    }
    "vany".into()
}

/// `_functions`: OpenAI `{"function": {...}}` entries or flat function dicts.
fn functions(tools: &[Value]) -> Vec<&serde_json::Map<String, Value>> {
    tools
        .iter()
        .filter_map(|t| {
            let t = t.as_object()?;
            let f = match t.get("function") {
                Some(Value::Object(f)) => f,
                _ => t,
            };
            f.get("name").is_some_and(Value::is_string).then_some(f)
        })
        .collect()
}

/// `build_tool_grammar(tools, max_calls=...)`. None when no tool is usable.
pub fn build_tool_grammar(tools: &[Value], max_calls: usize) -> Option<String> {
    build_tool_grammar_inner(tools, max_calls, GrammarFraming::FullBlock)
}

/// Build the inner DSML tool-call EBNF (`root ::= call{1,N}` without the outer
/// `<｜DSML｜ calls>\n` / `</｜DSML｜ calls>` wrapper) for use inside an
/// XGrammar structural tag.
pub fn build_tool_grammar_body(tools: &[Value], max_calls: usize) -> Option<String> {
    build_tool_grammar_inner(tools, max_calls, GrammarFraming::StructuralTagBody)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GrammarFraming {
    FullBlock,
    StructuralTagBody,
}

fn build_tool_grammar_inner(
    tools: &[Value],
    max_calls: usize,
    framing: GrammarFraming,
) -> Option<String> {
    let q = "\"";
    let mut calls: Vec<String> = Vec::new();
    let mut rules: Vec<String> = Vec::new();
    let (mut need_json, mut need_vany, mut need_pname) = (false, false, false);

    for (i, f) in functions(tools).into_iter().enumerate() {
        let name = f.get("name").and_then(Value::as_str).unwrap_or_default();
        if !dsml_safe(name) {
            tracing::warn!("tool {name:?} cannot be expressed in DSML; left out of the grammar");
            continue;
        }
        let params = f.get("parameters").filter(|p| p.is_object());
        let props = params.and_then(|p| p.get("properties"));
        let required: Vec<&Value> = match params.and_then(|p| p.get("required")) {
            Some(Value::Array(r)) => r.iter().collect(),
            _ => Vec::new(),
        };
        let rid = format!("t{i}");
        let mut seq: Vec<String> = Vec::new();
        if let Some(Value::Object(props)) = props {
            for (j, (pname, pschema)) in props.iter().enumerate() {
                if !dsml_safe(pname) {
                    tracing::warn!(
                        "parameter {pname:?} of tool {name:?} cannot be expressed in DSML; left out"
                    );
                    continue;
                }
                let empty = Value::Object(Default::default());
                let pschema = if pschema.is_object() { pschema } else { &empty };
                let prid = format!("{rid}p{j}");
                let head = format!("{}{q}{pname}{q} string=", param_open());
                let constrained = needs_json_constraints(pschema, 0);
                // Top-level DSML strings are raw text. An untyped mixed enum
                // needs both wire encodings, unlike nested JSON enum values.
                let mixed = pschema
                    .get("enum")
                    .and_then(Value::as_array)
                    .filter(|values| {
                        constrained
                            && type_str(pschema).is_none()
                            && values.iter().any(Value::is_string)
                    });
                let jrule = if constrained && mixed.is_none() {
                    Some(constrained_json(pschema, &prid, &mut rules, 0)?)
                } else {
                    param_value(pschema)
                };
                let is_str = type_str(pschema) == Some("string");
                let val = string_value(pschema);
                // The full-block debug renderer retains the reference Python
                // grammar for mixed enums. The serving matcher uses the body.
                let body = if let Some(values) =
                    mixed.filter(|_| framing == GrammarFraming::StructuralTagBody)
                {
                    let mut choices = Vec::with_capacity(values.len());
                    for value in values {
                        let encoded = match value.as_str() {
                            Some(s) if s.contains('｜') => continue,
                            Some(s) => format!("{head}{q}true{q}>{s}"),
                            None => format!(
                                "{head}{q}false{q}>{}",
                                value.to_string().replace('｜', r"\uff5c")
                            ),
                        };
                        choices.push(lit(&encoded));
                    }
                    if choices.is_empty() {
                        return None;
                    }
                    format!("({})", choices.join(" | "))
                } else if let Some(jrule) = jrule {
                    need_json = true;
                    format!("{} {jrule}", lit(&format!("{head}{q}false{q}>")))
                } else if is_str || val != "vany" {
                    need_vany = need_vany || val == "vany";
                    format!("{} {val}", lit(&format!("{head}{q}true{q}>")))
                } else {
                    need_vany = true;
                    format!(
                        "{} (\"true\" | \"false\") {} vany",
                        lit(&format!("{head}{q}")),
                        lit(&format!("{q}>"))
                    )
                };
                rules.push(format!("{prid} ::= {body} {}", lit(&param_close())));
                let req = required.iter().any(|r| r.as_str() == Some(pname.as_str()));
                seq.push(if req { prid } else { format!("{prid}?") });
            }
        } else if params.and_then(|p| p.get("type")).and_then(Value::as_str) == Some("object") {
            need_vany = true;
            need_pname = true;
            let prid = format!("{rid}pany");
            rules.push(format!(
                "{prid} ::= {} pname {} (\"true\" | \"false\") {} vany {}",
                lit(&format!("{}{q}", param_open())),
                lit(&format!("{q} string={q}")),
                lit(&format!("{q}>")),
                lit(&param_close()),
            ));
            seq.push(format!("{prid}{{0,16}}"));
        }
        let open_tag = lit(&format!("{}{q}{name}{q}>\n", invoke_open()));
        let body = if seq.is_empty() {
            match framing {
                GrammarFraming::FullBlock => String::new(),
                // Match `encoding.rs:353` (`>\n\n</｜DSML｜ invoke>`) and `parse.rs:78`
                // so zero-arg calls accept either one or two newlines before closing.
                GrammarFraming::StructuralTagBody => " \"\\n\"?".to_owned(),
            }
        } else {
            format!(" {}", seq.join(" "))
        };
        rules.push(format!(
            "{rid} ::= {open_tag}{body} {}",
            lit(&invoke_close())
        ));
        calls.push(rid);
    }

    if calls.is_empty() {
        return None;
    }
    let root_rule = match framing {
        GrammarFraming::FullBlock => format!(
            "root ::= {} call{{1,{}}} {}",
            lit(&block_open()),
            max_calls.max(1),
            lit(&block_close())
        ),
        GrammarFraming::StructuralTagBody => format!("root ::= call{{1,{}}}", max_calls.max(1)),
    };
    let mut parts = vec![
        format!(
            "# DSML tool calls for {} tool(s); generated by server/tool_grammar.py",
            calls.len()
        ),
        root_rule,
        format!("call ::= {}", calls.join(" | ")),
    ];
    if need_vany {
        parts.push(format!("vany ::= {VALUE_CHAR}*"));
    }
    if need_pname {
        parts.push(format!("pname ::= {NAME_CHAR}*"));
    }
    parts.extend(rules);
    if need_json {
        parts.push(JSON_RULES.replace("JSON_STRING_CHAR", JSON_STRING_CHAR));
    }
    Some(parts.join("\n") + "\n")
}
