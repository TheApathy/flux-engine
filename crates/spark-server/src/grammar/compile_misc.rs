// SPDX-License-Identifier: AGPL-3.0-only

//! Misc grammar compilation: structural-tag, JSON schema, JSON, EBNF.

use xgrammar::CompiledGrammar;

use super::engine::{GrammarEngine, GrammarError};

fn sanitize_json_schema_str(schema: &str) -> Result<String, GrammarError> {
    let parsed: serde_json::Value =
        serde_json::from_str(schema).map_err(|e| GrammarError::InvalidSchema(e.to_string()))?;
    let sanitized = super::schema::sanitize_schema_for_grammar(&parsed).ok_or_else(|| {
        GrammarError::InvalidSchema("JSON schema is unsatisfiable (`false`)".to_string())
    })?;
    Ok(sanitized.to_string())
}

impl GrammarEngine {
    /// Build and compile a structural tag grammar from raw JSON components,
    /// exposing `at_least_one` and `stop_after_first` parameters directly.
    pub(super) fn compile_structural_tag_raw(
        &mut self,
        triggers: &[String],
        tags: &[serde_json::Value],
        at_least_one: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        let structural_tag_json = serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "triggered_tags",
                "triggers": triggers,
                "tags": tags,
                "at_least_one": at_least_one,
                "stop_after_first": stop_after_first,
            }
        })
        .to_string();

        let grammar = xgrammar::Grammar::from_structural_tag(&structural_tag_json)
            .map_err(GrammarError::Compilation)?;
        self.compiler
            .compile_grammar(&grammar)
            .map_err(GrammarError::Compilation)
    }

    /// Build and compile a joint union grammar accepting EITHER one or more
    /// tool calls matching `tags` (with optional surrounding/inter-call
    /// whitespace) OR a JSON value matching `response_format` (either raw JSON
    /// or wrapped in an optional markdown `json` code fence via
    /// `with_optional_json_fence()`, forbidding arbitrary prose).
    ///
    /// Used when an OpenAI request specifies both `tools` and `response_format`
    /// under `tool_choice="auto"`: turn N can emit `<tool_call>...</tool_call>`
    /// and turn N+1 is constrained to schema-valid JSON (with an optional JSON
    /// code fence).
    pub(super) fn compile_structural_tag_or_response_format(
        &mut self,
        tags: &[serde_json::Value],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tags.is_empty() {
            return Err(GrammarError::NoTools);
        }
        let single_tag_format = if tags.len() == 1 {
            tags[0].clone()
        } else {
            serde_json::json!({
                "type": "or",
                "elements": tags,
            })
        };
        let single_tag_json = serde_json::json!({
            "type": "structural_tag",
            "format": single_tag_format,
        })
        .to_string();
        let single_tag = xgrammar::Grammar::from_structural_tag(&single_tag_json)
            .map_err(GrammarError::Compilation)?;
        let tool_branch = single_tag
            .one_or_more_ws_separated(stop_after_first)
            .map_err(GrammarError::Compilation)?;

        let rf_inner = match response_format {
            crate::api::ResponseFormatConstraint::JsonObject => {
                xgrammar::Grammar::builtin_json_grammar().map_err(GrammarError::Compilation)?
            }
            crate::api::ResponseFormatConstraint::JsonSchema { schema, strict } => {
                let sanitized = sanitize_json_schema_str(schema)?;
                xgrammar::Grammar::from_json_schema(
                    &sanitized,
                    true,
                    None,
                    None::<(&str, &str)>,
                    *strict,
                    None,
                    false,
                )
                .map_err(GrammarError::Compilation)?
            }
        };
        let rf_branch = rf_inner
            .with_optional_json_fence()
            .map_err(GrammarError::Compilation)?;

        let union = xgrammar::Grammar::union(&[&tool_branch, &rf_branch])
            .map_err(GrammarError::Compilation)?;
        self.compiler
            .compile_grammar(&union)
            .map_err(GrammarError::Compilation)
    }

    /// Build and compile a joint union grammar for DeepSeek-V4.1 (`tools` +
    /// `response_format` with `tool_choice="auto"`), accepting EITHER a valid
    /// DSML `<｜DSML｜ calls>\n...` block OR schema-valid JSON (raw or
    /// optionally fenced with `` ```json ``), while forbidding arbitrary prose.
    pub fn compile_dsml_v41_tool_or_response_format_grammar(
        &mut self,
        tools: &[crate::tool_parser::ToolDefinition],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }
        let wire_tools: Vec<serde_json::Value> = tools
            .iter()
            .map(|t| {
                let mut func = serde_json::json!({
                    "name": t.function.name,
                });
                if let Some(params) = &t.function.parameters {
                    func["parameters"] = params.clone();
                }
                serde_json::json!({
                    "type": t.tool_type,
                    "function": func,
                })
            })
            .collect();
        let max_calls = if stop_after_first {
            1
        } else {
            crate::dsv41::grammar::DEFAULT_MAX_CALLS
        };
        let Some(body) = crate::dsv41::grammar::build_tool_grammar_body(&wire_tools, max_calls)
        else {
            return Err(GrammarError::NoTools);
        };
        let open = crate::dsv41::grammar::dsml_calls_open_tag();
        let close = crate::dsv41::grammar::dsml_calls_close_tag();
        let tags = vec![serde_json::json!({
            "type": "tag",
            "begin": open,
            "content": {"type": "grammar", "grammar": body},
            "end": close,
        })];
        self.compile_structural_tag_or_response_format(&tags, stop_after_first, response_format)
    }

    // ── JSON schema grammar ──

    /// Compile a grammar that enforces a JSON schema (strict mode enabled).
    pub fn compile_json_schema(&mut self, schema: &str) -> Result<CompiledGrammar, GrammarError> {
        self.compile_json_schema_with_strict(schema, true)
    }

    /// Compile a grammar that enforces a JSON schema with configurable
    /// XGrammar `strict_mode`.
    ///
    /// Wraps the JSON schema grammar with optional surrounding ASCII whitespace
    /// (`with_optional_ws`) so leading newlines after `</think>` (e.g.
    /// `\n\n{...}`) are accepted cleanly.
    pub fn compile_json_schema_with_strict(
        &mut self,
        schema: &str,
        strict_mode: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        let sanitized = sanitize_json_schema_str(schema)?;
        let grammar = xgrammar::Grammar::from_json_schema(
            &sanitized,
            true,                 // any_whitespace
            None,                 // indent
            None::<(&str, &str)>, // separators
            strict_mode,          // strict_mode
            None,                 // max_whitespace_cnt
            false,                // print_converted_ebnf
        )
        .and_then(|g| g.with_optional_ws())
        .map_err(GrammarError::Compilation)?;
        self.compiler
            .compile_grammar(&grammar)
            .map_err(GrammarError::Compilation)
    }

    /// Compile the built-in JSON grammar (any valid JSON).
    ///
    /// Wraps with optional surrounding ASCII whitespace (`with_optional_ws`)
    /// so leading newlines after `</think>` are accepted cleanly.
    pub fn compile_json_grammar(&mut self) -> Result<CompiledGrammar, GrammarError> {
        let grammar = xgrammar::Grammar::builtin_json_grammar()
            .and_then(|g| g.with_optional_ws())
            .map_err(GrammarError::Compilation)?;
        self.compiler
            .compile_grammar(&grammar)
            .map_err(GrammarError::Compilation)
    }

    /// Compile a grammar from an EBNF string.
    pub fn compile_ebnf(
        &mut self,
        ebnf: &str,
        root_rule: &str,
    ) -> Result<CompiledGrammar, GrammarError> {
        self.compiler
            .compile_grammar_from_ebnf(ebnf, root_rule)
            .map_err(GrammarError::Compilation)
    }
}

#[cfg(test)]
mod tests {
    use xgrammar::GrammarMatcher;

    use super::*;
    use crate::api::ResponseFormatConstraint;
    use crate::tool_parser::{DsmlV41Parser, FunctionDefinition, ToolCallParser, ToolDefinition};

    fn test_vocab() -> (Vec<String>, Vec<i32>) {
        let mut vocab: Vec<String> = (0u8..128).map(|b| String::from(b as char)).collect();
        vocab.push("\u{ff5c}".to_owned());
        let eos = vocab.len() as i32;
        vocab.push("<｜end▁of▁sentence｜>".to_owned());
        (vocab, vec![eos])
    }

    fn accepts(compiled: &CompiledGrammar, text: &str) -> bool {
        let mut matcher =
            GrammarMatcher::new(compiled, None, true, -1).expect("GrammarMatcher::new");
        matcher.accept_string(text, false) && matcher.is_terminated()
    }

    #[test]
    fn standalone_json_and_schema_grammars_accept_leading_newlines_after_think_close() {
        let (vocab, stop_ids) = test_vocab();
        let mut engine = GrammarEngine::new(&vocab, &stop_ids).expect("GrammarEngine::new");

        let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#;
        let compiled_schema = engine
            .compile_json_schema_with_strict(schema, true)
            .expect("compile_json_schema_with_strict");
        assert!(accepts(&compiled_schema, r#"{"ok":true}"#));
        assert!(accepts(&compiled_schema, "\n\n{\"ok\":true}"));
        assert!(accepts(&compiled_schema, "  \r\n{\"ok\":true}\n"));
        assert!(!accepts(&compiled_schema, "Sure! {\"ok\":true}"));
        assert!(!accepts(&compiled_schema, "\n\n{\"ok\":123}"));

        let compiled_json = engine.compile_json_grammar().expect("compile_json_grammar");
        assert!(accepts(&compiled_json, r#"{"ok":true}"#));
        assert!(accepts(&compiled_json, "\n\n{\"ok\":true}"));
        assert!(!accepts(&compiled_json, "Here is JSON: {\"ok\":true}"));
    }

    #[test]
    fn dsml_v41_tool_or_response_format_union_accepts_dsml_and_json_and_rejects_prose() {
        let (vocab, stop_ids) = test_vocab();
        let mut engine = GrammarEngine::new(&vocab, &stop_ids).expect("GrammarEngine::new");
        let tools = vec![ToolDefinition {
            tool_type: "function".to_owned(),
            function: FunctionDefinition {
                name: "get_weather".to_owned(),
                description: Some("Lookup weather.".to_owned()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                })),
            },
        }];
        let rf = ResponseFormatConstraint::JsonSchema {
            schema: r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}"#.to_owned(),
            strict: true,
        };
        let compiled = DsmlV41Parser
            .compile_tool_or_response_format_grammar(&mut engine, &tools, false, &rf)
            .expect("DsmlV41Parser must support tool|response_format union")
            .expect("union grammar must compile");

        let valid_dsml = "\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"get_weather\">\n\
            <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        assert!(accepts(&compiled, valid_dsml), "valid DSML call accepted");
        assert!(
            accepts(&compiled, "\n\n{\"answer\":\"sunny\"}"),
            "raw JSON with leading newlines accepted"
        );
        assert!(
            accepts(&compiled, "```json\n{\"answer\":\"sunny\"}\n```"),
            "fenced JSON accepted"
        );
        assert!(
            !accepts(&compiled, "The weather in Paris is sunny."),
            "arbitrary prose must be rejected"
        );
        assert!(
            !accepts(&compiled, r#"{"wrong_key":"sunny"}"#),
            "schema-violating JSON must be rejected"
        );
    }
}
