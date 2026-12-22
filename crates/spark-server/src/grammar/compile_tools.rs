// SPDX-License-Identifier: AGPL-3.0-only

//! Tool-call grammar compilation (Hermes, BareJson, Qwen3Coder, Gemma4, MiniMaxXml).

use std::collections::HashMap;

use xgrammar::CompiledGrammar;

use crate::tool_parser::ToolDefinition;

use super::engine::{GrammarEngine, GrammarError};
use super::schema::{enforce_min_length_on_required_strings, sanitize_schema_for_grammar};

impl GrammarEngine {
    // ── Tool call grammars ──

    /// Compile a grammar for Hermes-format tool calls.
    ///
    /// Hermes format: `<tool_call>{"name":"fn","arguments":{...}}</tool_call>`
    ///
    /// Builds raw structural tag JSON with `at_least_one` / `stop_after_first`
    /// directly for `compile_structural_tag`.
    ///
    /// - `use_triggers=true` (tool_choice="auto"): triggers active, model chooses freely
    /// - `use_triggers=false` (tool_choice="required"): at_least_one + stop_after_first
    /// - `stop_after_first=true` with triggers (`parallel_tool_calls=false`):
    ///   the matcher admits only a stop token once the first call closes
    pub fn compile_hermes_tool_grammar(
        &mut self,
        tools: &[ToolDefinition],
        use_triggers: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let mut tag_entries = Vec::with_capacity(tools.len());
        let mut triggers = Vec::new();
        let mut seen_triggers = HashMap::<String, bool>::new();

        for tool in tools {
            let name = &tool.function.name;
            let raw_schema = tool
                .function
                .parameters
                .as_ref()
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
            let raw_schema = match sanitize_schema_for_grammar(&raw_schema) {
                Some(s) => s,
                None => {
                    tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                    continue;
                }
            };
            if raw_schema.get("properties").is_none() && raw_schema.get("type").is_none() {
                tracing::warn!(
                    "Skipping tool '{name}' in grammar — schema has no properties or type"
                );
                continue;
            }
            let schema = if crate::api::chat_phases::agent_guards_enabled() {
                enforce_min_length_on_required_strings(&raw_schema)
            } else {
                raw_schema
            };

            let escaped_name = json_escaped_tool_name(name)?;
            let begin = format!("<tool_call>{{\"name\":{escaped_name},\"arguments\":");
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": begin,
                "content": {"type": "json_schema", "json_schema": schema},
                "end": "}</tool_call>",
            }));

            let trigger = r#"<tool_call>{"name":""#.to_string();
            if !seen_triggers.contains_key(&trigger) {
                seen_triggers.insert(trigger.clone(), true);
                triggers.push(trigger);
            }
        }

        if tag_entries.is_empty() {
            return Err(GrammarError::NoTools);
        }

        // auto: at_least_one=false (model freely chooses text or tool)
        // required: at_least_one=true + stop_after_first=true (EOS suppressed until one tool call)
        // parallel_tool_calls=false: stop_after_first=true in auto mode too.
        let (at_least_one, stop_after_first) = tag_policy(use_triggers, stop_after_first);

        self.compile_structural_tag_raw(&triggers, &tag_entries, at_least_one, stop_after_first)
    }

    /// Compile a grammar for bare-JSON tool calls (no `<tool_call>` wrapper).
    ///
    /// Format: `{"name":"<one_of_tools>","arguments":<schema>}` — top-level
    /// JSON object, nothing else. Used by Nemotron-Super-120B which falls
    /// into degenerate token loops when the qwen3_coder `<tool_call>` wrapper
    /// is forced (its training distribution does not cover that prefix).
    ///
    /// - `use_triggers=true` (tool_choice="auto"): triggers active, model chooses freely
    /// - `use_triggers=false` (tool_choice="required"): at_least_one + stop_after_first
    /// - `stop_after_first=true` with triggers (`parallel_tool_calls=false`):
    ///   the matcher admits only a stop token once the first call closes
    pub fn compile_bare_json_tool_grammar(
        &mut self,
        tools: &[ToolDefinition],
        use_triggers: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let mut tag_entries = Vec::with_capacity(tools.len());
        let mut triggers = Vec::new();
        let mut seen_triggers = HashMap::<String, bool>::new();

        for tool in tools {
            let name = &tool.function.name;
            let raw_schema = tool
                .function
                .parameters
                .as_ref()
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
            let raw_schema = match sanitize_schema_for_grammar(&raw_schema) {
                Some(s) => s,
                None => {
                    tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                    continue;
                }
            };
            if raw_schema.get("properties").is_none() && raw_schema.get("type").is_none() {
                tracing::warn!(
                    "Skipping tool '{name}' in grammar — schema has no properties or type"
                );
                continue;
            }
            let schema = if crate::api::chat_phases::agent_guards_enabled() {
                enforce_min_length_on_required_strings(&raw_schema)
            } else {
                raw_schema
            };

            let escaped_name = json_escaped_tool_name(name)?;
            let begin = format!("{{\"name\":{escaped_name},\"arguments\":");
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": begin,
                "content": {"type": "json_schema", "json_schema": schema},
                "end": "}",
            }));
        }

        let trigger = r#"{"name":""#.to_string();
        if !seen_triggers.contains_key(&trigger) {
            seen_triggers.insert(trigger.clone(), true);
            triggers.push(trigger);
        }

        if tag_entries.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let (at_least_one, stop_after_first) = tag_policy(use_triggers, stop_after_first);

        self.compile_structural_tag_raw(&triggers, &tag_entries, at_least_one, stop_after_first)
    }

    /// Compile a grammar for Qwen3-Coder XML tool calls.
    ///
    /// Format: `<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>`
    ///
    /// Uses XGrammar's `qwen_xml_parameter` content type for native XML parameter support.
    /// Falls back to `json_schema` if `qwen_xml_parameter` is not available in this XGrammar build.
    ///
    /// `stop_after_first` (forced true in required mode) makes the matcher
    /// admit only a stop token once one call closes. In `auto` mode the
    /// per-tool LATE triggers are kept, so the model may still answer in
    /// prose; `emit_step::commit_tool_call_close` then ends the sequence at
    /// the first `</tool_call>` (`parallel_tool_calls=false`).
    pub fn compile_qwen3_coder_tool_grammar(
        &mut self,
        tools: &[ToolDefinition],
        use_triggers: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let mut tag_entries = Vec::with_capacity(tools.len());

        // Pre-sanitize all schemas so the fallback path can reuse them.
        struct SanitizedTool {
            name: String,
            schema: serde_json::Value,
        }
        let mut sanitized_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            let name = &tool.function.name;
            let raw_schema = tool
                .function
                .parameters
                .as_ref()
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
            let raw_schema = match sanitize_schema_for_grammar(&raw_schema) {
                Some(s) => s,
                None => {
                    tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                    continue;
                }
            };
            if raw_schema.get("properties").is_none() && raw_schema.get("type").is_none() {
                tracing::warn!(
                    "Skipping tool '{name}' in grammar — schema has no properties or type"
                );
                continue;
            }
            let schema = if crate::api::chat_phases::agent_guards_enabled() {
                enforce_min_length_on_required_strings(&raw_schema)
            } else {
                raw_schema
            };
            sanitized_tools.push(SanitizedTool {
                name: name.clone(),
                schema,
            });
        }

        for st in &sanitized_tools {
            validate_tag_tool_name(&st.name, "qwen3_coder", &['<', '>', '\n', '\r', '\0'])?;
            let begin = format!("<tool_call>\n<function={}>\n", st.name);
            let end = "\n</function>\n</tool_call>";
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": begin,
                "content": {"type": "qwen_xml_parameter", "json_schema": st.schema},
                "end": end,
            }));
        }

        if tag_entries.is_empty() {
            return Err(GrammarError::NoTools);
        }

        // Trigger selection depends on `use_triggers` (i.e. tool_choice mode):
        //
        // * tool_choice="auto" (use_triggers=true): per-tool LATE triggers
        //   `<tool_call>\n<function=NAME>`. The model is free to emit a
        //   `<tool_call>` token and then *not* commit (e.g. by emitting
        //   plain prose afterwards), which is the ergonomic behaviour
        //   most pass-not-fail scenarios depend on (TC-11 mental math,
        //   TC-39 restraint, TC-43 ask-for-missing-arg, TC-48 multi-turn
        //   email composition). Late triggers preserve that freedom.
        //
        // * tool_choice="required"/specific (use_triggers=false): SHORT
        //   shared trigger `<tool_call>`. Without it, the model can — and
        //   does — emit `<tool_call><tool_call>…` indefinitely under
        //   required mode (`at_least_one=true` only suppresses EOS, it
        //   does not constrain content); LATE triggers stay in
        //   free-preamble forever because the `<tool_call>` special
        //   token never extends to the required `\n<function=` prefix.
        //   The SHORT trigger engages the moment the open token is
        //   sampled, locking xgrammar's `triggered_tags` alternation onto
        //   one of `\n<function=NAME>` for each registered tool — the
        //   `<tool_call><tool_call>…` lockup is unreachable by
        //   construction. Mirrors compile_minimax_xml_tool_grammar's F67
        //   fix for the same xgrammar behaviour pattern.
        // Include the closing `>` delimiter in per-tool LATE triggers so
        // prefix-sharing tool names (e.g. `search` and `search_files`, or
        // `send_message` and `send_message_urgent`) never match multiple
        // triggers in XGrammar's `triggered_tags` validator, and deduplicate
        // in case the caller repeats a tool name.
        let triggers: Vec<String> = if use_triggers {
            let mut seen = HashMap::<String, bool>::new();
            let mut out = Vec::with_capacity(sanitized_tools.len());
            for st in &sanitized_tools {
                let trig = format!("<tool_call>\n<function={}>", st.name);
                if seen.insert(trig.clone(), true).is_none() {
                    out.push(trig);
                }
            }
            out
        } else {
            vec!["<tool_call>".to_string()]
        };

        let (at_least_one, stop_after_first) = tag_policy(use_triggers, stop_after_first);

        match self.compile_structural_tag_raw(
            &triggers,
            &tag_entries,
            at_least_one,
            stop_after_first,
        ) {
            Ok(compiled) => Ok(compiled),
            Err(e) => {
                // Fall back to json_schema content type if qwen_xml_parameter
                // EBNF generation hits an edge case for one of these tool
                // schemas. The fallback path is fully functional — accuracy
                // is comparable, just the grammar is JSON-shaped instead of
                // XML-parameter-shaped under the hood. Emit at INFO with the
                // tool list so a bug report has context to narrow down which
                // schema triggered xgrammar's EBNF parser.
                let tool_names: Vec<&str> =
                    sanitized_tools.iter().map(|st| st.name.as_str()).collect();
                tracing::info!(
                    "qwen_xml_parameter grammar fell back to json_schema ({e:?}). \
                     Functional but slightly looser tool-call grammar. Tools in \
                     this batch: [{}]. If you want to help narrow this down, \
                     set RUST_LOG=trace and re-run — the rejected schema is \
                     emitted at trace level by xgrammar.",
                    tool_names.join(", "),
                );
                let tag_entries_fallback: Vec<serde_json::Value> = sanitized_tools
                    .iter()
                    .map(|st| {
                        serde_json::json!({
                            "type": "tag",
                            "begin": format!("<tool_call>\n<function={}>\n", st.name),
                            "content": {"type": "json_schema", "json_schema": st.schema},
                            "end": "\n</function>\n</tool_call>",
                        })
                    })
                    .collect();
                self.compile_structural_tag_raw(
                    &triggers,
                    &tag_entries_fallback,
                    at_least_one,
                    stop_after_first,
                )
            }
        }
    }

    /// Compile a grammar for Gemma-4 native tool calls.
    ///
    /// Gemma-4's native format uses special sentinel tokens:
    ///   `<|tool_call>call:NAME{"key":"val",...}<tool_call|>`
    ///
    /// We use standard JSON for the argument block (unlike Gemma's original
    /// unquoted-key / `<|"|>` delimiter format). The existing parser
    /// (`parse_gemma4_native_call` in tool_parser.rs) accepts standard JSON
    /// transparently: the `gemma4_to_json` converter is a no-op when the body
    /// is already valid JSON, and unquoted-key quoting only fires when needed.
    ///
    /// Grammar-constraining the output ensures the model ALWAYS emits the
    /// exact `<|tool_call>call:NAME{...}<tool_call|>` framing instead of
    /// narrating tool calls in plain text (the WARN root cause on 26B Search
    /// and 31B Weather+Search).
    pub fn compile_gemma4_tool_grammar(
        &mut self,
        tools: &[ToolDefinition],
        use_triggers: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let mut tag_entries = Vec::with_capacity(tools.len());
        let mut triggers = Vec::new();
        let mut seen_triggers = HashMap::<String, bool>::new();

        for tool in tools {
            let name = &tool.function.name;
            let raw_schema = tool
                .function
                .parameters
                .as_ref()
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
            let raw_schema = match sanitize_schema_for_grammar(&raw_schema) {
                Some(s) => s,
                None => {
                    tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                    continue;
                }
            };
            if raw_schema.get("properties").is_none() && raw_schema.get("type").is_none() {
                tracing::warn!(
                    "Skipping tool '{name}' in grammar — schema has no properties or type"
                );
                continue;
            }
            let schema = if crate::api::chat_phases::agent_guards_enabled() {
                enforce_min_length_on_required_strings(&raw_schema)
            } else {
                raw_schema
            };

            // Gemma-4 sentinel tokens frame the call; JSON body in between.
            validate_tag_tool_name(
                name,
                "gemma4",
                &['{', '}', '<', '>', '\n', '\r', '\0', ' ', '\t'],
            )?;
            let begin = format!("<|tool_call>call:{name}");
            let end = "<tool_call|>";
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": begin,
                "content": {"type": "json_schema", "json_schema": schema},
                "end": end,
            }));

            let trigger = "<|tool_call>call:".to_string();
            if !seen_triggers.contains_key(&trigger) {
                seen_triggers.insert(trigger.clone(), true);
                triggers.push(trigger);
            }
        }

        if tag_entries.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let (at_least_one, stop_after_first) = tag_policy(use_triggers, stop_after_first);

        self.compile_structural_tag_raw(&triggers, &tag_entries, at_least_one, stop_after_first)
    }

    /// F66 (2026-04-29): MiniMax M2.7 XML tool-call grammar.
    ///
    /// Native MiniMax format:
    /// ```xml
    /// <minimax:tool_call>
    /// <invoke name="tool_name">
    /// <parameter name="key1">value1</parameter>
    /// <parameter name="key2">value2</parameter>
    /// </invoke>
    /// </minimax:tool_call>
    /// ```
    ///
    /// Without this grammar, fix39 testing showed the model emit doubled
    /// tokens (`<invokeinvoke`, `<parameterparameter`, repeated phrases)
    /// when invoked through `--tool-call-parser minimax_xml` — XGrammar
    /// was warning "unknown parser format 'minimax_xml', skipping
    /// constrained decoding" and the unconstrained model freelanced
    /// into degenerate token loops at the tool-call boundary.
    ///
    /// Strategy: per-tool structural_tag with the OUTER frame fixed
    /// (`<minimax:tool_call>\n<invoke name="X">` and the closing
    /// `</invoke>\n</minimax:tool_call>`) and `any_text` for the body.
    /// This forces the wrapper structure to be exactly right (eliminates
    /// the `<invokeinvoke` corruption) while letting the model emit any
    /// `<parameter name="K">V</parameter>` sequence inside — the
    /// MinimaxXmlParser at parse time extracts those parameters from the
    /// body.
    ///
    /// The looser `any_text` body content was chosen over a strict
    /// per-parameter schema (which would require a custom EBNF or
    /// nested triggered_tags) because:
    ///   1. The OUTER frame doubling is the actual corruption source —
    ///      eliminating it stops the loop class.
    ///   2. MiniMax M2.7 is well-trained on the inner format and emits
    ///      it cleanly when the outer framing is constrained.
    ///   3. The output-side MinimaxXmlParser performs the strict
    ///      structural validation when extracting parameters.
    pub fn compile_minimax_xml_tool_grammar(
        &mut self,
        tools: &[ToolDefinition],
        use_triggers: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }

        let mut tag_entries = Vec::with_capacity(tools.len());

        for tool in tools {
            let name = &tool.function.name;
            // Schema sanitization (kept consistent with other parsers
            // even though we don't use the schema for body constraint
            // — this still catches malformed schemas at compile time
            // so they're reported uniformly).
            let raw_schema = tool
                .function
                .parameters
                .as_ref()
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
            if sanitize_schema_for_grammar(&raw_schema).is_none() {
                tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                continue;
            }

            validate_tag_tool_name(name, "minimax_xml", &['"', '<', '>', '\n', '\r', '\0'])?;
            let begin = format!("<minimax:tool_call>\n<invoke name=\"{name}\">");
            let end = "</invoke>\n</minimax:tool_call>";
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": begin,
                "content": {"type": "any_text"},
                "end": end,
            }));
        }

        if tag_entries.is_empty() {
            return Err(GrammarError::NoTools);
        }

        // F67 (2026-04-29): SHORT shared trigger. xgrammar's
        // `triggered_tags` matcher is fully unconstrained until a
        // complete trigger string has been emitted; only after that
        // does it lock subsequent tokens to one of the registered
        // `tag.begin` continuations. With per-tool LATE triggers like
        // `<minimax:tool_call>\n<invoke name="bash"`, the model could
        // emit `<minimax:tool_call></minimax:tool_call>` (no `\n<invoke
        // …>` ever appears), the trigger never fired, and `at_least_one`
        // only blocked EOS — producing the
        // `<minimax:tool_call></minimax:tool_call>...` envelope loop
        // observed in fix40 live testing. The SHORT trigger
        // `<minimax:tool_call>` engages the moment the model opens the
        // envelope, after which xgrammar's TagDispatch alternation
        // forces one of `\n<invoke name="<TOOL>">` for each registered
        // tool — making the close-immediate degenerate output
        // unreachable by construction (proved by
        // `test_minimax_xml_grammar_rejects_degenerate`).
        let triggers = vec!["<minimax:tool_call>".to_string()];

        let (at_least_one, stop_after_first) = tag_policy(use_triggers, stop_after_first);

        self.compile_structural_tag_raw(&triggers, &tag_entries, at_least_one, stop_after_first)
    }

    /// Joint `tools | response_format` union grammar for Hermes-format tool calls.
    pub fn compile_hermes_tool_or_response_format_grammar(
        &mut self,
        tools: &[ToolDefinition],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        let sanitized = sanitize_tools(tools)?;
        let mut tag_entries = Vec::with_capacity(sanitized.len());
        for st in &sanitized {
            let escaped_name = json_escaped_tool_name(&st.name)?;
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": format!("<tool_call>{{\"name\":{escaped_name},\"arguments\":"),
                "content": {"type": "json_schema", "json_schema": st.schema},
                "end": "}</tool_call>",
            }));
        }
        self.compile_structural_tag_or_response_format(
            &tag_entries,
            stop_after_first,
            response_format,
        )
    }

    /// Joint `tools | response_format` union grammar for bare-JSON tool calls.
    pub fn compile_bare_json_tool_or_response_format_grammar(
        &mut self,
        tools: &[ToolDefinition],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        let sanitized = sanitize_tools(tools)?;
        let mut tag_entries = Vec::with_capacity(sanitized.len());
        for st in &sanitized {
            let escaped_name = json_escaped_tool_name(&st.name)?;
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": format!("{{\"name\":{escaped_name},\"arguments\":"),
                "content": {"type": "json_schema", "json_schema": st.schema},
                "end": "}",
            }));
        }
        self.compile_structural_tag_or_response_format(
            &tag_entries,
            stop_after_first,
            response_format,
        )
    }

    /// Joint `tools | response_format` union grammar for Qwen3-Coder XML tool calls.
    ///
    /// Accepts either one or more `<tool_call>\n<function=NAME>\n...\n</function>\n</tool_call>`
    /// blocks (falling back to `json_schema` body content if `qwen_xml_parameter`
    /// hits an EBNF edge case) OR a raw JSON value matching `response_format`.
    pub fn compile_qwen3_coder_tool_or_response_format_grammar(
        &mut self,
        tools: &[ToolDefinition],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        let sanitized = sanitize_tools(tools)?;
        let mut tag_entries = Vec::with_capacity(sanitized.len());
        for st in &sanitized {
            validate_tag_tool_name(&st.name, "qwen3_coder", &['<', '>', '\n', '\r', '\0'])?;
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": format!("<tool_call>\n<function={}>\n", st.name),
                "content": {"type": "qwen_xml_parameter", "json_schema": st.schema},
                "end": "\n</function>\n</tool_call>",
            }));
        }

        match self.compile_structural_tag_or_response_format(
            &tag_entries,
            stop_after_first,
            response_format,
        ) {
            Ok(compiled) => Ok(compiled),
            Err(e) => {
                let tool_names: Vec<&str> = sanitized.iter().map(|st| st.name.as_str()).collect();
                tracing::info!(
                    "qwen_xml_parameter joint response_format grammar fell back to json_schema \
                     body ({e:?}). Tools: [{}]",
                    tool_names.join(", "),
                );
                let tag_entries_fallback: Vec<serde_json::Value> = sanitized
                    .iter()
                    .map(|st| {
                        serde_json::json!({
                            "type": "tag",
                            "begin": format!("<tool_call>\n<function={}>\n", st.name),
                            "content": {"type": "json_schema", "json_schema": st.schema},
                            "end": "\n</function>\n</tool_call>",
                        })
                    })
                    .collect();
                self.compile_structural_tag_or_response_format(
                    &tag_entries_fallback,
                    stop_after_first,
                    response_format,
                )
            }
        }
    }

    /// Joint `tools | response_format` union grammar for Gemma-4 native tool calls.
    pub fn compile_gemma4_tool_or_response_format_grammar(
        &mut self,
        tools: &[ToolDefinition],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        let sanitized = sanitize_tools(tools)?;
        let mut tag_entries = Vec::with_capacity(sanitized.len());
        for st in &sanitized {
            validate_tag_tool_name(
                &st.name,
                "gemma4",
                &['{', '}', '<', '>', '\n', '\r', '\0', ' ', '\t'],
            )?;
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": format!("<|tool_call>call:{}", st.name),
                "content": {"type": "json_schema", "json_schema": st.schema},
                "end": "<tool_call|>",
            }));
        }
        self.compile_structural_tag_or_response_format(
            &tag_entries,
            stop_after_first,
            response_format,
        )
    }

    /// Joint `tools | response_format` union grammar for MiniMax XML tool calls.
    pub fn compile_minimax_xml_tool_or_response_format_grammar(
        &mut self,
        tools: &[ToolDefinition],
        stop_after_first: bool,
        response_format: &crate::api::ResponseFormatConstraint,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }
        let mut tag_entries = Vec::with_capacity(tools.len());
        for tool in tools {
            let name = &tool.function.name;
            let raw_schema = tool
                .function
                .parameters
                .as_ref()
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
            if sanitize_schema_for_grammar(&raw_schema).is_none() {
                tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                continue;
            }
            validate_tag_tool_name(name, "minimax_xml", &['"', '<', '>', '\n', '\r', '\0'])?;
            tag_entries.push(serde_json::json!({
                "type": "tag",
                "begin": format!("<minimax:tool_call>\n<invoke name=\"{name}\">"),
                "content": {"type": "any_text"},
                "end": "</invoke>\n</minimax:tool_call>",
            }));
        }
        if tag_entries.is_empty() {
            return Err(GrammarError::NoTools);
        }
        self.compile_structural_tag_or_response_format(
            &tag_entries,
            stop_after_first,
            response_format,
        )
    }
}

struct SanitizedTool {
    name: String,
    schema: serde_json::Value,
}

fn sanitize_tools(tools: &[ToolDefinition]) -> Result<Vec<SanitizedTool>, GrammarError> {
    if tools.is_empty() {
        return Err(GrammarError::NoTools);
    }
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let name = &tool.function.name;
        let raw_schema = tool
            .function
            .parameters
            .as_ref()
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}}));
        let raw_schema = match sanitize_schema_for_grammar(&raw_schema) {
            Some(s) => s,
            None => {
                tracing::warn!("Skipping tool '{name}' in grammar — schema unsanitizable");
                continue;
            }
        };
        if raw_schema.get("properties").is_none() && raw_schema.get("type").is_none() {
            tracing::warn!("Skipping tool '{name}' in grammar — schema has no properties or type");
            continue;
        }
        let schema = if crate::api::chat_phases::agent_guards_enabled() {
            enforce_min_length_on_required_strings(&raw_schema)
        } else {
            raw_schema
        };
        out.push(SanitizedTool {
            name: name.clone(),
            schema,
        });
    }
    if out.is_empty() {
        return Err(GrammarError::NoTools);
    }
    Ok(out)
}

/// Structural-tag termination policy shared by every tool grammar.
///
/// `tool_choice="required"`/specific (`use_triggers=false`) always needs one
/// call and stops after it. In `auto` mode the request may still ask to stop
/// after the first call (`parallel_tool_calls=false`); the model keeps the
/// freedom to answer in prose instead.
pub(super) fn tag_policy(use_triggers: bool, stop_after_first: bool) -> (bool, bool) {
    let at_least_one = !use_triggers;
    (at_least_one, stop_after_first || at_least_one)
}

fn json_escaped_tool_name(name: &str) -> Result<String, GrammarError> {
    if name.is_empty() {
        return Err(GrammarError::InvalidSchema(
            "tool name must not be empty".to_owned(),
        ));
    }
    serde_json::to_string(name)
        .map_err(|e| GrammarError::InvalidSchema(format!("invalid tool name {name:?}: {e}")))
}

fn validate_tag_tool_name(
    name: &str,
    format: &str,
    forbidden: &[char],
) -> Result<(), GrammarError> {
    if name.is_empty() {
        return Err(GrammarError::InvalidSchema(format!(
            "{format} tool name must not be empty"
        )));
    }
    if let Some(ch) = name.chars().find(|c| forbidden.contains(c)) {
        return Err(GrammarError::InvalidSchema(format!(
            "{format} tool name {name:?} contains illegal delimiter character {ch:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tool_name_tests {
    use super::{json_escaped_tool_name, validate_tag_tool_name};

    #[test]
    fn json_escaped_tool_name_escapes_quotes_and_backslashes() {
        let escaped = json_escaped_tool_name(r#"a"b\c"#).expect("valid JSON string");
        assert_eq!(escaped, r#""a\"b\\c""#);
        let wire = format!(r#"{{"name":{escaped},"arguments":{{}}}}"#);
        let parsed: serde_json::Value =
            serde_json::from_str(&wire).expect("escaped tool name must form valid JSON");
        assert_eq!(parsed["name"], r#"a"b\c"#);
        assert!(json_escaped_tool_name("").is_err());
    }

    #[test]
    fn validate_tag_tool_name_rejects_delimiters_and_allows_identifiers() {
        assert!(
            validate_tag_tool_name("mcp__fs__read-file.v1", "qwen3_coder", &['<', '>']).is_ok()
        );
        assert!(validate_tag_tool_name("bad>name", "qwen3_coder", &['<', '>']).is_err());
        assert!(validate_tag_tool_name("bad\"name", "minimax_xml", &['"', '<', '>']).is_err());
        assert!(validate_tag_tool_name("bad{name", "gemma4", &['{', '}', '<', '>']).is_err());
        assert!(validate_tag_tool_name("", "gemma4", &['{', '}']).is_err());
    }
}
