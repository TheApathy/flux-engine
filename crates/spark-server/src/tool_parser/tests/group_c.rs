// SPDX-License-Identifier: AGPL-3.0-only
#![allow(unused_imports, dead_code)]

use super::super::*;

#[test]
fn parse_mistral_nested_json_args() {
    let input =
        r#"[TOOL_CALLS]search[ARGS]{"filters":{"year":2025,"tags":["rust","cuda"]},"limit":10}"#;
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 1);
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["filters"]["year"], 2025);
    assert_eq!(args["filters"]["tags"][1], "cuda");
    assert_eq!(args["limit"], 10);
}

#[test]
fn parse_mistral_with_whitespace() {
    let input = "[TOOL_CALLS] get_weather [ARGS]\n{\n  \"location\": \"Paris\"\n}";
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
}

#[test]
fn streaming_detector_mistral_single() {
    let mut det = StreamingToolDetector::new();
    let out = det.process("Let me check.[TOOL_CALLS]get_weather[ARGS]{\"location\":\"Paris\"}");
    // Expect: Content("Let me check.") + ToolCallStart + ToolCallDelta + ToolCallEnd
    assert!(out.len() >= 4);
    assert!(matches!(&out[0], DetectorOutput::Content(s) if s.contains("Let me check")));
    assert!(matches!(&out[1], DetectorOutput::ToolCallStart { name, .. } if name == "get_weather"));
    assert!(matches!(&out[2], DetectorOutput::ToolCallDelta { .. }));
    assert!(matches!(&out[3], DetectorOutput::ToolCallEnd { .. }));
    assert!(det.has_tool_calls());
}

#[test]
fn streaming_detector_mistral_split_tokens() {
    // Simulate token-by-token streaming of a Mistral tool call.
    let mut det = StreamingToolDetector::new();
    let chunks = [
        "[TOOL_",
        "CALLS]",
        "get_weather",
        "[ARGS]",
        "{\"city\":",
        "\"Paris",
        "\"}",
    ];
    let mut outs: Vec<DetectorOutput> = Vec::new();
    for c in chunks {
        outs.extend(det.process(c));
    }
    assert!(
        det.has_tool_calls(),
        "Expected tool call, got {} events",
        outs.len()
    );
    let has_start = outs
        .iter()
        .any(|o| matches!(o, DetectorOutput::ToolCallStart { name, .. } if name == "get_weather"));
    assert!(has_start, "Missing ToolCallStart");
    let has_delta = outs
        .iter()
        .any(|o| matches!(o, DetectorOutput::ToolCallDelta { args, .. } if args.contains("Paris")));
    assert!(has_delta, "Missing ToolCallDelta with Paris");
}

#[test]
fn mistral_native_parser_format_tool_calls() {
    let parser = MistralNativeParser;
    let calls = vec![IncomingToolCall {
        id: Some("call_1".into()),
        function: IncomingFunction {
            name: "get_weather".into(),
            arguments: r#"{"location":"Paris"}"#.into(),
        },
    }];
    let formatted = parser.format_tool_calls(&calls);
    assert!(formatted.contains("[TOOL_CALLS]"));
    assert!(formatted.contains("get_weather"));
    assert!(formatted.contains("[ARGS]"));
    assert!(formatted.contains("Paris"));
}

#[test]
fn mistral_native_parser_name_and_dispatch() {
    let p = ToolCallFormat::Mistral.into_parser();
    assert_eq!(p.name(), "mistral");
    assert!("mistral".parse::<ToolCallFormat>().is_ok());
}

#[test]
fn find_balanced_json_end_simple() {
    assert_eq!(find_balanced_json_end(r#"{"a":1}"#), Some(7));
    assert_eq!(find_balanced_json_end(r#"{"a":{"b":2}}"#), Some(13));
    assert_eq!(find_balanced_json_end(r#"{"a":1}extra"#), Some(7));
    assert_eq!(find_balanced_json_end(r#"{"a":1"#), None);
    assert_eq!(find_balanced_json_end("not json"), None);
}

#[test]
fn find_balanced_json_end_string_braces() {
    // Braces inside strings must not affect depth counting.
    assert_eq!(find_balanced_json_end(r#"{"msg":"hi } there"}"#), Some(20));
    // Escaped quotes must not terminate the string.
    assert_eq!(find_balanced_json_end(r#"{"msg":"say \"hi\""}"#), Some(20));
}

#[test]
fn parse_mistral_truncated_args_recovered() {
    // Complete first call parses with its args; the second call's truncated
    // JSON object has no balanced closing `}` so it falls back to `{}`.
    let input = "[TOOL_CALLS]search[ARGS]{\"q\":\"rust\"}[TOOL_CALLS]broken[ARGS]{\"incomp";
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].function.name, "search");
    assert_eq!(calls[0].function.arguments, r#"{"q":"rust"}"#);
    assert_eq!(calls[1].function.name, "broken");
    assert_eq!(calls[1].function.arguments, "{}");
}

#[test]
fn repair_bare_object_json_handles_escaped_backslash_and_control_chars() {
    let repaired = repair_bare_object_json("{path:\"C:\\\\\", note:line1\nline2\tC:\\x}");
    let parsed: serde_json::Value = serde_json::from_str(&repaired).expect("valid JSON");
    assert_eq!(parsed["path"], "C:\\");
    assert_eq!(parsed["note"], "line1\nline2\tC:\\x");
}

#[test]
fn parse_gemma4_native_call_strips_trailing_text_and_repairs_bare_json() {
    let tc = parse_gemma4_native_call("call:search{q:<|\"|>rust<|\"|>} trailing prose")
        .expect("parses despite trailing text");
    assert_eq!(tc.function.name, "search");
    let args: serde_json::Value = serde_json::from_str(&tc.function.arguments).unwrap();
    assert_eq!(args["q"], "rust");
}

#[test]
fn bare_function_attr_does_not_break_on_nested_close_function_tag() {
    let input = "<function=write><parameter=code>before</function>after</parameter></function>";
    let (_, calls) = parse_bare_function_calls(input);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "write");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["code"], "before</function>after");
    assert_eq!(
        bare_function_end("<function=write><parameter=code>before</function>"),
        None
    );
    assert_eq!(bare_function_end(input), Some(input.len()));
}

#[test]
fn harvest_attribute_params_stops_at_sibling_function_boundary() {
    let input = "<tool_call>\
        <function=first><parameter name=\"a\">val_a</function>\
        <function=second><parameter name=\"b\">val_b</parameter></function>\
        </tool_call>";
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 2);
    let a: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    let b: serde_json::Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
    assert_eq!(a["a"], "val_a");
    assert!(a.get("b").is_none());
    assert_eq!(b["b"], "val_b");
}

#[test]
fn tool_choice_instruction_matches_each_parser_wire_format() {
    let tools = vec![ToolDefinition {
        tool_type: "function".into(),
        function: FunctionDefinition {
            name: "ping".into(),
            description: None,
            parameters: None,
        },
    }];
    let req = ToolChoice::Mode("required".into());
    let bare = BareJsonParser.system_prompt(&tools, &req);
    assert!(bare.contains("a bare JSON tool-call object"), "{bare}");
    assert!(!bare.contains("a <tool_call> block"), "{bare}");
    let mm = MinimaxXmlParser.system_prompt(&tools, &req);
    assert!(mm.contains("a <minimax:tool_call> block"), "{mm}");
    assert!(!mm.contains("a <tool_call> block"), "{mm}");
    let mis = MistralNativeParser.system_prompt(&tools, &req);
    assert!(mis.contains("a [TOOL_CALLS] invocation"), "{mis}");
    assert!(!mis.contains("a <tool_call> block"), "{mis}");
}

#[test]
fn qwen3_tool_call_close_inside_param_value_not_terminating() {
    // A parameter value contains the literal `</tool_call>` substring.
    // The bare `find` would terminate the call body early; the new
    // depth-aware scan must wait for the close after `</parameter>`.
    let input = "<tool_call>\n<function=write>\n<parameter=content>before</tool_call> after</parameter>\n</function>\n</tool_call>";
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "write");
    assert!(
        calls[0].function.arguments.contains("</tool_call>"),
        "value should preserve embedded close substring: {}",
        calls[0].function.arguments,
    );
}

#[test]
fn qwen3_missing_param_close_doesnt_swallow_next_param() {
    // If a parameter is missing its `</parameter>` close, recovery
    // should stop at the next `<parameter=` so the subsequent param
    // is not absorbed into the prior value (vllm #38158 regression).
    let input = "<tool_call>\n<function=foo>\n<parameter=a>first<parameter=b>second</parameter>\n</function>\n</tool_call>";
    let (_, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 1);
    let args: serde_json::Value =
        serde_json::from_str(&calls[0].function.arguments).expect("args parse");
    assert_eq!(args["a"].as_str().unwrap_or(""), "first");
    assert_eq!(args["b"].as_str().unwrap_or(""), "second");
}

// ── Salvage pass: <parameter=NAME> mis-typed as <function=NAME> ──

#[test]
fn salvage_param_as_function_recovers_write_call() {
    // Regression: when a model emits `<parameter=write>` instead of
    // `<function=write>` without a `<tool_call>` wrapper, the salvage pass
    // must still reconstruct the call.
    let input = "<parameter=write>\n\
            <parameter=content>\n\
            [package]\nname = \"calc\"\nversion = \"0.1.0\"\n\
            </parameter>\n\
            <parameter=filePath>\n\
            /tmp/calc-test26/Cargo.toml\n\
            </parameter>\n\
            </function>";
    let pipeline = ToolCallPipeline::bare_function_default();
    let (_content, calls) = pipeline.run(input);
    assert_eq!(calls.len(), 1, "salvage should recover exactly one call");
    assert_eq!(calls[0].function.name, "write");
    let args: serde_json::Value =
        serde_json::from_str(&calls[0].function.arguments).expect("args parse");
    assert!(
        args["content"].as_str().unwrap_or("").contains("[package]"),
        "content arg should carry the Cargo.toml body: {}",
        calls[0].function.arguments,
    );
    assert_eq!(
        args["filePath"].as_str().unwrap_or(""),
        "/tmp/calc-test26/Cargo.toml"
    );
}

#[test]
fn salvage_does_not_fire_when_legitimate_function_opener_present() {
    // A well-formed `<function=X>` block must be handled by the primary
    // pass; the salvage must not double-parse / misfire.
    let input = "prelude\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>";
    let pipeline = ToolCallPipeline::bare_function_default();
    let (content, calls) = pipeline.run(input);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "bash");
    assert_eq!(content.as_deref(), Some("prelude"));
}

#[test]
fn salvage_requires_closing_function_tag() {
    // Malformed output WITHOUT a `</function>` close is ambiguous — it
    // might be genuine prose that happens to use the `<parameter=...>`
    // syntax. Salvage must NOT fire.
    let input = "Some prose with <parameter=key> but no close tag.";
    let pipeline = ToolCallPipeline::bare_function_default();
    let (_content, calls) = pipeline.run(input);
    assert!(
        calls.is_empty(),
        "salvage must not fire without </function>"
    );
}

#[test]
fn salvage_rejects_non_identifier_name() {
    // First `<parameter=...>` has a non-identifier name → reject the
    // salvage entirely (don't treat punctuation / URL-like values as a
    // function name).
    let input = "<parameter=some/thing>\n\
            <parameter=k>v</parameter>\n\
            </function>";
    let pipeline = ToolCallPipeline::bare_function_default();
    let (_content, calls) = pipeline.run(input);
    assert!(
        calls.is_empty(),
        "non-identifier first param must not salvage"
    );
}

// ── qwen3_coder system-prompt anti-narration hardening ──

#[test]
fn qwen3_coder_prompt_has_antinarration_hardening() {
    // Regression pin for the anti-narration / declarative-logic
    // structure of the qwen3_coder parser's system prompt.
    // F34 (2026-04-26): replaced the prior 50-line WRONG-pattern
    // wall with a single positive-shot example + declarative
    // sentence (per Wei et al. on contrastive in-context
    // learning — negative examples imitation-trap pattern
    // models).
    let parser = Qwen3CoderParser;
    let prompt = parser.system_prompt(&[], &ToolChoice::Mode("auto".into()));
    // <IMMEDIATE_TOOL_USE> block is still present.
    assert!(
        prompt.contains("<IMMEDIATE_TOOL_USE>"),
        "IMMEDIATE_TOOL_USE block missing"
    );
    // Declarative sentence about parameter values being the only
    // place tool inputs should appear (replaces the old WRONG/
    // RIGHT walls).
    assert!(
        prompt.contains("ONLY place file content, commands"),
        "declarative parameter-content sentence missing"
    );
    // Anti-simulation rule preserved.
    assert!(
        prompt.contains("NEVER simulate a tool response"),
        "anti-simulation rule missing"
    );
    // Bare-tag rule preserved.
    assert!(
        prompt.contains("NEVER emit bare tags"),
        "bare-tag rule missing"
    );
    // Existing required-param rule preserved.
    assert!(
        prompt.contains("EVERY required parameter MUST have a non-empty value"),
        "required-param rule missing"
    );
}

#[test]
fn qwen3_coder_f33_bash_description_has_retry_rule() {
    // F33 (2026-04-26): the Bash tool's `description` field
    // gets a one-line retry rule appended so the model sees it
    // on every Bash call (tool descriptions are part of the
    // schema render, attended every emission).
    let parser = Qwen3CoderParser;
    let bash_tool = ToolDefinition {
        tool_type: "function".into(),
        function: FunctionDefinition {
            name: "Bash".into(),
            description: Some("Execute a shell command.".into()),
            parameters: None,
        },
    };
    let prompt = parser.system_prompt(
        std::slice::from_ref(&bash_tool),
        &ToolChoice::Mode("auto".into()),
    );
    assert!(
        prompt.contains("[atlas-f33]"),
        "F33 marker missing from Bash description"
    );
    assert!(
        prompt.contains("do NOT retry the same command"),
        "F33 retry-rule body missing from Bash description"
    );
    // Other tools should not be touched.
    let write_tool = ToolDefinition {
        tool_type: "function".into(),
        function: FunctionDefinition {
            name: "Write".into(),
            description: Some("Write a file.".into()),
            parameters: None,
        },
    };
    let prompt_write_only = parser.system_prompt(
        std::slice::from_ref(&write_tool),
        &ToolChoice::Mode("auto".into()),
    );
    assert!(
        !prompt_write_only.contains("[atlas-f33]"),
        "F33 marker should only attach to Bash, not Write"
    );
}

// ── Per-parser LeakMarkers ──

#[test]
fn leak_markers_default_is_empty() {
    // A parser without an override returns `LeakMarkers::EMPTY` — the
    // sanitizer short-circuits to pass-through. Cover every parser
    // that opts out.
    let defaults: &[Box<dyn ToolCallParser>] = &[
        Box::new(HermesParser),
        Box::new(Gemma4Parser),
        Box::new(MistralNativeParser),
        Box::new(BareJsonParser),
    ];
    for parser in defaults {
        let m = parser.leak_markers();
        assert!(
            m.orphan_open.is_empty(),
            "{}: orphan_open should be empty by default",
            parser.name()
        );
        assert!(
            m.close.is_empty(),
            "{}: close should be empty by default",
            parser.name()
        );
    }
}

#[test]
fn leak_markers_qwen3_coder_has_parameter_open() {
    let m = Qwen3CoderParser.leak_markers();
    // `<parameter=` catches the common orphan-param leak; `<tool_response>`
    // catches hallucinated simulated tool exchanges.
    assert!(m.orphan_open.contains(&"<parameter="));
    assert!(m.orphan_open.contains(&"<tool_response>"));
    assert!(m.close.contains(&"</parameter>"));
    assert!(m.close.contains(&"</function>"));
    assert!(m.close.contains(&"</tool_call>"));
    assert!(m.close.contains(&"</tool_response>"));
}

#[test]
fn leak_markers_minimax_has_invoke_open() {
    let m = MinimaxXmlParser.leak_markers();
    // Both inner-element starts should be declared so a truncated
    // `<invoke name="write">` leaks don't bypass the scanner just
    // because no `<parameter name=` was emitted yet.
    assert!(m.orphan_open.contains(&"<invoke name=\""));
    assert!(m.orphan_open.contains(&"<parameter name=\""));
    // Close set must include the outer namespaced tag AND the
    // detector-rewritten bare `</tool_call>`.
    assert!(m.close.contains(&"</invoke>"));
    assert!(m.close.contains(&"</parameter>"));
    assert!(m.close.contains(&"</minimax:tool_call>"));
    assert!(m.close.contains(&"</tool_call>"));
}

// ────────────────────────────────────────────────────────────────────────
// MCP separator-drift fuzzy match
//
// Quantized models occasionally drop or duplicate an underscore in MCP-style
// tool names (`mcp__discord__...`), causing strict equality and substring
// fuzzy strategies to miss. `validate_tool_calls` repairs these via the
// normalize-separators strategy before failing.
// ────────────────────────────────────────────────────────────────────────

fn _mcp_tool(name: &str) -> ToolDefinition {
    ToolDefinition {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: None,
            parameters: Some(serde_json::json!({})),
        },
    }
}

fn _mcp_call(name: &str) -> ToolCall {
    ToolCall {
        id: "call_test".to_string(),
        call_type: "function".to_string(),
        function: FunctionCall {
            name: name.to_string(),
            arguments: "{}".to_string(),
        },
    }
}

#[test]
fn fuzzy_repair_mcp_double_underscore_dropped() {
    let tools = vec![_mcp_tool("mcp__discord__discord_send")];
    let calls = vec![_mcp_call("mcp_discord__discord_send")];
    let v = validate_tool_calls(calls, &tools);
    assert!(v.errors.is_empty(), "errors: {:?}", v.errors);
    assert_eq!(v.valid.len(), 1);
    assert_eq!(v.valid[0].function.name, "mcp__discord__discord_send");
}

#[test]
fn fuzzy_repair_mcp_double_underscore_added() {
    let tools = vec![_mcp_tool("mcp_discord_send")];
    let calls = vec![_mcp_call("mcp__discord__send")];
    let v = validate_tool_calls(calls, &tools);
    assert!(v.errors.is_empty(), "errors: {:?}", v.errors);
    assert_eq!(v.valid.len(), 1);
    assert_eq!(v.valid[0].function.name, "mcp_discord_send");
}

#[test]
fn fuzzy_repair_dash_vs_underscore() {
    let tools = vec![_mcp_tool("read-file")];
    let calls = vec![_mcp_call("read_file")];
    let v = validate_tool_calls(calls, &tools);
    assert!(v.errors.is_empty(), "errors: {:?}", v.errors);
    assert_eq!(v.valid.len(), 1);
    assert_eq!(v.valid[0].function.name, "read-file");
}

#[test]
fn fuzzy_repair_case_insensitive() {
    let tools = vec![_mcp_tool("get_weather")];
    let calls = vec![_mcp_call("Get_Weather")];
    let v = validate_tool_calls(calls, &tools);
    assert!(v.errors.is_empty(), "errors: {:?}", v.errors);
    assert_eq!(v.valid.len(), 1);
    assert_eq!(v.valid[0].function.name, "get_weather");
}

#[test]
fn fuzzy_repair_no_false_positive_on_distinct_names() {
    let tools = vec![_mcp_tool("get_weather"), _mcp_tool("get_news")];
    let calls = vec![_mcp_call("get_unknown")];
    let v = validate_tool_calls(calls, &tools);
    // Neither tool is a separator-normalized exact match for "get_unknown".
    // Substring strategies also reject. Should error cleanly.
    assert_eq!(v.valid.len(), 0);
    assert_eq!(v.errors.len(), 1);
    assert!(v.errors[0].contains("Unknown tool"));
}

#[test]
fn bare_qwen3_function_write_file_with_go_struct_literals_not_hijacked_by_bare_identifier() {
    let input = "Let's implement the transfer ledger in Go.\n\
<function=write_file>\n\
<parameter=path>ledger.go</parameter>\n\
<parameter=content>\n\
package ledger\n\
\n\
type Receipt struct{}\n\
type Result struct{}\n\
\n\
func Transfer() (Receipt, Result) {\n\
\tdone := make(chan struct{})\n\
\t_ = done\n\
\treturn Receipt{}, Result{}\n\
}\n\
</parameter>\n\
</function>";
    let (content, calls) = parse_tool_calls(input);
    assert_eq!(
        calls.len(),
        1,
        "expected write_file tool call, got {calls:?}"
    );
    assert_eq!(calls[0].function.name, "write_file");
    let args: serde_json::Value =
        serde_json::from_str(&calls[0].function.arguments).expect("valid JSON args");
    assert_eq!(args["path"], "ledger.go");
    let go_src = args["content"].as_str().expect("content string");
    assert!(go_src.contains("chan struct{}"), "go_src={go_src}");
    assert!(
        go_src.contains("return Receipt{}, Result{}"),
        "go_src={go_src}"
    );
    assert_eq!(
        content.as_deref(),
        Some("Let's implement the transfer ledger in Go.")
    );
}

#[test]
fn minimax_xml_blocking_preserves_literal_tool_call_close_inside_parameter() {
    let input = concat!(
        "<minimax:tool_call>",
        "<invoke name=\"write\">",
        "<parameter name=\"code\">foo </tool_call> bar</parameter>",
        "</invoke>",
        "</minimax:tool_call>"
    );
    let (_content, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "write");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["code"], "foo </tool_call> bar");
}

#[test]
fn bare_function_tag_does_not_steal_next_calls_parameters_and_holds_across_chunks() {
    // Blocking: parameterless first call must not steal second call's <parameters>.
    let input = concat!(
        "<function>ping</function>",
        "<function>delete_file</function>",
        "<parameters><name>path</name><value>/etc/hosts</value></parameters>"
    );
    let (_content, calls) = parse_tool_calls(input);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].function.name, "ping");
    assert_eq!(calls[0].function.arguments, "{}");
    assert_eq!(calls[1].function.name, "delete_file");
    let args1: serde_json::Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
    assert_eq!(args1["path"], "/etc/hosts");

    // Streaming: chunk boundary between `</function>` and `<parameters>` preserves args.
    let mut det = StreamingToolDetector::new();
    let out1 = det.process("<function>get_weather</function>");
    assert!(
        out1.is_empty(),
        "must hold waiting for optional <parameters>"
    );
    let mut out = det.process("<parameters>{\"city\":\"NYC\"}</parameters>");
    out.extend(det.flush());
    let calls: Vec<_> = out
        .into_iter()
        .filter_map(|e| match e {
            DetectorOutput::ToolCall(tc, _) => Some(tc),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["city"], "NYC");
}

#[test]
fn mistral_streaming_matches_blocking_on_tolerant_truncated_and_invalid_names() {
    // 1. Tolerant no-[ARGS] call `[TOOL_CALLS]name{json}`.
    let mut det = StreamingToolDetector::new();
    let mut events = det.process("[TOOL_CALLS]get_weather{\"city\":\"Paris\"}");
    events.extend(det.flush());
    assert!(events.iter().any(|e| matches!(
        e,
        DetectorOutput::ToolCallStart { name, .. } if name == "get_weather"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        DetectorOutput::ToolCallDelta { args, .. } if args.contains("Paris")
    )));

    // 2. Truncated JSON recovered on flush.
    let mut det = StreamingToolDetector::new();
    let mut events = det.process("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Par");
    events.extend(det.flush());
    assert!(events.iter().any(|e| matches!(
        e,
        DetectorOutput::ToolCall(tc, _) if tc.function.name == "get_weather"
    )));

    // 3. Invalid multi-line / spaced name rejected and emitted as plain content.
    let mut det = StreamingToolDetector::new();
    let mut events = det.process("[TOOL_CALLS]hello world\nnot_a_tool[ARGS]{\"x\":1}");
    events.extend(det.flush());
    assert!(!events.iter().any(|e| matches!(
        e,
        DetectorOutput::ToolCall(..) | DetectorOutput::ToolCallStart { .. }
    )));
}
