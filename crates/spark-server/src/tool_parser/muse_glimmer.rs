// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer 1.5 ATEM XML tool-call format integration.

use super::*;

/// Escape XML attribute special characters matching `esc_attr` in Muse Glimmer's
/// `chat_template.jinja`.
fn escape_xml_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\r' | '\n' => out.push(' '),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

/// Muse Glimmer 1.5 native ATEM XML tool-call parser (`<atem:function_calls>`).
///
/// Muse Glimmer's `chat_template.jinja` renders tool schemas, ATEM examples,
/// and valid recipients natively, so [`ToolCallParser::system_prompt`] returns
/// an empty string for `tool_choice = "auto"` and a concise directive only for
/// `"required"` or specific-tool choice. Output routing and ATEM extraction are
/// handled by [`crate::muse_glimmer`].
pub struct MuseGlimmerToolParser;

impl ToolCallParser for MuseGlimmerToolParser {
    fn name(&self) -> &str {
        "muse_glimmer"
    }

    fn system_prompt(&self, _tools: &[ToolDefinition], tool_choice: &ToolChoice) -> String {
        match tool_choice {
            ToolChoice::Mode(mode) if mode == "required" => {
                "You must invoke at least one available tool using a <atem:function_calls> block."
                    .to_string()
            }
            ToolChoice::Specific { function } => {
                format!(
                    "You must invoke the tool '{}' using a <atem:function_calls> block.",
                    function.name
                )
            }
            _ => String::new(),
        }
    }

    fn format_tool_calls(&self, calls: &[IncomingToolCall]) -> String {
        let mut invokes = Vec::with_capacity(calls.len());
        for tc in calls {
            let args: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                .unwrap_or(serde_json::Value::Object(Default::default()));
            let mut body = String::new();
            if let Some(map) = args.as_object() {
                for (k, v) in map {
                    let rendered_val = match v {
                        serde_json::Value::String(s) => s.clone(),
                        serde_json::Value::Bool(b) => {
                            if *b {
                                "true".to_string()
                            } else {
                                "false".to_string()
                            }
                        }
                        serde_json::Value::Null => "null".to_string(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    body.push_str(&format!(
                        "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
                        escape_xml_attr(k),
                        rendered_val
                    ));
                }
            }
            invokes.push(format!(
                "<atem:invoke name=\"{}\">\n{}</atem:invoke>",
                escape_xml_attr(&tc.function.name),
                body
            ));
        }
        format!(
            "<atem:function_calls>\n{}\n</atem:function_calls>",
            invokes.join("\n")
        )
    }

    fn format_tool_response(&self, content: &str) -> String {
        format!("<tool_output>\n{content}\n</tool_output>")
    }

    fn leak_markers(&self) -> LeakMarkers {
        LeakMarkers {
            orphan_open: &["<atem:invoke name=\"", "<atem:parameter name=\""],
            close: &[
                "</atem:parameter>",
                "</atem:invoke>",
                "</atem:function_calls>",
            ],
            envelope_open: &["<atem:function_calls>"],
            envelope_close: &["</atem:function_calls>"],
        }
    }
}
