// SPDX-License-Identifier: AGPL-3.0-only

use serde::Deserialize;

#[path = "parsed_content.rs"]
mod parsed_content;
#[path = "responses_input.rs"]
mod responses_input;

#[derive(Debug, Deserialize, Clone)]
#[serde(from = "IncomingMessageWire")]
pub struct IncomingMessage {
    pub role: String,
    pub content: ParsedContent,
    /// Reasoning trace from a previous assistant message (for `preserve_thinking: true`).
    /// Accepts both `reasoning_content` and `reasoning` (including when both are
    /// present on a verbatim assistant turn echoed back by a client); `reasoning_content`
    /// wins when non-null, otherwise falls back to `reasoning`.
    pub reasoning_content: Option<String>,
    /// Tool calls from a previous assistant message (multi-turn tool conversations).
    pub tool_calls: Option<Vec<crate::tool_parser::IncomingToolCall>>,
    /// ID of the tool call this message is responding to (role="tool").
    pub tool_call_id: Option<String>,
    /// Function name for tool response messages.
    pub name: Option<String>,
}

/// Wire representation for `IncomingMessage` that accepts both `reasoning_content`
/// and `reasoning` in the same JSON object without triggering serde's duplicate-field
/// error (our own `ChatMessage` emits both fields for client compatibility).
#[derive(Debug, Deserialize)]
struct IncomingMessageWire {
    role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    content: ParsedContent,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<crate::tool_parser::IncomingToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

impl From<IncomingMessageWire> for IncomingMessage {
    fn from(wire: IncomingMessageWire) -> Self {
        Self {
            role: wire.role,
            content: wire.content,
            reasoning_content: wire.reasoning_content.or(wire.reasoning),
            tool_calls: wire.tool_calls,
            tool_call_id: wire.tool_call_id,
            name: wire.name,
        }
    }
}

/// Content extracted from a message — text and any base64-encoded images.
#[derive(Debug, Clone, Default)]
pub struct ParsedContent {
    pub text: String,
    /// Base64 data URIs: `"data:image/jpeg;base64,..."` or raw base64 strings.
    pub images: Vec<String>,
    /// UTF-8 byte position of each image within `text`; URLs remain in `images`.
    pub image_text_offsets: Vec<usize>,
}

impl IncomingMessage {
    /// Build a synthetic system message (used by the Responses adapter to
    /// carry `instructions` into the chat-completions pipeline).
    pub fn synthetic_system(text: String) -> Self {
        Self {
            role: "system".to_string(),
            content: ParsedContent {
                text,
                images: Vec::new(),
                image_text_offsets: Vec::new(),
            },
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    /// Build a synthetic user message (used by the Responses adapter when
    /// `input` is a plain string).
    pub fn synthetic_user_text(text: String) -> Self {
        Self {
            role: "user".to_string(),
            content: ParsedContent {
                text,
                images: Vec::new(),
                image_text_offsets: Vec::new(),
            },
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }
}

fn deserialize_message_content<'de, D>(d: D) -> Result<ParsedContent, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(d)?;
    ParsedContent::parse(value, false).map_err(serde::de::Error::custom)
}
