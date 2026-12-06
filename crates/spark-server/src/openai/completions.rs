// SPDX-License-Identifier: AGPL-3.0-only

use serde::{Deserialize, Serialize};

use super::*;

// ── Legacy /v1/completions types (OpenAI standard) ──

/// Completion request (non-chat, raw prompt).
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct CompletionRequest {
    /// Optional, as on the DeepSeek-V4.1 Python server (which ignores it).
    #[serde(default)]
    pub model: String,
    /// OpenAI's four `prompt` shapes: a string, an array of strings (joined),
    /// an array of token ids, or an array of token-id arrays (concatenated,
    /// as the string array is joined). Token prompts are prefilled exactly,
    /// like `prompt_token_ids`.
    #[serde(default, deserialize_with = "deserialize_prompt")]
    pub prompt: CompletionPrompt,
    /// Optional raw prompt token IDs. When present, bypasses tokenization
    /// AND the think-prefix injection — the model prefills exactly these
    /// tokens. Used by the DFlash drafter-retrain hidden-capture harness so
    /// the captured hidden states align 1:1 with the trainer's own
    /// (chat-templated) input_ids. `prompt` is ignored when this is set.
    #[serde(default)]
    pub prompt_token_ids: Option<Vec<u32>>,
    /// The client's `max_tokens`; `None` when omitted. Resolve it with
    /// [`CompletionRequest::max_tokens_or`].
    #[serde(default, rename = "max_tokens")]
    pub requested_max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    /// Top-k: keep only the k highest-probability tokens before sampling.
    pub top_k: Option<u32>,
    /// Top-p (nucleus): keep smallest set of tokens whose cumulative probability >= p.
    pub top_p: Option<f32>,
    /// Top-n-sigma: filter tokens in logit space before temperature scaling.
    /// 0.0 = disabled.
    pub top_n_sigma: Option<f32>,
    /// Min-p: keep tokens with prob >= min_p * max_prob (post-softmax).
    /// 0.0 = disabled.
    pub min_p: Option<f32>,
    /// Repetition penalty: penalize tokens that have already been generated.
    /// 1.0 = disabled.
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Per-token logit bias.
    #[serde(default)]
    pub logit_bias: Option<std::collections::HashMap<String, f32>>,
    #[serde(default)]
    pub stream: bool,
    /// Stream options (OpenAI-compatible). When `include_usage=true`,
    /// a final `choices: []` chunk with populated `usage` is emitted before
    /// `[DONE]` (matching RigMark and OpenAI SDK streaming expectations).
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Echo back the prompt in addition to the completion (`echo=true`),
    /// prefixing `choices[0].text` and `choices[0].logprobs` with prompt tokens.
    #[serde(default)]
    pub echo: bool,
    /// OpenAI `/v1/completions` `logprobs`: include log-probabilities on the
    /// `logprobs` most likely tokens (`0..=20`, or boolean `true -> 1`, `false -> None`).
    #[serde(default, deserialize_with = "deserialize_completion_logprobs")]
    pub logprobs: Option<u32>,
    /// vLLM / SGLang `prompt_logprobs`: return teacher-forced log-probabilities
    /// for each prompt token (`0..=20` top alternatives) in `choices[0].prompt_logprobs`.
    #[serde(default)]
    pub prompt_logprobs: Option<u32>,
    /// Optional per-request prefix-cache isolation salt (`cache_salt`, RigMark / vLLM).
    /// Requests share prefix/radix cache blocks iff their `cache_salt` matches.
    #[serde(default)]
    pub cache_salt: Option<String>,
    /// vLLM / HuggingFace compatibility flag (`add_special_tokens`).
    #[serde(default)]
    pub add_special_tokens: Option<bool>,
    /// Emit the exact scheduler-owned completion token IDs on the response
    /// choice. This Flux extension is opt-in so the default OpenAI-compatible
    /// wire shape stays unchanged. Blocking completions only.
    #[serde(default)]
    pub return_token_ids: bool,
    /// Include the same report-only scheduler/API intervention ledger as chat.
    /// Reporting never changes generation policy or disables serving guards.
    #[serde(default)]
    pub report_interventions: bool,
    /// Stop sequences (same as chat completions).
    #[serde(default, deserialize_with = "deserialize_stop")]
    pub stop: Vec<String>,
    /// Keep generating past model EOS ids (same as chat completions).
    #[serde(default)]
    pub ignore_eos: bool,
    /// Seed for deterministic sampling (same as chat completions).
    pub seed: Option<u64>,
    /// Request timeout in seconds. None = server default; 0 = disable deadline.
    #[serde(default)]
    pub timeout: Option<f32>,
}

impl CompletionRequest {
    /// The output allowance: the client's value, else the server default
    /// (`--default-max-tokens`), else the 4096-token wire default. The flag
    /// is true when the server default was used.
    pub fn max_tokens_or(&self, server_default: Option<usize>) -> (usize, bool) {
        match (self.requested_max_tokens, server_default) {
            (Some(tokens), _) => (tokens, false),
            (None, Some(tokens)) => (tokens, true),
            (None, None) => (default_max_tokens(), false),
        }
    }
}

/// A `/v1/completions` prompt: text to tokenize, or token ids to prefill as given.
#[derive(Debug, Clone, PartialEq)]
pub enum CompletionPrompt {
    Text(String),
    Tokens(Vec<u32>),
}

impl Default for CompletionPrompt {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// Deserialize `/v1/completions` `logprobs`, accepting `null`, an integer count,
/// or boolean shorthand (`true` -> `Some(1)`, `false` -> `None`).
fn deserialize_completion_logprobs<'de, D>(d: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let v = Option::<serde_json::Value>::deserialize(d)?;
    match v {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(false)) => Ok(None),
        Some(serde_json::Value::Bool(true)) => Ok(Some(1)),
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|u| u32::try_from(u).ok())
            .map(Some)
            .ok_or_else(|| D::Error::custom("logprobs must be a non-negative integer (0..=20)")),
        Some(other) => Err(D::Error::custom(format!(
            "logprobs must be an integer, boolean, or null, got {other}"
        ))),
    }
}

/// Parse OpenAI's `prompt`: a string, an array of strings (joined), an array
/// of token ids, or an array of token-id arrays (concatenated). An empty array
/// (or an empty batch) and anything else is refused with a message naming it.
fn deserialize_prompt<'de, D>(d: D) -> Result<CompletionPrompt, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let v = serde_json::Value::deserialize(d)?;
    parse_prompt(&v).map_err(D::Error::custom)
}

fn parse_prompt(v: &serde_json::Value) -> Result<CompletionPrompt, String> {
    use serde_json::Value;
    let token = |t: &Value| -> Result<u32, String> {
        t.as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("prompt token ids must be non-negative integers, got {t}"))
    };
    match v {
        Value::String(s) => Ok(CompletionPrompt::Text(s.clone())),
        Value::Array(items) if items.is_empty() => {
            Err("prompt must not be an empty array".to_string())
        }
        Value::Array(items) => match &items[0] {
            Value::String(_) => items
                .iter()
                .map(|s| {
                    s.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| format!("prompt array mixes strings with {s}"))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|parts| CompletionPrompt::Text(parts.join(""))),
            Value::Array(_) => {
                let mut ids = Vec::new();
                for batch in items {
                    let Some(batch) = batch.as_array() else {
                        return Err(format!("prompt token batches must be arrays, got {batch}"));
                    };
                    if batch.is_empty() {
                        return Err("prompt token batches must not be empty".to_string());
                    }
                    for t in batch {
                        ids.push(token(t)?);
                    }
                }
                Ok(CompletionPrompt::Tokens(ids))
            }
            _ => items
                .iter()
                .map(token)
                .collect::<Result<Vec<_>, _>>()
                .map(CompletionPrompt::Tokens),
        },
        other => Err(format!(
            "prompt must be a string, an array of strings, an array of token ids or an array of token-id arrays, got {other}"
        )),
    }
}

#[cfg(test)]
mod prompt_shape_tests {
    use super::{CompletionPrompt, CompletionRequest};
    use serde_json::json;

    fn prompt(v: serde_json::Value) -> Result<CompletionPrompt, String> {
        serde_json::from_value::<CompletionRequest>(json!({"prompt": v}))
            .map(|r| r.prompt)
            .map_err(|e| e.to_string())
    }

    #[test]
    fn the_four_openai_prompt_shapes_parse() {
        assert_eq!(prompt(json!("hi")), Ok(CompletionPrompt::Text("hi".into())));
        assert_eq!(
            prompt(json!(["a", "b"])),
            Ok(CompletionPrompt::Text("ab".into()))
        );
        assert_eq!(
            prompt(json!([1, 2, 3])),
            Ok(CompletionPrompt::Tokens(vec![1, 2, 3]))
        );
        assert_eq!(
            prompt(json!([[1, 2], [3]])),
            Ok(CompletionPrompt::Tokens(vec![1, 2, 3]))
        );
        // absent prompt is the empty text, as before
        let r: CompletionRequest = serde_json::from_value(json!({})).unwrap();
        assert_eq!(r.prompt, CompletionPrompt::Text(String::new()));
    }

    #[test]
    fn invalid_prompt_shapes_are_refused_with_a_reason() {
        for (v, why) in [
            (json!([]), "empty array"),
            (json!([[1], []]), "batches must not be empty"),
            (json!([1, -2]), "non-negative integers"),
            (json!([1, 2.5]), "non-negative integers"),
            (json!([1, 4294967296u64]), "non-negative integers"),
            (json!(["a", 1]), "mixes strings"),
            (json!([[1], 2]), "batches must be arrays"),
            (json!(7), "must be a string"),
            (json!({"x": 1}), "must be a string"),
        ] {
            let err = prompt(v.clone()).expect_err(&v.to_string());
            assert!(err.contains(why), "{v}: {err}");
        }
    }
}

/// Completion response.
#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interventions: Option<InterventionLedger>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CompletionLogprobs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<Option<f64>>,
    pub top_logprobs: Vec<Option<std::collections::BTreeMap<String, f64>>>,
    pub text_offset: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PromptLogprobEntry {
    pub logprob: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoded_token: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<CompletionLogprobs>,
    pub finish_reason: String,
    /// Teacher-forced prompt logprobs (`vLLM`-compatible `prompt_logprobs` array).
    /// Index `0` is `null`; indices `1..prompt_tokens` map `"<token_id>"` to
    /// [`PromptLogprobEntry`]. Omitted unless `prompt_logprobs` was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_logprobs:
        Option<Vec<Option<std::collections::BTreeMap<String, PromptLogprobEntry>>>>,
    /// Exact scheduler-owned generated-token sequence. Empty unless the
    /// request opted into `return_token_ids`; omitted from the default wire
    /// shape so existing clients remain byte-compatible.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub token_ids: Vec<u32>,
}

impl CompletionResponse {
    pub fn new(
        model: &str,
        text: String,
        usage: Usage,
        finish_reason: &str,
        token_ids: Vec<u32>,
    ) -> Self {
        Self {
            id: format!("cmpl-{}", uuid_v4()),
            object: "text_completion".to_string(),
            created: unix_timestamp(),
            model: model.to_string(),
            choices: vec![CompletionChoice {
                index: 0,
                text,
                logprobs: None,
                finish_reason: finish_reason.to_string(),
                prompt_logprobs: None,
                token_ids,
            }],
            usage,
            interventions: None,
        }
    }

    pub(crate) fn with_logprobs(mut self, logprobs: Option<CompletionLogprobs>) -> Self {
        if let Some(choice) = self.choices.first_mut() {
            choice.logprobs = logprobs;
        }
        self
    }

    pub(crate) fn with_prompt_logprobs(
        mut self,
        prompt_logprobs: Option<
            Vec<Option<std::collections::BTreeMap<String, PromptLogprobEntry>>>,
        >,
    ) -> Self {
        if let Some(choice) = self.choices.first_mut() {
            choice.prompt_logprobs = prompt_logprobs;
        }
        self
    }

    pub(crate) fn with_interventions(mut self, ledger: Option<InterventionLedger>) -> Self {
        self.interventions = ledger;
        self
    }
}

#[cfg(test)]
mod completion_token_id_tests {
    use super::{CompletionRequest, CompletionResponse, Usage};

    fn usage(completion_tokens: usize) -> Usage {
        Usage {
            prompt_tokens: 3,
            completion_tokens,
            total_tokens: 3 + completion_tokens,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            time_to_first_token_ms: 0.0,
            response_tokens_per_second: 0.0,
        }
    }

    #[test]
    fn return_token_ids_is_opt_in() {
        let default: CompletionRequest = serde_json::from_value(serde_json::json!({
            "prompt": "hello"
        }))
        .unwrap();
        let opted_in: CompletionRequest = serde_json::from_value(serde_json::json!({
            "prompt": "hello",
            "return_token_ids": true
        }))
        .unwrap();
        assert!(!default.return_token_ids);
        assert!(opted_in.return_token_ids);
    }

    #[test]
    fn default_wire_shape_omits_token_ids() {
        let response = CompletionResponse::new("m", "ok".into(), usage(2), "stop", Vec::new());
        let value = serde_json::to_value(response).unwrap();
        assert!(value["choices"][0].get("token_ids").is_none());
    }

    #[test]
    fn opted_in_wire_shape_carries_exact_choice_token_ids() {
        let response = CompletionResponse::new("m", "ok".into(), usage(2), "length", vec![17, 23]);
        let value = serde_json::to_value(response).unwrap();
        assert_eq!(
            value["choices"][0]["token_ids"],
            serde_json::json!([17, 23])
        );
        assert_eq!(value["usage"]["completion_tokens"], 2);
    }
}

#[cfg(test)]
mod completion_intervention_tests {
    use super::{CompletionChunk, CompletionRequest, CompletionResponse, Usage};
    use crate::openai::{InterventionLedger, snapshot_shared_interventions};
    use std::sync::{Arc, Mutex};

    fn usage() -> Usage {
        Usage {
            prompt_tokens: 3,
            completion_tokens: 2,
            total_tokens: 5,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            time_to_first_token_ms: 0.0,
            response_tokens_per_second: 0.0,
        }
    }

    #[test]
    fn completion_reporting_is_opt_in_and_typed() {
        let default: CompletionRequest = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(!default.report_interventions);
        let opted_in: CompletionRequest = serde_json::from_value(serde_json::json!({
            "prompt_token_ids": [1, 2, 3],
            "report_interventions": true
        }))
        .unwrap();
        assert!(opted_in.report_interventions);
        assert_eq!(opted_in.prompt_token_ids, Some(vec![1, 2, 3]));
        for invalid in [
            serde_json::json!(1),
            serde_json::json!("true"),
            serde_json::Value::Null,
        ] {
            assert!(
                serde_json::from_value::<CompletionRequest>(serde_json::json!({
                    "report_interventions": invalid
                }))
                .is_err()
            );
        }
    }

    #[test]
    fn ordinary_blocking_and_streaming_wire_shapes_omit_ledger() {
        let response = CompletionResponse::new("m", "ok".into(), usage(), "stop", vec![]);
        let content = CompletionChunk::text_chunk("m", "id", "ok".into());
        let done = CompletionChunk::done_chunk("m", "id", "stop", usage());
        for value in [
            serde_json::to_value(response).unwrap(),
            serde_json::to_value(content).unwrap(),
            serde_json::to_value(done).unwrap(),
        ] {
            assert!(value.get("interventions").is_none());
        }
    }

    #[test]
    fn opted_in_empty_ledger_is_explicit_without_changing_tokens() {
        let response = CompletionResponse::new("m", "ok".into(), usage(), "stop", vec![17, 23])
            .with_interventions(Some(InterventionLedger::default()));
        let value = serde_json::to_value(response).unwrap();
        assert_eq!(
            value["interventions"],
            serde_json::json!({
                "schema": "atlas.interventions.v1", "policy": "report_only", "events": []
            })
        );
        assert_eq!(
            value["choices"][0]["token_ids"],
            serde_json::json!([17, 23])
        );
        assert_eq!(value["usage"]["completion_tokens"], 2);
    }

    #[test]
    fn terminal_stream_snapshot_contains_scheduler_events_not_later_mutations() {
        let ledger = Arc::new(Mutex::new(InterventionLedger::default()));
        ledger
            .lock()
            .unwrap()
            .record("content_loop_watchdog", "stop");
        let done = CompletionChunk::done_chunk("m", "id", "stop", usage())
            .with_interventions(snapshot_shared_interventions(Some(&ledger)));
        ledger.lock().unwrap().record("later_event", "stop");
        let value = serde_json::to_value(done).unwrap();
        assert_eq!(
            value["interventions"]["events"],
            serde_json::json!([
                {"code": "content_loop_watchdog", "action": "stop", "count": 1}
            ])
        );
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
    }
}

/// SSE streaming chunk for completions.
#[derive(Debug, Serialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interventions: Option<InterventionLedger>,
}

#[derive(Debug, Serialize)]
pub struct CompletionChunkChoice {
    pub index: usize,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

impl CompletionChunk {
    /// Content text chunk.
    pub fn text_chunk(model: &str, id: &str, text: String) -> Self {
        Self {
            id: id.to_string(),
            object: "text_completion".to_string(),
            created: unix_timestamp(),
            model: model.to_string(),
            choices: vec![CompletionChunkChoice {
                index: 0,
                text,
                finish_reason: None,
            }],
            usage: None,
            interventions: None,
        }
    }

    /// Final chunk with finish_reason and usage.
    pub fn done_chunk(model: &str, id: &str, finish_reason: &str, usage: Usage) -> Self {
        Self {
            id: id.to_string(),
            object: "text_completion".to_string(),
            created: unix_timestamp(),
            model: model.to_string(),
            choices: vec![CompletionChunkChoice {
                index: 0,
                text: String::new(),
                finish_reason: Some(finish_reason.to_string()),
            }],
            usage: Some(usage),
            interventions: None,
        }
    }

    /// Final choice chunk without usage (`stream_options.include_usage=true`
    /// OpenAI framing: finish chunk followed by `choices: []` usage chunk).
    pub fn final_chunk_no_usage(model: &str, id: &str, finish_reason: &str) -> Self {
        Self {
            id: id.to_string(),
            object: "text_completion".to_string(),
            created: unix_timestamp(),
            model: model.to_string(),
            choices: vec![CompletionChunkChoice {
                index: 0,
                text: String::new(),
                finish_reason: Some(finish_reason.to_string()),
            }],
            usage: None,
            interventions: None,
        }
    }

    /// Trailing usage-only chunk (`choices: []`) emitted right before `[DONE]`
    /// when `stream_options.include_usage == true`.
    pub fn usage_only_chunk(model: &str, id: &str, usage: Usage) -> Self {
        Self {
            id: id.to_string(),
            object: "text_completion".to_string(),
            created: unix_timestamp(),
            model: model.to_string(),
            choices: Vec::new(),
            usage: Some(usage),
            interventions: None,
        }
    }

    pub(crate) fn with_interventions(mut self, ledger: Option<InterventionLedger>) -> Self {
        self.interventions = ledger;
        self
    }
}

// ── Tokenize endpoint types ──

/// Request body for POST /tokenize.
#[derive(Debug, Deserialize)]
pub struct TokenizeRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    /// Raw text to tokenize (mutually exclusive with `messages`).
    pub prompt: Option<String>,
    /// Chat messages to tokenize via the chat template (mutually exclusive with `prompt`).
    pub messages: Option<Vec<IncomingMessage>>,
    /// vLLM-style chat-template controls.  `/tokenize` must preserve these so
    /// callers can count the exact prompt that `/v1/chat/completions` renders.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Optional compatibility flag (`add_special_tokens`).
    #[serde(default)]
    #[allow(dead_code)]
    pub add_special_tokens: Option<bool>,
}

/// Response body for POST /tokenize.
#[derive(Debug, Serialize)]
pub struct TokenizeResponse {
    pub tokens: Vec<u32>,
    pub count: usize,
}

#[cfg(test)]
mod timeout_tests {
    use super::CompletionRequest;

    #[test]
    fn timeout_deserializes_like_chat() {
        let req: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": "hi",
            "timeout": 1800
        }))
        .expect("valid CompletionRequest JSON");
        assert_eq!(req.timeout, Some(1800.0));

        let frac: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": "hi",
            "timeout": 0.25
        }))
        .expect("valid fractional timeout JSON");
        assert_eq!(frac.timeout, Some(0.25));

        let omitted: CompletionRequest =
            serde_json::from_value(serde_json::json!({ "model": "m", "prompt": "hi" }))
                .expect("valid CompletionRequest JSON");
        assert_eq!(omitted.timeout, None);
    }
}
