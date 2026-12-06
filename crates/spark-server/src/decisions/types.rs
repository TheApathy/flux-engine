// SPDX-License-Identifier: AGPL-3.0-only

//! Request, validation, and response types for the zero-decode `/v1/decisions`
//! and `/v1/systemone` calibrated rubric API.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Maximum number of questions accepted in one System One decision request.
pub const MAX_DECISION_QUESTIONS: usize = 64;

/// Maximum number of option keys accepted in a `choice` question.
pub const MAX_CHOICE_OPTIONS: usize = 255;

/// Minimum number of ordered levels required in a `score` question.
pub const MIN_SCORE_LEVELS: usize = 2;

/// Maximum number of ordered levels accepted in a `score` question.
pub const MAX_SCORE_LEVELS: usize = 10;

/// Structured validation failure mapped directly to an OpenAI HTTP 400 error body.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct DecisionValidationError {
    message: String,
    param: Option<String>,
    code: Option<String>,
}

impl DecisionValidationError {
    /// Construct an `invalid_request_error` with an optional parameter path.
    pub fn new(message: impl Into<String>, param: Option<impl Into<String>>) -> Self {
        Self {
            message: message.into(),
            param: param.map(Into::into),
            code: None,
        }
    }

    /// Construct an `invalid_request_error` with both `param` and `code`.
    pub fn with_code(
        message: impl Into<String>,
        param: Option<impl Into<String>>,
        code: impl Into<String>,
    ) -> Self {
        Self {
            message: message.into(),
            param: param.map(Into::into),
            code: Some(code.into()),
        }
    }

    /// Human-readable validation failure description.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Offending JSON request parameter path (for example, `"questions.topic"`).
    #[must_use]
    pub fn param(&self) -> Option<&str> {
        self.param.as_deref()
    }

    /// Optional machine-readable error code.
    #[must_use]
    pub fn code(&self) -> Option<&str> {
        self.code.as_deref()
    }

    /// Convert into an HTTP 400 OpenAI-compatible JSON error response.
    #[must_use]
    pub fn into_openai_response(self) -> Response {
        let body = serde_json::json!({
            "error": {
                "message": self.message,
                "type": "invalid_request_error",
                "param": self.param,
                "code": self.code,
            }
        });
        (StatusCode::BAD_REQUEST, Json(body)).into_response()
    }
}

impl fmt::Display for DecisionValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.param {
            Some(param) => write!(f, "{} ({param})", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for DecisionValidationError {}

/// One validated candidate option in a `choice` rubric question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceOption {
    /// Non-empty option identifier returned when selected.
    pub key: String,
    /// Optional rubric boundary description for this option.
    pub criteria: Option<String>,
}

/// Validated `choice` question containing `1..=255` distinct non-empty options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceQuestion {
    /// Question prompt or evaluation instruction.
    pub instructions: Option<String>,
    /// Ordered candidate options (`1..=255`).
    pub options: Vec<ChoiceOption>,
}

/// Optional boundary descriptions for `false` and `true` in a `noul` question.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoulCriteria {
    /// Optional boundary description for the `false` outcome.
    pub when_false: Option<String>,
    /// Optional boundary description for the `true` outcome.
    pub when_true: Option<String>,
}

/// Validated binary `noul` question returning calibrated `P(true)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoulQuestion {
    /// Question prompt or boolean predicate instruction.
    pub instructions: Option<String>,
    /// Optional boundary criteria restricted to `"false"` and `"true"`.
    pub criteria: NoulCriteria,
}

/// Validated ordinal `score` question containing `2..=10` distinct level labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoreQuestion {
    /// Question prompt or scoring instruction.
    pub instructions: Option<String>,
    /// Ordered level labels mapped to integer scores `0..K-1`.
    pub levels: Vec<String>,
}

/// Validated System One question variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValidatedQuestion {
    /// Categorical multi-class selection (`1..=255` options).
    Choice(ChoiceQuestion),
    /// Calibrated boolean probability (`P(true)`).
    Noul(NoulQuestion),
    /// Ordinal rubric expectation across `2..=10` distinct levels.
    Score(ScoreQuestion),
}

/// Named, validated question entry preserving deterministic evaluation order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedQuestion {
    /// Question key in the request's `questions` object.
    pub name: String,
    /// Validated question specification.
    pub question: ValidatedQuestion,
}

/// Validated System One `/v1/decisions` & `/v1/systemone` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedDecisionRequest {
    /// Optional target model identifier supplied by the caller.
    pub model: Option<String>,
    /// Non-empty input document, conversation state, or message under evaluation.
    pub state: String,
    /// Non-empty list of named rubric questions (`1..=64`).
    pub questions: Vec<NamedQuestion>,
}

impl ValidatedDecisionRequest {
    /// Parse and validate raw HTTP request bytes into a [`ValidatedDecisionRequest`].
    ///
    /// # Errors
    /// Returns [`DecisionValidationError`] if the body is malformed JSON or violates
    /// any System One schema or domain constraint.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, DecisionValidationError> {
        let value: Value = serde_json::from_slice(bytes).map_err(|err| {
            DecisionValidationError::new(format!("invalid request JSON: {err}"), None::<String>)
        })?;
        Self::from_value(&value)
    }

    /// Validate a parsed JSON [`Value`] into a [`ValidatedDecisionRequest`].
    ///
    /// # Errors
    /// Returns [`DecisionValidationError`] with exact `param` paths (`"state"`,
    /// `"questions"`, or `"questions.<name>"`) when any constraint fails.
    pub fn from_value(value: &Value) -> Result<Self, DecisionValidationError> {
        let Some(root) = value.as_object() else {
            return Err(DecisionValidationError::new(
                "request body must be a JSON object",
                None::<String>,
            ));
        };

        let model = match root.get("model") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            }
            Some(_) => {
                return Err(DecisionValidationError::new(
                    "model must be a string",
                    Some("model"),
                ));
            }
        };

        let state = match root.get("state") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            Some(Value::String(_)) => {
                return Err(DecisionValidationError::new(
                    "state must not be empty",
                    Some("state"),
                ));
            }
            None | Some(Value::Null) => {
                return Err(DecisionValidationError::new(
                    "missing required non-empty string field 'state'",
                    Some("state"),
                ));
            }
            Some(_) => {
                return Err(DecisionValidationError::new(
                    "state must be a string",
                    Some("state"),
                ));
            }
        };

        let Some(questions_obj) = root.get("questions").and_then(Value::as_object) else {
            return Err(DecisionValidationError::new(
                "questions must be a non-empty JSON object",
                Some("questions"),
            ));
        };

        if questions_obj.is_empty() {
            return Err(DecisionValidationError::new(
                "questions must not be empty",
                Some("questions"),
            ));
        }

        if questions_obj.len() > MAX_DECISION_QUESTIONS {
            return Err(DecisionValidationError::new(
                format!(
                    "questions contains {} entries, exceeding maximum of {MAX_DECISION_QUESTIONS}",
                    questions_obj.len()
                ),
                Some("questions"),
            ));
        }

        let mut questions = Vec::with_capacity(questions_obj.len());
        for (name, raw_question) in questions_obj {
            if name.trim().is_empty() {
                return Err(DecisionValidationError::new(
                    "question name must not be empty",
                    Some("questions"),
                ));
            }
            let validated = validate_single_question(name, raw_question)?;
            questions.push(NamedQuestion {
                name: name.clone(),
                question: validated,
            });
        }

        Ok(Self {
            model,
            state,
            questions,
        })
    }
}

fn validate_single_question(
    name: &str,
    raw_question: &Value,
) -> Result<ValidatedQuestion, DecisionValidationError> {
    let param = format!("questions.{name}");
    let Some(obj) = raw_question.as_object() else {
        return Err(DecisionValidationError::new(
            format!("question '{name}' must be a JSON object"),
            Some(param),
        ));
    };

    let instructions = match obj.get("instructions") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Some(_) => {
            return Err(DecisionValidationError::new(
                format!("question '{name}' field 'instructions' must be a string"),
                Some(param),
            ));
        }
    };

    let Some(q_type) = obj.get("type").and_then(Value::as_str) else {
        return Err(DecisionValidationError::new(
            format!(
                "question '{name}' requires string field 'type' ('choice', 'noul', or 'score')"
            ),
            Some(param),
        ));
    };

    match q_type {
        "choice" => validate_choice_question(name, &param, instructions, obj),
        "noul" => validate_noul_question(name, &param, instructions, obj),
        "score" => validate_score_question(name, &param, instructions, obj),
        other => Err(DecisionValidationError::new(
            format!(
                "question '{name}' has unsupported type {other:?}; expected 'choice', 'noul', or 'score'"
            ),
            Some(param),
        )),
    }
}

fn validate_choice_question(
    name: &str,
    param: &str,
    instructions: Option<String>,
    obj: &Map<String, Value>,
) -> Result<ValidatedQuestion, DecisionValidationError> {
    let Some(criteria_obj) = obj.get("criteria").and_then(Value::as_object) else {
        return Err(DecisionValidationError::new(
            format!("choice question '{name}' requires a 'criteria' JSON object"),
            Some(param),
        ));
    };

    let count = criteria_obj.len();
    if !(1..=MAX_CHOICE_OPTIONS).contains(&count) {
        return Err(DecisionValidationError::new(
            format!(
                "choice question '{name}' must define 1..={MAX_CHOICE_OPTIONS} option keys, got {count}"
            ),
            Some(param),
        ));
    }

    let mut options = Vec::with_capacity(count);
    for (opt_key, opt_val) in criteria_obj {
        if opt_key.trim().is_empty() {
            return Err(DecisionValidationError::new(
                format!("choice question '{name}' contains an empty option key"),
                Some(param),
            ));
        }
        let desc = match opt_val {
            Value::Null => None,
            Value::String(s) => {
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            }
            _ => {
                return Err(DecisionValidationError::new(
                    format!(
                        "choice question '{name}' option {opt_key:?} criteria must be a string or null"
                    ),
                    Some(param),
                ));
            }
        };
        options.push(ChoiceOption {
            key: opt_key.clone(),
            criteria: desc,
        });
    }

    Ok(ValidatedQuestion::Choice(ChoiceQuestion {
        instructions,
        options,
    }))
}

fn validate_noul_question(
    name: &str,
    param: &str,
    instructions: Option<String>,
    obj: &Map<String, Value>,
) -> Result<ValidatedQuestion, DecisionValidationError> {
    let mut criteria = NoulCriteria::default();
    match obj.get("criteria") {
        None | Some(Value::Null) => {}
        Some(Value::Object(crit_map)) => {
            for (k, v) in crit_map {
                let parsed_text = match v {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        (!trimmed.is_empty()).then(|| trimmed.to_string())
                    }
                    _ => {
                        return Err(DecisionValidationError::new(
                            format!(
                                "noul question '{name}' criteria[{k:?}] must be a string or null"
                            ),
                            Some(param),
                        ));
                    }
                };
                match k.as_str() {
                    "false" => criteria.when_false = parsed_text,
                    "true" => criteria.when_true = parsed_text,
                    other => {
                        return Err(DecisionValidationError::new(
                            format!(
                                "noul question '{name}' criteria only allows 'false' and 'true' keys, got {other:?}"
                            ),
                            Some(param),
                        ));
                    }
                }
            }
        }
        Some(_) => {
            return Err(DecisionValidationError::new(
                format!("noul question '{name}' optional 'criteria' must be a JSON object or null"),
                Some(param),
            ));
        }
    }

    Ok(ValidatedQuestion::Noul(NoulQuestion {
        instructions,
        criteria,
    }))
}

fn validate_score_question(
    name: &str,
    param: &str,
    instructions: Option<String>,
    obj: &Map<String, Value>,
) -> Result<ValidatedQuestion, DecisionValidationError> {
    let Some(arr) = obj.get("criteria").and_then(Value::as_array) else {
        return Err(DecisionValidationError::new(
            format!("score question '{name}' requires a 'criteria' array of level strings"),
            Some(param),
        ));
    };

    let count = arr.len();
    if !(MIN_SCORE_LEVELS..=MAX_SCORE_LEVELS).contains(&count) {
        return Err(DecisionValidationError::new(
            format!(
                "score question '{name}' must define {MIN_SCORE_LEVELS}..={MAX_SCORE_LEVELS} levels, got {count}"
            ),
            Some(param),
        ));
    }

    let mut levels = Vec::with_capacity(count);
    let mut seen = BTreeSet::new();
    for entry in arr {
        let Some(raw_level) = entry.as_str() else {
            return Err(DecisionValidationError::new(
                format!("score question '{name}' criteria entries must all be strings"),
                Some(param),
            ));
        };
        let trimmed = raw_level.trim();
        if trimmed.is_empty() {
            return Err(DecisionValidationError::new(
                format!("score question '{name}' criteria levels must not be empty"),
                Some(param),
            ));
        }
        if !seen.insert(trimmed.to_string()) {
            return Err(DecisionValidationError::new(
                format!(
                    "score question '{name}' criteria levels must be distinct; duplicate {raw_level:?}"
                ),
                Some(param),
            ));
        }
        levels.push(raw_level.to_string());
    }

    Ok(ValidatedQuestion::Score(ScoreQuestion {
        instructions,
        levels,
    }))
}

/// Calibrated single-pass answer for one System One question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionAnswer {
    /// Multi-class categorical answer with normalized Shannon certainty.
    Choice {
        /// Highest-probability option key.
        choice: String,
        /// Calibrated probability distribution summing to `1.0`.
        probabilities: BTreeMap<String, f64>,
        /// Normalized Shannon certainty `1 - H(p) / ln(K)` (`1.0` when `K == 1`).
        confidence: f64,
    },
    /// Calibrated boolean probability `P(true)`.
    Noul {
        /// Calibrated probability that the condition holds (`[0.0, 1.0]`).
        noul: f64,
    },
    /// Calibrated ordinal expectation across `0..K-1`.
    Score {
        /// Expected score `sum_{i=0..K-1} i * p_i`.
        score: f64,
        /// Calibrated probabilities keyed by stringified level index (`"0"`, `"1"`, ...).
        probabilities: BTreeMap<String, f64>,
        /// Normalized Shannon certainty `1 - H(p) / ln(K)`.
        confidence: f64,
        /// Level legend mapping stringified index (`"0"`, `"1"`, ...) to level label.
        legend: BTreeMap<String, String>,
    },
}

/// Token accounting for zero-decode single-pass decision evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionUsage {
    /// Total prompt tokens evaluated across the request's rubric passes.
    pub input_tokens: usize,
    /// Generated output tokens (always `0` for zero-decode single-pass evaluation).
    pub output_tokens: usize,
}

/// Response body returned by `POST /v1/decisions` and `POST /v1/systemone`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionResponse {
    /// Object discriminator (`"decisions"`).
    pub object: String,
    /// Served model identifier.
    pub model: String,
    /// Per-question calibrated answers (TypeSafe System One `answers` contract).
    pub answers: BTreeMap<String, DecisionAnswer>,
    /// Mirror of `answers` for `/v1/decisions` callers inspecting `decisions`.
    pub decisions: BTreeMap<String, DecisionAnswer>,
    /// Token accounting (`output_tokens` is always `0`).
    pub usage: DecisionUsage,
}
