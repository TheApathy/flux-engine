// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-decode single-pass `/v1/decisions` and `/v1/systemone` calibrated rubric API.

pub mod handlers;
pub mod scoring;
pub mod types;

#[cfg(test)]
mod tests;

pub use handlers::{
    decisions_handler, execute_systemone_with_state, execute_validated_decisions, systemone_handler,
};
pub use types::{
    ChoiceOption, ChoiceQuestion, DecisionAnswer, DecisionResponse, DecisionUsage,
    DecisionValidationError, NamedQuestion, NoulCriteria, NoulQuestion, ScoreQuestion,
    ValidatedDecisionRequest, ValidatedQuestion,
};
