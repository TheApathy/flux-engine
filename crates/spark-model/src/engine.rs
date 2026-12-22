// SPDX-License-Identifier: AGPL-3.0-only

//! Inference engine — generate loop for a single request.
//!
//! Orchestrates prefill → decode → sample loop using the [`Model`] trait.
//! The engine is stateless — each call to [`generate`] creates a fresh
//! sequence, runs inference, and returns output tokens.

use anyhow::Result;
use spark_runtime::sampler::SamplingParams;

use crate::traits::Model;

/// Result of a generate call.
pub struct GenerateResult {
    /// Output tokens (does not include prompt tokens).
    pub output_tokens: Vec<u32>,
    /// Why generation stopped: "stop" (EOS/stop token) or "length" (max_tokens).
    pub finish_reason: String,
}

fn empty_length_result() -> GenerateResult {
    GenerateResult {
        output_tokens: Vec::new(),
        finish_reason: "length".to_string(),
    }
}

/// Generate response tokens from a prompt using greedy argmax decoding.
///
/// Runs prefill on the prompt tokens, then iteratively decodes up to
/// `params.max_tokens` output tokens, stopping early on EOS or stop tokens.
/// Note: this convenience loop always uses greedy device argmax and honors
/// `params.max_tokens` and `params.stop_token_ids` (non-greedy sampling fields
/// such as `temperature`/`top_p`/`top_k` are handled by the server sampler).
pub fn generate(
    model: &dyn Model,
    prompt_tokens: &[u32],
    params: &SamplingParams,
) -> Result<GenerateResult> {
    if params.max_tokens == 0 {
        return Ok(empty_length_result());
    }
    anyhow::ensure!(
        !prompt_tokens.is_empty(),
        "generate requires at least one prompt token"
    );
    let mut seq = model.alloc_sequence()?;
    let stream = 0u64; // Default CUDA stream.

    let result = generate_inner(model, prompt_tokens, params, &mut seq, stream);

    // Always free GPU resources, even on error, without masking a primary failure.
    if let Err(free_err) = model.free_sequence(&mut seq) {
        if result.is_ok() {
            return Err(free_err);
        }
        tracing::warn!(
            "engine::generate: free_sequence failed after generation error: {free_err:#}"
        );
    }

    result
}

fn generate_inner(
    model: &dyn Model,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    seq: &mut crate::traits::SequenceState,
    stream: u64,
) -> Result<GenerateResult> {
    // ── Prefill ──
    let logits_ptr = model.prefill(prompt_tokens, seq, stream)?;
    let first_token = model.argmax_on_device(logits_ptr, stream)?;

    let mut output_tokens = Vec::with_capacity(params.max_tokens);
    output_tokens.push(first_token);

    if params.stop_token_ids.contains(&first_token) {
        return Ok(GenerateResult {
            output_tokens,
            finish_reason: "stop".to_string(),
        });
    }

    // ── Decode loop ──
    for _step in 1..params.max_tokens {
        let last_token = *output_tokens.last().unwrap();
        let logits_ptr = model.decode(last_token, seq, stream)?;
        let token = model.argmax_on_device(logits_ptr, stream)?;

        output_tokens.push(token);

        if params.stop_token_ids.contains(&token) {
            return Ok(GenerateResult {
                output_tokens,
                finish_reason: "stop".to_string(),
            });
        }
    }

    Ok(GenerateResult {
        output_tokens,
        finish_reason: "length".to_string(),
    })
}

/// Generate response tokens with per-token callback using greedy argmax decoding.
///
/// Same as [`generate`] (greedy argmax; honors `params.max_tokens` and
/// `params.stop_token_ids`), calling `on_token(token_id)` after each token is
/// produced (including the first token from prefill). The callback is
/// synchronous — designed for the caller to send tokens through a channel
/// without pulling in an async runtime dependency.
pub fn generate_streaming<F>(
    model: &dyn Model,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    mut on_token: F,
) -> Result<GenerateResult>
where
    F: FnMut(u32),
{
    if params.max_tokens == 0 {
        return Ok(empty_length_result());
    }
    anyhow::ensure!(
        !prompt_tokens.is_empty(),
        "generate_streaming requires at least one prompt token"
    );
    let mut seq = model.alloc_sequence()?;
    let stream = 0u64;

    let result = generate_streaming_inner(
        model,
        prompt_tokens,
        params,
        &mut on_token,
        &mut seq,
        stream,
    );

    if let Err(free_err) = model.free_sequence(&mut seq) {
        if result.is_ok() {
            return Err(free_err);
        }
        tracing::warn!(
            "engine::generate_streaming: free_sequence failed after generation error: {free_err:#}"
        );
    }

    result
}

fn generate_streaming_inner<F>(
    model: &dyn Model,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    on_token: &mut F,
    seq: &mut crate::traits::SequenceState,
    stream: u64,
) -> Result<GenerateResult>
where
    F: FnMut(u32),
{
    let logits_ptr = model.prefill(prompt_tokens, seq, stream)?;
    let first_token = model.argmax_on_device(logits_ptr, stream)?;

    let mut output_tokens = Vec::with_capacity(params.max_tokens);
    output_tokens.push(first_token);
    on_token(first_token);

    if params.stop_token_ids.contains(&first_token) {
        return Ok(GenerateResult {
            output_tokens,
            finish_reason: "stop".to_string(),
        });
    }

    for _step in 1..params.max_tokens {
        let last_token = *output_tokens.last().unwrap();
        let logits_ptr = model.decode(last_token, seq, stream)?;
        let token = model.argmax_on_device(logits_ptr, stream)?;

        output_tokens.push(token);
        on_token(token);

        if params.stop_token_ids.contains(&token) {
            return Ok(GenerateResult {
                output_tokens,
                finish_reason: "stop".to_string(),
            });
        }
    }

    Ok(GenerateResult {
        output_tokens,
        finish_reason: "length".to_string(),
    })
}

/// Generate with speculative decoding (MTP).
///
/// Delegates the speculative decode loop to `model.generate_speculative()`,
/// which has access to GPU/buffers needed for the MTP proposer.
pub fn generate_speculative(
    model: &dyn Model,
    prompt_tokens: &[u32],
    params: &SamplingParams,
    num_drafts: usize,
) -> Result<GenerateResult> {
    if params.max_tokens == 0 {
        return Ok(empty_length_result());
    }
    anyhow::ensure!(
        !prompt_tokens.is_empty(),
        "generate_speculative requires at least one prompt token"
    );
    model.generate_speculative(prompt_tokens, params, num_drafts)
}

#[cfg(test)]
mod tests;
