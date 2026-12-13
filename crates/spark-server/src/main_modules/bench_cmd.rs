// SPDX-License-Identifier: AGPL-3.0-only

//! `spark bench`: warmup + timed `/v1/chat/completions` benchmark client.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ring::digest;
use serde::Serialize;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;
const BENCH_TIMEOUT_SECS: u64 = 600;
const WARMUP_MAX_TOKENS_CAP: usize = 16;

/// CLI arguments for `spark bench`.
#[derive(clap::Args, Debug, Clone, PartialEq)]
pub struct BenchArgs {
    /// Base URL of a running Flux / OpenAI-compatible server (e.g. `http://127.0.0.1:8888`).
    #[arg(long, value_name = "URL")]
    pub url: String,

    /// Model name to send in `/v1/chat/completions` (auto-discovered from `/v1/models` if omitted).
    #[arg(long, value_name = "NAME")]
    pub model: Option<String>,

    /// Target prompt length in approximate tokens for the synthetic benchmark prompt.
    #[arg(long, default_value_t = 128, value_name = "N")]
    pub prompt_tokens: usize,

    /// Maximum completion tokens to generate per request.
    #[arg(long, default_value_t = 128, value_name = "N")]
    pub max_tokens: usize,

    /// Number of concurrent timed requests to run in parallel.
    #[arg(long, default_value_t = 1, value_name = "C")]
    pub concurrency: usize,

    /// Sampling temperature (`0.0` for greedy deterministic decoding).
    #[arg(long, default_value_t = 0.0, value_name = "T")]
    pub temperature: f64,
}

/// Event parsed from a single Server-Sent Events (`text/event-stream`) line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SseEvent {
    Ignore,
    Done,
    Chunk {
        text: Option<String>,
        prompt_tokens: Option<usize>,
        completion_tokens: Option<usize>,
    },
}

/// Parsed non-streaming `/v1/chat/completions` JSON response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedCompletion {
    pub text: String,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
}

/// Measured outcome of a single timed benchmark request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RequestSample {
    pub ttft: Duration,
    pub total_duration: Duration,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub output_text: String,
    pub fnv1a_64: u64,
    pub sha256_hex: String,
}

/// Aggregated summary metrics across all timed requests.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct BenchSummary {
    pub requests: usize,
    pub total_completion_tokens: usize,
    pub mean_completion_tokens: f64,
    pub ttft_ms_mean: f64,
    pub ttft_ms_min: f64,
    pub ttft_ms_max: f64,
    pub decode_tok_per_sec: f64,
    pub total_tok_per_sec: f64,
    pub wall_ms: f64,
    pub output_fnv1a_hex: String,
    pub output_sha256: String,
    pub all_outputs_identical: bool,
}

/// Resolve the `/v1/chat/completions` endpoint URL from a base server URL.
#[must_use]
pub(crate) fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1/chat/completions") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Resolve the `/v1/models` endpoint URL from a base server URL.
#[must_use]
pub(crate) fn models_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if let Some(root) = trimmed.strip_suffix("/v1/chat/completions") {
        format!("{root}/v1/models")
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/models")
    } else {
        format!("{trimmed}/v1/models")
    }
}

/// Build a deterministic synthetic prompt of approximately `target_tokens` tokens.
#[must_use]
pub(crate) fn build_synthetic_prompt(target_tokens: usize) -> String {
    const HEADER: &str = "Summarize the following numbered technical notes in concise prose:\n";
    const UNIT: &str = "Blackwell tensor throughput scales with coherent memory bandwidth. ";
    const APPROX_TOKENS_PER_UNIT: usize = 10;

    if target_tokens <= 12 {
        return "Explain how KV cache paging improves LLM serving throughput in two sentences."
            .to_owned();
    }

    let units = target_tokens.saturating_sub(12) / APPROX_TOKENS_PER_UNIT;
    let mut prompt = String::with_capacity(HEADER.len() + units.max(1) * UNIT.len());
    prompt.push_str(HEADER);
    for idx in 0..units.max(1) {
        let _ = write!(prompt, "[{idx}] {UNIT}");
    }
    prompt
}

/// Build an OpenAI-compatible `/v1/chat/completions` request payload.
#[must_use]
pub(crate) fn build_chat_request_payload(
    model: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
    stream: bool,
) -> serde_json::Value {
    let mut payload = serde_json::json!({
        "model": model,
        "messages": [
            { "role": "user", "content": prompt }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    });
    if stream && let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "stream_options".to_owned(),
            serde_json::json!({ "include_usage": true }),
        );
    }
    payload
}

/// Parse one SSE line from a streaming `/v1/chat/completions` response.
///
/// # Errors
/// Returns an error if a `data: ...` payload is malformed JSON.
pub(crate) fn parse_sse_line(line: &str) -> Result<SseEvent> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') || trimmed.starts_with("event:") {
        return Ok(SseEvent::Ignore);
    }
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(SseEvent::Ignore);
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(SseEvent::Ignore);
    }
    if data == "[DONE]" {
        return Ok(SseEvent::Done);
    }

    let value: serde_json::Value =
        serde_json::from_str(data).with_context(|| format!("parsing SSE JSON chunk: {data}"))?;

    let mut text_buf = String::new();
    if let Some(choice) = value.get("choices").and_then(|c| c.get(0)) {
        if let Some(delta) = choice.get("delta") {
            if let Some(reasoning) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                text_buf.push_str(reasoning);
            }
            if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                text_buf.push_str(content);
            }
        } else if let Some(msg) = choice.get("message")
            && let Some(content) = msg.get("content").and_then(|v| v.as_str())
        {
            text_buf.push_str(content);
        }
    }

    let usage = value.get("usage");
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n as usize);
    let completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n as usize);

    Ok(SseEvent::Chunk {
        text: (!text_buf.is_empty()).then_some(text_buf),
        prompt_tokens,
        completion_tokens,
    })
}

/// Parse a non-streaming JSON `/v1/chat/completions` response.
///
/// # Errors
/// Returns an error if `body` is not valid JSON.
pub(crate) fn parse_json_completion_response(body: &str) -> Result<ParsedCompletion> {
    let value: serde_json::Value =
        serde_json::from_str(body).context("parsing non-streaming completion JSON")?;
    let mut text = String::new();
    if let Some(msg) = value
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
    {
        if let Some(reasoning) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
            text.push_str(reasoning);
        }
        if let Some(content) = msg.get("content").and_then(|v| v.as_str()) {
            text.push_str(content);
        }
    }
    let usage = value.get("usage");
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n as usize);
    let completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n as usize);

    Ok(ParsedCompletion {
        text,
        prompt_tokens,
        completion_tokens,
    })
}

/// Compute 64-bit FNV-1a hash of `bytes`.
#[must_use]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_64_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

/// Compute lowercase hex-encoded SHA-256 digest of `bytes`.
#[must_use]
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let sum = digest::digest(&digest::SHA256, bytes);
    let mut hex = String::with_capacity(sum.as_ref().len() * 2);
    for byte in sum.as_ref() {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Aggregate per-request samples into a [`BenchSummary`].
#[must_use]
pub(crate) fn summarize_benchmark(
    samples: &[RequestSample],
    wall_duration: Duration,
) -> BenchSummary {
    let requests = samples.len();
    if requests == 0 {
        return BenchSummary {
            requests: 0,
            total_completion_tokens: 0,
            mean_completion_tokens: 0.0,
            ttft_ms_mean: 0.0,
            ttft_ms_min: 0.0,
            ttft_ms_max: 0.0,
            decode_tok_per_sec: 0.0,
            total_tok_per_sec: 0.0,
            wall_ms: wall_duration.as_secs_f64() * 1000.0,
            output_fnv1a_hex: format!("{FNV1A_64_OFFSET_BASIS:016x}"),
            output_sha256: sha256_hex(b""),
            all_outputs_identical: true,
        };
    }

    let mut total_completion_tokens: usize = 0;
    let mut ttft_sum_ms = 0.0_f64;
    let mut ttft_min_ms = f64::INFINITY;
    let mut ttft_max_ms = 0.0_f64;
    let mut decode_tps_sum = 0.0_f64;

    for sample in samples {
        total_completion_tokens = total_completion_tokens.saturating_add(sample.completion_tokens);
        let ttft_ms = sample.ttft.as_secs_f64() * 1000.0;
        ttft_sum_ms += ttft_ms;
        ttft_min_ms = ttft_min_ms.min(ttft_ms);
        ttft_max_ms = ttft_max_ms.max(ttft_ms);

        let decode_secs = sample
            .total_duration
            .saturating_sub(sample.ttft)
            .as_secs_f64();
        let stream_decode_tps = if sample.completion_tokens > 1 && decode_secs > 0.0 {
            (sample.completion_tokens - 1) as f64 / decode_secs
        } else if sample.completion_tokens > 0 && sample.total_duration.as_secs_f64() > 0.0 {
            sample.completion_tokens as f64 / sample.total_duration.as_secs_f64()
        } else {
            0.0
        };
        decode_tps_sum += stream_decode_tps;
    }

    let wall_secs = wall_duration.as_secs_f64();
    let total_tok_per_sec = if wall_secs > 0.0 {
        total_completion_tokens as f64 / wall_secs
    } else {
        0.0
    };

    let first = &samples[0];
    let all_outputs_identical = samples.iter().all(|s| s.sha256_hex == first.sha256_hex);

    BenchSummary {
        requests,
        total_completion_tokens,
        mean_completion_tokens: total_completion_tokens as f64 / requests as f64,
        ttft_ms_mean: ttft_sum_ms / requests as f64,
        ttft_ms_min: ttft_min_ms,
        ttft_ms_max: ttft_max_ms,
        decode_tok_per_sec: decode_tps_sum / requests as f64,
        total_tok_per_sec,
        wall_ms: wall_secs * 1000.0,
        output_fnv1a_hex: format!("{:016x}", first.fnv1a_64),
        output_sha256: first.sha256_hex.clone(),
        all_outputs_identical,
    }
}

/// Format a [`BenchSummary`] for terminal output.
#[must_use]
pub(crate) fn format_bench_summary(
    summary: &BenchSummary,
    url: &str,
    model: &str,
    concurrency: usize,
    temperature: f64,
) -> String {
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Flux Bench Results");
    let _ = writeln!(out, "========================================");
    let _ = writeln!(out, "Endpoint:          {url}");
    let _ = writeln!(out, "Model:             {model}");
    let _ = writeln!(
        out,
        "Concurrency:       {concurrency}  (temperature: {temperature:.2})"
    );
    let _ = writeln!(
        out,
        "TTFT (ms):         mean {:.2}  (min {:.2} / max {:.2})",
        summary.ttft_ms_mean, summary.ttft_ms_min, summary.ttft_ms_max
    );
    let _ = writeln!(
        out,
        "Decode tok/s:      {:.2} tok/s (per-stream mean)",
        summary.decode_tok_per_sec
    );
    let _ = writeln!(
        out,
        "Total tok/s:       {:.2} tok/s (aggregate wall)",
        summary.total_tok_per_sec
    );
    let _ = writeln!(
        out,
        "Completion tokens: {} total ({:.1} mean, wall {:.1} ms)",
        summary.total_completion_tokens, summary.mean_completion_tokens, summary.wall_ms
    );
    let _ = writeln!(out, "Output FNV-1a-64:  {}", summary.output_fnv1a_hex);
    let _ = writeln!(out, "Output SHA-256:    {}", summary.output_sha256);
    if concurrency > 1 {
        let _ = writeln!(
            out,
            "Determinism check: {}",
            if summary.all_outputs_identical {
                "IDENTICAL across all concurrent streams"
            } else {
                "DIVERGED across concurrent streams"
            }
        );
    }
    out
}

/// Execute `spark bench`: warmup request followed by concurrent timed requests.
///
/// # Errors
/// Returns an error if arguments are invalid or any HTTP/parse step fails.
pub(crate) fn run(args: BenchArgs) -> Result<()> {
    if args.concurrency == 0 {
        bail!("--concurrency must be at least 1");
    }
    if args.max_tokens == 0 {
        bail!("--max-tokens must be at least 1");
    }
    if !args.temperature.is_finite() || args.temperature < 0.0 {
        bail!("--temperature must be finite and >= 0.0");
    }

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(BENCH_TIMEOUT_SECS)))
        .build()
        .into();

    let endpoint = chat_completions_url(&args.url);
    let model = match args.model {
        Some(m) => m,
        None => discover_model_name(&agent, &args.url).unwrap_or_else(|| "default".to_owned()),
    };

    let prompt = build_synthetic_prompt(args.prompt_tokens);

    // Warmup request (untimed) to prime KV/CUDA graph caches.
    let warmup_tokens = args.max_tokens.clamp(1, WARMUP_MAX_TOKENS_CAP);
    let _ = send_streaming_completion(
        &agent,
        &endpoint,
        &model,
        &prompt,
        warmup_tokens,
        args.temperature,
    )
    .context("warmup request failed")?;

    // Timed concurrent benchmark requests.
    let wall_start = Instant::now();
    let samples: Vec<RequestSample> = if args.concurrency == 1 {
        vec![send_streaming_completion(
            &agent,
            &endpoint,
            &model,
            &prompt,
            args.max_tokens,
            args.temperature,
        )?]
    } else {
        std::thread::scope(|scope| -> Result<Vec<RequestSample>> {
            let mut handles = Vec::with_capacity(args.concurrency);
            for _ in 0..args.concurrency {
                let agent_ref = &agent;
                let endpoint_ref = endpoint.as_str();
                let model_ref = model.as_str();
                let prompt_ref = prompt.as_str();
                handles.push(scope.spawn(move || {
                    send_streaming_completion(
                        agent_ref,
                        endpoint_ref,
                        model_ref,
                        prompt_ref,
                        args.max_tokens,
                        args.temperature,
                    )
                }));
            }
            let mut results = Vec::with_capacity(handles.len());
            for handle in handles {
                let sample = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("benchmark worker thread panicked"))??;
                results.push(sample);
            }
            Ok(results)
        })?
    };
    let wall_duration = wall_start.elapsed();

    let summary = summarize_benchmark(&samples, wall_duration);
    print!(
        "{}",
        format_bench_summary(
            &summary,
            &endpoint,
            &model,
            args.concurrency,
            args.temperature
        )
    );
    Ok(())
}

fn discover_model_name(agent: &ureq::Agent, base_url: &str) -> Option<String> {
    let url = models_url(base_url);
    let mut res = agent.get(&url).call().ok()?;
    if res.status().as_u16() != 200 {
        return None;
    }
    let body = res.body_mut().read_to_string().ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&body).ok()?;
    parsed
        .get("data")
        .and_then(|d| d.get(0))
        .and_then(|m| m.get("id"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn send_streaming_completion(
    agent: &ureq::Agent,
    endpoint: &str,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
) -> Result<RequestSample> {
    let payload = build_chat_request_payload(model, prompt, max_tokens, temperature, true);
    let started = Instant::now();
    let res = agent
        .post(endpoint)
        .header("Accept", "text/event-stream")
        .send_json(&payload)
        .with_context(|| format!("POST {endpoint}"))?;

    let status = res.status().as_u16();
    let is_json = res
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));

    if !(200..300).contains(&status) {
        let mut res = res;
        let err_body = res.body_mut().read_to_string().unwrap_or_default();
        bail!("HTTP {status} from {endpoint}: {err_body}");
    }

    if is_json {
        let mut res = res;
        let body = res
            .body_mut()
            .read_to_string()
            .context("reading JSON completion body")?;
        let elapsed = started.elapsed();
        let parsed = parse_json_completion_response(&body)?;
        let fnv = fnv1a_64(parsed.text.as_bytes());
        let sha = sha256_hex(parsed.text.as_bytes());
        return Ok(RequestSample {
            ttft: elapsed,
            total_duration: elapsed,
            prompt_tokens: parsed.prompt_tokens.unwrap_or(0),
            completion_tokens: parsed.completion_tokens.unwrap_or(0),
            output_text: parsed.text,
            fnv1a_64: fnv,
            sha256_hex: sha,
        });
    }

    let reader = BufReader::new(res.into_body().into_reader());
    let mut output_text = String::new();
    let mut first_token_at: Option<Duration> = None;
    let mut chunk_count: usize = 0;
    let mut usage_prompt_tokens: Option<usize> = None;
    let mut usage_completion_tokens: Option<usize> = None;

    for line_res in reader.lines() {
        let line = line_res.context("reading SSE stream line")?;
        match parse_sse_line(&line)? {
            SseEvent::Ignore => {}
            SseEvent::Done => break,
            SseEvent::Chunk {
                text,
                prompt_tokens,
                completion_tokens,
            } => {
                if let Some(t) = text {
                    if first_token_at.is_none() {
                        first_token_at = Some(started.elapsed());
                    }
                    output_text.push_str(&t);
                    chunk_count += 1;
                }
                if let Some(pt) = prompt_tokens {
                    usage_prompt_tokens = Some(pt);
                }
                if let Some(ct) = completion_tokens {
                    usage_completion_tokens = Some(ct);
                }
            }
        }
    }

    let total_duration = started.elapsed();
    let ttft = first_token_at.unwrap_or(total_duration);
    let completion_tokens = usage_completion_tokens.unwrap_or(chunk_count);
    let fnv = fnv1a_64(output_text.as_bytes());
    let sha = sha256_hex(output_text.as_bytes());

    Ok(RequestSample {
        ttft,
        total_duration,
        prompt_tokens: usage_prompt_tokens.unwrap_or(0),
        completion_tokens,
        output_text,
        fnv1a_64: fnv,
        sha256_hex: sha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_helpers_normalize_base_v1_and_full_endpoints() {
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8888"),
            "http://127.0.0.1:8888/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8888/v1/"),
            "http://127.0.0.1:8888/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8888/v1/chat/completions"),
            "http://127.0.0.1:8888/v1/chat/completions"
        );
        assert_eq!(
            models_url("http://127.0.0.1:8888/v1/chat/completions"),
            "http://127.0.0.1:8888/v1/models"
        );
    }

    #[test]
    fn build_chat_request_payload_sets_streaming_and_usage_options() {
        let prompt = build_synthetic_prompt(64);
        assert!(prompt.contains("[0]"));
        let payload = build_chat_request_payload("qwen4", &prompt, 128, 0.0, true);
        assert_eq!(payload["model"], "qwen4");
        assert_eq!(payload["max_tokens"], 128);
        assert_eq!(payload["temperature"], 0.0);
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["stream_options"]["include_usage"], true);
        assert_eq!(payload["messages"][0]["role"], "user");
        assert_eq!(payload["messages"][0]["content"], prompt);
    }

    #[test]
    fn parse_sse_line_handles_deltas_usage_and_done() {
        assert_eq!(parse_sse_line("").expect("empty"), SseEvent::Ignore);
        assert_eq!(
            parse_sse_line(": keep-alive").expect("comment"),
            SseEvent::Ignore
        );
        assert_eq!(
            parse_sse_line("data: [DONE]").expect("done"),
            SseEvent::Done
        );

        let delta_line = r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#;
        assert_eq!(
            parse_sse_line(delta_line).expect("delta"),
            SseEvent::Chunk {
                text: Some("Hello".to_owned()),
                prompt_tokens: None,
                completion_tokens: None,
            }
        );

        let usage_line =
            r#"data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":100}}"#;
        assert_eq!(
            parse_sse_line(usage_line).expect("usage"),
            SseEvent::Chunk {
                text: None,
                prompt_tokens: Some(42),
                completion_tokens: Some(100),
            }
        );
    }

    #[test]
    fn parse_json_completion_response_extracts_text_and_usage() {
        let body = r#"{
            "choices": [{"message": {"role": "assistant", "content": "Deterministic output"}}],
            "usage": {"prompt_tokens": 16, "completion_tokens": 3}
        }"#;
        let parsed = parse_json_completion_response(body).expect("valid JSON");
        assert_eq!(parsed.text, "Deterministic output");
        assert_eq!(parsed.prompt_tokens, Some(16));
        assert_eq!(parsed.completion_tokens, Some(3));
    }

    #[test]
    fn fnv1a_and_sha256_match_known_test_vectors() {
        // Known FNV-1a 64-bit vector for "foobar": 0x85944171f73967e8
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
        // Known SHA-256 vector for "abc"
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn summarize_benchmark_computes_ttft_decode_and_wall_throughput() {
        let text = "Hello world!";
        let fnv = fnv1a_64(text.as_bytes());
        let sha = sha256_hex(text.as_bytes());
        let samples = vec![
            RequestSample {
                ttft: Duration::from_millis(100),
                total_duration: Duration::from_millis(1100),
                prompt_tokens: 64,
                completion_tokens: 101,
                output_text: text.to_owned(),
                fnv1a_64: fnv,
                sha256_hex: sha.clone(),
            },
            RequestSample {
                ttft: Duration::from_millis(200),
                total_duration: Duration::from_millis(1200),
                prompt_tokens: 64,
                completion_tokens: 101,
                output_text: text.to_owned(),
                fnv1a_64: fnv,
                sha256_hex: sha.clone(),
            },
        ];

        let summary = summarize_benchmark(&samples, Duration::from_millis(1200));
        assert_eq!(summary.requests, 2);
        assert_eq!(summary.total_completion_tokens, 202);
        assert!((summary.ttft_ms_mean - 150.0).abs() < 1e-6);
        assert!((summary.ttft_ms_min - 100.0).abs() < 1e-6);
        assert!((summary.ttft_ms_max - 200.0).abs() < 1e-6);
        // Each stream: (101 - 1) tokens / 1.0 s = 100.0 tok/s
        assert!((summary.decode_tok_per_sec - 100.0).abs() < 1e-6);
        // Aggregate wall: 202 tokens / 1.2 s = 168.333... tok/s
        assert!((summary.total_tok_per_sec - (202.0 / 1.2)).abs() < 1e-6);
        assert!(summary.all_outputs_identical);
        assert_eq!(summary.output_sha256, sha);

        let report = format_bench_summary(
            &summary,
            "http://127.0.0.1:8888/v1/chat/completions",
            "qwen4",
            2,
            0.0,
        );
        assert!(report.contains("TTFT (ms):"));
        assert!(report.contains("Decode tok/s:"));
        assert!(report.contains("Output FNV-1a-64:"));
        assert!(report.contains("Output SHA-256:"));
        assert!(report.contains("IDENTICAL across all concurrent streams"));
    }

    #[test]
    fn cli_parses_bench_flags() {
        use clap::Parser;
        let parsed = crate::cli::EntryCli::try_parse_from([
            "spark",
            "bench",
            "--url",
            "http://127.0.0.1:8888",
            "--model",
            "qwen4",
            "--prompt-tokens",
            "256",
            "--max-tokens",
            "64",
            "--concurrency",
            "4",
            "--temperature",
            "0.0",
        ])
        .expect("parse spark bench");
        match parsed.command {
            crate::cli::EntryCommand::Bench(args) => {
                assert_eq!(args.url, "http://127.0.0.1:8888");
                assert_eq!(args.model.as_deref(), Some("qwen4"));
                assert_eq!(args.prompt_tokens, 256);
                assert_eq!(args.max_tokens, 64);
                assert_eq!(args.concurrency, 4);
                assert!((args.temperature - 0.0).abs() < f64::EPSILON);
            }
            other => panic!("expected Bench command, got {other:?}"),
        }
    }
}
