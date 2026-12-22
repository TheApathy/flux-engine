// SPDX-License-Identifier: AGPL-3.0-only

//! Execute the real completion handlers with an in-memory scheduler channel.

use super::*;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::sync::mpsc;

fn state() -> (Arc<AppState>, mpsc::Receiver<InferenceRequest>) {
    let directory = tempfile::tempdir().unwrap();
    let vocabulary = ["[UNK]", "hello", "answer", "##<sto", "##p>", "##extra"]
        .into_iter()
        .enumerate()
        .map(|(id, token)| (token.to_string(), id as u32))
        .collect();
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_decoder(Some(tokenizers::decoders::wordpiece::WordPiece::new(
        "##".into(),
        false,
    )));
    tokenizer
        .save(directory.path().join("tokenizer.json"), false)
        .unwrap();
    std::fs::write(
        directory.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{{ messages }}"}"#,
    )
    .unwrap();
    let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
        directory.path(),
        0,
        false,
        "completion-flow-fixture",
        None,
    )
    .unwrap();
    assert_eq!(
        tokenizer.decode(&[2, 3, 4, 5]).unwrap(),
        "answer<stop>extra"
    );
    let (request_tx, request_rx) = mpsc::channel(4);
    let state = Arc::new(AppState {
        tokenizer,
        model_name: "completion-flow-fixture".into(),
        max_seq_len: 128,
        max_batch_size: 1,
        serving: serde_json::Value::Null,
        yarn_context: false,
        request_tx,
        vision_config: None,
        dsv41: false,
        muse_glimmer: false,
        dsv41_vision: None,
        default_temperature: 0.0,
        default_top_k: 0,
        default_top_p: 1.0,
        default_top_n_sigma: 0.0,
        default_min_p: 0.0,
        tool_call_parser: None,
        reasoning_parser: None,
        think_end_token_id: None,
        think_start_token_id: None,
        tool_max_tokens: 16,
        default_max_tokens: None,
        sampling_presets: Default::default(),
        tool_call_start_token_id: None,
        auto_compact_threshold: None,
        model_ready: Arc::new(AtomicBool::new(true)),
        request_timeout: 0,
        effective_context: 0,
        behavior: Default::default(),
        disable_thinking: false,
        disable_simhash_watchdog: true,
        default_chat_template_kwargs: None,
        runtime: crate::runtime_settings::RuntimeSettings::for_tests(128),
        response_store: crate::response_store::ResponseStore::with_config(
            4,
            Duration::from_secs(60),
        ),
        rate_limiter: crate::rate_limiter::RateLimiter::with_config(
            crate::rate_limiter::RateLimitConfig {
                rpm: 0,
                tpm: 0,
                burst_rpm: 0,
                burst_tpm: 0,
            },
        ),
        conversation_store: crate::conversation_store::ConversationStore::with_config(
            4,
            Duration::from_secs(60),
        ),
        dump_writer: None,
        auth: None,
    });
    (state, request_rx)
}

fn request(report: bool, stream: bool) -> CompletionRequest {
    serde_json::from_value(json!({
        "prompt_token_ids": [1],
        "max_tokens": 4,
        "temperature": 0.0,
        "stop": "<stop>",
        "stream": stream,
        "return_token_ids": !stream,
        "report_interventions": report,
    }))
    .unwrap()
}

fn record_scheduler_event(ledger: Option<&crate::openai::SharedInterventionLedger>, report: bool) {
    assert_eq!(ledger.is_some(), report);
    crate::openai::record_shared_intervention(ledger, "content_loop_watchdog", "stop");
}

fn assert_ledger(value: &Value, report: bool, stop_action: &str) {
    if !report {
        assert!(value.get("interventions").is_none(), "{value}");
        return;
    }
    assert_eq!(value["interventions"]["schema"], "atlas.interventions.v1");
    assert_eq!(value["interventions"]["policy"], "report_only");
    assert_eq!(
        value["interventions"]["events"],
        json!([
            {"code": "content_loop_watchdog", "action": "stop", "count": 1},
            {"code": "completion_stop_sequence", "action": stop_action, "count": 1},
        ])
    );
}

#[tokio::test]
async fn blocking_completion_request_preserves_tokens_and_shared_scheduler_ledger() {
    for report in [false, true] {
        let (state, mut request_rx) = state();
        let handler = completions(CurrentModel(state), None, Ok(Json(request(report, false))));
        let scheduler = async move {
            let InferenceRequest::Blocking {
                prompt_tokens,
                intervention_ledger,
                response_tx,
                ..
            } = request_rx.recv().await.unwrap()
            else {
                panic!("blocking handler must admit a blocking request");
            };
            assert_eq!(prompt_tokens, [1]);
            record_scheduler_event(intervention_ledger.as_ref(), report);
            assert!(
                response_tx
                    .send(Ok(InferenceResponse {
                        output_tokens: vec![2, 3, 4, 5],
                        thinking_output_boundary: None,
                        finish_reason: "stop".into(),
                        time_to_first_token_ms: 5.0,
                        decode_time_ms: 30.0,
                        logprobs: vec![],
                        prompt_logprobs: vec![],
                        reasoning_tokens: 0,
                        cached_prompt_tokens: 0,
                        think_nudges: 0,
                        stop_cause: None,
                    }))
                    .is_ok()
            );
        };
        let (response, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(handler, scheduler)
        })
        .await
        .expect("completion handler and scheduler must make progress");
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["choices"][0]["text"], "answer");
        assert_eq!(value["choices"][0]["token_ids"], json!([2, 3, 4, 5]));
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert_eq!(value["usage"]["prompt_tokens"], 1);
        assert_eq!(value["usage"]["completion_tokens"], 4);
        assert_eq!(value["usage"]["total_tokens"], 5);
        assert_ledger(&value, report, "strip_output");
    }
}

#[tokio::test]
async fn streaming_completion_request_reports_cross_delta_stop_and_cancels_scheduler() {
    for report in [false, true] {
        let (state, mut request_rx) = state();
        let response =
            completions(CurrentModel(state), None, Ok(Json(request(report, true)))).await;
        assert_eq!(response.status(), StatusCode::OK);
        let InferenceRequest::Streaming {
            prompt_tokens,
            intervention_ledger,
            token_tx,
            cancel_flag,
            ..
        } = request_rx.recv().await.unwrap()
        else {
            panic!("streaming handler must admit a streaming request");
        };
        assert_eq!(prompt_tokens, [1]);
        record_scheduler_event(intervention_ledger.as_ref(), report);
        for token in [2, 3, 4, 5] {
            assert!(token_tx.send(StreamEvent::Token(token)).await.is_ok());
        }
        assert!(
            token_tx
                .send(StreamEvent::Done {
                    finish_reason: "stop".into(),
                    prompt_tokens: 1,
                    completion_token_ids: vec![2, 3, 4, 5],
                    completion_tokens: 4,
                    time_to_first_token_ms: 5.0,
                    decode_time_ms: 30.0,
                    reasoning_tokens: 0,
                    cached_prompt_tokens: 0,
                    think_nudges: 0,
                    stop_cause: None,
                })
                .await
                .is_ok()
        );
        drop(token_tx);
        let bytes = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        let wire = std::str::from_utf8(&bytes).unwrap();
        let data: Vec<_> = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(data.last().copied(), Some("[DONE]"));
        let chunks: Vec<Value> = data[..data.len() - 1]
            .iter()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let text: String = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, "answer");
        assert!(cancel_flag.load(Ordering::Acquire));
        let done = chunks.last().unwrap();
        assert_eq!(done["choices"][0]["finish_reason"], "stop");
        assert_eq!(done["usage"]["completion_tokens"], 4);
        assert_eq!(done["usage"]["total_tokens"], 5);
        assert_ledger(done, report, "stop_stream");
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(chunk.get("interventions").is_none());
        }
    }
}

#[tokio::test]
async fn dropped_completion_request_body_cancels_its_actual_scheduler_request() {
    let (state, mut request_rx) = state();
    let response = completions(CurrentModel(state), None, Ok(Json(request(false, true)))).await;
    let InferenceRequest::Streaming { cancel_flag, .. } = request_rx.recv().await.unwrap() else {
        panic!("expected streaming scheduler request");
    };
    assert!(!cancel_flag.load(Ordering::Acquire));
    drop(response);
    assert!(cancel_flag.load(Ordering::Acquire));
}

#[tokio::test]
async fn model_endpoints_report_the_served_max_model_len() {
    let (state, _request_rx) = state();
    let Json(list) = list_models(CurrentModel(state.clone())).await;
    let listed = serde_json::to_value(&list).unwrap();
    assert_eq!(listed["data"][0]["id"], "completion-flow-fixture");
    assert_eq!(listed["data"][0]["max_model_len"], 128);
    let response = get_model(
        CurrentModel(state),
        axum::extract::Path("completion-flow-fixture".to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let single: Value = serde_json::from_slice(&body).unwrap();
    for key in ["id", "object", "owned_by", "max_model_len"] {
        assert_eq!(single[key], listed["data"][0][key], "{key}");
    }
}

/// Runtime defaults (`/v1/flux/settings`) reach a request that omits the
/// field; a request that names the field keeps its own value.
#[tokio::test]
async fn runtime_defaults_apply_to_silent_requests_and_request_fields_win() {
    for (body, want_max, want_rep) in [
        (
            json!({"prompt_token_ids": [1], "temperature": 0.0}),
            7usize,
            1.3f32,
        ),
        (
            json!({"prompt_token_ids": [1], "temperature": 0.0, "max_tokens": 3,
                   "repetition_penalty": 1.0}),
            3,
            1.0,
        ),
    ] {
        let (state, mut request_rx) = state();
        state
            .runtime
            .apply_patch(&json!({
                "max_tokens.default": 7,
                "sampling.non_thinking.repetition_penalty": 1.3,
            }))
            .unwrap();
        let req: CompletionRequest = serde_json::from_value(body).unwrap();
        let handler = completions(CurrentModel(state), None, Ok(Json(req)));
        let scheduler = async move {
            let InferenceRequest::Blocking {
                max_tokens,
                repetition_penalty,
                response_tx,
                ..
            } = request_rx.recv().await.unwrap()
            else {
                panic!("blocking handler must admit a blocking request");
            };
            assert_eq!(max_tokens, want_max);
            assert_eq!(repetition_penalty, want_rep);
            drop(response_tx);
        };
        let _ = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(handler, scheduler)
        })
        .await
        .expect("completion handler and scheduler must make progress");
    }
}

fn state_with_timeout_and_context(
    request_timeout: u32,
    max_seq_len: usize,
    dsv41: bool,
) -> (Arc<AppState>, mpsc::Receiver<InferenceRequest>) {
    let (base_arc, _rx) = state();
    let Ok(base) = Arc::try_unwrap(base_arc) else {
        panic!("fresh test AppState must have unique ownership");
    };
    let (request_tx, request_rx) = mpsc::channel(4);
    let custom = Arc::new(AppState {
        tokenizer: base.tokenizer,
        model_name: base.model_name,
        max_seq_len,
        max_batch_size: base.max_batch_size,
        yarn_context: base.yarn_context,
        request_tx,
        vision_config: None,
        dsv41,
        muse_glimmer: false,
        dsv41_vision: None,
        default_temperature: base.default_temperature,
        default_top_k: base.default_top_k,
        default_top_p: base.default_top_p,
        default_top_n_sigma: base.default_top_n_sigma,
        default_min_p: base.default_min_p,
        tool_call_parser: None,
        reasoning_parser: None,
        think_end_token_id: None,
        think_start_token_id: None,
        tool_max_tokens: base.tool_max_tokens,
        default_max_tokens: None,
        sampling_presets: Default::default(),
        tool_call_start_token_id: None,
        auto_compact_threshold: None,
        model_ready: Arc::new(AtomicBool::new(true)),
        request_timeout,
        effective_context: 0,
        behavior: Default::default(),
        disable_thinking: false,
        disable_simhash_watchdog: true,
        default_chat_template_kwargs: None,
        runtime: crate::runtime_settings::RuntimeSettings::for_tests(max_seq_len),
        response_store: crate::response_store::ResponseStore::with_config(
            4,
            Duration::from_secs(60),
        ),
        rate_limiter: crate::rate_limiter::RateLimiter::with_config(
            crate::rate_limiter::RateLimitConfig {
                rpm: 0,
                tpm: 0,
                burst_rpm: 0,
                burst_tpm: 0,
            },
        ),
        conversation_store: crate::conversation_store::ConversationStore::with_config(
            4,
            Duration::from_secs(60),
        ),
        dump_writer: None,
        auth: None,
        serving: base.serving,
    });
    (custom, request_rx)
}

#[tokio::test]
async fn blocking_and_streaming_completions_honor_per_request_timeout_and_zero_disable() {
    for stream in [false, true] {
        // Explicit timeout overrides server base (even below derived).
        let (st, mut rx) = state_with_timeout_and_context(300, 32_768, false);
        let req: CompletionRequest = serde_json::from_value(json!({
            "prompt_token_ids": [1],
            "max_tokens": 16_384,
            "stream": stream,
            "timeout": 42.5
        }))
        .unwrap();
        let before = std::time::Instant::now();
        if stream {
            let response = completions(CurrentModel(st), None, Ok(Json(req))).await;
            assert_eq!(response.status(), StatusCode::OK);
            let InferenceRequest::Streaming {
                timeout_at,
                decode_timeout_at,
                ..
            } = rx.recv().await.unwrap()
            else {
                panic!("expected streaming request");
            };
            let span = timeout_at
                .expect("streaming request must receive timeout_at")
                .duration_since(before);
            assert!(
                (42.0..=45.0).contains(&span.as_secs_f64()),
                "unexpected streaming timeout span: {span:?}"
            );
            assert_eq!(
                decode_timeout_at, None,
                "explicit timeout wins over derived decode deadline"
            );
        } else {
            let handler = completions(CurrentModel(st), None, Ok(Json(req)));
            let scheduler = async move {
                let InferenceRequest::Blocking {
                    timeout_at,
                    decode_timeout_at,
                    response_tx,
                    ..
                } = rx.recv().await.unwrap()
                else {
                    panic!("expected blocking request");
                };
                let span = timeout_at
                    .expect("blocking request must receive timeout_at")
                    .duration_since(before);
                assert!(
                    (42.0..=45.0).contains(&span.as_secs_f64()),
                    "unexpected blocking timeout span: {span:?}"
                );
                assert_eq!(decode_timeout_at, None);
                drop(response_tx);
            };
            let _ = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(handler, scheduler)
            })
            .await
            .unwrap();
        }

        // Explicit timeout=0 disables server base deadline on both paths.
        let (st_zero, mut rx_zero) = state_with_timeout_and_context(300, 32_768, false);
        let req_zero: CompletionRequest = serde_json::from_value(json!({
            "prompt_token_ids": [1],
            "max_tokens": 16_384,
            "stream": stream,
            "timeout": 0
        }))
        .unwrap();
        if stream {
            let response = completions(CurrentModel(st_zero), None, Ok(Json(req_zero))).await;
            assert_eq!(response.status(), StatusCode::OK);
            let InferenceRequest::Streaming {
                timeout_at,
                decode_timeout_at,
                ..
            } = rx_zero.recv().await.unwrap()
            else {
                panic!("expected streaming request");
            };
            assert_eq!(timeout_at, None);
            assert_eq!(decode_timeout_at, None);
        } else {
            let handler = completions(CurrentModel(st_zero), None, Ok(Json(req_zero)));
            let scheduler = async move {
                let InferenceRequest::Blocking {
                    timeout_at,
                    decode_timeout_at,
                    response_tx,
                    ..
                } = rx_zero.recv().await.unwrap()
                else {
                    panic!("expected blocking request");
                };
                assert_eq!(timeout_at, None);
                assert_eq!(decode_timeout_at, None);
                drop(response_tx);
            };
            let _ = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(handler, scheduler)
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn blocking_and_streaming_completions_derive_decode_timeout_from_server_base() {
    // Base = 300s, max_tokens = 16384, prompt_len = 1 -> derived = 2048 + 1 + 30 = 2079s > 300s.
    for stream in [false, true] {
        let (st, mut rx) = state_with_timeout_and_context(300, 32_768, false);
        let req: CompletionRequest = serde_json::from_value(json!({
            "prompt_token_ids": [1],
            "max_tokens": 16_384,
            "stream": stream
        }))
        .unwrap();
        let before = std::time::Instant::now();
        if stream {
            let response = completions(CurrentModel(st), None, Ok(Json(req))).await;
            assert_eq!(response.status(), StatusCode::OK);
            let InferenceRequest::Streaming {
                timeout_at,
                decode_timeout_at,
                ..
            } = rx.recv().await.unwrap()
            else {
                panic!("expected streaming request");
            };
            let prefill_s = timeout_at
                .expect("streaming server base timeout_at")
                .duration_since(before)
                .as_secs_f64();
            let decode_s = decode_timeout_at
                .expect("streaming derived decode_timeout_at")
                .duration_since(before)
                .as_secs_f64();
            assert!(
                (299.0..=305.0).contains(&prefill_s),
                "prefill_s={prefill_s}"
            );
            assert!((2078.0..=2085.0).contains(&decode_s), "decode_s={decode_s}");
        } else {
            let handler = completions(CurrentModel(st), None, Ok(Json(req)));
            let scheduler = async move {
                let InferenceRequest::Blocking {
                    timeout_at,
                    decode_timeout_at,
                    response_tx,
                    ..
                } = rx.recv().await.unwrap()
                else {
                    panic!("expected blocking request");
                };
                let prefill_s = timeout_at
                    .expect("blocking server base timeout_at")
                    .duration_since(before)
                    .as_secs_f64();
                let decode_s = decode_timeout_at
                    .expect("blocking derived decode_timeout_at")
                    .duration_since(before)
                    .as_secs_f64();
                assert!(
                    (299.0..=305.0).contains(&prefill_s),
                    "prefill_s={prefill_s}"
                );
                assert!((2078.0..=2085.0).contains(&decode_s), "decode_s={decode_s}");
                drop(response_tx);
            };
            let _ = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(handler, scheduler)
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn invalid_completion_timeouts_fail_with_bad_request_and_dsv41_respects_no_base_deadline() {
    for invalid in [
        -1.0f32,
        -0.001,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
    ] {
        for stream in [false, true] {
            let (st, mut rx) = state_with_timeout_and_context(300, 128, false);
            let mut req = request(false, stream);
            req.timeout = Some(invalid);
            let response = completions(CurrentModel(st), None, Ok(Json(req))).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "invalid={invalid} stream={stream}"
            );
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let parsed: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed["error"]["param"], "timeout");
            assert_eq!(parsed["error"]["code"], "invalid_timeout");
            assert!(
                rx.try_recv().is_err(),
                "invalid request must not reach scheduler"
            );
        }
    }

    // deepseek_v41: no server-base deadline when omitted, but explicit request timeout applies.
    let (st_dsv, mut rx_dsv) = state_with_timeout_and_context(300, 32_768, true);
    let omitted: CompletionRequest = serde_json::from_value(json!({
        "prompt_token_ids": [1],
        "max_tokens": 16_384,
        "stream": true
    }))
    .unwrap();
    let resp = completions(CurrentModel(st_dsv), None, Ok(Json(omitted))).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let InferenceRequest::Streaming {
        timeout_at,
        decode_timeout_at,
        ..
    } = rx_dsv.recv().await.unwrap()
    else {
        panic!("expected streaming request");
    };
    assert_eq!(timeout_at, None);
    assert_eq!(decode_timeout_at, None);
}

fn state_with_thinking_and_defaults(
    supports_thinking: bool,
    default_temperature: f32,
) -> (Arc<AppState>, mpsc::Receiver<InferenceRequest>) {
    let directory = tempfile::tempdir().unwrap();
    let vocabulary = ["[UNK]", "hello", "answer"]
        .into_iter()
        .enumerate()
        .map(|(id, token)| (token.to_string(), id as u32))
        .collect();
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer
        .save(directory.path().join("tokenizer.json"), false)
        .unwrap();
    std::fs::write(
        directory.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{{ messages }}"}"#,
    )
    .unwrap();
    let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
        directory.path(),
        0,
        supports_thinking,
        "completion-policy-fixture",
        None,
    )
    .unwrap();
    let (base, _) = state();
    let (request_tx, request_rx) = mpsc::channel(4);
    let custom = Arc::new(AppState {
        tokenizer,
        model_name: base.model_name.clone(),
        max_seq_len: base.max_seq_len,
        max_batch_size: base.max_batch_size,
        serving: base.serving.clone(),
        yarn_context: base.yarn_context,
        request_tx,
        vision_config: None,
        dsv41: false,
        muse_glimmer: false,
        dsv41_vision: None,
        default_temperature,
        default_top_k: 0,
        default_top_p: 1.0,
        default_top_n_sigma: 0.0,
        default_min_p: 0.0,
        tool_call_parser: None,
        reasoning_parser: None,
        think_end_token_id: None,
        think_start_token_id: None,
        tool_max_tokens: 16,
        default_max_tokens: None,
        sampling_presets: Default::default(),
        tool_call_start_token_id: None,
        auto_compact_threshold: None,
        model_ready: Arc::new(AtomicBool::new(true)),
        request_timeout: 0,
        effective_context: 0,
        behavior: Default::default(),
        disable_thinking: false,
        disable_simhash_watchdog: true,
        default_chat_template_kwargs: None,
        runtime: crate::runtime_settings::RuntimeSettings::for_tests(128),
        response_store: crate::response_store::ResponseStore::with_config(
            4,
            Duration::from_secs(60),
        ),
        rate_limiter: crate::rate_limiter::RateLimiter::with_config(
            crate::rate_limiter::RateLimitConfig {
                rpm: 0,
                tpm: 0,
                burst_rpm: 0,
                burst_tpm: 0,
            },
        ),
        conversation_store: crate::conversation_store::ConversationStore::with_config(
            4,
            Duration::from_secs(60),
        ),
        dump_writer: None,
        auth: None,
    });
    (custom, request_rx)
}

#[tokio::test]
async fn completions_with_policy_honors_raw_no_think_prefix_and_fails_closed_on_invalid_env() {
    // AutoPrepend injects <think></think>\n\n and records completion_thinking_prefix.
    let (st_auto, mut rx_auto) = state_with_thinking_and_defaults(true, 0.0);
    let expected_auto = st_auto
        .tokenizer
        .encode("<think></think>\n\nhello")
        .unwrap();
    let expected_raw = st_auto.tokenizer.encode("hello").unwrap();
    assert_ne!(expected_auto, expected_raw);

    let req_auto: CompletionRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "max_tokens": 4,
        "temperature": 0.0,
        "report_interventions": true,
    }))
    .unwrap();
    let handler = completions_with_policy(
        st_auto,
        Ok(Json(req_auto)),
        Ok(CompletionsThinkPrefixPolicy::AutoPrepend),
    );
    let scheduler = async move {
        let InferenceRequest::Blocking {
            prompt_tokens,
            response_tx,
            ..
        } = rx_auto.recv().await.unwrap()
        else {
            panic!("expected blocking request");
        };
        assert_eq!(prompt_tokens, expected_auto);
        assert!(
            response_tx
                .send(Ok(InferenceResponse {
                    output_tokens: vec![2],
                    thinking_output_boundary: None,
                    finish_reason: "stop".into(),
                    time_to_first_token_ms: 1.0,
                    decode_time_ms: 1.0,
                    logprobs: vec![],
                    prompt_logprobs: vec![],
                    reasoning_tokens: 0,
                    cached_prompt_tokens: 0,
                    think_nudges: 0,
                    stop_cause: None,
                }))
                .is_ok()
        );
    };
    let (response, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(handler, scheduler)
    })
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        parsed["interventions"]["events"],
        json!([{"code": "completion_thinking_prefix", "action": "prepend_prompt", "count": 1}])
    );

    // RawNoThinkPrefix sends exact raw prompt tokens and omits completion_thinking_prefix.
    let (st_raw, mut rx_raw) = state_with_thinking_and_defaults(true, 0.0);
    let req_raw: CompletionRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "max_tokens": 4,
        "temperature": 0.0,
        "report_interventions": true,
    }))
    .unwrap();
    let handler = completions_with_policy(
        st_raw,
        Ok(Json(req_raw)),
        Ok(CompletionsThinkPrefixPolicy::RawNoThinkPrefix),
    );
    let scheduler = async move {
        let InferenceRequest::Blocking {
            prompt_tokens,
            response_tx,
            ..
        } = rx_raw.recv().await.unwrap()
        else {
            panic!("expected blocking request");
        };
        assert_eq!(prompt_tokens, expected_raw);
        assert!(
            response_tx
                .send(Ok(InferenceResponse {
                    output_tokens: vec![2],
                    thinking_output_boundary: None,
                    finish_reason: "stop".into(),
                    time_to_first_token_ms: 1.0,
                    decode_time_ms: 1.0,
                    logprobs: vec![],
                    prompt_logprobs: vec![],
                    reasoning_tokens: 0,
                    cached_prompt_tokens: 0,
                    think_nudges: 0,
                    stop_cause: None,
                }))
                .is_ok()
        );
    };
    let (response, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(handler, scheduler)
    })
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed["interventions"]["events"], json!([]));

    // Misconfigured ATLAS_COMPLETIONS_RAW_NO_THINK_PREFIX fails closed with HTTP 500
    // before admitting to the scheduler (for both blocking and streaming, and even for
    // prompt_token_ids requests).
    for stream in [false, true] {
        let (st_err, mut rx_err) = state_with_thinking_and_defaults(true, 0.0);
        let req_err: CompletionRequest = serde_json::from_value(json!({
            "prompt_token_ids": [1],
            "max_tokens": 4,
            "stream": stream,
        }))
        .unwrap();
        let response = completions_with_policy(
            st_err,
            Ok(Json(req_err)),
            Err(
                "Invalid ATLAS_COMPLETIONS_RAW_NO_THINK_PREFIX=\"2\": expected \"0\" or \"1\""
                    .into(),
            ),
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "stream={stream}"
        );
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let parsed: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            parsed["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("ATLAS_COMPLETIONS_RAW_NO_THINK_PREFIX"),
            "{parsed}"
        );
        assert!(
            rx_err.try_recv().is_err(),
            "misconfigured env must not admit request to scheduler"
        );
    }
}

#[tokio::test]
async fn top_k_one_greedy_requests_collapse_to_canonical_temperature_zero() {
    for (req_temp, req_top_k, req_top_p, default_temp, expected_temp, expected_top_k) in [
        // Exact run_live_flux_parity.py greedy-via-top_k=1 payload
        (Some(0.7f32), Some(1u32), 0.8f32, 0.0f32, 0.0f32, 1u32),
        // Server default positive temperature combined with explicit top_k=1
        (None, Some(1u32), 1.0f32, 0.7f32, 0.0f32, 1u32),
        // Stochastic prose payload (top_k=20) must remain unchanged
        (Some(1.0f32), Some(20u32), 0.95f32, 0.0f32, 1.0f32, 20u32),
    ] {
        for stream in [false, true] {
            let (st, mut rx) = state_with_thinking_and_defaults(false, default_temp);
            let mut payload = json!({
                "prompt_token_ids": [1],
                "max_tokens": 8,
                "top_p": req_top_p,
                "stream": stream,
            });
            if let Some(t) = req_temp {
                payload["temperature"] = json!(t);
            }
            if let Some(k) = req_top_k {
                payload["top_k"] = json!(k);
            }
            let req: CompletionRequest = serde_json::from_value(payload).unwrap();
            if stream {
                let response = completions(CurrentModel(st), None, Ok(Json(req))).await;
                assert_eq!(response.status(), StatusCode::OK);
                let InferenceRequest::Streaming {
                    temperature, top_k, ..
                } = rx.recv().await.unwrap()
                else {
                    panic!("expected streaming request");
                };
                assert_eq!(
                    temperature, expected_temp,
                    "stream=true req_temp={req_temp:?}"
                );
                assert_eq!(top_k, expected_top_k);
            } else {
                let handler = completions(CurrentModel(st), None, Ok(Json(req)));
                let scheduler = async move {
                    let InferenceRequest::Blocking {
                        temperature,
                        top_k,
                        response_tx,
                        ..
                    } = rx.recv().await.unwrap()
                    else {
                        panic!("expected blocking request");
                    };
                    assert_eq!(
                        temperature, expected_temp,
                        "stream=false req_temp={req_temp:?}"
                    );
                    assert_eq!(top_k, expected_top_k);
                    drop(response_tx);
                };
                let _ = tokio::time::timeout(Duration::from_secs(5), async {
                    tokio::join!(handler, scheduler)
                })
                .await
                .unwrap();
            }
        }
    }
}

#[test]
fn canonical_greedy_collapse_is_zero_ulp_identical_in_runtime_sampler() {
    use spark_runtime::sampler::{SamplingParams, sample_with_params_history};

    let mut prng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    const VOCAB: usize = 256;
    let history = [3u32, 17, 42, 17, 99, 17, 128];

    for row_idx in 0..64usize {
        let mut logits = Vec::with_capacity(VOCAB);
        for _ in 0..VOCAB {
            // Quantize through BF16 round-trip to match device LM-head outputs.
            let raw = ((next_u64() as i64 % 2000) as f32) * 0.01 - 10.0;
            let bf16 = f32::from_bits(raw.to_bits() & 0xFFFF_0000);
            logits.push(bf16);
        }
        // Inject exact multi-way maximum ties on every 4th row to verify first-wins parity.
        if row_idx % 4 == 0 {
            let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            logits[5] = max_val;
            logits[123] = max_val;
            logits[250] = max_val;
        }
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();

        let temperature = [0.1f32, 0.7, 1.0, 2.0][row_idx % 4];
        let mut uncollapsed = SamplingParams::greedy(16);
        uncollapsed.temperature = temperature;
        uncollapsed.top_k = 1;
        uncollapsed.top_p = [0.5f32, 0.8, 0.95, 1.0][(row_idx / 4) % 4];
        uncollapsed.min_p = if row_idx % 3 == 0 { 0.08 } else { 0.0 };
        uncollapsed.top_n_sigma = if row_idx % 5 == 0 { 1.0 } else { 0.0 };
        uncollapsed.repetition_penalty = if row_idx % 2 == 0 { 1.15 } else { 1.0 };
        uncollapsed.presence_penalty = if row_idx % 3 == 1 { 0.4 } else { 0.0 };
        uncollapsed.frequency_penalty = if row_idx % 3 == 2 { 0.25 } else { 0.0 };
        uncollapsed.logit_bias = if row_idx % 2 == 1 {
            vec![(5, -2.5), (17, 1.25)]
        } else {
            Vec::new()
        };
        uncollapsed.seed = Some(0xDEAD_BEEF_0000 + row_idx as u64);

        let mut collapsed = uncollapsed.clone();
        collapsed.temperature =
            super::super::canonical_greedy_temperature(uncollapsed.temperature, uncollapsed.top_k);
        assert_eq!(collapsed.temperature, 0.0);

        let tok_raw = sample_with_params_history(&bytes, &uncollapsed, &history);
        let tok_collapsed = sample_with_params_history(&bytes, &collapsed, &history);
        assert_eq!(
            tok_raw, tok_collapsed,
            "row {row_idx} diverged between (T={temperature}, top_k=1) and canonical (T=0.0, top_k=1)"
        );
    }
}

#[test]
fn sparkbench_completion_request_deserializes_all_protocol_fields() {
    let rigmark: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b",
        "prompt": [10, 20, 30, 40],
        "add_special_tokens": false,
        "max_tokens": 8,
        "ignore_eos": true,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "cache_salt": "rigmark-run-42",
    }))
    .expect("RigMark payload must deserialize cleanly");
    assert_eq!(rigmark.add_special_tokens, Some(false));
    assert_eq!(rigmark.cache_salt.as_deref(), Some("rigmark-run-42"));
    assert!(rigmark.stream_options.is_some_and(|o| o.include_usage));
    assert!(!rigmark.echo);
    assert_eq!(rigmark.logprobs, None);
    assert_eq!(rigmark.prompt_logprobs, None);

    let fidelity_echo: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b",
        "prompt": "hello world",
        "max_tokens": 1,
        "temperature": 0,
        "echo": true,
        "logprobs": 1,
    }))
    .expect("fidelity echo+logprobs payload must deserialize cleanly");
    assert!(fidelity_echo.echo);
    assert_eq!(fidelity_echo.logprobs, Some(1));
    assert_eq!(fidelity_echo.prompt_logprobs, None);

    let bool_true: CompletionRequest =
        serde_json::from_value(json!({"prompt": "hi", "logprobs": true})).unwrap();
    assert_eq!(bool_true.logprobs, Some(1));
    let bool_false: CompletionRequest =
        serde_json::from_value(json!({"prompt": "hi", "logprobs": false})).unwrap();
    assert_eq!(bool_false.logprobs, None);

    let fidelity_prompt_lp: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b",
        "prompt": "hello world",
        "max_tokens": 1,
        "temperature": 0,
        "prompt_logprobs": 0,
    }))
    .expect("fidelity prompt_logprobs=0 payload must deserialize cleanly");
    assert!(!fidelity_prompt_lp.echo);
    assert_eq!(fidelity_prompt_lp.prompt_logprobs, Some(0));

    let chat_salted: crate::openai::ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "hi"}],
        "cache_salt": "chat-salt-99",
    }))
    .expect("ChatCompletionRequest must accept cache_salt");
    assert_eq!(chat_salted.cache_salt.as_deref(), Some("chat-salt-99"));

    let tok_req: crate::openai::TokenizeRequest = serde_json::from_value(json!({
        "prompt": "hello",
        "add_special_tokens": false,
    }))
    .expect("TokenizeRequest must accept add_special_tokens");
    assert_eq!(tok_req.add_special_tokens, Some(false));
}

#[tokio::test]
async fn fidelity_echo_logprobs_and_prompt_logprobs_match_sparkmodelbench_verbatim() {
    use spark_model::traits::PromptTokenLogprob;

    fn whitespace_thinking_state() -> (Arc<AppState>, mpsc::Receiver<InferenceRequest>) {
        let directory = tempfile::tempdir().unwrap();
        let vocabulary = ["[UNK]", "hello", "answer", "world", "<think>", "</think>"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), id as u32))
            .collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocabulary)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut raw_tok = tokenizers::Tokenizer::new(model);
        raw_tok.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
        raw_tok
            .add_special_tokens([
                tokenizers::AddedToken::from("<think>", true),
                tokenizers::AddedToken::from("</think>", true),
            ])
            .unwrap();
        raw_tok
            .save(directory.path().join("tokenizer.json"), false)
            .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"chat_template":"{{ messages }}"}"#,
        )
        .unwrap();
        let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
            directory.path(),
            0,
            true,
            "fidelity-fixture",
            None,
        )
        .unwrap();
        let (base, _) = state();
        let (request_tx, request_rx) = mpsc::channel(4);
        let st = Arc::new(AppState {
            tokenizer,
            model_name: base.model_name.clone(),
            max_seq_len: base.max_seq_len,
            max_batch_size: base.max_batch_size,
            serving: base.serving.clone(),
            yarn_context: base.yarn_context,
            request_tx,
            vision_config: None,
            dsv41: false,
            muse_glimmer: false,
            dsv41_vision: None,
            default_temperature: 0.7,
            default_top_k: 0,
            default_top_p: 1.0,
            default_top_n_sigma: 0.0,
            default_min_p: 0.0,
            tool_call_parser: None,
            reasoning_parser: None,
            think_end_token_id: None,
            think_start_token_id: None,
            tool_max_tokens: 16,
            default_max_tokens: None,
            sampling_presets: Default::default(),
            tool_call_start_token_id: None,
            auto_compact_threshold: None,
            model_ready: Arc::new(AtomicBool::new(true)),
            request_timeout: 0,
            effective_context: 0,
            behavior: Default::default(),
            disable_thinking: false,
            disable_simhash_watchdog: true,
            default_chat_template_kwargs: None,
            runtime: crate::runtime_settings::RuntimeSettings::for_tests(128),
            response_store: crate::response_store::ResponseStore::with_config(
                4,
                Duration::from_secs(60),
            ),
            rate_limiter: crate::rate_limiter::RateLimiter::with_config(
                crate::rate_limiter::RateLimitConfig {
                    rpm: 0,
                    tpm: 0,
                    burst_rpm: 0,
                    burst_tpm: 0,
                },
            ),
            conversation_store: crate::conversation_store::ConversationStore::with_config(
                4,
                Duration::from_secs(60),
            ),
            dump_writer: None,
            auth: None,
        });
        (st, request_rx)
    }

    // Thinking-capable tokenizer under AutoPrepend: `echo: true` or `prompt_logprobs`
    // MUST automatically enforce RawNoThinkPrefix (zero `<think></think>\n\n` injected).
    let (st_echo, mut rx_echo) = whitespace_thinking_state();
    let prompt_text = "hello answer world";
    let expected_raw_ids = st_echo.tokenizer.encode(prompt_text).unwrap();
    let prepended_ids = st_echo
        .tokenizer
        .encode(&format!("<think></think>\n\n{prompt_text}"))
        .unwrap();
    assert_eq!(expected_raw_ids, vec![1, 2, 3]);
    assert_ne!(expected_raw_ids, prepended_ids);

    let req_echo: CompletionRequest = serde_json::from_value(json!({
        "model": "completion-fixture",
        "prompt": prompt_text,
        "max_tokens": 1,
        "temperature": 0.0,
        "echo": true,
        "logprobs": 1,
        "report_interventions": true,
    }))
    .unwrap();

    let raw_ids_clone = expected_raw_ids.clone();
    let handler = completions_with_policy(
        st_echo,
        Ok(Json(req_echo)),
        Ok(CompletionsThinkPrefixPolicy::AutoPrepend),
    );
    let scheduler = async move {
        let InferenceRequest::Blocking {
            prompt_tokens,
            collect_prompt_logprobs,
            prompt_top_logprobs,
            top_logprobs,
            response_tx,
            ..
        } = rx_echo.recv().await.unwrap()
        else {
            panic!("expected blocking request");
        };
        assert_eq!(
            prompt_tokens, raw_ids_clone,
            "echo=true must bypass <think></think> injection even under AutoPrepend"
        );
        assert!(collect_prompt_logprobs);
        assert_eq!(prompt_top_logprobs, 1);
        assert_eq!(top_logprobs, Some(1));

        let prompt_lps = vec![
            None,
            Some(PromptTokenLogprob {
                token_id: raw_ids_clone[1],
                logprob: -1.25,
                rank: 2,
                top_logprobs: Box::new([(2, -0.45)]),
            }),
            Some(PromptTokenLogprob {
                token_id: raw_ids_clone[2],
                logprob: -2.50,
                rank: 3,
                top_logprobs: Box::new([(1, -0.30)]),
            }),
        ];
        let gen_lp = crate::api::TokenLogprobs {
            token_id: 2,
            logprob: -0.5,
            top: vec![(2, -0.5)],
        };
        assert!(
            response_tx
                .send(Ok(InferenceResponse {
                    output_tokens: vec![2],
                    thinking_output_boundary: None,
                    finish_reason: "length".into(),
                    time_to_first_token_ms: 2.0,
                    decode_time_ms: 0.0,
                    logprobs: vec![gen_lp],
                    prompt_logprobs: prompt_lps,
                    reasoning_tokens: 0,
                    cached_prompt_tokens: 0,
                    think_nudges: 0,
                    stop_cause: None,
                }))
                .is_ok()
        );
    };

    let (resp_echo, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(handler, scheduler)
    })
    .await
    .unwrap();
    assert_eq!(resp_echo.status(), StatusCode::OK);
    let body_echo = axum::body::to_bytes(resp_echo.into_body(), 16384)
        .await
        .unwrap();
    let val_echo: Value = serde_json::from_slice(&body_echo).unwrap();

    // Verify exact `fidelity.py::_extract_echo_logprobs` invariants:
    let p_count = val_echo["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    let c_count = val_echo["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(p_count, 3);
    assert_eq!(c_count, 1);
    assert_eq!(
        val_echo["choices"][0]["text"],
        format!("{prompt_text}answer")
    );
    assert_eq!(val_echo["interventions"]["events"], json!([]));

    let token_lps = val_echo["choices"][0]["logprobs"]["token_logprobs"]
        .as_array()
        .expect("choices[0].logprobs.token_logprobs must be a JSON array");
    assert_eq!(token_lps.len(), p_count + c_count);
    assert!(token_lps[0].is_null(), "index 0 must be null");
    assert_eq!(token_lps[1].as_f64(), Some(-1.25));
    assert_eq!(token_lps[2].as_f64(), Some(-2.50));
    assert_eq!(token_lps[3].as_f64(), Some(-0.5));
    for item in &token_lps[1..] {
        let v = item.as_f64().expect("finite float logprob");
        assert!(v.is_finite() && v <= 0.0);
    }

    // Now test `prompt_logprobs: 0` fallback shape (`fidelity.py::_extract_prompt_logprobs`):
    let (st_plp, mut rx_plp) = whitespace_thinking_state();
    let req_plp: CompletionRequest = serde_json::from_value(json!({
        "model": "completion-fixture",
        "prompt": prompt_text,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 0,
    }))
    .unwrap();
    let raw_ids_clone2 = expected_raw_ids.clone();
    let handler_plp = completions_with_policy(
        st_plp,
        Ok(Json(req_plp)),
        Ok(CompletionsThinkPrefixPolicy::AutoPrepend),
    );
    let scheduler_plp = async move {
        let InferenceRequest::Blocking {
            prompt_tokens,
            collect_prompt_logprobs,
            prompt_top_logprobs,
            response_tx,
            ..
        } = rx_plp.recv().await.unwrap()
        else {
            panic!("expected blocking request");
        };
        assert_eq!(prompt_tokens, raw_ids_clone2);
        assert!(collect_prompt_logprobs);
        assert_eq!(prompt_top_logprobs, 0);
        let prompt_lps = vec![
            None,
            Some(PromptTokenLogprob {
                token_id: raw_ids_clone2[1],
                logprob: -0.75,
                rank: 1,
                top_logprobs: Box::new([]),
            }),
            Some(PromptTokenLogprob {
                token_id: raw_ids_clone2[2],
                logprob: -1.50,
                rank: 2,
                top_logprobs: Box::new([]),
            }),
        ];
        assert!(
            response_tx
                .send(Ok(InferenceResponse {
                    output_tokens: vec![2],
                    thinking_output_boundary: None,
                    finish_reason: "length".into(),
                    time_to_first_token_ms: 1.5,
                    decode_time_ms: 0.0,
                    logprobs: vec![],
                    prompt_logprobs: prompt_lps,
                    reasoning_tokens: 0,
                    cached_prompt_tokens: 0,
                    think_nudges: 0,
                    stop_cause: None,
                }))
                .is_ok()
        );
    };
    let (resp_plp, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(handler_plp, scheduler_plp)
    })
    .await
    .unwrap();
    assert_eq!(resp_plp.status(), StatusCode::OK);
    let body_plp = axum::body::to_bytes(resp_plp.into_body(), 16384)
        .await
        .unwrap();
    let val_plp: Value = serde_json::from_slice(&body_plp).unwrap();

    let raw_plp = val_plp["choices"][0]["prompt_logprobs"]
        .as_array()
        .expect("choices[0].prompt_logprobs must be a JSON array");
    assert_eq!(raw_plp.len(), 3);
    assert!(raw_plp[0].is_null());
    for (pos, expected_lp) in [(1usize, -0.75f64), (2usize, -1.50f64)] {
        let obj = raw_plp[pos].as_object().expect("dict entry");
        // Critical `fidelity.py:86-92` contract: `len(row) == 1` at `prompt_logprobs == 0`!
        assert_eq!(obj.len(), 1);
        let (_, entry) = obj.iter().next().unwrap();
        assert_eq!(entry["logprob"].as_f64(), Some(expected_lp));
    }
}

#[tokio::test]
async fn rigmark_streaming_cache_salt_and_include_usage_wire_contract() {
    use spark_runtime::prefix_cache::{PrefixCache, hash_cache_salt, with_cache_salt};
    use spark_runtime::radix_tree::RadixTree;

    // 1. Verify RadixTree + session_hash isolation across (tokens, salt-A) vs (tokens, salt-B):
    let tree = RadixTree::new();
    let bs = 4usize;
    let prompt_ids: Vec<u32> = vec![1, 2, 1, 2, 1, 2, 1, 2];
    let salt_a = "rigmark-salt-A";
    let salt_b = "rigmark-salt-B";
    let salt_a_hash = hash_cache_salt(Some(salt_a));
    let salt_b_hash = hash_cache_salt(Some(salt_b));
    let sess_a = crate::session_manager::compute_session_hash_with_salt(&prompt_ids, Some(salt_a));
    let sess_b = crate::session_manager::compute_session_hash_with_salt(&prompt_ids, Some(salt_b));
    assert_ne!(salt_a_hash, salt_b_hash);
    assert_ne!(sess_a, sess_b);

    // Pre-populate unsalted cache with the EXACT SAME tokens -> salted cold call MUST still miss!
    let _ = tree.insert_with_snapshot(&prompt_ids, &[10, 11], &[], bs, 1, 0x99, 0);
    tree.release(&prompt_ids, bs);

    // Cold under salt-A -> miss (cached_tokens == 0), then insert
    let cold_a = with_cache_salt(salt_a_hash, || {
        let m = tree.lookup_paired(&prompt_ids, bs, sess_a);
        assert_eq!(m.matched_tokens, 0);
        let _ = tree.insert_with_snapshot(&prompt_ids, &[20, 21], &[], bs, 2, sess_a, 0);
        tree.release(&prompt_ids, bs);
        m.matched_tokens
    });
    assert_eq!(cold_a, 0);

    // Warm under salt-A -> hit (cached_tokens == 8 > 0)
    let warm_a = with_cache_salt(salt_a_hash, || {
        let m = tree.lookup_paired(&prompt_ids, bs, sess_a);
        let matched = m.matched_tokens;
        tree.release_matched(&prompt_ids, bs, matched);
        matched
    });
    assert_eq!(warm_a, 8);

    // Cold under salt-B on IDENTICAL tokens -> miss (cached_tokens == 0)!
    let cold_b = with_cache_salt(salt_b_hash, || {
        tree.lookup_paired(&prompt_ids, bs, sess_b).matched_tokens
    });
    assert_eq!(cold_b, 0);

    // 2. Verify `/v1/completions` SSE framing with `stream_options: {"include_usage": true}` + `cache_salt`:
    let (st, mut rx) = state();
    let req: CompletionRequest = serde_json::from_value(json!({
        "model": "completion-fixture",
        "prompt": [1, 2, 1, 2],
        "add_special_tokens": false,
        "max_tokens": 2,
        "ignore_eos": true,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "cache_salt": salt_a,
    }))
    .unwrap();
    let response = completions(CurrentModel(st), None, Ok(Json(req))).await;
    assert_eq!(response.status(), StatusCode::OK);

    let InferenceRequest::Streaming {
        prompt_tokens,
        session_hash,
        cache_salt,
        token_tx,
        ..
    } = rx.recv().await.unwrap()
    else {
        panic!("expected streaming request");
    };
    assert_eq!(prompt_tokens, vec![1, 2, 1, 2]);
    assert_eq!(cache_salt, salt_a_hash);
    assert_eq!(
        session_hash,
        crate::session_manager::compute_session_hash_with_salt(&[1, 2, 1, 2], Some(salt_a))
    );

    assert!(token_tx.send(StreamEvent::Token(2)).await.is_ok());
    assert!(
        token_tx
            .send(StreamEvent::Done {
                finish_reason: "length".into(),
                prompt_tokens: 4,
                completion_token_ids: vec![2],
                completion_tokens: 1,
                time_to_first_token_ms: 0.8,
                decode_time_ms: 0.0,
                reasoning_tokens: 0,
                cached_prompt_tokens: 4,
                think_nudges: 0,
                stop_cause: None,
            })
            .await
            .is_ok()
    );
    drop(token_tx);

    let bytes = axum::body::to_bytes(response.into_body(), 16384)
        .await
        .unwrap();
    let sse_text = std::str::from_utf8(&bytes).unwrap();
    let mut saw_done_sentinel = false;
    let mut finish_reason: Option<String> = None;
    let mut parsed_prompt_tokens: Option<u64> = None;
    let mut parsed_cached_tokens: Option<u64> = None;
    let mut saw_empty_choices_usage_chunk = false;

    for line in sse_text.lines() {
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            saw_done_sentinel = true;
            break;
        }
        let chunk: Value = serde_json::from_str(payload).unwrap();
        let choices = chunk["choices"].as_array().unwrap();
        if let Some(first_choice) = choices.first()
            && let Some(fr) = first_choice["finish_reason"].as_str()
        {
            finish_reason = Some(fr.to_string());
        }
        if let Some(usage) = chunk.get("usage").and_then(Value::as_object) {
            if choices.is_empty() {
                saw_empty_choices_usage_chunk = true;
            }
            parsed_prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_u64);
            parsed_cached_tokens = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64);
        }
    }

    assert!(saw_done_sentinel);
    assert!(saw_empty_choices_usage_chunk);
    assert_eq!(finish_reason.as_deref(), Some("length"));
    assert_eq!(parsed_prompt_tokens, Some(4));
    assert_eq!(parsed_cached_tokens, Some(4));
}

#[tokio::test]
async fn empty_text_prompt_is_rejected_with_bad_request_before_scheduler() {
    for (stream, extra) in [
        (false, json!({"echo": true})),
        (false, json!({"add_special_tokens": false})),
        (true, json!({"add_special_tokens": false})),
    ] {
        let (st, mut rx) = state();
        let mut body = json!({
            "prompt": "",
            "max_tokens": 4,
            "stream": stream,
        });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let req: CompletionRequest = serde_json::from_value(body).unwrap();
        let resp = completions(CurrentModel(st), None, Ok(Json(req))).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "empty tokenized prompt must return 400 (stream={stream})"
        );
        assert!(
            rx.try_recv().is_err(),
            "empty tokenized prompt must never reach scheduler"
        );
    }
}

#[tokio::test]
async fn completions_settles_tpm_reservations_on_blocking_streaming_and_disconnect() {
    use crate::rate_limiter::{RateLimitConfig, RateLimiter, RequestContext};

    fn state_with_limiter(
        limiter: Arc<RateLimiter>,
    ) -> (Arc<AppState>, mpsc::Receiver<InferenceRequest>) {
        let (base_arc, _) = state();
        let Ok(mut base) = Arc::try_unwrap(base_arc) else {
            panic!("unique test AppState");
        };
        let (request_tx, request_rx) = mpsc::channel(4);
        base.request_tx = request_tx;
        base.rate_limiter = limiter;
        (Arc::new(base), request_rx)
    }

    // 1. Blocking completion settles actual usage (1 prompt + 2 output = 3), refunding 997.
    let lim = RateLimiter::with_config(RateLimitConfig {
        rpm: 0,
        tpm: 1_000,
        burst_rpm: 0,
        burst_tpm: 1_000,
    });
    let d = lim.admit("k", 1_000);
    assert!(d.allowed);
    let rctx = RequestContext::new("k".to_string(), d.reserved_tokens);
    let (st, mut rx) = state_with_limiter(Arc::clone(&lim));
    let handler = completions(
        CurrentModel(st),
        Some(axum::extract::Extension(rctx)),
        Ok(Json(request(false, false))),
    );
    let scheduler = async move {
        let InferenceRequest::Blocking { response_tx, .. } = rx.recv().await.unwrap() else {
            panic!("expected blocking request");
        };
        let _ = response_tx.send(Ok(InferenceResponse {
            output_tokens: vec![2, 3],
            thinking_output_boundary: None,
            finish_reason: "stop".into(),
            time_to_first_token_ms: 1.0,
            decode_time_ms: 1.0,
            logprobs: vec![],
            prompt_logprobs: vec![],
            reasoning_tokens: 0,
            cached_prompt_tokens: 0,
            think_nudges: 0,
            stop_cause: None,
        }));
    };
    let (resp, ()) = tokio::join!(handler, scheduler);
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(
        lim.admit("k", 990).allowed,
        "blocking /v1/completions must refund unused TPM tokens"
    );

    // 2. Streaming mid-stream disconnect settles unused tokens via CompletionCancelGuard::drop.
    let lim2 = RateLimiter::with_config(RateLimitConfig {
        rpm: 0,
        tpm: 1_000,
        burst_rpm: 0,
        burst_tpm: 1_000,
    });
    let d2 = lim2.admit("k2", 1_000);
    assert!(d2.allowed);
    let rctx2 = RequestContext::new("k2".to_string(), d2.reserved_tokens);
    let (st2, mut rx2) = state_with_limiter(Arc::clone(&lim2));
    let resp2 = completions(
        CurrentModel(st2),
        Some(axum::extract::Extension(rctx2)),
        Ok(Json(request(false, true))),
    )
    .await;
    assert_eq!(resp2.status(), StatusCode::OK);
    let InferenceRequest::Streaming { cancel_flag, .. } = rx2.recv().await.unwrap() else {
        panic!("expected streaming request");
    };
    // Drop SSE response mid-stream before Done.
    drop(resp2);
    assert!(cancel_flag.load(Ordering::Acquire));
    assert!(
        lim2.admit("k2", 990).allowed,
        "mid-stream /v1/completions disconnect must refund unused TPM tokens"
    );
}
