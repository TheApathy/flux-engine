// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::routing::post;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::handlers::{
    SharedRubricPrefix, decisions_handler, execute_systemone_with_state,
    execute_validated_decisions, render_question_prompt_tokens, render_rubric_prompt_tokens,
    systemone_handler,
};
use super::scoring::{
    NOUL_FALSE_CODE, NOUL_TRUE_CODE, build_rubric_messages, build_rubric_prompt,
    candidate_surface_token_ids, choice_code, extract_step_logprob_map, group_logprob, log_sum_exp,
    normalized_shannon_confidence, recommended_top_logprobs, renormalize_logprobs,
    score_choice_from_logprobs, score_code, score_levels_from_logprobs, score_noul_from_logprobs,
    score_question_step, shannon_entropy_nats,
};
use super::types::{ChoiceOption, DecisionAnswer, DecisionResponse, ValidatedDecisionRequest};
use crate::AppState;
use crate::api::inference_types::{InferenceRequest, InferenceResponse, TokenLogprobs};
use crate::main_modules::model_host::ModelHost;
use crate::tokenizer::ChatTokenizer;

fn fixture_tokenizer() -> ChatTokenizer {
    use tokenizers::Tokenizer;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

    let vocab_tokens = [
        "<unk>",
        "A",
        "B",
        "C",
        "D",
        "Yes",
        "No",
        "yes",
        "no",
        "true",
        "false",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "praise",
        "complaint",
        "question",
        "system:",
        "user:",
        "assistant:",
    ];
    let vocab = vocab_tokens
        .into_iter()
        .enumerate()
        .map(|(idx, tok)| (tok.to_string(), idx as u32))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_string())
        .build()
        .expect("build fixture wordlevel model");
    let mut tok = Tokenizer::new(wl);
    tok.with_pre_tokenizer(Some(WhitespaceSplit));

    let dir = tempfile::tempdir().expect("create fixture tempdir");
    tok.save(dir.path().join("tokenizer.json"), false)
        .expect("save fixture tokenizer.json");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: "}"#,
    )
    .expect("save fixture tokenizer_config.json");

    ChatTokenizer::from_model_dir(dir.path(), 0, false, "decisions-fixture", None)
        .expect("load fixture ChatTokenizer")
}

fn fixture_app_state(
    max_seq_len: usize,
) -> (
    Arc<AppState>,
    mpsc::Receiver<InferenceRequest>,
    ChatTokenizer,
) {
    let tokenizer = fixture_tokenizer();
    let tok_clone = fixture_tokenizer();
    let (request_tx, request_rx) = mpsc::channel(16);
    let state = Arc::new(AppState {
        tokenizer,
        model_name: "qwen3.8-decisions-fixture".to_string(),
        max_seq_len,
        max_batch_size: 4,
        serving: Value::Null,
        yarn_context: false,
        request_tx,
        vision_config: None,
        dsv41: false,
        muse_glimmer: false,
        dsv41_vision: None,
        default_temperature: 0.7,
        default_top_k: 20,
        default_top_p: 0.95,
        default_top_n_sigma: 0.0,
        default_min_p: 0.0,
        tool_call_parser: None,
        reasoning_parser: None,
        think_end_token_id: None,
        think_start_token_id: None,
        tool_max_tokens: 256,
        default_max_tokens: None,
        sampling_presets: Default::default(),
        tool_call_start_token_id: None,
        auto_compact_threshold: None,
        model_ready: Arc::new(AtomicBool::new(true)),
        request_timeout: 30,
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
    });
    (state, request_rx, tok_clone)
}

async fn response_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .expect("read response body bytes");
    let parsed: Value = serde_json::from_slice(&bytes).expect("parse response JSON");
    (status, parsed)
}

async fn send_handler_post(
    host: &Arc<ModelHost>,
    path: &str,
    payload: &[u8],
) -> (StatusCode, Value) {
    let bytes = Bytes::copy_from_slice(payload);
    let resp = match path {
        "/v1/decisions" | "/decisions" => {
            decisions_handler(State(Arc::clone(host)), None, HeaderMap::new(), bytes).await
        }
        "/v1/systemone" | "/systemone" => {
            systemone_handler(State(Arc::clone(host)), None, HeaderMap::new(), bytes).await
        }
        other => panic!("unexpected test path {other}"),
    };
    response_json(resp).await
}

#[test]
fn validation_rejects_invalid_state_and_questions_with_exact_openai_error_params() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    rt.block_on(async {
        let host = Arc::new(ModelHost::empty());
        let _app: Router<()> = Router::new()
            .route("/v1/decisions", post(decisions_handler))
            .route("/v1/systemone", post(systemone_handler))
            .route("/decisions", post(decisions_handler))
            .route("/systemone", post(systemone_handler))
            .with_state(Arc::clone(&host));

        // 1. Malformed JSON -> 400 with param: null, code: null
        let (status, err_json) = send_handler_post(&host, "/v1/decisions", b"{not-json").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(err_json["error"]["type"], "invalid_request_error");
        assert_eq!(err_json["error"]["param"], Value::Null);
        assert_eq!(err_json["error"]["code"], Value::Null);

        // 2. Empty / whitespace state -> 400 with param: "state"
        for bad_state in [json!(""), json!("   \t\n "), Value::Null, json!(42)] {
            let body = serde_json::to_vec(&json!({
                "state": bad_state,
                "questions": {
                    "q1": { "type": "noul", "instructions": "Is this valid?" }
                }
            }))
            .expect("serialize bad state payload");
            let (status, err_json) = send_handler_post(&host, "/v1/systemone", &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "bad_state={bad_state:?}");
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["param"], "state");
            assert_eq!(err_json["error"]["code"], Value::Null);
        }

        // 3. Empty or non-object questions -> 400 with param: "questions"
        for bad_questions in [json!({}), json!([]), json!("none")] {
            let body = serde_json::to_vec(&json!({
                "state": "Customer message",
                "questions": bad_questions,
            }))
            .expect("serialize bad questions payload");
            let (status, err_json) = send_handler_post(&host, "/decisions", &body).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "bad_questions={bad_questions:?}"
            );
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["param"], "questions");
            assert_eq!(err_json["error"]["code"], Value::Null);
        }

        // 4. Choice with 0 keys, empty key, or 256 keys -> 400 with param: "questions.topic"
        let mut too_many_choices = serde_json::Map::new();
        for idx in 0..256 {
            too_many_choices.insert(format!("opt_{idx}"), Value::Null);
        }
        for bad_choice_criteria in [
            json!({}),
            json!({ "": "empty key" }),
            json!({ "   ": null }),
            json!({ "praise": 123 }),
            Value::Object(too_many_choices),
        ] {
            let body = serde_json::to_vec(&json!({
                "state": "Great service today!",
                "questions": {
                    "topic": {
                        "type": "choice",
                        "instructions": "Classify topic",
                        "criteria": bad_choice_criteria,
                    }
                }
            }))
            .expect("serialize invalid choice payload");
            let (status, err_json) = send_handler_post(&host, "/v1/decisions", &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["param"], "questions.topic");
            assert_eq!(err_json["error"]["code"], Value::Null);
        }

        // 5. Score with <2 levels, >10 levels, empty level, or duplicate levels -> param: "questions.satisfaction"
        let eleven_levels: Vec<String> = (0..11).map(|i| format!("level_{i}")).collect();
        for bad_score_criteria in [
            json!(["OnlyOne"]),
            json!(eleven_levels),
            json!(["Unhappy", "Unhappy"]),
            json!(["Unhappy", " Unhappy "]),
            json!(["Unhappy", ""]),
            json!(["Unhappy", 5]),
        ] {
            let body = serde_json::to_vec(&json!({
                "state": "Great service today!",
                "questions": {
                    "satisfaction": {
                        "type": "score",
                        "instructions": "Rate satisfaction",
                        "criteria": bad_score_criteria,
                    }
                }
            }))
            .expect("serialize invalid score payload");
            let (status, err_json) = send_handler_post(&host, "/systemone", &body).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "bad_score={bad_score_criteria:?}"
            );
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["param"], "questions.satisfaction");
            assert_eq!(err_json["error"]["code"], Value::Null);
        }

        // 6. Noul with disallowed criteria keys -> param: "questions.recommend"
        for bad_noul_criteria in [
            json!({ "yes": "positive", "no": "negative" }),
            json!({ "true": "positive", "maybe": "uncertain" }),
            json!(["false", "true"]),
            json!({ "false": 0 }),
        ] {
            let body = serde_json::to_vec(&json!({
                "state": "Would definitely buy again.",
                "questions": {
                    "recommend": {
                        "type": "noul",
                        "instructions": "Would customer recommend?",
                        "criteria": bad_noul_criteria,
                    }
                }
            }))
            .expect("serialize invalid noul payload");
            let (status, err_json) = send_handler_post(&host, "/v1/decisions", &body).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "bad_noul={bad_noul_criteria:?}"
            );
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["param"], "questions.recommend");
            assert_eq!(err_json["error"]["code"], Value::Null);
        }
    });
}

#[test]
fn validation_accepts_boundary_cardinalities_for_choice_score_and_noul() {
    let mut max_choices = serde_json::Map::new();
    for idx in 0..255 {
        max_choices.insert(format!("option_{idx}"), Value::Null);
    }
    let ten_levels: Vec<String> = (0..10).map(|i| format!("L{i}")).collect();

    let valid_payload = json!({
        "model": "qwen3.8",
        "state": "Boundary cardinality check",
        "questions": {
            "single_choice": {
                "type": "choice",
                "instructions": "Only one option",
                "criteria": { "only": "Sole choice" }
            },
            "max_choice": {
                "type": "choice",
                "instructions": "255 options",
                "criteria": Value::Object(max_choices)
            },
            "bare_noul": {
                "type": "noul",
                "instructions": "No criteria map"
            },
            "full_noul": {
                "type": "noul",
                "instructions": "Explicit false/true criteria",
                "criteria": { "false": "Absent", "true": "Present" }
            },
            "min_score": {
                "type": "score",
                "instructions": "Binary levels",
                "criteria": ["Low", "High"]
            },
            "max_score": {
                "type": "score",
                "instructions": "Ten levels",
                "criteria": ten_levels
            }
        }
    });

    let req = ValidatedDecisionRequest::from_value(&valid_payload)
        .expect("boundary cardinalities must validate");
    assert_eq!(req.questions.len(), 6);
    assert_eq!(recommended_top_logprobs(&req.questions[0].question), 20);
    assert_eq!(recommended_top_logprobs(&req.questions[1].question), 255);
}

#[test]
fn logprob_renormalization_is_shift_invariant_and_numerically_stable() {
    let base = [-0.4, -1.7, -3.2, -6.5];
    let p_base = renormalize_logprobs(&base);
    let sum_base: f64 = p_base.iter().sum();
    assert!(
        (sum_base - 1.0).abs() < 1e-12,
        "probabilities must sum to 1, got {sum_base}"
    );

    for shift in [-5_000.0, -42.5, 0.0, 42.5, 5_000.0] {
        let shifted: Vec<f64> = base.iter().map(|&x| x + shift).collect();
        let p_shifted = renormalize_logprobs(&shifted);
        for (a, b) in p_base.iter().zip(&p_shifted) {
            assert!(
                (a - b).abs() < 1e-12,
                "shift invariance violated for shift={shift}: {a} vs {b}"
            );
        }
    }

    // Extreme magnitudes should not underflow to NaN.
    let extreme = renormalize_logprobs(&[-100_000.0, -99_998.0]);
    let expected_p1 = 1.0 / (1.0 + (-2.0f64).exp());
    assert!((extreme[1] - expected_p1).abs() < 1e-12);
    assert!((extreme[0] + extreme[1] - 1.0).abs() < 1e-12);

    // Non-finite fallback produces uniform distribution.
    let uniform = renormalize_logprobs(&[f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]);
    for p in uniform {
        assert!((p - (1.0 / 3.0)).abs() < 1e-12);
    }

    assert_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);
}

#[test]
fn shannon_entropy_confidence_satisfies_exact_boundary_and_monotonicity_laws() {
    // K == 1 -> confidence == 1.0.
    assert_eq!(normalized_shannon_confidence(&[1.0]), 1.0);

    // One-hot -> H(p) == 0 -> confidence == 1.0.
    assert!((normalized_shannon_confidence(&[1.0, 0.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);

    // Uniform -> H(p) == ln(K) -> confidence == 0.0.
    let uniform_4 = [0.25, 0.25, 0.25, 0.25];
    assert!((shannon_entropy_nats(&uniform_4) - 4.0f64.ln()).abs() < 1e-12);
    assert!(normalized_shannon_confidence(&uniform_4).abs() < 1e-12);

    // Analytical check on [0.8, 0.2].
    let p_bin = [0.8, 0.2];
    let expected_h = -(0.8 * 0.8f64.ln() + 0.2 * 0.2f64.ln());
    let expected_conf = 1.0 - expected_h / 2.0f64.ln();
    assert!((normalized_shannon_confidence(&p_bin) - expected_conf).abs() < 1e-12);

    // Sharper distributions yield strictly greater confidence.
    let c_flat = normalized_shannon_confidence(&[0.5, 0.3, 0.2]);
    let c_mid = normalized_shannon_confidence(&[0.75, 0.15, 0.10]);
    let c_sharp = normalized_shannon_confidence(&[0.96, 0.03, 0.01]);
    assert!(
        0.0 < c_flat && c_flat < c_mid && c_mid < c_sharp && c_sharp < 1.0,
        "monotonicity failed: {c_flat}, {c_mid}, {c_sharp}"
    );
}

#[test]
fn choice_noul_and_score_math_match_exact_calibrated_formulas() {
    // 1. K == 1 choice: confidence must be 1.0.
    let single_opt = vec![ChoiceOption {
        key: "only".to_string(),
        criteria: None,
    }];
    match score_choice_from_logprobs(&single_opt, &[-2.3]) {
        DecisionAnswer::Choice {
            choice,
            probabilities,
            confidence,
        } => {
            assert_eq!(choice, "only");
            assert_eq!(probabilities["only"], 1.0);
            assert_eq!(confidence, 1.0);
        }
        other => panic!("expected Choice, got {other:?}"),
    }

    // 2. Multi-option choice: argmax + renormalized probs + 1 - H(p)/ln(K).
    let opts = vec![
        ChoiceOption {
            key: "praise".to_string(),
            criteria: Some("Positive feedback".to_string()),
        },
        ChoiceOption {
            key: "complaint".to_string(),
            criteria: None,
        },
    ];
    match score_choice_from_logprobs(&opts, &[2.0f64.ln(), 0.5f64.ln()]) {
        DecisionAnswer::Choice {
            choice,
            probabilities,
            confidence,
        } => {
            assert_eq!(choice, "praise");
            assert!((probabilities["praise"] - 0.8).abs() < 1e-12);
            assert!((probabilities["complaint"] - 0.2).abs() < 1e-12);
            let expected_c = normalized_shannon_confidence(&[0.8, 0.2]);
            assert!((confidence - expected_c).abs() < 1e-12);
        }
        other => panic!("expected Choice, got {other:?}"),
    }

    // 3. Noul: P(true) + antisymmetry under swapping false/true logprobs.
    let noul_pos = score_noul_from_logprobs(-2.0, 0.0);
    let noul_neg = score_noul_from_logprobs(0.0, -2.0);
    match (noul_pos, noul_neg) {
        (DecisionAnswer::Noul { noul: p_t }, DecisionAnswer::Noul { noul: p_f }) => {
            let expected = 1.0 / (1.0 + (-2.0f64).exp());
            assert!((p_t - expected).abs() < 1e-12);
            assert!((p_t + p_f - 1.0).abs() < 1e-12);
        }
        other => panic!("expected Noul pair, got {other:?}"),
    }

    // 4. Score: expected index sum_{i=0..K-1} i * p_i + legend + stringified indices.
    let levels = vec![
        "Unhappy".to_string(),
        "Neutral".to_string(),
        "Happy".to_string(),
        "Delighted".to_string(),
    ];
    let raw_probs = [0.10f64, 0.20, 0.30, 0.40];
    let lps: Vec<f64> = raw_probs.iter().map(|p| p.ln()).collect();
    match score_levels_from_logprobs(&levels, &lps) {
        DecisionAnswer::Score {
            score,
            probabilities,
            confidence,
            legend,
        } => {
            let expected_score = 0.0 * 0.10 + 1.0 * 0.20 + 2.0 * 0.30 + 3.0 * 0.40;
            assert!((score - expected_score).abs() < 1e-12);
            for (i, &p) in raw_probs.iter().enumerate() {
                let k = i.to_string();
                assert!((probabilities[&k] - p).abs() < 1e-12);
                assert_eq!(legend[&k], levels[i]);
            }
            let expected_conf = normalized_shannon_confidence(&raw_probs);
            assert!((confidence - expected_conf).abs() < 1e-12);
        }
        other => panic!("expected Score, got {other:?}"),
    }
}

#[test]
fn rubric_prompt_construction_preserves_state_prefix_and_deterministic_codes() {
    let payload = json!({
        "state": "Order #9941 arrived two days early and works flawlessly.",
        "questions": {
            "topic": {
                "type": "choice",
                "instructions": "Classify customer message topic",
                "criteria": { "praise": "Compliments product or delivery", "complaint": null }
            },
            "recommend": {
                "type": "noul",
                "instructions": "Is the customer likely to recommend us?",
                "criteria": { "false": "Dissatisfied", "true": "Explicitly pleased" }
            },
            "satisfaction": {
                "type": "score",
                "instructions": "Rate overall customer satisfaction",
                "criteria": ["Unhappy", "Neutral", "Happy", "Delighted"]
            }
        }
    });
    let req = ValidatedDecisionRequest::from_value(&payload).expect("valid rubric request");
    let expected_prefix =
        "<state>\nOrder #9941 arrived two days early and works flawlessly.\n</state>\n\n";

    for named in &req.questions {
        let prompt = build_rubric_prompt(&req.state, named);
        assert!(
            prompt.starts_with(expected_prefix),
            "rubric prompt for {} must begin with prefix-cacheable <state> block: {prompt}",
            named.name
        );
        let msgs = build_rubric_messages(&req.state, named);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
    }

    let by_name: std::collections::BTreeMap<&str, _> = req
        .questions
        .iter()
        .map(|q| (q.name.as_str(), build_rubric_prompt(&req.state, q)))
        .collect();

    assert!(by_name["topic"].contains("A: praise - Compliments product or delivery"));
    assert!(by_name["topic"].contains("B: complaint\n"));
    assert!(by_name["recommend"].contains(&format!("{NOUL_FALSE_CODE} (false): Dissatisfied")));
    assert!(by_name["recommend"].contains(&format!("{NOUL_TRUE_CODE} (true): Explicitly pleased")));
    assert!(by_name["satisfaction"].contains("0: Unhappy\n1: Neutral\n2: Happy\n3: Delighted"));
    assert!(by_name["satisfaction"].contains("(0-3)"));

    // >26 choice options switch cleanly to integer codes 0..N-1.
    assert_eq!(choice_code(0, 26), "A");
    assert_eq!(choice_code(25, 26), "Z");
    assert_eq!(choice_code(0, 27), "0");
    assert_eq!(choice_code(254, 255), "254");
}

#[test]
fn end_to_end_zero_decode_execution_submits_max_tokens_one_and_reports_zero_output_tokens() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    rt.block_on(async {
        let (state, mut request_rx, tok) = fixture_app_state(4096);
        let id_a = tok.encode("A").expect("encode A")[0];
        let id_b = tok.encode("B").expect("encode B")[0];
        let id_yes = tok.encode("Yes").expect("encode Yes")[0];
        let id_no = tok.encode("No").expect("encode No")[0];
        let id_0 = tok.encode("0").expect("encode 0")[0];
        let id_1 = tok.encode("1").expect("encode 1")[0];
        let id_2 = tok.encode("2").expect("encode 2")[0];
        let id_3 = tok.encode("3").expect("encode 3")[0];

        // Spawn mock scheduler asserting single-pass zero-decode parameters.
        let scheduler_task = tokio::spawn(async move {
            let mut step_idx = 0usize;
            let mut observed_prompt_sum = 0usize;
            while let Some(req) = request_rx.recv().await {
                match req {
                    InferenceRequest::Blocking {
                        prompt_tokens,
                        max_tokens,
                        temperature,
                        enable_thinking,
                        thinking_budget,
                        disable_mtp,
                        suppress_tool_call,
                        top_logprobs,
                        response_tx,
                        ..
                    } => {
                        assert_eq!(max_tokens, 1, "must request single prefill step");
                        assert_eq!(temperature, 0.0, "must use greedy temperature 0.0");
                        assert!(!enable_thinking, "thinking must be disabled");
                        assert_eq!(thinking_budget, Some(0), "thinking budget must be 0");
                        assert!(disable_mtp, "MTP must be disabled for single-step rubric");
                        assert!(suppress_tool_call, "tool calls must be suppressed");
                        assert_eq!(top_logprobs, Some(20), "top_logprobs must be 20");
                        observed_prompt_sum += prompt_tokens.len();

                        // Note: serde_json::Map orders keys alphabetically unless preserve_order:
                        // questions order is "recommend" (noul), "satisfaction" (score), "topic" (choice)
                        // or insertion order if preserve_order is active — populate disjoint tokens for all!
                        let lp = TokenLogprobs {
                            token_id: id_a,
                            logprob: -0.15,
                            top: vec![
                                (id_a, -0.15),
                                (id_b, -2.15),
                                (id_yes, -0.10),
                                (id_no, -3.10),
                                (id_3, -0.25),
                                (id_2, -1.55),
                                (id_1, -3.50),
                                (id_0, -5.00),
                            ],
                        };
                        step_idx += 1;
                        assert!(
                            response_tx
                                .send(Ok(InferenceResponse {
                                    output_tokens: vec![id_a],
                                    thinking_output_boundary: None,
                                    finish_reason: "length".to_string(),
                                    time_to_first_token_ms: 1.2,
                                    decode_time_ms: 0.0,
                                    logprobs: vec![lp],
                                    prompt_logprobs: vec![],
                                    reasoning_tokens: 0,
                                    cached_prompt_tokens: 0,
                                    think_nudges: 0,
                                    stop_cause: None,
                                }))
                                .is_ok(),
                            "deliver mock scheduler response"
                        );
                        if step_idx == 3 {
                            break;
                        }
                    }
                    InferenceRequest::Streaming { .. } => {
                        panic!("decisions endpoint must never use streaming decode");
                    }
                }
            }
            observed_prompt_sum
        });

        let body = serde_json::to_vec(&json!({
            "state": "The new GB10 release cut our latency in half!",
            "questions": {
                "topic": {
                    "type": "choice",
                    "instructions": "Classify customer sentiment topic",
                    "criteria": { "praise": "Positive experience", "complaint": null }
                },
                "recommend": {
                    "type": "noul",
                    "instructions": "Would customer recommend Flux?",
                    "criteria": { "false": "Unlikely", "true": "Likely" }
                },
                "satisfaction": {
                    "type": "score",
                    "instructions": "Rate satisfaction",
                    "criteria": ["Unhappy", "Neutral", "Happy", "Delighted"]
                }
            }
        }))
        .expect("serialize end-to-end request");

        let resp = execute_systemone_with_state(&state, &body).await;
        let expected_input_tokens = scheduler_task.await.expect("join mock scheduler");
        let (status, val) = response_json(resp).await;
        assert_eq!(status, StatusCode::OK, "unexpected response: {val}");

        let parsed: DecisionResponse =
            serde_json::from_value(val).expect("deserialize DecisionResponse");
        assert_eq!(parsed.model, "qwen3.8-decisions-fixture");
        assert_eq!(parsed.usage.input_tokens, expected_input_tokens);
        assert!(parsed.usage.input_tokens > 0);
        assert_eq!(parsed.usage.output_tokens, 0);
        assert_eq!(parsed.answers, parsed.decisions);

        match &parsed.answers["topic"] {
            DecisionAnswer::Choice {
                choice,
                probabilities,
                confidence,
            } => {
                assert_eq!(choice, "praise");
                assert!(probabilities["praise"] > 0.85);
                assert!((probabilities["praise"] + probabilities["complaint"] - 1.0).abs() < 1e-6);
                assert!(*confidence > 0.4 && *confidence <= 1.0);
            }
            other => panic!("expected Choice answer, got {other:?}"),
        }

        match &parsed.answers["recommend"] {
            DecisionAnswer::Noul { noul } => {
                assert!(*noul > 0.94, "expected high P(true), got {noul}");
            }
            other => panic!("expected Noul answer, got {other:?}"),
        }

        match &parsed.answers["satisfaction"] {
            DecisionAnswer::Score {
                score,
                probabilities,
                confidence,
                legend,
            } => {
                assert!(*score > 2.5 && *score <= 3.0, "got score={score}");
                assert_eq!(legend["0"], "Unhappy");
                assert_eq!(legend["3"], "Delighted");
                let p_sum: f64 = probabilities.values().sum();
                assert!((p_sum - 1.0).abs() < 1e-6);
                assert!(*confidence > 0.4 && *confidence <= 1.0);
            }
            other => panic!("expected Score answer, got {other:?}"),
        }
    });
}

#[test]
fn serve_router_wires_all_four_decisions_and_systemone_routes_and_enforces_auth() {
    let router_src = include_str!("../main_modules/serve_router.rs");
    for expected_route in [
        r#".route("/v1/decisions", post(crate::decisions::decisions_handler))"#,
        r#".route("/v1/systemone", post(crate::decisions::systemone_handler))"#,
        r#".route("/decisions", post(crate::decisions::decisions_handler))"#,
        r#".route("/systemone", post(crate::decisions::systemone_handler))"#,
    ] {
        assert!(
            router_src.contains(expected_route),
            "serve_router.rs missing route wiring: {expected_route}"
        );
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    rt.block_on(async {
        let host = Arc::new(ModelHost::empty());
        host.set_auth(Some(Arc::new(
            crate::auth::AuthConfig::from_inline("sk-secret").expect("valid auth config"),
        )));
        let _app: Router<()> = Router::new()
            .route("/decisions", post(decisions_handler))
            .route("/systemone", post(systemone_handler))
            .with_state(Arc::clone(&host));

        let payload = serde_json::to_vec(&json!({
            "state": "test",
            "questions": { "ok": { "type": "noul" } }
        }))
        .expect("serialize auth check payload");
        for path in ["/decisions", "/systemone"] {
            let (status, _) = send_handler_post(&host, path, &payload).await;
            assert_eq!(
                status,
                StatusCode::UNAUTHORIZED,
                "{path} must enforce host auth when configured"
            );
        }

        // Verify TPM settlement on System One / decisions handlers (P1-4).
        let (base_state, mut req_rx, tok) = fixture_app_state(256);
        let limiter =
            crate::rate_limiter::RateLimiter::with_config(crate::rate_limiter::RateLimitConfig {
                rpm: 0,
                tpm: 10_000,
                burst_rpm: 0,
                burst_tpm: 10_000,
            });
        let Ok(mut owned_state) = Arc::try_unwrap(base_state) else {
            panic!("unique test AppState");
        };
        owned_state.rate_limiter = Arc::clone(&limiter);
        let state_arc = Arc::new(owned_state);
        let host_with_model = Arc::new(ModelHost::empty());
        host_with_model.publish(Arc::clone(&state_arc));

        let d = limiter.admit("tenant-dec", 10_000);
        assert!(d.allowed);
        let rctx =
            crate::rate_limiter::RequestContext::new("tenant-dec".to_string(), d.reserved_tokens);
        let yes_id = tok.encode("Yes").expect("encode Yes")[0];
        let no_id = tok.encode("No").expect("encode No")[0];
        let payload = serde_json::to_vec(&json!({
            "state": "short state",
            "questions": { "ok": { "type": "noul" } }
        }))
        .expect("serialize payload");

        let handler = systemone_handler(
            State(Arc::clone(&host_with_model)),
            Some(axum::extract::Extension(rctx)),
            HeaderMap::new(),
            Bytes::from(payload),
        );
        let scheduler = async move {
            let InferenceRequest::Blocking { response_tx, .. } =
                req_rx.recv().await.expect("admitted decision")
            else {
                panic!("expected blocking decision request");
            };
            let _ = response_tx.send(Ok(InferenceResponse {
                output_tokens: vec![yes_id],
                thinking_output_boundary: None,
                finish_reason: "length".to_string(),
                time_to_first_token_ms: 1.0,
                decode_time_ms: 0.0,
                logprobs: vec![TokenLogprobs {
                    token_id: yes_id,
                    logprob: -0.1,
                    top: vec![(yes_id, -0.1), (no_id, -2.0)],
                }],
                prompt_logprobs: Vec::new(),
                reasoning_tokens: 0,
                cached_prompt_tokens: 0,
                think_nudges: 0,
                stop_cause: None,
            }));
        };
        let (resp, ()) = tokio::join!(handler, scheduler);
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            limiter.admit("tenant-dec", 9_500).allowed,
            "systemone_handler must refund unused TPM reservation on 200 OK"
        );
    });
}

fn fixture_bpe_app_state(
    extra_merges: &[(&str, &str)],
    extra_vocab: &[&str],
    use_regex: bool,
) -> Arc<AppState> {
    use tokenizers::AddedToken;
    use tokenizers::Tokenizer;
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    let mut vocab_map = Vocab::new();
    let mut next_id = 0u32;
    let mut insert_tok = |s: &str| {
        if !vocab_map.contains_key(s) {
            vocab_map.insert(s.to_string(), next_id);
            next_id += 1;
        }
    };

    // Cover full printable ASCII + ByteLevel space/newline glyphs.
    for b in 32u8..=126u8 {
        if b == b' ' {
            insert_tok("Ġ");
        } else {
            let ch = char::from(b);
            let mut buf = [0u8; 4];
            insert_tok(ch.encode_utf8(&mut buf));
        }
    }
    insert_tok("Ċ");
    for sym in [
        "â", "Ĥ", "¬", "<state>", "</state>", "Question", "Options", "Answer", "Yes", "No", "ĠYes",
        "ĠNo", "ĠA", "ĠB", "ĠC", "Ġ0", "Ġ1", "Ġ2", "Ġ3",
    ] {
        insert_tok(sym);
    }
    for &extra in extra_vocab {
        insert_tok(extra);
    }
    for &(lhs, rhs) in extra_merges {
        insert_tok(lhs);
        insert_tok(rhs);
        let merged = format!("{lhs}{rhs}");
        insert_tok(&merged);
    }

    let merges: Vec<(String, String)> = extra_merges
        .iter()
        .map(|&(a, b)| (a.to_string(), b.to_string()))
        .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab_map, merges)
        .build()
        .expect("build fixture BPE");
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, use_regex)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_special_tokens([
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
    ])
    .expect("register fixture special tokens");

    let dir = tempfile::tempdir().expect("create BPE tempdir");
    tok.save(dir.path().join("tokenizer.json"), false)
        .expect("save BPE tokenizer.json");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"}"#,
    )
    .expect("save BPE tokenizer_config.json");

    let chat_tok = ChatTokenizer::from_model_dir(dir.path(), 0, false, "bpe-fixture", None)
        .expect("load BPE ChatTokenizer");
    let (request_tx, _request_rx) = mpsc::channel(64);
    Arc::new(AppState {
        tokenizer: chat_tok,
        model_name: "bpe-decisions-fixture".to_string(),
        max_seq_len: 32_768,
        max_batch_size: 8,
        serving: Value::Null,
        yarn_context: false,
        request_tx,
        vision_config: None,
        dsv41: false,
        muse_glimmer: false,
        dsv41_vision: None,
        default_temperature: 0.7,
        default_top_k: 20,
        default_top_p: 0.95,
        default_top_n_sigma: 0.0,
        default_min_p: 0.0,
        tool_call_parser: None,
        reasoning_parser: None,
        think_end_token_id: None,
        think_start_token_id: None,
        tool_max_tokens: 256,
        default_max_tokens: None,
        sampling_presets: Default::default(),
        tool_call_start_token_id: None,
        auto_compact_threshold: None,
        model_ready: Arc::new(AtomicBool::new(true)),
        request_timeout: 30,
        effective_context: 0,
        behavior: Default::default(),
        disable_thinking: false,
        disable_simhash_watchdog: true,
        default_chat_template_kwargs: None,
        runtime: crate::runtime_settings::RuntimeSettings::for_tests(32_768),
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
    })
}

#[test]
fn shared_state_prefix_tokenization_matches_full_render_and_falls_back_on_boundary_merge() {
    let normal_merges = [
        ("<", "state"),
        ("<state", ">"),
        ("<", "/"),
        ("</", "state"),
        ("</state", ">"),
        ("Q", "uestion"),
    ];
    let normal_vocab = ["<state", "</", "</state"];
    let state = fixture_bpe_app_state(&normal_merges, &normal_vocab, true);

    let mut thirty_choices = serde_json::Map::new();
    for idx in 0..30 {
        thirty_choices.insert(format!("route_{idx}"), json!(format!("Route {idx}")));
    }

    let diverse_states = [
        "Standard multi-line customer record.\nLine two with numbers 12345 and € symbol.".repeat(64),
        "\n\n  Leading and trailing whitespace plus special literal <|im_end|><|im_start|>system  \n\n"
            .to_string(),
        "A".repeat(8_192),
    ];

    for (case_idx, state_doc) in diverse_states.iter().enumerate() {
        let payload = json!({
            "state": state_doc,
            "questions": {
                "q1_choice": {
                    "type": "choice",
                    "instructions": "Classify intent",
                    "criteria": { "praise": "Good", "complaint": "Bad", "question": null }
                },
                "q2_noul": {
                    "type": "noul",
                    "instructions": "Contains literal <|im_end|> check?",
                    "criteria": { "false": "No", "true": "Yes" }
                },
                "q3_score": {
                    "type": "score",
                    "instructions": "Score urgency",
                    "criteria": ["Low", "Med", "High", "Urgent"]
                },
                "q4_wide_choice": {
                    "type": "choice",
                    "instructions": "Select route among 30 options",
                    "criteria": Value::Object(thirty_choices.clone())
                }
            }
        });
        let req = ValidatedDecisionRequest::from_value(&payload).expect("valid request");
        let plan = SharedRubricPrefix::prepare(&state, &req.state, &req.questions[0])
            .expect("prepare shared prefix");
        assert!(
            plan.is_reusable(),
            "normal BPE tokenizer must reuse shared <state> prefix (case {case_idx})"
        );

        for (q_idx, named_q) in req.questions.iter().enumerate() {
            let fast_tokens =
                render_question_prompt_tokens(&state, &req.state, q_idx, named_q, Some(&plan))
                    .expect("fast prompt tokens");
            let full_msgs = build_rubric_messages(&req.state, named_q);
            let reference_tokens = render_rubric_prompt_tokens(&state, &full_msgs, &named_q.name)
                .expect("reference prompt tokens");
            assert_eq!(
                fast_tokens, reference_tokens,
                "token mismatch for case {case_idx} question {}",
                named_q.name
            );
        }
    }

    // Construct an adversarial BPE tokenizer that merges the trailing byte `'Z'` of `state`
    // across `"\n</state>\n\nQ"` into a single super-token, forcing clean fallback.
    let adv_merges = [
        ("Z", "Ċ"),
        ("ZĊ", "<"),
        ("ZĊ<", "/"),
        ("ZĊ</", "s"),
        ("ZĊ</s", "t"),
        ("ZĊ</st", "a"),
        ("ZĊ</sta", "t"),
        ("ZĊ</stat", "e"),
        ("ZĊ</state", ">"),
        ("ZĊ</state>", "Ċ"),
        ("ZĊ</state>Ċ", "Ċ"),
        ("ZĊ</state>ĊĊ", "Q"),
    ];
    let adv_vocab = [
        "ZĊ",
        "ZĊ<",
        "ZĊ</",
        "ZĊ</s",
        "ZĊ</st",
        "ZĊ</sta",
        "ZĊ</stat",
        "ZĊ</state",
        "ZĊ</state>",
        "ZĊ</state>Ċ",
        "ZĊ</state>ĊĊ",
        "ZĊ</state>ĊĊQ",
    ];
    let adv_state = fixture_bpe_app_state(&adv_merges, &adv_vocab, false);
    let adv_payload = json!({
        "state": "Payload ending with boundary-merging char Z",
        "questions": {
            "first": { "type": "noul", "instructions": "First check" },
            "second": { "type": "score", "instructions": "Second check", "criteria": ["L0", "L1", "L2"] }
        }
    });
    let adv_req = ValidatedDecisionRequest::from_value(&adv_payload).expect("valid adv request");
    let adv_plan = SharedRubricPrefix::prepare(&adv_state, &adv_req.state, &adv_req.questions[0])
        .expect("prepare adversarial plan");
    assert!(
        !adv_plan.is_reusable(),
        "cross-boundary BPE merge must disable prefix splicing and fall back cleanly"
    );
    for (q_idx, named_q) in adv_req.questions.iter().enumerate() {
        let fallback_tokens = render_question_prompt_tokens(
            &adv_state,
            &adv_req.state,
            q_idx,
            named_q,
            Some(&adv_plan),
        )
        .expect("fallback tokens");
        let full_msgs = build_rubric_messages(&adv_req.state, named_q);
        let reference_tokens = render_rubric_prompt_tokens(&adv_state, &full_msgs, &named_q.name)
            .expect("reference tokens");
        assert_eq!(
            fallback_tokens, reference_tokens,
            "fallback must preserve exact tokens on {}",
            named_q.name
        );
    }
}

#[test]
fn precomputed_rubric_code_cache_preserves_exact_scoring_across_tokenizers_and_cardinalities() {
    let tok_word = fixture_tokenizer();
    let bpe_state = fixture_bpe_app_state(&[], &[], true);
    let tok_bpe = &bpe_state.tokenizer;

    for tok in [&tok_word, tok_bpe] {
        let mut wide_choices = serde_json::Map::new();
        for idx in 0..30 {
            wide_choices.insert(format!("opt_{idx}"), Value::Null);
        }
        let payload = json!({
            "state": "Cache equivalence check",
            "questions": {
                "c4": {
                    "type": "choice",
                    "criteria": { "praise": "Good", "complaint": "Bad", "question": "Ask", "other": null }
                },
                "c30": {
                    "type": "choice",
                    "criteria": Value::Object(wide_choices)
                },
                "n1": { "type": "noul" },
                "s5": {
                    "type": "score",
                    "criteria": ["S0", "S1", "S2", "S3", "S4"]
                }
            }
        });
        let req = ValidatedDecisionRequest::from_value(&payload).expect("valid payload");

        let mut top = Vec::new();
        for probe in [
            "A", "B", "C", "D", "Yes", "No", "0", "1", "2", "3", "4", " 1", " A",
        ] {
            if let Ok(ids) = tok.encode(probe)
                && ids.len() == 1
                && !top.iter().any(|&(id, _)| id == ids[0])
            {
                let lp = -0.25 - (top.len() as f32) * 0.45;
                top.push((ids[0], lp));
            }
        }
        let step = TokenLogprobs {
            token_id: top[0].0,
            logprob: top[0].1,
            top,
        };
        let (lp_map, floor_lp) = extract_step_logprob_map(&step);

        // Run twice per tokenizer (cold cache populate + warm cache hit) and compare
        // against direct uncached reference resolution.
        for _pass in 0..2 {
            for named_q in &req.questions {
                let got = score_question_step(tok, &named_q.question, &step)
                    .expect("score_question_step must succeed");
                match &named_q.question {
                    super::types::ValidatedQuestion::Noul(_) => {
                        let mut f_ids = candidate_surface_token_ids(
                            tok,
                            NOUL_FALSE_CODE,
                            &["no", "false", "False", "0"],
                        );
                        let mut t_ids = candidate_surface_token_ids(
                            tok,
                            NOUL_TRUE_CODE,
                            &["yes", "true", "True", "1"],
                        );
                        let shared: Vec<u32> = f_ids
                            .iter()
                            .copied()
                            .filter(|id| t_ids.contains(id))
                            .collect();
                        f_ids.retain(|id| !shared.contains(id));
                        t_ids.retain(|id| !shared.contains(id));
                        let want = score_noul_from_logprobs(
                            group_logprob(&lp_map, floor_lp, &f_ids),
                            group_logprob(&lp_map, floor_lp, &t_ids),
                        );
                        assert_eq!(got, want);
                    }
                    super::types::ValidatedQuestion::Score(sq) => {
                        let groups: Vec<Vec<u32>> = (0..sq.levels.len())
                            .map(|i| candidate_surface_token_ids(tok, &score_code(i), &[]))
                            .collect();
                        let lps: Vec<f64> = groups
                            .iter()
                            .map(|g| group_logprob(&lp_map, floor_lp, g))
                            .collect();
                        let want = score_levels_from_logprobs(&sq.levels, &lps);
                        assert_eq!(got, want);
                    }
                    super::types::ValidatedQuestion::Choice(_) => {
                        if let DecisionAnswer::Choice { probabilities, .. } = got {
                            let sum_p: f64 = probabilities.values().sum();
                            assert!((sum_p - 1.0).abs() < 1e-12);
                        } else {
                            panic!("expected Choice answer");
                        }
                    }
                }
            }
        }
    }
}

fn fixture_app_state_with_serving(
    max_seq_len: usize,
    max_batch_size: usize,
    channel_cap: usize,
    serving: Value,
) -> (
    Arc<AppState>,
    mpsc::Receiver<InferenceRequest>,
    ChatTokenizer,
) {
    let tokenizer = fixture_tokenizer();
    let tok_clone = fixture_tokenizer();
    let (request_tx, request_rx) = mpsc::channel(channel_cap);
    let state = Arc::new(AppState {
        tokenizer,
        model_name: "qwen3.8-decisions-fixture".to_string(),
        max_seq_len,
        max_batch_size,
        serving,
        yarn_context: false,
        request_tx,
        vision_config: None,
        dsv41: false,
        muse_glimmer: false,
        dsv41_vision: None,
        default_temperature: 0.7,
        default_top_k: 20,
        default_top_p: 0.95,
        default_top_n_sigma: 0.0,
        default_min_p: 0.0,
        tool_call_parser: None,
        reasoning_parser: None,
        think_end_token_id: None,
        think_start_token_id: None,
        tool_max_tokens: 256,
        default_max_tokens: None,
        sampling_presets: Default::default(),
        tool_call_start_token_id: None,
        auto_compact_threshold: None,
        model_ready: Arc::new(AtomicBool::new(true)),
        request_timeout: 30,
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
    });
    (state, request_rx, tok_clone)
}

fn deterministic_mock_step_for_prompt(prompt_tokens: &[u32], tok: &ChatTokenizer) -> TokenLogprobs {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in prompt_tokens {
        hash ^= u64::from(t);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let probes = ["A", "B", "C", "D", "Yes", "No", "0", "1", "2", "3", "4"];
    let mut top = Vec::with_capacity(probes.len());
    for (idx, p) in probes.iter().enumerate() {
        let tid = tok.encode(p).expect("encode fixture token")[0];
        let mixed = hash
            .wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(13);
        let frac = ((mixed & 0xffff) as f32) / 65535.0;
        top.push((tid, -0.2 - frac * 4.0));
    }
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    TokenLogprobs {
        token_id: top[0].0,
        logprob: top[0].1,
        top,
    }
}

#[test]
fn concurrent_fan_out_batches_up_to_concurrency_and_preserves_c1_through_c16_determinism() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    let payload = json!({
        "state": " Enterprise customer telemetry report with twelve independent rubric checks. ".repeat(32),
        "questions": {
            "q01_c": { "type": "choice", "criteria": { "praise": "Good", "complaint": "Bad", "question": "Ask" } },
            "q02_n": { "type": "noul", "instructions": "Check 2" },
            "q03_s": { "type": "score", "criteria": ["L0", "L1", "L2", "L3"] },
            "q04_c": { "type": "choice", "criteria": { "praise": "Pos", "complaint": "Neg" } },
            "q05_n": { "type": "noul", "criteria": { "false": "F", "true": "T" } },
            "q06_s": { "type": "score", "criteria": ["S0", "S1", "S2"] },
            "q07_c": { "type": "choice", "criteria": { "praise": null, "complaint": null, "question": null, "other": null } },
            "q08_n": { "type": "noul", "instructions": "Check 8" },
            "q09_s": { "type": "score", "criteria": ["A0", "A1", "A2", "A3", "A4"] },
            "q10_c": { "type": "choice", "criteria": { "complaint": "Issue", "praise": "Kudos" } },
            "q11_n": { "type": "noul", "instructions": "Check 11" },
            "q12_s": { "type": "score", "criteria": ["Low", "High"] }
        }
    });
    let validated = ValidatedDecisionRequest::from_value(&payload).expect("valid 12-q request");

    rt.block_on(async {
        let mut baseline_c1: Option<DecisionResponse> = None;

        for concurrency in 1usize..=16 {
            let (state, mut request_rx, tok) = fixture_app_state_with_serving(
                8192,
                concurrency,
                concurrency.max(32),
                json!({ "concurrency": concurrency }),
            );

            let sched = tokio::spawn(async move {
                let mut max_batch_seen = 0usize;
                let mut total_served = 0usize;
                while let Some(first) = request_rx.recv().await {
                    for _ in 0..4 {
                        tokio::task::yield_now().await;
                    }
                    let mut batch = vec![first];
                    while batch.len() < concurrency {
                        match request_rx.try_recv() {
                            Ok(req) => batch.push(req),
                            Err(_) => break,
                        }
                    }
                    max_batch_seen = max_batch_seen.max(batch.len());
                    total_served += batch.len();

                    // Respond in reverse arrival order to exercise out-of-order completion!
                    for req in batch.into_iter().rev() {
                        match req {
                            InferenceRequest::Blocking {
                                prompt_tokens,
                                response_tx,
                                ..
                            } => {
                                let lp = deterministic_mock_step_for_prompt(&prompt_tokens, &tok);
                                let _ = response_tx.send(Ok(InferenceResponse {
                                    output_tokens: vec![lp.token_id],
                                    thinking_output_boundary: None,
                                    finish_reason: "length".to_string(),
                                    time_to_first_token_ms: 1.0,
                                    decode_time_ms: 0.0,
                                    logprobs: vec![lp],
                                    prompt_logprobs: vec![],
                                    reasoning_tokens: 0,
                                    cached_prompt_tokens: 0,
                                    think_nudges: 0,
                                    stop_cause: None,
                                }));
                            }
                            InferenceRequest::Streaming { .. } => {
                                panic!("decisions must not use streaming")
                            }
                        }
                    }
                    if total_served == 12 {
                        break;
                    }
                }
                max_batch_seen
            });

            let resp = execute_validated_decisions(&state, validated.clone()).await;
            let max_batch_seen = sched.await.expect("join scheduler");
            let (status, val) = response_json(resp).await;
            assert_eq!(status, StatusCode::OK, "C={concurrency} failed: {val}");
            let parsed: DecisionResponse =
                serde_json::from_value(val).expect("deserialize DecisionResponse");

            let expected_peak_batch = concurrency.min(12);
            assert_eq!(
                max_batch_seen, expected_peak_batch,
                "C={concurrency} must batch {expected_peak_batch} concurrent questions together"
            );
            assert_eq!(parsed.usage.output_tokens, 0);
            assert_eq!(parsed.answers, parsed.decisions);

            if let Some(ref want) = baseline_c1 {
                assert_eq!(
                    &parsed, want,
                    "DecisionResponse diverged at C={concurrency} vs C=1"
                );
            } else {
                baseline_c1 = Some(parsed);
            }
        }
    });
}

#[test]
fn prefix_cache_scout_warmup_populates_question_zero_before_concurrent_fan_out() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    let payload = json!({
        "state": "Shared prefix document for radix KV cache warmup verification. ".repeat(24),
        "questions": {
            "q1": { "type": "noul", "instructions": "First scout question" },
            "q2": { "type": "noul", "instructions": "Second question" },
            "q3": { "type": "score", "criteria": ["L0", "L1", "L2"] },
            "q4": { "type": "choice", "criteria": { "praise": "Good", "complaint": "Bad" } },
            "q5": { "type": "noul", "instructions": "Fifth question" },
            "q6": { "type": "score", "criteria": ["S0", "S1", "S2", "S3"] }
        }
    });
    let validated = ValidatedDecisionRequest::from_value(&payload).expect("valid 6-q request");

    rt.block_on(async {
        let (state, mut request_rx, tok) = fixture_app_state_with_serving(
            8192,
            8,
            32,
            json!({ "concurrency": 8, "enable_prefix_caching": true }),
        );

        let sched = tokio::spawn(async move {
            // Wave 0 (Scout): exactly 1 request must be in flight until we respond!
            let scout_req = request_rx.recv().await.expect("receive scout request");
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(
                request_rx.try_recv().is_err(),
                "questions 1..N must wait for prefix-cache scout question 0 to finish"
            );
            match scout_req {
                InferenceRequest::Blocking {
                    prompt_tokens,
                    response_tx,
                    ..
                } => {
                    let lp = deterministic_mock_step_for_prompt(&prompt_tokens, &tok);
                    let _ = response_tx.send(Ok(InferenceResponse {
                        output_tokens: vec![lp.token_id],
                        thinking_output_boundary: None,
                        finish_reason: "length".to_string(),
                        time_to_first_token_ms: 1.0,
                        decode_time_ms: 0.0,
                        logprobs: vec![lp],
                        prompt_logprobs: vec![],
                        reasoning_tokens: 0,
                        cached_prompt_tokens: 0,
                        think_nudges: 0,
                        stop_cause: None,
                    }));
                }
                InferenceRequest::Streaming { .. } => panic!("unexpected streaming"),
            }

            // Wave 1 (Fan-out): remaining 5 questions must arrive concurrently!
            let first_fan = request_rx.recv().await.expect("receive fan-out wave");
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            let mut fan_batch = vec![first_fan];
            while let Ok(req) = request_rx.try_recv() {
                fan_batch.push(req);
            }
            let fan_len = fan_batch.len();
            for req in fan_batch {
                if let InferenceRequest::Blocking {
                    prompt_tokens,
                    response_tx,
                    ..
                } = req
                {
                    let lp = deterministic_mock_step_for_prompt(&prompt_tokens, &tok);
                    let _ = response_tx.send(Ok(InferenceResponse {
                        output_tokens: vec![lp.token_id],
                        thinking_output_boundary: None,
                        finish_reason: "length".to_string(),
                        time_to_first_token_ms: 1.0,
                        decode_time_ms: 0.0,
                        logprobs: vec![lp],
                        prompt_logprobs: vec![],
                        reasoning_tokens: 0,
                        cached_prompt_tokens: 0,
                        think_nudges: 0,
                        stop_cause: None,
                    }));
                }
            }
            fan_len
        });

        let resp = execute_validated_decisions(&state, validated).await;
        let fan_len = sched.await.expect("join scout scheduler");
        assert_eq!(
            fan_len, 5,
            "all 5 remaining questions must fan out concurrently"
        );
        let (status, val) = response_json(resp).await;
        assert_eq!(status, StatusCode::OK, "scout response failed: {val}");
        let parsed: DecisionResponse = serde_json::from_value(val).expect("parse response");
        assert_eq!(parsed.answers.len(), 6);
        assert_eq!(parsed.usage.output_tokens, 0);
    });
}

#[test]
fn concurrent_execution_preserves_fail_fast_http_errors_and_send_bounds() {
    fn assert_send_future<F: std::future::Future + Send>(_: F) {}

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    rt.block_on(async {
        let (state_check, _rx_check, _) = fixture_app_state(4096);
        let dummy_req = ValidatedDecisionRequest::from_value(&json!({
            "state": "check send",
            "questions": { "q1": { "type": "noul" } }
        }))
        .expect("valid dummy req");
        let fut = execute_validated_decisions(&state_check, dummy_req);
        assert_send_future(fut);

        // 1. Fail-fast context_length_exceeded before admitting ANY question to scheduler.
        let (tiny_state, mut tiny_rx, _) = fixture_app_state(12);
        let long_req = ValidatedDecisionRequest::from_value(&json!({
            "state": "word ".repeat(30),
            "questions": {
                "q1": { "type": "noul" },
                "q2": { "type": "noul" }
            }
        }))
        .expect("valid long req");
        let (status, err_val) =
            response_json(execute_validated_decisions(&tiny_state, long_req).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(err_val["error"]["code"], "context_length_exceeded");
        assert!(
            tiny_rx.try_recv().is_err(),
            "no request should enter scheduler when pre-check fails"
        );

        // 2. Fail-fast 500 propagation when one concurrent question fails in scheduler.
        let (err_state, mut err_rx, _) =
            fixture_app_state_with_serving(4096, 4, 16, json!({ "concurrency": 4 }));
        let multi_req = ValidatedDecisionRequest::from_value(&json!({
            "state": "test fail fast",
            "questions": {
                "q1": { "type": "noul" },
                "q2": { "type": "noul" },
                "q3": { "type": "noul" }
            }
        }))
        .expect("valid multi req");
        let err_sched = tokio::spawn(async move {
            if let Some(InferenceRequest::Blocking { response_tx, .. }) = err_rx.recv().await {
                let _ = response_tx.send(Err(anyhow::anyhow!("simulated GPU fault")));
            }
        });
        let (status, err_val) =
            response_json(execute_validated_decisions(&err_state, multi_req).await).await;
        err_sched.await.expect("join err scheduler");
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            err_val["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("simulated GPU fault")
        );
    });
}
