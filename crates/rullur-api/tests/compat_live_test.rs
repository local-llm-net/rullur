mod support {
    pub mod live_api;
}

use serde_json::{json, Value};
use support::live_api::{http_client, maybe_live_api_config, parse_sse_events};

// ---------------------------------------------------------------------------
// Original tests (health, models, completion, chat, validation, stream)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_health_endpoint_reports_expected_schema() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let response = http_client()
        .get(config.endpoint("/health"))
        .send()
        .await
        .expect("send health request");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse health response");
    assert_eq!(body["status"], "ok");
    assert!(body["version"].is_string());
    assert!(body["model_loaded"].is_boolean());

    if let Some(expected) = config.expect_model_loaded {
        assert_eq!(body["model_loaded"], expected);
    }
}

#[tokio::test]
async fn live_models_endpoint_returns_openai_list_shape() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let response = http_client()
        .get(config.endpoint("/v1/models"))
        .send()
        .await
        .expect("send models request");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse models response");
    assert_eq!(body["object"], "list");

    let models = body["data"].as_array().expect("models data array");
    assert!(!models.is_empty());

    let first = &models[0];
    assert!(first["id"].is_string());
    assert_eq!(first["object"], "model");
    assert!(first["created"].is_number());
    assert!(first["owned_by"].is_string());
}

#[tokio::test]
async fn live_completion_endpoint_returns_openai_shape() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Say hello in one word.",
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send completion request");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse completion response");
    assert!(body["id"].as_str().unwrap_or_default().starts_with("cmpl-"));
    assert_eq!(body["object"], "text_completion");
    assert!(body["created"].is_number());
    assert!(body["model"].is_string());

    let choices = body["choices"].as_array().expect("choices array");
    assert!(!choices.is_empty());
    assert!(choices[0]["text"].is_string());
    assert!(choices[0]["index"].is_number());

    assert!(body["usage"]["prompt_tokens"].is_number());
    assert!(body["usage"]["completion_tokens"].is_number());
    assert!(body["usage"]["total_tokens"].is_number());
}

#[tokio::test]
async fn live_chat_completion_endpoint_returns_openai_shape() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "messages": [
            {"role": "user", "content": "Reply with exactly one short greeting."}
        ],
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send chat completion request");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse chat response");
    assert!(body["id"]
        .as_str()
        .unwrap_or_default()
        .starts_with("chatcmpl-"));
    assert_eq!(body["object"], "chat.completion");
    assert!(body["created"].is_number());

    let choices = body["choices"].as_array().expect("chat choices array");
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0]["message"]["role"], "assistant");
    assert!(choices[0]["message"]["content"].is_string());
    assert!(body["usage"]["prompt_tokens"].is_number());
    assert!(body["usage"]["completion_tokens"].is_number());
    assert!(body["usage"]["total_tokens"].is_number());
}

#[tokio::test]
async fn live_invalid_completion_request_uses_error_shape() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Hello",
        "max_tokens": 8,
        "temperature": 3.0,
        "top_p": 1.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send invalid completion request");

    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

    let body: Value = response.json().await.expect("parse error response");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("temperature"));
}

#[tokio::test]
async fn live_completion_stream_returns_sse_and_done_marker() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Count to three.",
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions/stream"))
        .json(&payload)
        .send()
        .await
        .expect("send completion stream request");

    assert!(response.status().is_success());

    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(content_type.contains("text/event-stream"));

    let body = response.text().await.expect("read stream body");
    assert!(body.contains("[DONE]"));
}

// ---------------------------------------------------------------------------
// New: Chat streaming (SSE) with proper event parsing
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_chat_completion_stream_returns_valid_sse_chunks() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "messages": [
            {"role": "user", "content": "Say hi briefly."}
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/chat/completions/stream"))
        .json(&payload)
        .send()
        .await
        .expect("send chat stream request");

    assert!(response.status().is_success());

    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        content_type.contains("text/event-stream"),
        "expected text/event-stream content-type, got: {content_type}",
    );

    let body = response.text().await.expect("read stream body");
    let events = parse_sse_events(&body);

    let data_events: Vec<_> = events.iter().filter(|e| e.data != "[DONE]").collect();
    let done_events: Vec<_> = events.iter().filter(|e| e.data == "[DONE]").collect();

    assert!(
        !data_events.is_empty(),
        "should have at least one data chunk"
    );
    assert_eq!(
        done_events.len(),
        1,
        "should have exactly one [DONE] marker"
    );

    let first_chunk: Value =
        serde_json::from_str(&data_events[0].data).expect("first chunk should be valid JSON");
    assert!(first_chunk["id"]
        .as_str()
        .unwrap_or_default()
        .starts_with("chatcmpl-"));
    assert_eq!(first_chunk["object"], "chat.completion.chunk");
    assert!(first_chunk["created"].is_number());
    assert!(first_chunk["model"].is_string());

    let choices = first_chunk["choices"]
        .as_array()
        .expect("choices array in first chunk");
    assert!(!choices.is_empty());
    assert!(choices[0]["delta"].is_object());

    for (i, ev) in data_events.iter().enumerate() {
        let chunk: Value = serde_json::from_str(&ev.data)
            .unwrap_or_else(|e| panic!("chunk #{i} should be valid JSON: {e}"));
        assert!(chunk["id"].is_string(), "chunk #{i} missing id");
        assert_eq!(
            chunk["object"], "chat.completion.chunk",
            "chunk #{i} wrong object type"
        );
    }
}

// ---------------------------------------------------------------------------
// New: Completion streaming (SSE) with proper event parsing
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_completion_stream_events_have_valid_shape() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Count to five.",
        "max_tokens": 8,
        "temperature": 0.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions/stream"))
        .json(&payload)
        .send()
        .await
        .expect("send completion stream request");

    assert!(response.status().is_success());

    let body = response.text().await.expect("read stream body");
    let events = parse_sse_events(&body);

    let data_events: Vec<_> = events.iter().filter(|e| e.data != "[DONE]").collect();
    let done_events: Vec<_> = events.iter().filter(|e| e.data == "[DONE]").collect();

    assert!(
        !data_events.is_empty(),
        "should have at least one data chunk"
    );
    assert_eq!(
        done_events.len(),
        1,
        "should have exactly one [DONE] marker"
    );

    for (i, ev) in data_events.iter().enumerate() {
        let chunk: Value = serde_json::from_str(&ev.data)
            .unwrap_or_else(|e| panic!("chunk #{i} should be valid JSON: {e}"));
        assert!(
            chunk["id"]
                .as_str()
                .unwrap_or_default()
                .starts_with("cmpl-"),
            "chunk #{i} id prefix"
        );
        assert_eq!(chunk["object"], "text_completion", "chunk #{i} object type");
        assert!(chunk["created"].is_number(), "chunk #{i} created");
        assert!(chunk["model"].is_string(), "chunk #{i} model");
        let choices = chunk["choices"]
            .as_array()
            .unwrap_or_else(|| panic!("chunk #{i} missing choices array"));
        assert!(!choices.is_empty(), "chunk #{i} choices empty");
        assert!(choices[0]["text"].is_string(), "chunk #{i} text field");
    }
}

// ---------------------------------------------------------------------------
// New: Stop sequence behavior
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_completion_stops_at_stop_sequence() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "List colors: red, blue, green, yellow, purple",
        "max_tokens": 64,
        "temperature": 0.0,
        "stop": ["yellow"],
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send completion with stop sequence");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse completion response");
    let text = body["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    assert!(
        !text.contains("yellow"),
        "output should not contain the stop sequence 'yellow': {text}",
    );

    let finish_reason = body["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_default();
    assert_eq!(
        finish_reason, "stop",
        "finish_reason should be 'stop' when a stop sequence is hit"
    );
}

#[tokio::test]
async fn live_chat_completion_stops_at_stop_sequence() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "messages": [
            {"role": "user", "content": "List colors: red, blue, green, yellow, purple"}
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "stop": ["yellow"],
    });

    let response = http_client()
        .post(config.endpoint("/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send chat completion with stop sequence");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse chat response");
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    assert!(
        !content.contains("yellow"),
        "chat output should not contain the stop sequence 'yellow': {content}",
    );
}

// ---------------------------------------------------------------------------
// New: Request validation -- missing required fields
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_empty_messages_returns_validation_error() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "messages": [],
        "max_tokens": 8,
        "temperature": 0.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send chat request with empty messages");

    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

    let body: Value = response.json().await.expect("parse error response");
    assert!(
        body["error"]["type"].is_string(),
        "error response must have error.type"
    );
    assert!(
        body["error"]["message"].is_string(),
        "error response must have error.message"
    );
}

#[tokio::test]
async fn live_missing_model_field_returns_error() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "prompt": "Hello",
        "max_tokens": 8,
        "temperature": 0.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send completion without model field");

    let status = response.status();
    assert!(
        status == reqwest::StatusCode::BAD_REQUEST
            || status == reqwest::StatusCode::UNPROCESSABLE_ENTITY,
        "missing model should return 400 or 422, got {status}",
    );

    let body: Value = response
        .json()
        .await
        .expect("error response should be JSON");
    assert!(
        body.is_object(),
        "error response body should be a JSON object"
    );
}

// ---------------------------------------------------------------------------
// New: Request validation -- invalid parameter values
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_negative_temperature_returns_validation_error() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Hello",
        "max_tokens": 8,
        "temperature": -1.0,
        "top_p": 1.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send completion with negative temperature");

    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

    let body: Value = response.json().await.expect("parse error response");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("temperature"));
}

#[tokio::test]
async fn live_invalid_top_p_returns_validation_error() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "temperature": 0.5,
        "top_p": 2.5,
    });

    let response = http_client()
        .post(config.endpoint("/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send chat request with invalid top_p");

    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

    let body: Value = response.json().await.expect("parse error response");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("top_p"));
}

#[tokio::test]
async fn live_excessive_max_tokens_returns_validation_error() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Hello",
        "max_tokens": 999_999,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send completion with excessive max_tokens");

    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

    let body: Value = response.json().await.expect("parse error response");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .contains("max_tokens"));
}

// ---------------------------------------------------------------------------
// New: Sampling parameter behavior
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_temperature_zero_is_deterministic() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "messages": [{"role": "user", "content": "Reply with exactly: hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let response_a = http_client()
        .post(config.endpoint("/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send first chat request");
    assert!(response_a.status().is_success());

    let body_a: Value = response_a.json().await.expect("parse first response");
    let text_a = body_a["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    let response_b = http_client()
        .post(config.endpoint("/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send second chat request");
    assert!(response_b.status().is_success());

    let body_b: Value = response_b.json().await.expect("parse second response");
    let text_b = body_b["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    assert_eq!(
        text_a, text_b,
        "temperature=0.0 should produce deterministic output"
    );
}

#[tokio::test]
async fn live_max_tokens_limits_output_length() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let short_payload = json!({
        "model": "rullur",
        "prompt": "Tell me a long story about a cat.",
        "max_tokens": 2,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let short_response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&short_payload)
        .send()
        .await
        .expect("send completion with small max_tokens");
    assert!(short_response.status().is_success());

    let short_body: Value = short_response.json().await.expect("parse short response");
    let short_text = short_body["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    let long_payload = json!({
        "model": "rullur",
        "prompt": "Tell me a long story about a cat.",
        "max_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
    });

    let long_response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&long_payload)
        .send()
        .await
        .expect("send completion with larger max_tokens");
    assert!(long_response.status().is_success());

    let long_body: Value = long_response.json().await.expect("parse long response");
    let long_text = long_body["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    assert!(
        short_text.len() <= long_text.len(),
        "smaller max_tokens ({}) should not produce longer output than larger max_tokens ({})",
        short_text.len(),
        long_text.len(),
    );
}

// ---------------------------------------------------------------------------
// New: Error response schema consistency
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_error_responses_have_consistent_schema() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let error_triggers: Vec<(&str, Value)> = vec![
        (
            "/v1/completions",
            json!({"model": "rullur", "prompt": "Hello", "max_tokens": 8, "temperature": 5.0, "top_p": 1.0}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": "rullur", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.5, "top_p": -0.1}),
        ),
        (
            "/v1/completions",
            json!({"model": "rullur", "prompt": "Hello", "max_tokens": 999_999, "temperature": 0.0, "top_p": 1.0}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": "rullur", "messages": [], "max_tokens": 8, "temperature": 0.0}),
        ),
    ];

    for (path, payload) in error_triggers {
        let response = http_client()
            .post(config.endpoint(path))
            .json(&payload)
            .send()
            .await
            .unwrap_or_else(|e| panic!("send error-trigger request to {path}: {e}"));

        assert_eq!(
            response.status(),
            reqwest::StatusCode::BAD_REQUEST,
            "validation error on {path} should return 400"
        );

        let body: Value = response
            .json()
            .await
            .unwrap_or_else(|e| panic!("parse error response from {path}: {e}"));

        assert!(
            body["error"].is_object(),
            "error response from {path} must have an 'error' object"
        );
        assert!(
            body["error"]["message"].is_string(),
            "error.message must be a string on {path}"
        );
        assert!(
            body["error"]["type"].is_string(),
            "error.type must be a string on {path}"
        );

        let error_type = body["error"]["type"].as_str().unwrap_or_default();
        assert!(
            matches!(
                error_type,
                "invalid_request_error"
                    | "invalid_model_error"
                    | "model_not_found_error"
                    | "inference_error"
                    | "internal_error"
                    | "rate_limit_exceeded"
                    | "tokenization_error"
            ),
            "error.type '{error_type}' on {path} is not a recognized category",
        );
    }
}

// ---------------------------------------------------------------------------
// New: Streaming stop-sequence verification
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_stream_stops_before_stop_sequence_and_emits_done() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "Count to ten: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
        "max_tokens": 64,
        "temperature": 0.0,
        "stop": ["7"],
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions/stream"))
        .json(&payload)
        .send()
        .await
        .expect("send stream with stop sequence");

    assert!(response.status().is_success());

    let body = response.text().await.expect("read stream body");
    let events = parse_sse_events(&body);

    let data_events: Vec<_> = events.iter().filter(|e| e.data != "[DONE]").collect();
    let done_events: Vec<_> = events.iter().filter(|e| e.data == "[DONE]").collect();

    assert!(
        !data_events.is_empty(),
        "should have at least one data chunk"
    );
    assert_eq!(
        done_events.len(),
        1,
        "should have exactly one [DONE] marker"
    );

    // Concatenate all text chunks and verify the stop sequence does not appear
    let full_text: String = data_events
        .iter()
        .filter_map(|e| {
            serde_json::from_str::<Value>(&e.data)
                .ok()
                .and_then(|v| v["choices"][0]["text"].as_str().map(|s| s.to_string()))
        })
        .collect();

    assert!(
        !full_text.contains("7"),
        "streamed output should not contain the stop sequence '7': {full_text}",
    );
}

// ---------------------------------------------------------------------------
// New: Multi-stop-sequence test (first matching stop wins)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_multi_stop_sequence_first_match_wins() {
    let Some(config) = maybe_live_api_config() else {
        return;
    };

    let payload = json!({
        "model": "rullur",
        "prompt": "List letters: A, B, C, D, E, F, G, H, I, J",
        "max_tokens": 64,
        "temperature": 0.0,
        "stop": ["E", "G"],
    });

    let response = http_client()
        .post(config.endpoint("/v1/completions"))
        .json(&payload)
        .send()
        .await
        .expect("send completion with multiple stop sequences");

    assert!(response.status().is_success());

    let body: Value = response.json().await.expect("parse completion response");
    let text = body["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    assert!(
        !text.contains("E"),
        "output should not contain 'E' (first stop sequence match): {text}",
    );

    let finish_reason = body["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_default();
    assert_eq!(
        finish_reason, "stop",
        "finish_reason should be 'stop' when a stop sequence is hit"
    );
}
