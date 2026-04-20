mod support {
    pub mod live_api;
}

use serde_json::{json, Value};
use support::live_api::{http_client, maybe_live_api_config};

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
    assert!(body["id"].as_str().unwrap_or_default().starts_with("chatcmpl-"));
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
