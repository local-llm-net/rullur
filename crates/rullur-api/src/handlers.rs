//! HTTP request handlers

use crate::engine::InferenceEngine;
use crate::errors::{ApiError, ApiResult};
use crate::models::*;
use axum::{
    extract::State,
    response::sse::{Event, Sse},
    Json,
};
use futures::stream::{self, Stream};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

/// Get current Unix timestamp, returning 0 on error (should never happen)
fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Shared application state
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<InferenceEngine>,
}

/// Health check handler
pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        version: crate::API_VERSION.to_string(),
        model_loaded: true,
    })
}

/// Metrics handler
pub async fn metrics(State(state): State<AppState>) -> Json<MetricsResponse> {
    let stats = state.engine.get_stats();

    let avg_generation_time = if stats.requests_completed > 0 {
        stats.total_generation_time / stats.requests_completed as f64
    } else {
        0.0
    };

    let avg_tokens_per_second = if stats.total_generation_time > 0.0 {
        stats.total_tokens_generated as f64 / stats.total_generation_time
    } else {
        0.0
    };

    Json(MetricsResponse {
        num_requests_running: stats.num_running,
        num_requests_waiting: stats.num_waiting,
        num_requests_completed: stats.requests_completed,
        num_requests_failed: stats.requests_failed,
        avg_generation_time,
        avg_tokens_per_second,
        gpu_cache_usage: 0.0, // TODO: Implement actual cache tracking
    })
}

/// List models handler (OpenAI compatible)
pub async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let model_info = ModelInfo {
        id: state.engine.model_name().to_string(),
        object: "model".to_string(),
        created: current_timestamp(),
        owned_by: "rullur".to_string(),
    };

    Json(serde_json::json!({
        "object": "list",
        "data": vec![model_info],
    }))
}

/// Completion handler (OpenAI compatible)
pub async fn create_completion(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> ApiResult<Json<CompletionResponse>> {
    // Validate request
    request.validate().map_err(|e| ApiError::InvalidRequest(e.to_string()))?;

    // Extract prompt
    let prompt = match request.prompt {
        PromptInput::Single(p) => p,
        PromptInput::Multiple(prompts) => {
            if prompts.is_empty() {
                return Err(ApiError::InvalidRequest(
                    "Empty prompt list".to_string(),
                ));
            }
            prompts[0].clone()
        }
    };

    // Convert to sampling params
    let sampling_params = SamplingParams {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        n: request.n,
        best_of: None,
        use_beam_search: false,
        stop: request.stop,
        ignore_eos: false,
        logprobs: None,
    };

    // Generate
    let (outputs, prompt_tokens, _generation_time) =
        state.engine.generate(prompt, sampling_params).await?;

    // Build response
    let choices: Vec<CompletionChoice> = outputs
        .into_iter()
        .enumerate()
        .map(|(idx, output)| CompletionChoice {
            text: output.text,
            index: idx,
            logprobs: None,
            finish_reason: output.finish_reason,
        })
        .collect();

    let completion_tokens: usize = choices.iter().map(|c| c.text.len()).sum();

    let response = CompletionResponse {
        id: format!("cmpl-{}", Uuid::new_v4()),
        object: "text_completion".to_string(),
        created: current_timestamp(),
        model: request.model,
        choices,
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    };

    Ok(Json(response))
}

/// Chat completion handler (OpenAI compatible)
pub async fn create_chat_completion(
    State(state): State<AppState>,
    Json(request): Json<ChatCompletionRequest>,
) -> ApiResult<Json<ChatCompletionResponse>> {
    // Validate request (includes empty messages check)
    request.validate().map_err(|e| ApiError::InvalidRequest(e.to_string()))?;

    // Convert to sampling params
    let sampling_params = SamplingParams {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        n: request.n,
        best_of: None,
        use_beam_search: false,
        stop: request.stop,
        ignore_eos: false,
        logprobs: None,
    };

    // Generate
    let (completion_text, prompt_tokens, completion_tokens) = state
        .engine
        .chat_completion(request.messages.clone(), sampling_params)
        .await?;

    // Build response
    let response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", Uuid::new_v4()),
        object: "chat.completion".to_string(),
        created: current_timestamp(),
        model: request.model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: completion_text,
                name: None,
                function_call: None,
            },
            finish_reason: Some("stop".to_string()),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    };

    Ok(Json(response))
}

/// Generate handler (vLLM compatible)
pub async fn generate(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> ApiResult<Json<GenerateResponse>> {
    // Generate
    let (outputs, prompt_tokens, generation_time) = state
        .engine
        .generate(request.prompt, request.sampling_params)
        .await?;

    // Build response
    let response = GenerateResponse {
        request_id: request.request_id.unwrap_or_else(|| Uuid::new_v4().to_string()),
        outputs,
        prompt_tokens,
        generation_time,
    };

    Ok(Json(response))
}

/// Streaming completion handler
pub async fn create_completion_stream(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    // This is a simplified streaming implementation
    // In production, you'd want to stream tokens as they're generated

    let stream = stream::iter(vec![
        Ok(Event::default().data("[STARTING]")),
        Ok(Event::default().data("Generated")),
        Ok(Event::default().data(" streaming")),
        Ok(Event::default().data(" response")),
        Ok(Event::default().data("[DONE]")),
    ]);

    Sse::new(stream)
}

/// Streaming chat completion handler
pub async fn create_chat_completion_stream(
    State(state): State<AppState>,
    Json(request): Json<ChatCompletionRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let stream = stream::iter(vec![
        Ok(Event::default().data("[STARTING]")),
        Ok(Event::default().data("Chat")),
        Ok(Event::default().data(" streaming")),
        Ok(Event::default().data(" response")),
        Ok(Event::default().data("[DONE]")),
    ]);

    Sse::new(stream)
}
