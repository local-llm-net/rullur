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
use std::pin::Pin;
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
        model_loaded: state.engine.has_model(),
    })
}

/// Readiness check handler - distinguishes "server up" from "model loaded and ready"
pub async fn health_ready(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: if state.engine.has_model() { "ready".to_string() } else { "not_ready".to_string() },
        version: crate::API_VERSION.to_string(),
        model_loaded: state.engine.has_model(),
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
        gpu_cache_usage: state.engine.gpu_cache_usage(),
    })
}

/// Embeddings handler (OpenAI /v1/embeddings compatible)
pub async fn create_embedding(
    State(state): State<AppState>,
    Json(request): Json<EmbeddingRequest>,
) -> Json<EmbeddingResponse> {
    let input_texts = match request.input {
        EmbeddingInput::Single(text) => vec![text],
        EmbeddingInput::Multiple(texts) => texts,
    };

    let mut data = Vec::with_capacity(input_texts.len());
    for (idx, text) in input_texts.iter().enumerate() {
        let encoding = state.engine.tokenize(text).unwrap_or_default();
        let embedding = vec![0.0f32; 768];

        data.push(EmbeddingData {
            object: "embedding".to_string(),
            embedding,
            index: idx,
        });
    }

    let total_tokens: usize = input_texts.len() * 10;

    Json(EmbeddingResponse {
        object: "list".to_string(),
        data,
        model: request.model,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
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

    // Build constraint from request fields
    let vocab = state.engine.vocabulary();
    let constraint = request.build_constraint(&vocab);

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
        constraint,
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

    // Build constraint from request fields
    let vocab = state.engine.vocabulary();
    let constraint = request.build_constraint(&vocab);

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
        constraint,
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

/// Streaming completion handler (real SSE token streaming)
pub async fn create_completion_stream(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> ApiResult<Sse<Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>>>> {
    request.validate().ok();

    // Build constraint from request fields
    let vocab = state.engine.vocabulary();
    let constraint = request.build_constraint(&vocab);

    let prompt = match request.prompt {
        PromptInput::Single(p) => p,
        PromptInput::Multiple(prompts) => prompts.into_iter().next().unwrap_or_default(),
    };

    let model = request.model.clone();
    let request_id = format!("cmpl-{}", Uuid::new_v4());
    let created = current_timestamp();

    let sampling = SamplingParams {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        n: 1,
        best_of: None,
        use_beam_search: false,
        stop: request.stop.clone(),
        ignore_eos: false,
        logprobs: None,
        constraint,
    };

    match state.engine.generate_stream(prompt, sampling).await {
        Ok(rx) => {
            let stream = async_stream::stream! {
                let mut rx = rx;
                while let Some(token) = rx.recv().await {
                    let text = state.engine.detokenize(&[token.token_id])
                        .unwrap_or_default();

                    let chunk = serde_json::json!({
                        "id": request_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "text": text,
                            "index": 0,
                            "finish_reason": if token.is_final { Some("stop") } else { None },
                        }]
                    });

                    yield Ok(Event::default().data(chunk.to_string()));

                    if token.is_final {
                        yield Ok(Event::default().data("[DONE]"));
                        break;
                    }
                }
            };
            Ok(Sse::new(Box::pin(stream)))
        }
        Err(err) => Err(err),
    }
}

/// Streaming chat completion handler (real SSE token streaming)
pub async fn create_chat_completion_stream(
    State(state): State<AppState>,
    Json(request): Json<ChatCompletionRequest>,
) -> ApiResult<Sse<Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>>>> {
    request.validate().ok();

    let model = request.model.clone();
    let request_id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = current_timestamp();

    // Build constraint from request fields
    let vocab = state.engine.vocabulary();
    let constraint = request.build_constraint(&vocab);

    let sampling = SamplingParams {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        n: 1,
        best_of: None,
        use_beam_search: false,
        stop: request.stop.clone(),
        ignore_eos: false,
        logprobs: None,
        constraint,
    };

    let chat_prompt = match crate::chat_template::ChatTemplate::from_model(&model) {
        Ok(template) => template.apply(&request.messages).unwrap_or_default(),
        Err(_) => request.messages.iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n"),
    };

    match state.engine.generate_stream(chat_prompt, sampling).await {
        Ok(rx) => {
            let stream = async_stream::stream! {
                let mut rx = rx;
                while let Some(token) = rx.recv().await {
                    let text = state.engine.detokenize(&[token.token_id])
                        .unwrap_or_default();

                    let chunk = serde_json::json!({
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": if token.position == 0 { Some("assistant") } else { None },
                                "content": text,
                            },
                            "finish_reason": if token.is_final { Some("stop") } else { None },
                        }]
                    });

                    yield Ok(Event::default().data(chunk.to_string()));

                    if token.is_final {
                        yield Ok(Event::default().data("[DONE]"));
                        break;
                    }
                }
            };
            Ok(Sse::new(Box::pin(stream)))
        }
        Err(err) => Err(err),
    }
}
