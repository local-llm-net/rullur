//! HTTP request handlers

use crate::engine::InferenceEngine;
use crate::errors::{ApiError, ApiResult};
use crate::function_calling::{FunctionCallMode, FunctionPromptBuilder};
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

/// Metrics handler (Prometheus / OpenMetrics text format)
pub async fn prometheus_metrics(State(state): State<AppState>) -> (axum::http::StatusCode, axum::http::HeaderMap, String) {
    let stats = state.engine.get_stats();
    let serving_stats = state.engine.serving_stats();

    let mut output = String::new();

    // Helper to append a metric line
    let mut append = |name: &str, help: &str, typ: &str, value: f64| {
        output.push_str(&format!("# HELP {name} {help}\n"));
        output.push_str(&format!("# TYPE {name} {typ}\n"));
        output.push_str(&format!("{name} {value}\n\n"));
    };

    append(
        "rullur_requests_running",
        "Number of requests currently running",
        "gauge",
        stats.num_running as f64,
    );
    append(
        "rullur_requests_waiting",
        "Number of requests waiting in queue",
        "gauge",
        stats.num_waiting as f64,
    );
    append(
        "rullur_requests_completed_total",
        "Total number of completed requests",
        "counter",
        stats.requests_completed as f64,
    );
    append(
        "rullur_requests_failed_total",
        "Total number of failed requests",
        "counter",
        stats.requests_failed as f64,
    );
    append(
        "rullur_tokens_generated_total",
        "Total number of generated tokens",
        "counter",
        stats.total_tokens_generated as f64,
    );
    append(
        "rullur_prompt_tokens_total",
        "Total number of prompt tokens processed",
        "counter",
        stats.prompt_tokens_processed as f64,
    );
    append(
        "rullur_generation_time_seconds_total",
        "Total generation time in seconds",
        "counter",
        stats.total_generation_time,
    );

    let avg_gen_time = if stats.requests_completed > 0 {
        stats.total_generation_time / stats.requests_completed as f64
    } else {
        0.0
    };
    append(
        "rullur_avg_generation_time_seconds",
        "Average generation time per request in seconds",
        "gauge",
        avg_gen_time,
    );

    let avg_tps = if stats.total_generation_time > 0.0 {
        stats.total_tokens_generated as f64 / stats.total_generation_time
    } else {
        0.0
    };
    append(
        "rullur_avg_tokens_per_second",
        "Average tokens generated per second",
        "gauge",
        avg_tps,
    );
    append(
        "rullur_gpu_cache_usage",
        "GPU KV cache usage as a fraction (0.0 - 1.0)",
        "gauge",
        state.engine.gpu_cache_usage() as f64,
    );

    // Serving engine stats (if available)
    if let Some(s) = serving_stats {
        append(
            "rullur_serving_requests_running",
            "Serving engine requests currently running",
            "gauge",
            s.running_requests as f64,
        );
        append(
            "rullur_serving_requests_waiting",
            "Serving engine requests waiting",
            "gauge",
            s.waiting_requests as f64,
        );
        append(
            "rullur_serving_kv_cache_usage",
            "Paged KV cache usage fraction",
            "gauge",
            s.cache_utilization as f64,
        );
    }

    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        "text/plain; version=0.0.4; charset=utf-8"
            .parse()
            .unwrap(),
    );

    (axum::http::StatusCode::OK, headers, output)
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
) -> Result<Json<EmbeddingResponse>, ApiError> {
    let input_texts: Vec<String> = match request.input {
        EmbeddingInput::Single(text) => vec![text],
        EmbeddingInput::Multiple(texts) => texts,
    };

    // Run embedding inference (synchronous for now — embedding models are fast)
    let texts_ref: Vec<&str> = input_texts.iter().map(|s| s.as_str()).collect();
    let embeddings = state.engine.embed(&texts_ref).map_err(|e| {
        ApiError::Internal(format!("Embedding inference failed: {}", e))
    })?;

    let mut total_tokens = 0usize;
    let mut data = Vec::with_capacity(embeddings.len());
    for (idx, embedding) in embeddings.into_iter().enumerate() {
        // Apply Matryoshka dimension slicing if requested
        let embedding = if let Some(target_dim) = request.dimensions {
            if target_dim < embedding.len() {
                embedding[..target_dim].to_vec()
            } else {
                embedding
            }
        } else {
            embedding
        };

        // Token count for usage stats (approximate)
        let token_count = input_texts
            .get(idx)
            .and_then(|t| state.engine.tokenize(t).ok())
            .map(|v| v.len())
            .unwrap_or(0);
        total_tokens += token_count;

        data.push(EmbeddingData {
            object: "embedding".to_string(),
            embedding,
            index: idx,
        });
    }

    Ok(Json(EmbeddingResponse {
        object: "list".to_string(),
        data,
        model: request.model,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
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
        logprobs: request.logprobs,
        constraint,
    };

    // Generate
    let (outputs, prompt_tokens, _generation_time) =
        state.engine.generate(prompt, sampling_params).await?;

    // Build response
    let choices: Vec<CompletionChoice> = outputs
        .into_iter()
        .enumerate()
        .map(|(idx, output)| {
            let logprobs = output.logprobs.map(|probs| {
                serde_json::json!({
                    "token_logprobs": probs,
                })
            });
            CompletionChoice {
                text: output.text,
                index: idx,
                logprobs,
                finish_reason: output.finish_reason,
            }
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
    let mut constraint = request.build_constraint(&vocab);

    // Determine if function calling is active
    let use_functions = request.functions.as_ref().map_or(false, |f| !f.is_empty())
        && !matches!(request.function_call, Some(FunctionCallMode::None));

    let (
        completion_text,
        prompt_tokens,
        completion_tokens,
        function_call,
        finish_reason,
        logprobs,
    ) = if use_functions {
        let functions = request.functions.clone().unwrap();
        let mode = request.function_call.clone().unwrap_or_default();
        let builder = FunctionPromptBuilder::new(functions).with_mode(mode.clone());

        // Build function-aware prompt
        let prompt = builder.build_prompt(&request.messages);

        // For Specific mode, force JSON schema constraint to ensure valid function call output
        if matches!(mode, FunctionCallMode::Specific { .. }) {
            let schema = builder.build_function_call_schema();
            constraint = Some(rullur_executor::ConstraintType::JsonSchema(schema));
        }

        let sampling_params = SamplingParams {
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            n: request.n,
            best_of: None,
            use_beam_search: false,
            stop: request.stop.clone(),
            ignore_eos: false,
            logprobs: request.logprobs,
            constraint,
        };

        let (outputs, prompt_tokens, _generation_time) = state
            .engine
            .generate(prompt, sampling_params)
            .await?;
        let output = outputs.into_iter().next().unwrap_or_default();
        let raw_text = output.text.clone();
        let completion_tokens = output.tokens.len();
        let logprobs = output.logprobs.unwrap_or_default();

        // Parse function call from model output
        let function_call = builder
            .parse_function_call(&raw_text)
            .map_err(|e| ApiError::Internal(e.to_string()))?;

        let finish_reason = if function_call.is_some() {
            "function_call".to_string()
        } else {
            output.finish_reason.unwrap_or_else(|| "stop".to_string())
        };

        // OpenAI behavior: content is empty when a function call is present
        let content = if function_call.is_some() {
            String::new()
        } else {
            raw_text
        };

        (content, prompt_tokens, completion_tokens, function_call, finish_reason, logprobs)
    } else {
        let sampling_params = SamplingParams {
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            n: request.n,
            best_of: None,
            use_beam_search: false,
            stop: request.stop.clone(),
            ignore_eos: false,
            logprobs: request.logprobs,
            constraint,
        };

        let (completion_text, prompt_tokens, completion_tokens, logprobs) = state
            .engine
            .chat_completion(request.messages.clone(), sampling_params)
            .await?;

        (
            completion_text,
            prompt_tokens,
            completion_tokens,
            None,
            "stop".to_string(),
            logprobs,
        )
    };

    // Build response
    let logprobs = if logprobs.is_empty() {
        None
    } else {
        Some(serde_json::json!({
            "content": logprobs.iter().map(|p| serde_json::json!({"logprob": p})).collect::<Vec<_>>(),
        }))
    };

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
                function_call,
            },
            logprobs,
            finish_reason: Some(finish_reason),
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
        logprobs: request.logprobs,
        constraint,
    };

    // Tokenize prompt to get token count for usage stats
    let prompt_tokens = state.engine.tokenize(&prompt).ok().map(|t| t.len()).unwrap_or(0);
    let include_usage = request.stream_options.as_ref().map_or(false, |o| o.include_usage);

    match state.engine.generate_stream(prompt, sampling).await {
        Ok(rx) => {
            let stream = async_stream::stream! {
                let mut rx = rx;
                let mut completion_tokens = 0usize;
                while let Some(token) = rx.recv().await {
                    let text = state.engine.detokenize(&[token.token_id])
                        .unwrap_or_default();
                    completion_tokens += 1;

                    let chunk = serde_json::json!({
                        "id": request_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "text": text,
                            "index": 0,
                            "logprobs": token.logprob,
                            "finish_reason": if token.is_final { Some("stop") } else { None },
                        }]
                    });

                    yield Ok(Event::default().data(chunk.to_string()));

                    if token.is_final {
                        if include_usage {
                            let usage_chunk = serde_json::json!({
                                "id": request_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                }
                            });
                            yield Ok(Event::default().data(usage_chunk.to_string()));
                        }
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
    let mut constraint = request.build_constraint(&vocab);

    // Determine if function calling is active
    let use_functions = request.functions.as_ref().map_or(false, |f| !f.is_empty())
        && !matches!(request.function_call, Some(FunctionCallMode::None));

    let chat_prompt = if use_functions {
        let functions = request.functions.clone().unwrap();
        let mode = request.function_call.clone().unwrap_or_default();
        let builder = FunctionPromptBuilder::new(functions).with_mode(mode.clone());

        // For Specific mode, force JSON schema constraint
        if matches!(mode, FunctionCallMode::Specific { .. }) {
            let schema = builder.build_function_call_schema();
            constraint = Some(rullur_executor::ConstraintType::JsonSchema(schema));
        }

        builder.build_prompt(&request.messages)
    } else {
        match crate::chat_template::ChatTemplate::from_model(&model) {
            Ok(template) => template.apply(&request.messages).unwrap_or_default(),
            Err(_) => request.messages.iter()
                .map(|m| m.content.clone())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    };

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
        logprobs: request.logprobs,
        constraint,
    };

    // Tokenize prompt to get token count for usage stats
    let prompt_tokens = state.engine.tokenize(&chat_prompt).ok().map(|t| t.len()).unwrap_or(0);
    let include_usage = request.stream_options.as_ref().map_or(false, |o| o.include_usage);

    match state.engine.generate_stream(chat_prompt, sampling).await {
        Ok(rx) => {
            let stream = async_stream::stream! {
                let mut rx = rx;
                let mut accumulated_text = String::new();
                let mut completion_tokens = 0usize;
                while let Some(token) = rx.recv().await {
                    let text = state.engine.detokenize(&[token.token_id])
                        .unwrap_or_default();
                    accumulated_text.push_str(&text);
                    completion_tokens += 1;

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
                            "logprobs": token.logprob,
                            "finish_reason": if token.is_final { Some("stop") } else { None },
                        }]
                    });

                    yield Ok(Event::default().data(chunk.to_string()));

                    if token.is_final {
                        // If function calling was active, attempt to parse the accumulated output
                        if use_functions {
                            let functions = request.functions.clone().unwrap();
                            let mode = request.function_call.clone().unwrap_or_default();
                            let builder = FunctionPromptBuilder::new(functions).with_mode(mode);
                            if let Ok(Some(func_call)) = builder.parse_function_call(&accumulated_text) {
                                let func_chunk = serde_json::json!({
                                    "id": request_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "function_call": {
                                                "name": func_call.name,
                                                "arguments": func_call.arguments,
                                            },
                                        },
                                        "finish_reason": "function_call",
                                    }]
                                });
                                yield Ok(Event::default().data(func_chunk.to_string()));
                            }
                        }
                        if include_usage {
                            let usage_chunk = serde_json::json!({
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                }
                            });
                            yield Ok(Event::default().data(usage_chunk.to_string()));
                        }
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
