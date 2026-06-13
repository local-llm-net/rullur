//! HTTP request handlers

use crate::engine::InferenceEngine;
use crate::errors::{ApiError, ApiResult};
use crate::function_calling::{FunctionCallMode, FunctionPromptBuilder};
use crate::models::{
    ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    CompletionChoice, CompletionRequest, CompletionResponse, EmbeddingData, EmbeddingInput,
    EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, GenerateRequest, GenerateResponse,
    HealthResponse, LoRAActivateRequest, LoRAActivateResponse, LoRAListResponse, LoRALoadRequest,
    LoRALoadResponse, LoRAUnloadRequest, LoRAUnloadResponse, MetricsResponse, ModelInfo,
    PromptInput, ReadyResponse, SamplingParams, Usage,
};
use axum::{
    extract::State,
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    Json,
};
use futures::stream::Stream;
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
    pub metrics: crate::metrics_registry::MetricsRegistry,
}

/// Health check handler
pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        version: crate::API_VERSION.to_string(),
        model_loaded: state.engine.has_model(),
    })
}

/// Readiness check handler — distinguishes "server up" from "model loaded and
/// ready to serve traffic". Returns the richer `ReadyResponse` so the vast.ai
/// orchestrator can verify backend, GPU memory headroom, and the v1
/// production-gate fallback count without an extra round trip.
pub async fn health_ready(State(state): State<AppState>) -> Json<ReadyResponse> {
    let model_loaded = state.engine.has_model();
    let fallback_counts = state.engine.fallback_counts();
    let fallback_count: u64 = fallback_counts.values().sum();

    let (gpu_memory_available_mb, gpu_memory_total_mb) = match state.engine.gpu_memory_info() {
        Some((total, free)) => (
            Some((free as u64) / (1024 * 1024)),
            Some((total as u64) / (1024 * 1024)),
        ),
        None => (None, None),
    };

    Json(ReadyResponse {
        ready: model_loaded,
        status: if model_loaded { "ready" } else { "not_ready" }.to_string(),
        version: crate::API_VERSION.to_string(),
        model_loaded,
        backend: Some(format!("{:?}", state.engine.backend_type())),
        model: Some(state.engine.model_name().to_string()),
        gpu_memory_available_mb,
        gpu_memory_total_mb,
        fallback_count,
        fallbacks_by_op: fallback_counts,
    })
}

/// Metrics handler (Prometheus / OpenMetrics text format)
pub async fn prometheus_metrics(
    State(state): State<AppState>,
) -> (axum::http::StatusCode, axum::http::HeaderMap, String) {
    let stats = state.engine.get_stats();
    let serving_stats = state.engine.serving_stats();
    let gpu_cache = state.engine.gpu_cache_usage();
    let gpu_memory_mb = state.engine.gpu_memory_info().map(|(total, free)| {
        (
            (total - free) as u64 / (1024 * 1024),
            total as u64 / (1024 * 1024),
        )
    });
    let fallback_counts = state.engine.fallback_counts();
    let kv_cache_blocks = serving_stats.as_ref().and_then(|s| {
        // Block counts are exposed via cache_utilization for now;
        // ServingEngine TODO: surface absolute used/total via stats.
        let total = s.total_blocks as u64;
        if total == 0 {
            None
        } else {
            let used = (s.cache_utilization * total as f32).round() as u64;
            Some((used, total))
        }
    });
    let prefix_cache_hit_ratio = serving_stats.as_ref().map(|s| s.prefix_cache_hit_ratio);

    state.metrics.update_from_stats(
        &stats,
        serving_stats.as_ref(),
        gpu_cache,
        gpu_memory_mb,
        &fallback_counts,
        kv_cache_blocks,
        prefix_cache_hit_ratio,
    );

    let output = state.metrics.encode();

    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        "text/plain; version=0.0.4; charset=utf-8".parse().unwrap(),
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
    let embeddings = state
        .engine
        .embed(&texts_ref)
        .map_err(|e| ApiError::Internal(format!("Embedding inference failed: {}", e)))?;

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
    let request_id = format!("cmpl-{}", Uuid::new_v4());
    let start = std::time::Instant::now();
    let fallback_before = state.engine.fallback_count_total();

    // Validate request
    request
        .validate()
        .map_err(|e| ApiError::InvalidRequest(e.to_string()))?;

    // Build constraint from request fields
    let vocab = state.engine.vocabulary();
    let constraint = request.build_constraint(&vocab);

    // Extract prompt
    let prompt = match request.prompt {
        PromptInput::Single(p) => p,
        PromptInput::Multiple(prompts) => {
            if prompts.is_empty() {
                return Err(ApiError::InvalidRequest("Empty prompt list".to_string()));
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
        lora_adapter: request.lora_adapter.clone(),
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
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let fallback_delta = state
        .engine
        .fallback_count_total()
        .saturating_sub(fallback_before);
    let finish_reason = choices
        .first()
        .and_then(|c| c.finish_reason.as_deref())
        .unwrap_or("unknown");

    tracing::info!(
        target: "request",
        request_id = %request_id,
        endpoint = "/v1/completions",
        model = %request.model,
        prompt_tokens = prompt_tokens,
        completion_tokens = completion_tokens,
        total_latency_ms = elapsed_ms,
        finish_reason = finish_reason,
        fallback_delta = fallback_delta,
        "completion finished"
    );

    let response = CompletionResponse {
        id: request_id,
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
    let request_id = format!("chatcmpl-{}", Uuid::new_v4());
    let chat_start = std::time::Instant::now();
    let fallback_before = state.engine.fallback_count_total();

    // Validate request (includes empty messages check)
    request
        .validate()
        .map_err(|e| ApiError::InvalidRequest(e.to_string()))?;

    // Build constraint from request fields
    let vocab = state.engine.vocabulary();
    let mut constraint = request.build_constraint(&vocab);

    // Determine if function calling is active
    let use_functions = request.functions.as_ref().is_some_and(|f| !f.is_empty())
        && !matches!(request.function_call, Some(FunctionCallMode::None));

    let (completion_text, prompt_tokens, completion_tokens, function_call, finish_reason, logprobs) =
        if use_functions {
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
                lora_adapter: request.lora_adapter.clone(),
            };

            let (outputs, prompt_tokens, generation_time) =
                state.engine.generate(prompt, sampling_params).await?;
            state
                .metrics
                .request_latency_seconds
                .observe(generation_time);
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

            (
                content,
                prompt_tokens,
                completion_tokens,
                function_call,
                finish_reason,
                logprobs,
            )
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
                lora_adapter: request.lora_adapter.clone(),
            };

            let start = std::time::Instant::now();
            let (completion_text, prompt_tokens, completion_tokens, logprobs) = state
                .engine
                .chat_completion(request.messages.clone(), sampling_params)
                .await?;
            state
                .metrics
                .request_latency_seconds
                .observe(start.elapsed().as_secs_f64());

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

    let elapsed_ms = chat_start.elapsed().as_secs_f64() * 1000.0;
    let fallback_delta = state
        .engine
        .fallback_count_total()
        .saturating_sub(fallback_before);
    tracing::info!(
        target: "request",
        request_id = %request_id,
        endpoint = "/v1/chat/completions",
        model = %request.model,
        prompt_tokens = prompt_tokens,
        completion_tokens = completion_tokens,
        total_latency_ms = elapsed_ms,
        finish_reason = %finish_reason,
        fallback_delta = fallback_delta,
        "chat completion finished"
    );

    let response = ChatCompletionResponse {
        id: request_id,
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

/// Dispatcher for `/v1/chat/completions`. Routes to the streaming handler
/// when `request.stream == true` (SSE per-token), and otherwise to the
/// non-streaming handler (single JSON body). Matches OpenAI's behavior.
///
/// Without this dispatch, rullur ignored the stream flag and always returned
/// a single JSON body — bench_runner's SSE loop never matched `data: ` lines
/// and reported `output_tokens = 0`, collapsing TTFT to total-time. See
/// `docs/findings/FIRST_CROSS_ENGINE_NUMBERS.md`.
pub async fn create_chat_completion_dispatch(
    State(state): State<AppState>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    if request.stream {
        match create_chat_completion_stream(State(state), Json(request)).await {
            Ok(sse) => sse.into_response(),
            Err(e) => e.into_response(),
        }
    } else {
        match create_chat_completion(State(state), Json(request)).await {
            Ok(json) => json.into_response(),
            Err(e) => e.into_response(),
        }
    }
}

/// Dispatcher for `/v1/completions`. Same pattern as the chat-completions
/// dispatcher.
pub async fn create_completion_dispatch(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> Response {
    if request.stream {
        match create_completion_stream(State(state), Json(request)).await {
            Ok(sse) => sse.into_response(),
            Err(e) => e.into_response(),
        }
    } else {
        match create_completion(State(state), Json(request)).await {
            Ok(json) => json.into_response(),
            Err(e) => e.into_response(),
        }
    }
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
    state
        .metrics
        .request_latency_seconds
        .observe(generation_time);

    // Build response
    let response = GenerateResponse {
        request_id: request
            .request_id
            .unwrap_or_else(|| Uuid::new_v4().to_string()),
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
        lora_adapter: request.lora_adapter.clone(),
    };

    // Tokenize prompt to get token count for usage stats
    let prompt_tokens = state
        .engine
        .tokenize(&prompt)
        .ok()
        .map(|t| t.len())
        .unwrap_or(0);
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);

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
    let use_functions = request.functions.as_ref().is_some_and(|f| !f.is_empty())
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
            Err(_) => request
                .messages
                .iter()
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
        lora_adapter: request.lora_adapter.clone(),
    };

    // Tokenize prompt to get token count for usage stats
    let prompt_tokens = state
        .engine
        .tokenize(&chat_prompt)
        .ok()
        .map(|t| t.len())
        .unwrap_or(0);
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);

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

/// Load a LoRA adapter from disk
pub async fn load_lora_adapter(
    State(state): State<AppState>,
    Json(request): Json<LoRALoadRequest>,
) -> ApiResult<Json<LoRALoadResponse>> {
    let path = std::path::Path::new(&request.path);
    match state.engine.load_lora_adapter(path) {
        Ok(name) => Ok(Json(LoRALoadResponse {
            adapter_name: name,
            success: true,
            error: None,
        })),
        Err(e) => Ok(Json(LoRALoadResponse {
            adapter_name: String::new(),
            success: false,
            error: Some(e.to_string()),
        })),
    }
}

/// Unload a LoRA adapter
pub async fn unload_lora_adapter(
    State(state): State<AppState>,
    Json(request): Json<LoRAUnloadRequest>,
) -> ApiResult<Json<LoRAUnloadResponse>> {
    state.engine.unload_lora_adapter(&request.adapter_name);
    Ok(Json(LoRAUnloadResponse { success: true }))
}

/// Activate a LoRA adapter
pub async fn activate_lora_adapter(
    State(state): State<AppState>,
    Json(request): Json<LoRAActivateRequest>,
) -> ApiResult<Json<LoRAActivateResponse>> {
    match state.engine.activate_lora_adapter(&request.adapter_name) {
        Ok(()) => Ok(Json(LoRAActivateResponse {
            success: true,
            error: None,
        })),
        Err(e) => Ok(Json(LoRAActivateResponse {
            success: false,
            error: Some(e.to_string()),
        })),
    }
}

/// List all loaded LoRA adapters
pub async fn list_lora_adapters(
    State(state): State<AppState>,
) -> ApiResult<Json<LoRAListResponse>> {
    let adapters = state.engine.list_lora_adapters();
    let active_adapter = state.engine.current_adapter();
    Ok(Json(LoRAListResponse {
        adapters,
        active_adapter,
    }))
}
