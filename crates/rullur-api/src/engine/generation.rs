//! Inference engine sub-module — split out of the original `engine.rs`.
//!
//! Each sub-file adds an `impl InferenceEngine` block. Private helpers are
//! `pub(super)` so siblings and `mod.rs` can call them.

#![allow(unused_imports)]

use crate::errors::{ApiError, ApiResult};
use crate::models::{GenerateOutput, SamplingParams};
use ndarray::Array2;
use rullur_core::{Backend, BackendType, DataType};
use rullur_cpu::CpuBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclId;
use rullur_distributed::{DistributedBackend, HybridParallelManager, ParallelConfig, ProcessGroup};
use rullur_executor::serving_engine::StopReason as ServingStopReason;
use rullur_executor::{
    EngineStats as ServingEngineStats, GenerationOutput, GenerationParams, InferenceSession,
    LoRAAdapter, PagedKVCache, SamplingStrategy, ServableModel, ServingConfig, ServingEngine,
    SpeculativeConfig, SpeculativeGenerator, StreamToken, Vocabulary,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{
    map_backend_selection, BackendSelection, DistributedInitResult, EngineStats,
    ExecutorStreamEvent, GenerationRequest, GenerationResult, InferenceEngine, LayerBoundary,
    PendingRequest, SessionBackedModel,
};

impl InferenceEngine {
    /// Generate text from a prompt (non-streaming)
    pub async fn generate(
        &self,
        prompt: String,
        params: SamplingParams,
    ) -> ApiResult<(Vec<GenerateOutput>, usize, f64)> {
        let start = Instant::now();

        {
            let mut stats = self.stats.write();
            stats.num_running += 1;
        }

        let encoding = self
            .tokenizer
            .encode(prompt.clone(), false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
        let prompt_len = prompt_tokens.len();

        if !self.has_model() {
            if !self.allow_placeholder {
                return Err(ApiError::ServiceUnavailable(
                    "No model is loaded; start the server with a model config or explicitly enable placeholder mode".to_string(),
                ));
            }

            let generated_text = format!("[Placeholder] {}", prompt);
            let generated_encoding = self
                .tokenizer
                .encode(generated_text.as_str(), false)
                .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

            let output = GenerateOutput {
                text: generated_text,
                tokens: generated_encoding.get_ids().to_vec(),
                finish_reason: Some("length".to_string()),
                logprobs: None,
            };

            let elapsed = start.elapsed().as_secs_f64();

            {
                let mut stats = self.stats.write();
                stats.num_running = stats.num_running.saturating_sub(1);
                stats.requests_completed += 1;
                stats.total_generation_time += elapsed;
            }

            return Ok((vec![output], prompt_len, elapsed));
        }

        // Try speculative decoding for single non-streaming requests when draft model is available
        if let Some(ref spec) = self.speculative {
            if params.n == 1 && params.constraint.is_none() {
                let strategy = if params.temperature <= 0.01 || params.top_p >= 1.0 {
                    SamplingStrategy::Greedy
                } else {
                    SamplingStrategy::TopP {
                        p: params.top_p,
                        temperature: params.temperature,
                    }
                };

                let stop_tokens: Vec<u32> = {
                    let mut stops = vec![self.eos_token_id];
                    stops.extend(&self.additional_eos_token_ids);
                    stops
                };

                let mut generator = spec.lock();
                match generator.generate(&prompt_tokens, params.max_tokens, &strategy, &stop_tokens)
                {
                    Ok(all_tokens) => {
                        let generated_tokens = &all_tokens[prompt_len..];
                        let decoded = self
                            .tokenizer
                            .decode(generated_tokens, false)
                            .unwrap_or_default();

                        let elapsed = start.elapsed().as_secs_f64();
                        {
                            let mut stats = self.stats.write();
                            stats.num_running = stats.num_running.saturating_sub(1);
                            stats.requests_completed += 1;
                            stats.total_generation_time += elapsed;
                            stats.total_tokens_generated += generated_tokens.len() as u64;
                            stats.prompt_tokens_processed += prompt_len as u64;
                        }

                        let output = GenerateOutput {
                            text: decoded,
                            tokens: generated_tokens.to_vec(),
                            finish_reason: Some("stop".to_string()),
                            logprobs: None,
                        };
                        return Ok((vec![output], prompt_len, elapsed));
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Speculative decoding failed, falling back to serving engine: {}",
                            e
                        );
                    }
                }
            }
        }

        // Tokenize stop sequences (if any)
        let stop_sequences: Vec<Vec<u32>> = if let Some(ref stops) = params.stop {
            stops
                .iter()
                .map(|s| {
                    self.tokenizer
                        .encode(s.as_str(), false)
                        .map(|enc| enc.get_ids().to_vec())
                        .unwrap_or_default()
                })
                .filter(|seq| !seq.is_empty())
                .collect()
        } else {
            Vec::new()
        };

        // Submit request to serving engine via channel
        let (tx, rx) = tokio::sync::oneshot::channel();

        let request = GenerationRequest {
            prompt_tokens: prompt_tokens.clone(),
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            logprobs: params.logprobs.unwrap_or(0),
            constraint: params.constraint,
            lora_adapter: params.lora_adapter.clone(),
            stop_sequences,
            result_tx: tx,
            stream_tx: None,
        };

        if let Some(ref request_tx) = self.request_tx {
            request_tx
                .send(request)
                .map_err(|e| ApiError::Internal(format!("Failed to submit request: {}", e)))?;
        } else {
            return Err(ApiError::Internal(
                "No serving engine available".to_string(),
            ));
        }

        // Wait for response
        let response = rx
            .await
            .map_err(|_| ApiError::Internal("Request channel closed".to_string()))?;

        let elapsed = start.elapsed().as_secs_f64();

        // Decode tokens
        let decoded = self
            .tokenizer
            .decode(&response.tokens, false)
            .unwrap_or_default();

        let output = GenerateOutput {
            text: decoded,
            tokens: response.tokens,
            finish_reason: Some(response.finish_reason),
            logprobs: if response.logprobs.is_empty() {
                None
            } else {
                Some(response.logprobs)
            },
        };

        {
            let mut stats = self.stats.write();
            stats.num_running = stats.num_running.saturating_sub(1);
            stats.requests_completed += 1;
            stats.total_generation_time += elapsed;
            stats.total_tokens_generated += output.tokens.len() as u64;
            stats.prompt_tokens_processed += prompt_len as u64;
        }

        Ok((vec![output], prompt_len, elapsed))
    }

    /// Generate streaming tokens via channel
    ///
    /// Submits the request to the serving engine and returns a channel
    /// that receives tokens as they are generated.
    pub async fn generate_stream(
        &self,
        prompt: String,
        params: SamplingParams,
    ) -> ApiResult<mpsc::Receiver<ExecutorStreamEvent>> {
        let encoding = self
            .tokenizer
            .encode(prompt.clone(), false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();

        if !self.has_model() {
            if !self.allow_placeholder {
                return Err(ApiError::ServiceUnavailable(
                    "No model is loaded; start the server with a model config or explicitly enable placeholder mode".to_string(),
                ));
            }

            let (tx, rx) = mpsc::channel(32);
            let placeholder_text = format!("[Placeholder streaming] {}", prompt);
            let tokenizer = self.tokenizer.clone();
            tokio::spawn(async move {
                if let Ok(encoding) = tokenizer.encode(placeholder_text.as_str(), false) {
                    let tokens = encoding.get_ids();
                    for (i, &token_id) in tokens.iter().enumerate() {
                        let text = tokenizer.decode(&[token_id], false).unwrap_or_default();
                        let is_final = i == tokens.len() - 1;
                        let event = ExecutorStreamEvent {
                            token_id,
                            text,
                            position: i,
                            is_final,
                            logprob: None,
                        };
                        if tx.send(event).await.is_err() {
                            break;
                        }
                    }
                }
            });
            return Ok(rx);
        }

        // Tokenize stop sequences (if any)
        let stop_sequences: Vec<Vec<u32>> = if let Some(ref stops) = params.stop {
            stops
                .iter()
                .map(|s| {
                    self.tokenizer
                        .encode(s.as_str(), false)
                        .map(|enc| enc.get_ids().to_vec())
                        .unwrap_or_default()
                })
                .filter(|seq| !seq.is_empty())
                .collect()
        } else {
            Vec::new()
        };

        // Real streaming: create a channel and pass the sender to the step loop
        let (stream_tx, stream_rx) = mpsc::channel(32);
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();

        let request = GenerationRequest {
            prompt_tokens,
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            logprobs: params.logprobs.unwrap_or(0),
            constraint: params.constraint,
            lora_adapter: params.lora_adapter.clone(),
            stop_sequences,
            result_tx,
            stream_tx: Some(stream_tx),
        };

        if let Some(ref request_tx) = self.request_tx {
            request_tx.send(request).map_err(|e| {
                ApiError::Internal(format!("Failed to submit streaming request: {}", e))
            })?;
        } else {
            return Err(ApiError::Internal(
                "No serving engine available".to_string(),
            ));
        }

        // Spawn a task that waits for the final result and detokenizes stream tokens
        let tokenizer = self.tokenizer.clone();
        tokio::spawn(async move {
            // Wait for the final result (needed to clean up the request)
            if let Ok(result) = result_rx.await {
                tracing::debug!(
                    "Streaming request completed: {} tokens, reason: {}",
                    result.tokens.len(),
                    result.finish_reason
                );
            }
            // The stream_rx is returned to the caller — they'll read tokens
            // as they arrive from the step loop via stream_tx
            let _ = tokenizer; // suppress unused warning
        });

        Ok(stream_rx)
    }

    /// Generate chat completion
    pub async fn chat_completion(
        &self,
        messages: Vec<crate::models::ChatMessage>,
        params: SamplingParams,
    ) -> ApiResult<(String, usize, usize, Vec<f32>)> {
        let template = crate::chat_template::ChatTemplate::from_model(&self.model_name)
            .unwrap_or_else(|_| {
                tracing::warn!(
                    "Could not auto-detect chat template, using LLaMA-2 format as fallback"
                );
                crate::chat_template::ChatTemplate::llama2()
            });

        let prompt = template.apply(&messages)?;

        let (outputs, prompt_tokens, _) = self.generate(prompt, params).await?;

        let completion_text = outputs.first().map(|o| o.text.clone()).unwrap_or_default();
        let completion_tokens = outputs.first().map(|o| o.tokens.len()).unwrap_or(0);
        let logprobs = outputs
            .first()
            .and_then(|o| o.logprobs.clone())
            .unwrap_or_default();

        Ok((completion_text, prompt_tokens, completion_tokens, logprobs))
    }
}
