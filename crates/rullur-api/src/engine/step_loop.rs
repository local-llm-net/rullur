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
    /// Background step loop that drives the serving engine (blocking thread).
    ///
    /// Runs on a dedicated OS thread via `tokio::task::spawn_blocking` to avoid
    /// Tokio scheduler interference and enable true CPU-GPU overlap.
    pub(super) fn run_step_loop_blocking(
        engine: Arc<ServingEngine<SessionBackedModel>>,
        backend: Arc<dyn Backend>,
        mut request_rx: mpsc::UnboundedReceiver<GenerationRequest>,
        shutdown_flag: Arc<std::sync::atomic::AtomicBool>,
    ) {
        #[allow(unused_imports)]
        use rullur_executor::GenerationParams;

        // Track pending requests by request_id
        let pending: Arc<parking_lot::Mutex<std::collections::HashMap<u64, PendingRequest>>> =
            Arc::new(parking_lot::Mutex::new(std::collections::HashMap::new()));

        // Timeout check interval
        let timeout_check_interval = std::time::Duration::from_secs(1);
        let mut last_timeout_check = std::time::Instant::now();

        loop {
            // Check for shutdown
            if shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                tracing::info!(
                    "Step loop shutting down, draining {} remaining requests",
                    pending.lock().len()
                );
                // Drain remaining completed requests
                for output in engine.get_completed() {
                    let rid = output.request_id.0;
                    if let Some(pending_req) = pending.lock().remove(&rid) {
                        let finish_reason = match output.stop_reason {
                            ServingStopReason::MaxTokens => "length".to_string(),
                            ServingStopReason::EndOfSequence => "stop".to_string(),
                            ServingStopReason::StopSequence => "stop".to_string(),
                            ServingStopReason::Cancelled => "cancel".to_string(),
                            ServingStopReason::Timeout => "timeout".to_string(),
                        };
                        let _ = pending_req.result_tx.send(GenerationResult {
                            tokens: output.tokens,
                            finish_reason,
                            logprobs: pending_req.logprobs,
                        });
                    }
                }
                break;
            }

            // Enforce request timeouts periodically
            if last_timeout_check.elapsed() >= timeout_check_interval {
                let cancelled = engine.check_timeouts();
                if cancelled > 0 {
                    tracing::info!("Cancelled {} timed-out requests", cancelled);
                }
                last_timeout_check = std::time::Instant::now();
            }

            // If no pending work, block waiting for a new request instead of busy-polling.
            let has_work = engine.has_pending() || !pending.lock().is_empty();
            if !has_work {
                match request_rx.blocking_recv() {
                    Some(req) => {
                        Self::handle_generation_request(&engine, &pending, req);
                    }
                    None => break, // channel closed
                }
                // Fall through to step the engine with this new request
            } else {
                // Drain any additional requests that arrived while we were stepping
                while let Ok(req) = request_rx.try_recv() {
                    Self::handle_generation_request(&engine, &pending, req);
                }
            }

            // Step the engine
            match engine.step() {
                Ok(tokens) => {
                    for stream_token in tokens {
                        let rid = stream_token.request_id.0;
                        let mut pending_guard = pending.lock();
                        if let Some(pending_req) = pending_guard.get_mut(&rid) {
                            if let Some(lp) = stream_token.logprob {
                                pending_req.logprobs.push(lp);
                            }
                            if let Some(ref stx) = pending_req.stream_tx {
                                let _ = stx.try_send(ExecutorStreamEvent {
                                    token_id: stream_token.token,
                                    text: String::new(),
                                    position: pending_req.position,
                                    is_final: stream_token.is_final,
                                    logprob: stream_token.logprob,
                                });
                            }
                            pending_req.position += 1;
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("Step error: {}", e);
                }
            }

            // Check for completed requests
            for output in engine.get_completed() {
                let rid = output.request_id.0;
                // Release the GPU KV cache slot (no-op for backends without slots)
                if let Err(e) = backend.release_request_state(rid) {
                    tracing::warn!("Failed to release backend state for request {}: {}", rid, e);
                }
                if let Some(pending_req) = pending.lock().remove(&rid) {
                    let finish_reason = match output.stop_reason {
                        ServingStopReason::MaxTokens => "length".to_string(),
                        ServingStopReason::EndOfSequence => "stop".to_string(),
                        ServingStopReason::StopSequence => "stop".to_string(),
                        ServingStopReason::Cancelled => "cancel".to_string(),
                        ServingStopReason::Timeout => "timeout".to_string(),
                    };

                    // For non-streaming requests, send the full result
                    let _ = pending_req.result_tx.send(GenerationResult {
                        tokens: output.tokens,
                        finish_reason,
                        logprobs: pending_req.logprobs.clone(),
                    });
                }
            }

            // Small sleep to avoid tight-spinning when there is pending work
            // but no requests are completing (e.g., long-running generation).
            if engine.has_pending() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    /// Helper to add a generation request to the serving engine from the step loop.
    pub(super) fn handle_generation_request(
        engine: &Arc<ServingEngine<SessionBackedModel>>,
        pending: &Arc<parking_lot::Mutex<std::collections::HashMap<u64, PendingRequest>>>,
        mut req: GenerationRequest,
    ) {
        use rullur_executor::GenerationParams;

        let params = GenerationParams {
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: 0,
            stop_sequences: req.stop_sequences,
            stream: req.stream_tx.is_some(),
            constraint: req.constraint.take(),
            logprobs: req.logprobs,
            lora_adapter: req.lora_adapter.clone(),
        };

        let stream_tx = req.stream_tx.take();
        match engine.add_request_tokens(req.prompt_tokens, params) {
            Ok(rid) => {
                pending.lock().insert(
                    rid.0,
                    PendingRequest {
                        result_tx: req.result_tx,
                        stream_tx,
                        position: 0,
                        logprobs: Vec::new(),
                    },
                );
            }
            Err(e) => {
                tracing::warn!("Failed to add request: {}", e);
                let _ = req.result_tx.send(GenerationResult {
                    tokens: Vec::new(),
                    finish_reason: "error".to_string(),
                    logprobs: Vec::new(),
                });
            }
        }
    }
}
