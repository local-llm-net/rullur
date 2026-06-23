//! Serving engine sub-module — split out of the original `serving_engine.rs`.
//!
//! Each sub-file adds an `impl<M: ServableModel> ServingEngine<M>` block.

#![allow(unused_imports)]

use crate::disaggregated::{
    deserialize_kv_blocks, serialize_kv_blocks, DisaggregatedConfig, KvTransferConnector, NodeRole,
};
use crate::lora::{LoRAAdapter, LoRAManager};
use crate::paged_attention::block_manager::RequestId;
use crate::paged_attention::radix_cache::{RadixCache, RadixStats};
use crate::paged_attention::{
    BlockAllocator, CacheConfig, ChunkConfig, ChunkedPrefillScheduler, ContinuousBatcher,
    PagedKVCache, Request,
};
use crate::sampling::{sample_token, SamplingStrategy};
use crate::speculative::{apply_temperature_softmax, sample_categorical};
use crate::structured_generation::{ConstraintType, StructuredGenerator, Vocabulary};
use ndarray::Array2;
use parking_lot::Mutex;
use rullur_core::quantization_turboquant::TurboQuantConfig;
use rullur_core::{DataType, Result, RullurError};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer as HfTokenizer;

use super::{
    compute_logprob, DraftRequestState, GenerationOutput, GenerationParams, InternalRequest,
    ServableModel, ServingEngine, StopReason, StreamToken,
};

impl<M: ServableModel> ServingEngine<M> {
    /// Add a new request to the engine
    ///
    /// Tokenizes the prompt and checks the radix cache for reusable
    /// prefix KV cache blocks before scheduling.
    pub fn add_request(&self, prompt: &str, params: GenerationParams) -> Result<RequestId> {
        let tokens = self
            .tokenizer
            .encode(prompt, false)
            .map(|enc| enc.get_ids().to_vec())
            .unwrap_or_else(|_| prompt.chars().map(|c| c as u32).collect());
        self.add_request_tokens(tokens, params)
    }

    /// Add a request with pre-tokenized input
    ///
    /// Checks the radix cache for prefix matches to reuse KV cache blocks,
    /// reducing redundant prefill computation.
    pub fn add_request_tokens(
        &self,
        tokens: Vec<u32>,
        params: GenerationParams,
    ) -> Result<RequestId> {
        let request_id = RequestId(self.next_request_id.fetch_add(1, Ordering::SeqCst));

        // Decode nodes queue requests locally until KV blocks arrive from prefill nodes
        if self.config.disaggregated_config.as_ref().map(|c| c.role) == Some(NodeRole::Decode) {
            self.pending_decode_requests
                .lock()
                .insert(request_id, (tokens, params));
            return Ok(request_id);
        }

        // Check radix cache for prefix matches
        let (prefix_len, matched_blocks) = self.radix_cache.insert_request(request_id, &tokens)?;

        if prefix_len > 0 {
            // Radix cache hit: fork matched blocks to skip prefill
            println!(
                "Prefix cache hit for request {:?}: {} tokens ({} blocks)",
                request_id,
                prefix_len,
                matched_blocks.len()
            );
            if !matched_blocks.is_empty() {
                self.block_allocator
                    .share_blocks(request_id, &matched_blocks)
                    .ok();
                let remaining = tokens.len() - prefix_len;
                if remaining > 0 {
                    self.block_allocator
                        .append_tokens(request_id, remaining + params.max_tokens)
                        .ok();
                }
            }
        }

        let mut request = Request::new(
            request_id,
            tokens.clone(),
            params.max_tokens,
            params.temperature,
            params.top_p,
        );
        request.prefix_len = prefix_len;

        // Enqueue into exactly one scheduler: the chunked scheduler when
        // enabled (the default, chunk_size > 0), otherwise the continuous
        // batcher. `step()` dispatches chunked XOR continuous, so exactly one
        // is ever driven. Enqueueing into both (the old behavior) left a stale
        // entry in the never-driven `ContinuousBatcher.waiting` on the chunked
        // path, whose `complete_request`/`abort_request` then returned
        // `Request not found` and propagated to a `tracing::error!` per request
        // at teardown (P3 log-hygiene; no correctness impact — see
        // CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md). The old `request.clone()`
        // is no longer needed since only one scheduler receives the request.
        if let Some(ref scheduler) = self.chunked_scheduler {
            scheduler.add_request(request)?;
        } else {
            self.batcher.add_request(request)?;
        }

        // Set KV cache metadata for prefix-hit requests so append starts at the right offset
        if prefix_len > 0 {
            self.kv_cache.set_num_tokens(request_id, prefix_len).ok();
        }

        self.request_states.lock().insert(
            request_id,
            InternalRequest {
                params,
                start_time: Instant::now(),
                first_token_time: None,
                num_generated: 0,
            },
        );

        Ok(request_id)
    }

    /// Cancel a request
    pub fn cancel_request(&self, request_id: RequestId) -> Result<()> {
        if let Some(ref scheduler) = self.chunked_scheduler {
            let _ = scheduler.abort_request(request_id);
        } else {
            self.batcher.abort_request(request_id)?;
        }
        self.generated_tokens.lock().remove(&request_id);

        // Mark as cancelled
        if let Some(state) = self.request_states.lock().remove(&request_id) {
            let output = GenerationOutput {
                request_id,
                tokens: Vec::new(),
                stopped_early: true,
                stop_reason: StopReason::Cancelled,
                time_to_first_token_ms: 0.0,
                total_time_ms: state.start_time.elapsed().as_secs_f64() * 1000.0,
                tokens_per_second: 0.0,
            };
            self.completed.lock().push(output);
        }

        Ok(())
    }

    /// Complete a request with its generated tokens
    pub(super) fn complete_request_with_tokens(
        &self,
        request_id: RequestId,
        tokens: Vec<u32>,
        stop_reason: StopReason,
    ) -> Result<()> {
        // Clean up draft state for speculative decoding
        self.draft_request_states.lock().remove(&request_id);
        if let Some(ref draft_kv) = self.draft_kv_cache {
            let _ = draft_kv.free(request_id);
        }
        if let Some(ref draft_alloc) = self.draft_block_allocator {
            let _ = draft_alloc.free(request_id);
        }

        let state = self.request_states.lock().remove(&request_id);

        if let Some(state) = state {
            let total_time = state.start_time.elapsed().as_secs_f64() * 1000.0;
            let time_to_first = state
                .first_token_time
                .map(|t| (t - state.start_time).as_secs_f64() * 1000.0)
                .unwrap_or(total_time);

            let tokens_per_sec = if total_time > 0.0 {
                state.num_generated as f64 / (total_time / 1000.0)
            } else {
                0.0
            };

            let output = GenerationOutput {
                request_id,
                tokens,
                stopped_early: stop_reason != StopReason::MaxTokens,
                stop_reason,
                time_to_first_token_ms: time_to_first,
                total_time_ms: total_time,
                tokens_per_second: tokens_per_sec,
            };

            self.completed.lock().push(output);
        }

        if let Some(ref scheduler) = self.chunked_scheduler {
            let _ = scheduler.complete_request(request_id);
        } else {
            self.batcher.complete_request(request_id)?;
        }
        self.generated_tokens.lock().remove(&request_id);

        // Remove from radix cache (decrement ref count, enable eviction)
        let _ = self.radix_cache.remove_request(request_id);

        Ok(())
    }

    /// Complete a request
    #[allow(dead_code)]
    pub(super) fn complete_request(
        &self,
        request_id: RequestId,
        stop_reason: StopReason,
    ) -> Result<()> {
        let tokens = if let Some(ref scheduler) = self.chunked_scheduler {
            scheduler
                .get_generated_tokens(request_id)
                .unwrap_or_default()
        } else {
            self.batcher
                .get_generated_tokens(request_id)
                .unwrap_or_default()
        };
        self.complete_request_with_tokens(request_id, tokens, stop_reason)
    }

    /// Check if there are pending requests
    pub fn has_pending(&self) -> bool {
        if let Some(ref scheduler) = self.chunked_scheduler {
            scheduler.num_waiting() > 0 || scheduler.num_running() > 0
        } else {
            self.batcher.num_waiting() > 0 || self.batcher.num_running() > 0
        }
    }

    /// Get number of waiting requests
    pub fn num_waiting(&self) -> usize {
        if let Some(ref scheduler) = self.chunked_scheduler {
            scheduler.num_waiting()
        } else {
            self.batcher.num_waiting()
        }
    }

    /// Get number of running requests
    pub fn num_running(&self) -> usize {
        if let Some(ref scheduler) = self.chunked_scheduler {
            scheduler.num_running()
        } else {
            self.batcher.num_running()
        }
    }

    /// Check for timed-out requests and cancel them.
    /// Returns the number of requests cancelled due to timeout.
    pub fn check_timeouts(&self) -> usize {
        let timeout = std::time::Duration::from_secs(self.config.request_timeout_secs);
        let _now = Instant::now();
        let mut timed_out = Vec::new();

        {
            let states = self.request_states.lock();
            for (req_id, state) in states.iter() {
                if state.start_time.elapsed() > timeout {
                    timed_out.push(*req_id);
                }
            }
        }

        for req_id in &timed_out {
            tracing::warn!(
                "Request {:?} timed out after {:?}, cancelling",
                req_id,
                timeout
            );
            let _ = self.cancel_request(*req_id);
            let _ = self.complete_request_with_tokens(
                *req_id,
                self.batcher
                    .get_generated_tokens(*req_id)
                    .unwrap_or_default(),
                StopReason::Timeout,
            );
        }

        timed_out.len()
    }

    /// Get completed outputs
    pub fn get_completed(&self) -> Vec<GenerationOutput> {
        std::mem::take(&mut *self.completed.lock())
    }
}
