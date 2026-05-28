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

/// Engine statistics
#[derive(Debug, Clone)]
pub struct EngineStats {
    /// Total requests submitted
    pub total_requests: u64,
    /// Completed requests
    pub completed_requests: u64,
    /// Failed requests
    pub failed_requests: u64,
    /// Waiting requests
    pub waiting_requests: u64,
    /// Running requests
    pub running_requests: u64,
    /// Total prompt tokens processed
    pub total_prompt_tokens: u64,
    /// Total tokens generated
    pub total_generated_tokens: u64,
    /// Average latency in ms
    pub avg_latency_ms: f64,
    /// KV cache utilization (0.0–1.0)
    pub cache_utilization: f32,
    /// Total KV cache blocks allocated to this engine.
    pub total_blocks: u32,
    /// Radix prefix-cache hit ratio (0.0–1.0). 0.0 when no requests have run.
    pub prefix_cache_hit_ratio: f32,
}

impl<M: ServableModel> ServingEngine<M> {
    /// Get engine statistics
    pub fn stats(&self) -> EngineStats {
        let (
            total_requests,
            completed_requests,
            failed_requests,
            total_prompt_tokens,
            total_generated_tokens,
            avg_latency_ms,
        );
        let (waiting_requests, running_requests);

        if let Some(ref scheduler) = self.chunked_scheduler {
            let s = scheduler.stats();
            total_requests = s.prefill_chunks + s.decode_steps;
            completed_requests = s.decode_steps;
            failed_requests = 0;
            total_prompt_tokens = s.prefill_chunks * s.avg_chunk_size as u64;
            total_generated_tokens = s.decode_steps;
            avg_latency_ms = 0.0;
            waiting_requests = scheduler.num_waiting() as u64;
            running_requests = scheduler.num_running() as u64;
        } else {
            let s = self.batcher.stats();
            total_requests = s.total_requests;
            completed_requests = s.completed_requests;
            failed_requests = s.failed_requests;
            total_prompt_tokens = s.total_prompt_tokens;
            total_generated_tokens = s.total_generated_tokens;
            avg_latency_ms = s.avg_latency_ms;
            waiting_requests = self.batcher.num_waiting() as u64;
            running_requests = self.batcher.num_running() as u64;
        }

        let cache_utilization = self.block_allocator.utilization();
        let total_blocks = self.block_allocator.num_total_blocks() as u32;
        let prefix_cache_hit_ratio = self.radix_cache.stats().cache_hit_rate() as f32;

        EngineStats {
            total_requests,
            completed_requests,
            failed_requests,
            waiting_requests,
            running_requests,
            total_prompt_tokens,
            total_generated_tokens,
            avg_latency_ms,
            cache_utilization,
            total_blocks,
            prefix_cache_hit_ratio,
        }
    }

    /// Get radix cache statistics (prefix cache hit rates)
    pub fn radix_stats(&self) -> RadixStats {
        self.radix_cache.stats()
    }

    /// Evict stale radix cache entries
    pub fn evict_radix_cache(&self, max_age: std::time::Duration) -> usize {
        self.radix_cache.evict_lru(max_age)
    }
}
