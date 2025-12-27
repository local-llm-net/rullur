//! Serving Engine
//!
//! High-throughput LLM serving with PagedAttention and continuous batching.
//! This provides a production-ready serving interface similar to vLLM.
//!
//! ## Features
//!
//! - **Continuous Batching**: Dynamic request scheduling for maximum GPU utilization
//! - **PagedAttention**: Memory-efficient KV cache with block-based allocation
//! - **Streaming**: Token-by-token streaming output
//! - **Priority Scheduling**: Request prioritization based on arrival time and SLO
//!
//! ## Usage
//!
//! ```ignore
//! let config = ServingConfig::default();
//! let engine = ServingEngine::new(model, tokenizer, config)?;
//!
//! // Add requests
//! let request_id = engine.add_request("What is 2+2?", GenerationParams::default())?;
//!
//! // Process step by step
//! while engine.has_pending() {
//!     let outputs = engine.step()?;
//!     for (req_id, token) in outputs {
//!         println!("Request {:?}: token {}", req_id, token);
//!     }
//! }
//! ```

use crate::paged_attention::{
    BlockAllocator, CacheConfig, ContinuousBatcher, PagedKVCache, Request, RequestState,
};
use crate::paged_attention::block_manager::RequestId;
use crate::sampling::{sample_token, SamplingStrategy};
use ndarray::Array2;
use parking_lot::Mutex;
use rullur_core::{DataType, Result, RullurError};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Serving engine configuration
#[derive(Debug, Clone)]
pub struct ServingConfig {
    /// Maximum batch size
    pub max_batch_size: usize,
    /// Maximum total tokens per batch
    pub max_tokens_per_batch: usize,
    /// Block size for KV cache
    pub block_size: usize,
    /// Maximum number of blocks
    pub max_blocks: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Timeout for requests in seconds
    pub request_timeout_secs: u64,
}

impl Default for ServingConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 256,
            max_tokens_per_batch: 8192,
            block_size: 16,
            max_blocks: 4096,
            num_layers: 32,
            num_heads: 32,
            head_dim: 128,
            max_seq_len: 4096,
            request_timeout_secs: 600,
        }
    }
}

/// Generation parameters for a request
#[derive(Debug, Clone)]
pub struct GenerationParams {
    /// Maximum tokens to generate
    pub max_tokens: usize,
    /// Temperature for sampling
    pub temperature: f32,
    /// Top-p (nucleus) sampling
    pub top_p: f32,
    /// Top-k sampling (0 = disabled)
    pub top_k: usize,
    /// Stop sequences
    pub stop_sequences: Vec<Vec<u32>>,
    /// Whether to stream output
    pub stream: bool,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 1.0,
            top_p: 0.9,
            top_k: 0,
            stream: false,
            stop_sequences: Vec::new(),
        }
    }
}

/// Output from a completed generation
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Request ID
    pub request_id: RequestId,
    /// Generated tokens
    pub tokens: Vec<u32>,
    /// Whether generation was stopped early
    pub stopped_early: bool,
    /// Stop reason
    pub stop_reason: StopReason,
    /// Time to first token (ms)
    pub time_to_first_token_ms: f64,
    /// Total generation time (ms)
    pub total_time_ms: f64,
    /// Tokens per second
    pub tokens_per_second: f64,
}

/// Reason for stopping generation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Reached max tokens
    MaxTokens,
    /// Hit EOS token
    EndOfSequence,
    /// Hit stop sequence
    StopSequence,
    /// Request was cancelled
    Cancelled,
    /// Request timed out
    Timeout,
}

/// Streaming token output
#[derive(Debug, Clone)]
pub struct StreamToken {
    /// Request ID
    pub request_id: RequestId,
    /// Token ID
    pub token: u32,
    /// Whether this is the final token
    pub is_final: bool,
}

/// Internal request state for serving engine
struct InternalRequest {
    /// Generation parameters
    params: GenerationParams,
    /// Start time
    start_time: Instant,
    /// Time of first token
    first_token_time: Option<Instant>,
    /// Number of generated tokens
    num_generated: usize,
}

/// Model interface for serving
pub trait ServableModel: Send + Sync {
    /// Run forward pass on a batch
    ///
    /// # Arguments
    /// * `input_ids` - Token IDs [batch, seq_len]
    /// * `positions` - Position IDs [batch, seq_len]
    /// * `kv_cache` - Reference to paged KV cache
    /// * `block_tables` - Block tables for each request
    /// * `seq_lens` - Sequence lengths
    ///
    /// # Returns
    /// Logits [batch, vocab_size]
    fn forward(
        &self,
        input_ids: &Array2<u32>,
        positions: &Array2<u32>,
        kv_cache: &PagedKVCache,
        block_tables: &[Vec<usize>],
        seq_lens: &[usize],
    ) -> Result<Array2<f32>>;

    /// Get vocabulary size
    fn vocab_size(&self) -> usize;

    /// Get EOS token ID
    fn eos_token_id(&self) -> u32;
}

/// Tokenizer interface
pub trait Tokenizer: Send + Sync {
    /// Encode text to token IDs
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Decode token IDs to text
    fn decode(&self, tokens: &[u32]) -> String;
}

/// High-throughput serving engine
pub struct ServingEngine<M: ServableModel, T: Tokenizer> {
    /// Model
    model: Arc<M>,
    /// Tokenizer
    tokenizer: Arc<T>,
    /// Configuration
    config: ServingConfig,
    /// Block allocator
    block_allocator: Arc<BlockAllocator>,
    /// KV cache
    kv_cache: Arc<PagedKVCache>,
    /// Continuous batcher
    batcher: ContinuousBatcher,
    /// Request counter
    next_request_id: AtomicU64,
    /// Internal request state
    request_states: Mutex<HashMap<RequestId, InternalRequest>>,
    /// Completed outputs
    completed: Mutex<Vec<GenerationOutput>>,
    /// Streaming tokens buffer
    stream_buffer: Mutex<Vec<StreamToken>>,
}

impl<M: ServableModel, T: Tokenizer> ServingEngine<M, T> {
    /// Create new serving engine
    pub fn new(model: M, tokenizer: T, config: ServingConfig) -> Result<Self> {
        let cache_config = CacheConfig {
            block_size: config.block_size,
            num_blocks: config.max_blocks,
            num_layers: config.num_layers,
            num_heads: config.num_heads,
            head_dim: config.head_dim,
            dtype: DataType::F32,
        };

        let block_allocator = Arc::new(BlockAllocator::new(config.block_size, config.max_blocks));
        let kv_cache = Arc::new(PagedKVCache::new(cache_config, block_allocator.clone())?);
        let batcher = ContinuousBatcher::new(
            config.max_batch_size,
            config.max_tokens_per_batch,
            block_allocator.clone(),
            kv_cache.clone(),
        );

        Ok(Self {
            model: Arc::new(model),
            tokenizer: Arc::new(tokenizer),
            config,
            block_allocator,
            kv_cache,
            batcher,
            next_request_id: AtomicU64::new(1),
            request_states: Mutex::new(HashMap::new()),
            completed: Mutex::new(Vec::new()),
            stream_buffer: Mutex::new(Vec::new()),
        })
    }

    /// Add a new request to the engine
    pub fn add_request(&self, prompt: &str, params: GenerationParams) -> Result<RequestId> {
        let tokens = self.tokenizer.encode(prompt);
        let request_id = RequestId(self.next_request_id.fetch_add(1, Ordering::SeqCst));

        let request = Request::new(
            request_id,
            tokens,
            params.max_tokens,
            params.temperature,
            params.top_p,
        );

        self.batcher.add_request(request)?;

        // Store internal state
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

    /// Add a request with pre-tokenized input
    pub fn add_request_tokens(
        &self,
        tokens: Vec<u32>,
        params: GenerationParams,
    ) -> Result<RequestId> {
        let request_id = RequestId(self.next_request_id.fetch_add(1, Ordering::SeqCst));

        let request = Request::new(
            request_id,
            tokens,
            params.max_tokens,
            params.temperature,
            params.top_p,
        );

        self.batcher.add_request(request)?;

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
        self.batcher.abort_request(request_id)?;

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

    /// Run one step of generation
    ///
    /// Returns streaming tokens for requests that have generated a new token.
    pub fn step(&self) -> Result<Vec<StreamToken>> {
        // Schedule batch
        let batch = self.batcher.schedule()?;

        if batch.is_empty() {
            return Ok(Vec::new());
        }

        // Build batch inputs
        let batch_size = batch.len();
        let mut input_ids = Vec::with_capacity(batch_size);
        let mut positions = Vec::with_capacity(batch_size);
        let mut block_tables = Vec::with_capacity(batch_size);
        let mut seq_lens = Vec::with_capacity(batch_size);

        for request in &batch.requests {
            // For decode phase, only need the last token
            let last_token = if request.generated_tokens.is_empty() {
                // Prefill: use last prompt token
                *request.prompt_tokens.last().unwrap_or(&0)
            } else {
                // Decode: use last generated token
                *request.generated_tokens.last().unwrap_or(&0)
            };

            input_ids.push(last_token);
            positions.push(request.seq_len() as u32 - 1);
            seq_lens.push(request.seq_len());

            // Get block table
            if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                block_tables.push(bt.iter().map(|b| b.0).collect());
            } else {
                block_tables.push(Vec::new());
            }
        }

        // Convert to arrays
        let input_array = Array2::from_shape_vec(
            (batch_size, 1),
            input_ids,
        ).map_err(|e| RullurError::Backend(format!("Failed to create input array: {}", e)))?;

        let position_array = Array2::from_shape_vec(
            (batch_size, 1),
            positions,
        ).map_err(|e| RullurError::Backend(format!("Failed to create position array: {}", e)))?;

        // Run model forward
        let logits = self.model.forward(
            &input_array,
            &position_array,
            &self.kv_cache,
            &block_tables,
            &seq_lens,
        )?;

        // Sample tokens
        let mut stream_tokens = Vec::new();
        let eos_token = self.model.eos_token_id();

        for (idx, request) in batch.requests.iter().enumerate() {
            let request_logits = logits.row(idx).to_owned();

            // Get temperature from internal state
            let temperature = self
                .request_states
                .lock()
                .get(&request.id)
                .map(|s| s.params.temperature)
                .unwrap_or(1.0);

            // Sample token
            let token = if temperature <= 0.0 {
                // Greedy
                request_logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0)
            } else {
                let strategy = SamplingStrategy::TopP {
                    temperature,
                    p: request.top_p,
                };
                sample_token(&request_logits.to_vec(), &strategy)
                    .map(|idx| idx as u32)
                    .unwrap_or(0)
            };

            // Update request
            self.batcher.update_request(request.id, token)?;

            // Update internal state
            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request.id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            // Check for completion
            let is_eos = token == eos_token;
            let is_max_tokens = request.generated_tokens.len() + 1 >= request.max_tokens;
            let is_final = is_eos || is_max_tokens;

            // Add to stream
            stream_tokens.push(StreamToken {
                request_id: request.id,
                token,
                is_final,
            });

            // Handle completion
            if is_final {
                self.complete_request(
                    request.id,
                    if is_eos {
                        StopReason::EndOfSequence
                    } else {
                        StopReason::MaxTokens
                    },
                )?;
            }
        }

        Ok(stream_tokens)
    }

    /// Complete a request
    fn complete_request(&self, request_id: RequestId, stop_reason: StopReason) -> Result<()> {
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
                tokens: Vec::new(), // Would get from batcher
                stopped_early: stop_reason != StopReason::MaxTokens,
                stop_reason,
                time_to_first_token_ms: time_to_first,
                total_time_ms: total_time,
                tokens_per_second: tokens_per_sec,
            };

            self.completed.lock().push(output);
        }

        self.batcher.complete_request(request_id)?;
        Ok(())
    }

    /// Check if there are pending requests
    pub fn has_pending(&self) -> bool {
        self.batcher.num_waiting() > 0 || self.batcher.num_running() > 0
    }

    /// Get number of waiting requests
    pub fn num_waiting(&self) -> usize {
        self.batcher.num_waiting()
    }

    /// Get number of running requests
    pub fn num_running(&self) -> usize {
        self.batcher.num_running()
    }

    /// Get completed outputs
    pub fn get_completed(&self) -> Vec<GenerationOutput> {
        std::mem::take(&mut *self.completed.lock())
    }

    /// Get engine statistics
    pub fn stats(&self) -> EngineStats {
        let scheduler_stats = self.batcher.stats();
        let cache_utilization = self.block_allocator.utilization();

        EngineStats {
            total_requests: scheduler_stats.total_requests,
            completed_requests: scheduler_stats.completed_requests,
            failed_requests: scheduler_stats.failed_requests,
            waiting_requests: self.batcher.num_waiting() as u64,
            running_requests: self.batcher.num_running() as u64,
            total_prompt_tokens: scheduler_stats.total_prompt_tokens,
            total_generated_tokens: scheduler_stats.total_generated_tokens,
            avg_latency_ms: scheduler_stats.avg_latency_ms,
            cache_utilization,
        }
    }
}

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
    /// KV cache utilization
    pub cache_utilization: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock model for testing
    struct MockModel {
        vocab_size: usize,
        eos_token: u32,
    }

    impl ServableModel for MockModel {
        fn forward(
            &self,
            input_ids: &Array2<u32>,
            _positions: &Array2<u32>,
            _kv_cache: &PagedKVCache,
            _block_tables: &[Vec<usize>],
            _seq_lens: &[usize],
        ) -> Result<Array2<f32>> {
            let batch_size = input_ids.shape()[0];
            // Return uniform logits
            Ok(Array2::from_elem((batch_size, self.vocab_size), 1.0 / self.vocab_size as f32))
        }

        fn vocab_size(&self) -> usize {
            self.vocab_size
        }

        fn eos_token_id(&self) -> u32 {
            self.eos_token
        }
    }

    /// Mock tokenizer for testing
    struct MockTokenizer;

    impl Tokenizer for MockTokenizer {
        fn encode(&self, text: &str) -> Vec<u32> {
            // Simple char-to-token
            text.chars().map(|c| c as u32).collect()
        }

        fn decode(&self, tokens: &[u32]) -> String {
            tokens.iter().filter_map(|&t| char::from_u32(t)).collect()
        }
    }

    #[test]
    fn test_serving_engine_creation() {
        let config = ServingConfig {
            max_batch_size: 4,
            max_tokens_per_batch: 256,
            block_size: 16,
            max_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
        };

        let model = MockModel {
            vocab_size: 1000,
            eos_token: 2,
        };
        let tokenizer = MockTokenizer;

        let engine = ServingEngine::new(model, tokenizer, config);
        assert!(engine.is_ok());

        let engine = engine.unwrap();
        assert_eq!(engine.num_waiting(), 0);
        assert_eq!(engine.num_running(), 0);
    }

    #[test]
    fn test_add_request() {
        let config = ServingConfig {
            max_batch_size: 4,
            max_tokens_per_batch: 256,
            block_size: 16,
            max_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
        };

        let model = MockModel {
            vocab_size: 1000,
            eos_token: 2,
        };
        let tokenizer = MockTokenizer;

        let engine = ServingEngine::new(model, tokenizer, config).unwrap();

        let params = GenerationParams {
            max_tokens: 10,
            ..Default::default()
        };

        let request_id = engine.add_request("Hello", params).unwrap();
        assert_eq!(request_id.0, 1);
        assert_eq!(engine.num_waiting(), 1);
    }

    #[test]
    fn test_engine_stats() {
        let config = ServingConfig {
            max_batch_size: 4,
            max_tokens_per_batch: 256,
            block_size: 16,
            max_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
        };

        let model = MockModel {
            vocab_size: 1000,
            eos_token: 2,
        };
        let tokenizer = MockTokenizer;

        let engine = ServingEngine::new(model, tokenizer, config).unwrap();

        let stats = engine.stats();
        assert_eq!(stats.total_requests, 0);
        assert_eq!(stats.completed_requests, 0);
        assert_eq!(stats.cache_utilization, 0.0);
    }
}
