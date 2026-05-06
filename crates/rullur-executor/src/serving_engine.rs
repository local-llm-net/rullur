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

use crate::disaggregated::{
    deserialize_kv_blocks, serialize_kv_blocks, BlockTableTransfer, DisaggregatedConfig,
    KvTransferConnector, NodeRole,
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
    /// Number of query attention heads
    pub num_heads: usize,
    /// Number of KV attention heads (for GQA)
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Timeout for requests in seconds
    pub request_timeout_secs: u64,
    /// BOS token ID for auto-prepend (None = no BOS prepend)
    pub bos_token_id: Option<u32>,
    /// Whether to auto-prepend BOS token to prompts
    pub prepend_bos: bool,
    /// Optional TurboQuant config for KV cache compression
    pub turboquant_config: Option<TurboQuantConfig>,
    /// Chunk size for chunked prefill (0 = disabled)
    pub chunk_size: usize,
    /// Data type for inference (F32, F16, BF16)
    pub dtype: DataType,
    /// Optional path to a draft model for speculative decoding
    pub draft_model_path: Option<String>,
    /// Enable CUDA graph capture/replay for static-shape decode steps
    pub use_cuda_graphs: bool,
    /// Number of decode steps to run per engine step (1 = single-step, >1 = multi-step)
    pub multi_step_size: usize,
    /// Enable FP8 E4M3 KV cache storage for ~4x memory reduction.
    pub fp8_kv_cache: bool,
    /// Number of draft tokens to speculate per step (0 = disabled).
    pub n_speculate: usize,
    /// Disaggregated serving configuration (None = combined prefill+decode).
    pub disaggregated_config: Option<DisaggregatedConfig>,
    /// KV cache CPU offloading configuration (None = no offloading).
    pub offload_config: Option<OffloadConfig>,
}

/// Configuration for weight / KV cache offloading to CPU.
#[derive(Debug, Clone)]
pub struct OffloadConfig {
    /// Enable KV cache CPU offloading: copy blocks to host memory when not in use.
    pub cpu_offload: bool,
    /// Enable layer-wise weight streaming (stub: not yet implemented).
    pub layer_streaming: bool,
}

impl Default for OffloadConfig {
    fn default() -> Self {
        Self {
            cpu_offload: false,
            layer_streaming: false,
        }
    }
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
            num_kv_heads: 32,
            head_dim: 128,
            max_seq_len: 4096,
            request_timeout_secs: 600,
            bos_token_id: None,
            prepend_bos: false,
            turboquant_config: None,
            chunk_size: 512,
            dtype: DataType::F32,
            draft_model_path: None,
            use_cuda_graphs: false,
            multi_step_size: 1,
            fp8_kv_cache: false,
            n_speculate: 4,
            disaggregated_config: None,
            offload_config: None,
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
    /// Optional constraint for structured generation (regex, JSON schema, etc.)
    pub constraint: Option<ConstraintType>,
    /// Number of top logprobs to return (0 = disabled)
    pub logprobs: usize,
    /// Optional LoRA adapter name to use for this generation
    pub lora_adapter: Option<String>,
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
            constraint: None,
            logprobs: 0,
            lora_adapter: None,
        }
    }
}

/// Compute log-softmax and return logprob of the sampled token.
/// Uses the log-sum-exp trick for numerical stability.
fn compute_logprob(logits: &[f32], token: u32) -> f32 {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&l| (l - max_logit).exp()).sum();
    let log_sum_exp = max_logit + sum_exp.ln();
    logits[token as usize] - log_sum_exp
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
    /// Log probability of the sampled token (if computed)
    pub logprob: Option<f32>,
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
    fn forward(
        &self,
        input_ids: &Array2<u32>,
        positions: &Array2<u32>,
        kv_cache: &PagedKVCache,
        block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        request_ids: &[RequestId],
    ) -> Result<Array2<f32>>;

    /// Graph-optimized decode forward pass.
    ///
    /// Default implementation falls back to `forward`. CUDA-aware models
    /// can override this to replay a captured CUDA graph for static-shape
    /// decode steps (batch_size=N, seq_len=1).
    fn forward_decode(
        &self,
        input_ids: &Array2<u32>,
        positions: &Array2<u32>,
        kv_cache: &PagedKVCache,
        block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        request_ids: &[RequestId],
    ) -> Result<Array2<f32>> {
        self.forward(
            input_ids,
            positions,
            kv_cache,
            block_tables,
            seq_lens,
            request_ids,
        )
    }

    fn vocab_size(&self) -> usize;

    fn eos_token_ids(&self) -> Vec<u32>;

    /// Set the currently active LoRA adapter by name.
    ///
    /// Default implementation is a no-op for models that don't support LoRA.
    fn set_current_adapter(&self, _adapter_name: Option<String>) {}
}

/// Per-request state for the draft model in speculative decoding.
struct DraftRequestState {
    /// Whether the draft KV cache has been prefilled for this request.
    is_warm: bool,
}

/// High-throughput serving engine
pub struct ServingEngine<M: ServableModel> {
    /// Model
    model: Arc<M>,
    /// Tokenizer
    tokenizer: Arc<HfTokenizer>,
    /// Configuration
    config: ServingConfig,
    /// Block allocator
    block_allocator: Arc<BlockAllocator>,
    /// KV cache
    kv_cache: Arc<PagedKVCache>,
    /// Radix cache for automatic prefix caching
    radix_cache: RadixCache,
    /// Continuous batcher
    batcher: ContinuousBatcher,
    /// Chunked prefill scheduler (used when config.chunk_size > 0)
    chunked_scheduler: Option<ChunkedPrefillScheduler>,
    /// Request counter
    next_request_id: AtomicU64,
    /// Internal request state
    request_states: Mutex<HashMap<RequestId, InternalRequest>>,
    /// Generated tokens per request (used when chunked_scheduler is active)
    generated_tokens: Mutex<HashMap<RequestId, Vec<u32>>>,
    /// Completed outputs
    completed: Mutex<Vec<GenerationOutput>>,
    /// Streaming tokens buffer
    stream_buffer: Mutex<Vec<StreamToken>>,
    /// Optional draft model for speculative decoding
    draft_model: Option<Arc<dyn ServableModel>>,
    /// Draft model KV cache
    draft_kv_cache: Option<Arc<PagedKVCache>>,
    /// Draft model block allocator
    draft_block_allocator: Option<Arc<BlockAllocator>>,
    /// Pre-computed vocabulary for structured generation (avoids O(vocab_size) rebuild per token)
    vocabulary: Arc<Vocabulary>,
    /// Draft request states for speculative decoding
    draft_request_states: Mutex<HashMap<RequestId, DraftRequestState>>,
    /// KV transfer connector for disaggregated serving
    kv_connector: Mutex<Option<Arc<dyn KvTransferConnector>>>,
    /// Pending decode requests waiting for KV transfer (decode nodes only)
    pending_decode_requests: Mutex<HashMap<RequestId, (Vec<u32>, GenerationParams)>>,
    /// LoRA adapter manager for dynamic LoRA serving
    lora_manager: Mutex<Option<Arc<std::sync::RwLock<LoRAManager>>>>,
}

impl<M: ServableModel> ServingEngine<M> {
    /// Create new serving engine
    pub fn new(
        model: M,
        tokenizer: Arc<HfTokenizer>,
        config: ServingConfig,
        draft_model: Option<Arc<dyn ServableModel>>,
    ) -> Result<Self> {
        let cache_config = CacheConfig {
            block_size: config.block_size,
            num_blocks: config.max_blocks,
            num_layers: config.num_layers,
            num_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            dtype: config.dtype,
            turboquant_config: config.turboquant_config.clone(),
            fp8_kv_cache: config.fp8_kv_cache,
        };

        let block_allocator = Arc::new(BlockAllocator::new(config.block_size, config.max_blocks));
        let kv_cache = {
            let cache = PagedKVCache::new(cache_config.clone(), block_allocator.clone())?;
            if let Some(ref offload) = config.offload_config {
                Arc::new(
                    cache.with_offloader(super::paged_attention::KVCacheOffloader::new(
                        offload.cpu_offload,
                    )),
                )
            } else {
                Arc::new(cache)
            }
        };
        let radix_cache = RadixCache::new(block_allocator.clone());
        let batcher = ContinuousBatcher::new(
            config.max_batch_size,
            config.max_tokens_per_batch,
            block_allocator.clone(),
            kv_cache.clone(),
        );

        let chunked_scheduler = if config.chunk_size > 0 {
            let chunk_config = ChunkConfig {
                max_chunk_size: config.chunk_size,
                min_chunk_size: config.chunk_size / 4,
                enable_mixed_batch: true,
                max_prefill_tokens_mixed: config.max_tokens_per_batch,
            };
            Some(ChunkedPrefillScheduler::new(
                chunk_config,
                config.max_tokens_per_batch,
                block_allocator.clone(),
                kv_cache.clone(),
            ))
        } else {
            None
        };

        // Set up draft model infrastructure if provided
        let (draft_kv_cache, draft_block_allocator) = if draft_model.is_some() {
            let draft_allocator =
                Arc::new(BlockAllocator::new(config.block_size, config.max_blocks));
            let draft_cache = Arc::new(PagedKVCache::new(cache_config, draft_allocator.clone())?);
            (Some(draft_cache), Some(draft_allocator))
        } else {
            (None, None)
        };

        // Pre-compute vocabulary once to avoid O(vocab_size) rebuild per token
        let vocab_size = model.vocab_size();
        let id_to_token: Vec<String> = (0..vocab_size)
            .map(|id| tokenizer.id_to_token(id as u32).unwrap_or_default())
            .collect();
        let vocabulary = Arc::new(Vocabulary::new(id_to_token));

        Ok(Self {
            model: Arc::new(model),
            tokenizer,
            config,
            block_allocator,
            kv_cache,
            radix_cache,
            batcher,
            chunked_scheduler,
            next_request_id: AtomicU64::new(1),
            request_states: Mutex::new(HashMap::new()),
            generated_tokens: Mutex::new(HashMap::new()),
            completed: Mutex::new(Vec::new()),
            stream_buffer: Mutex::new(Vec::new()),
            draft_model,
            draft_kv_cache,
            draft_block_allocator,
            vocabulary,
            draft_request_states: Mutex::new(HashMap::new()),
            kv_connector: Mutex::new(None),
            pending_decode_requests: Mutex::new(HashMap::new()),
            lora_manager: Mutex::new(None),
        })
    }

    /// Set the KV transfer connector for disaggregated serving.
    pub fn set_kv_connector(&self, connector: Arc<dyn KvTransferConnector>) {
        *self.kv_connector.lock() = Some(connector);
    }

    /// Set the LoRA manager for dynamic adapter serving.
    pub fn set_lora_manager(&self, manager: Arc<std::sync::RwLock<LoRAManager>>) {
        *self.lora_manager.lock() = Some(manager);
    }

    /// Load a LoRA adapter from a directory and register it with the manager.
    ///
    /// Returns the adapter name on success.
    pub fn load_lora_adapter(&self, path: &std::path::Path) -> Result<String> {
        let adapter = LoRAAdapter::load_from_directory(path)?;
        let name = adapter.name.clone();
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.write().unwrap().register(adapter);
            Ok(name)
        } else {
            Err(RullurError::InvalidRequest(
                "LoRA manager not initialized. Call set_lora_manager first.".to_string(),
            ))
        }
    }

    /// Unload a LoRA adapter by name.
    pub fn unload_lora_adapter(&self, name: &str) {
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.write().unwrap().deactivate(name);
        }
    }

    /// Activate a LoRA adapter for subsequent requests.
    pub fn activate_lora_adapter(&self, name: &str) -> Result<()> {
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.write().unwrap().activate(name)
        } else {
            Err(RullurError::InvalidRequest(
                "LoRA manager not initialized. Call set_lora_manager first.".to_string(),
            ))
        }
    }

    /// Get the LoRA manager if set.
    pub fn lora_manager(&self) -> Option<Arc<std::sync::RwLock<LoRAManager>>> {
        self.lora_manager.lock().clone()
    }

    /// List all registered LoRA adapter names.
    pub fn list_lora_adapters(&self) -> Vec<String> {
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.read().unwrap().list_adapters()
        } else {
            Vec::new()
        }
    }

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

        self.batcher.add_request(request.clone())?;

        // Also add to chunked scheduler if enabled
        if let Some(ref scheduler) = self.chunked_scheduler {
            scheduler.add_request(request)?;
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
        }
        self.batcher.abort_request(request_id)?;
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

    /// Run one step of generation
    ///
    /// For prefill requests (no generated tokens yet), processes ALL prompt tokens
    /// in a single forward pass. For decode requests, processes one token at a time.
    ///
    /// Returns streaming tokens for requests that have generated a new token.
    pub fn step(&self) -> Result<Vec<StreamToken>> {
        if let Some(ref scheduler) = self.chunked_scheduler {
            self.step_chunked(scheduler)
        } else {
            self.step_continuous()
        }
    }

    /// Run speculative decoding for a single decode request.
    ///
    /// Generates `n_speculate` draft tokens using the draft model, then verifies
    /// them with the target model using rejection sampling. Accepted tokens are
    /// committed to the target KV cache and returned as stream tokens.
    ///
    /// Falls back to a single standard decode step if the draft model is unavailable
    /// or draft generation fails.
    fn speculative_decode(
        &self,
        request_id: RequestId,
        request: &Request,
        eos_tokens: &[u32],
    ) -> Result<Vec<StreamToken>> {
        let draft_model = match self.draft_model.as_ref() {
            Some(m) => m,
            None => return self.standard_decode_step(request_id, request, eos_tokens),
        };
        let draft_kv_cache = match self.draft_kv_cache.as_ref() {
            Some(c) => c,
            None => return self.standard_decode_step(request_id, request, eos_tokens),
        };
        let draft_allocator = match self.draft_block_allocator.as_ref() {
            Some(a) => a,
            None => return self.standard_decode_step(request_id, request, eos_tokens),
        };

        let n_speculate = self.config.n_speculate.max(1);
        let temperature = request.temperature;

        // Build full current sequence (prompt + generated)
        let gen_tokens = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        let mut full_sequence: Vec<u32> = request.prompt_tokens.clone();
        full_sequence.extend_from_slice(&gen_tokens);

        // Allocate draft blocks and cache for this request
        let draft_seq_len = full_sequence.len() + n_speculate + 1;
        if let Err(e) = draft_allocator.allocate(request_id, draft_seq_len) {
            tracing::warn!(
                "Draft block allocation failed for request {:?}: {}. Falling back.",
                request_id,
                e
            );
            return self.standard_decode_step(request_id, request, eos_tokens);
        }
        if let Err(e) = draft_kv_cache.allocate(request_id, draft_seq_len) {
            tracing::warn!(
                "Draft KV cache allocation failed for request {:?}: {}. Falling back.",
                request_id,
                e
            );
            let _ = draft_allocator.free(request_id);
            return self.standard_decode_step(request_id, request, eos_tokens);
        }

        let draft_block_table = draft_allocator
            .get_block_table(request_id)
            .unwrap_or_default()
            .iter()
            .map(|b| b.0)
            .collect::<Vec<_>>();

        // Prefill draft model with the full current sequence
        if !full_sequence.is_empty() {
            let positions: Vec<u32> = (0..full_sequence.len()).map(|p| p as u32).collect();
            let input_array =
                match Array2::from_shape_vec((1, full_sequence.len()), full_sequence.clone()) {
                    Ok(a) => a,
                    Err(e) => {
                        tracing::warn!("Failed to build draft prefill array: {}. Falling back.", e);
                        let _ = draft_kv_cache.free(request_id);
                        let _ = draft_allocator.free(request_id);
                        return self.standard_decode_step(request_id, request, eos_tokens);
                    }
                };
            let position_array = match Array2::from_shape_vec((1, positions.len()), positions) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build draft prefill positions: {}. Falling back.",
                        e
                    );
                    let _ = draft_kv_cache.free(request_id);
                    let _ = draft_allocator.free(request_id);
                    return self.standard_decode_step(request_id, request, eos_tokens);
                }
            };

            if let Err(e) = draft_model.forward(
                &input_array,
                &position_array,
                draft_kv_cache,
                &[draft_block_table.clone()],
                &[full_sequence.len()],
                &[request_id],
            ) {
                tracing::warn!(
                    "Draft model prefill failed for request {:?}: {}. Falling back.",
                    request_id,
                    e
                );
                let _ = draft_kv_cache.free(request_id);
                let _ = draft_allocator.free(request_id);
                return self.standard_decode_step(request_id, request, eos_tokens);
            }
        }

        // Generate draft tokens autoregressively
        let mut draft_tokens: Vec<u32> = Vec::with_capacity(n_speculate);
        let mut draft_distributions: Vec<Vec<f32>> = Vec::with_capacity(n_speculate);
        let mut draft_seq = full_sequence.clone();

        for _ in 0..n_speculate {
            let last_token = *draft_seq.last().unwrap_or(&0);
            let position = draft_seq.len() as u32;
            let input = match Array2::from_shape_vec((1, 1), vec![last_token]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build draft decode input: {}. Stopping draft gen.",
                        e
                    );
                    break;
                }
            };
            let pos = match Array2::from_shape_vec((1, 1), vec![position]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build draft decode positions: {}. Stopping draft gen.",
                        e
                    );
                    break;
                }
            };
            let seq_len = draft_seq.len();

            let logits = match draft_model.forward(
                &input,
                &pos,
                draft_kv_cache,
                &[draft_block_table.clone()],
                &[seq_len],
                &[request_id],
            ) {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!("Draft model forward failed: {}. Stopping draft gen.", e);
                    break;
                }
            };

            let logits_vec = logits.row(0).to_vec();
            let probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
            let token = sample_categorical(&probs) as u32;

            draft_tokens.push(token);
            draft_distributions.push(probs);
            draft_seq.push(token);
        }

        // Free draft blocks immediately (simple but correct; optimized path would keep them warm)
        let _ = draft_kv_cache.free(request_id);
        let _ = draft_allocator.free(request_id);

        if draft_tokens.is_empty() {
            return self.standard_decode_step(request_id, request, eos_tokens);
        }

        // Verify draft tokens with target model using rejection sampling
        let target_block_table = self
            .block_allocator
            .get_block_table(request_id)
            .unwrap_or_default()
            .iter()
            .map(|b| b.0)
            .collect::<Vec<_>>();

        let mut accepted_tokens: Vec<u32> = Vec::new();
        let mut verification_logits: Vec<Vec<f32>> = Vec::new();

        for (i, &draft_token) in draft_tokens.iter().enumerate() {
            let input_token = if accepted_tokens.is_empty() {
                *full_sequence.last().unwrap_or(&0)
            } else {
                accepted_tokens.last().copied().unwrap_or(0)
            };
            let position = (full_sequence.len() + accepted_tokens.len()) as u32;
            let input = match Array2::from_shape_vec((1, 1), vec![input_token]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build target verify input: {}. Aborting speculation.",
                        e
                    );
                    break;
                }
            };
            let pos = match Array2::from_shape_vec((1, 1), vec![position]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build target verify positions: {}. Aborting speculation.",
                        e
                    );
                    break;
                }
            };
            let target_seq_len = full_sequence.len() + accepted_tokens.len();

            let logits = match self.model.forward(
                &input,
                &pos,
                &self.kv_cache,
                &[target_block_table.clone()],
                &[target_seq_len],
                &[request_id],
            ) {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!(
                        "Target model verify forward failed: {}. Aborting speculation.",
                        e
                    );
                    break;
                }
            };

            let logits_vec = logits.row(0).to_vec();
            verification_logits.push(logits_vec.clone());
            let target_probs = apply_temperature_softmax(&logits_vec, 1.0);
            let draft_prob = draft_distributions[i][draft_token as usize];
            let target_prob = target_probs[draft_token as usize];
            let acceptance_prob = (target_prob / draft_prob.max(1e-10)).min(1.0);

            if rand::random::<f32>() < acceptance_prob {
                accepted_tokens.push(draft_token);
            } else {
                // Reject: resample from adjusted distribution max(0, target - draft)
                let mut adjusted_probs = vec![0.0; target_probs.len()];
                let mut sum = 0.0;
                for j in 0..target_probs.len() {
                    adjusted_probs[j] = (target_probs[j] - draft_distributions[i][j]).max(0.0);
                    sum += adjusted_probs[j];
                }
                let resampled = if sum > 0.0 {
                    for p in adjusted_probs.iter_mut() {
                        *p /= sum;
                    }
                    sample_categorical(&adjusted_probs) as u32
                } else {
                    sample_categorical(&target_probs) as u32
                };
                accepted_tokens.push(resampled);
                break;
            }
        }

        // Bonus token if all draft tokens were accepted
        let all_accepted = accepted_tokens.len() == draft_tokens.len();
        if all_accepted {
            let last_token = *accepted_tokens.last().unwrap_or(&0);
            let position = (full_sequence.len() + accepted_tokens.len() - 1) as u32;
            let target_seq_len = full_sequence.len() + accepted_tokens.len();

            if let (Ok(input), Ok(pos)) = (
                Array2::from_shape_vec((1, 1), vec![last_token]),
                Array2::from_shape_vec((1, 1), vec![position]),
            ) {
                if let Ok(logits) = self.model.forward(
                    &input,
                    &pos,
                    &self.kv_cache,
                    &[target_block_table.clone()],
                    &[target_seq_len],
                    &[request_id],
                ) {
                    let logits_vec = logits.row(0).to_vec();
                    verification_logits.push(logits_vec.clone());
                    let bonus_probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
                    let bonus_token = sample_categorical(&bonus_probs) as u32;
                    accepted_tokens.push(bonus_token);
                }
            } else {
                tracing::warn!("Failed to build bonus token arrays. Skipping bonus.");
            }
        }

        // Convert accepted tokens to StreamTokens and update request state
        let mut stream_tokens = Vec::new();
        for (token_idx, token) in accepted_tokens.iter().enumerate() {
            self.batcher.update_request(request_id, *token)?;

            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request_id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            let gen_len = self
                .batcher
                .get_generated_tokens(request_id)
                .map(|t| t.len())
                .unwrap_or(0);
            let is_eos = eos_tokens.contains(token);
            let is_max_tokens = gen_len >= request.max_tokens;
            let is_final = is_eos || is_max_tokens;

            let logprob = self.request_states.lock().get(&request_id).and_then(|s| {
                if s.params.logprobs > 0 && token_idx < verification_logits.len() {
                    Some(compute_logprob(&verification_logits[token_idx], *token))
                } else {
                    None
                }
            });

            stream_tokens.push(StreamToken {
                request_id,
                token: *token,
                is_final,
                logprob,
            });

            if is_final {
                let generated_tokens = self
                    .batcher
                    .get_generated_tokens(request_id)
                    .unwrap_or_default();
                self.complete_request_with_tokens(
                    request_id,
                    generated_tokens,
                    if is_eos {
                        StopReason::EndOfSequence
                    } else {
                        StopReason::MaxTokens
                    },
                )?;
                break;
            }
        }

        Ok(stream_tokens)
    }

    /// Run a single standard decode step for one request (fallback when speculative decoding fails).
    fn standard_decode_step(
        &self,
        request_id: RequestId,
        request: &Request,
        eos_tokens: &[u32],
    ) -> Result<Vec<StreamToken>> {
        let gen_tokens = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        let last_token = *gen_tokens.last().unwrap_or(&0);
        let position = request.seq_len() as u32;
        let input_array = Array2::from_shape_vec((1, 1), vec![last_token]).map_err(|e| {
            RullurError::Backend(format!("Failed to create decode input array: {}", e))
        })?;
        let position_array = Array2::from_shape_vec((1, 1), vec![position])
            .map_err(|e| RullurError::Backend(format!("Failed to create position array: {}", e)))?;

        let block_table = if let Some(bt) = self.block_allocator.get_block_table(request_id) {
            bt.iter().map(|b| b.0).collect()
        } else {
            Vec::new()
        };
        let seq_len = request.seq_len();

        let logits = if self.config.use_cuda_graphs {
            self.model.forward_decode(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[seq_len],
                &[request_id],
            )?
        } else {
            self.model.forward(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[seq_len],
                &[request_id],
            )?
        };

        let request_logits = logits.row(0).to_owned();
        let mut logits_vec = request_logits.to_vec();

        // Apply structured generation constraints
        let constraint = self
            .request_states
            .lock()
            .get(&request_id)
            .and_then(|s| s.params.constraint.clone());

        if let Some(ref constraint_type) = constraint {
            if !matches!(constraint_type, ConstraintType::None) {
                let generator =
                    StructuredGenerator::new(constraint_type.clone(), self.vocabulary.clone());
                let gen_tokens = self
                    .batcher
                    .get_generated_tokens(request_id)
                    .unwrap_or_default();
                let partial = self
                    .tokenizer
                    .decode(&gen_tokens, false)
                    .unwrap_or_default();
                generator.apply_logit_mask(&mut logits_vec, &partial);
            }
        }

        let request_logits = ndarray::Array1::from_vec(logits_vec);
        let temperature = self
            .request_states
            .lock()
            .get(&request_id)
            .map(|s| s.params.temperature)
            .unwrap_or(1.0);

        let token = if temperature <= 0.0 {
            request_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        } else {
            let strategy = crate::sampling::SamplingStrategy::TopP {
                temperature,
                p: request.top_p,
            };
            crate::sampling::sample_token(&request_logits.to_vec(), &strategy)
                .map(|idx| idx as u32)
                .unwrap_or(0)
        };

        self.batcher.update_request(request_id, token)?;

        let mut states = self.request_states.lock();
        if let Some(state) = states.get_mut(&request_id) {
            if state.first_token_time.is_none() {
                state.first_token_time = Some(Instant::now());
            }
            state.num_generated += 1;
        }
        drop(states);

        let gen_len = self
            .batcher
            .get_generated_tokens(request_id)
            .map(|t| t.len())
            .unwrap_or(0);
        let is_eos = eos_tokens.contains(&token);
        let is_max_tokens = gen_len >= request.max_tokens;
        let is_final = is_eos || is_max_tokens;

        let logprob = self.request_states.lock().get(&request_id).and_then(|s| {
            if s.params.logprobs > 0 {
                Some(compute_logprob(&request_logits.to_vec(), token))
            } else {
                None
            }
        });

        let stream_token = StreamToken {
            request_id,
            token,
            is_final,
            logprob,
        };

        if is_final {
            let generated_tokens = self
                .batcher
                .get_generated_tokens(request_id)
                .unwrap_or_default();
            self.complete_request_with_tokens(
                request_id,
                generated_tokens,
                if is_eos {
                    StopReason::EndOfSequence
                } else {
                    StopReason::MaxTokens
                },
            )?;
        }

        Ok(vec![stream_token])
    }

    fn step_continuous(&self) -> Result<Vec<StreamToken>> {
        // On decode nodes, poll for incoming KV transfers and inject them before scheduling
        if self.config.disaggregated_config.as_ref().map(|c| c.role) == Some(NodeRole::Decode) {
            if let Some(ref connector) = *self.kv_connector.lock() {
                loop {
                    match connector.receive_blocks(0) {
                        Ok(transfer) => {
                            if let Some((tokens, params)) = self
                                .pending_decode_requests
                                .lock()
                                .remove(&transfer.request_id)
                            {
                                deserialize_kv_blocks(
                                    &transfer,
                                    &self.kv_cache,
                                    &self.block_allocator,
                                )?;
                                let mut request = Request::new(
                                    transfer.request_id,
                                    tokens.clone(),
                                    params.max_tokens,
                                    params.temperature,
                                    params.top_p,
                                );
                                request.prefix_len = tokens.len();
                                self.batcher.add_request(request)?;
                                self.request_states.lock().insert(
                                    transfer.request_id,
                                    InternalRequest {
                                        params,
                                        start_time: Instant::now(),
                                        first_token_time: None,
                                        num_generated: 0,
                                    },
                                );
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }

        // Schedule batch
        let batch = self.batcher.schedule()?;

        if batch.is_empty() {
            return Ok(Vec::new());
        }

        // Separate prefill and decode requests
        let mut prefill_indices = Vec::new();
        let mut decode_indices = Vec::new();

        for (idx, request) in batch.requests.iter().enumerate() {
            if request.generated_tokens.is_empty() {
                prefill_indices.push(idx);
            } else {
                decode_indices.push(idx);
            }
        }

        let mut stream_tokens = Vec::new();
        let eos_tokens = self.model.eos_token_ids();

        // Process prefill requests: chunked prefill + first-token generation on final chunk.
        for &idx in &prefill_indices {
            let request = &batch.requests[idx];
            let prompt_tokens = &request.prompt_tokens;

            if prompt_tokens.is_empty() {
                continue;
            }

            let prefix_len = request.prefix_len;
            let prefill_progress = request.prefill_progress;
            let unprocessed = prompt_tokens
                .len()
                .saturating_sub(prefix_len)
                .saturating_sub(prefill_progress);

            let block_table = if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                bt.iter().map(|b| b.0).collect()
            } else {
                Vec::new()
            };

            // Special case: all prompt tokens are already cached via prefix cache hit.
            // We still need to run the model to get the first output logit.
            if unprocessed == 0 {
                let last_token = *prompt_tokens.last().unwrap_or(&0);
                let position = prompt_tokens.len().saturating_sub(1) as u32;
                let input_array =
                    Array2::from_shape_vec((1, 1), vec![last_token]).map_err(|e| {
                        RullurError::Backend(format!(
                            "Failed to create cached-prefill input array: {}",
                            e
                        ))
                    })?;
                let position_array =
                    Array2::from_shape_vec((1, 1), vec![position]).map_err(|e| {
                        RullurError::Backend(format!(
                            "Failed to create cached-prefill position array: {}",
                            e
                        ))
                    })?;
                let total_seq_len = prompt_tokens.len();
                let logits = self.model.forward(
                    &input_array,
                    &position_array,
                    &self.kv_cache,
                    &[block_table],
                    &[total_seq_len],
                    &[request.id],
                )?;
                // Fall through to sampling below using these logits
                let last_row = logits.row(0).to_owned();
                let mut logits_vec = last_row.to_vec();

                // Apply logit masking for structured generation constraints
                let constraint = self
                    .request_states
                    .lock()
                    .get(&request.id)
                    .and_then(|s| s.params.constraint.clone());

                if let Some(ref constraint_type) = constraint {
                    if !matches!(constraint_type, ConstraintType::None) {
                        let generator = StructuredGenerator::new(
                            constraint_type.clone(),
                            self.vocabulary.clone(),
                        );
                        generator.apply_logit_mask(&mut logits_vec, "");
                    }
                }

                let last_row = ndarray::Array1::from_vec(logits_vec);

                let temperature = self
                    .request_states
                    .lock()
                    .get(&request.id)
                    .map(|s| s.params.temperature)
                    .unwrap_or(1.0);

                let token = if temperature <= 0.0 {
                    last_row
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
                    sample_token(&last_row.to_vec(), &strategy)
                        .map(|idx| idx as u32)
                        .unwrap_or(0)
                };

                self.batcher.update_request(request.id, token)?;

                let mut states = self.request_states.lock();
                if let Some(state) = states.get_mut(&request.id) {
                    if state.first_token_time.is_none() {
                        state.first_token_time = Some(Instant::now());
                    }
                    state.num_generated += 1;
                }
                drop(states);

                let is_eos = eos_tokens.contains(&token);
                let is_max_tokens = request.generated_tokens.len() + 1 >= request.max_tokens;
                let is_final = is_eos || is_max_tokens;

                let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                    if s.params.logprobs > 0 {
                        Some(compute_logprob(&last_row.to_vec(), token))
                    } else {
                        None
                    }
                });

                stream_tokens.push(StreamToken {
                    request_id: request.id,
                    token,
                    is_final,
                    logprob,
                });

                if is_final {
                    let generated_tokens = self
                        .batcher
                        .get_generated_tokens(request.id)
                        .unwrap_or_default();
                    self.complete_request_with_tokens(
                        request.id,
                        generated_tokens,
                        if is_eos {
                            StopReason::EndOfSequence
                        } else {
                            StopReason::MaxTokens
                        },
                    )?;
                }
                continue;
            }

            // Determine chunk size: full prompt if chunked prefill disabled, else capped
            let chunk_size = if self.config.chunk_size == 0 {
                unprocessed
            } else {
                unprocessed.min(self.config.chunk_size)
            };
            let is_final_chunk = chunk_size >= unprocessed;

            // Slice the chunk tokens and compute their positions
            let chunk_start = prefix_len + prefill_progress;
            let chunk_end = chunk_start + chunk_size;
            let chunk_tokens: Vec<u32> = prompt_tokens[chunk_start..chunk_end].to_vec();
            let chunk_positions: Vec<u32> = (chunk_start..chunk_end).map(|p| p as u32).collect();

            let input_array = Array2::from_shape_vec((1, chunk_tokens.len()), chunk_tokens)
                .map_err(|e| {
                    RullurError::Backend(format!("Failed to create prefill input array: {}", e))
                })?;

            let position_array = Array2::from_shape_vec(
                (1, chunk_positions.len()),
                chunk_positions,
            )
            .map_err(|e| {
                RullurError::Backend(format!("Failed to create prefill position array: {}", e))
            })?;

            // Total seq len for KV cache / attention bookkeeping
            let total_seq_len = prefix_len + prefill_progress + chunk_size;

            let logits = self.model.forward(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[total_seq_len],
                &[request.id],
            )?;

            if !is_final_chunk {
                // Intermediate chunk: just populate KV cache, no sampling yet
                self.batcher
                    .update_prefill_progress(request.id, chunk_size)?;
                continue;
            }

            // Prefill complete: extend radix cache with newly computed prompt tokens
            let new_tokens = &request.prompt_tokens[request.prefix_len..];
            if !new_tokens.is_empty() {
                let block_size = self.config.block_size;
                let block_table = self
                    .block_allocator
                    .get_block_table(request.id)
                    .unwrap_or_default();
                let prefix_blocks = (request.prefix_len + block_size - 1) / block_size;
                let prompt_blocks = (request.prompt_tokens.len() + block_size - 1) / block_size;
                let new_block_count = prompt_blocks.saturating_sub(prefix_blocks);
                let new_blocks: Vec<_> = block_table
                    .iter()
                    .skip(prefix_blocks)
                    .take(new_block_count)
                    .cloned()
                    .collect();
                let _ = self
                    .radix_cache
                    .extend_cache(request.id, new_tokens, &new_blocks);
            }

            // Disaggregated serving: on prefill nodes, transfer KV and skip local decode
            if self.config.disaggregated_config.as_ref().map(|c| c.role) == Some(NodeRole::Prefill)
            {
                if let Some(ref connector) = *self.kv_connector.lock() {
                    let transfer = serialize_kv_blocks(
                        request.id,
                        &self.kv_cache,
                        &self.block_allocator,
                        self.config.num_layers,
                    )?;
                    let target_rank = request.id.0 as usize
                        % self
                            .config
                            .disaggregated_config
                            .as_ref()
                            .unwrap()
                            .decode_nodes
                            .len()
                            .max(1);
                    connector.send_blocks(transfer, target_rank)?;
                    self.batcher.abort_request(request.id)?;
                    self.request_states.lock().remove(&request.id);
                    continue;
                }
            }

            // Final chunk: sample the first generated token
            let last_row = logits.row(0).to_owned();
            let mut logits_vec = last_row.to_vec();

            // Apply logit masking for structured generation constraints
            let constraint = self
                .request_states
                .lock()
                .get(&request.id)
                .and_then(|s| s.params.constraint.clone());

            if let Some(ref constraint_type) = constraint {
                if !matches!(constraint_type, ConstraintType::None) {
                    let generator =
                        StructuredGenerator::new(constraint_type.clone(), self.vocabulary.clone());
                    generator.apply_logit_mask(&mut logits_vec, "");

                    // Jump Forward Decoding on first generated token
                    if let Some(jump_tokens) =
                        self.try_jump_forward(request.id, request, &eos_tokens)
                    {
                        stream_tokens.extend(jump_tokens);
                        let is_max = request.generated_tokens.len() + 1 >= request.max_tokens;
                        if !is_max {
                            continue;
                        }
                    }
                }
            }

            let last_row = ndarray::Array1::from_vec(logits_vec);

            let temperature = self
                .request_states
                .lock()
                .get(&request.id)
                .map(|s| s.params.temperature)
                .unwrap_or(1.0);

            let token = if temperature <= 0.0 {
                last_row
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
                sample_token(&last_row.to_vec(), &strategy)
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
            let is_eos = eos_tokens.contains(&token);
            let is_max_tokens = request.generated_tokens.len() + 1 >= request.max_tokens;
            let is_final = is_eos || is_max_tokens;

            let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                if s.params.logprobs > 0 {
                    Some(compute_logprob(&last_row.to_vec(), token))
                } else {
                    None
                }
            });

            stream_tokens.push(StreamToken {
                request_id: request.id,
                token,
                is_final,
                logprob,
            });

            if is_final {
                let generated_tokens = self
                    .batcher
                    .get_generated_tokens(request.id)
                    .unwrap_or_default();
                self.complete_request_with_tokens(
                    request.id,
                    generated_tokens,
                    if is_eos {
                        StopReason::EndOfSequence
                    } else {
                        StopReason::MaxTokens
                    },
                )?;
            }
        }

        // Process decode requests with multi-step support
        if !decode_indices.is_empty() {
            // Speculative decoding: only trigger when a single decode request is
            // in flight, a draft model is configured, and speculation is enabled.
            if self.draft_model.is_some()
                && decode_indices.len() == 1
                && self.config.n_speculate > 0
            {
                let idx = decode_indices[0];
                let request = &batch.requests[idx];
                let eos_tokens = self.model.eos_token_ids();
                match self.speculative_decode(request.id, request, &eos_tokens) {
                    Ok(tokens) => {
                        stream_tokens.extend(tokens);
                        return Ok(stream_tokens);
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Speculative decode failed for request {:?}: {}. Falling back to standard decode.",
                            request.id,
                            e
                        );
                        // Fall through to standard decode path
                    }
                }
            }

            let max_steps = self.config.multi_step_size.max(1);

            // Track active decode requests: (batch_idx, request_id, initial_seq_len)
            let mut active_decode: Vec<(usize, RequestId, usize)> = decode_indices
                .iter()
                .map(|&idx| {
                    let req = &batch.requests[idx];
                    (idx, req.id, req.seq_len())
                })
                .collect();

            for step_idx in 0..max_steps {
                if active_decode.is_empty() {
                    break;
                }

                let decode_batch_size = active_decode.len();
                let mut input_ids = Vec::with_capacity(decode_batch_size);
                let mut positions = Vec::with_capacity(decode_batch_size);
                let mut block_tables = Vec::with_capacity(decode_batch_size);
                let mut seq_lens = Vec::with_capacity(decode_batch_size);
                let mut request_ids = Vec::with_capacity(decode_batch_size);

                for &(_batch_idx, req_id, initial_seq_len) in &active_decode {
                    let gen_tokens = self
                        .batcher
                        .get_generated_tokens(req_id)
                        .unwrap_or_default();
                    let last_token = *gen_tokens.last().unwrap_or(&0);
                    input_ids.push(last_token);
                    positions.push((initial_seq_len - 1 + step_idx) as u32);
                    seq_lens.push(initial_seq_len + step_idx);
                    request_ids.push(req_id);

                    if let Some(bt) = self.block_allocator.get_block_table(req_id) {
                        block_tables.push(bt.iter().map(|b| b.0).collect());
                    } else {
                        block_tables.push(Vec::new());
                    }
                }

                let input_array = Array2::from_shape_vec((decode_batch_size, 1), input_ids)
                    .map_err(|e| {
                        RullurError::Backend(format!("Failed to create decode input array: {}", e))
                    })?;

                let position_array = Array2::from_shape_vec((decode_batch_size, 1), positions)
                    .map_err(|e| {
                        RullurError::Backend(format!("Failed to create position array: {}", e))
                    })?;

                // Activate LoRA adapter if any request in the batch specifies one.
                // For mixed-adapter batches, use the first request's adapter.
                let adapter = active_decode.first().and_then(|(_, req_id, _)| {
                    self.request_states
                        .lock()
                        .get(req_id)
                        .and_then(|s| s.params.lora_adapter.clone())
                });
                self.model.set_current_adapter(adapter);

                // Use CUDA graph replay for static-shape decode steps when enabled.
                let logits = if self.config.use_cuda_graphs {
                    self.model.forward_decode(
                        &input_array,
                        &position_array,
                        &self.kv_cache,
                        &block_tables,
                        &seq_lens,
                        &request_ids,
                    )?
                } else {
                    self.model.forward(
                        &input_array,
                        &position_array,
                        &self.kv_cache,
                        &block_tables,
                        &seq_lens,
                        &request_ids,
                    )?
                };

                let mut next_active = Vec::with_capacity(active_decode.len());

                for (decode_idx, &(batch_idx, req_id, initial_seq_len)) in
                    active_decode.iter().enumerate()
                {
                    let request = &batch.requests[batch_idx];
                    let request_logits = logits.row(decode_idx).to_owned();
                    let mut logits_vec = request_logits.to_vec();

                    // Apply logit masking for structured generation constraints
                    let constraint = self
                        .request_states
                        .lock()
                        .get(&req_id)
                        .and_then(|s| s.params.constraint.clone());

                    if let Some(ref constraint_type) = constraint {
                        if !matches!(constraint_type, ConstraintType::None) {
                            let generator = StructuredGenerator::new(
                                constraint_type.clone(),
                                self.vocabulary.clone(),
                            );
                            // Build partial text from all previously generated tokens (including this step)
                            let gen_tokens = self
                                .batcher
                                .get_generated_tokens(req_id)
                                .unwrap_or_default();
                            let partial = self
                                .tokenizer
                                .decode(&gen_tokens, false)
                                .unwrap_or_default();
                            generator.apply_logit_mask(&mut logits_vec, &partial);

                            // Jump Forward Decoding: if exactly one token is valid,
                            // chain deterministic tokens without additional model calls.
                            if let Some(jump_tokens) =
                                self.try_jump_forward(req_id, request, &eos_tokens)
                            {
                                stream_tokens.extend(jump_tokens);
                                // After jump-forward, this request may still be active.
                                // Only add back to active if not completed.
                                let gen_len = self
                                    .batcher
                                    .get_generated_tokens(req_id)
                                    .map(|t| t.len())
                                    .unwrap_or(0);
                                let is_max = gen_len >= request.max_tokens;
                                if !is_max {
                                    next_active.push((batch_idx, req_id, initial_seq_len));
                                }
                                continue;
                            }
                        }
                    }

                    let request_logits = ndarray::Array1::from_vec(logits_vec);

                    let temperature = self
                        .request_states
                        .lock()
                        .get(&req_id)
                        .map(|s| s.params.temperature)
                        .unwrap_or(1.0);

                    let token = if temperature <= 0.0 {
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

                    self.batcher.update_request(req_id, token)?;

                    let mut states = self.request_states.lock();
                    if let Some(state) = states.get_mut(&req_id) {
                        if state.first_token_time.is_none() {
                            state.first_token_time = Some(Instant::now());
                        }
                        state.num_generated += 1;
                    }
                    drop(states);

                    let gen_len = self
                        .batcher
                        .get_generated_tokens(req_id)
                        .map(|t| t.len())
                        .unwrap_or(0);
                    let is_eos = eos_tokens.contains(&token);
                    let is_max_tokens = gen_len >= request.max_tokens;
                    let is_final = is_eos || is_max_tokens;

                    let logprob = self.request_states.lock().get(&req_id).and_then(|s| {
                        if s.params.logprobs > 0 {
                            Some(compute_logprob(&request_logits.to_vec(), token))
                        } else {
                            None
                        }
                    });

                    stream_tokens.push(StreamToken {
                        request_id: req_id,
                        token,
                        is_final,
                        logprob,
                    });

                    if is_final {
                        let generated_tokens = self
                            .batcher
                            .get_generated_tokens(req_id)
                            .unwrap_or_default();
                        self.complete_request_with_tokens(
                            req_id,
                            generated_tokens,
                            if is_eos {
                                StopReason::EndOfSequence
                            } else {
                                StopReason::MaxTokens
                            },
                        )?;
                    } else {
                        next_active.push((batch_idx, req_id, initial_seq_len));
                    }
                }

                active_decode = next_active;
            }
        }

        Ok(stream_tokens)
    }

    fn step_chunked(&self, scheduler: &ChunkedPrefillScheduler) -> Result<Vec<StreamToken>> {
        let batch = scheduler.schedule()?;

        if batch.is_empty() {
            return Ok(Vec::new());
        }

        let mut stream_tokens = Vec::new();
        let eos_tokens = self.model.eos_token_ids();

        // Process prefill chunks
        for chunked_req in &batch.prefill_requests {
            let request = &chunked_req.request;
            let chunk_tokens = chunked_req.current_chunk_tokens();
            let is_final_chunk = chunked_req.current_chunk + 1 >= chunked_req.total_chunks;

            if chunk_tokens.is_empty() {
                continue;
            }

            let positions: Vec<u32> = (0..chunk_tokens.len()).map(|p| p as u32).collect();
            let input_array = Array2::from_shape_vec(
                (1, chunk_tokens.len()),
                chunk_tokens.to_vec(),
            )
            .map_err(|e| {
                RullurError::Backend(format!("Failed to create chunked prefill input: {}", e))
            })?;
            let position_array =
                Array2::from_shape_vec((1, positions.len()), positions).map_err(|e| {
                    RullurError::Backend(format!(
                        "Failed to create chunked prefill positions: {}",
                        e
                    ))
                })?;

            let block_table = if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                bt.iter().map(|b| b.0).collect()
            } else {
                Vec::new()
            };

            let total_seq_len = chunk_tokens.len();

            let logits = self.model.forward(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[total_seq_len],
                &[request.id],
            )?;

            if !is_final_chunk {
                // Intermediate chunk: just populate KV cache
                continue;
            }

            // Final chunk: sample first token
            let last_row = logits.row(0).to_owned();
            let mut logits_vec = last_row.to_vec();

            // Apply structured generation
            let constraint = self
                .request_states
                .lock()
                .get(&request.id)
                .and_then(|s| s.params.constraint.clone());

            if let Some(ref constraint_type) = constraint {
                if !matches!(constraint_type, ConstraintType::None) {
                    let generator =
                        StructuredGenerator::new(constraint_type.clone(), self.vocabulary.clone());
                    generator.apply_logit_mask(&mut logits_vec, "");

                    // Jump Forward Decoding on first generated token
                    if let Some(jump_tokens) =
                        self.try_jump_forward(request.id, request, &eos_tokens)
                    {
                        stream_tokens.extend(jump_tokens);
                        let gen = self
                            .generated_tokens
                            .lock()
                            .get(&request.id)
                            .cloned()
                            .unwrap_or_default();
                        let is_max = gen.len() >= request.max_tokens;
                        if !is_max {
                            continue;
                        }
                    }
                }
            }

            let last_row = ndarray::Array1::from_vec(logits_vec);

            let temperature = self
                .request_states
                .lock()
                .get(&request.id)
                .map(|s| s.params.temperature)
                .unwrap_or(1.0);

            let token = if temperature <= 0.0 {
                last_row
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
                sample_token(&last_row.to_vec(), &strategy)
                    .map(|idx| idx as u32)
                    .unwrap_or(0)
            };

            // Track generated token
            self.generated_tokens
                .lock()
                .entry(request.id)
                .or_default()
                .push(token);

            // Update internal state
            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request.id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            let is_eos = eos_tokens.contains(&token);
            let is_max_tokens = self
                .generated_tokens
                .lock()
                .get(&request.id)
                .map(|t| t.len() >= request.max_tokens)
                .unwrap_or(false);
            let is_final = is_eos || is_max_tokens;

            let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                if s.params.logprobs > 0 {
                    Some(compute_logprob(&last_row.to_vec(), token))
                } else {
                    None
                }
            });

            stream_tokens.push(StreamToken {
                request_id: request.id,
                token,
                is_final,
                logprob,
            });

            if is_final {
                let generated_tokens = self
                    .generated_tokens
                    .lock()
                    .get(&request.id)
                    .cloned()
                    .unwrap_or_default();
                self.complete_request_with_tokens(
                    request.id,
                    generated_tokens,
                    if is_eos {
                        StopReason::EndOfSequence
                    } else {
                        StopReason::MaxTokens
                    },
                )?;
            }
        }

        // Process decode requests with multi-step support
        if !batch.decode_requests.is_empty() {
            let max_steps = self.config.multi_step_size.max(1);

            // Track active decode requests: (batch_idx, initial_seq_len)
            let mut active_decode: Vec<(usize, usize)> = batch
                .decode_requests
                .iter()
                .enumerate()
                .map(|(idx, req)| {
                    let gen = self
                        .generated_tokens
                        .lock()
                        .get(&req.id)
                        .cloned()
                        .unwrap_or_default();
                    let seq_len = req.prompt_tokens.len() + gen.len();
                    (idx, seq_len)
                })
                .collect();

            for step_idx in 0..max_steps {
                if active_decode.is_empty() {
                    break;
                }

                let decode_batch_size = active_decode.len();
                let mut input_ids = Vec::with_capacity(decode_batch_size);
                let mut positions = Vec::with_capacity(decode_batch_size);
                let mut block_tables = Vec::with_capacity(decode_batch_size);
                let mut seq_lens = Vec::with_capacity(decode_batch_size);
                let mut request_ids = Vec::with_capacity(decode_batch_size);

                for (batch_idx, initial_seq_len) in &active_decode {
                    let request = &batch.decode_requests[*batch_idx];
                    let gen = self
                        .generated_tokens
                        .lock()
                        .get(&request.id)
                        .cloned()
                        .unwrap_or_default();
                    let last_token = *gen.last().unwrap_or(&0);
                    input_ids.push(last_token);
                    positions.push((initial_seq_len - 1 + step_idx) as u32);
                    seq_lens.push(initial_seq_len + step_idx);
                    request_ids.push(request.id);

                    if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                        block_tables.push(bt.iter().map(|b| b.0).collect());
                    } else {
                        block_tables.push(Vec::new());
                    }
                }

                let input_array = Array2::from_shape_vec((decode_batch_size, 1), input_ids)
                    .map_err(|e| {
                        RullurError::Backend(format!("Failed to create decode input array: {}", e))
                    })?;
                let position_array = Array2::from_shape_vec((decode_batch_size, 1), positions)
                    .map_err(|e| {
                        RullurError::Backend(format!("Failed to create position array: {}", e))
                    })?;

                let logits = if self.config.use_cuda_graphs {
                    self.model.forward_decode(
                        &input_array,
                        &position_array,
                        &self.kv_cache,
                        &block_tables,
                        &seq_lens,
                        &request_ids,
                    )?
                } else {
                    self.model.forward(
                        &input_array,
                        &position_array,
                        &self.kv_cache,
                        &block_tables,
                        &seq_lens,
                        &request_ids,
                    )?
                };

                let mut next_active = Vec::with_capacity(active_decode.len());

                for (idx, (batch_idx, initial_seq_len)) in active_decode.iter().enumerate() {
                    let request = &batch.decode_requests[*batch_idx];
                    let request_logits = logits.row(idx).to_owned();
                    let mut logits_vec = request_logits.to_vec();

                    // Apply structured generation
                    let constraint = self
                        .request_states
                        .lock()
                        .get(&request.id)
                        .and_then(|s| s.params.constraint.clone());

                    if let Some(ref constraint_type) = constraint {
                        if !matches!(constraint_type, ConstraintType::None) {
                            let generator = StructuredGenerator::new(
                                constraint_type.clone(),
                                self.vocabulary.clone(),
                            );
                            let gen = self
                                .generated_tokens
                                .lock()
                                .get(&request.id)
                                .cloned()
                                .unwrap_or_default();
                            let partial = self.tokenizer.decode(&gen, false).unwrap_or_default();
                            generator.apply_logit_mask(&mut logits_vec, &partial);

                            // Jump Forward Decoding
                            if let Some(jump_tokens) =
                                self.try_jump_forward(request.id, request, &eos_tokens)
                            {
                                stream_tokens.extend(jump_tokens);
                                let gen_len = self
                                    .generated_tokens
                                    .lock()
                                    .get(&request.id)
                                    .map(|t| t.len())
                                    .unwrap_or(0);
                                let is_max = gen_len >= request.max_tokens;
                                if !is_max {
                                    next_active.push((*batch_idx, *initial_seq_len));
                                }
                                continue;
                            }
                        }
                    }

                    let request_logits = ndarray::Array1::from_vec(logits_vec);

                    let temperature = self
                        .request_states
                        .lock()
                        .get(&request.id)
                        .map(|s| s.params.temperature)
                        .unwrap_or(1.0);

                    let token = if temperature <= 0.0 {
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

                    self.generated_tokens
                        .lock()
                        .entry(request.id)
                        .or_default()
                        .push(token);

                    let mut states = self.request_states.lock();
                    if let Some(state) = states.get_mut(&request.id) {
                        if state.first_token_time.is_none() {
                            state.first_token_time = Some(Instant::now());
                        }
                        state.num_generated += 1;
                    }
                    drop(states);

                    let is_eos = eos_tokens.contains(&token);
                    let is_max_tokens = self
                        .generated_tokens
                        .lock()
                        .get(&request.id)
                        .map(|t| t.len() >= request.max_tokens)
                        .unwrap_or(false);
                    let is_final = is_eos || is_max_tokens;

                    let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                        if s.params.logprobs > 0 {
                            Some(compute_logprob(&request_logits.to_vec(), token))
                        } else {
                            None
                        }
                    });

                    stream_tokens.push(StreamToken {
                        request_id: request.id,
                        token,
                        is_final,
                        logprob,
                    });

                    if is_final {
                        let generated_tokens = self
                            .generated_tokens
                            .lock()
                            .get(&request.id)
                            .cloned()
                            .unwrap_or_default();
                        self.complete_request_with_tokens(
                            request.id,
                            generated_tokens,
                            if is_eos {
                                StopReason::EndOfSequence
                            } else {
                                StopReason::MaxTokens
                            },
                        )?;
                    } else {
                        next_active.push((*batch_idx, *initial_seq_len));
                    }
                }

                active_decode = next_active;
            }
        }

        Ok(stream_tokens)
    }

    /// Complete a request with its generated tokens
    fn complete_request_with_tokens(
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
        }
        self.batcher.complete_request(request_id)?;
        self.generated_tokens.lock().remove(&request_id);

        // Remove from radix cache (decrement ref count, enable eviction)
        let _ = self.radix_cache.remove_request(request_id);

        Ok(())
    }

    /// Complete a request
    fn complete_request(&self, request_id: RequestId, stop_reason: StopReason) -> Result<()> {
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

    /// Attempt Jump Forward Decoding for a request.
    ///
    /// When a structured generation constraint allows exactly one valid next
    /// token, this method chains deterministic tokens and returns them as
    /// stream tokens, avoiding repeated model forward passes.
    ///
    /// Returns `Some(stream_tokens)` if jump-forward tokens were emitted,
    /// `None` if the constraint is not active or has >1 valid token.
    fn try_jump_forward(
        &self,
        request_id: RequestId,
        request: &Request,
        eos_tokens: &[u32],
    ) -> Option<Vec<StreamToken>> {
        let constraint = self
            .request_states
            .lock()
            .get(&request_id)
            .and_then(|s| s.params.constraint.clone())?;

        if matches!(constraint, ConstraintType::None) {
            return None;
        }

        let gen_tokens = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        let partial = self
            .tokenizer
            .decode(&gen_tokens, false)
            .unwrap_or_default();

        let generator = StructuredGenerator::new(constraint, self.vocabulary.clone());
        let jump_tokens = generator.jump_forward_decode(&partial, 16)?;

        let mut stream_tokens = Vec::new();

        for token in jump_tokens {
            self.batcher.update_request(request_id, token).ok()?;

            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request_id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            let gen_len = self
                .batcher
                .get_generated_tokens(request_id)
                .map(|t| t.len())
                .unwrap_or(0);
            let is_eos = eos_tokens.contains(&token);
            let is_max_tokens = gen_len >= request.max_tokens;
            let is_final = is_eos || is_max_tokens;

            stream_tokens.push(StreamToken {
                request_id,
                token,
                is_final,
                logprob: None, // Deterministic tokens don't have model logprobs
            });

            if is_final {
                let generated_tokens = self
                    .batcher
                    .get_generated_tokens(request_id)
                    .unwrap_or_default();
                let _ = self.complete_request_with_tokens(
                    request_id,
                    generated_tokens,
                    if is_eos {
                        StopReason::EndOfSequence
                    } else {
                        StopReason::MaxTokens
                    },
                );
                break;
            }
        }

        Some(stream_tokens)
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
        let now = Instant::now();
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
            _request_ids: &[RequestId],
        ) -> Result<Array2<f32>> {
            let batch_size = input_ids.shape()[0];
            Ok(Array2::from_elem(
                (batch_size, self.vocab_size),
                1.0 / self.vocab_size as f32,
            ))
        }

        fn vocab_size(&self) -> usize {
            self.vocab_size
        }

        fn eos_token_ids(&self) -> Vec<u32> {
            vec![self.eos_token]
        }
    }

    fn create_mock_tokenizer() -> Arc<HfTokenizer> {
        use tokenizers::models::bpe::BPE;
        let model = BPE::builder()
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        Arc::new(HfTokenizer::new(model))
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
            num_kv_heads: 8,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
            bos_token_id: None,
            prepend_bos: false,
            turboquant_config: None,
            chunk_size: 512,
            dtype: DataType::F32,
            draft_model_path: None,
            use_cuda_graphs: false,
            multi_step_size: 1,
            fp8_kv_cache: false,
            n_speculate: 4,
            disaggregated_config: None,
            offload_config: None,
        };

        let model = MockModel {
            vocab_size: 1000,
            eos_token: 2,
        };
        let tokenizer = create_mock_tokenizer();

        let engine = ServingEngine::new(model, tokenizer, config, None);
        assert!(engine.is_ok());

        let engine = engine.unwrap();
        assert_eq!(engine.num_waiting(), 0);
        assert_eq!(engine.num_running(), 0);
    }

    #[test]
    fn test_add_request_tokens() {
        let config = ServingConfig {
            max_batch_size: 4,
            max_tokens_per_batch: 256,
            block_size: 16,
            max_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            num_kv_heads: 8,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
            bos_token_id: None,
            prepend_bos: false,
            turboquant_config: None,
            chunk_size: 512,
            dtype: DataType::F32,
            draft_model_path: None,
            use_cuda_graphs: false,
            multi_step_size: 1,
            fp8_kv_cache: false,
            n_speculate: 4,
            disaggregated_config: None,
            offload_config: None,
        };

        let model = MockModel {
            vocab_size: 1000,
            eos_token: 2,
        };
        let tokenizer = create_mock_tokenizer();

        let engine = ServingEngine::new(model, tokenizer, config, None).unwrap();

        let params = GenerationParams {
            max_tokens: 10,
            ..Default::default()
        };

        let request_id = engine.add_request_tokens(vec![1, 2, 3], params).unwrap();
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
            num_kv_heads: 8,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
            bos_token_id: None,
            prepend_bos: false,
            turboquant_config: None,
            chunk_size: 512,
            dtype: DataType::F32,
            draft_model_path: None,
            use_cuda_graphs: false,
            multi_step_size: 1,
            fp8_kv_cache: false,
            n_speculate: 4,
            disaggregated_config: None,
            offload_config: None,
        };

        let model = MockModel {
            vocab_size: 1000,
            eos_token: 2,
        };
        let tokenizer = create_mock_tokenizer();

        let engine = ServingEngine::new(model, tokenizer, config, None).unwrap();

        let stats = engine.stats();
        assert_eq!(stats.total_requests, 0);
        assert_eq!(stats.completed_requests, 0);
        assert_eq!(stats.cache_utilization, 0.0);
    }

    #[test]
    fn test_disaggregated_serving_prefill_decode_split() {
        use crate::disaggregated::MemoryKvTransfer;
        use parking_lot::Mutex;
        use std::collections::HashMap;
        let inbox = Arc::new(Mutex::new(HashMap::new()));
        let prefill_connector = MemoryKvTransfer::with_rank(Arc::clone(&inbox), 0);
        let decode_connector = MemoryKvTransfer::with_rank(inbox, 0);

        let base_config = ServingConfig {
            max_batch_size: 4,
            max_tokens_per_batch: 256,
            block_size: 16,
            max_blocks: 100,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 64,
            max_seq_len: 128,
            request_timeout_secs: 60,
            bos_token_id: None,
            prepend_bos: false,
            turboquant_config: None,
            chunk_size: 0, // disable chunked prefill for simplicity
            dtype: DataType::F32,
            draft_model_path: None,
            use_cuda_graphs: false,
            multi_step_size: 1,
            fp8_kv_cache: false,
            n_speculate: 0,
            disaggregated_config: None,
            offload_config: None,
        };

        let mut prefill_config = base_config.clone();
        prefill_config.disaggregated_config = Some(crate::disaggregated::DisaggregatedConfig {
            role: NodeRole::Prefill,
            prefill_nodes: vec!["prefill".to_string()],
            decode_nodes: vec!["decode".to_string()],
            num_prefill_layers: 2,
            num_decode_layers: 2,
            async_transfer: false,
            max_concurrent_transfers: 4,
        });

        let mut decode_config = base_config.clone();
        decode_config.disaggregated_config = Some(crate::disaggregated::DisaggregatedConfig {
            role: NodeRole::Decode,
            prefill_nodes: vec!["prefill".to_string()],
            decode_nodes: vec!["decode".to_string()],
            num_prefill_layers: 2,
            num_decode_layers: 2,
            async_transfer: false,
            max_concurrent_transfers: 4,
        });

        // Use a mock model where token 0 is always the argmax to avoid hitting EOS immediately.
        struct NonEosMockModel {
            vocab_size: usize,
        }
        impl ServableModel for NonEosMockModel {
            fn forward(
                &self,
                input_ids: &Array2<u32>,
                _positions: &Array2<u32>,
                _kv_cache: &PagedKVCache,
                _block_tables: &[Vec<usize>],
                _seq_lens: &[usize],
                _request_ids: &[RequestId],
            ) -> Result<Array2<f32>> {
                let batch_size = input_ids.shape()[0];
                let mut logits = Array2::from_elem((batch_size, self.vocab_size), 0.01f32);
                for mut row in logits.rows_mut() {
                    row[0] = 1.0;
                }
                Ok(logits)
            }
            fn vocab_size(&self) -> usize {
                self.vocab_size
            }
            fn eos_token_ids(&self) -> Vec<u32> {
                vec![99]
            }
        }
        let prefill_model = NonEosMockModel { vocab_size: 100 };
        let decode_model = NonEosMockModel { vocab_size: 100 };
        let tokenizer = create_mock_tokenizer();

        let prefill_engine =
            ServingEngine::new(prefill_model, tokenizer.clone(), prefill_config, None).unwrap();
        let decode_engine =
            ServingEngine::new(decode_model, tokenizer, decode_config, None).unwrap();

        prefill_engine.set_kv_connector(Arc::new(prefill_connector));
        decode_engine.set_kv_connector(Arc::new(decode_connector));

        let params = GenerationParams {
            max_tokens: 3,
            temperature: 0.0,
            ..Default::default()
        };

        let request_id = prefill_engine
            .add_request_tokens(vec![1, 2, 3], params.clone())
            .unwrap();
        assert_eq!(request_id.0, 1);
        assert!(prefill_engine.has_pending());

        // Run prefill engine step: prefill completes and sends KV
        let _ = prefill_engine.step().unwrap();
        assert!(!prefill_engine.has_pending());

        // Register the same request on the decode engine before running steps
        let decode_req_id = decode_engine
            .add_request_tokens(vec![1, 2, 3], params)
            .unwrap();
        assert_eq!(decode_req_id.0, 1); // fresh engine counter starts at 1

        // Decode engine receives KV and starts generating
        let mut total_tokens = 0;
        for _ in 0..10 {
            let tokens = decode_engine.step().unwrap();
            total_tokens += tokens.len();
            if !decode_engine.has_pending() {
                break;
            }
        }

        // Should have generated max_tokens decode steps
        assert_eq!(total_tokens, 3);
    }
}
