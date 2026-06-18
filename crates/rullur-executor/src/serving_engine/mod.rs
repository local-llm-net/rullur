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

#[allow(unused_imports)]
use crate::disaggregated::{DisaggregatedConfig, KvTransferConnector, NodeRole};
use crate::lora::LoRAManager;
use crate::paged_attention::block_manager::RequestId;
use crate::paged_attention::radix_cache::RadixCache;
use crate::paged_attention::{
    BlockAllocator, CacheConfig, ChunkConfig, ChunkedPrefillScheduler, ContinuousBatcher,
    PagedKVCache,
};
use crate::structured_generation::{ConstraintType, Vocabulary};
use ndarray::Array2;
use parking_lot::Mutex;
use rullur_core::quantization_turboquant::TurboQuantConfig;
use rullur_core::{DataType, Result};
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer as HfTokenizer;

// Sub-modules: split from the original `serving_engine.rs`.
mod lifecycle;
mod lora;
mod stats;
mod step;
mod step_chunked;
mod step_continuous;
mod step_speculative;
mod step_standard;

pub use stats::EngineStats;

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
#[derive(Debug, Clone, Default)]
pub struct OffloadConfig {
    /// Enable KV cache CPU offloading: copy blocks to host memory when not in use.
    pub cpu_offload: bool,
    /// Enable layer-wise weight streaming (stub: not yet implemented).
    pub layer_streaming: bool,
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
pub(super) fn compute_logprob(logits: &[f32], token: u32) -> f32 {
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
pub(super) struct InternalRequest {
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
pub(super) struct DraftRequestState {
    /// Whether the draft KV cache has been prefilled for this request.
    _is_warm: bool,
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
    _stream_buffer: Mutex<Vec<StreamToken>>,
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
                // Gate the chunked scheduler to the same GPU KV-cache slot
                // budget as the continuous batcher. `ServingConfig.max_batch_size`
                // is already `min(max_batch_size, gpu_max_batch)` (construction.rs),
                // so under the default `gpu_max_batch = 1` this holds each batch
                // to one request — matching the 1-slot cache and preventing the
                // "out of slots" ERROR flood (KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md).
                max_batch_size: config.max_batch_size,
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
            _stream_buffer: Mutex::new(Vec::new()),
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

    /// Check whether the generated tokens for `request_id` end with any of the
    /// configured stop sequences. Returns the matched stop sequence if found.
    pub(super) fn check_stop_sequences(&self, request_id: RequestId) -> Option<Vec<u32>> {
        let stop_sequences = self
            .request_states
            .lock()
            .get(&request_id)
            .map(|s| s.params.stop_sequences.clone())
            .unwrap_or_default();
        if stop_sequences.is_empty() {
            return None;
        }
        let generated = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        stop_sequences.into_iter().find(|seq| {
            seq.len() <= generated.len() && generated[generated.len() - seq.len()..] == seq[..]
        })
    }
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
