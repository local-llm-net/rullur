//! Inference engine
//!
//! Manages model loading and inference execution through a unified ServingEngine
//! with continuous batching, PagedAttention, and streaming support.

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
    InferenceSession, PagedKVCache, SamplingStrategy, ServableModel, ServingConfig, ServingEngine,
    SpeculativeConfig, SpeculativeGenerator,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

// Sub-modules: split from the original `engine.rs`.
pub(crate) mod construction;
mod distributed;
mod generation;
mod inspection;
mod lora;
mod session_model;
mod shutdown;
mod step_loop;
mod tokenization;

pub use session_model::SessionBackedModel;

/// Backend selection for inference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendSelection {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "rocm")]
    Rocm,
    #[cfg(feature = "metal")]
    Metal,
    Auto,
}

/// Engine statistics for /metrics endpoint
#[derive(Debug, Default, Clone)]
pub struct EngineStats {
    pub requests_completed: u64,
    pub requests_failed: u64,
    pub total_generation_time: f64,
    pub total_tokens_generated: u64,
    pub num_running: usize,
    pub num_waiting: usize,
    pub prompt_tokens_processed: u64,
    pub cache_utilization: f32,
}

/// Layer boundary within the compute graph for KV cache interception
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct LayerBoundary {
    /// Index of the pre-attention norm op (start of attention block)
    norm_op_idx: usize,
    /// Index of the K projection op
    k_proj_op_idx: usize,
    /// Index of the V projection op
    v_proj_op_idx: usize,
    /// Index of the RoPE op
    rope_op_idx: usize,
    /// Index of the FlashAttention op
    attention_op_idx: usize,
    /// Output tensor ID of K projection (pre-RoPE)
    k_proj_output: rullur_core::TensorId,
    /// Output tensor ID of V projection
    v_proj_output: rullur_core::TensorId,
    /// Output tensor ID of K after RoPE (k_rope)
    k_rope_output: rullur_core::TensorId,
    /// Output tensor ID of Q after RoPE (q_rope)
    q_rope_output: rullur_core::TensorId,
    /// Output tensor ID of attention output
    attn_output: rullur_core::TensorId,
    /// Number of KV heads in this layer
    num_kv_heads: usize,
    /// Head dimension in this layer
    head_dim: usize,
}

/// Inference engine
///
/// Primary interface between HTTP API handlers and the execution backend.
/// Uses ServingEngine for continuous batching with PagedAttention when a model
/// is loaded. Falls back to placeholder mode when no model is available.
#[allow(dead_code)]
pub struct InferenceEngine {
    model_name: String,
    tokenizer: Arc<tokenizers::Tokenizer>,
    backend: Arc<dyn Backend>,
    backend_type: BackendSelection,
    allow_placeholder: bool,
    stats: parking_lot::RwLock<EngineStats>,
    vocab_size: usize,
    eos_token_id: u32,
    /// Additional EOS token IDs (e.g., Llama-3.1 uses both 128001 and 128009)
    additional_eos_token_ids: Vec<u32>,
    /// BOS token ID (e.g., 128000 for Llama-3, 1 for Llama-2)
    bos_token_id: Option<u32>,

    /// ServingEngine for continuous batching (set when model is loaded)
    serving_engine: Option<Arc<ServingEngine<SessionBackedModel>>>,

    /// Channel for submitting generation requests to the step loop
    request_tx: Option<mpsc::UnboundedSender<GenerationRequest>>,

    /// Background step loop handle
    step_loop_handle: Option<tokio::task::JoinHandle<()>>,

    /// Shutdown flag for the step loop
    shutdown_flag: Arc<std::sync::atomic::AtomicBool>,

    /// Raw inference session (used for embeddings and direct inference)
    session: Option<Arc<InferenceSession>>,

    /// Optional draft model session for speculative decoding
    draft_session: Option<Arc<InferenceSession>>,

    /// Speculative generator (initialized when draft model is available)
    speculative: Option<parking_lot::Mutex<SpeculativeGenerator>>,

    /// Distributed parallel configuration (TP / PP / DP)
    parallel_config: Option<rullur_distributed::ParallelConfig>,

    /// Tensor-parallel rank (0 if not distributed)
    tp_rank: usize,

    /// Pipeline-parallel rank (0 if not distributed)
    pp_rank: usize,

    /// Distributed backend for TP/PP/DP collectives
    distributed_backend: Option<Arc<dyn DistributedBackend>>,

    /// Hybrid parallel manager (coordinates TP + PP + DP)
    hybrid_manager: Option<Arc<HybridParallelManager>>,

    /// Data type for inference (F32, F16, BF16)
    dtype: DataType,
}

/// Internal generation request
struct GenerationRequest {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    logprobs: usize,
    /// Optional constraint for structured generation (regex, JSON schema, etc.)
    constraint: Option<rullur_executor::ConstraintType>,
    /// Optional LoRA adapter name for this generation
    lora_adapter: Option<String>,
    /// Stop sequences as token ID vectors (already tokenized)
    stop_sequences: Vec<Vec<u32>>,
    result_tx: tokio::sync::oneshot::Sender<GenerationResult>,
    /// Optional streaming channel for token-by-token delivery
    stream_tx: Option<mpsc::Sender<ExecutorStreamEvent>>,
}

/// Internal generation result
struct GenerationResult {
    tokens: Vec<u32>,
    finish_reason: String,
    logprobs: Vec<f32>,
}

/// Tracks a pending request in the step loop
struct PendingRequest {
    result_tx: tokio::sync::oneshot::Sender<GenerationResult>,
    stream_tx: Option<mpsc::Sender<ExecutorStreamEvent>>,
    position: usize,
    logprobs: Vec<f32>,
}

/// Return type for `InferenceEngine::try_init_distributed` to avoid clippy::type_complexity.
type DistributedInitResult = (
    Option<Arc<dyn DistributedBackend>>,
    Option<Arc<HybridParallelManager>>,
    Option<ParallelConfig>,
    usize,
    usize,
);

fn map_backend_selection(backend_type: BackendType) -> BackendSelection {
    if backend_type.is_cuda() {
        #[cfg(feature = "cuda")]
        {
            return BackendSelection::Cuda;
        }
        #[cfg(not(feature = "cuda"))]
        {
            return BackendSelection::Auto;
        }
    }

    if backend_type.is_rocm() {
        #[cfg(feature = "rocm")]
        {
            return BackendSelection::Rocm;
        }
        #[cfg(not(feature = "rocm"))]
        {
            return BackendSelection::Auto;
        }
    }

    if backend_type.is_metal() {
        #[cfg(feature = "metal")]
        {
            return BackendSelection::Metal;
        }
        #[cfg(not(feature = "metal"))]
        {
            return BackendSelection::Auto;
        }
    }

    match backend_type {
        BackendType::Cpu => BackendSelection::Cpu,
        _ => BackendSelection::Auto,
    }
}

/// Streaming event from the engine
#[derive(Debug, Clone)]
pub struct ExecutorStreamEvent {
    pub token_id: u32,
    pub text: String,
    pub position: usize,
    pub is_final: bool,
    pub logprob: Option<f32>,
}
