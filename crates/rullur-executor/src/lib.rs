//! Rullur Executor
//!
//! Executes compute graphs on hardware backends

pub mod backend_detection;
pub mod backend_manager;
pub mod batched_generator;
pub mod batching;
pub mod dfa_engine;
pub mod disaggregated;
pub mod executor;
pub mod generator;
pub mod grammar;
pub mod grammar_engine;
pub mod kv_cache;
pub mod lora;
pub mod mamba;
pub mod memory_pool;
pub mod multimodal;
pub mod paged_attention;
pub mod sampling;
pub mod serving_engine;
pub mod session;
pub mod speculative;
pub mod streaming;
#[deprecated(
    since = "0.4.0",
    note = "Use `structured_generation` instead — this module will be removed in a future release"
)]
pub mod structured_gen;
pub mod structured_generation;
pub mod weight_loader;
pub mod zero_alloc_executor;

pub use backend_manager::{BackendCapabilities, BackendContext, BackendRegistry, MemoryStats};
pub use batched_generator::{
    BatchGenerationConfig, BatchStats, BatchedTextGenerator, GenerationResult, StopReason,
};
pub use batching::{Batch, ContinuousBatcher, DynamicBatcher};
pub use executor::Executor;
pub use generator::{GenerationConfig, GenerationStats, TextGenerator};
pub use grammar_engine::{GrammarCache, GrammarEngine};
pub use kv_cache::{KVCache, LayerCache};
pub use lora::{LoRAAdapter, LoRAConfig, LoRAManager, LoRAWeights};
pub use memory_pool::{BlockHandle, MemoryPoolManager, PoolStats, PoolType};
pub use paged_attention::radix_cache::RadixStats;
pub use paged_attention::{CacheConfig, PagedKVCache};
pub use sampling::{sample_token, SamplingStrategy};
pub use serving_engine::{
    EngineStats, GenerationOutput, GenerationParams, OffloadConfig, ServableModel, ServingConfig,
    ServingEngine, StopReason as ServingStopReason, StreamToken as ServingStreamToken,
};
pub use session::{AttentionOpInfo, AttentionType, DecodeSnapshot, InferenceSession};
pub use speculative::{
    apply_temperature_softmax, sample_categorical, SpeculativeConfig, SpeculativeGenerator,
    SpeculativeStats, VerificationResult,
};
pub use streaming::{
    collect_stream, print_stream, StreamConfig, StreamStatus, StreamToken, StreamingGenerator,
    StreamingGeneratorBuilder, TokenStats,
};
pub use structured_generation::{
    ChoiceGenerator, ConstraintType, JsonGenerator, RegexGenerator, StructuredGenerator, TokenMask,
    Vocabulary,
};
pub use weight_loader::{LoadStats, WeightLoader};
pub use zero_alloc_executor::{ZeroAllocExecutor, ZeroAllocStats};
