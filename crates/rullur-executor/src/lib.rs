//! Rullur Executor
//!
//! Executes compute graphs on hardware backends

pub mod executor;
pub mod session;
pub mod sampling;
pub mod kv_cache;
pub mod memory_pool;
pub mod zero_alloc_executor;
pub mod backend_manager;
pub mod backend_detection;
pub mod generator;
pub mod weight_loader;
pub mod batching;
pub mod batched_generator;
pub mod speculative;
pub mod lora;
pub mod streaming;
pub mod multimodal;
#[deprecated(
    since = "0.4.0",
    note = "Use `structured_generation` instead — this module will be removed in a future release"
)]
pub mod structured_gen;
pub mod paged_attention;
pub mod structured_generation;
pub mod grammar;
pub mod grammar_engine;
pub mod dfa_engine;
pub mod disaggregated;
pub mod serving_engine;
pub mod mamba;

pub use executor::Executor;
pub use session::{InferenceSession, AttentionOpInfo, AttentionType, DecodeSnapshot};
pub use sampling::{sample_token, SamplingStrategy};
pub use kv_cache::{KVCache, LayerCache};
pub use memory_pool::{MemoryPoolManager, PoolType, BlockHandle, PoolStats};
pub use paged_attention::{PagedKVCache, CacheConfig};
pub use zero_alloc_executor::{ZeroAllocExecutor, ZeroAllocStats};
pub use backend_manager::{BackendRegistry, BackendContext, BackendCapabilities, MemoryStats};
pub use generator::{GenerationConfig, GenerationStats, TextGenerator};
pub use weight_loader::{LoadStats, WeightLoader};
pub use batching::{Batch, DynamicBatcher, ContinuousBatcher};
pub use batched_generator::{
    BatchedTextGenerator, BatchGenerationConfig, GenerationResult, StopReason, BatchStats,
};
pub use speculative::{
    SpeculativeConfig, SpeculativeGenerator, SpeculativeStats,
    VerificationResult, apply_temperature_softmax, sample_categorical,
};
pub use lora::{
    LoRAAdapter, LoRAConfig, LoRAManager, LoRAWeights,
};
pub use streaming::{
    StreamConfig, StreamStatus, StreamToken, StreamingGenerator,
    StreamingGeneratorBuilder, TokenStats, collect_stream, print_stream,
};
pub use structured_generation::{
    ConstraintType, StructuredGenerator, Vocabulary,
    TokenMask, JsonGenerator, RegexGenerator, ChoiceGenerator,
};
pub use grammar_engine::{GrammarEngine, GrammarCache};
pub use serving_engine::{
    ServingEngine, ServingConfig, GenerationParams, GenerationOutput,
    StopReason as ServingStopReason, StreamToken as ServingStreamToken, EngineStats,
    ServableModel,
};
pub use paged_attention::radix_cache::RadixStats;
