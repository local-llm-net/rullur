//! Rullur Executor
//!
//! Executes compute graphs on hardware backends

pub mod executor;
pub mod session;
pub mod sampling;
pub mod kv_cache;
pub mod generator;
pub mod weight_loader;
pub mod batching;
pub mod batched_generator;
pub mod speculative;
pub mod lora;
pub mod streaming;
pub mod paged_attention;
pub mod structured_generation;

pub use executor::Executor;
pub use session::InferenceSession;
pub use sampling::{sample_token, SamplingStrategy};
pub use kv_cache::{KVCache, LayerCache};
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
};
