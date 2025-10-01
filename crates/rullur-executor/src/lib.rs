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
