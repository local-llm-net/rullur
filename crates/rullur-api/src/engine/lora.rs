//! Inference engine sub-module — split out of the original `engine.rs`.
//!
//! Each sub-file adds an `impl InferenceEngine` block. Private helpers are
//! `pub(super)` so siblings and `mod.rs` can call them.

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
    EngineStats as ServingEngineStats, GenerationOutput, GenerationParams, InferenceSession,
    LoRAAdapter, PagedKVCache, SamplingStrategy, ServableModel, ServingConfig, ServingEngine,
    SpeculativeConfig, SpeculativeGenerator, StreamToken, Vocabulary,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{
    map_backend_selection, BackendSelection, DistributedInitResult, EngineStats,
    ExecutorStreamEvent, GenerationRequest, GenerationResult, InferenceEngine, LayerBoundary,
    PendingRequest, SessionBackedModel,
};

impl InferenceEngine {
    /// Load a LoRA adapter from a directory.
    ///
    /// Returns the adapter name on success.
    pub fn load_lora_adapter(&self, path: &std::path::Path) -> ApiResult<String> {
        if let Some(ref engine) = self.serving_engine {
            engine
                .load_lora_adapter(path)
                .map_err(|e| ApiError::Internal(format!("Failed to load LoRA adapter: {}", e)))
        } else {
            Err(ApiError::ServiceUnavailable(
                "No model loaded; cannot load LoRA adapter".to_string(),
            ))
        }
    }

    /// Unload a LoRA adapter by name.
    pub fn unload_lora_adapter(&self, name: &str) {
        if let Some(ref engine) = self.serving_engine {
            engine.unload_lora_adapter(name);
        }
    }

    /// Activate a LoRA adapter by name.
    pub fn activate_lora_adapter(&self, name: &str) -> ApiResult<()> {
        if let Some(ref engine) = self.serving_engine {
            engine
                .activate_lora_adapter(name)
                .map_err(|e| ApiError::Internal(format!("Failed to activate LoRA adapter: {}", e)))
        } else {
            Err(ApiError::ServiceUnavailable(
                "No model loaded; cannot activate LoRA adapter".to_string(),
            ))
        }
    }

    /// List all registered LoRA adapter names.
    pub fn list_lora_adapters(&self) -> Vec<String> {
        if let Some(ref engine) = self.serving_engine {
            engine.list_lora_adapters()
        } else {
            Vec::new()
        }
    }

    /// Get the currently active LoRA adapter name.
    pub fn current_adapter(&self) -> Option<String> {
        if let Some(ref _engine) = self.serving_engine {
            // Try to get from the model's current_adapter if it implements it
            // Since we can't call current_adapter on dyn ServableModel,
            // we track it locally on the engine for API purposes.
            None
        } else {
            None
        }
    }
}
