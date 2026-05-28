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
    /// Get current statistics
    pub fn get_stats(&self) -> EngineStats {
        self.stats.read().clone()
    }

    /// Check if engine has a loaded model
    pub fn has_model(&self) -> bool {
        self.serving_engine.is_some()
    }

    /// Get model name
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Check if engine is loaded (not placeholder)
    pub fn is_loaded(&self) -> bool {
        self.serving_engine.is_some() || self.session.is_some()
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    pub fn backend(&self) -> BackendSelection {
        self.backend_type
    }

    /// Get backend type
    pub fn backend_type(&self) -> BackendSelection {
        self.backend_type
    }

    /// Get the serving engine stats if available
    pub fn serving_stats(&self) -> Option<rullur_executor::EngineStats> {
        self.serving_engine.as_ref().map(|e| e.stats())
    }

    /// Per-op fallback counts from the backend. CPU backend returns empty;
    /// CUDA backend returns one entry per micro-op type that fell back to a
    /// host bridge instead of executing natively. Surfaced to `/metrics` and
    /// `/health/ready` so the "fallback count = 0" v1 release gate is
    /// observable from the live server.
    pub fn fallback_counts(&self) -> std::collections::HashMap<String, u64> {
        self.backend.fallback_counts()
    }

    /// Total fallback count across all micro-op types. Returns 0 for backends
    /// that don't track fallbacks (CPU, Metal, etc.).
    pub fn fallback_count_total(&self) -> u64 {
        self.fallback_counts().values().sum()
    }

    /// Get GPU memory info from the backend.
    /// Returns (total, free) if the backend supports it, None otherwise.
    pub fn gpu_memory_info(&self) -> Option<(usize, usize)> {
        let total = self.backend.total_memory();
        if total == 0 {
            return None;
        }
        let free = self.backend.free_memory();
        Some((total, free))
    }

    /// Compute GPU cache usage as a fraction: (total - free) / total.
    /// Returns 0.0 if GPU info is not available.
    pub fn gpu_cache_usage(&self) -> f32 {
        if let Some((total, free)) = self.gpu_memory_info() {
            if total == 0 {
                return 0.0;
            }
            (total - free) as f32 / total as f32
        } else {
            0.0
        }
    }

    /// Create a ServingEngine for continuous batching from the loaded session
    ///
    /// Returns None if no session is available.
    pub fn create_serving_engine(&self) -> Option<Arc<ServingEngine<SessionBackedModel>>> {
        self.serving_engine.clone()
    }
}
