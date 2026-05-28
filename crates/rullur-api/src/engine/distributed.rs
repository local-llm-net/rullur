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
use rullur_distributed::NcclId;
#[cfg(feature = "cuda")]
use rullur_distributed::{BackendConfig, NcclBackend};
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
    /// Set the distributed parallel configuration.
    pub fn with_parallel_config(mut self, config: rullur_distributed::ParallelConfig) -> Self {
        self.parallel_config = Some(config);
        self
    }

    /// Get the tensor-parallel size (1 if not configured).
    pub fn tp_size(&self) -> usize {
        self.parallel_config
            .map(|c| c.tensor_parallel_size)
            .unwrap_or(1)
    }

    /// Get the pipeline-parallel size (1 if not configured).
    pub fn pp_size(&self) -> usize {
        self.parallel_config
            .map(|c| c.pipeline_parallel_size)
            .unwrap_or(1)
    }

    /// Get the tensor-parallel rank.
    pub fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    /// Get the pipeline-parallel rank.
    pub fn pp_rank(&self) -> usize {
        self.pp_rank
    }

    /// Attempt to initialize distributed backend from environment variables.
    ///
    /// Detects `RANK` and `WORLD_SIZE` env vars. If world size > 1 and the CUDA
    /// feature is enabled, creates an NCCL backend and a HybridParallelManager.
    #[cfg(feature = "cuda")]
    pub(super) fn try_init_distributed() -> DistributedInitResult {
        let config = match BackendConfig::from_env() {
            Ok(c) => c,
            Err(_) => return (None, None, None, 0, 0),
        };
        if config.world_size <= 1 {
            return (None, None, None, 0, 0);
        }
        let nccl_id = match NcclId::new() {
            Ok(id) => id,
            Err(e) => {
                tracing::warn!("Failed to create NCCL ID: {:?}", e);
                return (None, None, None, 0, 0);
            }
        };
        let backend = match futures::executor::block_on(NcclBackend::new(config.clone(), nccl_id)) {
            Ok(b) => Arc::new(b) as Arc<dyn DistributedBackend>,
            Err(e) => {
                tracing::warn!("Failed to create NCCL backend: {}", e);
                return (None, None, None, 0, 0);
            }
        };
        let parallel_config = ParallelConfig::new(config.world_size, 1, 1, config.world_size);
        let manager = Arc::new(HybridParallelManager::new(parallel_config, backend.clone()));
        let tp_rank = manager.tensor_parallel_rank();
        let pp_rank = manager.pipeline_stage();
        tracing::info!(
            "Initialized NCCL distributed backend: rank={}/{}, tp_rank={}, pp_rank={}",
            config.rank,
            config.world_size,
            tp_rank,
            pp_rank
        );
        (
            Some(backend),
            Some(manager),
            Some(parallel_config),
            tp_rank,
            pp_rank,
        )
    }

    #[cfg(not(feature = "cuda"))]
    pub(super) fn try_init_distributed() -> DistributedInitResult {
        (None, None, None, 0, 0)
    }
}
