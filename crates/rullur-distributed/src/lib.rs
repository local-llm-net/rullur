//! Scaffolded for E7 multi-node (not yet started): the NNG/CPU path and most
//! parallel layers are stubbed store-and-not-read state. Silence dead_code
//! crate-wide until E7 wires them up; remove this allow once E7 lands.
#![allow(dead_code)]
//! Distributed inference for Rullur
//!
//! This crate provides distributed training and inference capabilities:
//! - **Tensor Parallelism**: Split large models across multiple GPUs
//! - **Pipeline Parallelism**: Split layers across multiple GPUs
//! - **Data Parallelism**: Parallel request processing
//!
//! # Architecture
//!
//! ```text
//! Layer 1: Communication (DistributedBackend)
//!          ↓
//! Layer 2: Distributed Tensor Primitives
//!          ↓
//! Layer 3: Tensor/Pipeline Parallel Layers
//!          ↓
//! Layer 4: Coordinator & Scheduler
//! ```
//!
//! # Example: Tensor Parallel Inference
//!
//! Marked `ignore` because it requires a running multi-process environment
//! with the `RANK`/`WORLD_SIZE`/`MASTER_ADDR` env vars set and an NNG-reachable
//! peer. The shape of the example is the supported public API.
//!
//! ```ignore
//! use rullur_distributed::{
//!     backend::{BackendConfig, DistributedBackend},
//!     nng_backend::NngBackend,
//!     tensor::{DistributedTensor, Device},
//!     backend::CollectiveOp,
//! };
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let config = BackendConfig::from_env()?;
//!     let mut backend = NngBackend::new(config).await?;
//!     backend.initialize().await?;
//!
//!     let data = vec![1.0f32; 1024];
//!     let shape = rullur_core::TensorShape::new(
//!         vec![32, 32],
//!         rullur_core::DataType::F32,
//!     );
//!     let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);
//!
//!     backend.all_reduce(&mut tensor, CollectiveOp::Sum).await?;
//!     Ok(())
//! }
//! ```

pub mod attention;
pub mod backend;
pub mod expert_parallel;
pub mod hybrid_parallel;
pub mod nng_backend;
pub mod pipeline_parallel;
pub mod tensor;
pub mod tensor_parallel;

// NCCL backend (optional - requires CUDA)
#[cfg(feature = "cuda")]
pub mod nccl_backend;

pub use backend::{BackendConfig, CollectiveOp, DistributedBackend, ProcessGroup};
pub use nng_backend::NngBackend;
pub use tensor::{Device, DistributedTensor};

#[cfg(feature = "cuda")]
pub use nccl_backend::NcclBackend;

#[cfg(feature = "cuda")]
pub use cudarc::nccl::Id as NcclId;

pub use attention::TensorParallelAttention;
pub use expert_parallel::{all_to_all_tokens, ExpertParallelMoELayer, TokenRouting};
pub use hybrid_parallel::{HybridParallelManager, HybridProcessGroups, ParallelConfig};
pub use pipeline_parallel::{
    Activation, GPipeScheduler, LayerWeights, PipelineConfig, PipelineScheduler, PipelineStage,
};
pub use tensor_parallel::{ColumnParallelLinear, ParallelEmbedding, RowParallelLinear};

// Re-export core types
pub use rullur_core::{DataType, Result, RullurError, TensorShape};
