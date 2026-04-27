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
//! ```rust,no_run
//! use rullur_distributed::{BackendConfig, NngBackend, DistributedTensor};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // Initialize backend from environment
//!     let config = BackendConfig::from_env()?;
//!     let mut backend = NngBackend::new(config).await?;
//!     backend.initialize().await?;
//!
//!     // Create tensor
//!     let data = vec![1.0f32; 1024];
//!     let shape = rullur_core::TensorShape::new(
//!         vec![32, 32],
//!         rullur_core::DataType::F32
//!     );
//!     let mut tensor = DistributedTensor::from_f32(
//!         &data,
//!         shape,
//!         rullur_distributed::Device::Cpu
//!     );
//!
//!     // All-reduce across all GPUs
//!     backend.all_reduce(&mut tensor, rullur_distributed::CollectiveOp::Sum).await?;
//!
//!     Ok(())
//! }
//! ```

pub mod backend;
pub mod tensor;
pub mod nng_backend;
pub mod tensor_parallel;
pub mod attention;
pub mod pipeline_parallel;
pub mod hybrid_parallel;
pub mod expert_parallel;

// NCCL backend (optional - requires CUDA)
#[cfg(feature = "cuda")]
pub mod nccl_backend;

pub use backend::{
    BackendConfig, CollectiveOp, DistributedBackend, ProcessGroup,
};
pub use tensor::{Device, DistributedTensor};
pub use nng_backend::NngBackend;

#[cfg(feature = "cuda")]
pub use nccl_backend::NcclBackend;

#[cfg(feature = "cuda")]
pub use cudarc::nccl::Id as NcclId;

pub use tensor_parallel::{ColumnParallelLinear, RowParallelLinear, ParallelEmbedding};
pub use attention::TensorParallelAttention;
pub use pipeline_parallel::{
    PipelineConfig, PipelineStage, PipelineScheduler, GPipeScheduler,
    Activation, LayerWeights,
};
pub use hybrid_parallel::{ParallelConfig, HybridProcessGroups, HybridParallelManager};
pub use expert_parallel::{ExpertParallelMoELayer, TokenRouting, all_to_all_tokens};

// Re-export core types
pub use rullur_core::{DataType, Result, RullurError, TensorShape};
