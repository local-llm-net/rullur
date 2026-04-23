//! NCCL-based distributed backend for NVIDIA GPUs
//!
//! Uses NVIDIA's NCCL (NVIDIA Collective Communications Library) for high-performance
//! GPU-to-GPU communication within a single node or across multiple nodes.
//!
//! NCCL provides:
//! - All-reduce, broadcast, reduce-scatter, all-gather operations
//! - Optimized for NVIDIA GPU interconnects (NVLink, PCIe, InfiniBand)
//! - Much faster than CPU-based communication for GPU tensors
//!
//! # Requirements
//! - NVIDIA GPU with CUDA support
//! - NCCL library installed
//! - Build with `--features cuda`

#![cfg(feature = "cuda")]

use async_trait::async_trait;
use cudarc::driver::{CudaDevice, CudaSlice};
use cudarc::nccl::{
    Id as NcclId, Comm as NcclComm, ReduceOp as NcclReduceOp,
};
use parking_lot::RwLock;
use std::sync::Arc;
use tracing::{debug, info};

use crate::backend::{BackendConfig, CollectiveOp, DistributedBackend, ProcessGroup};
use crate::tensor::DistributedTensor;
use rullur_core::{Result, RullurError};

/// Low-level NCCL communicator for direct GPU buffer operations.
///
/// Wraps a single `NcclComm` and its associated CUDA device,
/// exposing `all_reduce`, `broadcast`, `send`, and `recv` on
/// `CudaSlice` buffers (both `f32` and `half::f16`).
pub struct NcclCommunicator {
    comm: Arc<NcclComm>,
    device: Arc<CudaDevice>,
    rank: usize,
    world_size: usize,
}

impl NcclCommunicator {
    /// Build a communicator from an already-created `NcclBackend`.
    pub fn from_backend(backend: &NcclBackend) -> Self {
        Self {
            comm: backend.comm.clone(),
            device: backend.device.clone(),
            rank: backend.rank,
            world_size: backend.world_size,
        }
    }

    /// Create a communicator directly from configuration.
    pub async fn new(config: &BackendConfig, nccl_id: NcclId) -> Result<Self> {
        let rank = config.rank;
        let world_size = config.world_size;
        let local_rank = std::env::var("LOCAL_RANK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(rank % 8);

        let device = CudaDevice::new(local_rank)
            .map_err(|e| RullurError::Backend(format!("Failed to initialize CUDA device {}: {}", local_rank, e)))?;

        let comm = NcclComm::from_rank(device.clone(), rank, world_size, nccl_id)
            .map_err(|e| RullurError::Backend(format!("Failed to create NCCL communicator: {}", e)))?;

        Ok(Self {
            comm: Arc::new(comm),
            device: Arc::new(device),
            rank,
            world_size,
        })
    }

    fn to_nccl_op(op: CollectiveOp) -> NcclReduceOp {
        match op {
            CollectiveOp::Sum => NcclReduceOp::Sum,
            CollectiveOp::Product => NcclReduceOp::Prod,
            CollectiveOp::Max => NcclReduceOp::Max,
            CollectiveOp::Min => NcclReduceOp::Min,
            CollectiveOp::Average => NcclReduceOp::Avg,
        }
    }

    /// All-reduce for `f32` device buffers (in-place).
    pub fn all_reduce_f32(
        &self,
        buffer: &CudaSlice<f32>,
        op: CollectiveOp,
    ) -> Result<()> {
        let nccl_op = Self::to_nccl_op(op);
        self.comm
            .all_reduce(buffer, buffer, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("NCCL all_reduce f32 failed: {}", e)))?;
        Ok(())
    }

    /// All-reduce for `half::f16` device buffers (in-place).
    pub fn all_reduce_f16(
        &self,
        buffer: &CudaSlice<half::f16>,
        op: CollectiveOp,
    ) -> Result<()> {
        let nccl_op = Self::to_nccl_op(op);
        self.comm
            .all_reduce(buffer, buffer, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("NCCL all_reduce f16 failed: {}", e)))?;
        Ok(())
    }

    /// Broadcast an `f32` device buffer from `root` to all ranks.
    pub fn broadcast_f32(
        &self,
        buffer: &CudaSlice<f32>,
        root: usize,
    ) -> Result<()> {
        self.comm
            .broadcast(buffer, buffer, root)
            .map_err(|e| RullurError::Backend(format!("NCCL broadcast f32 failed: {}", e)))?;
        Ok(())
    }

    /// Broadcast an `f16` device buffer from `root` to all ranks.
    pub fn broadcast_f16(
        &self,
        buffer: &CudaSlice<half::f16>,
        root: usize,
    ) -> Result<()> {
        self.comm
            .broadcast(buffer, buffer, root)
            .map_err(|e| RullurError::Backend(format!("NCCL broadcast f16 failed: {}", e)))?;
        Ok(())
    }

    /// Point-to-point send of an `f32` buffer to `dest`.
    pub fn send_f32(
        &self,
        buffer: &CudaSlice<f32>,
        dest: usize,
    ) -> Result<()> {
        if dest >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid dest rank: {} (world_size={})",
                dest, self.world_size
            )));
        }
        self.comm
            .send(buffer, dest)
            .map_err(|e| RullurError::Backend(format!("NCCL send f32 failed: {}", e)))?;
        Ok(())
    }

    /// Point-to-point send of an `f16` buffer to `dest`.
    pub fn send_f16(
        &self,
        buffer: &CudaSlice<half::f16>,
        dest: usize,
    ) -> Result<()> {
        if dest >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid dest rank: {} (world_size={})",
                dest, self.world_size
            )));
        }
        self.comm
            .send(buffer, dest)
            .map_err(|e| RullurError::Backend(format!("NCCL send f16 failed: {}", e)))?;
        Ok(())
    }

    /// Point-to-point receive of an `f32` buffer from `src`.
    pub fn recv_f32(
        &self,
        buffer: &mut CudaSlice<f32>,
        src: usize,
    ) -> Result<()> {
        if src >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid src rank: {} (world_size={})",
                src, self.world_size
            )));
        }
        self.comm
            .recv(buffer, src)
            .map_err(|e| RullurError::Backend(format!("NCCL recv f32 failed: {}", e)))?;
        Ok(())
    }

    /// Point-to-point receive of an `f16` buffer from `src`.
    pub fn recv_f16(
        &self,
        buffer: &mut CudaSlice<half::f16>,
        src: usize,
    ) -> Result<()> {
        if src >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid src rank: {} (world_size={})",
                src, self.world_size
            )));
        }
        self.comm
            .recv(buffer, src)
            .map_err(|e| RullurError::Backend(format!("NCCL recv f16 failed: {}", e)))?;
        Ok(())
    }

    /// All-gather for `f32` buffers.
    ///
    /// `recvbuf` must have size `sendbuf.len() * world_size`.
    pub fn all_gather_f32(
        &self,
        sendbuf: &CudaSlice<f32>,
        recvbuf: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.comm
            .all_gather(sendbuf, recvbuf)
            .map_err(|e| RullurError::Backend(format!("NCCL all_gather f32 failed: {}", e)))?;
        Ok(())
    }

    /// Reduce-scatter for `f32` buffers.
    ///
    /// `sendbuf` must have size `recvbuf.len() * world_size`.
    pub fn reduce_scatter_f32(
        &self,
        sendbuf: &CudaSlice<f32>,
        recvbuf: &mut CudaSlice<f32>,
        op: CollectiveOp,
    ) -> Result<()> {
        let nccl_op = Self::to_nccl_op(op);
        self.comm
            .reduce_scatter(sendbuf, recvbuf, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("NCCL reduce_scatter f32 failed: {}", e)))?;
        Ok(())
    }

    /// Get the CUDA device associated with this communicator.
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
    }

    /// Get the rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Get the world size.
    pub fn world_size(&self) -> usize {
        self.world_size
    }
}

/// NCCL-based distributed backend
///
/// Provides GPU-to-GPU communication using NVIDIA's NCCL library.
/// This is the fastest option for NVIDIA GPUs within a node or across nodes with RDMA.
pub struct NcclBackend {
    /// Configuration
    config: BackendConfig,

    /// NCCL communicator
    comm: Arc<NcclComm>,

    /// CUDA device
    device: Arc<CudaDevice>,

    /// Rank of this process
    rank: usize,

    /// World size
    world_size: usize,

    /// Local rank (GPU ID on this node)
    local_rank: usize,

    /// Local world size (GPUs on this node)
    local_world_size: usize,

    /// Is initialized
    initialized: Arc<RwLock<bool>>,
}

impl NcclBackend {
    /// Create a new NCCL backend
    ///
    /// # Arguments
    ///
    /// * `config` - Backend configuration (rank, world_size, etc.)
    /// * `nccl_id` - NCCL unique ID for this communicator (from rank 0)
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Rank 0 generates and broadcasts NCCL ID
    /// let nccl_id = if rank == 0 {
    ///     NcclId::new().unwrap()
    /// } else {
    ///     // Receive from rank 0 via network
    ///     recv_nccl_id_from_master()
    /// };
    ///
    /// let backend = NcclBackend::new(config, nccl_id).await?;
    /// ```
    pub async fn new(config: BackendConfig, nccl_id: NcclId) -> Result<Self> {
        let rank = config.rank;
        let world_size = config.world_size;

        // Determine local rank (GPU ID on this node)
        // Assumes: LOCAL_RANK env var is set, or use RANK % num_gpus_per_node
        let local_rank = std::env::var("LOCAL_RANK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(rank % 8); // Assume max 8 GPUs per node

        let local_world_size = std::env::var("LOCAL_WORLD_SIZE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(world_size.min(8));

        info!(
            "Creating NCCL backend: rank={}/{}, local_rank={}/{}, master={}",
            rank,
            world_size,
            local_rank,
            local_world_size,
            config.master_address()
        );

        // Initialize CUDA device for this rank
        let device = CudaDevice::new(local_rank)
            .map_err(|e| RullurError::Backend(format!("Failed to initialize CUDA device {}: {}", local_rank, e)))?;

        // Create NCCL communicator
        let comm = NcclComm::from_rank(device.clone(), rank, world_size, nccl_id)
            .map_err(|e| RullurError::Backend(format!("Failed to create NCCL communicator: {}", e)))?;

        info!("NCCL communicator created for rank {}", rank);

        Ok(Self {
            config,
            comm: Arc::new(comm),
            device: Arc::new(device),
            rank,
            world_size,
            local_rank,
            local_world_size,
            initialized: Arc::new(RwLock::new(false)),
        })
    }

    /// Get CUDA device
    pub fn cuda_device(&self) -> &Arc<CudaDevice> {
        &self.device
    }

    /// Get NCCL communicator
    pub fn nccl_comm(&self) -> &Arc<NcclComm> {
        &self.comm
    }

    /// Build a low-level `NcclCommunicator` from this backend.
    pub fn communicator(&self) -> NcclCommunicator {
        NcclCommunicator::from_backend(self)
    }

    /// Convert CollectiveOp to NcclReduceOp
    fn to_nccl_op(&self, op: CollectiveOp) -> NcclReduceOp {
        match op {
            CollectiveOp::Sum => NcclReduceOp::Sum,
            CollectiveOp::Product => NcclReduceOp::Prod,
            CollectiveOp::Max => NcclReduceOp::Max,
            CollectiveOp::Min => NcclReduceOp::Min,
            CollectiveOp::Average => NcclReduceOp::Avg,
        }
    }

    /// Get CUDA slice from distributed tensor
    fn tensor_to_cuda_slice(&self, tensor: &DistributedTensor) -> Result<CudaSlice<f32>> {
        // Check if tensor is already on GPU
        if !tensor.device().is_cuda() {
            return Err(RullurError::Backend(
                "Tensor must be on CUDA device for NCCL operations".to_string(),
            ));
        }

        // Get raw pointer and create CudaSlice
        // NOTE: This is a simplified version - real implementation would need proper
        // memory management and ensure tensor is on the correct GPU
        let data = tensor.as_f32()?;
        let slice = self.device
            .htod_sync_copy(&data)
            .map_err(|e| RullurError::Backend(format!("Failed to copy to CUDA: {}", e)))?;

        Ok(slice)
    }

    /// Copy CUDA slice back to distributed tensor
    fn cuda_slice_to_tensor(
        &self,
        slice: &CudaSlice<f32>,
        tensor: &mut DistributedTensor,
    ) -> Result<()> {
        let data = self.device
            .dtoh_sync_copy(slice)
            .map_err(|e| RullurError::Backend(format!("Failed to copy from CUDA: {}", e)))?;

        // Copy data back to tensor
        let tensor_data = tensor.as_f32_mut()?;
        tensor_data.copy_from_slice(&data);

        Ok(())
    }
}

#[async_trait]
impl DistributedBackend for NcclBackend {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn local_rank(&self) -> usize {
        self.local_rank
    }

    fn local_world_size(&self) -> usize {
        self.local_world_size
    }

    async fn barrier_group(&self, group: &ProcessGroup) -> Result<()> {
        debug!("NCCL barrier: rank={}, group={:?}", self.rank, group.id);

        // NCCL doesn't have explicit barrier - use all-reduce on dummy tensor
        let mut dummy = vec![0.0f32];
        let dummy_slice = self.device
            .htod_sync_copy(&dummy)
            .map_err(|e| RullurError::Backend(format!("Barrier failed: {}", e)))?;

        self.comm
            .all_reduce(&dummy_slice, &dummy_slice, &NcclReduceOp::Sum)
            .map_err(|e| RullurError::Backend(format!("Barrier failed: {}", e)))?;

        debug!("NCCL barrier complete");
        Ok(())
    }

    async fn all_reduce_group(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
        _group: &ProcessGroup,
    ) -> Result<()> {
        debug!(
            "NCCL all-reduce: rank={}, op={:?}, numel={}",
            self.rank,
            op,
            tensor.numel()
        );

        let nccl_op = self.to_nccl_op(op);

        // Get CUDA slice from tensor
        let mut cuda_slice = self.tensor_to_cuda_slice(tensor)?;

        // Perform all-reduce
        self.comm
            .all_reduce(&cuda_slice, &cuda_slice, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("All-reduce failed: {}", e)))?;

        // Copy result back to tensor
        self.cuda_slice_to_tensor(&cuda_slice, tensor)?;

        debug!("NCCL all-reduce complete");
        Ok(())
    }

    async fn broadcast_group(
        &self,
        tensor: &mut DistributedTensor,
        root: usize,
        _group: &ProcessGroup,
    ) -> Result<()> {
        debug!(
            "NCCL broadcast: rank={}, root={}, numel={}",
            self.rank,
            root,
            tensor.numel()
        );

        // Get CUDA slice from tensor
        let mut cuda_slice = self.tensor_to_cuda_slice(tensor)?;

        // Perform broadcast
        self.comm
            .broadcast(&cuda_slice, &cuda_slice, root)
            .map_err(|e| RullurError::Backend(format!("Broadcast failed: {}", e)))?;

        // Copy result back to tensor
        self.cuda_slice_to_tensor(&cuda_slice, tensor)?;

        debug!("NCCL broadcast complete");
        Ok(())
    }

    async fn all_gather_group(
        &self,
        tensor: &DistributedTensor,
        _group: &ProcessGroup,
    ) -> Result<Vec<DistributedTensor>> {
        debug!(
            "NCCL all-gather: rank={}, numel={}",
            self.rank,
            tensor.numel()
        );

        // Get CUDA slice from tensor
        let send_slice = self.tensor_to_cuda_slice(tensor)?;

        // Allocate output buffer for all gathered tensors
        let output_size = tensor.numel() * self.world_size;
        let mut recv_data = vec![0.0f32; output_size];
        let recv_slice = self.device
            .htod_sync_copy(&recv_data)
            .map_err(|e| RullurError::Backend(format!("All-gather failed: {}", e)))?;

        // Perform all-gather
        self.comm
            .all_gather(&send_slice, &recv_slice)
            .map_err(|e| RullurError::Backend(format!("All-gather failed: {}", e)))?;

        // Copy results back and split into individual tensors
        recv_data = self.device
            .dtoh_sync_copy(&recv_slice)
            .map_err(|e| RullurError::Backend(format!("All-gather failed: {}", e)))?;

        let mut result = Vec::new();
        let chunk_size = tensor.numel();

        for i in 0..self.world_size {
            let start = i * chunk_size;
            let end = start + chunk_size;
            let chunk = &recv_data[start..end];

            let mut tensor_clone = tensor.clone();
            let tensor_data = tensor_clone.as_f32_mut()?;
            tensor_data.copy_from_slice(chunk);

            result.push(tensor_clone);
        }

        debug!("NCCL all-gather complete");
        Ok(result)
    }

    async fn reduce_scatter_group(
        &self,
        tensors: &[DistributedTensor],
        op: CollectiveOp,
        _group: &ProcessGroup,
    ) -> Result<DistributedTensor> {
        debug!(
            "NCCL reduce-scatter: rank={}, op={:?}, num_tensors={}",
            self.rank,
            op,
            tensors.len()
        );

        if tensors.is_empty() {
            return Err(RullurError::Backend(
                "Reduce-scatter requires at least one tensor".to_string(),
            ));
        }

        let nccl_op = self.to_nccl_op(op);

        // Concatenate input tensors
        let total_size: usize = tensors.iter().map(|t| t.numel()).sum();
        let mut send_data = Vec::with_capacity(total_size);

        for tensor in tensors {
            let data = tensor.as_f32()?;
            send_data.extend_from_slice(data);
        }

        let send_slice = self.device
            .htod_sync_copy(&send_data)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {}", e)))?;

        // Allocate output buffer (one chunk per rank)
        let chunk_size = total_size / self.world_size;
        let mut recv_data = vec![0.0f32; chunk_size];
        let recv_slice = self.device
            .htod_sync_copy(&recv_data)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {}", e)))?;

        // Perform reduce-scatter
        self.comm
            .reduce_scatter(&send_slice, &recv_slice, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {}", e)))?;

        // Copy result back
        recv_data = self.device
            .dtoh_sync_copy(&recv_slice)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {}", e)))?;

        // Create result tensor
        let mut result = tensors[0].clone();
        let result_data = result.as_f32_mut()?;
        result_data[..chunk_size].copy_from_slice(&recv_data);

        debug!("NCCL reduce-scatter complete");
        Ok(result)
    }

    async fn send(&self, tensor: &DistributedTensor, dest: usize) -> Result<()> {
        debug!(
            "NCCL send: rank={} -> dest={}, numel={}",
            self.rank,
            dest,
            tensor.numel()
        );

        if dest >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid dest rank: {} (world_size={})",
                dest, self.world_size
            )));
        }

        // Get CUDA slice from tensor
        let cuda_slice = self.tensor_to_cuda_slice(tensor)?;

        // Send via NCCL
        self.comm
            .send(&cuda_slice, dest)
            .map_err(|e| RullurError::Backend(format!("Send failed: {}", e)))?;

        debug!("NCCL send complete");
        Ok(())
    }

    async fn recv(&self, tensor: &mut DistributedTensor, src: usize) -> Result<()> {
        debug!(
            "NCCL recv: rank={} <- src={}, numel={}",
            self.rank,
            src,
            tensor.numel()
        );

        if src >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid src rank: {} (world_size={})",
                src, self.world_size
            )));
        }

        // Get CUDA slice for receiving
        let mut cuda_slice = self.tensor_to_cuda_slice(tensor)?;

        // Receive via NCCL
        self.comm
            .recv(&cuda_slice, src)
            .map_err(|e| RullurError::Backend(format!("Recv failed: {}", e)))?;

        // Copy result back to tensor
        self.cuda_slice_to_tensor(&cuda_slice, tensor)?;

        debug!("NCCL recv complete");
        Ok(())
    }

    async fn initialize(&self) -> Result<()> {
        info!(
            "Initializing NCCL backend: rank={}/{}, GPU={}",
            self.rank, self.world_size, self.local_rank
        );

        // NCCL is already initialized in new()
        // Just synchronize all ranks with a barrier
        self.barrier().await?;

        *self.initialized.write() = true;

        info!("NCCL backend initialized successfully");
        Ok(())
    }

    async fn shutdown(&self) -> Result<()> {
        info!("Shutting down NCCL backend");

        *self.initialized.write() = false;

        // NCCL communicator is dropped automatically
        // cudarc handles cleanup

        info!("NCCL backend shutdown complete");
        Ok(())
    }

    fn name(&self) -> &str {
        "NCCL"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, TensorShape};
    use rullur_core::DataType;

    // Note: These tests require NVIDIA GPUs and NCCL to be installed
    // They will be skipped if CUDA is not available

    #[tokio::test]
    #[ignore] // Requires CUDA/NCCL
    async fn test_nccl_backend_creation() {
        let config = BackendConfig {
            rank: 0,
            world_size: 1,
            ..Default::default()
        };

        // Generate NCCL ID
        let nccl_id = NcclId::new().unwrap();

        let backend = NcclBackend::new(config, nccl_id).await.unwrap();

        assert_eq!(backend.rank(), 0);
        assert_eq!(backend.world_size(), 1);
        assert_eq!(backend.name(), "NCCL");
    }

    #[tokio::test]
    #[ignore] // Requires CUDA/NCCL
    async fn test_nccl_all_reduce() {
        let config = BackendConfig {
            rank: 0,
            world_size: 1,
            ..Default::default()
        };

        let nccl_id = NcclId::new().unwrap();
        let backend = NcclBackend::new(config, nccl_id).await.unwrap();
        backend.initialize().await.unwrap();

        // Create tensor on GPU
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let shape = TensorShape::new(vec![2, 2], DataType::F32);
        let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cuda(0));

        // All-reduce (single rank is identity)
        backend
            .all_reduce(&mut tensor, CollectiveOp::Sum)
            .await
            .unwrap();

        let result = tensor.as_f32().unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[tokio::test]
    #[ignore] // Requires CUDA/NCCL
    async fn test_nccl_broadcast() {
        let config = BackendConfig {
            rank: 0,
            world_size: 1,
            ..Default::default()
        };

        let nccl_id = NcclId::new().unwrap();
        let backend = NcclBackend::new(config, nccl_id).await.unwrap();
        backend.initialize().await.unwrap();

        let data = vec![1.0f32, 2.0, 3.0];
        let shape = TensorShape::new(vec![3], DataType::F32);
        let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cuda(0));

        backend.broadcast(&mut tensor, 0).await.unwrap();

        let result = tensor.as_f32().unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0]);
    }
}
