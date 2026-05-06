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
use cudarc::nccl::{Comm as NcclComm, Id as NcclId, ReduceOp as NcclReduceOp};
use parking_lot::RwLock;
use std::sync::Arc;
use tracing::{debug, info};

use crate::backend::{BackendConfig, CollectiveOp, DistributedBackend, ProcessGroup};
use crate::tensor::{Device, DistributedTensor};
use rullur_core::{Result, RullurError, TensorShape};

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

// SAFETY: NCCL communicators are process-level resources and are safe to share
// across threads within the same process. The underlying `*mut ncclComm` is
// not marked Sync by cudarc, but NCCL itself is thread-safe for collectives.
unsafe impl Send for NcclBackend {}
unsafe impl Sync for NcclBackend {}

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
        let device = CudaDevice::new(local_rank).map_err(|e| {
            RullurError::Backend(format!(
                "Failed to initialize CUDA device {}: {:?}",
                local_rank, e
            ))
        })?;

        // Create NCCL communicator
        let comm = NcclComm::from_rank(device.clone(), rank, world_size, nccl_id).map_err(|e| {
            RullurError::Backend(format!("Failed to create NCCL communicator: {:?}", e))
        })?;

        info!("NCCL communicator created for rank {}", rank);

        Ok(Self {
            config,
            comm: Arc::new(comm),
            device,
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

    /// Get CUDA slice from distributed tensor (immutable).
    ///
    /// If the tensor already holds a GPU-resident `CudaSlice`, returns a cheap
    /// clone of it (zero-copy).  Otherwise copies the CPU bytes H->D.
    fn tensor_to_cuda_slice(&self, tensor: &DistributedTensor) -> Result<CudaSlice<f32>> {
        if !tensor.device().is_cuda() {
            return Err(RullurError::Backend(
                "Tensor must be on CUDA device for NCCL operations".to_string(),
            ));
        }

        #[cfg(feature = "cuda")]
        if let Some(slice) = tensor.cuda_slice() {
            return Ok(slice.clone());
        }

        let data = tensor.as_f32()?;
        let slice = self
            .device
            .htod_sync_copy(&data)
            .map_err(|e| RullurError::Backend(format!("Failed to copy to CUDA: {}", e)))?;

        Ok(slice)
    }

    /// Get CUDA slice from distributed tensor (mutable).
    ///
    /// If the tensor already holds a GPU-resident `CudaSlice`, takes it out
    /// (zero-copy).  Otherwise copies the CPU bytes H->D.
    fn tensor_to_cuda_slice_mut(&self, tensor: &mut DistributedTensor) -> Result<CudaSlice<f32>> {
        if !tensor.device().is_cuda() {
            return Err(RullurError::Backend(
                "Tensor must be on CUDA device for NCCL operations".to_string(),
            ));
        }

        #[cfg(feature = "cuda")]
        if let Some(slice) = tensor.take_cuda_slice() {
            return Ok(slice);
        }

        let data = tensor.as_f32()?;
        let slice = self
            .device
            .htod_sync_copy(&data)
            .map_err(|e| RullurError::Backend(format!("Failed to copy to CUDA: {}", e)))?;

        Ok(slice)
    }

    /// Move a `CudaSlice` into a `DistributedTensor` without round-tripping to host.
    ///
    /// When `tensor.device()` is `Cuda` we keep the slice GPU-resident.  Only when
    /// the tensor lives on CPU do we copy D->H.
    fn cuda_slice_to_tensor(
        &self,
        slice: CudaSlice<f32>,
        tensor: &mut DistributedTensor,
    ) -> Result<()> {
        if tensor.device().is_cuda() {
            tensor.set_cuda_slice(slice);
            return Ok(());
        }

        let data = self
            .device
            .dtoh_sync_copy(&slice)
            .map_err(|e| RullurError::Backend(format!("Failed to copy from CUDA: {}", e)))?;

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
        let dummy = vec![0.0f32];
        let mut dummy_slice = self
            .device
            .htod_sync_copy(&dummy)
            .map_err(|e| RullurError::Backend(format!("Barrier failed: {:?}", e)))?;

        let send_dummy = dummy_slice.clone();
        self.comm
            .all_reduce(&send_dummy, &mut dummy_slice, &NcclReduceOp::Sum)
            .map_err(|e| RullurError::Backend(format!("Barrier failed: {:?}", e)))?;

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

        // Fast path: take existing GPU buffer if tensor is CUDA-resident.
        let mut cuda_slice = self.tensor_to_cuda_slice_mut(tensor)?;

        // Perform all-reduce in-place on the GPU buffer.
        let send_slice = cuda_slice.clone();
        self.comm
            .all_reduce(&send_slice, &mut cuda_slice, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("All-reduce failed: {:?}", e)))?;

        // Keep the result GPU-resident; only copy back to host for CPU tensors.
        self.cuda_slice_to_tensor(cuda_slice, tensor)?;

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

        // Fast path: take existing GPU buffer if tensor is CUDA-resident.
        let mut cuda_slice = self.tensor_to_cuda_slice_mut(tensor)?;

        // Perform broadcast in-place on the GPU buffer.
        let send = if self.rank == root {
            Some(cuda_slice.clone())
        } else {
            None
        };
        self.comm
            .broadcast(&send, &mut cuda_slice, root as i32)
            .map_err(|e| RullurError::Backend(format!("Broadcast failed: {:?}", e)))?;

        // Keep the result GPU-resident; only copy back to host for CPU tensors.
        self.cuda_slice_to_tensor(cuda_slice, tensor)?;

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

        // Fast path: if tensor already owns a GPU buffer, clone it (zero-copy).
        let send_slice = self.tensor_to_cuda_slice(tensor)?;

        // Allocate output buffer for all gathered tensors
        let output_size = tensor.numel() * self.world_size;
        let mut recv_data = vec![0.0f32; output_size];
        let mut recv_slice = self
            .device
            .htod_sync_copy(&recv_data)
            .map_err(|e| RullurError::Backend(format!("All-gather failed: {:?}", e)))?;

        // Perform all-gather
        self.comm
            .all_gather(&send_slice, &mut recv_slice)
            .map_err(|e| RullurError::Backend(format!("All-gather failed: {:?}", e)))?;

        // Copy results back and split into individual tensors
        recv_data = self
            .device
            .dtoh_sync_copy(&recv_slice)
            .map_err(|e| RullurError::Backend(format!("All-gather failed: {}", e)))?;

        let mut result = Vec::new();
        let chunk_size = tensor.numel();

        for i in 0..self.world_size {
            let start = i * chunk_size;
            let end = start + chunk_size;
            let chunk = &recv_data[start..end];

            // Start from CPU bytes; GPU buffer would be stale after split.
            let mut tensor_clone = tensor.to_device(Device::Cpu);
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

        // Determine whether the result should stay GPU-resident.
        let output_device = if tensors.iter().all(|t| t.device().is_cuda()) {
            Device::Cuda(self.local_rank)
        } else {
            Device::Cpu
        };

        // Concatenate input tensors from host bytes.
        // TODO: when inputs already own CudaSlices, concatenate on-device.
        let total_size: usize = tensors.iter().map(|t| t.numel()).sum();
        let mut send_data = Vec::with_capacity(total_size);

        for tensor in tensors {
            let data = tensor.as_f32()?;
            send_data.extend_from_slice(&data);
        }

        let send_slice = self
            .device
            .htod_sync_copy(&send_data)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {:?}", e)))?;

        // Allocate output buffer (one chunk per rank)
        let chunk_size = total_size / self.world_size;
        let mut recv_data = vec![0.0f32; chunk_size];
        let mut recv_slice = self
            .device
            .htod_sync_copy(&recv_data)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {:?}", e)))?;

        // Perform reduce-scatter
        self.comm
            .reduce_scatter(&send_slice, &mut recv_slice, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {:?}", e)))?;

        if output_device.is_cuda() {
            // GPU-resident path: keep the recv_slice on device.
            let mut result = DistributedTensor::zeros(
                TensorShape::new(tensors[0].shape().dims.clone(), tensors[0].dtype()),
                output_device,
            );
            // Override the zero-filled bytes with the actual GPU buffer.
            #[cfg(feature = "cuda")]
            result.set_cuda_slice(recv_slice);
            debug!("NCCL reduce-scatter complete (GPU-resident)");
            Ok(result)
        } else {
            // CPU fallback: copy result back to host bytes.
            recv_data = self
                .device
                .dtoh_sync_copy(&recv_slice)
                .map_err(|e| RullurError::Backend(format!("Reduce-scatter failed: {}", e)))?;

            let mut result = tensors[0].to_device(Device::Cpu);
            let result_data = result.as_f32_mut()?;
            result_data[..chunk_size].copy_from_slice(&recv_data);

            debug!("NCCL reduce-scatter complete");
            Ok(result)
        }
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
            .send(&cuda_slice, dest as i32)
            .map_err(|e| RullurError::Backend(format!("Send failed: {:?}", e)))?;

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

        // Fast path: take existing GPU buffer if tensor is CUDA-resident.
        let mut cuda_slice = self.tensor_to_cuda_slice_mut(tensor)?;

        // Receive via NCCL directly into the GPU buffer.
        self.comm
            .recv(&mut cuda_slice, src as i32)
            .map_err(|e| RullurError::Backend(format!("Recv failed: {:?}", e)))?;

        // Keep the result GPU-resident; only copy back to host for CPU tensors.
        self.cuda_slice_to_tensor(cuda_slice, tensor)?;

        debug!("NCCL recv complete");
        Ok(())
    }

    async fn initialize(&mut self) -> Result<()> {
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

    async fn shutdown(&mut self) -> Result<()> {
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

/// Direct NCCL communicator for `CudaSlice` operations.
///
/// This is a lower-level wrapper around the NCCL communicator that works
/// directly with `cudarc::driver::CudaSlice<f32>` and `CudaSlice<half::f16>`,
/// avoiding the `DistributedTensor` overhead for internal kernel code.
#[cfg(feature = "cuda")]
pub struct NcclCommunicator {
    comm: Arc<NcclComm>,
    device: Arc<CudaDevice>,
    rank: usize,
    world_size: usize,
}

#[cfg(feature = "cuda")]
impl NcclCommunicator {
    /// Wrap an existing `NcclBackend` to get direct slice access.
    pub fn from_backend(backend: &NcclBackend) -> Self {
        Self {
            comm: backend.nccl_comm().clone(),
            device: backend.cuda_device().clone(),
            rank: backend.rank(),
            world_size: backend.world_size(),
        }
    }

    /// Create from raw parts (useful when you already have the cudarc handles).
    pub fn new(
        comm: Arc<NcclComm>,
        device: Arc<CudaDevice>,
        rank: usize,
        world_size: usize,
    ) -> Self {
        Self {
            comm,
            device,
            rank,
            world_size,
        }
    }

    /// All-reduce a `CudaSlice<f32>` in-place.
    pub fn all_reduce_f32(
        &self,
        slice: &mut cudarc::driver::CudaSlice<f32>,
        op: CollectiveOp,
    ) -> Result<()> {
        let nccl_op = match op {
            CollectiveOp::Sum => NcclReduceOp::Sum,
            CollectiveOp::Product => NcclReduceOp::Prod,
            CollectiveOp::Max => NcclReduceOp::Max,
            CollectiveOp::Min => NcclReduceOp::Min,
            CollectiveOp::Average => NcclReduceOp::Avg,
        };
        let send = slice.clone();
        self.comm
            .all_reduce(&send, slice, &nccl_op)
            .map_err(|e| RullurError::Backend(format!("NCCL all_reduce_f32 failed: {:?}", e)))?;
        Ok(())
    }

    /// Broadcast a `CudaSlice<f32>` from root to all ranks.
    pub fn broadcast_f32(
        &self,
        slice: &mut cudarc::driver::CudaSlice<f32>,
        root: usize,
    ) -> Result<()> {
        let send = if self.rank == root {
            Some(slice.clone())
        } else {
            None
        };
        self.comm
            .broadcast(&send, slice, root as i32)
            .map_err(|e| RullurError::Backend(format!("NCCL broadcast_f32 failed: {:?}", e)))?;
        Ok(())
    }

    /// Send a `CudaSlice<f32>` to a specific rank.
    pub fn send_f32(&self, slice: &cudarc::driver::CudaSlice<f32>, dest: usize) -> Result<()> {
        self.comm
            .send(slice, dest as i32)
            .map_err(|e| RullurError::Backend(format!("NCCL send_f32 failed: {:?}", e)))?;
        Ok(())
    }

    /// Receive a `CudaSlice<f32>` from a specific rank.
    pub fn recv_f32(&self, slice: &mut cudarc::driver::CudaSlice<f32>, src: usize) -> Result<()> {
        self.comm
            .recv(slice, src as i32)
            .map_err(|e| RullurError::Backend(format!("NCCL recv_f32 failed: {:?}", e)))?;
        Ok(())
    }

    /// All-gather `CudaSlice<f32>` from all ranks into a single concatenated slice.
    ///
    /// `send_slice` has `chunk_size` elements per rank.
    /// `recv_slice` must have `chunk_size * world_size` elements.
    pub fn all_gather_f32(
        &self,
        send_slice: &cudarc::driver::CudaSlice<f32>,
        recv_slice: &mut cudarc::driver::CudaSlice<f32>,
    ) -> Result<()> {
        self.comm
            .all_gather(send_slice, recv_slice)
            .map_err(|e| RullurError::Backend(format!("NCCL all_gather_f32 failed: {:?}", e)))?;
        Ok(())
    }

    /// Reduce-scatter `CudaSlice<f32>` across ranks.
    ///
    /// `send_slice` has `chunk_size * world_size` elements.
    /// `recv_slice` must have `chunk_size` elements.
    pub fn reduce_scatter_f32(
        &self,
        send_slice: &cudarc::driver::CudaSlice<f32>,
        recv_slice: &mut cudarc::driver::CudaSlice<f32>,
        op: CollectiveOp,
    ) -> Result<()> {
        let nccl_op = match op {
            CollectiveOp::Sum => NcclReduceOp::Sum,
            CollectiveOp::Product => NcclReduceOp::Prod,
            CollectiveOp::Max => NcclReduceOp::Max,
            CollectiveOp::Min => NcclReduceOp::Min,
            CollectiveOp::Average => NcclReduceOp::Avg,
        };
        self.comm
            .reduce_scatter(send_slice, recv_slice, &nccl_op)
            .map_err(|e| {
                RullurError::Backend(format!("NCCL reduce_scatter_f32 failed: {:?}", e))
            })?;
        Ok(())
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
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
        let mut backend = NcclBackend::new(config, nccl_id).await.unwrap();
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
        let mut backend = NcclBackend::new(config, nccl_id).await.unwrap();
        backend.initialize().await.unwrap();

        let data = vec![1.0f32, 2.0, 3.0];
        let shape = TensorShape::new(vec![3], DataType::F32);
        let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cuda(0));

        backend.broadcast(&mut tensor, 0).await.unwrap();

        let result = tensor.as_f32().unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0]);
    }
}
