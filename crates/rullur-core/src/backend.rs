//! Backend trait for hardware abstraction

use serde::{Deserialize, Serialize};

use crate::{BufferId, BufferMap, Result, TensorShape};

// Forward declare MicroOp (defined in rullur-micro-ops)
// This creates a circular dependency that we'll resolve with dynamic dispatch
/// Placeholder for MicroOp type (defined in rullur-micro-ops)
pub trait MicroOpTrait: Send + Sync {
    /// Get operation as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;
}

/// Backend trait that all hardware backends must implement
pub trait Backend: Send + Sync {
    /// Get as `&dyn Any` for downcasting to concrete backend types.
    fn as_any(&self) -> &dyn std::any::Any;

    /// Execute a single micro-op
    fn execute_micro_op(&self, op: &dyn MicroOpTrait, buffers: &BufferMap) -> Result<()>;

    /// Allocate a buffer for a tensor
    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId>;

    /// Free a buffer
    fn free_buffer(&self, buffer_id: BufferId) -> Result<()>;

    /// Synchronize all operations
    fn synchronize(&self) -> Result<()>;

    /// Copy data between buffers
    fn copy_buffer(&self, src: BufferId, dst: BufferId, size: usize) -> Result<()>;

    /// Copy data from host to device
    fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> Result<()>;

    /// Copy data from device to host
    fn copy_device_to_host(&self, src: BufferId, dst: &mut [u8]) -> Result<()>;

    /// Get backend type
    fn backend_type(&self) -> BackendType;

    /// Get total memory
    fn total_memory(&self) -> usize;

    /// Get free memory
    fn free_memory(&self) -> usize;

    /// Initialize GPU-resident KV cache for autoregressive generation.
    ///
    /// Backends that support KV cache (e.g., CUDA) should allocate
    /// per-layer GPU buffers. Other backends may ignore this call.
    ///
    /// # Arguments
    /// * `num_layers` - Number of transformer layers
    /// * `batch_size` - Maximum batch size
    /// * `max_seq_len` - Maximum sequence length
    /// * `num_kv_heads` - Number of KV attention heads
    /// * `head_dim` - Dimension per head
    ///
    /// Default implementation is a no-op.
    fn init_kv_cache(
        &self,
        _num_layers: usize,
        _batch_size: usize,
        _max_seq_len: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
    ) -> Result<()> {
        Ok(())
    }
}

/// Backend type identifier
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendType {
    // NVIDIA CUDA
    /// NVIDIA Ampere (A100, A10, A30, A40)
    CudaAmpere,
    /// NVIDIA Hopper (H100, H200)
    CudaHopper,
    /// NVIDIA Blackwell (B100, B200)
    CudaBlackwell,
    /// NVIDIA Ada Lovelace (RTX 4090, L40S)
    CudaAda,

    // AMD ROCm
    /// AMD ROCm MI300 (MI300X, MI300A)
    RocmMI300,
    /// AMD ROCm MI250
    RocmMI250,
    /// AMD ROCm CDNA3 general
    RocmCdna3,

    // Apple Metal
    /// Apple Metal M1
    MetalM1,
    /// Apple Metal M2
    MetalM2,
    /// Apple Metal M3
    MetalM3,
    /// Apple Metal M4
    MetalM4,

    // Vulkan
    /// Vulkan GPU (cross-vendor)
    Vulkan,

    // Intel
    /// Intel Xpu Ponte Vecchio
    XpuPontevecchio,
    /// Intel Xpu Max Series
    XpuMax,

    // CPU
    /// CPU backend
    Cpu,
}

impl BackendType {
    /// Check if this is a CUDA backend
    pub fn is_cuda(&self) -> bool {
        matches!(
            self,
            Self::CudaAmpere | Self::CudaHopper | Self::CudaBlackwell | Self::CudaAda
        )
    }

    /// Check if this is a ROCm backend
    pub fn is_rocm(&self) -> bool {
        matches!(self, Self::RocmMI300 | Self::RocmMI250 | Self::RocmCdna3)
    }

    /// Check if this is a Metal backend
    pub fn is_metal(&self) -> bool {
        matches!(
            self,
            Self::MetalM1 | Self::MetalM2 | Self::MetalM3 | Self::MetalM4
        )
    }

    /// Check if this is a GPU backend (has dedicated VRAM or unified memory)
    pub fn is_gpu(&self) -> bool {
        self.is_cuda() || self.is_rocm() || self.is_metal() || *self == Self::Vulkan
    }

    /// Get human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            Self::CudaAmpere => "CUDA Ampere",
            Self::CudaHopper => "CUDA Hopper",
            Self::CudaBlackwell => "CUDA Blackwell",
            Self::CudaAda => "CUDA Ada",
            Self::RocmMI300 => "ROCm MI300",
            Self::RocmMI250 => "ROCm MI250",
            Self::RocmCdna3 => "ROCm CDNA3",
            Self::MetalM1 => "Metal M1",
            Self::MetalM2 => "Metal M2",
            Self::MetalM3 => "Metal M3",
            Self::MetalM4 => "Metal M4",
            Self::Vulkan => "Vulkan",
            Self::XpuPontevecchio => "XPU Ponte Vecchio",
            Self::XpuMax => "XPU Max",
            Self::Cpu => "CPU",
        }
    }
}
