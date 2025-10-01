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
    /// Execute a single micro-op
    fn execute_micro_op(
        &self,
        op: &dyn MicroOpTrait,
        buffers: &BufferMap,
    ) -> Result<()>;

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
}

/// Backend type identifier
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendType {
    /// NVIDIA Ampere (A100, A10, etc.)
    CudaAmpere,
    /// NVIDIA Hopper (H100, H200)
    CudaHopper,
    /// AMD ROCm MI300
    RocmMI300,
    /// Intel Xpu Ponte Vecchio
    XpuPontevecchio,
    /// CPU backend (for testing)
    Cpu,
}
