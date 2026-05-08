//! Multi-backend management with memory pool integration
//!
//! Provides unified interface for executing operations across different hardware backends
//! (CPU, CUDA, ROCm, Metal, Vulkan) with integrated memory management.

use crate::memory_pool::{BlockHandle, MemoryPoolManager, PoolType};
use parking_lot::RwLock;
use rullur_core::{Backend, BackendType, BufferId, Result, RullurError, TensorShape};
use std::collections::HashMap;
use std::sync::Arc;

/// Backend capabilities
#[derive(Debug, Clone)]
pub struct BackendCapabilities {
    /// Backend type
    pub backend_type: BackendType,

    /// Total memory available (bytes)
    pub total_memory: usize,

    /// Supports tensor cores (NVIDIA Ampere+, AMD CDNA3+)
    pub has_tensor_cores: bool,

    /// Supports FP16 operations
    pub has_fp16: bool,

    /// Supports INT8 quantization
    pub has_int8: bool,

    /// Supports INT4 quantization
    pub has_int4: bool,

    /// Maximum threads/cores
    pub max_compute_units: usize,

    /// Peak TFLOPS (FP32)
    pub peak_tflops_fp32: f64,

    /// Peak TFLOPS (FP16 with tensor cores)
    pub peak_tflops_fp16_tensor: Option<f64>,

    /// Memory bandwidth (GB/s)
    pub memory_bandwidth_gbs: f64,
}

/// Backend context with memory pool integration
pub struct BackendContext {
    /// The hardware backend
    backend: Box<dyn Backend>,

    /// Backend capabilities
    capabilities: BackendCapabilities,

    /// Memory pool manager (shared across contexts)
    memory_pool: Arc<MemoryPoolManager>,

    /// Mapping from BufferId to pool BlockHandle
    buffer_to_handle: RwLock<HashMap<BufferId, BlockHandle>>,

    /// Buffer metadata
    buffer_shapes: RwLock<HashMap<BufferId, TensorShape>>,

    /// Next buffer ID
    next_buffer_id: RwLock<u64>,
}

impl BackendContext {
    /// Create a new backend context
    pub fn new(
        backend: Box<dyn Backend>,
        capabilities: BackendCapabilities,
        memory_pool: Arc<MemoryPoolManager>,
    ) -> Self {
        Self {
            backend,
            capabilities,
            memory_pool,
            buffer_to_handle: RwLock::new(HashMap::new()),
            buffer_shapes: RwLock::new(HashMap::new()),
            next_buffer_id: RwLock::new(0),
        }
    }

    /// Allocate buffer using memory pool
    pub fn allocate_buffer(&self, shape: &TensorShape, pool_type: PoolType) -> Result<BufferId> {
        let size = shape.size_bytes();

        // Allocate from memory pool
        let handle = self.memory_pool.allocate(pool_type, size)?;

        // Generate buffer ID
        let buffer_id = {
            let mut next_id = self.next_buffer_id.write();
            let id = BufferId(*next_id);
            *next_id += 1;
            id
        };

        // Store mapping
        self.buffer_to_handle.write().insert(buffer_id, handle);
        self.buffer_shapes.write().insert(buffer_id, shape.clone());

        Ok(buffer_id)
    }

    /// Free buffer and return memory to pool
    pub fn free_buffer(&self, buffer_id: BufferId) -> Result<()> {
        let handle = self
            .buffer_to_handle
            .write()
            .remove(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Buffer {:?} not found", buffer_id)))?;

        self.buffer_shapes.write().remove(&buffer_id);

        self.memory_pool.free(handle)?;

        Ok(())
    }

    /// Get buffer data
    pub fn get_buffer_data(&self, buffer_id: BufferId) -> Result<Vec<u8>> {
        let handle = self
            .buffer_to_handle
            .read()
            .get(&buffer_id)
            .copied()
            .ok_or_else(|| RullurError::Backend(format!("Buffer {:?} not found", buffer_id)))?;

        self.memory_pool.get(handle)
    }

    /// Update buffer data
    pub fn update_buffer_data(&self, buffer_id: BufferId, data: Vec<u8>) -> Result<()> {
        let handle = self
            .buffer_to_handle
            .read()
            .get(&buffer_id)
            .copied()
            .ok_or_else(|| RullurError::Backend(format!("Buffer {:?} not found", buffer_id)))?;

        let mut buffer_data = self.memory_pool.get_mut(handle)?;

        if buffer_data.len() != data.len() {
            return Err(RullurError::Backend(format!(
                "Buffer size mismatch: expected {}, got {}",
                buffer_data.len(),
                data.len()
            )));
        }

        buffer_data.copy_from_slice(&data);

        Ok(())
    }

    /// Get backend capabilities
    pub fn capabilities(&self) -> &BackendCapabilities {
        &self.capabilities
    }

    /// Get backend type
    pub fn backend_type(&self) -> BackendType {
        self.backend.backend_type()
    }

    /// Get memory statistics
    pub fn memory_stats(&self) -> MemoryStats {
        MemoryStats {
            total_allocated: self.memory_pool.total_allocated(),
            total_in_use: self.memory_pool.total_in_use(),
            num_buffers: self.buffer_to_handle.read().len(),
            backend_total: self.capabilities.total_memory,
            backend_free: self.backend.free_memory(),
        }
    }

    /// Synchronize backend operations
    pub fn synchronize(&self) -> Result<()> {
        self.backend.synchronize()
    }

    /// Get reference to underlying backend
    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }
}

/// Memory statistics
#[derive(Debug, Clone)]
pub struct MemoryStats {
    pub total_allocated: usize,
    pub total_in_use: usize,
    pub num_buffers: usize,
    pub backend_total: usize,
    pub backend_free: usize,
}

/// Backend registry for managing multiple backends
pub struct BackendRegistry {
    /// Available backends
    backends: RwLock<HashMap<BackendType, Arc<BackendContext>>>,

    /// Default backend
    default_backend: RwLock<Option<BackendType>>,

    /// Shared memory pool
    memory_pool: Arc<MemoryPoolManager>,
}

impl BackendRegistry {
    /// Create a new backend registry
    pub fn new() -> Self {
        Self {
            backends: RwLock::new(HashMap::new()),
            default_backend: RwLock::new(None),
            memory_pool: Arc::new(MemoryPoolManager::new()),
        }
    }

    /// Register a backend
    pub fn register_backend(
        &self,
        backend: Box<dyn Backend>,
        capabilities: BackendCapabilities,
    ) -> Result<()> {
        let backend_type = capabilities.backend_type;

        let context = Arc::new(BackendContext::new(
            backend,
            capabilities,
            self.memory_pool.clone(),
        ));

        self.backends.write().insert(backend_type, context);

        // Set as default if no default exists
        if self.default_backend.read().is_none() {
            *self.default_backend.write() = Some(backend_type);
        }

        Ok(())
    }

    /// Get a backend by type
    pub fn get_backend(&self, backend_type: BackendType) -> Result<Arc<BackendContext>> {
        self.backends
            .read()
            .get(&backend_type)
            .cloned()
            .ok_or_else(|| {
                RullurError::Backend(format!("Backend {:?} not registered", backend_type))
            })
    }

    /// Get the default backend
    pub fn get_default_backend(&self) -> Result<Arc<BackendContext>> {
        let backend_type = self
            .default_backend
            .read()
            .ok_or_else(|| RullurError::Backend("No default backend set".to_string()))?;

        self.get_backend(backend_type)
    }

    /// Set the default backend
    pub fn set_default_backend(&self, backend_type: BackendType) -> Result<()> {
        if !self.backends.read().contains_key(&backend_type) {
            return Err(RullurError::Backend(format!(
                "Backend {:?} not registered",
                backend_type
            )));
        }

        *self.default_backend.write() = Some(backend_type);

        Ok(())
    }

    /// List all registered backends
    pub fn list_backends(&self) -> Vec<BackendType> {
        self.backends.read().keys().copied().collect()
    }

    /// Get backend capabilities
    pub fn get_capabilities(&self, backend_type: BackendType) -> Result<BackendCapabilities> {
        Ok(self.get_backend(backend_type)?.capabilities().clone())
    }

    /// Auto-select best backend based on criteria
    pub fn auto_select_backend(&self, prefer_tensor_cores: bool) -> Result<BackendType> {
        let backends = self.backends.read();

        if backends.is_empty() {
            return Err(RullurError::Backend("No backends registered".to_string()));
        }

        // Scoring function
        let score_backend = |caps: &BackendCapabilities| -> f64 {
            let mut score = 0.0;

            // Prefer tensor cores if requested
            if prefer_tensor_cores && caps.has_tensor_cores {
                score += 1000.0;
            }

            // Prefer FP16 support
            if caps.has_fp16 {
                score += 100.0;
            }

            // Prefer quantization support
            if caps.has_int8 {
                score += 50.0;
            }

            if caps.has_int4 {
                score += 25.0;
            }

            // Add TFLOPS score
            score += caps.peak_tflops_fp32;

            if let Some(fp16_tflops) = caps.peak_tflops_fp16_tensor {
                score += fp16_tflops * 0.5; // Weighted contribution
            }

            // Memory bandwidth contribution
            score += caps.memory_bandwidth_gbs * 0.1;

            score
        };

        // Find backend with highest score
        let mut best_backend = None;
        let mut best_score = f64::NEG_INFINITY;

        for (backend_type, context) in backends.iter() {
            let score = score_backend(context.capabilities());

            if score > best_score {
                best_score = score;
                best_backend = Some(*backend_type);
            }
        }

        best_backend.ok_or_else(|| RullurError::Backend("Failed to select backend".to_string()))
    }

    /// Get memory pool manager
    pub fn memory_pool(&self) -> Arc<MemoryPoolManager> {
        self.memory_pool.clone()
    }
}

impl Default for BackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::{BufferMap, DataType, MicroOpTrait, TensorLayout};

    // Mock backend for testing
    struct MockBackend {
        backend_type: BackendType,
    }

    impl Backend for MockBackend {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn execute_micro_op(&self, _op: &dyn MicroOpTrait, _buffers: &BufferMap) -> Result<()> {
            Ok(())
        }

        fn allocate_buffer(&self, _shape: &TensorShape) -> Result<BufferId> {
            Ok(BufferId(0))
        }

        fn free_buffer(&self, _buffer_id: BufferId) -> Result<()> {
            Ok(())
        }

        fn synchronize(&self) -> Result<()> {
            Ok(())
        }

        fn copy_buffer(&self, _src: BufferId, _dst: BufferId, _size: usize) -> Result<()> {
            Ok(())
        }

        fn copy_host_to_device(&self, _src: &[u8], _dst: BufferId) -> Result<()> {
            Ok(())
        }

        fn copy_device_to_host(&self, _src: BufferId, _dst: &mut [u8]) -> Result<()> {
            Ok(())
        }

        fn backend_type(&self) -> BackendType {
            self.backend_type
        }

        fn total_memory(&self) -> usize {
            8_000_000_000 // 8GB
        }

        fn free_memory(&self) -> usize {
            4_000_000_000 // 4GB
        }
    }

    #[test]
    fn test_backend_registry() {
        let registry = BackendRegistry::new();

        // Register CPU backend
        let cpu_backend = Box::new(MockBackend {
            backend_type: BackendType::Cpu,
        });

        let cpu_caps = BackendCapabilities {
            backend_type: BackendType::Cpu,
            total_memory: 16_000_000_000,
            has_tensor_cores: false,
            has_fp16: true,
            has_int8: true,
            has_int4: true,
            max_compute_units: 16,
            peak_tflops_fp32: 0.5,
            peak_tflops_fp16_tensor: None,
            memory_bandwidth_gbs: 50.0,
        };

        registry.register_backend(cpu_backend, cpu_caps).unwrap();

        // Verify registration
        assert_eq!(registry.list_backends(), vec![BackendType::Cpu]);

        // Get default backend
        let backend = registry.get_default_backend().unwrap();
        assert_eq!(backend.backend_type(), BackendType::Cpu);
    }

    #[test]
    fn test_buffer_allocation() {
        let registry = BackendRegistry::new();

        let backend = Box::new(MockBackend {
            backend_type: BackendType::Cpu,
        });

        let caps = BackendCapabilities {
            backend_type: BackendType::Cpu,
            total_memory: 8_000_000_000,
            has_tensor_cores: false,
            has_fp16: false,
            has_int8: false,
            has_int4: false,
            max_compute_units: 8,
            peak_tflops_fp32: 0.3,
            peak_tflops_fp16_tensor: None,
            memory_bandwidth_gbs: 40.0,
        };

        registry.register_backend(backend, caps).unwrap();

        let context = registry.get_default_backend().unwrap();

        // Allocate buffer
        let shape = TensorShape {
            dims: vec![1, 512],
            dtype: DataType::F32,
            layout: TensorLayout::RowMajor,
        };

        let buffer_id = context
            .allocate_buffer(&shape, PoolType::Activations)
            .unwrap();

        // Verify stats
        let stats = context.memory_stats();
        assert_eq!(stats.num_buffers, 1);
        assert!(stats.total_allocated > 0);

        // Free buffer
        context.free_buffer(buffer_id).unwrap();

        let stats = context.memory_stats();
        assert_eq!(stats.num_buffers, 0);
    }
}
