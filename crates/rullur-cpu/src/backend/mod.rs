//! CPU backend implementation

use parking_lot::RwLock;
use rullur_core::{
    Backend, BackendType, BufferId, BufferMap, MicroOpTrait, Result, RullurError, TensorShape,
};
use rullur_micro_ops::{MicroOp, MicroOpType};
use std::collections::HashMap;
use std::sync::Arc;

use crate::allocator::CpuAllocator;

// Sub-modules: op handlers grouped by family.
mod ops_activation;
mod ops_attention;
mod ops_dense;
mod ops_pooling;
mod ops_quantized;
mod ops_shape;
mod tensor_io;

/// CPU backend
pub struct CpuBackend {
    /// Memory allocator
    allocator: CpuAllocator,

    /// Number of threads for parallel operations
    _num_threads: usize,

    /// Tensor metadata (shape info for each buffer)
    tensor_metadata: Arc<RwLock<HashMap<BufferId, TensorShape>>>,
}

impl CpuBackend {
    /// Create a new CPU backend
    pub fn new() -> Self {
        let num_threads = rayon::current_num_threads();

        Self {
            allocator: CpuAllocator::new(),
            _num_threads: num_threads,
            tensor_metadata: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Create a CPU backend with specific number of threads
    pub fn with_threads(num_threads: usize) -> Self {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build_global()
            .ok(); // Ignore error if already initialized

        Self {
            allocator: CpuAllocator::new(),
            _num_threads: num_threads,
            tensor_metadata: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl Backend for CpuBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn execute_micro_op(&self, op: &dyn MicroOpTrait, buffers: &BufferMap) -> Result<()> {
        // Downcast to concrete MicroOp
        let op = op
            .as_any()
            .downcast_ref::<MicroOp>()
            .ok_or_else(|| RullurError::Backend("Failed to downcast MicroOp".to_string()))?;

        match op.op_type {
            MicroOpType::Gemm { .. } => self.execute_gemm(op, buffers),
            MicroOpType::RmsNorm { .. } => self.execute_rms_norm(op, buffers),
            MicroOpType::RmsNormWeighted { .. } => self.execute_rms_norm_weighted(op, buffers),
            MicroOpType::LayerNorm { .. } => self.execute_layer_norm(op, buffers),
            MicroOpType::RoPE { .. } => self.execute_rope(op, buffers),
            MicroOpType::ALiBi { .. } => self.execute_alibi(op, buffers),
            MicroOpType::Swiglu => self.execute_swiglu(op, buffers),
            MicroOpType::Geglu => self.execute_geglu(op, buffers),
            MicroOpType::EmbeddingLookup { .. } => self.execute_embedding_lookup(op, buffers),
            MicroOpType::FlashAttention { .. } | MicroOpType::Attention { .. } => {
                self.execute_attention(op, buffers)
            }
            MicroOpType::GQA { .. } | MicroOpType::MQA { .. } => {
                self.execute_attention(op, buffers)
            }
            MicroOpType::ElementwiseBinary { .. } => self.execute_elementwise_binary(op, buffers),
            MicroOpType::SlidingWindowAttention { .. } => {
                self.execute_sliding_window_attention(op, buffers)
            }
            // Activation functions
            MicroOpType::Gelu => self.execute_gelu(op, buffers),
            MicroOpType::Relu => self.execute_relu(op, buffers),
            MicroOpType::Silu => self.execute_silu(op, buffers),
            // Tensor manipulation
            MicroOpType::BiasAdd { .. } => self.execute_bias_add(op, buffers),
            MicroOpType::Concat { .. } => self.execute_concat(op, buffers),
            MicroOpType::Split { .. } => self.execute_split(op, buffers),
            MicroOpType::Reshape { .. } => self.execute_reshape(op, buffers),
            MicroOpType::Transpose { .. } => self.execute_transpose(op, buffers),
            MicroOpType::Im2Col { .. } => self.execute_im2col(op, buffers),
            // FP8 quantization operations
            MicroOpType::Fp8Quantize { .. } => self.execute_fp8_quantize(op, buffers),
            MicroOpType::Fp8Dequantize { .. } => self.execute_fp8_dequantize(op, buffers),
            MicroOpType::GemmFp8 { .. } => self.execute_gemm_fp8(op, buffers),
            // Pooling operations
            MicroOpType::MeanPooling { .. } => self.execute_mean_pooling(op, buffers),
            MicroOpType::CLSPooling { .. } => self.execute_cls_pooling(op, buffers),
            MicroOpType::LastTokenPooling { .. } => self.execute_last_token_pooling(op, buffers),
            MicroOpType::L2Normalize { .. } => self.execute_l2_normalize(op, buffers),
            MicroOpType::MatryoshkaSlice { .. } => self.execute_matryoshka_slice(op, buffers),
            // Advanced attention operations
            MicroOpType::PartialRoPE { .. } => self.execute_partial_rope(op, buffers),
            MicroOpType::FusedQKVProj { .. } => self.execute_fused_qkv_proj(op, buffers),
            MicroOpType::FusedGateUpProj { .. } => self.execute_fused_gate_up_proj(op, buffers),
            MicroOpType::FusedQKVAttention { .. } => self.execute_fused_qkv_attention(op, buffers),
            // INT quantization operations
            MicroOpType::GemmInt8 { .. } => self.execute_gemm_int8(op, buffers),
            MicroOpType::GemmInt4 { .. } => self.execute_gemm_int4(op, buffers),
            MicroOpType::Quantize { .. } => self.execute_quantize(op, buffers),
            MicroOpType::Dequantize { .. } => self.execute_dequantize(op, buffers),
            // AWQ operations
            MicroOpType::AwqDequantize { .. } => self.execute_awq_dequantize(op, buffers),
            MicroOpType::AwqGemm { .. } => self.execute_awq_gemm(op, buffers),
            MicroOpType::MarlinGemm { .. } => {
                // Marlin is CUDA-only; CPU fallback would require dequantizing first
                Err(RullurError::UnsupportedOp(
                    "Marlin GEMM requires CUDA backend".to_string(),
                ))
            }
            _ => Err(RullurError::UnsupportedOp(format!(
                "CPU backend does not support {:?} yet",
                std::mem::discriminant(&op.op_type)
            ))),
        }
    }

    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId> {
        let buffer_id = self.allocator.allocate(shape.size_bytes())?;

        // Store metadata
        self.tensor_metadata
            .write()
            .insert(buffer_id, shape.clone());

        Ok(buffer_id)
    }

    fn free_buffer(&self, buffer_id: BufferId) -> Result<()> {
        self.allocator.free(buffer_id)?;
        self.tensor_metadata.write().remove(&buffer_id);
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        // No-op for CPU (everything is synchronous)
        Ok(())
    }

    fn copy_buffer(&self, src: BufferId, dst: BufferId, size: usize) -> Result<()> {
        let src_data = self.allocator.get_buffer(src)?;

        if size > src_data.len() {
            return Err(RullurError::Backend(format!(
                "Copy size {} exceeds source buffer size {}",
                size,
                src_data.len()
            )));
        }

        let data_to_copy = src_data[..size].to_vec();
        self.allocator.update_buffer(dst, data_to_copy)?;

        Ok(())
    }

    fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> Result<()> {
        self.allocator.update_buffer(dst, src.to_vec())?;
        Ok(())
    }

    fn copy_device_to_host(&self, src: BufferId, dst: &mut [u8]) -> Result<()> {
        let src_data = self.allocator.get_buffer(src)?;

        if dst.len() < src_data.len() {
            return Err(RullurError::Backend(format!(
                "Destination buffer too small: {} < {}",
                dst.len(),
                src_data.len()
            )));
        }

        dst[..src_data.len()].copy_from_slice(&src_data);
        Ok(())
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Cpu
    }

    fn total_memory(&self) -> usize {
        // Return system memory (this is a rough estimate)
        62 * 1024 * 1024 * 1024 // 62GB
    }

    fn free_memory(&self) -> usize {
        // Rough estimate: total - allocated
        self.total_memory() - self.allocator.total_allocated()
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rullur_core::{DataType, TensorId};
    use rullur_micro_ops::MicroOpAttributes;

    #[test]
    fn test_backend_creation() {
        let backend = CpuBackend::new();
        assert_eq!(backend.backend_type(), BackendType::Cpu);
    }

    #[test]
    fn test_buffer_allocation() {
        let backend = CpuBackend::new();
        let shape = TensorShape::new(vec![10, 10], DataType::F32);

        let buffer_id = backend.allocate_buffer(&shape).unwrap();
        assert!(backend.allocator.total_allocated() > 0);

        backend.free_buffer(buffer_id).unwrap();
        assert_eq!(backend.allocator.total_allocated(), 0);
    }

    #[test]
    fn test_gemm_execution() {
        let backend = CpuBackend::new();

        // Create test tensors: 2x3 * 3x2 = 2x2
        let shape_a = TensorShape::new(vec![2, 3], DataType::F32);
        let shape_b = TensorShape::new(vec![3, 2], DataType::F32);
        let shape_c = TensorShape::new(vec![2, 2], DataType::F32);

        let buf_a = backend.allocate_buffer(&shape_a).unwrap();
        let buf_b = backend.allocate_buffer(&shape_b).unwrap();
        let buf_c = backend.allocate_buffer(&shape_c).unwrap();

        // Set input data
        let a_data = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b_data = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let c_data = Array2::zeros((2, 2));

        backend.set_tensor_f32(buf_a, a_data).unwrap();
        backend.set_tensor_f32(buf_b, b_data).unwrap();
        backend.set_tensor_f32(buf_c, c_data).unwrap();

        // Create GEMM op
        let op = MicroOp {
            id: 0,
            op_type: MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 2,
                n: 2,
                k: 3,
                alpha: 1.0,
                beta: 0.0,
            },
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(2)],
            attributes: MicroOpAttributes::new(),
            hardware_hint: rullur_micro_ops::HardwareHint::ComputeBound,
            flops: 24,
            fusable: false,
        };

        let mut buffers = BufferMap::new();
        buffers.insert(TensorId::new(0), buf_a);
        buffers.insert(TensorId::new(1), buf_b);
        buffers.insert(TensorId::new(2), buf_c);

        // Execute
        backend.execute_micro_op(&op, &buffers).unwrap();

        // Check result
        let result = backend.get_tensor_f32(buf_c).unwrap();

        // Expected: [[22, 28], [49, 64]]
        assert!((result[[0, 0]] - 22.0).abs() < 1e-4);
        assert!((result[[0, 1]] - 28.0).abs() < 1e-4);
        assert!((result[[1, 0]] - 49.0).abs() < 1e-4);
        assert!((result[[1, 1]] - 64.0).abs() < 1e-4);
    }
}
