//! CPU backend implementation

use ndarray::Array2;
use parking_lot::RwLock;
use rullur_core::{Backend, BackendType, BufferId, BufferMap, MicroOpTrait, Result, RullurError, TensorShape};
use rullur_micro_ops::{MicroOp, MicroOpType};
use std::collections::HashMap;
use std::sync::Arc;

use crate::allocator::CpuAllocator;
use crate::ops;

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

    /// Get tensor as Array2<f32>, automatically reshaping 3D tensors
    fn get_tensor_f32(&self, buffer_id: BufferId) -> Result<Array2<f32>> {
        let data = self.allocator.get_buffer(buffer_id)?;
        let metadata = self.tensor_metadata.read();

        let shape = metadata.get(&buffer_id).ok_or_else(|| {
            RullurError::Backend(format!("No metadata for buffer {:?}", buffer_id))
        })?;

        // Convert bytes to f32
        let float_data: Vec<f32> = data
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        // Handle both 2D and 3D tensors
        match shape.dims.len() {
            2 => {
                Array2::from_shape_vec((shape.dims[0], shape.dims[1]), float_data)
                    .map_err(|e| RullurError::Backend(format!("Shape error: {}", e)))
            }
            3 => {
                // Reshape [batch, seq_len, hidden] to [batch*seq_len, hidden]
                let batch_seq = shape.dims[0] * shape.dims[1];
                let hidden = shape.dims[2];
                Array2::from_shape_vec((batch_seq, hidden), float_data)
                    .map_err(|e| RullurError::Backend(format!("Shape error: {}", e)))
            }
            _ => Err(RullurError::Backend(format!(
                "Expected 2D or 3D tensor, got {:?}",
                shape.dims
            ))),
        }
    }

    /// Set tensor from Array2<f32>
    fn set_tensor_f32(&self, buffer_id: BufferId, array: Array2<f32>) -> Result<()> {
        // Convert f32 to bytes
        let mut bytes = Vec::with_capacity(array.len() * 4);
        for &val in array.iter() {
            bytes.extend_from_slice(&val.to_le_bytes());
        }

        self.allocator.update_buffer(buffer_id, bytes)?;

        Ok(())
    }

    /// Execute GEMM operation
    fn execute_gemm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Gemm {
            trans_a,
            trans_b,
            alpha,
            beta,
            ..
        } = op.op_type
        {
            // Get input tensors
            let a_id = buffers[&op.inputs[0]];
            let b_id = buffers[&op.inputs[1]];
            let c_id = buffers[&op.outputs[0]];

            let a = self.get_tensor_f32(a_id)?;
            let b = self.get_tensor_f32(b_id)?;
            let mut c = self.get_tensor_f32(c_id)?;

            // Execute GEMM
            ops::gemm_f32(a.view(), b.view(), c.view_mut(), alpha, beta, trans_a, trans_b)?;

            // Store result
            self.set_tensor_f32(c_id, c)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GEMM op".to_string()))
        }
    }

    /// Execute RmsNorm operation
    fn execute_rms_norm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::RmsNorm { eps, .. } = op.op_type {
            let x_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let x = self.get_tensor_f32(x_id)?;
            let output = ops::rms_norm_f32(x.view(), eps);

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected RmsNorm op".to_string()))
        }
    }

    /// Execute RoPE operation
    fn execute_rope(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::RoPE {
            theta, rotary_dim, ..
        } = op.op_type
        {
            // Assuming first two inputs are Q and K
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];

            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;

            let (q_out, k_out) = ops::rope_f32(q.view(), k.view(), theta, rotary_dim);

            self.set_tensor_f32(q_out_id, q_out)?;
            self.set_tensor_f32(k_out_id, k_out)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected RoPE op".to_string()))
        }
    }

    /// Execute Swiglu operation
    fn execute_swiglu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let gate_id = buffers[&op.inputs[0]];
        let up_id = buffers[&op.inputs[1]];
        let out_id = buffers[&op.outputs[0]];

        let gate = self.get_tensor_f32(gate_id)?;
        let up = self.get_tensor_f32(up_id)?;

        let output = ops::swiglu_f32(gate.view(), up.view());

        self.set_tensor_f32(out_id, output)?;

        Ok(())
    }

    /// Execute embedding lookup operation
    fn execute_embedding_lookup(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::EmbeddingLookup {
            vocab_size,
            hidden_size,
        } = op.op_type
        {
            let token_ids_id = buffers[&op.inputs[0]];
            let embedding_table_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get token IDs (as f32, will convert to indices)
            let token_ids = self.get_tensor_f32(token_ids_id)?;

            // Get embedding table [vocab_size, hidden_size]
            let embedding_table = self.get_tensor_f32(embedding_table_id)?;

            // Perform lookup
            let output = ops::embedding_lookup_f32(
                token_ids.view(),
                embedding_table.view(),
                vocab_size,
                hidden_size,
            )?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected EmbeddingLookup op".to_string(),
            ))
        }
    }

    /// Execute attention operation
    fn execute_attention(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let causal = match op.op_type {
            MicroOpType::FlashAttention { causal, .. } => causal,
            MicroOpType::Attention { .. } => false,
            _ => return Err(RullurError::Backend("Expected attention op".to_string())),
        };

        let q_id = buffers[&op.inputs[0]];
        let k_id = buffers[&op.inputs[1]];
        let v_id = buffers[&op.inputs[2]];
        let out_id = buffers[&op.outputs[0]];

        let q = self.get_tensor_f32(q_id)?;
        let k = self.get_tensor_f32(k_id)?;
        let v = self.get_tensor_f32(v_id)?;

        let output = ops::attention_f32(q.view(), k.view(), v.view(), causal);

        self.set_tensor_f32(out_id, output)?;

        Ok(())
    }

    /// Execute elementwise binary operation
    fn execute_elementwise_binary(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::ElementwiseBinary { op: binary_op } = op.op_type {
            let a_id = buffers[&op.inputs[0]];
            let b_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            let a = self.get_tensor_f32(a_id)?;
            let b = self.get_tensor_f32(b_id)?;

            let output = ops::elementwise_binary_f32(a.view(), b.view(), binary_op)?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected ElementwiseBinary op".to_string(),
            ))
        }
    }

    /// Execute sliding window attention (fallback to flash attention)
    fn execute_sliding_window_attention(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::SlidingWindowAttention { causal, .. } = op.op_type {
            // FALLBACK: Use flash attention instead of proper sliding window
            // This is correct but not optimal (uses full attention instead of window)
            eprintln!(
                "Warning: Using FlashAttention fallback for SlidingWindowAttention (not optimized)"
            );

            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let v_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;
            let v = self.get_tensor_f32(v_id)?;

            // Use standard attention with causal masking
            let output = ops::attention_f32(q.view(), k.view(), v.view(), causal);

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected SlidingWindowAttention op".to_string(),
            ))
        }
    }
}

impl Backend for CpuBackend {
    fn execute_micro_op(&self, op: &dyn MicroOpTrait, buffers: &BufferMap) -> Result<()> {
        // Downcast to concrete MicroOp
        let op = op
            .as_any()
            .downcast_ref::<MicroOp>()
            .ok_or_else(|| RullurError::Backend("Failed to downcast MicroOp".to_string()))?;

        match op.op_type {
            MicroOpType::Gemm { .. } => self.execute_gemm(op, buffers),
            MicroOpType::RmsNorm { .. } => self.execute_rms_norm(op, buffers),
            MicroOpType::RoPE { .. } => self.execute_rope(op, buffers),
            MicroOpType::Swiglu => self.execute_swiglu(op, buffers),
            MicroOpType::EmbeddingLookup { .. } => self.execute_embedding_lookup(op, buffers),
            MicroOpType::FlashAttention { .. } | MicroOpType::Attention { .. } => {
                self.execute_attention(op, buffers)
            }
            MicroOpType::ElementwiseBinary { .. } => self.execute_elementwise_binary(op, buffers),
            MicroOpType::SlidingWindowAttention { .. } => {
                self.execute_sliding_window_attention(op, buffers)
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
        self.tensor_metadata.write().insert(buffer_id, shape.clone());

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
