//! CPU backend implementation

use ndarray::Array2;
use parking_lot::RwLock;
use rullur_core::{
    Backend, BackendType, BufferId, BufferMap, MicroOpTrait, Result, RullurError, TensorShape,
};
use rullur_micro_ops::{MicroOp, MicroOpType};
use std::collections::HashMap;
use std::sync::Arc;

use crate::allocator::CpuAllocator;
use crate::awq_ops;
use crate::fp8_ops;
use crate::ops;
use crate::quantized_ops;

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

        // Handle 1D, 2D, and 3D tensors
        match shape.dims.len() {
            1 => Array2::from_shape_vec((1, shape.dims[0]), float_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            2 => Array2::from_shape_vec((shape.dims[0], shape.dims[1]), float_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            3 => {
                let batch_seq = shape.dims[0] * shape.dims[1];
                let hidden = shape.dims[2];
                Array2::from_shape_vec((batch_seq, hidden), float_data)
                    .map_err(|e| RullurError::Backend(format!("Shape error: {}", e)))
            }
            _ => Err(RullurError::Backend(format!(
                "Expected 1D, 2D or 3D tensor, got {:?}",
                shape.dims
            ))),
        }
    }

    /// Get tensor data as Array2<u32>
    fn get_tensor_u32(&self, buffer_id: BufferId) -> Result<Array2<u32>> {
        let data = self.allocator.get_buffer(buffer_id)?;
        let metadata = self.tensor_metadata.read();

        let shape = metadata.get(&buffer_id).ok_or_else(|| {
            RullurError::Backend(format!("No metadata for buffer {:?}", buffer_id))
        })?;

        let u32_data: Vec<u32> = data
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        match shape.dims.len() {
            1 => Array2::from_shape_vec((1, shape.dims[0]), u32_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            2 => Array2::from_shape_vec((shape.dims[0], shape.dims[1]), u32_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            3 => {
                let batch_seq = shape.dims[0] * shape.dims[1];
                let cols = shape.dims[2];
                Array2::from_shape_vec((batch_seq, cols), u32_data)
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
            ops::gemm_f32(
                a.view(),
                b.view(),
                c.view_mut(),
                alpha,
                beta,
                trans_a,
                trans_b,
            )?;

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
            theta,
            rotary_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ..
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;

            let (q_out, k_out) = ops::rope_f32(
                q.view(),
                k.view(),
                theta,
                rotary_dim,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
            );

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

            // Get embedding table [vocab_size, hidden_size]
            let embedding_table = self.get_tensor_f32(embedding_table_id)?;

            // Check input dtype and read token IDs accordingly
            let token_ids_metadata = self.tensor_metadata.read();
            let token_ids_shape = token_ids_metadata.get(&token_ids_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", token_ids_id))
            })?;
            let is_u32 = matches!(token_ids_shape.dtype, rullur_core::DataType::U32);
            drop(token_ids_metadata);

            let output = if is_u32 {
                let token_ids = self.get_tensor_u32(token_ids_id)?;
                ops::embedding_lookup_u32(
                    token_ids.view(),
                    embedding_table.view(),
                    vocab_size,
                    hidden_size,
                )?
            } else {
                let token_ids = self.get_tensor_f32(token_ids_id)?;
                ops::embedding_lookup_f32(
                    token_ids.view(),
                    embedding_table.view(),
                    vocab_size,
                    hidden_size,
                )?
            };

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected EmbeddingLookup op".to_string(),
            ))
        }
    }

    /// Execute attention operation (MHA, GQA, or MQA)
    fn execute_attention(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let q_id = buffers[&op.inputs[0]];
        let k_id = buffers[&op.inputs[1]];
        let v_id = buffers[&op.inputs[2]];
        let out_id = buffers[&op.outputs[0]];

        let q = self.get_tensor_f32(q_id)?;
        let k = self.get_tensor_f32(k_id)?;
        let v = self.get_tensor_f32(v_id)?;

        let output = match &op.op_type {
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                num_kv_heads,
                ..
            }
            | MicroOpType::Attention {
                num_heads,
                head_dim,
                num_kv_heads,
                ..
            } => {
                let causal = match &op.op_type {
                    MicroOpType::FlashAttention { causal, .. } => *causal,
                    MicroOpType::Attention { .. } => false,
                    _ => unreachable!(),
                };
                let kv_heads = num_kv_heads.unwrap_or(*num_heads);
                if kv_heads == *num_heads {
                    ops::mha_f32(q.view(), k.view(), v.view(), *num_heads, *head_dim, causal)
                } else {
                    ops::gqa_f32(
                        q.view(),
                        k.view(),
                        v.view(),
                        *num_heads,
                        kv_heads,
                        *head_dim,
                        causal,
                    )
                }
            }
            MicroOpType::GQA {
                num_q_heads,
                num_kv_heads,
                head_dim,
                causal,
                ..
            } => ops::gqa_f32(
                q.view(),
                k.view(),
                v.view(),
                *num_q_heads,
                *num_kv_heads,
                *head_dim,
                *causal,
            ),
            MicroOpType::MQA {
                num_q_heads,
                head_dim,
                causal,
                ..
            } => ops::gqa_f32(
                q.view(),
                k.view(),
                v.view(),
                *num_q_heads,
                1,
                *head_dim,
                *causal,
            ),
            _ => return Err(RullurError::Backend("Expected attention op".to_string())),
        };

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

    /// Execute LayerNorm operation
    fn execute_layer_norm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::LayerNorm { eps, .. } = op.op_type {
            let x_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let x = self.get_tensor_f32(x_id)?;

            // Check if we have gamma and beta (affine transform)
            let output = if op.inputs.len() >= 3 {
                let gamma_id = buffers[&op.inputs[1]];
                let beta_id = buffers[&op.inputs[2]];
                let gamma = self.get_tensor_f32(gamma_id)?;
                let beta = self.get_tensor_f32(beta_id)?;
                ops::layer_norm_affine_f32(x.view(), gamma.view(), beta.view(), eps)
            } else {
                ops::layer_norm_f32(x.view(), eps)
            };

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected LayerNorm op".to_string()))
        }
    }

    /// Execute ALiBi operation (compute alibi bias for attention)
    fn execute_alibi(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::ALiBi {
            num_heads,
            max_seq_len,
        } = op.op_type
        {
            let out_id = buffers[&op.outputs[0]];

            // Generate ALiBi bias matrix
            let alibi_bias = ops::alibi_bias_f32(num_heads, max_seq_len);

            self.set_tensor_f32(out_id, alibi_bias)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected ALiBi op".to_string()))
        }
    }

    /// Execute GeGLU activation (used by Gemma)
    fn execute_geglu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let gate_id = buffers[&op.inputs[0]];
        let up_id = buffers[&op.inputs[1]];
        let out_id = buffers[&op.outputs[0]];

        let gate = self.get_tensor_f32(gate_id)?;
        let up = self.get_tensor_f32(up_id)?;

        // GeGLU = GELU(gate) * up
        let mut output = Array2::zeros(gate.dim());
        for ((i, j), &g) in gate.indexed_iter() {
            // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            let sqrt_2_over_pi = 0.7978845608_f32;
            let gelu = 0.5 * g * (1.0 + (sqrt_2_over_pi * (g + 0.044715 * g.powi(3))).tanh());
            output[[i, j]] = gelu * up[[i, j]];
        }

        self.set_tensor_f32(out_id, output)?;

        Ok(())
    }

    /// Execute sliding window attention (fallback to MHA/GQA)
    fn execute_sliding_window_attention(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::SlidingWindowAttention {
            num_heads,
            head_dim,
            causal,
            num_kv_heads,
            ..
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let v_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;
            let v = self.get_tensor_f32(v_id)?;

            let kv_heads = num_kv_heads.unwrap_or(num_heads);
            let output = if kv_heads == num_heads {
                ops::mha_f32(q.view(), k.view(), v.view(), num_heads, head_dim, causal)
            } else {
                ops::gqa_f32(
                    q.view(),
                    k.view(),
                    v.view(),
                    num_heads,
                    kv_heads,
                    head_dim,
                    causal,
                )
            };

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected SlidingWindowAttention op".to_string(),
            ))
        }
    }

    /// Execute GELU activation
    fn execute_gelu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let x_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let x = self.get_tensor_f32(x_id)?;
        let output = ops::gelu_f32(x.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute ReLU activation
    fn execute_relu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let x_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let x = self.get_tensor_f32(x_id)?;
        let output = ops::relu_f32(x.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute SiLU (Swish) activation
    fn execute_silu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let x_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let x = self.get_tensor_f32(x_id)?;
        let output = ops::silu_f32(x.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute bias addition
    fn execute_bias_add(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let input_id = buffers[&op.inputs[0]];
        let bias_id = buffers[&op.inputs[1]];
        let out_id = buffers[&op.outputs[0]];

        let input = self.get_tensor_f32(input_id)?;
        let bias = self.get_tensor_f32(bias_id)?;

        let output = ops::bias_add_f32(input.view(), bias.view())?;

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute concatenation
    fn execute_concat(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Concat { axis } = op.op_type {
            let a_id = buffers[&op.inputs[0]];
            let b_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            let a = self.get_tensor_f32(a_id)?;
            let b = self.get_tensor_f32(b_id)?;

            let output = ops::concat_f32(a.view(), b.view(), axis)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected Concat op".to_string()))
        }
    }

    /// Execute split
    fn execute_split(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Split { axis, num_splits } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let input = self.get_tensor_f32(input_id)?;

            let splits = ops::split_f32(input.view(), axis, num_splits)?;

            // Assign each split to its output buffer
            for (i, split) in splits.into_iter().enumerate() {
                if i < op.outputs.len() {
                    let out_id = buffers[&op.outputs[i]];
                    self.set_tensor_f32(out_id, split)?;
                }
            }

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Split op".to_string()))
        }
    }

    /// Execute reshape
    fn execute_reshape(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Reshape { ref new_shape } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // For 2D output, use the last two dimensions
            let (new_rows, new_cols) = if new_shape.len() >= 2 {
                let n = new_shape.len();
                (new_shape[n - 2], new_shape[n - 1])
            } else if new_shape.len() == 1 {
                (1, new_shape[0])
            } else {
                return Err(RullurError::Backend("Reshape: empty shape".to_string()));
            };

            let output = ops::reshape_f32(input.view(), new_rows, new_cols)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected Reshape op".to_string()))
        }
    }

    /// Execute transpose
    fn execute_transpose(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let input_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let input = self.get_tensor_f32(input_id)?;
        let output = ops::transpose_f32(input.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute Im2Col (image to column transformation for ViT)
    fn execute_im2col(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Im2Col {
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // Get image dimensions from metadata
            let metadata = self.tensor_metadata.read();
            let shape = metadata.get(&input_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", input_id))
            })?;

            // Assuming input is [batch, channels, height, width] flattened to [batch, C*H*W]
            // We need to infer H, W from the shape
            let channels = 3; // Default for RGB images
            let total_pixels = shape.dims.last().copied().unwrap_or(0);
            let spatial = total_pixels / channels;
            let height = (spatial as f64).sqrt() as usize;
            let width = height;

            drop(metadata);

            let output = ops::im2col_f32(
                input.view(),
                height,
                width,
                channels,
                kernel_h,
                kernel_w,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
            )?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected Im2Col op".to_string()))
        }
    }

    /// Execute FP8 quantization
    fn execute_fp8_quantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Fp8Quantize {
            block_size,
            is_e4m3,
            ..
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];
            let scales_id = buffers[&op.outputs[1]];

            let input = self.get_tensor_f32(input_id)?;

            let (quantized, scales) = fp8_ops::quantize_fp8(input.view(), block_size, is_e4m3)?;

            // Store quantized data (as u8 bytes)
            self.allocator.update_buffer(out_id, quantized)?;

            // Store scales as f32 array
            let scales_array = Array2::from_shape_vec((1, scales.len()), scales)
                .map_err(|e| RullurError::Backend(format!("Scales shape error: {}", e)))?;
            self.set_tensor_f32(scales_id, scales_array)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Fp8Quantize op".to_string()))
        }
    }

    /// Execute FP8 dequantization
    fn execute_fp8_dequantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Fp8Dequantize {
            size,
            block_size,
            is_e4m3,
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let scales_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get FP8 data as raw bytes
            let fp8_data = self.allocator.get_buffer(input_id)?;

            // Get scales
            let scales_tensor = self.get_tensor_f32(scales_id)?;
            let scales: Vec<f32> = scales_tensor.iter().copied().collect();

            // Get output shape from metadata
            let metadata = self.tensor_metadata.read();
            let out_shape = metadata.get(&out_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", out_id))
            })?;
            let shape = if out_shape.dims.len() >= 2 {
                (
                    out_shape.dims[out_shape.dims.len() - 2],
                    out_shape.dims[out_shape.dims.len() - 1],
                )
            } else {
                (1, size)
            };
            drop(metadata);

            let output = fp8_ops::dequantize_fp8(&fp8_data, &scales, shape, block_size, is_e4m3)?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected Fp8Dequantize op".to_string(),
            ))
        }
    }

    /// Execute mean pooling
    fn execute_mean_pooling(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::MeanPooling {
            seq_len,
            hidden_dim,
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;
            let output = ops::mean_pooling_f32(input.view(), seq_len, hidden_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected MeanPooling op".to_string()))
        }
    }

    /// Execute CLS pooling
    fn execute_cls_pooling(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::CLSPooling { hidden_dim } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // Infer seq_len from input shape
            let metadata = self.tensor_metadata.read();
            let input_shape = metadata.get(&input_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", input_id))
            })?;
            let seq_len = if input_shape.dims.len() >= 2 {
                input_shape.dims[input_shape.dims.len() - 2]
            } else {
                input.nrows()
            };
            drop(metadata);

            let output = ops::cls_pooling_f32(input.view(), seq_len, hidden_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected CLSPooling op".to_string()))
        }
    }

    /// Execute last token pooling
    fn execute_last_token_pooling(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::LastTokenPooling { hidden_dim } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // Infer seq_len from input shape
            let metadata = self.tensor_metadata.read();
            let input_shape = metadata.get(&input_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", input_id))
            })?;
            let seq_len = if input_shape.dims.len() >= 2 {
                input_shape.dims[input_shape.dims.len() - 2]
            } else {
                input.nrows()
            };
            drop(metadata);

            let output = ops::last_token_pooling_f32(input.view(), seq_len, hidden_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected LastTokenPooling op".to_string(),
            ))
        }
    }

    /// Execute L2 normalization
    fn execute_l2_normalize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::L2Normalize { eps, .. } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;
            let output = ops::l2_normalize_f32(input.view(), eps);

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected L2Normalize op".to_string()))
        }
    }

    /// Execute Matryoshka dimension slicing
    fn execute_matryoshka_slice(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::MatryoshkaSlice { target_dim, .. } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;
            let output = ops::matryoshka_slice_f32(input.view(), target_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected MatryoshkaSlice op".to_string(),
            ))
        }
    }

    /// Execute partial RoPE (for GPT-NeoX style models)
    fn execute_partial_rope(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::PartialRoPE {
            theta,
            rotary_dim,
            rotary_pct,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ..
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;

            let (q_out, k_out) = ops::partial_rope_f32(
                q.view(),
                k.view(),
                theta,
                rotary_dim,
                rotary_pct,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
            );

            self.set_tensor_f32(q_out_id, q_out)?;
            self.set_tensor_f32(k_out_id, k_out)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected PartialRoPE op".to_string()))
        }
    }

    /// Execute fused QKV projection split
    fn execute_fused_qkv_proj(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::FusedQKVProj { hidden_size, .. } = op.op_type {
            let qkv_id = buffers[&op.inputs[0]];
            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];
            let v_out_id = buffers[&op.outputs[2]];

            let qkv = self.get_tensor_f32(qkv_id)?;
            let (q, k, v) = ops::fused_qkv_split_f32(qkv.view(), hidden_size)?;

            self.set_tensor_f32(q_out_id, q)?;
            self.set_tensor_f32(k_out_id, k)?;
            self.set_tensor_f32(v_out_id, v)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected FusedQKVProj op".to_string()))
        }
    }

    /// Execute fused QKV attention (with optional ALiBi)
    fn execute_fused_qkv_attention(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::FusedQKVAttention {
            num_heads,
            num_kv_heads,
            head_dim,
            seq_len: _,
            use_alibi,
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let v_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;
            let v = self.get_tensor_f32(v_id)?;

            let kv_heads = num_kv_heads.unwrap_or(num_heads);
            let hd = head_dim.unwrap_or(q.ncols() / num_heads);

            let mut output = if kv_heads == num_heads {
                ops::mha_f32(q.view(), k.view(), v.view(), num_heads, hd, true)
            } else {
                ops::gqa_f32(q.view(), k.view(), v.view(), num_heads, kv_heads, hd, true)
            };

            // Apply ALiBi if enabled
            if use_alibi {
                let alibi = ops::alibi_bias_f32(num_heads, output.nrows());
                output = &output
                    + &alibi
                        .slice(ndarray::s![0..output.nrows(), 0..output.ncols()])
                        .to_owned();
            }

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected FusedQKVAttention op".to_string(),
            ))
        }
    }

    /// Execute FP8 GEMM
    fn execute_gemm_fp8(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::GemmFp8 {
            trans_a,
            trans_b,
            m,
            n,
            k,
            block_size,
            is_e4m3,
        } = op.op_type
        {
            let a_id = buffers[&op.inputs[0]];
            let a_scales_id = buffers[&op.inputs[1]];
            let b_id = buffers[&op.inputs[2]];
            let b_scales_id = buffers[&op.inputs[3]];
            let c_id = buffers[&op.outputs[0]];

            // Get FP8 data
            let a_fp8 = self.allocator.get_buffer(a_id)?;
            let b_fp8 = self.allocator.get_buffer(b_id)?;

            // Get scales
            let a_scales_tensor = self.get_tensor_f32(a_scales_id)?;
            let b_scales_tensor = self.get_tensor_f32(b_scales_id)?;
            let a_scales: Vec<f32> = a_scales_tensor.iter().copied().collect();
            let b_scales: Vec<f32> = b_scales_tensor.iter().copied().collect();

            let output = fp8_ops::gemm_fp8(
                &a_fp8, &a_scales, &b_fp8, &b_scales, m, n, k, block_size, is_e4m3, trans_a,
                trans_b,
            )?;

            self.set_tensor_f32(c_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GemmFp8 op".to_string()))
        }
    }

    /// Execute INT8 GEMM
    fn execute_gemm_int8(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::GemmInt8 { m, n, k, .. } = op.op_type {
            let a_id = buffers[&op.inputs[0]];
            let a_params_id = buffers[&op.inputs[1]];
            let b_id = buffers[&op.inputs[2]];
            let b_params_id = buffers[&op.inputs[3]];
            let c_id = buffers[&op.outputs[0]];

            // Get INT8 data as raw bytes and convert to i8
            let a_bytes = self.allocator.get_buffer(a_id)?;
            let b_bytes = self.allocator.get_buffer(b_id)?;

            let a_int8: Vec<i8> = a_bytes.iter().map(|&b| b as i8).collect();
            let b_int8: Vec<i8> = b_bytes.iter().map(|&b| b as i8).collect();

            let a_arr = Array2::from_shape_vec((m, k), a_int8)
                .map_err(|e| RullurError::Backend(format!("A shape error: {}", e)))?;
            let b_arr = Array2::from_shape_vec((k, n), b_int8)
                .map_err(|e| RullurError::Backend(format!("B shape error: {}", e)))?;

            // Get quantization params (stored as f32: [scale, zero_point])
            let a_params_tensor = self.get_tensor_f32(a_params_id)?;
            let b_params_tensor = self.get_tensor_f32(b_params_id)?;

            let a_params = rullur_core::QuantizationParams::asymmetric(
                a_params_tensor[[0, 0]],
                a_params_tensor[[0, 1]] as i32,
                rullur_core::DataType::INT8,
            );
            let b_params = rullur_core::QuantizationParams::asymmetric(
                b_params_tensor[[0, 0]],
                b_params_tensor[[0, 1]] as i32,
                rullur_core::DataType::INT8,
            );

            let output =
                quantized_ops::gemm_int8(a_arr.view(), b_arr.view(), &a_params, &b_params)?;

            self.set_tensor_f32(c_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GemmInt8 op".to_string()))
        }
    }

    /// Execute INT4 GEMM with group quantization
    fn execute_gemm_int4(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::GemmInt4 {
            m,
            n,
            k,
            group_size,
            ..
        } = op.op_type
        {
            let a_id = buffers[&op.inputs[0]];
            let a_scales_id = buffers[&op.inputs[1]];
            let b_id = buffers[&op.inputs[2]];
            let b_scales_id = buffers[&op.inputs[3]];
            let c_id = buffers[&op.outputs[0]];

            // Get packed INT4 data
            let a_packed = self.allocator.get_buffer(a_id)?;
            let b_packed = self.allocator.get_buffer(b_id)?;

            // Get scales
            let a_scales_tensor = self.get_tensor_f32(a_scales_id)?;
            let b_scales_tensor = self.get_tensor_f32(b_scales_id)?;
            let a_scales: Vec<f32> = a_scales_tensor.iter().copied().collect();
            let b_scales: Vec<f32> = b_scales_tensor.iter().copied().collect();

            let output = quantized_ops::gemm_int4_grouped(
                &a_packed, &b_packed, &a_scales, &b_scales, m, n, k, group_size,
            )?;

            self.set_tensor_f32(c_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GemmInt4 op".to_string()))
        }
    }

    /// Execute quantization (FP32 -> INT8/INT4)
    fn execute_quantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Quantize {
            bits, symmetric, ..
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];
            let params_out_id = buffers[&op.outputs[1]];

            let input = self.get_tensor_f32(input_id)?;
            let flat: Vec<f32> = input.iter().copied().collect();

            // Compute scale and zero point
            let (min_val, max_val) = flat
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), &v| {
                    (min.min(v), max.max(v))
                });

            let (scale, zero_point) = if symmetric {
                let abs_max = min_val.abs().max(max_val.abs());
                let qmax = if bits == 8 { 127.0 } else { 7.0 };
                let scale = abs_max / qmax;
                (scale, 0i32)
            } else {
                let qmin = if bits == 8 { -128.0 } else { -8.0 };
                let qmax = if bits == 8 { 127.0 } else { 7.0 };
                let scale = (max_val - min_val) / (qmax - qmin);
                let zero_point = (qmin - min_val / scale) as i32;
                (scale, zero_point)
            };

            let dtype = if bits == 8 {
                rullur_core::DataType::INT8
            } else {
                rullur_core::DataType::INT4
            };
            let params = if symmetric {
                rullur_core::QuantizationParams::symmetric(scale, dtype)
            } else {
                rullur_core::QuantizationParams::asymmetric(scale, zero_point, dtype)
            };

            // Quantize
            let quantized = rullur_core::quantize_tensor(&flat, &params)?;

            // Store quantized data as bytes
            let quantized_bytes: Vec<u8> = quantized.iter().map(|&v| v as u8).collect();
            self.allocator.update_buffer(out_id, quantized_bytes)?;

            // Store params as [scale, zero_point]
            let params_arr = Array2::from_shape_vec((1, 2), vec![scale, zero_point as f32])
                .map_err(|e| RullurError::Backend(format!("Params shape error: {}", e)))?;
            self.set_tensor_f32(params_out_id, params_arr)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Quantize op".to_string()))
        }
    }

    /// Execute dequantization (INT8/INT4 -> FP32)
    fn execute_dequantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Dequantize { size, bits } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let params_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get quantized data
            let quantized_bytes = self.allocator.get_buffer(input_id)?;
            let quantized: Vec<i8> = quantized_bytes.iter().map(|&b| b as i8).collect();

            // Get params
            let params_tensor = self.get_tensor_f32(params_id)?;
            let dtype = if bits == 8 {
                rullur_core::DataType::INT8
            } else {
                rullur_core::DataType::INT4
            };
            let params = rullur_core::QuantizationParams::asymmetric(
                params_tensor[[0, 0]],
                params_tensor[[0, 1]] as i32,
                dtype,
            );

            // Dequantize
            let dequantized = rullur_core::dequantize_tensor(&quantized, &params);

            // Store as 2D array (1 x size)
            let output = Array2::from_shape_vec((1, size), dequantized)
                .map_err(|e| RullurError::Backend(format!("Output shape error: {}", e)))?;
            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Dequantize op".to_string()))
        }
    }

    /// Execute AWQ dequantization
    fn execute_awq_dequantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::AwqDequantize {
            bits, group_size, ..
        } = op.op_type
        {
            let qweight_id = buffers[&op.inputs[0]];
            let scales_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get quantized weights
            let qweight = self.allocator.get_buffer(qweight_id)?;

            // Get scales
            let scales = self.get_tensor_f32(scales_id)?;

            // Get zeros if provided
            let zeros = if op.inputs.len() > 2 {
                let zeros_id = buffers[&op.inputs[2]];
                Some(self.get_tensor_f32(zeros_id)?)
            } else {
                None
            };

            // Get output shape from metadata
            let metadata = self.tensor_metadata.read();
            let out_shape = metadata.get(&out_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", out_id))
            })?;
            let (out_features, in_features) = if out_shape.dims.len() >= 2 {
                (
                    out_shape.dims[out_shape.dims.len() - 2],
                    out_shape.dims[out_shape.dims.len() - 1],
                )
            } else {
                return Err(RullurError::Backend("Expected 2D output shape".to_string()));
            };
            drop(metadata);

            let output = awq_ops::awq_dequantize(
                &qweight,
                scales.view(),
                zeros.as_ref().map(|z| z.view()),
                out_features,
                in_features,
                bits,
                group_size,
            )?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected AwqDequantize op".to_string(),
            ))
        }
    }

    /// Execute fused AWQ GEMM
    fn execute_awq_gemm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::AwqGemm {
            m,
            n,
            bits,
            group_size,
            ..
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let qweight_id = buffers[&op.inputs[1]];
            let scales_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            // Get input tensor
            let input = self.get_tensor_f32(input_id)?;

            // Get quantized weights
            let qweight = self.allocator.get_buffer(qweight_id)?;

            // Get scales
            let scales = self.get_tensor_f32(scales_id)?;

            // Get zeros if provided
            let zeros = if op.inputs.len() > 3 {
                let zeros_id = buffers[&op.inputs[3]];
                Some(self.get_tensor_f32(zeros_id)?)
            } else {
                None
            };

            // Allocate output
            let mut output = Array2::zeros((m, n));

            awq_ops::awq_gemm(
                input.view(),
                &qweight,
                scales.view(),
                zeros.as_ref().map(|z| z.view()),
                output.view_mut(),
                bits,
                group_size,
            )?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected AwqGemm op".to_string()))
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
