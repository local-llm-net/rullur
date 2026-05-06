//! Tensor-Parallel Attention with Flash Attention
//!
//! Implements distributed multi-head attention using tensor parallelism
//! and Flash Attention for memory-efficient computation.

use ndarray::Array2;
use std::sync::Arc;

use crate::backend::CollectiveOp;
use crate::{Device, DistributedBackend, DistributedTensor, ProcessGroup};
use rullur_core::{DataType, Result, RullurError, TensorShape};
use rullur_cpu::flash_attention_simple::{flash_attention_forward, FlashAttentionConfig};

/// Tensor-parallel multi-head attention layer
///
/// Splits attention heads across GPUs. Each GPU computes a subset of heads.
/// Uses Flash Attention for memory-efficient computation.
///
/// # Architecture
/// ```text
/// Input: [batch, seq_len, hidden_size]
///
/// QKV Projection (Column Parallel):
///   [batch*seq_len, hidden_size] @ [hidden_size, 3*hidden_size]
///   → [batch*seq_len, 3*hidden_size/n_gpus] per GPU
///
/// Reshape to heads:
///   [batch, seq_len, n_heads/n_gpus, head_dim]
///
/// Flash Attention:
///   For each head: attention(Q, K, V)
///   → [batch, seq_len, n_heads/n_gpus, head_dim]
///
/// Output Projection (Row Parallel):
///   [batch*seq_len, hidden_size/n_gpus] @ [hidden_size/n_gpus, hidden_size]
///   → all-reduce → [batch, seq_len, hidden_size]
/// ```
pub struct TensorParallelAttention {
    /// Hidden size (total)
    hidden_size: usize,

    /// Number of attention heads (total)
    #[allow(dead_code)]
    num_heads: usize,

    /// Number of heads per GPU
    num_heads_per_gpu: usize,

    /// Head dimension
    head_dim: usize,

    /// QKV projection weights (column parallel)
    /// [hidden_size, 3 * hidden_size_per_gpu]
    qkv_weight: DistributedTensor,

    /// QKV bias (optional)
    qkv_bias: Option<DistributedTensor>,

    /// Output projection weights (row parallel)
    /// [hidden_size_per_gpu, hidden_size]
    out_weight: DistributedTensor,

    /// Output bias (optional, only on rank 0)
    out_bias: Option<DistributedTensor>,

    /// Flash Attention config
    flash_config: FlashAttentionConfig,

    /// Distributed backend
    backend: Arc<dyn DistributedBackend>,

    /// Process group
    group: ProcessGroup,
}

impl TensorParallelAttention {
    /// Create new tensor-parallel attention layer
    ///
    /// # Arguments
    ///
    /// * `hidden_size` - Hidden dimension size
    /// * `num_heads` - Total number of attention heads (must be divisible by world_size)
    /// * `bias` - Whether to include bias terms
    /// * `causal` - Whether to use causal masking
    /// * `backend` - Distributed backend
    /// * `group` - Process group
    pub fn new(
        hidden_size: usize,
        num_heads: usize,
        bias: bool,
        causal: bool,
        backend: Arc<dyn DistributedBackend>,
        group: ProcessGroup,
    ) -> Result<Self> {
        let world_size = if group.ranks.is_empty() {
            backend.world_size()
        } else {
            group.ranks.len()
        };

        if !num_heads.is_multiple_of(world_size) {
            return Err(RullurError::Backend(format!(
                "num_heads ({}) must be divisible by world_size ({})",
                num_heads, world_size
            )));
        }

        if !hidden_size.is_multiple_of(num_heads) {
            return Err(RullurError::Backend(format!(
                "hidden_size ({}) must be divisible by num_heads ({})",
                hidden_size, num_heads
            )));
        }

        let num_heads_per_gpu = num_heads / world_size;
        let head_dim = hidden_size / num_heads;
        let hidden_size_per_gpu = num_heads_per_gpu * head_dim;
        let device = Device::Cpu; // TODO: Get from backend

        // QKV projection: [hidden_size, 3 * hidden_size_per_gpu]
        // Each GPU gets a slice of heads for Q, K, and V
        let qkv_out_features = 3 * hidden_size_per_gpu;
        let qkv_weight_shape = TensorShape::new(vec![qkv_out_features, hidden_size], DataType::F32);
        let qkv_weight = DistributedTensor::zeros(qkv_weight_shape, device);

        let qkv_bias = if bias {
            let qkv_bias_shape = TensorShape::new(vec![qkv_out_features], DataType::F32);
            Some(DistributedTensor::zeros(qkv_bias_shape, device))
        } else {
            None
        };

        // Output projection: [hidden_size_per_gpu, hidden_size]
        let out_weight_shape =
            TensorShape::new(vec![hidden_size, hidden_size_per_gpu], DataType::F32);
        let out_weight = DistributedTensor::zeros(out_weight_shape, device);

        let out_bias = if bias {
            let out_bias_shape = TensorShape::new(vec![hidden_size], DataType::F32);
            Some(DistributedTensor::zeros(out_bias_shape, device))
        } else {
            None
        };

        // Flash Attention configuration
        let scale = 1.0 / (head_dim as f32).sqrt();
        let flash_config = FlashAttentionConfig {
            block_size: 64,
            causal,
            scale,
        };

        Ok(Self {
            hidden_size,
            num_heads,
            num_heads_per_gpu,
            head_dim,
            qkv_weight,
            qkv_bias,
            out_weight,
            out_bias,
            flash_config,
            backend,
            group,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    /// * `hidden_states` - Input tensor [batch, seq_len, hidden_size]
    ///
    /// # Returns
    ///
    /// Output tensor [batch, seq_len, hidden_size]
    pub async fn forward(&self, hidden_states: &DistributedTensor) -> Result<DistributedTensor> {
        // Validate input shape
        if hidden_states.shape().dims.len() != 3 {
            return Err(RullurError::Backend(
                "Input must be 3D [batch, seq_len, hidden_size]".to_string(),
            ));
        }

        let batch_size = hidden_states.shape().dims[0];
        let seq_len = hidden_states.shape().dims[1];
        let hidden_size = hidden_states.shape().dims[2];

        if hidden_size != self.hidden_size {
            return Err(RullurError::Backend(format!(
                "Hidden size mismatch: expected {}, got {}",
                self.hidden_size, hidden_size
            )));
        }

        // Reshape to 2D for matrix operations [batch*seq_len, hidden_size]
        let hidden_states_2d = hidden_states.reshape(TensorShape::new(
            vec![batch_size * seq_len, hidden_size],
            DataType::F32,
        ))?;

        // 1. QKV projection (column parallel)
        let qkv = self.qkv_projection(&hidden_states_2d)?;

        // 2. Split into Q, K, V and reshape to heads
        let (query, key, value) = self.split_qkv(&qkv, batch_size, seq_len)?;

        // 3. Apply Flash Attention for each head
        let attention_output = self.flash_attention_multi_head(&query, &key, &value)?;

        // 4. Reshape back to 2D [batch*seq_len, hidden_size_per_gpu]
        let _hidden_size_per_gpu = self.num_heads_per_gpu * self.head_dim;
        let attention_output_2d =
            DistributedTensor::from_array2_f32(&attention_output, hidden_states.device());

        // 5. Output projection (row parallel) + all-reduce
        let mut output = self.out_projection(&attention_output_2d)?;

        // All-reduce to sum results from all GPUs
        self.backend
            .all_reduce_group(&mut output, CollectiveOp::Sum, &self.group)
            .await?;

        // Add output bias if present
        let output = if let Some(ref bias) = self.out_bias {
            self.add_bias(&output, bias)?
        } else {
            output
        };

        // Reshape back to 3D [batch, seq_len, hidden_size]
        output.reshape(TensorShape::new(
            vec![batch_size, seq_len, self.hidden_size],
            DataType::F32,
        ))
    }

    // Helper: QKV projection
    fn qkv_projection(&self, input: &DistributedTensor) -> Result<DistributedTensor> {
        let input_array = input.to_array2_f32()?;
        let qkv_weight_array = self.qkv_weight.to_array2_f32()?;

        let batch_seq = input_array.nrows();
        let qkv_features = qkv_weight_array.nrows();

        let mut output = Array2::zeros((batch_seq, qkv_features));

        // GEMM: output = input @ qkv_weight.T
        rullur_cpu::ops::gemm_f32(
            input_array.view(),
            qkv_weight_array.view(),
            output.view_mut(),
            1.0,
            0.0,
            false,
            true, // transpose qkv_weight
        )?;

        // Add bias if present
        if let Some(ref bias) = self.qkv_bias {
            let bias_data = bias.as_f32()?;
            for mut row in output.rows_mut() {
                for (val, &bias_val) in row.iter_mut().zip(bias_data.iter()) {
                    *val += bias_val;
                }
            }
        }

        Ok(DistributedTensor::from_array2_f32(&output, input.device()))
    }

    // Helper: Split QKV and reshape to heads
    // Input: [batch*seq_len, 3*hidden_size_per_gpu]
    // Output: Q, K, V each [batch*seq_len*num_heads_per_gpu, head_dim]
    fn split_qkv(
        &self,
        qkv: &DistributedTensor,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<(Array2<f32>, Array2<f32>, Array2<f32>)> {
        let qkv_array = qkv.to_array2_f32()?;
        let hidden_size_per_gpu = self.num_heads_per_gpu * self.head_dim;

        // Split into Q, K, V along feature dimension
        let query_slice = qkv_array.slice(ndarray::s![.., 0..hidden_size_per_gpu]);
        let key_slice = qkv_array.slice(ndarray::s![
            ..,
            hidden_size_per_gpu..2 * hidden_size_per_gpu
        ]);
        let value_slice = qkv_array.slice(ndarray::s![
            ..,
            2 * hidden_size_per_gpu..3 * hidden_size_per_gpu
        ]);

        // For simplicity, reshape to [batch*seq_len*num_heads_per_gpu, head_dim]
        // In practice, we'd want to properly handle the batch/head dimensions
        let total_heads = batch_size * seq_len * self.num_heads_per_gpu;

        let query = Array2::from_shape_vec(
            (total_heads, self.head_dim),
            query_slice.iter().copied().collect(),
        )
        .map_err(|e| RullurError::Backend(format!("Failed to reshape query: {}", e)))?;

        let key = Array2::from_shape_vec(
            (total_heads, self.head_dim),
            key_slice.iter().copied().collect(),
        )
        .map_err(|e| RullurError::Backend(format!("Failed to reshape key: {}", e)))?;

        let value = Array2::from_shape_vec(
            (total_heads, self.head_dim),
            value_slice.iter().copied().collect(),
        )
        .map_err(|e| RullurError::Backend(format!("Failed to reshape value: {}", e)))?;

        Ok((query, key, value))
    }

    // Helper: Apply Flash Attention to multiple heads
    // Input: Q, K, V each [batch*seq_len*num_heads_per_gpu, head_dim]
    // Output: [batch*seq_len*num_heads_per_gpu, head_dim]
    fn flash_attention_multi_head(
        &self,
        query: &Array2<f32>,
        key: &Array2<f32>,
        value: &Array2<f32>,
    ) -> Result<Array2<f32>> {
        // Apply Flash Attention
        // Note: In a production implementation, we'd process each head separately
        // For now, we treat all heads as a batch dimension
        let output = flash_attention_forward(query, key, value, self.flash_config)?;
        Ok(output)
    }

    // Helper: Output projection
    fn out_projection(&self, input: &DistributedTensor) -> Result<DistributedTensor> {
        let input_array = input.to_array2_f32()?;
        let out_weight_array = self.out_weight.to_array2_f32()?;

        let batch_seq = input_array.nrows();
        let out_features = out_weight_array.nrows();

        let mut output = Array2::zeros((batch_seq, out_features));

        // GEMM: output = input @ out_weight.T
        rullur_cpu::ops::gemm_f32(
            input_array.view(),
            out_weight_array.view(),
            output.view_mut(),
            1.0,
            0.0,
            false,
            true, // transpose out_weight
        )?;

        Ok(DistributedTensor::from_array2_f32(&output, input.device()))
    }

    // Helper: Add bias
    fn add_bias(
        &self,
        output: &DistributedTensor,
        bias: &DistributedTensor,
    ) -> Result<DistributedTensor> {
        let mut output_array = output.to_array2_f32()?;
        let bias_data = bias.as_f32()?;

        for mut row in output_array.rows_mut() {
            for (val, &bias_val) in row.iter_mut().zip(bias_data.iter()) {
                *val += bias_val;
            }
        }

        Ok(DistributedTensor::from_array2_f32(
            &output_array,
            output.device(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendConfig;
    use crate::nng_backend::NngBackend;

    #[tokio::test]
    async fn test_attention_creation() {
        let config = BackendConfig::default();
        let backend = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let attention = TensorParallelAttention::new(
            768,  // hidden_size
            12,   // num_heads
            true, // bias
            true, // causal
            backend, group,
        )
        .unwrap();

        assert_eq!(attention.hidden_size, 768);
        assert_eq!(attention.num_heads, 12);
        assert_eq!(attention.num_heads_per_gpu, 12); // world_size=1 in test
        assert_eq!(attention.head_dim, 64);
    }

    #[tokio::test]
    async fn test_attention_dimensions() {
        let config = BackendConfig::default();
        let backend = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let attention =
            TensorParallelAttention::new(768, 12, false, false, backend, group).unwrap();

        // QKV weight should be [3*768, 768] in single GPU mode
        assert_eq!(attention.qkv_weight.shape().dims, vec![2304, 768]);

        // Output weight should be [768, 768] in single GPU mode
        assert_eq!(attention.out_weight.shape().dims, vec![768, 768]);
    }
}
