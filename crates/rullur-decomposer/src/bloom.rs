//! BLOOM model decomposer
//!
//! BLOOM uses:
//! - ALiBi positional encoding (no RoPE)
//! - LayerNorm (not RMSNorm) with biases everywhere
//! - Fused QKV projection with biases
//! - Standard pre-norm transformer (not parallel attn/MLP)
//! - GELU activation
//! - Embedding LayerNorm after token embedding

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// BLOOM decomposer
pub struct BloomDecomposer {
    metadata: ModelMetadata,
}

impl BloomDecomposer {
    /// Create a new BLOOM decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose attention with ALiBi and fused QKV (with biases)
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        qkv_weight: TensorId,
        qkv_bias: TensorId,
        o_weight: TensorId,
        o_bias: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = hidden / num_heads;

        // Fused QKV projection (BLOOM uses MHA, so 3x hidden)
        let qkv_size = 3 * hidden;
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, qkv_size], DataType::F32);
        let qkv_proj = builder.alloc_tensor(qkv_shape.clone());

        // GEMM for QKV
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: qkv_size,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, qkv_weight],
            vec![qkv_proj],
            (2 * batch_size * seq_len * hidden * qkv_size) as u64,
        )?;

        // Add QKV bias
        let qkv_with_bias = builder.alloc_tensor(qkv_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: qkv_size },
            vec![qkv_proj, qkv_bias],
            vec![qkv_with_bias],
            (batch_size * seq_len * qkv_size) as u64,
        )?;

        // Generate ALiBi bias
        let alibi_bias_shape = TensorShape::new(vec![num_heads, seq_len, seq_len], DataType::F32);
        let alibi_bias = builder.alloc_tensor(alibi_bias_shape);

        builder.add_op(
            MicroOpType::ALiBi {
                num_heads,
                max_seq_len: self.metadata.max_seq_len,
            },
            vec![],
            vec![alibi_bias],
            (num_heads * seq_len * seq_len) as u64,
        )?;

        // Fused QKV split + ALiBi attention
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape.clone());

        builder.add_op(
            MicroOpType::FusedQKVAttention {
                num_heads,
                num_kv_heads: Some(num_heads), // BLOOM uses MHA
                head_dim: Some(head_dim),
                seq_len,
                use_alibi: true,
            },
            vec![qkv_with_bias, alibi_bias],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection with bias
        let output = builder.alloc_tensor(attn_output_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, o_weight],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let output_with_bias = builder.alloc_tensor(attn_output_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![output, o_bias],
            vec![output_with_bias],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output_with_bias)
    }

    /// Decompose MLP with GELU activation and biases
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        up_weight: TensorId,
        up_bias: TensorId,
        down_weight: TensorId,
        down_bias: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Up projection
        let up_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let up_proj = builder.alloc_tensor(up_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, up_weight],
            vec![up_proj],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Add bias
        let up_with_bias = builder.alloc_tensor(up_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: intermediate },
            vec![up_proj, up_bias],
            vec![up_with_bias],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // GELU activation
        let gelu_output = builder.alloc_tensor(up_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![up_with_bias],
            vec![gelu_output],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // Down projection
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let down_proj = builder.alloc_tensor(output_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: hidden,
                k: intermediate,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![gelu_output, down_weight],
            vec![down_proj],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        // Add bias
        let output = builder.alloc_tensor(output_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![down_proj, down_bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose LayerNorm with bias
    pub fn decompose_layer_norm(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        bias: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::LayerNorm {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weight, bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full transformer layer
    ///
    /// BLOOM uses standard pre-norm transformer:
    /// h = x + attention(input_norm(x))
    /// output = h + mlp(post_attn_norm(h))
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        layer_weights: &BloomLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Input LayerNorm
        let attn_norm_output = self.decompose_layer_norm(
            builder,
            input,
            layer_weights.input_norm_weight,
            layer_weights.input_norm_bias,
            batch_size,
            seq_len,
        )?;

        // Attention
        let attn_output = self.decompose_attention(
            builder,
            attn_norm_output,
            layer_weights.qkv_weight,
            layer_weights.qkv_bias,
            layer_weights.o_proj_weight,
            layer_weights.o_proj_bias,
            batch_size,
            seq_len,
        )?;

        // First residual
        let residual1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual1 = builder.alloc_tensor(residual1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Post-attention LayerNorm
        let mlp_norm_output = self.decompose_layer_norm(
            builder,
            residual1,
            layer_weights.post_attn_norm_weight,
            layer_weights.post_attn_norm_bias,
            batch_size,
            seq_len,
        )?;

        // MLP
        let mlp_output = self.decompose_mlp(
            builder,
            mlp_norm_output,
            layer_weights.mlp_up_weight,
            layer_weights.mlp_up_bias,
            layer_weights.mlp_down_weight,
            layer_weights.mlp_down_bias,
            batch_size,
            seq_len,
        )?;

        // Second residual
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![residual1, mlp_output],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

/// Weights for a single BLOOM layer
#[derive(Debug, Clone)]
pub struct BloomLayerWeights {
    // Input LayerNorm
    pub input_norm_weight: TensorId,
    pub input_norm_bias: TensorId,

    // Attention weights
    pub qkv_weight: TensorId,
    pub qkv_bias: TensorId,
    pub o_proj_weight: TensorId,
    pub o_proj_bias: TensorId,

    // Post-attention LayerNorm
    pub post_attn_norm_weight: TensorId,
    pub post_attn_norm_bias: TensorId,

    // MLP weights
    pub mlp_up_weight: TensorId,
    pub mlp_up_bias: TensorId,
    pub mlp_down_weight: TensorId,
    pub mlp_down_bias: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_bloom_decomposer() {
        let metadata = rullur_model_loader::ModelMetadata::bloom_7b();
        let decomposer = BloomDecomposer::new(metadata.clone());

        assert_eq!(decomposer.metadata.architecture, ModelArchitecture::Bloom);
        assert!(decomposer.metadata.uses_alibi());
    }

    #[test]
    fn test_bloom_uses_mha() {
        let metadata = rullur_model_loader::ModelMetadata::bloom_7b();

        // BLOOM uses MHA (all heads are KV heads)
        assert_eq!(metadata.num_heads, metadata.num_kv_heads);
        assert!(!metadata.uses_gqa());
    }
}
