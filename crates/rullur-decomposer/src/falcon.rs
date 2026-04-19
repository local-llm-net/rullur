//! Falcon model decomposer
//!
//! Falcon uses a unique architecture with:
//! - ALiBi positional encoding (no RoPE)
//! - Multi-Query Attention (MQA) for 7B, GQA for larger models
//! - Parallel attention/MLP computation (attention and MLP run in parallel)
//! - Fused QKV projection
//! - LayerNorm (not RMSNorm)
//! - GELU activation (not SwiGLU)

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Falcon decomposer
pub struct FalconDecomposer {
    metadata: ModelMetadata,
    /// Whether model uses new decoder architecture (separate MLP norm)
    new_decoder_arch: bool,
}

impl FalconDecomposer {
    /// Create a new Falcon decomposer
    pub fn new(metadata: ModelMetadata, new_decoder_arch: bool) -> Self {
        Self {
            metadata,
            new_decoder_arch,
        }
    }

    /// Create decomposer for Falcon 7B (old architecture)
    pub fn falcon_7b(metadata: ModelMetadata) -> Self {
        Self::new(metadata, false)
    }

    /// Create decomposer for Falcon 40B/180B (new architecture)
    pub fn falcon_40b(metadata: ModelMetadata) -> Self {
        Self::new(metadata, true)
    }

    /// Decompose attention with ALiBi and fused QKV
    ///
    /// Falcon uses:
    /// - Fused QKV projection (single weight matrix)
    /// - ALiBi positional encoding (added to attention scores)
    /// - MQA or GQA depending on model size
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        qkv_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;

        // Fused QKV projection
        // Output size: num_heads * head_dim + 2 * num_kv_heads * head_dim
        let qkv_size = hidden + 2 * num_kv_heads * head_dim;
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, qkv_size], DataType::F32);
        let qkv_proj = builder.alloc_tensor(qkv_shape);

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

        // Split QKV and apply ALiBi attention
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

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
        builder.add_op(
            MicroOpType::FusedQKVAttention {
                num_heads,
                num_kv_heads: Some(num_kv_heads),
                head_dim: Some(head_dim),
                seq_len,
                use_alibi: true,
            },
            vec![qkv_proj, alibi_bias],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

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

        Ok(output)
    }

    /// Decompose MLP with GELU activation
    ///
    /// Falcon uses standard GELU, not SwiGLU
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        up_weight: TensorId,
        down_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Up projection (dense_h_to_4h)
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

        // GELU activation
        let gelu_output = builder.alloc_tensor(up_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![up_proj],
            vec![gelu_output],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // Down projection (dense_4h_to_h)
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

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
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose LayerNorm (Falcon uses LayerNorm, not RMSNorm)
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
                eps: self.metadata.rms_norm_eps, // Using same eps field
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
    /// Falcon uses parallel attention/MLP:
    /// output = input + attention(norm(input)) + mlp(norm(input))
    ///
    /// For new decoder arch (40B/180B), MLP has its own norm:
    /// output = input + attention(attn_norm(input)) + mlp(mlp_norm(input))
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        layer_weights: &FalconLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Input LayerNorm for attention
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
            layer_weights.o_proj,
            batch_size,
            seq_len,
        )?;

        // MLP input (either same norm output or separate norm)
        let mlp_input = if self.new_decoder_arch {
            // New architecture: MLP has its own LayerNorm
            self.decompose_layer_norm(
                builder,
                input,
                layer_weights
                    .mlp_norm_weight
                    .expect("New arch requires MLP norm"),
                layer_weights
                    .mlp_norm_bias
                    .expect("New arch requires MLP norm"),
                batch_size,
                seq_len,
            )?
        } else {
            // Old architecture: MLP uses same normalized input as attention
            attn_norm_output
        };

        // MLP (parallel with attention)
        let mlp_output = self.decompose_mlp(
            builder,
            mlp_input,
            layer_weights.mlp_up,
            layer_weights.mlp_down,
            batch_size,
            seq_len,
        )?;

        // Combine: input + attn_output + mlp_output
        let residual1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual1 = builder.alloc_tensor(residual1_shape.clone());

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        let output = builder.alloc_tensor(residual1_shape);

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

    /// Check if using new decoder architecture
    pub fn uses_new_decoder_arch(&self) -> bool {
        self.new_decoder_arch
    }
}

/// Weights for a single Falcon layer
#[derive(Debug, Clone)]
pub struct FalconLayerWeights {
    // Input LayerNorm
    pub input_norm_weight: TensorId,
    pub input_norm_bias: TensorId,

    // Attention weights
    pub qkv_weight: TensorId, // Fused Q, K, V
    pub o_proj: TensorId,

    // MLP weights
    pub mlp_up: TensorId,
    pub mlp_down: TensorId,

    // MLP LayerNorm (only for new decoder arch)
    pub mlp_norm_weight: Option<TensorId>,
    pub mlp_norm_bias: Option<TensorId>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_falcon_7b_decomposer() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_7b();
        let decomposer = FalconDecomposer::falcon_7b(metadata.clone());

        assert_eq!(decomposer.metadata.architecture, ModelArchitecture::Falcon);
        assert_eq!(decomposer.metadata.num_layers, 32);
        assert!(!decomposer.uses_new_decoder_arch());
    }

    #[test]
    fn test_falcon_40b_decomposer() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_40b();
        let decomposer = FalconDecomposer::falcon_40b(metadata.clone());

        assert_eq!(decomposer.metadata.num_layers, 60);
        assert!(decomposer.uses_new_decoder_arch());
    }

    #[test]
    fn test_falcon_uses_alibi() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_7b();

        assert!(metadata.uses_alibi());
        assert!(!metadata.uses_mla());
    }

    #[test]
    fn test_falcon_7b_mqa() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_7b();

        // Falcon 7B uses MQA (1 KV head)
        assert_eq!(metadata.num_kv_heads, 1);
        assert!(metadata.uses_gqa()); // MQA is a special case of GQA
    }

    #[test]
    fn test_falcon_40b_gqa() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_40b();

        // Falcon 40B uses GQA (8 KV heads)
        assert_eq!(metadata.num_kv_heads, 8);
        assert!(metadata.uses_gqa());
    }
}
