//! MPT (MosaicML Pretrained Transformer) model decomposer
//!
//! MPT features:
//! - ALiBi positional encoding (no learned positional embeddings)
//! - No biases in attention and MLP layers
//! - LayerNorm with no bias
//! - Fused QKV attention
//!
//! Models: MPT-7B, MPT-30B

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single MPT transformer layer
#[derive(Clone)]
pub struct MptLayerWeights {
    /// Pre-attention norm weight
    pub norm_1_weight: TensorId,

    /// Fused QKV projection weight
    pub wqkv_weight: TensorId,

    /// Output projection weight
    pub out_proj_weight: TensorId,

    /// Pre-MLP norm weight
    pub norm_2_weight: TensorId,

    /// MLP up projection weight
    pub ffn_up_weight: TensorId,
    /// MLP down projection weight
    pub ffn_down_weight: TensorId,
}

/// MPT decomposer
///
/// Uses ALiBi positional encoding and no biases.
pub struct MptDecomposer {
    metadata: ModelMetadata,
}

impl MptDecomposer {
    /// Create a new MPT decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose a single attention layer with ALiBi
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        wqkv_weight: TensorId,
        out_proj_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = hidden / num_heads;

        // Fused QKV projection: [hidden] -> [3 * hidden]
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, 3 * hidden], DataType::F32);
        let qkv = builder.alloc_tensor(qkv_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: 3 * hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, wqkv_weight],
            vec![qkv],
            (2 * batch_size * seq_len * hidden * 3 * hidden) as u64,
        )?;

        // Split QKV
        let q_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_shape = q_shape.clone();
        let v_shape = q_shape.clone();
        let q = builder.alloc_tensor(q_shape);
        let k = builder.alloc_tensor(k_shape);
        let v = builder.alloc_tensor(v_shape);

        builder.add_op(
            MicroOpType::Split {
                axis: 2,
                num_splits: 3,
            },
            vec![qkv],
            vec![q, k, v],
            (batch_size * seq_len * 3 * hidden) as u64,
        )?;

        // ALiBi positional bias
        let alibi_shape = TensorShape::new(vec![num_heads, seq_len, seq_len], DataType::F32);
        let alibi_bias = builder.alloc_tensor(alibi_shape);

        builder.add_op(
            MicroOpType::ALiBi {
                num_heads,
                max_seq_len: self.metadata.max_seq_len,
            },
            vec![],
            vec![alibi_bias],
            (num_heads * seq_len * seq_len) as u64,
        )?;

        // Attention with ALiBi
        let attn_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_out = builder.alloc_tensor(attn_out_shape);

        builder.add_op(
            MicroOpType::FusedQKVAttention {
                num_heads,
                num_kv_heads: Some(num_heads), // MPT uses MHA
                head_dim: Some(head_dim),
                seq_len,
                use_alibi: true,
            },
            vec![q, k, v, alibi_bias],
            vec![attn_out],
            (4 * batch_size * num_heads * seq_len * seq_len) as u64,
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
            vec![attn_out, out_proj_weight],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MLP layer with GELU activation (no bias)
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

        // Up projection: [hidden] -> [intermediate]
        let up_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let up_out = builder.alloc_tensor(up_shape);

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
            vec![up_out],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // GELU activation
        let gelu_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gelu_out = builder.alloc_tensor(gelu_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![up_out],
            vec![gelu_out],
            (batch_size * seq_len * intermediate * 8) as u64,
        )?;

        // Down projection: [intermediate] -> [hidden]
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
            vec![gelu_out, down_weight],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose LayerNorm without bias (MPT-style low-precision LayerNorm)
    pub fn decompose_layer_norm_no_bias(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                hidden_size: hidden,
                eps: 1e-5,
            },
            vec![input, weight],
            vec![output],
            (2 * batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full transformer layer
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &MptLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Pre-attention norm
        let normed1 = self.decompose_layer_norm_no_bias(
            builder,
            input,
            weights.norm_1_weight,
            batch_size,
            seq_len,
        )?;

        // Attention
        let attn_out = self.decompose_attention(
            builder,
            normed1,
            weights.wqkv_weight,
            weights.out_proj_weight,
            batch_size,
            seq_len,
        )?;

        // Residual after attention
        let res1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let res1 = builder.alloc_tensor(res1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![input, attn_out],
            vec![res1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Pre-MLP norm
        let normed2 = self.decompose_layer_norm_no_bias(
            builder,
            res1,
            weights.norm_2_weight,
            batch_size,
            seq_len,
        )?;

        // MLP
        let mlp_out = self.decompose_mlp(
            builder,
            normed2,
            weights.ffn_up_weight,
            weights.ffn_down_weight,
            batch_size,
            seq_len,
        )?;

        // Residual after MLP
        let res2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(res2_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![res1, mlp_out],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn mpt_7b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Mpt,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 16384, // 4x hidden
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 50432,
            max_seq_len: 2048,
            rope_theta: 10000.0, // Not used (ALiBi)
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }

    #[test]
    fn test_mpt_attention_decomposition() {
        let metadata = mpt_7b_metadata();
        let decomposer = MptDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let wqkv_shape = TensorShape::new(vec![hidden, 3 * hidden], DataType::F32);
        let out_proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let wqkv = builder.alloc_tensor(wqkv_shape);
        let out_proj = builder.alloc_tensor(out_proj_shape);

        let _output = decomposer
            .decompose_attention(&mut builder, input, wqkv, out_proj, batch_size, seq_len)
            .unwrap();

        // Should have: 1 GEMM (QKV) + 1 SplitQKV + 1 ALiBi + 1 Attention + 1 GEMM (out) = 5 ops
        assert_eq!(builder.graph_mut().num_ops(), 5);
    }

    #[test]
    fn test_mpt_mlp_decomposition() {
        let metadata = mpt_7b_metadata();
        let decomposer = MptDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let up_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let down_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let up_weight = builder.alloc_tensor(up_shape);
        let down_weight = builder.alloc_tensor(down_shape);

        let _output = decomposer
            .decompose_mlp(
                &mut builder,
                input,
                up_weight,
                down_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 2 GEMMs + 1 GELU = 3 ops
        assert_eq!(builder.graph_mut().num_ops(), 3);
    }

    #[test]
    fn test_mpt_transformer_layer() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::Mpt,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 256,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: 1000,
            max_seq_len: 128,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        };

        let decomposer = MptDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 16;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        // Allocate input
        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        // Allocate layer weights
        let weights = MptLayerWeights {
            norm_1_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            wqkv_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, 3 * hidden], DataType::F32)),
            out_proj_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            norm_2_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            ffn_up_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            ffn_down_weight: builder
                .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_transformer_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Should have multiple ops
        assert!(builder.graph_mut().num_ops() > 0);
    }
}
