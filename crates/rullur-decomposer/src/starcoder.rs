//! StarCoder model decomposer
//!
//! StarCoder features:
//! - Multi-Query Attention (MQA) with 1 KV head
//! - GELU activation (not SwiGLU)
//! - Learned positional embeddings
//! - LayerNorm with bias
//!
//! Models: StarCoder, StarCoder2

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single StarCoder transformer layer
#[derive(Clone)]
pub struct StarCoderLayerWeights {
    /// Layer norm 1 weight
    pub ln_1_weight: TensorId,
    /// Layer norm 1 bias
    pub ln_1_bias: TensorId,

    /// Fused QKV projection weight (Q: hidden, K+V: 2 * head_dim for MQA)
    pub c_attn_weight: TensorId,
    /// Fused QKV projection bias
    pub c_attn_bias: TensorId,

    /// Output projection weight
    pub c_proj_weight: TensorId,
    /// Output projection bias
    pub c_proj_bias: TensorId,

    /// Layer norm 2 weight
    pub ln_2_weight: TensorId,
    /// Layer norm 2 bias
    pub ln_2_bias: TensorId,

    /// MLP fc_in weight
    pub c_fc_weight: TensorId,
    /// MLP fc_in bias
    pub c_fc_bias: TensorId,

    /// MLP fc_out (c_proj) weight
    pub mlp_c_proj_weight: TensorId,
    /// MLP fc_out (c_proj) bias
    pub mlp_c_proj_bias: TensorId,
}

/// StarCoder decomposer
///
/// Uses MQA (1 KV head) and GELU activation.
pub struct StarCoderDecomposer {
    metadata: ModelMetadata,
}

impl StarCoderDecomposer {
    /// Create a new StarCoder decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose a single attention layer with MQA
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        c_attn_weight: TensorId,
        c_attn_bias: TensorId,
        c_proj_weight: TensorId,
        c_proj_bias: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = hidden / num_heads;
        // MQA: 1 KV head
        let num_kv_heads = self.metadata.num_kv_heads;
        let kv_dim = num_kv_heads * head_dim;

        // Fused QKV projection: [hidden] -> [hidden + 2 * kv_dim]
        let qkv_out_dim = hidden + 2 * kv_dim;
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, qkv_out_dim], DataType::F32);
        let qkv = builder.alloc_tensor(qkv_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: qkv_out_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, c_attn_weight],
            vec![qkv],
            (2 * batch_size * seq_len * hidden * qkv_out_dim) as u64,
        )?;

        // Add bias
        let qkv_biased_shape =
            TensorShape::new(vec![batch_size, seq_len, qkv_out_dim], DataType::F32);
        let qkv_biased = builder.alloc_tensor(qkv_biased_shape);

        builder.add_op(
            MicroOpType::BiasAdd { size: qkv_out_dim },
            vec![qkv, c_attn_bias],
            vec![qkv_biased],
            (batch_size * seq_len * qkv_out_dim) as u64,
        )?;

        // Split QKV for MQA
        let q_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_shape = TensorShape::new(vec![batch_size, seq_len, kv_dim], DataType::F32);
        let v_shape = k_shape.clone();
        let q = builder.alloc_tensor(q_shape);
        let k = builder.alloc_tensor(k_shape);
        let v = builder.alloc_tensor(v_shape);

        builder.add_op(
            MicroOpType::Split {
                axis: 2,
                num_splits: 3,
            },
            vec![qkv_biased],
            vec![q, k, v],
            (batch_size * seq_len * qkv_out_dim) as u64,
        )?;

        // Attention with MQA
        let attn_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_out = builder.alloc_tensor(attn_out_shape);

        builder.add_op(
            MicroOpType::FusedQKVAttention {
                num_heads,
                num_kv_heads: Some(num_kv_heads),
                head_dim: Some(head_dim),
                seq_len,
                use_alibi: false,
            },
            vec![q, k, v],
            vec![attn_out],
            (4 * batch_size * num_heads * seq_len * seq_len) as u64,
        )?;

        // Output projection
        let proj_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let proj_out = builder.alloc_tensor(proj_out_shape);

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
            vec![attn_out, c_proj_weight],
            vec![proj_out],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // Add output projection bias
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![proj_out, c_proj_bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MLP layer with GELU activation
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        c_fc_weight: TensorId,
        c_fc_bias: TensorId,
        c_proj_weight: TensorId,
        c_proj_bias: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // fc_in: [hidden] -> [intermediate]
        let fc_out_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc_out = builder.alloc_tensor(fc_out_shape);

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
            vec![input, c_fc_weight],
            vec![fc_out],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Add bias
        let fc_biased_shape =
            TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc_biased = builder.alloc_tensor(fc_biased_shape);

        builder.add_op(
            MicroOpType::BiasAdd { size: intermediate },
            vec![fc_out, c_fc_bias],
            vec![fc_biased],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // GELU activation
        let gelu_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gelu_out = builder.alloc_tensor(gelu_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![fc_biased],
            vec![gelu_out],
            (batch_size * seq_len * intermediate * 8) as u64,
        )?;

        // fc_out: [intermediate] -> [hidden]
        let proj_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let proj_out = builder.alloc_tensor(proj_out_shape);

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
            vec![gelu_out, c_proj_weight],
            vec![proj_out],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        // Add final bias
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![proj_out, c_proj_bias],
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
                hidden_size: hidden,
                eps: 1e-5,
            },
            vec![input, weight, bias],
            vec![output],
            (3 * batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full transformer layer
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &StarCoderLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Pre-attention norm
        let normed1 = self.decompose_layer_norm(
            builder,
            input,
            weights.ln_1_weight,
            weights.ln_1_bias,
            batch_size,
            seq_len,
        )?;

        // Attention
        let attn_out = self.decompose_attention(
            builder,
            normed1,
            weights.c_attn_weight,
            weights.c_attn_bias,
            weights.c_proj_weight,
            weights.c_proj_bias,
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
        let normed2 = self.decompose_layer_norm(
            builder,
            res1,
            weights.ln_2_weight,
            weights.ln_2_bias,
            batch_size,
            seq_len,
        )?;

        // MLP
        let mlp_out = self.decompose_mlp(
            builder,
            normed2,
            weights.c_fc_weight,
            weights.c_fc_bias,
            weights.mlp_c_proj_weight,
            weights.mlp_c_proj_bias,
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

    fn starcoder_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 40,
            hidden_size: 6144,
            intermediate_size: 24576, // 4x hidden
            num_heads: 48,
            num_kv_heads: 1, // MQA with 1 KV head
            vocab_size: 49152,
            max_seq_len: 8192,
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
        }
    }

    #[test]
    fn test_starcoder_mqa_attention() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 256,
            num_heads: 4,
            num_kv_heads: 1, // MQA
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

        let decomposer = StarCoderDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 16;
        let hidden = metadata.hidden_size;
        let head_dim = hidden / metadata.num_heads;
        let kv_dim = metadata.num_kv_heads * head_dim;
        let qkv_out = hidden + 2 * kv_dim;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let c_attn_shape = TensorShape::new(vec![hidden, qkv_out], DataType::F32);
        let c_attn_bias_shape = TensorShape::new(vec![qkv_out], DataType::F32);
        let c_proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let c_proj_bias_shape = TensorShape::new(vec![hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let c_attn_weight = builder.alloc_tensor(c_attn_shape);
        let c_attn_bias = builder.alloc_tensor(c_attn_bias_shape);
        let c_proj_weight = builder.alloc_tensor(c_proj_shape);
        let c_proj_bias = builder.alloc_tensor(c_proj_bias_shape);

        let _output = decomposer
            .decompose_attention(
                &mut builder,
                input,
                c_attn_weight,
                c_attn_bias,
                c_proj_weight,
                c_proj_bias,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have multiple ops
        assert!(builder.graph_mut().num_ops() > 0);
    }

    #[test]
    fn test_starcoder_mlp_decomposition() {
        let metadata = starcoder_metadata();
        let decomposer = StarCoderDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let fc_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let fc_bias_shape = TensorShape::new(vec![intermediate], DataType::F32);
        let proj_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let proj_bias_shape = TensorShape::new(vec![hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let c_fc_weight = builder.alloc_tensor(fc_shape);
        let c_fc_bias = builder.alloc_tensor(fc_bias_shape);
        let c_proj_weight = builder.alloc_tensor(proj_shape);
        let c_proj_bias = builder.alloc_tensor(proj_bias_shape);

        let _output = decomposer
            .decompose_mlp(
                &mut builder,
                input,
                c_fc_weight,
                c_fc_bias,
                c_proj_weight,
                c_proj_bias,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 2 GEMMs + 2 BiasAdd + 1 GELU = 5 ops
        assert_eq!(builder.graph_mut().num_ops(), 5);
    }
}
