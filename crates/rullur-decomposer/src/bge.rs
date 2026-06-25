//! BGE embedding model decomposer
//!
//! BGE uses BERT-style encoder with CLS pooling for embeddings.
//! Features bidirectional attention and LayerNorm.

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// BGE layer weights
#[derive(Clone)]
pub struct BgeLayerWeights {
    /// Query projection weight
    pub query_weight: TensorId,
    /// Query projection bias
    pub query_bias: TensorId,
    /// Key projection weight
    pub key_weight: TensorId,
    /// Key projection bias
    pub key_bias: TensorId,
    /// Value projection weight
    pub value_weight: TensorId,
    /// Value projection bias
    pub value_bias: TensorId,
    /// Attention output weight
    pub attn_output_weight: TensorId,
    /// Attention output bias
    pub attn_output_bias: TensorId,
    /// Attention LayerNorm weight
    pub attn_norm_weight: TensorId,
    /// Attention LayerNorm bias
    pub attn_norm_bias: TensorId,
    /// Intermediate weight
    pub intermediate_weight: TensorId,
    /// Intermediate bias
    pub intermediate_bias: TensorId,
    /// Output weight
    pub output_weight: TensorId,
    /// Output bias
    pub output_bias: TensorId,
    /// Output LayerNorm weight
    pub output_norm_weight: TensorId,
    /// Output LayerNorm bias
    pub output_norm_bias: TensorId,
}

/// BGE decomposer
pub struct BgeDecomposer {
    metadata: ModelMetadata,
}

impl BgeDecomposer {
    /// Create a new BGE decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose a BERT encoder layer
    pub fn decompose_encoder_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &BgeLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = hidden / num_heads;

        // Q projection
        let q_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q = builder.alloc_tensor(q_shape.clone());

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
            vec![input, weights.query_weight],
            vec![q],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // Add Q bias
        let q_biased = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![q, weights.query_bias],
            vec![q_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // K projection
        let k = builder.alloc_tensor(q_shape.clone());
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
            vec![input, weights.key_weight],
            vec![k],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let k_biased = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![k, weights.key_bias],
            vec![k_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // V projection
        let v = builder.alloc_tensor(q_shape.clone());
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
            vec![input, weights.value_weight],
            vec![v],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let v_biased = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![v, weights.value_bias],
            vec![v_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Flash Attention (bidirectional)
        let attn_out = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: false,      // Bidirectional!
                num_kv_heads: None, // Standard MHA
            },
            vec![q_biased, k_biased, v_biased],
            vec![attn_out],
            (4 * batch_size * num_heads * seq_len * seq_len) as u64,
        )?;

        // Attention output projection
        let attn_proj = builder.alloc_tensor(q_shape.clone());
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
            vec![attn_out, weights.attn_output_weight],
            vec![attn_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let attn_proj_biased = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![attn_proj, weights.attn_output_bias],
            vec![attn_proj_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Residual + LayerNorm
        let res1 = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_proj_biased],
            vec![res1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        let normed1 = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::LayerNorm {
                hidden_size: hidden,
                eps: 1e-12,
            },
            vec![res1, weights.attn_norm_weight, weights.attn_norm_bias],
            vec![normed1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Intermediate (FFN)
        let inter_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let inter = builder.alloc_tensor(inter_shape.clone());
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
            vec![normed1, weights.intermediate_weight],
            vec![inter],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        let inter_biased = builder.alloc_tensor(inter_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: intermediate },
            vec![inter, weights.intermediate_bias],
            vec![inter_biased],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // GELU activation
        let gelu_out = builder.alloc_tensor(inter_shape);
        builder.add_op(
            MicroOpType::Gelu,
            vec![inter_biased],
            vec![gelu_out],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // Output projection
        let output_proj = builder.alloc_tensor(q_shape.clone());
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
            vec![gelu_out, weights.output_weight],
            vec![output_proj],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        let output_proj_biased = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![output_proj, weights.output_bias],
            vec![output_proj_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Residual + LayerNorm
        let res2 = builder.alloc_tensor(q_shape.clone());
        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![normed1, output_proj_biased],
            vec![res2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        let output = builder.alloc_tensor(q_shape);
        builder.add_op(
            MicroOpType::LayerNorm {
                hidden_size: hidden,
                eps: 1e-12,
            },
            vec![res2, weights.output_norm_weight, weights.output_norm_bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose CLS pooling
    pub fn decompose_cls_pooling(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        let output_shape = TensorShape::new(vec![batch_size, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::CLSPooling { hidden_dim: hidden },
            vec![input],
            vec![output],
            (batch_size * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose L2 normalization
    pub fn decompose_l2_normalize(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        let output_shape = TensorShape::new(vec![batch_size, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::L2Normalize {
                dim: hidden,
                eps: 1e-12,
            },
            vec![input],
            vec![output],
            (batch_size * hidden) as u64,
        )?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn bge_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Bge,
            num_layers: 12,
            hidden_size: 768,
            intermediate_size: 3072,
            num_heads: 12,
            num_kv_heads: 12,
            vocab_size: 30522,
            max_seq_len: 512,
            rope_theta: 10000.0, // Not used
            rms_norm_eps: 1e-12,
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
    fn test_bge_encoder_layer() {
        let metadata = bge_metadata();
        let decomposer = BgeDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = BgeLayerWeights {
            query_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            query_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            key_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            key_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            value_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            value_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            attn_output_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            attn_output_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            attn_norm_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            attn_norm_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            intermediate_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            intermediate_bias: builder
                .alloc_tensor(TensorShape::new(vec![intermediate], DataType::F32)),
            output_weight: builder
                .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
            output_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            output_norm_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            output_norm_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_encoder_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Multiple operations for BERT-style layer
        assert!(builder.graph_mut().num_ops() > 15);
    }

    #[test]
    fn test_bge_pooling() {
        let metadata = bge_metadata();
        let decomposer = BgeDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 4;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let pooled = decomposer
            .decompose_cls_pooling(&mut builder, input, batch_size)
            .unwrap();

        let normalized = decomposer
            .decompose_l2_normalize(&mut builder, pooled, batch_size)
            .unwrap();

        assert!(normalized.0 > 0);
        assert_eq!(builder.graph_mut().num_ops(), 2);
    }
}
