//! ChatGLM model decomposer
//!
//! ChatGLM features:
//! - Bilingual Chinese-English support
//! - Multi-query attention (MQA)
//! - RoPE with rotation interleaving
//! - SwiGLU activation in v2/v3
//!
//! Models: ChatGLM2-6B, ChatGLM3-6B

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single ChatGLM transformer layer
#[derive(Clone)]
pub struct ChatGLMLayerWeights {
    /// Input normalization weight
    pub input_layernorm_weight: TensorId,

    /// Fused QKV projection weight
    pub qkv_weight: TensorId,

    /// Output projection weight
    pub o_weight: TensorId,

    /// Post-attention normalization weight
    pub post_attn_layernorm_weight: TensorId,

    /// MLP gate projection weight (SwiGLU)
    pub gate_weight: TensorId,
    /// MLP up projection weight (SwiGLU)
    pub up_weight: TensorId,
    /// MLP down projection weight
    pub down_weight: TensorId,
}

/// ChatGLM decomposer
pub struct ChatGLMDecomposer {
    metadata: ModelMetadata,
}

impl ChatGLMDecomposer {
    /// Create a new ChatGLM decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose a single attention layer with MQA and RoPE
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
        let head_dim = hidden / num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let kv_dim = num_kv_heads * head_dim;

        // Fused QKV projection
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
            vec![input, qkv_weight],
            vec![qkv],
            (2 * batch_size * seq_len * hidden * qkv_out_dim) as u64,
        )?;

        // Split QKV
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
            vec![qkv],
            vec![q, k, v],
            (batch_size * seq_len * qkv_out_dim) as u64,
        )?;

        // RoPE
        let q_rope_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_rope_shape = TensorShape::new(vec![batch_size, seq_len, kv_dim], DataType::F32);
        let q_rope = builder.alloc_tensor(q_rope_shape);
        let k_rope = builder.alloc_tensor(k_rope_shape);

        builder.add_op(
            MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
            },
            vec![q, k],
            vec![q_rope, k_rope],
            (batch_size * seq_len * (hidden + kv_dim)) as u64,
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
            vec![q_rope, k_rope, v],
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
            vec![attn_out, o_weight],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MLP layer with SwiGLU activation
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        gate_weight: TensorId,
        up_weight: TensorId,
        down_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Gate projection
        let gate_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gate = builder.alloc_tensor(gate_shape.clone());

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
            vec![input, gate_weight],
            vec![gate],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Up projection
        let up = builder.alloc_tensor(gate_shape.clone());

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
            vec![up],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // SwiGLU activation
        let swiglu_out = builder.alloc_tensor(gate_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate, up],
            vec![swiglu_out],
            (batch_size * seq_len * intermediate * 10) as u64,
        )?;

        // Down projection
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
            vec![swiglu_out, down_weight],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose RMSNorm layer
    pub fn decompose_rms_norm(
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
                eps: self.metadata.rms_norm_eps,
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
        weights: &ChatGLMLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Pre-attention norm
        let normed1 = self.decompose_rms_norm(
            builder,
            input,
            weights.input_layernorm_weight,
            batch_size,
            seq_len,
        )?;

        // Attention
        let attn_out = self.decompose_attention(
            builder,
            normed1,
            weights.qkv_weight,
            weights.o_weight,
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
        let normed2 = self.decompose_rms_norm(
            builder,
            res1,
            weights.post_attn_layernorm_weight,
            batch_size,
            seq_len,
        )?;

        // MLP
        let mlp_out = self.decompose_mlp(
            builder,
            normed2,
            weights.gate_weight,
            weights.up_weight,
            weights.down_weight,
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

    fn chatglm_6b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::ChatGLM,
            num_layers: 28,
            hidden_size: 4096,
            intermediate_size: 13696,
            num_heads: 32,
            num_kv_heads: 2, // MQA
            vocab_size: 65024,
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
    fn test_chatglm_attention_decomposition() {
        let metadata = chatglm_6b_metadata();
        let decomposer = ChatGLMDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let head_dim = hidden / metadata.num_heads;
        let kv_dim = metadata.num_kv_heads * head_dim;
        let qkv_out = hidden + 2 * kv_dim;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let qkv_shape = TensorShape::new(vec![hidden, qkv_out], DataType::F32);
        let o_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let qkv_weight = builder.alloc_tensor(qkv_shape);
        let o_weight = builder.alloc_tensor(o_shape);

        let _output = decomposer
            .decompose_attention(
                &mut builder,
                input,
                qkv_weight,
                o_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 1 GEMM (QKV) + 1 SplitMQA + 1 RoPE + 1 Attention + 1 GEMM (out) = 5 ops
        assert_eq!(builder.graph_mut().num_ops(), 5);
    }

    #[test]
    fn test_chatglm_mlp_decomposition() {
        let metadata = chatglm_6b_metadata();
        let decomposer = ChatGLMDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let gate_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let up_shape = gate_shape.clone();
        let down_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let gate_weight = builder.alloc_tensor(gate_shape);
        let up_weight = builder.alloc_tensor(up_shape);
        let down_weight = builder.alloc_tensor(down_shape);

        let _output = decomposer
            .decompose_mlp(
                &mut builder,
                input,
                gate_weight,
                up_weight,
                down_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 3 GEMMs + 1 SwiGLU = 4 ops
        assert_eq!(builder.graph_mut().num_ops(), 4);
    }
}
