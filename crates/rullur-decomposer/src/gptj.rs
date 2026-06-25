//! GPT-J model decomposer
//!
//! GPT-J is EleutherAI's 6B parameter model featuring:
//! - Parallel attention and MLP computation
//! - Rotary position embedding on 25% of head dimensions
//! - LayerNorm (not RMSNorm)
//! - GELU activation (not SwiGLU)
//!
//! Key difference from LLaMA: attention and MLP are computed in parallel.

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single GPT-J transformer layer
#[derive(Clone)]
pub struct GptJLayerWeights {
    /// Layer norm weight
    pub ln_1_weight: TensorId,
    /// Layer norm bias
    pub ln_1_bias: TensorId,

    /// Query projection weight
    pub q_weight: TensorId,
    /// Key projection weight
    pub k_weight: TensorId,
    /// Value projection weight
    pub v_weight: TensorId,

    /// Output projection weight
    pub o_weight: TensorId,

    /// MLP input projection weight (fc_in)
    pub fc_in_weight: TensorId,
    /// MLP output projection weight (fc_out)
    pub fc_out_weight: TensorId,
}

/// GPT-J decomposer
///
/// Uses Partial RoPE (25% of dims) and parallel attention/MLP.
pub struct GptJDecomposer {
    metadata: ModelMetadata,
    /// Fraction of head dimensions that use RoPE (typically 0.25)
    rotary_pct: f32,
}

impl GptJDecomposer {
    /// Create a new GPT-J decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self {
            metadata,
            rotary_pct: 0.25, // GPT-J uses 25% rotary
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose a single attention layer with Partial RoPE
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = hidden / num_heads;
        let rotary_dim = ((head_dim as f32) * self.rotary_pct) as usize;

        // Q projection
        let q_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q = builder.alloc_tensor(q_shape);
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
            vec![input, q_weight],
            vec![q],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // K projection
        let k_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k = builder.alloc_tensor(k_shape);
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
            vec![input, k_weight],
            vec![k],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // V projection
        let v_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let v = builder.alloc_tensor(v_shape);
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
            vec![input, v_weight],
            vec![v],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // Partial RoPE (only on first 25% of dimensions)
        let q_rope_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_rope_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q_rope = builder.alloc_tensor(q_rope_shape);
        let k_rope = builder.alloc_tensor(k_rope_shape);

        builder.add_op(
            MicroOpType::PartialRoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim,
                rotary_pct: self.rotary_pct,
                num_q_heads: num_heads,
                num_kv_heads: num_heads, // GPT-J uses MHA
                head_dim,
                start_pos: 0,
            },
            vec![q, k],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden * 2) as u64,
        )?;

        // Attention
        let attn_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_out = builder.alloc_tensor(attn_out_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
                num_kv_heads: None, // GPT-J uses MHA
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

    /// Decompose MLP layer with GELU activation
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        fc_in_weight: TensorId,
        fc_out_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // fc_in: [hidden] -> [intermediate]
        let fc_in_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc_in_out = builder.alloc_tensor(fc_in_shape);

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
            vec![input, fc_in_weight],
            vec![fc_in_out],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // GELU activation
        let gelu_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gelu_out = builder.alloc_tensor(gelu_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![fc_in_out],
            vec![gelu_out],
            (batch_size * seq_len * intermediate * 8) as u64,
        )?;

        // fc_out: [intermediate] -> [hidden]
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
            vec![gelu_out, fc_out_weight],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose LayerNorm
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

    /// Decompose a full transformer layer (parallel attention + MLP)
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &GptJLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Pre-norm (shared by attention and MLP in parallel architecture)
        let normed = self.decompose_layer_norm(
            builder,
            input,
            weights.ln_1_weight,
            weights.ln_1_bias,
            batch_size,
            seq_len,
        )?;

        // Attention (on normalized input)
        let attn_out = self.decompose_attention(
            builder,
            normed,
            weights.q_weight,
            weights.k_weight,
            weights.v_weight,
            weights.o_weight,
            batch_size,
            seq_len,
        )?;

        // MLP (on same normalized input - parallel with attention)
        let mlp_out = self.decompose_mlp(
            builder,
            normed,
            weights.fc_in_weight,
            weights.fc_out_weight,
            batch_size,
            seq_len,
        )?;

        // Combine: input + attention_output + mlp_output
        let combined_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_plus_mlp = builder.alloc_tensor(combined_shape.clone());

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![attn_out, mlp_out],
            vec![attn_plus_mlp],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Add residual
        let output = builder.alloc_tensor(combined_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![input, attn_plus_mlp],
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

    fn gptj_6b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::GptJ,
            num_layers: 28,
            hidden_size: 4096,
            intermediate_size: 16384, // 4x hidden
            num_heads: 16,
            num_kv_heads: 16, // MHA
            vocab_size: 50400,
            max_seq_len: 2048,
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
    fn test_gptj_attention_decomposition() {
        let metadata = gptj_6b_metadata();
        let decomposer = GptJDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let q_weight = builder.alloc_tensor(weight_shape.clone());
        let k_weight = builder.alloc_tensor(weight_shape.clone());
        let v_weight = builder.alloc_tensor(weight_shape.clone());
        let o_weight = builder.alloc_tensor(weight_shape);

        let _output = decomposer
            .decompose_attention(
                &mut builder,
                input,
                q_weight,
                k_weight,
                v_weight,
                o_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 4 GEMMs + 1 PartialRoPE + 1 FlashAttention = 6 ops
        assert_eq!(builder.graph_mut().num_ops(), 6);
    }

    #[test]
    fn test_gptj_mlp_decomposition() {
        let metadata = gptj_6b_metadata();
        let decomposer = GptJDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let fc_in_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let fc_out_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let fc_in_weight = builder.alloc_tensor(fc_in_shape);
        let fc_out_weight = builder.alloc_tensor(fc_out_shape);

        let _output = decomposer
            .decompose_mlp(
                &mut builder,
                input,
                fc_in_weight,
                fc_out_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 2 GEMMs + 1 GELU = 3 ops
        assert_eq!(builder.graph_mut().num_ops(), 3);
    }

    #[test]
    fn test_gptj_transformer_layer() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::GptJ,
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

        let decomposer = GptJDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 16;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        // Allocate input
        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        // Allocate layer weights
        let weights = GptJLayerWeights {
            ln_1_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            ln_1_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            q_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            k_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            v_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            o_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            fc_in_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            fc_out_weight: builder
                .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_transformer_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // LayerNorm + Attention(6) + MLP(3) + 2 ElementwiseAdd = 12 ops
        assert_eq!(builder.graph_mut().num_ops(), 12);
    }
}
