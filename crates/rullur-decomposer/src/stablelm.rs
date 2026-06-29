//! StableLM model decomposer
//!
//! StableLM is Stability AI's language model series featuring:
//! - Partial rotary position embedding (like GPT-NeoX)
//! - Parallel attention/MLP in some variants
//! - SwiGLU activation
//!
//! Models: StableLM-3B, StableLM-7B, StableLM-2-1.6B, StableLM-Zephyr-3B

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single StableLM transformer layer
#[derive(Clone)]
pub struct StableLMLayerWeights {
    /// Input normalization weight
    pub attn_norm_weight: TensorId,

    /// Query projection weight
    pub q_weight: TensorId,
    /// Key projection weight
    pub k_weight: TensorId,
    /// Value projection weight
    pub v_weight: TensorId,

    /// Output projection weight
    pub o_weight: TensorId,

    /// Post-attention normalization weight
    pub mlp_norm_weight: TensorId,

    /// Gate projection weight (SwiGLU)
    pub gate_weight: TensorId,
    /// Up projection weight (SwiGLU)
    pub up_weight: TensorId,
    /// Down projection weight
    pub down_weight: TensorId,
}

/// StableLM decomposer
///
/// Uses Partial RoPE where only a fraction of head dimensions have rotary embeddings.
pub struct StableLMDecomposer {
    metadata: ModelMetadata,
    /// Fraction of head dimensions that use RoPE (typically 0.25 or 0.5)
    rotary_pct: f32,
}

impl StableLMDecomposer {
    /// Create a new StableLM decomposer
    ///
    /// `rotary_pct`: Fraction of head dimensions to apply RoPE to (e.g., 0.25 for 25%)
    pub fn new(metadata: ModelMetadata, rotary_pct: f32) -> Self {
        Self {
            metadata,
            rotary_pct,
        }
    }

    /// Create a StableLM decomposer with default 25% rotary
    pub fn with_default_rotary(metadata: ModelMetadata) -> Self {
        Self::new(metadata, 0.25)
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get rotary percentage
    pub fn rotary_pct(&self) -> f32 {
        self.rotary_pct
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
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
        let kv_hidden = num_kv_heads * head_dim;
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
        let k_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let k = builder.alloc_tensor(k_shape);
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: kv_hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, k_weight],
            vec![k],
            (2 * batch_size * seq_len * hidden * kv_hidden) as u64,
        )?;

        // V projection
        let v_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let v = builder.alloc_tensor(v_shape);
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: kv_hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, v_weight],
            vec![v],
            (2 * batch_size * seq_len * hidden * kv_hidden) as u64,
        )?;

        // Partial RoPE (only applies to first `rotary_dim` dimensions of each head)
        let q_rope_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_rope_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let q_rope = builder.alloc_tensor(q_rope_shape);
        let k_rope = builder.alloc_tensor(k_rope_shape);

        builder.add_op(
            MicroOpType::PartialRoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim,
                rotary_pct: self.rotary_pct,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
            },
            vec![q, k],
            vec![q_rope, k_rope],
            (batch_size * seq_len * (hidden + kv_hidden)) as u64,
        )?;

        // Attention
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

    /// Decompose MLP (Feed-Forward) layer with SwiGLU activation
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

        // SwiGLU MLP
        let mlp_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let mlp_out = builder.alloc_tensor(mlp_out_shape);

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
            vec![mlp_out],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(mlp_out)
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
        weights: &StableLMLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // Pre-attention norm
        let normed = self.decompose_rms_norm(
            builder,
            input,
            weights.attn_norm_weight,
            batch_size,
            seq_len,
        )?;

        // Attention with Partial RoPE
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

        // Residual connection after attention
        let hidden = self.metadata.hidden_size;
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
        let mlp_normed =
            self.decompose_rms_norm(builder, res1, weights.mlp_norm_weight, batch_size, seq_len)?;

        // MLP
        let mlp_out = self.decompose_mlp(
            builder,
            mlp_normed,
            weights.gate_weight,
            weights.up_weight,
            weights.down_weight,
            batch_size,
            seq_len,
        )?;

        // Residual connection after MLP
        let res2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let res2 = builder.alloc_tensor(res2_shape);
        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![res1, mlp_out],
            vec![res2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(res2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn stablelm_3b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::StableLM,
            num_layers: 32,
            hidden_size: 2560,
            intermediate_size: 6912,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 50304,
            max_seq_len: 4096,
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
    fn test_stablelm_attention_decomposition() {
        let metadata = stablelm_3b_metadata();
        let decomposer = StableLMDecomposer::with_default_rotary(metadata.clone());

        assert_eq!(decomposer.rotary_pct(), 0.25);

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
    fn test_stablelm_with_custom_rotary() {
        let metadata = stablelm_3b_metadata();
        let decomposer = StableLMDecomposer::new(metadata.clone(), 0.5);

        assert_eq!(decomposer.rotary_pct(), 0.5);
    }

    #[test]
    fn test_stablelm_mlp_decomposition() {
        let metadata = stablelm_3b_metadata();
        let decomposer = StableLMDecomposer::with_default_rotary(metadata.clone());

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

    #[test]
    fn test_stablelm_transformer_layer() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::StableLM,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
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

        let decomposer = StableLMDecomposer::with_default_rotary(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 16;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        // Allocate input
        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        // Allocate layer weights
        let weights = StableLMLayerWeights {
            attn_norm_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            q_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            k_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            v_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            o_weight: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            mlp_norm_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            gate_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            up_weight: builder
                .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            down_weight: builder
                .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_transformer_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Should have multiple ops
        assert!(builder.graph_mut().num_ops() > 0);
    }
}
