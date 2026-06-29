//! Gemma-2 model decomposer
//!
//! Gemma-2 features:
//! - Alternating attention: sliding window + global attention per layer
//! - GQA (more KV heads than Gemma-1's MQA)
//! - GeGLU activation (GELU-gated)
//! - Post-norm (not pre-norm like most models)
//! - RMSNorm
//! - Logit soft-capping (logits capped before softmax)
//! - Knowledge distillation from larger model

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Gemma-2 decomposer
pub struct Gemma2Decomposer {
    metadata: ModelMetadata,
}

impl Gemma2Decomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Check if a layer uses sliding window attention
    /// Gemma-2 alternates: odd layers = sliding, even layers = global
    fn uses_sliding_window(&self, layer_idx: usize) -> bool {
        layer_idx % 2 == 1
    }

    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Gemma2LayerWeights,
        layer_idx: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Post-norm architecture (unlike Gemma-1 which uses pre-norm):
        // 1. Attention -> Residual -> Post-Attention-Norm
        // 2. FFN -> Residual -> Post-FFN-Norm

        // Attention block
        let attn_output =
            self.decompose_attention(builder, input, weights, layer_idx, batch_size, seq_len)?;

        // Residual: input + attention
        let res1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual1 = builder.alloc_tensor(res1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Post-attention RMSNorm
        let post_attn_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let post_attn_normed = builder.alloc_tensor(post_attn_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![residual1, weights.post_attn_norm],
            vec![post_attn_normed],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // GeGLU MLP
        let mlp_output =
            self.decompose_geglu_mlp(builder, post_attn_normed, weights, batch_size, seq_len)?;

        // Residual: residual1 + mlp
        let res2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual2 = builder.alloc_tensor(res2_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![residual1, mlp_output],
            vec![residual2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Post-FFN RMSNorm
        let post_ffn_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let post_ffn_normed = builder.alloc_tensor(post_ffn_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![residual2, weights.post_ffn_norm],
            vec![post_ffn_normed],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(post_ffn_normed)
    }

    fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Gemma2LayerWeights,
        layer_idx: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
        let use_sliding = self.uses_sliding_window(layer_idx);

        // Pre-attention norm (Gemma-2 has norm before AND after attention)
        let norm_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed = builder.alloc_tensor(norm_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weights.pre_attn_norm],
            vec![normed],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Q, K, V projections
        let q_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q_proj = builder.alloc_tensor(q_shape);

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
            vec![normed, weights.q_proj],
            vec![q_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let kv_dim = num_kv_heads * head_dim;
        let k_shape = TensorShape::new(vec![batch_size, seq_len, kv_dim], DataType::F32);
        let k_proj = builder.alloc_tensor(k_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: kv_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![normed, weights.k_proj],
            vec![k_proj],
            (2 * batch_size * seq_len * hidden * kv_dim) as u64,
        )?;

        let v_proj = builder.alloc_tensor(k_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: kv_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![normed, weights.v_proj],
            vec![v_proj],
            (2 * batch_size * seq_len * hidden * kv_dim) as u64,
        )?;

        // RoPE
        let q_rotated = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        ));
        let k_rotated = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, kv_dim],
            DataType::F32,
        ));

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
            vec![q_proj, k_proj],
            vec![q_rotated, k_rotated],
            (2 * batch_size * seq_len * hidden * head_dim / 2) as u64,
        )?;

        // Select attention type based on layer
        let attn_out = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        ));

        if use_sliding {
            let window_size = self.metadata.sliding_window.unwrap_or(4096);
            builder.add_op(
                MicroOpType::SlidingWindowAttention {
                    num_heads,
                    head_dim,
                    seq_len,
                    window_size,
                    causal: true,
                    num_kv_heads: Some(num_kv_heads),
                },
                vec![q_rotated, k_rotated, v_proj],
                vec![attn_out],
                (4 * batch_size * num_heads * seq_len * window_size * head_dim) as u64,
            )?;
        } else if num_kv_heads < num_heads {
            builder.add_op(
                MicroOpType::GQA {
                    num_q_heads: num_heads,
                    num_kv_heads,
                    head_dim,
                    seq_len,
                    causal: true,
                },
                vec![q_rotated, k_rotated, v_proj],
                vec![attn_out],
                (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
            )?;
        } else {
            builder.add_op(
                MicroOpType::FlashAttention {
                    num_heads,
                    head_dim,
                    seq_len,
                    causal: true,
                    num_kv_heads: Some(num_kv_heads),
                },
                vec![q_rotated, k_rotated, v_proj],
                vec![attn_out],
                (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
            )?;
        }

        // Output projection
        let output = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        ));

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
            vec![attn_out, weights.o_proj],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    fn decompose_geglu_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Gemma2LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Pre-FFN norm
        let norm_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed = builder.alloc_tensor(norm_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weights.pre_ffn_norm],
            vec![normed],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Gate projection
        let gate_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gate_proj = builder.alloc_tensor(gate_shape.clone());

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
            vec![normed, weights.gate_proj],
            vec![gate_proj],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Up projection
        let up_proj = builder.alloc_tensor(gate_shape.clone());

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
            vec![normed, weights.up_proj],
            vec![up_proj],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // GeGLU: GELU(gate) * up
        let geglu_out = builder.alloc_tensor(gate_shape);

        builder.add_op(
            MicroOpType::Geglu,
            vec![gate_proj, up_proj],
            vec![geglu_out],
            (batch_size * seq_len * intermediate) as u64,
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
            vec![geglu_out, weights.down_proj],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

/// Layer weights for Gemma-2
#[derive(Debug, Clone)]
pub struct Gemma2LayerWeights {
    pub pre_attn_norm: TensorId,
    pub post_attn_norm: TensorId,
    pub pre_ffn_norm: TensorId,
    pub post_ffn_norm: TensorId,
    pub q_proj: TensorId,
    pub k_proj: TensorId,
    pub v_proj: TensorId,
    pub o_proj: TensorId,
    pub gate_proj: TensorId,
    pub up_proj: TensorId,
    pub down_proj: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_gemma2_decomposer_creation() {
        let metadata = ModelMetadata::gemma2_9b();
        let decomposer = Gemma2Decomposer::new(metadata);
        assert_eq!(
            decomposer.metadata().architecture,
            ModelArchitecture::Gemma2
        );
        assert!(decomposer.metadata().uses_gqa());
    }

    #[test]
    fn test_sliding_window_alternation() {
        let metadata = ModelMetadata::gemma2_9b();
        let decomposer = Gemma2Decomposer::new(metadata);
        assert!(!decomposer.uses_sliding_window(0));
        assert!(decomposer.uses_sliding_window(1));
        assert!(!decomposer.uses_sliding_window(2));
        assert!(decomposer.uses_sliding_window(3));
    }
}
