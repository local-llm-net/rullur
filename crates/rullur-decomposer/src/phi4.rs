//! Phi-4 model decomposer
//!
//! Phi-4 features:
//! - GQA (40 Q heads, 10 KV heads)
//! - SwiGLU activation
//! - RoPE with default theta
//! - RMSNorm (pre-norm)
//! - Architecture similar to Llama-3 but with different dimensions

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Phi-4 decomposer
pub struct Phi4Decomposer {
    metadata: ModelMetadata,
}

impl Phi4Decomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Phi4LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Pre-attention RMSNorm
        let norm_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed = builder.alloc_tensor(norm_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weights.input_norm],
            vec![normed],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // GQA attention
        let attn_output =
            self.decompose_attention(builder, normed, weights, batch_size, seq_len)?;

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
        let mlp_norm_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let mlp_normed = builder.alloc_tensor(mlp_norm_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![residual1, weights.post_attn_norm],
            vec![mlp_normed],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // SwiGLU MLP
        let mlp_output =
            self.decompose_swiglu_mlp(builder, mlp_normed, weights, batch_size, seq_len)?;

        // Residual: residual1 + mlp
        let res2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual2 = builder.alloc_tensor(res2_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![residual1, mlp_output],
            vec![residual2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(residual2)
    }

    fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Phi4LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;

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
            vec![input, weights.q_proj],
            vec![q_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let kv_dim = num_kv_heads * head_dim;
        let kv_shape = TensorShape::new(vec![batch_size, seq_len, kv_dim], DataType::F32);
        let k_proj = builder.alloc_tensor(kv_shape.clone());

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
            vec![input, weights.k_proj],
            vec![k_proj],
            (2 * batch_size * seq_len * hidden * kv_dim) as u64,
        )?;

        let v_proj = builder.alloc_tensor(kv_shape);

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
            vec![input, weights.v_proj],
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
            0,
        )?;

        // GQA
        let attn_out = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        ));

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

    fn decompose_swiglu_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Phi4LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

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
            vec![input, weights.gate_proj],
            vec![gate_proj],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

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
            vec![input, weights.up_proj],
            vec![up_proj],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        let swiglu_out = builder.alloc_tensor(gate_shape);
        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate_proj, up_proj],
            vec![swiglu_out],
            0,
        )?;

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
            vec![swiglu_out, weights.down_proj],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

#[derive(Debug, Clone)]
pub struct Phi4LayerWeights {
    pub input_norm: TensorId,
    pub post_attn_norm: TensorId,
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
    fn test_phi4_decomposer_creation() {
        let metadata = ModelMetadata::phi4_14b();
        let decomposer = Phi4Decomposer::new(metadata);
        assert_eq!(decomposer.metadata().architecture, ModelArchitecture::Phi4);
        assert!(decomposer.metadata().uses_gqa());
    }
}
