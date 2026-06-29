//! Qwen-2.5 / Qwen-3 model decomposer
//!
//! Qwen-2.5 features:
//! - GQA with aggressive compression ratios (7:1, 8:1, etc.)
//! - Extended RoPE theta (1M) for long context (128K)
//! - SwiGLU activation
//! - RMSNorm
//! - Optional MoE (Qwen-2.5-MoE: 64 experts, 8 active)
//! - Tied embedding weights (language model head shares weights with embedding)
//! - No bias in any linear layers

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Qwen-2.5 decomposer
pub struct Qwen25Decomposer {
    metadata: ModelMetadata,
}

impl Qwen25Decomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose a full Qwen-2.5 transformer layer
    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen25LayerWeights,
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
            self.decompose_gqa_attention(builder, normed, weights, batch_size, seq_len)?;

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

        // MLP (MoE or dense)
        let mlp_output = if self.metadata.is_moe() {
            self.decompose_moe_mlp(builder, mlp_normed, weights, batch_size, seq_len)?
        } else {
            self.decompose_dense_mlp(builder, mlp_normed, weights, batch_size, seq_len)?
        };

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

    /// Decompose GQA attention block
    fn decompose_gqa_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen25LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;

        // Q projection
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

        // K projection (GQA: fewer KV heads)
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
            vec![input, weights.k_proj],
            vec![k_proj],
            (2 * batch_size * seq_len * hidden * kv_dim) as u64,
        )?;

        // V projection
        let v_proj = builder.alloc_tensor(k_shape);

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

        // RoPE on Q and K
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

        // GQA attention
        let attn_out = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        ));

        if num_kv_heads < num_heads {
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
            vec![attn_out, weights.o_proj],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose dense SwiGLU MLP
    fn decompose_dense_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen25LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Fused GEMM + SwiGLU when available, otherwise separate ops
        if let Some(fused_weight) = weights.gate_up_proj {
            let fused_shape =
                TensorShape::new(vec![batch_size, seq_len, intermediate * 2], DataType::F32);
            let fused_out = builder.alloc_tensor(fused_shape);

            builder.add_op(
                MicroOpType::FusedGemmSwiglu {
                    m: batch_size * seq_len,
                    n: intermediate,
                    k: hidden,
                    intermediate_size: intermediate * 2,
                },
                vec![input, fused_weight],
                vec![fused_out],
                (2 * batch_size * seq_len * hidden * intermediate) as u64,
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
                vec![fused_out, weights.down_proj],
                vec![output],
                (2 * batch_size * seq_len * intermediate * hidden) as u64,
            )?;

            Ok(output)
        } else {
            let gate_shape =
                TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);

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
    }

    /// Decompose MoE MLP (for Qwen-2.5-MoE)
    fn decompose_moe_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen25LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_experts = self.metadata.get_num_experts();
        let top_k = self.metadata.get_experts_per_token();

        let router_weight = weights.router.expect("MoE layer must have router");

        let router_shape = TensorShape::new(vec![batch_size * seq_len, num_experts], DataType::F32);
        let router_out = builder.alloc_tensor(router_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: num_experts,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, router_weight],
            vec![router_out],
            (batch_size * seq_len * hidden * num_experts) as u64,
        )?;

        let mut expert_outputs = Vec::with_capacity(num_experts);

        for (expert_id, expert_weights) in weights.experts.iter().enumerate() {
            let gate_shape =
                TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);

            let gate_proj = builder.alloc_tensor(gate_shape.clone());
            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weights.gate_proj],
                vec![gate_proj],
                0,
            )?;

            let up_proj = builder.alloc_tensor(gate_shape.clone());
            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weights.up_proj],
                vec![up_proj],
                0,
            )?;

            let swiglu_out = builder.alloc_tensor(gate_shape);
            builder.add_op(
                MicroOpType::Swiglu,
                vec![gate_proj, up_proj],
                vec![swiglu_out],
                0,
            )?;

            let expert_out_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let expert_out = builder.alloc_tensor(expert_out_shape);
            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![swiglu_out, expert_weights.down_proj],
                vec![expert_out],
                0,
            )?;

            expert_outputs.push(expert_out);
        }

        let combined_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let combined = builder.alloc_tensor(combined_shape);

        let mut combine_inputs = vec![router_out];
        combine_inputs.extend(expert_outputs);

        builder.add_op(
            MicroOpType::MoeCombine { num_experts, top_k },
            combine_inputs,
            vec![combined],
            (batch_size * seq_len * hidden * top_k) as u64,
        )?;

        Ok(combined)
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

/// Layer weights for Qwen-2.5
#[derive(Debug, Clone)]
pub struct Qwen25LayerWeights {
    pub input_norm: TensorId,
    pub post_attn_norm: TensorId,
    pub q_proj: TensorId,
    pub k_proj: TensorId,
    pub v_proj: TensorId,
    pub o_proj: TensorId,
    pub gate_proj: TensorId,
    pub up_proj: TensorId,
    pub down_proj: TensorId,
    pub gate_up_proj: Option<TensorId>,
    pub router: Option<TensorId>,
    pub experts: Vec<Qwen25ExpertWeights>,
}

/// Expert weights for Qwen-2.5-MoE
#[derive(Debug, Clone)]
pub struct Qwen25ExpertWeights {
    pub gate_proj: TensorId,
    pub up_proj: TensorId,
    pub down_proj: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_qwen25_decomposer_creation() {
        let metadata = ModelMetadata::qwen25_7b();
        let decomposer = Qwen25Decomposer::new(metadata);
        assert_eq!(
            decomposer.metadata().architecture,
            ModelArchitecture::Qwen25
        );
        assert!(decomposer.metadata().uses_gqa());
    }

    #[test]
    fn test_qwen25_moe_metadata() {
        let metadata = ModelMetadata::qwen25_moe_57b_a14b();
        assert_eq!(metadata.architecture, ModelArchitecture::Qwen25);
        assert!(metadata.is_moe());
        assert_eq!(metadata.get_num_experts(), 64);
        assert_eq!(metadata.get_experts_per_token(), 8);
    }
}
