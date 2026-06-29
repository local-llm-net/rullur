//! Llama-4 model decomposer
//!
//! Llama-4 (Scout/Maverick) features:
//! - Mixture of Experts: 128 experts, 16 active per token
//! - Shared experts (1 always active)
//! - GQA with 8 KV heads
//! - Extended context (1M tokens) with RoPE scaling
//! - SwiGLU activation
//! - RMSNorm (pre-norm)
//! - Routed scaling factor for expert balancing

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Llama-4 decomposer
pub struct Llama4Decomposer {
    metadata: ModelMetadata,
}

impl Llama4Decomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose a full transformer layer
    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Llama4LayerWeights,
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

        // MoE FFN (all layers in Llama-4 are MoE)
        let mlp_output =
            self.decompose_moe_mlp(builder, mlp_normed, weights, batch_size, seq_len)?;

        // Residual: residual1 + mlp (with routed_scaling_factor)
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

    fn decompose_gqa_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Llama4LayerWeights,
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
            vec![input, weights.v_proj],
            vec![v_proj],
            (2 * batch_size * seq_len * hidden * kv_dim) as u64,
        )?;

        let q_rotated = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        ));
        let k_rotated = builder.alloc_tensor(TensorShape::new(
            vec![batch_size, seq_len, kv_dim],
            DataType::F32,
        ));

        builder.add_op(
            MicroOpType::Llama3RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
                scaling_factor: self.metadata.max_seq_len as f32 / 8192.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
            },
            vec![q_proj, k_proj],
            vec![q_rotated, k_rotated],
            (2 * batch_size * seq_len * hidden * head_dim / 2) as u64,
        )?;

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

    fn decompose_moe_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Llama4LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_experts = self.metadata.get_num_experts();
        let num_shared_experts = self.metadata.get_num_shared_experts();
        let top_k = self.metadata.get_experts_per_token();
        let routed_scaling = self.metadata.get_routed_scaling_factor();

        // Router
        let router_shape = TensorShape::new(vec![batch_size * seq_len, num_experts], DataType::F32);
        let router_out = builder.alloc_tensor(router_shape);

        builder.add_op(
            MicroOpType::DeepSeekMoeRouting {
                num_experts,
                num_shared_experts,
                top_k,
                capacity_factor: 1.0,
                routed_scaling_factor: routed_scaling,
            },
            vec![input, weights.router],
            vec![router_out],
            (batch_size * seq_len * hidden * num_experts) as u64,
        )?;

        // Shared experts (always active)
        let mut combined_output: Option<TensorId> = None;

        if let Some(ref shared_weights) = weights.shared_experts {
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
                vec![input, shared_weights.gate_proj],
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
                vec![input, shared_weights.up_proj],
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

            let shared_out_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let shared_output = builder.alloc_tensor(shared_out_shape);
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
                vec![swiglu_out, shared_weights.down_proj],
                vec![shared_output],
                (2 * batch_size * seq_len * intermediate * hidden) as u64,
            )?;

            combined_output = Some(shared_output);
        }

        // Routed experts
        let mut expert_outputs = Vec::with_capacity(num_experts);
        for (expert_id, expert_weight) in weights.experts.iter().enumerate() {
            let gate_shape =
                TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
            let gate_proj = builder.alloc_tensor(gate_shape.clone());

            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weight.gate_proj],
                vec![gate_proj],
                0,
            )?;

            let up_proj = builder.alloc_tensor(gate_shape.clone());
            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weight.up_proj],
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

            let expert_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let expert_out = builder.alloc_tensor(expert_shape);
            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![swiglu_out, expert_weight.down_proj],
                vec![expert_out],
                0,
            )?;

            expert_outputs.push(expert_out);
        }

        let routed_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let routed_output = builder.alloc_tensor(routed_shape);

        let mut combine_inputs = vec![router_out];
        combine_inputs.extend(expert_outputs);

        builder.add_op(
            MicroOpType::MoeCombine { num_experts, top_k },
            combine_inputs,
            vec![routed_output],
            (batch_size * seq_len * hidden * top_k) as u64,
        )?;

        if let Some(shared_output) = combined_output {
            let final_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let final_output = builder.alloc_tensor(final_shape);

            builder.add_op(
                MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                vec![shared_output, routed_output],
                vec![final_output],
                (batch_size * seq_len * hidden) as u64,
            )?;

            Ok(final_output)
        } else {
            Ok(routed_output)
        }
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

/// Llama-4 layer weights
#[derive(Debug, Clone)]
pub struct Llama4LayerWeights {
    pub input_norm: TensorId,
    pub post_attn_norm: TensorId,
    pub q_proj: TensorId,
    pub k_proj: TensorId,
    pub v_proj: TensorId,
    pub o_proj: TensorId,
    pub router: TensorId,
    pub shared_experts: Option<Llama4ExpertWeights>,
    pub experts: Vec<Llama4ExpertWeights>,
}

#[derive(Debug, Clone)]
pub struct Llama4ExpertWeights {
    pub gate_proj: TensorId,
    pub up_proj: TensorId,
    pub down_proj: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_llama4_decomposer_creation() {
        let metadata = ModelMetadata::llama4_scout();
        let decomposer = Llama4Decomposer::new(metadata);
        assert_eq!(
            decomposer.metadata().architecture,
            ModelArchitecture::Llama4
        );
        assert!(decomposer.metadata().is_moe());
        assert_eq!(decomposer.metadata().get_num_experts(), 128);
        assert_eq!(decomposer.metadata().get_experts_per_token(), 16);
    }
}
