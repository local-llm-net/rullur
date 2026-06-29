//! Mixtral model decomposer
//!
//! Mixtral is a Sparse Mixture of Experts (SMoE) model with:
//! - 8 experts per layer (each expert is a FFN)
//! - Top-2 routing (2 experts active per token)
//! - Sliding Window Attention (same as Mistral)
//! - Grouped Query Attention (GQA)
//! - SwiGLU activation
//! - RoPE positional embeddings
//! - RMSNorm

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Mixtral decomposer for MoE models
///
/// Similar to Mistral but with Mixture of Experts for the MLP layer
pub struct MixtralDecomposer {
    metadata: ModelMetadata,
}

impl MixtralDecomposer {
    /// Create a new Mixtral decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose attention with sliding window support (same as Mistral)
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

        // Q projection: [batch, seq, hidden] @ [hidden, hidden] = [batch, seq, hidden]
        let q_proj_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());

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
            vec![q_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // K projection: [batch, seq, hidden] @ [hidden, kv_hidden] = [batch, seq, kv_hidden]
        let kv_hidden = num_kv_heads * head_dim;
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());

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
            vec![k_proj],
            (2 * (batch_size * seq_len * hidden * kv_hidden)) as u64,
        )?;

        // V projection
        let v_proj = builder.alloc_tensor(k_proj_shape.clone());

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
            vec![v_proj],
            (2 * (batch_size * seq_len * hidden * kv_hidden)) as u64,
        )?;

        // RoPE
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape.clone());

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
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Sliding Window Attention
        let window_size = self.metadata.get_attention_window();

        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::SlidingWindowAttention {
                num_heads,
                head_dim,
                seq_len,
                window_size,
                causal: true,
                num_kv_heads: Some(num_kv_heads),
            },
            vec![q_rope, k_rope, v_proj],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * window_size.min(seq_len) * head_dim) as u64,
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
            vec![attn_output, o_weight],
            vec![output],
            (2 * (batch_size * seq_len * hidden * hidden)) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MoE (Mixture of Experts) MLP layer
    ///
    /// Structure:
    /// 1. Router computes expert scores and selects top-k experts
    /// 2. For each selected expert, compute FFN output
    /// 3. Combine expert outputs weighted by router scores
    pub fn decompose_moe_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        router_weight: TensorId,
        expert_weights: &[MoeExpertWeights],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_experts = self.metadata.get_num_experts();
        let top_k = self.metadata.get_experts_per_token();

        // Router: compute expert scores
        // [batch*seq, hidden] @ [hidden, num_experts] -> [batch*seq, num_experts]
        let router_output_shape =
            TensorShape::new(vec![batch_size * seq_len, num_experts], DataType::F32);
        let router_output = builder.alloc_tensor(router_output_shape);

        builder.add_op(
            MicroOpType::MoeRouting {
                num_experts,
                top_k,
                capacity_factor: 1.25, // Allow 25% overflow for load balancing
            },
            vec![input, router_weight],
            vec![router_output],
            (batch_size * seq_len * hidden * num_experts) as u64,
        )?;

        // For each expert, compute FFN output conditionally
        let mut expert_outputs = Vec::with_capacity(num_experts);

        for (expert_id, expert_weight) in expert_weights.iter().enumerate() {
            // Gate projection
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
                (batch_size * seq_len * hidden * intermediate / num_experts) as u64,
            )?;

            // Up projection
            let up_proj = builder.alloc_tensor(gate_shape.clone());

            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weight.up_proj],
                vec![up_proj],
                (batch_size * seq_len * hidden * intermediate / num_experts) as u64,
            )?;

            // SwiGLU
            let swiglu_output = builder.alloc_tensor(gate_shape);

            builder.add_op(
                MicroOpType::Swiglu,
                vec![gate_proj, up_proj],
                vec![swiglu_output],
                (batch_size * seq_len * intermediate / num_experts) as u64,
            )?;

            // Down projection
            let expert_output_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let expert_output = builder.alloc_tensor(expert_output_shape);

            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![swiglu_output, expert_weight.down_proj],
                vec![expert_output],
                (batch_size * seq_len * intermediate * hidden / num_experts) as u64,
            )?;

            expert_outputs.push(expert_output);
        }

        // Combine expert outputs
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        let mut combine_inputs = vec![router_output];
        combine_inputs.extend(expert_outputs);

        builder.add_op(
            MicroOpType::MoeCombine { num_experts, top_k },
            combine_inputs,
            vec![output],
            (batch_size * seq_len * hidden * top_k) as u64,
        )?;

        Ok(output)
    }

    /// Decompose RMS normalization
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
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weight],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full transformer layer with MoE
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        layer_weights: &MixtralLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Attention block with pre-normalization
        let attn_norm_output = self.decompose_rms_norm(
            builder,
            input,
            layer_weights.attn_norm_weight,
            batch_size,
            seq_len,
        )?;

        let attn_output = self.decompose_attention(
            builder,
            attn_norm_output,
            layer_weights.q_weight,
            layer_weights.k_weight,
            layer_weights.v_weight,
            layer_weights.o_weight,
            batch_size,
            seq_len,
        )?;

        // Residual connection: input + attn_output
        let residual1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual1 = builder.alloc_tensor(residual1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // 2. MoE MLP block with pre-normalization
        let mlp_norm_output = self.decompose_rms_norm(
            builder,
            residual1,
            layer_weights.mlp_norm_weight,
            batch_size,
            seq_len,
        )?;

        let mlp_output = self.decompose_moe_mlp(
            builder,
            mlp_norm_output,
            layer_weights.router_weight,
            &layer_weights.experts,
            batch_size,
            seq_len,
        )?;

        // Residual connection: residual1 + mlp_output
        let residual2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual2 = builder.alloc_tensor(residual2_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![residual1, mlp_output],
            vec![residual2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(residual2)
    }
}

/// Weights for a single MoE expert (FFN)
#[derive(Debug, Clone)]
pub struct MoeExpertWeights {
    pub gate_proj: TensorId,
    pub up_proj: TensorId,
    pub down_proj: TensorId,
}

/// Weights for a single Mixtral transformer layer
#[derive(Debug, Clone)]
pub struct MixtralLayerWeights {
    pub attn_norm_weight: TensorId,
    pub q_weight: TensorId,
    pub k_weight: TensorId,
    pub v_weight: TensorId,
    pub o_weight: TensorId,
    pub mlp_norm_weight: TensorId,
    pub router_weight: TensorId,
    pub experts: Vec<MoeExpertWeights>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_mixtral_decomposer_creation() {
        let metadata = rullur_model_loader::ModelMetadata::mixtral_8x7b();
        let decomposer = MixtralDecomposer::new(metadata.clone());

        assert_eq!(decomposer.metadata.architecture, ModelArchitecture::Mixtral);
        assert_eq!(decomposer.metadata.num_layers, 32);
        assert_eq!(decomposer.metadata.hidden_size, 4096);
        assert_eq!(decomposer.metadata.intermediate_size, 14336);
        assert!(decomposer.metadata.is_moe());
        assert_eq!(decomposer.metadata.get_num_experts(), 8);
        assert_eq!(decomposer.metadata.get_experts_per_token(), 2);
    }

    #[test]
    fn test_mixtral_uses_gqa_and_sliding_window() {
        let metadata = rullur_model_loader::ModelMetadata::mixtral_8x7b();
        let decomposer = MixtralDecomposer::new(metadata.clone());

        // Mixtral uses GQA with 8 KV heads
        assert!(decomposer.metadata.uses_gqa());
        assert_eq!(decomposer.metadata.num_kv_heads, 8);
        assert_eq!(decomposer.metadata.num_heads, 32);

        // Mixtral uses sliding window attention
        assert!(decomposer.metadata.uses_sliding_window());
        assert_eq!(decomposer.metadata.get_attention_window(), 4096);
    }

    #[test]
    fn test_mixtral_8x22b() {
        let metadata = rullur_model_loader::ModelMetadata::mixtral_8x22b();

        assert_eq!(metadata.architecture, ModelArchitecture::Mixtral);
        assert_eq!(metadata.num_layers, 56);
        assert_eq!(metadata.hidden_size, 6144);
        assert!(metadata.is_moe());
        assert_eq!(metadata.get_num_experts(), 8);
        assert_eq!(metadata.get_experts_per_token(), 2);
        // 8x22B doesn't use sliding window
        assert!(!metadata.uses_sliding_window());
    }
}
