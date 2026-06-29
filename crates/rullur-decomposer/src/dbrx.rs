//! DBRX model decomposer
//!
//! DBRX is a Mixture of Experts model from Databricks with:
//! - 16 experts, top-4 routing
//! - 40 layers, 6144 hidden, 10752 intermediate
//! - GQA with 48 heads, 8 KV heads
//! - RoPE positional embeddings
//! - SwiGLU activation

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single DBRX expert
#[derive(Clone)]
pub struct DbrxExpertWeights {
    /// Gate projection weight (w1)
    pub w1: TensorId,
    /// Up projection weight (v1)
    pub v1: TensorId,
    /// Down projection weight (w2)
    pub w2: TensorId,
}

/// Weights for a single DBRX transformer layer
#[derive(Clone)]
pub struct DbrxLayerWeights {
    /// Pre-attention normalization weight
    pub attn_norm: TensorId,
    /// Fused QKV projection weight
    pub wqkv: TensorId,
    /// Output projection weight
    pub out_proj: TensorId,
    /// Pre-MLP normalization weight
    pub mlp_norm: TensorId,
    /// Router weight
    pub router: TensorId,
    /// Expert weights
    pub experts: Vec<DbrxExpertWeights>,
}

/// DBRX decomposer for MoE models
pub struct DbrxDecomposer {
    metadata: ModelMetadata,
}

impl DbrxDecomposer {
    /// Create a new DBRX decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose attention with fused QKV and GQA
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        wqkv: TensorId,
        out_proj: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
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
            vec![input, wqkv],
            vec![qkv],
            (2 * batch_size * seq_len * hidden * qkv_out_dim) as u64,
        )?;

        // Split QKV
        let q_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_shape = TensorShape::new(vec![batch_size, seq_len, kv_dim], DataType::F32);
        let v_shape = k_shape.clone();
        let q = builder.alloc_tensor(q_shape.clone());
        let k = builder.alloc_tensor(k_shape.clone());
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
        let q_rope = builder.alloc_tensor(q_shape);
        let k_rope = builder.alloc_tensor(k_shape);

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

        // Attention with GQA
        let attn_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_out = builder.alloc_tensor(attn_out_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
                num_kv_heads: Some(num_kv_heads),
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
            vec![attn_out, out_proj],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MoE (Mixture of Experts) MLP layer
    pub fn decompose_moe_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        router: TensorId,
        experts: &[DbrxExpertWeights],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_experts = self.metadata.get_num_experts();
        let top_k = self.metadata.get_experts_per_token();

        // Router: compute expert scores
        let router_output_shape =
            TensorShape::new(vec![batch_size * seq_len, num_experts], DataType::F32);
        let router_output = builder.alloc_tensor(router_output_shape);

        builder.add_op(
            MicroOpType::MoeRouting {
                num_experts,
                top_k,
                capacity_factor: 1.25,
            },
            vec![input, router],
            vec![router_output],
            (batch_size * seq_len * hidden * num_experts) as u64,
        )?;

        // For each expert, compute FFN output conditionally
        let mut expert_outputs = Vec::with_capacity(num_experts);

        for (expert_id, expert_weight) in experts.iter().enumerate() {
            // Gate projection (w1)
            let gate_shape =
                TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
            let gate_proj = builder.alloc_tensor(gate_shape.clone());

            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weight.w1],
                vec![gate_proj],
                (batch_size * seq_len * hidden * intermediate / num_experts) as u64,
            )?;

            // Up projection (v1)
            let up_proj = builder.alloc_tensor(gate_shape.clone());

            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![input, expert_weight.v1],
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

            // Down projection (w2)
            let expert_output_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let expert_output = builder.alloc_tensor(expert_output_shape);

            builder.add_op(
                MicroOpType::ConditionalExpertCompute {
                    expert_id,
                    num_experts,
                },
                vec![swiglu_output, expert_weight.w2],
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

    /// Decompose a full transformer layer
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &DbrxLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // Pre-attention norm
        let normed1 =
            self.decompose_rms_norm(builder, input, weights.attn_norm, batch_size, seq_len)?;

        // Attention
        let attn_out = self.decompose_attention(
            builder,
            normed1,
            weights.wqkv,
            weights.out_proj,
            batch_size,
            seq_len,
        )?;

        // Residual after attention
        let res1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let res1 = builder.alloc_tensor(res1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_out],
            vec![res1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Pre-MLP norm
        let normed2 =
            self.decompose_rms_norm(builder, res1, weights.mlp_norm, batch_size, seq_len)?;

        // MoE MLP
        let mlp_out = self.decompose_moe_mlp(
            builder,
            normed2,
            weights.router,
            &weights.experts,
            batch_size,
            seq_len,
        )?;

        // Residual after MLP
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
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

    fn dbrx_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Dbrx,
            num_layers: 40,
            hidden_size: 6144,
            intermediate_size: 10752,
            num_heads: 48,
            num_kv_heads: 8,
            vocab_size: 100352,
            max_seq_len: 32768,
            rope_theta: 500000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: Some(16),
            num_experts_per_token: Some(4),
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
    fn test_dbrx_attention_decomposition() {
        let metadata = dbrx_metadata();
        let decomposer = DbrxDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let num_kv_heads = metadata.num_kv_heads;
        let head_dim = hidden / metadata.num_heads;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_out_dim = hidden + 2 * kv_dim;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let wqkv_shape = TensorShape::new(vec![hidden, qkv_out_dim], DataType::F32);
        let out_proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let wqkv = builder.alloc_tensor(wqkv_shape);
        let out_proj = builder.alloc_tensor(out_proj_shape);

        let _output = decomposer
            .decompose_attention(&mut builder, input, wqkv, out_proj, batch_size, seq_len)
            .unwrap();

        // Should have: GEMM (QKV) + Split + RoPE + FlashAttention + GEMM (out) = 5 ops
        assert_eq!(builder.graph_mut().num_ops(), 5);
    }

    #[test]
    fn test_dbrx_moe_mlp_decomposition() {
        let metadata = dbrx_metadata();
        let decomposer = DbrxDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 64;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;
        let num_experts = metadata.get_num_experts();

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let router_shape = TensorShape::new(vec![hidden, num_experts], DataType::F32);
        let w1_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let v1_shape = w1_shape.clone();
        let w2_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let router = builder.alloc_tensor(router_shape);

        let experts: Vec<DbrxExpertWeights> = (0..num_experts)
            .map(|_| DbrxExpertWeights {
                w1: builder.alloc_tensor(w1_shape.clone()),
                v1: builder.alloc_tensor(v1_shape.clone()),
                w2: builder.alloc_tensor(w2_shape.clone()),
            })
            .collect();

        let _output = decomposer
            .decompose_moe_mlp(&mut builder, input, router, &experts, batch_size, seq_len)
            .unwrap();

        // Should have: Router + (4 ops per expert * 16) + Combine = 1 + 64 + 1 = 66 ops
        assert_eq!(builder.graph_mut().num_ops(), 66);
    }
}
