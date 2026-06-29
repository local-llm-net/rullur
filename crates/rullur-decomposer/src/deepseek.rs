//! DeepSeek model decomposer
//!
//! DeepSeek-V2/V3 uses a unique architecture with:
//! - Multi-head Latent Attention (MLA): Compresses KV cache into low-dimensional latent space
//! - Fine-grained Mixture of Experts (MoE): Many experts (64-256) with shared experts
//!
//! MLA Architecture:
//! - Query: hidden -> q_a_proj (down) -> q_b_proj (up) -> queries
//! - KV: hidden -> kv_a_proj (compress) -> kv_b_proj (decompress) -> keys, values
//! - Only the compressed latent representation needs to be cached
//!
//! MoE Architecture:
//! - Shared experts are always active and their output is added to routed output
//! - Routed experts use top-k routing (typically k=6-8 from 64-256 experts)
//! - First layer(s) may be dense (non-MoE)

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// DeepSeek decomposer for MLA + MoE models
pub struct DeepSeekDecomposer {
    metadata: ModelMetadata,
}

impl DeepSeekDecomposer {
    /// Create a new DeepSeek decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose Multi-head Latent Attention (MLA)
    ///
    /// MLA compresses the KV cache into a low-dimensional latent space:
    /// 1. Query path: x -> q_a_proj (down) -> q_b_proj (up) -> Q
    /// 2. KV path: x -> kv_a_proj (compress) -> kv_b_proj (decompress) -> K, V
    /// 3. Attention: softmax(Q @ K^T / sqrt(d)) @ V
    /// 4. Output: attn_output @ o_proj
    pub fn decompose_mla_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &DeepSeekLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = self.metadata.head_dim();
        let kv_lora_rank = self.metadata.get_kv_lora_rank();
        let q_lora_rank = self.metadata.get_q_lora_rank();
        let rope_head_dim = self.metadata.get_rope_head_dim();

        // Query path: down-projection then up-projection
        // q_a_proj: [batch, seq, hidden] @ [hidden, q_lora_rank] -> [batch, seq, q_lora_rank]
        let q_latent_shape =
            TensorShape::new(vec![batch_size, seq_len, q_lora_rank], DataType::F32);
        let q_latent = builder.alloc_tensor(q_latent_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: q_lora_rank,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.q_a_proj],
            vec![q_latent],
            (2 * batch_size * seq_len * hidden * q_lora_rank) as u64,
        )?;

        // q_b_proj: [batch, seq, q_lora_rank] @ [q_lora_rank, num_heads * head_dim] -> [batch, seq, num_heads * head_dim]
        let q_proj_shape = TensorShape::new(
            vec![batch_size, seq_len, num_heads * head_dim],
            DataType::F32,
        );
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: num_heads * head_dim,
                k: q_lora_rank,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![q_latent, weights.q_b_proj],
            vec![q_proj],
            (2 * batch_size * seq_len * q_lora_rank * num_heads * head_dim) as u64,
        )?;

        // KV path: compress then decompress
        // kv_a_proj: [batch, seq, hidden] @ [hidden, kv_lora_rank + rope_head_dim] -> [batch, seq, kv_lora_rank + rope_head_dim]
        // The extra rope_head_dim is for the decoupled RoPE
        let kv_compressed_dim = kv_lora_rank + rope_head_dim;
        let kv_compressed_shape =
            TensorShape::new(vec![batch_size, seq_len, kv_compressed_dim], DataType::F32);
        let kv_compressed = builder.alloc_tensor(kv_compressed_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: kv_compressed_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.kv_a_proj],
            vec![kv_compressed],
            (2 * batch_size * seq_len * hidden * kv_compressed_dim) as u64,
        )?;

        // kv_b_proj: [batch, seq, kv_lora_rank] @ [kv_lora_rank, num_heads * (head_dim - rope_head_dim) * 2] -> K, V
        let kv_nope_dim = head_dim - rope_head_dim;
        let kv_decompressed_dim = num_heads * kv_nope_dim * 2; // K and V without RoPE dims
        let kv_decompressed_shape = TensorShape::new(
            vec![batch_size, seq_len, kv_decompressed_dim],
            DataType::F32,
        );
        let kv_decompressed = builder.alloc_tensor(kv_decompressed_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: kv_decompressed_dim,
                k: kv_lora_rank,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![kv_compressed, weights.kv_b_proj],
            vec![kv_decompressed],
            (2 * batch_size * seq_len * kv_lora_rank * kv_decompressed_dim) as u64,
        )?;

        // Apply MLA attention operation
        let attn_output_shape = TensorShape::new(
            vec![batch_size, seq_len, num_heads * head_dim],
            DataType::F32,
        );
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::MLA {
                num_heads,
                head_dim,
                kv_compression_dim: kv_lora_rank,
                rope_head_dim,
                seq_len,
                causal: true,
            },
            vec![q_proj, kv_compressed, kv_decompressed],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection: [batch, seq, num_heads * head_dim] @ [num_heads * head_dim, hidden] -> [batch, seq, hidden]
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: hidden,
                k: num_heads * head_dim,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, weights.o_proj],
            vec![output],
            (2 * batch_size * seq_len * num_heads * head_dim * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose fine-grained MoE MLP layer
    ///
    /// DeepSeek MoE structure:
    /// 1. Router computes expert scores and selects top-k experts
    /// 2. Shared experts are always computed and added to output
    /// 3. Routed expert outputs are combined with router weights
    pub fn decompose_deepseek_moe(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &DeepSeekLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_experts = self.metadata.get_num_experts();
        let num_shared_experts = self.metadata.get_num_shared_experts();
        let top_k = self.metadata.get_experts_per_token();
        let routed_scaling_factor = self.metadata.get_routed_scaling_factor();

        // Router: compute expert selection
        let router_weight = weights.router.expect("MoE layer must have router weight");
        let router_output_shape =
            TensorShape::new(vec![batch_size * seq_len, num_experts], DataType::F32);
        let router_output = builder.alloc_tensor(router_output_shape);

        builder.add_op(
            MicroOpType::DeepSeekMoeRouting {
                num_experts,
                num_shared_experts,
                top_k,
                capacity_factor: 1.0, // DeepSeek doesn't use capacity-based routing
                routed_scaling_factor,
            },
            vec![input, router_weight],
            vec![router_output],
            (batch_size * seq_len * hidden * num_experts) as u64,
        )?;

        // Compute shared expert output (always active)
        let mut combined_output: Option<TensorId> = None;

        if let Some(ref shared_weights) = weights.shared_experts {
            // Gate projection for shared experts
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

            // Up projection for shared experts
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

            // SwiGLU activation
            let swiglu_output = builder.alloc_tensor(gate_shape);

            builder.add_op(
                MicroOpType::Swiglu,
                vec![gate_proj, up_proj],
                vec![swiglu_output],
                (batch_size * seq_len * intermediate) as u64,
            )?;

            // Down projection for shared experts
            let shared_output_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let shared_output = builder.alloc_tensor(shared_output_shape);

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
                vec![swiglu_output, shared_weights.down_proj],
                vec![shared_output],
                (2 * batch_size * seq_len * intermediate * hidden) as u64,
            )?;

            combined_output = Some(shared_output);
        }

        // Compute routed expert outputs
        let mut expert_outputs = Vec::with_capacity(num_experts);

        for (expert_id, expert_weight) in weights.experts.iter().enumerate() {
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

        // Combine routed expert outputs
        let routed_output_shape =
            TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let routed_output = builder.alloc_tensor(routed_output_shape);

        let mut combine_inputs = vec![router_output];
        combine_inputs.extend(expert_outputs);

        builder.add_op(
            MicroOpType::MoeCombine { num_experts, top_k },
            combine_inputs,
            vec![routed_output],
            (batch_size * seq_len * hidden * top_k) as u64,
        )?;

        // Add shared and routed outputs
        let final_output = if let Some(shared_output) = combined_output {
            let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let final_output = builder.alloc_tensor(output_shape);

            builder.add_op(
                MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                vec![shared_output, routed_output],
                vec![final_output],
                (batch_size * seq_len * hidden) as u64,
            )?;

            final_output
        } else {
            routed_output
        };

        Ok(final_output)
    }

    /// Decompose dense MLP layer (for non-MoE layers)
    pub fn decompose_dense_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &DeepSeekLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        let gate_proj = weights
            .dense_gate_proj
            .expect("Dense layer must have gate_proj");
        let up_proj = weights
            .dense_up_proj
            .expect("Dense layer must have up_proj");
        let down_proj = weights
            .dense_down_proj
            .expect("Dense layer must have down_proj");

        // Gate projection
        let gate_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gate_output = builder.alloc_tensor(gate_shape.clone());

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
            vec![input, gate_proj],
            vec![gate_output],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Up projection
        let up_output = builder.alloc_tensor(gate_shape.clone());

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
            vec![input, up_proj],
            vec![up_output],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // SwiGLU activation
        let swiglu_output = builder.alloc_tensor(gate_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate_output, up_output],
            vec![swiglu_output],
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
            vec![swiglu_output, down_proj],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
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
        layer_weights: &DeepSeekLayerWeights,
        layer_idx: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let is_moe = self.metadata.is_moe_layer(layer_idx);

        // 1. Attention block with pre-normalization
        let attn_norm_output =
            self.decompose_rms_norm(builder, input, layer_weights.attn_norm, batch_size, seq_len)?;

        let attn_output = self.decompose_mla_attention(
            builder,
            attn_norm_output,
            layer_weights,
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

        // 2. MLP block with pre-normalization
        let mlp_norm_output = self.decompose_rms_norm(
            builder,
            residual1,
            layer_weights.mlp_norm,
            batch_size,
            seq_len,
        )?;

        let mlp_output = if is_moe {
            self.decompose_deepseek_moe(
                builder,
                mlp_norm_output,
                layer_weights,
                batch_size,
                seq_len,
            )?
        } else {
            self.decompose_dense_mlp(builder, mlp_norm_output, layer_weights, batch_size, seq_len)?
        };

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

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

/// Weights for a single expert
#[derive(Debug, Clone)]
pub struct DeepSeekExpertWeights {
    pub gate_proj: TensorId,
    pub up_proj: TensorId,
    pub down_proj: TensorId,
}

/// Weights for a single DeepSeek transformer layer
#[derive(Debug, Clone)]
pub struct DeepSeekLayerWeights {
    // Normalization weights
    pub attn_norm: TensorId,
    pub mlp_norm: TensorId,

    // MLA attention weights
    pub q_a_proj: TensorId,  // Query down-projection
    pub q_b_proj: TensorId,  // Query up-projection
    pub kv_a_proj: TensorId, // KV compression
    pub kv_b_proj: TensorId, // KV decompression
    pub o_proj: TensorId,    // Output projection

    // MoE weights (for MoE layers)
    pub router: Option<TensorId>,
    pub shared_experts: Option<DeepSeekExpertWeights>,
    pub experts: Vec<DeepSeekExpertWeights>,

    // Dense MLP weights (for non-MoE layers)
    pub dense_gate_proj: Option<TensorId>,
    pub dense_up_proj: Option<TensorId>,
    pub dense_down_proj: Option<TensorId>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_deepseek_decomposer_creation() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v2_lite();
        let decomposer = DeepSeekDecomposer::new(metadata.clone());

        assert_eq!(
            decomposer.metadata.architecture,
            ModelArchitecture::DeepSeekV2
        );
        assert_eq!(decomposer.metadata.num_layers, 27);
        assert!(decomposer.metadata.uses_mla());
        assert!(decomposer.metadata.is_moe());
    }

    #[test]
    fn test_deepseek_v3_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v3();

        assert_eq!(metadata.architecture, ModelArchitecture::DeepSeekV3);
        assert_eq!(metadata.num_layers, 61);
        assert_eq!(metadata.get_num_experts(), 256);
        assert_eq!(metadata.get_num_shared_experts(), 1);
        assert_eq!(metadata.get_experts_per_token(), 8);
        assert_eq!(metadata.get_kv_lora_rank(), 512);
    }

    #[test]
    fn test_moe_layer_detection() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v2_lite();

        // Layer 0 should be dense, layer 1+ should be MoE
        assert!(!metadata.is_moe_layer(0));
        assert!(metadata.is_moe_layer(1));
        assert!(metadata.is_moe_layer(26));
    }
}
