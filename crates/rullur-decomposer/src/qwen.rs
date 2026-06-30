//! Qwen model decomposer
//!
//! Qwen uses:
//! - SwiGLU activation (same as LLaMA/Mistral)
//! - GQA with various ratios (7:1, 8:1, etc.)
//! - Extended RoPE theta (1M instead of 10K)
//! - Optional attention biases
//! - RMSNorm

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Qwen decomposer
///
/// Similar to LLaMA but with extended RoPE theta and optional attention biases
pub struct QwenDecomposer {
    metadata: ModelMetadata,
}

impl QwenDecomposer {
    /// Create a new Qwen decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose attention layer with GQA and optional biases
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        q_bias: Option<TensorId>,
        k_bias: Option<TensorId>,
        v_bias: Option<TensorId>,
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
                trans_b: true,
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

        // Q bias (broadcast add). Qwen2/Qwen2.5 ship q/k/v bias; Qwen3 does
        // not (the `Option` is None → skip, preserving the no-bias path). The
        // BiasAdd op + CUDA native arm exist (`micro_op.rs` / `lib.rs:2995`).
        let q_in = if let Some(q_bias) = q_bias {
            let q_biased = builder.alloc_tensor(q_proj_shape.clone());
            builder.add_op(
                MicroOpType::BiasAdd { size: hidden },
                vec![q_proj, q_bias],
                vec![q_biased],
                (batch_size * seq_len * hidden) as u64,
            )?;
            q_biased
        } else {
            q_proj
        };

        // K projection (GQA: num_kv_heads KV heads)
        let kv_hidden = num_kv_heads * head_dim;
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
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

        let k_in = if let Some(k_bias) = k_bias {
            let k_biased = builder.alloc_tensor(k_proj_shape.clone());
            builder.add_op(
                MicroOpType::BiasAdd { size: kv_hidden },
                vec![k_proj, k_bias],
                vec![k_biased],
                (batch_size * seq_len * kv_hidden) as u64,
            )?;
            k_biased
        } else {
            k_proj
        };

        // V projection
        let v_proj = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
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

        let v_in = if let Some(v_bias) = v_bias {
            let v_biased = builder.alloc_tensor(k_proj_shape.clone());
            builder.add_op(
                MicroOpType::BiasAdd { size: kv_hidden },
                vec![v_proj, v_bias],
                vec![v_biased],
                (batch_size * seq_len * kv_hidden) as u64,
            )?;
            v_biased
        } else {
            v_proj
        };

        // RoPE + Flash Attention, or fused RoPE+FlashAttention (D041).
        // When RULLUR_FUSED_ATTN=1, emit one FusedRopeFlashAttention op instead
        // of separate RoPE + FlashAttention (saves 2 RoPE launches + 1 attn
        // launch → 1 fused launch per layer). Default off — the verified path
        // stays the separate RoPE + FlashAttention.
        let fused_attn = std::env::var("RULLUR_FUSED_ATTN").is_ok();

        if fused_attn {
            let attn_output_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let attn_output = builder.alloc_tensor(attn_output_shape);

            builder.add_op(
                MicroOpType::FusedRopeFlashAttention {
                    theta: self.metadata.rope_theta,
                    max_seq_len: self.metadata.max_seq_len,
                    num_q_heads: num_heads,
                    num_kv_heads,
                    head_dim,
                    seq_len,
                    causal: true,
                    start_pos: 0,
                },
                vec![q_in, k_in, v_in],
                vec![attn_output],
                (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
            )?;

            // Output projection
            let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let output = builder.alloc_tensor(output_shape);

            builder.add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: true,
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

            return Ok(output);
        }

        // RoPE with extended theta (metadata.rope_theta = 1M for Qwen)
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
            vec![q_in, k_in],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Flash Attention (handles GQA internally)
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
                num_kv_heads: Some(num_kv_heads),
            },
            vec![q_rope, k_rope, v_in],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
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

    /// Decompose MLP layer with SwiGLU activation (same as LLaMA)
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
                trans_b: true,
                m: batch_size * seq_len,
                n: intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, gate_weight],
            vec![gate],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // Up projection
        let up = builder.alloc_tensor(gate_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, up_weight],
            vec![up],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // SwiGLU: silu(gate) * up
        let swiglu_output = builder.alloc_tensor(gate_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate, up],
            vec![swiglu_output],
            (batch_size * seq_len * intermediate * 10) as u64,
        )?;

        // Down projection
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: intermediate,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![swiglu_output, down_weight],
            vec![output],
            (2 * (batch_size * seq_len * intermediate * hidden)) as u64,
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
        layer_weights: &QwenLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Pre-attention norm
        let attn_norm_output = self.decompose_rms_norm(
            builder,
            input,
            layer_weights.attn_norm_weight,
            batch_size,
            seq_len,
        )?;

        // 2. Attention with optional biases
        let attn_output = self.decompose_attention(
            builder,
            attn_norm_output,
            layer_weights.q_weight,
            layer_weights.k_weight,
            layer_weights.v_weight,
            layer_weights.o_weight,
            layer_weights.q_bias,
            layer_weights.k_bias,
            layer_weights.v_bias,
            batch_size,
            seq_len,
        )?;

        // 3. Residual connection
        let residual1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual1 = builder.alloc_tensor(residual1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // 4. Pre-MLP norm
        let mlp_norm_output = self.decompose_rms_norm(
            builder,
            residual1,
            layer_weights.mlp_norm_weight,
            batch_size,
            seq_len,
        )?;

        // 5. MLP with SwiGLU
        let mlp_output = self.decompose_mlp(
            builder,
            mlp_norm_output,
            layer_weights.gate_weight,
            layer_weights.up_weight,
            layer_weights.down_weight,
            batch_size,
            seq_len,
        )?;

        // 6. Residual connection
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

/// Weights for a single Qwen transformer layer
#[derive(Debug, Clone)]
pub struct QwenLayerWeights {
    pub attn_norm_weight: TensorId,
    pub q_weight: TensorId,
    pub q_bias: Option<TensorId>,
    pub k_weight: TensorId,
    pub k_bias: Option<TensorId>,
    pub v_weight: TensorId,
    pub v_bias: Option<TensorId>,
    pub o_weight: TensorId,
    pub mlp_norm_weight: TensorId,
    pub gate_weight: TensorId,
    pub up_weight: TensorId,
    pub down_weight: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_qwen_decomposer_creation() {
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();
        let decomposer = QwenDecomposer::new(metadata.clone());

        assert_eq!(decomposer.metadata.architecture, ModelArchitecture::Qwen);
        assert_eq!(decomposer.metadata.num_layers, 24);
        assert_eq!(decomposer.metadata.hidden_size, 896);
        assert_eq!(decomposer.metadata.intermediate_size, 4864);
    }

    #[test]
    fn test_qwen_gqa() {
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();
        let decomposer = QwenDecomposer::new(metadata.clone());

        // Qwen2.5-0.5B uses GQA with 7:1 ratio
        assert_eq!(decomposer.metadata.num_heads, 14);
        assert_eq!(decomposer.metadata.num_kv_heads, 2);
        assert!(decomposer.metadata.uses_gqa());
    }

    #[test]
    fn test_qwen_extended_rope() {
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();

        // Qwen uses theta=1M instead of 10K
        assert_eq!(metadata.rope_theta, 1000000.0);
    }
}
