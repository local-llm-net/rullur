//! Mistral model decomposer
//!
//! Mistral uses:
//! - Sliding Window Attention (4k window)
//! - Grouped Query Attention (GQA)
//! - SwiGLU activation
//! - RoPE positional embeddings
//! - RMSNorm

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Mistral decomposer
///
/// Similar to LLaMA but with sliding window attention
pub struct MistralDecomposer {
    metadata: ModelMetadata,
}

impl MistralDecomposer {
    /// Create a new Mistral decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose attention with sliding window support
    ///
    /// Mistral uses sliding window attention where each token attends to
    /// the previous window_size tokens (default 4096)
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

        // V projection: [batch, seq, hidden] @ [hidden, kv_hidden] = [batch, seq, kv_hidden]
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

        // RoPE: Apply rotary position embeddings to Q and K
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
        // Use FlashAttention with sliding window size
        let window_size = self.metadata.get_attention_window();

        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        // For sliding window attention, we use flash attention with window masking
        // The window_size parameter limits attention to previous window_size tokens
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
            // FLOPs reduced by window_size/seq_len ratio
            (4 * batch_size * num_heads * seq_len * window_size.min(seq_len) * head_dim) as u64,
        )?;

        // Output projection: [batch, seq, hidden] @ [hidden, hidden] = [batch, seq, hidden]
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

    /// Decompose MLP (same as LLaMA - SwiGLU)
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

        // Gate projection: [batch*seq, hidden] @ [hidden, intermediate] = [batch*seq, intermediate]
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
            vec![input, gate_weight],
            vec![gate_proj],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // Up projection: [batch*seq, hidden] @ [hidden, intermediate] = [batch*seq, intermediate]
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
            vec![input, up_weight],
            vec![up_proj],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // SwiGLU: gate_proj.silu() * up_proj
        let swiglu_output = builder.alloc_tensor(gate_shape.clone());

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate_proj, up_proj],
            vec![swiglu_output],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // Down projection: [batch*seq, intermediate] @ [intermediate, hidden] = [batch*seq, hidden]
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
        layer_weights: &TransformerLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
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
        let hidden = self.metadata.hidden_size;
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
            layer_weights.mlp_norm_weight,
            batch_size,
            seq_len,
        )?;

        let mlp_output = self.decompose_mlp(
            builder,
            mlp_norm_output,
            layer_weights.gate_weight,
            layer_weights.up_weight,
            layer_weights.down_weight,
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

/// Transformer layer weights (same structure as LLaMA)
#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    pub attn_norm_weight: TensorId,
    pub q_weight: TensorId,
    pub k_weight: TensorId,
    pub v_weight: TensorId,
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
    fn test_mistral_decomposer_creation() {
        let metadata = rullur_model_loader::ModelMetadata::mistral_7b();
        let decomposer = MistralDecomposer::new(metadata.clone());

        assert_eq!(decomposer.metadata.architecture, ModelArchitecture::Mistral);
        assert_eq!(decomposer.metadata.num_layers, 32);
        assert_eq!(decomposer.metadata.hidden_size, 4096);
        assert_eq!(decomposer.metadata.intermediate_size, 14336);
        assert!(decomposer.metadata.uses_sliding_window());
        assert_eq!(decomposer.metadata.get_attention_window(), 4096);
    }

    #[test]
    fn test_mistral_uses_gqa() {
        let metadata = rullur_model_loader::ModelMetadata::mistral_7b();
        let decomposer = MistralDecomposer::new(metadata.clone());

        // Mistral uses GQA with 8 KV heads
        assert!(decomposer.metadata.uses_gqa());
        assert_eq!(decomposer.metadata.num_kv_heads, 8);
        assert_eq!(decomposer.metadata.num_heads, 32);
    }
}
