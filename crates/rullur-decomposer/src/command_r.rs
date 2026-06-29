//! Command-R model decomposer
//!
//! Command-R/Command-R+ uses a LLaMA-like architecture with:
//! - Sliding window attention interleaved with global attention
//!   (every Nth layer uses full attention, others use sliding window)
//! - Standard RoPE positional encoding
//! - GQA (Grouped Query Attention)
//! - SwiGLU activation
//! - Pre-normalization (RMSNorm)

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Command-R decomposer
pub struct CommandRDecomposer {
    metadata: ModelMetadata,
    /// Global attention pattern: every Nth layer uses global attention
    global_attention_interval: usize,
}

impl CommandRDecomposer {
    /// Create a new Command-R decomposer
    ///
    /// # Arguments
    /// * `metadata` - Model metadata
    /// * `global_attention_interval` - Every Nth layer uses global attention (default: 4)
    pub fn new(metadata: ModelMetadata, global_attention_interval: usize) -> Self {
        Self {
            metadata,
            global_attention_interval,
        }
    }

    /// Create decomposer with default global attention interval (4)
    pub fn with_defaults(metadata: ModelMetadata) -> Self {
        Self::new(metadata, 4)
    }

    /// Check if a layer uses global attention
    fn is_global_attention(&self, layer_idx: usize) -> bool {
        (layer_idx + 1).is_multiple_of(self.global_attention_interval)
    }

    /// Decompose attention with dynamic window (sliding or global)
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        layer_idx: usize,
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
            (2 * batch_size * seq_len * hidden * kv_hidden) as u64,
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
            (2 * batch_size * seq_len * hidden * kv_hidden) as u64,
        )?;

        // RoPE
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape);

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

        // Attention (sliding window or global based on layer)
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        if self.is_global_attention(layer_idx) {
            // Global attention - use FlashAttention with causal mask
            builder.add_op(
                MicroOpType::FlashAttention {
                    num_heads,
                    head_dim,
                    seq_len,
                    causal: true,
                    num_kv_heads: Some(num_kv_heads),
                },
                vec![q_rope, k_rope, v_proj],
                vec![attn_output],
                (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
            )?;
        } else {
            // Sliding window attention
            let window_size = self.metadata.get_attention_window();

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
            vec![attn_output, o_weight],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose SwiGLU MLP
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
            vec![input, up_weight],
            vec![up_proj],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // SwiGLU activation: SiLU(gate) * up
        let swiglu_output = builder.alloc_tensor(gate_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate_proj, up_proj],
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
            vec![swiglu_output, down_weight],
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
        layer_weights: &CommandRLayerWeights,
        layer_idx: usize,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Attention block with pre-normalization
        let attn_norm_output =
            self.decompose_rms_norm(builder, input, layer_weights.attn_norm, batch_size, seq_len)?;

        let attn_output = self.decompose_attention(
            builder,
            attn_norm_output,
            layer_weights.q_weight,
            layer_weights.k_weight,
            layer_weights.v_weight,
            layer_weights.o_weight,
            layer_idx,
            batch_size,
            seq_len,
        )?;

        // Residual connection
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

        let mlp_output = self.decompose_mlp(
            builder,
            mlp_norm_output,
            layer_weights.gate_weight,
            layer_weights.up_weight,
            layer_weights.down_weight,
            batch_size,
            seq_len,
        )?;

        // Residual connection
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

    /// Get global attention interval
    pub fn global_attention_interval(&self) -> usize {
        self.global_attention_interval
    }
}

/// Weights for a single Command-R layer
#[derive(Debug, Clone)]
pub struct CommandRLayerWeights {
    // Normalization weights
    pub attn_norm: TensorId,
    pub mlp_norm: TensorId,

    // Attention weights
    pub q_weight: TensorId,
    pub k_weight: TensorId,
    pub v_weight: TensorId,
    pub o_weight: TensorId,

    // MLP weights
    pub gate_weight: TensorId,
    pub up_weight: TensorId,
    pub down_weight: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_command_r_decomposer_creation() {
        let metadata = rullur_model_loader::ModelMetadata::command_r();
        let decomposer = CommandRDecomposer::with_defaults(metadata.clone());

        assert_eq!(
            decomposer.metadata.architecture,
            ModelArchitecture::CommandR
        );
        assert_eq!(decomposer.metadata.num_layers, 40);
        assert_eq!(decomposer.global_attention_interval(), 4);
    }

    #[test]
    fn test_global_attention_pattern() {
        let metadata = rullur_model_loader::ModelMetadata::command_r();
        let decomposer = CommandRDecomposer::new(metadata, 4);

        // Layers 3, 7, 11, 15, ... use global attention (0-indexed)
        assert!(!decomposer.is_global_attention(0));
        assert!(!decomposer.is_global_attention(1));
        assert!(!decomposer.is_global_attention(2));
        assert!(decomposer.is_global_attention(3)); // 4th layer
        assert!(decomposer.is_global_attention(7)); // 8th layer
        assert!(decomposer.is_global_attention(11)); // 12th layer
    }

    #[test]
    fn test_command_r_plus() {
        let metadata = rullur_model_loader::ModelMetadata::command_r_plus();

        assert_eq!(metadata.architecture, ModelArchitecture::CommandR);
        assert_eq!(metadata.num_layers, 64);
        assert_eq!(metadata.hidden_size, 12288);
        assert!(metadata.uses_gqa());
        assert_eq!(metadata.num_kv_heads, 8);
    }
}
