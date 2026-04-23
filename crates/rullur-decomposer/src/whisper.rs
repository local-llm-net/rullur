//! Whisper model decomposer (stub)
//!
//! Whisper is an encoder-decoder audio model.
//! This stub implements a simplified decoder-only text generation path
//! with encoder weights reserved for future full encoder-decoder support.

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Whisper decomposer
pub struct WhisperDecomposer {
    metadata: ModelMetadata,
}

impl WhisperDecomposer {
    /// Create a new Whisper decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose decoder self-attention (simplified, no RoPE)
    pub fn decompose_decoder_attention(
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
        let head_dim = hidden / num_heads;

        // Q projection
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

        // K projection
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());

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
            vec![input, k_weight],
            vec![k_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // V projection
        let v_proj = builder.alloc_tensor(k_proj_shape.clone());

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
            vec![input, v_weight],
            vec![v_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // Flash Attention (causal for decoder)
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
                num_kv_heads: Some(num_heads),
            },
            vec![q_proj, k_proj, v_proj],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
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
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MLP with GELU (standard 2-layer MLP)
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        fc1_weight: TensorId,
        fc2_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // FC1 projection: [batch*seq, hidden] @ [hidden, intermediate] = [batch*seq, intermediate]
        let fc1_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc1_proj = builder.alloc_tensor(fc1_shape.clone());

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
            vec![input, fc1_weight],
            vec![fc1_proj],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // GELU activation
        let gelu_output = builder.alloc_tensor(fc1_shape.clone());

        builder.add_op(
            MicroOpType::Gelu,
            vec![fc1_proj],
            vec![gelu_output],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // FC2 projection: [batch*seq, intermediate] @ [intermediate, hidden] = [batch*seq, hidden]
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
            vec![gelu_output, fc2_weight],
            vec![output],
            (2 * (batch_size * seq_len * intermediate * hidden)) as u64,
        )?;

        Ok(output)
    }

    /// Decompose Layer normalization
    pub fn decompose_layer_norm(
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
            MicroOpType::LayerNorm {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weight],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full decoder layer (simplified: self-attn + MLP only)
    pub fn decompose_decoder_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        layer_weights: &WhisperDecoderLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Pre-attention norm
        let attn_norm_output = self.decompose_layer_norm(
            builder,
            input,
            layer_weights.self_attn_layer_norm_weight,
            batch_size,
            seq_len,
        )?;

        // 2. Self-attention
        let attn_output = self.decompose_decoder_attention(
            builder,
            attn_norm_output,
            layer_weights.self_attn_q_weight,
            layer_weights.self_attn_k_weight,
            layer_weights.self_attn_v_weight,
            layer_weights.self_attn_out_weight,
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

        // 3. Pre-MLP norm
        let mlp_norm_output = self.decompose_layer_norm(
            builder,
            residual1,
            layer_weights.final_layer_norm_weight,
            batch_size,
            seq_len,
        )?;

        // 4. MLP
        let mlp_output = self.decompose_mlp(
            builder,
            mlp_norm_output,
            layer_weights.fc1_weight,
            layer_weights.fc2_weight,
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
}

/// Encoder layer weights (reserved for future full encoder-decoder support)
#[derive(Debug, Clone)]
pub struct WhisperEncoderLayerWeights {
    pub self_attn_q_weight: TensorId,
    pub self_attn_k_weight: TensorId,
    pub self_attn_v_weight: TensorId,
    pub self_attn_out_weight: TensorId,
    pub self_attn_layer_norm_weight: TensorId,
    pub fc1_weight: TensorId,
    pub fc2_weight: TensorId,
    pub final_layer_norm_weight: TensorId,
}

/// Decoder layer weights
#[derive(Debug, Clone)]
pub struct WhisperDecoderLayerWeights {
    pub self_attn_q_weight: TensorId,
    pub self_attn_k_weight: TensorId,
    pub self_attn_v_weight: TensorId,
    pub self_attn_out_weight: TensorId,
    pub self_attn_layer_norm_weight: TensorId,
    pub encoder_attn_q_weight: TensorId,
    pub encoder_attn_k_weight: TensorId,
    pub encoder_attn_v_weight: TensorId,
    pub encoder_attn_out_weight: TensorId,
    pub encoder_attn_layer_norm_weight: TensorId,
    pub fc1_weight: TensorId,
    pub fc2_weight: TensorId,
    pub final_layer_norm_weight: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_whisper_decomposer_creation() {
        let metadata = rullur_model_loader::ModelMetadata::whisper_base();
        let decomposer = WhisperDecomposer::new(metadata.clone());

        assert_eq!(decomposer.metadata.architecture, ModelArchitecture::Whisper);
        assert_eq!(decomposer.metadata.num_layers, 6);
        assert_eq!(decomposer.metadata.hidden_size, 512);
    }
}
