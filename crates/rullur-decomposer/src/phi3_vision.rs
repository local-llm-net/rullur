//! Phi3Vision model decomposer
//!
//! Phi3Vision combines CLIP-style vision encoder with Phi-3 language model.

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Vision encoder layer weights
#[derive(Clone)]
pub struct Phi3VisionEncoderLayerWeights {
    /// Pre-attention norm
    pub ln_1: TensorId,
    /// QKV projection
    pub qkv: TensorId,
    /// Output projection
    pub out_proj: TensorId,
    /// Pre-MLP norm
    pub ln_2: TensorId,
    /// MLP fc1
    pub fc1: TensorId,
    /// MLP fc2
    pub fc2: TensorId,
}

/// Vision encoder weights
pub struct Phi3VisionEncoderWeights {
    /// Patch embedding
    pub patch_embed: TensorId,
    /// Position embedding
    pub pos_embed: TensorId,
    /// Encoder layers
    pub layers: Vec<Phi3VisionEncoderLayerWeights>,
    /// Final norm
    pub norm: TensorId,
}

/// Projection weights
pub struct Phi3VisionProjectionWeights {
    /// Projection weight
    pub weight: TensorId,
    /// Global GN
    pub glb_gn: TensorId,
    /// Sub GN
    pub sub_gn: TensorId,
}

/// Language model layer weights
#[derive(Clone)]
pub struct Phi3VisionLLMLayerWeights {
    /// Pre-attention norm
    pub input_layernorm: TensorId,
    /// Fused QKV projection
    pub qkv_proj: TensorId,
    /// Output projection
    pub o_proj: TensorId,
    /// Post-attention norm
    pub post_attention_layernorm: TensorId,
    /// Gate-up fused projection
    pub gate_up_proj: TensorId,
    /// Down projection
    pub down_proj: TensorId,
}

/// Phi3Vision configuration
#[derive(Clone)]
pub struct Phi3VisionConfig {
    /// Vision hidden size
    pub vision_hidden: usize,
    /// Vision intermediate size
    pub vision_intermediate: usize,
    /// Vision number of heads
    pub vision_heads: usize,
    /// Image size
    pub image_size: usize,
    /// Patch size
    pub patch_size: usize,
    /// Number of vision layers
    pub num_vision_layers: usize,
    /// LLM hidden size
    pub llm_hidden: usize,
    /// LLM intermediate size
    pub llm_intermediate: usize,
    /// LLM number of heads
    pub llm_heads: usize,
    /// LLM number of KV heads
    pub llm_kv_heads: usize,
}

impl Phi3VisionConfig {
    /// Create default config
    pub fn default_config() -> Self {
        Self {
            vision_hidden: 1024,
            vision_intermediate: 4096,
            vision_heads: 16,
            image_size: 336,
            patch_size: 14,
            num_vision_layers: 24,
            llm_hidden: 3072,
            llm_intermediate: 8192,
            llm_heads: 32,
            llm_kv_heads: 8,
        }
    }
}

/// Phi3Vision decomposer
pub struct Phi3VisionDecomposer {
    metadata: ModelMetadata,
    config: Phi3VisionConfig,
}

impl Phi3VisionDecomposer {
    /// Create a new Phi3Vision decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let config = Phi3VisionConfig::default_config();
        Self { metadata, config }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: Phi3VisionConfig) -> Self {
        Self { metadata, config }
    }

    /// Get config
    pub fn config(&self) -> &Phi3VisionConfig {
        &self.config
    }

    /// Decompose vision encoder layer
    pub fn decompose_vision_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Phi3VisionEncoderLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.config.vision_hidden;
        let intermediate = self.config.vision_intermediate;
        let num_heads = self.config.vision_heads;
        let head_dim = hidden / num_heads;

        // Pre-attention LayerNorm
        let normed1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed1 = builder.alloc_tensor(normed1_shape);

        builder.add_op(
            MicroOpType::LayerNorm {
                hidden_size: hidden,
                eps: 1e-5,
            },
            vec![input, weights.ln_1],
            vec![normed1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // QKV projection
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, 3 * hidden], DataType::F32);
        let qkv = builder.alloc_tensor(qkv_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: 3 * hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![normed1, weights.qkv],
            vec![qkv],
            (2 * batch_size * seq_len * hidden * 3 * hidden) as u64,
        )?;

        // Attention (bidirectional)
        let attn_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_out = builder.alloc_tensor(attn_out_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: false,
                num_kv_heads: None, // Standard MHA for vision
            },
            vec![qkv],
            vec![attn_out],
            (4 * batch_size * num_heads * seq_len * seq_len) as u64,
        )?;

        // Output projection
        let proj_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let proj_out = builder.alloc_tensor(proj_out_shape);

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
            vec![attn_out, weights.out_proj],
            vec![proj_out],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // Residual
        let res1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let res1 = builder.alloc_tensor(res1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, proj_out],
            vec![res1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Pre-MLP LayerNorm
        let normed2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed2 = builder.alloc_tensor(normed2_shape);

        builder.add_op(
            MicroOpType::LayerNorm {
                hidden_size: hidden,
                eps: 1e-5,
            },
            vec![res1, weights.ln_2],
            vec![normed2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // MLP fc1 + GELU + fc2
        let fc1_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc1_out = builder.alloc_tensor(fc1_shape.clone());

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
            vec![normed2, weights.fc1],
            vec![fc1_out],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        let gelu_out = builder.alloc_tensor(fc1_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![fc1_out],
            vec![gelu_out],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        let fc2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let fc2_out = builder.alloc_tensor(fc2_shape);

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
            vec![gelu_out, weights.fc2],
            vec![fc2_out],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        // Final residual
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![res1, fc2_out],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose LLM layer (Phi-3 style)
    pub fn decompose_llm_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Phi3VisionLLMLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.config.llm_hidden;
        let intermediate = self.config.llm_intermediate;
        let num_heads = self.config.llm_heads;
        let num_kv_heads = self.config.llm_kv_heads;
        let head_dim = hidden / num_heads;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_dim = hidden + 2 * kv_dim;

        // Pre-attention RMSNorm
        let normed1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed1 = builder.alloc_tensor(normed1_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                hidden_size: hidden,
                eps: self.metadata.rms_norm_eps,
            },
            vec![input, weights.input_layernorm],
            vec![normed1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Fused QKV projection
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, qkv_dim], DataType::F32);
        let qkv = builder.alloc_tensor(qkv_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: qkv_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![normed1, weights.qkv_proj],
            vec![qkv],
            (2 * batch_size * seq_len * hidden * qkv_dim) as u64,
        )?;

        // Flash Attention with RoPE (handled internally)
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
            vec![qkv],
            vec![attn_out],
            (4 * batch_size * num_heads * seq_len * seq_len) as u64,
        )?;

        // Output projection
        let proj_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let proj_out = builder.alloc_tensor(proj_out_shape);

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
            vec![proj_out],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // Residual
        let res1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let res1 = builder.alloc_tensor(res1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, proj_out],
            vec![res1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Post-attention RMSNorm
        let normed2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let normed2 = builder.alloc_tensor(normed2_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                hidden_size: hidden,
                eps: self.metadata.rms_norm_eps,
            },
            vec![res1, weights.post_attention_layernorm],
            vec![normed2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Gate-up projection (fused)
        let gate_up_shape =
            TensorShape::new(vec![batch_size, seq_len, 2 * intermediate], DataType::F32);
        let gate_up = builder.alloc_tensor(gate_up_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: 2 * intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![normed2, weights.gate_up_proj],
            vec![gate_up],
            (2 * batch_size * seq_len * hidden * 2 * intermediate) as u64,
        )?;

        // SwiGLU activation
        let swiglu_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let swiglu_out = builder.alloc_tensor(swiglu_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate_up],
            vec![swiglu_out],
            (batch_size * seq_len * intermediate * 2) as u64,
        )?;

        // Down projection
        let down_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let down_out = builder.alloc_tensor(down_shape);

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
            vec![down_out],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        // Final residual
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![res1, down_out],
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

    fn phi3vision_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Phi3Vision,
            num_layers: 32,
            hidden_size: 3072,
            intermediate_size: 8192,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32064,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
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
    fn test_phi3vision_vision_layer() {
        let metadata = phi3vision_metadata();
        let decomposer = Phi3VisionDecomposer::new(metadata);
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 577; // 24x24 + CLS
        let hidden = config.vision_hidden;
        let intermediate = config.vision_intermediate;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = Phi3VisionEncoderLayerWeights {
            ln_1: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            qkv: builder.alloc_tensor(TensorShape::new(vec![hidden, 3 * hidden], DataType::F32)),
            out_proj: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            ln_2: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            fc1: builder.alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            fc2: builder.alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_vision_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: ln1 + qkv + attn + proj + res1 + ln2 + fc1 + gelu + fc2 + res2 = 10
        assert_eq!(builder.graph_mut().num_ops(), 10);
    }

    #[test]
    fn test_phi3vision_llm_layer() {
        let metadata = phi3vision_metadata();
        let decomposer = Phi3VisionDecomposer::new(metadata.clone());
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = config.llm_hidden;
        let intermediate = config.llm_intermediate;
        let num_kv_heads = config.llm_kv_heads;
        let head_dim = hidden / config.llm_heads;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_dim = hidden + 2 * kv_dim;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = Phi3VisionLLMLayerWeights {
            input_layernorm: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            qkv_proj: builder.alloc_tensor(TensorShape::new(vec![hidden, qkv_dim], DataType::F32)),
            o_proj: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            post_attention_layernorm: builder
                .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            gate_up_proj: builder.alloc_tensor(TensorShape::new(
                vec![hidden, 2 * intermediate],
                DataType::F32,
            )),
            down_proj: builder
                .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_llm_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: norm1 + qkv + attn + proj + res1 + norm2 + gate_up + swiglu + down + res2 = 10
        assert_eq!(builder.graph_mut().num_ops(), 10);
    }
}
