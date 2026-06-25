//! InternVL model decomposer
//!
//! InternVL is a vision-language model combining:
//! - InternViT vision encoder
//! - MLP projector
//! - InternLM/Llama-style language model

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Vision encoder layer weights
#[derive(Clone)]
pub struct InternVLVisionLayerWeights {
    /// Pre-attention norm
    pub norm1: TensorId,
    /// QKV projection
    pub qkv: TensorId,
    /// Output projection
    pub proj: TensorId,
    /// Pre-MLP norm
    pub norm2: TensorId,
    /// MLP fc1
    pub fc1: TensorId,
    /// MLP fc2
    pub fc2: TensorId,
}

/// Vision encoder weights
pub struct InternVLVisionWeights {
    /// Patch embedding weight
    pub patch_embed: TensorId,
    /// Position embedding
    pub pos_embed: TensorId,
    /// CLS token
    pub cls_token: TensorId,
    /// Layer weights
    pub layers: Vec<InternVLVisionLayerWeights>,
    /// Final norm
    pub norm: TensorId,
}

/// Projector weights
pub struct InternVLProjectorWeights {
    /// First linear weight
    pub linear1_weight: TensorId,
    /// First linear bias
    pub linear1_bias: TensorId,
    /// Second linear weight
    pub linear2_weight: TensorId,
    /// Second linear bias
    pub linear2_bias: TensorId,
}

/// Language model layer weights
#[derive(Clone)]
pub struct InternVLLLMLayerWeights {
    /// Pre-attention norm
    pub input_layernorm: TensorId,
    /// Q projection
    pub q_proj: TensorId,
    /// K projection
    pub k_proj: TensorId,
    /// V projection
    pub v_proj: TensorId,
    /// Output projection
    pub o_proj: TensorId,
    /// Post-attention norm
    pub post_attention_layernorm: TensorId,
    /// Gate projection
    pub gate_proj: TensorId,
    /// Up projection
    pub up_proj: TensorId,
    /// Down projection
    pub down_proj: TensorId,
}

/// InternVL configuration
#[derive(Clone)]
pub struct InternVLConfig {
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

impl InternVLConfig {
    /// Create default config
    pub fn default_config() -> Self {
        Self {
            vision_hidden: 1024,
            vision_intermediate: 4096,
            vision_heads: 16,
            image_size: 448,
            patch_size: 14,
            num_vision_layers: 24,
            llm_hidden: 4096,
            llm_intermediate: 11008,
            llm_heads: 32,
            llm_kv_heads: 8,
        }
    }
}

/// InternVL decomposer
pub struct InternVLDecomposer {
    _metadata: ModelMetadata,
    config: InternVLConfig,
}

impl InternVLDecomposer {
    /// Create a new InternVL decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let config = InternVLConfig::default_config();
        Self {
            _metadata: metadata,
            config,
        }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: InternVLConfig) -> Self {
        Self {
            _metadata: metadata,
            config,
        }
    }

    /// Get config
    pub fn config(&self) -> &InternVLConfig {
        &self.config
    }

    /// Decompose vision encoder patch embedding
    pub fn decompose_patch_embed(
        &self,
        builder: &mut GraphBuilder,
        image: TensorId,
        patch_embed_weight: TensorId,
        pos_embed: TensorId,
        cls_token: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let image_size = self.config.image_size;
        let patch_size = self.config.patch_size;
        let hidden = self.config.vision_hidden;
        let num_patches = (image_size / patch_size) * (image_size / patch_size);

        // Patch embedding
        let patches_shape = TensorShape::new(vec![batch_size, num_patches, hidden], DataType::F32);
        let patches = builder.alloc_tensor(patches_shape);

        builder.add_op(
            MicroOpType::PatchEmbed {
                image_size,
                patch_size,
                in_channels: 3,
                hidden_dim: hidden,
            },
            vec![image, patch_embed_weight],
            vec![patches],
            (batch_size * num_patches * hidden) as u64,
        )?;

        // Add CLS token and position embeddings
        let embeddings_shape =
            TensorShape::new(vec![batch_size, num_patches + 1, hidden], DataType::F32);
        let embeddings = builder.alloc_tensor(embeddings_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![patches, cls_token, pos_embed],
            vec![embeddings],
            (batch_size * (num_patches + 1) * hidden) as u64,
        )?;

        Ok(embeddings)
    }

    /// Decompose vision encoder layer
    pub fn decompose_vision_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &InternVLVisionLayerWeights,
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
                eps: 1e-6,
            },
            vec![input, weights.norm1],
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

        // Attention (bidirectional for vision)
        let attn_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_out = builder.alloc_tensor(attn_out_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: false,      // Bidirectional for vision
                num_kv_heads: None, // Standard MHA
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
            vec![attn_out, weights.proj],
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
                eps: 1e-6,
            },
            vec![res1, weights.norm2],
            vec![normed2],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // MLP fc1
        let fc1_out_shape =
            TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc1_out = builder.alloc_tensor(fc1_out_shape.clone());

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

        // GELU activation
        let gelu_out = builder.alloc_tensor(fc1_out_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![fc1_out],
            vec![gelu_out],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // MLP fc2
        let fc2_out_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let fc2_out = builder.alloc_tensor(fc2_out_shape);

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

    /// Decompose projector (MLP)
    pub fn decompose_projector(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &InternVLProjectorWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let vision_hidden = self.config.vision_hidden;
        let llm_hidden = self.config.llm_hidden;

        // First linear layer
        let linear1_out_shape =
            TensorShape::new(vec![batch_size, seq_len, llm_hidden], DataType::F32);
        let linear1_out = builder.alloc_tensor(linear1_out_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: llm_hidden,
                k: vision_hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.linear1_weight],
            vec![linear1_out],
            (2 * batch_size * seq_len * vision_hidden * llm_hidden) as u64,
        )?;

        // Add bias
        let bias1_out = builder.alloc_tensor(linear1_out_shape.clone());

        builder.add_op(
            MicroOpType::BiasAdd { size: llm_hidden },
            vec![linear1_out, weights.linear1_bias],
            vec![bias1_out],
            (batch_size * seq_len * llm_hidden) as u64,
        )?;

        // GELU activation
        let gelu_out = builder.alloc_tensor(linear1_out_shape);

        builder.add_op(
            MicroOpType::Gelu,
            vec![bias1_out],
            vec![gelu_out],
            (batch_size * seq_len * llm_hidden) as u64,
        )?;

        // Second linear layer
        let linear2_out_shape =
            TensorShape::new(vec![batch_size, seq_len, llm_hidden], DataType::F32);
        let linear2_out = builder.alloc_tensor(linear2_out_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: llm_hidden,
                k: llm_hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![gelu_out, weights.linear2_weight],
            vec![linear2_out],
            (2 * batch_size * seq_len * llm_hidden * llm_hidden) as u64,
        )?;

        // Add bias
        let output = builder.alloc_tensor(linear2_out_shape);

        builder.add_op(
            MicroOpType::BiasAdd { size: llm_hidden },
            vec![linear2_out, weights.linear2_bias],
            vec![output],
            (batch_size * seq_len * llm_hidden) as u64,
        )?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn internvl_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::InternVL,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32000,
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
    fn test_internvl_vision_layer() {
        let metadata = internvl_metadata();
        let decomposer = InternVLDecomposer::new(metadata);
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 1025; // 32x32 patches + CLS
        let hidden = config.vision_hidden;
        let intermediate = config.vision_intermediate;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = InternVLVisionLayerWeights {
            norm1: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            qkv: builder.alloc_tensor(TensorShape::new(vec![hidden, 3 * hidden], DataType::F32)),
            proj: builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
            norm2: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            fc1: builder.alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
            fc2: builder.alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_vision_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: norm1 + qkv + attn + proj + res1 + norm2 + fc1 + gelu + fc2 + res2 = 10
        assert_eq!(builder.graph_mut().num_ops(), 10);
    }

    #[test]
    fn test_internvl_projector() {
        let metadata = internvl_metadata();
        let decomposer = InternVLDecomposer::new(metadata);
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 256;
        let vision_hidden = config.vision_hidden;
        let llm_hidden = config.llm_hidden;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, vision_hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = InternVLProjectorWeights {
            linear1_weight: builder.alloc_tensor(TensorShape::new(
                vec![vision_hidden, llm_hidden],
                DataType::F32,
            )),
            linear1_bias: builder.alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32)),
            linear2_weight: builder.alloc_tensor(TensorShape::new(
                vec![llm_hidden, llm_hidden],
                DataType::F32,
            )),
            linear2_bias: builder.alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32)),
        };

        let _output = decomposer
            .decompose_projector(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: linear1 + bias1 + gelu + linear2 + bias2 = 5
        assert_eq!(builder.graph_mut().num_ops(), 5);
    }
}
