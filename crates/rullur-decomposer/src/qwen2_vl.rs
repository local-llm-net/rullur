//! Qwen2-VL multimodal decomposer
//!
//! Qwen2-VL features:
//! - NaViT-style dynamic resolution (variable image sizes up to 4K)
//! - 2D Rotary Position Embedding (M-RoPE) for spatial awareness
//! - Video support with temporal patches
//! - Merged image-text embeddings
//!
//! Architecture differences from LLaVA:
//! - Uses Qwen2 as base LLM (with sliding window attention)
//! - Vision encoder outputs are merged into sequence at specific positions
//! - Position IDs encode both spatial (2D) and temporal (for video) information

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;

use crate::graph::GraphBuilder;

/// Qwen2-VL vision encoder configuration
#[derive(Debug, Clone)]
pub struct Qwen2VLVisionConfig {
    /// Hidden dimension
    pub hidden_size: usize,
    /// Intermediate size for MLP
    pub intermediate_size: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Patch size (typically 14)
    pub patch_size: usize,
    /// Temporal patch size for video (typically 2)
    pub temporal_patch_size: usize,
    /// Layer norm epsilon
    pub layer_norm_eps: f32,
    /// Number of channels
    pub num_channels: usize,
    /// Whether to use flash attention
    pub use_flash_attention: bool,
}

impl Qwen2VLVisionConfig {
    /// Qwen2-VL 7B vision config
    pub fn qwen2_vl_7b() -> Self {
        Self {
            hidden_size: 1280,
            intermediate_size: 5120,
            num_heads: 16,
            num_layers: 32,
            patch_size: 14,
            temporal_patch_size: 2,
            layer_norm_eps: 1e-6,
            num_channels: 3,
            use_flash_attention: true,
        }
    }

    /// Qwen2-VL 2B vision config
    pub fn qwen2_vl_2b() -> Self {
        Self {
            hidden_size: 1280,
            intermediate_size: 5120,
            num_heads: 16,
            num_layers: 32,
            patch_size: 14,
            temporal_patch_size: 2,
            layer_norm_eps: 1e-6,
            num_channels: 3,
            use_flash_attention: true,
        }
    }

    /// Qwen2-VL 72B vision config
    pub fn qwen2_vl_72b() -> Self {
        Self {
            hidden_size: 1280,
            intermediate_size: 5120,
            num_heads: 16,
            num_layers: 32,
            patch_size: 14,
            temporal_patch_size: 2,
            layer_norm_eps: 1e-6,
            num_channels: 3,
            use_flash_attention: true,
        }
    }
}

/// Full Qwen2-VL configuration
#[derive(Debug, Clone)]
pub struct Qwen2VLConfig {
    /// Vision encoder config
    pub vision_config: Qwen2VLVisionConfig,
    /// LLM hidden size
    pub llm_hidden_size: usize,
    /// MLP projector hidden size
    pub projector_hidden_size: usize,
    /// Spatial merge size (how many vision tokens to merge)
    pub spatial_merge_size: usize,
}

impl Qwen2VLConfig {
    /// Qwen2-VL 7B
    pub fn qwen2_vl_7b() -> Self {
        Self {
            vision_config: Qwen2VLVisionConfig::qwen2_vl_7b(),
            llm_hidden_size: 3584,
            projector_hidden_size: 3584,
            spatial_merge_size: 2, // Merge 2x2 vision patches
        }
    }

    /// Qwen2-VL 2B
    pub fn qwen2_vl_2b() -> Self {
        Self {
            vision_config: Qwen2VLVisionConfig::qwen2_vl_2b(),
            llm_hidden_size: 1536,
            projector_hidden_size: 1536,
            spatial_merge_size: 2,
        }
    }

    /// Qwen2-VL 72B
    pub fn qwen2_vl_72b() -> Self {
        Self {
            vision_config: Qwen2VLVisionConfig::qwen2_vl_72b(),
            llm_hidden_size: 8192,
            projector_hidden_size: 8192,
            spatial_merge_size: 2,
        }
    }
}

/// Weights for a single Qwen2-VL vision layer
#[derive(Debug, Clone)]
pub struct Qwen2VLVisionLayerWeights {
    // LayerNorm before attention
    pub ln1_weight: TensorId,
    pub ln1_bias: TensorId,

    // QKV projection (fused)
    pub qkv_weight: TensorId,
    pub qkv_bias: TensorId,

    // Output projection
    pub proj_weight: TensorId,
    pub proj_bias: TensorId,

    // LayerNorm before MLP
    pub ln2_weight: TensorId,
    pub ln2_bias: TensorId,

    // MLP
    pub fc1_weight: TensorId,
    pub fc1_bias: TensorId,
    pub fc2_weight: TensorId,
    pub fc2_bias: TensorId,
}

/// Qwen2-VL vision encoder weights
pub struct Qwen2VLVisionWeights {
    /// Patch embedding conv weight [hidden, channels, patch_h, patch_w]
    pub patch_embed_weight: TensorId,
    /// Position embedding (learnable or 2D RoPE params)
    pub pos_embed: TensorId,

    /// Transformer layers
    pub layers: Vec<Qwen2VLVisionLayerWeights>,

    /// Merger (spatial pooling) weights
    pub merger_ln_weight: TensorId,
    pub merger_ln_bias: TensorId,
    pub merger_mlp_fc1_weight: TensorId,
    pub merger_mlp_fc1_bias: TensorId,
    pub merger_mlp_fc2_weight: TensorId,
    pub merger_mlp_fc2_bias: TensorId,
}

/// Full Qwen2-VL model weights (vision part only)
pub struct Qwen2VLModelWeights {
    /// Vision encoder
    pub vision: Qwen2VLVisionWeights,
    // LLM weights would be QwenModelWeights
}

/// Qwen2-VL decomposer
pub struct Qwen2VLDecomposer {
    config: Qwen2VLConfig,
}

impl Qwen2VLDecomposer {
    /// Create a new Qwen2-VL decomposer
    pub fn new(config: Qwen2VLConfig) -> Self {
        Self { config }
    }

    /// Create Qwen2-VL 7B
    pub fn qwen2_vl_7b() -> Self {
        Self::new(Qwen2VLConfig::qwen2_vl_7b())
    }

    /// Create Qwen2-VL 2B
    pub fn qwen2_vl_2b() -> Self {
        Self::new(Qwen2VLConfig::qwen2_vl_2b())
    }

    /// Create Qwen2-VL 72B
    pub fn qwen2_vl_72b() -> Self {
        Self::new(Qwen2VLConfig::qwen2_vl_72b())
    }

    /// Get config
    pub fn config(&self) -> &Qwen2VLConfig {
        &self.config
    }

    /// Decompose patch embedding for dynamic resolution
    /// Input: image [batch, channels, height, width] (variable sizes)
    /// Output: patches [batch, num_patches, hidden]
    pub fn decompose_patch_embed(
        &self,
        builder: &mut GraphBuilder,
        image: TensorId,
        weight: TensorId,
        batch_size: usize,
        height: usize,
        width: usize,
    ) -> Result<TensorId> {
        let patch_size = self.config.vision_config.patch_size;
        let hidden = self.config.vision_config.hidden_size;
        let channels = self.config.vision_config.num_channels;
        let patch_dim = channels * patch_size * patch_size;

        let num_patches_h = height / patch_size;
        let num_patches_w = width / patch_size;
        let num_patches = num_patches_h * num_patches_w;

        // Im2Col for patch extraction
        let patches_shape =
            TensorShape::new(vec![batch_size, num_patches, patch_dim], DataType::F32);
        let patches = builder.alloc_tensor(patches_shape);

        builder.add_op(
            MicroOpType::Im2Col {
                kernel_h: patch_size,
                kernel_w: patch_size,
                stride_h: patch_size,
                stride_w: patch_size,
                pad_h: 0,
                pad_w: 0,
            },
            vec![image],
            vec![patches],
            (batch_size * num_patches * patch_dim) as u64,
        )?;

        // Project to hidden dim
        let embedded_shape = TensorShape::new(vec![batch_size, num_patches, hidden], DataType::F32);
        let embedded = builder.alloc_tensor(embedded_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * num_patches,
                n: hidden,
                k: patch_dim,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![patches, weight],
            vec![embedded],
            (2 * batch_size * num_patches * patch_dim * hidden) as u64,
        )?;

        Ok(embedded)
    }

    /// Decompose vision attention with 2D RoPE (M-RoPE)
    pub fn decompose_vision_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen2VLVisionLayerWeights,
        batch_size: usize,
        num_patches: usize,
    ) -> Result<TensorId> {
        let hidden = self.config.vision_config.hidden_size;
        let num_heads = self.config.vision_config.num_heads;
        let head_dim = hidden / num_heads;

        // Fused QKV projection
        let qkv_size = 3 * hidden;
        let qkv_shape = TensorShape::new(vec![batch_size, num_patches, qkv_size], DataType::F32);
        let qkv = builder.alloc_tensor(qkv_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * num_patches,
                n: qkv_size,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.qkv_weight],
            vec![qkv],
            (2 * batch_size * num_patches * hidden * qkv_size) as u64,
        )?;

        let qkv_biased = builder.alloc_tensor(qkv_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: qkv_size },
            vec![qkv, weights.qkv_bias],
            vec![qkv_biased],
            (batch_size * num_patches * qkv_size) as u64,
        )?;

        // Note: In real implementation, we'd apply 2D RoPE here based on
        // patch positions. For simplicity, we use standard attention.
        // A proper implementation would use a specialized M-RoPE kernel.

        // Attention with bidirectional masking (non-causal for vision)
        let attn_shape = TensorShape::new(vec![batch_size, num_patches, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_shape.clone());

        builder.add_op(
            MicroOpType::FusedQKVAttention {
                num_heads,
                num_kv_heads: Some(num_heads), // Full attention
                head_dim: Some(head_dim),
                seq_len: num_patches,
                use_alibi: false,
            },
            vec![qkv_biased],
            vec![attn_output],
            (4 * batch_size * num_heads * num_patches * num_patches * head_dim) as u64,
        )?;

        // Output projection
        let output = builder.alloc_tensor(attn_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * num_patches,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, weights.proj_weight],
            vec![output],
            (2 * batch_size * num_patches * hidden * hidden) as u64,
        )?;

        let output_biased = builder.alloc_tensor(attn_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![output, weights.proj_bias],
            vec![output_biased],
            (batch_size * num_patches * hidden) as u64,
        )?;

        Ok(output_biased)
    }

    /// Decompose vision MLP
    pub fn decompose_vision_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen2VLVisionLayerWeights,
        batch_size: usize,
        num_patches: usize,
    ) -> Result<TensorId> {
        let hidden = self.config.vision_config.hidden_size;
        let intermediate = self.config.vision_config.intermediate_size;

        // FC1
        let fc1_shape =
            TensorShape::new(vec![batch_size, num_patches, intermediate], DataType::F32);
        let fc1 = builder.alloc_tensor(fc1_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * num_patches,
                n: intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.fc1_weight],
            vec![fc1],
            (2 * batch_size * num_patches * hidden * intermediate) as u64,
        )?;

        let fc1_biased = builder.alloc_tensor(fc1_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: intermediate },
            vec![fc1, weights.fc1_bias],
            vec![fc1_biased],
            (batch_size * num_patches * intermediate) as u64,
        )?;

        // QuickGELU / GELU
        let gelu = builder.alloc_tensor(fc1_shape);
        builder.add_op(
            MicroOpType::Gelu,
            vec![fc1_biased],
            vec![gelu],
            (batch_size * num_patches * intermediate) as u64,
        )?;

        // FC2
        let fc2_shape = TensorShape::new(vec![batch_size, num_patches, hidden], DataType::F32);
        let fc2 = builder.alloc_tensor(fc2_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * num_patches,
                n: hidden,
                k: intermediate,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![gelu, weights.fc2_weight],
            vec![fc2],
            (2 * batch_size * num_patches * intermediate * hidden) as u64,
        )?;

        let output = builder.alloc_tensor(fc2_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![fc2, weights.fc2_bias],
            vec![output],
            (batch_size * num_patches * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose LayerNorm
    pub fn decompose_layer_norm(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        bias: TensorId,
        batch_size: usize,
        seq_len: usize,
        hidden: usize,
    ) -> Result<TensorId> {
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::LayerNorm {
                eps: self.config.vision_config.layer_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weight, bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose spatial merging (pooling vision tokens)
    /// Reduces spatial resolution by merging patches
    pub fn decompose_spatial_merger(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Qwen2VLVisionWeights,
        batch_size: usize,
        num_patches_h: usize,
        num_patches_w: usize,
    ) -> Result<TensorId> {
        let merge_size = self.config.spatial_merge_size;
        let hidden = self.config.vision_config.hidden_size;
        let output_hidden = self.config.llm_hidden_size;

        let merged_h = num_patches_h / merge_size;
        let merged_w = num_patches_w / merge_size;
        let merged_patches = merged_h * merged_w;

        // Reshape and average pool (simplified - actual impl is more complex)
        // For now, we'll use mean pooling over merge_size x merge_size regions
        let merged_shape = TensorShape::new(
            vec![batch_size, merged_patches, hidden * merge_size * merge_size],
            DataType::F32,
        );
        let merged = builder.alloc_tensor(merged_shape.clone());

        // This is a simplification - actual implementation does special 2D pooling
        builder.add_op(
            MicroOpType::MeanPooling {
                seq_len: merge_size * merge_size,
                hidden_dim: hidden,
            },
            vec![input],
            vec![merged],
            (batch_size * merged_patches * hidden * merge_size * merge_size) as u64,
        )?;

        // LayerNorm
        let normed = self.decompose_layer_norm(
            builder,
            merged,
            weights.merger_ln_weight,
            weights.merger_ln_bias,
            batch_size,
            merged_patches,
            hidden * merge_size * merge_size,
        )?;

        // MLP: project to LLM dimension
        let fc1_shape = TensorShape::new(
            vec![batch_size, merged_patches, output_hidden],
            DataType::F32,
        );
        let fc1 = builder.alloc_tensor(fc1_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * merged_patches,
                n: output_hidden,
                k: hidden * merge_size * merge_size,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![normed, weights.merger_mlp_fc1_weight],
            vec![fc1],
            (2 * batch_size * merged_patches * hidden * merge_size * merge_size * output_hidden)
                as u64,
        )?;

        let fc1_biased = builder.alloc_tensor(fc1_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd {
                size: output_hidden,
            },
            vec![fc1, weights.merger_mlp_fc1_bias],
            vec![fc1_biased],
            (batch_size * merged_patches * output_hidden) as u64,
        )?;

        let gelu = builder.alloc_tensor(fc1_shape.clone());
        builder.add_op(
            MicroOpType::Gelu,
            vec![fc1_biased],
            vec![gelu],
            (batch_size * merged_patches * output_hidden) as u64,
        )?;

        let output = builder.alloc_tensor(fc1_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * merged_patches,
                n: output_hidden,
                k: output_hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![gelu, weights.merger_mlp_fc2_weight],
            vec![output],
            (2 * batch_size * merged_patches * output_hidden * output_hidden) as u64,
        )?;

        let output_biased = builder.alloc_tensor(fc1_shape);
        builder.add_op(
            MicroOpType::BiasAdd {
                size: output_hidden,
            },
            vec![output, weights.merger_mlp_fc2_bias],
            vec![output_biased],
            (batch_size * merged_patches * output_hidden) as u64,
        )?;

        Ok(output_biased)
    }

    /// Allocate vision encoder weights
    pub fn allocate_vision_weights(&self, builder: &mut GraphBuilder) -> Qwen2VLVisionWeights {
        let hidden = self.config.vision_config.hidden_size;
        let intermediate = self.config.vision_config.intermediate_size;
        let patch_size = self.config.vision_config.patch_size;
        let channels = self.config.vision_config.num_channels;
        let merge_size = self.config.spatial_merge_size;
        let output_hidden = self.config.llm_hidden_size;

        let patch_dim = channels * patch_size * patch_size;

        // Patch embedding
        let patch_embed_shape = TensorShape::new(vec![patch_dim, hidden], DataType::F32);
        let patch_embed_weight = builder.alloc_tensor(patch_embed_shape);

        // Position embedding (simplified - actual uses 2D positions)
        let pos_shape = TensorShape::new(vec![1], DataType::F32); // Placeholder
        let pos_embed = builder.alloc_tensor(pos_shape);

        // Layers
        let mut layers = Vec::with_capacity(self.config.vision_config.num_layers);
        for _ in 0..self.config.vision_config.num_layers {
            layers.push(self.allocate_layer_weights(builder, hidden, intermediate));
        }

        // Merger weights
        let merged_dim = hidden * merge_size * merge_size;
        let merger_ln_shape = TensorShape::new(vec![merged_dim], DataType::F32);
        let merger_fc1_shape = TensorShape::new(vec![merged_dim, output_hidden], DataType::F32);
        let merger_fc2_shape = TensorShape::new(vec![output_hidden, output_hidden], DataType::F32);
        let bias_shape = TensorShape::new(vec![output_hidden], DataType::F32);

        Qwen2VLVisionWeights {
            patch_embed_weight,
            pos_embed,
            layers,
            merger_ln_weight: builder.alloc_tensor(merger_ln_shape.clone()),
            merger_ln_bias: builder.alloc_tensor(merger_ln_shape),
            merger_mlp_fc1_weight: builder.alloc_tensor(merger_fc1_shape),
            merger_mlp_fc1_bias: builder.alloc_tensor(bias_shape.clone()),
            merger_mlp_fc2_weight: builder.alloc_tensor(merger_fc2_shape),
            merger_mlp_fc2_bias: builder.alloc_tensor(bias_shape),
        }
    }

    fn allocate_layer_weights(
        &self,
        builder: &mut GraphBuilder,
        hidden: usize,
        intermediate: usize,
    ) -> Qwen2VLVisionLayerWeights {
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let qkv_shape = TensorShape::new(vec![hidden, 3 * hidden], DataType::F32);
        let qkv_bias_shape = TensorShape::new(vec![3 * hidden], DataType::F32);
        let proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let proj_bias_shape = TensorShape::new(vec![hidden], DataType::F32);
        let fc1_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let fc1_bias_shape = TensorShape::new(vec![intermediate], DataType::F32);
        let fc2_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        Qwen2VLVisionLayerWeights {
            ln1_weight: builder.alloc_tensor(norm_shape.clone()),
            ln1_bias: builder.alloc_tensor(norm_shape.clone()),
            qkv_weight: builder.alloc_tensor(qkv_shape),
            qkv_bias: builder.alloc_tensor(qkv_bias_shape),
            proj_weight: builder.alloc_tensor(proj_shape),
            proj_bias: builder.alloc_tensor(proj_bias_shape.clone()),
            ln2_weight: builder.alloc_tensor(norm_shape.clone()),
            ln2_bias: builder.alloc_tensor(norm_shape),
            fc1_weight: builder.alloc_tensor(fc1_shape),
            fc1_bias: builder.alloc_tensor(fc1_bias_shape),
            fc2_weight: builder.alloc_tensor(fc2_shape),
            fc2_bias: builder.alloc_tensor(proj_bias_shape),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen2_vl_7b_config() {
        let config = Qwen2VLConfig::qwen2_vl_7b();

        assert_eq!(config.vision_config.hidden_size, 1280);
        assert_eq!(config.llm_hidden_size, 3584);
        assert_eq!(config.spatial_merge_size, 2);
    }

    #[test]
    fn test_qwen2_vl_decomposer() {
        let decomposer = Qwen2VLDecomposer::qwen2_vl_7b();
        let mut builder = GraphBuilder::new();

        let weights = decomposer.allocate_vision_weights(&mut builder);

        assert_eq!(weights.layers.len(), 32);
    }

    #[test]
    fn test_qwen2_vl_2b_config() {
        let config = Qwen2VLConfig::qwen2_vl_2b();

        assert_eq!(config.llm_hidden_size, 1536);
    }

    #[test]
    fn test_qwen2_vl_72b_config() {
        let config = Qwen2VLConfig::qwen2_vl_72b();

        assert_eq!(config.llm_hidden_size, 8192);
        assert_eq!(config.vision_config.num_layers, 32);
    }
}
