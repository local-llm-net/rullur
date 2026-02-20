//! Vision Transformer (ViT) decomposer
//!
//! Implements CLIP-style ViT for multimodal models.
//!
//! Architecture:
//! 1. Patch embedding: Divide image into patches, project to hidden dim
//! 2. Add positional embeddings (learnable)
//! 3. Prepend [CLS] token
//! 4. Stack of transformer blocks (pre-norm)
//! 5. Final LayerNorm
//! 6. Project (or use [CLS] token directly)

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};

use crate::graph::GraphBuilder;

/// ViT configuration
#[derive(Debug, Clone)]
pub struct ViTConfig {
    /// Input image size (assumed square)
    pub image_size: usize,
    /// Patch size (assumed square)
    pub patch_size: usize,
    /// Hidden dimension
    pub hidden_size: usize,
    /// Intermediate size for MLP
    pub intermediate_size: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Layer norm epsilon
    pub layer_norm_eps: f32,
    /// Number of image channels (usually 3 for RGB)
    pub num_channels: usize,
}

impl ViTConfig {
    /// CLIP ViT-L/14 (336px version used in LLaVA-1.5)
    pub fn clip_vit_l_14_336() -> Self {
        Self {
            image_size: 336,
            patch_size: 14,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_heads: 16,
            num_layers: 24,
            layer_norm_eps: 1e-5,
            num_channels: 3,
        }
    }

    /// CLIP ViT-L/14 (224px)
    pub fn clip_vit_l_14() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_heads: 16,
            num_layers: 24,
            layer_norm_eps: 1e-5,
            num_channels: 3,
        }
    }

    /// OpenCLIP ViT-H/14
    pub fn openclip_vit_h_14() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            hidden_size: 1280,
            intermediate_size: 5120,
            num_heads: 16,
            num_layers: 32,
            layer_norm_eps: 1e-5,
            num_channels: 3,
        }
    }

    /// SigLIP ViT-SO400M/14 (used in LLaVA-NeXT)
    pub fn siglip_vit_so400m_14() -> Self {
        Self {
            image_size: 384,
            patch_size: 14,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            num_layers: 27,
            layer_norm_eps: 1e-6,
            num_channels: 3,
        }
    }

    /// Get number of patches (excluding CLS token)
    pub fn num_patches(&self) -> usize {
        (self.image_size / self.patch_size).pow(2)
    }

    /// Get total sequence length (patches + CLS token)
    pub fn seq_len(&self) -> usize {
        self.num_patches() + 1
    }
}

/// Weights for a single ViT transformer layer
#[derive(Debug, Clone)]
pub struct ViTLayerWeights {
    // Pre-attention LayerNorm
    pub pre_norm_weight: TensorId,
    pub pre_norm_bias: TensorId,

    // Attention weights
    pub q_proj: TensorId,
    pub k_proj: TensorId,
    pub v_proj: TensorId,
    pub o_proj: TensorId,

    // QKV biases (ViT uses biases)
    pub q_bias: TensorId,
    pub k_bias: TensorId,
    pub v_bias: TensorId,
    pub o_bias: TensorId,

    // Pre-MLP LayerNorm
    pub post_attn_norm_weight: TensorId,
    pub post_attn_norm_bias: TensorId,

    // MLP weights
    pub mlp_fc1_weight: TensorId,
    pub mlp_fc1_bias: TensorId,
    pub mlp_fc2_weight: TensorId,
    pub mlp_fc2_bias: TensorId,
}

/// Full ViT model weights
pub struct ViTModelWeights {
    /// Patch embedding projection [patch_dim, hidden]
    /// patch_dim = channels * patch_size * patch_size
    pub patch_embed: TensorId,

    /// CLS token embedding [1, hidden]
    pub cls_token: TensorId,

    /// Position embeddings [num_patches + 1, hidden]
    pub position_embeddings: TensorId,

    /// Transformer layer weights
    pub layers: Vec<ViTLayerWeights>,

    /// Final LayerNorm
    pub final_norm_weight: TensorId,
    pub final_norm_bias: TensorId,
}

/// ViT decomposer
pub struct ViTDecomposer {
    config: ViTConfig,
}

impl ViTDecomposer {
    /// Create a new ViT decomposer
    pub fn new(config: ViTConfig) -> Self {
        Self { config }
    }

    /// Create CLIP ViT-L/14 (336px)
    pub fn clip_vit_l_14_336() -> Self {
        Self::new(ViTConfig::clip_vit_l_14_336())
    }

    /// Create CLIP ViT-L/14 (224px)
    pub fn clip_vit_l_14() -> Self {
        Self::new(ViTConfig::clip_vit_l_14())
    }

    /// Create SigLIP ViT
    pub fn siglip_vit_so400m_14() -> Self {
        Self::new(ViTConfig::siglip_vit_so400m_14())
    }

    /// Get config
    pub fn config(&self) -> &ViTConfig {
        &self.config
    }

    /// Decompose patch embedding
    /// Input: image [batch, channels, height, width]
    /// Output: patches [batch, num_patches, hidden]
    pub fn decompose_patch_embed(
        &self,
        builder: &mut GraphBuilder,
        image: TensorId,
        patch_embed_weight: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let num_patches = self.config.num_patches();
        let hidden = self.config.hidden_size;
        let patch_dim = self.config.num_channels
            * self.config.patch_size
            * self.config.patch_size;

        // Reshape image to patches: [batch, num_patches, patch_dim]
        let patches_shape = TensorShape::new(
            vec![batch_size, num_patches, patch_dim],
            DataType::F32,
        );
        let patches = builder.alloc_tensor(patches_shape);

        builder.add_op(
            MicroOpType::Im2Col {
                kernel_h: self.config.patch_size,
                kernel_w: self.config.patch_size,
                stride_h: self.config.patch_size,
                stride_w: self.config.patch_size,
                pad_h: 0,
                pad_w: 0,
            },
            vec![image],
            vec![patches],
            (batch_size * num_patches * patch_dim) as u64,
        )?;

        // Project patches: [batch, num_patches, hidden]
        let embedded_shape = TensorShape::new(
            vec![batch_size, num_patches, hidden],
            DataType::F32,
        );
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
            vec![patches, patch_embed_weight],
            vec![embedded],
            (2 * batch_size * num_patches * patch_dim * hidden) as u64,
        )?;

        Ok(embedded)
    }

    /// Add CLS token and position embeddings
    pub fn decompose_add_embeddings(
        &self,
        builder: &mut GraphBuilder,
        patch_embeddings: TensorId,
        cls_token: TensorId,
        position_embeddings: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let seq_len = self.config.seq_len();
        let hidden = self.config.hidden_size;

        // Concatenate CLS token with patch embeddings
        // [batch, 1, hidden] + [batch, num_patches, hidden] -> [batch, seq_len, hidden]
        let with_cls_shape = TensorShape::new(
            vec![batch_size, seq_len, hidden],
            DataType::F32,
        );
        let with_cls = builder.alloc_tensor(with_cls_shape.clone());

        builder.add_op(
            MicroOpType::Concat { axis: 1 },
            vec![cls_token, patch_embeddings],
            vec![with_cls],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Add position embeddings
        let output = builder.alloc_tensor(with_cls_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![with_cls, position_embeddings],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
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
    ) -> Result<TensorId> {
        let hidden = self.config.hidden_size;
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::LayerNorm {
                eps: self.config.layer_norm_eps,
                hidden_size: hidden,
            },
            vec![input, weight, bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose self-attention (non-causal for ViT)
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &ViTLayerWeights,
        batch_size: usize,
    ) -> Result<TensorId> {
        let seq_len = self.config.seq_len();
        let hidden = self.config.hidden_size;
        let num_heads = self.config.num_heads;
        let head_dim = hidden / num_heads;

        // Q, K, V projections
        let qkv_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);

        let q = builder.alloc_tensor(qkv_shape.clone());
        let k = builder.alloc_tensor(qkv_shape.clone());
        let v = builder.alloc_tensor(qkv_shape.clone());

        // Q projection + bias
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
            vec![input, weights.q_proj],
            vec![q],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let q_biased = builder.alloc_tensor(qkv_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![q, weights.q_bias],
            vec![q_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // K projection + bias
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
            vec![input, weights.k_proj],
            vec![k],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let k_biased = builder.alloc_tensor(qkv_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![k, weights.k_bias],
            vec![k_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // V projection + bias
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
            vec![input, weights.v_proj],
            vec![v],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let v_biased = builder.alloc_tensor(qkv_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![v, weights.v_bias],
            vec![v_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Non-causal attention (bidirectional for ViT)
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape.clone());

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: false, // Bidirectional for ViT
            },
            vec![q_biased, k_biased, v_biased],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection + bias
        let output = builder.alloc_tensor(attn_output_shape.clone());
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
            vec![attn_output, weights.o_proj],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        let output_biased = builder.alloc_tensor(attn_output_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![output, weights.o_bias],
            vec![output_biased],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output_biased)
    }

    /// Decompose MLP (GELU activation)
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &ViTLayerWeights,
        batch_size: usize,
    ) -> Result<TensorId> {
        let seq_len = self.config.seq_len();
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;

        // FC1 + bias
        let fc1_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let fc1 = builder.alloc_tensor(fc1_shape.clone());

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
            vec![input, weights.mlp_fc1_weight],
            vec![fc1],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        let fc1_biased = builder.alloc_tensor(fc1_shape.clone());
        builder.add_op(
            MicroOpType::BiasAdd { size: intermediate },
            vec![fc1, weights.mlp_fc1_bias],
            vec![fc1_biased],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // GELU activation (CLIP uses "quick GELU")
        let gelu_output = builder.alloc_tensor(fc1_shape);
        builder.add_op(
            MicroOpType::Gelu,
            vec![fc1_biased],
            vec![gelu_output],
            (batch_size * seq_len * intermediate) as u64,
        )?;

        // FC2 + bias
        let fc2_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let fc2 = builder.alloc_tensor(fc2_shape.clone());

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
            vec![gelu_output, weights.mlp_fc2_weight],
            vec![fc2],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        let output = builder.alloc_tensor(fc2_shape);
        builder.add_op(
            MicroOpType::BiasAdd { size: hidden },
            vec![fc2, weights.mlp_fc2_bias],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a single transformer layer
    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &ViTLayerWeights,
        batch_size: usize,
    ) -> Result<TensorId> {
        let seq_len = self.config.seq_len();
        let hidden = self.config.hidden_size;

        // Pre-attention LayerNorm
        let normed = self.decompose_layer_norm(
            builder,
            input,
            weights.pre_norm_weight,
            weights.pre_norm_bias,
            batch_size,
            seq_len,
        )?;

        // Attention
        let attn_output = self.decompose_attention(builder, normed, weights, batch_size)?;

        // First residual
        let residual1_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let residual1 = builder.alloc_tensor(residual1_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Pre-MLP LayerNorm
        let normed2 = self.decompose_layer_norm(
            builder,
            residual1,
            weights.post_attn_norm_weight,
            weights.post_attn_norm_bias,
            batch_size,
            seq_len,
        )?;

        // MLP
        let mlp_output = self.decompose_mlp(builder, normed2, weights, batch_size)?;

        // Second residual
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![residual1, mlp_output],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose full ViT model
    /// Returns hidden states for all patches (including CLS)
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        image: TensorId,
        weights: &ViTModelWeights,
        batch_size: usize,
    ) -> Result<TensorId> {
        // 1. Patch embedding
        let patch_embeddings = self.decompose_patch_embed(
            builder,
            image,
            weights.patch_embed,
            batch_size,
        )?;

        // 2. Add CLS token and position embeddings
        let hidden_states = self.decompose_add_embeddings(
            builder,
            patch_embeddings,
            weights.cls_token,
            weights.position_embeddings,
            batch_size,
        )?;

        // 3. Transformer layers
        let mut x = hidden_states;
        for layer_weights in &weights.layers {
            x = self.decompose_layer(builder, x, layer_weights, batch_size)?;
        }

        // 4. Final LayerNorm
        let seq_len = self.config.seq_len();
        let output = self.decompose_layer_norm(
            builder,
            x,
            weights.final_norm_weight,
            weights.final_norm_bias,
            batch_size,
            seq_len,
        )?;

        Ok(output)
    }

    /// Allocate weights for full ViT model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> ViTModelWeights {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let num_patches = self.config.num_patches();
        let seq_len = self.config.seq_len();
        let patch_dim = self.config.num_channels
            * self.config.patch_size
            * self.config.patch_size;

        // Patch embedding
        let patch_embed_shape = TensorShape::new(vec![patch_dim, hidden], DataType::F32);
        let patch_embed = builder.alloc_tensor(patch_embed_shape);

        // CLS token
        let cls_shape = TensorShape::new(vec![1, hidden], DataType::F32);
        let cls_token = builder.alloc_tensor(cls_shape);

        // Position embeddings
        let pos_shape = TensorShape::new(vec![seq_len, hidden], DataType::F32);
        let position_embeddings = builder.alloc_tensor(pos_shape);

        // Layers
        let mut layers = Vec::with_capacity(self.config.num_layers);
        for _ in 0..self.config.num_layers {
            layers.push(self.allocate_layer_weights(builder, hidden, intermediate));
        }

        // Final norm
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let final_norm_weight = builder.alloc_tensor(norm_shape.clone());
        let final_norm_bias = builder.alloc_tensor(norm_shape);

        ViTModelWeights {
            patch_embed,
            cls_token,
            position_embeddings,
            layers,
            final_norm_weight,
            final_norm_bias,
        }
    }

    fn allocate_layer_weights(
        &self,
        builder: &mut GraphBuilder,
        hidden: usize,
        intermediate: usize,
    ) -> ViTLayerWeights {
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let bias_shape = TensorShape::new(vec![hidden], DataType::F32);
        let fc1_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let fc1_bias_shape = TensorShape::new(vec![intermediate], DataType::F32);
        let fc2_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        ViTLayerWeights {
            pre_norm_weight: builder.alloc_tensor(norm_shape.clone()),
            pre_norm_bias: builder.alloc_tensor(norm_shape.clone()),
            q_proj: builder.alloc_tensor(proj_shape.clone()),
            k_proj: builder.alloc_tensor(proj_shape.clone()),
            v_proj: builder.alloc_tensor(proj_shape.clone()),
            o_proj: builder.alloc_tensor(proj_shape),
            q_bias: builder.alloc_tensor(bias_shape.clone()),
            k_bias: builder.alloc_tensor(bias_shape.clone()),
            v_bias: builder.alloc_tensor(bias_shape.clone()),
            o_bias: builder.alloc_tensor(bias_shape.clone()),
            post_attn_norm_weight: builder.alloc_tensor(norm_shape.clone()),
            post_attn_norm_bias: builder.alloc_tensor(norm_shape),
            mlp_fc1_weight: builder.alloc_tensor(fc1_shape),
            mlp_fc1_bias: builder.alloc_tensor(fc1_bias_shape),
            mlp_fc2_weight: builder.alloc_tensor(fc2_shape),
            mlp_fc2_bias: builder.alloc_tensor(bias_shape),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clip_vit_config() {
        let config = ViTConfig::clip_vit_l_14_336();

        assert_eq!(config.image_size, 336);
        assert_eq!(config.patch_size, 14);
        assert_eq!(config.num_patches(), 576); // 336/14 = 24, 24^2 = 576
        assert_eq!(config.seq_len(), 577); // patches + CLS
    }

    #[test]
    fn test_siglip_vit_config() {
        let config = ViTConfig::siglip_vit_so400m_14();

        assert_eq!(config.image_size, 384);
        assert_eq!(config.num_patches(), 729); // 384/14 = 27 (rounded), 27^2 = 729
    }

    #[test]
    fn test_vit_allocate_weights() {
        let decomposer = ViTDecomposer::clip_vit_l_14_336();
        let mut builder = GraphBuilder::new();

        let weights = decomposer.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 24);
    }
}
