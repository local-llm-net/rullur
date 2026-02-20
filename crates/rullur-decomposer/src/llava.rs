//! LLaVA multimodal decomposer
//!
//! LLaVA (Large Language and Vision Assistant) combines:
//! - CLIP ViT for vision encoding
//! - MLP projection layer to match LLM dimension
//! - LLaMA/Mistral/Vicuna as the language model
//!
//! Architecture flow:
//! 1. Image -> ViT -> vision features [batch, num_patches, vit_hidden]
//! 2. Vision features -> MLP projector -> [batch, num_patches, llm_hidden]
//! 3. Interleave projected features with text tokens
//! 4. Run through LLM

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::vit::{ViTConfig, ViTDecomposer, ViTModelWeights};

/// LLaVA configuration
#[derive(Debug, Clone)]
pub struct LLaVAConfig {
    /// Vision encoder config
    pub vision_config: ViTConfig,
    /// LLM hidden size
    pub llm_hidden_size: usize,
    /// Whether to use 2-layer MLP projector (LLaVA-1.5+) or linear (LLaVA-1.0)
    pub use_mlp_projector: bool,
    /// Projector intermediate size (for MLP)
    pub projector_intermediate_size: Option<usize>,
}

impl LLaVAConfig {
    /// LLaVA-1.5 7B (CLIP ViT-L/14 336px + Vicuna 7B)
    pub fn llava_1_5_7b() -> Self {
        Self {
            vision_config: ViTConfig::clip_vit_l_14_336(),
            llm_hidden_size: 4096,
            use_mlp_projector: true,
            projector_intermediate_size: Some(4096),
        }
    }

    /// LLaVA-1.5 13B
    pub fn llava_1_5_13b() -> Self {
        Self {
            vision_config: ViTConfig::clip_vit_l_14_336(),
            llm_hidden_size: 5120,
            use_mlp_projector: true,
            projector_intermediate_size: Some(5120),
        }
    }

    /// LLaVA-NeXT (SigLIP + improved training)
    pub fn llava_next_7b() -> Self {
        Self {
            vision_config: ViTConfig::siglip_vit_so400m_14(),
            llm_hidden_size: 4096,
            use_mlp_projector: true,
            projector_intermediate_size: Some(4096),
        }
    }

    /// LLaVA 1.0 (simple linear projection)
    pub fn llava_1_0_7b() -> Self {
        Self {
            vision_config: ViTConfig::clip_vit_l_14(),
            llm_hidden_size: 4096,
            use_mlp_projector: false,
            projector_intermediate_size: None,
        }
    }
}

/// LLaVA projector weights
#[derive(Debug, Clone)]
pub struct LLaVAProjectorWeights {
    /// First linear layer weight [vit_hidden, projector_intermediate or llm_hidden]
    pub linear1_weight: TensorId,
    /// First linear layer bias
    pub linear1_bias: TensorId,
    /// Second linear layer weight (only for MLP projector)
    pub linear2_weight: Option<TensorId>,
    /// Second linear layer bias (only for MLP projector)
    pub linear2_bias: Option<TensorId>,
}

/// Full LLaVA model weights
pub struct LLaVAModelWeights {
    /// Vision encoder weights
    pub vision: ViTModelWeights,
    /// Projector weights
    pub projector: LLaVAProjectorWeights,
    // LLM weights would be separate (LlamaModelWeights, etc.)
}

/// LLaVA decomposer
pub struct LLaVADecomposer {
    config: LLaVAConfig,
    vit: ViTDecomposer,
}

impl LLaVADecomposer {
    /// Create a new LLaVA decomposer
    pub fn new(config: LLaVAConfig) -> Self {
        let vit = ViTDecomposer::new(config.vision_config.clone());
        Self { config, vit }
    }

    /// Create LLaVA-1.5 7B
    pub fn llava_1_5_7b() -> Self {
        Self::new(LLaVAConfig::llava_1_5_7b())
    }

    /// Create LLaVA-1.5 13B
    pub fn llava_1_5_13b() -> Self {
        Self::new(LLaVAConfig::llava_1_5_13b())
    }

    /// Create LLaVA-NeXT 7B
    pub fn llava_next_7b() -> Self {
        Self::new(LLaVAConfig::llava_next_7b())
    }

    /// Get config
    pub fn config(&self) -> &LLaVAConfig {
        &self.config
    }

    /// Get ViT decomposer
    pub fn vit(&self) -> &ViTDecomposer {
        &self.vit
    }

    /// Decompose the MLP projector (LLaVA-1.5 style)
    /// Input: vision features [batch, num_patches, vit_hidden]
    /// Output: projected features [batch, num_patches, llm_hidden]
    pub fn decompose_projector(
        &self,
        builder: &mut GraphBuilder,
        vision_features: TensorId,
        weights: &LLaVAProjectorWeights,
        batch_size: usize,
    ) -> Result<TensorId> {
        let num_patches = self.config.vision_config.num_patches();
        let vit_hidden = self.config.vision_config.hidden_size;
        let llm_hidden = self.config.llm_hidden_size;

        if self.config.use_mlp_projector {
            // MLP projector: Linear -> GELU -> Linear
            let intermediate = self.config.projector_intermediate_size.unwrap_or(llm_hidden);

            // First linear
            let fc1_shape = TensorShape::new(
                vec![batch_size, num_patches, intermediate],
                DataType::F32,
            );
            let fc1 = builder.alloc_tensor(fc1_shape.clone());

            builder.add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: batch_size * num_patches,
                    n: intermediate,
                    k: vit_hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![vision_features, weights.linear1_weight],
                vec![fc1],
                (2 * batch_size * num_patches * vit_hidden * intermediate) as u64,
            )?;

            let fc1_biased = builder.alloc_tensor(fc1_shape.clone());
            builder.add_op(
                MicroOpType::BiasAdd { size: intermediate },
                vec![fc1, weights.linear1_bias],
                vec![fc1_biased],
                (batch_size * num_patches * intermediate) as u64,
            )?;

            // GELU activation
            let gelu_output = builder.alloc_tensor(fc1_shape);
            builder.add_op(
                MicroOpType::Gelu,
                vec![fc1_biased],
                vec![gelu_output],
                (batch_size * num_patches * intermediate) as u64,
            )?;

            // Second linear
            let fc2_shape = TensorShape::new(
                vec![batch_size, num_patches, llm_hidden],
                DataType::F32,
            );
            let fc2 = builder.alloc_tensor(fc2_shape.clone());

            builder.add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: batch_size * num_patches,
                    n: llm_hidden,
                    k: intermediate,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![gelu_output, weights.linear2_weight.unwrap()],
                vec![fc2],
                (2 * batch_size * num_patches * intermediate * llm_hidden) as u64,
            )?;

            let output = builder.alloc_tensor(fc2_shape);
            builder.add_op(
                MicroOpType::BiasAdd { size: llm_hidden },
                vec![fc2, weights.linear2_bias.unwrap()],
                vec![output],
                (batch_size * num_patches * llm_hidden) as u64,
            )?;

            Ok(output)
        } else {
            // Simple linear projector (LLaVA-1.0)
            let output_shape = TensorShape::new(
                vec![batch_size, num_patches, llm_hidden],
                DataType::F32,
            );
            let proj = builder.alloc_tensor(output_shape.clone());

            builder.add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: batch_size * num_patches,
                    n: llm_hidden,
                    k: vit_hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![vision_features, weights.linear1_weight],
                vec![proj],
                (2 * batch_size * num_patches * vit_hidden * llm_hidden) as u64,
            )?;

            let output = builder.alloc_tensor(output_shape);
            builder.add_op(
                MicroOpType::BiasAdd { size: llm_hidden },
                vec![proj, weights.linear1_bias],
                vec![output],
                (batch_size * num_patches * llm_hidden) as u64,
            )?;

            Ok(output)
        }
    }

    /// Decompose vision encoding pipeline
    /// Takes raw image and produces projected features ready for LLM
    pub fn decompose_vision_encoding(
        &self,
        builder: &mut GraphBuilder,
        image: TensorId,
        vision_weights: &ViTModelWeights,
        projector_weights: &LLaVAProjectorWeights,
        batch_size: usize,
    ) -> Result<TensorId> {
        // 1. Run ViT to get vision features
        let vision_features = self.vit.decompose_model(
            builder,
            image,
            vision_weights,
            batch_size,
        )?;

        // 2. For LLaVA, we typically skip the CLS token and use all patch tokens
        // The vision features are [batch, num_patches + 1, vit_hidden]
        // We need [batch, num_patches, vit_hidden]
        // For simplicity, we'll use all tokens including CLS
        // (In practice, LLaVA-1.5 uses select_feature='patch' to skip CLS)

        // 3. Project to LLM dimension
        let projected = self.decompose_projector(
            builder,
            vision_features,
            projector_weights,
            batch_size,
        )?;

        Ok(projected)
    }

    /// Allocate projector weights
    pub fn allocate_projector_weights(
        &self,
        builder: &mut GraphBuilder,
    ) -> LLaVAProjectorWeights {
        let vit_hidden = self.config.vision_config.hidden_size;
        let llm_hidden = self.config.llm_hidden_size;

        if self.config.use_mlp_projector {
            let intermediate = self.config.projector_intermediate_size.unwrap_or(llm_hidden);

            let linear1_weight_shape = TensorShape::new(
                vec![vit_hidden, intermediate],
                DataType::F32,
            );
            let linear1_bias_shape = TensorShape::new(vec![intermediate], DataType::F32);
            let linear2_weight_shape = TensorShape::new(
                vec![intermediate, llm_hidden],
                DataType::F32,
            );
            let linear2_bias_shape = TensorShape::new(vec![llm_hidden], DataType::F32);

            LLaVAProjectorWeights {
                linear1_weight: builder.alloc_tensor(linear1_weight_shape),
                linear1_bias: builder.alloc_tensor(linear1_bias_shape),
                linear2_weight: Some(builder.alloc_tensor(linear2_weight_shape)),
                linear2_bias: Some(builder.alloc_tensor(linear2_bias_shape)),
            }
        } else {
            let linear1_weight_shape = TensorShape::new(
                vec![vit_hidden, llm_hidden],
                DataType::F32,
            );
            let linear1_bias_shape = TensorShape::new(vec![llm_hidden], DataType::F32);

            LLaVAProjectorWeights {
                linear1_weight: builder.alloc_tensor(linear1_weight_shape),
                linear1_bias: builder.alloc_tensor(linear1_bias_shape),
                linear2_weight: None,
                linear2_bias: None,
            }
        }
    }

    /// Allocate all LLaVA-specific weights (vision + projector)
    pub fn allocate_vision_weights(&self, builder: &mut GraphBuilder) -> LLaVAModelWeights {
        let vision = self.vit.allocate_weights(builder);
        let projector = self.allocate_projector_weights(builder);

        LLaVAModelWeights { vision, projector }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llava_1_5_config() {
        let config = LLaVAConfig::llava_1_5_7b();

        assert_eq!(config.vision_config.image_size, 336);
        assert_eq!(config.llm_hidden_size, 4096);
        assert!(config.use_mlp_projector);
    }

    #[test]
    fn test_llava_decomposer() {
        let decomposer = LLaVADecomposer::llava_1_5_7b();
        let mut builder = GraphBuilder::new();

        let weights = decomposer.allocate_vision_weights(&mut builder);

        // Vision encoder layers
        assert_eq!(weights.vision.layers.len(), 24);

        // MLP projector has 2 linear layers
        assert!(weights.projector.linear2_weight.is_some());
    }

    #[test]
    fn test_llava_1_0_linear_projector() {
        let config = LLaVAConfig::llava_1_0_7b();
        let decomposer = LLaVADecomposer::new(config);
        let mut builder = GraphBuilder::new();

        let weights = decomposer.allocate_vision_weights(&mut builder);

        // LLaVA 1.0 uses simple linear projection
        assert!(weights.projector.linear2_weight.is_none());
    }

    #[test]
    fn test_llava_next_siglip() {
        let decomposer = LLaVADecomposer::llava_next_7b();

        // LLaVA-NeXT uses SigLIP
        assert_eq!(decomposer.config().vision_config.image_size, 384);
        assert_eq!(decomposer.config().vision_config.num_layers, 27);
    }
}
