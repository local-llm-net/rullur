//! Full InternVL model decomposition
//!
//! InternVL combines vision encoder, projector, and language model.

use crate::graph::GraphBuilder;
use crate::internvl::{
    InternVLConfig, InternVLDecomposer, InternVLLLMLayerWeights, InternVLProjectorWeights,
    InternVLVisionLayerWeights, InternVLVisionWeights,
};
use rullur_core::{DataType, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full InternVL model weights
pub struct InternVLModelWeights {
    /// Vision encoder weights
    pub vision: InternVLVisionWeights,
    /// Projector weights
    pub projector: InternVLProjectorWeights,
    /// Language model token embeddings
    pub embed_tokens: TensorId,
    /// Language model layers
    pub llm_layers: Vec<InternVLLLMLayerWeights>,
    /// Language model final norm
    pub llm_norm: TensorId,
    /// LM head
    pub lm_head: TensorId,
}

/// Full InternVL model decomposer
pub struct InternVLModel {
    metadata: ModelMetadata,
    decomposer: InternVLDecomposer,
}

impl InternVLModel {
    /// Create a new InternVL model
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = InternVLDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: InternVLConfig) -> Self {
        let decomposer = InternVLDecomposer::with_config(metadata.clone(), config);
        Self {
            metadata,
            decomposer,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get config
    pub fn config(&self) -> &InternVLConfig {
        self.decomposer.config()
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> InternVLModelWeights {
        let config = self.decomposer.config();
        let vision_hidden = config.vision_hidden;
        let vision_intermediate = config.vision_intermediate;
        let llm_hidden = config.llm_hidden;
        let llm_intermediate = config.llm_intermediate;
        let num_patches = (config.image_size / config.patch_size).pow(2);

        // Vision encoder weights
        let vision = InternVLVisionWeights {
            patch_embed: builder.alloc_tensor(TensorShape::new(
                vec![config.patch_size * config.patch_size * 3, vision_hidden],
                DataType::F32,
            )),
            pos_embed: builder.alloc_tensor(TensorShape::new(
                vec![1, num_patches + 1, vision_hidden],
                DataType::F32,
            )),
            cls_token: builder
                .alloc_tensor(TensorShape::new(vec![1, 1, vision_hidden], DataType::F32)),
            layers: (0..config.num_vision_layers)
                .map(|_| InternVLVisionLayerWeights {
                    norm1: builder
                        .alloc_tensor(TensorShape::new(vec![vision_hidden], DataType::F32)),
                    qkv: builder.alloc_tensor(TensorShape::new(
                        vec![vision_hidden, 3 * vision_hidden],
                        DataType::F32,
                    )),
                    proj: builder.alloc_tensor(TensorShape::new(
                        vec![vision_hidden, vision_hidden],
                        DataType::F32,
                    )),
                    norm2: builder
                        .alloc_tensor(TensorShape::new(vec![vision_hidden], DataType::F32)),
                    fc1: builder.alloc_tensor(TensorShape::new(
                        vec![vision_hidden, vision_intermediate],
                        DataType::F32,
                    )),
                    fc2: builder.alloc_tensor(TensorShape::new(
                        vec![vision_intermediate, vision_hidden],
                        DataType::F32,
                    )),
                })
                .collect(),
            norm: builder.alloc_tensor(TensorShape::new(vec![vision_hidden], DataType::F32)),
        };

        // Projector weights
        let projector = InternVLProjectorWeights {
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

        // Language model weights
        let embed_tokens = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, llm_hidden],
            DataType::F32,
        ));

        let llm_layers: Vec<InternVLLLMLayerWeights> = (0..self.metadata.num_layers)
            .map(|_| {
                let kv_hidden = config.llm_kv_heads * (llm_hidden / config.llm_heads);
                InternVLLLMLayerWeights {
                    input_layernorm: builder
                        .alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32)),
                    q_proj: builder.alloc_tensor(TensorShape::new(
                        vec![llm_hidden, llm_hidden],
                        DataType::F32,
                    )),
                    k_proj: builder
                        .alloc_tensor(TensorShape::new(vec![llm_hidden, kv_hidden], DataType::F32)),
                    v_proj: builder
                        .alloc_tensor(TensorShape::new(vec![llm_hidden, kv_hidden], DataType::F32)),
                    o_proj: builder.alloc_tensor(TensorShape::new(
                        vec![llm_hidden, llm_hidden],
                        DataType::F32,
                    )),
                    post_attention_layernorm: builder
                        .alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32)),
                    gate_proj: builder.alloc_tensor(TensorShape::new(
                        vec![llm_hidden, llm_intermediate],
                        DataType::F32,
                    )),
                    up_proj: builder.alloc_tensor(TensorShape::new(
                        vec![llm_hidden, llm_intermediate],
                        DataType::F32,
                    )),
                    down_proj: builder.alloc_tensor(TensorShape::new(
                        vec![llm_intermediate, llm_hidden],
                        DataType::F32,
                    )),
                }
            })
            .collect();

        let llm_norm = builder.alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32));
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![llm_hidden, self.metadata.vocab_size],
            DataType::F32,
        ));

        InternVLModelWeights {
            vision,
            projector,
            embed_tokens,
            llm_layers,
            llm_norm,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &InternVLModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Vision weights
        ids.push(weights.vision.patch_embed);
        ids.push(weights.vision.pos_embed);
        ids.push(weights.vision.cls_token);
        for layer in &weights.vision.layers {
            ids.push(layer.norm1);
            ids.push(layer.qkv);
            ids.push(layer.proj);
            ids.push(layer.norm2);
            ids.push(layer.fc1);
            ids.push(layer.fc2);
        }
        ids.push(weights.vision.norm);

        // Projector weights
        ids.push(weights.projector.linear1_weight);
        ids.push(weights.projector.linear1_bias);
        ids.push(weights.projector.linear2_weight);
        ids.push(weights.projector.linear2_bias);

        // LLM weights
        ids.push(weights.embed_tokens);
        for layer in &weights.llm_layers {
            ids.push(layer.input_layernorm);
            ids.push(layer.q_proj);
            ids.push(layer.k_proj);
            ids.push(layer.v_proj);
            ids.push(layer.o_proj);
            ids.push(layer.post_attention_layernorm);
            ids.push(layer.gate_proj);
            ids.push(layer.up_proj);
            ids.push(layer.down_proj);
        }
        ids.push(weights.llm_norm);
        ids.push(weights.lm_head);

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights() {
        let metadata = ModelMetadata {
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
        };

        let model = InternVLModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.vision.layers.len(), 24);
        assert_eq!(weights.llm_layers.len(), 32);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // Vision: 3 + 24*6 + 1 = 148
        // Projector: 4
        // LLM: 1 + 32*9 + 1 + 1 = 291
        // Total: 443
        assert_eq!(weight_ids.len(), 443);
    }
}
