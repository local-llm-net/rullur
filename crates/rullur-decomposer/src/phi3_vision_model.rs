//! Full Phi3Vision model decomposition

use crate::graph::GraphBuilder;
use crate::phi3_vision::{
    Phi3VisionConfig, Phi3VisionDecomposer, Phi3VisionEncoderLayerWeights,
    Phi3VisionEncoderWeights, Phi3VisionLLMLayerWeights, Phi3VisionProjectionWeights,
};
use rullur_core::{DataType, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Phi3Vision model weights
pub struct Phi3VisionModelWeights {
    /// Vision encoder weights
    pub vision: Phi3VisionEncoderWeights,
    /// Projection weights
    pub projection: Phi3VisionProjectionWeights,
    /// Language model token embeddings
    pub embed_tokens: TensorId,
    /// Language model layers
    pub llm_layers: Vec<Phi3VisionLLMLayerWeights>,
    /// Language model final norm
    pub llm_norm: TensorId,
    /// LM head
    pub lm_head: TensorId,
}

/// Full Phi3Vision model decomposer
pub struct Phi3VisionModel {
    metadata: ModelMetadata,
    decomposer: Phi3VisionDecomposer,
}

impl Phi3VisionModel {
    /// Create a new Phi3Vision model
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = Phi3VisionDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: Phi3VisionConfig) -> Self {
        let decomposer = Phi3VisionDecomposer::with_config(metadata.clone(), config);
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
    pub fn config(&self) -> &Phi3VisionConfig {
        self.decomposer.config()
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> Phi3VisionModelWeights {
        let config = self.decomposer.config();
        let vision_hidden = config.vision_hidden;
        let vision_intermediate = config.vision_intermediate;
        let llm_hidden = config.llm_hidden;
        let llm_intermediate = config.llm_intermediate;
        let num_patches = (config.image_size / config.patch_size).pow(2);
        let num_kv_heads = config.llm_kv_heads;
        let head_dim = llm_hidden / config.llm_heads;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_dim = llm_hidden + 2 * kv_dim;

        // Vision encoder weights
        let vision = Phi3VisionEncoderWeights {
            patch_embed: builder.alloc_tensor(TensorShape::new(
                vec![config.patch_size * config.patch_size * 3, vision_hidden],
                DataType::F32,
            )),
            pos_embed: builder.alloc_tensor(TensorShape::new(
                vec![1, num_patches + 1, vision_hidden],
                DataType::F32,
            )),
            layers: (0..config.num_vision_layers)
                .map(|_| Phi3VisionEncoderLayerWeights {
                    ln_1: builder
                        .alloc_tensor(TensorShape::new(vec![vision_hidden], DataType::F32)),
                    qkv: builder.alloc_tensor(TensorShape::new(
                        vec![vision_hidden, 3 * vision_hidden],
                        DataType::F32,
                    )),
                    out_proj: builder.alloc_tensor(TensorShape::new(
                        vec![vision_hidden, vision_hidden],
                        DataType::F32,
                    )),
                    ln_2: builder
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

        // Projection weights
        let projection = Phi3VisionProjectionWeights {
            weight: builder.alloc_tensor(TensorShape::new(
                vec![vision_hidden, llm_hidden],
                DataType::F32,
            )),
            glb_gn: builder.alloc_tensor(TensorShape::new(vec![vision_hidden], DataType::F32)),
            sub_gn: builder.alloc_tensor(TensorShape::new(vec![vision_hidden], DataType::F32)),
        };

        // Language model weights
        let embed_tokens = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, llm_hidden],
            DataType::F32,
        ));

        let llm_layers: Vec<Phi3VisionLLMLayerWeights> = (0..self.metadata.num_layers)
            .map(|_| Phi3VisionLLMLayerWeights {
                input_layernorm: builder
                    .alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32)),
                qkv_proj: builder
                    .alloc_tensor(TensorShape::new(vec![llm_hidden, qkv_dim], DataType::F32)),
                o_proj: builder.alloc_tensor(TensorShape::new(
                    vec![llm_hidden, llm_hidden],
                    DataType::F32,
                )),
                post_attention_layernorm: builder
                    .alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32)),
                gate_up_proj: builder.alloc_tensor(TensorShape::new(
                    vec![llm_hidden, 2 * llm_intermediate],
                    DataType::F32,
                )),
                down_proj: builder.alloc_tensor(TensorShape::new(
                    vec![llm_intermediate, llm_hidden],
                    DataType::F32,
                )),
            })
            .collect();

        let llm_norm = builder.alloc_tensor(TensorShape::new(vec![llm_hidden], DataType::F32));
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![llm_hidden, self.metadata.vocab_size],
            DataType::F32,
        ));

        Phi3VisionModelWeights {
            vision,
            projection,
            embed_tokens,
            llm_layers,
            llm_norm,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &Phi3VisionModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Vision weights
        ids.push(weights.vision.patch_embed);
        ids.push(weights.vision.pos_embed);
        for layer in &weights.vision.layers {
            ids.push(layer.ln_1);
            ids.push(layer.qkv);
            ids.push(layer.out_proj);
            ids.push(layer.ln_2);
            ids.push(layer.fc1);
            ids.push(layer.fc2);
        }
        ids.push(weights.vision.norm);

        // Projection weights
        ids.push(weights.projection.weight);
        ids.push(weights.projection.glb_gn);
        ids.push(weights.projection.sub_gn);

        // LLM weights
        ids.push(weights.embed_tokens);
        for layer in &weights.llm_layers {
            ids.push(layer.input_layernorm);
            ids.push(layer.qkv_proj);
            ids.push(layer.o_proj);
            ids.push(layer.post_attention_layernorm);
            ids.push(layer.gate_up_proj);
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
        };

        let model = Phi3VisionModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.vision.layers.len(), 24);
        assert_eq!(weights.llm_layers.len(), 32);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // Vision: 2 + 24*6 + 1 = 147
        // Projection: 3
        // LLM: 1 + 32*6 + 2 = 195
        // Total: 345
        assert_eq!(weight_ids.len(), 345);
    }
}
