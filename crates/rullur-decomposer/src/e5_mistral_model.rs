//! Full E5-Mistral embedding model decomposition

use crate::e5_mistral::E5MistralDecomposer;
use crate::graph::GraphBuilder;
use crate::mistral::TransformerLayerWeights;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full E5-Mistral model weights (same as Mistral)
pub struct E5MistralModelWeights {
    /// Token embeddings
    pub token_embeddings: TensorId,
    /// Layer weights
    pub layers: Vec<TransformerLayerWeights>,
    /// Final norm
    pub final_norm: TensorId,
}

/// Full E5-Mistral model decomposer
pub struct E5MistralModel {
    metadata: ModelMetadata,
    decomposer: E5MistralDecomposer,
}

impl E5MistralModel {
    /// Create a new E5-Mistral model
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = E5MistralDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose the full model for embeddings
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &E5MistralModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let mistral = self.decomposer.mistral_decomposer();

        // 1. Token embedding lookup
        let emb_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let embeddings = builder.alloc_tensor(emb_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: hidden,
            },
            vec![token_ids, weights.token_embeddings],
            vec![embeddings],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // 2. Pass through all layers
        let mut x = embeddings;
        for layer_weights in &weights.layers {
            x = mistral.decompose_transformer_layer(
                builder,
                x,
                layer_weights,
                batch_size,
                seq_len,
            )?;
        }

        // 3. Final normalization
        x = mistral.decompose_rms_norm(builder, x, weights.final_norm, batch_size, seq_len)?;

        // 4. Last token pooling
        x = self
            .decomposer
            .decompose_last_token_pooling(builder, x, batch_size)?;

        // 5. L2 normalize
        let output = self
            .decomposer
            .decompose_l2_normalize(builder, x, batch_size)?;

        Ok(output)
    }

    /// Allocate weights
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> E5MistralModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / self.metadata.num_heads;
        let kv_dim = num_kv_heads * head_dim;

        let token_embeddings = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, hidden],
            DataType::F32,
        ));

        let layers: Vec<TransformerLayerWeights> = (0..self.metadata.num_layers)
            .map(|_| TransformerLayerWeights {
                attn_norm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                q_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                k_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, kv_dim], DataType::F32)),
                v_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, kv_dim], DataType::F32)),
                o_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                mlp_norm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                gate_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                up_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                down_weight: builder
                    .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
            })
            .collect();

        let final_norm = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        E5MistralModelWeights {
            token_embeddings,
            layers,
            final_norm,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &E5MistralModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.attn_norm_weight);
            ids.push(layer.q_weight);
            ids.push(layer.k_weight);
            ids.push(layer.v_weight);
            ids.push(layer.o_weight);
            ids.push(layer.mlp_norm_weight);
            ids.push(layer.gate_weight);
            ids.push(layer.up_weight);
            ids.push(layer.down_weight);
        }

        ids.push(weights.final_norm);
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
            architecture: ModelArchitecture::E5Mistral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32000,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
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

        let model = E5MistralModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 32);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (9 per layer * 32) + final_norm = 1 + 288 + 1 = 290
        assert_eq!(weight_ids.len(), 290);
    }
}
