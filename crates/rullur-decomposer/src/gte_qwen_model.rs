//! Full GTE-Qwen embedding model decomposition

use crate::graph::GraphBuilder;
use crate::gte_qwen::GteQwenDecomposer;
use crate::qwen::QwenLayerWeights;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full GTE-Qwen model weights (same as Qwen)
pub struct GteQwenModelWeights {
    /// Token embeddings
    pub token_embeddings: TensorId,
    /// Layer weights
    pub layers: Vec<QwenLayerWeights>,
    /// Final norm
    pub final_norm: TensorId,
}

/// Full GTE-Qwen model decomposer
pub struct GteQwenModel {
    metadata: ModelMetadata,
    decomposer: GteQwenDecomposer,
}

impl GteQwenModel {
    /// Create a new GTE-Qwen model
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = GteQwenDecomposer::new(metadata.clone());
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
        weights: &GteQwenModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let qwen = self.decomposer.qwen_decomposer();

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
            x = qwen.decompose_transformer_layer(builder, x, layer_weights, batch_size, seq_len)?;
        }

        // 3. Final normalization
        x = qwen.decompose_rms_norm(builder, x, weights.final_norm, batch_size, seq_len)?;

        // 4. Mean pooling
        x = self
            .decomposer
            .decompose_mean_pooling(builder, x, batch_size, seq_len)?;

        // 5. L2 normalize
        let output = self
            .decomposer
            .decompose_l2_normalize(builder, x, batch_size)?;

        Ok(output)
    }

    /// Allocate weights
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> GteQwenModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        let token_embeddings = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, hidden],
            DataType::F32,
        ));

        let layers: Vec<QwenLayerWeights> = (0..self.metadata.num_layers)
            .map(|_| QwenLayerWeights {
                attn_norm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                q_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                q_bias: Some(builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32))),
                k_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                k_bias: Some(builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32))),
                v_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                v_bias: Some(builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32))),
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

        GteQwenModelWeights {
            token_embeddings,
            layers,
            final_norm,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &GteQwenModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.attn_norm_weight);
            ids.push(layer.q_weight);
            if let Some(bias) = layer.q_bias {
                ids.push(bias);
            }
            ids.push(layer.k_weight);
            if let Some(bias) = layer.k_bias {
                ids.push(bias);
            }
            ids.push(layer.v_weight);
            if let Some(bias) = layer.v_bias {
                ids.push(bias);
            }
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
            architecture: ModelArchitecture::GteQwen,
            num_layers: 24,
            hidden_size: 1024,
            intermediate_size: 2816,
            num_heads: 16,
            num_kv_heads: 16,
            vocab_size: 151936,
            max_seq_len: 8192,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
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

        let model = GteQwenModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 24);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (12 per layer with 3 biases * 24) + final_norm = 1 + (12*24) + 1 = 290
        // Actually: token_emb + (attn_norm + q + q_bias + k + k_bias + v + v_bias + o + mlp_norm + gate + up + down) * 24 + final_norm
        // = 1 + (12 * 24) + 1 = 290
        assert_eq!(weight_ids.len(), 290);
    }
}
