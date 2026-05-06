//! Full BGE embedding model decomposition

use crate::bge::{BgeDecomposer, BgeLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

/// BGE embedding weights
pub struct BgeEmbeddingWeights {
    /// Word embeddings
    pub word_embeddings: TensorId,
    /// Position embeddings
    pub position_embeddings: TensorId,
    /// Token type embeddings
    pub token_type_embeddings: TensorId,
    /// LayerNorm weight
    pub norm_weight: TensorId,
    /// LayerNorm bias
    pub norm_bias: TensorId,
}

/// Full BGE model weights
pub struct BgeModelWeights {
    /// Embedding weights
    pub embeddings: BgeEmbeddingWeights,
    /// Encoder layer weights
    pub layers: Vec<BgeLayerWeights>,
    /// Pooler weight
    pub pooler_weight: TensorId,
    /// Pooler bias
    pub pooler_bias: TensorId,
}

/// Full BGE model decomposer
pub struct BgeModel {
    metadata: ModelMetadata,
    decomposer: BgeDecomposer,
}

impl BgeModel {
    /// Create a new BGE model
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = BgeDecomposer::new(metadata.clone());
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
        weights: &BgeModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Token embedding lookup
        let emb_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let word_emb = builder.alloc_tensor(emb_shape.clone());

        builder.add_op(
            MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: hidden,
            },
            vec![token_ids, weights.embeddings.word_embeddings],
            vec![word_emb],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // 2. Add position and token type embeddings (simplified)
        let combined_emb = builder.alloc_tensor(emb_shape.clone());
        builder.add_op(
            rullur_micro_ops::MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![word_emb, weights.embeddings.position_embeddings],
            vec![combined_emb],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // 3. Embedding LayerNorm
        let normed_emb = builder.alloc_tensor(emb_shape);
        builder.add_op(
            MicroOpType::LayerNorm {
                hidden_size: hidden,
                eps: 1e-12,
            },
            vec![
                combined_emb,
                weights.embeddings.norm_weight,
                weights.embeddings.norm_bias,
            ],
            vec![normed_emb],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // 4. Pass through all encoder layers
        let mut x = normed_emb;
        for layer_weights in &weights.layers {
            x = self.decomposer.decompose_encoder_layer(
                builder,
                x,
                layer_weights,
                batch_size,
                seq_len,
            )?;
        }

        // 5. CLS pooling
        x = self
            .decomposer
            .decompose_cls_pooling(builder, x, batch_size)?;

        // 6. L2 normalize
        let output = self
            .decomposer
            .decompose_l2_normalize(builder, x, batch_size)?;

        Ok(output)
    }

    /// Allocate weights
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> BgeModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        let embeddings = BgeEmbeddingWeights {
            word_embeddings: builder.alloc_tensor(TensorShape::new(
                vec![self.metadata.vocab_size, hidden],
                DataType::F32,
            )),
            position_embeddings: builder.alloc_tensor(TensorShape::new(
                vec![self.metadata.max_seq_len, hidden],
                DataType::F32,
            )),
            token_type_embeddings: builder.alloc_tensor(TensorShape::new(
                vec![2, hidden], // BERT has 2 token types
                DataType::F32,
            )),
            norm_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            norm_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
        };

        let layers: Vec<BgeLayerWeights> = (0..self.metadata.num_layers)
            .map(|_| BgeLayerWeights {
                query_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                query_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                key_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                key_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                value_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                value_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                attn_output_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                attn_output_bias: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                attn_norm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                attn_norm_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                intermediate_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                intermediate_bias: builder
                    .alloc_tensor(TensorShape::new(vec![intermediate], DataType::F32)),
                output_weight: builder
                    .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
                output_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                output_norm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                output_norm_bias: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
            })
            .collect();

        let pooler_weight =
            builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32));
        let pooler_bias = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        BgeModelWeights {
            embeddings,
            layers,
            pooler_weight,
            pooler_bias,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &BgeModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Embedding weights
        ids.push(weights.embeddings.word_embeddings);
        ids.push(weights.embeddings.position_embeddings);
        ids.push(weights.embeddings.token_type_embeddings);
        ids.push(weights.embeddings.norm_weight);
        ids.push(weights.embeddings.norm_bias);

        // Layer weights
        for layer in &weights.layers {
            ids.push(layer.query_weight);
            ids.push(layer.query_bias);
            ids.push(layer.key_weight);
            ids.push(layer.key_bias);
            ids.push(layer.value_weight);
            ids.push(layer.value_bias);
            ids.push(layer.attn_output_weight);
            ids.push(layer.attn_output_bias);
            ids.push(layer.attn_norm_weight);
            ids.push(layer.attn_norm_bias);
            ids.push(layer.intermediate_weight);
            ids.push(layer.intermediate_bias);
            ids.push(layer.output_weight);
            ids.push(layer.output_bias);
            ids.push(layer.output_norm_weight);
            ids.push(layer.output_norm_bias);
        }

        // Pooler weights
        ids.push(weights.pooler_weight);
        ids.push(weights.pooler_bias);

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
            architecture: ModelArchitecture::Bge,
            num_layers: 12,
            hidden_size: 768,
            intermediate_size: 3072,
            num_heads: 12,
            num_kv_heads: 12,
            vocab_size: 30522,
            max_seq_len: 512,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-12,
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
            eos_token_id: None,
        };

        let model = BgeModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 12);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // embeddings (5) + (16 per layer * 12) + pooler (2) = 5 + 192 + 2 = 199
        assert_eq!(weight_ids.len(), 199);
    }
}
