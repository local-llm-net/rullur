//! Full MPT model decomposition
//!
//! Supports MPT with ALiBi positional encoding.

use crate::graph::GraphBuilder;
use crate::mpt::{MptDecomposer, MptLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full MPT model weights
pub struct MptModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<MptLayerWeights>,

    /// Final norm weight [hidden_size]
    pub final_norm_weight: TensorId,

    /// LM head weights [hidden_size, vocab_size] (optional if tied)
    pub lm_head: Option<TensorId>,
}

/// Full MPT model decomposer
pub struct MptModel {
    metadata: ModelMetadata,
    decomposer: MptDecomposer,
    tie_word_embeddings: bool,
}

impl MptModel {
    /// Create a new MPT model decomposer
    pub fn new(metadata: ModelMetadata, tie_word_embeddings: bool) -> Self {
        let decomposer = MptDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
            tie_word_embeddings,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose the full MPT model
    ///
    /// Input: token_ids [batch_size, seq_len]
    /// Output: logits [batch_size, seq_len, vocab_size]
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &MptModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Embedding lookup
        let embeddings_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.hidden_size],
            DataType::F32,
        );
        let embeddings = builder.alloc_tensor(embeddings_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: self.metadata.hidden_size,
            },
            vec![token_ids, weights.token_embeddings],
            vec![embeddings],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        // 2. Pass through all transformer layers
        let mut x = embeddings;
        for layer_weights in &weights.layers {
            x = self.decomposer.decompose_transformer_layer(
                builder,
                x,
                layer_weights,
                batch_size,
                seq_len,
            )?;
        }

        // 3. Final normalization
        x = self.decomposer.decompose_layer_norm_no_bias(
            builder,
            x,
            weights.final_norm_weight,
            batch_size,
            seq_len,
        )?;

        // 4. LM head projection
        let lm_head_output_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.vocab_size],
            DataType::F32,
        );
        let logits = builder.alloc_tensor(lm_head_output_shape);

        // Use LM head or tied embeddings
        let lm_weight = weights.lm_head.unwrap_or(weights.token_embeddings);

        builder.add_op(
            rullur_micro_ops::MicroOpType::Gemm {
                trans_a: false,
                trans_b: !self.tie_word_embeddings, // Transpose if using tied embeddings
                m: batch_size * seq_len,
                n: self.metadata.vocab_size,
                k: self.metadata.hidden_size,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![x, lm_weight],
            vec![logits],
            (2 * batch_size * seq_len * self.metadata.hidden_size * self.metadata.vocab_size)
                as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> MptModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Token embeddings
        let token_embeddings = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, hidden],
            DataType::F32,
        ));

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(MptLayerWeights {
                norm_1_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                wqkv_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, 3 * hidden], DataType::F32)),
                out_proj_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                norm_2_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                ffn_up_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                ffn_down_weight: builder
                    .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
            });
        }

        // Final norm
        let final_norm_weight = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        // LM head (only if not tied)
        let lm_head = if self.tie_word_embeddings {
            None
        } else {
            Some(builder.alloc_tensor(TensorShape::new(
                vec![hidden, self.metadata.vocab_size],
                DataType::F32,
            )))
        };

        MptModelWeights {
            token_embeddings,
            layers,
            final_norm_weight,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &MptModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.norm_1_weight);
            ids.push(layer.wqkv_weight);
            ids.push(layer.out_proj_weight);
            ids.push(layer.norm_2_weight);
            ids.push(layer.ffn_up_weight);
            ids.push(layer.ffn_down_weight);
        }

        ids.push(weights.final_norm_weight);
        if let Some(lm_head) = weights.lm_head {
            ids.push(lm_head);
        }

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn mpt_7b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Mpt,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 16384,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 50432,
            max_seq_len: 2048,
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
    fn test_allocate_weights_tied() {
        let metadata = mpt_7b_metadata();
        let model = MptModel::new(metadata, true);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 32);
        assert!(weights.lm_head.is_none()); // Tied embeddings

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (6 per layer * 32) + final_norm = 194 (no separate lm_head)
        assert_eq!(weight_ids.len(), 194);
    }

    #[test]
    fn test_allocate_weights_untied() {
        let metadata = mpt_7b_metadata();
        let model = MptModel::new(metadata, false);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert!(weights.lm_head.is_some()); // Separate LM head

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (6 per layer * 32) + final_norm + lm_head = 195
        assert_eq!(weight_ids.len(), 195);
    }

    #[test]
    fn test_decompose_model() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::Mpt,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 256,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: 1000,
            max_seq_len: 128,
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

        let model = MptModel::new(metadata, true);
        let mut builder = GraphBuilder::new();

        // Allocate input and weights
        let batch_size = 1;
        let seq_len = 16;
        let input_shape = TensorShape::new(vec![batch_size, seq_len], DataType::F32);
        let token_ids = builder.alloc_tensor(input_shape);

        let weights = model.allocate_weights(&mut builder);

        let _logits = model
            .decompose_model(&mut builder, token_ids, &weights, batch_size, seq_len)
            .unwrap();

        // Should have multiple ops
        assert!(builder.graph_mut().num_ops() > 0);
    }
}
