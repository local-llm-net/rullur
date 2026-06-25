//! Full DBRX model decomposition
//!
//! DBRX is a Mixture of Experts model with 16 experts and top-4 routing.

use crate::dbrx::{DbrxDecomposer, DbrxExpertWeights, DbrxLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full DBRX model weights
pub struct DbrxModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<DbrxLayerWeights>,

    /// Final layer norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full DBRX model decomposer
pub struct DbrxModel {
    metadata: ModelMetadata,
    decomposer: DbrxDecomposer,
}

impl DbrxModel {
    /// Create a new DBRX model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = DbrxDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose the full DBRX model
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &DbrxModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Token embedding lookup
        let token_emb_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let embeddings = builder.alloc_tensor(token_emb_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: hidden,
            },
            vec![token_ids, weights.token_embeddings],
            vec![embeddings],
            (batch_size * seq_len * hidden) as u64,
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

        // 3. Final layer normalization
        x = self.decomposer.decompose_rms_norm(
            builder,
            x,
            weights.final_norm,
            batch_size,
            seq_len,
        )?;

        // 4. LM head projection
        let lm_head_output_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.vocab_size],
            DataType::F32,
        );
        let logits = builder.alloc_tensor(lm_head_output_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: self.metadata.vocab_size,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![x, weights.lm_head],
            vec![logits],
            (2 * batch_size * seq_len * hidden * self.metadata.vocab_size) as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> DbrxModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / self.metadata.num_heads;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_out_dim = hidden + 2 * kv_dim;
        let num_experts = self.metadata.get_num_experts();

        // Token embeddings
        let token_embeddings = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, hidden],
            DataType::F32,
        ));

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            let experts: Vec<DbrxExpertWeights> = (0..num_experts)
                .map(|_| DbrxExpertWeights {
                    w1: builder
                        .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                    v1: builder
                        .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                    w2: builder
                        .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
                })
                .collect();

            layers.push(DbrxLayerWeights {
                attn_norm: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                wqkv: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, qkv_out_dim], DataType::F32)),
                out_proj: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                mlp_norm: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                router: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, num_experts], DataType::F32)),
                experts,
            });
        }

        // Final norm
        let final_norm = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        // LM head
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![hidden, self.metadata.vocab_size],
            DataType::F32,
        ));

        DbrxModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &DbrxModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.attn_norm);
            ids.push(layer.wqkv);
            ids.push(layer.out_proj);
            ids.push(layer.mlp_norm);
            ids.push(layer.router);
            for expert in &layer.experts {
                ids.push(expert.w1);
                ids.push(expert.v1);
                ids.push(expert.w2);
            }
        }

        ids.push(weights.final_norm);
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
            architecture: ModelArchitecture::Dbrx,
            num_layers: 40,
            hidden_size: 6144,
            intermediate_size: 10752,
            num_heads: 48,
            num_kv_heads: 8,
            vocab_size: 100352,
            max_seq_len: 32768,
            rope_theta: 500000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: Some(16),
            num_experts_per_token: Some(4),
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

        let model = DbrxModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 40);
        assert_eq!(weights.layers[0].experts.len(), 16);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (5 base + 48 expert weights per layer * 40) + final_norm + lm_head
        // = 1 + (5 + 48) * 40 + 1 + 1 = 2123
        assert_eq!(weight_ids.len(), 2123);
    }
}
