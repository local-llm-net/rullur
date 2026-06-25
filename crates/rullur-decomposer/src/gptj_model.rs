//! Full GPT-J model decomposition
//!
//! Supports GPT-J with parallel attention/MLP and partial RoPE.

use crate::gptj::{GptJDecomposer, GptJLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full GPT-J model weights
pub struct GptJModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<GptJLayerWeights>,

    /// Final layer norm weight [hidden_size]
    pub final_norm_weight: TensorId,
    /// Final layer norm bias [hidden_size]
    pub final_norm_bias: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full GPT-J model decomposer
pub struct GptJModel {
    metadata: ModelMetadata,
    decomposer: GptJDecomposer,
}

impl GptJModel {
    /// Create a new GPT-J model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = GptJDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose the full GPT-J model
    ///
    /// Input: token_ids [batch_size, seq_len]
    /// Output: logits [batch_size, seq_len, vocab_size]
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &GptJModelWeights,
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

        // 3. Final layer normalization
        x = self.decomposer.decompose_layer_norm(
            builder,
            x,
            weights.final_norm_weight,
            weights.final_norm_bias,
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
                k: self.metadata.hidden_size,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![x, weights.lm_head],
            vec![logits],
            (2 * batch_size * seq_len * self.metadata.hidden_size * self.metadata.vocab_size)
                as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> GptJModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Token embeddings
        let token_embeddings_shape =
            TensorShape::new(vec![self.metadata.vocab_size, hidden], DataType::F32);
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(GptJLayerWeights {
                ln_1_weight: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                ln_1_bias: builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                q_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                k_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                v_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                o_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                fc_in_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                fc_out_weight: builder
                    .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
            });
        }

        // Final norm
        let final_norm_weight = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));
        let final_norm_bias = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        // LM head
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![hidden, self.metadata.vocab_size],
            DataType::F32,
        ));

        GptJModelWeights {
            token_embeddings,
            layers,
            final_norm_weight,
            final_norm_bias,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &GptJModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.ln_1_weight);
            ids.push(layer.ln_1_bias);
            ids.push(layer.q_weight);
            ids.push(layer.k_weight);
            ids.push(layer.v_weight);
            ids.push(layer.o_weight);
            ids.push(layer.fc_in_weight);
            ids.push(layer.fc_out_weight);
        }

        ids.push(weights.final_norm_weight);
        ids.push(weights.final_norm_bias);
        ids.push(weights.lm_head);

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn gptj_6b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::GptJ,
            num_layers: 28,
            hidden_size: 4096,
            intermediate_size: 16384,
            num_heads: 16,
            num_kv_heads: 16,
            vocab_size: 50400,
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
    fn test_allocate_weights() {
        let metadata = gptj_6b_metadata();
        let model = GptJModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 28);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (8 per layer * 28) + final_norm + final_bias + lm_head = 228
        assert_eq!(weight_ids.len(), 228);
    }

    #[test]
    fn test_decompose_model() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::GptJ,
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

        let model = GptJModel::new(metadata);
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
