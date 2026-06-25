//! Full ChatGLM model decomposition
//!
//! Supports ChatGLM2/3 with MQA and bilingual support.

use crate::chatglm::{ChatGLMDecomposer, ChatGLMLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full ChatGLM model weights
pub struct ChatGLMModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<ChatGLMLayerWeights>,

    /// Final norm weight [hidden_size]
    pub final_norm_weight: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full ChatGLM model decomposer
pub struct ChatGLMModel {
    metadata: ModelMetadata,
    decomposer: ChatGLMDecomposer,
}

impl ChatGLMModel {
    /// Create a new ChatGLM model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = ChatGLMDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose the full ChatGLM model
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &ChatGLMModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // 1. Embedding lookup
        let embeddings_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let embeddings = builder.alloc_tensor(embeddings_shape);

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

        // 3. Final normalization
        x = self.decomposer.decompose_rms_norm(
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
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> ChatGLMModelWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let head_dim = hidden / self.metadata.num_heads;
        let kv_dim = self.metadata.num_kv_heads * head_dim;
        let qkv_out = hidden + 2 * kv_dim;

        // Token embeddings
        let token_embeddings = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, hidden],
            DataType::F32,
        ));

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(ChatGLMLayerWeights {
                input_layernorm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                qkv_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, qkv_out], DataType::F32)),
                o_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32)),
                post_attn_layernorm_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden], DataType::F32)),
                gate_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                up_weight: builder
                    .alloc_tensor(TensorShape::new(vec![hidden, intermediate], DataType::F32)),
                down_weight: builder
                    .alloc_tensor(TensorShape::new(vec![intermediate, hidden], DataType::F32)),
            });
        }

        // Final norm
        let final_norm_weight = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        // LM head
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![hidden, self.metadata.vocab_size],
            DataType::F32,
        ));

        ChatGLMModelWeights {
            token_embeddings,
            layers,
            final_norm_weight,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &ChatGLMModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.input_layernorm_weight);
            ids.push(layer.qkv_weight);
            ids.push(layer.o_weight);
            ids.push(layer.post_attn_layernorm_weight);
            ids.push(layer.gate_weight);
            ids.push(layer.up_weight);
            ids.push(layer.down_weight);
        }

        ids.push(weights.final_norm_weight);
        ids.push(weights.lm_head);

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn chatglm_6b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::ChatGLM,
            num_layers: 28,
            hidden_size: 4096,
            intermediate_size: 13696,
            num_heads: 32,
            num_kv_heads: 2,
            vocab_size: 65024,
            max_seq_len: 8192,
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
        let metadata = chatglm_6b_metadata();
        let model = ChatGLMModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 28);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (7 per layer * 28) + final_norm + lm_head = 199
        assert_eq!(weight_ids.len(), 199);
    }

    #[test]
    fn test_decompose_model() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::ChatGLM,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 256,
            num_heads: 4,
            num_kv_heads: 2,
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

        let model = ChatGLMModel::new(metadata);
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
