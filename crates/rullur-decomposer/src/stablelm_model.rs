//! Full StableLM model decomposition
//!
//! Supports StableLM with Partial RoPE (rotary applied to subset of dimensions).

use crate::graph::GraphBuilder;
use crate::stablelm::{StableLMDecomposer, StableLMLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full StableLM model weights
pub struct StableLMModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<StableLMLayerWeights>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full StableLM model decomposer
pub struct StableLMModel {
    metadata: ModelMetadata,
    decomposer: StableLMDecomposer,
}

impl StableLMModel {
    /// Create a new StableLM model decomposer
    ///
    /// `rotary_pct`: Fraction of head dimensions to apply RoPE to (e.g., 0.25 for 25%)
    pub fn new(metadata: ModelMetadata, rotary_pct: f32) -> Self {
        let decomposer = StableLMDecomposer::new(metadata.clone(), rotary_pct);
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create a StableLM model with default 25% rotary
    pub fn with_default_rotary(metadata: ModelMetadata) -> Self {
        Self::new(metadata, 0.25)
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Decompose the full StableLM model
    ///
    /// Input: token_ids [batch_size, seq_len]
    /// Output: logits [batch_size, seq_len, vocab_size]
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &StableLMModelWeights,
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

        // 3. Final RMS normalization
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
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> StableLMModelWeights {
        // Token embeddings
        let token_embeddings_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(self.allocate_layer_weights(builder));
        }

        // Final norm
        let final_norm_shape = TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        let final_norm = builder.alloc_tensor(final_norm_shape);

        // LM head
        let lm_head_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.vocab_size],
            DataType::F32,
        );
        let lm_head = builder.alloc_tensor(lm_head_shape);

        StableLMModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(&self, builder: &mut GraphBuilder) -> StableLMLayerWeights {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
        let kv_hidden = num_kv_heads * head_dim;

        let attn_norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let q_weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let k_weight_shape = TensorShape::new(vec![hidden, kv_hidden], DataType::F32);
        let v_weight_shape = k_weight_shape.clone();
        let o_weight_shape = q_weight_shape.clone();
        let mlp_norm_shape = attn_norm_shape.clone();
        let gate_weight_shape =
            TensorShape::new(vec![hidden, self.metadata.intermediate_size], DataType::F32);
        let up_weight_shape = gate_weight_shape.clone();
        let down_weight_shape =
            TensorShape::new(vec![self.metadata.intermediate_size, hidden], DataType::F32);

        StableLMLayerWeights {
            attn_norm_weight: builder.alloc_tensor(attn_norm_shape),
            q_weight: builder.alloc_tensor(q_weight_shape),
            k_weight: builder.alloc_tensor(k_weight_shape),
            v_weight: builder.alloc_tensor(v_weight_shape),
            o_weight: builder.alloc_tensor(o_weight_shape),
            mlp_norm_weight: builder.alloc_tensor(mlp_norm_shape),
            gate_weight: builder.alloc_tensor(gate_weight_shape),
            up_weight: builder.alloc_tensor(up_weight_shape),
            down_weight: builder.alloc_tensor(down_weight_shape),
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &StableLMModelWeights) -> Vec<TensorId> {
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
        ids.push(weights.lm_head);

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn stablelm_3b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::StableLM,
            num_layers: 32,
            hidden_size: 2560,
            intermediate_size: 6912,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 50304,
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
        }
    }

    #[test]
    fn test_allocate_weights() {
        let metadata = stablelm_3b_metadata();
        let model = StableLMModel::with_default_rotary(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 32);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (9 per layer * 32 layers) + final_norm + lm_head = 291
        assert_eq!(weight_ids.len(), 291);
    }

    #[test]
    fn test_decompose_model() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::StableLM,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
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

        let model = StableLMModel::with_default_rotary(metadata);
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

    #[test]
    fn test_custom_rotary_pct() {
        let metadata = stablelm_3b_metadata();
        let model = StableLMModel::new(metadata, 0.5);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);
        assert_eq!(weights.layers.len(), 32);
    }
}
