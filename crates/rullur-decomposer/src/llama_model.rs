//! Full Llama model decomposition

use crate::graph::GraphBuilder;
use crate::llama::{LlamaDecomposer, TransformerLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Llama model weights
pub struct LlamaModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<TransformerLayerWeights>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [vocab_size, hidden_size]
    /// If None, uses tied weights (same as token_embeddings)
    pub lm_head: Option<TensorId>,

    /// Whether lm_head is tied to token_embeddings
    pub tied_weights: bool,
}

/// Full Llama model decomposer
pub struct LlamaModel {
    metadata: ModelMetadata,
    decomposer: LlamaDecomposer,
    tied_weights: bool,
}

impl LlamaModel {
    /// Create a new Llama model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let tied_weights = metadata.tie_word_embeddings;
        let decomposer = LlamaDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
            tied_weights,
        }
    }

    /// Create with explicit tie_word_embeddings override
    pub fn with_tied_weights(metadata: ModelMetadata, tied_weights: bool) -> Self {
        let decomposer = LlamaDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
            tied_weights,
        }
    }

    /// Decompose the full Llama model
    ///
    /// Inputs:
    /// - token_ids: [batch_size, seq_len] (f32, treated as indices for EmbeddingLookup)
    /// - position_ids: [batch_size, seq_len] (f32, position indices for RoPE)
    ///
    /// Output: logits [batch_size, seq_len, vocab_size] as f32
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        _position_ids: TensorId,
        weights: &LlamaModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Embedding lookup: token_ids -> embeddings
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
        // Weight is [vocab_size, hidden_size] from safetensors (out, in) convention.
        // We always use trans_b: true since all weights are in [out, in] format.
        let lm_weight = weights.lm_head.unwrap_or(weights.token_embeddings);

        let lm_head_output_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.vocab_size],
            DataType::F32,
        );
        let logits = builder.alloc_tensor(lm_head_output_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::Gemm {
                trans_a: false,
                trans_b: true, // Always true: weights are [out, in] from safetensors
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

    /// Decompose the full Llama model (legacy API without position_ids)
    ///
    /// Input: token_ids [batch_size, seq_len] (f32, will be treated as indices)
    /// Output: logits [batch_size, seq_len, vocab_size] as f32
    ///
    /// Creates position_ids internally as a graph input.
    pub fn decompose_model_legacy(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &LlamaModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let pos_shape = TensorShape::new(vec![batch_size, seq_len], DataType::F32);
        let position_ids = builder.alloc_tensor(pos_shape);

        self.decompose_model(
            builder,
            token_ids,
            position_ids,
            weights,
            batch_size,
            seq_len,
        )
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> LlamaModelWeights {
        // Token embeddings [vocab_size, hidden_size]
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

        // LM head: only allocate if NOT tied
        // When tied, lm_head shares the embedding tensor [vocab_size, hidden_size]
        // When not tied, allocate separately [vocab_size, hidden_size]
        let lm_head = if self.tied_weights {
            None
        } else {
            let lm_head_shape = TensorShape::new(
                vec![self.metadata.vocab_size, self.metadata.hidden_size],
                DataType::F32,
            );
            Some(builder.alloc_tensor(lm_head_shape))
        };

        LlamaModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
            tied_weights: self.tied_weights,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(&self, builder: &mut GraphBuilder) -> TransformerLayerWeights {
        let attn_norm_shape = TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        // Projection weights in [out_features, in_features] convention (matches safetensors)
        let q_weight_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let kv_hidden =
            self.metadata.num_kv_heads * (self.metadata.hidden_size / self.metadata.num_heads);
        let k_weight_shape =
            TensorShape::new(vec![kv_hidden, self.metadata.hidden_size], DataType::F32);
        let v_weight_shape = k_weight_shape.clone();
        let o_weight_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let mlp_norm_shape = attn_norm_shape.clone();
        let gate_weight_shape = TensorShape::new(
            vec![self.metadata.intermediate_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let up_weight_shape = gate_weight_shape.clone();
        let down_weight_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.intermediate_size],
            DataType::F32,
        );

        TransformerLayerWeights {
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

    /// Get all weight tensor IDs in order for setting inputs
    pub fn get_weight_tensor_ids(&self, weights: &LlamaModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Token embeddings
        ids.push(weights.token_embeddings);

        // All layer weights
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

        // Final norm
        ids.push(weights.final_norm);

        // LM head (if not tied)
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

    #[test]
    fn test_allocate_weights() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::Llama,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 128,
            vocab_size: 100,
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
            eos_token_id: None,
        };

        let model = LlamaModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // Check we have the right number of layers
        assert_eq!(weights.layers.len(), 2);

        // Check we can get all weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (9 per layer * 2 layers) + final_norm + lm_head = 1 + 18 + 1 + 1 = 21
        assert_eq!(weight_ids.len(), 21);
    }

    #[test]
    fn test_allocate_weights_tied() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::Llama,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 128,
            vocab_size: 100,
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
            tie_word_embeddings: true,
            eos_token_id: None,
        };

        let model = LlamaModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // When tied, lm_head should be None
        assert!(weights.lm_head.is_none());

        // token_emb + (9 per layer * 2 layers) + final_norm = 1 + 18 + 1 = 20
        let weight_ids = model.get_weight_tensor_ids(&weights);
        assert_eq!(weight_ids.len(), 20);
    }
}
