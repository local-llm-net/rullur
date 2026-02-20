//! Full Command-R model decomposition

use crate::command_r::{CommandRDecomposer, CommandRLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Command-R model weights
pub struct CommandRModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<CommandRLayerWeights>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full Command-R model decomposer
pub struct CommandRModel {
    metadata: ModelMetadata,
    decomposer: CommandRDecomposer,
}

impl CommandRModel {
    /// Create a new Command-R model decomposer with default settings
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = CommandRDecomposer::with_defaults(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create with custom global attention interval
    pub fn with_global_attention_interval(
        metadata: ModelMetadata,
        global_attention_interval: usize,
    ) -> Self {
        let decomposer = CommandRDecomposer::new(metadata.clone(), global_attention_interval);
        Self {
            metadata,
            decomposer,
        }
    }

    /// Decompose the full Command-R model
    ///
    /// Input: token_ids [batch_size, seq_len] (f32, will be treated as indices)
    /// Output: logits [batch_size, seq_len, vocab_size] as f32
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &CommandRModelWeights,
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
        for (layer_idx, layer_weights) in weights.layers.iter().enumerate() {
            x = self.decomposer.decompose_transformer_layer(
                builder,
                x,
                layer_weights,
                layer_idx,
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
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> CommandRModelWeights {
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

        CommandRModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(&self, builder: &mut GraphBuilder) -> CommandRLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let kv_hidden = self.metadata.num_kv_heads * (hidden / self.metadata.num_heads);

        // Attention weights
        let attn_norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let q_weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let k_weight_shape = TensorShape::new(vec![hidden, kv_hidden], DataType::F32);
        let v_weight_shape = k_weight_shape.clone();
        let o_weight_shape = q_weight_shape.clone();
        let mlp_norm_shape = attn_norm_shape.clone();

        // MLP weights
        let gate_weight_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let up_weight_shape = gate_weight_shape.clone();
        let down_weight_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        CommandRLayerWeights {
            attn_norm: builder.alloc_tensor(attn_norm_shape),
            q_weight: builder.alloc_tensor(q_weight_shape),
            k_weight: builder.alloc_tensor(k_weight_shape),
            v_weight: builder.alloc_tensor(v_weight_shape),
            o_weight: builder.alloc_tensor(o_weight_shape),
            mlp_norm: builder.alloc_tensor(mlp_norm_shape),
            gate_weight: builder.alloc_tensor(gate_weight_shape),
            up_weight: builder.alloc_tensor(up_weight_shape),
            down_weight: builder.alloc_tensor(down_weight_shape),
        }
    }

    /// Get all weight tensor IDs in order for setting inputs
    pub fn get_weight_tensor_ids(&self, weights: &CommandRModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Token embeddings
        ids.push(weights.token_embeddings);

        // All layer weights
        for layer in &weights.layers {
            ids.push(layer.attn_norm);
            ids.push(layer.q_weight);
            ids.push(layer.k_weight);
            ids.push(layer.v_weight);
            ids.push(layer.o_weight);
            ids.push(layer.mlp_norm);
            ids.push(layer.gate_weight);
            ids.push(layer.up_weight);
            ids.push(layer.down_weight);
        }

        // Final norm
        ids.push(weights.final_norm);

        // LM head
        ids.push(weights.lm_head);

        ids
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get decomposer
    pub fn decomposer(&self) -> &CommandRDecomposer {
        &self.decomposer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::command_r();
        let model = CommandRModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // Check we have the right number of layers
        assert_eq!(weights.layers.len(), 40);

        // Check we can get all weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);

        // Per layer: 9 weights (attn_norm, q, k, v, o, mlp_norm, gate, up, down)
        // Global: token_emb + final_norm + lm_head = 3
        // Total: 40 * 9 + 3 = 363
        assert_eq!(weight_ids.len(), 363);
    }

    #[test]
    fn test_command_r_plus_weights() {
        let metadata = rullur_model_loader::ModelMetadata::command_r_plus();
        let model = CommandRModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // 64 layers
        assert_eq!(weights.layers.len(), 64);
    }

    #[test]
    fn test_command_r_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::command_r();

        assert_eq!(metadata.architecture, ModelArchitecture::CommandR);
        assert_eq!(metadata.num_layers, 40);
        assert_eq!(metadata.hidden_size, 8192);
        assert_eq!(metadata.intermediate_size, 22528);
        assert_eq!(metadata.num_heads, 64);
        assert_eq!(metadata.num_kv_heads, 8);
        assert_eq!(metadata.vocab_size, 256000);
        assert!(metadata.uses_gqa());
        assert!(metadata.uses_sliding_window());
    }
}
