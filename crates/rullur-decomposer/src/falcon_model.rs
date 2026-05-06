//! Full Falcon model decomposition

use crate::falcon::{FalconDecomposer, FalconLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Falcon model weights
pub struct FalconModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<FalconLayerWeights>,

    /// Final LayerNorm weight [hidden_size]
    pub final_norm_weight: TensorId,
    /// Final LayerNorm bias [hidden_size]
    pub final_norm_bias: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full Falcon model decomposer
pub struct FalconModel {
    metadata: ModelMetadata,
    decomposer: FalconDecomposer,
}

impl FalconModel {
    /// Create a new Falcon 7B model decomposer
    pub fn falcon_7b(metadata: ModelMetadata) -> Self {
        let decomposer = FalconDecomposer::falcon_7b(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create a new Falcon 40B model decomposer
    pub fn falcon_40b(metadata: ModelMetadata) -> Self {
        let decomposer = FalconDecomposer::falcon_40b(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create with custom settings
    pub fn new(metadata: ModelMetadata, new_decoder_arch: bool) -> Self {
        let decomposer = FalconDecomposer::new(metadata.clone(), new_decoder_arch);
        Self {
            metadata,
            decomposer,
        }
    }

    /// Decompose the full Falcon model
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &FalconModelWeights,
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

        // 3. Final LayerNorm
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
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> FalconModelWeights {
        let new_decoder_arch = self.decomposer.uses_new_decoder_arch();

        // Token embeddings
        let token_embeddings_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(self.allocate_layer_weights(builder, new_decoder_arch));
        }

        // Final norm
        let final_norm_shape = TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        let final_norm_weight = builder.alloc_tensor(final_norm_shape.clone());
        let final_norm_bias = builder.alloc_tensor(final_norm_shape);

        // LM head
        let lm_head_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.vocab_size],
            DataType::F32,
        );
        let lm_head = builder.alloc_tensor(lm_head_shape);

        FalconModelWeights {
            token_embeddings,
            layers,
            final_norm_weight,
            final_norm_bias,
            lm_head,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(
        &self,
        builder: &mut GraphBuilder,
        new_decoder_arch: bool,
    ) -> FalconLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;

        // LayerNorm weights
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let input_norm_weight = builder.alloc_tensor(norm_shape.clone());
        let input_norm_bias = builder.alloc_tensor(norm_shape.clone());

        // Fused QKV: [hidden, hidden + 2 * kv_hidden]
        let qkv_size = hidden + 2 * num_kv_heads * head_dim;
        let qkv_shape = TensorShape::new(vec![hidden, qkv_size], DataType::F32);
        let qkv_weight = builder.alloc_tensor(qkv_shape);

        // Output projection
        let o_proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let o_proj = builder.alloc_tensor(o_proj_shape);

        // MLP weights
        let mlp_up_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let mlp_down_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let mlp_up = builder.alloc_tensor(mlp_up_shape);
        let mlp_down = builder.alloc_tensor(mlp_down_shape);

        // MLP LayerNorm (only for new decoder arch)
        let (mlp_norm_weight, mlp_norm_bias) = if new_decoder_arch {
            (
                Some(builder.alloc_tensor(norm_shape.clone())),
                Some(builder.alloc_tensor(norm_shape)),
            )
        } else {
            (None, None)
        };

        FalconLayerWeights {
            input_norm_weight,
            input_norm_bias,
            qkv_weight,
            o_proj,
            mlp_up,
            mlp_down,
            mlp_norm_weight,
            mlp_norm_bias,
        }
    }

    /// Get all weight tensor IDs in order
    pub fn get_weight_tensor_ids(&self, weights: &FalconModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.input_norm_weight);
            ids.push(layer.input_norm_bias);
            ids.push(layer.qkv_weight);
            ids.push(layer.o_proj);
            ids.push(layer.mlp_up);
            ids.push(layer.mlp_down);

            if let Some(w) = layer.mlp_norm_weight {
                ids.push(w);
            }
            if let Some(b) = layer.mlp_norm_bias {
                ids.push(b);
            }
        }

        ids.push(weights.final_norm_weight);
        ids.push(weights.final_norm_bias);
        ids.push(weights.lm_head);

        ids
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_falcon_7b_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_7b();
        let model = FalconModel::falcon_7b(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 32);

        // 7B uses old arch (no MLP norm)
        assert!(weights.layers[0].mlp_norm_weight.is_none());

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // Per layer: input_norm_w, input_norm_b, qkv, o, mlp_up, mlp_down = 6
        // Global: embed + final_norm_w + final_norm_b + lm_head = 4
        // Total: 32 * 6 + 4 = 196
        assert_eq!(weight_ids.len(), 196);
    }

    #[test]
    fn test_falcon_40b_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_40b();
        let model = FalconModel::falcon_40b(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 60);

        // 40B uses new arch (has MLP norm)
        assert!(weights.layers[0].mlp_norm_weight.is_some());

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // Per layer: input_norm_w, input_norm_b, qkv, o, mlp_up, mlp_down, mlp_norm_w, mlp_norm_b = 8
        // Global: embed + final_norm_w + final_norm_b + lm_head = 4
        // Total: 60 * 8 + 4 = 484
        assert_eq!(weight_ids.len(), 484);
    }

    #[test]
    fn test_falcon_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::falcon_7b();

        assert_eq!(metadata.architecture, ModelArchitecture::Falcon);
        assert!(metadata.uses_alibi());
        assert_eq!(metadata.num_kv_heads, 1); // MQA
    }
}
