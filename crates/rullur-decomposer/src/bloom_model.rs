//! Full BLOOM model decomposition

use crate::bloom::{BloomDecomposer, BloomLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full BLOOM model weights
pub struct BloomModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Embedding LayerNorm weight [hidden_size]
    pub embed_norm_weight: TensorId,
    /// Embedding LayerNorm bias [hidden_size]
    pub embed_norm_bias: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<BloomLayerWeights>,

    /// Final LayerNorm weight [hidden_size]
    pub final_norm_weight: TensorId,
    /// Final LayerNorm bias [hidden_size]
    pub final_norm_bias: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full BLOOM model decomposer
pub struct BloomModel {
    metadata: ModelMetadata,
    decomposer: BloomDecomposer,
}

impl BloomModel {
    /// Create a new BLOOM model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = BloomDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create a BLOOM 560M model decomposer
    pub fn bloom_560m(metadata: ModelMetadata) -> Self {
        Self::new(metadata)
    }

    /// Create a BLOOM 1.7B model decomposer
    pub fn bloom_1b7(metadata: ModelMetadata) -> Self {
        Self::new(metadata)
    }

    /// Create a BLOOM 3B model decomposer
    pub fn bloom_3b(metadata: ModelMetadata) -> Self {
        Self::new(metadata)
    }

    /// Create a BLOOM 7B model decomposer
    pub fn bloom_7b(metadata: ModelMetadata) -> Self {
        Self::new(metadata)
    }

    /// Create a BLOOM 176B model decomposer
    pub fn bloom_176b(metadata: ModelMetadata) -> Self {
        Self::new(metadata)
    }

    /// Decompose the full BLOOM model
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &BloomModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Embedding lookup
        let embeddings_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.hidden_size],
            DataType::F32,
        );
        let embeddings = builder.alloc_tensor(embeddings_shape.clone());

        builder.add_op(
            rullur_micro_ops::MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: self.metadata.hidden_size,
            },
            vec![token_ids, weights.token_embeddings],
            vec![embeddings],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        // 2. Embedding LayerNorm (BLOOM-specific)
        let x = self.decomposer.decompose_layer_norm(
            builder,
            embeddings,
            weights.embed_norm_weight,
            weights.embed_norm_bias,
            batch_size,
            seq_len,
        )?;

        // 3. Pass through all transformer layers
        let mut hidden = x;
        for layer_weights in &weights.layers {
            hidden = self.decomposer.decompose_transformer_layer(
                builder,
                hidden,
                layer_weights,
                batch_size,
                seq_len,
            )?;
        }

        // 4. Final LayerNorm
        hidden = self.decomposer.decompose_layer_norm(
            builder,
            hidden,
            weights.final_norm_weight,
            weights.final_norm_bias,
            batch_size,
            seq_len,
        )?;

        // 5. LM head projection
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
            vec![hidden, weights.lm_head],
            vec![logits],
            (2 * batch_size * seq_len * self.metadata.hidden_size * self.metadata.vocab_size)
                as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> BloomModelWeights {
        let hidden = self.metadata.hidden_size;
        let vocab_size = self.metadata.vocab_size;
        let num_heads = self.metadata.num_heads;
        let intermediate = self.metadata.intermediate_size;

        // Token embeddings
        let token_embeddings_shape = TensorShape::new(vec![vocab_size, hidden], DataType::F32);
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        // Embedding LayerNorm (BLOOM-specific)
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let embed_norm_weight = builder.alloc_tensor(norm_shape.clone());
        let embed_norm_bias = builder.alloc_tensor(norm_shape.clone());

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(self.allocate_layer_weights(builder, hidden, num_heads, intermediate));
        }

        // Final norm
        let final_norm_weight = builder.alloc_tensor(norm_shape.clone());
        let final_norm_bias = builder.alloc_tensor(norm_shape);

        // LM head
        let lm_head_shape = TensorShape::new(vec![hidden, vocab_size], DataType::F32);
        let lm_head = builder.alloc_tensor(lm_head_shape);

        BloomModelWeights {
            token_embeddings,
            embed_norm_weight,
            embed_norm_bias,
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
        hidden: usize,
        num_heads: usize,
        intermediate: usize,
    ) -> BloomLayerWeights {
        let _head_dim = hidden / num_heads;
        let qkv_size = 3 * hidden; // BLOOM uses MHA, so 3x hidden

        // LayerNorm weights (input)
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let input_norm_weight = builder.alloc_tensor(norm_shape.clone());
        let input_norm_bias = builder.alloc_tensor(norm_shape.clone());

        // Fused QKV projection with bias
        let qkv_weight_shape = TensorShape::new(vec![hidden, qkv_size], DataType::F32);
        let qkv_bias_shape = TensorShape::new(vec![qkv_size], DataType::F32);
        let qkv_weight = builder.alloc_tensor(qkv_weight_shape);
        let qkv_bias = builder.alloc_tensor(qkv_bias_shape);

        // Output projection with bias
        let o_proj_weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let o_proj_bias_shape = TensorShape::new(vec![hidden], DataType::F32);
        let o_proj_weight = builder.alloc_tensor(o_proj_weight_shape);
        let o_proj_bias = builder.alloc_tensor(o_proj_bias_shape);

        // Post-attention LayerNorm
        let post_attn_norm_weight = builder.alloc_tensor(norm_shape.clone());
        let post_attn_norm_bias = builder.alloc_tensor(norm_shape.clone());

        // MLP weights with biases
        let mlp_up_weight_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let mlp_up_bias_shape = TensorShape::new(vec![intermediate], DataType::F32);
        let mlp_down_weight_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let mlp_down_bias_shape = TensorShape::new(vec![hidden], DataType::F32);

        let mlp_up_weight = builder.alloc_tensor(mlp_up_weight_shape);
        let mlp_up_bias = builder.alloc_tensor(mlp_up_bias_shape);
        let mlp_down_weight = builder.alloc_tensor(mlp_down_weight_shape);
        let mlp_down_bias = builder.alloc_tensor(mlp_down_bias_shape);

        BloomLayerWeights {
            input_norm_weight,
            input_norm_bias,
            qkv_weight,
            qkv_bias,
            o_proj_weight,
            o_proj_bias,
            post_attn_norm_weight,
            post_attn_norm_bias,
            mlp_up_weight,
            mlp_up_bias,
            mlp_down_weight,
            mlp_down_bias,
        }
    }

    /// Get all weight tensor IDs in order
    pub fn get_weight_tensor_ids(&self, weights: &BloomModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        ids.push(weights.token_embeddings);
        ids.push(weights.embed_norm_weight);
        ids.push(weights.embed_norm_bias);

        for layer in &weights.layers {
            ids.push(layer.input_norm_weight);
            ids.push(layer.input_norm_bias);
            ids.push(layer.qkv_weight);
            ids.push(layer.qkv_bias);
            ids.push(layer.o_proj_weight);
            ids.push(layer.o_proj_bias);
            ids.push(layer.post_attn_norm_weight);
            ids.push(layer.post_attn_norm_bias);
            ids.push(layer.mlp_up_weight);
            ids.push(layer.mlp_up_bias);
            ids.push(layer.mlp_down_weight);
            ids.push(layer.mlp_down_bias);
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
    fn test_bloom_7b_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::bloom_7b();
        let model = BloomModel::bloom_7b(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 30);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // Per layer: input_norm w/b, qkv w/b, o w/b, post_attn_norm w/b, mlp_up w/b, mlp_down w/b = 12
        // Global: embed + embed_norm w/b + final_norm w/b + lm_head = 6
        // Total: 30 * 12 + 6 = 366
        assert_eq!(weight_ids.len(), 366);
    }

    #[test]
    fn test_bloom_176b_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::bloom_176b();
        let model = BloomModel::bloom_176b(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 70);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // 70 * 12 + 6 = 846
        assert_eq!(weight_ids.len(), 846);
    }

    #[test]
    fn test_bloom_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::bloom_7b();

        assert_eq!(metadata.architecture, ModelArchitecture::Bloom);
        assert!(metadata.uses_alibi());
        // BLOOM uses MHA (all heads are KV heads)
        assert_eq!(metadata.num_heads, metadata.num_kv_heads);
    }
}
