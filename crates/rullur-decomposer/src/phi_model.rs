//! Full Phi-3 model decomposition

use crate::graph::GraphBuilder;
use crate::phi::{PhiDecomposer, PhiLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Phi-3 model weights
pub struct PhiModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<PhiLayerWeights>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full Phi-3 model decomposer
pub struct PhiModel {
    metadata: ModelMetadata,
    decomposer: PhiDecomposer,
}

impl PhiModel {
    /// Create a new Phi-3 model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = PhiDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Decompose the full Phi-3 model
    ///
    /// Input: token_ids [batch_size, seq_len]
    /// Output: logits [batch_size, seq_len, vocab_size]
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &PhiModelWeights,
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
                trans_b: true,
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
    ///
    /// Note: This allocates separate Q, K, V and gate, up weights
    /// even though Phi-3 uses fused weights on disk.
    /// The weight loading process will split fused weights.
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> PhiModelWeights {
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
        // `[vocab, hidden]` = `[out, in]` (HF layout) → projected with
        // `trans_b: true`, matching the LLaMA convention. See
        // docs/findings/QWEN_FORWARD_NUMERICS.md.
        let lm_head_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let lm_head = builder.alloc_tensor(lm_head_shape);

        PhiModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(&self, builder: &mut GraphBuilder) -> PhiLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let kv_hidden = self.metadata.num_kv_heads * (hidden / self.metadata.num_heads);

        // Weights declared `[out, in]` (HF `nn.Linear` storage) + consumed with
        // `trans_b: true`, matching the verified LLaMA path. The fused qkv_proj
        // `[q_out+k_out+v_out, in]` / gate_up_proj `[2*intermediate, in]` are
        // sliced by the loader along the OUTER (output) dim, so each slice is
        // already an `[out, in]` sub-matrix — no loader change needed. The old
        // `[in, out]` + `trans_b: false` read every HF weight transposed →
        // numerically wrong (coherent-looking but unverified). See
        // docs/findings/QWEN_FORWARD_NUMERICS.md (the same trap, proven on Qwen).
        let attn_norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let q_weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let k_weight_shape = TensorShape::new(vec![kv_hidden, hidden], DataType::F32);
        let v_weight_shape = k_weight_shape.clone();
        let o_weight_shape = q_weight_shape.clone();
        let mlp_norm_shape = attn_norm_shape.clone();
        let gate_weight_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let up_weight_shape = gate_weight_shape.clone();
        let down_weight_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);

        PhiLayerWeights {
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

    /// Get all weight tensor IDs in order
    pub fn get_weight_tensor_ids(&self, weights: &PhiModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Token embeddings
        ids.push(weights.token_embeddings);

        // All layer weights (split format)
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

        // LM head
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
    use crate::graph::GraphBuilder;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::phi3_mini();

        let model = PhiModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // Check we have the right number of layers
        assert_eq!(weights.layers.len(), 32);

        // Check we can get all weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);

        // Per layer: attn_norm + q + k + v + o + mlp_norm + gate + up + down = 9
        // Total: token_emb + 9*32 + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        assert_eq!(weight_ids.len(), 291);
    }

    #[test]
    fn test_phi3_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::phi3_mini();

        assert_eq!(metadata.architecture, ModelArchitecture::Phi);
        assert_eq!(metadata.num_layers, 32);
        assert_eq!(metadata.hidden_size, 3072);
        assert_eq!(metadata.intermediate_size, 8192);
        assert_eq!(metadata.num_heads, 32);
        assert_eq!(metadata.num_kv_heads, 32);
        assert!(!metadata.uses_gqa());
    }
}
