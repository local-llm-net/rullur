//! Full Qwen model decomposition

use crate::graph::GraphBuilder;
use crate::qwen::{QwenDecomposer, QwenLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Qwen model weights
pub struct QwenModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<QwenLayerWeights>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [hidden_size, vocab_size]. If None, tied to
    /// `token_embeddings` (Qwen2.5-0.5B is tied; no on-disk `lm_head.weight`).
    pub lm_head: Option<TensorId>,
}

/// Full Qwen model decomposer
pub struct QwenModel {
    metadata: ModelMetadata,
    decomposer: QwenDecomposer,
    has_attention_bias: bool,
}

impl QwenModel {
    /// Create a new Qwen model decomposer
    pub fn new(metadata: ModelMetadata, has_attention_bias: bool) -> Self {
        let decomposer = QwenDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
            has_attention_bias,
        }
    }

    /// Decompose the full Qwen model
    ///
    /// Input: token_ids [batch_size, seq_len]
    /// Output: logits [batch_size, seq_len, vocab_size]
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &QwenModelWeights,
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

        // 4. LM head projection. Both the tied `token_embeddings` and the
        // dedicated `lm_head` are declared `[vocab, hidden]` = `[out, in]`
        // (HF layout), so the projection is always `x @ W^T` (`trans_b: true`),
        // matching the LLaMA convention. See docs/findings/QWEN_FORWARD_NUMERICS.md.
        let lm_weight = weights
            .lm_head
            .unwrap_or(weights.token_embeddings);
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
            vec![x, lm_weight],
            vec![logits],
            (2 * batch_size * seq_len * self.metadata.hidden_size * self.metadata.vocab_size)
                as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model. When `tied` is true, no separate
    /// `lm_head` slot is allocated (the tied `token_embeddings` is reused for
    /// the lm_head projection). Mirrors `GemmaModel::allocate_weights`.
    pub fn allocate_weights(&self, builder: &mut GraphBuilder, tied: bool) -> QwenModelWeights {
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

        // LM head (None when tied — reused as token_embeddings in decompose_model).
        // Declared `[vocab, hidden]` = `[out, in]` (HF layout) so the projection
        // is `x @ W^T` (trans_b: true), matching token_embeddings + the LLaMA path.
        let lm_head = if tied {
            None
        } else {
            let lm_head_shape = TensorShape::new(
                vec![self.metadata.vocab_size, self.metadata.hidden_size],
                DataType::F32,
            );
            Some(builder.alloc_tensor(lm_head_shape))
        };

        QwenModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(&self, builder: &mut GraphBuilder) -> QwenLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let kv_hidden = self.metadata.num_kv_heads * (hidden / self.metadata.num_heads);

        // Weights are declared `[out, in]` (HF's `nn.Linear` storage layout)
        // and consumed with `trans_b: true` (`x @ W^T`), matching the verified
        // LLaMA path. HF ships `*_proj.weight` as `[out_features, in_features]`;
        // the loader raw-copies the bytes, so the declared shape MUST match the
        // on-disk `[out, in]` layout or the GEMM reads the weight transposed
        // (the old `[in, out]` + `trans_b: false` did exactly that → garbage,
        // see docs/findings/QWEN_FORWARD_NUMERICS.md). Square q/o are layout-
        // agnostic; k/v/gate/up/down are the ones that were scrambled.
        let attn_norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let q_weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let k_weight_shape = TensorShape::new(vec![kv_hidden, hidden], DataType::F32);
        let v_weight_shape = k_weight_shape.clone();
        let o_weight_shape = q_weight_shape.clone();
        let mlp_norm_shape = attn_norm_shape.clone();
        let gate_weight_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let up_weight_shape = gate_weight_shape.clone();
        let down_weight_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);

        // Bias shapes (if enabled)
        let q_bias_shape = TensorShape::new(vec![hidden], DataType::F32);
        let kv_bias_shape = TensorShape::new(vec![kv_hidden], DataType::F32);

        QwenLayerWeights {
            attn_norm_weight: builder.alloc_tensor(attn_norm_shape),
            q_weight: builder.alloc_tensor(q_weight_shape),
            q_bias: if self.has_attention_bias {
                Some(builder.alloc_tensor(q_bias_shape))
            } else {
                None
            },
            k_weight: builder.alloc_tensor(k_weight_shape),
            k_bias: if self.has_attention_bias {
                Some(builder.alloc_tensor(kv_bias_shape.clone()))
            } else {
                None
            },
            v_weight: builder.alloc_tensor(v_weight_shape),
            v_bias: if self.has_attention_bias {
                Some(builder.alloc_tensor(kv_bias_shape))
            } else {
                None
            },
            o_weight: builder.alloc_tensor(o_weight_shape),
            mlp_norm_weight: builder.alloc_tensor(mlp_norm_shape),
            gate_weight: builder.alloc_tensor(gate_weight_shape),
            up_weight: builder.alloc_tensor(up_weight_shape),
            down_weight: builder.alloc_tensor(down_weight_shape),
        }
    }

    /// Get all weight tensor IDs in order
    pub fn get_weight_tensor_ids(&self, weights: &QwenModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Token embeddings
        ids.push(weights.token_embeddings);

        // All layer weights
        for layer in &weights.layers {
            ids.push(layer.attn_norm_weight);
            ids.push(layer.q_weight);
            if let Some(q_bias) = layer.q_bias {
                ids.push(q_bias);
            }
            ids.push(layer.k_weight);
            if let Some(k_bias) = layer.k_bias {
                ids.push(k_bias);
            }
            ids.push(layer.v_weight);
            if let Some(v_bias) = layer.v_bias {
                ids.push(v_bias);
            }
            ids.push(layer.o_weight);
            ids.push(layer.mlp_norm_weight);
            ids.push(layer.gate_weight);
            ids.push(layer.up_weight);
            ids.push(layer.down_weight);
        }

        // Final norm
        ids.push(weights.final_norm);

        // LM head (only when not tied)
        if let Some(lm_head) = weights.lm_head {
            ids.push(lm_head);
        }

        ids
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Check if model uses attention biases
    pub fn has_attention_bias(&self) -> bool {
        self.has_attention_bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights_no_bias() {
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();

        let model = QwenModel::new(metadata.clone(), false);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder, false);

        // Check we have the right number of layers
        assert_eq!(weights.layers.len(), 24);

        // Check no biases
        assert!(weights.layers[0].q_bias.is_none());

        // Check we can get all weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);

        // Per layer: attn_norm + q + k + v + o + mlp_norm + gate + up + down = 9
        // Total: token_emb + 9*24 + final_norm + lm_head = 1 + 216 + 1 + 1 = 219
        assert_eq!(weight_ids.len(), 219);
    }

    #[test]
    fn test_allocate_weights_with_bias() {
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();

        let model = QwenModel::new(metadata.clone(), true);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder, false);

        // Check biases are present
        assert!(weights.layers[0].q_bias.is_some());
        assert!(weights.layers[0].k_bias.is_some());
        assert!(weights.layers[0].v_bias.is_some());

        // Check we can get all weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);

        // Per layer: attn_norm + q_w + q_b + k_w + k_b + v_w + v_b + o + mlp_norm + gate + up + down = 12
        // Total: token_emb + 12*24 + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        assert_eq!(weight_ids.len(), 291);
    }

    #[test]
    fn test_allocate_weights_tied_with_bias_qwen2_5_0_5b() {
        // The REAL Qwen2.5-0.5B checkpoint: tied embeddings (no on-disk
        // lm_head.weight) + q/k/v attention bias (72 bias tensors). The graph
        // must allocate exactly 290 tensors to match the 290 on-disk tensors
        // (1 embed + 12*24 layers + 1 final_norm; lm_head is None/tied).
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();
        assert!(metadata.tie_word_embeddings);
        assert!(metadata.has_attention_bias);

        let model = QwenModel::new(metadata.clone(), metadata.has_attention_bias);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder, metadata.tie_word_embeddings);

        // lm_head is None (tied → reuse token_embeddings in decompose_model).
        assert!(weights.lm_head.is_none());
        assert!(weights.layers[0].q_bias.is_some());

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + 12*24 + final_norm = 1 + 288 + 1 = 290 (no lm_head slot).
        assert_eq!(weight_ids.len(), 290);
    }

    #[test]
    fn test_weight_shapes_are_out_in_hf_layout() {
        // Regression guard for QWEN_FORWARD_NUMERICS.md: projection weights must
        // be declared `[out, in]` (HF `nn.Linear` storage) so the raw-byte
        // loader + `trans_b: true` GEMM read them correctly. The old
        // `[in, out]` + `trans_b: false` read HF weights transposed → garbage.
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();
        let hidden = metadata.hidden_size; // 896
        let kv_hidden = metadata.num_kv_heads * (hidden / metadata.num_heads); // 128
        let intermediate = metadata.intermediate_size; // 4864

        let model = QwenModel::new(metadata.clone(), metadata.has_attention_bias);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder, metadata.tie_word_embeddings);
        let l0 = &weights.layers[0];

        let g = builder.graph_mut();
        let dims = |id| g.tensor_shapes.get(&id).unwrap().dims.clone();
        // k/v: [out=kv_hidden, in=hidden]  (HF ships k_proj.weight as [128, 896])
        assert_eq!(dims(l0.k_weight), vec![kv_hidden, hidden]);
        assert_eq!(dims(l0.v_weight), vec![kv_hidden, hidden]);
        // gate/up: [out=intermediate, in=hidden]; down: [out=hidden, in=intermediate]
        assert_eq!(dims(l0.gate_weight), vec![intermediate, hidden]);
        assert_eq!(dims(l0.up_weight), vec![intermediate, hidden]);
        assert_eq!(dims(l0.down_weight), vec![hidden, intermediate]);
        // q/o are square — layout-agnostic, kept [hidden, hidden]
        assert_eq!(dims(l0.q_weight), vec![hidden, hidden]);
    }

    #[test]
    fn test_qwen2_5_0_5b_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::qwen2_5_0_5b();

        assert_eq!(metadata.architecture, ModelArchitecture::Qwen);
        assert_eq!(metadata.num_layers, 24);
        assert_eq!(metadata.hidden_size, 896);
        assert_eq!(metadata.intermediate_size, 4864);
        assert_eq!(metadata.num_heads, 14);
        assert_eq!(metadata.num_kv_heads, 2);
        assert_eq!(metadata.vocab_size, 151936);
        assert_eq!(metadata.rope_theta, 1000000.0);
        assert!(metadata.uses_gqa());
    }
}
