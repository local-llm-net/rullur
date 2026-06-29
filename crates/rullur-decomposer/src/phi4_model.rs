//! Full Phi-4 model decomposition

use crate::graph::GraphBuilder;
use crate::phi4::{Phi4Decomposer, Phi4LayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

/// Full Phi-4 model weights
pub struct Phi4ModelWeights {
    pub token_embeddings: TensorId,
    pub layers: Vec<Phi4LayerWeights>,
    pub final_norm: TensorId,
    pub lm_head: TensorId,
}

/// Full Phi-4 model decomposer
pub struct Phi4Model {
    metadata: ModelMetadata,
    decomposer: Phi4Decomposer,
}

impl Phi4Model {
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = Phi4Decomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    pub fn decompose(
        &self,
        builder: &mut GraphBuilder,
        input_ids: TensorId,
        weights: &Phi4ModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let vocab_size = self.metadata.vocab_size;

        let embed_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let hidden_states = builder.alloc_tensor(embed_shape);

        builder.add_op(
            MicroOpType::EmbeddingLookup {
                vocab_size,
                hidden_size: hidden,
            },
            vec![input_ids, weights.token_embeddings],
            vec![hidden_states],
            0,
        )?;

        let mut current = hidden_states;

        for (layer_idx, layer_weights) in weights.layers.iter().enumerate() {
            current = self.decomposer.decompose_layer(
                builder,
                current,
                layer_weights,
                batch_size,
                seq_len,
            )?;

            if layer_idx % 10 == 0 {
                tracing::debug!(
                    "Phi-4: decomposed layer {}/{}",
                    layer_idx,
                    self.metadata.num_layers
                );
            }
        }

        let final_norm_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let final_norm = builder.alloc_tensor(final_norm_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![current, weights.final_norm],
            vec![final_norm],
            (batch_size * seq_len * hidden) as u64,
        )?;

        let logits_shape = TensorShape::new(vec![batch_size, seq_len, vocab_size], DataType::F32);
        let logits = builder.alloc_tensor(logits_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: vocab_size,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![final_norm, weights.lm_head],
            vec![logits],
            (2 * batch_size * seq_len * hidden * vocab_size) as u64,
        )?;

        Ok(logits)
    }

    /// Decompose the model with standard API signature
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        input_token: TensorId,
        weight_ids: &Phi4ModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        self.decompose(builder, input_token, weight_ids, batch_size, seq_len)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> Phi4ModelWeights {
        let token_embeddings_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(self.allocate_layer_weights(builder));
        }

        let final_norm_shape = TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        let final_norm = builder.alloc_tensor(final_norm_shape);

        let lm_head_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.vocab_size],
            DataType::F32,
        );
        let lm_head = builder.alloc_tensor(lm_head_shape);

        Phi4ModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    fn allocate_layer_weights(&self, builder: &mut GraphBuilder) -> Phi4LayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let kv_hidden = self.metadata.num_kv_heads * (hidden / self.metadata.num_heads);

        let input_norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let post_attn_norm_shape = input_norm_shape.clone();
        let q_proj_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let k_proj_shape = TensorShape::new(vec![hidden, kv_hidden], DataType::F32);
        let v_proj_shape = k_proj_shape.clone();
        let o_proj_shape = q_proj_shape.clone();
        let gate_proj_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let up_proj_shape = gate_proj_shape.clone();
        let down_proj_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        Phi4LayerWeights {
            input_norm: builder.alloc_tensor(input_norm_shape),
            post_attn_norm: builder.alloc_tensor(post_attn_norm_shape),
            q_proj: builder.alloc_tensor(q_proj_shape),
            k_proj: builder.alloc_tensor(k_proj_shape),
            v_proj: builder.alloc_tensor(v_proj_shape),
            o_proj: builder.alloc_tensor(o_proj_shape),
            gate_proj: builder.alloc_tensor(gate_proj_shape),
            up_proj: builder.alloc_tensor(up_proj_shape),
            down_proj: builder.alloc_tensor(down_proj_shape),
        }
    }

    /// Get all weight tensor IDs in order
    pub fn get_weight_tensor_ids(&self, weights: &Phi4ModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        ids.push(weights.token_embeddings);

        for layer in &weights.layers {
            ids.push(layer.input_norm);
            ids.push(layer.q_proj);
            ids.push(layer.k_proj);
            ids.push(layer.v_proj);
            ids.push(layer.o_proj);
            ids.push(layer.post_attn_norm);
            ids.push(layer.gate_proj);
            ids.push(layer.up_proj);
            ids.push(layer.down_proj);
        }

        ids.push(weights.final_norm);
        ids.push(weights.lm_head);

        ids
    }
}
