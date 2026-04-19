//! Full Qwen-2.5 model decomposition

use crate::graph::GraphBuilder;
use crate::qwen25::{Qwen25Decomposer, Qwen25ExpertWeights, Qwen25LayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

/// Full Qwen-2.5 model weights
pub struct Qwen25ModelWeights {
    pub token_embeddings: TensorId,
    pub layers: Vec<Qwen25LayerWeights>,
    pub final_norm: TensorId,
    pub lm_head: Option<TensorId>,
}

/// Full Qwen-2.5 model decomposer
pub struct Qwen25Model {
    metadata: ModelMetadata,
    decomposer: Qwen25Decomposer,
}

impl Qwen25Model {
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = Qwen25Decomposer::new(metadata.clone());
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
        weights: &Qwen25ModelWeights,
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
                    "Qwen-2.5: decomposed layer {}/{}",
                    layer_idx,
                    self.metadata.num_layers
                );
            }
        }

        let final_norm_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let final_norm = builder.alloc_tensor(final_norm_shape);

        builder.add_op(
            MicroOpType::RmsNorm {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![current, weights.final_norm],
            vec![final_norm],
            (batch_size * seq_len * hidden) as u64,
        )?;

        let lm_head = weights.lm_head.unwrap_or(weights.token_embeddings);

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
            vec![final_norm, lm_head],
            vec![logits],
            (2 * batch_size * seq_len * hidden * vocab_size) as u64,
        )?;

        Ok(logits)
    }
}
