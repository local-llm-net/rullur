//! Full Gemma-2 model decomposition

use crate::gemma2::{Gemma2Decomposer, Gemma2LayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

/// Full Gemma-2 model weights
pub struct Gemma2ModelWeights {
    pub token_embeddings: TensorId,
    pub layers: Vec<Gemma2LayerWeights>,
    pub final_norm: TensorId,
    pub lm_head: Option<TensorId>,
}

/// Full Gemma-2 model decomposer
pub struct Gemma2Model {
    metadata: ModelMetadata,
    decomposer: Gemma2Decomposer,
}

impl Gemma2Model {
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = Gemma2Decomposer::new(metadata.clone());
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
        weights: &Gemma2ModelWeights,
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

        // Gemma-2 rescales embeddings by sqrt(hidden_size)
        let scaled_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let scaled = builder.alloc_tensor(scaled_shape);

        let scale = (hidden as f32).sqrt();
        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Mul,
            },
            vec![hidden_states],
            vec![scaled],
            0,
        )?;

        let mut current = scaled;

        for (layer_idx, layer_weights) in weights.layers.iter().enumerate() {
            current = self.decomposer.decompose_layer(
                builder,
                current,
                layer_weights,
                layer_idx,
                batch_size,
                seq_len,
            )?;

            if layer_idx % 10 == 0 {
                tracing::debug!(
                    "Gemma-2: decomposed layer {}/{}",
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
