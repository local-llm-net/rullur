//! Full Whisper model decomposition (stub)
//!
//! This stub allocates encoder and decoder weights but only wires
//! the decoder path for text generation. Full encoder-decoder support
//! will be added in a future update.

use crate::graph::GraphBuilder;
use crate::whisper::{
    WhisperDecomposer, WhisperDecoderLayerWeights, WhisperEncoderLayerWeights,
};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Whisper model weights
pub struct WhisperModelWeights {
    /// Encoder layer weights (reserved)
    pub encoder_layers: Vec<WhisperEncoderLayerWeights>,

    /// Decoder token embedding weights [vocab_size, hidden_size]
    pub decoder_embed_tokens: TensorId,

    /// Decoder layer weights
    pub decoder_layers: Vec<WhisperDecoderLayerWeights>,

    /// Decoder final layer norm weight [hidden_size]
    pub decoder_layer_norm: TensorId,

    /// Output projection weights [hidden_size, vocab_size]
    pub proj_out: TensorId,
}

/// Full Whisper model decomposer
pub struct WhisperModel {
    metadata: ModelMetadata,
    decomposer: WhisperDecomposer,
    encoder_num_layers: usize,
}

impl WhisperModel {
    /// Create a new Whisper model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = WhisperDecomposer::new(metadata.clone());
        // Whisper uses the same number of encoder and decoder layers
        let encoder_num_layers = metadata.num_layers;
        Self {
            metadata,
            decomposer,
            encoder_num_layers,
        }
    }

    /// Decompose the Whisper decoder for text generation
    ///
    /// Input: token_ids [batch_size, seq_len]
    /// Output: logits [batch_size, seq_len, vocab_size]
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &WhisperModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Embedding lookup using decoder embed tokens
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
            vec![token_ids, weights.decoder_embed_tokens],
            vec![embeddings],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        // 2. Pass through all decoder layers
        let mut x = embeddings;
        for layer_weights in &weights.decoder_layers {
            x = self.decomposer.decompose_decoder_layer(
                builder,
                x,
                layer_weights,
                batch_size,
                seq_len,
            )?;
        }

        // 3. Final layer normalization
        x = self.decomposer.decompose_layer_norm(
            builder,
            x,
            weights.decoder_layer_norm,
            batch_size,
            seq_len,
        )?;

        // 4. Output projection
        let proj_out_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.vocab_size],
            DataType::F32,
        );
        let logits = builder.alloc_tensor(proj_out_shape);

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
            vec![x, weights.proj_out],
            vec![logits],
            (2 * batch_size * seq_len * self.metadata.hidden_size * self.metadata.vocab_size)
                as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> WhisperModelWeights {
        // Allocate encoder layer weights (reserved for future use)
        let mut encoder_layers = Vec::with_capacity(self.encoder_num_layers);
        for _ in 0..self.encoder_num_layers {
            encoder_layers.push(self.allocate_encoder_layer_weights(builder));
        }

        // Decoder token embeddings
        let decoder_embed_tokens_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let decoder_embed_tokens = builder.alloc_tensor(decoder_embed_tokens_shape);

        // Allocate decoder layer weights
        let mut decoder_layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            decoder_layers.push(self.allocate_decoder_layer_weights(builder));
        }

        // Decoder final layer norm
        let decoder_layer_norm_shape =
            TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        let decoder_layer_norm = builder.alloc_tensor(decoder_layer_norm_shape);

        // Output projection
        let proj_out_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.vocab_size],
            DataType::F32,
        );
        let proj_out = builder.alloc_tensor(proj_out_shape);

        WhisperModelWeights {
            encoder_layers,
            decoder_embed_tokens,
            decoder_layers,
            decoder_layer_norm,
            proj_out,
        }
    }

    /// Allocate weights for a single encoder layer
    fn allocate_encoder_layer_weights(
        &self,
        builder: &mut GraphBuilder,
    ) -> WhisperEncoderLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        let attn_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let fc1_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let fc2_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);

        WhisperEncoderLayerWeights {
            self_attn_q_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_k_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_v_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_out_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_layer_norm_weight: builder.alloc_tensor(norm_shape.clone()),
            fc1_weight: builder.alloc_tensor(fc1_shape),
            fc2_weight: builder.alloc_tensor(fc2_shape),
            final_layer_norm_weight: builder.alloc_tensor(norm_shape),
        }
    }

    /// Allocate weights for a single decoder layer
    fn allocate_decoder_layer_weights(
        &self,
        builder: &mut GraphBuilder,
    ) -> WhisperDecoderLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        let attn_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let fc1_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let fc2_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);

        WhisperDecoderLayerWeights {
            self_attn_q_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_k_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_v_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_out_weight: builder.alloc_tensor(attn_shape.clone()),
            self_attn_layer_norm_weight: builder.alloc_tensor(norm_shape.clone()),
            encoder_attn_q_weight: builder.alloc_tensor(attn_shape.clone()),
            encoder_attn_k_weight: builder.alloc_tensor(attn_shape.clone()),
            encoder_attn_v_weight: builder.alloc_tensor(attn_shape.clone()),
            encoder_attn_out_weight: builder.alloc_tensor(attn_shape.clone()),
            encoder_attn_layer_norm_weight: builder.alloc_tensor(norm_shape.clone()),
            fc1_weight: builder.alloc_tensor(fc1_shape),
            fc2_weight: builder.alloc_tensor(fc2_shape),
            final_layer_norm_weight: builder.alloc_tensor(norm_shape),
        }
    }

    /// Get all weight tensor IDs in order for setting inputs
    pub fn get_weight_tensor_ids(&self, weights: &WhisperModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Encoder layers first (reserved)
        for layer in &weights.encoder_layers {
            ids.push(layer.self_attn_q_weight);
            ids.push(layer.self_attn_k_weight);
            ids.push(layer.self_attn_v_weight);
            ids.push(layer.self_attn_out_weight);
            ids.push(layer.self_attn_layer_norm_weight);
            ids.push(layer.fc1_weight);
            ids.push(layer.fc2_weight);
            ids.push(layer.final_layer_norm_weight);
        }

        // Decoder embed tokens
        ids.push(weights.decoder_embed_tokens);

        // Decoder layers
        for layer in &weights.decoder_layers {
            ids.push(layer.self_attn_q_weight);
            ids.push(layer.self_attn_k_weight);
            ids.push(layer.self_attn_v_weight);
            ids.push(layer.self_attn_out_weight);
            ids.push(layer.self_attn_layer_norm_weight);
            ids.push(layer.encoder_attn_q_weight);
            ids.push(layer.encoder_attn_k_weight);
            ids.push(layer.encoder_attn_v_weight);
            ids.push(layer.encoder_attn_out_weight);
            ids.push(layer.encoder_attn_layer_norm_weight);
            ids.push(layer.fc1_weight);
            ids.push(layer.fc2_weight);
            ids.push(layer.final_layer_norm_weight);
        }

        // Decoder final layer norm
        ids.push(weights.decoder_layer_norm);

        // Output projection
        ids.push(weights.proj_out);

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights() {
        let metadata = rullur_model_loader::ModelMetadata::whisper_base();
        let model = WhisperModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // Check encoder and decoder layers
        assert_eq!(weights.encoder_layers.len(), 6);
        assert_eq!(weights.decoder_layers.len(), 6);

        // Check weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);
        // Encoder: 8 per layer * 6 = 48
        // Decoder embed: 1
        // Decoder: 13 per layer * 6 = 78
        // Decoder layer norm: 1
        // Proj out: 1
        // Total: 48 + 1 + 78 + 1 + 1 = 129
        assert_eq!(weight_ids.len(), 129);
    }

    #[test]
    fn test_whisper_metadata() {
        let metadata = rullur_model_loader::ModelMetadata::whisper_base();

        assert_eq!(metadata.architecture, ModelArchitecture::Whisper);
        assert_eq!(metadata.num_layers, 6);
        assert_eq!(metadata.hidden_size, 512);
        assert_eq!(metadata.vocab_size, 51865);
    }
}
