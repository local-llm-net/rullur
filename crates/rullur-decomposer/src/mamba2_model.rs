//! Full Mamba2 model decomposition
//!
//! Mamba2 uses Structured State-Space Duality (SSD) for efficient sequence modeling.

use crate::graph::GraphBuilder;
use crate::mamba2::{Mamba2Config, Mamba2Decomposer, Mamba2LayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Mamba2 model weights
pub struct Mamba2ModelWeights {
    /// Token embedding weights [vocab_size, d_model]
    pub embedding: TensorId,

    /// Weights for each Mamba2 layer
    pub layers: Vec<Mamba2LayerWeights>,

    /// Final layer norm weight [d_model]
    pub final_norm: TensorId,

    /// LM head weights [d_model, vocab_size]
    pub lm_head: TensorId,
}

/// Full Mamba2 model decomposer
pub struct Mamba2Model {
    metadata: ModelMetadata,
    decomposer: Mamba2Decomposer,
}

impl Mamba2Model {
    /// Create a new Mamba2 model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = Mamba2Decomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: Mamba2Config) -> Self {
        let decomposer = Mamba2Decomposer::with_config(metadata.clone(), config);
        Self {
            metadata,
            decomposer,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get config
    pub fn config(&self) -> &Mamba2Config {
        self.decomposer.config()
    }

    /// Decompose the full Mamba2 model
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &Mamba2ModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let d_model = self.decomposer.config().d_model;

        // 1. Token embedding lookup
        let emb_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let embeddings = builder.alloc_tensor(emb_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: d_model,
            },
            vec![token_ids, weights.embedding],
            vec![embeddings],
            (batch_size * seq_len * d_model) as u64,
        )?;

        // 2. Pass through all Mamba2 layers
        let mut x = embeddings;
        for layer_weights in &weights.layers {
            x = self
                .decomposer
                .decompose_layer(builder, x, layer_weights, batch_size, seq_len)?;
        }

        // 3. Final layer normalization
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
                k: d_model,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![x, weights.lm_head],
            vec![logits],
            (2 * batch_size * seq_len * d_model * self.metadata.vocab_size) as u64,
        )?;

        Ok(logits)
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> Mamba2ModelWeights {
        let config = self.decomposer.config();
        let d_model = config.d_model;
        let d_inner = d_model * config.expand;
        let d_state = config.d_state;
        let nheads = config.nheads;
        let d_conv = config.d_conv;
        let in_proj_dim = d_inner + 2 * nheads * d_state + nheads;

        // Token embeddings
        let embedding = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, d_model],
            DataType::F32,
        ));

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(Mamba2LayerWeights {
                in_proj: builder
                    .alloc_tensor(TensorShape::new(vec![d_model, in_proj_dim], DataType::F32)),
                conv1d_weight: builder.alloc_tensor(TensorShape::new(
                    vec![d_inner / 2, 1, d_conv],
                    DataType::F32,
                )),
                conv1d_bias: builder
                    .alloc_tensor(TensorShape::new(vec![d_inner / 2], DataType::F32)),
                a_log: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
                d: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
                dt_bias: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
                norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
                out_proj: builder
                    .alloc_tensor(TensorShape::new(vec![d_model, d_model], DataType::F32)),
                layer_norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
            });
        }

        // Final norm
        let final_norm = builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32));

        // LM head
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![d_model, self.metadata.vocab_size],
            DataType::F32,
        ));

        Mamba2ModelWeights {
            embedding,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &Mamba2ModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.embedding);

        for layer in &weights.layers {
            ids.push(layer.in_proj);
            ids.push(layer.conv1d_weight);
            ids.push(layer.conv1d_bias);
            ids.push(layer.a_log);
            ids.push(layer.d);
            ids.push(layer.dt_bias);
            ids.push(layer.norm);
            ids.push(layer.out_proj);
            ids.push(layer.layer_norm);
        }

        ids.push(weights.final_norm);
        ids.push(weights.lm_head);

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
            architecture: ModelArchitecture::Mamba2,
            num_layers: 64,
            hidden_size: 768,
            intermediate_size: 1536,
            num_heads: 8,
            num_kv_heads: 8,
            vocab_size: 50280,
            max_seq_len: 4096,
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
            has_attention_bias: false,
            eos_token_id: None,
        };

        let model = Mamba2Model::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 64);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // embedding + (9 per layer * 64) + final_norm + lm_head = 1 + 576 + 1 + 1 = 579
        assert_eq!(weight_ids.len(), 579);
    }
}
