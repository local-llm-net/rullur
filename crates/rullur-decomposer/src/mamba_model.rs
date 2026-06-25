//! Full Mamba model decomposition
//!
//! Mamba is a state-space model with selective scan mechanism.

use crate::graph::GraphBuilder;
use crate::mamba::{MambaConfig, MambaDecomposer, MambaLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Mamba model weights
pub struct MambaModelWeights {
    /// Token embedding weights [vocab_size, d_model]
    pub embedding: TensorId,

    /// Weights for each Mamba layer
    pub layers: Vec<MambaLayerWeights>,

    /// Final layer norm weight [d_model]
    pub final_norm: TensorId,

    /// LM head weights [d_model, vocab_size]
    pub lm_head: TensorId,
}

/// Full Mamba model decomposer
pub struct MambaModel {
    metadata: ModelMetadata,
    decomposer: MambaDecomposer,
}

impl MambaModel {
    /// Create a new Mamba model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = MambaDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: MambaConfig) -> Self {
        let decomposer = MambaDecomposer::with_config(metadata.clone(), config);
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
    pub fn config(&self) -> &MambaConfig {
        self.decomposer.config()
    }

    /// Decompose the full Mamba model
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &MambaModelWeights,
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

        // 2. Pass through all Mamba layers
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
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> MambaModelWeights {
        let config = self.decomposer.config();
        let d_model = config.d_model;
        let d_inner = config.d_inner;
        let d_state = config.d_state;
        let d_conv = config.d_conv;
        let dt_rank = config.dt_rank;
        let x_proj_dim = dt_rank + 2 * d_state;

        // Token embeddings
        let embedding = builder.alloc_tensor(TensorShape::new(
            vec![self.metadata.vocab_size, d_model],
            DataType::F32,
        ));

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            layers.push(MambaLayerWeights {
                in_proj: builder
                    .alloc_tensor(TensorShape::new(vec![d_model, 2 * d_inner], DataType::F32)),
                conv1d_weight: builder
                    .alloc_tensor(TensorShape::new(vec![d_inner, 1, d_conv], DataType::F32)),
                conv1d_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
                x_proj: builder
                    .alloc_tensor(TensorShape::new(vec![d_inner, x_proj_dim], DataType::F32)),
                dt_proj_weight: builder
                    .alloc_tensor(TensorShape::new(vec![dt_rank, d_inner], DataType::F32)),
                dt_proj_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
                a_log: builder
                    .alloc_tensor(TensorShape::new(vec![d_inner, d_state], DataType::F32)),
                d: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
                out_proj: builder
                    .alloc_tensor(TensorShape::new(vec![d_inner, d_model], DataType::F32)),
                norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
            });
        }

        // Final norm
        let final_norm = builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32));

        // LM head
        let lm_head = builder.alloc_tensor(TensorShape::new(
            vec![d_model, self.metadata.vocab_size],
            DataType::F32,
        ));

        MambaModelWeights {
            embedding,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Get all weight tensor IDs
    pub fn get_weight_tensor_ids(&self, weights: &MambaModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();
        ids.push(weights.embedding);

        for layer in &weights.layers {
            ids.push(layer.in_proj);
            ids.push(layer.conv1d_weight);
            ids.push(layer.conv1d_bias);
            ids.push(layer.x_proj);
            ids.push(layer.dt_proj_weight);
            ids.push(layer.dt_proj_bias);
            ids.push(layer.a_log);
            ids.push(layer.d);
            ids.push(layer.out_proj);
            ids.push(layer.norm);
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
            architecture: ModelArchitecture::Mamba,
            num_layers: 48,
            hidden_size: 768,
            intermediate_size: 1536,
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 50280,
            max_seq_len: 2048,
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

        let model = MambaModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        assert_eq!(weights.layers.len(), 48);

        let weight_ids = model.get_weight_tensor_ids(&weights);
        // embedding + (10 per layer * 48) + final_norm + lm_head = 1 + 480 + 1 + 1 = 483
        assert_eq!(weight_ids.len(), 483);
    }
}
