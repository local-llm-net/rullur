//! Full DeepSeek model decomposition

use crate::deepseek::{DeepSeekDecomposer, DeepSeekExpertWeights, DeepSeekLayerWeights};
use crate::graph::GraphBuilder;
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full DeepSeek model weights
pub struct DeepSeekModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<DeepSeekLayerWeights>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [hidden_size, vocab_size]
    pub lm_head: TensorId,
}

/// Full DeepSeek model decomposer
pub struct DeepSeekModel {
    metadata: ModelMetadata,
    decomposer: DeepSeekDecomposer,
}

impl DeepSeekModel {
    /// Create a new DeepSeek model decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let decomposer = DeepSeekDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
        }
    }

    /// Decompose the full DeepSeek model
    ///
    /// Input: token_ids [batch_size, seq_len] (f32, will be treated as indices)
    /// Output: logits [batch_size, seq_len, vocab_size] as f32
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &DeepSeekModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Embedding lookup: token_ids -> embeddings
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
        for (layer_idx, layer_weights) in weights.layers.iter().enumerate() {
            x = self.decomposer.decompose_transformer_layer(
                builder,
                x,
                layer_weights,
                layer_idx,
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
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> DeepSeekModelWeights {
        // Token embeddings
        let token_embeddings_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        for layer_idx in 0..self.metadata.num_layers {
            layers.push(self.allocate_layer_weights(builder, layer_idx));
        }

        // Final norm
        let final_norm_shape = TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        let final_norm = builder.alloc_tensor(final_norm_shape);

        // LM head
        let lm_head_shape = TensorShape::new(
            vec![self.metadata.hidden_size, self.metadata.vocab_size],
            DataType::F32,
        );
        let lm_head = builder.alloc_tensor(lm_head_shape);

        DeepSeekModelWeights {
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Allocate weights for a single transformer layer
    fn allocate_layer_weights(
        &self,
        builder: &mut GraphBuilder,
        layer_idx: usize,
    ) -> DeepSeekLayerWeights {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let num_heads = self.metadata.num_heads;
        let head_dim = self.metadata.head_dim();
        let kv_lora_rank = self.metadata.get_kv_lora_rank();
        let q_lora_rank = self.metadata.get_q_lora_rank();
        let rope_head_dim = self.metadata.get_rope_head_dim();
        let is_moe = self.metadata.is_moe_layer(layer_idx);

        // Normalization weights
        let norm_shape = TensorShape::new(vec![hidden], DataType::F32);
        let attn_norm = builder.alloc_tensor(norm_shape.clone());
        let mlp_norm = builder.alloc_tensor(norm_shape);

        // MLA attention weights
        // q_a_proj: [hidden, q_lora_rank]
        let q_a_proj_shape = TensorShape::new(vec![hidden, q_lora_rank], DataType::F32);
        let q_a_proj = builder.alloc_tensor(q_a_proj_shape);

        // q_b_proj: [q_lora_rank, num_heads * head_dim]
        let q_b_proj_shape = TensorShape::new(vec![q_lora_rank, num_heads * head_dim], DataType::F32);
        let q_b_proj = builder.alloc_tensor(q_b_proj_shape);

        // kv_a_proj: [hidden, kv_lora_rank + rope_head_dim]
        let kv_a_proj_shape = TensorShape::new(
            vec![hidden, kv_lora_rank + rope_head_dim],
            DataType::F32,
        );
        let kv_a_proj = builder.alloc_tensor(kv_a_proj_shape);

        // kv_b_proj: [kv_lora_rank, num_heads * (head_dim - rope_head_dim) * 2]
        let kv_nope_dim = head_dim - rope_head_dim;
        let kv_b_proj_shape = TensorShape::new(
            vec![kv_lora_rank, num_heads * kv_nope_dim * 2],
            DataType::F32,
        );
        let kv_b_proj = builder.alloc_tensor(kv_b_proj_shape);

        // o_proj: [num_heads * head_dim, hidden]
        let o_proj_shape = TensorShape::new(vec![num_heads * head_dim, hidden], DataType::F32);
        let o_proj = builder.alloc_tensor(o_proj_shape);

        // MLP weights depend on whether this is an MoE layer
        let (router, shared_experts, experts, dense_gate, dense_up, dense_down) = if is_moe {
            let num_experts = self.metadata.get_num_experts();
            let num_shared = self.metadata.get_num_shared_experts();

            // Router weight: [hidden, num_experts]
            let router_shape = TensorShape::new(vec![hidden, num_experts], DataType::F32);
            let router = Some(builder.alloc_tensor(router_shape));

            // Shared expert weights
            let shared = if num_shared > 0 {
                Some(self.allocate_expert_weights(builder, hidden, intermediate))
            } else {
                None
            };

            // Routed expert weights
            let mut expert_weights = Vec::with_capacity(num_experts);
            for _ in 0..num_experts {
                expert_weights.push(self.allocate_expert_weights(builder, hidden, intermediate));
            }

            (router, shared, expert_weights, None, None, None)
        } else {
            // Dense layer weights
            let gate_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
            let up_shape = gate_shape.clone();
            let down_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

            (
                None,
                None,
                Vec::new(),
                Some(builder.alloc_tensor(gate_shape)),
                Some(builder.alloc_tensor(up_shape)),
                Some(builder.alloc_tensor(down_shape)),
            )
        };

        DeepSeekLayerWeights {
            attn_norm,
            mlp_norm,
            q_a_proj,
            q_b_proj,
            kv_a_proj,
            kv_b_proj,
            o_proj,
            router,
            shared_experts,
            experts,
            dense_gate_proj: dense_gate,
            dense_up_proj: dense_up,
            dense_down_proj: dense_down,
        }
    }

    /// Allocate weights for a single expert
    fn allocate_expert_weights(
        &self,
        builder: &mut GraphBuilder,
        hidden: usize,
        intermediate: usize,
    ) -> DeepSeekExpertWeights {
        let gate_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);
        let up_shape = gate_shape.clone();
        let down_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);

        DeepSeekExpertWeights {
            gate_proj: builder.alloc_tensor(gate_shape),
            up_proj: builder.alloc_tensor(up_shape),
            down_proj: builder.alloc_tensor(down_shape),
        }
    }

    /// Get all weight tensor IDs in order for setting inputs
    pub fn get_weight_tensor_ids(&self, weights: &DeepSeekModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Token embeddings
        ids.push(weights.token_embeddings);

        // All layer weights
        for layer in &weights.layers {
            // Normalization
            ids.push(layer.attn_norm);

            // MLA attention
            ids.push(layer.q_a_proj);
            ids.push(layer.q_b_proj);
            ids.push(layer.kv_a_proj);
            ids.push(layer.kv_b_proj);
            ids.push(layer.o_proj);

            ids.push(layer.mlp_norm);

            // MLP weights
            if let Some(router) = layer.router {
                ids.push(router);

                // Shared experts
                if let Some(ref shared) = layer.shared_experts {
                    ids.push(shared.gate_proj);
                    ids.push(shared.up_proj);
                    ids.push(shared.down_proj);
                }

                // Routed experts
                for expert in &layer.experts {
                    ids.push(expert.gate_proj);
                    ids.push(expert.up_proj);
                    ids.push(expert.down_proj);
                }
            } else {
                // Dense layer
                if let Some(gate) = layer.dense_gate_proj {
                    ids.push(gate);
                }
                if let Some(up) = layer.dense_up_proj {
                    ids.push(up);
                }
                if let Some(down) = layer.dense_down_proj {
                    ids.push(down);
                }
            }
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
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights_v2_lite() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v2_lite();
        let model = DeepSeekModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // Check we have the right number of layers
        assert_eq!(weights.layers.len(), 27);

        // First layer should be dense (no router)
        assert!(weights.layers[0].router.is_none());
        assert!(weights.layers[0].dense_gate_proj.is_some());

        // Second layer should be MoE
        assert!(weights.layers[1].router.is_some());
        assert!(weights.layers[1].shared_experts.is_some());
        assert_eq!(weights.layers[1].experts.len(), 64);
    }

    #[test]
    fn test_deepseek_v3_weights() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v3();
        let model = DeepSeekModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // 61 layers
        assert_eq!(weights.layers.len(), 61);

        // MoE layers should have 256 experts
        assert_eq!(weights.layers[1].experts.len(), 256);

        // Shared expert should exist
        assert!(weights.layers[1].shared_experts.is_some());
    }

    #[test]
    fn test_get_weight_tensor_ids() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v2_lite();
        let model = DeepSeekModel::new(metadata);
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);
        let weight_ids = model.get_weight_tensor_ids(&weights);

        // Verify we have a non-empty list of weight IDs
        assert!(!weight_ids.is_empty());

        // Per dense layer: attn_norm + 5 MLA + mlp_norm + 3 MLP = 10
        // Per MoE layer: attn_norm + 5 MLA + mlp_norm + router + 3 shared + 64*3 routed = 10 + 192 + 4 = 206
        // Global: 1 (embed) + 1 (final_norm) + 1 (lm_head) = 3
        // Total: 3 + 1*10 + 26*206 = 3 + 10 + 5356 = 5369
        // This is a large model!
    }

    #[test]
    fn test_metadata_accessors() {
        let metadata = rullur_model_loader::ModelMetadata::deepseek_v2();

        assert_eq!(metadata.architecture, ModelArchitecture::DeepSeekV2);
        assert!(metadata.is_deepseek());
        assert!(metadata.uses_mla());
        assert!(!metadata.uses_alibi());
        assert_eq!(metadata.get_kv_lora_rank(), 512);
        assert_eq!(metadata.get_q_lora_rank(), 1536);
        assert_eq!(metadata.get_num_shared_experts(), 2);
    }
}
