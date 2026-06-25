//! E5-Mistral embedding model decomposer
//!
//! E5-Mistral uses Mistral backbone with LastTokenPooling for embeddings.

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::mistral::MistralDecomposer;

/// E5-Mistral decomposer
pub struct E5MistralDecomposer {
    mistral_decomposer: MistralDecomposer,
    metadata: ModelMetadata,
}

impl E5MistralDecomposer {
    /// Create a new E5-Mistral decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let mistral_decomposer = MistralDecomposer::new(metadata.clone());
        Self {
            mistral_decomposer,
            metadata,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get inner Mistral decomposer
    pub fn mistral_decomposer(&self) -> &MistralDecomposer {
        &self.mistral_decomposer
    }

    /// Decompose LastTokenPooling
    pub fn decompose_last_token_pooling(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        let output_shape = TensorShape::new(vec![batch_size, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::LastTokenPooling { hidden_dim: hidden },
            vec![input],
            vec![output],
            (batch_size * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose L2 normalization
    pub fn decompose_l2_normalize(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        let output_shape = TensorShape::new(vec![batch_size, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::L2Normalize {
                dim: hidden,
                eps: 1e-12,
            },
            vec![input],
            vec![output],
            (batch_size * hidden) as u64,
        )?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn e5_mistral_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::E5Mistral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32000,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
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
        }
    }

    #[test]
    fn test_e5_mistral_pooling() {
        let metadata = e5_mistral_metadata();
        let decomposer = E5MistralDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 4;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let pooled = decomposer
            .decompose_last_token_pooling(&mut builder, input, batch_size)
            .unwrap();

        let normalized = decomposer
            .decompose_l2_normalize(&mut builder, pooled, batch_size)
            .unwrap();

        assert!(normalized.0 > 0);
        assert_eq!(builder.graph_mut().num_ops(), 2);
    }
}
