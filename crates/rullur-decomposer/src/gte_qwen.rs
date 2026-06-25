//! GTE-Qwen embedding model decomposer
//!
//! GTE-Qwen uses Qwen backbone with MeanPooling for embeddings.

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::qwen::QwenDecomposer;

/// GTE-Qwen decomposer
pub struct GteQwenDecomposer {
    qwen_decomposer: QwenDecomposer,
    metadata: ModelMetadata,
}

impl GteQwenDecomposer {
    /// Create a new GTE-Qwen decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let qwen_decomposer = QwenDecomposer::new(metadata.clone());
        Self {
            qwen_decomposer,
            metadata,
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get inner Qwen decomposer
    pub fn qwen_decomposer(&self) -> &QwenDecomposer {
        &self.qwen_decomposer
    }

    /// Decompose MeanPooling
    pub fn decompose_mean_pooling(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        let output_shape = TensorShape::new(vec![batch_size, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::MeanPooling {
                seq_len,
                hidden_dim: hidden,
            },
            vec![input],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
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

    fn gte_qwen_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::GteQwen,
            num_layers: 24,
            hidden_size: 1024,
            intermediate_size: 2816,
            num_heads: 16,
            num_kv_heads: 16,
            vocab_size: 151936,
            max_seq_len: 8192,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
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
        }
    }

    #[test]
    fn test_gte_qwen_pooling() {
        let metadata = gte_qwen_metadata();
        let decomposer = GteQwenDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 4;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let pooled = decomposer
            .decompose_mean_pooling(&mut builder, input, batch_size, seq_len)
            .unwrap();

        let normalized = decomposer
            .decompose_l2_normalize(&mut builder, pooled, batch_size)
            .unwrap();

        assert!(normalized.0 > 0);
        assert_eq!(builder.graph_mut().num_ops(), 2);
    }
}
