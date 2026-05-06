//! CodeLlama model decomposer
//!
//! CodeLlama is a code-specialized variant of LLaMA with:
//! - Extended context length (16K)
//! - High RoPE theta (1M) for long context
//! - Infilling capability (specialized tokens)
//!
//! Architecturally identical to LLaMA, so we reuse the LlamaDecomposer.

use rullur_core::{Result, TensorId};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::llama::{LlamaDecomposer, TransformerLayerWeights};

/// CodeLlama decomposer
///
/// This is a thin wrapper around LlamaDecomposer since CodeLlama
/// shares the same architecture as LLaMA, just with different
/// hyperparameters (extended context, high RoPE theta).
pub struct CodeLlamaDecomposer {
    inner: LlamaDecomposer,
}

impl CodeLlamaDecomposer {
    /// Create a new CodeLlama decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self {
            inner: LlamaDecomposer::new(metadata),
        }
    }

    /// Decompose a single attention layer
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        self.inner.decompose_attention(
            builder, input, q_weight, k_weight, v_weight, o_weight, batch_size, seq_len,
        )
    }

    /// Decompose MLP (Feed-Forward) layer
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        gate_weight: TensorId,
        up_weight: TensorId,
        down_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        self.inner.decompose_mlp(
            builder,
            input,
            gate_weight,
            up_weight,
            down_weight,
            batch_size,
            seq_len,
        )
    }

    /// Decompose RMSNorm layer
    pub fn decompose_rms_norm(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        self.inner
            .decompose_rms_norm(builder, input, weight, batch_size, seq_len)
    }

    /// Decompose a full transformer layer
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &TransformerLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        self.inner
            .decompose_transformer_layer(builder, input, weights, batch_size, seq_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::{DataType, TensorShape};

    #[test]
    fn test_codellama_attention_decomposition() {
        let metadata = ModelMetadata::codellama_7b();
        let decomposer = CodeLlamaDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let q_weight = builder.alloc_tensor(weight_shape.clone());
        let k_weight = builder.alloc_tensor(weight_shape.clone());
        let v_weight = builder.alloc_tensor(weight_shape.clone());
        let o_weight = builder.alloc_tensor(weight_shape);

        let _output = decomposer
            .decompose_attention(
                &mut builder,
                input,
                q_weight,
                k_weight,
                v_weight,
                o_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 4 GEMMs + 1 RoPE + 1 Attention = 6 ops
        assert_eq!(builder.graph_mut().num_ops(), 6);
    }

    #[test]
    fn test_codellama_metadata_extended_context() {
        let metadata = ModelMetadata::codellama_7b();

        // CodeLlama uses extended context and high RoPE theta
        assert_eq!(metadata.max_seq_len, 16384);
        assert_eq!(metadata.rope_theta, 1000000.0);
    }
}
