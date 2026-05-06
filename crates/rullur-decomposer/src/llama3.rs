//! Llama 3 model decomposer
//!
//! Llama 3 is Meta's third-generation LLaMA with:
//! - Extended vocabulary (128K tokens)
//! - Higher RoPE theta (500K for Llama 3.1)
//! - Same architecture as LLaMA 2
//!
//! Architecturally identical to LLaMA 2, so we reuse the LlamaDecomposer.

use rullur_core::{Result, TensorId};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::llama::{LlamaDecomposer, TransformerLayerWeights};

/// Llama 3 decomposer
///
/// Llama 3 models share the same architecture as LLaMA 2 but with:
/// - Extended vocabulary (128K tokens)
/// - Higher RoPE theta (500K for long context)
/// - Grouped Query Attention (GQA)
pub struct Llama3Decomposer {
    inner: LlamaDecomposer,
}

impl Llama3Decomposer {
    /// Create a new Llama 3 decomposer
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
    fn test_llama3_attention_decomposition() {
        let metadata = ModelMetadata::llama3_8b();
        let decomposer = Llama3Decomposer::new(metadata.clone());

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
    fn test_llama3_metadata_extended_vocab() {
        let metadata = ModelMetadata::llama3_8b();

        // Llama 3 uses extended vocabulary
        assert_eq!(metadata.vocab_size, 128256);
        // High RoPE theta for long context
        assert_eq!(metadata.rope_theta, 500000.0);
        // GQA
        assert!(metadata.uses_gqa());
    }

    #[test]
    fn test_llama3_1_405b() {
        let metadata = ModelMetadata::llama3_1_405b();

        assert_eq!(metadata.num_layers, 126);
        assert_eq!(metadata.hidden_size, 16384);
        // Llama 3.1 405B uses 8 KV heads (16:1 GQA ratio)
        assert_eq!(metadata.num_kv_heads, 8);
    }
}
