//! Yi model decomposer
//!
//! Yi is a high-performance Chinese-English LLM with:
//! - Very high RoPE theta (5M) for long context potential
//! - Aggressive GQA (Yi-34B: 4 KV heads for 56 Q heads = 14:1 ratio)
//! - Otherwise identical to LLaMA architecture
//!
//! Architecturally identical to LLaMA, so we reuse the LlamaDecomposer.

use rullur_core::{Result, TensorId};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::llama::{LlamaDecomposer, TransformerLayerWeights};

/// Yi decomposer
///
/// Yi models share the same architecture as LLaMA but with:
/// - Very high RoPE theta (5M vs 10K) for longer context
/// - More aggressive GQA ratios
pub struct YiDecomposer {
    inner: LlamaDecomposer,
}

impl YiDecomposer {
    /// Create a new Yi decomposer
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
    fn test_yi_attention_decomposition() {
        let metadata = ModelMetadata::yi_6b();
        let decomposer = YiDecomposer::new(metadata.clone());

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
    fn test_yi_metadata_high_rope_theta() {
        let metadata = ModelMetadata::yi_6b();

        // Yi uses very high RoPE theta for long context
        assert_eq!(metadata.rope_theta, 5000000.0);
        // Yi uses aggressive GQA
        assert!(metadata.uses_gqa());
        assert_eq!(metadata.num_kv_heads, 4); // 8:1 ratio for Yi-6B
    }

    #[test]
    fn test_yi_34b_gqa() {
        let metadata = ModelMetadata::yi_34b();

        // Yi-34B uses even more aggressive GQA
        assert_eq!(metadata.num_heads, 56);
        assert_eq!(metadata.num_kv_heads, 8); // 7:1 ratio
    }
}
