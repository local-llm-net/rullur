//! Aquila model decomposer
//!
//! Aquila is a Chinese-English bilingual LLM with:
//! - LLaMA-like architecture
//! - RoPE positional encoding
//!
//! Architecturally identical to LLaMA, so we reuse the LlamaDecomposer.

use rullur_core::{Result, TensorId};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::llama::{LlamaDecomposer, TransformerLayerWeights};

/// Aquila decomposer
///
/// Aquila uses the same architecture as LLaMA with different weight naming.
pub struct AquilaDecomposer {
    inner: LlamaDecomposer,
}

impl AquilaDecomposer {
    /// Create a new Aquila decomposer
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
    use rullur_model_loader::ModelArchitecture;

    fn aquila_7b_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Aquila,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 100000,
            max_seq_len: 2048,
            rope_theta: 10000.0,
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
    fn test_aquila_attention_decomposition() {
        let metadata = aquila_7b_metadata();
        let decomposer = AquilaDecomposer::new(metadata.clone());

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
}
