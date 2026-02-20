//! BLOOM weight loading utilities
//!
//! BLOOM uses:
//! - ALiBi positional encoding
//! - LayerNorm (not RMSNorm) with biases
//! - Standard attention (not fused QKV)
//! - Large vocabulary (250K+ tokens)
//!
//! HuggingFace weight naming convention:
//! - transformer.word_embeddings.weight
//! - transformer.word_embeddings_layernorm.weight
//! - transformer.word_embeddings_layernorm.bias
//! - transformer.h.{i}.input_layernorm.weight
//! - transformer.h.{i}.input_layernorm.bias
//! - transformer.h.{i}.self_attention.query_key_value.weight
//! - transformer.h.{i}.self_attention.query_key_value.bias
//! - transformer.h.{i}.self_attention.dense.weight
//! - transformer.h.{i}.self_attention.dense.bias
//! - transformer.h.{i}.post_attention_layernorm.weight
//! - transformer.h.{i}.post_attention_layernorm.bias
//! - transformer.h.{i}.mlp.dense_h_to_4h.weight
//! - transformer.h.{i}.mlp.dense_h_to_4h.bias
//! - transformer.h.{i}.mlp.dense_4h_to_h.weight
//! - transformer.h.{i}.mlp.dense_4h_to_h.bias
//! - transformer.ln_f.weight
//! - transformer.ln_f.bias
//! - lm_head.weight

use crate::ModelWeights;

/// Weight names for the full BLOOM model
pub struct BloomWeightNames {
    /// Token embedding weight
    pub token_embeddings: String,
    /// Embedding LayerNorm weight
    pub embed_norm_weight: String,
    /// Embedding LayerNorm bias
    pub embed_norm_bias: String,

    /// Weight names for each layer
    pub layers: Vec<BloomLayerWeightNames>,

    /// Final LayerNorm weight
    pub final_norm_weight: String,
    /// Final LayerNorm bias
    pub final_norm_bias: String,

    /// LM head weight
    pub lm_head: String,
}

/// Weight names for a single BLOOM layer
#[derive(Clone)]
pub struct BloomLayerWeightNames {
    // Input LayerNorm
    pub input_norm_weight: String,
    pub input_norm_bias: String,

    // Fused QKV projection (with bias)
    pub qkv_weight: String,
    pub qkv_bias: String,

    // Output projection (with bias)
    pub o_proj_weight: String,
    pub o_proj_bias: String,

    // Post-attention LayerNorm
    pub post_attn_norm_weight: String,
    pub post_attn_norm_bias: String,

    // MLP weights (with biases)
    pub mlp_up_weight: String,
    pub mlp_up_bias: String,
    pub mlp_down_weight: String,
    pub mlp_down_bias: String,
}

impl BloomWeightNames {
    /// Create weight names for BLOOM model
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            layers.push(BloomLayerWeightNames {
                input_norm_weight: format!(
                    "transformer.h.{}.input_layernorm.weight",
                    layer_idx
                ),
                input_norm_bias: format!("transformer.h.{}.input_layernorm.bias", layer_idx),
                qkv_weight: format!(
                    "transformer.h.{}.self_attention.query_key_value.weight",
                    layer_idx
                ),
                qkv_bias: format!(
                    "transformer.h.{}.self_attention.query_key_value.bias",
                    layer_idx
                ),
                o_proj_weight: format!(
                    "transformer.h.{}.self_attention.dense.weight",
                    layer_idx
                ),
                o_proj_bias: format!("transformer.h.{}.self_attention.dense.bias", layer_idx),
                post_attn_norm_weight: format!(
                    "transformer.h.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                post_attn_norm_bias: format!(
                    "transformer.h.{}.post_attention_layernorm.bias",
                    layer_idx
                ),
                mlp_up_weight: format!("transformer.h.{}.mlp.dense_h_to_4h.weight", layer_idx),
                mlp_up_bias: format!("transformer.h.{}.mlp.dense_h_to_4h.bias", layer_idx),
                mlp_down_weight: format!("transformer.h.{}.mlp.dense_4h_to_h.weight", layer_idx),
                mlp_down_bias: format!("transformer.h.{}.mlp.dense_4h_to_h.bias", layer_idx),
            });
        }

        Self {
            token_embeddings: "transformer.word_embeddings.weight".to_string(),
            embed_norm_weight: "transformer.word_embeddings_layernorm.weight".to_string(),
            embed_norm_bias: "transformer.word_embeddings_layernorm.bias".to_string(),
            layers,
            final_norm_weight: "transformer.ln_f.weight".to_string(),
            final_norm_bias: "transformer.ln_f.bias".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Create weight names for BLOOM 560M
    pub fn bloom_560m() -> Self {
        Self::new(24)
    }

    /// Create weight names for BLOOM 1.7B
    pub fn bloom_1b7() -> Self {
        Self::new(24)
    }

    /// Create weight names for BLOOM 3B
    pub fn bloom_3b() -> Self {
        Self::new(30)
    }

    /// Create weight names for BLOOM 7B
    pub fn bloom_7b() -> Self {
        Self::new(30)
    }

    /// Create weight names for BLOOM 176B
    pub fn bloom_176b() -> Self {
        Self::new(70)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());
        names.push(self.embed_norm_weight.as_str());
        names.push(self.embed_norm_bias.as_str());

        for layer in &self.layers {
            names.push(layer.input_norm_weight.as_str());
            names.push(layer.input_norm_bias.as_str());
            names.push(layer.qkv_weight.as_str());
            names.push(layer.qkv_bias.as_str());
            names.push(layer.o_proj_weight.as_str());
            names.push(layer.o_proj_bias.as_str());
            names.push(layer.post_attn_norm_weight.as_str());
            names.push(layer.post_attn_norm_bias.as_str());
            names.push(layer.mlp_up_weight.as_str());
            names.push(layer.mlp_up_bias.as_str());
            names.push(layer.mlp_down_weight.as_str());
            names.push(layer.mlp_down_bias.as_str());
        }

        names.push(self.final_norm_weight.as_str());
        names.push(self.final_norm_bias.as_str());
        names.push(self.lm_head.as_str());

        names
    }

    /// Extract weights from ModelWeights in order
    pub fn extract_weights<'a>(&self, weights: &'a ModelWeights) -> Vec<Option<&'a [u8]>> {
        self.all_names()
            .iter()
            .map(|name| weights.get(name))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bloom_7b_weight_names() {
        let names = BloomWeightNames::bloom_7b();

        assert_eq!(names.token_embeddings, "transformer.word_embeddings.weight");
        assert_eq!(names.layers.len(), 30);

        // BLOOM has embedding LayerNorm
        assert_eq!(
            names.embed_norm_weight,
            "transformer.word_embeddings_layernorm.weight"
        );

        // Check layer weight names include biases
        assert_eq!(
            names.layers[0].qkv_bias,
            "transformer.h.0.self_attention.query_key_value.bias"
        );
    }

    #[test]
    fn test_bloom_176b() {
        let names = BloomWeightNames::bloom_176b();
        assert_eq!(names.layers.len(), 70);
    }

    #[test]
    fn test_all_names_count() {
        let names = BloomWeightNames::new(2);
        let all = names.all_names();

        // Per layer: 12 weights (input_norm w/b, qkv w/b, o w/b, post_attn_norm w/b, mlp_up w/b, mlp_down w/b)
        // Global: embed + embed_norm w/b + final_norm w/b + lm_head = 6
        // Total: 2 * 12 + 6 = 30
        assert_eq!(all.len(), 30);
    }
}
