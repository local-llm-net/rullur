//! GPT-NeoX weight loading utilities
//!
//! GPT-NeoX uses:
//! - Partial RoPE (25% of dimensions typically)
//! - Parallel attention/MLP computation
//! - Fused QKV projection with biases
//! - LayerNorm with biases
//!
//! HuggingFace weight naming convention:
//! - gpt_neox.embed_in.weight
//! - gpt_neox.layers.{i}.input_layernorm.weight
//! - gpt_neox.layers.{i}.input_layernorm.bias
//! - gpt_neox.layers.{i}.attention.query_key_value.weight
//! - gpt_neox.layers.{i}.attention.query_key_value.bias
//! - gpt_neox.layers.{i}.attention.dense.weight
//! - gpt_neox.layers.{i}.attention.dense.bias
//! - gpt_neox.layers.{i}.post_attention_layernorm.weight
//! - gpt_neox.layers.{i}.post_attention_layernorm.bias
//! - gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight
//! - gpt_neox.layers.{i}.mlp.dense_h_to_4h.bias
//! - gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight
//! - gpt_neox.layers.{i}.mlp.dense_4h_to_h.bias
//! - gpt_neox.final_layer_norm.weight
//! - gpt_neox.final_layer_norm.bias
//! - embed_out.weight

use crate::ModelWeights;

/// Weight names for the full GPT-NeoX model
pub struct GptNeoXWeightNames {
    /// Token embedding weight
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<GptNeoXLayerWeightNames>,

    /// Final LayerNorm weight
    pub final_norm_weight: String,
    /// Final LayerNorm bias
    pub final_norm_bias: String,

    /// LM head weight (output embedding)
    pub lm_head: String,
}

/// Weight names for a single GPT-NeoX layer
#[derive(Clone)]
pub struct GptNeoXLayerWeightNames {
    // Input LayerNorm
    pub input_norm_weight: String,
    pub input_norm_bias: String,

    // Fused QKV projection (with bias)
    pub qkv_weight: String,
    pub qkv_bias: String,

    // Output projection (with bias)
    pub o_proj_weight: String,
    pub o_proj_bias: String,

    // Post-attention LayerNorm (for parallel arch)
    pub post_attn_norm_weight: String,
    pub post_attn_norm_bias: String,

    // MLP weights (with biases)
    pub mlp_up_weight: String,
    pub mlp_up_bias: String,
    pub mlp_down_weight: String,
    pub mlp_down_bias: String,
}

impl GptNeoXWeightNames {
    /// Create weight names for GPT-NeoX model
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            layers.push(GptNeoXLayerWeightNames {
                input_norm_weight: format!("gpt_neox.layers.{}.input_layernorm.weight", layer_idx),
                input_norm_bias: format!("gpt_neox.layers.{}.input_layernorm.bias", layer_idx),
                qkv_weight: format!(
                    "gpt_neox.layers.{}.attention.query_key_value.weight",
                    layer_idx
                ),
                qkv_bias: format!(
                    "gpt_neox.layers.{}.attention.query_key_value.bias",
                    layer_idx
                ),
                o_proj_weight: format!("gpt_neox.layers.{}.attention.dense.weight", layer_idx),
                o_proj_bias: format!("gpt_neox.layers.{}.attention.dense.bias", layer_idx),
                post_attn_norm_weight: format!(
                    "gpt_neox.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                post_attn_norm_bias: format!(
                    "gpt_neox.layers.{}.post_attention_layernorm.bias",
                    layer_idx
                ),
                mlp_up_weight: format!("gpt_neox.layers.{}.mlp.dense_h_to_4h.weight", layer_idx),
                mlp_up_bias: format!("gpt_neox.layers.{}.mlp.dense_h_to_4h.bias", layer_idx),
                mlp_down_weight: format!("gpt_neox.layers.{}.mlp.dense_4h_to_h.weight", layer_idx),
                mlp_down_bias: format!("gpt_neox.layers.{}.mlp.dense_4h_to_h.bias", layer_idx),
            });
        }

        Self {
            token_embeddings: "gpt_neox.embed_in.weight".to_string(),
            layers,
            final_norm_weight: "gpt_neox.final_layer_norm.weight".to_string(),
            final_norm_bias: "gpt_neox.final_layer_norm.bias".to_string(),
            lm_head: "embed_out.weight".to_string(),
        }
    }

    /// Create weight names for GPT-NeoX 20B
    pub fn gpt_neox_20b() -> Self {
        Self::new(44)
    }

    /// Create weight names for Pythia models (various sizes, same architecture)
    pub fn pythia(num_layers: usize) -> Self {
        Self::new(num_layers)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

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
    fn test_gpt_neox_20b_weight_names() {
        let names = GptNeoXWeightNames::gpt_neox_20b();

        assert_eq!(names.token_embeddings, "gpt_neox.embed_in.weight");
        assert_eq!(names.layers.len(), 44);

        // Check layer weight names include biases
        assert_eq!(
            names.layers[0].qkv_bias,
            "gpt_neox.layers.0.attention.query_key_value.bias"
        );
        assert_eq!(
            names.layers[0].post_attn_norm_weight,
            "gpt_neox.layers.0.post_attention_layernorm.weight"
        );
    }

    #[test]
    fn test_all_names_count() {
        let names = GptNeoXWeightNames::new(2);
        let all = names.all_names();

        // Per layer: input_norm w/b, qkv w/b, o w/b, post_attn_norm w/b, mlp_up w/b, mlp_down w/b = 12
        // Global: embed + final_norm w/b + lm_head = 4
        // Total: 2 * 12 + 4 = 28
        assert_eq!(all.len(), 28);
    }
}
